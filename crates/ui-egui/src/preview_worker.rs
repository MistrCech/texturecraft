//! Native preview rendering uses a separate thread pool
//! Web requests render synchronously on the UI thread

#[cfg(any(target_arch = "wasm32", test))]
use crate::orb_shape::OrbShape;
use crate::preview_request::PreviewRequest;

/// Image-owning requests still wanted by the UI and waiting to start
#[cfg(not(target_arch = "wasm32"))]
type PendingRequests = std::sync::Arc<std::sync::Mutex<std::collections::HashMap<String, PreviewRequest>>>;

/// Request key and rendered image; None on failure
pub type PreviewResult = (String, Option<egui::ColorImage>);

/// The preview worker, started by the first request
#[derive(Default)]
pub enum PreviewWorker {
    #[default]
    NotStarted,
    /// Native worker; dropping the request sender ends it after any running render
    #[cfg(not(target_arch = "wasm32"))]
    Running {
        requests: std::sync::mpsc::Sender<(String, bool)>,
        pending: PendingRequests,
        shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
        results: std::sync::mpsc::Receiver<PreviewResult>,
    },
    /// The web: requests render as they are made
    #[cfg(any(target_arch = "wasm32", test))]
    Inline { shape: OrbShape, results: Vec<PreviewResult> },
    /// The worker could not start or stopped; requests are refused
    // The web has no thread to stop
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    Stopped,
}

impl PreviewWorker {
    /// Submit work, starting the worker on first use; false if it has stopped
    /// Completed results request a repaint so the UI polls them on the next pass
    /// The native worker starts queued previews only while `activity` is clear
    pub fn request(&mut self, context: &egui::Context, request: PreviewRequest, activity: &std::sync::Arc<crate::user_activity::UserActivity>) -> bool {
        if matches!(self, PreviewWorker::NotStarted) {
            *self = PreviewWorker::start(context, activity.clone());
        }

        match self {
            #[cfg(not(target_arch = "wasm32"))]
            PreviewWorker::Running { requests, pending, .. } => {
                let ticket = (request.key.clone(), request.hover);
                pending.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(request.key.clone(), request);
                if requests.send(ticket).is_ok() {
                    return true;
                }

                *self = PreviewWorker::Stopped;
                false
            }
            #[cfg(any(target_arch = "wasm32", test))]
            PreviewWorker::Inline { shape, results } => {
                results.push((request.key.clone(), request.render(shape, crate::preview_device::current, None)));
                context.request_repaint();
                true
            }
            PreviewWorker::NotStarted | PreviewWorker::Stopped => false,
        }
    }

    /// Release evicted inputs while the native worker finishes its current render
    pub fn cancel(&mut self, _key: &str) {
        #[cfg(not(target_arch = "wasm32"))]
        if let PreviewWorker::Running { pending, .. } = self {
            pending.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(_key);
        }
    }

    /// The results ready since the last call
    pub fn poll(&mut self) -> Vec<PreviewResult> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            PreviewWorker::Running { results, .. } => {
                use std::sync::mpsc::TryRecvError;

                let mut ready = Vec::new();
                loop {
                    match results.try_recv() {
                        Ok(result) => ready.push(result),
                        Err(TryRecvError::Empty) => break,
                        Err(TryRecvError::Disconnected) => {
                            log::warn!("the shelf preview worker stopped");
                            *self = PreviewWorker::Stopped;
                            break;
                        }
                    }
                }
                ready
            }
            #[cfg(any(target_arch = "wasm32", test))]
            PreviewWorker::Inline { results, .. } => std::mem::take(results),
            PreviewWorker::NotStarted | PreviewWorker::Stopped => Vec::new(),
        }
    }

    /// Whether the worker stopped: it refuses requests and answers none of the queued ones
    pub fn is_stopped(&self) -> bool {
        matches!(self, PreviewWorker::Stopped)
    }

    /// Start the worker thread (Stopped when it cannot start)
    #[cfg(not(target_arch = "wasm32"))]
    fn start(ctx: &egui::Context, activity: std::sync::Arc<crate::user_activity::UserActivity>) -> PreviewWorker {
        Self::start_with_device(ctx, activity, crate::preview_device::current)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn start_with_device(
        ctx: &egui::Context,
        activity: std::sync::Arc<crate::user_activity::UserActivity>,
        device: impl Fn() -> Option<std::sync::Arc<dyn texturecraft_engine::composite_device::CompositeDevice>> + Send + Sync + 'static,
    ) -> PreviewWorker {
        use std::collections::VecDeque;
        use std::sync::mpsc::{RecvTimeoutError, channel};
        use std::time::Duration;

        use crate::orb_shape::OrbShape;

        const ACTIVITY_POLL_INTERVAL: Duration = Duration::from_millis(10);

        let (requests, request_rx) = channel();
        let pending = PendingRequests::default();
        let queued_inputs = std::sync::Arc::downgrade(&pending);
        let (result_tx, results) = channel();
        let shutdown = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let cancelled = shutdown.clone();
        let ctx = ctx.clone();
        let spawned = std::thread::Builder::new().name("texturecraft-shelf-previews".into()).spawn(move || {
            // Keep previews off the UI pool and apply thread settings at the next job
            let pool = texturecraft_engine::formats::file_work::FileWorkPool::new("texturecraft-preview");
            let mut shape = OrbShape::default();
            let mut queue = VecDeque::new();
            loop {
                if queue.is_empty() {
                    let Ok(request) = request_rx.recv() else { break };

                    queue.push_back(request);
                }
                queue.extend(request_rx.try_iter());

                // Queued previews wait while the user works; newer requests keep arriving meanwhile
                while activity.is_active() {
                    match request_rx.recv_timeout(ACTIVITY_POLL_INTERVAL) {
                        Ok(request) => queue.push_back(request),
                        Err(RecvTimeoutError::Timeout) => {}
                        Err(RecvTimeoutError::Disconnected) => return,
                    }
                }

                let Some(key) = next_request(&mut queue) else { continue };
                let request = queued_inputs.upgrade().and_then(|pending| pending.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&key));
                let Some(request) = request else { continue };

                let image = match pool.get() {
                    Some(pool) => pool.install(|| request.render(&mut shape, &device, Some(&cancelled))),
                    None => request.render(&mut shape, &device, Some(&cancelled)),
                };
                if result_tx.send((request.key, image)).is_err() {
                    break;
                }

                ctx.request_repaint();
            }
        });

        match spawned {
            Ok(_) => PreviewWorker::Running { requests, pending, results, shutdown },
            Err(e) => {
                log::warn!("could not start the shelf preview worker: {e}");
                PreviewWorker::Stopped
            }
        }
    }

    /// Render inline (no threads on the web)
    #[cfg(target_arch = "wasm32")]
    fn start(_ctx: &egui::Context, _activity: std::sync::Arc<crate::user_activity::UserActivity>) -> PreviewWorker {
        PreviewWorker::Inline { shape: OrbShape::default(), results: Vec::new() }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for PreviewWorker {
    fn drop(&mut self) {
        if let Self::Running { shutdown, .. } = self {
            shutdown.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Prioritize the newest hover preview over older requests
#[cfg(not(target_arch = "wasm32"))]
fn next_request(queue: &mut std::collections::VecDeque<(String, bool)>) -> Option<String> {
    let (key, _) = match queue.iter().rposition(|(_, hover)| *hover) {
        Some(newest_hover) => queue.remove(newest_hover),
        None => queue.pop_front(),
    }?;
    Some(key)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod paused_preview_device;

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::time::{Duration, Instant};

    use texturecraft_engine::core::{Generator, GeneratorKind};
    use texturecraft_engine::materials::MATERIALS;
    use texturecraft_engine::smart_masks::SMART_MASKS;

    use super::*;
    use crate::shelf_preview::ShelfPreview;

    #[test]
    fn inline_results_schedule_a_frame_to_display_them() {
        for id in ["steel", "nope"] {
            let context = egui::Context::default();
            for _ in 0..3 {
                let mut output = context.run_pass(Default::default(), |_| {});

                // No renderer consumes the texture updates in this scheduling test
                output.textures_delta.clear();
            }
            assert!(!context.has_requested_repaint(), "the UI is idle before the request");

            let mut worker = PreviewWorker::Inline { shape: OrbShape::default(), results: Vec::new() };
            assert!(worker.poll().is_empty(), "the UI polls before submitting work");
            let request = PreviewRequest { key: id.into(), preview: ShelfPreview::Material(id), size_px: 8, hover: false };
            assert!(worker.request(&context, request, &Default::default()));

            let results = worker.poll();
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].1.is_some(), id == "steel");
            assert!(context.has_requested_repaint(), "the result needs another frame even when this is the only request");
        }
    }

    #[test]
    fn a_generator_as_set_renders_its_settings() {
        let mut shape = OrbShape::default();
        let render = |shape: &mut OrbShape, generator: Generator| {
            let preview = ShelfPreview::GeneratorSet { generator: Box::new(generator), images: Vec::new() };
            PreviewRequest { key: String::new(), preview, size_px: 16, hover: false }.render(shape, || None, None).expect("an orb picture")
        };

        let plain = render(&mut shape, Generator::new(GeneratorKind::Dirt));
        let inverted = render(&mut shape, Generator { invert: true, ..Generator::new(GeneratorKind::Dirt) });
        assert_ne!(plain.pixels, inverted.pixels, "the picture follows the generator's settings");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn closing_active_shelves_releases_each_preview_worker() {
        use std::sync::{Arc, mpsc::RecvTimeoutError};

        let context = egui::Context::default();
        let mut shelves = Vec::new();
        for key in ["steel", "dirt"] {
            let activity = Arc::new(crate::user_activity::UserActivity::default());
            activity.set_active(true);
            let mut worker = PreviewWorker::default();
            let request = PreviewRequest { key: key.into(), preview: ShelfPreview::Material(key), size_px: 8, hover: false };
            assert!(worker.request(&context, request, &activity));
            let PreviewWorker::Running { pending, results, .. } = &mut worker else { panic!("the preview worker did not start") };
            let queued_inputs = Arc::downgrade(pending);
            let results = std::mem::replace(results, std::sync::mpsc::channel().1);
            shelves.push((activity, worker, queued_inputs, results));
        }

        let mut closure_results = Vec::new();
        for (activity, worker, queued_inputs, results) in shelves {
            drop(worker);
            assert!(queued_inputs.upgrade().is_none(), "the closed shelf released its queued inputs");

            let closed = results.recv_timeout(Duration::from_secs(5));
            activity.set_active(false);
            closure_results.push(closed);
        }

        assert!(
            closure_results.iter().all(|result| matches!(result, Err(RecvTimeoutError::Disconnected))),
            "closed shelves left workers waiting: {closure_results:?}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn closing_a_shelf_cancels_its_in_flight_filter_and_orb_jobs() {
        use super::paused_preview_device::PausedPreviewDevice;
        use std::sync::{Arc, mpsc};

        let context = egui::Context::default();
        let mut outcomes = Vec::new();
        for preview in [ShelfPreview::Filter("blur"), ShelfPreview::SmartMaterial("steel_painted_worn")] {
            let activity = Arc::new(crate::user_activity::UserActivity::default());
            let (entered, started) = mpsc::channel();
            let (finished, completion) = mpsc::channel();
            let device = Arc::new(PausedPreviewDevice { activity: activity.clone(), entered, finished });
            let mut worker = PreviewWorker::start_with_device(&context, activity.clone(), move || Some(device.clone()));
            let request = PreviewRequest { key: preview.key(), preview, size_px: 8, hover: false };
            assert!(worker.request(&context, request, &activity));
            // Instrumented rendering can take much longer to reach the deliberately paused
            // device. Cancellation itself must still complete within the existing 3s bound.
            started.recv_timeout(Duration::from_secs(180)).expect("the device received its shelf preview");

            drop(worker);
            let cancelled = completion.recv_timeout(Duration::from_secs(3));
            activity.set_active(false);
            let released = matches!(completion.recv_timeout(Duration::from_secs(3)), Err(mpsc::RecvTimeoutError::Disconnected));
            outcomes.push((cancelled, released));
        }

        assert!(outcomes.iter().all(|(cancelled, released)| *cancelled == Ok(true) && *released), "closed shelves retained running jobs: {outcomes:?}");
    }

    #[test]
    fn requests_are_answered_and_unknown_assets_get_none() {
        let ctx = egui::Context::default();
        let mut worker = PreviewWorker::default();
        let size_px = 32;
        let requests = [
            ("material", ShelfPreview::Material(MATERIALS[0].id)),
            ("unknown material", ShelfPreview::Material("nope")),
            ("mask", ShelfPreview::SmartMask(SMART_MASKS[0].id)),
            ("unknown mask", ShelfPreview::SmartMask("nope")),
            ("generator", ShelfPreview::Generator(GeneratorKind::Dirt)),
            ("smart material", ShelfPreview::SmartMaterial("steel_painted_worn")),
            ("unknown smart material", ShelfPreview::SmartMaterial("nope")),
        ];
        let requests_sent = requests.len();
        for (key, preview) in requests {
            assert!(worker.request(&ctx, PreviewRequest { key: key.into(), preview, size_px, hover: false }, &Default::default()), "{key}");
        }

        let mut answers = HashMap::new();
        let start = Instant::now();

        // Coverage instrumentation slows the orb bake
        let timeout = if std::env::var_os("LLVM_PROFILE_FILE").is_some() || std::env::var("RUSTFLAGS").is_ok_and(|f| f.contains("instrument-coverage")) {
            Duration::from_secs(600)
        } else {
            Duration::from_secs(120)
        };
        while answers.len() < requests_sent && start.elapsed() < timeout {
            answers.extend(worker.poll());
            std::thread::sleep(Duration::from_millis(10));
        }

        for key in ["material", "mask", "generator", "smart material"] {
            let image = answers.get(key).and_then(Option::as_ref).unwrap_or_else(|| panic!("{key}: {answers:?}"));
            assert_eq!(image.size, [size_px, size_px], "{key}");
        }
        for key in ["unknown material", "unknown mask", "unknown smart material"] {
            assert!(matches!(answers.get(key), Some(None)), "{key}: {answers:?}");
        }
        assert!(!worker.is_stopped());
    }

    #[test]
    fn the_newest_hover_preview_goes_first_then_the_oldest_request() {
        let request = |key: &str, hover| (key.to_owned(), hover);
        let mut queue: std::collections::VecDeque<_> =
            [request("thumbnail 1", false), request("old hover", true), request("thumbnail 2", false), request("new hover", true)].into();

        let order: Vec<String> = std::iter::from_fn(|| next_request(&mut queue)).collect();
        assert_eq!(order, ["new hover", "old hover", "thumbnail 1", "thumbnail 2"]);
    }
}
