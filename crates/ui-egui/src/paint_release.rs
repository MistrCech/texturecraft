//! Mouse-up hands the document readback to a worker. The scene keeps drawing the
//! device stroke. Dependent input frames retain their order, including pen pressure.
use crate::TextureCraftApp;
use egui::{Context, Event, RawInput};
use std::collections::{HashMap, VecDeque};
#[cfg(not(target_arch = "wasm32"))]
use std::{sync::mpsc, time::Instant};
#[cfg(all(test, not(target_arch = "wasm32")))]
use texturecraft_engine::painting::PreparedPaint;

mod after_paint_commit;
#[cfg(not(target_arch = "wasm32"))]
mod deferred_save;
mod input_frame;
mod pointer_replay;
#[cfg(not(target_arch = "wasm32"))]
mod release_job;

pub(super) use after_paint_commit::AfterPaintCommit;
#[cfg(not(target_arch = "wasm32"))]
use deferred_save::DeferredSave;
use input_frame::InputFrame;
use pointer_replay::PointerReplay;
#[cfg(not(target_arch = "wasm32"))]
use release_job::ReleaseJob;

#[derive(Default)]
pub(super) struct PaintRelease {
    #[cfg(not(target_arch = "wasm32"))]
    job: Option<ReleaseJob>,
    input_project: Option<u64>,
    input: HashMap<egui::ViewportId, VecDeque<InputFrame>>,
    navigation: HashMap<egui::ViewportId, u8>,
    pointer_replay: PointerReplay,
    replayed_raw_input: bool,
    #[cfg(not(target_arch = "wasm32"))]
    replayed_shortcuts: Option<(Vec<Event>, egui::Modifiers)>,
}

impl PaintRelease {
    fn bind_input(&mut self, project: u64) {
        if self.input_project != Some(project) {
            self.input_project = Some(project);
            self.input.clear();
            self.navigation.clear();
            self.pointer_replay = PointerReplay::default();
            self.replayed_raw_input = false;
            #[cfg(not(target_arch = "wasm32"))]
            {
                self.replayed_shortcuts = None;
            }
        }
    }

    pub(super) fn pending(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.job.is_some()
        }
        #[cfg(target_arch = "wasm32")]
        {
            false
        }
    }

    pub(super) fn blocks_project_requests(&self) -> bool {
        self.pending() || self.replayed_raw_input
    }

    pub(super) fn replay_has_more_input(&self) -> bool {
        self.replayed_raw_input && !self.pending() && self.input.contains_key(&egui::ViewportId::ROOT)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn defer_save(&mut self, path: &str, adopt: bool, for_prompt: bool, remember: bool) -> Option<bool> {
        let job = self.job.as_mut()?;
        if job.save.is_some() {
            return Some(false);
        }

        job.save = Some(DeferredSave { path: path.into(), adopt, for_prompt, remember });
        Some(true)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn defer_shortcuts(&mut self, events: &mut Vec<Event>, held: egui::Modifiers, project: u64) -> bool {
        self.bind_input(project);
        let root = egui::ViewportId::ROOT;
        if events.is_empty() || (!self.pending() && !self.input.contains_key(&root)) {
            return false;
        }

        self.input.entry(root).or_default().push_back(InputFrame::Shortcuts(std::mem::take(events), held));
        true
    }

    /// The shortcuts replayed this frame, unless another project has opened since they were pressed
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn take_replayed_shortcuts(&mut self, project: u64) -> Option<(Vec<Event>, egui::Modifiers)> {
        self.bind_input(project);
        self.replayed_shortcuts.take()
    }

    pub(super) fn order_input(&mut self, raw: &mut RawInput, ctx: &Context, project: u64) {
        self.bind_input(project);
        let pending = self.pending();
        let viewport = raw.viewport_id;
        if viewport == egui::ViewportId::ROOT {
            self.replayed_raw_input = false;
        }
        let open = |id: &egui::ViewportId| *id == viewport || raw.viewports.contains_key(id);
        self.input.retain(|id, _| open(id));
        self.navigation.retain(|id, _| open(id));
        self.pointer_replay.retain_viewports(open);

        if !self.input.contains_key(&viewport)
            && self.pointer_replay.wait(viewport, raw.time, &raw.events, raw.time, ctx).is_none()
            && self.admit_input(raw, ctx, pending)
        {
            self.pointer_replay.deliver_live(viewport, &raw.events);
            return;
        }

        let frames = self.input.entry(viewport).or_default();
        if !raw.events.is_empty() || !raw.dropped_files.is_empty() {
            frames.push_back(InputFrame::Raw(std::mem::take(&mut raw.events), std::mem::take(&mut raw.dropped_files), raw.time));
        }

        let wait = match frames.front() {
            Some(InputFrame::Raw(events, _, time)) if !pending => self.pointer_replay.wait(viewport, *time, events, raw.time, ctx),
            _ => None,
        };
        if let Some(wait) = wait {
            ctx.request_repaint_after_for(std::time::Duration::from_secs_f64(wait), viewport);
        } else if frames.is_empty() {
            self.input.remove(&viewport);
        } else if !pending && let Some(frame) = frames.pop_front() {
            if frames.is_empty() {
                self.input.remove(&viewport);
            } else {
                ctx.request_repaint_of(viewport);
            }
            match frame {
                InputFrame::Raw(events, files, time) => {
                    // Let widgets finish project-bound input before a queued request can replace it
                    self.replayed_raw_input = true;
                    ctx.request_repaint_of(egui::ViewportId::ROOT);
                    self.pointer_replay.deliver_queued(viewport, time, raw.time, &events);
                    raw.events = events;
                    raw.dropped_files = files;
                    self.admit_input(raw, ctx, false);
                }
                #[cfg(not(target_arch = "wasm32"))]
                InputFrame::Shortcuts(events, held) => self.replayed_shortcuts = Some((events, held)),
            }
        }
    }

    /// Retain the origin of gestures only for frames actually delivered to egui.
    fn admit_input(&mut self, raw: &RawInput, ctx: &Context, pending: bool) -> bool {
        if pending && !raw.dropped_files.is_empty() {
            return false;
        }

        let viewport = raw.viewport_id;
        let old = self.navigation.get(&viewport).copied().unwrap_or_default();
        let mut owned = old;
        for event in &raw.events {
            if !navigation(event, ctx, viewport, &mut owned) && pending {
                return false;
            }
        }
        if owned != old {
            if owned == 0 {
                self.navigation.remove(&viewport);
            } else {
                self.navigation.insert(viewport, owned);
            }
        }
        true
    }
}

fn navigation(event: &Event, ctx: &Context, viewport: egui::ViewportId, owned: &mut u8) -> bool {
    match event {
        Event::PointerMoved(_)
        | Event::MouseMoved(_)
        | Event::PointerGone
        | Event::Zoom(_)
        | Event::Rotate(_)
        | Event::ModifiersChanged(_)
        | Event::MouseWheel { .. } => true,
        Event::WindowFocused(false) => {
            *owned = 0;
            true
        }
        Event::PointerButton { pos, button, pressed, modifiers } => {
            let bit = 1u8 << (*button as u8);
            if !pressed {
                let active = *owned & bit != 0;
                *owned &= !bit;
                return active;
            }

            let navigation_button = match button {
                egui::PointerButton::Middle | egui::PointerButton::Secondary => true,
                egui::PointerButton::Primary => modifiers.alt,
                _ => false,
            };
            let navigates = navigation_button
                && viewport == ctx.viewport_id()
                && [crate::viewport::view_3d_id(), crate::viewport::view_2d_id()].into_iter().any(|id| {
                    ctx.widget_rect_last_pass(id).is_some_and(|view| {
                        let local = ctx.layer_transform_from_global(view.layer_id).map_or(*pos, |transform| transform * *pos);
                        view.enabled && view.sense.senses_drag() && view.interact_rect.contains(local) && ctx.layer_id_at(*pos) == Some(view.layer_id)
                    })
                });
            if navigates {
                *owned |= bit;
            } else {
                *owned &= !bit;
            }
            navigates
        }
        _ => false,
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
thread_local! {
    pub(crate) static FAIL_PAINT_WORKER_START: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(not(target_arch = "wasm32"))]
fn start_paint_worker(work: impl FnOnce() + Send + 'static) -> std::io::Result<std::thread::JoinHandle<()>> {
    #[cfg(test)]
    if FAIL_PAINT_WORKER_START.replace(false) {
        return Err(std::io::Error::other("simulated thread creation failure"));
    }

    std::thread::Builder::new().name("texturecraft-paint-release".into()).spawn(work)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_readback<F: FnOnce() + Send + 'static>(readback: F) {
    let (dispatch, pending) = mpsc::sync_channel::<F>(1);
    if let Err(error) = start_paint_worker(move || {
        if let Ok(readback) = pending.recv() {
            readback();
        }
    }) {
        log::warn!("recording the paint stroke on the UI thread because its worker could not start: {error}");
    }

    // A failed launch drops the receiver and returns the entire readback to this thread
    if let Err(mpsc::SendError(readback)) = dispatch.send(readback) {
        readback();
    }
}

impl TextureCraftApp {
    pub(super) fn release_paint(&mut self, ctx: &Context, after_commit: AfterPaintCommit) -> texturecraft_engine::Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self.paint_release.pending() {
                return Ok(());
            }

            let started = Instant::now();
            if let Some(task) = self.session.prepare_paint_release()
                && let Some(stroke) = self.session.releasing_stroke()
            {
                let (send, result) = mpsc::channel();
                let wake = ctx.clone();
                run_readback(move || {
                    let _ = send.send(task.run());
                    wake.request_repaint();
                });

                let tiles = self.session.stroke_tiles();
                self.paint_release.job = Some(ReleaseJob { after_commit, result, project: self.session.project_id, stroke, started, tiles, save: None });
                if texturecraft_engine::log::gpu_diagnostics_enabled() {
                    self.session
                        .log
                        .performance(format!("GPU trace stroke released: tiles={tiles} dispatch_ms={:.2}", started.elapsed().as_secs_f64() * 1000.0));
                }
                return Ok(());
            }
        }
        #[cfg(target_arch = "wasm32")]
        let _ = ctx;
        self.session.end_stroke()?;
        self.after_paint_commit(after_commit);
        Ok(())
    }

    fn after_paint_commit(&mut self, after_commit: AfterPaintCommit) {
        match after_commit {
            AfterPaintCommit::None => {}
            AfterPaintCommit::Scripted => self.profiler.stroke_end = true,
            AfterPaintCommit::UvAnchor(point) => self.last_paint_uv = Some(point),
        }
    }

    pub(super) fn poll_paint_release(&mut self, ctx: &Context) {
        #[cfg(target_arch = "wasm32")]
        let _ = ctx;
        #[cfg(not(target_arch = "wasm32"))]
        {
            let Some(job) = self.paint_release.job.as_ref() else { return };
            let answer = match job.result.try_recv() {
                Ok(result) => result,
                Err(mpsc::TryRecvError::Disconnected) => Err("The paint readback worker stopped.".into()),
                Err(mpsc::TryRecvError::Empty) => return,
            };
            let Some(job) = self.paint_release.job.take() else { return };
            for &viewport in self.paint_release.input.keys() {
                ctx.request_repaint_of(viewport);
            }

            if job.project != self.session.project_id {
                return;
            }

            if self.session.releasing_stroke() != Some(job.stroke) {
                return;
            }

            let start = Instant::now();
            let result = match answer {
                Ok(paint) => self.session.finish_paint_release(paint),
                Err(message) => {
                    self.session.cancel_stroke();
                    Err(texturecraft_engine::EngineError::Other(format!("GPU stroke readback failed: {message}")))
                }
            };
            if texturecraft_engine::log::gpu_diagnostics_enabled() {
                self.session.log.performance(format!(
                    "GPU trace stroke end: gpu=true tiles={} async=true elapsed_ms={:.1} publish_ms={:.1} ok={}",
                    job.tiles,
                    job.started.elapsed().as_secs_f64() * 1000.0,
                    start.elapsed().as_secs_f64() * 1000.0,
                    result.is_ok()
                ));
            }
            match result {
                Err(error) => {
                    if job.save.is_some_and(|save| save.for_prompt) {
                        self.saving_for_prompt = false;
                    }
                    self.toast(crate::i18n::trf("Could not record the paint stroke: {error}", &[("error", &error)]), true);
                    self.announce_latest_toast();
                }
                Ok(()) => {
                    self.after_paint_commit(job.after_commit);
                    if let Some(save) = job.save {
                        self.start_save(&save.path, save.adopt, save.for_prompt, save.remember);
                    }
                }
            }
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../tests/ui_snapshots/dropped_path.rs"]
mod dropped_path;

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) mod tests {
    use super::*;
    use egui::{Modifiers, PointerButton, pos2};

    /// Keep publication pending without needing a GPU device in an input-handling test.
    pub(crate) fn held(project: u64, stroke: u64) -> (PaintRelease, mpsc::Sender<Result<PreparedPaint, String>>) {
        let (hold, result) = mpsc::channel();
        let job = ReleaseJob { after_commit: AfterPaintCommit::None, result, project, stroke, started: Instant::now(), tiles: 1, save: None };
        (PaintRelease { job: Some(job), ..Default::default() }, hold)
    }

    #[test]
    fn reopening_a_floating_viewport_discards_its_old_deferred_input() {
        let (mut release, _hold) = held(1, 1);
        let ctx = Context::default();
        let closed = egui::ViewportId::from_hash_of("closed float");
        let open = egui::ViewportId::from_hash_of("open float");
        let mut raw = RawInput::default();
        raw.viewports.insert(closed, Default::default());
        raw.viewports.insert(open, Default::default());

        for viewport in [closed, open] {
            raw.viewport_id = viewport;
            raw.events = vec![Event::Paste("previous contents".into())];
            release.order_input(&mut raw, &ctx, 1);
            assert!(raw.events.is_empty());
        }
        raw.viewport_id = egui::ViewportId::ROOT;
        raw.viewports.remove(&closed);
        release.order_input(&mut raw, &ctx, 1);
        release.job = None;

        raw.viewports.insert(closed, Default::default());
        raw.viewport_id = closed;
        release.order_input(&mut raw, &ctx, 1);

        assert!(raw.events.is_empty(), "a reopened window must not replay the closed window's paste");

        raw.viewport_id = open;
        release.order_input(&mut raw, &ctx, 1);

        assert_eq!(raw.events, [Event::Paste("previous contents".into())]);
    }

    #[test]
    fn orbit_is_live_and_a_following_drag_and_shortcut_keep_frame_order() {
        let (mut release, _hold) = held(1, 1);
        let ctx = Context::default();
        let canvas = egui::Rect::from_min_max(pos2(0.0, 0.0), pos2(100.0, 100.0));
        let mut output = ctx.run_ui(Default::default(), |ui| {
            let _ = ui.interact(canvas, crate::viewport::view_3d_id(), egui::Sense::click_and_drag());
        });
        output.textures_delta.clear();
        let button = |button, pressed| Event::PointerButton { pos: pos2(20.0, 30.0), button, pressed, modifiers: Modifiers::NONE };
        let mut input = RawInput { events: vec![button(PointerButton::Secondary, true)], ..Default::default() };
        release.order_input(&mut input, &ctx, 1);

        assert_eq!(input.events.len(), 1);
        let outside_release = Event::PointerButton { pos: pos2(120.0, 30.0), button: PointerButton::Secondary, pressed: false, modifiers: Modifiers::NONE };
        input.events = vec![outside_release.clone()];
        release.order_input(&mut input, &ctx, 1);

        assert_eq!(input.events, [outside_release]);
        input.events = vec![button(PointerButton::Secondary, true), button(PointerButton::Secondary, false)];
        release.order_input(&mut input, &ctx, 1);

        assert_eq!(input.events.len(), 2);

        let panel_click = Event::PointerButton { pos: pos2(120.0, 30.0), button: PointerButton::Secondary, pressed: true, modifiers: Modifiers::NONE };
        let frames = [
            vec![panel_click],
            vec![
                Event::ModifiersChanged(Modifiers::SHIFT),
                Event::PointerButton { pos: pos2(20.0, 30.0), button: PointerButton::Primary, pressed: true, modifiers: Modifiers::SHIFT },
            ],
            vec![Event::PointerMoved(pos2(34.0, 45.0))],
            vec![button(PointerButton::Primary, false), Event::ModifiersChanged(Modifiers::NONE)],
            vec![Event::Copy],
        ];
        for (i, frame) in frames.iter().enumerate() {
            input.events = frame.clone();
            release.order_input(&mut input, &ctx, 1);
            assert!(input.events.is_empty());
            if i == 0 {
                assert!(release.defer_shortcuts(&mut vec![Event::Cut], Modifiers::SHIFT, 1));
            }
        }
        release.job = None;
        for (i, frame) in frames.into_iter().enumerate() {
            input.events.clear();
            release.order_input(&mut input, &ctx, 1);
            assert_eq!(input.events, frame);
            if i == 0 {
                input.events.clear();
                release.order_input(&mut input, &ctx, 1);
                assert!(input.events.is_empty());
                assert_eq!(release.take_replayed_shortcuts(1), Some((vec![Event::Cut], Modifiers::SHIFT)));
            }
        }
    }

    #[test]
    fn replacing_a_project_releases_dropped_files_from_inactive_viewports() {
        let (mut release, _hold) = held(1, 1);
        let ctx = Context::default();
        let mut owners = Vec::new();

        let panels = ["layers", "properties"].map(egui::ViewportId::from_hash_of);
        for viewport_id in panels {
            for _ in 0..128 {
                let file = dropped_path::handle("paint.tcraft".into());
                owners.push(std::sync::Arc::downgrade(&file));
                let mut input = RawInput { viewport_id, dropped_files: vec![file], ..Default::default() };
                input.viewports.extend(panels.into_iter().map(|id| (id, Default::default())));
                release.order_input(&mut input, &ctx, 1);
            }
        }

        assert!(owners.iter().all(|owner| owner.strong_count() == 1));
        release.order_input(&mut RawInput::default(), &ctx, 2);

        assert!(owners.iter().all(|owner| owner.strong_count() == 0));
    }

    #[test]
    fn replayed_clicks_stay_single_or_double() {
        let ctx = Context::default();
        let button = |pressed| Event::PointerButton { pos: pos2(20.0, 30.0), button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE };

        // Two clicks one second apart, then a double-click, all queued behind the release
        let frames = [(0.0, true), (0.05, false), (1.0, true), (1.05, false), (2.0, true), (2.05, false), (2.15, true), (2.2, false)];
        let (mut release, _hold) = held(1, 1);
        for (time, pressed) in frames {
            let mut input = RawInput { events: vec![button(pressed)], time: Some(time), ..Default::default() };
            release.order_input(&mut input, &ctx, 1);
            assert!(input.events.is_empty());
        }
        release.job = None;
        let mut now = 3.0;
        let mut replayed = Vec::new();
        while replayed.len() < frames.len() {
            let mut input = RawInput { time: Some(now), ..Default::default() };
            release.order_input(&mut input, &ctx, 1);
            if !input.events.is_empty() {
                replayed.push(now);
            }
            now += 0.01;
        }
        let gap = |i: usize| replayed[i] - replayed[i - 1];

        assert!(gap(2) >= 0.3 - 1e-9, "the second click must not read as a double-click");
        assert!(gap(4) >= 0.3 - 1e-9 && gap(6) < 0.3, "only the real double-click replays inside the double-click delay");
    }

    #[test]
    fn replaying_a_long_press_does_not_click() {
        let ctx = Context::default();
        let max_click_duration = ctx.options(|options| options.input_options.max_click_duration);
        let press_clicks = |held_for| {
            let ctx = Context::default();
            let (mut release, _hold) = held(1, 1);
            let button = |pressed| Event::PointerButton { pos: pos2(20.0, 30.0), button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE };
            for (time, pressed) in [(0.0, true), (held_for, false)] {
                let mut input = RawInput { events: vec![button(pressed)], time: Some(time), ..Default::default() };
                release.order_input(&mut input, &ctx, 1);
                assert!(input.events.is_empty());
            }

            release.job = None;
            let replay_start = held_for + max_click_duration;
            let frame_seconds = max_click_duration / 4.0;
            for frame in 0..8 {
                let mut input = RawInput { time: Some(replay_start + f64::from(frame) * frame_seconds), ..Default::default() };
                release.order_input(&mut input, &ctx, 1);
                let mut result = None;
                let mut output = ctx.run_ui(input, |ui| {
                    result = ui.input(|input| input.pointer.primary_released().then(|| input.pointer.primary_clicked()));
                });
                output.textures_delta.clear();
                if let Some(clicked) = result {
                    return clicked;
                }
            }
            panic!("the queued button release was never delivered");
        };

        assert!(press_clicks(max_click_duration / 2.0), "a short press still clicks");
        assert!(!press_clicks(max_click_duration * 2.0), "a long press must not activate a control");
    }

    #[test]
    fn input_queued_or_replayed_for_a_replaced_project_never_reaches_the_next_one() {
        let (mut release, _hold) = held(1, 1);
        let ctx = Context::default();
        let mut input = RawInput { events: vec![Event::Copy], ..Default::default() };
        release.order_input(&mut input, &ctx, 1);

        assert!(input.events.is_empty());
        assert!(release.defer_shortcuts(&mut vec![Event::Cut], Modifiers::NONE, 1));
        release.job = None;

        // Another project opened before the queue replays
        for _ in 0..2 {
            release.order_input(&mut input, &ctx, 2);
            assert!(input.events.is_empty());
            assert_eq!(release.take_replayed_shortcuts(2), None);
        }

        assert!(release.input.is_empty());

        // A project can open between selecting a shortcut to replay and dispatching it
        release.replayed_shortcuts = Some((vec![Event::Cut], Modifiers::NONE));

        assert_eq!(release.take_replayed_shortcuts(3), None);
    }

    #[test]
    fn a_stale_release_keeps_input_queued_for_the_new_project() {
        let session =
            texturecraft_engine::Session::new_project("New project", texturecraft_engine::geom::primitives::plane(1.0, 1), "builtin:plane", None, 128).unwrap();
        let project = session.project_id;
        let mut harness =
            egui_kittest::Harness::builder().with_context_setup(crate::framework::install_headless).build_eframe(|cc| TextureCraftApp::new(cc, session));
        let app = harness.state_mut();
        let (release, worker) = held(project.wrapping_add(1), 1);
        app.paint_release = release;
        let ctx = Context::default();
        let mut input = RawInput { events: vec![Event::Copy], ..Default::default() };
        app.paint_release.order_input(&mut input, &ctx, project);

        assert!(input.events.is_empty());

        worker.send(Err("stale readback".into())).unwrap();
        app.poll_paint_release(&ctx);
        app.paint_release.order_input(&mut input, &ctx, project);

        assert_eq!(input.events, [Event::Copy]);
        assert!(app.toasts.is_empty());
    }

    #[test]
    fn a_finished_background_bake_waits_for_the_paint_result() {
        use texturecraft_engine::bake::Progress;
        use texturecraft_engine::core::{BakeResolution, BakedMap};

        let mut session =
            texturecraft_engine::Session::new_project("Paint and bake", texturecraft_engine::geom::primitives::plane(1.0, 1), "builtin:plane", None, 128)
                .unwrap();
        session.doc.project.texture_sets[0].bake.common.resolution = BakeResolution::R16;
        let task = session.bake_task_only(0, BakedMap::Normal).unwrap();
        let progress = std::sync::Arc::new(Progress::new());
        let output = task.run_streaming(&progress, &mut |_| {}).unwrap();
        let (send, receiver) = mpsc::channel();
        send.send(Ok(output)).unwrap();
        let (map_sender, maps) = mpsc::channel();
        drop(map_sender);
        let mut harness =
            egui_kittest::Harness::builder().with_context_setup(crate::framework::install_headless).build_eframe(|cc| TextureCraftApp::new(cc, session));
        let app = harness.state_mut();
        app.bake = Some(crate::BakeJob {
            queue: Vec::new(),
            current: Some(crate::RunningBake {
                set_index: 0,
                progress,
                receiver,
                maps,
                maps_done: std::sync::Arc::new(1.into()),
                maps_total: 1,
                finished: Default::default(),
                sources: task.sources.clone(),
                painted_stroke: task.painted_stroke,
            }),
            mesh_id: app.session.mesh_id,
            total: 1,
            only: Some(BakedMap::Normal),
            rebake: None,
        });
        let (release, worker) = held(app.session.project_id, 1);
        app.paint_release = release;
        let ctx = Context::default();

        app.poll_bake(&ctx);

        assert!(app.session.baked(0).is_none(), "baking created an undo step before paint was ready");

        drop(worker);
        app.poll_paint_release(&ctx);
        app.poll_bake(&ctx);

        assert!(app.session.baked(0).is_some_and(|baked| baked.maps.contains_key(&BakedMap::Normal)));
    }

    #[test]
    fn a_root_delete_waiting_for_paint_release_cannot_delete_from_a_replacement_project() {
        use egui_kittest::Harness;
        use serde_json::json;

        let session =
            texturecraft_engine::Session::new_project("Original", texturecraft_engine::geom::primitives::plane(1.0, 1), "builtin:plane", None, 128).unwrap();
        let old_project = session.project_id;
        let mut harness = Harness::builder()
            .with_size(egui::vec2(1600.0, 960.0))
            .with_context_setup(crate::framework::install_headless)
            .build_eframe(|cc| TextureCraftApp::new(cc, session));
        harness.state_mut().run("layer.add.paint", json!({"name": "Original paint"})).unwrap();
        let (release, _hold) = held(old_project, 1);
        harness.state_mut().paint_release = release;
        let (commands, receiver) = mpsc::channel();
        harness.state_mut().control = Some(receiver);
        let (replace, replaced) = crate::ControlRequest::new(
            "command.run".into(),
            json!({"id": "project.new", "params": {"mesh": "plane", "name": "Replacement", "resolution": 128}}),
        );
        let (add, added) = crate::ControlRequest::new("command.run".into(), json!({"id": "layer.add.paint", "params": {"name": "Replacement paint"}}));
        commands.send(replace).unwrap();
        commands.send(add).unwrap();
        harness.input_mut().events.push(Event::Key {
            key: egui::Key::Delete,
            physical_key: Some(egui::Key::Delete),
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        });

        harness.step();
        assert!(harness.state().paint_release.input.contains_key(&egui::ViewportId::ROOT), "Delete is queued");
        assert!(replaced.try_recv().is_err(), "the open request waits for publication");
        harness.state_mut().paint_release.job = None;
        harness.step();
        assert_eq!(harness.state().session.project_id, old_project);
        assert!(!harness.state().session.project().layers.values().any(|layer| layer.name == "Original paint"), "the queued Delete ran in its own project");
        harness.step();

        assert_eq!(replaced.try_recv().unwrap()["ok"], true);
        assert_eq!(added.try_recv().unwrap()["ok"], true);
        let project = harness.state().session.project();
        assert_eq!(project.name, "Replacement");
        assert!(project.layers.values().any(|layer| layer.name == "Replacement paint"), "the original project's Delete reached the replacement");
    }

    #[test]
    fn control_requests_are_served_while_project_input_is_replaying() {
        let mut harness = egui_kittest::Harness::builder()
            .with_context_setup(crate::framework::install_headless)
            .build_eframe(|cc| TextureCraftApp::new(cc, texturecraft_engine::Session::closed().unwrap()));
        let (release, _hold) = held(harness.state().session.project_id, 1);
        harness.state_mut().paint_release = release;
        let (requests, incoming) = mpsc::channel();
        harness.state_mut().control = Some(incoming);
        for _ in 0..4 {
            harness.input_mut().events.push(Event::Copy);
            harness.step();
        }

        let (ping, reply) = crate::ControlRequest::new("ping".into(), serde_json::Value::Null);
        requests.send(ping).unwrap();
        harness.state_mut().paint_release.job = None;
        for _ in 0..2 {
            harness.input_mut().events.push(Event::Copy);
            harness.step();
        }

        assert!(harness.state().paint_release.input.contains_key(&egui::ViewportId::ROOT));
        assert_eq!(reply.try_recv().expect("control stalled behind a continuously replenished input queue")["result"], "pong");
    }

    #[test]
    fn a_floating_panel_shortcut_blocked_by_key_capture_is_not_queued_behind_the_release() {
        let ctx = Context::default();
        let session = texturecraft_engine::Session::closed().unwrap();
        let mut app = TextureCraftApp::new(&eframe::CreationContext::_new_kittest(ctx.clone()), session);
        let (release, _hold) = held(app.session.project_id, 1);
        app.paint_release = release;
        crate::keymap::start_capture(&ctx);
        crate::menus::forwarded_shortcuts(&mut app, &ctx, vec![Event::Cut], Modifiers::SHIFT);

        assert!(app.paint_release.input.is_empty(), "the blocked shortcut would run after the capture ends");
    }
}
