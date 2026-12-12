//! Asynchronous layer-panel thumbnails.
//!
//! The panel asks for small previews of layer contents, masks and effect stages
//! ([`ThumbTarget`]). The work never runs on the UI thread and never touches the main composite:
//!
//! * A **snapshot** ([`ThumbSnapshot`]) is an immutable copy of what the compositor reads (the
//!   project, copy-on-write pixel tiles, baked maps, images and the mesh) plus a 64 px G-buffer.
//!   It is rebuilt only when the document really changed, at most every [`DEBOUNCE`] seconds
//!   (a slider drag renders at that pace, not once per frame).
//! * A **worker thread** evaluates one target at a time from a snapshot: on the GPU through the
//!   [`CompositeDevice`] when the app gives one ([`ThumbService::set_composite_device`]), at a
//!   reduced display size of the set; otherwise, or where the GPU compositor refuses the layer,
//!   with [`ThumbPlan::render`]. A GPU error leaves the thumbnail empty and
//!   is reported ([`ThumbService::take_errors`]), not redone on the CPU. On wasm32 (no threads)
//!   one job runs per [`ThumbService::poll`] instead.
//! * Results are kept in a **cache** counted in the cache ledger, which empties it of rows out of
//!   view when memory gets tight. A result computed from an
//!   older snapshot than the current one is dropped, so a slow job can never overwrite a newer
//!   thumbnail. An entry that is out of date keeps showing until its replacement arrives.
//! * Only targets requested during the current frame are rendered: a row that scrolled away
//!   before its turn is dropped from the queue.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use texturecraft_compose::cache_budget::LedgerShare;
use texturecraft_compose::{BakedMaps, ImageStore, Inputs, PixelStore, THUMB_TEXELS, ThumbImage, ThumbOutput, ThumbPlan, ThumbTarget};
use texturecraft_core::{LayerId, Project};
use texturecraft_geom::glam::Vec3;
use texturecraft_geom::{Mesh, UvGBuffer};

use crate::Session;
use crate::composite_device::{CompositeDevice, CompositeJob};
use crate::gpu_failure::GpuFailure;

/// Seconds between checks for a changed document while it keeps changing.
pub const DEBOUNCE: f64 = 0.12;
/// Jobs handed to the worker at once (the rest wait here, where they can still be dropped).
const IN_FLIGHT: usize = 2;

/// An immutable copy of everything the thumbnails of one texture set read.
pub struct ThumbSnapshot {
    ts: usize,
    mesh_id: u64,
    project: Project,
    pixels: PixelStore,
    baked: BakedMaps,
    images: ImageStore,
    mesh: Arc<Mesh>,
    gbuf: Arc<UvGBuffer>,
    bounds: (Vec3, Vec3),
    /// The set's own G-buffer, which the GPU composites read at every 2^shift-th texel
    set_gbuf: Option<Arc<UvGBuffer>>,
    device: Option<Arc<dyn CompositeDevice>>,
    /// Set when the app changes the composite device: the snapshot's jobs stop before their
    /// next attempt and free the worker for the new device's pictures
    cancel: Arc<AtomicBool>,
}

mod paint_changes;
use paint_changes::PaintChanges;

fn changed_image_keys<'a, K: Eq + std::hash::Hash>(
    previous: &'a HashMap<K, texturecraft_texel::TileImage>,
    current: &'a HashMap<K, texturecraft_texel::TileImage>,
) -> impl Iterator<Item = &'a K> {
    let modified = previous.iter().filter_map(|(key, image)| (current.get(key).is_none_or(|other| image.table_id() != other.table_id())).then_some(key));
    modified.chain(current.keys().filter(|key| !previous.contains_key(key)))
}

impl ThumbSnapshot {
    /// Snapshot texture set `ts` of `s`, with the G-buffer from `gbufs` (built on a miss),
    /// rendering on `device` when given.
    pub fn new(s: &Session, ts: usize, gbufs: &mut GbufCache, device: Option<Arc<dyn CompositeDevice>>) -> Option<ThumbSnapshot> {
        let material = s.doc.project.texture_set(ts).ok()?.material;
        let gbuf = gbufs.get(&s.mesh, s.mesh_id, material);
        Some(ThumbSnapshot {
            ts,
            mesh_id: s.mesh_id,
            project: s.doc.project.clone(),
            pixels: s.doc.pixels.clone(),
            baked: s.doc.baked.get(&ts).cloned().unwrap_or_default(),
            images: s.images.clone(),
            mesh: s.mesh.clone(),
            gbuf,
            bounds: s.mesh.bounds(),
            set_gbuf: s.caches.get(ts).map(|cache| cache.gbuf.clone()),
            device,
            cancel: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Pixel owners that changed since this snapshot, if all other thumbnail inputs match.
    fn paint_changes(&self, session: &Session, texture_set: usize) -> Option<PaintChanges> {
        if !self.same_scene(session, texture_set) {
            return None;
        }

        let current = &session.doc.pixels;
        let owner = |id| self.project.effect(id).map_or(id, |(layer, _)| layer);
        let mut changed = PaintChanges::default();
        for &(layer, _) in changed_image_keys(&self.pixels.layers, &current.layers) {
            changed.content.insert(owner(layer));
        }

        for &mask in changed_image_keys(&self.pixels.masks, &current.masks) {
            changed.masks.insert(owner(mask));
        }

        Some(changed)
    }

    fn same_scene(&self, session: &Session, texture_set: usize) -> bool {
        let empty = BakedMaps::default();
        let baked = session.doc.baked.get(&texture_set).unwrap_or(&empty);

        // Copy-on-write maps change handles on edits; float equality would scan entire bakes
        let same_baked = self.baked.resolution == baked.resolution
            && self.baked.maps.len() == baked.maps.len()
            && self.baked.maps.iter().all(|(map, pixels)| baked.maps.get(map).is_some_and(|current| Arc::ptr_eq(pixels, current)));

        self.ts == texture_set && self.mesh_id == session.mesh_id && self.project == session.doc.project && same_baked && self.images.same_as(&session.images)
    }

    /// Render `target`: the work of one job. On the device when the snapshot has one (a refusal
    /// renders on the CPU); its error is returned.
    pub fn render(&self, target: ThumbTarget) -> Result<Option<ThumbImage>, String> {
        if self.cancel.load(Ordering::Acquire) {
            return Err("the thumbnail was cancelled".into());
        }

        let Some(plan) = ThumbPlan::new(&self.project, self.ts, target) else { return Ok(None) };
        if let (Some(device), Some(set_gbuf)) = (&self.device, &self.set_gbuf)
            && let Some(image) = self.render_on(device.as_ref(), set_gbuf, &plan)?
        {
            return Ok(Some(image));
        }

        if self.cancel.load(Ordering::Acquire) {
            return Err("the thumbnail was cancelled".into());
        }

        let inp = Inputs {
            project: &self.project,
            ts: self.ts,
            mesh: &self.mesh,
            gbuf: &self.gbuf,
            pixels: &self.pixels,
            baked: &self.baked,
            block_scales: self.project.texture_set(self.ts).map(|set| set.block_scales()).unwrap_or_default(),
            preview: None,
            images: &self.images,
            // Graph sources read as unrendered here: cooking at thumbnail size would replace the cooks the document's
            // composite reads (and saves)
            graphs: texturecraft_compose::GraphStore::empty(),
            bounds: self.bounds,
        };
        Ok(plan.render(&inp))
    }

    /// The prepared plan composited on `device` (None when it refuses the layer): at the set's size
    /// halved down to at least [`THUMB_TEXELS`] per side, picked to a [`THUMB_TEXELS`] square
    fn render_on(&self, device: &dyn CompositeDevice, set_gbuf: &Arc<UvGBuffer>, plan: &ThumbPlan) -> Result<Option<ThumbImage>, String> {
        // A layer kept with the stack it reads draws among the other layers: the CPU cuts it out
        if !matches!(plan.output, ThumbOutput::Mask(_)) && !plan.draws_alone(self.ts) {
            return Ok(None);
        }

        let side = set_gbuf.width.min(set_gbuf.height);
        let shift = (side / THUMB_TEXELS).checked_ilog2().unwrap_or(0);
        let job = CompositeJob {
            project: &plan.project,
            ts: self.ts,
            pixels: &self.pixels,
            mesh: &self.mesh,
            gbuf: set_gbuf,
            baked: &self.baked,
            images: &self.images,
            shift,
            padding: None,
            cancel: Some(&self.cancel),
        };
        match device.thumbnail(&job, plan.output) {
            Ok(image) => Ok(Some(square(image, THUMB_TEXELS))),
            Err(GpuFailure::Refused(_)) => Ok(None),
            Err(GpuFailure::Device(error)) => Err(error),
        }
    }

    /// Whether the layer or effect `target` shows still exists in the snapshot's project.
    fn has(&self, target: ThumbTarget) -> bool {
        has_target(&self.project, target)
    }
}

/// `image` picked to a `side` square at the nearest texels (the CPU thumbnails are square)
fn square(image: ThumbImage, side: u32) -> ThumbImage {
    if (image.width, image.height) == (side, side) {
        return image;
    }

    let pick = |at: u32, length: u32| (u64::from(2 * at + 1) * u64::from(length) / u64::from(2 * side)) as u32;
    let mut rgba = Vec::with_capacity((side * side) as usize * 4);
    for y in 0..side {
        for x in 0..side {
            let offset = (pick(y, image.height) * image.width + pick(x, image.width)) as usize * 4;
            rgba.extend_from_slice(image.rgba.get(offset..offset + 4).unwrap_or(&[0; 4]));
        }
    }
    ThumbImage { width: side, height: side, rgba }
}

fn has_target(p: &Project, target: ThumbTarget) -> bool {
    match target {
        ThumbTarget::Content { layer, .. } | ThumbTarget::Mask { layer } => p.layers.contains_key(&layer),
        ThumbTarget::Stage { effect, .. } => p.effect(effect).is_some(),
    }
}

/// The 64 px G-buffers built so far, per mesh and material (rasterizing is the one part of a
/// snapshot that is not just copying handles).
#[derive(Default)]
pub struct GbufCache {
    map: HashMap<(u64, usize), Arc<UvGBuffer>>,
}

impl GbufCache {
    fn get(&mut self, mesh: &Mesh, mesh_id: u64, material: usize) -> Arc<UvGBuffer> {
        if self.map.len() > 16 {
            self.map.clear();
        }
        self.map.entry((mesh_id, material)).or_insert_with(|| Arc::new(UvGBuffer::new(mesh, material, THUMB_TEXELS, THUMB_TEXELS))).clone()
    }
}

struct Entry {
    /// None: the target has nothing to show (a layer without that channel).
    image: Option<Arc<ThumbImage>>,
    /// Snapshot generation it was rendered from.
    generation: u64,
    /// Changes whenever `image` does (views key their GPU textures on it).
    version: u64,
}

/// What the panel draws for one target.
#[derive(Clone)]
pub struct ThumbView {
    pub image: Option<Arc<ThumbImage>>,
    /// Identifies `image`; changes when a new picture arrives.
    pub version: u64,
    /// A newer picture is on its way.
    pub pending: bool,
}

struct Job {
    snapshot: Arc<ThumbSnapshot>,
    generation: u64,
    target: ThumbTarget,
}

struct Done {
    generation: u64,
    target: ThumbTarget,
    /// The picture, or the GPU's error (the entry stays empty)
    image: Result<Option<ThumbImage>, String>,
}

#[cfg(not(target_arch = "wasm32"))]
struct Worker {
    tx: std::sync::mpsc::Sender<Job>,
    rx: std::sync::mpsc::Receiver<Done>,
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_worker() -> Option<Worker> {
    let (tx, jobs) = std::sync::mpsc::channel::<Job>();
    let (done_tx, rx) = std::sync::mpsc::channel::<Done>();
    std::thread::Builder::new()
        .name("layer-thumbs".into())
        .spawn(move || {
            while let Ok(job) = jobs.recv() {
                let image = job.snapshot.render(job.target);
                if done_tx.send(Done { generation: job.generation, target: job.target, image }).is_err() {
                    break;
                }
            }
        })
        .ok()?;
    Some(Worker { tx, rx })
}

/// The thumbnail cache and its worker. One lives in the UI; see the module documentation.
pub struct ThumbService {
    snapshot: Option<Arc<ThumbSnapshot>>,
    /// Bumps whenever the snapshot's content changes; entries and jobs carry it.
    generation: u64,
    /// The session revision the snapshot was last compared with.
    seen: Option<u64>,
    last_check: f64,
    cache: HashMap<ThumbTarget, Entry>,
    versions: u64,
    queue: VecDeque<ThumbTarget>,
    in_flight: HashSet<(u64, ThumbTarget)>,
    wanted: HashSet<ThumbTarget>,
    /// Asked for after this frame's poll (a panel drawn after the Layers panel): wanted again next frame
    late: HashSet<ThumbTarget>,
    /// Whether this frame's poll has run
    polled: bool,
    gbufs: GbufCache,
    #[cfg(not(target_arch = "wasm32"))]
    worker: Option<Worker>,
    #[cfg(not(target_arch = "wasm32"))]
    spawned: bool,
    /// Jobs run inline (wasm32, or no worker thread could start).
    inline: VecDeque<Job>,
    /// Pictures computed (tests, benchmarks).
    pub rendered: u64,
    device: Option<Arc<dyn CompositeDevice>>,
    /// GPU errors of finished jobs, for the app to report
    errors: Vec<String>,
    /// The last error reported: the same error of the next pictures is not repeated
    last_error: Option<String>,
    /// The cached pictures' bytes in the cache ledger
    ledger: LedgerShare,
    /// The user is painting, dragging or has just given input: no picture starts (`set_user_active`)
    user_active: bool,
}

impl Default for ThumbService {
    fn default() -> Self {
        ThumbService {
            snapshot: None,
            generation: 0,
            seen: None,
            last_check: f64::NEG_INFINITY,
            cache: HashMap::new(),
            versions: 0,
            queue: VecDeque::new(),
            in_flight: HashSet::new(),
            wanted: HashSet::new(),
            late: HashSet::new(),
            polled: false,
            user_active: false,
            gbufs: GbufCache::default(),
            ledger: LedgerShare::default(),
            #[cfg(not(target_arch = "wasm32"))]
            worker: None,
            #[cfg(not(target_arch = "wasm32"))]
            spawned: false,
            inline: VecDeque::new(),
            rendered: 0,
            device: None,
            errors: Vec::new(),
            last_error: None,
        }
    }
}

impl Drop for ThumbService {
    fn drop(&mut self) {
        if let Some(snapshot) = &self.snapshot {
            snapshot.cancel.store(true, Ordering::Release);
        }
    }
}

impl ThumbService {
    pub fn new() -> ThumbService {
        ThumbService::default()
    }

    /// Render the next pictures on `device` (None: GPU compositing off or no GPU, the CPU
    /// renders them). A change redraws every picture on the new device.
    pub fn set_composite_device(&mut self, device: Option<Arc<dyn CompositeDevice>>) {
        let same = match (&self.device, &device) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if !same {
            // Jobs of the old device stop, and its errors are reported again on the new one
            if let Some(snapshot) = &self.snapshot {
                snapshot.cancel.store(true, Ordering::Release);
            }
            self.device = device;
            self.snapshot = None;
            self.seen = None;
            self.last_error = None;
        }
    }

    /// While the user is active, pictures wait: nothing new starts, finished ones still arrive
    pub fn set_user_active(&mut self, active: bool) {
        self.user_active = active;
    }

    /// The GPU errors of thumbnails finished since the last call
    pub fn take_errors(&mut self) -> Vec<String> {
        std::mem::take(&mut self.errors)
    }

    /// Start of a frame: forget what the last frame asked for (but what it asked for after its poll) and notice document changes
    pub fn begin_frame(&mut self, session: &Session, now: f64) {
        self.wanted = std::mem::take(&mut self.late);
        self.polled = false;
        let texture_set = session.ts();

        // Keep showing committed thumbnails until consecutive dabs and strokes finish
        if session.stroke_active() && self.snapshot.as_ref().is_some_and(|snapshot| snapshot.ts == texture_set && snapshot.mesh_id == session.mesh_id) {
            self.last_check = now;
            return;
        }

        if self.seen == Some(session.revision)
            && self.snapshot.as_ref().is_some_and(|snapshot| snapshot.ts == texture_set && snapshot.mesh_id == session.mesh_id)
        {
            return;
        }

        // Compare at the debounce pace while the document keeps changing
        if self.snapshot.is_some() && now - self.last_check < DEBOUNCE {
            return;
        }

        self.last_check = now;
        let changed_paint = self.snapshot.as_ref().and_then(|snapshot| snapshot.paint_changes(session, texture_set));
        if changed_paint.as_ref().is_some_and(PaintChanges::is_empty) {
            self.seen = Some(session.revision);
            return;
        }

        // Pending GPU compiles must stop polling once their snapshot is superseded
        if let Some(outgoing) = &self.snapshot {
            outgoing.cancel.store(true, Ordering::Release);
        }
        self.snapshot = ThumbSnapshot::new(session, texture_set, &mut self.gbufs, self.device.clone()).map(Arc::new);
        self.seen = Some(session.revision);
        let previous_generation = self.generation;
        self.generation = self.generation.wrapping_add(1);

        // Keep dispatched jobs counted until they finish, even when their snapshot is stale
        self.queue.clear();
        for job in self.inline.drain(..) {
            self.in_flight.remove(&(job.generation, job.target));
        }

        if let Some(snapshot) = &self.snapshot {
            self.cache.retain(|target, entry| {
                if entry.generation == previous_generation
                    && changed_paint.as_ref().is_some_and(|changed| !target.reads_paint(&snapshot.project, &changed.content, &changed.masks))
                {
                    entry.generation = self.generation;
                }
                snapshot.has(*target)
            });

            // Late requests still need a picture from this generation
            self.queue.extend(
                self.wanted
                    .iter()
                    .copied()
                    .filter(|target| snapshot.has(*target) && self.cache.get(target).is_none_or(|entry| entry.generation != self.generation)),
            );
        } else {
            self.cache.clear();
        }
    }

    /// Whether the displayed pictures wait for a document comparison that is still debounced.
    fn checked(&self, session: &Session) -> bool {
        self.seen == Some(session.revision)
    }

    /// The picture for `target` (call for the rows on screen only). Queues work when the
    /// picture is missing or out of date.
    pub fn get(&mut self, session: &Session, target: ThumbTarget) -> ThumbView {
        self.wanted.insert(target);
        if self.polled {
            self.late.insert(target);
        }
        let fresh = self.cache.get(&target).is_some_and(|entry| entry.generation == self.generation);
        let checked = self.checked(session);

        // A target the document no longer has would render for nothing, again each frame
        if !fresh
            && checked
            && !self.in_flight.contains(&(self.generation, target))
            && !self.queue.contains(&target)
            && self.snapshot.as_ref().is_some_and(|snapshot| snapshot.has(target))
        {
            self.queue.push_back(target);
        }

        match self.cache.get(&target) {
            Some(entry) => {
                self.ledger.touch();
                ThumbView { image: entry.image.clone(), version: entry.version, pending: !(fresh && checked) }
            }
            None => ThumbView { image: None, version: 0, pending: true },
        }
    }

    /// End of a frame: collect results, discard unrequested rows, and dispatch new work.
    /// Returns whether another frame is needed, including to display newly collected pictures.
    pub fn poll(&mut self, session: &Session) -> bool {
        self.polled = true;
        let changed = self.collect();
        self.queue.retain(|target| self.wanted.contains(target));
        if !session.stroke_active() && !self.user_active && self.checked(session) {
            self.dispatch();
        }
        self.trim();

        changed || !self.queue.is_empty() || !self.in_flight.is_empty() || !self.checked(session)
    }

    fn dispatch(&mut self) {
        let Some(snapshot) = self.snapshot.clone() else { return };

        while self.in_flight.len() < IN_FLIGHT {
            let Some(target) = self.queue.pop_front() else { break };
            let job = Job { snapshot: snapshot.clone(), generation: self.generation, target };
            self.in_flight.insert((job.generation, target));
            self.send(job);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn send(&mut self, job: Job) {
        if !self.spawned {
            self.spawned = true;
            self.worker = spawn_worker();
        }

        match &self.worker {
            Some(worker) => {
                if let Err(error) = worker.tx.send(job) {
                    // A stopped worker cannot complete any of its outstanding jobs
                    self.worker = None;
                    self.in_flight.clear();
                    self.in_flight.insert((error.0.generation, error.0.target));
                    self.inline.push_back(error.0);
                }
            }
            None => self.inline.push_back(job),
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn send(&mut self, job: Job) {
        self.inline.push_back(job);
    }

    fn collect(&mut self) -> bool {
        let mut completed = Vec::new();
        let mut changed = false;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(worker) = &self.worker {
            loop {
                match worker.rx.try_recv() {
                    Ok(result) => completed.push(result),
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        // Request another frame so wanted targets retry on the inline fallback
                        self.worker = None;
                        self.in_flight.clear();
                        changed = true;
                        break;
                    }
                }
            }
        }

        // Without a thread, bound each poll to one render, and render none while the user works
        if !self.user_active
            && let Some(job) = self.inline.pop_front()
        {
            let image = job.snapshot.render(job.target);
            completed.push(Done { generation: job.generation, target: job.target, image });
        }

        for result in completed {
            self.rendered = self.rendered.wrapping_add(1);
            self.in_flight.remove(&(result.generation, result.target));

            // A picture of an older snapshot never replaces a newer one
            if result.generation != self.generation {
                continue;
            }

            if !self.snapshot.as_ref().is_some_and(|snapshot| snapshot.has(result.target)) {
                continue;
            }

            // A GPU error is reported once and leaves the picture empty until the document changes
            let image = result.image.unwrap_or_else(|error| {
                let message = format!("The layer thumbnail failed on the GPU: {error}");
                if self.last_error.as_ref() != Some(&message) {
                    self.last_error = Some(message.clone());
                    self.errors.push(message);
                }
                None
            });
            self.versions = self.versions.wrapping_add(1);
            let entry = Entry { image: image.map(Arc::new), generation: result.generation, version: self.versions };
            self.cache.insert(result.target, entry);
            changed = true;
        }

        changed
    }

    fn trim(&mut self) {
        // The cache ledger evicts the pictures when memory gets tight; the rows in view stay
        if self.ledger.evicted() {
            let wanted = &self.wanted;
            self.cache.retain(|target, _| wanted.contains(target));
        }

        let bytes = self.cache.values().filter_map(|entry| entry.image.as_ref()).map(|image| image.rgba.len()).fold(0usize, usize::saturating_add);
        self.ledger.set_bytes(bytes);
    }

    /// Entries held (tests).
    pub fn cached(&self) -> usize {
        self.cache.len()
    }

    /// Whether `target` has a picture of the current snapshot (tests).
    pub fn is_fresh(&self, target: ThumbTarget) -> bool {
        self.cache.get(&target).is_some_and(|e| e.generation == self.generation)
    }

    /// Whether any work is queued or running (tests).
    pub fn busy(&self) -> bool {
        !self.queue.is_empty() || !self.in_flight.is_empty() || !self.inline.is_empty()
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    mod thumb_device;
    use thumb_device::ThumbDevice;

    use super::*;
    use texturecraft_core::Channel;
    use texturecraft_geom::primitives;

    fn test_session() -> crate::Result<Session> {
        Session::new_project("thumb", primitives::plane(1.0, 1), "builtin:plane", None, 128)
    }

    fn held_worker() -> (ThumbService, std::sync::mpsc::Receiver<Job>, std::sync::mpsc::Sender<Done>) {
        let (sender, jobs) = std::sync::mpsc::channel();
        let (results, receiver) = std::sync::mpsc::channel();
        let mut service = ThumbService::new();
        service.worker = Some(Worker { tx: sender, rx: receiver });
        service.spawned = true;
        (service, jobs, results)
    }

    #[test]
    fn unchanged_baked_handles_match_even_with_non_finite_samples() {
        let mut session = test_session().unwrap();
        let baked = session.doc.baked.entry(0).or_default();
        baked.resolution = 1;
        baked.maps.insert(texturecraft_core::BakedMap::Height, Arc::new(vec![f32::NAN].into()));
        let snapshot = ThumbSnapshot::new(&session, 0, &mut GbufCache::default(), None).unwrap();

        assert!(snapshot.paint_changes(&session, 0).is_some_and(|changes| changes.is_empty()), "unchanged shared data must not invalidate every frame");

        let map = session.doc.baked.get_mut(&0).unwrap().maps.get_mut(&texturecraft_core::BakedMap::Height).unwrap();
        *Arc::make_mut(map) = vec![0.5].into();

        assert!(!snapshot.paint_changes(&session, 0).is_some_and(|changes| changes.is_empty()), "a copy-on-write edit must invalidate the snapshot");
    }

    #[test]
    #[ignore]
    fn benchmark_unchanged_4k_baked_snapshot() {
        let mut session = test_session().unwrap();
        let baked = session.doc.baked.entry(0).or_default();
        baked.resolution = 4096;
        baked.maps.insert(texturecraft_core::BakedMap::Normal, Arc::new(vec![0.5; 4096 * 4096 * 3].into()));
        baked.maps.insert(texturecraft_core::BakedMap::AmbientOcclusion, Arc::new(vec![0.5; 4096 * 4096].into()));
        let snapshot = ThumbSnapshot::new(&session, 0, &mut GbufCache::default(), None).unwrap();
        let start = std::time::Instant::now();

        for _ in 0..20 {
            assert!(std::hint::black_box(&snapshot).paint_changes(std::hint::black_box(&session), 0).is_some_and(|changed| changed.is_empty()));
        }

        eprintln!("20 unchanged snapshot comparisons, 4K normal + AO (256 MiB): {:?}", start.elapsed());
    }

    /// A job dispatched for one device stops once the app switches devices, instead of keeping
    /// the worker busy with a picture nobody shows
    #[test]
    fn a_device_change_cancels_the_old_devices_jobs() {
        let session = test_session().unwrap();
        let target = ThumbTarget::Content { layer: session.selected_layer().unwrap(), channel: Channel::BaseColor };
        let (mut service, jobs, _results) = held_worker();
        service.set_composite_device(Some(Arc::new(ThumbDevice(None))));
        service.begin_frame(&session, 0.0);
        service.get(&session, target);
        service.poll(&session);
        let job = jobs.try_recv().unwrap();

        service.set_composite_device(None);
        assert!(job.snapshot.render(target).is_err(), "the old device's job stops");
    }

    #[test]
    fn panel_pictures_wait_for_consecutive_paint_strokes_to_finish() {
        let mut session = test_session().unwrap();
        let target = ThumbTarget::Content { layer: session.selected_layer().unwrap(), channel: Channel::BaseColor };
        let (mut service, jobs, _results) = held_worker();
        service.begin_frame(&session, 0.0);
        for (i, u) in [0.4, 0.6].into_iter().enumerate() {
            let time = (i + 1) as f64;
            session.begin_stroke_uv([u, 0.5].into(), 1.0).unwrap();
            service.begin_frame(&session, time);
            service.get(&session, target);
            service.poll(&session);
            assert!(jobs.try_recv().is_err(), "paint has priority over background pictures");
            session.end_stroke().unwrap();
            service.begin_frame(&session, time + DEBOUNCE / 2.0);
            service.get(&session, target);
            service.poll(&session);

            // A request queued before painting may now exist but must not be sent for the stale snapshot
            assert!(jobs.try_recv().is_err());
        }
        service.begin_frame(&session, 3.0);
        service.get(&session, target);
        service.poll(&session);

        assert!(jobs.try_recv().is_ok(), "refresh once the final stroke is committed");
    }

    #[test]
    fn painting_the_upper_layer_keeps_the_lower_picture_current() {
        let mut session = test_session().unwrap();
        let lower = ThumbTarget::Content { layer: session.selected_layer().unwrap(), channel: Channel::BaseColor };
        crate::execute(&mut session, "layer.add.paint", &serde_json::Value::Null).unwrap();
        let upper = ThumbTarget::Content { layer: session.selected_layer().unwrap(), channel: Channel::BaseColor };
        let (mut service, jobs, results) = held_worker();
        service.begin_frame(&session, 0.0);
        for target in [lower, upper] {
            service.get(&session, target);
        }
        service.poll(&session);
        for job in jobs.try_iter() {
            results.send(Done { generation: job.generation, target: job.target, image: job.snapshot.render(job.target) }).unwrap();
        }
        service.poll(&session);

        assert!(service.is_fresh(lower) && service.is_fresh(upper));

        session.begin_stroke_uv([0.5, 0.5].into(), 1.0).unwrap();
        session.end_stroke().unwrap();
        service.begin_frame(&session, 1.0);

        assert!(service.is_fresh(lower));
        assert!(!service.is_fresh(upper));
        for target in [lower, upper] {
            service.get(&session, target);
        }
        service.poll(&session);

        assert_eq!(jobs.try_iter().map(|job| job.target).collect::<Vec<_>>(), [upper]);
    }

    #[test]
    fn painting_a_fill_mask_updates_its_mask_picture_without_rerendering_the_fill() {
        let mut session = test_session().unwrap();
        crate::execute(&mut session, "layer.add.fill", &serde_json::Value::Null).unwrap();
        crate::execute(&mut session, "mask.add.white", &serde_json::Value::Null).unwrap();
        session.begin_stroke_uv([0.25, 0.25].into(), 1.0).unwrap();
        session.end_stroke().unwrap();
        crate::execute(&mut session, "tool.material", &serde_json::json!({"maskValue":0.0})).unwrap();
        let layer = session.selected_layer().unwrap();
        let snapshot = ThumbSnapshot::new(&session, 0, &mut GbufCache::default(), None).unwrap();
        session.begin_stroke_uv([0.5, 0.5].into(), 1.0).unwrap();
        session.end_stroke().unwrap();
        let changes = snapshot.paint_changes(&session, 0).unwrap();
        let reads = |target: ThumbTarget| target.reads_paint(&session.doc.project, &changes.content, &changes.masks);

        assert!(reads(ThumbTarget::Mask { layer }));
        assert!(!reads(ThumbTarget::Content { layer, channel: Channel::BaseColor }));
    }

    #[test]
    fn dropping_the_service_cancels_dispatched_previews() {
        let session = test_session().unwrap();
        let target = ThumbTarget::Content { layer: session.selected_layer().unwrap(), channel: Channel::BaseColor };
        let (mut service, jobs, _results) = held_worker();
        service.set_composite_device(Some(Arc::new(ThumbDevice(None))));
        service.begin_frame(&session, 0.0);
        service.get(&session, target);
        service.poll(&session);
        let job = jobs.try_recv().unwrap();

        drop(service);

        assert!(job.snapshot.render(target).is_err());
    }

    /// The same GPU error on a new device is reported again
    #[test]
    fn a_device_change_reports_the_same_error_again() {
        let session = test_session().unwrap();
        let target = ThumbTarget::Content { layer: session.selected_layer().unwrap(), channel: Channel::BaseColor };
        let error = GpuFailure::Device("Not enough GPU memory for a test".into());
        let (mut service, jobs, results) = held_worker();
        let mut reported = Vec::new();
        for frame in 0..2 {
            service.set_composite_device(Some(Arc::new(ThumbDevice(Some(error.clone())))));
            service.begin_frame(&session, f64::from(frame));
            service.get(&session, target);
            service.poll(&session);
            let job = jobs.try_recv().unwrap();
            results.send(Done { generation: job.generation, target, image: job.snapshot.render(target) }).unwrap();
            service.begin_frame(&session, f64::from(frame) + 0.5);
            service.get(&session, target);
            service.poll(&session);
            reported.push(service.take_errors().len());
        }
        assert_eq!(reported, [1, 1], "each device reports its error");
    }

    /// A layer thumbnail comes from the device as a square of the thumbnail size; a device error
    /// is reported once and leaves the picture empty; a refusal renders on the CPU
    #[test]
    fn layer_thumbnails_render_on_the_device_and_report_its_errors() {
        let session = test_session().unwrap();
        let target = ThumbTarget::Content { layer: session.selected_layer().unwrap(), channel: Channel::BaseColor };
        let snapshot = |device: Option<GpuFailure>| ThumbSnapshot::new(&session, 0, &mut GbufCache::default(), Some(Arc::new(ThumbDevice(device)))).unwrap();

        let image = snapshot(None).render(target).unwrap().unwrap();
        assert_eq!((image.width, image.height), (THUMB_TEXELS, THUMB_TEXELS));
        assert!(image.rgba.as_chunks::<4>().0.iter().all(|pixel| *pixel == [9, 8, 7, 6]));
        let error = "The GPU reported an error in a test".to_string();
        assert_eq!(snapshot(Some(GpuFailure::Device(error.clone()))).render(target), Err(error.clone()));
        let on_cpu = ThumbSnapshot::new(&session, 0, &mut GbufCache::default(), None).unwrap().render(target);
        assert_eq!(snapshot(Some(GpuFailure::Refused("a test refusal".into()))).render(target), on_cpu);

        let (mut service, jobs, results) = held_worker();
        service.set_composite_device(Some(Arc::new(ThumbDevice(Some(GpuFailure::Device(error))))));
        service.begin_frame(&session, 0.0);
        service.get(&session, target);
        service.poll(&session);
        let job = jobs.try_recv().unwrap();
        results.send(Done { generation: job.generation, target, image: job.snapshot.render(target) }).unwrap();
        service.begin_frame(&session, 0.1);
        service.get(&session, target);
        service.poll(&session);

        assert_eq!(service.take_errors().len(), 1);
        assert!(service.is_fresh(target) && service.get(&session, target).image.is_none(), "the failed picture is not queued again");
        assert!(jobs.try_recv().is_err());
    }

    #[test]
    fn a_target_the_document_lacks_is_not_rendered() {
        let session = test_session().unwrap();
        let removed_anchor = ThumbTarget::Stage { effect: texturecraft_core::LayerId(u64::MAX), channel: Channel::Height };
        let (mut service, jobs, _results) = held_worker();
        service.begin_frame(&session, 0.0);

        assert!(service.get(&session, removed_anchor).image.is_none());

        assert!(!service.poll(&session), "nothing is rendered, so no frame is asked for");
        assert!(jobs.try_recv().is_err());
    }

    #[test]
    fn collecting_the_last_result_requests_a_frame_to_display_it() {
        let session = test_session().unwrap();
        let target = ThumbTarget::Content { layer: session.selected_layer().unwrap(), channel: Channel::BaseColor };
        let (mut service, jobs, results) = held_worker();
        service.begin_frame(&session, 0.0);
        service.get(&session, target);

        assert!(service.poll(&session));

        let job = jobs.try_recv().unwrap();
        results.send(Done { generation: job.generation, target, image: job.snapshot.render(target) }).unwrap();

        service.begin_frame(&session, 0.1);

        assert!(service.get(&session, target).image.is_none());

        let repaint = service.poll(&session);

        assert!(service.is_fresh(target));
        assert!(repaint, "the frame drew before collecting the final thumbnail");

        service.begin_frame(&session, 0.2);

        assert!(service.get(&session, target).image.is_some());
        assert!(!service.poll(&session), "an idle cache must stop repainting");
    }

    #[test]
    fn a_picture_asked_for_after_the_poll_renders_at_the_next_one() {
        let session = test_session().unwrap();
        let target = ThumbTarget::Content { layer: session.selected_layer().unwrap(), channel: Channel::BaseColor };
        let (mut service, jobs, _results) = held_worker();
        service.begin_frame(&session, 0.0);
        service.poll(&session);
        service.get(&session, target);

        service.begin_frame(&session, 0.1);
        service.poll(&session);

        assert_eq!(jobs.try_recv().map(|job| job.target).ok(), Some(target), "the late request is dispatched, not dropped");
    }

    #[test]
    fn a_late_request_survives_replacing_its_snapshot() {
        let mut session = test_session().unwrap();
        let layer = session.selected_layer().unwrap();
        let target = ThumbTarget::Content { layer, channel: Channel::BaseColor };
        let (mut service, jobs, _results) = held_worker();
        service.begin_frame(&session, 0.0);
        service.poll(&session);
        service.get(&session, target);
        crate::execute(&mut session, "layer.rename", &serde_json::json!({"layer": layer.0, "name": "Changed"})).unwrap();

        service.begin_frame(&session, DEBOUNCE * 2.0);
        service.poll(&session);

        let job = jobs.try_recv().unwrap();

        assert_eq!(job.target, target);
        assert_eq!(job.snapshot.project.layer(layer).unwrap().name, "Changed");
    }

    #[test]
    fn a_stopped_worker_retries_visible_targets_inline() {
        let session = test_session().unwrap();
        let target = ThumbTarget::Content { layer: session.selected_layer().unwrap(), channel: Channel::BaseColor };
        let (mut service, jobs, results) = held_worker();
        service.begin_frame(&session, 0.0);
        service.get(&session, target);
        service.poll(&session);

        // Simulate a worker that stops with a dispatched request still outstanding
        drop(jobs);
        drop(results);
        for frame in 1..=4 {
            service.begin_frame(&session, f64::from(frame));
            service.get(&session, target);
            service.poll(&session);
        }

        assert!(service.get(&session, target).image.is_some());
        assert!(!service.busy());
    }

    #[test]
    fn edits_keep_worker_jobs_and_retained_snapshots_bounded() {
        let mut session = test_session().unwrap();
        let layer = session.selected_layer().unwrap();
        let target = ThumbTarget::Content { layer, channel: Channel::BaseColor };
        let (mut service, jobs, results) = held_worker();
        let mut snapshots = Vec::new();

        // Hold the worker's receiver still while repeated edits each produce a new snapshot
        for revision in 0..2_000 {
            session.doc.pixels.layer_mut(layer, Channel::BaseColor, (128, 128)).set(0, 0, &[revision, 0, 0, u16::MAX]);
            session.revision += 1;
            service.begin_frame(&session, f64::from(revision));
            snapshots.push(Arc::downgrade(service.snapshot.as_ref().unwrap()));
            service.get(&session, target);
            service.poll(&session);
        }

        let queued: Vec<_> = jobs.try_iter().collect();
        let retained = snapshots.iter().filter(|snapshot| snapshot.strong_count() > 0).count();
        let retained_pixel_bytes: usize = snapshots.iter().filter_map(std::sync::Weak::upgrade).map(|snapshot| snapshot.pixels.bytes()).sum();
        eprintln!("2,000 edits: {} queued jobs, {retained} live snapshots, {retained_pixel_bytes} retained pixel bytes", queued.len());
        assert!(queued.len() <= IN_FLIGHT, "{} queued jobs bypassed the worker limit", queued.len());
        assert!(retained <= IN_FLIGHT + 1, "{retained} document snapshots retained across edits");
        assert!(retained_pixel_bytes <= (IN_FLIGHT + 1) * texturecraft_texel::TILE_AREA * 4 * std::mem::size_of::<u16>());

        // Finishing stale work frees a slot for the newest document, without caching old results
        for job in queued {
            results.send(Done { generation: job.generation, target: job.target, image: Ok(None) }).unwrap();
        }

        assert_eq!(snapshots.iter().filter(|snapshot| snapshot.strong_count() > 0).count(), 1, "completed jobs release stale snapshots");
        assert!(service.poll(&session));
        assert!(!service.is_fresh(target));
        let latest = jobs.try_recv().unwrap();
        assert_eq!(latest.generation, service.generation);
        results.send(Done { generation: latest.generation, target, image: latest.snapshot.render(target) }).unwrap();
        drop(latest);
        assert!(service.poll(&session));
        assert!(service.is_fresh(target));

        let image = Arc::downgrade(service.cache.get(&target).unwrap().image.as_ref().unwrap());
        drop(service);

        assert!(snapshots.iter().all(|snapshot| snapshot.upgrade().is_none()), "dropping the cache releases its last snapshot");
        assert!(image.upgrade().is_none(), "dropping the cache releases the rendered image");
        assert!(jobs.try_recv().is_err());
    }
}
