//! The layer stack of one texture set: the file's layer tree (bottom → top) as TextureCraft layers with the same order,
//! nesting, names, visibility, per-channel blending, content effects, masks and geometry masks, plus the [`Verdict`] on
//! how exactly the result reproduces the original.
//!
//! - [`content`]: a layer's effect stack as its base content plus content effects.
//! - [`mask`]: a layer's mask stack.
//! - [`projection`]: fill projections; [`geometry`]: geometry masks.
//!
//! A layer whose content or mask cannot be computed is locked with the blockers' keys as reasons. A visible layer whose
//! mask is not computable is hidden: without its mask it would cover the whole set (the original's result shows what it
//! contributes). Anchors are resolved in passes, one link of a chain of anchors read through anchors per pass.

pub mod content;
pub mod geometry;
pub mod mask;
pub mod projection;

use std::collections::{BTreeMap, BTreeSet};

use texturecraft_core::{
    BlendMode, Channel, ChannelBlend, ContentsOffset, Effect, EffectKind, Fidelity, Layer, LayerId, LayerKind, LayerReport, Lock, SafetyFlag, SafetyFlagKind,
};
use texturecraft_import_reader::blockers::Blocker;
use texturecraft_import_reader::model::{LayerKind as ProjectLayerKind, MeshMapRef, ProjectEffect, ProjectLayer, ProjectTextureSet, UnhandledSetting};

use crate::blend::{Holder, ResolvedBlend};
use crate::channels::SetChannels;
use crate::options::ImportOptions;
use crate::resources::ProjectImages;
use crate::status::Status;

/// Passes over a set's anchors at most: the longest chain of anchors read through anchors, plus one.
const MAX_ANCHOR_PASSES: usize = 8;

/// What the stack builder reads besides the layers.
pub struct SetInput<'a> {
    /// The format of the project's document.
    pub format_version: u32,
    pub channels: &'a SetChannels,
    pub images: &'a ProjectImages<'a>,
    /// The set's mesh map slots, for bitmaps that name one.
    pub mesh_maps: &'a [MeshMapRef],
    /// Names of the set's mesh parts, for geometry masks.
    pub parts: &'a [String],
    pub options: &'a ImportOptions,
    /// Whether strokes are replayed (the import has a replayer and the options ask for it): painted masks and brush
    /// work become replay jobs instead of placeholders.
    pub replay: bool,
    /// The project's graphs, decompiled; `None` keeps graph uses placeholders.
    pub graphs: Option<&'a crate::graph_library::GraphLibrary>,
    /// The set's mesh parts, for polygon-fill picks and the UV mask; `None` keeps polygon fills placeholders.
    pub geometry: Option<&'a crate::polygon_fill::geometry::SetGeometry<'a>>,
    /// The set's width in texels: the side images the import draws for the set's graphs (the UV mask) have.
    pub resolution: u32,
    /// Counts the layers translated (once per layer and pass), for a progress display; `None` counts nothing.
    pub layers_done: Option<&'a std::sync::atomic::AtomicUsize>,
    /// Draws text sources; `None` keeps them placeholders.
    pub text: Option<&'a dyn crate::text_source::TextRenderer>,
}

/// One anchor of the set: the effect id it became, whether it sits in a mask, and how exactly what it holds is
/// computable.
#[derive(Debug, Clone, PartialEq)]
pub struct AnchorInfo {
    pub id: LayerId,
    pub in_mask: bool,
    pub status: Status,
}

/// Every anchor of a set by uid.
pub type Anchors = BTreeMap<u64, AnchorInfo>;

/// The graphs brushes painting a compiled graph paint: what a fill of the source runs in this set (its graph uses).
pub struct LayerSources<'a> {
    pub input: &'a SetInput<'a>,
    pub anchors: &'a Anchors,
}

impl crate::replay::SourceGraphs for LayerSources<'_> {
    fn content(
        &self,
        source: &texturecraft_import_reader::model::ProceduralSource,
        channels: &[Channel],
    ) -> Result<Vec<(Channel, texturecraft_core::GraphRef)>, Blocker> {
        match crate::graph_uses::fill_sources(self.input, self.anchors, source, channels) {
            Ok(fill) => Ok(fill
                .sources
                .into_iter()
                .filter_map(|(c, s)| match s {
                    texturecraft_core::Source::Graph(g) => Some((c, *g)),
                    _ => None,
                })
                .collect()),
            Err(placeholder) => Err(graph_blocker(source, &placeholder.status)),
        }
    }

    fn mask(&self, source: &texturecraft_import_reader::model::ProceduralSource) -> Result<texturecraft_core::GraphRef, Blocker> {
        let used = crate::graph_uses::brush_mask(self.input, self.anchors, source);
        match used.effect {
            EffectKind::Graph { graph, .. } => Ok(graph),
            _ => Err(graph_blocker(source, &used.status)),
        }
    }

    fn format_version(&self) -> u32 {
        self.input.format_version
    }
}

/// Why a brush's graph `source` cannot run: the first of `status`'s blockers.
fn graph_blocker(source: &texturecraft_import_reader::model::ProceduralSource, status: &Status) -> Blocker {
    let name = source.procedural.as_ref().map_or("?", |p| p.name());
    status.blockers().first().cloned().unwrap_or_else(|| Blocker::graph(name, format!("brush paints \"{name}\": the graph does not run")))
}

/// How exact each declared channel is over the visible, contributing layers, and what else the safety net needs.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Verdict {
    pub channels: BTreeMap<Channel, Status>,
    /// Visible layers hidden because their mask is not computable: id, path and why.
    pub mask_failures: Vec<(LayerId, String, Vec<String>)>,
    pub layer_count: usize,
    /// The set's own settings that may change pixels.
    pub set_settings: Status,
}

impl Verdict {
    pub(crate) fn contribute(&mut self, channel: Channel, status: &Status) {
        self.channels.entry(channel).or_default().and(status);
    }

    /// True if every channel is exact.
    pub fn all_exact(&self) -> bool {
        self.channels.values().all(Status::is_exact) && self.set_settings.is_exact()
    }

    /// True if every channel is computable (exact or approximated).
    pub fn all_computable(&self) -> bool {
        self.channels.values().all(Status::is_computable)
    }
}

/// The imported layers of one set.
#[derive(Debug, Clone, Default)]
pub struct ImportedStack {
    /// Every layer, children of folders included.
    pub layers: Vec<Layer>,
    /// Top-level layers, bottom → top.
    pub roots: Vec<LayerId>,
    pub reports: BTreeMap<LayerId, LayerReport>,
    pub verdict: Verdict,
    /// The next free id after the stack's.
    pub next_id: u64,
    /// Compiled graphs the stack uses (each one a placeholder for now).
    pub graphs: BTreeSet<String>,
    pub anchors: Anchors,
    /// Strokes to replay into the stack's paint layers and paint effects.
    pub jobs: Vec<crate::replay::ReplayJob>,
    /// Polygon fills to lay into the stack's mask paint effects.
    pub fills: Vec<crate::polygon_fill::FillJob>,
}

/// Hands out layer and effect ids.
#[derive(Debug, Clone, Copy)]
pub struct Ids {
    next: u64,
}

impl Ids {
    pub fn new(next: u64) -> Ids {
        Ids { next }
    }

    pub fn alloc(&mut self) -> LayerId {
        let id = LayerId(self.next);
        self.next = self.next.saturating_add(1);
        id
    }

    pub fn next(&self) -> u64 {
        self.next
    }
}

/// Imports `set`'s layers with ids from `first_id` on.
pub fn import(set: &ProjectTextureSet, input: &SetInput, first_id: u64) -> ImportedStack {
    let mut ids = Ids::new(first_id);
    let mut anchors = Anchors::new();
    collect_anchors(&set.layers, &mut ids, &mut anchors);
    let start = ids;
    let mut stack = Builder::new(input, &anchors, start).build(&set.layers);
    for _ in 1..MAX_ANCHOR_PASSES {
        if stack.anchors == anchors {
            break;
        }
        anchors = stack.anchors.clone();
        stack = Builder::new(input, &anchors, start).build(&set.layers);
    }
    for s in set.unhandled.iter().filter(|s| s.may_change_pixels()) {
        stack.verdict.set_settings.and(&Status::approximated(s.reason()));
    }
    hold_switched_off_anchor_channels(&mut stack);
    stack
}

/// A layer holding an anchor point that another layer reads keeps what it lays on the channels it switches off (blend
/// Disable) in that anchor: in the original the anchor records them, while TextureCraft's anchor records the stack,
/// which a switched-off channel does not reach. A fur setup paints its data into such a layer and fills above read it
/// through the anchor (measured on one: roughness 112.6 -> 7.6 mean, in 8-bit steps, against the stored result).
///
/// Such a layer goes into a folder of its own, under the same name, that switches those channels off and passes the
/// others through; inside it the layer lays them Normal, so its anchor records them over the stack below and the stack
/// outside the folder stays as it was.
fn hold_switched_off_anchor_channels(stack: &mut ImportedStack) {
    let read = |stack: &ImportedStack, anchor: LayerId| {
        stack.layers.iter().any(|l| {
            let effects = l.content_effects.iter().chain(l.mask.iter().flat_map(|m| &m.effects));
            effects.clone().any(|e| e.kind.reads(Some(anchor)))
                || matches!(&l.kind, LayerKind::Fill(fill) if fill.sources.values().any(|s| s.reads_anchor(Some(anchor))))
        })
    };
    let holders: Vec<LayerId> = stack
        .layers
        .iter()
        .filter(|l| !l.is_group() && l.channels.values().any(|b| b.mode == BlendMode::Disable))
        .filter(|l| l.content_effects.iter().any(|e| matches!(e.kind, EffectKind::Anchor) && read(stack, e.id)))
        .map(|l| l.id)
        .collect();
    for id in holders {
        let mut ids = Ids::new(stack.next_id);
        let folder_id = ids.alloc();
        stack.next_id = ids.next();
        let Some(layer) = stack.layers.iter_mut().find(|l| l.id == id) else { continue };
        let mut folder = Layer::new(
            folder_id,
            layer.name.clone(),
            LayerKind::Group { children: vec![id], collapsed: false, contents: ContentsOffset::NONE, randomized: Vec::new() },
            &[],
        );
        for (channel, blend) in &mut layer.channels {
            let outside = if blend.mode == BlendMode::Disable {
                blend.mode = BlendMode::Normal;
                BlendMode::Disable
            } else {
                BlendMode::Passthrough
            };
            folder.channels.insert(*channel, ChannelBlend { mode: outside, opacity: 1.0 });
        }
        for children in stack.layers.iter_mut().filter_map(|l| match &mut l.kind {
            LayerKind::Group { children, .. } => Some(children),
            _ => None,
        }) {
            children.iter_mut().filter(|c| **c == id).for_each(|c| *c = folder_id);
        }
        stack.roots.iter_mut().filter(|c| **c == id).for_each(|c| *c = folder_id);
        if let Some(report) = stack.reports.get(&id).cloned() {
            stack.reports.insert(folder_id, LayerReport { flags: Vec::new(), ..report });
        }
        stack.layers.push(folder);
    }
}

/// The uids of the anchors in a layer's content, nested effect groups too.
pub fn content_anchor_uids(list: &[ProjectEffect]) -> BTreeSet<u64> {
    let mut uids = BTreeSet::new();
    for e in list {
        match e {
            ProjectEffect::Anchor(h) => uids.extend(h.uid),
            ProjectEffect::Group(g) => uids.extend(content_anchor_uids(&g.effects)),
            _ => {}
        }
    }
    uids
}

/// Gives every anchor of the tree (content and masks, nested effect groups too) an effect id; anchors start exact.
fn collect_anchors(layers: &[ProjectLayer], ids: &mut Ids, anchors: &mut Anchors) {
    fn effects(list: &[ProjectEffect], in_mask: bool, ids: &mut Ids, anchors: &mut Anchors) {
        for e in list {
            match e {
                ProjectEffect::Anchor(h) => {
                    if let Some(uid) = h.uid
                        && !anchors.contains_key(&uid)
                    {
                        anchors.insert(uid, AnchorInfo { id: ids.alloc(), in_mask, status: Status::Exact });
                    }
                }
                ProjectEffect::Group(g) => effects(&g.effects, in_mask, ids, anchors),
                _ => {}
            }
        }
    }
    for l in layers {
        effects(&l.content, false, ids, anchors);
        if let Some(m) = &l.mask {
            effects(&m.effects, true, ids, anchors);
        }
        collect_anchors(l.children(), ids, anchors);
    }
}

/// What a folder passes down to its children.
#[derive(Clone)]
struct Context {
    visible: bool,
    path: String,
    /// Per channel the status of the folders' blending and masks above (`None`: a folder switches the channel off).
    channels: BTreeMap<Channel, Option<Status>>,
    /// Unhandled settings of the folders above that may change pixels.
    settings: Status,
}

struct Builder<'a> {
    input: &'a SetInput<'a>,
    anchors: &'a Anchors,
    ids: Ids,
    out: ImportedStack,
}

impl<'a> Builder<'a> {
    fn new(input: &'a SetInput<'a>, anchors: &'a Anchors, ids: Ids) -> Builder<'a> {
        let mut out = ImportedStack { anchors: anchors.clone(), ..ImportedStack::default() };
        for c in input.channels.all() {
            out.verdict.channels.insert(c, Status::Exact);
        }
        Builder { input, anchors, ids, out }
    }

    fn build(mut self, layers: &[ProjectLayer]) -> ImportedStack {
        let top = Context {
            visible: true,
            path: String::new(),
            channels: self.input.channels.all().map(|c| (c, Some(Status::Exact))).collect(),
            settings: Status::Exact,
        };
        self.out.roots = layers.iter().map(|l| self.layer(l, &top)).collect();
        self.out.next_id = self.ids.next();
        self.out
    }

    fn blend(&self, l: &ProjectLayer, channel: Channel) -> ResolvedBlend {
        ResolvedBlend::of(&l.blending, self.input.channels.project_channel(channel), Holder::Layer)
    }

    fn layer(&mut self, l: &ProjectLayer, ctx: &Context) -> LayerId {
        self.out.verdict.layer_count += 1;
        if let Some(done) = self.input.layers_done {
            done.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let id = self.ids.alloc();
        let path = if ctx.path.is_empty() { l.name.clone() } else { format!("{} / {}", ctx.path, l.name) };
        let visible = ctx.visible && l.visible;
        let mut flags = Vec::new();
        // Imported sets are classic (one UV tile).
        let (geometry_mask, geometry_status) = geometry::map(l.geometry.as_ref(), self.input.parts, &[]);
        let mut mask = mask::MaskBuilder::new(self.input, self.anchors, &mut self.ids).at(&path).owning(content_anchor_uids(&l.content)).build(l.mask.as_ref());
        self.out.jobs.append(&mut mask.jobs);
        self.out.fills.append(&mut mask.fills);
        for (anchor, status) in &mask.anchor_status {
            if let Some(a) = self.out.anchors.get_mut(anchor) {
                a.status = status.clone();
            }
        }
        mask.status.and(&geometry_status);
        let mut note = mask.status.clone();
        let own_settings = settings_status(l);
        note.and(&own_settings);
        let mut settings = ctx.settings.clone();
        settings.and(&own_settings);
        for s in unhandled_of(l) {
            flags.push(SafetyFlag::new(SafetyFlagKind::UnhandledSetting, s.key(), s.reason()));
        }
        let mut layer = Layer::new(id, l.name.clone(), LayerKind::Paint, &[]);
        layer.visible = l.visible;
        match &l.kind {
            // A folder with no layers in it composites nothing but its own content effects, over nothing, as a layer
            // with those effects does: it is mapped as one.
            ProjectLayerKind::Group(children) if !(children.is_empty() && !l.content.is_empty()) => {
                let mut inner = Context { visible, path: path.clone(), channels: BTreeMap::new(), settings: settings.clone() };
                for c in self.input.channels.all() {
                    let blend = self.blend(l, c);
                    layer.channels.insert(c, texturecraft_core::ChannelBlend { mode: blend.mode(), opacity: blend.opacity });
                    if blend.contributes() {
                        note.and(&blend.status());
                    }
                    let mut status = ctx.channels.get(&c).cloned().flatten();
                    if let Some(s) = status.as_mut() {
                        s.and(&mask.status);
                        s.and(&self.blend_status(&blend, &mut flags));
                    }
                    inner.channels.insert(c, status.filter(|_| blend.contributes()));
                }
                let mut kids: Vec<LayerId> = children.iter().map(|c| self.layer(c, &inner)).collect();
                if !l.content.is_empty() {
                    kids.push(self.folder_effects_layer(l, &inner));
                }
                layer.kind = LayerKind::Group { children: kids, collapsed: false, contents: ContentsOffset::NONE, randomized: Vec::new() };
            }
            kind => {
                let mut mapped = content::ContentMapper::new(self.input, self.anchors, &mut self.ids).map(l, id, &path);
                self.out.jobs.append(&mut mapped.jobs);
                self.out.fills.append(&mut mapped.fills);
                self.out.graphs.extend(mapped.graphs.iter().cloned());
                for (anchor, status) in &mapped.anchor_status {
                    if let Some(a) = self.out.anchors.get_mut(anchor) {
                        a.status = status.clone();
                    }
                }
                let unknown = match kind {
                    ProjectLayerKind::Other(class) => Status::not_computable(Blocker::class(class, format!("unknown layer class {class}"))),
                    _ => Status::Exact,
                };
                note.and(&unknown);
                for (c, s) in &mapped.written {
                    note.and(s);
                    let blend = self.blend(l, *c);
                    if blend.contributes() {
                        note.and(&blend.status());
                    }
                    layer.channels.insert(*c, texturecraft_core::ChannelBlend { mode: blend.mode(), opacity: blend.opacity });
                    let Some(Some(inherited)) = ctx.channels.get(c).filter(|_| visible && blend.contributes()) else { continue };
                    let mut status = s.clone();
                    status.and(inherited);
                    status.and(&mask.status);
                    status.and(&unknown);
                    status.and(&settings);
                    status.and(&self.blend_status(&blend, &mut flags));
                    self.out.verdict.contribute(*c, &status);
                }
                layer.kind = mapped.kind;
                layer.content_effects = mapped.effects;
            }
        }
        self.out.graphs.extend(mask.graphs.iter().cloned());
        layer.mask = mask.mask;
        layer.geometry_mask = geometry_mask;
        if !note.is_computable() {
            layer.lock = Some(Lock::import(note.lock_reasons()));
            for b in note.blockers() {
                let kind = if mask.status.blockers().iter().any(|m| m.key == b.key) {
                    SafetyFlagKind::MaskNotComputable
                } else {
                    SafetyFlagKind::ContentNotComputable
                };
                flags.push(SafetyFlag::new(kind, b.key.to_string(), b.text.clone()));
            }
        }
        if l.visible && !mask.status.is_computable() {
            layer.visible = false;
            self.out.verdict.mask_failures.push((id, path.clone(), mask.status.reasons()));
        }
        let fidelity = match &note {
            Status::Exact => Fidelity::Exact,
            Status::Approximated(_) => Fidelity::Approximated,
            Status::NotComputable(_) => Fidelity::Baked,
        };
        self.out.reports.insert(id, LayerReport { role: texturecraft_core::LayerRole::Imported, fidelity, path, flags });
        self.out.layers.push(layer);
        id
    }

    /// A layer for the top of folder `l` holding the effects on it, which work on what the folder's layers composite: `l`'s
    /// content mapped as an empty folder's, blending every channel it writes `Passthrough`, so that it starts from what
    /// is below it in the folder (in a pass-through folder, the stack below the folder too, as the folder's layers do).
    /// Not a layer of the original: not counted.
    fn folder_effects_layer(&mut self, l: &ProjectLayer, inner: &Context) -> LayerId {
        let effects = ProjectLayer {
            uid: None,
            name: format!("{} (folder effects)", l.name),
            kind: ProjectLayerKind::Group(Vec::new()),
            visible: true,
            blending: Vec::new(),
            mask: None,
            geometry: None,
            content: l.content.clone(),
            unhandled: Vec::new(),
        };
        let id = self.layer(&effects, inner);
        self.out.verdict.layer_count -= 1;
        if let Some(done) = self.input.layers_done {
            done.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(layer) = self.out.layers.iter_mut().rev().find(|x| x.id == id) {
            for blend in layer.channels.values_mut() {
                blend.mode = BlendMode::Passthrough;
            }
        }
        id
    }

    /// The blend's status; a guessed mode is flagged on the layer.
    fn blend_status(&self, blend: &ResolvedBlend, flags: &mut Vec<SafetyFlag>) -> Status {
        let status = blend.status();
        if blend.mapping.confidence == crate::blend::Confidence::Guessed {
            let text = status.reasons().join("; ");
            if !flags.iter().any(|f| f.text == text) {
                flags.push(SafetyFlag::new(SafetyFlagKind::Guessed, format!("blend:{}", blend.project_mode.raw()), text));
            }
        }
        status
    }
}

/// The unhandled settings of a layer that may change pixels: its own, its enabled content effects' (nested groups
/// too) and its mask effects' while the mask is on.
fn unhandled_of(l: &ProjectLayer) -> Vec<&UnhandledSetting> {
    fn effects<'e>(list: &'e [ProjectEffect], out: &mut Vec<&'e UnhandledSetting>) {
        for e in list.iter().filter(|e| e.is_enabled()) {
            if let Some(h) = e.header() {
                out.extend(h.unhandled.iter().filter(|s| s.may_change_pixels() && concerns(e, s)));
            }
            if let ProjectEffect::Group(g) = e {
                effects(&g.effects, out);
            }
        }
    }
    let mut out: Vec<&UnhandledSetting> = l.unhandled.iter().filter(|s| s.may_change_pixels()).collect();
    effects(&l.content, &mut out);
    if let Some(m) = l.mask.as_ref().filter(|m| m.enabled) {
        effects(&m.effects, &mut out);
    }
    out
}

/// Whether a setting found on `effect` can change what it computes: the stencil's post blending only with a stencil.
fn concerns(effect: &ProjectEffect, setting: &UnhandledSetting) -> bool {
    match (effect, setting.field.as_ref()) {
        (ProjectEffect::Paint(p), "stencilPostBlending") => p.stencil.is_some(),
        _ => true,
    }
}

/// Approximated with one reason per unhandled setting of the layer that may change pixels.
fn settings_status(l: &ProjectLayer) -> Status {
    let mut out = Status::Exact;
    for s in unhandled_of(l) {
        out.and(&Status::approximated(s.reason()));
    }
    out
}

/// An effect named after its label in the file, or its kind.
pub fn effect(id: LayerId, label: &str, kind: EffectKind, visible: bool) -> Effect {
    let mut e = Effect::new(id, kind);
    if !label.is_empty() {
        e.name = label.to_string();
    }
    e.visible = visible;
    e
}

#[cfg(test)]
mod tests;
