//! Stroke records: the brush work behind the pixels of a paint layer, a content paint effect or a mask paint effect,
//! kept so that the strokes can be laid again (replayed, re-projected, painted at another resolution) instead of
//! existing only as pixels.
//!
//! A [`StrokeRecord`] holds what TextureCraft's brush needs to lay the strokes again: per paint effect laid into the
//! target ([`StrokeStep`]) the pen's strokes as recorded (points, pressure, camera, seed, symmetry), the brush in
//! neutral quantities with its tip, the values painted and how. The pixels stay what is shown; a record never changes
//! them by itself.
//!
//! Records are saved next to the pixels they belong to (one `strokes/<id>.bin` entry per record in the project file),
//! keyed by the id that keys the pixels: a paint layer's id, a content paint effect's id or a mask paint effect's id.
//! A record that cannot be read (damaged, or written by a newer version) is kept as its bytes ([`StoredStrokes`]) and
//! written back unchanged, so opening and saving a project never loses one.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::{Channel, GraphRef, GraphValue};

/// Version of the record layout written by this build: its tip and stencil images are kept once per project, apart
/// from the records, which name them ([`StrokeRecord::images`]), and each step's brush size space follows the record
/// ([`StrokeBrush::size_space`]). Version 2 had no size spaces (every brush's size in the mesh's units) and version 1
/// also held every image inside the record; both are still read ([`STROKE_RECORD_VERSION_MESH_SIZES`],
/// [`STROKE_RECORD_VERSION_INLINE`]). Records of other versions stay [`StoredStrokes::Unreadable`].
pub const STROKE_RECORD_VERSION: u32 = 3;
/// The older record layout without size spaces, its images apart.
pub const STROKE_RECORD_VERSION_MESH_SIZES: u32 = 2;
/// The oldest record layout, without size spaces, every image inside the record.
pub const STROKE_RECORD_VERSION_INLINE: u32 = 1;

/// A stroke record as it sits in a document: read, or kept as the bytes that could not be read.
#[derive(Debug, Clone, PartialEq)]
pub enum StoredStrokes {
    Record(Arc<StrokeRecord>),
    Unreadable(UnreadableStrokes),
}

impl StoredStrokes {
    /// The record, if it could be read.
    pub fn record(&self) -> Option<&StrokeRecord> {
        match self {
            StoredStrokes::Record(r) => Some(r),
            StoredStrokes::Unreadable(_) => None,
        }
    }
}

impl From<StrokeRecord> for StoredStrokes {
    fn from(r: StrokeRecord) -> StoredStrokes {
        StoredStrokes::Record(Arc::new(r))
    }
}

/// A record that could not be read, with why. Its bytes are written back as they were.
#[derive(Debug, Clone, PartialEq)]
pub struct UnreadableStrokes {
    pub bytes: Arc<Vec<u8>>,
    pub reason: String,
    /// A newer record can name any image in the archive. Keep one shared table while such records remain.
    pub images: Arc<std::collections::HashMap<String, Arc<[f32]>>>,
}

/// The strokes laid into one target, in the order they were painted.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct StrokeRecord {
    pub target: StrokeTarget,
    /// What the strokes stand for, for labels (the layer's path and the effect).
    pub label: String,
    /// The paint effects laid into the target, bottom first.
    pub steps: Vec<StrokeStep>,
}

impl StrokeRecord {
    /// Strokes over every step, path strokes included.
    pub fn stroke_count(&self) -> usize {
        self.steps.iter().map(|s| s.strokes.len() + s.paths.len()).sum()
    }

    /// The record's grey images (tips, cycle stamps, stencils), in a fixed order: step by step the tip, the cycle's
    /// stamps, the stencil, the projection image.
    pub fn images(&self) -> Vec<&Arc<[f32]>> {
        let mut out = Vec::new();
        for s in &self.steps {
            out.extend(s.brush.tip.values());
            out.extend(s.brush.cycle.iter().filter_map(StrokeTip::values));
            out.extend(s.stencil.iter().chain(&s.projection).filter_map(|st| st.image.values()));
        }
        out
    }

    /// [`StrokeRecord::images`], to change.
    pub fn images_mut(&mut self) -> Vec<&mut Arc<[f32]>> {
        let mut out = Vec::new();
        for s in &mut self.steps {
            out.extend(s.brush.tip.values_mut());
            out.extend(s.brush.cycle.iter_mut().filter_map(StrokeTip::values_mut));
            out.extend(s.stencil.iter_mut().chain(&mut s.projection).filter_map(|st| st.image.values_mut()));
        }
        out
    }

    /// The graphs the record's steps paint, for keeping their texts with the record.
    pub fn graphs(&self) -> impl Iterator<Item = &GraphRef> {
        self.steps.iter().flat_map(|s| s.sources.iter().map(|(_, src, _)| src).chain(&s.mask_source)).filter_map(|s| match s {
            StrokeSource::Graph(g) => Some(&g.graph),
            StrokeSource::NotKept(_) => None,
        })
    }
}

/// Whose pixels a record's strokes paint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum StrokeTarget {
    /// A paint layer's or content paint effect's channels.
    #[default]
    Content,
    /// A mask paint effect's grey value and coverage.
    Mask,
}

/// How a step lays its strokes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StrokeMode {
    /// Lays the step's values "over" what is there.
    Paint,
    /// Lowers the coverage of what is there.
    Erase,
    /// Moves what the record's earlier steps laid along the strokes.
    Smudge,
}

/// One paint effect: its strokes and the brush and values they were laid with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrokeStep {
    pub mode: StrokeMode,
    /// Content targets: value per channel (linear) and the channel's own opacity.
    pub values: Vec<(Channel, [f32; 3], f32)>,
    /// Content targets painted with a graph or an image instead of a value, with the channel's own opacity.
    pub sources: Vec<(Channel, StrokeSource, f32)>,
    /// Mask targets: the grey value laid.
    pub mask_value: f32,
    /// Mask targets painted with a graph's grey output instead of `mask_value`.
    pub mask_source: Option<StrokeSource>,
    /// The effect's opacity: each stroke lays `opacity × coverage`.
    pub opacity: f32,
    pub brush: StrokeBrush,
    pub stencil: Option<StrokeStencil>,
    /// Projection painting on masks: the grey laid is this image's where the texel lies on the stroke's view.
    pub projection: Option<StrokeStencil>,
    /// Projection painting on content: where each channel's source is read on the stroke's view (column by column,
    /// from the view's normalised device coordinates to the image's).
    pub placed: Option<[f32; 9]>,
    pub strokes: Vec<RecordedStroke>,
    /// Path strokes (curves on the mesh), laid after `strokes`.
    pub paths: Vec<PathStroke>,
    /// A ribbon brush: the tip laid along each path as a band.
    pub ribbon: Option<StrokeRibbon>,
    /// A particle brush: each stroke lays the dabs of a particle simulation spawned along it (from the stroke's seed)
    /// instead of its own.
    pub particles: Option<StrokeParticles>,
}

/// A particle brush's simulation settings, as TextureCraft's particle simulation takes them. Lengths mesh units, times
/// seconds, angles radians.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StrokeParticles {
    pub per_point: f32,
    pub per_length: f32,
    pub budget: f32,
    pub speed: f32,
    pub speed_rand: f32,
    pub life: f32,
    pub life_rand: f32,
    pub gravity: f32,
    pub friction: f32,
    pub wander: f32,
    pub curl: f32,
    pub fan: f32,
    pub heading: f32,
    pub away: bool,
    pub kink_time: f32,
    pub kink_angle: f32,
    pub kink_branches: f32,
    pub kink_speed: f32,
    pub stop_speed: f32,
    pub view_bias: f32,
    pub spread: f32,
    pub scatter: f32,
    pub fade_size: f32,
    pub fade_size_rand: f32,
    pub fade_flow: f32,
    pub fade_flow_rand: f32,
    pub size: f32,
    pub flow: f32,
    pub step: f32,
    /// `speed` is still in the units of the mesh file the source project imported (the import converts it before it
    /// records, so its records hold `false`).
    pub file_units: bool,
}

/// What a brush paints per texel instead of a uniform value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum StrokeSource {
    /// A graph, rendered before the strokes are laid. Its text is kept in the project like a layer's graph.
    Graph(#[serde(with = "graph_text")] Box<StrokeGraph>),
    /// A source the record does not keep (says which); the step cannot be laid again from the record.
    NotKept(String),
}

/// A graph a brush paints.
#[derive(Debug, Clone, PartialEq)]
pub struct StrokeGraph {
    pub graph: GraphRef,
    /// The dabs of a stroke take turns with several renders of the graph; `None`: every dab lays the same one.
    pub cycle: Option<StampCycle>,
    /// The grey a mask is painted with; `None`: the graph paints a channel, which reads the output as a fill's does.
    pub grey: Option<MaskGrey>,
}

/// What a graph's colour is worth in a mask a brush paints it into.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MaskGrey {
    /// The mean of its red, green and blue as the graph gives them.
    Mean,
    /// Their mean in linear light.
    LightMean,
}

impl MaskGrey {
    /// What a document of format `version` paints with a graph's output, `colour`: a material's colour. Measured: a colour
    /// is laid as it is in documents of formats 56 and 67 and in linear light in one of format 81. Between them, from
    /// format 76 at the latest (68 not yet), documents say how the colours of their sources are managed.
    pub fn for_document_format(version: u32, colour: bool) -> MaskGrey {
        if colour && version >= 76 { MaskGrey::LightMean } else { MaskGrey::Mean }
    }
}

/// How a graph's renders change from dab to dab.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StampCycle {
    /// The renders the dabs go through, over and over.
    pub count: u32,
    /// Render `i` has `i` as the graph's `stampIndex` and the count as its `stampCycleCount`.
    pub numbered: bool,
    /// Render `i` has `i` as the graph's random seed.
    pub seeded: bool,
    /// A stroke starts at a render drawn from its seed (else at the first).
    pub drawn_start: bool,
}

impl StampCycle {
    /// A graph's parameter for a stamp's place in its cycle.
    pub const INDEX: &str = "stampIndex";
    /// A graph's parameter for the length of the cycle.
    pub const COUNT: &str = "stampCycleCount";
}

impl From<GraphRef> for StrokeGraph {
    fn from(graph: GraphRef) -> StrokeGraph {
        StrokeGraph { graph, cycle: None, grey: None }
    }
}

impl StrokeGraph {
    /// The graphs to render for the dabs, in the order the dabs take them.
    pub fn stamps(&self) -> Vec<GraphRef> {
        let Some(cycle) = self.cycle else { return vec![self.graph.clone()] };
        let stamp = |i: u32| {
            let mut stamp = self.graph.clone();
            if cycle.numbered {
                stamp.params.insert(StampCycle::INDEX.to_string(), GraphValue::Int(i as i32));
                stamp.params.insert(StampCycle::COUNT.to_string(), GraphValue::Int(cycle.count as i32));
            }
            if cycle.seeded {
                stamp.seed = i;
            }
            stamp
        };
        (0..cycle.count.max(1)).map(stamp).collect()
    }
}

/// What a brush's size is measured in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum StrokeSizeSpace {
    /// The mesh's units.
    #[default]
    Object,
    /// A share of the view's height: the dab on the surface grows with its distance from the eye.
    Viewport,
    /// UV units.
    Texture,
}

/// The brush of a step in neutral quantities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrokeBrush {
    /// Dab radius in the mesh's units, or in the view's or the texture's (`size_space`).
    pub radius: f32,
    /// Kept after the record in the project file (version 3), not in its layout: a record of version 2 reads as it is,
    /// every size in the mesh's units.
    #[serde(skip)]
    pub size_space: StrokeSizeSpace,
    /// Distance between dabs as a share of the diameter.
    pub spacing: f32,
    pub flow: f32,
    /// Lowest share of the size under pressure 0 (`None`: pressure does not change it).
    pub size_pressure: Option<f32>,
    /// The same for flow.
    pub flow_pressure: Option<f32>,
    /// Size and flow jitter, 0..1.
    pub size_jitter: f32,
    pub flow_jitter: f32,
    /// Position jitter in diameters, along both of the view's axes (`position_both`) or across the stroke; drawn from
    /// a normal distribution (`position_normal`) or evenly.
    pub position_jitter: f32,
    pub position_both: bool,
    pub position_normal: bool,
    /// The tip's turn, radians, clockwise on the screen; and its jitter, radians either way.
    pub rotation: f32,
    pub rotation_jitter: f32,
    /// The tip also turns with the stroke.
    pub follow: bool,
    pub alignment: StrokeTipAlignment,
    /// Culling: share of a half turn from the dab's normal past which texels are not reached. `None`: no culling.
    pub culling: Option<f32>,
    pub tip: StrokeTip,
    /// A cycle of stamps laid dab by dab instead of `tip`; empty: every dab lays `tip`.
    pub cycle: Vec<StrokeTip>,
    /// The cycle starts at a stamp drawn from the stroke's seed (else at the first).
    pub cycle_drawn_start: bool,
    /// A path brush's up direction (mesh space). `None`: the tip lies along the path.
    pub up: Option<[f32; 3]>,
}

/// How a tip that is not round lies on the surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StrokeTipAlignment {
    /// On the dab's tangent plane, the view's right as its x.
    Tangent,
    /// Facing the view.
    Camera,
    /// Along the texture's axes.
    Uv,
}

/// A brush tip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum StrokeTip {
    /// The round tip: full inside `hardness` of the radius, then a smoothstep to 0 at the rim.
    Round { hardness: f32 },
    /// A grey image stretched over the dab's square (rows top first, `width × height` values 0..1). Shared: the brushes
    /// and stamps laying one tip hold one copy.
    Image {
        width: u32,
        height: u32,
        #[serde(with = "shared_values")]
        values: Arc<[f32]>,
    },
}

impl StrokeTip {
    pub fn values(&self) -> Option<&Arc<[f32]>> {
        match self {
            StrokeTip::Image { values, .. } => Some(values),
            StrokeTip::Round { .. } => None,
        }
    }

    pub fn values_mut(&mut self) -> Option<&mut Arc<[f32]>> {
        match self {
            StrokeTip::Image { values, .. } => Some(values),
            StrokeTip::Round { .. } => None,
        }
    }
}

/// A grey image a step's strokes go through, placed on the stroke's view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrokeStencil {
    pub image: StencilValues,
    /// Column by column, from the view's normalised device coordinates (y up) to the image's (0..1, y up).
    pub matrix: [f32; 9],
}

/// A stencil's grey image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum StencilValues {
    /// One value everywhere.
    Uniform(f32),
    /// Rows top first, `width × height` values 0..1; nothing outside it.
    Image {
        width: u32,
        height: u32,
        #[serde(with = "shared_values")]
        values: Arc<[f32]>,
    },
}

impl StencilValues {
    pub fn values(&self) -> Option<&Arc<[f32]>> {
        match self {
            StencilValues::Image { values, .. } => Some(values),
            StencilValues::Uniform(_) => None,
        }
    }

    pub fn values_mut(&mut self) -> Option<&mut Arc<[f32]>> {
        match self {
            StencilValues::Image { values, .. } => Some(values),
            StencilValues::Uniform(_) => None,
        }
    }
}

/// Where a stroke was painted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum StrokeSpace {
    /// The 3D view through the stroke's camera: view and projection matrices, column-major, in the mesh's space.
    Mesh { view: [f32; 16], projection: [f32; 16] },
    /// The 2D view: points are texture coordinates.
    Uv,
}

/// One point of a stroke's path.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StrokePoint {
    /// Normalised device coordinates (−1..1, y up) in the 3D view; texture coordinates in the 2D view.
    pub position: [f32; 2],
    /// Pen pressure 0..1 (1 for a mouse).
    pub pressure: f32,
}

/// One stroke as the pen made it: pen down, the points, pen up.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordedStroke {
    pub space: StrokeSpace,
    pub points: Vec<StrokePoint>,
    /// Seed of the brush's random variation, so the same dabs are laid again.
    pub seed: u32,
    /// The lazy mouse's string as a share of the view's height (0: off).
    pub lazy: f32,
    /// Symmetry: `copies` further copies, each `copy_matrix` (column-major, mesh space) applied once more.
    pub copies: u32,
    pub copy_matrix: [f32; 16],
}

/// One cubic piece of a path stroke (mesh space), with the surface normal and the anchors' size at its ends.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PathPiece {
    pub points: [[f32; 3]; 4],
    pub normals: [[f32; 3]; 2],
    pub size: [f32; 2],
}

/// A path stroke: a curve on the mesh, no view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PathStroke {
    pub pieces: Vec<PathPiece>,
    /// A path of one anchor: its position, normal and size.
    pub anchor: Option<([f32; 3], [f32; 3], f32)>,
    pub seed: u32,
    pub copies: u32,
    pub copy_matrix: [f32; 16],
}

/// How a ribbon places its tip along a path.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RibbonTiling {
    /// Whole copies, as many as fit best, stretched to fill the path.
    Repeat,
    /// One copy stretched over the whole path.
    Whole,
    /// One copy over the whole path, its ends before `guides[0]` and after `guides[1]` kept, the middle stretched.
    Caps { guides: [f32; 2] },
}

/// A ribbon brush.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StrokeRibbon {
    /// The band's full width, mesh units.
    pub width: f32,
    /// One copy's length before fitting.
    pub copy: f32,
    pub tiling: RibbonTiling,
    /// How far from the path along the surface's normal the band reaches.
    pub depth: f32,
}

/// Shared values in the layout of a plain list (as version 1 wrote `Vec<f32>`).
mod shared_values {
    use std::sync::Arc;

    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &Arc<[f32]>, s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(v.iter())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Arc<[f32]>, D::Error> {
        Vec::<f32>::deserialize(d).map(Arc::from)
    }
}

/// A graph reference kept as its JSON text inside a record, so that reading one is bounded the way `project.json` is
/// (nested graphs cannot exhaust the stack).
mod graph_text {
    use super::StrokeGraph;
    use serde::{Deserialize, Deserializer, Serializer, de, ser};

    /// The keys beside the graph's own, each only where it says something.
    const CYCLE: &str = "stamp_cycle";
    const GREY: &str = "mask_grey";

    pub fn serialize<S: Serializer>(g: &StrokeGraph, s: S) -> Result<S::Ok, S::Error> {
        let mut text = serde_json::to_value(&g.graph).map_err(ser::Error::custom)?;
        if let Some(fields) = text.as_object_mut() {
            if let Some(cycle) = &g.cycle {
                fields.insert(CYCLE.to_string(), serde_json::to_value(cycle).map_err(ser::Error::custom)?);
            }
            if let Some(grey) = &g.grey {
                fields.insert(GREY.to_string(), serde_json::to_value(grey).map_err(ser::Error::custom)?);
            }
        }
        s.serialize_str(&text.to_string())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Box<StrokeGraph>, D::Error> {
        let mut text: serde_json::Value = serde_json::from_str(&String::deserialize(d)?).map_err(de::Error::custom)?;
        let mut take = |key: &str| text.as_object_mut().and_then(|fields| fields.remove(key));
        let cycle = take(CYCLE).map(serde_json::from_value).transpose().map_err(de::Error::custom)?;
        let grey = take(GREY).map(serde_json::from_value).transpose().map_err(de::Error::custom)?;
        let graph = serde_json::from_value(text).map_err(de::Error::custom)?;
        Ok(Box::new(StrokeGraph { graph, cycle, grey }))
    }
}
