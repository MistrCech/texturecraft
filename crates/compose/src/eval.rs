//! The layer-stack evaluator: composites a texture set's stack into one image per channel,
//! tile by tile in parallel. This is the reference implementation (the oracle) for the viewport
//! and for export.

mod draw_placement;
mod evaluation_inputs;
mod layers_at;
mod outside;
pub(crate) mod thumbnail;

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, PoisonError};

use rayon::prelude::*;
use texturecraft_core::{
    AnisotropicKuwahara, BakedMap, Bevel, BevelSmooth, BlendMode, BlockScales, Channel, ChannelFormat, ChannelKind, ColorMatch, CompareSource, CompositeRules,
    ContentsOffset, CurvatureDetail, CurvatureMode, Effect, EffectKind, FLAT_CURVATURE, Fill, Filter, Filtering, Generator, GeneratorGlobal, GeneratorKind,
    GeometryMask, GraphInput, GraphRef, GrayscaleConversionParameters, HeightMask, HeightToNormal, HeightToNormalMethod, HighpassSpace, ImageInput,
    KindControls, Layer, LayerId, LayerKind, Mask, MaskBackground, MaskOutline, MinifiedReads, Mirror, NormalFormat, PlacedProjection, PreparedColorMatch,
    PreparedGradient, Project, Projection, RepeatMode, Sampling, SectionParameters, ShapeCrop, SharedUvs, Source, SourceColorMode, SourceSlopeBlur, SourceWarp,
    StylizedShading, TargetColorMode, TextureSet, TileGrid, TileTransform, UvPaddingMode, WarpSourceMode, WearParameters, blend1, blend3, lum, mix3, per_unit,
    posterize,
    rules::{BlendRules, mix_over},
};
use texturecraft_geom::glam::{Vec2, Vec3};
use texturecraft_geom::{Mesh, NO_TRI, SharedTexel, Surface, UvGBuffer};
use texturecraft_texel::{TILE, TILE_AREA, TileImage, from_u16, noise, to_u16, to_u16_signed};

use crate::ProjectorDepthCache;
use crate::below::{Band, BelowCache, Level, StackKey};
use crate::curvature_sizes::{CurvatureSizes, LEVEL_RADII};
use crate::dripping_rust;
use crate::effect_histogram::EffectHistogram;
use crate::environment_sh::EnvironmentSh;
use crate::field_cache::SetFieldCache;
use crate::fill_copies::FillCopies;
use crate::fill_copy::FillCopy;
use crate::fill_depth::FillDepth;
use crate::fill_place::FillPlace;
use crate::flatten_folder_error::FlattenFolderError;
use crate::generator_maps::GeneratorMaps;
use crate::graphs::{self, Cooked, Given, GraphStore, GraphUse, RenderEnv, TileCook};
use crate::held_fields::HeldFields;
use crate::mask_gray::MaskGray;
use crate::micro_detail::AnchorHeights;
use crate::pattern::{Coords, image_samples_with_rules, mesh_frame, pattern_pixels, placement, procedural_in, world_noise};
use crate::pattern_context::PatternContext;
use crate::placed::{self, Taps};
use crate::projector_cover::{framed_cover, projector_cover, projector_covers_all};
use crate::sections;
use crate::shape_distance::distance_filter;
use crate::slope_texel::slope_texel;
use crate::store::{BakedMaps, ImageRes, ImageStore, PixelStore, decode};
use crate::texture_layer;
use crate::three_d_distance;
use crate::uv_border_distance;
use crate::warp_texel::{Input, MIN_READ_WEIGHT, Sample, warp_texel};
use crate::wear;
use crate::wear_inputs::WearInputs;
use draw_placement::DrawPlacement;
use evaluation_inputs::EvaluationInputs;
pub use layers_at::layers_at;
use outside::Outside;
use texturecraft_graph::tex::Tex;

const NCH: usize = Channel::ALL.len();

/// [`Channel::default_value`] of every channel, by its index: a texel reads them for every folder it composites, and
/// the call showed in profiles
const DEFAULTS: [[f32; 3]; NCH] = {
    let mut d = [[0.0; 3]; NCH];
    let mut i = 0;
    while i < NCH {
        d[i] = Channel::ALL[i].default_value();
        i += 1;
    }
    d
};

thread_local! {
    /// Anchor buffers of the texels done on this thread, for the next ones: every texel records its anchors afresh,
    /// and growing a new buffer for each showed in profiles
    static ANCHOR_BUFFERS: std::cell::RefCell<Vec<Vec<(LayerId, Acc, bool)>>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The same for the channels texels put aside ([`Texel::saved`])
    static SAVED_BUFFERS: std::cell::RefCell<Vec<Vec<Saved>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A channel of the stack put aside: its index, value and coverage.
type Saved = (usize, [f32; 3], f32);

/// Coverage past which a symmetric fill's remaining copies would not show under the ones above
const COVERED: f32 = 0.9999;

/// Largest projected step as a share of the image's longer side for non-UV projections
const SEAM_JUMP_SHARE: f32 = 0.25;

/// Narrowest extent of the mesh's bounds a position is normalised across
const MIN_BOUNDS_EXTENT: f32 = 1e-6;

/// Stack values being composited, per channel, with the coverage each holds. Only the measured blend rules
/// ([`BlendRules::Measured`]) read the coverage: there a layer's mode applies only where something is below, and a
/// folder that does not pass through composites its children from nothing. It reads as the values alone.
#[derive(Clone, Copy)]
struct Acc {
    v: [[f32; 3]; NCH],
    cov: [f32; NCH],
}

impl Acc {
    /// The channel defaults, covering nothing.
    fn defaults() -> Acc {
        Acc { v: DEFAULTS, cov: [0.0; NCH] }
    }

    /// What an anchor point inside a mask records: the mask's value on every channel, fully covered.
    fn uniform(value: f32) -> Acc {
        Acc { v: [[value; 3]; NCH], cov: [1.0; NCH] }
    }

    /// What an effect layer's channel `c` starts from ([`starts_from_below`]): the stack's shown value and its
    /// coverage. None on other channels.
    fn below(&self, c: &ChanPlan) -> Option<([f32; 3], f32)> {
        if !c.from_below {
            return None;
        }
        Some((*self.v.get(c.ch)?, self.cov.get(c.ch).copied().unwrap_or(0.0)))
    }
}

impl std::ops::Deref for Acc {
    type Target = [[f32; 3]; NCH];

    fn deref(&self) -> &Self::Target {
        &self.v
    }
}

impl std::ops::DerefMut for Acc {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.v
    }
}

/// What the live stroke's stencil lets through at a texel ([`Stencil::paint_world`])
type StencilPaint = Option<(Option<[f32; 3]>, f32)>;

/// How tall a baked height of 1 stands, as a fraction of a UV tile, when Baked Lighting Stylized tilts normals by its slope
const HEIGHT_RELIEF: f32 = 1.0 / 32.0;

/// The Height Intensity of Baked Lighting Environment that tilts the normals as Baked Lighting Stylized's Height to Normal Intensity 1 does (its default)
const ENVIRONMENT_HEIGHT_UNIT: f32 = 4.0;

/// What a live stroke paints into.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PaintTarget {
    /// A paint layer's channels.
    Layer(LayerId),
    /// A paint effect inside a mask.
    Mask(LayerId),
}

/// Smallest clip w a stencil paints at and smallest half extent it divides by
const STENCIL_EPSILON: f32 = 1e-6;

/// Rec. 709 red, green and blue weights of a gray's luminance
const REC709_LUMINANCE_WEIGHTS: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// A screen-pinned image every brush tool paints through
#[derive(Clone, Debug)]
pub struct Stencil {
    pub image: std::sync::Arc<crate::store::ImageRes>,
    /// Camera view-projection captured when the stroke started
    pub view_proj: texturecraft_geom::glam::Mat4,
    /// Image placement in normalized device coordinates: center, half extents, rotation
    pub center: [f32; 2],
    pub half: [f32; 2],
    pub rotation: f32,
    /// Repeat the image beyond its bounds (otherwise nothing is painted outside it)
    pub tile: bool,
    /// The Projection tool paints the image's colors; every other tool paints through its gray
    pub colors: bool,
    /// Stroke-local RGB and mask factor where several surfaces share one texture coordinate.
    pub surface_samples: Option<Arc<crate::stencil_samples::StencilSamples>>,
}

impl Stencil {
    /// Linear color and alpha of the stencil at world point `point` (None outside the image)
    pub fn sample_world(&self, point: Vec3) -> Option<([f32; 3], f32)> {
        let sample = self.sample_raw(point)?;
        let rgb = [sample[0], sample[1], sample[2]];
        let rgb = if self.image.srgb { rgb.map(texturecraft_texel::srgb_to_linear) } else { rgb };
        Some((rgb, sample[3].clamp(0.0, 1.0)))
    }

    /// How much paint passes at world point `point` when the stencil masks a stroke: its gray times its alpha, read as stored like a brush alpha image (0 outside the image)
    pub fn mask_world(&self, point: Vec3) -> f32 {
        let Some([red, green, blue, alpha]) = self.sample_raw(point) else { return 0.0 };
        let [red_weight, green_weight, blue_weight] = REC709_LUMINANCE_WEIGHTS;
        ((red_weight * red + green_weight * green + blue_weight * blue) * alpha).clamp(0.0, 1.0)
    }

    /// The paint a stroke receives at world point `point`: the stencil's color (Projection only) and the factor scaling the stroke there, None where nothing is painted
    pub fn paint_world(&self, point: Vec3) -> Option<(Option<[f32; 3]>, f32)> {
        if self.colors { self.sample_world(point).map(|(color, alpha)| (Some(color), alpha)) } else { Some((None, self.mask_world(point))) }
    }

    /// Sample a painted texel using its contributing surfaces when the world rasterizer supplied them.
    pub fn paint_texel(&self, x: u32, y: u32, world: impl FnOnce() -> Option<Vec3>) -> Option<(Option<[f32; 3]>, f32)> {
        if let Some([red, green, blue, factor]) = self.surface_samples.as_ref().and_then(|samples| samples.get(x, y)) {
            return Some((self.colors.then_some([red, green, blue]), factor));
        }

        self.paint_world(world()?)
    }

    /// The stored image value under world point `point` (None outside the image)
    fn sample_raw(&self, point: Vec3) -> Option<[f32; 4]> {
        let clip = self.view_proj * point.extend(1.0);
        if clip.w <= STENCIL_EPSILON {
            return None;
        }

        let offset_x = clip.x / clip.w - self.center[0];
        let offset_y = clip.y / clip.w - self.center[1];
        let (sine, cosine) = (-self.rotation).sin_cos();
        let local_x = (offset_x * cosine - offset_y * sine) / self.half[0].max(STENCIL_EPSILON);
        let local_y = (offset_x * sine + offset_y * cosine) / self.half[1].max(STENCIL_EPSILON);
        if !self.tile && (local_x.abs() > 1.0 || local_y.abs() > 1.0) {
            return None;
        }

        Some(self.image.sample(local_x * 0.5 + 0.5, 0.5 - local_y * 0.5))
    }
}

/// The channel under which a clone or smudge stroke on a mask carries its mask values (the mask
/// has no channels of its own; any scalar channel works).
pub const MASK_CHANNEL: Channel = Channel::Roughness;

/// The stroke being drawn, shown before it is committed.
#[derive(Clone, Debug)]
pub struct StrokePreview {
    pub target: PaintTarget,
    /// Stroke alpha per texel (1 component, 0..1).
    pub alpha: TileImage,
    /// Stroke opacity cap.
    pub opacity: f32,
    pub erase: bool,
    /// Values painted per channel (layer targets).
    pub values: BTreeMap<Channel, [f32; 3]>,
    /// Gray painted into a mask
    pub mask_gray: MaskGray,
    /// Projection tool: base color (and alpha) come from a screen-pinned image.
    pub stencil: Option<Stencil>,
    /// Clone and smudge: straight values per channel carried by the stroke (replace `values`).
    pub carried: BTreeMap<Channel, TileImage>,
    /// Smudge of one layer: per channel, the stroke alpha that replaces `alpha` (empty: every
    /// channel uses `alpha`).
    pub carried_alpha: BTreeMap<Channel, TileImage>,
    /// Mask coverage sampled by a mask pickup.
    pub carried_mask: Option<TileImage>,
}

/// Everything the evaluator reads.
pub struct Inputs<'a> {
    pub project: &'a Project,
    pub ts: usize,
    pub mesh: &'a Mesh,
    pub gbuf: &'a UvGBuffer,
    pub pixels: &'a PixelStore,
    pub baked: &'a BakedMaps,
    pub block_scales: BlockScales,
    pub preview: Option<&'a StrokePreview>,
    /// Imported image resources (fill sources).
    pub images: &'a ImageStore,
    /// Graph texts and cooked graph outputs (graph sources and effects).
    pub graphs: &'a GraphStore,
    /// Mesh bounds, for scale-independent procedural coordinates.
    pub bounds: (Vec3, Vec3),
}

impl Inputs<'_> {
    /// The UV tile grid of a UV-tiled set (the mesh's UVs for this set are in atlas space).
    pub(crate) fn tile_grid(&self) -> Option<TileGrid> {
        self.project.texture_set(self.ts).ok().and_then(TextureSet::tile_grid)
    }

    /// Texels per atlas block across (the whole width for a classic set): filter radii scale
    /// with it, and with the tile's share of its block.
    fn tile_res(&self) -> u32 {
        self.gbuf.width / self.tile_grid().map_or(1, |g| g.cols.max(1))
    }

    /// Texels across and down an atlas block
    fn block_size(&self) -> [u32; 2] {
        let (cols, rows) = self.tile_grid().map_or((1, 1), |g| (g.cols.max(1), g.rows.max(1)));
        [self.gbuf.width / cols, self.gbuf.height / rows]
    }

    /// What graphs of this set are rendered with.
    fn render_env(&self) -> RenderEnv<'_> {
        RenderEnv { baked: self.baked, images: self.images, size: RenderEnv::size_for(self.block_size().into(), self.tile_grid().is_some()), signed: false }
    }

    /// The cook graph `g` shows for layer or effect `id` (read for `channel`) through `projection`; None for a graph
    /// that reads the stack (computed with the neighbourhood fields) or that could not be rendered. A graph reading the
    /// mesh (its baked maps or the UV mask) laid on 1:1 on a set of several UV tiles is cooked tile by tile, each tile
    /// at its own side with its own maps and mask, as the reference app computes each tile as a texture of its own (a
    /// distance to an island's border is a share of the tile, and no island of another tile is near).
    fn static_cook(&self, id: LayerId, channel: Option<Channel>, g: &GraphRef, projection: &Projection) -> Option<Arc<Cooked>> {
        if g.reads_stack() {
            return None;
        }
        let use_ = GraphUse { set: self.ts, id, channel };
        let size = (self.gbuf.width, self.gbuf.height);
        let count = self.tile_grid().map_or(1, |grid| grid.cols * grid.rows);
        let tiles = cooked_per_uv_tile(g, projection, count).then(|| uv_tiles_in(self, (0, 0, size.0, size.1))).flatten();
        if let Some(tiles) = tiles {
            let tiles: Vec<TileCook> = tiles.into_iter().map(|tile| tile_cook(self, g, &[], (0, 0, size.0), tile)).collect();
            return self.graphs.cook_tiles_for(use_, g, &self.render_env(), size, &tiles);
        }
        let env = self.render_env();
        let given = self.mesh_given(g, (0, 0, size.0, size.1), env.size);
        self.graphs.cook_for(use_, g, &env, &given)
    }

    /// What graph `g` reads of the mesh itself (the UV mask, the surface's position) over atlas region `(x0, y0, w, h)`, by
    /// its slot of a cook's `given`.
    fn mesh_given(&self, g: &GraphRef, region: (u32, u32, u32, u32), size: [usize; 2]) -> Vec<(u32, Tex)> {
        let mask = g.reads_uv_mask().then(|| (graphs::UV_MASK_GIVEN, self.uv_mask(region, size)));
        let position = g.reads_mesh_position().then(|| (graphs::MESH_POSITION_GIVEN, self.mesh_position(region, size)));
        mask.into_iter().chain(position).collect()
    }

    /// Where the set's surface is over atlas region `(x0, y0, w, h)` at `across` × `down` (nearest texel), in the mesh's
    /// coordinates: the last triangle's where several cover the texel's centre (measured on parts sharing their UVs: the
    /// surface nearest to the origin gave the noise of another copy), 0 where none does.
    fn mesh_position(&self, (x0, y0, w, h): (u32, u32, u32, u32), [across, down]: [usize; 2]) -> Tex {
        let g = self.gbuf;
        let texel = |i: usize| {
            let x = x0 + ((i % across) as u64 * u64::from(w) / across as u64) as u32;
            let y = y0 + ((i / across) as u64 * u64::from(h) / down as u64) as u32;
            let surface = (x < g.width).then(|| g.surface_last(self.mesh, (y * g.width + x) as usize)).flatten();
            surface.map_or([0.0, 0.0, 0.0, 1.0], |s| [s.pos.x, s.pos.y, s.pos.z, 1.0])
        };
        Tex { w: across, h: down, px: (0..across * down).map(texel).collect() }
    }

    /// The set's UV mask over atlas region `(x0, y0, w, h)` at `across` × `down` (nearest texel): white where one of its
    /// triangles covers the texel's centre, black elsewhere.
    fn uv_mask(&self, (x0, y0, w, h): (u32, u32, u32, u32), [across, down]: [usize; 2]) -> Tex {
        let g = self.gbuf;
        let px = (0..across * down)
            .map(|i| {
                let x = x0 + ((i % across) as u64 * u64::from(w) / across as u64) as u32;
                let y = y0 + ((i / across) as u64 * u64::from(h) / down as u64) as u32;
                let on = x < g.width && g.tri.get((y * g.width + x) as usize).is_some_and(|t| *t != NO_TRI);
                if on { [1.0, 1.0, 1.0, 1.0] } else { [0.0, 0.0, 0.0, 1.0] }
            })
            .collect();
        Tex { w: across, h: down, px }
    }
}

/// The sides of a texel `side` wide in an image it lies straight in.
fn square(side: f32) -> [Vec2; 2] {
    [Vec2::new(side, 0.0), Vec2::new(0.0, side)]
}

/// Whether `projection` lays an image on 1:1: each texel reads its own texel of an image as large as the working atlas.
pub fn laid_one_to_one(projection: &Projection) -> bool {
    matches!(projection, Projection::Uv { scale, rotation, offset } if *scale == [1.0, 1.0] && *rotation == 0.0 && *offset == [0.0, 0.0])
}

/// Whether graph `g`, laid on through `projection` on a set of `tiles` UV tiles, is cooked tile by tile (see
/// `Inputs::static_cook`): read 1:1 on several tiles, it reads the mesh (a baked map, the UV mask or the surface's position).
fn cooked_per_uv_tile(g: &GraphRef, projection: &Projection, tiles: u32) -> bool {
    tiles > 1 && laid_one_to_one(projection) && (reads_mesh(g) || !g.baked_read().is_empty())
}

/// Whether the cook of graph `g` (reading nothing of the stack), laid on through `projection` on a set of `tiles` UV
/// tiles, is made from what only the compositor knows (the set's UV mask or surface position, or each UV tile's baked maps): the GPU reads
/// the cook its use notes, as it does a graph reading the stack's.
pub fn cooked_by_compositor(g: &GraphRef, projection: &Projection, tiles: u32) -> bool {
    reads_mesh(g) || cooked_per_uv_tile(g, projection, tiles)
}

/// Whether the cook of graph `g`, laid on through `projection` on a set of `tiles` UV tiles, holds the set's whole atlas,
/// each tile's own cook where the tile sits; any other is one render every UV tile shows whole.
pub fn cook_spans_atlas(g: &GraphRef, projection: &Projection, tiles: u32) -> bool {
    g.reads_stack() || cooked_per_uv_tile(g, projection, tiles)
}

/// Whether `g` reads what the compositor draws from the mesh (`Inputs::mesh_given`).
fn reads_mesh(g: &GraphRef) -> bool {
    g.reads_uv_mask() || g.reads_mesh_position()
}

/// The composited channels of one texture set.
#[derive(Clone, Debug, PartialEq)]
pub struct Composite {
    /// Width in texels (the resolution of a classic, square set).
    pub resolution: u32,
    pub height: u32,
    pub channels: BTreeMap<Channel, TileImage>,
    /// The set's [`TextureSet::block_scales`]: height slopes on the display follow each tile.
    pub block_scales: BlockScales,
}

impl Composite {
    /// A square composite.
    pub fn new(channels: &[Channel], resolution: u32) -> Composite {
        Composite::with_size(channels, resolution, resolution)
    }

    pub fn with_size(channels: &[Channel], width: u32, height: u32) -> Composite {
        Composite {
            resolution: width,
            height,
            channels: channels.iter().map(|c| (*c, TileImage::new(width, height, c.components()))).collect(),
            block_scales: BlockScales::default(),
        }
    }

    /// Channel value at a texel (the channel default when absent).
    pub fn value(&self, c: Channel, x: u32, y: u32) -> [f32; 3] {
        let Some(img) = self.channels.get(&c) else { return c.default_value() };
        let raw = img.get(x, y);
        let k = c.kind();
        if !img.is_allocated(x / TILE, y / TILE) {
            return c.default_value();
        }

        if c.components() == 3 { [decode(k, raw[0]), decode(k, raw[1]), decode(k, raw[2])] } else { [decode(k, raw[0]); 3] }
    }
}

/// Every tile of a `width × height` image.
pub fn all_tiles(width: u32, height: u32) -> Vec<(u32, u32)> {
    let (nx, ny) = (width.div_ceil(TILE), height.div_ceil(TILE));
    (0..ny).flat_map(|y| (0..nx).map(move |x| (x, y))).collect()
}

/// The surface under every texel of a texture set, [`Inputs::gbuf`]: where UVs overlap, the one the project's rules give.
pub fn uv_surfaces(mesh: &Mesh, material: usize, (width, height): (u32, u32), rules: CompositeRules) -> texturecraft_geom::Result<UvGBuffer> {
    let shared = match rules.shared_uvs {
        SharedUvs::Native => SharedTexel::Last,
        SharedUvs::NearestToOrigin => SharedTexel::NearestToOrigin,
    };
    texturecraft_geom::build_shared_uv_gbuffer(mesh, material, width, height, shared)
}

/// Tiles that hold at least one covered texel.
pub fn covered_tiles(gbuf: &UvGBuffer) -> Vec<(u32, u32)> {
    let (tw, th) = (gbuf.width.div_ceil(TILE), gbuf.height.div_ceil(TILE));
    let mut out = Vec::new();
    for ty in 0..th {
        for tx in 0..tw {
            let any = (ty * TILE..((ty + 1) * TILE).min(gbuf.height))
                .any(|y| (tx * TILE..((tx + 1) * TILE).min(gbuf.width)).any(|x| gbuf.tri.get((y * gbuf.width + x) as usize).is_some_and(|t| *t != NO_TRI)));
            if any {
                out.push((tx, ty));
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Per-tile plan: the stack flattened with each layer's tile slices looked up once per tile.

struct ChanPlan<'a> {
    ch: usize,
    kind: ChannelKind,
    comps: usize,
    blend: BlendMode,
    opacity: f32,
    data: Option<Cow<'a, [u16]>>,
    /// Visible content effects, holding this channel's tile for paint effects (empty, and
    /// allocation free, for layers without content effects).
    effects: Vec<EffectPlan<'a>>,
    /// A content neighbourhood filter precomputed over the region: continue the effects after
    /// effect `.0` starting from the field's value.
    start: Option<(usize, &'a Field)>,
    /// The cook of a fill's graph source on this channel.
    graph: Option<Arc<Cooked>>,
    /// An effect layer's channel ([`starts_from_below`]): its content starts from the stack below it.
    from_below: bool,
    /// The project's blend rules.
    rules: BlendRules,
    /// The channel stores 0..1 (the measured rules clamp blends to it before the opacity).
    unit: bool,
}

enum Content<'a> {
    Paint {
        preview: bool,
    },
    /// A fill (with the Scale and Rotation of the folders around it laid on)
    Fill {
        fill: &'a Fill,
        projection: Option<Box<Projection>>,
        /// Its projector's depth map when it culls by depth
        depth: Option<Arc<FillDepth>>,
        /// Whether it covers every texel (see [`covers_every_texel`]), so no texel asks
        covers_all: bool,
    },
    Group(Vec<Node<'a>>),
}

struct EffectPlan<'a> {
    /// The effect id (an anchor point records under it).
    id: LayerId,
    kind: &'a EffectKind,
    /// The source projection after applying an enclosing folder's transform
    projection: Option<Projection>,
    blend: BlendMode,
    opacity: f32,
    data: Option<Cow<'a, [u16]>>,
    preview: bool,
    /// The detail sizes and micro details a generator reads
    maps: GeneratorMaps,
    /// A filtered mask stage retained because an anchor above it records that stage.
    filtered_mask: Option<&'a Field>,
    /// The projector's depth map of a fill or material effect that culls by depth
    depth: Option<Arc<FillDepth>>,
    /// Whether a fill or material effect covers every texel (see [`covers_every_texel`]), so no texel asks
    covers_all: bool,
    /// The viewport environment's light, for Baked Lighting Environment
    environment: Option<EnvironmentSh>,
    /// Baked Lighting Stylized's settings worked out once for every texel it shades
    stylized: Option<StylizedShading>,
    /// The source a point filter's image input reads (Grayscale Conversion's Custom Input)
    input: Option<Source>,
    /// Custom stops shared across tile plans and channels
    gradient: Option<Arc<PreparedGradient>>,
    /// The cook of a graph effect, or of a fill effect's graph source on the channel planned.
    graph: Option<Arc<Cooked>>,
    /// The effect acts on the content channel planned ([`Effect::acts_on`]); always true in a mask.
    acts: bool,
}

impl EffectPlan<'_> {
    fn point(&self, filter: &Filter, kind: ChannelKind, value: [f32; 3]) -> Option<[f32; 3]> {
        match &self.gradient {
            Some(gradient) => gradient.point(kind, value),
            None => filter.point(kind, value),
        }
    }

    fn ramp_at(&self, filter: &Filter, position: f32) -> Option<[f32; 3]> {
        match &self.gradient {
            Some(gradient) => gradient.at(position),
            None => filter.ramp_at(position),
        }
    }
}

struct MaskPlan<'a> {
    background: f32,
    effects: Vec<EffectPlan<'a>>,
    /// The layer's own content in the channels its compare effects read (planned only when one reads the stack)
    layer: Option<(Content<'a>, Vec<ChanPlan<'a>>)>,
    /// A neighbourhood filter (blur, sharpen) precomputed over the region: continue the stack
    /// after effect `.0` starting from the field's value.
    start: Option<(usize, &'a Field)>,
}

/// A layer's mask (one value per texel) or one content channel (straight value and coverage)
/// after its last neighbourhood filter, over a texel region.
#[derive(Clone)]
pub struct Field {
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    comps: usize,
    data: FieldData,
    /// A content field held as one grey value beside the coverage (see [`Field::compact`]): read back as three.
    grey: bool,
    /// Intermediate mask stages needed by anchors, owned by this drawn layer's final field.
    anchor_stages: Vec<(usize, Arc<Field>)>,
    /// The same whatever tiles are composited, and exact (its graph was cooked): a composite may keep it for every
    /// block (see [`SetFieldCache`]).
    shared: bool,
}

/// A field's values: floats while it is made; once it covers the whole set, 16-bit steps of 0..1 when every value
/// lies there (see [`Field::compact`]).
#[derive(Clone)]
enum FieldData {
    F32(Vec<f32>),
    U16(Vec<u16>),
}

impl FieldData {
    fn bytes(&self) -> usize {
        match self {
            FieldData::F32(d) => d.len() * 4,
            FieldData::U16(d) => d.len() * 2,
        }
    }
}

impl Field {
    /// Bytes the field holds.
    pub(crate) fn bytes(&self) -> usize {
        self.data.bytes() + self.anchor_stages.iter().map(|(_, stage)| stage.bytes()).sum::<usize>()
    }

    /// Holds the values as 16-bit steps of 0..1 when every value lies there (a field that covers the whole set, one
    /// per layer and channel that reads the stack through a graph, is 268 MB at 4096 as floats): half the memory, each
    /// value within 1/131070 of what it was. A field with any value outside 0..1 stays floats. A content field whose
    /// three components are the same at every texel (a grey channel's) keeps one of them beside the coverage first:
    /// half again, exactly.
    fn compact(&mut self) {
        if self.comps == 4
            && !self.grey
            && let FieldData::F32(d) = &self.data
            && d.as_chunks::<4>().0.iter().all(|t| t[0].to_bits() == t[1].to_bits() && t[1].to_bits() == t[2].to_bits())
        {
            self.data = FieldData::F32(d.as_chunks::<4>().0.iter().flat_map(|t| [t[0], t[3]]).collect());
            self.comps = 2;
            self.grey = true;
        }
        if let FieldData::F32(d) = &self.data
            && d.iter().all(|v| (0.0..=1.0).contains(v))
        {
            self.data = FieldData::U16(d.iter().map(|v| (v * 65535.0).round() as u16).collect());
        }
    }

    fn index(&self, x: u32, y: u32) -> Option<usize> {
        if x < self.x0 || y < self.y0 || x >= self.x0 + self.w || y >= self.y0 + self.h {
            return None;
        }
        Some(((y - self.y0) * self.w + (x - self.x0)) as usize)
    }

    /// The texel's `comps` values (zeros past them).
    fn get(&self, x: u32, y: u32) -> Option<[f32; 4]> {
        let i = self.index(x, y)? * self.comps;
        let mut out = [0.0; 4];
        match &self.data {
            FieldData::F32(d) => out.iter_mut().zip(d.get(i..i + self.comps)?).for_each(|(o, v)| *o = *v),
            FieldData::U16(d) => out.iter_mut().zip(d.get(i..i + self.comps)?).for_each(|(o, v)| *o = f32::from(*v) / 65535.0),
        }
        if self.grey {
            out = [out[0], out[0], out[0], out[1]];
        }
        Some(out)
    }
}

/// A layer's mask or content channel field, filtered under the folders' Scale and Rotation (as bits) its traversal lays on its fills
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FieldKey {
    Mask(LayerId, [u32; 2]),
    Content(LayerId, Channel, [u32; 2]),
    InstanceMask(LayerId, [u32; 2], usize),
    InstanceContent(LayerId, Channel, [u32; 2], usize),
}

impl FieldKey {
    fn in_instance(self, instance: usize) -> Self {
        match self {
            Self::Mask(id, offset) if instance != 0 => Self::InstanceMask(id, offset, instance),
            Self::Content(id, channel, offset) if instance != 0 => Self::InstanceContent(id, channel, offset, instance),
            key => key,
        }
    }

    fn field(self, fields: &Fields, instance: usize) -> Option<&Field> {
        if instance != 0
            && let Some(field) = fields.get(&self.in_instance(instance))
        {
            return Some(field.as_ref());
        }

        fields.get(&self).map(Arc::as_ref)
    }

    /// The key of layer `id`'s mask field under the folders' offset `around`
    pub fn mask(id: LayerId, around: ContentsOffset) -> FieldKey {
        FieldKey::Mask(id, [around.scale.to_bits(), around.rotation.to_bits()])
    }

    /// The key of layer `id`'s `channel` content field under the folders' offset `around`
    pub fn content(id: LayerId, channel: Channel, around: ContentsOffset) -> FieldKey {
        FieldKey::Content(id, channel, [around.scale.to_bits(), around.rotation.to_bits()])
    }
}

pub type Fields = HashMap<FieldKey, Arc<Field>>;

/// How a neighbourhood filter reads around a texel
#[derive(Clone, Copy)]
enum Op {
    /// Box blurs (≈ Gaussian), sharpening by the amount when given
    Blur(Option<f32>),
    /// The value minus its box blur, around the channel's mid value: colors in `space`, the coverage too when `alpha`
    HighPass { space: HighpassSpace, alpha: bool },
    /// Values ramped down towards their shape's edge, from the box blur
    Bevel,
    /// The value plus its box blur times the amount
    Glow(f32),
    /// The value at the center of its cell (`r` texels across); the texel's own coverage kept unless `alpha`
    Mosaic { alpha: bool },
    /// Stair-stepped edges blended across (FXAA); the texel's own coverage kept unless `alpha`
    Fxaa { alpha: bool },
    /// The mean of the calmest sector of an ellipse along the local direction (see [`kuwahara_texel`])
    Kuwahara(AnisotropicKuwahara),
    /// Average along a direction (unit vector in texels)
    Line([f32; 2]),
    /// Read at an offset given by a noise vector field, or by noise along a direction
    Warp { scale: f32, seed: u32, dir: Option<[f32; 2]> },
    /// Gradient magnitude from central differences
    Edge,
    /// Average downhill along a noise height field
    Slope { scale: f32, seed: u32 },
    /// A graph reading the stack: rendered from the whole texture set ([`graph_region`]).
    Graph,
    /// Box blurs, then the effect's own point filter on the blurred value (a gradient's Blur Intensity)
    PreBlur,
    /// A halo from the box blur of the shapes, laid around (or inside) them
    Halo,
    /// The shapes moved by `offset` (whole texels), box blurred and laid under them
    Shadow { offset: [i32; 2] },
    /// Each UV tile's texels read from where `mirror` sends them in their tile
    Mirror { mirror: Mirror },
    /// Each UV tile's texels read from where `transform` sends them (its `affine`, worked out once), repeating round the tile or empty past it
    Transform { transform: TileTransform, affine: ([[f32; 2]; 2], [f32; 2]) },
    /// A band along the edge of the shapes past a threshold, from the box blur of the shapes
    Outline(MaskOutline),
    /// Drawn from the distance to the shapes' edge (see [`distance_filter`])
    Distance,
    /// Read from where a warp's source sends each texel (see [`warp_texel`])
    SourceWarp(SourceWarp),
    /// The values downhill of each texel along a source's slope, blended (see [`slope_texel`])
    SourceSlopeBlur(SourceSlopeBlur),
    /// The normal of the slopes of the layer's Height (see [`height_to_normal_texel`])
    HeightToNormal(HeightToNormal),
    /// Colors moved from a source color to a target color; the source the whole set's mean in Source Color Mode Average (see [`color_match`])
    ColorMatch(ColorMatch),
}

/// The last neighbourhood filter of an effect stack (see [`neighbourhood_filters`])
fn neighbourhood(effects: &[Effect], res: u32) -> Option<(usize, f32, Op)> {
    neighbourhood_filters(effects, res, None).last()
}

/// Below this squared length an unpacked baked normal is no direction (an unbaked texel)
const MIN_NORMAL_LENGTH_SQUARED: f32 = 1e-6;

/// Filter sizes are texels at this many texels per side (2K), scaled to the resolution they run at.
const FILTER_SIZE_RESOLUTION: f32 = 2048.0;
/// The smallest radius a filter runs at, in texels.
const MIN_FILTER_RADIUS: f32 = 0.5;
/// Sharpen's blur radius at [`FILTER_SIZE_RESOLUTION`], and the smallest it runs at, in texels.
const SHARPEN_RADIUS: f32 = 1.5;
const MIN_SHARPEN_RADIUS: f32 = 0.75;

/// The neighbourhood filters of an effect stack, bottom → top: index among the visible effects, radius in texels (`res` texels per UV tile across) and what it does.
fn neighbourhood_filters(effects: &[Effect], res: u32, channel: Option<Channel>) -> impl Iterator<Item = (usize, f32, Op)> + '_ {
    let texels = move |size: f32| (size * res as f32 / FILTER_SIZE_RESOLUTION).max(MIN_FILTER_RADIUS);
    effects
        .iter()
        .filter(|effect| effect.visible)
        .enumerate()
        .filter(move |(_, effect)| channel.is_none_or(|channel| effect.acts_on(channel) && effect.blend_of(Some(channel)).mode != BlendMode::Disable))
        .filter_map(move |(index, effect)| match &effect.kind {
            EffectKind::Filter(Filter::Blur { radius, .. }) if *radius > 0.0 => Some((index, texels(*radius), Op::Blur(None))),
            EffectKind::Filter(Filter::Sharpen { amount }) => {
                Some((index, (SHARPEN_RADIUS * res as f32 / FILTER_SIZE_RESOLUTION).max(MIN_SHARPEN_RADIUS), Op::Blur(Some(*amount))))
            }
            EffectKind::Filter(Filter::DirectionalBlur { radius, angle }) if *radius > 0.0 => Some((index, texels(*radius), Op::Line(direction(*angle)))),
            EffectKind::Filter(Filter::Warp { intensity, scale, seed, divider }) if *intensity > 0.0 => {
                Some((index, texels(divided(*intensity, *divider)), Op::Warp { scale: *scale, seed: *seed, dir: None }))
            }
            EffectKind::Filter(Filter::DirectionalWarp { intensity, angle, scale, seed, divider }) if *intensity > 0.0 => {
                Some((index, texels(divided(*intensity, *divider)), Op::Warp { scale: *scale, seed: *seed, dir: Some(direction(*angle)) }))
            }
            EffectKind::Filter(Filter::SourceWarp(warp)) if warp.move_texels(res) > 0.0 => Some((index, warp.reach(res).max(0.5), Op::SourceWarp(*warp))),
            EffectKind::Filter(Filter::SourceSlopeBlur(slope)) if slope.move_texels(res) > 0.0 => {
                Some((index, slope.reach(res).max(0.5), Op::SourceSlopeBlur(*slope)))
            }
            EffectKind::Filter(Filter::HighPass { radius, space, alpha }) => Some((index, texels(*radius), Op::HighPass { space: *space, alpha: *alpha })),
            EffectKind::Filter(Filter::EdgeDetect { width }) => Some((index, texels(*width), Op::Edge)),

            // Three box passes ramp an edge over about twice their radius
            EffectKind::Filter(Filter::Bevel { width, .. }) => Some((index, texels(*width * 0.5), Op::Bevel)),
            EffectKind::Filter(Filter::Glow { radius, amount }) => Some((index, texels(*radius), Op::Glow(*amount))),
            EffectKind::Filter(Filter::Mosaic { size, alpha }) => Some((index, texels(*size), Op::Mosaic { alpha: *alpha })),
            EffectKind::Filter(Filter::Fxaa { alpha }) => Some((index, FXAA_SEARCH as f32 + 1.0, Op::Fxaa { alpha: *alpha })),

            // Both the direction search and the ellipse can reach twice the radius
            EffectKind::Filter(Filter::AnisotropicKuwahara(kuwahara)) if kuwahara.radius > 0.0 => {
                Some((index, texels(kuwahara.radius.min(AnisotropicKuwahara::MAX_RADIUS)) * (2.0 + kuwahara.tensor_reach()) + 1.0, Op::Kuwahara(*kuwahara)))
            }

            // The slopes come from the heights right around a texel
            EffectKind::Filter(Filter::HeightToNormal(filter)) if channel.is_none_or(|channel| channel == Channel::Normal) => {
                Some((index, 1.0, Op::HeightToNormal(*filter)))
            }

            // Average reads the mean color of the whole set; the other modes read the texel alone
            EffectKind::Filter(Filter::ColorMatch(matcher)) if channel.is_none_or(|channel| channel.kind() == ChannelKind::Color) => {
                Some((index, if matcher.source_mode == SourceColorMode::Average { WHOLE_SET } else { 1.0 }, Op::ColorMatch(*matcher)))
            }

            // Use reference-resolution reach so all callers classify the same filters as stages
            EffectKind::Generator(generator)
                if generator.applied_global().blur > 0.0 || generator.resolution.can_reduce() || sections::generator_blur_sigma(generator) > 0.0 =>
            {
                let section_blur = sections::generator_blur_sigma(generator);
                let section_reach = if section_blur > 0.0 { texels(section_blur) } else { 0.0 };
                let reach = texels(generator.applied_global().blur_radius()) + section_reach + generator.resolution.largest_cell(res) as f32;
                Some((index, reach, Op::Blur(None)))
            }

            // A mirror reads anywhere in its UV tile
            EffectKind::Filter(Filter::Mirror(mirror)) => Some((index, res as f32, Op::Mirror { mirror: *mirror })),

            // A transform reads anywhere in its UV tile; one that changes nothing is skipped
            EffectKind::Filter(Filter::Transform(transform)) if !transform.is_identity() => {
                Some((index, res as f32, Op::Transform { transform: *transform, affine: transform.affine() }))
            }

            // Three box passes reach the band's width
            EffectKind::Filter(Filter::MaskOutline(outline)) => {
                Some((index, (outline.width * res as f32 / BLUR_BOX_PASSES as f32).max(MIN_FILTER_RADIUS), Op::Outline(*outline)))
            }

            // Three box passes' reach covers the distance and its smoothing
            EffectKind::Filter(filter @ (Filter::DistanceBevel(_) | Filter::BevelSmooth(_) | Filter::DirectionalDistance(_))) => {
                Some((index, distance_reach(filter, res) / BLUR_BOX_PASSES as f32 + 1.0, Op::Distance))
            }
            EffectKind::Filter(Filter::HaloGlow { width, .. }) => Some((index, texels(width.abs() * Filter::HALO_REACH), Op::Halo)),
            EffectKind::Filter(Filter::DropShadow { angle, distance, size, .. }) => {
                // Cast away from the light: `distance` of a UV tile, against the light's direction
                let [dx, dy] = direction(*angle);
                let reach = distance.clamp(-Filter::SHADOW_DISTANCE_MAX, Filter::SHADOW_DISTANCE_MAX) * res as f32;
                let offset = [(-dx * reach).round() as i32, (-dy * reach).round() as i32];
                Some((index, texels(size * Filter::HALO_REACH), Op::Shadow { offset }))
            }
            EffectKind::Filter(Filter::GradientMap { input, debug: false, .. }) if input.blur > 0.0 => Some((index, texels(input.blur), Op::PreBlur)),
            EffectKind::Filter(Filter::SlopeBlur { radius, scale, seed, divider }) if *radius > 0.0 => {
                Some((index, texels(divided(*radius, *divider)), Op::Slope { scale: *scale, seed: *seed }))
            }

            // Reads the whole set: the radius is clamped to the set's longest side
            EffectKind::Graph { graph, .. } if graph.reads_stack() && channel.is_none_or(|channel| graph.output_for(channel).is_some()) => {
                Some((index, f32::MAX, Op::Graph))
            }
            _ => None,
        })
}

/// The resolution neighbourhood effects are probed at when only whether they read neighbours matters.
const NEIGHBOUR_PROBE_RESOLUTION: u32 = 2048;

/// Whether any mask or content effect in a texture set reads neighbouring texels. Includes
/// filters, blurred generators and reduced-resolution generators. Hidden layers and disabled
/// masks count too, so partial invalidation remains conservative.
pub fn stack_reads_neighbours(project: &Project, texture_set_index: usize) -> bool {
    let Some(set) = project.texture_sets.get(texture_set_index) else {
        return false;
    };

    project.render_tree(&set.stack).iter().filter_map(|id| project.layers.get(id)).any(|layer| {
        neighbourhood(&layer.content_effects, NEIGHBOUR_PROBE_RESOLUTION).is_some()
            || layer.mask.as_ref().is_some_and(|mask| neighbourhood(&mask.effects, NEIGHBOUR_PROBE_RESOLUTION).is_some())
    })
}

/// Conservative output halo in tiles for an edit to painted pixels. Without anchors each
/// filtered field reads its own effect stack. Linked filtered fields use whole-set
/// invalidation until their combined dependency range is known.
pub fn painted_tile_margin(project: &Project, ts: usize, target: PaintTarget) -> Option<u32> {
    let set = project.texture_sets.get(ts)?;
    let (width, height) = set.size();
    let resolution = set.block_resolution();
    let (PaintTarget::Layer(id) | PaintTarget::Mask(id)) = target;
    let owner = project.effect(id).map_or(id, |(owner, _)| owner);
    let mut max_reach = 0;

    for layer in project.render_tree(&set.stack).iter().filter_map(|id| project.layers.get(id)) {
        // Anchors, Compare masks and material lighting can read the stack below
        let lit = layer.content_effects.iter().any(|effect| effect.visible && lights_material(&effect.kind));
        if layer.reads_stack() || lit {
            return (!stack_reads_neighbours(project, ts)).then_some(0);
        }
        // A passthrough layer's filter acts on the stack below it, painted pixels included
        if project.rules.blend.is_measured()
            && owner != layer.id
            && layer.channels.values().any(|blend| blend.mode == BlendMode::Passthrough)
            && neighbourhood(&layer.content_effects, NEIGHBOUR_PROBE_RESOLUTION).is_some()
        {
            return None;
        }

        if owner == layer.id {
            let effects = match target {
                PaintTarget::Layer(_) => layer.content_effects.as_slice(),
                PaintTarget::Mask(_) => layer.mask.as_ref().map_or(&[][..], |mask| mask.effects.as_slice()),
            };

            // A local halo cannot include the opposite edge read by a wrapping filter
            if neighbourhood_filters(effects, resolution, None).any(|(index, _, _)| wraps(effects, index)) {
                return None;
            }

            max_reach = neighbourhood_filters(effects, resolution, None)
                .map(|(_, radius, op)| filter_reach(radius, op, width.max(height), width.max(height)).1)
                .fold(0u32, u32::saturating_add);
        }
    }

    Some(max_reach.div_ceil(TILE))
}

/// A neighbourhood radius that reaches the whole set ([`filter_extent`] caps it at the set's longest side)
const WHOLE_SET: f32 = 65_536.0;

/// How many texels around a texel distance filter `filter` reads at `res` texels across a UV tile: its reach and its smoothing's three box passes
fn distance_reach(filter: &Filter, res: u32) -> f32 {
    match filter {
        Filter::DistanceBevel(bevel) => bevel.reach(res) + BLUR_BOX_PASSES as f32 * bevel.smoothing_texels(res),
        Filter::BevelSmooth(smooth) => smooth.reach(res) + BLUR_BOX_PASSES as f32 * smooth.smoothing_texels(res),
        Filter::DirectionalDistance(trail) => trail.reach(res),
        _ => 0.0,
    }
}

/// `size` over its intensity divider (a divider of 0 from a hostile file counts as 1)
fn divided(size: f32, divider: u16) -> f32 {
    size / f32::from(divider.max(1))
}

/// Unit texel-space vector of `angle` degrees. Texel rows run down: positive angles turn
/// counterclockwise on screen.
pub(crate) fn direction(angle: f32) -> [f32; 2] {
    let (sn, cs) = angle.to_radians().sin_cos();
    [cs, -sn]
}

/// Gain on the curvature map's own deviation from flat (±0.5 reaches black and white).
const MAP_GAIN: f32 = 2.0;

/// Gain per texel of a detail size: blurring spreads an edge over about twice its radius, so wider sizes need proportionally more to reach full strength.
const GAIN_PER_DETAIL_TEXEL: f32 = 2.0 * std::f32::consts::SQRT_2;

/// Texels between two reads along a directional or slope blur: the reads grow with the reach, so
/// wide blurs at 4K and 8K show no steps (neighbourhood.wgsl `LINE_READ_STRIDE` matches it)
pub const TEXELS_PER_LINE_READ: f32 = 2.0;

/// Reads along a line of `reach` texels each side, at least one
pub fn line_reads(reach: f32) -> u32 {
    (reach / TEXELS_PER_LINE_READ).ceil().max(1.0) as u32
}

/// Fractal noise over texel position `(x, y)` (`res` texels per UV unit, `scale` features per
/// UV unit), shifted by `d` in noise space.
pub(crate) fn texel_noise(x: f32, y: f32, d: [f32; 2], res: u32, scale: f32, seed: u32) -> f32 {
    let per_texel = if scale.is_finite() { scale.clamp(Filter::NOISE_SCALE_MIN, Filter::NOISE_SCALE_MAX) } else { 1.0 } / res.max(1) as f32;
    noise::fbm([x * per_texel + d[0], y * per_texel + d[1], 0.0], 3, seed, noise::perlin)
}

/// Gain on a noise warp's value around mid gray: values a third away from it already move the whole radius, as the noise seldom strays further
const WARP_NOISE_GAIN: f32 = 3.0;

/// Mixed into a noise warp's seed for its vertical move, so it differs from the horizontal one (any odd constant does)
const WARP_Y_SALT: u32 = 0x5BD1_E995;

/// How far apart, in noise space, a slope blur measures its noise's slope
const SLOPE_NOISE_PROBE: f32 = 0.01;

/// The neighbourhood filters that gather samples (directional and slope blur, warp) over a field region `(x0, y0, w, h)` of premultiplied `orig` texels (`comps` each) and their `cover`: bilinear samples weighted by coverage, so uncovered texels don't bleed in; positions are absolute texel coordinates, so a texel's result does not depend on the region
#[allow(clippy::too_many_arguments)]
fn gather(
    op: Op,
    (orig, cover, grays): (&[f32], &[f32], &[f32]),
    comps: usize,
    (x0, y0, w, h): (u32, u32, u32, u32),
    r: f32,
    (res, block_size, tile_size): (u32, [u32; 2], [u32; 2]),
    opacity: f32,
) -> Vec<f32> {
    let mut data = orig.to_vec();
    let (width, height) = (w as usize, h as usize);
    let warp_directions = match op {
        Op::SourceWarp(warp) => warp.angles().map(direction).collect::<Vec<_>>(),
        _ => Vec::new(),
    };

    // Sample covered input texels bilinearly in absolute coordinates
    let input = |fx: f32, fy: f32| -> Option<f32> {
        if !(fx.is_finite() && fy.is_finite()) {
            return None;
        }

        let (bx, by) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - bx, fy - by);
        let (mut sum, mut weight) = (0.0f32, 0.0f32);
        for (dx, dy, k) in [(0, 0, (1.0 - tx) * (1.0 - ty)), (1, 0, tx * (1.0 - ty)), (0, 1, (1.0 - tx) * ty), (1, 1, tx * ty)] {
            let (cx, cy) = (bx as i64 + dx - i64::from(x0), by as i64 + dy - i64::from(y0));
            if k <= 0.0 || cx < 0 || cy < 0 || cx >= width as i64 || cy >= height as i64 {
                continue;
            }

            let i = cy as usize * width + cx as usize;
            if let (Some(covered), Some(gray)) = (cover.get(i), grays.get(i))
                && *covered > 0.0
            {
                sum += gray * k;
                weight += k;
            }
        }
        (weight > MIN_READ_WEIGHT).then_some(sum / weight)
    };

    // Bilinear sample at absolute texel position (fx, fy) into `acc` (components, then weight)
    let sample = |fx: f32, fy: f32, acc: &mut [f32; 5]| {
        if !(fx.is_finite() && fy.is_finite()) {
            return;
        }

        let (bx, by) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - bx, fy - by);
        for (dx, dy, k) in [(0, 0, (1.0 - tx) * (1.0 - ty)), (1, 0, tx * (1.0 - ty)), (0, 1, (1.0 - tx) * ty), (1, 1, tx * ty)] {
            let (cx, cy) = (bx as i64 + dx - i64::from(x0), by as i64 + dy - i64::from(y0));
            if k <= 0.0 || cx < 0 || cy < 0 || cx >= width as i64 || cy >= height as i64 {
                continue;
            }

            let i = cy as usize * width + cx as usize;
            let (Some(c), Some(px)) = (cover.get(i), orig.get(i * comps..(i + 1) * comps)) else { continue };
            for (a, v) in acc.iter_mut().zip(px) {
                *a += v * k;
            }
            acc[4] += c * k;
        }
    };

    data.par_chunks_mut((comps * width).max(1)).enumerate().for_each(|(row, line)| {
        for col in 0..width {
            if cover.get(row * width + col).is_none_or(|c| *c <= 0.0) {
                continue;
            }

            let (x, y) = ((x0 as usize + col) as f32, (y0 as usize + row) as f32);
            let mut acc = [0.0f32; 5];
            let n = line_reads(r) as i32;
            let step = r / n as f32;
            match op {
                Op::Line(d) => {
                    // Sample the midpoint of each stride to blend adjacent texels
                    let middle = (step - 1.0).max(0.0) / 2.0;
                    for s in -n..=n {
                        let t = s as f32 * step - s.signum() as f32 * middle;
                        sample(x + d[0] * t, y + d[1] * t, &mut acc);
                    }
                }
                Op::Warp { scale, seed, dir } => {
                    let noise_offset = |salt: u32| ((texel_noise(x, y, [0.0; 2], res, scale, seed ^ salt) - 0.5) * WARP_NOISE_GAIN).clamp(-1.0, 1.0) * r;
                    match dir {
                        Some(d) => {
                            let t = noise_offset(0);
                            sample(x + d[0] * t, y + d[1] * t, &mut acc);
                        }
                        None => sample(x + noise_offset(0), y + noise_offset(WARP_Y_SALT), &mut acc),
                    }
                }
                Op::Edge => {
                    let center = orig.get((row * width + col) * comps..(row * width + col + 1) * comps).unwrap_or(&[]);
                    let at = |dx: f32, dy: f32| {
                        let mut read = [0.0f32; 5];
                        sample(x + dx, y + dy, &mut read);
                        read
                    };
                    let (left, right, up, down) = (at(-r, 0.0), at(r, 0.0), at(0.0, -r), at(0.0, r));

                    // A side outside the UV island reads the texel itself: seams are not edges
                    let component = |read: &[f32; 5], k: usize| {
                        if read[4] > MIN_READ_WEIGHT { read[k] / read[4] } else { center.get(k).copied().unwrap_or(0.0) }
                    };
                    let magnitude = |k: usize| (component(&right, k) - component(&left, k)).hypot(component(&down, k) - component(&up, k)).min(1.0);

                    // Content stays premultiplied by its own coverage; masks are one value
                    let coverage = if comps == 4 { center.get(3).copied().unwrap_or(0.0) } else { 1.0 };
                    for (k, slot) in acc.iter_mut().enumerate().take(comps.min(3)) {
                        *slot = magnitude(k) * coverage;
                    }
                    if comps == 4 {
                        acc[3] = coverage;
                    }
                    acc[4] = 1.0;
                }
                Op::Slope { scale, seed } => {
                    let noise_height = |dx: f32, dy: f32| texel_noise(x, y, [dx, dy], res, scale, seed);
                    let probe = SLOPE_NOISE_PROBE;

                    // Downhill; a flat spot keeps its value
                    let downhill = Vec2::new(noise_height(-probe, 0.0) - noise_height(probe, 0.0), noise_height(0.0, -probe) - noise_height(0.0, probe));
                    let d = downhill.try_normalize().unwrap_or(Vec2::ZERO);
                    for s in 0..=n {
                        let t = s as f32 * step;
                        sample(x + d.x * t, y + d.y * t, &mut acc);
                    }
                }
                Op::Mosaic { alpha } => {
                    let center = |v: f32| ((v / r).floor() + 0.5) * r - 0.5;
                    sample(center(x), center(y), &mut acc);
                    if !alpha {
                        keep_coverage(&mut acc, comps, orig.get((row * width + col) * comps + 3));
                    }
                }
                Op::Fxaa { alpha } => {
                    let center = orig.get((row * width + col) * comps..(row * width + col + 1) * comps).unwrap_or(&[]);
                    fxaa_texel((x, y), comps, center, &mut acc, &sample);
                    if !alpha {
                        keep_coverage(&mut acc, comps, center.get(3));
                    }
                }
                Op::Mirror { mirror } => {
                    mirror_texel(&mirror, (x, y), (block_size, tile_size), comps, orig.get((row * width + col) * comps + comps - 1), &mut acc, &sample)
                }
                Op::Transform { transform, affine } => transform_texel(&transform, affine, (x, y), (block_size, tile_size), &mut acc, &sample),
                Op::SourceWarp(warp) => warp_texel((&warp, &warp_directions), (x, y), (res, comps), (block_size, tile_size), &mut acc, (&sample, &input)),
                Op::SourceSlopeBlur(slope) => slope_texel(&slope, (x, y), (res, comps), (block_size, tile_size), &mut acc, (&sample, &input)),
                Op::HeightToNormal(filter) => {
                    let center = orig.get((row * width + col) * comps..(row * width + col + 1) * comps).unwrap_or(&[]);
                    height_to_normal_texel(&filter, (x, y), (tile_size, center), &mut acc, &input);
                }
                Op::Kuwahara(kuwahara) => {
                    let radius = (kuwahara.radius.min(AnisotropicKuwahara::MAX_RADIUS) * res as f32 / FILTER_SIZE_RESOLUTION).max(MIN_FILTER_RADIUS);
                    kuwahara_texel(&kuwahara, (x, y), (radius, comps), &mut acc, (&sample, &input));
                }
                Op::ColorMatch(_)
                | Op::Blur(_)
                | Op::HighPass { .. }
                | Op::Bevel
                | Op::Glow(_)
                | Op::PreBlur
                | Op::Halo
                | Op::Shadow { .. }
                | Op::Outline(_)
                | Op::Distance
                | Op::Graph => {}
            }
            if acc[4] > MIN_READ_WEIGHT
                && let Some(px) = line.get_mut(col * comps..(col + 1) * comps)
            {
                for (slot, a) in px.iter_mut().zip(acc) {
                    *slot += (a / acc[4] - *slot) * opacity;
                }
            }
        }
    });
    data
}

/// The linear colors a filter input gives over the tile-aligned texel region, row by row
fn input_colors(
    inputs: &EvaluationInputs,
    source: &Source,
    (draw, channels, below): ((LayerId, usize), &[Channel], &Fields),
    (left, top, width, height): (u32, u32, u32, u32),
) -> Vec<[f32; 3]> {
    if width == 0 || height == 0 {
        return Vec::new();
    }

    let mut colors = vec![[0.0; 3]; (width * height) as usize];
    let horizontal_tiles = left / TILE..(left + width).div_ceil(TILE);
    colors.par_chunks_mut((TILE * width) as usize).enumerate().for_each(|(band, colors)| {
        let tile_y = top / TILE + band as u32;
        let band_top = tile_y * TILE;
        for tile_x in horizontal_tiles.clone() {
            let anchors = if matches!(source, Source::Anchor { .. }) { anchor_plan(inputs, draw, channels, tile_x, tile_y, Some(below)) } else { Vec::new() };
            let preview_tile = inputs.preview.and_then(|preview| preview.alpha.tile(tile_x, tile_y));

            for (x, y, offset) in tile_texels(inputs.gbuf, tile_x, tile_y) {
                if x < left || x - left >= width {
                    continue;
                }

                let index = ((y - band_top) * width + (x - left)) as usize;
                let Some(pixel) = colors.get_mut(index) else { continue };
                let mut texel = Texel::new(inputs, x, y, offset, stroke_at(preview_tile, offset));
                if !anchors.is_empty() {
                    texel.anchors_below(&anchors, draw);
                }

                *pixel = texel.source(source, &Projection::default(), Sampling::default(), ChannelKind::Color, None);
            }
        }
    });

    colors
}

/// Color Match's per-texel source or target colors (None: one color for the whole region)
type MatchColors = Option<Vec<[f32; 3]>>;

/// Color Match over premultiplied `data` (`comps` values a texel): each covered color moved from its source (the region's mean or its Input color) to its target (Target Color or its Image Input color), mixed in by `opacity`
fn color_match(data: &mut [f32], comps: usize, matcher: &ColorMatch, (sources, targets): (&MatchColors, &MatchColors), opacity: f32) {
    if comps != 4 || opacity <= 0.0 {
        return;
    }

    let source_color = if matcher.source_mode == SourceColorMode::Average { mean_region_color(data, matcher.target_color) } else { matcher.source_color };
    let source_pixels = if matcher.source_mode == SourceColorMode::Input { sources.as_deref() } else { None };
    let target_pixels = if matcher.target_mode == TargetColorMode::ImageInput { targets.as_deref() } else { None };

    if source_pixels.is_none() && target_pixels.is_none() {
        let prepared = PreparedColorMatch::new(*matcher, source_color, matcher.target_color);
        match_pixels(data, opacity, |_, color| prepared.apply(color));
    } else {
        match_pixels(data, opacity, |index, color| {
            let source = source_pixels.and_then(|pixels| pixels.get(index)).copied().unwrap_or(source_color);
            let target = target_pixels.and_then(|pixels| pixels.get(index)).copied().unwrap_or(matcher.target_color);
            matcher.apply(color, source, target)
        });
    }
}

fn match_pixels(data: &mut [f32], opacity: f32, remap: impl Fn(usize, [f32; 3]) -> [f32; 3] + Sync) {
    data.par_chunks_mut(4).enumerate().for_each(|(index, pixel)| {
        let [red, green, blue, alpha] = *pixel else { return };
        if alpha <= 0.0 || !alpha.is_finite() {
            return;
        }

        let moved = remap(index, [red, green, blue].map(|component| component / alpha));
        for (slot, value) in pixel.iter_mut().zip(moved) {
            *slot += (value * alpha - *slot) * opacity;
        }
    });
}

/// The mean of a premultiplied color region, or the fallback when no texel is covered
fn mean_region_color(data: &[f32], fallback: [f32; 3]) -> [f32; 3] {
    // Premultiplication weights the color by coverage
    let (color_sum, coverage_sum) = data
        .par_chunks(4)
        .fold(
            || ([0.0f64; 3], 0.0f64),
            |(mut colors, mut coverage), pixel| {
                if let [red, green, blue, alpha] = *pixel
                    && alpha > 0.0
                    && alpha.is_finite()
                {
                    for (sum, component) in colors.iter_mut().zip([red, green, blue]) {
                        *sum += f64::from(component);
                    }
                    coverage += f64::from(alpha);
                }

                (colors, coverage)
            },
        )
        .reduce(
            || ([0.0; 3], 0.0),
            |(left, left_coverage), (right, right_coverage)| ([left[0] + right[0], left[1] + right[1], left[2] + right[2]], left_coverage + right_coverage),
        );

    if coverage_sum > 0.0 { color_sum.map(|component| (component / coverage_sum) as f32) } else { fallback }
}

/// Height To Normal at texel `(x, y)` into `acc`: the 3×3 Sobel normal of the heights `height` reads, laid over normal `center` unless it overwrites it
fn height_to_normal_texel(
    filter: &HeightToNormal,
    (x, y): (f32, f32),
    (tile_size, center): ([u32; 2], &[f32]),
    acc: &mut [f32; 5],
    height: &dyn Fn(f32, f32) -> Option<f32>,
) {
    let (Some(own), [red, green, blue, cov]) = (height(x, y), center) else { return };

    if *cov <= 0.0 {
        return;
    }

    let slope = HeightToNormalMethod::Smooth.slope(|dx, dy| height(x + dx as f32, y + dy as f32).unwrap_or(own));
    let made = filter.normal_for_size(slope, tile_size).map(|value| value * 0.5 + 0.5);
    let packed = if filter.overwrite { made } else { texturecraft_core::blend::rnm([red, green, blue].map(|v| v / cov), made) };
    for (slot, value) in acc.iter_mut().zip(packed) {
        *slot = value * cov;
    }
    acc[3] = *cov;
    acc[4] = 1.0;
}

/// Gathered sample `acc` (premultiplied, then weight) recoloured over the texel's own coverage `own` (content only; a sample with no coverage leaves it)
fn keep_coverage(acc: &mut [f32; 5], comps: usize, own: Option<&f32>) {
    let Some(&own) = own.filter(|_| comps == 4) else { return };
    if acc[3] <= MIN_READ_WEIGHT {
        acc[4] = 0.0;
        return;
    }

    let scale = own * acc[4] / acc[3];
    for component in acc.iter_mut().take(3) {
        *component *= scale;
    }
    acc[3] = own * acc[4];
}

/// Sample rows (and columns) on each side of the middle Anisotropic Kuwahara reads its ellipse with at most
const KUWAHARA_STEPS: i32 = 6;

/// Below this, a structure tensor has no direction
const MIN_TENSOR: f32 = 1e-12;

/// How fast a Kuwahara sample's gaussian weight falls with its squared distance across the ellipse (e^-2 at the rim)
const KUWAHARA_FALLOFF: f32 = 2.0;

/// A spread of one in a sector, in 8-bit steps: what Anisotropic Kuwahara's sector weights are measured in
const KUWAHARA_SPREAD_SCALE: f32 = 255.0;

/// Anisotropic Kuwahara at texel `(x, y)` (`radius` texels, `comps` components) into `acc`: an ellipse along the gray's direction, its sectors' means weighed by their calm
fn kuwahara_texel(
    kuwahara: &AnisotropicKuwahara,
    (x, y): (f32, f32),
    (radius, comps): (f32, usize),
    acc: &mut [f32; 5],
    (sample, input): (Sample<'_>, Input<'_>),
) {
    // A straight value at an offset; None off the UV island
    let read = |fx: f32, fy: f32| -> Option<[f32; 4]> {
        let mut sum = [0.0f32; 5];
        sample(fx, fy, &mut sum);
        (sum[4] > MIN_READ_WEIGHT).then(|| std::array::from_fn(|k| if k < comps.min(4) { sum[k] / sum[4] } else { 0.0 }))
    };
    let gray = |fx: f32, fy: f32| if kuwahara.custom_input { input(fx, fy) } else { read(fx, fy).map(|px| fxaa_luma(&px[..comps.min(4)])) };

    // Structure tensor: the gray's gradients over a 3×3 grid spread by Tensor Smoothness, the middle weighing most
    let spread = kuwahara.tensor_reach() * radius;
    let (mut xx, mut xy, mut yy) = (0.0f32, 0.0f32, 0.0f32);
    for gy in -1i32..=1 {
        for gx in -1i32..=1 {
            let (px, py) = (x + gx as f32 * spread, y + gy as f32 * spread);
            let own = gray(px, py);
            let at = |dx: f32, dy: f32| gray(px + dx, py + dy).or(own);
            let (Some(left), Some(right), Some(up), Some(down)) = (at(-1.0, 0.0), at(1.0, 0.0), at(0.0, -1.0), at(0.0, 1.0)) else { continue };

            // Central differences over two texels
            let (dx, dy) = ((right - left) * 0.5, (down - up) * 0.5);

            // A 1-2-1 binomial kernel in each direction: the middle 4, the sides 2, the corners 1
            let weight = (4 >> (gx.abs() + gy.abs())) as f32;
            xx += weight * dx * dx;
            xy += weight * dx * dy;
            yy += weight * dy * dy;
        }
    }
    let root = ((xx - yy).powi(2) + 4.0 * xy * xy).sqrt();
    let clear = if xx + yy > MIN_TENSOR { root / (xx + yy) } else { 0.0 };

    // Strokes run across the steepest change; Anisotropy Angle turns the ellipse counterclockwise on screen
    let along = 0.5 * (2.0 * xy).atan2(xx - yy) + std::f32::consts::FRAC_PI_2 - kuwahara.angle.to_radians();
    let (sin, cos) = if along.is_finite() { along.sin_cos() } else { (0.0, 1.0) };
    let (major, minor) = kuwahara.axes(radius, if clear.is_finite() { clear } else { 0.0 });

    // Each sector's weighted sum, squared sum and weight
    let mut sums = [[0.0f32; 5]; AnisotropicKuwahara::SECTORS];
    let mut squares = [0.0f32; AnisotropicKuwahara::SECTORS];
    let steps = (major.ceil() as i32).clamp(1, KUWAHARA_STEPS);
    let exponent = kuwahara.sector_exponent();
    let colors = comps.min(3);
    for j in -steps..=steps {
        for i in -steps..=steps {
            let (u, v) = (i as f32 / steps as f32, j as f32 / steps as f32);
            let distance = u * u + v * v;
            if distance > 1.0 {
                continue;
            }

            let (ox, oy) = (u * major, v * minor);
            let Some(px) = read(x + ox * cos - oy * sin, y + ox * sin + oy * cos) else { continue };
            let falloff = (-KUWAHARA_FALLOFF * distance).exp();
            let heading = v.atan2(u);
            for (k, (sum, square)) in sums.iter_mut().zip(&mut squares).enumerate() {
                // The center contributes to every sector while other weights taper at sector boundaries
                let facing = (heading - k as f32 * std::f32::consts::TAU / AnisotropicKuwahara::SECTORS as f32).cos();
                let weight = if distance <= 0.0 {
                    falloff
                } else if facing > 0.0 {
                    falloff * facing.powf(exponent)
                } else {
                    continue;
                };

                for (slot, value) in sum.iter_mut().zip(&px) {
                    *slot += weight * value;
                }
                sum[4] += weight;
                *square += weight * px.iter().take(colors).map(|value| value * value).sum::<f32>();
            }
        }
    }

    // Weight low-variance sectors more and use logarithms to avoid overflow
    let sharpness = kuwahara.sharpness_exponent();
    let logs: [Option<f32>; AnisotropicKuwahara::SECTORS] = std::array::from_fn(|sector| {
        let (sum, square) = (sums.get(sector)?, squares.get(sector)?);
        (sum[4] > MIN_READ_WEIGHT).then(|| {
            let mean = sum.iter().take(colors).map(|value| (value / sum[4]).powi(2)).sum::<f32>();
            let spread = (square / sum[4] - mean).max(0.0).sqrt();
            -sharpness * (1.0 + KUWAHARA_SPREAD_SCALE * spread).ln()
        })
    });
    let Some(top) = logs.iter().flatten().copied().reduce(f32::max) else { return };
    let mut total = [0.0f32; 5];
    for (sum, log) in sums.iter().zip(&logs) {
        let Some(log) = log else { continue };
        let weight = (log - top).exp();
        for (slot, value) in total.iter_mut().zip(sum.iter().take(4)) {
            *slot += weight * value / sum[4];
        }
        total[4] += weight;
    }
    *acc = total;
}

/// Texels an FXAA edge search walks each way along an edge at most
const FXAA_SEARCH: i32 = 8;

/// The least luma contrast around a texel FXAA smooths
const FXAA_EDGE_MIN: f32 = 0.0312;

/// The least luma contrast around a texel FXAA smooths, as a share of its brightest neighbour
const FXAA_EDGE_RELATIVE: f32 = 0.125;

/// How much a lone texel (subpixel aliasing) is blended into its neighbours at most
const FXAA_SUBPIXEL: f32 = 0.75;

/// Luma of premultiplied texel components (a mask's value)
fn fxaa_luma(px: &[f32]) -> f32 {
    match px {
        [value] => *value,
        [r, g, b, ..] => lum([*r, *g, *b]),
        _ => 0.0,
    }
}

/// FXAA (the public luma-edge method) at texel `(x, y)` with components `center` into `acc`: read across its edge by how near the edge's end is
fn fxaa_texel((x, y): (f32, f32), comps: usize, center: &[f32], acc: &mut [f32; 5], sample: &dyn Fn(f32, f32, &mut [f32; 5])) {
    let own = fxaa_luma(center);

    // Luma at an offset from the texel; off the UV island the texel's own, so seams are not edges
    let luma = |dx: f32, dy: f32| {
        let mut read = [0.0f32; 5];
        sample(x + dx, y + dy, &mut read);
        if read[4] <= MIN_READ_WEIGHT {
            return own;
        }

        let mut px = [0.0f32; 4];
        for (slot, v) in px.iter_mut().zip(&read).take(comps.min(4)) {
            *slot = v / read[4];
        }
        fxaa_luma(&px[..comps.min(4)])
    };
    let (n, s, w, e) = (luma(0.0, -1.0), luma(0.0, 1.0), luma(-1.0, 0.0), luma(1.0, 0.0));
    let (hi, lo) = (own.max(n).max(s).max(w).max(e), own.min(n).min(s).min(w).min(e));
    let range = hi - lo;
    if !range.is_finite() || range < FXAA_EDGE_MIN.max(hi * FXAA_EDGE_RELATIVE) {
        return;
    }

    let (nw, ne, sw, se) = (luma(-1.0, -1.0), luma(1.0, -1.0), luma(-1.0, 1.0), luma(1.0, 1.0));

    // An edge running across (values changing down the rows) or down (values changing along them)
    let across = 2.0 * (n - 2.0 * own + s).abs() + (nw - 2.0 * w + sw).abs() + (ne - 2.0 * e + se).abs();
    let down = 2.0 * (w - 2.0 * own + e).abs() + (nw - 2.0 * n + ne).abs() + (sw - 2.0 * s + se).abs();
    let horizontal = across >= down;
    let (before, after) = if horizontal { (n, s) } else { (w, e) };
    let (sign, side) = if (before - own).abs() >= (after - own).abs() { (-1.0, before) } else { (1.0, after) };
    let (perp, along) = if horizontal { ([0.0, sign], [1.0, 0.0]) } else { ([sign, 0.0], [0.0, 1.0]) };

    // Walk the edge's midline both ways until its luma leaves the edge's
    let edge = 0.5 * (own + side);
    let enough = 0.25 * (side - own).abs();
    let walk = |way: f32| {
        let mut end = (FXAA_SEARCH as f32, 0.0);
        for step in 1..=FXAA_SEARCH {
            let t = step as f32 * way;
            let delta = luma(perp[0] * 0.5 + along[0] * t, perp[1] * 0.5 + along[1] * t) - edge;
            end = (step as f32, delta);
            if delta.abs() >= enough {
                break;
            }
        }
        end
    };
    let ((back, back_delta), (ahead, ahead_delta)) = (walk(-1.0), walk(1.0));
    let (nearest, delta) = if back < ahead { (back, back_delta) } else { (ahead, ahead_delta) };
    let edge_blend = if (delta < 0.0) != (own < edge) { 0.5 - nearest / (back + ahead) } else { 0.0 };

    // A texel unlike all its neighbours blends in by its own contrast (sides weigh twice the corners)
    let average = (2.0 * (n + s + w + e) + nw + ne + sw + se) / 12.0;
    let contrast = ((average - own).abs() / range).clamp(0.0, 1.0);
    let eased = crate::organic::smoothstep(0.0, 1.0, contrast);
    let blend = edge_blend.max(eased * eased * FXAA_SUBPIXEL);
    if blend > 0.0 {
        sample(x + perp[0] * blend, y + perp[1] * blend, acc);
    }
}

/// Mirror `mirror` at texel `(x, y)` into `acc`: the texel it reads in its UV tile (`res` texels from its `block`'s top left), or white on a debug axis
fn mirror_texel(
    mirror: &Mirror,
    (x, y): (f32, f32),
    (block, tile): ([u32; 2], [u32; 2]),
    comps: usize,
    alpha: Option<&f32>,
    acc: &mut [f32; 5],
    sample: &dyn Fn(f32, f32, &mut [f32; 5]),
) {
    let Some(([origin_x, origin_y], uv, size)) = tile_local((x, y), (block, tile)) else { return };
    let line = (Mirror::DEBUG_HALF_WIDTH * size[0] / FILTER_SIZE_RESOLUTION).max(MIN_FILTER_RADIUS) / size[0];
    if mirror.debug && mirror.on_axis(uv, line) {
        // Content stays premultiplied by its own coverage; masks are one value
        let cover = if comps == 4 { alpha.copied().unwrap_or(0.0) } else { 1.0 };
        for slot in acc.iter_mut().take(comps) {
            *slot = cover;
        }
        acc[4] = 1.0;
        return;
    }

    let [u, v] = mirror.source(uv);

    // Whole texels, so an even mirror copies texels exactly
    let at = |origin: f32, along: f32, extent: f32| origin + (along * extent - 0.5).round().clamp(0.0, extent - 1.0);
    sample(at(origin_x, u, size[0]), at(origin_y, v, size[1]), acc);
}

/// The top left of texel `(x, y)`'s UV tile (`tile` texels at its `block`'s top left), the texel centre's UV in it and the tile's size, None past the tile
fn tile_local((x, y): (f32, f32), (block, tile): ([u32; 2], [u32; 2])) -> Option<([f32; 2], [f32; 2], [f32; 2])> {
    let (block, size) = (block.map(|b| b.max(1) as f32), tile.map(|t| t.max(1) as f32));
    let origin = [(x / block[0]).floor() * block[0], (y / block[1]).floor() * block[1]];
    let local = [x - origin[0], y - origin[1]];
    if local[0] >= size[0] || local[1] >= size[1] {
        return None;
    }

    Some((origin, [(local[0] + 0.5) / size[0], (local[1] + 0.5) / size[1]], size))
}

/// Transform `transform` (whose read is `affine`) at texel `(x, y)` into `acc`: bilinear between the four texels round where it reads in its UV tile (`tile` texels per axis from its block's top left), each wrapped round the tile; where it does not repeat, a read past the tile counts as empty
fn transform_texel(
    transform: &TileTransform,
    (columns, shift): ([[f32; 2]; 2], [f32; 2]),
    (x, y): (f32, f32),
    (block, tile): ([u32; 2], [u32; 2]),
    acc: &mut [f32; 5],
    sample: &dyn Fn(f32, f32, &mut [f32; 5]),
) {
    let Some(([origin_x, origin_y], uv, size)) = tile_local((x, y), (block, tile)) else { return };

    // Texel space of the tile, centres at whole numbers
    let at = [0, 1].map(|axis| (columns[0][axis] * uv[0] + columns[1][axis] * uv[1] + shift[axis]) * size[axis] - 0.5);
    if !at.iter().all(|a| a.is_finite()) {
        return;
    }

    let (base_x, base_y) = (at[0].floor(), at[1].floor());
    let (tx, ty) = (at[0] - base_x, at[1] - base_y);
    let repeat = transform.repeat == RepeatMode::HorizontallyAndVertically;
    let mut total = [0.0f32; 5];
    for (dx, dy, k) in [(0.0, 0.0, (1.0 - tx) * (1.0 - ty)), (1.0, 0.0, tx * (1.0 - ty)), (0.0, 1.0, (1.0 - tx) * ty), (1.0, 1.0, tx * ty)] {
        if k <= 0.0 {
            continue;
        }

        let (cx, cy) = (base_x + dx, base_y + dy);
        let inside = (0.0..size[0]).contains(&cx) && (0.0..size[1]).contains(&cy);
        if !repeat && !inside {
            // Empty: no value, full weight
            total[4] += k;
            continue;
        }

        // One whole texel: the sample's own weights, so this matches its bilinear read
        let mut one = [0.0f32; 5];
        sample(origin_x + cx.rem_euclid(size[0]), origin_y + cy.rem_euclid(size[1]), &mut one);
        for (slot, value) in total.iter_mut().zip(one) {
            *slot += value * k;
        }
    }
    *acc = total;
}

/// Fixed-point scale of the blur. Integer running sums make a texel's result independent of
/// the region it is computed in, so tiles composited in any grouping agree exactly.
const FIX: f64 = (1u64 << 24) as f64;

/// Texels one parallel task of a neighbourhood filter handles at least. Compositing in frame slices filters regions of a few tiles: split per texel,
/// handing that little work to every thread costs far more than the work itself. Each texel is computed on its own, so the split does not change results.
const MIN_PARALLEL_TEXELS: usize = 1 << 14;

/// How many lines of `length` texels make a parallel task of at least [`MIN_PARALLEL_TEXELS`].
fn lines_per_task(length: usize) -> usize {
    (MIN_PARALLEL_TEXELS / length.max(1)).max(1)
}

/// Three running-sum box blurs (≈ Gaussian) of a `width × height` image along its rows, then its columns, each in parallel.
pub(crate) fn blur(data: &mut [f32], width: usize, height: usize, radius: usize) {
    blur_with_wrap(data, width, height, radius, (false, false));
}

fn blur_with_wrap(data: &mut [f32], width: usize, height: usize, radius: usize, wrap: (bool, bool)) {
    // Bound samples before fixed-point accumulation
    const MAX_INPUT_MAGNITUDE: f32 = 1e6;

    let to_fixed = |value: &f32| if value.is_finite() { (f64::from(value.clamp(-MAX_INPUT_MAGNITUDE, MAX_INPUT_MAGNITUDE)) * FIX).round() as i64 } else { 0 };
    let mut fixed: Vec<i64> = data.par_iter().with_min_len(MIN_PARALLEL_TEXELS).map(to_fixed).collect();
    blur_rows(&mut fixed, width, radius, wrap.0);

    let mut columns = vec![0; fixed.len()];
    transpose_into(&fixed, width, height, &mut columns, |value| value);
    drop(fixed);
    blur_rows(&mut columns, height, radius, wrap.1);
    transpose_into(&columns, height, width, data, |value| (value as f64 / FIX) as f32);
}

/// The box blurs `blur` runs along each axis
pub(crate) const BLUR_BOX_PASSES: usize = 3;

/// Three box blurs of radius `r` along every row (`w` long) of `data`.
fn blur_rows(data: &mut [i64], w: usize, r: usize, wrap: bool) {
    if w == 0 {
        return;
    }

    let pass = if wrap { box_line_wrapped } else { box_line };
    data.par_chunks_mut(w).with_min_len(lines_per_task(w)).for_each_init(
        || vec![0; w],
        |scratch, row| {
            let scratch = &mut scratch[..row.len()];
            for _ in 0..BLUR_BOX_PASSES / 2 {
                pass(row, scratch, r);
                pass(scratch, row, r);
            }
            if !BLUR_BOX_PASSES.is_multiple_of(2) {
                pass(row, scratch, r);
                row.copy_from_slice(scratch);
            }
        },
    );
}

/// One box blur of radius `r` of a line (texels past the ends count as 0).
fn box_line(src: &[i64], dst: &mut [i64], r: usize) {
    let n = (2 * r + 1) as i64;

    // Round the signed window mean consistently across axes
    let avg = |acc: i64| (2 * acc + n).div_euclid(2 * n);
    let mut acc: i64 = src.iter().take(r + 1).sum();
    for (i, d) in dst.iter_mut().enumerate() {
        *d = avg(acc);
        acc += src.get(i + r + 1).copied().unwrap_or(0);
        if i >= r {
            acc -= src.get(i - r).copied().unwrap_or(0);
        }
    }
}

/// One periodic box pass, including full periods when the kernel is wider than the line.
fn box_line_wrapped(source: &[i64], output: &mut [i64], radius: usize) {
    let period = source.len();
    let taps = 2 * radius + 1;
    let mut outgoing = (period - radius % period) % period;
    let mut incoming = (outgoing + taps % period) % period;
    let mut total = if taps >= period { source.iter().sum::<i64>() * (taps / period) as i64 } else { 0 };
    total += source[outgoing..].iter().chain(source).take(taps % period).sum::<i64>();

    for value in output {
        *value = (2 * total + taps as i64).div_euclid(2 * taps as i64);
        total += source[incoming] - source[outgoing];
        outgoing += 1;
        incoming += 1;
        if outgoing == period {
            outgoing = 0;
        }
        if incoming == period {
            incoming = 0;
        }
    }
}

/// Transpose the fixed-point rows, converting directly into the output representation.
fn transpose_into<T: Send>(src: &[i64], w: usize, h: usize, out: &mut [T], convert: impl Fn(i64) -> T + Sync) {
    if h > 0 {
        out.par_chunks_mut(h).with_min_len(lines_per_task(h)).enumerate().for_each(|(x, col)| {
            for (y, d) in col.iter_mut().enumerate() {
                *d = convert(src.get(y * w + x).copied().unwrap_or(0));
            }
        });
    }
}

/// Covered texels of tile (tx, ty): (x, y, offset inside the tile).
fn tile_texels(gbuf: &UvGBuffer, tx: u32, ty: u32) -> impl Iterator<Item = (u32, u32, usize)> + '_ {
    let (w, h) = (gbuf.width, gbuf.height);
    (0..TILE).flat_map(|ly| (0..TILE).map(move |lx| (lx, ly))).filter_map(move |(lx, ly)| {
        let (x, y) = (tx * TILE + lx, ty * TILE + ly);
        (x < w && y < h && gbuf.tri.get((y * w + x) as usize).is_some_and(|t| *t != NO_TRI)).then_some((x, y, (ly * TILE + lx) as usize))
    })
}

/// Live stroke alpha at offset `o` of a preview tile.
fn stroke_at(preview: Option<&[u16]>, o: usize) -> f32 {
    preview.and_then(|t| t.get(o)).map(|v| from_u16(*v)).unwrap_or(0.0)
}

/// Plan the stack below a draw when it reads anchors or the material under it
fn below_plan<'a>(
    inp: &EvaluationInputs<'a>,
    draw: (LayerId, usize),
    channels: &[Channel],
    (tile_x, tile_y): (u32, u32),
    fields: Option<&'a Fields>,
    lit: bool,
) -> Vec<Node<'a>> {
    if !lit && !reads_stack(inp.project, draw.0) {
        return Vec::new();
    }

    stack_plan_below(inp, draw, channels, (tile_x, tile_y), fields)
}

/// The channels of `channels` the stack below a draw evaluates for `job` and the anchor points `asked`: the job's
/// own channel, the asked anchors' channels, and what those read across channels, closed over: a channel's fill or
/// material source reading an anchor point on another channel adds it, and what masks, height masks, effects laid on
/// every channel and their image inputs read is added whichever channel is evaluated. Every channel where a layer
/// lights its base colour by its material. The others would come out of the stack unread, so leaving them out changes
/// nothing.
fn below_channels(project: &Project, ts: usize, channels: &[Channel], job: Job, asked: &[(LayerId, Channel)]) -> Vec<Channel> {
    let Ok(set) = project.texture_set(ts) else { return channels.to_vec() };
    let anchor_channel = |source: &Source| match source {
        Source::Anchor { channel, .. } => Some(*channel),
        _ => None,
    };
    let layers: Vec<&Layer> = project.render_tree(&set.stack).iter().filter_map(|id| project.layers.get(id)).collect();
    if layers.iter().any(|layer| layer.content_effects.iter().any(|effect| lights_material(&effect.kind))) {
        return channels.to_vec();
    }

    let mut wanted: Vec<Channel> = asked.iter().map(|(_, channel)| *channel).collect();
    if let Job::Content(channel) = job {
        wanted.push(channel);
    }
    let mut per_channel: Vec<(Channel, Channel)> = Vec::new();
    for layer in &layers {
        if layer.height_mask.enabled {
            wanted.push(Channel::Height);
        }
        if let LayerKind::Fill(fill) = &layer.kind {
            per_channel.extend(fill.sources.iter().filter_map(|(channel, source)| Some((*channel, anchor_channel(source)?))));
        }
        for effect in layer.mask.iter().flat_map(|mask| mask.effects.iter()).chain(&layer.content_effects) {
            wanted.extend(effect.inputs.values().filter_map(anchor_channel));
            match &effect.kind {
                EffectKind::Material(fill) => {
                    per_channel.extend(fill.sources.iter().filter_map(|(channel, source)| Some((*channel, anchor_channel(source)?))));
                }
                EffectKind::Compare { channel, .. } => wanted.push(*channel),
                kind => {
                    wanted.extend(kind.anchors_read().into_iter().map(|(_, channel)| channel));
                    if let EffectKind::Generator(generator) = kind
                        && generator.earlier_micro().is_some()
                    {
                        wanted.push(Channel::Height);
                    }
                }
            }
        }
    }

    // A channel evaluated reads its sources' anchor points on theirs, which may read on more
    while let Some(read) = per_channel.iter().find(|(channel, read)| wanted.contains(channel) && !wanted.contains(read)).map(|(_, read)| *read) {
        wanted.push(read);
    }
    channels.iter().copied().filter(|channel| wanted.contains(channel)).collect()
}

/// Plan the whole stack up to a draw, whatever the draw reads
fn stack_plan_below<'a>(
    inp: &EvaluationInputs<'a>,
    draw: (LayerId, usize),
    channels: &[Channel],
    (tile_x, tile_y): (u32, u32),
    fields: Option<&'a Fields>,
) -> Vec<Node<'a>> {
    let Ok(set) = inp.project.texture_set(inp.ts) else { return Vec::new() };
    let compare_effects = layer_mask(inp.project, draw.0).into_iter().flat_map(|mask| mask.effects.iter());
    let planned = compared_channels(compare_effects, channels.to_vec());
    plan_in(inp, &set.stack, &planned, tile_x, tile_y, 0, fields, DrawPlacement::default(), Some(draw))
}

/// Plan the stack below a draw for its anchor and Compare inputs
fn anchor_plan<'a>(
    inp: &EvaluationInputs<'a>,
    draw: (LayerId, usize),
    channels: &[Channel],
    tile_x: u32,
    tile_y: u32,
    fields: Option<&'a Fields>,
) -> Vec<Node<'a>> {
    below_plan(inp, draw, channels, (tile_x, tile_y), fields, false)
}

/// `channels` with every channel the Compare effects among `effects` compare added once
fn compared_channels<'e>(effects: impl IntoIterator<Item = &'e Effect>, mut channels: Vec<Channel>) -> Vec<Channel> {
    for effect in effects {
        if let EffectKind::Compare { channel, .. } = effect.kind
            && !channels.contains(&channel)
        {
            channels.push(channel);
        }
    }
    channels
}

/// Include material channels that masks read even when the set no longer exports them.
fn evaluation_channels(inp: &Inputs, mut channels: Vec<Channel>) -> Vec<Channel> {
    fn include_masks(project: &Project, layers: &[LayerId], depth: usize, channels: &mut Vec<Channel>) {
        if depth > texturecraft_core::project::MAX_DEPTH {
            return;
        }

        for &id in layers {
            if let Some(mask) = layer_mask(project, id).filter(|mask| mask.enabled) {
                for effect in mask.effects.iter().filter(|effect| effect.visible && effect.kind.reads_stack()) {
                    if let EffectKind::Compare { channel, .. } = effect.kind
                        && !channels.contains(&channel)
                    {
                        channels.push(channel);
                    }
                }
            }

            if let Some(layer) = project.content_layer(id).filter(|layer| !layer.children().is_empty()) {
                include_masks(project, layer.children(), depth + 1, channels);
            }
        }
    }

    if let Ok(set) = inp.project.texture_set(inp.ts) {
        include_masks(inp.project, &set.stack, 0, &mut channels);
    }

    channels
}

/// Whether layer `id` (its own mask, or the content it draws) reads the stack below it: an anchor point, or a compare mask's layer sides
pub(crate) fn reads_stack(p: &Project, id: LayerId) -> bool {
    p.layers.get(&id).is_some_and(Layer::reads_stack) || p.content_layer(id).is_some_and(Layer::reads_stack)
}

/// Whether the measured blend rules make `l` an effect layer on `channel`: a paint or fill layer (not a folder) with visible content effects that
/// blends the channel with `Passthrough`. Its content starts from the stack below it instead of from nothing (its own
/// paint or fill laid over that), its effects work on that, and the result takes the stack's place by the layer's
/// strength: a filter on such a layer filters what is below it. Without content effects the result is the same as a
/// normal blend.
fn starts_from_below(rules: BlendRules, l: &Layer, channel: Channel) -> bool {
    rules.is_measured() && !l.is_group() && l.content_effects.iter().any(|e| e.visible) && l.blend(channel).is_some_and(|b| b.mode == BlendMode::Passthrough)
}

/// The mask layer `id` draws with: its own, or an instance source's.
fn layer_mask(p: &Project, id: LayerId) -> Option<&Mask> {
    p.layers.get(&p.mask_owner(id))?.mask.as_ref()
}

/// Whether layer `id` (or, for a folder, a layer inside it) holds an anchor point: a visible one among its content effects,
/// or one inside its enabled mask.
fn holds_anchor(p: &Project, id: LayerId, depth: usize) -> bool {
    if depth > texturecraft_core::project::MAX_DEPTH {
        return false;
    }
    layer_mask(p, id).is_some_and(|m| m.enabled && mask_anchors(m).next().is_some())
        || p.content_layer(id).is_some_and(|l| {
            (!l.is_group() && l.content_effects.iter().any(|e| e.visible && matches!(e.kind, EffectKind::Anchor)))
                || l.children().iter().any(|c| holds_anchor(p, *c, depth + 1))
        })
}

/// Hidden layers still need fields when their anchors can be read by the measured stack.
fn contributes_fields(project: &Project, id: LayerId) -> bool {
    project.layers.get(&id).is_some_and(|layer| layer.visible) || project.rules.blend.is_measured() && holds_anchor(project, id, 0)
}

/// Layers of `list` in drawing order (bottom → top, folder and instanced folder contents after
/// their folder).
fn draw_order(inp: &EvaluationInputs, list: &[LayerId], depth: usize, place: DrawPlacement, visible_only: bool, out: &mut Vec<(LayerId, DrawPlacement)>) {
    if depth > texturecraft_core::project::MAX_DEPTH {
        return;
    }

    for id in list {
        out.push((*id, place));
        if visible_only && !inp.project.layers.get(id).is_some_and(|layer| layer.visible) {
            continue;
        }

        if let Some(layer) = inp.project.content_layer(*id).filter(|layer| !layer.children().is_empty()) {
            draw_order(inp, layer.children(), depth + 1, place.children(inp, *id, layer), visible_only, out);
        }
    }
}

/// What a field holds.
#[derive(Clone, Copy)]
enum Job<'a> {
    Mask(&'a Mask),
    Content(Channel),
}

/// A layer's mask or content channel after every neighbourhood filter of its stack, over `tiles`. With `cache`, the
/// filters of a chain holding a graph filter that reads the stack (their regions cover the whole set) are taken from
/// it or kept in it when they are the same whatever the tiles (see [`SetFieldCache`]).
#[allow(clippy::too_many_arguments)]
fn field(
    inp: &EvaluationInputs,
    channels: &[Channel],
    below: &Fields,
    (id, place): (LayerId, DrawPlacement),
    job: Job,
    tiles: &[(u32, u32)],
    (reader_margin, reader_wrap): (u32, bool),
    cache: Option<&Mutex<&mut SetFieldCache>>,
) -> Option<Arc<Field>> {
    let (effects, channel) = match job {
        Job::Mask(mask) => (&mask.effects, None),
        Job::Content(channel) => (&inp.project.content_layer(id)?.content_effects, Some(channel)),
    };
    let filters: Vec<(usize, f32, Op)> = neighbourhood_filters(effects, inp.tile_res(), channel).collect();

    // Each filter's region also holds what every filter above it reads around the tiles
    let mut margins: Vec<u32> = filters.iter().map(|&(_, radius, op)| filter_extent(radius, op, inp).1.div_ceil(TILE)).collect();
    for index in (0..margins.len().saturating_sub(1)).rev() {
        margins[index] = margins[index].saturating_add(margins[index + 1]);
    }

    // A wrapped dependency expands all lower stages across any crossed axis
    let own_wraps: Vec<bool> = filters.iter().map(|filter| wraps(effects, filter.0)).collect();
    let mut wrapping = own_wraps.clone();
    for index in (0..wrapping.len().saturating_sub(1)).rev() {
        wrapping[index] |= wrapping[index + 1];
    }

    // Only chains holding a graph filter that reads the stack (the others reach a few tiles around the block)
    let whole_set = filters.iter().any(|filter| matches!(filter.2, Op::Graph));
    let cache_slot = match job {
        Job::Mask(_) => FieldKey::mask(id, place.offset),
        Job::Content(channel) => FieldKey::content(id, channel, place.offset),
    }
    .in_instance(place.instance);

    // What the fields read: the layer, and every layer drawn before it when it reads the stack below
    let reads_below = reads_stack_below(inp, id, job);
    let deps_shared = below.iter().filter(|(key, _)| reads_below || field_layer(key) == id).all(|(_, field)| field.shared);
    // An instanced draw of a layer reading the stack reads other layers than its first draw: it is not kept
    let read = match &cache {
        Some(_) if whole_set && deps_shared && (place.instance == 0 || !reads_below) => fields_read(inp, id, reads_below),
        _ => None,
    };

    let mut previous: Option<(usize, Arc<Field>)> = None;
    let mut anchor_stages = Vec::new();
    for (stage, (((&filter, &margin), &wrap), &own_wrap)) in filters.iter().zip(&margins).zip(&wrapping).zip(&own_wraps).enumerate() {
        // Preserve only stages with anchors before the next filter overwrites their value
        if let Some((previous_index, previous_field)) = &previous {
            let records_anchor = effects
                .iter()
                .filter(|effect| effect.visible)
                .skip(previous_index + 1)
                .take(filter.0 - previous_index - 1)
                .any(|effect| matches!(effect.kind, EffectKind::Anchor));
            if records_anchor {
                anchor_stages.push((*previous_index, previous_field.clone()));
            }
        }

        // The last stage carries the stages kept for anchors, also in the cache
        let last = stage + 1 == filters.len();
        let region = region_around(inp, tiles, reader_margin.saturating_add(margin), reader_wrap || wrap)?;
        let start_shared = previous.as_ref().is_none_or(|(_, field)| field.shared);
        let shareable = region == (0, 0, inp.gbuf.width, inp.gbuf.height) && start_shared;
        let kept = match (&read, cache) {
            (Some((roots, tree)), Some(cache)) if shareable => cache.lock().unwrap_or_else(PoisonError::into_inner).get(inp, (cache_slot, stage), roots, tree),
            _ => None,
        };
        let filtered = match kept {
            Some(kept) if last && kept.anchor_stages.len() != anchor_stages.len() => {
                let mut field = Arc::unwrap_or_clone(kept);
                field.anchor_stages = std::mem::take(&mut anchor_stages);
                Arc::new(field)
            }
            Some(kept) => kept,
            None => {
                let start = previous.as_ref().map(|(index, field)| (*index, field.as_ref()));
                let mut filtered = filter_region(inp, channels, below, (id, place), job, effects, filter, own_wrap, region, start)?;
                filtered.shared &= shareable && deps_shared;

                // A whole-set chain is held as 16-bit steps where it can be
                if whole_set {
                    filtered.compact();
                }

                if last {
                    filtered.anchor_stages = std::mem::take(&mut anchor_stages);
                }

                let filtered = Arc::new(filtered);
                if let (Some((roots, tree)), Some(cache)) = (&read, cache)
                    && filtered.shared
                {
                    cache.lock().unwrap_or_else(PoisonError::into_inner).put(inp, (cache_slot, stage), roots, tree, &filtered);
                }
                filtered
            }
        };

        previous = Some((filter.0, filtered));
    }

    previous.map(|(_, field)| field)
}

/// The layer a field belongs to.
fn field_layer(key: &FieldKey) -> LayerId {
    match key {
        FieldKey::Mask(id, _) | FieldKey::Content(id, ..) | FieldKey::InstanceMask(id, ..) | FieldKey::InstanceContent(id, ..) => *id,
    }
}

/// Whether a field of layer `id` evaluates the stack below the layer (see [`stack_region`]): an effect layer starts
/// from it, anchor and compare readers read it, and lighting reads the material below. Otherwise it reads only the
/// layer's own fields.
fn reads_stack_below(inp: &Inputs, id: LayerId, job: Job) -> bool {
    let content = inp.project.content_layer(id);
    let effect_layer = match job {
        Job::Mask(_) => false,
        Job::Content(_) => content.is_some_and(|layer| Channel::ALL.iter().any(|channel| starts_from_below(inp.project.rules.blend, layer, *channel))),
    };
    let lit = content.is_some_and(|layer| layer.content_effects.iter().any(|effect| effect.visible && lights_material(&effect.kind)));
    effect_layer || lit || reads_stack(inp.project, id)
}

/// The layers a field of layer `id` is computed from, drawn as the returned roots arrange them: the layer itself, or
/// with `below` every layer drawn before it in the set (with their folders) as well. None when `id` is not drawn.
fn fields_read(inp: &EvaluationInputs, id: LayerId, below: bool) -> Option<(Vec<LayerId>, std::collections::BTreeSet<LayerId>)> {
    let roots = if below {
        let stack = inp.project.texture_set(inp.ts).ok()?;
        let mut order = Vec::new();
        draw_order(inp, &stack.stack, 0, DrawPlacement::default(), false, &mut order);
        let mut order: Vec<LayerId> = order.into_iter().map(|(layer, _)| layer).collect();
        let at = order.iter().position(|layer| *layer == id)?;
        order.truncate(at + 1);
        order
    } else {
        vec![id]
    };
    let tree = inp.project.render_tree(&roots);
    Some((roots, tree))
}

/// The tile-aligned texel region `(x0, y0, w, h)` around `tiles` plus `margin` tiles, clipped to the set; with `wrap`, an axis the margin crosses an edge of spans the whole set (the filter reads the far side there)
fn region_around(inp: &Inputs, tiles: &[(u32, u32)], margin: u32, wrap: bool) -> Option<(u32, u32, u32, u32)> {
    let (first_x, first_y) = tiles.iter().fold((u32::MAX, u32::MAX), |(min_x, min_y), tile| (min_x.min(tile.0), min_y.min(tile.1)));
    let (last_x, last_y) = tiles.iter().fold((0, 0), |(max_x, max_y), tile| (max_x.max(tile.0), max_y.max(tile.1)));
    let axis = |first: u32, last: u32, size: u32| {
        let end = last.saturating_add(1).saturating_add(margin).saturating_mul(TILE);
        if wrap && (first < margin || end > size) {
            return (0, size);
        }

        (first.saturating_sub(margin).saturating_mul(TILE), end.min(size))
    };
    let ((x0, x1), (y0, y1)) = (axis(first_x, last_x, inp.gbuf.width), axis(first_y, last_y, inp.gbuf.height));
    let (w, h) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
    (w > 0 && h > 0).then_some((x0, y0, w, h))
}

/// Whether the neighbourhood filter at `index` among the visible effects reads past the set's edges from the far side
fn wraps(effects: &[Effect], index: usize) -> bool {
    matches!(
        effects.iter().filter(|effect| effect.visible).nth(index).map(|effect| &effect.kind),
        Some(EffectKind::Filter(
            Filter::Blur { wrap: true, .. }
                | Filter::Bevel { wrap: true, .. }
                | Filter::DistanceBevel(Bevel { wrap: true, .. })
                | Filter::BevelSmooth(BevelSmooth { wrap: true, .. })
        ))
    )
}

/// `data` (`w` × `h` texels of `comps` values) with `pad_x` and `pad_y` texels added around it, read from the opposite side
fn wrap_pad(data: &[f32], comps: usize, (w, h): (usize, usize), (pad_x, pad_y): (usize, usize)) -> Vec<f32> {
    let (padded_w, padded_h) = (w + 2 * pad_x, h + 2 * pad_y);
    let mut out = vec![0.0f32; padded_w * padded_h * comps];
    out.par_chunks_mut(padded_w * comps).enumerate().for_each(|(y, row)| {
        let source_y = (y + h * pad_y.div_ceil(h.max(1)) - pad_y) % h.max(1);
        for (x, pixel) in row.chunks_mut(comps).enumerate() {
            let source_x = (x + w * pad_x.div_ceil(w.max(1)) - pad_x) % w.max(1);
            let at = (source_y * w + source_x) * comps;
            if let Some(source) = data.get(at..at + comps) {
                pixel.copy_from_slice(source);
            }
        }
    });
    out
}

/// The `w` × `h` texels inside [`wrap_pad`]'s border
fn unpad(data: &[f32], comps: usize, (w, h): (usize, usize), (pad_x, pad_y): (usize, usize)) -> Vec<f32> {
    let padded_w = w + 2 * pad_x;
    (pad_y..pad_y + h).flat_map(|y| data.get((y * padded_w + pad_x) * comps..(y * padded_w + pad_x + w) * comps).unwrap_or_default()).copied().collect()
}

/// A neighbourhood filter's radius in whole texels and how many texels around a texel it reads
fn filter_extent(radius: f32, op: Op, inputs: &Inputs) -> (u32, u32) {
    let longest_side = inputs.gbuf.width.max(inputs.gbuf.height);
    let block_reach = inputs.block_size().into_iter().max().unwrap_or(longest_side);
    filter_reach(radius, op, longest_side, block_reach)
}

/// [`filter_extent`] for a set whose longest side is `longest_side`, where a repeated sampled source can reach `block_reach` texels
fn filter_reach(radius: f32, op: Op, longest_side: u32, block_reach: u32) -> (u32, u32) {
    // Clamped so a hostile radius can't overflow the region arithmetic
    let radius_texels = radius.round().clamp(1.0, longest_side as f32) as u32;

    // Three box passes reach three radii and gathering filters reach one radius plus a bilinear texel
    // Mirror and transform can read across the whole block
    let reach = match op {
        Op::Mirror { .. } | Op::Transform { .. } => (radius_texels + 1).max(block_reach),
        _ if is_box_blur(op) => 3 * radius_texels,
        _ => radius_texels + 1,
    };

    // A shadow also reads the shapes it was moved from
    let moved = match op {
        Op::Shadow { offset: [dx, dy] } => dx.unsigned_abs().max(dy.unsigned_abs()).min(longest_side),
        _ => 0,
    };

    // Repeating a sampled source can read the opposite end of the output's UV tile
    let tiled_source = match op {
        Op::SourceWarp(warp) => Some(warp.source),
        Op::SourceSlopeBlur(slope) => Some(slope.source),
        _ => None,
    };
    let source_reach =
        if tiled_source.is_some_and(|source| source.mode != WarpSourceMode::DefaultNoise && source.tiling_factor() != 1.0) { block_reach } else { 0 };

    (radius_texels, (reach + moved).max(source_reach))
}

/// Whether neighbourhood filter `op` is computed from box blurs (the others gather samples)
fn is_box_blur(op: Op) -> bool {
    matches!(op, Op::Blur(_) | Op::HighPass { .. } | Op::Bevel | Op::Glow(_) | Op::PreBlur | Op::Halo | Op::Shadow { .. } | Op::Outline(_) | Op::Distance)
}

/// The stack up to and including neighbourhood filter `filter` over texel `region`, continued from `start` (the filter below's field) when given; `wrap` when the filter reads past the set's edges from the far side
#[allow(clippy::too_many_arguments)]
fn filter_region(
    inputs: &EvaluationInputs,
    channels: &[Channel],
    below: &Fields,
    (id, place): (LayerId, DrawPlacement),
    job: Job,
    effects: &[Effect],
    (index, radius, op): (usize, f32, Op),
    wrap: bool,
    (region_x, region_y, width, height): (u32, u32, u32, u32),
    start: Option<(usize, &Field)>,
) -> Option<Field> {
    let channel = match job {
        Job::Mask(_) => None,
        Job::Content(channel) => Some(channel),
    };

    let filter_effect = effects.iter().filter(|effect| effect.visible).nth(index);
    let filter = filter_effect.and_then(|effect| match &effect.kind {
        EffectKind::Filter(filter) => Some(filter),
        _ => None,
    });
    let opacity = filter_effect.map(|effect| effect.applied_blend(channel).opacity.clamp(0.0, 1.0)).unwrap_or(1.0);

    // Height To Normal makes the Normal only (and reads the layer's Height as its gray); other channels pass
    let heights = matches!(op, Op::HeightToNormal(_)) && channel == Some(Channel::Normal);
    let opacity = if matches!(op, Op::HeightToNormal(_)) && !heights { 0.0 } else { opacity };

    // Color Match moves colors only; other channels pass
    let opacity = if matches!(op, Op::ColorMatch(_)) && channel.map(Channel::kind) != Some(ChannelKind::Color) { 0.0 } else { opacity };
    let (radius_texels, reach) = filter_extent(radius, op, inputs);

    // Generator stages keep their ramp beside the mask stack below
    let generator = match (job, filter_effect.map(|effect| (&effect.kind, effect.blend))) {
        (Job::Mask(_), Some((EffectKind::Generator(generator), blend))) => Some((generator, blend)),
        _ => None,
    };
    let components = match job {
        Job::Mask(_) if generator.is_some() => GENERATOR_STAGE_COMPONENTS,
        Job::Mask(_) => 1,
        Job::Content(_) => 4,
    };

    // A graph reading the stack renders the region at once (see [`graph_region`])
    if let Op::Graph = op {
        let effect = filter_effect?;
        let (mut data, cooked) = graph_region(inputs, channels, below, (id, place), job, index, effect, (region_x, region_y, width, height), start)?;
        unpremultiply(&mut data, components);
        let data = FieldData::F32(data);
        return Some(Field {
            x0: region_x,
            y0: region_y,
            w: width,
            h: height,
            comps: components,
            data,
            grey: false,
            anchor_stages: Vec::new(),
            shared: cooked,
        });
    }

    // The gray the filter's image input reads (its first; the filters that read one have one)
    let input = filter_effect.zip(filter).and_then(|(effect, filter)| {
        // Color Match reads each input as linear color separately
        if matches!(filter, Filter::ColorMatch(_)) {
            return None;
        }

        ImageInput::of(filter).first().map(|input| effect.input(input))
    });

    let lit_prefix =
        channel == Some(Channel::BaseColor) && effects.iter().filter(|effect| effect.visible).take(index).any(|effect| lights_material(&effect.kind));

    // An effect layer's content starts from the stack below it (see [`starts_from_below`])
    let from_below = matches!(job, Job::Content(channel) if inputs.project.content_layer(id).is_some_and(|layer| starts_from_below(inputs.project.rules.blend, layer, channel)));

    // Evaluate the stack up to the filter, tile by tile (content premultiplied by coverage), and its image input
    let (region_right, region_bottom) = (region_x + width, region_y + height);
    let texel_count = width as usize * height as usize;
    let mut stack_values = vec![0.0f32; texel_count * components];
    let mut cover = vec![0.0f32; texel_count];
    let band = TILE as usize * width as usize;

    let below_channels = below_channels(inputs.project, inputs.ts, channels, job, &[]);
    let sample_band = |row: usize, (values, coverage): (&mut [f32], &mut [f32]), grays: &mut [f32]| {
        let tile_y = region_y / TILE + row as u32;
        for tile_x in region_x / TILE..region_right.div_ceil(TILE) {
            let draw = (id, place.instance);
            let lit_layer =
                if lit_prefix { plan_node(inputs, id, channels, tile_x, tile_y, 0, Some(below), false, place, None).filter(|node| node.lights) } else { None };
            let anchor_nodes = below_plan(inputs, draw, &below_channels, (tile_x, tile_y), Some(below), lit_layer.is_some() || from_below);
            let preview_tile = inputs.preview.and_then(|preview| preview.alpha.tile(tile_x, tile_y));
            let height_nodes = if heights { plan_in(inputs, &[id], &[Channel::Height], tile_x, tile_y, 0, Some(below), place, None) } else { Vec::new() };
            let mut mask = None;
            let mut nodes = Vec::new();
            let mut generator_maps = GeneratorMaps::default();
            match job {
                Job::Mask(layer_mask) => {
                    // The layer's own filtered content, for a compare of it (this mask's field is not built yet)
                    let mut mask_stack = mask_plan(inputs, id, layer_mask, tile_x, tile_y, Some(below), place);

                    generator_maps = mask_stack.effects.get(index).map(|effect| effect.maps.clone()).unwrap_or_default();
                    mask_stack.effects.truncate(index);
                    mask_stack.start = start;
                    mask = Some(mask_stack);
                }
                Job::Content(channel) => {
                    nodes = plan_in(inputs, &[id], &[channel], tile_x, tile_y, 0, Some(below), place, None);
                    if let Some(channel_plan) = nodes.first_mut().and_then(|node| node.chans.first_mut()) {
                        channel_plan.effects.truncate(index);
                        channel_plan.start = start;
                    }
                }
            }
            for (x, y, offset) in tile_texels(inputs.gbuf, tile_x, tile_y) {
                let mut texel = Texel::new(inputs, x, y, offset, stroke_at(preview_tile, offset));
                let stack_below = if anchor_nodes.is_empty() { None } else { Some(texel.anchors_below(&anchor_nodes, draw)) };

                if let Some(layer) = &lit_layer {
                    texel.light(layer);
                }

                let value = match (&mask, nodes.first()) {
                    (Some(mask_stack), _) => {
                        let ramp = generator.map_or(0.0, |(generator, _)| texel.generator_ramp(generator, &generator_maps));
                        let texture = generator.and_then(|(generator, _)| texel.generator_texture(generator)).unwrap_or(0.0);
                        [texel.mask(mask_stack), ramp, texture, 0.0]
                    }
                    (None, Some(node)) => match node.chans.first().and_then(|channel_plan| {
                        let below = stack_below.and_then(|acc| acc.below(channel_plan));
                        texel.content_over(&node.content, channel_plan, usize::MAX, below)
                    }) {
                        Some((color, coverage)) => [color[0] * coverage, color[1] * coverage, color[2] * coverage, coverage],
                        None => [0.0; 4],
                    },
                    (None, None) => [0.0; 4],
                };
                let offset_in_band = ((y % TILE) * width + (x - region_x)) as usize;
                if let Some(gray) = grays.get_mut(offset_in_band) {
                    *gray = match height_nodes.first() {
                        // Coverage brings signed height down to zero at the layer's edge
                        Some(node) => {
                            let mut height = Texel::new(inputs, x, y, offset, stroke_at(preview_tile, offset));
                            if !anchor_nodes.is_empty() {
                                height.anchors_below(&anchor_nodes, draw);
                            }

                            node.chans.first().and_then(|channel| height.content(&node.content, channel)).map_or(0.0, |(value, coverage)| value[0] * coverage)
                        }
                        None => input
                            .as_ref()
                            .map_or(1.0, |source| texel.source(source, &Projection::default(), Sampling::default(), ChannelKind::Scalar, None)[0])
                            .clamp(0.0, 1.0),
                    };
                }

                coverage[offset_in_band] = 1.0;
                values[offset_in_band * components..(offset_in_band + 1) * components].copy_from_slice(&value[..components]);
            }
        }
    };
    let bands = stack_values.par_chunks_mut(band * components).zip(cover.par_chunks_mut(band)).enumerate();
    let mut grays = Vec::new();
    if heights || input.is_some() {
        grays.resize(texel_count, 0.0);
        bands.zip(grays.par_chunks_mut(band)).for_each(|((row, values), gray)| sample_band(row, values, gray));
    } else {
        bands.for_each(|(row, values)| sample_band(row, values, &mut []));
    }

    // Color Match is independent of UV tile scale and can transform its input in place
    if let Op::ColorMatch(mut matcher) = op {
        if let Some(effect) = filter_effect.filter(|_| opacity > 0.0) {
            let read = |enabled: bool, input: ImageInput, uniform: &mut [f32; 3]| {
                if !enabled {
                    return None;
                }

                match effect.inputs.get(input.id) {
                    None => *uniform = [input.default; 3],
                    Some(Source::Uniform(color)) => *uniform = *color,
                    Some(source) => return Some(input_colors(inputs, source, ((id, place.instance), channels, below), (region_x, region_y, width, height))),
                }
                None
            };
            let sources = read(matcher.source_mode == SourceColorMode::Input, ImageInput::SOURCE_INPUT, &mut matcher.source_color);
            let targets = read(matcher.target_mode == TargetColorMode::ImageInput, ImageInput::TARGET_INPUT, &mut matcher.target_color);
            color_match(&mut stack_values, components, &matcher, (&sources, &targets), opacity);
        }

        unpremultiply(&mut stack_values, components);
        let data = FieldData::F32(stack_values);
        return Some(Field { x0: region_x, y0: region_y, w: width, h: height, comps: components, data, grey: false, anchor_stages: Vec::new(), shared: true });
    }

    // High pass centers on the channel's middle value (0 for signed channels like height)
    let middle = match job {
        Job::Content(channel) if channel.kind() == ChannelKind::Signed => 0.0,
        _ => 0.5,
    };

    // Filter High Pass in its working space and preserve color when only coverage changes
    let (space, highpass_alpha) = match (op, job) {
        (Op::HighPass { space, alpha }, Job::Content(channel)) if components == 4 => {
            (if channel.kind() == ChannelKind::Color { space } else { HighpassSpace::Working }, alpha)
        }
        _ => (HighpassSpace::Working, false),
    };
    let covered = highpass_alpha.then(|| stack_values.clone());
    recode(&mut stack_values, components, |rgb| space.encode(rgb));

    // A periodic box reads the original line directly on each pass
    let wrap_axes = (wrap && region_x == 0 && width == inputs.gbuf.width, wrap && region_y == 0 && height == inputs.gbuf.height);
    let pad_x = if matches!(op, Op::Distance) && wrap_axes.0 { reach.min(width) } else { 0 };
    let pad_y = if matches!(op, Op::Distance) && wrap_axes.1 { reach.min(height) } else { 0 };

    // A smaller UV tile has fewer texels per UV unit, so its filters reach fewer texels
    let (block_size, tiled) = match inputs.tile_grid() {
        Some(_) => (inputs.block_size(), true),
        None => ([inputs.gbuf.width, inputs.gbuf.height], false),
    };
    let filtered = |scale: f32| -> Vec<f32> {
        let tile_resolution = ((inputs.tile_res() as f32 * scale).round() as u32).max(1);
        if let Some((generator, blend)) = generator {
            let texture_set = inputs.project.texture_set(inputs.ts).map_or(inputs.tile_res(), |set| set.resolution);
            return generator_region(
                generator,
                (blend, inputs.project.rules.blend),
                opacity,
                &stack_values,
                &cover,
                (region_x, region_y, width, height),
                (tile_resolution, texture_set),
            );
        }

        let scaled = neighbourhood_filters(effects, tile_resolution, channel).find(|filter| filter.0 == index);
        let scaled_radius = scaled.map_or(radius_texels, |filter| filter.1.round().clamp(1.0, radius_texels as f32) as u32);
        if !is_box_blur(op) {
            let tile_size = if tiled { block_size.map(|side| ((side as f32 * scale).round() as u32).max(1)) } else { block_size };
            return gather(
                op,
                (&stack_values, &cover, &grays),
                components,
                (region_x, region_y, width, height),
                scaled_radius as f32,
                (tile_resolution, block_size, tile_size),
                opacity,
            );
        }

        // A distance transform needs samples from the opposite edge
        let pad = (pad_x as usize, pad_y as usize);
        let unpadded = (width as usize, height as usize);
        let (stack_values, cover, grays) = if pad == (0, 0) {
            (Cow::Borrowed(&stack_values), Cow::Borrowed(&cover), Cow::Borrowed(&grays))
        } else {
            let padded = |values: &[f32], components: usize| Cow::Owned(wrap_pad(values, components, unpadded, pad));
            (padded(&stack_values, components), padded(&cover, 1), if grays.is_empty() { Cow::Borrowed(&grays) } else { padded(&grays, 1) })
        };
        let (columns, rows, blur_radius) = (unpadded.0 + 2 * pad.0, unpadded.1 + 2 * pad.1, scaled_radius as usize);
        if let (Some((_, _, scaled_op @ (Op::Halo | Op::Shadow { .. }))), Some(filter)) = (scaled, filter) {
            let kind = channel.map_or(ChannelKind::Scalar, Channel::kind);
            let mut lit_values = stack_values.to_vec();
            halo(&mut lit_values, &cover, components, (columns, rows, blur_radius), (scaled_op, filter, kind), opacity);
            return if pad == (0, 0) { lit_values } else { unpad(&lit_values, components, unpadded, pad) };
        }

        if let (Some((_, _, Op::Distance)), Some(filter)) = (scaled, filter) {
            let mut distance_values = stack_values.to_vec();
            distance_filter(&mut distance_values, (&cover, &grays), components, (columns, rows), filter, tile_resolution, opacity);
            return if pad == (0, 0) { distance_values } else { unpad(&distance_values, components, unpadded, pad) };
        }

        if let Some((_, _, Op::Outline(outline))) = scaled {
            let mut outline_values = stack_values.to_vec();
            mask_outline(&mut outline_values, &cover, components, (columns, rows, blur_radius), &outline, opacity);
            return if pad == (0, 0) { outline_values } else { unpad(&outline_values, components, unpadded, pad) };
        }

        // A pre-blur takes the blur whole; the effect's opacity mixes its mapped result below
        let blurred_opacity = if matches!(op, Op::PreBlur) { 1.0 } else { opacity };
        let mut weights = cover.to_vec();
        blur_with_wrap(&mut weights, columns, rows, blur_radius, wrap_axes);
        let mut filtered_values = stack_values.to_vec();
        for component in 0..components {
            let mut sums: Vec<f32> =
                stack_values.par_chunks(components).with_min_len(MIN_PARALLEL_TEXELS).map(|pixel| pixel.get(component).copied().unwrap_or(0.0)).collect();
            blur_with_wrap(&mut sums, columns, rows, blur_radius, wrap_axes);
            filtered_values.par_chunks_mut(components).with_min_len(MIN_PARALLEL_TEXELS).zip(sums.par_iter()).zip(weights.par_iter()).for_each(
                |((pixel, sum), weight)| {
                    // Content is premultiplied, so the middle value is too (coverage itself is kept)
                    let coverage = if components == 4 { pixel.get(3).copied().unwrap_or(0.0) } else { 1.0 };
                    if *weight > MIN_READ_WEIGHT
                        && let Some(slot) = pixel.get_mut(component)
                    {
                        let (original, blurred) = (*slot, sum / weight);
                        let result = match op {
                            Op::Blur(Some(amount)) => original + amount * (original - blurred),
                            Op::HighPass { .. } if component < 3 => original - blurred + middle * coverage,
                            Op::HighPass { alpha: true, .. } => (original - blurred + 0.5).clamp(0.0, 1.0),

                            // Away from 0 by at most the value itself: 0 at the edge, full inside
                            Op::Bevel if component < 3 => original.signum() * original.abs().min((2.0 * blurred * original.signum() - original.abs()).max(0.0)),
                            Op::Glow(amount) if component < 3 => original + amount * blurred,
                            Op::HighPass { .. } | Op::Bevel | Op::Glow(_) => original,
                            _ => blurred,
                        };
                        *slot = original + (result - original) * blurred_opacity;
                    }
                },
            );
        }
        if matches!(op, Op::PreBlur)
            && let Some(filter) = filter
        {
            let kind = channel.map_or(ChannelKind::Scalar, Channel::kind);
            map_blurred(&mut filtered_values, &stack_values, components, filter, inputs.gradient(filter).as_deref(), kind, opacity);
        }
        if pad == (0, 0) { filtered_values } else { unpad(&filtered_values, components, unpadded, pad) }
    };

    // Each block keeps the result at its tile's scale (blocks are TILE aligned)
    let scales = &inputs.block_scales;
    let mut levels: Vec<f32> = (region_y..region_bottom)
        .step_by(TILE as usize)
        .flat_map(|y| (region_x..region_right).step_by(TILE as usize).map(move |x| (x, y)))
        .map(|(x, y)| scales.at(x, y))
        .collect();
    levels.sort_by(f32::total_cmp);
    levels.dedup();
    let (first, rest) = levels.split_first().map_or((1.0, &[][..]), |(first, rest)| (*first, rest));

    // A generator stage's field is the mask alone
    let field_components = if generator.is_some() { 1 } else { components };
    let mut result = filtered(first);
    for &scale in rest {
        let rescaled = filtered(scale);
        let row = width as usize * field_components;
        result.par_chunks_mut(row).zip(rescaled.par_chunks(row)).enumerate().for_each(|(y, (target_row, source_row))| {
            for (x, (target, source)) in target_row.chunks_mut(field_components).zip(source_row.chunks(field_components)).enumerate() {
                if scales.at(region_x + x as u32, region_y + y as u32) == scale {
                    target.copy_from_slice(source);
                }
            }
        });
    }

    // Laid on the new coverage first, so the decode divides by the alpha the colours now carry
    if let Some(before) = covered {
        recover(&mut result, &before, middle);
    }
    recode(&mut result, field_components, |rgb| space.decode(rgb));
    unpremultiply(&mut result, field_components);
    let data = FieldData::F32(result);
    Some(Field { x0: region_x, y0: region_y, w: width, h: height, comps: field_components, data, grey: false, anchor_stages: Vec::new(), shared: true })
}

/// A region's stack values, whether each texel was evaluated, and the anchor values asked for (see [`stack_region`]).
type StackRegion = (Vec<f32>, Vec<f32>, Vec<Vec<[f32; 3]>>);

/// One texel of a region: its position, its stack value and the anchor values recorded below it.
type RegionTexel = (u32, u32, [f32; 4], Vec<[f32; 3]>);

/// The stack of layer `id` up to effect `index` over texel `region` (content premultiplied by coverage), continued from
/// `start` when given, as a graph filter reading the stack reads it (see [`graph_region`]): one value per texel (1 for
/// a mask, 4 for content), whether each texel was evaluated, and the values of `asked` (an anchor point and channel
/// each) recorded below the layer.
#[allow(clippy::too_many_arguments)]
fn stack_region(
    inputs: &EvaluationInputs,
    channels: &[Channel],
    below: &Fields,
    (id, place): (LayerId, DrawPlacement),
    job: Job,
    index: usize,
    (region_x, region_y, width, height): (u32, u32, u32, u32),
    start: Option<(usize, &Field)>,
    asked: &[(LayerId, Channel)],
) -> StackRegion {
    let components = match job {
        Job::Mask(_) => 1,
        Job::Content(_) => 4,
    };
    let draw = (id, place.instance);

    // Content reading an anchor point inside the layer's own mask: the mask is evaluated first, recording it
    let own_mask = match job {
        Job::Content(_) => layer_mask(inputs.project, id).filter(|mask| mask_anchors(mask).any(|anchor| asked.iter().any(|(at, _)| *at == anchor))),
        Job::Mask(_) => None,
    };

    // An effect layer starts from the whole stack below it; anchor readers record what they read there
    let from_below = matches!(job, Job::Content(channel) if inputs.project.content_layer(id).is_some_and(|layer| starts_from_below(inputs.project.rules.blend, layer, channel)));
    let plans_below = from_below || !asked.is_empty();
    let below_channels = below_channels(inputs.project, inputs.ts, channels, job, asked);

    // Evaluate the stack up to the filter, tile by tile (content premultiplied by coverage)
    let (region_right, region_bottom) = (region_x + width, region_y + height);
    let region_tiles: Vec<(u32, u32)> =
        (region_y / TILE..region_bottom.div_ceil(TILE)).flat_map(|y| (region_x / TILE..region_right.div_ceil(TILE)).map(move |x| (x, y))).collect();
    let parts: Vec<Vec<RegionTexel>> = region_tiles
        .par_iter()
        .map(|&(tile_x, tile_y)| {
            let full = below_plan(inputs, draw, &below_channels, (tile_x, tile_y), Some(below), plans_below);
            let preview_tile = inputs.preview.and_then(|preview| preview.alpha.tile(tile_x, tile_y));
            let own_mask = own_mask.map(|mask| mask_plan(inputs, id, mask, tile_x, tile_y, Some(below), place));
            let mut mask = None;
            let mut nodes = Vec::new();
            match job {
                Job::Mask(layer_mask) => {
                    let mut mask_stack = mask_plan(inputs, id, layer_mask, tile_x, tile_y, Some(below), place);
                    mask_stack.effects.truncate(index);
                    mask_stack.start = start;
                    mask = Some(mask_stack);
                }
                Job::Content(channel) => {
                    nodes = plan_in(inputs, &[id], &[channel], tile_x, tile_y, 0, Some(below), place, None);
                    if let Some(channel_plan) = nodes.first_mut().and_then(|node| node.chans.first_mut()) {
                        channel_plan.effects.truncate(index);
                        channel_plan.start = start;
                    }
                }
            }
            tile_texels(inputs.gbuf, tile_x, tile_y)
                .map(|(x, y, offset)| {
                    let mut texel = Texel::new(inputs, x, y, offset, stroke_at(preview_tile, offset));
                    let stack_below = if full.is_empty() { None } else { Some(texel.anchors_below(&full, draw)) };
                    if let Some(own_mask) = &own_mask {
                        texel.mask(own_mask);
                    }

                    let value = match (&mask, nodes.first()) {
                        (Some(mask_stack), _) => [texel.mask(mask_stack), 0.0, 0.0, 0.0],
                        (None, Some(node)) => match node.chans.first().and_then(|channel_plan| {
                            let below = stack_below.and_then(|acc| acc.below(channel_plan));
                            texel.content_over(&node.content, channel_plan, usize::MAX, below)
                        }) {
                            Some((color, coverage)) => [color[0] * coverage, color[1] * coverage, color[2] * coverage, coverage],
                            None => [0.0; 4],
                        },
                        (None, None) => [0.0; 4],
                    };
                    let recorded = asked.iter().map(|(anchor, channel)| texel.anchored(*anchor, *channel)).collect();
                    (x, y, value, recorded)
                })
                .collect()
        })
        .collect();

    // Scatter into the region
    let texel_count = (width * height) as usize;
    let mut stack_values = vec![0.0f32; texel_count * components];
    let mut cover = vec![0.0f32; texel_count];
    let mut recorded: Vec<Vec<[f32; 3]>> = asked.iter().map(|(_, channel)| vec![channel.default_value(); texel_count]).collect();
    for (x, y, value, values) in parts.iter().flatten() {
        let texel = ((y - region_y) * width + (x - region_x)) as usize;
        if let (Some(covered), Some(pixel)) = (cover.get_mut(texel), stack_values.get_mut(texel * components..(texel + 1) * components)) {
            *covered = 1.0;
            pixel.copy_from_slice(&value[..components]);
        }
        for (image, value) in recorded.iter_mut().zip(values) {
            if let Some(slot) = image.get_mut(texel) {
                *slot = *value;
            }
        }
    }
    (stack_values, cover, recorded)
}

/// Most bytes [`batched_stack_region`] keeps for the channels still to come (values and coverage, as `f32`).
const STACK_BATCH_BUDGET: usize = 2 << 30;

/// What a stack kept by [`batched_stack_region`] was evaluated for: the fields below (by address: the fields of one
/// [`fields_of`]), the layer's draw, the filter, the region and the channel.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct StackBatchKey {
    below: usize,
    id: LayerId,
    instance: usize,
    offset: [u32; 2],
    index: usize,
    region: (u32, u32, u32, u32),
    channel: Channel,
}

impl StackBatchKey {
    fn new(below: &Fields, (id, place): (LayerId, DrawPlacement), index: usize, region: (u32, u32, u32, u32), channel: Channel) -> Self {
        let offset = [place.offset.scale.to_bits(), place.offset.rotation.to_bits()];
        Self { below: std::ptr::from_ref(below) as usize, id, instance: place.instance, offset, index, region, channel }
    }
}

/// [`stack_region`] of channel `channel`'s content up to its first filter (nothing started from a field, no anchor point
/// asked). The stack below the layer, its masks and what its anchor points record are the same on every channel, so
/// the layer's channels still to come that reach the same filter over the same region ([`stack_batch`]) are evaluated
/// with it, texel by texel, and kept for them; a channel kept by an earlier one is taken from there. Also gives the
/// channels kept for now (none when it was kept itself).
fn batched_stack_region(
    inputs: &EvaluationInputs,
    channels: &[Channel],
    below: &Fields,
    (id, place): (LayerId, DrawPlacement),
    channel: Channel,
    index: usize,
    region: (u32, u32, u32, u32),
) -> (StackRegion, Vec<Channel>) {
    let key = |channel| StackBatchKey::new(below, (id, place), index, region, channel);
    if let Some(kept) = inputs.stack_batches.lock().unwrap_or_else(PoisonError::into_inner).remove(&key(channel)) {
        return (kept, Vec::new());
    }

    let mut batch = stack_batch(inputs, channels, below, (id, place), channel, region);
    if batch.len() < 2 {
        return (stack_region(inputs, channels, below, (id, place), Job::Content(channel), index, region, None, &[]), Vec::new());
    }

    let mut regions = stack_regions(inputs, channels, below, (id, place), &batch, index, region).into_iter();
    let own = regions.next().unwrap_or_default();
    batch.remove(0);
    let mut kept = inputs.stack_batches.lock().unwrap_or_else(PoisonError::into_inner);
    for (channel, region) in batch.iter().zip(regions) {
        kept.insert(key(*channel), region);
    }
    (own, batch)
}

/// The channels [`batched_stack_region`] evaluates with `channel` (first): layer `id`'s channels after it in the order
/// their fields are built ([`field_channel_order`]) and not built yet, whose neighbourhood filters are the same stages
/// (the same effects reaching as far: their first is the same filter over the same region) and which start from the
/// stack below the layer as it does, as many as [`STACK_BATCH_BUDGET`] keeps. `channel` alone where a channel reads
/// another one's field (Height To Normal reads the Height's, lighting by the material the other channels'), and over a
/// region not starting on a tile (the batch writes whole tile rows).
fn stack_batch(
    inputs: &EvaluationInputs,
    channels: &[Channel],
    below: &Fields,
    (id, place): (LayerId, DrawPlacement),
    channel: Channel,
    (x0, y0, width, height): (u32, u32, u32, u32),
) -> Vec<Channel> {
    let mut batch = vec![channel];
    let Some(layer) = inputs.project.content_layer(id).filter(|_| x0 % TILE == 0 && y0 % TILE == 0) else { return batch };
    let effects = &layer.content_effects;
    let crossed =
        effects.iter().any(|effect| effect.visible && (lights_material(&effect.kind) || matches!(effect.kind, EffectKind::Filter(Filter::HeightToNormal(_)))));
    if crossed {
        return batch;
    }

    let stages = |channel| -> Vec<(usize, u32, bool)> {
        neighbourhood_filters(effects, inputs.tile_res(), Some(channel))
            .map(|(index, radius, op)| (index, filter_extent(radius, op, inputs).1, wraps(effects, index)))
            .collect()
    };
    let own = stages(channel);
    let from_below = starts_from_below(inputs.project.rules.blend, layer, channel);
    let built = |channel| {
        let key = FieldKey::content(id, channel, place.offset);
        below.contains_key(&key) || below.contains_key(&key.in_instance(place.instance))
    };
    let room = STACK_BATCH_BUDGET / (width as usize * height as usize * 5 * size_of::<f32>()).max(1);
    let order = field_channel_order(layer, channels);
    let after = order.into_iter().skip_while(|other| *other != channel).skip(1);
    batch.extend(
        after
            .filter(|other| {
                layer.channels.contains_key(other)
                    && !built(*other)
                    && starts_from_below(inputs.project.rules.blend, layer, *other) == from_below
                    && stages(*other) == own
            })
            .take(room),
    );
    batch
}

/// A tile row of [`stack_regions`]: its index, its coverage and each channel's values.
type RowSlices<'v> = (usize, &'v mut [f32], Vec<&'v mut [f32]>);

/// The texels of a tile [`stack_regions`] evaluated, and their values on each channel in turn.
type TileValues = (Vec<(u32, u32)>, Vec<[f32; 4]>);

/// What [`graph_region`] gives: the region's values, and whether they are exact (the graph was cooked).
pub(super) type GraphRegion = Option<(Vec<f32>, bool)>;

/// [`stack_region`] of the content of each of `batch` (channels of layer `id`, none started from a field or asked for
/// anchors) evaluated together: each texel evaluates the stack below the layer once, on every channel they read, and
/// the layer's content on each channel over it.
fn stack_regions(
    inputs: &EvaluationInputs,
    channels: &[Channel],
    below: &Fields,
    (id, place): (LayerId, DrawPlacement),
    batch: &[Channel],
    index: usize,
    (region_x, region_y, width, height): (u32, u32, u32, u32),
) -> Vec<StackRegion> {
    let draw = (id, place.instance);
    let from_below =
        inputs.project.content_layer(id).is_some_and(|layer| batch.iter().any(|channel| starts_from_below(inputs.project.rules.blend, layer, *channel)));
    let mut wanted: Vec<Channel> = Vec::new();
    for channel in batch {
        for read in below_channels(inputs.project, inputs.ts, channels, Job::Content(*channel), &[]) {
            if !wanted.contains(&read) {
                wanted.push(read);
            }
        }
    }
    let below_channels: Vec<Channel> = channels.iter().copied().filter(|channel| wanted.contains(channel)).collect();

    // Each tile row writes its own rows of every channel, its tiles evaluated in parallel
    let texel_count = width as usize * height as usize;
    let band = TILE as usize * width as usize;
    let mut values: Vec<Vec<f32>> = batch.iter().map(|_| vec![0.0f32; texel_count * 4]).collect();
    let mut cover = vec![0.0f32; texel_count];
    let mut rows: Vec<RowSlices> = cover.chunks_mut(band).enumerate().map(|(row, cover)| (row, cover, Vec::new())).collect();
    for channel_values in &mut values {
        for (row, chunk) in rows.iter_mut().zip(channel_values.chunks_mut(band * 4)) {
            row.2.push(chunk);
        }
    }
    let region_right = region_x + width;
    rows.into_par_iter().for_each(|(row, cover, mut row_values)| {
        let tile_y = region_y / TILE + row as u32;
        let tiles: Vec<TileValues> = (region_x / TILE..region_right.div_ceil(TILE))
            .into_par_iter()
            .map(|tile_x| {
                let full = below_plan(inputs, draw, &below_channels, (tile_x, tile_y), Some(below), from_below);
                let preview_tile = inputs.preview.and_then(|preview| preview.alpha.tile(tile_x, tile_y));
                let plans: Vec<Vec<Node>> = batch
                    .iter()
                    .map(|channel| {
                        let mut nodes = plan_in(inputs, &[id], &[*channel], tile_x, tile_y, 0, Some(below), place, None);
                        if let Some(channel_plan) = nodes.first_mut().and_then(|node| node.chans.first_mut()) {
                            channel_plan.effects.truncate(index);
                            channel_plan.start = None;
                        }
                        nodes
                    })
                    .collect();
                let mut at = Vec::new();
                let mut texel_values = Vec::new();
                for (x, y, offset) in tile_texels(inputs.gbuf, tile_x, tile_y) {
                    let mut texel = Texel::new(inputs, x, y, offset, stroke_at(preview_tile, offset));
                    let stack_below = if full.is_empty() { None } else { Some(texel.anchors_below(&full, draw)) };
                    let recorded = texel.anchors.len();
                    for nodes in &plans {
                        // each channel reads the anchors recorded below the layer, as evaluated alone
                        texel.anchors.truncate(recorded);
                        let content =
                            nodes.first().and_then(|node| node.chans.first().map(|channel_plan| (node, channel_plan))).and_then(|(node, channel_plan)| {
                                let below = stack_below.and_then(|acc| acc.below(channel_plan));
                                texel.content_over(&node.content, channel_plan, usize::MAX, below)
                            });
                        texel_values.push(match content {
                            Some((color, coverage)) => [color[0] * coverage, color[1] * coverage, color[2] * coverage, coverage],
                            None => [0.0; 4],
                        });
                    }
                    at.push((x, y));
                }
                (at, texel_values)
            })
            .collect();

        // Scatter into the row
        for (at, texel_values) in &tiles {
            for (k, &(x, y)) in at.iter().enumerate() {
                let texel = ((y - tile_y * TILE) * width + (x - region_x)) as usize;
                if let Some(covered) = cover.get_mut(texel) {
                    *covered = 1.0;
                }
                for (channel, channel_values) in row_values.iter_mut().enumerate() {
                    if let (Some(value), Some(pixel)) = (texel_values.get(k * batch.len() + channel), channel_values.get_mut(texel * 4..(texel + 1) * 4)) {
                        pixel.copy_from_slice(value);
                    }
                }
            }
        }
    });
    values.into_iter().map(|values| (values, cover.clone(), Vec::new())).collect()
}

/// Whether anchor point `anchor` sits inside a layer's mask (imported projects only).
fn in_a_mask(p: &Project, anchor: LayerId) -> bool {
    p.layers.values().any(|l| l.mask.as_ref().is_some_and(|m| m.effects.iter().any(|e| e.id == anchor)))
}

/// The visible anchor points inside a mask.
fn mask_anchors(m: &Mask) -> impl Iterator<Item = LayerId> + '_ {
    m.effects.iter().filter(|e| e.visible && matches!(e.kind, EffectKind::Anchor)).map(|e| e.id)
}

/// Mask `mask` of layer `id` up to effect `index` at the texels of `region` outside the UV islands (those `outside`
/// sends elsewhere), written into `given`: evaluated at the texel itself for what filters give there, with the surface
/// (position, normal, UV) of the nearest island texel for what fills, generators and graphs read (a graph laid on 1:1
/// at that texel) and that texel's paint.
#[allow(clippy::too_many_arguments)]
fn mask_outside(
    inp: &EvaluationInputs,
    channels: &[Channel],
    below: &Fields,
    (id, place): (LayerId, DrawPlacement),
    mask: &Mask,
    index: usize,
    (rx0, ry0, w, h): (u32, u32, u32, u32),
    start: Option<(usize, &Field)>,
    outside: &Outside,
    given: &mut [f32],
) {
    let (rx1, ry1) = (rx0 + w, ry0 + h);
    let region_tiles: Vec<(u32, u32)> = (ry0 / TILE..ry1.div_ceil(TILE)).flat_map(|y| (rx0 / TILE..rx1.div_ceil(TILE)).map(move |x| (x, y))).collect();
    let (gw, gh) = (inp.gbuf.width, inp.gbuf.height);
    let values: Vec<(usize, f32)> = region_tiles
        .par_iter()
        .flat_map_iter(|&(tx, ty)| {
            let mut out = Vec::new();
            let plans_for = |tx: u32, ty: u32| {
                let mut plan = mask_plan(inp, id, mask, tx, ty, Some(below), place);
                plan.effects.truncate(index);
                plan.start = start;
                let full = anchor_plan(inp, (id, place.instance), channels, tx, ty, Some(below));
                (plan, full)
            };
            let (plan, full) = plans_for(tx, ty);
            // the plans of the tiles holding the nearest island texels, where they lie in another tile
            let mut others: HashMap<(u32, u32), _> = HashMap::new();
            for ly in 0..TILE {
                for lx in 0..TILE {
                    let (x, y) = (tx * TILE + lx, ty * TILE + ly);
                    if x < rx0 || y < ry0 || x >= rx1 || y >= ry1 || x >= gw || y >= gh {
                        continue;
                    }
                    let i = ((y - ry0) * w + (x - rx0)) as usize;
                    let Some(src) = outside.source(i) else { continue };
                    if src == texturecraft_texel::dilate::NONE || src as usize == i {
                        continue;
                    }
                    let (sx, sy) = (rx0 + src % w, ry0 + src / w);
                    let surface = Texel::new(inp, sx, sy, 0, 0.0).coords();
                    // the paint of the nearest island texel: its tile's plan, at its place in that tile
                    let (stx, sty) = (sx / TILE, sy / TILE);
                    let (plan, full) = if (stx, sty) == (tx, ty) {
                        (&plan, &full)
                    } else {
                        let e = others.entry((stx, sty)).or_insert_with(|| plans_for(stx, sty));
                        (&e.0, &e.1)
                    };
                    let mut texel = Texel::new(inp, x, y, ((sy % TILE) * TILE + sx % TILE) as usize, 0.0);
                    texel.coords = Some(surface);
                    texel.surface_texel = Some((sx, sy));
                    if !full.is_empty() {
                        texel.anchors_below(full, (id, place.instance));
                    }
                    out.push((i, texel.mask(plan)));
                }
            }
            out
        })
        .collect();
    for (i, v) in values {
        if let Some(slot) = given.get_mut(i) {
            *slot = v;
        }
    }
}

/// What each texel of `region` outside the UV islands (`evaluated` is 0 there) shows a graph reading the stack: the nearest
/// island texel, never across the borders of a UV-tiled set's blocks; in an imported set padded across seams (3D), the
/// surface past the seam.
fn outside_of(inp: &EvaluationInputs, evaluated: &[f32], (rx0, ry0, w, h): (u32, u32, u32, u32)) -> Arc<Outside> {
    let covered: Vec<bool> = evaluated.iter().map(|c| *c > 0.0).collect();
    let whole = (rx0, ry0, w, h) == (0, 0, inp.gbuf.width, inp.gbuf.height);
    let block = match inp.tile_grid {
        Some(g) if whole => (w / g.cols.max(1), h / g.rows.max(1)),
        _ => (0, 0),
    };
    if whole && let Some(kept) = inp.kept_outside(&covered) {
        return kept;
    }
    let mut outside = Outside::new(&covered, (w, h), block);
    if whole
        && inp.project.rules.blend.is_measured()
        && let Ok(set) = inp.project.texture_set(inp.ts)
        && set.uv_padding == UvPaddingMode::Space3d
    {
        outside = outside.across_seams(inp.mesh, set.material, (w, h), block);
    }
    let outside = Arc::new(outside);
    if whole {
        inp.keep_outside(covered, &outside);
    }
    outside
}

/// Where a graph filter's result on a channel covers the layer (its alpha), measured on filters in a fill layer without
/// height or normal (the reference app's results).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Cover {
    /// The filter's coverage output for the channel, on any channel (a threshold whose alpha output passes its input's
    /// alpha through leaves height flat over an empty height).
    Alpha,
    /// A colour output's own alpha, on height and normal (a gradient filter passes its input's alpha, the stack's
    /// coverage, on).
    OutputAlpha,
    /// What the filter makes of the coverage below, held by its cook as the output's alpha, on height
    /// ([`GraphRef::filters_coverage`]): the result takes the content's place, coverage and all.
    Filtered,
    /// The whole layer, on height and normal, for a grey output of a graph that does not read the stack it runs on
    /// (a shut-line filter's height leaves −1 over an empty height, whatever is below).
    Whole,
    /// What the content below covers: in masks, on the other channels, and on height and normal for a grey output of a
    /// graph that reads its own stack (a bevel over an empty height leaves height flat).
    Below,
}

impl Cover {
    fn of(g: &GraphRef, channel: Channel, output: Option<&str>) -> Cover {
        if g.output_alphas.contains_key(&channel) {
            return Cover::Alpha;
        }
        if !matches!(channel.kind(), ChannelKind::Signed | ChannelKind::NormalMap) {
            return Cover::Below;
        }
        if g.filters_coverage(channel.kind(), output) {
            return Cover::Filtered;
        }
        if output.is_some_and(|o| g.colour_outputs.contains(o)) {
            return Cover::OutputAlpha;
        }
        // only the filter's own input (no channel named) counts: an input named after the channel it runs on reads that
        // channel like any other named input (a weathering filter's `height` input over an empty height lays its height
        // on whole)
        let own = g.inputs.values().any(|i| matches!(i, GraphInput::Stack { channel: None }));
        if own { Cover::Below } else { Cover::Whole }
    }
}

/// A graph filter (effect `index` of layer `id`, reading the stack) over texel `region`: the stack below it and what
/// else it reads (other channels, coverage, anchors) given to the graph as images, the graph rendered (or found among
/// the cooks), and its output laid over the stack with the effect's blending. Content comes back premultiplied (see
/// [`stack_region`]). A graph that could not be rendered leaves the stack as it is.
#[allow(clippy::too_many_arguments)]
/// The texel squares `(x0, y0, side)` of a UV-tiled set's tiles in its atlas, when it has more than one and region
/// `(x0, y0, w, h)` holds them all: a graph reading the stack, or the mesh 1:1, is cooked tile by tile there (see
/// [`GraphStore::cook_tiles_for`]).
fn uv_tiles_in(inp: &Inputs, (rx0, ry0, w, h): (u32, u32, u32, u32)) -> Option<Vec<(u32, u32, u32)>> {
    let set = inp.project.texture_set(inp.ts).ok()?;
    let grid = set.tile_grid()?;
    if grid.cols * grid.rows < 2 {
        return None;
    }
    let [block, _] = inp.block_size();
    let mut tiles = Vec::new();
    for &tile in &set.uv_tiles {
        let Some((bx, by)) = grid.block(tile) else { continue };
        let side = ((block as f32 * set.tile_scale(tile)).round() as u32).clamp(1, block);
        let (x0, y0) = (bx * block, by * block);
        if x0 < rx0 || y0 < ry0 || x0 + side > rx0 + w || y0 + side > ry0 + h {
            return None;
        }
        tiles.push((x0, y0, side));
    }
    (!tiles.is_empty()).then_some(tiles)
}

/// What a graph cooked tile by tile is given on UV tile `(x0, y0, side)`: its square of the region's images (`given`, read
/// from region corner `(rx0, ry0)`, `w` texels across), and the baked maps it or a graph nested in it reads under that
/// tile (they are kept for the whole set).
fn tile_cook(inp: &Inputs, graph: &GraphRef, given: &[(u32, Tex)], (rx0, ry0, w): (u32, u32, u32), (x0, y0, side): (u32, u32, u32)) -> TileCook {
    let (dx, dy, s, w) = ((x0 - rx0) as usize, (y0 - ry0) as usize, side as usize, w as usize);
    let mut cropped: Vec<(u32, Tex)> = given
        .iter()
        .map(|(k, image)| {
            let px = (0..s * s).map(|i| image.px.get((dy + i / s) * w + dx + i % s).copied().unwrap_or([0.0; 4])).collect();
            (*k, Tex { w: s, h: s, px })
        })
        .collect();
    let size = (inp.gbuf.width, inp.gbuf.height);
    for map in graph.baked_read() {
        let normal = map == BakedMap::Normal;
        let px = (0..s * s)
            .map(|i| {
                let (x, y) = (x0 + (i % s) as u32, y0 + (i / s) as u32);
                // normal maps with green pointing down, as the graph's own normals
                let texel = |v: [f32; 3]| [v[0], if normal { 1.0 - v[1] } else { v[1] }, v[2], 1.0];
                inp.baked.sample_working(map, x, y, size, &inp.block_scales).map_or(graphs::UNBAKED, texel)
            })
            .collect();
        cropped.push((graphs::baked_given(map), Tex { w: s, h: s, px }));
    }
    cropped.extend(inp.mesh_given(graph, (x0, y0, side, side), [s, s]));
    TileCook { origin: (x0, y0), side, given: cropped }
}

#[allow(clippy::too_many_arguments)]
fn graph_region(
    inp: &EvaluationInputs,
    channels: &[Channel],
    below: &Fields,
    (id, place): (LayerId, DrawPlacement),
    job: Job,
    index: usize,
    effect: &Effect,
    (rx0, ry0, w, h): (u32, u32, u32, u32),
    start: Option<(usize, &Field)>,
) -> GraphRegion {
    let EffectKind::Graph { graph, .. } = &effect.kind else { return None };
    let own = match job {
        Job::Mask(_) => None,
        Job::Content(c) => Some(c),
    };
    let anchors: Vec<(LayerId, Channel)> = graph
        .inputs
        .values()
        .filter_map(|i| match i {
            GraphInput::Anchor { anchor, channel, .. } => Some((*anchor, channel.or(own).unwrap_or(Channel::Height))),
            _ => None,
        })
        .collect();
    // A content stack evaluated with the layer's other channels ([`batched_stack_region`]): a channel after the first
    // was cooked with it
    let batched = match job {
        Job::Content(channel) if start.is_none() && anchors.is_empty() => Some(channel),
        _ => None,
    };
    let region = (rx0, ry0, w, h);
    if let Some(channel) = batched
        && let Some(kept) =
            inp.graph_batches.lock().unwrap_or_else(PoisonError::into_inner).remove(&StackBatchKey::new(below, (id, place), index, region, channel))
    {
        return kept;
    }
    let trace = inp.graphs.cook_trace();
    if let Some(emit) = &trace {
        (emit.line)(format!("Preparing {w}×{h} stack inputs for graph {:?} ({})", graphs::trace_name(&graph.name), own.map_or("mask", Channel::label)));
    }
    let comps = if own.is_some() { 4 } else { 1 };
    let over_stack = |(orig, cover, mut recorded): StackRegion| {
        // the graph reads the stack outside the UV islands too, where the reference app's stack holds values: there it
        // reads the nearest island texel's, not empty
        let outside = outside_of(inp, &cover, (rx0, ry0, w, h));
        // tangent space normals stay on their side of a seam
        let across = own != Some(Channel::Normal);
        let given_orig = match job {
            // under the measured rules a mask outside the islands holds what its fills and graphs give there (read at the
            // nearest island texel's surface), and the nearest island texel's paint: a filter blurring a line painted
            // along an island's border keeps it strongest at the border, as the reference does (measured on one project's
            // scleras, whose gradient is such a line blurred), not fading into an empty outside
            Job::Mask(mask) if !outside.is_empty() && inp.project.rules.blend.is_measured() => {
                let mut given = outside.filled(&orig, comps, true);
                mask_outside(inp, channels, below, (id, place), mask, index, (rx0, ry0, w, h), start, &outside, &mut given);
                given
            }
            _ => outside.filled(&orig, comps, across),
        };
        for image in &mut recorded {
            *image = outside.filled(image.as_flattened(), 3, across).as_chunks().0.to_vec();
        }
        let mut env = inp.render_env();
        // height through an output holding floating point values is read and given as it is (measured: a filter
        // multiplying the height by 1.296 leaves the flat surface where it was)
        env.signed =
            own.is_some_and(|c| c.kind() == ChannelKind::Signed && graph.output_for(c).flatten().is_some_and(|output| graph.float_outputs.contains(output)));
        let [across, down] = env.size;
        let working = inp.graphs.working_inputs(&graph.key);
        let n = (w * h) as usize;
        let at = |data: &[f32], i: usize, k: usize| data.get(i * comps + k).copied().unwrap_or(0.0);
        // another channel's stack up to the filter, when the graph reads one
        let mut others: BTreeMap<Channel, Vec<f32>> = BTreeMap::new();
        for i in graph.inputs.values() {
            if let GraphInput::Stack { channel: Some(c) } | GraphInput::StackAlpha { channel: Some(c) } = i
                && Some(*c) != own
                && own.is_some()
                && !others.contains_key(c)
            {
                let (values, _, _) = stack_region(inp, channels, below, (id, place), Job::Content(*c), index, (rx0, ry0, w, h), None, &[]);
                others.insert(*c, outside.filled(&values, 4, *c != Channel::Normal));
            }
        }
        let to_size = |t: Tex| if (t.w, t.h) == (across, down) { t } else { Tex::from_fn(across, down, |u, v| t.sample(u, v)) };
        let mut given: Vec<(u32, Tex)> = Vec::new();
        let mut next_anchor = 0;
        for (k, input) in &graph.inputs {
            let linear = working.contains(k);
            let image = match input {
                GraphInput::Stack { channel } => {
                    let c = channel.or(own);
                    // the filter's own input (no channel named); an input named after the channel the filter runs on reads the
                    // same stack but as a named input: 0 where nothing is below, opaque
                    let is_own = channel.is_none();
                    let data = if c == own { Some(&given_orig) } else { c.and_then(|c| others.get(&c)) };
                    let Some(data) = data else { continue };
                    let px = (0..n)
                        .map(|i| match c {
                            // a mask reads its value
                            None => {
                                let m = at(data, i, 0);
                                [m, m, m, 1.0]
                            }
                            Some(c) => {
                                let cov = at(data, i, 3);
                                // the filter's own input carries the stack's coverage as its alpha
                                let alpha = if is_own { cov.clamp(0.0, 1.0) } else { 1.0 };
                                if cov <= 0.0 {
                                    // nothing below: an input named after another channel reads 0; the filter's own reads the flat
                                    // surface on height and normal
                                    let empty = match c.kind() {
                                        ChannelKind::Signed if is_own => [0.5; 3],
                                        ChannelKind::NormalMap if is_own => [0.5, 0.5, 1.0],
                                        _ => [0.0; 3],
                                    };
                                    [empty[0], empty[1], empty[2], alpha]
                                } else {
                                    let straight = [at(data, i, 0) / cov, at(data, i, 1) / cov, at(data, i, 2) / cov];
                                    let g = graphs::channel_to_graph(c.kind(), straight, linear);
                                    [g[0], g[1], g[2], alpha]
                                }
                            }
                        })
                        .collect();
                    Tex { w: w as usize, h: h as usize, px }
                }
                GraphInput::StackAlpha { channel } => {
                    let c = channel.or(own);
                    let data = if c == own { Some(&given_orig) } else { c.and_then(|c| others.get(&c)) };
                    let Some(data) = data else { continue };
                    let px = (0..n).map(|i| if c.is_some() { at(data, i, 3) } else { 1.0 }).map(|a| [a, a, a, 1.0]).collect();
                    Tex { w: w as usize, h: h as usize, px }
                }
                GraphInput::Anchor { anchor, channel, levels } => {
                    // an anchor point inside a mask holds the mask's grey, whatever the channel
                    let read = if in_a_mask(inp.project, *anchor) { ChannelKind::Scalar } else { channel.or(own).unwrap_or(Channel::Height).kind() };
                    let Some(values) = recorded.get(next_anchor) else { continue };
                    next_anchor += 1;
                    let px = values
                        .iter()
                        .map(|v| {
                            let v = levels.map_or(*v, |l| per_unit(read, *v, |x| l.apply(x)));
                            let g = graphs::channel_to_graph(read, v, linear);
                            [g[0], g[1], g[2], 1.0]
                        })
                        .collect();
                    Tex { w: w as usize, h: h as usize, px }
                }
                _ => continue,
            };
            given.push((*k, image));
        }
        let use_ = GraphUse { set: inp.ts, id: effect.id, channel: own };
        if let Some(emit) = &trace {
            (emit.line)(format!("Stack inputs ready for graph {:?} ({})", graphs::trace_name(&graph.name), own.map_or("mask", Channel::label)));
        }
        let size = (inp.gbuf.width, inp.gbuf.height);
        let laid_on = |given: Vec<(u32, Tex)>| match uv_tiles_in(inp, (rx0, ry0, w, h)) {
            // a UV-tiled set: each tile cooked alone, on its share of the stack
            Some(tiles) => Given::Tiles(tiles.into_iter().map(|tile| tile_cook(inp, graph, &given, (rx0, ry0, w), tile)).collect()),
            None => {
                let mut given: Vec<(u32, Tex)> = given.into_iter().map(|(k, image)| (k, to_size(image))).collect();
                given.extend(inp.mesh_given(graph, (rx0, ry0, w, h), env.size));
                Given::Whole(given)
            }
        };
        let filtered = own.and_then(|c| graph.output_for(c).flatten().filter(|output| graph.filters_coverage(c.kind(), Some(output))));
        let cooked = if let Some(output) = filtered {
            // the stack's coverage (its image's alpha) as the graph reads a height
            let coverage = given.iter().map(|(k, image)| match graph.inputs.get(k) {
                Some(GraphInput::Stack { channel: None }) => {
                    let px = image.px.iter().map(|p| [0.5 + 0.5 * p[3], 0.5 + 0.5 * p[3], 0.5 + 0.5 * p[3], 1.0]).collect();
                    (*k, Tex { w: image.w, h: image.h, px })
                }
                _ => (*k, image.clone()),
            });
            let coverage = laid_on(coverage.collect());
            inp.graphs.cook_covered_for(use_.clone(), graph, &env, size, [&laid_on(given), &coverage], output)
        } else {
            match laid_on(given) {
                Given::Whole(given) => inp.graphs.cook_for(use_.clone(), graph, &env, &given),
                Given::Tiles(tiles) => inp.graphs.cook_tiles_for(use_.clone(), graph, &env, size, &tiles),
            }
        };
        // a cook that failed now (none, or the one the use read last) may be found later: not kept for other blocks
        let exact = !inp.graphs.has_problem(&use_);
        let Some(cooked) = cooked else { return Some((orig, exact)) };
        // The effect's blend on the channel it runs on (a mask's shared one)
        let blend = effect.applied_blend(own);
        let opacity = blend.opacity.clamp(0.0, 1.0);
        let mut data = orig.clone();
        match own {
            None => {
                let Some(plane) = cooked.output(graph.output.as_deref()) else { return Some((orig, exact)) };
                for i in 0..n {
                    if cover.get(i).copied().unwrap_or(0.0) <= 0.0 {
                        continue;
                    }
                    let (x, y) = (rx0 + i as u32 % w, ry0 + i as u32 / w);
                    let m = at(&orig, i, 0);
                    let g = graphs::at_texel(plane, x, y, size)[0];
                    if let Some(slot) = data.get_mut(i) {
                        *slot = m + (inp.project.rules.blend.blended1(blend.mode, m, g, true) - m) * opacity;
                    }
                }
            }
            Some(c) => {
                // a filter naming outputs for other channels leaves this one as it is
                let Some(output) = graph.output_for(c) else { return Some((orig, exact)) };
                let Some(plane) = cooked.output(output) else { return Some((orig, exact)) };
                let linear = cooked.is_linear(output);
                let alpha_plane = graph.output_alphas.get(&c).and_then(|a| cooked.output(Some(a)));
                let cover_rule = Cover::of(graph, c, output.or_else(|| cooked.outputs.keys().next().map(String::as_str)));
                for i in 0..n {
                    if cover.get(i).copied().unwrap_or(0.0) <= 0.0 {
                        continue;
                    }
                    let (x, y) = (rx0 + i as u32 % w, ry0 + i as u32 / w);
                    let cov = at(&orig, i, 3);
                    let v_in = if cov > 0.0 { [at(&orig, i, 0) / cov, at(&orig, i, 1) / cov, at(&orig, i, 2) / cov] } else { [0.0; 3] };
                    let g = graphs::at_texel(plane, x, y, size);
                    let a = match cover_rule {
                        Cover::Alpha => alpha_plane.map_or(1.0, |p| graphs::at_texel(p, x, y, size)[0].clamp(0.0, 1.0)),
                        Cover::OutputAlpha => g[3].clamp(0.0, 1.0),
                        Cover::Whole | Cover::Filtered => 1.0,
                        Cover::Below => cov,
                    };
                    let p = graphs::graph_to_channel(c.kind(), g, linear);
                    let (v, nc) = over_comps(c.components(), inp.project.rules.blend, stores_unit(inp, c), blend.mode, v_in, cov, p, a * opacity);
                    let nc = if cover_rule == Cover::Filtered { cov + (g[3].clamp(0.0, 1.0) - cov) * opacity } else { nc };
                    if let Some(px) = data.get_mut(i * 4..i * 4 + 4) {
                        px.copy_from_slice(&[v[0] * nc, v[1] * nc, v[2] * nc, nc]);
                    }
                }
            }
        }
        Some((data, exact))
    };
    let Some(channel) = batched else {
        return over_stack(stack_region(inp, channels, below, (id, place), job, index, region, start, &anchors));
    };
    let (stack, others) = batched_stack_region(inp, channels, below, (id, place), channel, index, region);
    if others.is_empty() {
        return over_stack(stack);
    }
    // The batch's other channels cook alongside, each on the stack kept for it, and keep what they give
    let (result, kept) = rayon::join(
        || over_stack(stack),
        || {
            others
                .par_iter()
                .map(|&other| (other, graph_region(inp, channels, below, (id, place), Job::Content(other), index, effect, region, None)))
                .collect::<Vec<_>>()
        },
    );
    let mut batches = inp.graph_batches.lock().unwrap_or_else(PoisonError::into_inner);
    for (other, kept) in kept {
        batches.insert(StackBatchKey::new(below, (id, place), index, region, other), kept);
    }
    result
}

/// Where working texel (`x`, `y`) of `inp` is, for pattern evaluation (as [`Texel::coords`] sees it outside a fill copy)
pub(crate) fn texel_coords(inp: &Inputs, grid: Option<TileGrid>, x: u32, y: u32) -> Coords {
    let gbuf = inp.gbuf;
    let mut coords = match gbuf.surface(inp.mesh, (y * gbuf.width + x) as usize) {
        Some(surface) => {
            let (center, radius) = mesh_frame(inp.bounds);
            Coords { uv: surface.uv, pos: (surface.pos - center) / radius, nrm: surface.nrm }
        }
        None => Coords { uv: Vec2::new((x as f32 + 0.5) / gbuf.width as f32, (y as f32 + 0.5) / gbuf.height as f32), pos: Vec3::ZERO, nrm: Vec3::Y },
    };

    // UV-tiled sets: projections see the mesh's own UVs (patterns repeat per tile)
    if let Some(grid) = grid
        && let Ok(set) = inp.project.texture_set(inp.ts)
    {
        coords.uv = Vec2::from(set.from_atlas(&grid, coords.uv.to_array()));
    }
    coords
}

/// What a generator's texture or custom grunge reads with nothing in its slot
const EMPTY_IMAGE_SLOT: Source = Source::Uniform([0.0; 3]);

/// The step Safe Rotation turns a Grayscale Conversion image by, so it keeps tiling seamlessly
const QUARTER_TURN_DEGREES: f32 = 90.0;

/// Values per texel of a generator stage's region: the stack below, the generator's ramp and its texture's gray
const GENERATOR_STAGE_COMPONENTS: usize = 3;

/// The mask over a region after a generator at its own resolution and blur: `stack` is (stack below, generator ramp, texture gray) per texel, sizes in texels per side
fn generator_region(
    generator: &Generator,
    (blend, rules): (BlendMode, BlendRules),
    opacity: f32,
    stack: &[f32],
    cover: &[f32],
    (region_x, region_y, width, height): (u32, u32, u32, u32),
    (uv_tile, texture_set): (u32, u32),
) -> Vec<f32> {
    let (columns, rows) = (width as usize, height as usize);
    let mut ramps: Vec<f32> = stack.par_chunks(GENERATOR_STAGE_COMPONENTS).map(|texel| texel.get(1).copied().unwrap_or(0.0)).collect();

    // Coarser than the UV tile: averaged over cells, then the blur around them
    let cell = generator.resolution.cell(uv_tile, texture_set) as usize;
    if cell > 1 {
        ramps = resampled_by_cells(&ramps, cover, (region_x as usize, region_y as usize, columns, rows), cell);
    }

    // The section controls act on the signal before the global blur, their own blur first
    if let Some(section) = generator.section_controls() {
        blur_over_cover(&mut ramps, cover, (columns, rows), sections::blur_radius_at(generator.kind, &section, uv_tile));
        ramps.par_iter_mut().for_each(|signal| *signal = sections::adjusted(generator.kind, &section, *signal));
    }

    // The texture blends over the adjusted signal, before the global blur
    if let Some(texture) = generator.texture_in_use() {
        ramps.par_iter_mut().zip(stack.par_chunks(GENERATOR_STAGE_COMPONENTS)).for_each(|(signal, texel)| {
            *signal = texture_layer::blended_over(texture, *signal, texel.get(2).copied().unwrap_or(0.0));
        });
    }

    blur_over_cover(&mut ramps, cover, (columns, rows), generator.applied_global().blur_radius_at(uv_tile).round() as usize);

    // Finished and blended over the stack below, like the generator effect itself
    stack
        .par_chunks(GENERATOR_STAGE_COMPONENTS)
        .zip(ramps.par_iter())
        .map(|(texel, ramp)| {
            let below = texel.first().copied().unwrap_or(0.0);
            let generated = finish_generator(generator, *ramp);
            below + (rules.blended1(blend, below, generated, true) - below) * opacity
        })
        .collect()
}

/// `values` blurred by three box passes of `radius`, weighted by `cover` so uncovered texels don't bleed in
fn blur_over_cover(values: &mut [f32], cover: &[f32], (columns, rows): (usize, usize), radius: usize) {
    if radius == 0 {
        return;
    }

    let mut weights = cover.to_vec();
    blur(&mut weights, columns, rows, radius);
    let mut sums: Vec<f32> = values.iter().zip(cover).map(|(value, covered)| value * covered).collect();
    blur(&mut sums, columns, rows, radius);
    values.par_iter_mut().zip(sums.par_iter().zip(weights.par_iter())).for_each(|(value, (sum, weight))| {
        if *weight > MIN_READ_WEIGHT {
            *value = sum / weight;
        }
    });
}

/// `values` averaged over `cell` × `cell` texel cells on the mesh (`cover`), read back bilinearly between cell centers.
fn resampled_by_cells(values: &[f32], cover: &[f32], (region_x, region_y, width, height): (usize, usize, usize, usize), cell: usize) -> Vec<f32> {
    // Cells are aligned to absolute texel positions, so a texel's cell is the same in every region
    let (first_column, first_row) = (region_x / cell, region_y / cell);
    let columns = (region_x + width).div_ceil(cell) - first_column;
    let rows = (region_y + height).div_ceil(cell) - first_row;

    // Each cell's coverage-weighted average, a row of cells at a time
    let averages: Vec<Option<f32>> = (0..rows)
        .into_par_iter()
        .flat_map_iter(|row| {
            let mut sums = vec![(0.0f32, 0.0f32); columns];
            let first_y = ((first_row + row) * cell).saturating_sub(region_y);
            let last_y = ((first_row + row + 1) * cell).saturating_sub(region_y).min(height);
            for y in first_y..last_y {
                for x in 0..width {
                    let texel = y * width + x;
                    let covered = cover.get(texel).copied().unwrap_or(0.0);
                    if let Some((sum, weight)) = sums.get_mut((region_x + x) / cell - first_column) {
                        *sum += values.get(texel).copied().unwrap_or(0.0) * covered;
                        *weight += covered;
                    }
                }
            }
            sums.into_iter().map(|(sum, weight)| (weight > MIN_READ_WEIGHT).then_some(sum / weight))
        })
        .collect();
    let average = |column: isize, row: isize| -> Option<f32> {
        let column = column.clamp(0, columns as isize - 1) as usize;
        let row = row.clamp(0, rows as isize - 1) as usize;
        averages.get(row * columns + column).copied().flatten()
    };

    let cell_size = cell as f32;
    (0..height)
        .into_par_iter()
        .flat_map_iter(|y| (0..width).map(move |x| (x, y)))
        .map(|(x, y)| {
            // Position in cells, relative to the first cell's center
            let cell_x = ((region_x + x) as f32 + 0.5) / cell_size - 0.5 - first_column as f32;
            let cell_y = ((region_y + y) as f32 + 0.5) / cell_size - 0.5 - first_row as f32;
            let (left, top) = (cell_x.floor(), cell_y.floor());
            let (offset_x, offset_y) = (cell_x - left, cell_y - top);
            let (left, top) = (left as isize, top as isize);
            let corners = [
                (left, top, (1.0 - offset_x) * (1.0 - offset_y)),
                (left + 1, top, offset_x * (1.0 - offset_y)),
                (left, top + 1, (1.0 - offset_x) * offset_y),
                (left + 1, top + 1, offset_x * offset_y),
            ];
            let (sum, weight) = corners.iter().fold((0.0, 0.0), |(sum, weight), &(column, row, corner_weight)| match average(column, row) {
                Some(value) => (sum + value * corner_weight, weight + corner_weight),
                None => (sum, weight),
            });
            if weight > MIN_READ_WEIGHT { sum / weight } else { values.get(y * width + x).copied().unwrap_or(0.0) }
        })
        .collect()
}

/// A generator's (possibly blurred) ramp after balance, contrast, invert and offset (the light controls invert their shading themselves)
fn finish_generator(generator: &Generator, ramp: f32) -> f32 {
    let value = generator.applied_global().apply(ramp);
    let value = if generator.invert && generator.light.is_none() { 1.0 - value } else { value };
    let offset = if generator.offset.is_finite() { generator.offset } else { 0.0 };
    (value + offset).clamp(0.0, 1.0)
}

/// Straight colours a colour space map must leave alone to be the identity
const IDENTITY_PROBE: [f32; 3] = [0.25, 0.5, 0.75];

/// Premultiplied content `data` (four components a texel) with each straight color mapped by `map` (nothing for masks or an identity space)
fn recode(data: &mut [f32], comps: usize, map: impl Fn([f32; 3]) -> [f32; 3] + Sync) {
    if comps != 4 || map(IDENTITY_PROBE) == IDENTITY_PROBE {
        return;
    }

    data.par_chunks_mut(4).for_each(|pixel| {
        if let [r, g, b, a] = pixel
            && *a > MIN_READ_WEIGHT
        {
            let mapped = map([*r / *a, *g / *a, *b / *a]);
            [*r, *g, *b] = mapped.map(|component| component * *a);
        }
    });
}

/// Premultiplied content `data` whose coverage a Highpass changed: its colors laid on the new coverage (mid gray where there was none, as `before`)
fn recover(data: &mut [f32], before: &[f32], mid: f32) {
    data.par_chunks_mut(4).zip(before.par_chunks(4)).for_each(|(pixel, old)| {
        let (Some(&own), Some(&new)) = (old.get(3), pixel.get(3)) else { return };
        let scale = if own > MIN_READ_WEIGHT { new / own } else { 0.0 };
        for component in pixel.iter_mut().take(3) {
            *component = if own > MIN_READ_WEIGHT { *component * scale } else { mid * new };
        }
    });
}

/// Below this cover a texel is empty and has no straight colour
pub(crate) const MIN_ALPHA: f32 = 1e-5;

/// The blurred value a precise halo is solid from
const PRECISE_EDGE: f32 = 0.5;

/// How soft a full spread leaves a halo: its least hardness
const HALO_SOFTEST: f32 = 0.01;

/// The shapes' blurred share at their edge
const OUTLINE_EDGE_SHARE: f32 = 0.5;

/// Lay halo glow or drop shadow `filter` (`op` its move) over premultiplied `data` in the tint of a channel of `kind`, mixed in by `opacity`
fn halo(
    data: &mut [f32],
    cover: &[f32],
    comps: usize,
    (width, height, radius): (usize, usize, usize),
    (op, filter, kind): (Op, &Filter, ChannelKind),
    opacity: f32,
) {
    let (inner, precise, spread, strength, color, mask_white) = match *filter {
        Filter::HaloGlow { on_mask, precise, width, spread, opacity, color } => (width < 0.0, precise, spread, opacity, color, on_mask),
        Filter::DropShadow { spread, opacity, color, .. } => (false, false, spread, opacity, color, true),
        _ => return,
    };

    // Rec. 709 luminance, unlike `lum`'s weights on purpose
    let luminance = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2];
    let tint = match (comps, kind) {
        (4, ChannelKind::Color) => color,
        (4, _) => [luminance; 3],
        _ if mask_white => [1.0; 3],
        _ => [luminance; 3],
    };

    // The shapes: the content's coverage or the mask's value (the outside of them for an inner glow)
    let shape = |texel: usize| {
        let value = data.get(texel * comps + comps - 1).copied().unwrap_or(0.0);
        let value = if value.is_finite() { value.clamp(0.0, 1.0) } else { 0.0 };
        if inner { 1.0 - value } else { value }
    };
    let offset = match op {
        Op::Shadow { offset } => offset,
        _ => [0, 0],
    };
    let moved = |texel: usize| -> Option<usize> {
        let (x, y) = ((texel % width.max(1)) as i64 - i64::from(offset[0]), (texel / width.max(1)) as i64 - i64::from(offset[1]));
        (x >= 0 && y >= 0 && (x as usize) < width && (y as usize) < height).then(|| y as usize * width + x as usize)
    };
    let texels = width * height;
    let mut weights: Vec<f32> = (0..texels).map(|texel| moved(texel).and_then(|from| cover.get(from).copied()).unwrap_or(0.0)).collect();
    let mut sums: Vec<f32> = (0..texels).map(|texel| moved(texel).map_or(0.0, |from| shape(from) * cover.get(from).copied().unwrap_or(0.0))).collect();
    blur(&mut weights, width, height, radius);
    blur(&mut sums, width, height, radius);

    let hardness = (1.0 - spread.clamp(0.0, 1.0)).max(HALO_SOFTEST);
    let strength = strength.clamp(0.0, 1.0);
    data.par_chunks_mut(comps).zip(sums.par_iter().zip(weights.par_iter())).for_each(|(pixel, (sum, weight))| {
        let blurred = if *weight > MIN_READ_WEIGHT { (sum / weight).clamp(0.0, 1.0) } else { 0.0 };
        let shaped = if precise { crate::organic::smoothstep(0.0, PRECISE_EDGE, blurred) } else { blurred };
        let glow = (shaped / hardness).min(1.0) * strength;
        let cov = pixel.last().copied().unwrap_or(0.0).clamp(0.0, 1.0);
        let mut before = [0.0f32; 4];
        for (was, value) in before.iter_mut().zip(pixel.iter()) {
            *was = *value;
        }
        if inner {
            // Inside the shapes, towards the tint (content premultiplied by its coverage)
            let weight = if comps == 4 { glow } else { glow * cov };
            for (slot, tint) in pixel.iter_mut().zip(tint).take(comps.min(3)) {
                let target = if comps == 4 { tint * cov } else { tint };
                *slot += (target - *slot) * weight;
            }
        } else {
            // Under the shapes: it shows where they leave room
            let under = glow * (1.0 - cov);
            for (slot, tint) in pixel.iter_mut().zip(tint).take(comps.min(3)) {
                *slot += tint * under;
            }
            if comps == 4
                && let Some(alpha) = pixel.get_mut(3)
            {
                *alpha += under;
            }
        }
        for (slot, was) in pixel.iter_mut().zip(before) {
            *slot = was + (*slot - was) * opacity;
        }
    });
}

/// Lay Mask Outline `outline` over premultiplied `data` (shapes of content from its luminance), mixed in by `opacity`
fn mask_outline(data: &mut [f32], cover: &[f32], comps: usize, (width, height, radius): (usize, usize, usize), outline: &MaskOutline, opacity: f32) {
    let value = |pixel: &[f32]| match pixel {
        [r, g, b, alpha] if *alpha > MIN_ALPHA => lum([r / alpha, g / alpha, b / alpha]),
        [value] => *value,
        _ => 0.0,
    };
    let inside: Vec<bool> = data.par_chunks(comps).zip(cover.par_iter()).map(|(pixel, covered)| *covered > 0.0 && outline.inside(value(pixel))).collect();
    let fade_curve = outline.fade_curve();
    let mut weights = cover.to_vec();
    let mut sums: Vec<f32> = inside.par_iter().zip(cover.par_iter()).map(|(inside, covered)| if *inside { *covered } else { 0.0 }).collect();
    blur(&mut weights, width, height, radius);
    blur(&mut sums, width, height, radius);
    data.par_chunks_mut(comps).zip(inside.par_iter()).zip(sums.par_iter().zip(weights.par_iter())).for_each(|((pixel, inside), (sum, weight))| {
        // The shapes' share around a texel is a half at their edge and none (outside) or all (inside) past the band
        let share = if *weight > MIN_READ_WEIGHT { (sum / weight).clamp(0.0, 1.0) } else { 0.0 };
        let closeness = if *inside { (1.0 - share) / OUTLINE_EDGE_SHARE } else { share / OUTLINE_EDGE_SHARE };
        let band = outline.band(fade_curve, *inside, closeness);

        // Content is premultiplied by its coverage, which stays
        let cov = if comps == 4 { pixel.get(3).copied().unwrap_or(0.0) } else { 1.0 };
        for slot in pixel.iter_mut().take(comps.min(3)) {
            let before = if comps == 4 { if cov > MIN_ALPHA { *slot / cov } else { 0.0 } } else { *slot };
            let result = outline.apply(before, band);
            *slot = (before + (result - before) * opacity) * cov;
        }
    });
}

/// Run point filter `filter` on blurred texels `data` (premultiplied content or masks) and mix the result over the unblurred `orig` by `opacity`
fn map_blurred(data: &mut [f32], orig: &[f32], comps: usize, filter: &Filter, gradient: Option<&PreparedGradient>, kind: ChannelKind, opacity: f32) {
    let point = |value| match gradient {
        Some(gradient) => gradient.point(kind, value),
        None => filter.point(kind, value),
    };
    let straight = |value: f32, cover: f32| if cover > MIN_ALPHA { value / cover } else { 0.0 };

    data.par_chunks_mut(comps).zip(orig.par_chunks(comps)).for_each(|(pixel, original)| match (pixel, original) {
        ([value], [before]) => {
            let mapped = point([*value; 3]).map_or(*value, |gray| gray[0]);
            *value = before + (mapped - before) * opacity;
        }
        ([r, g, b, cover], [r0, g0, b0, cover0]) => {
            let before = [straight(*r0, *cover0), straight(*g0, *cover0), straight(*b0, *cover0)];
            let blurred = [straight(*r, *cover), straight(*g, *cover), straight(*b, *cover)];
            let mixed = mix3(before, point(blurred).unwrap_or(before), opacity);
            [*r, *g, *b, *cover] = [mixed[0] * cover0, mixed[1] * cover0, mixed[2] * cover0, *cover0];
        }
        _ => {}
    });
}

/// Clamp filtered masks to 0..1, and turn filtered content back into straight values.
fn unpremultiply(data: &mut [f32], comps: usize) {
    // Avoid amplifying rounding error near transparent texels
    const MIN_COVERAGE: f32 = 1e-5;

    data.par_chunks_mut(comps).with_min_len(MIN_PARALLEL_TEXELS).for_each(|px| match px {
        [v] => *v = v.clamp(0.0, 1.0),
        [r, g, b, cov] => {
            *cov = cov.clamp(0.0, 1.0);
            let inv = if *cov > MIN_COVERAGE { 1.0 / *cov } else { 0.0 };
            *r *= inv;
            *g *= inv;
            *b *= inv;
        }
        _ => {}
    });
}

/// Precompute the neighbourhood-filtered masks and content channels of every layer that needs
/// one, over `tiles` plus the filter's reach. Walks bottom → top so each field sees the fields
/// (and anchors) below it. Cheap when no layer has a blur or sharpen.
pub fn neighbourhood_fields(inputs: &Inputs, channels: &[Channel], tiles: &[(u32, u32)]) -> Fields {
    let projectors = ProjectorDepthCache::default();
    let mut inputs = EvaluationInputs::new(inputs, &projectors);
    prepare_generators(&mut inputs, None);
    evaluation_fields(&inputs, &evaluation_channels(&inputs, channels.to_vec()), tiles)
}

fn evaluation_fields(inp: &EvaluationInputs, channels: &[Channel], tiles: &[(u32, u32)]) -> Fields {
    let stack = inp.project.texture_set(inp.ts).map(|s| s.stack.as_slice()).unwrap_or_default();
    fields_of(inp, channels, (stack, ContentsOffset::NONE), tiles, None)
}

/// [`neighbourhood_fields`] of the layers drawn by `list` only, held by folders whose Scale and Rotation make `around`.
/// `cache` (only for the whole stack: a field of a list holding part of it reads fewer fields below) keeps the fields
/// that cover the whole set (see [`SetFieldCache`]).
fn fields_of(
    inp: &EvaluationInputs,
    channels: &[Channel],
    (list, around): (&[LayerId], ContentsOffset),
    tiles: &[(u32, u32)],
    cache: Option<&mut SetFieldCache>,
) -> Fields {
    let mut out = Fields::new();
    // shared by the masks built side by side
    let cache = cache.map(Mutex::new);
    if tiles.is_empty() || inp.gbuf.width == 0 {
        return out;
    }

    let working_width = inp.gbuf.width;
    let mut order = Vec::new();
    draw_order(inp, list, 0, around.into(), false, &mut order);
    let ids: Vec<LayerId> = order.iter().map(|(id, _)| *id).collect();
    prepare_curvature_sizes(inp, &ids);
    prepare_graphs(inp, channels, &ids);

    // A hidden layer's graphs are not rendered for fields nothing shows (unless the measured stack reads its anchors)
    order.retain(|(id, _)| contributes_fields(inp.project, *id) || inp.project.content_layer(*id).is_none_or(|layer| layer.graphs().is_empty()));

    let field_mask =
        |id, place: DrawPlacement| layer_mask(inp.project, id).filter(|mask| mask.enabled || (place.instance == 0 && inp.sampled_disabled_mask == Some(id)));

    // Walk backwards to find the region each Compare needs below its position in the stack
    let mut below_margin = (0u32, false);
    let margins: Vec<_> = order
        .iter()
        .rev()
        .map(|&(id, place)| {
            let mask_margin = below_margin;
            let effects = field_mask(id, place).map(|mask| mask.effects.as_slice()).unwrap_or_default();
            let first_reader = effects.iter().filter(|effect| effect.visible).position(|effect| effect.kind.reads_stack());
            if let Some(first_reader) = first_reader {
                for (index, radius, op) in neighbourhood_filters(effects, inp.tile_res(), None).filter(|(index, _, _)| *index > first_reader) {
                    let reach = filter_extent(radius, op, inp).1;
                    below_margin.0 = below_margin.0.saturating_add(reach.div_ceil(TILE));
                    below_margin.1 |= wraps(effects, index);
                }
            }

            (mask_margin, below_margin)
        })
        .collect();

    // A mask reading nothing of the stack below is its layer's own (as the cache keeps it, see `fields_read`): those of
    // layers drawn once are built side by side first, and the walk up the stack takes them. A mask whose graphs nest
    // another is left to the walk: a render holding a graph's slot while it waits for the render budget could wait on
    // one nesting that graph (as brush graphs render, see `texturecraft_engine::import_replay`).
    let mut drawn: HashMap<LayerId, usize> = HashMap::new();
    for (id, _) in &order {
        *drawn.entry(*id).or_default() += 1;
    }
    let own_masks: Vec<_> = order
        .iter()
        .zip(margins.iter().rev())
        .filter(|((id, place), _)| place.instance == 0 && drawn.get(id) == Some(&1) && inp.project.content_layer(*id).is_some())
        .filter_map(|(&(id, place), &(mask_margin, _))| {
            let mask = field_mask(id, place).filter(|mask| neighbourhood(&mask.effects, working_width).is_some())?;
            let compares_content = mask.effects.iter().any(|effect| effect.visible && compares_this_layer(&effect.kind));
            let nests = mask
                .effects
                .iter()
                .filter(|effect| effect.visible)
                .flat_map(|effect| effect.kind.graphs())
                .any(|graph| graph.inputs.values().any(|input| matches!(input, GraphInput::Nested(_))));
            (!compares_content && !nests && !reads_stack_below(inp, id, Job::Mask(mask))).then_some((id, place, mask, mask_margin))
        })
        .collect();
    #[cfg(test)]
    let one_by_one = tests::OWN_MASKS_ONE_BY_ONE.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let one_by_one = false;
    let mut own_mask_fields: HashMap<LayerId, Option<Arc<Field>>> = if one_by_one || own_masks.len() < 2 {
        HashMap::new()
    } else {
        own_masks
            .par_iter()
            .map(|&(id, place, mask, margin)| (id, field(inp, channels, &Fields::new(), (id, place), Job::Mask(mask), tiles, margin, cache.as_ref())))
            .collect()
    };
    #[cfg(test)]
    tests::OWN_MASKS_SIDE_BY_SIDE.with(|count| count.set(count.get() + own_mask_fields.len()));

    for ((id, place), (mask_margin, content_margin)) in order.into_iter().zip(margins.into_iter().rev()) {
        let Some(layer) = inp.project.content_layer(id) else { continue };
        let mask = field_mask(id, place).filter(|mask| neighbourhood(&mask.effects, working_width).is_some());

        // A mask comparing its own layer needs that layer's filtered content first
        let compares_content = mask.is_some_and(|mask| mask.effects.iter().any(|effect| effect.visible && compares_this_layer(&effect.kind)));
        if let Some(built) = own_mask_fields.remove(&id) {
            if let Some(built) = built {
                out.insert(FieldKey::mask(id, place.offset), built);
            }
        } else if !compares_content {
            insert_mask_field(inp, channels, &mut out, (id, place), mask, tiles, mask_margin, cache.as_ref());
        }

        if !layer.is_group() && neighbourhood(&layer.content_effects, working_width).is_some() {
            for channel in field_channel_order(layer, channels).iter().filter(|channel| layer.channels.contains_key(channel)) {
                let mut key = FieldKey::content(id, *channel, place.offset);
                if place.instance != 0 {
                    let reads_anchor = matches!(&layer.kind, LayerKind::Fill(fill) if fill.sources.get(channel).is_some_and(|source| source.reads_anchor(None)))
                        || layer
                            .content_effects
                            .iter()
                            .any(|effect| effect.visible && (effect.reads(None) || (*channel == Channel::BaseColor && lights_material(&effect.kind))));
                    if reads_anchor {
                        key = key.in_instance(place.instance);
                    }
                }

                if !out.contains_key(&key)
                    && let Some(filtered) = field(inp, channels, &out, (id, place), Job::Content(*channel), tiles, content_margin, cache.as_ref())
                {
                    out.insert(key, filtered);
                }
            }
        }

        if compares_content {
            insert_mask_field(inp, channels, &mut out, (id, place), mask, tiles, mask_margin, cache.as_ref());
        }

        // Stacks and cooks kept for channels whose fields came from the cache are not read again
        inp.stack_batches.lock().unwrap_or_else(PoisonError::into_inner).clear();
        inp.graph_batches.lock().unwrap_or_else(PoisonError::into_inner).clear();
    }

    out
}

/// Cook the graphs of `layers` that read nothing of the stack, once, before tiles composite in parallel (the tiles then
/// find them; renders run on the graph runtime's own pool). They cook side by side, but a graph nesting another cooks
/// afterwards, alone: a render holding a graph's slot while it waits for the render budget could wait on one nesting that
/// graph (as brush graphs render, see `texturecraft_engine::import_replay`).
fn prepare_graphs(inp: &EvaluationInputs, channels: &[Channel], layers: &[LayerId]) {
    let mut cooks: Vec<(LayerId, Option<Channel>, &GraphRef, &Projection)> = Vec::new();
    for id in layers {
        let (Some(own), Some(layer)) = (inp.project.layers.get(id), inp.project.content_layer(*id)) else { continue };
        if !own.visible {
            continue;
        }
        let used: Vec<Channel> = channels.iter().copied().filter(|c| layer.channels.contains_key(c)).collect();
        if let LayerKind::Fill(f) = &layer.kind {
            for c in &used {
                if let Some(g) = f.sources.get(c).and_then(Source::graph) {
                    cooks.push((layer.id, Some(*c), g, &f.projection));
                }
            }
        }
        if let Some(mask) = layer_mask(inp.project, *id).filter(|m| m.enabled) {
            for e in mask.effects.iter().filter(|e| e.visible) {
                let projection = match &e.kind {
                    EffectKind::Graph { projection, .. } | EffectKind::Fill { projection, .. } | EffectKind::Material(Fill { projection, .. }) => projection,
                    _ => continue,
                };
                for g in e.kind.graphs() {
                    cooks.push((e.id, None, g, projection));
                }
            }
        }
        for e in layer.content_effects.iter().filter(|e| e.visible) {
            for c in &used {
                let g = match &e.kind {
                    EffectKind::Graph { graph, projection } => Some((graph, projection)),
                    EffectKind::Material(f) => f.sources.get(c).and_then(Source::graph).map(|g| (g, &f.projection)),
                    _ => None,
                };
                if let Some((g, projection)) = g {
                    cooks.push((e.id, Some(*c), g, projection));
                }
            }
        }
    }
    let nests = |g: &GraphRef| g.inputs.values().any(|input| matches!(input, GraphInput::Nested(_)));
    let (alone, side_by_side): (Vec<_>, Vec<_>) = cooks.into_iter().partition(|(_, _, g, _)| nests(g));
    side_by_side.par_iter().for_each(|&(id, channel, g, projection)| {
        inp.static_cook(id, channel, g, projection);
    });
    for (id, channel, g, projection) in alone {
        inp.static_cook(id, channel, g, projection);
    }
}

/// Prepare the independent graph sources for a texture set before planning its viewport composite.
pub fn prepare_texture_set_graphs(inp: &Inputs) {
    let Ok(set) = inp.project.texture_set(inp.ts) else { return };
    let channels = set.channel_list();
    let projectors = ProjectorDepthCache::default();
    let evaluation = EvaluationInputs::new(inp, &projectors);
    let mut order = Vec::new();
    draw_order(&evaluation, &set.stack, 0, DrawPlacement::default(), false, &mut order);
    let order: Vec<LayerId> = order.into_iter().map(|(id, _)| id).collect();
    let reads_stack = order
        .iter()
        .filter(|&&id| contributes_fields(inp.project, id))
        .filter_map(|&id| inp.project.content_layer(id))
        .flat_map(Layer::graphs)
        .any(GraphRef::reads_stack);
    if reads_stack {
        let tiles = all_tiles(inp.gbuf.width, inp.gbuf.height);
        neighbourhood_fields(inp, &channels, &tiles);
    } else {
        prepare_graphs(&evaluation, &channels, &order);
    }
}

/// The order a layer's content fields are built in: the set's channels, with Height before Normal
/// when a Height To Normal reads the layer's Height (its Normal stage reads the Height's field),
/// and Base Color last when it is lit by the layer's material (a stage after the lighting reads
/// the other channels' fields, see `lit_prefix`)
fn field_channel_order(layer: &Layer, channels: &[Channel]) -> Vec<Channel> {
    let mut ordered = channels.to_vec();
    let reads_height = layer.content_effects.iter().any(|effect| effect.visible && matches!(effect.kind, EffectKind::Filter(Filter::HeightToNormal(_))));
    if let (true, Some(normal), Some(height)) =
        (reads_height, ordered.iter().position(|&channel| channel == Channel::Normal), ordered.iter().position(|&channel| channel == Channel::Height))
        && height > normal
    {
        let moved = ordered.remove(height);
        ordered.insert(normal, moved);
    }

    let lit = layer.content_effects.iter().any(|effect| effect.visible && lights_material(&effect.kind));
    if let (true, Some(base_color)) = (lit, ordered.iter().position(|&channel| channel == Channel::BaseColor)) {
        let moved = ordered.remove(base_color);
        ordered.push(moved);
    }
    ordered
}

/// Store a filtered mask once per transform, or per draw when it reads the stack.
#[allow(clippy::too_many_arguments)]
fn insert_mask_field(
    inp: &EvaluationInputs,
    channels: &[Channel],
    fields: &mut Fields,
    (id, place): (LayerId, DrawPlacement),
    mask: Option<&Mask>,
    tiles: &[(u32, u32)],
    margin: (u32, bool),
    cache: Option<&Mutex<&mut SetFieldCache>>,
) {
    let Some(mask) = mask else { return };
    let mut key = FieldKey::mask(id, place.offset);
    if place.instance != 0 && mask.effects.iter().any(|effect| effect.visible && (effect.kind.reads_stack() || effect.reads(None))) {
        key = key.in_instance(place.instance);
    }

    if !fields.contains_key(&key)
        && let Some(filtered) = field(inp, channels, fields, (id, place), Job::Mask(mask), tiles, margin, cache)
    {
        fields.insert(key, filtered);
    }
}

/// Whether a mask effect compares the layer's own content
fn compares_this_layer(kind: &EffectKind) -> bool {
    matches!(kind, EffectKind::Compare { left, right, .. } if *left == CompareSource::ThisLayer || *right == CompareSource::ThisLayer)
}

/// Build the curvature detail sizes every visible generator of `layers` reads, once, before tiles composite in parallel
fn prepare_curvature_sizes(inp: &EvaluationInputs, layers: &[LayerId]) {
    let visible = layers.iter().filter(|id| inp.project.layers.get(id).is_some_and(|layer| layer.visible));
    let masks = visible.filter_map(|id| layer_mask(inp.project, *id)).filter(|mask| mask.enabled);
    prepare_mask_curvature_sizes(inp, masks);
}

/// Generators whose fitted signal depends on a precomputed whole-atlas field
fn whole_map_generator(kind: GeneratorKind) -> bool {
    matches!(kind, GeneratorKind::UvBorderDistance | GeneratorKind::DrippingRust | GeneratorKind::UvRandomColor | GeneratorKind::UvChecker)
}

/// A requested mask beneath a hidden folder probes the visible stack before that folder
fn requested_mask_stop(inp: &EvaluationInputs, id: LayerId) -> LayerId {
    let mut stop = id;
    let mut current = id;
    for _ in 0..texturecraft_core::project::MAX_DEPTH {
        let Some((_, Some(parent), _)) = inp.project.locate(current) else { break };
        if inp.project.layers.get(&parent).is_some_and(|layer| !layer.visible) {
            stop = parent;
        }
        current = parent;
    }
    stop
}

/// Prepare whole-map fields and build Micro Height maps from bottom to top
fn prepare_generators(inp: &mut EvaluationInputs, requested_mask: Option<LayerId>) {
    let Ok(set) = inp.project.texture_set(inp.ts) else { return };
    let requested_stop = requested_mask.map(|id| requested_mask_stop(inp, id));
    let mut order = Vec::new();
    draw_order(inp, &set.stack, 0, ContentsOffset::NONE.into(), true, &mut order);

    let mut anchors_below = HashMap::new();
    let mut first_readers = HashMap::new();
    let mut generators_by_anchor = HashMap::<_, BTreeMap<_, _>>::new();
    let mut considered_fields = HashSet::new();
    let mut retained_fields = HashSet::new();
    let field_bytes = (inp.gbuf.width as usize).saturating_mul(inp.gbuf.height as usize).saturating_mul(size_of::<f32>());
    let mut retained_bytes = 0usize;

    // Share the remaining cache budget across whole-map fields
    let field_budget_bytes = crate::cache_budget::headroom();

    for (index, &(id, place)) in order.iter().enumerate() {
        let visible = inp.project.layers.get(&id).is_some_and(|layer| layer.visible);
        let draw = (id, place.instance);
        let masks = visible
            .then_some((draw, id))
            .into_iter()
            .chain(requested_mask.filter(|_| requested_stop == Some(id) && place.instance == 0 && !visible).map(|reader| ((reader, 0), reader)));
        for (reader_draw, reader) in masks {
            // Clone and smudge explicitly sample disabled masks
            let requested = reader_draw.1 == 0 && requested_mask == Some(reader);
            let effects = layer_mask(inp.project, reader).filter(|mask| mask.enabled || requested).into_iter().flat_map(|mask| &mask.effects);
            for effect in effects.filter(|effect| effect.visible) {
                let EffectKind::Generator(generator) = &effect.kind else { continue };

                if let Some(anchor) = micro_height_anchor(generator)
                    && let Some(anchor_index) = anchors_below.get(&anchor)
                {
                    inp.anchor_readers.insert((reader_draw, anchor), *anchor_index);
                    first_readers.entry((anchor, *anchor_index)).or_insert(draw);
                    generators_by_anchor.entry((anchor, *anchor_index)).or_default().insert(effect.id, generator);
                }

                if whole_map_generator(generator.kind)
                    && retained_bytes.saturating_add(field_bytes) <= field_budget_bytes
                    && considered_fields.insert(effect.id)
                {
                    let maps = GeneratorMaps::of(inp, generator, &curvature_sizes_in_use(generator), None, || inp.field_identity());
                    if let Some(field) = &maps.field
                        && retained_fields.insert(Arc::as_ptr(field))
                    {
                        retained_bytes += field_bytes;
                    }
                    inp.whole_maps.insert(effect.id, maps);
                }
            }
        }

        if visible {
            let mask_effects = layer_mask(inp.project, id).filter(|mask| mask.enabled).into_iter().flat_map(|mask| &mask.effects);
            let content_effects = inp.project.content_layer(id).filter(|layer| !layer.is_group()).into_iter().flat_map(|layer| &layer.content_effects);
            for effect in content_effects.chain(mask_effects).filter(|effect| effect.visible && matches!(effect.kind, EffectKind::Anchor)) {
                anchors_below.insert(effect.id, index);
            }
        }
    }

    if inp.is_session_stack() {
        inp.projectors.micro_heights.retain_readers(inp.ts, &first_readers.keys().copied().collect::<Vec<_>>());
    }

    if first_readers.is_empty() {
        return;
    }

    let mut readers: Vec<_> = first_readers.into_iter().collect();
    readers.sort_unstable_by_key(|((anchor, index), _)| (*index, *anchor));
    let stack = (inp.is_session_stack() && inp.preview.is_none())
        .then(|| StackKey::new(inp.project, inp.pixels, inp.baked, inp.images, inp.ts, &set.stack).map(Arc::new))
        .flatten();

    for ((anchor, index), draw) in readers {
        let build = || anchor_heights(inp, draw, anchor);
        let heights = match &stack {
            Some(stack) => inp.projectors.micro_heights.get_or_build(inp, (anchor, index), stack, build),
            None => Arc::new(build()),
        };
        if let Some(generators) = generators_by_anchor.remove(&(anchor, index)) {
            for (id, generator) in generators {
                let maps = GeneratorMaps::of(inp, generator, &curvature_sizes_in_use(generator), Some(heights.clone()), || inp.field_identity());
                inp.anchor_maps.insert((id, index), maps);
            }
        }
    }
}

fn micro_height_anchor(generator: &Generator) -> Option<LayerId> {
    let micro = generator.micro_in_use().filter(|micro| micro.height)?;
    match &micro.height_source {
        Some(Source::Anchor { anchor, .. }) => Some(*anchor),
        _ => None,
    }
}

/// Anchor point `anchor`'s height over the whole texture set as layer `reader` reads it, in the working atlas's layout
fn anchor_heights(inp: &EvaluationInputs, reader: (LayerId, usize), anchor: LayerId) -> AnchorHeights {
    let (width, height) = (inp.gbuf.width, inp.gbuf.height);
    let channels = evaluation_channels(inp, vec![Channel::Height]);
    let fields = evaluation_fields(inp, &channels, &all_tiles(width, height));
    let width_usize = width as usize;
    let tile_side = TILE as usize;
    let mut data = vec![0.0f32; width_usize * height as usize];

    // Each tile row writes its own atlas rows
    data.par_chunks_mut(width_usize.max(1) * tile_side).enumerate().for_each(|(tile_y, rows)| {
        for tile_x in 0..width.div_ceil(TILE) {
            let nodes = below_plan(inp, reader, &channels, (tile_x, tile_y as u32), Some(&fields), true);
            let preview = inp.preview.and_then(|preview| preview.alpha.tile(tile_x, tile_y as u32));
            for (x, y, offset) in tile_texels(inp.gbuf, tile_x, tile_y as u32) {
                let mut texel = Texel::new(inp, x, y, offset, stroke_at(preview, offset));
                texel.anchors_below(&nodes, reader);
                if let Some(destination) = rows.get_mut((y as usize % tile_side) * width_usize + x as usize) {
                    *destination = texel.anchored(anchor, Channel::Height)[0];
                }
            }
        }
    });
    AnchorHeights::new(data, (width, height), inp.block_scales.clone())
}

/// The blurred curvature levels `generator` reads: its wear's smoothing, else its detail sizes (a replaced curvature input reads none)
fn curvature_sizes_in_use(generator: &Generator) -> [bool; LEVEL_RADII.len()] {
    if generator.inputs.contains_key(&BakedMap::Curvature) {
        return [false; LEVEL_RADII.len()];
    }

    if let Some(wear) = wear_parameters(generator) {
        return wear::levels_in_use(generator.kind, &wear);
    }

    let detail = generator.detail_in_use().as_ref().map(CurvatureDetail::blurred_sizes_in_use).unwrap_or_default();
    std::array::from_fn(|level| detail.get(level).copied().unwrap_or(false))
}

/// The wear controls `generator` computes with: its own, Fiber Glass Edge Wear's defaults when it has none (it has no earlier model), else None
fn wear_parameters(generator: &Generator) -> Option<WearParameters> {
    generator.wear.or_else(|| WearParameters::defaults(generator.kind).filter(|_| generator.kind == GeneratorKind::FiberGlassEdgeWear))
}

/// Build the curvature detail sizes the visible generators of `masks` read, once, before tiles composite in parallel
fn prepare_mask_curvature_sizes<'a>(inp: &EvaluationInputs, masks: impl Iterator<Item = &'a Mask>) {
    let mut needed = [false; LEVEL_RADII.len()];
    for effect in masks.flat_map(|mask| &mask.effects).filter(|effect| effect.visible) {
        if let EffectKind::Generator(generator) = &effect.kind {
            if micro_height_anchor(generator).is_some() || inp.whole_maps.contains_key(&effect.id) {
                continue;
            }

            if generator.micro_in_use().is_some() || whole_map_generator(generator.kind) {
                GeneratorMaps::of(inp, generator, &curvature_sizes_in_use(generator), None, || inp.field_identity());
                continue;
            }

            for (slot, in_use) in needed.iter_mut().zip(curvature_sizes_in_use(generator)) {
                *slot |= in_use;
            }
        }
    }
    CurvatureSizes::of(inp, &needed);
}

struct Node<'a> {
    draw: (LayerId, usize),
    content: Content<'a>,
    chans: Vec<ChanPlan<'a>>,
    mask: Option<MaskPlan<'a>>,
    /// Visible anchor points of the layer: recorded after it is applied, or (`Some(k)`, an anchor with visible effects above it) with its content cut after `k` visible effects
    anchors: Vec<(LayerId, Option<usize>)>,
    /// The node or one of its children records an anchor
    has_anchor: bool,
    /// A hidden layer evaluated only for its anchor points: they record it applied, and the stack keeps what lay below
    hidden: bool,
    /// A folder's channels that its mix or the layers in it change, each once (empty for a layer)
    touched: Vec<usize>,
    /// Its base colour has an effect lit by the layer's material (see [`lights_material`])
    lights: bool,
    height_mask: HeightMask,
    /// Geometry mask (None: everywhere).
    geometry: Option<Geometry>,
}

/// A layer's geometry mask planned for the texture set.
enum Geometry {
    /// Whether the layer shows on each mesh submesh.
    Parts(Vec<bool>),
    /// Whether the layer shows on each atlas block (`cols` across, `block` texels each), row by row. A set without
    /// UV tiles is one block, tile 1001.
    Tiles { cols: u32, rows: u32, block: (u32, u32), allowed: Vec<bool> },
}

impl Geometry {
    fn of(inp: &Inputs, mask: &GeometryMask) -> Geometry {
        match mask {
            GeometryMask::Parts(names) => Geometry::Parts(inp.mesh.submeshes.iter().map(|s| names.contains(&s.name)).collect()),
            GeometryMask::UvTiles(tiles) => {
                let grid = inp.tile_grid();
                let (cols, rows) = grid.map_or((1, 1), |g| (g.cols.max(1), g.rows.max(1)));
                let allowed =
                    (0..rows).flat_map(|by| (0..cols).map(move |bx| (bx, by))).map(|(bx, by)| tiles.contains(&grid.map_or(1001, |g| g.udim(bx, by)))).collect();
                Geometry::Tiles { cols, rows, block: ((inp.gbuf.width / cols).max(1), (inp.gbuf.height / rows).max(1)), allowed }
            }
        }
    }
}

/// Plans of the visible effects of a stack: mask effects (`channel` None) or the content
/// effects of one channel (paint effects then read that channel's pixels).
fn effect_plans<'a>(
    inp: &EvaluationInputs<'a>,
    effects: &'a [Effect],
    tile_x: u32,
    tile_y: u32,
    channel: Option<Channel>,
    place: DrawPlacement,
    id: LayerId,
) -> Vec<EffectPlan<'a>> {
    effects
        .iter()
        .filter(|effect| effect.visible)
        .map(|effect| {
            let (image, target) = match channel {
                Some(channel) => (inp.pixels.layer(effect.id, channel), PaintTarget::Layer(effect.id)),
                None => (inp.pixels.masks.get(&effect.id), PaintTarget::Mask(effect.id)),
            };
            let maps = match &effect.kind {
                EffectKind::Generator(generator) => {
                    let maps = micro_height_anchor(generator)
                        .and_then(|anchor| inp.anchor_readers.get(&((id, place.instance), anchor)))
                        .and_then(|index| inp.anchor_maps.get(&(effect.id, *index)))
                        .or_else(|| inp.whole_maps.get(&effect.id));
                    maps.cloned().unwrap_or_else(|| GeneratorMaps::of(inp, generator, &curvature_sizes_in_use(generator), None, || inp.field_identity()))
                }
                _ => GeneratorMaps::default(),
            };
            let (depth, covers_all, projection) = match &effect.kind {
                EffectKind::Fill { projection, sampling, .. } | EffectKind::Material(Fill { projection, sampling, .. }) => {
                    let (depth, covers_all) = fill_coverage(inp, projection, *sampling);
                    (depth, covers_all, (!place.offset.is_none()).then(|| place.offset.apply(projection)))
                }
                _ => (None, false, None),
            };
            let environment = match &effect.kind {
                EffectKind::Filter(Filter::EnvironmentLighting { .. })
                    if channel == Some(Channel::BaseColor) && effect.applied_blend(channel).opacity > 0.0 =>
                {
                    Some(inp.environment())
                }
                _ => None,
            };
            let graph = match &effect.kind {
                EffectKind::Graph { graph, projection } => inp.static_cook(effect.id, channel, graph, projection),
                EffectKind::Fill { source: Source::Graph(g), projection, .. } => inp.static_cook(effect.id, None, g, projection),
                EffectKind::Material(f) => {
                    channel.and_then(|c| f.sources.get(&c)).and_then(Source::graph).and_then(|g| inp.static_cook(effect.id, channel, g, &f.projection))
                }
                _ => None,
            };
            let stylized = match &effect.kind {
                EffectKind::Filter(filter @ Filter::BakedLighting { .. }) => filter.stylized_lighting().map(|(settings, light)| settings.shading(light)),
                _ => None,
            };
            let blend = effect.applied_blend(channel);
            EffectPlan {
                id: effect.id,
                kind: &effect.kind,
                projection,
                blend: blend.mode,
                opacity: blend.opacity,
                data: if effect.kind.painted() { tile_of(inp, image, tile_x, tile_y, channel) } else { None },
                preview: previews(inp, target),
                maps,
                filtered_mask: None,
                depth,
                covers_all,
                environment,
                stylized,
                input: match &effect.kind {
                    EffectKind::Filter(filter) if !filter.is_neighbourhood() => ImageInput::of(filter).first().map(|input| effect.input(input)),
                    _ => None,
                },
                gradient: match &effect.kind {
                    EffectKind::Filter(filter) => inp.gradient(filter),
                    _ => None,
                },
                graph,
                acts: channel.is_none_or(|c| effect.acts_on(c)),
            }
        })
        .collect()
}

/// Whether the live stroke paints `target` in this composite (a stroke on a layer instanced in a
/// set of another size does not show there).
fn previews(inp: &Inputs, target: PaintTarget) -> bool {
    inp.preview.is_some_and(|p| p.target == target && (p.alpha.width(), p.alpha.height()) == (inp.gbuf.width, inp.gbuf.height))
}

/// Tile (tx, ty) of painted pixels `img` (of `channel`, or a mask when None) at the size of the
/// set being composited: as stored, or resampled (bilinear, premultiplied) when the pixels
/// belong to a layer instanced from a set of another resolution.
fn tile_of<'a>(inp: &Inputs, img: Option<&'a TileImage>, tx: u32, ty: u32, channel: Option<Channel>) -> Option<Cow<'a, [u16]>> {
    let img = img?;
    let (w, h) = (inp.gbuf.width, inp.gbuf.height);
    if (img.width(), img.height()) == (w, h) {
        return img.tile(tx, ty).map(Cow::Borrowed);
    }

    // Empty texels of signed channels hold a signed zero
    let empty: Vec<u16> = match channel {
        Some(c) if c.kind() == ChannelKind::Signed => [vec![to_u16_signed(0.0); c.components()], vec![0]].concat(),
        _ => Vec::new(),
    };
    img.resampled_tile(w, h, tx, ty, &empty).map(Cow::Owned)
}

/// The plan of layer `id`'s `mask` for tile (tx, ty), its fills under the Scale and Rotation `around` of the folders holding the layer
fn mask_plan<'a>(inp: &EvaluationInputs<'a>, id: LayerId, mask: &'a Mask, tx: u32, ty: u32, fields: Option<&'a Fields>, place: DrawPlacement) -> MaskPlan<'a> {
    let background = if mask.background == MaskBackground::White { 1.0 } else { 0.0 };
    let mut effects = effect_plans(inp, &mask.effects, tx, ty, None, place, id);
    let filtered = fields.and_then(|fields| FieldKey::mask(id, place.offset).field(fields, place.instance));
    for (index, effect) in effects.iter_mut().enumerate() {
        effect.filtered_mask = filtered.and_then(|field| field.anchor_stages.iter().find(|(stage, _)| *stage == index).map(|(_, field)| field.as_ref()));
    }

    let start = filtered.and_then(|field| neighbourhood(&mask.effects, inp.gbuf.width).map(|(index, _, _)| (index, field)));
    let compared = compared_channels(mask.effects.iter().filter(|effect| effect.visible && effect.kind.reads_stack()), Vec::new());

    // A folder's own content is its children: its compare sides read the stack below it
    let layer = if compared.is_empty() {
        None
    } else {
        inp.project.content_layer(id).and_then(|l| plan_content(inp, id, l, &compared, tx, ty, 0, fields, false, place, None))
    };
    MaskPlan { background, effects, layer, start }
}

/// The plans of sibling layers `list` (under the Scale and Rotation of the folders holding them)
fn plan<'a>(inp: &EvaluationInputs<'a>, list: &[LayerId], channels: &[Channel], tx: u32, ty: u32, depth: usize, fields: Option<&'a Fields>) -> Vec<Node<'a>> {
    let around = list.first().map_or(ContentsOffset::NONE, |id| inp.project.contents_around(*id));
    plan_in(inp, list, channels, tx, ty, depth, fields, around.into(), None)
}

/// [`plan`] of sibling layers under `around`, with an optional marker for a stack probe
#[allow(clippy::too_many_arguments)]
fn plan_in<'a>(
    inp: &EvaluationInputs<'a>,
    list: &[LayerId],
    channels: &[Channel],
    tx: u32,
    ty: u32,
    depth: usize,
    fields: Option<&'a Fields>,
    place: DrawPlacement,
    stop: Option<(LayerId, usize)>,
) -> Vec<Node<'a>> {
    if depth > texturecraft_core::project::MAX_DEPTH {
        return Vec::new();
    }

    list.iter().filter_map(|id| plan_node(inp, *id, channels, tx, ty, depth, fields, true, place, stop)).collect()
}

/// The plan of layer `id` at `depth` (None where it draws nothing), its fills under the Scale and Rotation `around` of the folders holding it; a folder's children are planned when `kids`
#[allow(clippy::too_many_arguments)]
fn plan_node<'a>(
    inp: &EvaluationInputs<'a>,
    id: LayerId,
    channels: &[Channel],
    tx: u32,
    ty: u32,
    depth: usize,
    fields: Option<&'a Fields>,
    kids: bool,
    place: DrawPlacement,
    stop: Option<(LayerId, usize)>,
) -> Option<Node<'a>> {
    let own: &'a Layer = inp.project.layers.get(&id)?;

    // A stack probe stops here even when this layer draws nothing
    if stop == Some((id, place.instance)) {
        return Some(Node {
            draw: (id, place.instance),
            content: Content::Paint { preview: false },
            chans: Vec::new(),
            mask: None,
            anchors: Vec::new(),
            has_anchor: false,
            hidden: false,
            touched: Vec::new(),
            lights: false,
            height_mask: HeightMask::default(),
            geometry: None,
        });
    }

    // Instances draw their source's content (a missing source draws nothing)
    let layer: &'a Layer = inp.project.content_layer(id)?;

    // Under the measured rules a hidden layer still records its anchor points, as the reference app does, and draws nothing:
    // the anchors of its content record it applied over the stack below (a hidden fill holding an anchor is a palette
    // entry other layers read), a hidden folder records the anchors inside it and mixes nothing in
    let anchors_only = !own.visible;
    let holds = holds_anchor(inp.project, id, depth);
    if anchors_only && !(holds && inp.project.rules.blend.is_measured()) {
        return None;
    }

    let (content, mut chans) = plan_content(inp, id, layer, channels, tx, ty, depth, fields, kids, place, stop)?;
    if anchors_only && layer.is_group() {
        chans.clear();
    }
    let mask = layer_mask(inp.project, id).filter(|mask| mask.enabled).map(|mask| mask_plan(inp, id, mask, tx, ty, fields, place));

    // Anchors in the mask record even where the layer draws nothing
    let mask_anchor = mask.as_ref().is_some_and(|m| m.effects.iter().any(|e| matches!(*e.kind, EffectKind::Anchor)));

    // An empty paint layer contributes nothing unless it holds anchor points
    if !holds
        && !mask_anchor
        && let Content::Paint { preview: false } = content
        && chans.iter().all(|c| c.data.is_none() && c.effects.is_empty())
    {
        return None;
    }

    // A layer blending none of the channels neither (unless it holds anchors)
    let probe_group = stop.is_some() && matches!(&content, Content::Group(children) if !children.is_empty());
    if chans.is_empty() && !holds && !mask_anchor && !probe_group {
        return None;
    }

    let has_content_effects = !layer.is_group() && layer.content_effects.iter().any(|e| e.visible);
    let anchors = if has_content_effects { anchor_cuts(&layer.content_effects) } else { Vec::new() };
    let has_anchor = !anchors.is_empty() || mask_anchor || matches!(&content, Content::Group(nodes) if nodes.iter().any(|n| n.has_anchor));
    let base = Channel::BaseColor.index();
    let lights = chans.iter().any(|chan_plan| chan_plan.ch == base && chan_plan.effects.iter().any(|effect| lights_material(effect.kind)));

    // The geometry mask is the layer's own (an instance in another set has other parts)
    let geometry = own.geometry_mask.as_ref().map(|mask| Geometry::of(inp, mask));
    let hidden = anchors_only && !layer.is_group();
    let touched = match &content {
        Content::Group(children) => {
            let mut touched: Vec<usize> = chans.iter().map(|c| c.ch).collect();
            for child in children {
                touched.extend(child.chans.iter().map(|c| c.ch).chain(child.touched.iter().copied()));
            }
            touched.sort_unstable();
            touched.dedup();
            touched
        }
        _ => Vec::new(),
    };
    Some(Node { draw: (id, place.instance), content, chans, mask, anchors, has_anchor, hidden, touched, lights, height_mask: layer.height_mask, geometry })
}

/// Whether a base colour effect reads the layer's other channels as its material: Baked Lighting Stylized's highlights, Environment Lighting, PBR Validate's metal
pub fn lights_material(kind: &EffectKind) -> bool {
    match kind {
        EffectKind::Filter(filter @ Filter::BakedLighting { .. }) => filter.stylized_lighting().is_some_and(|(stylized, _)| stylized.output.specular()),
        EffectKind::Filter(Filter::EnvironmentLighting { .. } | Filter::PbrValidate(_)) => true,
        _ => false,
    }
}

/// The content of `layer` (layer `id`'s own, or its instance source's; None for an unfollowed instance) and its plan per drawn channel of `channels`, its fills under the Scale and Rotation `around` of the folders holding `id`; a folder's children are planned when `kids`
#[allow(clippy::too_many_arguments)]
fn plan_content<'a>(
    inp: &EvaluationInputs<'a>,
    id: LayerId,
    layer: &'a Layer,
    channels: &[Channel],
    tx: u32,
    ty: u32,
    depth: usize,
    fields: Option<&'a Fields>,
    kids: bool,
    place: DrawPlacement,
    stop: Option<(LayerId, usize)>,
) -> Option<(Content<'a>, Vec<ChanPlan<'a>>)> {
    let paint = matches!(layer.kind, LayerKind::Paint);
    let has_content_effects = !layer.is_group() && layer.content_effects.iter().any(|e| e.visible);
    let chans = channels
        .iter()
        .filter_map(|c| {
            let b = layer.blend(*c)?;
            if b.mode == BlendMode::Disable || b.opacity <= 0.0 {
                return None;
            }

            let data = if paint { tile_of(inp, inp.pixels.layer(layer.id, *c), tx, ty, Some(*c)) } else { None };
            let effects = if has_content_effects { effect_plans(inp, &layer.content_effects, tx, ty, Some(*c), place, id) } else { Vec::new() };
            let start = fields
                .and_then(|fields| FieldKey::content(id, *c, place.offset).field(fields, place.instance))
                .and_then(|field| neighbourhood_filters(&layer.content_effects, inp.tile_res(), Some(*c)).last().map(|(index, _, _)| (index, field)));
            let graph = match &layer.kind {
                LayerKind::Fill(fill) => {
                    fill.sources.get(c).and_then(Source::graph).and_then(|graph| inp.static_cook(layer.id, Some(*c), graph, &fill.projection))
                }
                _ => None,
            };
            Some(ChanPlan {
                ch: c.index(),
                kind: c.kind(),
                comps: c.components(),
                blend: b.mode,
                opacity: b.opacity.clamp(0.0, 1.0),
                data,
                effects,
                start,
                graph,
                from_below: starts_from_below(inp.project.rules.blend, layer, *c),
                rules: inp.project.rules.blend,
                unit: stores_unit(inp, *c),
            })
        })
        .collect::<Vec<_>>();
    let content = match &layer.kind {
        LayerKind::Paint => Content::Paint { preview: previews(inp, PaintTarget::Layer(layer.id)) },
        LayerKind::Fill(fill) => {
            let (depth, covers_all) = fill_coverage(inp, &fill.projection, fill.sampling);
            let projection = (!place.offset.is_none()).then(|| Box::new(place.offset.apply(&fill.projection)));
            Content::Fill { fill, projection, depth, covers_all }
        }
        LayerKind::Group { children, .. } => {
            Content::Group(if kids { plan_in(inp, children, channels, tx, ty, depth + 1, fields, place.children(inp, id, layer), stop) } else { Vec::new() })
        }

        // `content_layer` already followed instance links
        LayerKind::Instance { .. } => return None,
    };
    Some((content, chans))
}

/// The visible anchor points of a content stack with where they cut it: after their index among
/// the visible effects, or None for anchors with only anchors above them (they record the
/// layer's full result).
fn anchor_cuts(effects: &[Effect]) -> Vec<(LayerId, Option<usize>)> {
    let visible: Vec<&Effect> = effects.iter().filter(|e| e.visible).collect();
    let last = visible.iter().rposition(|e| !matches!(e.kind, EffectKind::Anchor));
    visible.iter().enumerate().filter(|(_, e)| matches!(e.kind, EffectKind::Anchor)).map(|(i, e)| (e.id, last.filter(|l| *l > i).map(|_| i))).collect()
}

/// One level of the path to the hot layer (see [`Level`]) planned for a tile.
struct LevelPlan<'a> {
    below: Vec<Node<'a>>,
    /// A folder planned without its children, or (last level) the hot layer.
    at: Option<Node<'a>>,
    above: Vec<Node<'a>>,
}

/// Plan the path to the hot layer for tile (tx, ty); the layers before the path are left out
/// on tiles the cache holds (`warm`).
fn plan_levels<'a>(inp: &EvaluationInputs<'a>, levels: &[Level], channels: &[Channel], tx: u32, ty: u32, fields: &'a Fields, warm: bool) -> Vec<LevelPlan<'a>> {
    let last = levels.len().saturating_sub(1);
    levels
        .iter()
        .zip(level_offsets(inp.project, levels))
        .enumerate()
        .map(|(d, (l, around))| LevelPlan {
            below: if warm { Vec::new() } else { plan_in(inp, &l.below, channels, tx, ty, d, Some(fields), around.into(), None) },
            at: plan_node(inp, l.at, channels, tx, ty, d, Some(fields), d == last, around.into(), None),
            above: plan_in(inp, &l.above, channels, tx, ty, d, Some(fields), around.into(), None),
        })
        .collect()
}

/// The Scale and Rotation the folders (instanced ones included) above each level of the path to the hot layer lay on its fills
fn level_offsets(p: &Project, levels: &[Level]) -> Vec<ContentsOffset> {
    let mut around = ContentsOffset::NONE;
    levels
        .iter()
        .map(|level| {
            let held = around;
            around = around.then(p.content_layer(level.at).map_or(ContentsOffset::NONE, |layer| p.contents_offset(layer.id)));
            held
        })
        .collect()
}

#[inline]
fn blend_chan(c: &ChanPlan, mode: BlendMode, a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    if c.comps == 3 { blend3(mode, a, b) } else { [blend1(mode, a[0], b[0]); 3] }
}

/// True if set channel `c` stores 0..1: not a float format, and not the signed height (stored as −1..1, which the
/// measured clamp to 0..1 would cut in half).
fn stores_unit(inp: &Inputs, c: Channel) -> bool {
    use texturecraft_core::ChannelFormat as F;
    if c.kind() == ChannelKind::Signed {
        return false;
    }
    let format = inp.project.texture_set(inp.ts).ok().and_then(|s| s.channels.iter().find(|(ch, _)| *ch == c).map(|(_, f)| *f));
    !matches!(format.unwrap_or_else(|| F::default_for(c)), F::L16F | F::Rgb16F | F::L32F | F::Rgb32F)
}

/// Lay value `p` with weight `a` over a straight value and coverage (premultiplied "over")
fn over(c: &ChanPlan, mode: BlendMode, v: [f32; 3], cov: f32, p: [f32; 3], a: f32) -> ([f32; 3], f32) {
    over_comps(c.comps, c.rules, c.unit, mode, v, cov, p, a)
}

/// [`over`] for a channel of `comps` components under `rules` (`unit`: the channel stores 0..1). Under the measured
/// rules `mode` acts only as far as something is below, as between layers ([`texturecraft_core::rules::mix_over`]):
/// over partial coverage the rest of `p` shows its own value (measured on one project, whose soft strokes under a
/// multiplied fill had hard edges).
#[allow(clippy::too_many_arguments)]
fn over_comps(comps: usize, rules: BlendRules, unit: bool, mode: BlendMode, v: [f32; 3], cov: f32, p: [f32; 3], a: f32) -> ([f32; 3], f32) {
    if a <= 0.0 {
        return (v, cov);
    }
    let mut b = if cov > 0.0 { if comps == 3 { rules.blended3(mode, v, p, unit) } else { [rules.blended1(mode, v[0], p[0], unit); 3] } } else { p };
    if rules.is_measured() && cov > 0.0 && cov < 1.0 && mode != BlendMode::Disable {
        b = mix3(p, b, cov);
    }
    let nc = a + cov * (1.0 - a);
    (mix3(v, b, a / nc.max(1e-5)), nc)
}

/// Whether a fill placed by `proj` repeats past its tile both ways, so no texel falls outside it (tri-planar never ends)
fn repeats_everywhere(proj: &Projection, sampling: Sampling) -> bool {
    sampling.wrap.repeats() == (true, true) || matches!(proj, Projection::Triplanar { .. })
}

/// Whether a fill placed by `proj` covers every texel: it repeats, nothing crops or culls it and it is not framed on the surface
fn covers_every_texel(proj: &Projection, sampling: Sampling, depth: Option<&FillDepth>) -> bool {
    let framed = matches!(proj, Projection::Planar { placed: Some(_), .. } | Projection::Warp { .. } | Projection::Placed(_));
    let depth_culled = depth.is_some() && proj.depth_culling().is_some();
    !framed && !depth_culled && repeats_everywhere(proj, sampling) && projector_covers_all(proj)
}

/// A fill's projector depth (None: not culled by depth) and whether it covers every texel
fn fill_coverage(inp: &EvaluationInputs, projection: &Projection, sampling: Sampling) -> (Option<Arc<FillDepth>>, bool) {
    let depth = inp.projector_depth(projection, sampling);
    let covers_all = covers_every_texel(projection, sampling, depth.as_deref());
    (depth, covers_all)
}

/// Whether a fill placed by `proj` is sampled once per copy of `sampling`'s symmetry
fn takes_symmetry(proj: &Projection, sampling: Sampling) -> bool {
    // A placed projection samples its own taps once per texel
    sampling.symmetry.on && proj.takes_symmetry() && !matches!(proj, Projection::Placed(_))
}

/// Per-texel context.
#[derive(Clone)]
struct Texel<'a, 'b> {
    inp: &'b EvaluationInputs<'a>,
    x: u32,
    y: u32,
    /// Offset of this texel inside a tile (in texels).
    o: usize,
    res: u32,
    coords: Option<Coords>,
    /// The island texel whose surface this texel outside the islands takes (`mask_outside`): what is laid on 1:1
    /// is read there, as everything else read at the surface
    surface_texel: Option<(u32, u32)>,
    stroke: f32,
    /// `eval` stops when it reaches this layer.
    stop: Option<(LayerId, usize)>,
    /// Stack values recorded by the anchor points evaluated so far; true marks a mask anchor (gray, not channel values).
    anchors: Vec<(LayerId, Acc, bool)>,
    /// The stack outside the folders and hidden layers `eval` is in, on the channels they change: each puts its own
    /// aside on top and takes them back when done.
    saved: Vec<Saved>,
    /// The stack below the layer whose mask compares its channels (recorded by `eval` there, or where it stops)
    below: Option<Acc>,
    /// The material Baked Lighting Stylized reads its highlights from: the stack with the layer it lights (its other channels) laid on
    lit: Option<Acc>,
    /// Where `eval` takes layer masks and content from.
    tape: Tape<'b>,
    /// The taps of the placed projection last asked for at this texel, by its address.
    placed: Option<(usize, Taps)>,
    /// The copy of a symmetric fill being sampled: the surface point and normal it sees, and its image's flip
    copy: Option<(usize, FillCopy)>,
    /// The live stroke's stencil sampled here once for every channel (None until a channel reads it)
    stencil_paint: Option<StencilPaint>,
}

/// What a layer contributes (its mask, its content value and coverage per channel): evaluated
/// (`Off`), evaluated and recorded, or replayed from a recording.
#[derive(Clone)]
enum Tape<'t> {
    Off,
    Record(Vec<f32>),
    Replay(&'t [f32], usize),
}

impl<'t> Tape<'t> {
    fn next(&mut self) -> f32 {
        self.take(1).first().copied().unwrap_or(0.0)
    }

    /// The next `n` replayed values (empty when not replaying).
    fn take(&mut self, n: usize) -> &'t [f32] {
        match self {
            Tape::Replay(t, i) => {
                let t: &'t [f32] = t;
                let end = i.saturating_add(n);
                let s = t.get(*i..end).unwrap_or_default();
                *i = end;
                s
            }
            _ => &[],
        }
    }
}

/// Each channel's content (value and coverage) where the layer has one
type ChannelContents = [Option<([f32; 3], f32)>; NCH];

impl Drop for Texel<'_, '_> {
    /// Hands the anchor and channel buffers, emptied, to the next texel on this thread ([`ANCHOR_BUFFERS`],
    /// [`SAVED_BUFFERS`])
    fn drop(&mut self) {
        let mut anchors = std::mem::take(&mut self.anchors);
        if anchors.capacity() > 0 {
            anchors.clear();
            let _ = ANCHOR_BUFFERS.try_with(|b| b.borrow_mut().push(anchors));
        }
        let mut saved = std::mem::take(&mut self.saved);
        if saved.capacity() > 0 {
            saved.clear();
            let _ = SAVED_BUFFERS.try_with(|b| b.borrow_mut().push(saved));
        }
    }
}

impl<'a, 'b> Texel<'a, 'b> {
    fn new(inp: &'b EvaluationInputs<'a>, x: u32, y: u32, o: usize, stroke: f32) -> Self {
        Texel {
            inp,
            x,
            y,
            o,
            res: inp.gbuf.width,
            coords: None,
            surface_texel: None,
            stroke,
            stop: None,
            anchors: ANCHOR_BUFFERS.try_with(|b| b.borrow_mut().pop()).ok().flatten().unwrap_or_default(),
            saved: SAVED_BUFFERS.try_with(|b| b.borrow_mut().pop()).ok().flatten().unwrap_or_default(),
            below: None,
            lit: None,
            tape: Tape::Off,
            copy: None,
            stencil_paint: None,
            placed: None,
        }
    }

    /// Run `f` with `tape` as this texel's tape.
    fn taped<R>(&mut self, tape: &mut Tape<'b>, f: impl FnOnce(&mut Self) -> R) -> R {
        std::mem::swap(&mut self.tape, tape);
        let r = f(self);
        std::mem::swap(&mut self.tape, tape);
        r
    }

    /// [`Texel::node_mask`] through the tape.
    fn tape_mask(&mut self, n: &Node) -> f32 {
        if let Tape::Replay(..) = self.tape {
            return self.tape.next();
        }

        let m = self.node_mask(n);
        if let Tape::Record(t) = &mut self.tape {
            t.push(m);
        }
        m
    }

    /// [`Texel::content`] through the tape: the coverage (0 where empty), then the value.
    fn tape_content(&mut self, content: &Content, c: &ChanPlan, below: Option<([f32; 3], f32)>) -> Option<([f32; 3], f32)> {
        if let Tape::Replay(..) = self.tape {
            let cov = self.tape.next();
            // Recorded as 0 where empty.
            if cov <= 0.0 {
                return None;
            }

            let v = if c.comps == 3 { [self.tape.next(), self.tape.next(), self.tape.next()] } else { [self.tape.next(); 3] };
            return Some((v, cov));
        }
        let r = self.content_over(content, c, usize::MAX, below);
        if let Tape::Record(t) = &mut self.tape {
            match r {
                Some((v, cov)) => {
                    t.push(cov);
                    let n = if c.comps == 3 { 3 } else { 1 };
                    t.extend_from_slice(&v[..n]);
                }
                None => t.push(0.0),
            }
        }
        r
    }

    fn coords(&mut self) -> Coords {
        if let Some(c) = self.coords {
            return c;
        }

        #[cfg(test)]
        tests::COORDS_LOOKUPS.with(|count| count.set(count.get() + 1));

        let g = self.inp.gbuf;
        let c = match self.surface((self.y * g.width + self.x) as usize) {
            Some(s) => self.coords_of(s),
            None => self.tile_uv(Coords {
                uv: Vec2::new((self.x as f32 + 0.5) / g.width as f32, (self.y as f32 + 0.5) / g.height as f32),
                pos: Vec3::ZERO,
                nrm: Vec3::Y,
            }),
        };
        self.coords = Some(c);
        c
    }

    /// The coordinates projections see at surface `s`: its UV, and its position in mesh radii from the mesh's centre
    #[inline(always)]
    fn coords_of(&self, s: Surface) -> Coords {
        let (center, radius) = mesh_frame(self.inp.bounds);
        self.tile_uv(Coords { uv: s.uv, pos: (s.pos - center) / radius, nrm: s.nrm })
    }

    /// `c` with its UV moved out of the atlas on a UV-tiled set, so projections see the mesh's own UVs (patterns repeat per tile)
    #[inline(always)]
    fn tile_uv(&self, mut c: Coords) -> Coords {
        if let Ok(set) = self.inp.project.texture_set(self.inp.ts)
            && let Some(grid) = self.inp.tile_grid
        {
            c.uv = Vec2::from(set.from_atlas(&grid, c.uv.to_array()));
        }
        c
    }

    /// The coordinates of texel (`x`, `y`) through `proj`, uncached (None when uncovered)
    fn projected_at(&self, proj: &Projection, x: u32, y: u32) -> Option<Coords> {
        let g = self.inp.gbuf;
        if x >= g.width || y >= g.height {
            return None;
        }

        let s = self.surface((y * g.width + x) as usize)?;
        let c = self.coords_of(s);
        if proj.frame().is_none() {
            return Some(c);
        }

        let (center, _) = mesh_frame(self.inp.bounds);
        framed_cover(proj, s.pos, s.nrm, center).map(|(uv, _)| Coords { uv, ..c })
    }

    /// Image texels spanned by one surface texel in each projection plane.
    fn footprints(&self, proj: &Projection, samples: &[(Vec2, f32); 3], image: &ImageRes) -> [f32; 3] {
        let size = Vec2::new(image.width as f32, image.height as f32);
        if matches!(proj, Projection::Uv { .. } | Projection::UvTile) {
            // Use the current tile's affine mapping even where a neighbor wraps or is uncovered
            let step = self.inp.mesh_uv_step(self.x, self.y);
            let span = if let Projection::Uv { scale, rotation, .. } = proj {
                let transform = placement(Vec2::from(*scale), *rotation, Vec2::ZERO);
                let across = (transform(Vec2::new(step.x, 0.0)) * size).length();
                let down = (transform(Vec2::new(0.0, step.y)) * size).length();
                across.max(down)
            } else {
                (step * size).max_element()
            };
            return [if span.is_finite() { span.max(1.0) } else { 1.0 }, 1.0, 1.0];
        }

        let mut out = [1.0f32; 3];
        let seam_limit = size.max_element() * SEAM_JUMP_SHARE;
        for (dx, dy) in [(1, 0), (0, 1)] {
            let Some(next) = self.projected_at(proj, self.x + dx, self.y + dy) else { continue };

            for ((footprint, (uv, _)), (next_uv, _)) in out.iter_mut().zip(samples).zip(self.image_uvs(proj, &next)) {
                let span = ((next_uv - *uv) * size).length();

                // Projected neighbors can land on disconnected surfaces at a UV seam
                if span.is_finite() && span < seam_limit {
                    *footprint = footprint.max(span);
                }
            }
        }
        out
    }

    /// World position of this texel as the fill copy being sampled sees it (None when uncovered)
    fn world(&self) -> Option<Vec3> {
        self.surface((self.y * self.inp.gbuf.width + self.x) as usize).map(|s| s.pos)
    }

    /// What the live stroke's `stencil` lets through here, sampled once for all of the texel's channels
    fn stencil_paint(&mut self, stencil: &Stencil) -> StencilPaint {
        let sample = |texel: &Self| stencil.paint_texel(texel.x, texel.y, || texel.world());

        // A symmetric fill's copy sees another surface point, so only the texel's own sample is kept
        if self.copy.is_some() {
            return sample(self);
        }

        if let Some(paint) = self.stencil_paint {
            return paint;
        }

        let paint = sample(self);
        self.stencil_paint = Some(paint);
        paint
    }

    /// The surface at G-buffer index `i`, as the fill copy being sampled sees it
    #[inline(always)]
    fn surface(&self, i: usize) -> Option<Surface> {
        let mut s = self.inp.gbuf.surface(self.inp.mesh, i)?;
        if let Some((_, copy)) = self.copy {
            s.pos = copy.point(s.pos);
            s.nrm = copy.normal(s.nrm);
            s.geo_nrm = copy.normal(s.geo_nrm);
        }
        Some(s)
    }

    /// Where `proj` reads images at `coords`, turned over as the fill copy being sampled says
    fn image_uvs(&self, proj: &Projection, coords: &Coords) -> [(Vec2, f32); 3] {
        let samples = image_samples_with_rules(proj, coords, self.inp.project.rules.blend.is_measured());
        match self.copy {
            Some((_, copy)) => samples.map(|(uv, weight)| (copy.uv(uv), weight)),
            None => samples,
        }
    }

    /// A fill's value and coverage through `proj`, from `one` (which samples it once): with `sampling`'s symmetry on, every copy of the projection is sampled and the copies are laid over each other, the texel's own copy on top
    fn symmetric(&mut self, proj: &Projection, sampling: Sampling, mut one: impl FnMut(&mut Self) -> ([f32; 3], f32)) -> ([f32; 3], f32) {
        // Skip the world-space lookup when no symmetry copies are needed
        if !takes_symmetry(proj, sampling) {
            return one(self);
        }

        self.symmetric_copies(sampling, one)
    }

    /// [`Texel::symmetric`] with symmetry on: every copy sampled and laid over the others
    fn symmetric_copies(&mut self, sampling: Sampling, mut one: impl FnMut(&mut Self) -> ([f32; 3], f32)) -> ([f32; 3], f32) {
        let Some(world) = self.inp.gbuf.surface(self.inp.mesh, (self.y * self.inp.gbuf.width + self.x) as usize).map(|surface| surface.pos) else {
            return one(self);
        };

        let (center, radius) = mesh_frame(self.inp.bounds);
        let cached = self.coords.take();
        let mut value = [0.0f32; 3];
        let mut cover = 0.0f32;
        let mut copies = FillCopies::new(&sampling.symmetry, world, center, radius);
        while let Some((index, copy)) = copies.next_indexed() {
            self.copy = Some((index, copy));
            self.coords = None;
            let (copy_value, copy_cover) = one(self);
            let weight = copy_cover.clamp(0.0, 1.0) * (1.0 - cover);
            for (total, part) in value.iter_mut().zip(copy_value) {
                *total += part * weight;
            }
            cover += weight;
            if cover >= COVERED {
                break;
            }
        }
        self.copy = None;
        self.coords = cached;
        if cover <= 0.0 {
            return ([0.0; 3], 0.0);
        }

        (value.map(|v| v / cover), cover)
    }

    /// The normal Baked Lighting Stylized lights: the mesh's (no `relief`), or (Mesh + Height + Normal) its [`Texel::detail_normal`] at `relief`
    fn lit_normal(&mut self, relief: Option<f32>) -> [f32; 3] {
        match relief {
            Some(relief) => self.detail_normal(relief),
            None => self.coords().nrm.to_array(),
        }
    }

    /// The baked world normal (the mesh's without one) tilted by the baked height's slope times `relief`
    fn detail_normal(&mut self, relief: f32) -> [f32; 3] {
        let mesh = self.coords().nrm;
        let detail = self
            .baked_color(BakedMap::WorldNormal)
            .map(|packed| Vec3::from(packed) * 2.0 - Vec3::ONE)
            .filter(|n| n.length_squared() > MIN_NORMAL_LENGTH_SQUARED);
        let nrm = detail.map_or(mesh, Vec3::normalize);
        let i = (self.y * self.inp.gbuf.width + self.x) as usize;
        let (Some(surface), Some(slope)) = (self.surface(i), self.height_slope()) else { return nrm.to_array() };
        let tangent = surface.tangent.truncate();
        let bitangent = nrm.cross(tangent) * surface.tangent.w;
        let tilted = nrm - (tangent * slope[0] + bitangent * slope[1]) * HEIGHT_RELIEF * relief;
        tilted.try_normalize().unwrap_or(nrm).to_array()
    }

    /// The baked height's change per UV unit along U and V at this texel (central differences); None without a height bake
    fn height_slope(&self) -> Option<[f32; 2]> {
        let (width, height) = (self.res, self.inp.gbuf.height);
        let at = |x: u32, y: u32| self.inp.baked.sample_working(BakedMap::Height, x, y, (width, height), &self.inp.block_scales).map(|h| h[0]);
        let (origin_x, origin_y, tile_width, tile_height) = if let Some(grid) = self.inp.tile_grid {
            let block_width = (width / grid.cols.max(1)).max(1);
            let block_height = (height / grid.rows.max(1)).max(1);
            let scale = self.inp.block_scales.at(self.x, self.y);
            let tile_side = |block_side| ((block_side as f32 * scale).round() as u32).max(1);
            (self.x / block_width * block_width, self.y / block_height * block_height, tile_side(block_width), tile_side(block_height))
        } else {
            (0, 0, width, height)
        };

        let last_x = origin_x.saturating_add(tile_width.saturating_sub(1)).min(width.saturating_sub(1));
        let last_y = origin_y.saturating_add(tile_height.saturating_sub(1)).min(height.saturating_sub(1));
        if self.x > last_x || self.y > last_y {
            return None;
        }

        let (left, right) = (self.x.saturating_sub(1).max(origin_x), (self.x + 1).min(last_x));
        let (up, down) = (self.y.saturating_sub(1).max(origin_y), (self.y + 1).min(last_y));
        let du = (at(right, self.y)? - at(left, self.y)?) / (right - left).max(1) as f32 * tile_width as f32;
        let dv = (at(self.x, down)? - at(self.x, up)?) / (down - up).max(1) as f32 * tile_height as f32;

        Some([du, dv]).filter(|slope| slope.iter().all(|s| s.is_finite()))
    }

    fn baked(&self, m: BakedMap) -> Option<f32> {
        self.baked_color(m).map(|value| value[0])
    }

    fn baked_color(&self, map: BakedMap) -> Option<[f32; 3]> {
        self.inp.baked.sample_working(map, self.x, self.y, (self.res, self.inp.gbuf.height), &self.inp.block_scales)
    }

    /// This texel's ID color: from image resource `image` (nearest, as stored), or from mesh map `map` (the ID map) without one
    fn id_color(&self, image: Option<&str>, map: BakedMap) -> Option<[f32; 3]> {
        let Some(name) = image else { return self.baked_color(map) };
        let image = self.inp.images.get(name)?;
        let [red, green, blue, _] =
            image.sample_nearest((self.x as f32 + 0.5) / self.res.max(1) as f32, (self.y as f32 + 0.5) / self.inp.gbuf.height.max(1) as f32);
        Some([red, green, blue])
    }

    /// Where `proj` samples this texel: its coordinates, or for a projection from a frame on the surface (placed planar, warp) its place in the frame, and how much backface culling and the shape crop let through
    fn projected(&mut self, proj: &Projection) -> (Coords, f32) {
        let c = self.coords();
        if proj.frame().is_none() {
            return (c, 1.0);
        }

        let (center, _) = mesh_frame(self.inp.bounds);

        match self.world().and_then(|p| framed_cover(proj, p, c.nrm, center)) {
            Some((uv, cover)) => (Coords { uv, ..c }, cover),
            None => (c, 0.0),
        }
    }

    /// `place`'s fill at this texel in channel `ch`, every symmetric copy laid over each other when its symmetry is on
    /// (`cooked` holds a graph source's outputs)
    #[inline(always)]
    fn fill_place_texel(&mut self, place: FillPlace, source: Option<&Source>, ch: Channel, cooked: Option<&Cooked>) -> ([f32; 3], f32) {
        // Sample directly without symmetry to keep the common path free of the copy search
        if takes_symmetry(place.projection, place.fill.sampling) {
            self.symmetric(place.projection, place.fill.sampling, |texel| texel.fill_texel(place, source, ch, cooked))
        } else {
            self.fill_texel(place, source, ch, cooked)
        }
    }

    /// `place`'s fill sampled once at this texel: its value in channel `ch` (`source`, else the channel's default) and its coverage
    #[inline(always)]
    fn fill_texel(&mut self, place: FillPlace, source: Option<&Source>, ch: Channel, cooked: Option<&Cooked>) -> ([f32; 3], f32) {
        let FillPlace { fill, projection, depth, covers_all } = place;
        let sampling = fill.sampling;

        // A UV tile without its image leaves this channel to the layers below
        if let Some(Source::ImageTiles { tiles, .. }) = source
            && self.tile_image(tiles).is_empty()
        {
            return (ch.default_value(), 0.0);
        }

        let cover = if covers_all { 1.0 } else { self.cover(fill.sources.values(), projection, sampling, depth) };
        if let Some((name, normal_format)) = source.and_then(|source| self.image_read(source))
            && sampling.alpha_coverage
            && cover > 0.0
        {
            let (value, alpha) = self.image_value::<true>(name, normal_format, projection, sampling, ch.kind());
            return (value, cover * alpha);
        }

        let value = match source {
            Some(source) => self.source(source, projection, sampling, ch.kind(), cooked),
            None => ch.default_value(),
        };

        // A graph source's alpha output, or an image's own alpha, limits where the fill lays
        (value, cover * self.content_alpha(source, cooked, projection, sampling))
    }

    /// How much a fill projected by `proj` covers this texel: [`Texel::shape_cover`], then depth culling through the projector's `depth` map
    fn cover<'s>(&mut self, sources: impl Iterator<Item = &'s Source>, proj: &Projection, sampling: Sampling, depth: Option<&FillDepth>) -> f32 {
        #[cfg(test)]
        tests::COVER_CALLS.with(|count| count.set(count.get() + 1));

        // A placed projection covers its own volume and image
        if let Projection::Placed(placed) = proj {
            return self.placed_cover(placed);
        }

        let cover = self.shape_cover(sources, proj, sampling);
        match depth.zip(proj.depth_culling()) {
            Some((depth, culling)) if cover > 0.0 => {
                let copy_index = self.copy.map_or(0, |(index, _)| index);
                cover * self.world().map_or(1.0, |point| depth.cover(copy_index, point, culling.hardness))
            }
            _ => cover,
        }
    }

    /// How much a fill projected by `proj` covers this texel: wrap, shape crop and backface culling, and a cropped framed projection's image alpha
    fn shape_cover<'s>(&mut self, mut sources: impl Iterator<Item = &'s Source>, proj: &Projection, sampling: Sampling) -> f32 {
        let (Projection::Planar { projector, placed: Some(_), .. } | Projection::Warp { projector, .. }) = proj else {
            // Repeating with nothing cropped or culled, a fill covers every texel without looking up where the texel is
            if repeats_everywhere(proj, sampling) && projector_covers_all(proj) {
                return 1.0;
            }

            let coords = self.coords();
            return self.tile_cover(proj, &coords, sampling) * projector_cover(proj, &coords);
        };

        let (coords, cover) = self.projected(proj);

        // With per-channel alpha the caller applies image coverage
        if projector.crop == ShapeCrop::ExtendsOutside || projector.ignore_image_alpha || sampling.alpha_coverage {
            return cover * self.tile_cover(proj, &coords, sampling);
        }

        // Cropped to its shape, a framed projection takes the shape of its image too
        let image = sources.find_map(|source| self.image_read(source).and_then(|(name, _)| self.inp.images.get(name)));
        let samples = self.image_uvs(proj, &coords);
        let [(uv, _), ..] = samples;

        // Use the image's sampling footprint so minified color and coverage agree
        let alpha = image.map_or(1.0, |image| {
            let [footprint, ..] = match sampling.filtering {
                Filtering::BilinearHq => self.footprints(proj, &samples, image),
                Filtering::BilinearSharp | Filtering::Nearest => [1.0; 3],
            };
            image.sample_alpha(uv.x, uv.y, sampling, footprint).clamp(0.0, 1.0)
        });
        cover * alpha * self.tile_cover(proj, &coords, sampling)
    }

    /// The stack value anchor point `anchor` recorded for `channel` (the channel default for an
    /// anchor not evaluated yet)
    fn anchored(&self, anchor: LayerId, channel: Channel) -> [f32; 3] {
        let values = self.anchors.iter().rev().find(|(id, ..)| *id == anchor).and_then(|(_, values, _)| values.get(channel.index()).copied());
        values.unwrap_or_else(|| channel.default_value())
    }

    /// Whether anchor point `anchor` sits in a mask, where every channel holds the mask's gray.
    fn is_mask_anchor(&self, anchor: LayerId) -> bool {
        self.anchors.iter().rev().find(|(id, ..)| *id == anchor).is_some_and(|(_, _, mask)| *mask)
    }

    /// Output `output` of a cook of `graph` sampled through `projection`, as the graph holds it (RGBA); None without it.
    /// `light`: the output is sRGB colour, read and returned in linear light (only where [`Self::minified`]).
    fn graph_sample(&mut self, cooked: Option<&Cooked>, graph: &GraphRef, output: Option<&str>, projection: &Projection, light: bool) -> Option<[f32; 4]> {
        if let Projection::Placed(p) = projection {
            return self.placed_graph(cooked?, output, p, graph.unfiltered, light);
        }
        let image = cooked?.output(output)?;

        // Laid on 1:1: the very texel (the render covers the texture set, or each of its UV tiles; interpolated mesh UVs would
        // blur it at island edges and seams)
        if laid_one_to_one(projection) {
            let (x, y) = self.surface_texel.unwrap_or((self.x, self.y));
            if self.inp.tile_grid.is_none_or(|grid| cook_spans_atlas(graph, projection, grid.cols * grid.rows)) {
                return Some(graphs::at_texel(image, x, y, (self.inp.gbuf.width, self.inp.gbuf.height)));
            }
            // each UV tile shows the whole render
            let (block, side) = (self.inp.tile_res().max(1), self.inp.tile_res_at(x, y));
            return Some(graphs::at_texel(image, x % block, y % block, (side, side)));
        }

        let (coords, _) = self.projected(projection);
        let cooked = cooked?;
        if let Some(reads) = self.minified(graph, projection) {
            let sides = self.uv_sides(projection).unwrap_or_else(|| square(self.footprint(projection)));
            let mut sum = [0.0f32; 4];
            for (uv, weight) in self.image_uvs(projection, &coords).into_iter().filter(|(_, weight)| *weight > 0.0) {
                let value = cooked.sample_minified(output, uv, sides, [true, true], light, reads).unwrap_or([0.0; 4]);
                for (total, value) in sum.iter_mut().zip(value) {
                    *total += value * weight;
                }
            }
            return Some(sum);
        }
        let footprint = if graph.unfiltered { 0.0 } else { self.footprint(projection) };
        let mut sum = [0.0f32; 4];
        for (uv, weight) in self.image_uvs(projection, &coords).into_iter().filter(|(_, weight)| *weight > 0.0) {
            let value = cooked.sample_filtered(output, uv.x, uv.y, footprint).unwrap_or_else(|| graphs::sample(image, uv.x, uv.y));
            for (total, value) in sum.iter_mut().zip(value) {
                *total += value * weight;
            }
        }
        Some(sum)
    }

    /// How the project's fills read a minified image where the rules are measured ([`crate::minify::Minify`]).
    fn measured_reads(&self) -> Option<MinifiedReads> {
        let reads = self.inp.project.rules.minified;
        (!reads.is_native()).then_some(reads)
    }

    /// [`Self::measured_reads`] of `graph` laid through `projection`: only resampled and not set to one read per texel.
    fn minified(&self, graph: &GraphRef, projection: &Projection) -> Option<MinifiedReads> {
        self.measured_reads().filter(|_| !graph.unfiltered && !laid_one_to_one(projection))
    }

    /// `output` of `graph` laid through `projection`, read as a channel of `kind`.
    fn graph_channel(
        &mut self,
        cooked: Option<&Cooked>,
        graph: &GraphRef,
        output: Option<&str>,
        projection: &Projection,
        kind: ChannelKind,
    ) -> Option<[f32; 3]> {
        let linear = cooked.is_some_and(|cook| cook.is_linear(output));
        let light = kind == ChannelKind::Color && !linear && self.minified(graph, projection).is_some();
        let value = self.graph_sample(cooked, graph, output, projection, light)?;
        Some(graphs::graph_to_channel(kind, value, linear || light))
    }

    /// This texel's sides across and down in the image a UV projection lays (`None` for the others).
    fn uv_sides(&self, projection: &Projection) -> Option<[Vec2; 2]> {
        let step = self.inp.mesh_uv_step(self.x, self.y);
        let sides = [Vec2::new(step.x, 0.0), Vec2::new(0.0, step.y)];
        match projection {
            Projection::Uv { scale, rotation, .. } => Some(sides.map(placement(Vec2::from(*scale), *rotation, Vec2::ZERO))),
            Projection::UvTile => Some(sides),
            _ => None,
        }
    }

    /// [`Self::uv_sides`] where an image laid with `sampling` is filtered as the measured rules read a minified one: laid 1:1,
    /// one larger than the texture set is read once, at its own level.
    fn image_sides(&self, projection: &Projection, sampling: Sampling) -> Option<([Vec2; 2], MinifiedReads)> {
        let reads = self.measured_reads().filter(|_| sampling.filtering == Filtering::BilinearHq && !laid_one_to_one(projection))?;
        Some((self.uv_sides(projection)?, reads))
    }

    /// The size of this texel in the image coordinates `projection` reads ([`image_samples_with_rules`]): the UV tiling over the
    /// texels across a UV tile, or a volume projection's scale times the texel's size in projection space (from its
    /// triangle's area on the surface and in UV); 0 where it is not known (a texel off the mesh, the other projections).
    fn footprint(&mut self, projection: &Projection) -> f32 {
        let volume = match projection {
            Projection::Uv { scale, .. } => return scale[0].abs().max(scale[1].abs()) / self.inp.tile_res().max(1) as f32,
            Projection::Triplanar { scale, .. } => *scale,
            Projection::Planar { scale, .. } => 0.5 * *scale,
            // Placed projections filter per tap (`placed_graph`)
            _ => return 0.0,
        };
        let g = self.inp.gbuf;
        let Some(&t) = g.tri.get((self.y * g.width + self.x) as usize) else { return 0.0 };
        let Some([a, b, c]) = self.inp.mesh.tri(t as usize) else { return 0.0 };
        let m = self.inp.mesh;
        let (Some(pa), Some(pb), Some(pc), Some(ta), Some(tb), Some(tc)) =
            (m.positions.get(a), m.positions.get(b), m.positions.get(c), m.uvs.get(a), m.uvs.get(b), m.uvs.get(c))
        else {
            return 0.0;
        };
        let (lo, hi) = self.inp.bounds;
        let r = ((hi - lo).length() * 0.5).max(1e-4);
        let surface = (*pb - *pa).cross(*pc - *pa).length() / (r * r);
        let uv = (*tb - *ta).perp_dot(*tc - *ta).abs();
        let len = (surface / uv).sqrt() / g.width.max(1) as f32;
        let f = volume.abs() * len;
        if f.is_finite() { f } else { 0.0 }
    }

    /// Where placed projection `p` samples this texel (computed once per texel and projection).
    fn placed_taps(&mut self, p: &PlacedProjection) -> Taps {
        let key = std::ptr::from_ref(p) as usize;
        if let Some((k, taps)) = self.placed
            && k == key
        {
            return taps;
        }
        let taps = placed::taps(p, self.inp.bounds, &self.placed_point(p));
        self.placed = Some((key, taps));
        taps
    }

    /// What placed projection `p` needs of this texel: its UVs, surface point and normal, its two axes on the surface.
    /// Where an imported project's UVs overlap, a volume moved off the origin takes the surface nearest to its own centre.
    fn placed_point(&mut self, p: &PlacedProjection) -> placed::Point {
        let uv = self.coords().uv;
        let texel_len = 1.0 / self.inp.tile_res().max(1) as f32;
        let i = (self.y * self.inp.gbuf.width + self.x) as usize;
        let (gbuf, mesh) = (self.inp.gbuf, self.inp.mesh);
        let centre = if gbuf.hidden.is_empty() { None } else { placed::moved_centre(&p.volume, self.inp.bounds) };
        let Some(s) = centre.map_or_else(|| gbuf.surface(mesh, i), |centre| gbuf.surface_nearest(mesh, i, centre)) else {
            return placed::Point { uv, nrm: Vec3::Y, texel_len, ..placed::Point::default() };
        };
        let (axes, world_len) = self.texel_axes(s.tri).unwrap_or(([Vec3::ZERO; 2], 0.0));
        placed::Point { uv, pos: s.pos, nrm: s.nrm, axes, world_len, texel_len }
    }

    /// The world displacement of one texel step along x and along y on `triangle` (the surface's derivatives over its
    /// UVs), and the texel's isotropic size there; None on a degenerate triangle.
    fn texel_axes(&self, triangle: u32) -> Option<([Vec3; 2], f32)> {
        let g = self.inp.gbuf;
        let m = self.inp.mesh;
        let [a, b, c] = m.tri(triangle as usize)?;
        let (pa, pb, pc) = (*m.positions.get(a)?, *m.positions.get(b)?, *m.positions.get(c)?);
        let (ta, tb, tc) = (*m.uvs.get(a)?, *m.uvs.get(b)?, *m.uvs.get(c)?);
        let (e1, e2, d1, d2) = (pb - pa, pc - pa, tb - ta, tc - ta);
        let det = d1.x * d2.y - d2.x * d1.y;
        if !det.is_finite() || det.abs() < 1e-14 {
            return None;
        }
        let (w, h) = (g.width.max(1) as f32, g.height.max(1) as f32);
        let du = (e1 * d2.y - e2 * d1.y) / det;
        let dv = (e2 * d1.x - e1 * d2.x) / det;
        let len = (e1.cross(e2).length() / det.abs()).sqrt() / w;
        let axes = [du / w, dv / h];
        (axes.iter().all(|a| a.is_finite()) && len.is_finite()).then_some((axes, len))
    }

    /// How much placed projection `p` covers this texel: its coverage (clip, falloffs) times the share of its taps on
    /// the image (a tap outside a non-repeating image covers nothing).
    fn placed_cover(&mut self, p: &PlacedProjection) -> f32 {
        let taps = self.placed_taps(p);
        let axes = p.sampling_repeat().axes();
        let on: f32 = taps.used().iter().filter(|t| placed::covered(t.uv, axes)).map(|t| t.weight).sum();
        let c = taps.coverage * on;
        if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 }
    }

    /// [`Self::placed_cover`] for a placed projection, 1 for the others (a graph laid on through `projection`).
    fn projection_cover(&mut self, projection: &Projection) -> f32 {
        match projection {
            Projection::Placed(p) => self.placed_cover(p),
            _ => 1.0,
        }
    }

    /// The taps of `p` read through `read` (a value at an image coordinate with a footprint, `None` outside), each
    /// weighted; the taps without a value are left out (their coverage is in [`Self::placed_cover`]).
    fn placed_read(&mut self, p: &PlacedProjection, mut read: impl FnMut(&placed::Tap) -> Option<[f32; 4]>) -> [f32; 4] {
        let taps = self.placed_taps(p);
        let (mut sum, mut total) = ([0.0f32; 4], 0.0f32);
        for tap in taps.used().iter().filter(|t| t.weight > 0.0) {
            if let Some(v) = read(tap) {
                for (s, v) in sum.iter_mut().zip(v) {
                    *s += v * tap.weight;
                }
                total += tap.weight;
            }
        }
        if total > 0.0 { sum.map(|s| s / total) } else { [0.0; 4] }
    }

    /// Output `output` of a cook through placed projection `p`: each tap prefiltered by its own footprint
    /// (`unfiltered`: one bilinear read; `light`: as [`Self::graph_sample`]).
    fn placed_graph(&mut self, cooked: &Cooked, output: Option<&str>, p: &PlacedProjection, unfiltered: bool, light: bool) -> Option<[f32; 4]> {
        cooked.output(output)?;
        let wrap = p.sampling_repeat().axes();
        let reads = self.measured_reads().filter(|_| !unfiltered);
        Some(self.placed_read(p, |tap| {
            if let Some(reads) = reads {
                return cooked.sample_minified(output, tap.uv, tap.sides, wrap, light, reads);
            }
            let footprint = if unfiltered { 0.0 } else { tap.footprint };
            cooked.sample_wrapped(output, tap.uv.x, tap.uv.y, footprint, wrap)
        }))
    }

    /// An image through placed projection `p`: with [`Filtering::BilinearHq`] each tap prefiltered by its own footprint
    /// (`linear_color`: in linear light, an sRGB colour image's values come back linear); otherwise one bilinear read of
    /// the full image per tap, as stored.
    fn placed_image(&mut self, p: &PlacedProjection, image: &crate::store::ImageRes, sampling: Sampling, linear_color: bool) -> [f32; 4] {
        let wrap = p.sampling_repeat().axes();
        if sampling.filtering != Filtering::BilinearHq {
            return self.placed_read(p, |tap| image.sample_wrapped(tap.uv.x, tap.uv.y, wrap));
        }
        if let Some(reads) = self.measured_reads() {
            let covered = |uv: Vec2| (wrap[0] || (0.0..=1.0).contains(&uv.x)) && (wrap[1] || (0.0..=1.0).contains(&uv.y));
            return self.placed_read(p, |tap| covered(tap.uv).then(|| image.sample_minified(tap.uv, tap.sides, (wrap[0], wrap[1]), linear_color, reads)));
        }
        let side = image.width.max(image.height);
        self.placed_read(p, |tap| image.sample_filtered_wrapped(tap.uv.x, tap.uv.y, tap.footprint * side as f32, wrap, linear_color))
    }

    /// The coverage of a fill source: 1, or a graph source's alpha output. A source reading its alpha output itself (a
    /// material's opacity output on the opacity channel) is laid whole: its value is the coverage, not gated by itself
    /// (the reference app's cut-out leaves show the material's opacity, not opacity² over the channel's default).
    fn source_alpha(&mut self, source: Option<&Source>, cooked: Option<&Cooked>, projection: &Projection) -> f32 {
        match source {
            Some(Source::Graph(graph)) if graph.alpha_output.is_some() && graph.output != graph.alpha_output => self
                .graph_sample(cooked, graph, graph.alpha_output.as_deref(), projection, false)
                .map_or(1.0, |alpha| if alpha[0].is_finite() { alpha[0].clamp(0.0, 1.0) } else { 0.0 }),
            _ => 1.0,
        }
    }

    /// A layer content source's coverage: [`Self::source_alpha`], and an image's own alpha (a fill laid with a
    /// partly transparent image covers only where the image is opaque; a framed one's comes through [`Self::cover`]). Masks
    /// read images by their value alone.
    fn content_alpha(&mut self, source: Option<&Source>, cooked: Option<&Cooked>, projection: &Projection, sampling: Sampling) -> f32 {
        match source {
            Some(Source::Image { name, .. })
                if matches!(projection, Projection::Placed(_)) || self.inp.project.rules.blend.is_measured() && projection.frame().is_none() =>
            {
                let Some(image) = self.inp.images.get(name) else { return 1.0 };
                if let Projection::Placed(p) = projection {
                    let alpha = self.placed_image(p, image, sampling, false)[3];
                    return if alpha.is_finite() { alpha.clamp(0.0, 1.0) } else { 0.0 };
                }
                let (coords, _) = self.projected(projection);
                let alpha: f32 = self
                    .image_uvs(projection, &coords)
                    .into_iter()
                    .filter(|(_, weight)| *weight > 0.0)
                    .map(|(uv, weight)| image.sample(uv.x, uv.y)[3] * weight)
                    .sum();
                if alpha.is_finite() { alpha.clamp(0.0, 1.0) } else { 0.0 }
            }
            _ => self.source_alpha(source, cooked, projection),
        }
    }

    /// 1 where a fill placed by `proj` at `coords` lands inside its 0..1 tile on every axis `sampling.wrap` does not repeat, else 0
    fn tile_cover(&self, proj: &Projection, coords: &Coords, sampling: Sampling) -> f32 {
        if repeats_everywhere(proj, sampling) {
            return 1.0;
        }

        let (across, down) = sampling.wrap.repeats();
        let [(uv, _), ..] = self.image_uvs(proj, coords);
        let inside = |t: f32, repeats: bool| repeats || (0.0..1.0).contains(&t);
        if inside(uv.x, across) && inside(uv.y, down) { 1.0 } else { 0.0 }
    }

    /// The value `source` gives this texel through `projection`, read as a channel of `kind` (`cooked` holds a graph source's outputs)
    fn source(&mut self, source: &Source, projection: &Projection, sampling: Sampling, kind: ChannelKind, cooked: Option<&Cooked>) -> [f32; 3] {
        match source {
            // `None`: not rendered (the reason is in the graph store's problems)
            Source::Graph(graph) => self.graph_channel(cooked, graph, graph.output.as_deref(), projection, kind).unwrap_or([0.5; 3]),
            Source::Uniform(value) => *value,

            Source::Anchor { anchor, channel, ramp } if kind == ChannelKind::Color && !ramp.is_empty() => {
                let value = self.anchored(*anchor, *channel);

                // Signed values (height) span -1..1; a mask anchor's gray already spans 0..1 in every channel
                let signed = channel.kind() == ChannelKind::Signed && !self.is_mask_anchor(*anchor);
                let lightness = if signed { lum(value) * 0.5 + 0.5 } else { lum(value) };
                texturecraft_core::gradient(ramp, lightness).unwrap_or_default()
            }
            Source::Procedural { pattern, low, high, ramp } => {
                let (coords, _) = self.projected(projection);
                let pixels = if pattern.resolution.can_reduce() {
                    let uv_tile = self.inp.tile_res_at(self.x, self.y);
                    let texture_set = self.inp.project.texture_set(self.inp.ts).map_or(uv_tile, |set| set.resolution);
                    pattern_pixels(pattern, uv_tile, texture_set)
                } else {
                    None
                };
                let context = PatternContext { pixels, images: Some(self.inp.images) };
                let amount = if let Projection::Placed(p) = projection {
                    self.placed_read(p, |tap| Some([procedural_in(pattern, projection, &Coords { uv: tap.uv, ..coords }, &context); 4]))[0]
                } else {
                    procedural_in(pattern, projection, &coords, &context)
                };

                if kind == ChannelKind::Color && !ramp.is_empty() {
                    texturecraft_core::gradient(ramp, amount).unwrap_or_default()
                } else {
                    mix3(*low, *high, amount)
                }
            }
            Source::Image { name, normal_format } => self.image_value::<false>(name, *normal_format, projection, sampling, kind).0,
            Source::ImageTiles { tiles, normal_format } => {
                let name = self.tile_image(tiles);
                self.image_value::<false>(name, *normal_format, projection, sampling, kind).0
            }
            Source::Anchor { anchor, channel, .. } => self.anchor_value(*anchor, *channel, kind),
        }
    }

    /// The image resource and normal map convention `source` reads at this texel, if it is an image source
    fn image_read<'s>(&self, source: &'s Source) -> Option<(&'s str, NormalFormat)> {
        match source {
            Source::Image { name, normal_format } => Some((name, *normal_format)),
            Source::ImageTiles { tiles, normal_format } => Some((self.tile_image(tiles), *normal_format)),
            Source::Uniform(_) | Source::Procedural { .. } | Source::Anchor { .. } | Source::Graph(_) => None,
        }
    }

    /// The image of `tiles` for the UV tile whose atlas block holds this texel (empty when that tile has none)
    fn tile_image<'s>(&self, tiles: &'s BTreeMap<u32, String>) -> &'s str {
        let found = match self.inp.tile_grid {
            Some(grid) => {
                let block_column = (self.x / (self.inp.gbuf.width / grid.cols).max(1)).min(grid.cols - 1);
                let block_row = (self.y / (self.inp.gbuf.height / grid.rows).max(1)).min(grid.rows - 1);
                tiles.get(&grid.udim(block_column, block_row))
            }

            // A set without UV tiles is the one tile 1001
            None => tiles.get(texturecraft_core::UDIM_RANGE.start()).or_else(|| tiles.values().next()),
        };
        found.map_or("", String::as_str)
    }

    /// Sample the image through the projection and interpret its color for the requested channel.
    fn image_value<const WITH_ALPHA: bool>(
        &mut self,
        name: &str,
        normal_format: NormalFormat,
        projection: &Projection,
        sampling: Sampling,
        kind: ChannelKind,
    ) -> ([f32; 3], f32) {
        let Some(image) = self.inp.images.get(name) else { return ([0.5; 3], 0.0) };

        // A placed projection reads each of its taps
        if let Projection::Placed(placed) = projection {
            let linear = kind == ChannelKind::Color && image.srgb && sampling.filtering == Filtering::BilinearHq;
            let [red, green, blue, alpha] = self.placed_image(placed, image, sampling, linear);
            let rgb = [red, green, blue];
            let value = match kind {
                ChannelKind::Color if image.srgb && !linear => rgb.map(texturecraft_texel::srgb_to_linear),
                ChannelKind::NormalMap if normal_format == NormalFormat::DirectX => [rgb[0], 1.0 - rgb[1], rgb[2]],
                ChannelKind::Color | ChannelKind::NormalMap | ChannelKind::Data => rgb,
                ChannelKind::Scalar => [lum(rgb); 3],
                ChannelKind::Signed => [lum(rgb) * 2.0 - 1.0; 3],
            };
            return (value, if alpha.is_finite() { alpha.clamp(0.0, 1.0) } else { 0.0 });
        }

        let (coords, _) = self.projected(projection);
        let samples = self.image_uvs(projection, &coords);
        let footprints = match sampling.filtering {
            Filtering::BilinearHq => self.footprints(projection, &samples, image),
            Filtering::BilinearSharp | Filtering::Nearest => [1.0; 3],
        };

        // Blend projected planes in the same space when any of them reads a linear mip; the measured rules read every
        // colour in linear light
        let sides = self.image_sides(projection, sampling);
        let is_srgb_color = kind == ChannelKind::Color && image.srgb;
        let planes = samples.into_iter().zip(footprints).filter(|((_, weight), _)| *weight > 0.0);
        let blend_linear = is_srgb_color && (sides.is_some() || planes.clone().any(|(_, footprint)| crate::store::uses_mips(footprint)));
        let mut rgb = [0.0; 3];
        let mut alpha = 0.0;
        for ((uv, weight), footprint) in planes {
            let sampled = if let Some((sides, reads)) = sides {
                image.sample_minified(uv, sides, sampling.wrap.repeats(), blend_linear, reads)
            } else if blend_linear {
                image.sample_srgb_color(uv.x, uv.y, sampling, footprint)
            } else {
                image.sample_filtered(uv.x, uv.y, sampling, footprint)
            };

            for (total, value) in rgb.iter_mut().zip(sampled) {
                *total += value * weight;
            }
            if WITH_ALPHA {
                alpha += sampled[3] * weight;
            }
        }

        let value = match kind {
            ChannelKind::Color if is_srgb_color && !blend_linear => rgb.map(texturecraft_texel::srgb_to_linear),

            // Normal channels are OpenGL so a DirectX image's green flips
            ChannelKind::NormalMap if normal_format == NormalFormat::DirectX => [rgb[0], 1.0 - rgb[1], rgb[2]],
            ChannelKind::Color | ChannelKind::NormalMap | ChannelKind::Data => rgb,

            // Scalar and signed channels read the image's luminance
            ChannelKind::Scalar => [lum(rgb); 3],
            ChannelKind::Signed => [lum(rgb) * 2.0 - 1.0; 3],
        };
        (value, alpha.clamp(0.0, 1.0))
    }

    /// The value anchor point `anchor` recorded for `channel`, read as `kind` (colors read as gray
    /// where a scalar is needed). An anchor not evaluated yet (above this layer, hidden) reads the
    /// channel default.
    fn anchor_value(&self, anchor: LayerId, channel: Channel, kind: ChannelKind) -> [f32; 3] {
        let value = self.anchored(anchor, channel);
        let needs_gray = matches!(channel.kind(), ChannelKind::Color | ChannelKind::NormalMap | ChannelKind::Data)
            && matches!(kind, ChannelKind::Scalar | ChannelKind::Signed);
        if needs_gray { [lum(value); 3] } else { value }
    }

    /// The generator's ramp at this texel, before its global blur, balance, contrast and invert (on the section controls, before those too).
    fn generator_ramp(&mut self, generator: &Generator, maps: &GeneratorMaps) -> f32 {
        if let Some(wear) = wear_parameters(generator) {
            return self.wear_ramp(generator, &wear, maps);
        }

        if let Some(light) = &generator.light {
            let normal =
                self.generator_input_color(generator, BakedMap::WorldNormal).map_or_else(|| self.coords().nrm, |encoded| Vec3::from(encoded) * 2.0 - 1.0);
            let position = Vec3::from(self.position_input(generator));
            return sections::light_value(light, normal, position, generator.invert);
        }

        if let Some(section) = generator.section_controls() {
            return self.section_signal(generator, &section, maps);
        }

        // The kinds with only their own controls: resolved once per plan, not per texel
        let resolved;
        let controls = match maps.controls.as_deref() {
            Some(controls) => Some(controls),
            None => {
                resolved = generator.kind_controls();
                resolved.as_ref()
            }
        };
        match controls {
            Some(KindControls::Distance(distance)) => {
                let position = self.uniform_position_input(generator);
                return three_d_distance::distance_value(distance, position);
            }
            Some(KindControls::LinearGradient(gradient)) => {
                let position = self.uniform_position_input(generator);
                return three_d_distance::linear_gradient_value(gradient, position);
            }
            Some(KindControls::BorderDistance(border)) => return uv_border_distance::border_value(border, self.field_value(maps)),
            Some(KindControls::Grayscale(grayscale)) => return self.grayscale_conversion(grayscale),
            Some(KindControls::DrippingRust(rust)) => return dripping_rust::rust_value(rust, self.field_value(maps)),
            Some(KindControls::UvRandomColor(_) | KindControls::UvChecker(_)) => return self.field_value(maps),
            None => {}
        }

        let coords = self.coords();
        let earlier_micro = generator.earlier_micro().map_or(0.0, |(anchor, amount)| self.earlier_micro_detail(generator.kind, anchor, amount));

        // Micro details saved on the earlier model add to its curvature and occlusion inputs too
        let signal = match (generator.kind, &generator.detail) {
            (GeneratorKind::Curvature | GeneratorKind::EdgeWear, Some(detail)) => {
                // Detail sizes are blurred copies of the mesh map, so a replaced curvature input reads at its own size only
                let sizes = if generator.inputs.contains_key(&BakedMap::Curvature) { None } else { maps.sizes.as_deref() };
                let curvature = self.curvature_input(generator, maps);
                self.curvature_detail(detail, sizes, curvature, earlier_micro)
            }
            (GeneratorKind::EdgeWear, None) | (GeneratorKind::FiberGlassEdgeWear, _) => (self.curvature_input(generator, maps).unwrap_or(0.5) - 0.5) * 2.0,
            (GeneratorKind::Curvature, None) => self.curvature_input(generator, maps).unwrap_or(0.5),
            (GeneratorKind::Dirt, _) => 1.0 - self.occlusion_input(generator, maps).unwrap_or(1.0),
            (GeneratorKind::AmbientOcclusion, _) => self.occlusion_input(generator, maps).unwrap_or(1.0),
            (GeneratorKind::ThinAreas, _) => 1.0 - self.generator_input(generator, BakedMap::Thickness).unwrap_or(1.0),
            (GeneratorKind::Position, _) => coords.pos.dot(Vec3::from(generator.direction).try_normalize().unwrap_or(Vec3::Y)) * 0.5 + 0.5,
            (GeneratorKind::Direction, _) => coords.nrm.dot(Vec3::from(generator.direction).try_normalize().unwrap_or(Vec3::Y)) * 0.5 + 0.5,
            // World Space Normals and 3D Distance always compute with their own controls: these arms only keep the match whole
            (GeneratorKind::WorldSpaceNormals, _) => coords.nrm.y * 0.5 + 0.5,
            (
                GeneratorKind::ThreeDDistance
                | GeneratorKind::ThreeDLinearGradient
                | GeneratorKind::UvBorderDistance
                | GeneratorKind::GrayscaleConversion
                | GeneratorKind::DrippingRust
                | GeneratorKind::UvRandomColor
                | GeneratorKind::UvChecker,
                _,
            ) => 0.0,
        };
        let signal = if matches!(generator.kind, GeneratorKind::Curvature | GeneratorKind::EdgeWear) && generator.detail.is_some() {
            signal
        } else {
            signal + earlier_micro
        };
        let signal = if generator.noise_amount > 0.0 {
            let noise = world_noise(coords.pos, generator.noise_scale, generator.seed);
            if let (GeneratorKind::Curvature | GeneratorKind::EdgeWear, Some(detail)) = (generator.kind, &generator.detail) {
                // Break up curvature without inventing edges or cavities on a flat surface
                let neutral = if detail.mode == CurvatureMode::Raw { 0.5 } else { 0.0 };
                neutral + (signal - neutral) * (1.0 - noise * generator.noise_amount).max(0.0)
            } else {
                signal + (noise - 0.5) * generator.noise_amount
            }
        } else {
            signal
        };

        // A smooth step from black to white over 2 × softness around 1 − level
        let threshold = 1.0 - generator.level.clamp(0.0, 1.0);
        let softness = generator.softness.max(Generator::MIN_SOFTNESS);
        let ramp = ((signal - (threshold - softness)) / (2.0 * softness)).clamp(0.0, 1.0);
        ramp * ramp * (3.0 - 2.0 * ramp)
    }

    /// The signal a generator on its section controls adjusts at this texel: the axes of its map, its curvature or its occlusion
    fn section_signal(&mut self, generator: &Generator, section: &SectionParameters, maps: &GeneratorMaps) -> f32 {
        match generator.kind {
            GeneratorKind::Curvature => {
                let detail = generator.detail_in_use().unwrap_or_default();
                let sizes = if generator.inputs.contains_key(&BakedMap::Curvature) { None } else { maps.sizes.as_deref() };
                let curvature = self.curvature_input(generator, maps);
                self.curvature_detail(&detail, sizes, curvature, 0.0)
            }
            GeneratorKind::AmbientOcclusion => self.occlusion_input(generator, maps).unwrap_or(1.0),
            GeneratorKind::Position => {
                let position = self.position_input(generator);
                sections::axes_signal(position, &section.axes)
            }
            GeneratorKind::WorldSpaceNormals => {
                let normal = self.generator_input_color(generator, BakedMap::WorldNormal).unwrap_or_else(|| (self.coords().nrm * 0.5 + 0.5).to_array());
                sections::axes_signal(normal, &section.axes)
            }

            // Other kinds use their own evaluator
            GeneratorKind::EdgeWear
            | GeneratorKind::Dirt
            | GeneratorKind::ThinAreas
            | GeneratorKind::Direction
            | GeneratorKind::FiberGlassEdgeWear
            | GeneratorKind::ThreeDDistance
            | GeneratorKind::ThreeDLinearGradient
            | GeneratorKind::UvBorderDistance
            | GeneratorKind::GrayscaleConversion
            | GeneratorKind::DrippingRust
            | GeneratorKind::UvRandomColor
            | GeneratorKind::UvChecker => 0.0,
        }
    }

    /// The image in `generator`'s Position input, else this texel's position across the mesh's bounds: the baked Position map is not read, its normalisation is a bake setting
    fn position_input(&mut self, generator: &Generator) -> [f32; 3] {
        match generator.inputs.get(&BakedMap::Position) {
            Some(source) => self.source(source, &Projection::default(), Sampling::default(), ChannelKind::NormalMap, None),
            None => self.bounds_position().to_array(),
        }
    }

    /// A generator's whole-map field at this texel (0 without one)
    fn field_value(&self, maps: &GeneratorMaps) -> f32 {
        let texel = (self.y * self.inp.gbuf.width + self.x) as usize;
        maps.field.as_ref().and_then(|field| field.get(texel)).copied().unwrap_or(0.0)
    }

    /// The Grayscale Conversion generator at this texel: its image tiled and turned about the UV square's centre, made gray, balanced and contrasted
    fn grayscale_conversion(&mut self, grayscale: &GrayscaleConversionParameters) -> f32 {
        let degrees = if grayscale.safe_rotation { (grayscale.rotation / QUARTER_TURN_DEGREES).round() * QUARTER_TURN_DEGREES } else { grayscale.rotation };
        let (sin, cos) = degrees.to_radians().sin_cos();
        let centred = self.coords().uv - Vec2::splat(0.5);
        let at = Vec2::new(centred.x * cos - centred.y * sin, centred.x * sin + centred.y * cos) * grayscale.tile + Vec2::splat(0.5);
        let rgb = match grayscale.source.as_ref().unwrap_or(&EMPTY_IMAGE_SLOT) {
            Source::Image { name, .. } => self.inp.images.get(name).map_or([0.0; 3], |image| {
                let [red, green, blue, _] = image.sample(at.x, at.y);
                [red, green, blue]
            }),
            other => self.source(other, &Projection::default(), Sampling::default(), ChannelKind::NormalMap, None),
        };
        let gray = grayscale.grayscale.gray(rgb).clamp(0.0, 1.0);
        GeneratorGlobal { balance: grayscale.balance, contrast: grayscale.contrast, ..GeneratorGlobal::default() }.apply(gray)
    }

    /// The image in `generator`'s Position input, else this texel's position across the mesh's bounds scaled evenly: the longest side spans 0..1, the others centred on 0.5
    fn uniform_position_input(&mut self, generator: &Generator) -> Vec3 {
        if let Some(source) = generator.inputs.get(&BakedMap::Position) {
            return Vec3::from(self.source(source, &Projection::default(), Sampling::default(), ChannelKind::NormalMap, None));
        }

        let (low, high) = self.inp.bounds;
        let longest = (high - low).max_element().max(MIN_BOUNDS_EXTENT);
        self.world().map_or(Vec3::splat(0.5), |position| (position - (low + high) * 0.5) / longest + Vec3::splat(0.5))
    }

    /// This texel's world position across the mesh's bounds, 0..1 on each axis (0 where uncovered)
    fn bounds_position(&self) -> Vec3 {
        let (low, high) = self.inp.bounds;
        self.world().map_or(Vec3::ZERO, |position| ((position - low) / (high - low).max(Vec3::splat(MIN_BOUNDS_EXTENT))).clamp(Vec3::ZERO, Vec3::ONE))
    }

    /// A wear generator's value at this texel from its curvature, occlusion and grunge, before its global adjustments and invert
    fn wear_ramp(&mut self, generator: &Generator, wear: &WearParameters, maps: &GeneratorMaps) -> f32 {
        let curvature = self.curvature_input(generator, maps).map_or(0.0, |curvature| curvature - 0.5);

        // Blurred levels are copies of the mesh map, so a replaced curvature input is read at its own size only
        let sizes = if generator.inputs.contains_key(&BakedMap::Curvature) { None } else { maps.sizes.as_deref() };
        let blurred_curvature = self.blurred_curvature(wear::blur_sigma(generator.kind, wear), sizes, curvature);

        let occlusion = self.occlusion_input(generator, maps).unwrap_or(1.0);
        let grunge = if wear.custom_grunge {
            // An image not loaded yet reads mid gray, which leaves the wear as without grunge
            let gray = self.slot_color(generator, generator.grunge.as_ref(), &wear::custom_grunge_placement(wear)).map_or(0.5, lum);
            wear::custom_grunge(generator.kind, gray)
        } else {
            wear::grunge(generator.kind, wear, generator.seed, &self.coords())
        };
        wear::wear_value(generator.kind, wear, &WearInputs { curvature, blurred_curvature, occlusion, grunge })
    }

    /// The curvature deviation at this texel blurred to `sigma` (texels at 2K) between the two built levels around it; `curvature` without them
    fn blurred_curvature(&self, sigma: f32, curvature_sizes: Option<&CurvatureSizes>, curvature: f32) -> f32 {
        let Some((sizes, (baked_x, baked_y))) = curvature_sizes.zip(self.baked_curvature_texel()) else { return curvature };

        let level = |index: usize| sizes.levels.get(index).and_then(Option::as_deref).map(|level| level.sample(baked_x, baked_y));
        let (narrower, wider, weight) = wear::levels_around(sigma);
        let narrower = narrower.map_or(Some(curvature), level);
        match (narrower, level(wider)) {
            (Some(narrower), Some(wider)) => narrower + (wider - narrower) * weight,
            _ => curvature,
        }
    }

    /// The baked curvature map's texel under this texel (None outside the baked layout)
    fn baked_curvature_texel(&self) -> Option<(u32, u32)> {
        let working_size = (self.res, self.inp.gbuf.height);
        let texel_uv = [(self.x as f32 + 0.5) / working_size.0.max(1) as f32, (self.y as f32 + 0.5) / working_size.1.max(1) as f32];
        let baked_uv = self.inp.block_scales.bake_uv(texel_uv, working_size)?;
        let baked_size = (self.inp.baked.resolution, self.inp.baked.height(BakedMap::Curvature));
        Some(((baked_uv[0] * baked_size.0 as f32) as u32, (baked_uv[1] * baked_size.1 as f32) as u32))
    }

    /// The generator's value at this texel: its ramp finished by balance, contrast, invert and offset (its blur and resolution need neighbours: see [`generator_region`])
    fn generator(&mut self, generator: &Generator, maps: &GeneratorMaps) -> f32 {
        let ramp = self.generator_ramp(generator, maps);
        let adjusted = generator.section_controls().map_or(ramp, |section| sections::adjusted(generator.kind, &section, ramp));

        // An image still loading reads black, as it does where blur or resolution compute the generator over a region
        let textured = match generator.texture_in_use() {
            Some(texture) => texture_layer::blended_over(texture, adjusted, self.generator_texture(generator).unwrap_or(0.0)),
            None => adjusted,
        };

        finish_generator(generator, textured)
    }

    /// The gray of the generator's texture at this texel (None when it blends no texture)
    fn generator_texture(&mut self, generator: &Generator) -> Option<f32> {
        let texture = generator.texture_in_use()?;
        let rgb = self.slot_color(generator, texture.source.as_ref(), &texture_layer::texture_placement(texture))?;
        Some(texture_layer::texture_gray(texture, rgb))
    }

    /// The color of a generator's image slot holding `source` (None: empty, read as black) at this texel, read where `placement` puts it (None when its image isn't loaded)
    fn slot_color(&mut self, generator: &Generator, source: Option<&Source>, placement: &texture_layer::SlotPlacement) -> Option<[f32; 3]> {
        match source.unwrap_or(&EMPTY_IMAGE_SLOT) {
            Source::Image { name, .. } => {
                let image = self.inp.images.get(name)?.clone();
                let read = |coordinates: Vec2| {
                    let [red, green, blue, _] = image.sample(coordinates.x, coordinates.y);
                    Vec3::new(red, green, blue)
                };
                let color = match placement.triplanar_contrast {
                    Some(contrast) => {
                        let normal = self
                            .generator_input_color(generator, BakedMap::WorldNormal)
                            .map_or_else(|| self.coords().nrm, |encoded| Vec3::from(encoded) * 2.0 - 1.0);
                        let weights = texture_layer::triplanar_weights(contrast, normal);
                        let coordinates = texture_layer::triplanar_coordinates(placement, self.bounds_position());
                        weights.iter().zip(coordinates).fold(Vec3::ZERO, |sum, (weight, at)| sum + read(at) * *weight)
                    }
                    None => read(texture_layer::uv_coordinates(placement, self.coords().uv)),
                };
                Some(color.to_array())
            }

            // A value or an anchor reads the same wherever it is projected
            other => Some(self.source(other, &Projection::default(), Sampling::default(), ChannelKind::NormalMap, None)),
        }
    }

    /// How a micro detail saved before Micro Details moves an earlier-model generator's signal at this texel: anchor point `anchor`'s height times `amount` (0 where the anchor is not evaluated yet), an edge where raised and a cavity where recessed
    fn earlier_micro_detail(&self, kind: GeneratorKind, anchor: LayerId, amount: f32) -> f32 {
        let response = self.anchor_value(anchor, Channel::Height, ChannelKind::Signed)[0].clamp(-1.0, 1.0) * amount;
        match kind {
            GeneratorKind::Curvature | GeneratorKind::EdgeWear | GeneratorKind::AmbientOcclusion => response,

            // Dirt gathers in dents
            GeneratorKind::Dirt => -response,

            // Kinds the micro detail never moved, or without an earlier model
            GeneratorKind::FiberGlassEdgeWear
            | GeneratorKind::ThinAreas
            | GeneratorKind::Position
            | GeneratorKind::Direction
            | GeneratorKind::WorldSpaceNormals
            | GeneratorKind::ThreeDDistance
            | GeneratorKind::ThreeDLinearGradient
            | GeneratorKind::UvBorderDistance
            | GeneratorKind::GrayscaleConversion
            | GeneratorKind::DrippingRust
            | GeneratorKind::UvRandomColor
            | GeneratorKind::UvChecker => 0.0,
        }
    }

    /// The generator's curvature input at this texel with what its micro details add
    fn curvature_input(&mut self, generator: &Generator, maps: &GeneratorMaps) -> Option<f32> {
        let curvature = self.generator_input(generator, BakedMap::Curvature)?;
        let working_size = (self.res, self.inp.gbuf.height);
        let micro = maps.micro_curvature.as_ref().and_then(|micro| micro.term.at((self.x, self.y), working_size, &self.inp.block_scales));
        Some(curvature + micro.unwrap_or(0.0))
    }

    /// The generator's occlusion input at this texel, darkened by its micro details
    fn occlusion_input(&mut self, generator: &Generator, maps: &GeneratorMaps) -> Option<f32> {
        let occlusion = self.generator_input(generator, BakedMap::AmbientOcclusion)?;
        let working_size = (self.res, self.inp.gbuf.height);
        let micro = maps.micro_occlusion.as_ref().and_then(|micro| micro.at((self.x, self.y), working_size, &self.inp.block_scales));
        Some(occlusion * micro.unwrap_or(1.0))
    }

    /// Generator input `map` at this texel: what replaces the mesh map in the generator's inputs, else the mesh map (None when not baked).
    fn generator_input(&mut self, generator: &Generator, map: BakedMap) -> Option<f32> {
        match generator.inputs.get(&map) {
            // Keep legacy sampling for generator inputs without a sampling setting
            Some(source) => Some(self.source(source, &Projection::default(), Sampling::SAVED_BEFORE, ChannelKind::Scalar, None)[0]),
            None => self.baked(map),
        }
    }

    /// Generator input `map` at this texel as three channels (an encoded normal or position): what replaces the mesh map, else the mesh map (None when not baked)
    fn generator_input_color(&mut self, generator: &Generator, map: BakedMap) -> Option<[f32; 3]> {
        match generator.inputs.get(&map) {
            Some(source) => Some(self.source(source, &Projection::default(), Sampling::default(), ChannelKind::NormalMap, None)),
            None => self.baked_color(map),
        }
    }

    /// The curvature of `detail`'s mode at this texel from `curvature` (None: nothing to read), with its blurred detail sizes when given and an earlier micro detail's term (see [`Texel::earlier_micro_detail`]) as an edge where positive and a cavity where negative
    fn curvature_detail(&self, detail: &CurvatureDetail, curvature_sizes: Option<&CurvatureSizes>, curvature: Option<f32>, earlier_micro: f32) -> f32 {
        let combine = |edges: f32, cavities: f32| {
            let edges = 1.0 - (1.0 - edges) * (1.0 - earlier_micro.max(0.0));
            let cavities = 1.0 - (1.0 - cavities) * (1.0 + earlier_micro.min(0.0));
            match detail.mode {
                CurvatureMode::Edges => edges,
                CurvatureMode::Cavities => cavities,
                CurvatureMode::Both => 1.0 - (1.0 - edges) * (1.0 - cavities),
                CurvatureMode::Raw => 0.5 + 0.5 * (edges - cavities),
            }
        };

        // Without curvature to read only an earlier micro detail supplies edges or cavities
        let Some(curvature) = curvature else { return combine(0.0, 0.0) };
        let Some((baked_x, baked_y)) = self.baked_curvature_texel() else { return combine(0.0, 0.0) };

        let blurred = |index: usize| {
            curvature_sizes.and_then(|sizes| sizes.levels.get(index)).and_then(Option::as_deref).map_or(0.0, |level| level.sample(baked_x, baked_y))
        };
        let (mut edges, mut cavities) = (0.0f32, 0.0f32);
        for (index, (size, weight)) in CurvatureDetail::SIZES.iter().zip(detail.weights).enumerate() {
            let deviation = if index == 0 { curvature - 0.5 } else { blurred(index - 1) };

            let response = deviation * if *size == 0.0 { MAP_GAIN } else { GAIN_PER_DETAIL_TEXEL * size };
            let weight = weight.clamp(0.0, 1.0);
            edges = 1.0 - (1.0 - edges) * (1.0 - weight * response.clamp(0.0, 1.0));
            cavities = 1.0 - (1.0 - cavities) * (1.0 - weight * (-response).clamp(0.0, 1.0));
        }

        combine(edges, cavities)
    }

    fn mask(&mut self, plan: &MaskPlan) -> f32 {
        let mut value = plan.background;
        let mut skip = 0;
        if let Some((filtered_index, field)) = plan.start
            && let Some([filtered, ..]) = field.get(self.x, self.y)
        {
            value = filtered;
            skip = filtered_index + 1;
        }

        // Replay the prefix to record anchors skipped by the precomputed filter
        if let Some(last) = plan.effects.iter().take(skip).rposition(|e| matches!(*e.kind, EffectKind::Anchor)) {
            self.mask_effects(plan, plan.background, 0, last + 1);
        }
        self.mask_effects(plan, value, skip, plan.effects.len())
    }

    /// Mask effects `from..to` of `plan` over `value`, recording the anchors among them
    fn mask_effects(&mut self, plan: &MaskPlan, mut value: f32, from: usize, to: usize) -> f32 {
        let rules = self.inp.project.rules.blend;

        // Avoid amplifying rounding error when unpremultiplying faint paint
        const MIN_PAINT_COVERAGE: f32 = 1e-5;

        for effect in plan.effects.iter().take(to).skip(from) {
            if let Some([filtered, ..]) = effect.filtered_mask.and_then(|field| field.get(self.x, self.y)) {
                value = filtered;
                continue;
            }

            let opacity = effect.opacity.clamp(0.0, 1.0);
            match effect.kind {
                EffectKind::Paint | EffectKind::Path(_) => {
                    let (mut painted, mut coverage) = match effect.data.as_deref() {
                        Some(data) => (from_u16(data.get(self.o * 2).copied().unwrap_or(0)), from_u16(data.get(self.o * 2 + 1).copied().unwrap_or(0))),
                        None => (0.0, 0.0),
                    };

                    if effect.preview
                        && let Some(preview) = self.inp.preview
                    {
                        let mut stroke = (self.stroke * preview.opacity).clamp(0.0, 1.0);

                        // The stencil shapes the stroke as the commit does
                        if let Some(stencil) = preview.stencil.as_ref()
                            && stroke > 0.0
                        {
                            stroke *= self.stencil_paint(stencil).map_or(0.0, |(_, factor)| factor);
                        }

                        if preview.erase {
                            painted *= 1.0 - stroke;
                            coverage *= 1.0 - stroke;
                        } else {
                            // Clone and smudge show the values they carry instead of the mask gray
                            let deposited = preview.carried_mask.as_ref().map_or_else(
                                || preview.mask_gray.at(self.x, self.y, (self.inp.gbuf.width, self.inp.gbuf.height)),
                                |carried| from_u16(carried.get(self.x, self.y)[0]),
                            );
                            painted = deposited * stroke + painted * (1.0 - stroke);
                            coverage = stroke + coverage * (1.0 - stroke);
                        }
                    }

                    if coverage > 0.0 {
                        let layer_value = painted / coverage.max(MIN_PAINT_COVERAGE);
                        value += (rules.blended1(effect.blend, value, layer_value, true) - value) * coverage * opacity;
                    }
                }
                EffectKind::Fill { source, projection, sampling } => {
                    let projection = effect.projection.as_ref().unwrap_or(projection);
                    let cooked = effect.graph.as_deref();
                    let once = |texel: &mut Self| {
                        // A UV tile without its image covers nothing, as in a fill layer
                        if let Source::ImageTiles { tiles, .. } = source
                            && texel.tile_image(tiles).is_empty()
                        {
                            return ([0.0; 3], 0.0);
                        }

                        let fill = texel.source(source, projection, *sampling, ChannelKind::Scalar, cooked);
                        let cover = if effect.covers_all { 1.0 } else { texel.cover(std::iter::once(source), projection, *sampling, effect.depth.as_deref()) };
                        (fill, cover * texel.source_alpha(Some(source), cooked, projection))
                    };

                    // Sampled directly without symmetry, as `Texel::fill_place_texel` is
                    let ([fill, ..], cover) = if takes_symmetry(projection, *sampling) { self.symmetric(projection, *sampling, once) } else { once(self) };
                    value += (rules.blended1(effect.blend, value, fill, true) - value) * opacity * cover;
                }
                EffectKind::Generator(generator) => {
                    let generated = self.generator(generator, &effect.maps);
                    value += (rules.blended1(effect.blend, value, generated, true) - value) * opacity;
                }
                EffectKind::Levels(levels) => value += (levels.apply(value) - value) * opacity,
                EffectKind::Filter(filter @ Filter::GradientMap { debug: true, .. }) => {
                    let ramp = effect.ramp_at(filter, self.coords().uv.x.rem_euclid(1.0)).map_or(value, lum);
                    value += (ramp - value) * opacity;
                }
                EffectKind::Filter(Filter::GrayscaleConversion(conversion)) => {
                    let read = match &effect.input {
                        Some(source) => self.source(source, &Projection::default(), Sampling::default(), ChannelKind::Color, None),
                        None => [value; 3],
                    };
                    value += (conversion.gray(read, 1.0) - value) * opacity;
                }
                EffectKind::Filter(filter) => {
                    // A gray mask uses HSL lightness and reads neighbourhoods from the prepared mask plan
                    let filtered = effect.point(filter, ChannelKind::Scalar, [value; 3]).map_or(value, |gray| gray[0]);
                    value += (filtered - value) * opacity;
                }
                EffectKind::ColorSelection(selection) => {
                    let (selected, cover) = selection.value(self.id_color(selection.id_map.as_deref(), selection.map));
                    value += (rules.blended1(effect.blend, value, selected, true) - value) * opacity * cover;
                }
                EffectKind::Compare { op, value: constant, tolerance, left, right, channel, hardness } => {
                    let left = self.compare_side(*left, *channel, plan, value, *constant);
                    let right = self.compare_side(*right, *channel, plan, value, *constant);
                    let compared = op.mask(left, right, *tolerance, *hardness);
                    value += (rules.blended1(effect.blend, value, compared, true) - value) * opacity;
                }
                // A graph reading the stack comes precomputed through `MaskPlan::start`; one that could not be rendered
                // changes nothing
                EffectKind::Graph { graph, projection } => {
                    if let Some(v) = self.graph_sample(effect.graph.as_deref(), graph, graph.output.as_deref(), projection, false) {
                        let cover = self.projection_cover(projection);
                        value += (rules.blended1(effect.blend, value, v[0], true) - value) * opacity * cover;
                    }
                }
                // An anchor point inside a mask (imported projects) records the mask so far for fills reading it
                EffectKind::Anchor => self.anchors.push((effect.id, Acc::uniform(value.clamp(0.0, 1.0)), true)),
                // Content-only effects; a placeholder passes the mask through unchanged
                EffectKind::Material(_) | EffectKind::Placeholder { .. } => {}
            }
        }
        value.clamp(0.0, 1.0)
    }

    /// What one side of a compare effect in mask `plan` reads at this texel (0..1): `mask` is the mask so far
    fn compare_side(&mut self, side: CompareSource, channel: Channel, plan: &MaskPlan, mask: f32, constant: f32) -> f32 {
        let stack_below = self.below;
        let below = || stack_below.and_then(|acc| acc.get(channel.index()).copied()).unwrap_or_else(|| channel.default_value());
        let read = match side {
            CompareSource::ThisMask => return mask,
            CompareSource::Constant => return constant,
            CompareSource::LayersBelow => below(),
            CompareSource::ThisLayer => {
                let own = plan.layer.as_ref().and_then(|(content, chans)| {
                    let chan_plan = chans.iter().find(|chan_plan| chan_plan.ch == channel.index())?;
                    self.content(content, chan_plan)
                });

                // Where the layer is empty (or thin) it shows the stack below it
                let below = below();
                own.map_or(below, |(value, coverage)| mix3(below, value, coverage))
            }
        };
        match channel.kind() {
            ChannelKind::Color | ChannelKind::NormalMap | ChannelKind::Data => lum(read),
            ChannelKind::Scalar => read[0],
            ChannelKind::Signed => read[0] * 0.5 + 0.5,
        }
    }

    /// Put `channels` of `acc` aside on top of [`Texel::saved`]; where they start there.
    fn put_aside(&mut self, acc: &Acc, channels: impl Iterator<Item = usize>) -> usize {
        let start = self.saved.len();
        self.saved.extend(channels.filter_map(|ch| Some((ch, *acc.v.get(ch)?, *acc.cov.get(ch)?))));
        start
    }

    /// Lay the channels put aside from `start` back into `acc`, in order, and drop them.
    fn take_back(&mut self, acc: &mut Acc, start: usize) {
        for &(ch, v, cov) in self.saved.get(start..).unwrap_or_default() {
            if let (Some(slot), Some(slot_cov)) = (acc.v.get_mut(ch), acc.cov.get_mut(ch)) {
                *slot = v;
                *slot_cov = cov;
            }
        }
        self.saved.truncate(start);
    }

    /// Composite `nodes` over `acc`, recording anchors; true when it reached the `stop` layer (`acc` then holds the stack below it)
    fn eval(&mut self, nodes: &[Node], acc: &mut Acc) -> bool {
        for node in nodes {
            if self.stop == Some(node.draw) {
                self.below = Some(*acc);
                return true;
            }

            if node.mask.as_ref().is_some_and(|mask| mask.layer.is_some()) {
                self.below = Some(*acc);
            }
            let mask = self.tape_mask(node);
            match &node.content {
                // Masked-out groups still run when they record anchors or hold the stop layer
                Content::Group(children) if mask > 0.0 || node.has_anchor || self.stop.is_some() => {
                    // The folder's stack is laid in `acc` itself, the stack outside it put aside on the channels the
                    // folder changes (the others are the same inside and out)
                    let aside = self.put_aside(acc, node.touched.iter().copied());
                    group_reset(acc, &node.chans);
                    if self.eval(children, acc) {
                        // stopped inside: the stack below the stop layer is the folder's inner stack
                        self.saved.truncate(aside);
                        return true;
                    }

                    if mask > 0.0 {
                        mix_group_aside(self.saved.get_mut(aside..).unwrap_or_default(), acc, &node.chans, mask);
                    }
                    self.take_back(acc, aside);
                }
                Content::Fill { .. } | Content::Paint { .. } if mask > 0.0 => {
                    let before = if node.anchors.iter().any(|(_, cut)| cut.is_some()) { Some(*acc) } else { None };
                    // a hidden layer changes its channels only: those are put aside and taken back
                    let shown = node.hidden.then(|| self.put_aside(acc, node.chans.iter().map(|c| c.ch)));

                    // A layer lit by its material evaluates its other channels first (see `Texel::lit_content`)
                    if node.lights {
                        self.lit_content(node, acc, mask);
                    } else {
                        self.lit = None;
                        for chan_plan in &node.chans {
                            let below = acc.below(chan_plan);
                            if let Some((value, coverage)) = self.tape_content(&node.content, chan_plan, below) {
                                apply(acc, chan_plan, value, coverage, mask);
                            }
                        }
                    }

                    // Anchors inside the content stack read the stack cut at that point, lit by the same material
                    for (anchor, cut) in &node.anchors {
                        let recorded = match (cut, before) {
                            (Some(cut), Some(mut cut_acc)) => {
                                for chan_plan in &node.chans {
                                    let below = cut_acc.below(chan_plan);
                                    if let Some((value, coverage)) = self.content_over(&node.content, chan_plan, *cut, below) {
                                        apply(&mut cut_acc, chan_plan, value, coverage, mask);
                                    }
                                }
                                cut_acc
                            }
                            _ => *acc,
                        };
                        self.anchors.push((*anchor, recorded, false));
                    }
                    if let Some(aside) = shown {
                        self.take_back(acc, aside);
                    }
                    self.lit = None;
                    continue;
                }
                _ => {}
            }
            for (anchor, _) in &node.anchors {
                self.anchors.push((*anchor, *acc, false));
            }
        }
        false
    }

    /// Lay a layer lit by its material over `acc` under `mask`: its other channels go first, each evaluated once, and `self.lit` holds them over the stack below for its base colour's lighting
    #[inline(never)]
    fn lit_content(&mut self, node: &Node, acc: &mut Acc, mask: f32) {
        let base = Channel::BaseColor.index();
        let (material, others) = self.material(node, *acc, mask);
        self.lit = Some(material);

        for chan_plan in &node.chans {
            let content = match others.get(chan_plan.ch) {
                Some(other) if chan_plan.ch != base => *other,
                _ => self.tape_content(&node.content, chan_plan, acc.below(chan_plan)),
            };
            if let Some((value, coverage)) = content {
                apply(acc, chan_plan, value, coverage, mask);
            }
        }
    }

    /// Layer `node`'s other channels than its base colour laid over `below` under `mask`, and each one's content
    fn material(&mut self, node: &Node, below: Acc, mask: f32) -> (Acc, ChannelContents) {
        let base = Channel::BaseColor.index();
        let mut others = [None; NCH];
        let mut material = below;
        for chan_plan in node.chans.iter().filter(|chan_plan| chan_plan.ch != base) {
            let content = self.tape_content(&node.content, chan_plan, below.below(chan_plan));
            if let Some((value, coverage)) = content {
                apply(&mut material, chan_plan, value, coverage, mask);
            }
            if let Some(slot) = others.get_mut(chan_plan.ch) {
                *slot = content;
            }
        }
        (material, others)
    }

    /// Light layer `node`'s base colour as the full render does, after [`Texel::anchors_below`] recorded the stack below it
    fn light(&mut self, node: &Node) {
        let below = self.below.unwrap_or_else(Acc::defaults);
        let mask = self.node_mask(node);
        self.lit = Some(self.material(node, below, mask).0);
    }

    /// [`Texel::eval`] of the whole stack over `acc`, split along the path to the hot layer
    /// (`levels`, top level first). Cold (`warm` false) it evaluates everything, leaving in
    /// `accs` the stack before the path layer of each level and recording on `tape` the masks
    /// of the folders on the path and what the layers after the path contribute. Warm (`accs`
    /// loaded from the cache, `tape` replaying) only the hot layer is evaluated and the blends
    /// after it are replayed. The order of evaluation differs from `eval` only in masks, which
    /// read no stack values (given no anchor readers, see `BelowCache::prepare`), so the result
    /// is identical.
    fn eval_split(&mut self, mut acc: Acc, levels: &[LevelPlan], accs: &mut [Acc], masks: &mut [f32], warm: bool, tape: &mut Tape<'b>) -> Acc {
        let last = levels.len().saturating_sub(1);

        // A hidden or masked folder limits how far the evaluator descends
        let mut reach = last;
        for (d, lv) in levels.iter().enumerate() {
            if !warm {
                self.eval(&lv.below, &mut acc);
                if let Some(slot) = accs.get_mut(d) {
                    *slot = acc;
                }
            }
            if d == last {
                break;
            }

            let m = match &lv.at {
                Some(g) => self.taped(tape, |t| t.tape_mask(g)),
                None => 0.0,
            };
            if let Some(slot) = masks.get_mut(d) {
                *slot = m;
            }
            if m > 0.0 {
                continue;
            }

            reach = d;
            break;
        }

        let mut acc = accs.get(reach).copied().unwrap_or(acc);
        if reach == last
            && let Some(hot) = levels.get(last).and_then(|l| l.at.as_ref())
        {
            self.eval(std::slice::from_ref(hot), &mut acc);
        }

        // Back up: the layers after the path, then each folder's mix over the stack outside it
        for d in (0..=reach).rev() {
            if let Some(lv) = levels.get(d) {
                self.taped(tape, |t| t.eval(&lv.above, &mut acc));
            }
            if let Some(o) = d.checked_sub(1)
                && let (Some(outer), Some(g), Some(m)) = (accs.get(o), levels.get(o).and_then(|l| l.at.as_ref()), masks.get(o))
            {
                let inner = acc;
                acc = *outer;
                mix_group(&mut acc, &inner, &g.chans, *m);
            }
        }
        acc
    }

    /// The mask of node `n` at this texel, combined with the layer's height when it masks with
    /// height.
    fn node_mask(&mut self, n: &Node) -> f32 {
        if n.geometry.as_ref().is_some_and(|g| !self.in_geometry(g)) {
            return 0.0;
        }

        let m = match &n.mask {
            Some(mp) => self.mask(mp),
            None => 1.0,
        };
        if !n.height_mask.enabled || m <= 0.0 || m >= 1.0 {
            return m;
        }

        let height = Channel::Height.index();
        let h = n.chans.iter().find(|c| c.ch == height).and_then(|c| self.content(&n.content, c)).map_or(0.0, |(v, _)| v[0]);
        n.height_mask.apply(m, h)
    }

    /// Whether this texel lies in what geometry mask `g` shows.
    fn in_geometry(&self, g: &Geometry) -> bool {
        match g {
            Geometry::Parts(allowed) => self.in_parts(allowed),
            Geometry::Tiles { cols, rows, block, allowed } => {
                let (bx, by) = ((self.x / block.0).min(cols.saturating_sub(1)), (self.y / block.1).min(rows.saturating_sub(1)));
                allowed.get((by * cols + bx) as usize).copied().unwrap_or(true)
            }
        }
    }

    /// Whether this texel's triangle lies in a submesh `allowed` marks (uncovered texels and
    /// meshes without submeshes count as inside).
    fn in_parts(&self, allowed: &[bool]) -> bool {
        let g = self.inp.gbuf;
        let tri = g.tri.get((self.y * g.width + self.x) as usize).copied().unwrap_or(NO_TRI);
        if tri == NO_TRI {
            return true;
        }

        let first = tri.saturating_mul(3);
        let subs = &self.inp.mesh.submeshes;
        let holds = |k: usize| subs.get(k).is_some_and(|s| s.start <= first && first < s.start.saturating_add(s.count));

        // Submeshes are in index order; anything else is searched
        let k = subs.partition_point(|s| s.start <= first).checked_sub(1).filter(|k| holds(*k)).or_else(|| (0..subs.len()).find(|k| holds(*k)));
        k.and_then(|k| allowed.get(k).copied()).unwrap_or(true)
    }

    /// Record the anchors of the stack below layer `id` (`full` is the planned stack), to evaluate that layer on its own
    fn anchors_below(&mut self, full: &[Node], draw: (LayerId, usize)) -> Acc {
        self.anchors.clear();
        self.stop = Some(draw);
        let mut acc = Acc::defaults();
        self.eval(full, &mut acc);
        self.stop = None;
        acc
    }

    /// Straight value and coverage of one channel of a paint or fill layer at this texel (content effects and live stroke preview included); None where the layer is empty
    fn content(&mut self, content: &Content, c: &ChanPlan) -> Option<([f32; 3], f32)> {
        self.content_to(content, c, usize::MAX)
    }

    /// [`Texel::content`] with only the first `end` visible content effects
    fn content_to(&mut self, content: &Content, chan_plan: &ChanPlan, end: usize) -> Option<([f32; 3], f32)> {
        self.content_over(content, chan_plan, end, None)
    }

    /// [`Texel::content_to`] starting from `below` when given (an effect layer's channel: the stack below it, shown
    /// value and coverage, with the layer's own paint or fill laid over it before its effects). TextureCraft's own
    /// rules take the stack as fully covered; the measured rules keep its coverage, so over nothing an effect layer
    /// filters nothing and adds only its own paint or fill. A precomputed field already holds it.
    fn content_over(&mut self, content: &Content, chan_plan: &ChanPlan, end: usize, below: Option<([f32; 3], f32)>) -> Option<([f32; 3], f32)> {
        let start = chan_plan.start.and_then(|(stage, field)| {
            if stage < end {
                Some((stage, field))
            } else {
                field.anchor_stages.iter().rev().find(|(stage, _)| *stage < end).map(|(stage, field)| (*stage, field.as_ref()))
            }
        });
        let (mut value, mut coverage, skip) = match start.and_then(|(stage, field)| field.get(self.x, self.y).map(|texel| (stage, texel))) {
            Some((stage, texel)) => ([texel[0], texel[1], texel[2]], texel[3], stage + 1),
            None => {
                let (value, coverage) = match content {
                    Content::Fill { fill, projection, depth, covers_all } => {
                        let ch = Channel::ALL.get(chan_plan.ch).copied()?;
                        let source = fill.sources.get(&ch);
                        let projection = projection.as_deref().unwrap_or(&fill.projection);
                        let cooked = chan_plan.graph.as_deref();
                        self.fill_place_texel(FillPlace { fill, projection, depth: depth.as_deref(), covers_all: *covers_all }, source, ch, cooked)
                    }
                    Content::Paint { preview } => self.painted(chan_plan.data.as_deref(), chan_plan, *preview),
                    Content::Group(_) => return None,
                };
                match below {
                    Some((below_value, below_coverage)) if chan_plan.rules.is_measured() => {
                        let empty = DEFAULTS.get(chan_plan.ch).copied().unwrap_or([0.0; 3]);
                        let below_coverage = if below_coverage.is_finite() { below_coverage.clamp(0.0, 1.0) } else { 0.0 };
                        let below_value =
                            if below_coverage > 0.0 { [0, 1, 2].map(|i| (below_value[i] - empty[i] * (1.0 - below_coverage)) / below_coverage) } else { empty };
                        let (value, coverage) = over(chan_plan, BlendMode::Normal, below_value, below_coverage, value, coverage.clamp(0.0, 1.0));
                        (value, coverage, 0)
                    }
                    Some((below_value, _)) => (mix3(below_value, value, coverage.clamp(0.0, 1.0)), 1.0, 0),
                    None => (value, coverage, 0),
                }
            }
        };
        for effect in chan_plan.effects.iter().take(end).skip(skip) {
            (value, coverage) = self.content_effect(effect, chan_plan, value, coverage);
        }
        (coverage > 0.0).then_some((value, coverage.min(1.0)))
    }

    /// Straight value and coverage of one channel's painted data (premultiplied values plus coverage per texel), with the live stroke when `preview`
    fn painted(&mut self, data: Option<&[u16]>, chan_plan: &ChanPlan, preview: bool) -> ([f32; 3], f32) {
        // Coverage floor the premultiplied value is divided by
        const MIN_COVERAGE: f32 = 1e-5;

        let stroke_preview = if preview { self.inp.preview } else { None };
        let channel = Channel::ALL.get(chan_plan.ch);
        let mut stroke_alpha = stroke_preview.map_or(0.0, |stroke| {
            let strength = channel.and_then(|channel| stroke.carried_alpha.get(channel)).map_or(self.stroke, |alpha| from_u16(alpha.get(self.x, self.y)[0]));
            (strength * stroke.opacity).clamp(0.0, 1.0)
        });

        // Projection also uses the stencil color as base color
        let stencil_color = match stroke_preview.and_then(|stroke| stroke.stencil.as_ref()) {
            Some(stencil) if stroke_alpha > 0.0 => {
                let stencil_paint = self.stencil_paint(stencil);
                stroke_alpha *= stencil_paint.map(|(_, factor)| factor).unwrap_or(0.0);
                stencil_paint.and_then(|(color, _)| color)
            }
            _ => None,
        };

        let mut value = [0.0f32; 3];
        let mut coverage = 0.0f32;
        if let Some(texels) = data {
            let base = self.o * (chan_plan.comps + 1);
            for (component, slot) in value.iter_mut().take(chan_plan.comps).enumerate() {
                *slot = decode(chan_plan.kind, texels.get(base + component).copied().unwrap_or(0));
            }
            coverage = from_u16(texels.get(base + chan_plan.comps).copied().unwrap_or(0));
        }

        if let Some(stroke) = stroke_preview
            && stroke_alpha > 0.0
        {
            if stroke.erase {
                // Match the commit, which erases every painted channel when none are listed
                if stroke.values.is_empty() || channel.is_some_and(|channel| stroke.values.contains_key(channel)) {
                    value = value.map(|component| component * (1.0 - stroke_alpha));
                    coverage *= 1.0 - stroke_alpha;
                }
            } else if let Some(channel) = channel
                && let Some(stroke_value) = stroke.values.get(channel)
            {
                let stroke_value = match stencil_color {
                    Some(color) if *channel == Channel::BaseColor => color,
                    _ => match stroke.carried.get(channel) {
                        Some(carried) => {
                            let raw = carried.get(self.x, self.y).map(|stored| decode(chan_plan.kind, stored));
                            [raw[0], raw[1], raw[2]]
                        }
                        None => *stroke_value,
                    },
                };
                for component in 0..chan_plan.comps {
                    value[component] = stroke_value[component] * stroke_alpha + value[component] * (1.0 - stroke_alpha);
                }
                coverage = stroke_alpha + coverage * (1.0 - stroke_alpha);
            }
        }

        if coverage <= 0.0 {
            return ([0.0; 3], 0.0);
        }

        let inverse_coverage = 1.0 / coverage.max(MIN_COVERAGE);
        let straight = if chan_plan.comps == 3 { value.map(|component| component * inverse_coverage) } else { [value[0] * inverse_coverage; 3] };
        (straight, coverage.min(1.0))
    }

    /// Apply one content effect to a channel's straight value and coverage
    fn content_effect(&mut self, effect: &EffectPlan, chan_plan: &ChanPlan, value: [f32; 3], coverage: f32) -> ([f32; 3], f32) {
        if effect.blend == BlendMode::Disable && effect.kind.blends() {
            return (value, coverage);
        }

        if !effect.acts {
            return (value, coverage);
        }

        let opacity = effect.opacity.clamp(0.0, 1.0);
        match effect.kind {
            EffectKind::Paint | EffectKind::Path(_) => {
                let (painted, painted_coverage) = self.painted(effect.data.as_deref(), chan_plan, effect.preview);
                over(chan_plan, effect.blend, value, coverage, painted, painted_coverage * opacity)
            }
            EffectKind::Material(fill) => match Channel::ALL.get(chan_plan.ch).and_then(|ch| fill.sources.get(ch).map(|source| (*ch, source))) {
                Some((ch, source)) => {
                    let projection = effect.projection.as_ref().unwrap_or(&fill.projection);
                    let place = FillPlace { fill, projection, depth: effect.depth.as_deref(), covers_all: effect.covers_all };
                    let (material_value, weight) = self.fill_place_texel(place, Some(source), ch, effect.graph.as_deref());
                    over(chan_plan, effect.blend, value, coverage, material_value, weight * opacity)
                }
                None => (value, coverage),
            },
            EffectKind::Levels(levels) => match Channel::ALL.get(chan_plan.ch) {
                Some(&channel) if levels.remaps(channel) => {
                    let remapped = match chan_plan.kind {
                        ChannelKind::Color => levels.apply_rgb(value),
                        kind => per_unit(kind, value, |x| levels.apply(x)),
                    };
                    (mix3(value, remapped, opacity), coverage)
                }
                _ => (value, coverage),
            },
            // Baked lighting reads the texel's normal and occlusion, and lights the base color only
            EffectKind::Filter(filter @ Filter::BakedLighting { .. }) => match Channel::ALL.get(chan_plan.ch) {
                Some(Channel::BaseColor) => {
                    let ao = self.baked(BakedMap::AmbientOcclusion).unwrap_or(1.0);
                    let lit = match &effect.stylized {
                        Some(stylized) => {
                            let nrm = self.lit_normal(stylized.relief());
                            let curvature = self.baked(BakedMap::Curvature).unwrap_or(FLAT_CURVATURE);
                            let material = self.lit.unwrap_or_else(Acc::defaults);
                            stylized.shade(value, nrm, [ao, curvature], &*material)
                        }
                        None => {
                            let factor = filter.baked_light(self.coords().nrm.to_array(), ao).unwrap_or(1.0);
                            value.map(|x| (x * factor).clamp(0.0, 1.0))
                        }
                    };
                    (mix3(value, lit, opacity), coverage)
                }
                _ => (value, coverage),
            },
            // Environment lighting reads the texel's normal, occlusion and metal, and lights the base color only
            EffectKind::Filter(Filter::EnvironmentLighting { horizontal, vertical, exposure, height_intensity, ambient_occlusion, specular_occlusion }) => {
                match (Channel::ALL.get(chan_plan.ch), &effect.environment) {
                    (Some(Channel::BaseColor), Some(environment)) => {
                        let ao = self.baked(BakedMap::AmbientOcclusion).unwrap_or(1.0);
                        let nrm = Vec3::from(self.detail_normal(height_intensity / ENVIRONMENT_HEIGHT_UNIT));
                        let light = environment.irradiance(nrm, horizontal.to_radians(), vertical.to_radians())
                            * exposure.clamp(-Filter::ENVIRONMENT_EXPOSURE_STOPS, Filter::ENVIRONMENT_EXPOSURE_STOPS).exp2();
                        let material = self.lit.unwrap_or_else(Acc::defaults);
                        let lit = EnvironmentSh::shade(value, light, ao, [*ambient_occlusion, *specular_occlusion], &*material);
                        (mix3(value, lit, opacity), coverage)
                    }
                    _ => (value, coverage),
                }
            }

            // PBR Validate checks the base color against the layer's metal and leaves the other channels as they are
            EffectKind::Filter(Filter::PbrValidate(validate)) => match Channel::ALL.get(chan_plan.ch) {
                Some(Channel::BaseColor) => {
                    let metal = self.lit.and_then(|material| material.get(Channel::Metallic.index()).map(|metal| metal[0])).unwrap_or(0.0);
                    (mix3(value, validate.check(value, metal), opacity), coverage)
                }
                _ => (value, coverage),
            },
            // A gradient's debug view shows its ramp left to right across each UV tile
            EffectKind::Filter(filter @ Filter::GradientMap { debug: true, .. }) => {
                let ramp = effect
                    .ramp_at(filter, self.coords().uv.x.rem_euclid(1.0))
                    .map(|color| if chan_plan.kind == ChannelKind::Color { color } else { [lum(color); 3] });
                (ramp.map_or(value, |ramp| mix3(value, ramp, opacity)), coverage)
            }

            // Posterize with Apply to Alpha steps the content's coverage too
            EffectKind::Filter(filter @ Filter::Posterize { levels, alpha: true }) => {
                let stepped = coverage + (posterize(coverage, *levels) - coverage) * opacity;
                (filter.point(chan_plan.kind, value).map_or(value, |out| mix3(value, out, opacity)), stepped)
            }

            // Grayscale Conversion weighs the coverage as Alpha, or reads its Custom Input
            EffectKind::Filter(Filter::GrayscaleConversion(conversion)) => {
                let (custom_input, alpha) = match &effect.input {
                    Some(source) => (Some(self.source(source, &Projection::default(), Sampling::default(), ChannelKind::Color, None)), 1.0),
                    None => (None, coverage),
                };
                (mix3(value, conversion.channel_value(chan_plan.kind, value, custom_input, alpha), opacity), coverage)
            }

            // Neighbourhood filters come precomputed through `ChanPlan::start`
            EffectKind::Filter(filter) => (effect.point(filter, chan_plan.kind, value).map_or(value, |out| mix3(value, out, opacity)), coverage),
            // A graph reading nothing of the stack laid on like a fill: its output for the channel (a graph reading the
            // stack comes precomputed through `ChanPlan::start`)
            EffectKind::Graph { graph, projection } => match Channel::ALL.get(chan_plan.ch).and_then(|ch| Some((*ch, graph.output_for(*ch)?))) {
                Some((ch, output)) => {
                    let cooked = effect.graph.as_deref();
                    match self.graph_channel(cooked, graph, output, projection, ch.kind()) {
                        Some(laid) => {
                            let alpha = match graph.output_alphas.get(&ch).map(String::as_str).or(graph.alpha_output.as_deref()) {
                                Some(alpha) => self.graph_sample(cooked, graph, Some(alpha), projection, false).map_or(1.0, |alpha| alpha[0].clamp(0.0, 1.0)),
                                None => 1.0,
                            };
                            let cover = self.projection_cover(projection);
                            over(chan_plan, effect.blend, value, coverage, laid, opacity * alpha * cover)
                        }
                        None => (value, coverage),
                    }
                }
                None => (value, coverage),
            },
            // Anchors are recorded by `eval`; mask-only effects and placeholders leave content as it is
            EffectKind::Anchor
            | EffectKind::Fill { .. }
            | EffectKind::Generator(_)
            | EffectKind::ColorSelection(_)
            | EffectKind::Compare { .. }
            | EffectKind::Placeholder { .. } => (value, coverage),
        }
    }
}

/// True if folder channel `c` composites its children on their own: under the measured rules, a folder whose mode is
/// not passthrough.
fn isolates(c: &ChanPlan) -> bool {
    c.rules.is_measured() && c.blend != BlendMode::Passthrough
}

/// Turn the stack below a folder into the stack its children start from: on the channels the folder isolates
/// ([`isolates`]) nothing, elsewhere the same.
fn group_reset(acc: &mut Acc, chans: &[ChanPlan]) {
    for c in chans.iter().filter(|c| isolates(c)) {
        if let (Some(slot), Some(cov), Some(d)) = (acc.v.get_mut(c.ch), acc.cov.get_mut(c.ch), DEFAULTS.get(c.ch)) {
            *slot = *d;
            *cov = 0.0;
        }
    }
}

/// Mix a folder's inner stack into the stack outside it by its opacity and mask `m`: a straight mix, or on the
/// channels it isolates ([`isolates`]) its own composite laid over with the folder's mode.
fn mix_group(acc: &mut Acc, inner: &Acc, chans: &[ChanPlan], m: f32) {
    for c in chans {
        let (Some(a), Some(b), Some(&ac), Some(&bc)) = (acc.get(c.ch).copied(), inner.get(c.ch).copied(), acc.cov.get(c.ch), inner.cov.get(c.ch)) else {
            continue;
        };
        let (v, cov) = mix_group_channel(c, (a, ac), (b, bc), m);
        if let (Some(slot), Some(slot_cov)) = (acc.v.get_mut(c.ch), acc.cov.get_mut(c.ch)) {
            *slot = v;
            *slot_cov = cov;
        }
    }
}

/// [`mix_group`] into the stack outside the folder as [`Texel::put_aside`] left it (`outside`, its channels in any
/// order), from the folder's stack `inner`.
fn mix_group_aside(outside: &mut [Saved], inner: &Acc, chans: &[ChanPlan], m: f32) {
    for c in chans {
        let (Some((_, a, ac)), Some(b), Some(&bc)) = (outside.iter_mut().find(|(ch, ..)| *ch == c.ch), inner.get(c.ch).copied(), inner.cov.get(c.ch)) else {
            continue;
        };
        (*a, *ac) = mix_group_channel(c, (*a, *ac), (b, bc), m);
    }
}

/// Channel `c` of a folder's stack (`inner`, value and coverage) mixed into the stack outside it by mask `m`.
#[inline]
fn mix_group_channel(c: &ChanPlan, (a, ac): ([f32; 3], f32), (b, bc): ([f32; 3], f32), m: f32) -> ([f32; 3], f32) {
    if isolates(c) {
        // The folder's composite over nothing at its coverage: straight for the blend, as it shows (over the
        // channel default) for replace, which lays the whole composite.
        let empty = DEFAULTS.get(c.ch).copied().unwrap_or([0.0; 3]);
        let top = if c.blend == BlendMode::Replace || bc <= 0.0 { b } else { [0, 1, 2].map(|i| (b[i] - empty[i] * (1.0 - bc)) / bc) };
        mix_over(c.blend, a, ac, top, bc, c.opacity * m, empty, c.unit, c.comps)
    } else {
        let w = c.opacity * m;
        (mix3(a, b, w), ac + (bc - ac) * w)
    }
}

#[inline]
fn apply(acc: &mut Acc, c: &ChanPlan, v: [f32; 3], cov: f32, mask: f32) {
    let Some(a) = acc.get(c.ch).copied() else { return };
    if c.rules.is_measured() {
        let (Some(&below), Some(&empty)) = (acc.cov.get(c.ch), DEFAULTS.get(c.ch)) else { return };
        let (out, out_cov) = if c.from_below {
            // An effect layer's content is the stack below carried on: it takes the stack's place, value and
            // coverage, by the layer's strength.
            let shown = [0, 1, 2].map(|i| v[i] * cov + empty[i] * (1.0 - cov));
            mix_over(BlendMode::Replace, a, below, shown, cov, c.opacity * mask, empty, c.unit, c.comps)
        } else {
            mix_over(c.blend, a, below, v, cov, c.opacity * mask, empty, c.unit, c.comps)
        };
        if let (Some(slot), Some(slot_cov)) = (acc.v.get_mut(c.ch), acc.cov.get_mut(c.ch)) {
            *slot = out;
            *slot_cov = out_cov;
        }
        return;
    }
    let w = if c.blend == BlendMode::Replace { c.opacity * mask } else { cov * c.opacity * mask };
    let blended = blend_chan(c, c.blend, a, v);
    if let Some(slot) = acc.get_mut(c.ch) {
        *slot = mix3(a, blended, w);
    }
}

/// Composite `tiles` of texture set `inp.ts` into `out` (other tiles are left as they are).
pub fn composite_tiles(inp: &Inputs, out: &mut Composite, tiles: &[(u32, u32)]) {
    composite_tiles_cached(inp, out, tiles, None);
}

/// Tiles per side of the blocks a composite works through (bounds neighbourhood-filter memory).
pub const BLOCK: u32 = 16;

/// [`composite_tiles`], serving everything but the hot layer from `below` where it can (and
/// filling it). The borrowed mesh is fingerprinted once per batch. Callers with an owned mesh
/// can use [`composite_tiles_with_projectors`] for constant-time identity checks.
pub fn composite_tiles_cached(inputs: &Inputs, out: &mut Composite, tiles: &[(u32, u32)], mut below: Option<&mut BelowCache>) {
    if let Some(cache) = below.as_deref_mut() {
        cache.bind_borrowed_mesh(inputs.mesh);
    }

    let projectors = ProjectorDepthCache::default();
    let mut inputs = EvaluationInputs::new(inputs, &projectors);
    composite_evaluation_tiles(&mut inputs, out, tiles, below);
}

/// Composite tile batches with a reusable cache for the mesh owned by the caller.
pub fn composite_tiles_with_projectors(
    inputs: &Inputs,
    mesh: &Arc<Mesh>,
    projectors: &mut ProjectorDepthCache,
    out: &mut Composite,
    tiles: &[(u32, u32)],
    mut below: Option<&mut BelowCache>,
) {
    if !std::ptr::eq(inputs.mesh, mesh.as_ref()) {
        composite_tiles_cached(inputs, out, tiles, None);
        return;
    }

    projectors.bind(mesh);
    if let Some(cache) = below.as_deref_mut() {
        cache.bind_mesh(mesh);
    }

    let mut inputs = EvaluationInputs::new(inputs, projectors).of_the_session_stack();
    composite_evaluation_tiles(&mut inputs, out, tiles, below);
}

fn composite_evaluation_tiles(inp: &mut EvaluationInputs, out: &mut Composite, tiles: &[(u32, u32)], below: Option<&mut BelowCache>) {
    if (inp.gbuf.width, inp.gbuf.height) != (out.resolution, out.height) {
        return;
    }

    evaluate_tiles(
        inp,
        tiles,
        below,
        || false,
        |value, lane, output| {
            let stored = crate::channel_store::stored(lane.format, lane.signed, value, lane.n);
            for (component, slot) in stored.into_iter().zip(output) {
                *slot = if lane.signed { to_u16_signed(component) } else { to_u16(component) };
            }
        },
        |(tx, ty), channels, data| {
            for (channel, tile) in channels.iter().zip(data) {
                if let Some(image) = out.channels.get_mut(channel) {
                    image.set_tile(tx, ty, tile);
                }
            }
        },
    );
}

/// Evaluate the material in `inputs` into unquantized channel tiles for another compositor.
/// The caller supplies the stack it wants to evaluate and uses channel defaults for empty tiles.
pub fn composite_linear_tiles(
    inputs: &Inputs<'_>,
    projectors: &ProjectorDepthCache,
    tiles: &[(u32, u32)],
    cancelled: impl Fn() -> bool,
    consume: impl FnMut((u32, u32), &[Channel], Vec<Option<Arc<Vec<f32>>>>),
) {
    let mut inputs = EvaluationInputs::new(inputs, projectors).of_the_session_stack();
    evaluate_tiles(
        &mut inputs,
        tiles,
        None,
        cancelled,
        |value, _, output| {
            for (component, slot) in value.into_iter().zip(output) {
                *slot = component;
            }
        },
        consume,
    );
}

fn evaluate_tiles<T: Copy + Default + Send + Sync>(
    inp: &mut EvaluationInputs,
    tiles: &[(u32, u32)],
    mut below: Option<&mut BelowCache>,
    cancelled: impl Fn() -> bool,
    encode: impl Fn([f32; 3], &Lane, &mut [T]) + Sync,
    mut consume: impl FnMut((u32, u32), &[Channel], Vec<Option<Arc<Vec<T>>>>),
) {
    let Ok(set) = inp.project.texture_set(inp.ts) else { return };

    if !tiles.is_empty() {
        prepare_generators(inp, None);
    }

    let split = below.as_deref_mut().and_then(|b| b.prepare(inp));

    // Avoid caching tiles that would immediately evict each other
    let levels = split.as_ref().map_or(1, Vec::len);
    let estimate = TILE_AREA * levels * set.channel_list().iter().map(|c| c.components()).sum::<usize>() * std::mem::size_of::<f32>();
    let tile_bytes = below.as_deref().and_then(BelowCache::tile_bytes).unwrap_or(estimate).max(1);
    let fits = below.as_deref().is_some_and(|b| tiles.len().max(b.pass) <= b.limit() / tile_bytes);
    let mut blocks: BTreeMap<(u32, u32), Vec<(u32, u32)>> = BTreeMap::new();
    for t in tiles {
        blocks.entry((t.1 / BLOCK, t.0 / BLOCK)).or_default().push(*t);
    }

    let channels = evaluation_channels(inp, set.channel_list());
    if !blocks.is_empty() && channels.contains(&Channel::BaseColor) && uses_environment(inp.project, &set.stack, 0) {
        inp.environment();
    }

    let hot = split.as_deref().and_then(<[Level]>::last);

    // A stroke preview is absent from StackKey, so it disables field retention
    let retain_fields = below.is_some() && inp.preview.is_none() && has_neighbourhood(inp, &set.stack);
    let key = if retain_fields { StackKey::new(inp.project, inp.pixels, inp.baked, inp.images, inp.ts, &set.stack).map(Arc::new) } else { None };
    let size = (inp.gbuf.width, inp.gbuf.height);

    // Whole-set fields are computed once for every block: kept by the set's cache across composites, or for this
    // composite only. The stack's key, when built, also tells the cache whether its entries are current.
    let mut whole_set = match below.as_deref_mut() {
        Some(b) => std::mem::take(&mut b.fields),
        None => SetFieldCache::single(),
    };
    whole_set.begin(key.clone());

    // Release fields when a stroke or stack change disables retention
    if key.is_none()
        && let Some(cache) = below.as_deref_mut()
    {
        cache.held = None;
    }

    for (block_index, block) in &blocks {
        if cancelled() {
            break;
        }

        let uncached = |tile: &(u32, u32)| below.as_deref().zip(split.as_deref()).is_none_or(|(cache, _)| cache.tile(*tile).is_none());
        let fresh: Vec<(u32, u32)> = block.iter().copied().filter(uncached).collect();
        let held = below.as_deref().and_then(|cache| cache.held.as_ref()).filter(|held| {
            key.as_ref().is_some_and(|key| **key == *held.key)
                && held.size == size
                && fresh.iter().all(|tile| held.stack_tiles.contains(tile))
                && block.iter().all(|tile| held.hot_tiles.contains(tile))
        });
        let ahead: Vec<(u32, u32)> = match (&key, below.as_deref()) {
            (Some(_), Some(cache)) if held.is_none() => {
                cache.ahead.iter().copied().filter(|tile| (tile.1 / BLOCK, tile.0 / BLOCK) == *block_index && !block.contains(tile)).collect()
            }
            _ => Vec::new(),
        };
        let fields: Arc<Fields> = match (held, &key) {
            (Some(held), _) => held.fields.clone(),
            (None, Some(key)) if !ahead.is_empty() => {
                // Filter the current and following tiles as one run
                let planned_tiles: Vec<(u32, u32)> = block.iter().chain(&ahead).copied().collect();
                let uncached_planned_tiles: Vec<(u32, u32)> = planned_tiles.iter().copied().filter(uncached).collect();
                let fields = Arc::new(block_fields(inp, &channels, &set.stack, split.as_deref(), &uncached_planned_tiles, &planned_tiles, &mut whole_set));
                let hot_tiles: std::collections::BTreeSet<(u32, u32)> = planned_tiles.iter().copied().collect();
                let stack_tiles = if hot.is_some() && uncached_planned_tiles.len() < planned_tiles.len() {
                    uncached_planned_tiles.into_iter().collect()
                } else {
                    hot_tiles.clone()
                };
                if let Some(cache) = below.as_deref_mut() {
                    cache.held = Some(HeldFields { key: key.clone(), size, stack_tiles, hot_tiles, fields: fields.clone() });
                }
                fields
            }
            _ => Arc::new(block_fields(inp, &channels, &set.stack, split.as_deref(), &fresh, block, &mut whole_set)),
        };

        let quota = match below.as_deref() {
            Some(_) if fits => usize::MAX,
            Some(b) => b.limit().saturating_sub(b.bytes()) / tile_bytes,
            None => 0,
        };

        let cached = below.as_deref().zip(split.as_deref());
        let records = composite_block(inp, (&set.stack, &channels), block, cached, quota, &fields, (&encode, &mut consume));
        if let Some(b) = below.as_deref_mut() {
            for t in block {
                b.touch(*t);
            }
            for (t, bands) in records {
                b.insert(t, bands);
            }
        }
    }

    whole_set.end(inp);
    if let Some(cache) = below {
        cache.fields = whole_set;
        // Release fields at the end of the pass
        if cache.ahead.is_empty() {
            cache.held = None;
        }
    }
}

/// Whether a visible layer in this draw needs the diffuse environment before parallel tile planning.
fn uses_environment(project: &Project, stack: &[LayerId], depth: usize) -> bool {
    if depth > texturecraft_core::project::MAX_DEPTH {
        return false;
    }

    stack.iter().any(|id| {
        let Some(own) = project.layers.get(id).filter(|layer| layer.visible) else { return false };
        let Some(layer) = project.content_layer(own.id) else { return false };
        if !layer.children().is_empty() {
            return uses_environment(project, layer.children(), depth + 1);
        }

        layer.blend(Channel::BaseColor).is_some_and(|blend| blend.opacity > 0.0 && blend.mode != BlendMode::Disable)
            && layer.content_effects.iter().any(|effect| {
                effect.visible
                    && matches!(effect.kind, EffectKind::Filter(Filter::EnvironmentLighting { .. }))
                    && effect.applied_blend(Some(Channel::BaseColor)).opacity > 0.0
            })
    })
}

/// Whether a layer drawn by `stack` has a neighbourhood filter in its mask or content effects.
fn has_neighbourhood(inp: &EvaluationInputs, stack: &[LayerId]) -> bool {
    let working_width = inp.gbuf.width;
    let mut order = Vec::new();
    draw_order(inp, stack, 0, DrawPlacement::default(), false, &mut order);
    order.into_iter().any(|(id, _)| {
        let masked = layer_mask(inp.project, id).is_some_and(|mask| mask.enabled && neighbourhood(&mask.effects, working_width).is_some());
        masked || inp.project.content_layer(id).is_some_and(|layer| !layer.is_group() && neighbourhood(&layer.content_effects, working_width).is_some())
    })
}

/// The neighbourhood fields compositing `tiles` reads: those of every layer of `stack` over the tiles the cache lacks (`fresh`),
/// and off the path to the `hot` layer only there; the hot layer's over all of `tiles`. Whole-set fields of the stack come
/// from `whole_set` when it holds them, and are kept in it.
fn block_fields(
    inp: &EvaluationInputs,
    channels: &[Channel],
    stack: &[LayerId],
    split: Option<&[Level]>,
    fresh: &[(u32, u32)],
    tiles: &[(u32, u32)],
    whole_set: &mut SetFieldCache,
) -> Fields {
    let hot = split.and_then(|levels| levels.last().zip(level_offsets(inp.project, levels).last().copied()));
    match hot {
        Some((hot, around)) if fresh.len() < tiles.len() => {
            let mut fields = fields_of(inp, channels, (stack, ContentsOffset::NONE), fresh, Some(whole_set));
            fields.extend(fields_of(inp, channels, (&[hot.at], around), tiles, None));
            fields
        }
        _ => fields_of(inp, channels, (stack, ContentsOffset::NONE), tiles, Some(whole_set)),
    }
}

/// Rows of a tile composited as one parallel task.
const BAND: u32 = 16;

/// One band of a tile: per-channel buffers, what to cache of it (when recorded) and whether
/// any texel is covered.
type BandResult<T> = (Vec<Vec<T>>, Option<Band>, bool);

/// Per-channel tiles of one composited tile and whether any texel is covered.
type Joined<T> = (Vec<Option<Arc<Vec<T>>>>, bool);

/// Composite one block of tiles, split along the path to the hot layer when `below` holds it;
/// returns what to cache (for at most `quota` tiles).
fn composite_block<T: Copy + Default + Send + Sync>(
    inp: &EvaluationInputs,
    (stack, planned_channels): (&[LayerId], &[Channel]),
    tiles: &[(u32, u32)],
    below: Option<(&BelowCache, &[Level])>,
    quota: usize,
    fields: &Fields,
    (encode, consume): (&(impl Fn([f32; 3], &Lane, &mut [T]) + Sync), &mut impl FnMut((u32, u32), &[Channel], Vec<Option<Arc<Vec<T>>>>)),
) -> Vec<((u32, u32), Vec<Band>)> {
    let formats: Vec<(Channel, ChannelFormat)> = inp.project.texture_set(inp.ts).map(TextureSet::formats).unwrap_or_default();
    let channels: Vec<Channel> = formats.iter().map(|(c, _)| *c).collect();
    let (w, h) = (inp.gbuf.width, inp.gbuf.height);
    let split = below.map(|(_, l)| l);
    let cached = |t: (u32, u32)| below.and_then(|(b, _)| b.tile(t));
    let fresh: Vec<(u32, u32)> = tiles.iter().copied().filter(|t| cached(*t).is_none()).collect();
    let recorded: std::collections::BTreeSet<(u32, u32)> = if split.is_some() { fresh.iter().copied().take(quota).collect() } else { Default::default() };
    let lanes: Vec<Lane> =
        formats.iter().map(|(c, f)| Lane { ch: c.index(), n: c.components(), signed: c.kind() == ChannelKind::Signed, format: *f }).collect();
    let stride: usize = lanes.iter().map(|l| l.n).sum();
    let level_count = split.map_or(0, <[Level]>::len);
    let defaults = Acc::defaults();

    // Tiles split into bands of rows, so a handful of tiles still keeps every thread busy
    let bands = TILE / BAND;
    let tasks: Vec<((u32, u32), u32)> = tiles.iter().flat_map(|t| (0..bands).map(move |b| (*t, b))).collect();
    let mut results: Vec<BandResult<T>> = tasks
        .par_iter()
        .map(|&((tx, ty), band)| {
            let warm = cached((tx, ty)).and_then(|b| b.get(band as usize));
            let record = warm.is_none() && recorded.contains(&(tx, ty));
            let levels = split.map(|l| plan_levels(inp, l, planned_channels, tx, ty, fields, warm.is_some()));
            let nodes = if levels.is_none() { plan(inp, stack, planned_channels, tx, ty, 0, Some(fields)) } else { Vec::new() };
            let rows = (BAND * TILE) as usize;
            let mut level_values = vec![defaults; level_count];
            let mut masks = vec![0.0f32; level_count];
            let mut tape = match warm {
                Some(b) => Tape::Replay(b, 0),
                None if record => Tape::Record(Vec::new()),
                None => Tape::Off,
            };

            // Empty lower stacks reuse the enclosing level instead of storing a duplicate
            let stored: Vec<bool> = match (&levels, warm) {
                (Some(_), Some(_)) => tape.take(level_count).iter().map(|v| *v > 0.0).collect(),
                (Some(levels), None) => levels.iter().map(|l| !l.below.is_empty()).collect(),
                (None, _) => Vec::new(),
            };
            if let Tape::Record(t) = &mut tape {
                t.extend(stored.iter().map(|s| if *s { 1.0 } else { 0.0 }));
            }
            let slots = stored.iter().filter(|s| **s).count() * stride;
            let preview_tile = inp.preview.and_then(|p| p.alpha.tile(tx, ty));
            let mut channel_buffers: Vec<Vec<T>> = channels.iter().map(|c| vec![T::default(); rows * c.components()]).collect();
            let mut anchors = Vec::new();
            let mut any = false;
            for ly in band * BAND..(band + 1) * BAND {
                let y = ty * TILE + ly;
                if y >= h {
                    break;
                }

                for lx in 0..TILE {
                    let x = tx * TILE + lx;
                    if x >= w {
                        break;
                    }

                    let gbuffer_index = (y * w + x) as usize;
                    let tile_offset = (ly * TILE + lx) as usize;
                    let band_offset = ((ly - band * BAND) * TILE + lx) as usize;
                    let covered = inp.gbuf.tri.get(gbuffer_index).is_some_and(|t| *t != NO_TRI);
                    let mut acc = defaults;
                    if covered {
                        any = true;
                        let mut texel = Texel::new(inp, x, y, tile_offset, stroke_at(preview_tile, tile_offset));

                        // Reuse one anchor buffer per band
                        texel.anchors = std::mem::take(&mut anchors);
                        match &levels {
                            Some(levels) => {
                                // The texel's stream starts with the stack at each level
                                let start = match &mut tape {
                                    Tape::Record(t) => {
                                        t.resize(t.len() + slots, 0.0);
                                        t.len() - slots
                                    }
                                    _ => 0,
                                };
                                if warm.is_some() {
                                    load_levels(tape.take(slots), &lanes, stride, &stored, &defaults, &mut level_values);
                                }
                                acc = texel.eval_split(defaults, levels, &mut level_values, &mut masks, warm.is_some(), &mut tape);
                                if let Tape::Record(t) = &mut tape
                                    && let Some(below) = t.get_mut(start..start + slots)
                                {
                                    store_levels(below, &lanes, stride, &stored, &level_values);
                                }
                            }
                            None => {
                                texel.eval(&nodes, &mut acc);
                            }
                        }
                        anchors = std::mem::take(&mut texel.anchors);
                        anchors.clear();
                    }
                    for (lane, buffer) in lanes.iter().zip(&mut channel_buffers) {
                        let start = band_offset * lane.n;
                        if let Some(output) = buffer.get_mut(start..start + lane.n) {
                            encode(acc.get(lane.ch).copied().unwrap_or([0.0; 3]), lane, output);
                        }
                    }
                }
            }
            let cache = if let Tape::Record(t) = tape { Some(t) } else { None };
            (channel_buffers, cache, any)
        })
        .collect();

    // Join the bands of each tile (in parallel; uncovered tiles are freed)
    let joined: Vec<Joined<T>> = results
        .par_chunks_mut(bands as usize)
        .map(|parts| {
            let any = parts.iter().any(|p| p.2);
            let data = (0..channels.len())
                .map(|k| {
                    any.then(|| {
                        let mut v = Vec::with_capacity(parts.iter().map(|p| p.0.get(k).map_or(0, Vec::len)).sum());
                        for p in parts.iter() {
                            v.extend_from_slice(p.0.get(k).map_or(&[][..], Vec::as_slice));
                        }
                        std::sync::Arc::new(v)
                    })
                })
                .collect();

            // Only replay data is needed after joining the tile
            for (channel_buffers, _, _) in parts {
                channel_buffers.clear();
            }

            (data, any)
        })
        .collect();
    let mut records = Vec::new();
    for ((&(tx, ty), (data, any)), parts) in tiles.iter().zip(joined).zip(results.chunks_mut(bands as usize)) {
        consume((tx, ty), &channels, data);

        // Tiles without covered texels cost nothing to composite: not worth caching
        if any && let Some(bands) = parts.iter_mut().map(|p| p.1.take()).collect::<Option<Vec<Band>>>() {
            records.push(((tx, ty), bands));
        }
    }
    records
}

/// Restore the stack at each nesting level of a texel: the `stored` levels from `src`, the
/// others repeat the level above them (the defaults at the top).
fn load_levels(src: &[f32], lanes: &[Lane], stride: usize, stored: &[bool], defaults: &Acc, accs: &mut [Acc]) {
    let (mut k, mut above) = (0, *defaults);
    for (a, s) in accs.iter_mut().zip(stored) {
        if *s {
            load_below(src, lanes, stride, k, a);
            k += 1;
        } else {
            *a = above;
        }
        above = *a;
    }
}

/// Store the `stored` levels of a texel's stack (see [`load_levels`]).
fn store_levels(dst: &mut [f32], lanes: &[Lane], stride: usize, stored: &[bool], accs: &[Acc]) {
    for (k, a) in accs.iter().zip(stored).filter(|(_, s)| **s).map(|(a, _)| a).enumerate() {
        store_below(dst, lanes, stride, k, a);
    }
}

/// Where a texture set channel lives in a stack value, its components and whether it is signed.
#[derive(Clone, Copy)]
struct Lane {
    ch: usize,
    n: usize,
    signed: bool,
    /// What the channel is stored in
    format: ChannelFormat,
}

/// Restore the cached stack value of slot `o` (a texel at one nesting level). Scalars are
/// cached once: only their first component is ever read.
fn load_below(cache: &[f32], lanes: &[Lane], stride: usize, o: usize, acc: &mut Acc) {
    let mut i = o * stride;
    for l in lanes {
        if let (Some(src), Some(slot)) = (cache.get(i..i + l.n), acc.get_mut(l.ch)) {
            *slot = match src {
                [a, b, c] => [*a, *b, *c],
                _ => [src.first().copied().unwrap_or(0.0); 3],
            };
        }
        i += l.n;
    }
}

fn store_below(cache: &mut [f32], lanes: &[Lane], stride: usize, o: usize, acc: &Acc) {
    let mut i = o * stride;
    for l in lanes {
        if let (Some(dst), Some(v)) = (cache.get_mut(i..i + l.n), acc.get(l.ch)) {
            for (d, x) in dst.iter_mut().zip(v) {
                *d = *x;
            }
        }
        i += l.n;
    }
}

/// UV padding for display: fill uncovered texels in `tiles`, their neighbours and the tiles padding continues into across a seam from the covered texel `padding` gives each, returning the tiles written
pub fn pad_tiles(out: &mut Composite, padding: &crate::PaddingMaps, tiles: &[(u32, u32)]) -> std::collections::BTreeSet<(u32, u32)> {
    let mut written = std::collections::BTreeSet::new();
    let (w, h) = (out.resolution, out.height);
    if padding.size() != (w, h) {
        return written;
    }

    // The tiles and their neighbours, which padding reaches into
    let (tiles_across, tiles_down) = (w.div_ceil(TILE) as i64, h.div_ceil(TILE) as i64);
    let mut near_tiles = std::collections::BTreeSet::new();
    for &(tx, ty) in tiles {
        for dy in -1..=1i64 {
            for dx in -1..=1i64 {
                let (x, y) = (tx as i64 + dx, ty as i64 + dy);
                if x >= 0 && y >= 0 && x < tiles_across && y < tiles_down {
                    near_tiles.insert((x as u32, y as u32));
                }
            }
        }

        // Padding across a seam can continue from this tile into one far away
        near_tiles.extend(padding.tiles_crossed_from((tx, ty)));
    }
    let near_tiles: Vec<(u32, u32)> = near_tiles.into_iter().collect();

    for (channel, img) in out.channels.iter_mut() {
        let comps = img.comps();
        let src: &TileImage = img;
        let across_seams = crate::PaddingMaps::crosses_seams(*channel);

        // Each tile pads from the original image, so parallel writes stay independent
        let padded: Vec<((u32, u32), Vec<u16>)> = near_tiles
            .par_iter()
            .filter_map(|&(tx, ty)| {
                let mut padded_tile: Option<Vec<u16>> = None;
                for ly in 0..TILE {
                    for lx in 0..TILE {
                        let (x, y) = (tx * TILE + lx, ty * TILE + ly);
                        if x >= w || y >= h {
                            continue;
                        }

                        let Some((sx, sy)) = padding.source(across_seams, x, y) else { continue };

                        if (sx, sy) == (x, y) {
                            continue;
                        }

                        let source_texel = src.get(sx, sy);
                        let tile_data = padded_tile.get_or_insert_with(|| src.tile(tx, ty).map_or_else(|| vec![0; TILE_AREA * comps], <[u16]>::to_vec));
                        let offset = (ly * TILE + lx) as usize * comps;
                        if let Some(texel) = tile_data.get_mut(offset..offset + comps) {
                            texel.copy_from_slice(&source_texel[..comps]);
                        }
                    }
                }
                Some(((tx, ty), padded_tile?))
            })
            .collect();
        for ((tx, ty), tile_data) in padded {
            img.set_tile(tx, ty, Some(std::sync::Arc::new(tile_data)));
            written.insert((tx, ty));
        }
    }
    written
}

/// The layer mask over the whole texture set as `0..=1` values, row by row from the top (the
/// orientation of the exported maps), `gbuf.width × gbuf.height` of them; black outside the mesh
/// Returns None without an enabled mask
pub fn mask_texels(inputs: &Inputs, id: LayerId) -> Option<Vec<f32>> {
    let projectors = ProjectorDepthCache::default();
    let inputs = &mut EvaluationInputs::new(inputs, &projectors);
    let mask = layer_mask(inputs.project, id).filter(|mask| mask.enabled)?;
    let channels = evaluation_channels(inputs, inputs.project.texture_set(inputs.ts).map(|set| set.channel_list()).unwrap_or_default());
    let (width, height) = (inputs.gbuf.width, inputs.gbuf.height);
    let coordinates = all_tiles(width, height);

    // A hidden layer's mask is left out of the stack's preparation
    prepare_generators(inputs, Some(id));
    prepare_mask_curvature_sizes(inputs, std::iter::once(mask));

    let fields = evaluation_fields(inputs, &channels, &coordinates);
    let width_usize = width as usize;
    let tile_side = TILE as usize;
    let mut output = vec![0.0f32; width_usize * height as usize];

    // Write each tile into disjoint atlas rows without temporary tile buffers
    output.par_chunks_mut(width_usize.max(1) * tile_side).enumerate().for_each(|(tile_y, rows)| {
        for tile_x in 0..width.div_ceil(TILE) {
            for (offset, value) in mask_tile(inputs, id, mask, &channels, &fields, (tile_x, tile_y as u32), 0..TILE_AREA) {
                let x = tile_x as usize * tile_side + offset % tile_side;
                if x < width_usize
                    && let Some(destination) = rows.get_mut((offset / tile_side) * width_usize + x)
                {
                    *destination = value;
                }
            }
        }
    });
    Some(output)
}

/// The layer mask as a square grayscale image, using nearest texels and black outside the mesh
/// Keep preview tiles at 8 bits instead of retaining the export's full float atlas
/// Returns None without an enabled mask or when the pixel count exceeds the supported range
pub fn mask_image(inputs: &Inputs, id: LayerId, size: u32) -> Option<Vec<u8>> {
    mask_image_sized(inputs, id, (size, size))
}

/// [`mask_image`] at `extent` (width, height): output texel (x, y) shows the set's texel
/// (x · width / extent width, y · height / extent height)
pub fn mask_image_sized(inputs: &Inputs, id: LayerId, extent: (u32, u32)) -> Option<Vec<u8>> {
    let (columns, rows) = (extent.0.max(1), extent.1.max(1));
    let pixel_count = usize::try_from(columns.checked_mul(rows)?).ok()?;
    let projectors = ProjectorDepthCache::default();
    let inputs = &mut EvaluationInputs::new(inputs, &projectors);
    let mask = layer_mask(inputs.project, id).filter(|mask| mask.enabled)?;
    let channels = evaluation_channels(inputs, inputs.project.texture_set(inputs.ts).map(|set| set.channel_list()).unwrap_or_default());
    let (width, height) = (inputs.gbuf.width, inputs.gbuf.height);
    let coordinates = all_tiles(width, height);

    // A hidden layer's mask is left out of the stack's preparation
    prepare_generators(inputs, Some(id));
    prepare_mask_curvature_sizes(inputs, std::iter::once(mask));

    let fields = evaluation_fields(inputs, &channels, &coordinates);
    if columns <= width && rows <= height && (width, height) != (columns, rows) {
        return Some(downsample_mask(inputs, id, mask, &channels, &fields, (columns, rows)));
    }

    let width_usize = width as usize;
    let tile_side = TILE as usize;
    let mut atlas = vec![0u8; width_usize * height as usize];

    // Write each tile row into disjoint atlas rows
    atlas.par_chunks_mut(width_usize.max(1) * tile_side).enumerate().for_each(|(tile_y, rows)| {
        for tile_x in 0..width.div_ceil(TILE) {
            for (offset, value) in mask_tile(inputs, id, mask, &channels, &fields, (tile_x, tile_y as u32), 0..TILE_AREA) {
                let x = tile_x as usize * tile_side + offset % tile_side;
                if x < width_usize
                    && let Some(destination) = rows.get_mut((offset / tile_side) * width_usize + x)
                {
                    *destination = (value * 255.0 + 0.5) as u8;
                }
            }
        }
    });

    if (width, height) == (columns, rows) {
        return Some(atlas);
    }

    let mut output = Vec::new();
    output.try_reserve_exact(pixel_count).ok()?;
    output.resize(pixel_count, 0);
    for y in 0..rows {
        for x in 0..columns {
            let sample_x = (u64::from(x) * u64::from(width) / u64::from(columns)) as u32;
            let sample_y = (u64::from(y) * u64::from(height) / u64::from(rows)) as u32;
            if let Some(value) = atlas.get(sample_y as usize * width_usize + sample_x as usize)
                && let Some(destination) = output.get_mut((y * columns + x) as usize)
            {
                *destination = *value;
            }
        }
    }
    Some(output)
}

/// Sample a smaller mask image directly into disjoint output row groups
fn downsample_mask(inputs: &EvaluationInputs, id: LayerId, mask: &Mask, channels: &[Channel], fields: &Fields, extent: (u32, u32)) -> Vec<u8> {
    let (width, height) = (inputs.gbuf.width, inputs.gbuf.height);
    let (columns, row_count) = extent;
    let source_at = |pixel, span, size| ((u64::from(pixel) * u64::from(span)) / u64::from(size)) as u32;
    let first_output = |source, span, size| (u64::from(source) * u64::from(size)).div_ceil(u64::from(span)).min(u64::from(size)) as u32;
    let mut output = vec![0; columns as usize * row_count as usize];
    let mut destination = output.as_mut_slice();
    let mut bands = Vec::with_capacity(height.div_ceil(TILE) as usize);

    // Partition rows by the tile that contains each row's source texels
    for tile_y in 0..height.div_ceil(TILE) {
        let first_row = first_output(tile_y * TILE, height, row_count);
        let past_row = first_output((tile_y + 1) * TILE, height, row_count);
        if past_row > first_row {
            let (rows, rest) = destination.split_at_mut((past_row - first_row) as usize * columns as usize);
            bands.push((tile_y, first_row, past_row, rows));
            destination = rest;
        }
    }

    bands.into_par_iter().for_each(|(tile_y, first_row, past_row, rows)| {
        for tile_x in 0..width.div_ceil(TILE) {
            let first_column = first_output(tile_x * TILE, width, columns);
            let past_column = first_output((tile_x + 1) * TILE, width, columns);
            if first_column == past_column {
                continue;
            }

            let offsets = (first_row..past_row).flat_map(|row| {
                let y = source_at(row, height, row_count) % TILE;
                (first_column..past_column).map(move |column| (y * TILE + source_at(column, width, columns) % TILE) as usize)
            });
            let texels = mask_tile(inputs, id, mask, channels, fields, (tile_x, tile_y), offsets);
            let pixels = rows.chunks_exact_mut(columns as usize).flat_map(|row| &mut row[first_column as usize..past_column as usize]);
            for (pixel, (_, value)) in pixels.zip(texels) {
                *pixel = (value * 255.0 + 0.5) as u8;
            }
        }
    });

    output
}

/// The layer mask as one-component values at the texture set's full resolution over `tiles`
/// (uncovered texels read zero). Clone and smudge read it. Unlike [`mask_image`] it also reads a
/// disabled mask; None when the layer has no mask.
pub fn mask_values(inputs: &Inputs, id: LayerId, tiles: &[(u32, u32)]) -> Option<TileImage> {
    let mut image = TileImage::new(inputs.gbuf.width, inputs.gbuf.height, 1);
    mask_values_into(inputs, id, tiles, &mut image)?;
    Some(image)
}

/// Evaluate requested tiles directly into the stroke's mask image.
pub fn mask_values_into(inputs: &Inputs, id: LayerId, tiles: &[(u32, u32)], image: &mut TileImage) -> Option<()> {
    let projectors = ProjectorDepthCache::default();
    let inputs = &mut EvaluationInputs::new(inputs, &projectors);
    let mask = layer_mask(inputs.project, id)?;
    inputs.sampled_disabled_mask = (!mask.enabled).then_some(id);
    let mut channels = inputs.project.texture_set(inputs.ts).ok()?.channel_list();
    if !mask.enabled {
        channels = compared_channels(mask.effects.iter().filter(|effect| effect.visible && effect.kind.reads_stack()), channels);
    }

    let channels = evaluation_channels(inputs, channels);
    prepare_generators(inputs, Some(id));
    prepare_mask_curvature_sizes(inputs, std::iter::once(mask));

    let fields = evaluation_fields(inputs, &channels, tiles);
    let computed: Vec<((u32, u32), Vec<u16>)> = tiles
        .par_iter()
        .map(|&tile| {
            let mut values = vec![0u16; TILE_AREA];
            for (offset, value) in mask_tile(inputs, id, mask, &channels, &fields, tile, 0..TILE_AREA) {
                if let Some(destination) = values.get_mut(offset) {
                    *destination = to_u16(value.clamp(0.0, 1.0));
                }
            }
            (tile, values)
        })
        .collect();

    for ((tx, ty), values) in computed {
        image.set_tile(tx, ty, Some(std::sync::Arc::new(values)));
    }
    Some(())
}

/// Mask values at texture-set coordinates, in request order; None without an enabled mask
/// Uncovered and out-of-range texels read zero; neighbourhood filters also evaluate surrounding texels
pub fn mask_at(inputs: &Inputs, id: LayerId, texels: &[(u32, u32)]) -> Option<Vec<f32>> {
    let projectors = ProjectorDepthCache::default();
    let inputs = &mut EvaluationInputs::new(inputs, &projectors);
    let mask = layer_mask(inputs.project, id).filter(|mask| mask.enabled)?;
    let mut output = vec![0.0; texels.len()];

    // Group valid requests before planning effects, which may resample painted tiles
    let mut requested: HashMap<(u32, u32), Vec<(usize, usize)>> = HashMap::new();
    for (index, &(x, y)) in texels.iter().enumerate() {
        if x >= inputs.gbuf.width || y >= inputs.gbuf.height {
            continue;
        }

        let offset = ((y % TILE) * TILE + x % TILE) as usize;
        requested.entry((x / TILE, y / TILE)).or_default().push((offset, index));
    }

    if requested.is_empty() {
        return Some(output);
    }

    let channels = evaluation_channels(inputs, inputs.project.texture_set(inputs.ts).map(|set| set.channel_list()).unwrap_or_default());

    // A hidden layer's mask is left out of the stack's preparation
    prepare_generators(inputs, Some(id));
    prepare_mask_curvature_sizes(inputs, std::iter::once(mask));

    // Filters and anchors can depend on texels outside the requested tiles
    let fields = evaluation_fields(inputs, &channels, &all_tiles(inputs.gbuf.width, inputs.gbuf.height));
    let values: Vec<(usize, f32)> = requested
        .par_iter_mut()
        .flat_map_iter(|(&tile, requests)| {
            requests.sort_unstable_by_key(|&(offset, _)| offset);
            let groups = requests.chunk_by(|left, right| left.0 == right.0);
            let offsets = groups.clone().filter_map(|group| group.first().map(|&(offset, _)| offset));
            mask_tile(inputs, id, mask, &channels, &fields, tile, offsets)
                .zip(groups)
                .flat_map(|((_, value), group)| group.iter().map(move |&(_, index)| (index, value)))
        })
        .collect();

    for (index, value) in values {
        if let Some(destination) = output.get_mut(index) {
            *destination = value;
        }
    }
    Some(output)
}

/// Mask values in offset order, including zeros for uncovered texels so request groups stay aligned
fn mask_tile<'a>(
    inputs: &'a EvaluationInputs<'a>,
    id: LayerId,
    mask: &'a Mask,
    channels: &[Channel],
    fields: &'a Fields,
    (tile_x, tile_y): (u32, u32),
    offsets: impl Iterator<Item = usize> + 'a,
) -> impl Iterator<Item = (usize, f32)> + 'a {
    let plan = mask_plan(inputs, id, mask, tile_x, tile_y, Some(fields), inputs.project.contents_around(id).into());
    let anchor_stack = anchor_plan(inputs, (id, 0), channels, tile_x, tile_y, Some(fields));
    offsets.map(move |offset| {
        let x = tile_x * TILE + (offset % TILE as usize) as u32;
        let y = tile_y * TILE + (offset / TILE as usize) as u32;
        if x >= inputs.gbuf.width || y >= inputs.gbuf.height || inputs.gbuf.tri.get((y * inputs.gbuf.width + x) as usize).is_none_or(|tri| *tri == NO_TRI) {
            return (offset, 0.0);
        }

        let mut texel = Texel::new(inputs, x, y, offset, 0.0);
        if !anchor_stack.is_empty() {
            texel.anchors_below(&anchor_stack, (id, 0));
        }
        (offset, texel.mask(&plan))
    })
}

/// Tiles [`effect_histogram`] samples at most (a million texels)
const HISTOGRAM_TILES: usize = 256;

/// The tiles [`effect_histogram`] reads: an even sample of at most [`HISTOGRAM_TILES`], which keeps the cost flat up to 8K; the stride is odd, as a power of two would divide the row length and sample the same few columns
fn histogram_tiles(width: u32, height: u32) -> Vec<(u32, u32)> {
    let all = all_tiles(width, height);
    let stride = all.len().div_ceil(HISTOGRAM_TILES).max(1) | 1;
    all.into_iter().step_by(stride).collect()
}

/// Histogram (`bins` buckets over 0..1) of the values entering effect `effect`: its layer's mask below it, or (a content effect) the layer's `channel` below it where the layer has content, signed values mapped to 0..1, a color's components pooled, on their own and as luminance. Over the texels the mesh covers (in an even sample of tiles on large sets); None for an unknown effect
pub fn effect_histogram(inp: &Inputs, effect: LayerId, channel: Channel, bins: usize) -> Option<EffectHistogram> {
    let (owner, _) = inp.project.effect(effect)?;
    effect_histogram_with_color_map(inp, owner, effect, channel, bins, std::convert::identity)
}

/// Count the samples immediately before a content Levels effect's combined curve
pub fn combined_levels_histogram(inp: &Inputs, effect: LayerId, channel: Channel, bins: usize) -> Option<EffectHistogram> {
    let (owner, entry) = inp.project.effect(effect)?;
    let EffectKind::Levels(levels) = &entry.kind else { return None };

    if channel.kind() != ChannelKind::Color || !levels.remaps(channel) || !inp.project.layer(owner).ok()?.content_effects.iter().any(|entry| entry.id == effect)
    {
        return None;
    }

    effect_histogram_with_color_map(inp, owner, effect, channel, bins, |color| levels.apply_rgb_components(color))
}

fn effect_histogram_with_color_map(
    inp: &Inputs,
    owner: LayerId,
    effect: LayerId,
    channel: Channel,
    bins: usize,
    map_color: impl Fn([f32; 3]) -> [f32; 3] + Sync,
) -> Option<EffectHistogram> {
    let bins = bins.max(1);
    let (cut, in_mask) = cut_below(inp.project, owner, effect)?;
    let cut_inp = Inputs { project: &cut, preview: None, block_scales: inp.block_scales.clone(), ..*inp };
    let projectors = ProjectorDepthCache::default();
    let mut cut_inp = EvaluationInputs::new(&cut_inp, &projectors);
    prepare_generators(&mut cut_inp, in_mask.then_some(owner));
    let channels = evaluation_channels(&cut_inp, cut.texture_set(inp.ts).map(|set| set.channel_list()).unwrap_or_default());
    let tiles = histogram_tiles(inp.gbuf.width, inp.gbuf.height);
    let shared = shared_histogram_fields(&cut_inp, &channels, &tiles);
    let color = !in_mask && channel.kind() == ChannelKind::Color;

    let histogram = tiles
        .par_iter()
        .map(|&(tx, ty)| {
            let mut own = None;
            let fields = histogram_tile_fields(shared.as_ref(), &mut own, &cut_inp, &channels, (tx, ty));
            let mut histogram = EffectHistogram::new(bins, color);

            // The mask is planned on its own: a layer with nothing drawn plans no node
            let mask = if in_mask {
                layer_mask(&cut, owner)
                    .filter(|mask| mask.enabled)
                    .map(|mask| mask_plan(&cut_inp, owner, mask, tx, ty, Some(fields), cut.contents_around(owner).into()))
            } else {
                None
            };
            let nodes = if in_mask { Vec::new() } else { plan(&cut_inp, &[owner], &channels, tx, ty, 0, Some(fields)) };
            let content = nodes
                .first()
                .and_then(|node| node.chans.iter().find(|chan_plan| Channel::ALL.get(chan_plan.ch) == Some(&channel)).map(|chan_plan| (node, chan_plan)));
            if mask.is_none() && content.is_none() {
                return histogram;
            }

            let lit_layer = content.filter(|(node, _)| node.lights && channel == Channel::BaseColor).map(|(node, _)| node);
            let full = below_plan(&cut_inp, (owner, 0), &channels, (tx, ty), Some(fields), lit_layer.is_some());
            for (x, y, offset) in tile_texels(inp.gbuf, tx, ty) {
                let mut texel = Texel::new(&cut_inp, x, y, offset, 0.0);
                if !full.is_empty() {
                    texel.anchors_below(&full, (owner, 0));
                }

                if let Some(node) = lit_layer {
                    texel.light(node);
                }

                if let Some(mask) = &mask {
                    histogram.add_value(texel.mask(mask));
                } else if let Some((node, chan_plan)) = content
                    && let Some((value, _)) = texel.content(&node.content, chan_plan)
                {
                    // As levels reads them (`per_unit`); normal maps pass through levels unchanged
                    match chan_plan.kind {
                        ChannelKind::Color => histogram.add_color(map_color(value)),
                        ChannelKind::Data => histogram.add_color(value),
                        ChannelKind::Scalar => histogram.add_value(value[0]),
                        ChannelKind::Signed => histogram.add_value(value[0] * 0.5 + 0.5),
                        ChannelKind::NormalMap => {}
                    }
                }
            }
            histogram
        })
        .reduce(|| EffectHistogram::new(bins, color), |left, right| left.merged(&right));
    Some(histogram)
}

/// The neighbourhood fields every sampled tile of a histogram shares; None with only local neighbourhood filters below, where each tile builds its own
fn shared_histogram_fields(inp: &EvaluationInputs, channels: &[Channel], tiles: &[(u32, u32)]) -> Option<Fields> {
    let probe = evaluation_fields(inp, channels, tiles.get(..1).unwrap_or_default());
    let covers_set = |field: &Arc<Field>| field.x0 == 0 && field.y0 == 0 && field.w == inp.gbuf.width && field.h == inp.gbuf.height;

    // When every field covers the set, their inputs already span the sample
    if probe.values().all(covers_set) {
        return Some(probe);
    }

    // Mixed fields need the sample's bounds to cover every dependency
    let whole_set = probe.values().any(covers_set);
    drop(probe);

    whole_set.then(|| evaluation_fields(inp, channels, tiles))
}

/// The fields histogram tile `tile` reads: the `shared` ones, else its own built into `own`
fn histogram_tile_fields<'f>(
    shared: Option<&'f Fields>,
    own: &'f mut Option<Fields>,
    inp: &EvaluationInputs,
    channels: &[Channel],
    tile: (u32, u32),
) -> &'f Fields {
    match shared {
        Some(fields) => fields,
        None => own.insert(evaluation_fields(inp, channels, &[tile])),
    }
}

/// The project with layer `owner` forced visible, its mask enabled, cut just below its effect `effect`, and whether the effect is in the mask
fn cut_below(project: &Project, owner: LayerId, effect: LayerId) -> Option<(Project, bool)> {
    let mut cut = project.clone();
    let layer = cut.layers.get_mut(&owner)?;
    layer.visible = true;
    let in_mask = match layer.mask.as_mut().and_then(|mask| mask.effects.iter().position(|entry| entry.id == effect).map(|index| (mask, index))) {
        Some((mask, effect_index)) => {
            mask.enabled = true;
            mask.effects.truncate(effect_index);
            true
        }
        None => {
            let effect_index = layer.content_effects.iter().position(|entry| entry.id == effect)?;
            layer.content_effects.truncate(effect_index);
            false
        }
    };

    Some((cut, in_mask))
}

/// Histograms (`bins` buckets over 0..1) of what compare mask `effect` reads on its left and right, over [`effect_histogram`]'s texels (None for another effect)
pub fn compare_histograms(inp: &Inputs, effect: LayerId, bins: usize) -> Option<[Vec<u32>; 2]> {
    let (owner, found) = inp.project.effect(effect)?;
    let EffectKind::Compare { left, right, channel, value: constant, .. } = found.kind else { return None };
    let bins = bins.max(1);
    let (cut, in_mask) = cut_below(inp.project, owner, effect)?;
    let set = cut.texture_set(inp.ts).ok()?;
    if !in_mask {
        return None;
    }

    let cut_inp = Inputs { project: &cut, preview: None, block_scales: inp.block_scales.clone(), ..*inp };
    let projectors = ProjectorDepthCache::default();
    let mut cut_inp = EvaluationInputs::new(&cut_inp, &projectors);
    prepare_generators(&mut cut_inp, in_mask.then_some(owner));
    let mut channels = evaluation_channels(&cut_inp, set.channel_list());
    if !channels.contains(&channel) {
        channels.push(channel);
    }
    let reads_stack = found.kind.reads_stack();
    let tiles = histogram_tiles(inp.gbuf.width, inp.gbuf.height);
    let shared = shared_histogram_fields(&cut_inp, &channels, &tiles);
    let empty = || [EffectHistogram::new(bins, false), EffectHistogram::new(bins, false)];

    let [left_counts, right_counts] = tiles
        .par_iter()
        .map(|&(tx, ty)| {
            let mut own = None;
            let fields = histogram_tile_fields(shared.as_ref(), &mut own, &cut_inp, &channels, (tx, ty));
            let mut sides = empty();

            // The mask under the compare, and (sides reading layers) the layer's content and the stack below it
            let Some(mut mask) = layer_mask(&cut, owner)
                .filter(|mask| mask.enabled)
                .map(|mask| mask_plan(&cut_inp, owner, mask, tx, ty, Some(fields), cut.contents_around(owner).into()))
            else {
                return sides;
            };

            // Every channel, so the content also serves the compares under this one
            if reads_stack {
                mask.layer = cut
                    .content_layer(owner)
                    .and_then(|layer| plan_content(&cut_inp, owner, layer, &channels, tx, ty, 0, Some(fields), false, cut.contents_around(owner).into(), None));
            }

            // The stack below, for this compare's sides and for the anchors and compares under it
            let mut full = anchor_plan(&cut_inp, (owner, 0), &channels, tx, ty, Some(fields));
            if reads_stack && full.is_empty() {
                full = plan_in(&cut_inp, &set.stack, &channels, tx, ty, 0, Some(fields), DrawPlacement::default(), Some((owner, 0)));
            }

            for (x, y, offset) in tile_texels(inp.gbuf, tx, ty) {
                let mut texel = Texel::new(&cut_inp, x, y, offset, 0.0);
                if !full.is_empty() {
                    texel.anchors_below(&full, (owner, 0));
                }
                let so_far = texel.mask(&mask);
                for (side, histogram) in [left, right].into_iter().zip(sides.iter_mut()) {
                    histogram.add_value(texel.compare_side(side, channel, &mask, so_far, constant));
                }
            }
            sides
        })
        .reduce(empty, |[left, right], [more_left, more_right]| [left.merged(&more_left), right.merged(&more_right)]);
    Some([left_counts.all, right_counts.all])
}

/// One flattened tile of one channel: (channel, tile, premultiplied value + coverage data).
pub type FlatTile = (Channel, (u32, u32), Vec<u16>);

/// Flatten one paint or fill layer: its content (with content effects) times its mask, as
/// premultiplied (value, coverage) tiles per enabled channel, ready to become a plain paint
/// layer. The layer and the folders holding it count as shown, so a layer in a hidden folder
/// reads the stack below it as it draws with the folder shown. Groups are not supported (None).
pub fn flatten_layer(inputs: &Inputs, id: LayerId, tiles: &[(u32, u32)]) -> Option<Vec<FlatTile>> {
    let set = inputs.project.texture_set(inputs.ts).ok()?;
    if inputs.project.content_layer(id)?.is_group() {
        return None;
    }

    let channels: Vec<Channel> = set.channel_list();

    // Plan the layer forced visible so hidden layers flatten too
    let solo = shown_in_place(inputs.project, id);
    let visible_inputs = Inputs { project: &solo, preview: None, block_scales: inputs.block_scales.clone(), ..*inputs };
    let projectors = ProjectorDepthCache::default();
    let mut visible_inputs = EvaluationInputs::new(&visible_inputs, &projectors);
    prepare_generators(&mut visible_inputs, Some(id));
    let planned_channels = evaluation_channels(&visible_inputs, channels.clone());
    let fields = evaluation_fields(&visible_inputs, &planned_channels, tiles);

    let out: Vec<Vec<FlatTile>> = tiles
        .par_iter()
        .map(|&(tx, ty)| {
            let nodes = plan(&visible_inputs, &[id], &channels, tx, ty, 0, Some(&fields));
            let Some(n) = nodes.first() else { return Vec::new() };

            let full = below_plan(&visible_inputs, (id, 0), &planned_channels, (tx, ty), Some(&fields), n.lights);
            let mut buffers: Vec<(Channel, Vec<u16>, bool)> =
                n.chans.iter().filter_map(|c| Channel::ALL.get(c.ch).map(|ch| (*ch, vec![0u16; TILE_AREA * (c.comps + 1)], false))).collect();
            for (ch, buffer, _) in &mut buffers {
                if ch.kind() == ChannelKind::Signed {
                    for pixel in buffer.as_chunks_mut::<2>().0 {
                        pixel[0] = to_u16_signed(0.0);
                    }
                }
            }

            for (x, y, o) in tile_texels(inputs.gbuf, tx, ty) {
                let mut tex = Texel::new(&visible_inputs, x, y, o, 0.0);
                if !full.is_empty() {
                    tex.anchors_below(&full, (id, 0));
                }
                if n.lights {
                    tex.light(n);
                }
                let m = tex.node_mask(n);
                for (c, (ch, buffer, any)) in n.chans.iter().zip(buffers.iter_mut()) {
                    let Some((v, cov)) = tex.content(&n.content, c) else { continue };
                    let a = (cov * m).clamp(0.0, 1.0);
                    if a <= 0.0 {
                        continue;
                    }

                    *any = true;
                    let comps = c.comps;
                    let Some(pixel) = buffer.get_mut(o * (comps + 1)..(o + 1) * (comps + 1)) else { continue };
                    for (slot, pv) in pixel.iter_mut().zip(v.iter().take(comps)) {
                        *slot = if ch.kind() == ChannelKind::Signed { to_u16_signed(pv * a) } else { to_u16(pv * a) };
                    }
                    if let Some(slot) = pixel.get_mut(comps) {
                        *slot = to_u16(a);
                    }
                }
            }

            buffers.into_iter().filter(|(_, _, any)| *any).map(|(ch, buffer, _)| (ch, (tx, ty), buffer)).collect()
        })
        .collect();

    Some(out.into_iter().flatten().collect())
}

/// Whether texture set `texture_set_index` lights a visible layer with the viewport environment
/// (Baked Lighting Environment): its material changes when the environment turns or changes.
pub fn lit_by_environment(project: &Project, texture_set_index: usize) -> bool {
    project.texture_set(texture_set_index).is_ok_and(|set| uses_environment(project, &set.stack, 0))
}

/// The premultiplied value and coverage (last) of a Normal layer that shows `shown` over `under`, covering at least `coverage`, with straight values inside `range` (Multiply or Overlay hide each component by a different amount, so the coverage grows where a straight value would leave it); None where it shows the stack as it is
fn normal_over(under: &[f32; 3], shown: &[f32; 3], coverage: f32, comps: usize, (low, high): (f32, f32)) -> Option<[f32; 4]> {
    let needed = under.iter().zip(shown).take(comps).fold(coverage, |needed, (under, shown)| {
        let change = shown - under;
        let room = if change > 0.0 { high - under } else { under - low };
        if change.abs() <= f32::EPSILON || room <= 0.0 { needed } else { needed.max(change.abs() / room) }
    });
    let coverage = needed.min(1.0);
    if coverage <= 0.0 {
        return None;
    }

    // Over `under`, the layer shows its premultiplied value plus what it leaves of the stack
    let mut premultiplied = [0.0, 0.0, 0.0, coverage];
    for ((slot, under), shown) in premultiplied.iter_mut().zip(under).zip(shown).take(comps) {
        *slot = shown - (1.0 - coverage) * under;
    }
    Some(premultiplied)
}

/// One channel of a flattened folder at one texel, from the folder's children over black, over
/// white and over the stack below, and the stack below alone (`[low, high, shown, under]`): the
/// premultiplied value and coverage it lays down (None where it shows the stack as it is), and
/// whether the result leaves the channel's range
pub fn folder_texel([low, high, shown, under]: [&[f32; 3]; 4], comps: usize, signed: bool) -> (Option<[f32; 4]>, bool) {
    let comps = comps.clamp(1, 3);
    let hidden = low.iter().zip(high).take(comps).map(|(low, high)| 1.0 - (high - low)).sum::<f32>() / comps as f32;
    let range = if signed { (-1.0, 1.0) } else { (0.0, 1.0) };
    let premultiplied = normal_over(under, shown, hidden.clamp(0.0, 1.0), comps, range);
    let clipped = match premultiplied {
        Some(values) => {
            let coverage = values[3];
            let min = range.0 * coverage - RANGE_TOLERANCE;
            let max = range.1 * coverage + RANGE_TOLERANCE;
            values.iter().take(comps).any(|value| *value < min || *value > max)
        }
        None => shown.iter().zip(under).take(comps).any(|(shown, under)| (shown - under).abs() > RANGE_TOLERANCE),
    };
    (premultiplied, clipped)
}

/// `project` with layer `id` and the folders holding it forced visible: a flatten gives what the
/// layer draws where it is, over the stack below it, as when they are all shown
fn shown_in_place(project: &Project, id: LayerId) -> Project {
    let mut shown = project.clone();
    let mut layer = Some(id);
    for _ in 0..=texturecraft_core::project::MAX_DEPTH + 1 {
        let Some(id) = layer else { break };
        if let Some(own) = shown.layers.get_mut(&id) {
            own.visible = true;
        }
        layer = project.locate(id).and_then(|(_, parent, _)| parent);
    }

    shown
}

/// One tile of a flattened folder's mask: (tile, mask value + coverage data)
pub type FlatMaskTile = ((u32, u32), Vec<u16>);

/// How far past its channel's range a folder's result may sit as rounding noise
const RANGE_TOLERANCE: f32 = 1e-3;

/// A flattened folder: its content tiles and its mask tiles
pub type FlattenedFolder = (Vec<FlatTile>, Vec<FlatMaskTile>);

/// Flatten folder `id`: what its visible layers lay down (premultiplied value and coverage tiles per enabled channel and per channel a mask compares, as [`flatten_layer`]) without its mask or opacity, and its mask and submesh limits as mask tiles (none when it has neither)
pub fn flatten_folder(inputs: &Inputs, id: LayerId, tiles: &[(u32, u32)]) -> Result<FlattenedFolder, FlattenFolderError> {
    let set = inputs.project.texture_set(inputs.ts).map_err(|_| FlattenFolderError::NotAFolder)?;
    if !inputs.project.content_layer(id).is_some_and(Layer::is_group) {
        return Err(FlattenFolderError::NotAFolder);
    }

    // Force visibility so hidden folders can be flattened
    let forced_visible = shown_in_place(inputs.project, id);
    let visible_inputs = Inputs { project: &forced_visible, preview: None, block_scales: inputs.block_scales.clone(), ..*inputs };
    let projectors = ProjectorDepthCache::default();
    let mut visible_inputs = EvaluationInputs::new(&visible_inputs, &projectors);
    prepare_generators(&mut visible_inputs, Some(id));
    let planned_channels = evaluation_channels(&visible_inputs, set.channel_list());
    let fields = evaluation_fields(&visible_inputs, &planned_channels, tiles);

    // None for a tile where the folder's result leaves the range its image can hold
    let out: Option<Vec<(Vec<FlatTile>, Option<FlatMaskTile>)>> = tiles
        .par_iter()
        .map(|&(tx, ty)| {
            let nodes = plan(&visible_inputs, &[id], &planned_channels, tx, ty, 0, Some(&fields));
            let Some(node) = nodes.first() else { return Some((Vec::new(), None)) };
            let Content::Group(children) = &node.content else { return Some((Vec::new(), None)) };

            let below = stack_plan_below(&visible_inputs, (id, 0), &planned_channels, (tx, ty), Some(&fields));

            // Initialize signed channels at encoded zero
            let mut buffers: Vec<(Channel, Vec<u16>, bool)> = node
                .chans
                .iter()
                .filter_map(|planned| Channel::ALL.get(planned.ch).map(|channel| (*channel, vec![0u16; TILE_AREA * (planned.comps + 1)], false)))
                .collect();
            for (channel, buffer, _) in &mut buffers {
                if channel.kind() == ChannelKind::Signed {
                    for pixel in buffer.as_chunks_mut::<2>().0 {
                        pixel[0] = to_u16_signed(0.0);
                    }
                }
            }

            let masked = node.mask.is_some() || node.geometry.is_some();
            let mut mask = masked.then(|| vec![0u16; TILE_AREA * 2]);

            for (x, y, offset) in tile_texels(inputs.gbuf, tx, ty) {
                // Evaluate the lower stack once for all three probes
                let mut over_below = Texel::new(&visible_inputs, x, y, offset, 0.0);
                over_below.anchors_below(&below, (id, 0));
                let stack_below = over_below.below.unwrap_or_else(Acc::defaults);

                // Record mask anchors before evaluating children that read them
                let folder_mask = over_below.node_mask(node);

                // Black and white probes estimate coverage against different backgrounds
                let over = |mut stack: Acc| {
                    let mut texel = over_below.clone();
                    texel.eval(children, &mut stack);
                    stack
                };
                // The probes keep the coverage of the stack below them
                let probe = |value: f32| Acc { v: [[value; 3]; NCH], cov: stack_below.cov };
                let (low, high, shown) = (over(probe(0.0)), over(probe(1.0)), over(stack_below));
                for (planned, (channel, buffer, laid_down)) in node.chans.iter().zip(buffers.iter_mut()) {
                    let (Some(low), Some(high), Some(shown), Some(under)) =
                        (low.v.get(planned.ch), high.v.get(planned.ch), shown.v.get(planned.ch), stack_below.v.get(planned.ch))
                    else {
                        continue;
                    };

                    let (premultiplied, clipped) = folder_texel([low, high, shown, under], planned.comps, channel.kind() == ChannelKind::Signed);

                    // Clipping matters only where the folder mask exposes the result
                    if clipped && folder_mask > 0.0 {
                        return None;
                    }

                    let Some(premultiplied) = premultiplied else { continue };

                    *laid_down = true;
                    let Some(pixel) = buffer.get_mut(offset * (planned.comps + 1)..(offset + 1) * (planned.comps + 1)) else { continue };
                    let coverage = premultiplied[3];
                    for (slot, value) in pixel.iter_mut().zip(premultiplied.iter().take(planned.comps)) {
                        *slot = if channel.kind() == ChannelKind::Signed { to_u16_signed(*value) } else { to_u16(*value) };
                    }
                    if let Some(slot) = pixel.get_mut(planned.comps) {
                        *slot = to_u16(coverage);
                    }
                }

                if let Some(pixel) = mask.as_mut().and_then(|mask| mask.get_mut(offset * 2..offset * 2 + 2)) {
                    pixel.copy_from_slice(&[to_u16(folder_mask), u16::MAX]);
                }
            }

            let content = buffers.into_iter().filter(|(_, _, laid_down)| *laid_down).map(|(channel, buffer, _)| (channel, (tx, ty), buffer)).collect();
            Some((content, mask.map(|mask| ((tx, ty), mask))))
        })
        .collect();

    let (content, masks): (Vec<_>, Vec<_>) = out.ok_or(FlattenFolderError::ValueOutOfRange)?.into_iter().unzip();
    Ok((content.into_iter().flatten().collect(), masks.into_iter().flatten().collect()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use texturecraft_core::{
        ChannelBlend, CompareOp, CompositeRules, Effect, HeightNormal, Layer, Levels, MicroDetails, MinifiedReads, OutputResolution, PbrValidate, Procedural,
        ProceduralKind, ResolutionMode, StylizedLighting, TextureSet,
    };
    use texturecraft_geom::primitives;

    struct Fixture {
        project: Project,
        mesh: Mesh,
        gbuf: UvGBuffer,
        pixels: PixelStore,
        baked: BakedMaps,
    }

    fn fixture() -> Fixture {
        let mesh = primitives::plane(2.0, 2);
        let gbuf = UvGBuffer::new(&mesh, 0, 64, 64).unwrap();
        let mut project = Project::new("t", "builtin:plane");
        project.texture_sets.push(TextureSet::new("Plane", 0, 64));
        Fixture { project, mesh, gbuf, pixels: PixelStore::default(), baked: BakedMaps::default() }
    }

    fn inputs<'a>(f: &'a Fixture, images: &'a ImageStore, preview: Option<&'a StrokePreview>) -> Inputs<'a> {
        Inputs {
            project: &f.project,
            ts: 0,
            mesh: &f.mesh,
            gbuf: &f.gbuf,
            pixels: &f.pixels,
            baked: &f.baked,
            block_scales: f.project.texture_sets[0].block_scales(),
            preview,
            images,
            graphs: crate::GraphStore::empty(),
            bounds: f.mesh.bounds(),
        }
    }

    fn run_with_images(f: &Fixture, preview: Option<&StrokePreview>, images: &ImageStore) -> Composite {
        let mut out = Composite::new(&f.project.texture_sets[0].channel_list(), 64);
        composite_tiles(&inputs(f, images, preview), &mut out, &all_tiles(64, 64));
        out
    }

    fn run(f: &Fixture, preview: Option<&StrokePreview>) -> Composite {
        run_with_images(f, preview, &ImageStore::default())
    }

    #[test]
    fn linear_tiles_preserve_values_between_storage_steps() {
        let mut fixture = fixture();
        assert!(fixture.project.texture_sets[0].set_channel_format(Channel::BaseColor, ChannelFormat::Rgb8));
        let color = [0.101, 0.202, 0.303];
        fill_layer(&mut fixture.project, color, 0.5);
        let images = ImageStore::default();
        let inputs = inputs(&fixture, &images, None);
        let mut linear = None;

        composite_linear_tiles(
            &inputs,
            &ProjectorDepthCache::default(),
            &[(0, 0)],
            || false,
            |_, channels, tiles| {
                let base_color = channels.iter().position(|&channel| channel == Channel::BaseColor).unwrap();
                linear = tiles[base_color].as_ref().map(|tile| <[f32; 3]>::try_from(&tile[..3]).unwrap());
            },
        );
        let stored = run(&fixture, None).value(Channel::BaseColor, 0, 0);

        assert!(linear.unwrap().iter().zip(color).all(|(value, expected)| (value - expected).abs() < f32::EPSILON));
        assert!((stored[0] - color[0]).abs() > f32::EPSILON, "the ordinary composite still uses the channel format");
    }

    #[test]
    fn a_mirror_on_a_wide_set_reflects_across_its_own_height() {
        let mirror = Mirror { mode: texturecraft_core::MirrorMode::AxisY, ..Mirror::LIBRARY };
        let (size, near_bottom) = ([256, 128], 120.0);
        let read = std::cell::Cell::new(None);
        mirror_texel(&mirror, (10.0, near_bottom), (size, size), 4, None, &mut [0.0; 5], &|x, y, _| read.set(Some((x, y))));
        let (x, y) = read.get().unwrap();
        assert_eq!(x, 10.0);
        assert!(y < size[1] as f32 / 2.0, "the bottom half copies the top half: read row {y}");
    }

    #[test]
    fn a_shared_texel_shows_the_surface_the_projects_rules_give_it() {
        // Two copies of a unit square on the same UVs, the first one left of the origin and nearer to it
        let square = |x: f32| [Vec3::new(x, 0.0, 0.0), Vec3::new(x + 1.0, 0.0, 0.0), Vec3::new(x + 1.0, 1.0, 0.0), Vec3::new(x, 1.0, 0.0)];
        let uv = [Vec2::new(0.0, 1.0), Vec2::new(1.0, 1.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 0.0)];
        let indices = vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
        let mesh = Mesh::from_parts([square(-1.0), square(3.0)].concat(), None, [uv, uv].concat(), indices, "copies").unwrap();
        let left_edge = |rules: CompositeRules| {
            let gbuf = uv_surfaces(&mesh, 0, (32, 32), rules).unwrap();
            gbuf.surface(&mesh, 16 * 32).unwrap().pos.x
        };
        assert!((left_edge(CompositeRules::default()) - 3.0).abs() < 0.05, "TextureCraft's own rule: the last triangle");
        assert!((left_edge(CompositeRules::measured(HeightNormal::Backward)) + 1.0).abs() < 0.05, "the measured rule: the nearer copy");
    }

    #[test]
    fn a_mirrored_fill_culls_against_the_mesh_in_each_copy_view() {
        let mut fixture = fixture();
        let mut rear = primitives::plane(2.0, 1);
        for position in &mut rear.positions {
            *position = Vec3::new(position.x, position.z, 0.0);
        }

        let mut front = rear.clone();
        for position in &mut front.positions {
            position.x = (position.x - 1.0) * 0.5;
            position.z = 1.0;
        }

        // Keep the occluder out of the UV raster so both samples read the rear surface
        front.uvs.fill(Vec2::ZERO);
        rear.append(&front).unwrap();
        fixture.gbuf = UvGBuffer::new(&rear, 0, 64, 64).unwrap();
        fixture.mesh = rear;

        let id = fill_layer(&mut fixture.project, [1.0, 0.0, 0.0], 0.5);
        let LayerKind::Fill(fill) = &mut fixture.project.layer_mut(id).unwrap().kind else { panic!("fill fixture") };
        fill.projection = Projection::Planar {
            scale: 1.0,
            axis: 2,
            offset: [0.0; 3],
            uv: Default::default(),
            projector: texturecraft_core::Projector { depth: texturecraft_core::DepthCulling { on: true, hardness: 1.0 }, ..Default::default() },
            placed: None,
        };
        fill.sampling.symmetry.on = true;

        let composite = run(&fixture, None);

        assert!(close(composite.value(Channel::BaseColor, 16, 32), [0.5; 3]), "the occluded side stays at the channel default");
        assert!(close(composite.value(Channel::BaseColor, 48, 32), [1.0, 0.0, 0.0]), "the exposed side takes the fill");
    }

    #[test]
    fn a_wide_directional_blur_reaches_every_texel_along_its_line() {
        const RADIUS: f32 = 100.0;
        let width = 301;
        let mut gray = vec![0.0; width as usize];
        gray[width as usize / 2] = 1.0;
        let coverage = vec![1.0; width as usize];

        let blurred = gather(Op::Line([1.0, 0.0]), (&gray, &coverage, &[]), 1, (0, 0, width, 1), RADIUS, (width, [width, 1], [width, 1]), 1.0);

        let reach = (width / 2 - RADIUS as u32 + 1) as usize..=(width / 2 + RADIUS as u32 - 1) as usize;

        assert!(blurred[reach].iter().all(|value| *value > 0.0), "a gap between reads leaves a dark texel inside the blur's reach");
    }

    #[test]
    fn line_blur_reads_grow_with_the_reach() {
        let reaches = [1.0, 48.0, 512.0, 4096.0];

        let reads = reaches.map(line_reads);

        assert_eq!(reads[0], 1, "at least one read each side");
        for (reach, reads) in reaches.iter().zip(reads) {
            assert!(reads as f32 * TEXELS_PER_LINE_READ >= *reach, "{reads} reads leave gaps wider than the stride along {reach} texels");
        }

        assert!(reads.windows(2).all(|pair| pair[1] > pair[0]), "a wider blur reads more: {reads:?}");
    }

    #[test]
    fn a_rectangular_height_filter_tilts_equally_for_equal_uv_slopes() {
        let (width, height) = (16, 32);
        let texels = (width * height) as usize;
        let normals: Vec<f32> = [0.5, 0.5, 1.0, 1.0].into_iter().cycle().take(texels * 4).collect();
        let coverage = vec![1.0; texels];
        let heights: Vec<_> = (0..width * height).map(|index| (index % width) as f32 / width as f32 + (index / width) as f32 / height as f32).collect();

        let normal = gather(
            Op::HeightToNormal(HeightToNormal::LIBRARY),
            (&normals, &coverage, &heights),
            4,
            (0, 0, width, height),
            1.0,
            (width, [width, height], [width, height]),
            1.0,
        );
        let center = (height / 2 * width + width / 2) as usize * 4;
        let (red, green) = (normal[center], normal[center + 1]);

        assert!(red < 0.5 && green > 0.5);
        assert!((1.0 - red - green).abs() < 1e-6, "equal UV slopes produced unequal tilt: {red}, {green}");
    }

    #[test]
    fn baked_height_slopes_respect_rectangular_udim_blocks() {
        let mut fixture = fixture();
        let (block_width, block_height) = (64, 128);
        let set = &mut fixture.project.texture_sets[0];
        set.set_size(block_width, block_height);
        set.uv_tiles = vec![1001, 1011];
        let (width, height) = set.size();
        fixture.gbuf = UvGBuffer::new(&fixture.mesh, 0, width, height).unwrap();
        fixture.baked.resolution = width;
        let heights: Vec<f32> =
            (0..width * height).map(|i| (i % width) as f32 / block_width as f32 + (i / width % block_height) as f32 / block_height as f32).collect();
        fixture.baked.maps.insert(BakedMap::Height, Arc::new(heights.into()));
        let images = ImageStore::default();
        let inputs = inputs(&fixture, &images, None);
        let projectors = ProjectorDepthCache::default();
        let inputs = EvaluationInputs::new(&inputs, &projectors);

        for y in [block_height - 1, block_height] {
            let slope = Texel::new(&inputs, 10, y, 0, 0.0).height_slope();

            assert_eq!(slope, Some([1.0; 2]), "slope at row {y} must stay within its rectangular tile");
        }
    }

    #[test]
    fn baked_height_slopes_stay_within_each_uv_tile() {
        let mut fixture = fixture();
        let set = &mut fixture.project.texture_sets[0];
        set.uv_tiles = vec![1001, 1002];
        set.tile_resolutions.insert(1002, 32);
        fixture.gbuf = UvGBuffer::new(&fixture.mesh, 0, 128, 64).unwrap();
        fixture.baked.resolution = 128;
        let heights: Vec<_> = (0..128 * 64).map(|index| ((index % 64) + index / 128) as f32 / 64.0).collect();
        fixture.baked.maps.insert(BakedMap::Height, Arc::new(heights.into()));
        let images = ImageStore::default();
        let inputs = inputs(&fixture, &images, None);
        let projectors = ProjectorDepthCache::default();
        let inputs = EvaluationInputs::new(&inputs, &projectors);

        for (x, y) in [(24, 10), (63, 10), (64, 0), (95, 31)] {
            let slope = Texel::new(&inputs, x, y, 0, 0.0).height_slope();

            assert_eq!(slope, Some([1.0; 2]), "slope within the tile at ({x}, {y})");
        }
    }

    #[test]
    fn procedural_resolution_uses_each_uv_tiles_scale() {
        let mut fixture = fixture();
        let set = &mut fixture.project.texture_sets[0];
        set.uv_tiles = vec![1001, 1002];
        set.resolution = 64;
        set.tile_resolutions.insert(1002, 32);
        fixture.gbuf = UvGBuffer::new(&fixture.mesh, 0, 128, 64).unwrap();
        let block_scales = set.block_scales();
        let images = ImageStore::default();
        let inputs = Inputs {
            project: &fixture.project,
            ts: 0,
            mesh: &fixture.mesh,
            gbuf: &fixture.gbuf,
            pixels: &fixture.pixels,
            baked: &fixture.baked,
            block_scales,
            preview: None,
            images: &images,
            graphs: GraphStore::empty(),
            bounds: fixture.mesh.bounds(),
        };
        let projectors = ProjectorDepthCache::default();
        let inputs = EvaluationInputs::new(&inputs, &projectors);

        assert_eq!(inputs.tile_res_at(0, 0), 64);
        assert_eq!(inputs.tile_res_at(64, 0), 32);

        let mut pattern = Procedural::new(ProceduralKind::Checker);
        pattern.resolution.factor = -1;

        assert_eq!(pattern_pixels(&pattern, inputs.tile_res_at(0, 0), 64), Some(32));
        assert_eq!(pattern_pixels(&pattern, inputs.tile_res_at(64, 0), 64), Some(16));
    }

    fn fill_layer(p: &mut Project, color: [f32; 3], rough: f32) -> LayerId {
        let id = p.alloc_id();
        let mut fill = Fill::default();
        fill.sources.insert(Channel::BaseColor, Source::Uniform(color));
        fill.sources.insert(Channel::Roughness, Source::Uniform([rough; 3]));
        let l = Layer::new(id, "Fill", LayerKind::Fill(fill), &[Channel::BaseColor, Channel::Roughness]);
        p.insert_layer(0, l, None, false).unwrap()
    }

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < 2e-4)
    }

    fn run_with(f: &Fixture, graphs: &GraphStore) -> Composite {
        let images = Default::default();
        let inp = Inputs {
            project: &f.project,
            ts: 0,
            mesh: &f.mesh,
            gbuf: &f.gbuf,
            pixels: &f.pixels,
            baked: &f.baked,
            block_scales: f.project.texture_sets[0].block_scales(),
            preview: None,
            images: &images,
            graphs,
            bounds: f.mesh.bounds(),
        };
        let mut out = Composite::new(&f.project.texture_sets[0].channel_list(), 64);
        composite_tiles(&inp, &mut out, &all_tiles(64, 64));
        out
    }

    #[test]
    fn prepares_only_visible_graph_filter_outputs() {
        let mut graphs = GraphStore::default();
        let text = "size 64\nnode 1 input idx=0\nnode 2 invert in=@1\noutput result 2\n";
        let mut filter = GraphRef::new(graphs.add_text(text), "Invert");
        filter.inputs.insert(0, GraphInput::Stack { channel: None });
        filter.outputs.insert(Channel::BaseColor, "result".into());

        let mut f = fixture();
        let id = fill_layer(&mut f.project, [0.25; 3], 0.3);
        let effect = content_fx(&mut f, id, EffectKind::Graph { graph: filter, projection: Projection::default() });
        f.project.layer_mut(id).unwrap().visible = false;
        run_with(&f, &graphs);
        assert_eq!(graphs.renders(), 0);

        f.project.layer_mut(id).unwrap().visible = true;
        let out = run_with(&f, &graphs);
        assert!(close(out.value(Channel::Roughness, 5, 5), [0.3; 3]));
        assert!(graphs.use_cook_key(&GraphUse { set: 0, id: effect, channel: Some(Channel::BaseColor) }).is_some());
        assert!(graphs.use_cook_key(&GraphUse { set: 0, id: effect, channel: Some(Channel::Roughness) }).is_none());
    }

    #[test]
    fn a_height_filter_reads_signed_height_through_a_floating_point_output() {
        // doubles what it reads
        let text = "format 3\nsize 64\nsubgraph fn1\nmeta kind \"function\"\nmeta float32 \"1\"\nnode 2 f_pos\nnode 3 f_sample_gray a=@2 slot=\"in\" filter=0\n\
                    node 4 f_float v=2\nnode 5 f_mul a=@3 b=@4\nnode 1 f_out in=@5\nend\n\
                    node 1 input idx=0 gray=1\nnode 2 pixel_processor fn=\"fn1\" in=@1\noutput result 2\n";
        let laid_by = |text: &str, float: bool, height: f32| {
            let mut graphs = GraphStore::default();
            let mut filter = GraphRef::new(graphs.add_text(text), "Scale");
            filter.inputs.insert(0, GraphInput::Stack { channel: None });
            filter.outputs.insert(Channel::Height, "result".into());
            if float {
                filter.float_outputs.insert("result".into());
            }
            let mut f = fixture();
            let id = fill_layer(&mut f.project, [0.25; 3], 0.3);
            let layer = f.project.layer_mut(id).unwrap();
            layer.channels.insert(Channel::Height, ChannelBlend { mode: BlendMode::Normal, opacity: 1.0 });
            if let LayerKind::Fill(fill) = &mut layer.kind {
                fill.sources.insert(Channel::Height, Source::Uniform([height; 3]));
            }
            content_fx(&mut f, id, EffectKind::Graph { graph: filter, projection: Projection::default() });
            run_with(&f, &graphs).value(Channel::Height, 5, 5)[0]
        };
        let laid = |float: bool, height: f32| laid_by(text, float, height);
        for height in [0.0, 0.25, -0.25] {
            assert!((laid(true, height) - 2.0 * height).abs() < 1e-3, "{height}: {}", laid(true, height));
        }
        assert!((laid(false, -0.25) - 0.5).abs() < 1e-3, "laid over 0..1: 0.375 doubled is 0.75, {}", laid(false, -0.25));
        // The coverage passes through it as well (doubled, it stays whole): a quarter of the height covers a quarter
        let quarter = laid_by(&text.replace("f_float v=2", "f_float v=0.25"), true, 0.8);
        assert!((quarter - 0.8 * 0.25 * 0.25).abs() < 1e-3, "{quarter}");
    }

    #[test]
    fn graph_sources_generators_and_filters_composite() {
        use crate::graphs::tests::{COLOUR, INVERT};
        let mut graphs = GraphStore::default();
        let (colour, invert) = (graphs.add_text(COLOUR), graphs.add_text(INVERT));
        let reading = |output: &str| {
            let mut g = GraphRef::new(colour.clone(), "colour");
            g.output = Some(output.into());
            g.keep = ["colour".to_string(), "grey".to_string()].into();
            Source::Graph(Box::new(g))
        };
        let mut f = fixture();
        let id = fill_layer(&mut f.project, [0.0; 3], 0.0);
        if let Some(LayerKind::Fill(fill)) = f.project.layers.get_mut(&id).map(|l| &mut l.kind) {
            fill.sources.insert(Channel::BaseColor, reading("colour"));
            fill.sources.insert(Channel::Roughness, reading("grey"));
        }
        let out = run_with(&f, &graphs);
        let lin = |v: [f32; 3]| v.map(texturecraft_texel::srgb_to_linear);
        assert!(close(out.value(Channel::BaseColor, 10, 10), lin([0.25, 0.5, 0.75])), "{:?}", out.value(Channel::BaseColor, 10, 10));
        assert!(close(out.value(Channel::Roughness, 10, 10), [0.5; 3]));
        assert_eq!(graphs.renders(), 1, "the channels of one fill share a render");

        // a filter reading the stack below it: the base color inverted in display values
        let mut filter = GraphRef::new(invert.clone(), "invert");
        filter.inputs.insert(0, GraphInput::Stack { channel: None });
        let fx = f.project.alloc_id();
        if let Some(l) = f.project.layers.get_mut(&id) {
            l.content_effects.push(Effect::new(fx, EffectKind::Graph { graph: filter, projection: Projection::default() }));
        }
        let out = run_with(&f, &graphs);
        assert!(close(out.value(Channel::BaseColor, 10, 10), lin([0.75, 0.5, 0.25])), "{:?}", out.value(Channel::BaseColor, 10, 10));
        let renders = graphs.renders();
        run_with(&f, &graphs);
        assert_eq!(graphs.renders(), renders, "the same stack below finds the filter's cook");

        // a mask generator from the grey output: half the fill over the defaults
        let mask_effect = f.project.alloc_id();
        if let Some(l) = f.project.layers.get_mut(&id) {
            l.content_effects.clear();
            let mut g = GraphRef::new(colour.clone(), "colour");
            g.output = Some("grey".into());
            let e = Effect::new(mask_effect, EffectKind::Graph { graph: g, projection: Projection::default() });
            l.mask = Some(Mask { effects: vec![e], ..Mask::new(MaskBackground::Black) });
        }
        let out = run_with(&f, &graphs);
        let r = out.value(Channel::Roughness, 10, 10)[0];
        assert!((r - (0.5 * 0.5 + 0.5 * Channel::Roughness.default_value()[0])).abs() < 2e-3, "{r}");

        // a graph whose text is missing shows nothing and composites without panicking
        let mut missing = GraphRef::new(texturecraft_core::text_key("absent"), "absent");
        missing.inputs.insert(0, GraphInput::Stack { channel: Some(Channel::Height) });
        if let Some(l) = f.project.layers.get_mut(&id) {
            l.content_effects.push(Effect::new(LayerId(900), EffectKind::Graph { graph: missing, projection: Projection::default() }));
        }
        run_with(&f, &graphs);
        assert!(graphs.problems().iter().any(|(u, p)| u.id == LayerId(900) && !p.stale));
    }

    /// A paint layer with nothing painted, blending base colour with `mode`, holding one content effect.
    fn filter_layer(f: &mut Fixture, mode: BlendMode, kind: EffectKind) -> LayerId {
        let id = f.project.alloc_id();
        let mut l = Layer::new(id, "Filter", LayerKind::Paint, &[Channel::BaseColor]);
        l.channels.insert(Channel::BaseColor, ChannelBlend { mode, opacity: 1.0 });
        let id = f.project.insert_layer(0, l, None, false).unwrap();
        content_fx(f, id, kind);
        id
    }

    #[test]
    fn native_passthrough_filters_only_the_layers_own_content() {
        let mut f = fixture();
        fill_layer(&mut f.project, [1.0, 0.0, 0.0], 0.2);
        let before = run(&f, None);

        filter_layer(&mut f, BlendMode::Passthrough, EffectKind::Filter(Filter::Invert));

        assert_eq!(run(&f, None), before);
    }

    #[test]
    fn effect_layers_filter_the_stack_below_them() {
        use crate::graphs::tests::INVERT;
        let lin = |v: [f32; 3]| v.map(texturecraft_texel::srgb_to_linear);
        let mut graphs = GraphStore::default();
        let invert = graphs.add_text(INVERT);
        let mut filter = GraphRef::new(invert, "invert");
        filter.inputs.insert(0, GraphInput::Stack { channel: None });
        let graph = EffectKind::Graph { graph: filter, projection: Projection::default() };

        // a normal paint layer filters its own (empty) content: nothing shows
        let mut f = fixture();
        f.project.rules.blend = BlendRules::Measured;
        fill_layer(&mut f.project, lin([0.25, 0.5, 0.75]), 0.5);
        let id = filter_layer(&mut f, BlendMode::Normal, graph.clone());
        let out = run_with(&f, &graphs);
        assert!(close(out.value(Channel::BaseColor, 10, 10), lin([0.25, 0.5, 0.75])), "{:?}", out.value(Channel::BaseColor, 10, 10));

        // passthrough: the graph filters the stack below
        f.project.layer_mut(id).unwrap().channels.insert(Channel::BaseColor, ChannelBlend { mode: BlendMode::Passthrough, opacity: 1.0 });
        let out = run_with(&f, &graphs);
        assert!(close(out.value(Channel::BaseColor, 10, 10), lin([0.75, 0.5, 0.25])), "{:?}", out.value(Channel::BaseColor, 10, 10));
        assert!(close(out.value(Channel::Roughness, 10, 10), [0.5; 3]), "channels the layer does not blend stay");

        // its strength fades between the stack and the filtered stack; a mask limits it
        f.project.layer_mut(id).unwrap().channels.insert(Channel::BaseColor, ChannelBlend { mode: BlendMode::Passthrough, opacity: 0.5 });
        let out = run_with(&f, &graphs);
        assert!(close(out.value(Channel::BaseColor, 10, 10), mix3(lin([0.25, 0.5, 0.75]), lin([0.75, 0.5, 0.25]), 0.5)));
        f.project.layer_mut(id).unwrap().channels.insert(Channel::BaseColor, ChannelBlend { mode: BlendMode::Passthrough, opacity: 1.0 });
        let me = f.project.alloc_id();
        f.project.layer_mut(id).unwrap().mask = Some(Mask { effects: vec![Effect::new(me, EffectKind::Paint)], ..Mask::new(MaskBackground::Black) });
        let img = f.pixels.masks.entry(me).or_insert_with(|| TileImage::new(64, 64, 2));
        for y in 0..64 {
            for x in 0..32 {
                img.set(x, y, &[to_u16(1.0), to_u16(1.0)]);
            }
        }
        let out = run_with(&f, &graphs);
        assert!(close(out.value(Channel::BaseColor, 10, 10), lin([0.75, 0.5, 0.25])), "{:?}", out.value(Channel::BaseColor, 10, 10));
        assert!(close(out.value(Channel::BaseColor, 50, 10), lin([0.25, 0.5, 0.75])), "{:?}", out.value(Channel::BaseColor, 50, 10));

        // a per-texel filter on an effect layer works on the stack below too
        let mut f = fixture();
        f.project.rules.blend = BlendRules::Measured;
        fill_layer(&mut f.project, [1.0, 0.0, 0.0], 0.2);
        filter_layer(&mut f, BlendMode::Passthrough, EffectKind::Filter(Filter::Invert));
        let out = run(&f, None);
        assert!(close(out.value(Channel::BaseColor, 5, 5), [0.0, 1.0, 1.0]), "{:?}", out.value(Channel::BaseColor, 5, 5));
        assert!(close(out.value(Channel::Roughness, 5, 5), [0.2; 3]));
    }

    fn run_cached(f: &Fixture, graphs: &GraphStore, below: &mut BelowCache) -> Composite {
        let images = Default::default();
        let inp = Inputs {
            project: &f.project,
            ts: 0,
            mesh: &f.mesh,
            gbuf: &f.gbuf,
            pixels: &f.pixels,
            baked: &f.baked,
            block_scales: f.project.texture_sets[0].block_scales(),
            preview: None,
            images: &images,
            graphs,
            bounds: f.mesh.bounds(),
        };
        let mut out = Composite::new(&f.project.texture_sets[0].channel_list(), 64);
        composite_tiles_cached(&inp, &mut out, &all_tiles(64, 64), Some(below));
        out
    }

    #[test]
    fn whole_set_fields_are_kept_until_an_edit_below_them() {
        let mut graphs = GraphStore::default();
        let blur = graphs.add_text("format 3\nsize 64\nnode 1 input idx=0\nnode 2 box_blur in=@1 intensity=8\noutput out 2\n");
        let mut filter = GraphRef::new(blur, "blur");
        filter.inputs.insert(0, GraphInput::Stack { channel: None });
        let mut f = fixture();
        f.project.rules.blend = BlendRules::Measured;
        let below = fill_layer(&mut f.project, [0.25, 0.5, 0.75], 0.5);
        // a paint layer below the fill's colour: half of it painted, so the blur has an edge to work on
        let paint = f.project.alloc_id();
        let l = Layer::new(paint, "Paint", LayerKind::Paint, &[Channel::BaseColor]);
        let paint = f.project.insert_layer(0, l, None, false).unwrap();
        f.project.texture_sets[0].stack.retain(|id| *id != paint);
        f.project.texture_sets[0].stack.insert(0, paint);
        let img = f.pixels.layers.entry((paint, Channel::BaseColor)).or_insert_with(|| TileImage::new(64, 64, 4));
        for y in 0..64 {
            for x in 0..32 {
                img.set(x, y, &[to_u16(1.0), to_u16(0.0), to_u16(0.0), to_u16(1.0)]);
            }
        }
        f.project.layer_mut(below).unwrap().channels.insert(Channel::BaseColor, ChannelBlend { mode: BlendMode::Normal, opacity: 0.5 });
        let id = filter_layer(&mut f, BlendMode::Passthrough, EffectKind::Graph { graph: filter, projection: Projection::default() });

        let mut cache = BelowCache::default();
        let first = run_cached(&f, &graphs, &mut cache);
        assert_eq!(first, run_with(&f, &graphs), "the same as without the cache");
        assert_eq!(cache.fields.len(), 1, "the whole-set field is kept");
        assert_eq!(cache.fields.reused(), 0);

        // Changing the active layer discards the bands but keeps the keyed graph field
        cache.set_hot(Some(paint));
        assert_eq!(run_cached(&f, &graphs, &mut cache), first);
        assert_eq!(cache.fields.reused(), 1);

        // an edit above the filter does not touch it
        let top = fill_layer(&mut f.project, [0.0; 3], 0.0);
        f.project.layer_mut(top).unwrap().channels.insert(Channel::BaseColor, ChannelBlend { mode: BlendMode::Normal, opacity: 0.25 });
        assert_eq!(run_cached(&f, &graphs, &mut cache), run_with(&f, &graphs));
        assert_eq!(cache.fields.reused(), 2);

        // edits below it: content, parameters, order, visibility; each one computes the field again
        let edits: [&dyn Fn(&mut Fixture); 4] = [
            &|f| f.pixels.layers.get_mut(&(paint, Channel::BaseColor)).unwrap().set(40, 20, &[to_u16(0.0), to_u16(1.0), to_u16(0.0), to_u16(1.0)]),
            &|f| {
                f.project
                    .layer_mut(below)
                    .unwrap()
                    .channels
                    .insert(Channel::BaseColor, ChannelBlend { mode: BlendMode::Normal, opacity: 0.8 })
                    .map(|_| ())
                    .unwrap()
            },
            &|f| {
                let stack = &mut f.project.texture_sets[0].stack;
                let (a, b) = (stack.iter().position(|l| *l == paint).unwrap(), stack.iter().position(|l| *l == below).unwrap());
                stack.swap(a, b);
            },
            &|f| f.project.layer_mut(paint).unwrap().visible = false,
        ];
        let mut last = run_cached(&f, &graphs, &mut cache);
        for (n, edit) in edits.iter().enumerate() {
            edit(&mut f);
            let reused = cache.fields.reused();
            let now = run_cached(&f, &graphs, &mut cache);
            assert_eq!(now, run_with(&f, &graphs), "edit {n}: the same as without the cache");
            assert_ne!(now, last, "edit {n} changes the result");
            assert_eq!(cache.fields.reused(), reused, "edit {n}: the field is computed again");
            assert_eq!(cache.fields.len(), 1, "edit {n}: the stale field is replaced");
            last = now;
        }

        // the filter's own parameters too; and deleting it drops the kept field
        f.project.layer_mut(id).unwrap().content_effects[0].opacity = 0.5;
        let reused = cache.fields.reused();
        assert_eq!(run_cached(&f, &graphs, &mut cache), run_with(&f, &graphs));
        assert_eq!(cache.fields.reused(), reused);
        f.project.layer_mut(id).unwrap().content_effects.clear();
        assert_eq!(run_cached(&f, &graphs, &mut cache), run_with(&f, &graphs));
        assert!(cache.fields.is_empty(), "nothing kept for a filter that is gone");
    }

    #[test]
    fn whole_set_fields_over_pixels_read_from_the_file_are_kept_across_frames() {
        // A project opened from its file holds layer pixels that read their tiles when first needed, each read a new
        // copy. The key a composite keeps may be taken before the tiles are read: it is the same pixels after.
        let mut graphs = GraphStore::default();
        let blur = graphs.add_text("format 3\nsize 64\nnode 1 input idx=0\nnode 2 box_blur in=@1 intensity=8\noutput out 2\n");
        let mut filter = GraphRef::new(blur, "blur");
        filter.inputs.insert(0, GraphInput::Stack { channel: None });
        let mut f = fixture();
        f.project.rules.blend = BlendRules::Measured;
        let paint = f.project.alloc_id();
        let l = Layer::new(paint, "Paint", LayerKind::Paint, &[Channel::BaseColor]);
        let paint = f.project.insert_layer(0, l, None, false).unwrap();
        let mut painted = TileImage::new(64, 64, 4);
        for y in 0..64 {
            for x in 0..32 {
                painted.set(x, y, &[to_u16(1.0), to_u16(0.0), to_u16(0.0), to_u16(1.0)]);
            }
        }
        let texels: Vec<u16> = painted.tile(0, 0).unwrap().to_vec();
        let from_file = |texels: Vec<u16>| TileImage::lazy(64, 64, 4, 1, Arc::new(move || Some(vec![Some(Arc::new(texels.clone()))])));
        f.pixels.layers.insert((paint, Channel::BaseColor), from_file(texels.clone()));
        // pixels no composite reads (a channel the layer does not draw) are never read at all
        f.pixels.layers.insert((paint, Channel::Roughness), from_file(texels));
        filter_layer(&mut f, BlendMode::Passthrough, EffectKind::Graph { graph: filter, projection: Projection::default() });

        let mut cache = BelowCache::default();
        let first = run_cached(&f, &graphs, &mut cache);
        assert_eq!(first, run_with(&f, &graphs), "the same as without the cache");
        assert_eq!(cache.fields.len(), 1);
        // the frames after: each takes the field from the cache instead of computing it again
        for frame in 1..4 {
            assert_eq!(run_cached(&f, &graphs, &mut cache), first);
            assert_eq!(cache.fields.reused(), frame, "frame {frame}: the field is computed once");
        }
        assert!(!f.pixels.layers[&(paint, Channel::Roughness)].is_loaded(), "comparing keys reads no pixels");
    }

    #[test]
    fn a_whole_set_field_over_the_budget_is_computed_once_for_every_block() {
        let mut graphs = GraphStore::default();
        let blur = graphs.add_text("format 3\nsize 64\nnode 1 input idx=0\nnode 2 box_blur in=@1 intensity=8\noutput out 2\n");
        let mut filter = GraphRef::new(blur, "blur");
        filter.inputs.insert(0, GraphInput::Stack { channel: None });
        // a set two blocks wide
        let (w, h) = ((BLOCK + 1) * TILE, TILE);
        let mut f = fixture();
        f.gbuf = UvGBuffer::new(&f.mesh, 0, w, h).unwrap();
        fill_layer(&mut f.project, [0.25, 0.5, 0.75], 0.5);
        filter_layer(&mut f, BlendMode::Passthrough, EffectKind::Graph { graph: filter, projection: Projection::default() });
        let images = Default::default();
        let inp = Inputs {
            project: &f.project,
            ts: 0,
            mesh: &f.mesh,
            gbuf: &f.gbuf,
            pixels: &f.pixels,
            baked: &f.baked,
            block_scales: f.project.texture_sets[0].block_scales(),
            preview: None,
            images: &images,
            graphs: &graphs,
            bounds: f.mesh.bounds(),
        };
        let channels = f.project.texture_sets[0].channel_list();
        let tiles = all_tiles(w, h);

        // no room kept between composites: the field still serves both blocks of its composite
        let mut cache = BelowCache::default();
        cache.fields.budget = 0;
        let mut cached = Composite::with_size(&channels, w, h);
        composite_tiles_cached(&inp, &mut cached, &tiles, Some(&mut cache));
        assert_eq!(cache.fields.reused(), 1, "the second block takes the first one's field");
        assert!(cache.fields.is_empty(), "the composite ends within the budget");
        let mut plain = Composite::with_size(&channels, w, h);
        composite_tiles(&inp, &mut plain, &tiles);
        assert_eq!(cached, plain, "the same as computed per block");
    }

    #[test]
    fn a_grey_content_field_keeps_one_value_beside_its_coverage() {
        let field = |texels: &[[f32; 4]]| Field {
            x0: 0,
            y0: 0,
            w: texels.len() as u32,
            h: 1,
            comps: 4,
            data: FieldData::F32(texels.iter().flatten().copied().collect()),
            grey: false,
            anchor_stages: Vec::new(),
            shared: true,
        };
        let grey = [[0.25, 0.25, 0.25, 1.0], [0.5, 0.5, 0.5, 0.5], [0.0, 0.0, 0.0, 0.0]];
        let mut f = field(&grey);
        let before = f.bytes();
        f.compact();
        assert_eq!(f.bytes() * 4, before, "a quarter: one value and the coverage, in 16 bits");
        for (x, texel) in grey.iter().enumerate() {
            let back = f.get(x as u32, 0).unwrap();
            assert!(back.iter().zip(texel).all(|(a, b)| (a - b).abs() <= 1.0 / 131070.0), "{back:?} for {texel:?}");
        }
        // a colour keeps its three components; values outside 0..1 stay floats
        let mut colour = field(&[[0.25, 0.5, 0.75, 1.0]]);
        colour.compact();
        assert_eq!((colour.comps, colour.bytes()), (4, 8));
        let mut signed = field(&[[-0.5, -0.5, -0.5, 1.0]]);
        signed.compact();
        assert_eq!((signed.comps, signed.bytes()), (2, 8));
        assert_eq!(signed.get(0, 0), Some([-0.5, -0.5, -0.5, 1.0]));
    }

    #[test]
    fn graph_filters_read_the_stack_padded_outside_the_islands() {
        let mut graphs = GraphStore::default();
        let blur = graphs.add_text("format 3\nsize 64\nnode 1 input idx=0\nnode 2 box_blur in=@1 intensity=32\noutput out 2\n");
        // the plane's UVs squeezed into the left half: the right half of the texture is outside every island
        let mut f = fixture();
        f.mesh.uvs.iter_mut().for_each(|uv| uv.x *= 0.5);
        f.gbuf = UvGBuffer::new(&f.mesh, 0, 64, 64).unwrap();
        let id = fill_layer(&mut f.project, [0.6; 3], 0.6);
        let mut filter = GraphRef::new(blur, "blur");
        filter.inputs.insert(0, GraphInput::Stack { channel: None });
        content_fx(&mut f, id, EffectKind::Graph { graph: filter, projection: Projection::default() });
        let out = run_with(&f, &graphs);
        // next to the island's border the blur reads the island's value beyond it, not empty texels
        let r = out.value(Channel::Roughness, 30, 20)[0];
        assert!((r - 0.6).abs() < 2e-3, "{r}");
    }

    #[test]
    fn a_mask_filter_reads_the_nearest_island_texels_paint_outside_the_islands() {
        // the reference app's filter keeps a line painted along an island's border as strong at the border as inside
        // it: outside the island it reads the border texel's paint, not empty texels
        let mut graphs = GraphStore::default();
        let blur = graphs.add_text("format 3\nsize 64\nnode 1 input idx=0\nnode 2 box_blur in=@1 intensity=8\noutput out 2\n");
        let mut f = fixture();
        f.project.rules = CompositeRules::measured(HeightNormal::Native);
        // the plane's UVs squeezed into the left half: the right half of the texture is outside every island
        f.mesh.uvs.iter_mut().for_each(|uv| uv.x *= 0.5);
        f.gbuf = UvGBuffer::new(&f.mesh, 0, 64, 64).unwrap();
        let id = fill_layer(&mut f.project, [1.0; 3], 1.0);
        let me = f.project.alloc_id();
        let mut filter = GraphRef::new(blur, "blur");
        filter.inputs.insert(0, GraphInput::Stack { channel: None });
        let mut blurred = Effect::new(f.project.alloc_id(), EffectKind::Graph { graph: filter, projection: Projection::default() });
        blurred.blend = BlendMode::Replace;
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects = vec![Effect::new(me, EffectKind::Paint), blurred];
        f.project.layer_mut(id).unwrap().mask = Some(mask);
        // a line along the island's right border, its last three texels
        let img = f.pixels.masks.entry(me).or_insert_with(|| TileImage::new(64, 64, 2));
        for y in 0..64 {
            for x in 29..32 {
                img.set(x, y, &[to_u16(1.0), to_u16(1.0)]);
            }
        }
        let out = run_with(&f, &graphs);
        let at = |x: u32| out.value(Channel::Roughness, x, 20)[0];
        assert!(at(30) > 0.05 && at(30) < 0.95, "blurred: {}", at(30));
        assert!(at(31) >= at(30) - 1e-3, "as strong at the border as inside: {} at the border, {} inside", at(31), at(30));
    }

    #[test]
    fn a_mask_filter_reads_a_one_to_one_graph_at_the_nearest_island_texel_outside_the_islands() {
        // a graph laid on 1:1 reading the UV mask is white on the island and black beyond it; the reference app's filter
        // reads it at the nearest island texel there, so a blur keeps it white up to the border (measured on one
        // project's paw pads, a UV border distance blurred)
        let mut graphs = GraphStore::default();
        let pass = graphs.add_text("format 3\nsize 64\nnode 1 input idx=0 gray=1\nnode 2 levels_mid in=@1\noutput out 2\n");
        let blur = graphs.add_text("format 3\nsize 64\nnode 1 input idx=0\nnode 2 box_blur in=@1 intensity=8\noutput out 2\n");
        let mut f = fixture();
        f.project.rules = CompositeRules::measured(HeightNormal::Native);
        // the plane's UVs squeezed into the left half: the right half of the texture is outside every island
        f.mesh.uvs.iter_mut().for_each(|uv| uv.x *= 0.5);
        f.gbuf = UvGBuffer::new(&f.mesh, 0, 64, 64).unwrap();
        let id = fill_layer(&mut f.project, [1.0; 3], 1.0);
        let mut island = GraphRef::new(pass, "pass");
        island.inputs.insert(0, GraphInput::UvMask);
        let island = Effect::new(f.project.alloc_id(), EffectKind::Graph { graph: island, projection: Projection::default() });
        let mut filter = GraphRef::new(blur, "blur");
        filter.inputs.insert(0, GraphInput::Stack { channel: None });
        let mut blurred = Effect::new(f.project.alloc_id(), EffectKind::Graph { graph: filter, projection: Projection::default() });
        blurred.blend = BlendMode::Replace;
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects = vec![island, blurred];
        f.project.layer_mut(id).unwrap().mask = Some(mask);
        let out = run_with(&f, &graphs);
        let at = |x: u32| out.value(Channel::Roughness, x, 20)[0];
        assert!(at(20) > 0.99, "inside: {}", at(20));
        assert!(at(31) > 0.99, "white up to the border: {}", at(31));
    }

    #[test]
    fn minified_graph_fills_average_unless_unfiltered() {
        // white on the left half of the image, black on the right
        let halves = "format 3\nsize 64\nsubgraph c\nmeta kind \"function\"\nnode 2 f_pos\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 4 f_float v=0.5\nnode 5 f_lt a=@3 b=@4\nnode 1 f_out in=@5\nend\nnode 1 pixel_processor fn=\"c\"\noutput out 1\n";
        let mut graphs = GraphStore::default();
        let key = graphs.add_text(halves);
        let roughness = |unfiltered: bool| {
            let mut f = fixture();
            let id = fill_layer(&mut f.project, [0.0; 3], 0.0);
            let mut g = GraphRef::new(key.clone(), "halves");
            g.unfiltered = unfiltered;
            if let Some(LayerKind::Fill(fill)) = f.project.layers.get_mut(&id).map(|l| &mut l.kind) {
                fill.sources.insert(Channel::Roughness, Source::Graph(Box::new(g)));
                // the image once per texel, each texel's centre on the black half
                fill.projection = Projection::Uv { scale: [64.0, 64.0], rotation: 0.0, offset: [0.25, 0.0] };
            }
            run_with(&f, &graphs).value(Channel::Roughness, 10, 10)[0]
        };
        let filtered = roughness(false);
        assert!((filtered - 0.5).abs() < 0.02, "a texel spanning the whole image reads its mean: {filtered}");
        let unfiltered = roughness(true);
        assert!(unfiltered < 0.02, "bilinear at the texel's centre: {unfiltered}");
    }

    #[test]
    fn measured_rules_read_minified_graph_fills_nine_times() {
        // white on the left half of the image, black on the right
        let halves = "format 3\nsize 64\nsubgraph c\nmeta kind \"function\"\nnode 2 f_pos\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 4 f_float v=0.5\nnode 5 f_lt a=@3 b=@4\nnode 1 f_out in=@5\nend\nnode 1 pixel_processor fn=\"c\"\noutput out 1\n";
        let mut graphs = GraphStore::default();
        let key = graphs.add_text(halves);
        let roughness = |rules: CompositeRules| {
            let mut f = fixture();
            f.project.rules = rules;
            let id = fill_layer(&mut f.project, [0.0; 3], 0.0);
            if let Some(LayerKind::Fill(fill)) = f.project.layers.get_mut(&id).map(|l| &mut l.kind) {
                fill.sources.insert(Channel::Roughness, Source::Graph(Box::new(GraphRef::new(key.clone(), "halves"))));
                // the image once per texel, each texel's centre on the black half
                fill.projection = Projection::Uv { scale: [64.0, 64.0], rotation: 0.0, offset: [0.25, 0.0] };
            }
            run_with(&f, &graphs).value(Channel::Roughness, 10, 10)[0]
        };
        let native = roughness(CompositeRules::default());
        assert!((native - 0.5).abs() < 0.02, "the texel's own level, the 1 x 1 mean: {native}");
        // the reads a third of a texel to each side fall on the white half: 0.833 white on the 4 x 4 level, 0.667 on the
        // 2 x 2 one 0.35 of the way to it, with 7 of the 16 parts of the weight
        let measured = roughness(CompositeRules::measured(HeightNormal::Native));
        assert!((measured - 0.339).abs() < 0.005, "nine reads: {measured}");
    }

    #[test]
    fn a_graph_reading_the_stack_of_a_uv_tiled_set_cooks_each_tile_alone() {
        // the reference app computes each UV tile as a texture of its own: a filter white on the left half of its image is
        // white on the left half of each tile, the smaller one's too
        let halves = "format 3\nsize 64\nsubgraph c\nmeta kind \"function\"\nnode 2 f_pos\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 4 f_float v=0.5\nnode 5 f_lt a=@3 b=@4\nnode 1 f_out in=@5\nend\nnode 1 pixel_processor fn=\"c\"\noutput out 1\n";
        let mut graphs = GraphStore::default();
        let mut filter = GraphRef::new(graphs.add_text(halves), "halves");
        filter.inputs.insert(0, GraphInput::Stack { channel: None });
        filter.outputs.insert(Channel::Roughness, "out".into());
        let mut f = fixture();
        let set = &mut f.project.texture_sets[0];
        set.uv_tiles = vec![1001, 1002];
        set.tile_resolutions.insert(1002, 32);
        let (width, height) = set.size();
        f.gbuf = UvGBuffer::new(&f.mesh, 0, width, height).unwrap();
        let id = fill_layer(&mut f.project, [0.0; 3], 0.0);
        let effect = content_fx(&mut f, id, EffectKind::Graph { graph: filter, projection: Projection::default() });
        let images = ImageStore::default();
        let mut inp = inputs(&f, &images, None);
        inp.graphs = &graphs;
        let mut out = Composite::with_size(&[Channel::Roughness], width, height);
        composite_tiles(&inp, &mut out, &all_tiles(width, height));

        let roughness = |x: u32, y: u32| out.value(Channel::Roughness, x, y)[0];
        assert_eq!((width, height), (128, 64));
        for (x, y, white) in [(10, 10, true), (50, 10, false), (69, 5, true), (91, 25, false)] {
            assert!((roughness(x, y) - f32::from(white)).abs() < 1e-3, "({x}, {y}): {}", roughness(x, y));
        }
        // the use reads the tiles' cooks laid in the atlas, as the GPU and a saved project find it
        let key = graphs.use_cook_key(&GraphUse { set: 0, id: effect, channel: Some(Channel::Roughness) }).expect("noted");
        let laid = graphs.cooked(&key).expect("held");
        let plane = laid.output(Some("out")).expect("output");
        assert_eq!((plane.width(), plane.height()), (width, height));
    }

    /// A fill of `channel` whose source is `graph`, read through `projection`, on top of `f`'s stack.
    fn graph_fill(f: &mut Fixture, channel: Channel, graph: GraphRef, projection: Projection) -> LayerId {
        let id = f.project.alloc_id();
        let mut fill = Fill { projection, ..Fill::default() };
        fill.sources.insert(channel, Source::Graph(Box::new(graph)));
        f.project.insert_layer(0, Layer::new(id, "Graph fill", LayerKind::Fill(fill), &[channel]), None, false).unwrap()
    }

    #[test]
    fn a_graph_laid_on_a_uv_tiled_set_shows_whole_on_each_tile() {
        // the reference app computes each UV tile as a texture of its own: a fill graph white on the left half of its image
        // is white on the left half of each tile, the smaller one's too, whether it reads a baked map (cooked for each tile
        // alone) or nothing of the set (one render, of a tile's size, laid on every tile)
        let halves = "format 3\nsize 64\nsubgraph c\nmeta kind \"function\"\nnode 2 f_pos\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 4 f_float v=0.5\nnode 5 f_lt a=@3 b=@4\nnode 1 f_out in=@5\nend\nnode 1 pixel_processor fn=\"c\"\noutput out 1\n";
        for reads_map in [true, false] {
            let mut graphs = GraphStore::default();
            let mut source = GraphRef::new(graphs.add_text(halves), "halves");
            if reads_map {
                source.inputs.insert(0, GraphInput::Baked(BakedMap::Curvature));
            }
            let mut f = fixture();
            let set = &mut f.project.texture_sets[0];
            set.uv_tiles = vec![1001, 1002];
            set.tile_resolutions.insert(1002, 32);
            let (width, height) = set.size();
            f.gbuf = UvGBuffer::new(&f.mesh, 0, width, height).unwrap();
            let id = graph_fill(&mut f, Channel::Roughness, source.clone(), Projection::default());
            let images = ImageStore::default();
            let mut inp = inputs(&f, &images, None);
            inp.graphs = &graphs;
            let mut out = Composite::with_size(&[Channel::Roughness], width, height);
            composite_tiles(&inp, &mut out, &all_tiles(width, height));

            let roughness = |x: u32, y: u32| out.value(Channel::Roughness, x, y)[0];
            assert_eq!((width, height), (128, 64));
            for (x, y, white) in [(10, 10, true), (50, 10, false), (69, 5, true), (91, 25, false)] {
                assert!((roughness(x, y) - f32::from(white)).abs() < 1e-3, "reads a map {reads_map}, ({x}, {y}): {}", roughness(x, y));
            }
            if reads_map {
                // the use reads the tiles' cooks laid in the atlas, as the GPU finds it
                let key = graphs.use_cook_key(&GraphUse { set: 0, id, channel: Some(Channel::Roughness) }).expect("noted");
                let plane = graphs.cooked(&key).expect("held").output(Some("out")).expect("output").clone();
                assert_eq!((plane.width(), plane.height()), (width, height));
            } else {
                assert_eq!(inp.render_env().size, [64, 64], "a tile's size, not the atlas'");
            }
        }
    }

    #[test]
    fn a_graph_nested_in_another_reads_each_uv_tiles_own_baked_map() {
        use crate::graphs::tests::INVERT;
        // occlusion baked black under the first UV tile and white under the second, read directly (inverted once) and
        // by a graph nested in another (inverted twice): each tile shows its own, not the set's map squeezed into it
        for nested in [false, true] {
            let mut graphs = GraphStore::default();
            let invert = graphs.add_text(INVERT);
            let mut source = GraphRef::new(invert.clone(), "invert");
            source.inputs.insert(0, GraphInput::Baked(BakedMap::AmbientOcclusion));
            if nested {
                let inner = source;
                source = GraphRef::new(invert, "invert");
                source.inputs.insert(0, GraphInput::Nested(Box::new(inner)));
            }
            let mut f = fixture();
            let set = &mut f.project.texture_sets[0];
            set.uv_tiles = vec![1001, 1002];
            let (width, height) = set.size();
            assert_eq!((width, height), (128, 64));
            f.gbuf = UvGBuffer::new(&f.mesh, 0, width, height).unwrap();
            let occlusion: Vec<f32> = (0..128 * 64).map(|i| if i % 128 < 64 { 0.0 } else { 1.0 }).collect();
            f.baked = BakedMaps { resolution: 128, maps: [(BakedMap::AmbientOcclusion, Arc::new(occlusion.into()))].into() };
            graph_fill(&mut f, Channel::Roughness, source, Projection::default());
            let images = ImageStore::default();
            let mut inp = inputs(&f, &images, None);
            inp.graphs = &graphs;
            let mut out = Composite::with_size(&[Channel::Roughness], width, height);
            composite_tiles(&inp, &mut out, &all_tiles(width, height));
            for (x, y, occluded) in [(10, 10, true), (50, 10, true), (74, 10, false), (120, 10, false)] {
                let want = f32::from(occluded != nested);
                let got = out.value(Channel::Roughness, x, y)[0];
                assert!((got - want).abs() < 1e-3, "nested {nested}, ({x}, {y}): {got}");
            }
        }
    }

    #[test]
    fn a_graph_reading_the_uv_mask_reads_where_the_sets_triangles_cover_the_texels() {
        use crate::graphs::tests::INVERT;
        use texturecraft_geom::glam::{Vec2, Vec3};
        // one triangle over half of the UV square
        let mut f = fixture();
        f.mesh = Mesh {
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y],
            normals: vec![Vec3::Z; 3],
            uvs: vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)],
            indices: vec![0, 1, 2],
            submeshes: vec![texturecraft_geom::SubMesh { name: "Half".into(), material: 0, start: 0, count: 3 }],
            materials: vec!["m".into()],
            ..Mesh::default()
        };
        f.gbuf = UvGBuffer::new(&f.mesh, 0, 64, 64).unwrap();
        let on = |x: u32, y: u32| f.gbuf.tri[(y * 64 + x) as usize] != NO_TRI;
        let (inside, outside) = if on(4, 4) { ((4, 4), (60, 60)) } else { ((60, 60), (4, 4)) };
        assert!(on(inside.0, inside.1) && !on(outside.0, outside.1), "half the texels covered");

        // read directly (inverted once) and by a graph nested in another (inverted twice)
        for nested in [false, true] {
            let mut graphs = GraphStore::default();
            let invert = graphs.add_text(INVERT);
            let mut source = GraphRef::new(invert.clone(), "invert");
            source.inputs.insert(0, GraphInput::UvMask);
            if nested {
                let inner = source;
                source = GraphRef::new(invert, "invert");
                source.inputs.insert(0, GraphInput::Nested(Box::new(inner)));
            }
            let mut f =
                Fixture { project: f.project.clone(), mesh: f.mesh.clone(), gbuf: f.gbuf.clone(), pixels: PixelStore::default(), baked: BakedMaps::default() };
            let id = graph_fill(&mut f, Channel::Roughness, source, Projection::default());
            let out = run_with(&f, &graphs);
            let covered = if nested { 1.0 } else { 0.0 };
            let got = out.value(Channel::Roughness, inside.0, inside.1)[0];
            assert!((got - covered).abs() < 1e-3, "nested {nested} on the mesh: {got}");
            // off the mesh nothing is composited: the cook itself
            let key = graphs.use_cook_key(&GraphUse { set: 0, id, channel: Some(Channel::Roughness) }).expect("noted");
            let cooked = graphs.cooked(&key).expect("held");
            let plane = cooked.output(None).expect("output");
            for ((x, y), want) in [(inside, covered), (outside, 1.0 - covered)] {
                let got = graphs::at_texel(plane, x, y, (64, 64))[0];
                assert!((got - want).abs() < 1e-3, "nested {nested}, cook at ({x}, {y}): {got}");
            }
        }
    }

    #[test]
    fn a_graph_reads_the_surfaces_position_in_the_meshs_coordinates() {
        use crate::graphs::tests::INVERT;
        use texturecraft_geom::glam::{Vec2, Vec3};
        // half the UV square, a quarter of a unit across: a position scaled to its bounds would read 0..1
        let mut f = fixture();
        f.mesh = Mesh {
            positions: vec![Vec3::new(0.5, 0.5, 0.25), Vec3::new(0.75, 0.5, 0.25), Vec3::new(0.5, 0.75, 0.25)],
            normals: vec![Vec3::Z; 3],
            uvs: vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)],
            tangents: vec![Vec3::X.extend(1.0); 3],
            indices: vec![0, 1, 2],
            submeshes: vec![texturecraft_geom::SubMesh { name: "Half".into(), material: 0, start: 0, count: 3 }],
            materials: vec!["m".into()],
            ..Mesh::default()
        };
        f.gbuf = UvGBuffer::new(&f.mesh, 0, 64, 64).unwrap();
        let (x, y) = if f.gbuf.tri[4 * 64 + 4] != NO_TRI { (4u32, 4u32) } else { (60, 60) };
        let pos = f.gbuf.surface(&f.mesh, (y * 64 + x) as usize).expect("covered").pos;

        // read directly (inverted once) and by a graph nested in another (inverted twice)
        for nested in [false, true] {
            let mut graphs = GraphStore::default();
            let invert = graphs.add_text(INVERT);
            let mut source = GraphRef::new(invert.clone(), "invert");
            source.inputs.insert(0, GraphInput::MeshPosition);
            if nested {
                let inner = source;
                source = GraphRef::new(invert, "invert");
                source.inputs.insert(0, GraphInput::Nested(Box::new(inner)));
            }
            let mut f =
                Fixture { project: f.project.clone(), mesh: f.mesh.clone(), gbuf: f.gbuf.clone(), pixels: PixelStore::default(), baked: BakedMaps::default() };
            let id = graph_fill(&mut f, Channel::BaseColor, source, Projection::default());
            run_with(&f, &graphs);
            let key = graphs.use_cook_key(&GraphUse { set: 0, id, channel: Some(Channel::BaseColor) }).expect("noted");
            let cooked = graphs.cooked(&key).expect("held");
            let got = graphs::at_texel(cooked.output(None).expect("output"), x, y, (64, 64));
            for (got, pos) in got.into_iter().zip(pos.to_array()) {
                let want = if nested { pos } else { 1.0 - pos };
                assert!((got - want).abs() < 1e-3, "nested {nested}: {got} for {pos}");
            }
        }
    }

    #[test]
    fn a_named_stack_input_on_its_own_channel_is_not_the_filters_own_input() {
        use crate::graphs::tests::INVERT;
        let mut graphs = GraphStore::default();
        let invert = graphs.add_text(INVERT);
        // a layer with nothing on height whose filter writes height, reading the stack's height by name (input 0) or as
        // its own input (no channel named)
        let height = |input: GraphInput| {
            let mut f = fixture();
            let id = f.project.alloc_id();
            let mut l = Layer::new(id, "Filter", LayerKind::Paint, &[Channel::Height]);
            l.channels.insert(Channel::Height, ChannelBlend { mode: BlendMode::LinearDodge, opacity: 1.0 });
            let id = f.project.insert_layer(0, l, None, false).unwrap();
            let mut filter = GraphRef::new(invert.clone(), "invert");
            filter.inputs.insert(0, input);
            filter.outputs.insert(Channel::Height, "out".into());
            content_fx(&mut f, id, EffectKind::Graph { graph: filter, projection: Projection::default() });
            run_with(&f, &graphs).value(Channel::Height, 10, 10)[0]
        };
        // named: reads 0 over the empty height (inverted: 1, the top of the signed range) and is laid on whole
        let named = height(GraphInput::Stack { channel: Some(Channel::Height) });
        assert!((named - 1.0).abs() < 1e-3, "{named}");
        // own: reads the flat surface (inverted: flat again)
        let own = height(GraphInput::Stack { channel: None });
        assert!(own.abs() < 1e-3, "{own}");
    }

    #[test]
    fn effect_layers_in_a_folder_start_from_the_folder_stack() {
        let mut f = fixture();
        f.project.rules.blend = BlendRules::Measured;
        fill_layer(&mut f.project, [1.0, 0.0, 0.0], 0.2);
        let gid = f.project.alloc_id();
        let g = Layer::new(
            gid,
            "Folder",
            LayerKind::Group { children: Vec::new(), collapsed: false, contents: Default::default(), randomized: Default::default() },
            &[Channel::BaseColor],
        );
        let gid = f.project.insert_layer(0, g, None, false).unwrap();
        let inner = f.project.alloc_id();
        let mut fill = Fill::default();
        fill.sources.insert(Channel::BaseColor, Source::Uniform([0.0, 0.0, 1.0]));
        let l = Layer::new(inner, "Blue", LayerKind::Fill(fill), &[Channel::BaseColor]);
        let inner = f.project.insert_layer(0, l, Some(gid), true).unwrap();
        let fx = f.project.alloc_id();
        let mut l = Layer::new(fx, "Filter", LayerKind::Paint, &[Channel::BaseColor]);
        l.channels.insert(Channel::BaseColor, ChannelBlend { mode: BlendMode::Passthrough, opacity: 1.0 });
        let fx = f.project.insert_layer(0, l, Some(inner), false).unwrap();
        content_fx(&mut f, fx, EffectKind::Filter(Filter::Invert));
        let out = run(&f, None);
        assert!(
            close(out.value(Channel::BaseColor, 5, 5), [1.0, 1.0, 0.0]),
            "the blue fill inside the folder inverted: {:?}",
            out.value(Channel::BaseColor, 5, 5)
        );
    }

    thread_local! {
        /// How many times a texel looked up its place on the surface on this thread
        pub(super) static COORDS_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// How many times a texel worked out how much of it a fill covers on this thread
        pub(super) static COVER_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// Whether the fields of a stack build the masks reading nothing below it one by one on this thread, as the walk
        /// up the stack meets them
        pub(super) static OWN_MASKS_ONE_BY_ONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        /// How many masks the fields of a stack built side by side before the walk up the stack on this thread
        pub(super) static OWN_MASKS_SIDE_BY_SIDE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// What `counter` counts while `fixture` composites, on one thread so the count sees every texel
    fn count_while_compositing(counter: &'static std::thread::LocalKey<std::cell::Cell<usize>>, fixture: &Fixture) -> usize {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        pool.install(|| {
            counter.with(|count| count.set(0));
            run(fixture, None);
            counter.with(std::cell::Cell::get)
        })
    }

    /// How many texels looked up their place on the surface while `fixture` composites
    fn coords_lookups(fixture: &Fixture) -> usize {
        count_while_compositing(&COORDS_LOOKUPS, fixture)
    }

    #[test]
    fn a_repeating_uniform_fill_covers_every_texel_without_looking_up_where_it_is() {
        let mut f = fixture();
        let id = fill_layer(&mut f.project, [1.0, 0.0, 0.0], 0.2);

        assert_eq!(coords_lookups(&f), 0, "a uniform fill that repeats needs no texel's place, as before fills could crop");

        // Not repeating, it crops to its tile, so it has to know where each texel lands
        let Ok(LayerKind::Fill(fill)) = f.project.layer_mut(id).map(|layer| &mut layer.kind) else { panic!("fill layer") };
        fill.sampling.wrap = texturecraft_core::UvWrap::None;

        assert!(coords_lookups(&f) > 0);
    }

    /// How many times a texel worked out a fill's coverage while `fixture` composites
    fn cover_calls(fixture: &Fixture) -> usize {
        count_while_compositing(&COVER_CALLS, fixture)
    }

    #[test]
    fn a_fill_covering_every_texel_is_decided_once_per_tile_not_per_texel() {
        let mut f = fixture();
        let id = fill_layer(&mut f.project, [1.0, 0.0, 0.0], 0.2);

        assert_eq!(cover_calls(&f), 0, "a repeating fill with nothing cropped or culled covers every texel, so no texel asks");
        assert!(close(run(&f, None).value(Channel::BaseColor, 5, 5), [1.0, 0.0, 0.0]));

        // Not repeating, it crops to its tile, so each texel works its coverage out
        let Ok(LayerKind::Fill(fill)) = f.project.layer_mut(id).map(|layer| &mut layer.kind) else { panic!("fill layer") };
        fill.sampling.wrap = texturecraft_core::UvWrap::None;

        assert!(cover_calls(&f) > 0);
    }

    #[test]
    fn retained_filter_buffers_release_after_the_last_tile() {
        for resolution in [128, 512] {
            for record_anchors in [false, true] {
                let mut fixture = fixture();
                fixture.gbuf = UvGBuffer::new(&fixture.mesh, 0, resolution, resolution).unwrap();
                fixture.project.texture_sets[0] = TextureSet::new("Plane", 0, resolution);
                for color in [0.4, 0.2] {
                    let layer = fill_layer(&mut fixture.project, [color; 3], 0.5);
                    let mut mask = Mask::new(MaskBackground::White);
                    for radius in [8.0, 4.0, 2.0] {
                        mask.effects.push(Effect::new(fixture.project.alloc_id(), EffectKind::Filter(Filter::Blur { radius, wrap: false })));
                        if record_anchors && radius != 2.0 {
                            mask.effects.push(Effect::new(fixture.project.alloc_id(), EffectKind::Anchor));
                        }
                    }
                    fixture.project.layer_mut(layer).unwrap().mask = Some(mask);
                }

                let images = ImageStore::default();
                let input = Inputs {
                    project: &fixture.project,
                    ts: 0,
                    mesh: &fixture.mesh,
                    gbuf: &fixture.gbuf,
                    pixels: &fixture.pixels,
                    baked: &fixture.baked,
                    block_scales: fixture.project.texture_sets[0].block_scales(),
                    preview: None,
                    images: &images,
                    graphs: GraphStore::empty(),
                    bounds: fixture.mesh.bounds(),
                };
                let mut output = Composite::new(&fixture.project.texture_sets[0].channel_list(), resolution);
                let mut cache = BelowCache::default();
                cache.ahead = all_tiles(resolution, resolution).into_iter().skip(1).collect();

                composite_tiles_cached(&input, &mut output, &[(0, 0)], Some(&mut cache));
                let retained = cache.held.as_ref().expect("filter fields should be retained while tiles follow");
                let fields = || retained.fields.values().flat_map(|field| std::iter::once(field).chain(field.anchor_stages.iter().map(|(_, stage)| stage)));
                let field_bytes: usize = fields().map(|field| field.data.bytes()).sum();
                let field_count = fields().count();
                let stage_index_bytes: usize =
                    retained.fields.values().map(|field| field.anchor_stages.capacity() * std::mem::size_of::<(usize, Arc<Field>)>()).sum();
                let weak_fields = Arc::downgrade(&retained.fields);
                let expected_fields = if record_anchors { 6 } else { 2 };

                assert_eq!(field_count, expected_fields, "only filter stages needed by anchors remain beside the final mask fields");
                assert_eq!(field_bytes, expected_fields * resolution as usize * resolution as usize * std::mem::size_of::<f32>());
                println!(
                    "resolution: {resolution}, mask layers: 2, anchors: {record_anchors}, fields: {field_count}, buffer capacity: {field_bytes} bytes, stage-index capacity: {stage_index_bytes} bytes"
                );

                cache.ahead.clear();
                composite_tiles_cached(&input, &mut output, &[(1, 0)], Some(&mut cache));

                assert!(weak_fields.upgrade().is_none(), "the last tile must release retained field buffers");

                cache.ahead = all_tiles(resolution, resolution).into_iter().skip(1).collect();
                composite_tiles_cached(&input, &mut output, &[(0, 0)], Some(&mut cache));
                let weak_fields = Arc::downgrade(&cache.held.as_ref().unwrap().fields);
                cache.clear();

                assert!(weak_fields.upgrade().is_none(), "invalidating the cache releases intermediate anchor stages too");

                composite_tiles_cached(&input, &mut output, &[(0, 0)], Some(&mut cache));
                let weak_fields = Arc::downgrade(&cache.held.as_ref().unwrap().fields);
                drop(cache);

                assert!(weak_fields.upgrade().is_none(), "dropping the cache releases a cancelled run's fields");
            }
        }
    }

    #[test]
    fn histogram_samples_spread_over_every_column() {
        assert_eq!(histogram_tiles(1024, 1024), all_tiles(1024, 1024), "small sets are read whole");
        for size in [2048, 4096, 8192] {
            let tiles = histogram_tiles(size, size);
            let columns: std::collections::BTreeSet<u32> = tiles.iter().map(|t| t.0).collect();
            assert!(tiles.len() <= HISTOGRAM_TILES, "{size}: {} tiles", tiles.len());
            assert!(columns.len() as u32 >= size / TILE / 2, "{size}: only {} columns", columns.len());
        }
    }

    #[test]
    fn empty_stack_gives_channel_defaults() {
        let f = fixture();
        let out = run(&f, None);
        assert!(close(out.value(Channel::BaseColor, 10, 10), [0.5; 3]));
        assert!(close(out.value(Channel::Roughness, 10, 10), [0.5; 3]));
        assert!(close(out.value(Channel::Normal, 10, 10), [0.5, 0.5, 1.0]));
    }

    #[test]
    fn fill_layers_blend_with_opacity_and_modes() {
        let mut f = fixture();
        fill_layer(&mut f.project, [1.0, 0.0, 0.0], 0.2);
        let top = fill_layer(&mut f.project, [0.0, 0.0, 1.0], 0.8);
        f.project.layer_mut(top).unwrap().channels.insert(Channel::BaseColor, ChannelBlend { mode: BlendMode::Normal, opacity: 0.25 });
        let out = run(&f, None);
        assert!(close(out.value(Channel::BaseColor, 5, 5), [0.75, 0.0, 0.25]));
        assert!(close(out.value(Channel::Roughness, 5, 5), [0.8; 3]));
        f.project.layer_mut(top).unwrap().channels.insert(Channel::BaseColor, ChannelBlend { mode: BlendMode::Multiply, opacity: 1.0 });
        let out = run(&f, None);
        assert!(close(out.value(Channel::BaseColor, 5, 5), [0.0, 0.0, 0.0]));
    }

    #[test]
    fn a_fill_behind_the_stack_is_nothing_to_the_blends_and_shows_where_nothing_covers() {
        let mut f = fixture();
        f.project.rules = CompositeRules::measured(HeightNormal::Native);
        let lowest = fill_layer(&mut f.project, [0.1, 0.4, 0.7], 0.54);
        let behind = fill_layer(&mut f.project, [0.3; 3], 0.3);
        for (id, mode) in [(lowest, BlendMode::Overlay), (behind, BlendMode::Behind)] {
            f.project.layer_mut(id).unwrap().channels.values_mut().for_each(|b| b.mode = mode);
        }
        let out = run(&f, None);
        assert!(close(out.value(Channel::Roughness, 5, 5), [0.54; 3]), "over nothing the overlay shows its own value");
        assert!(close(out.value(Channel::BaseColor, 5, 5), [0.1, 0.4, 0.7]));
        f.project.layer_mut(lowest).unwrap().channels.values_mut().for_each(|b| b.opacity = 0.25);
        let out = run(&f, None);
        assert!(close(out.value(Channel::Roughness, 5, 5), [0.36; 3]), "a quarter of the overlay over the fill behind");
        f.project.layer_mut(lowest).unwrap().visible = false;
        assert!(close(run(&f, None).value(Channel::Roughness, 5, 5), [0.3; 3]));
    }

    /// Height To Normal reads its layer's Height after the Height's own neighbourhood stages,
    /// whatever order the set lists Normal and Height in.
    #[test]
    fn height_to_normal_reads_the_blurred_height_in_any_channel_order() {
        let normals = |height_first: bool, blurred: bool| {
            let mut f = fixture();
            if height_first {
                let channels = &mut f.project.texture_sets[0].channels;
                let height = channels.iter().position(|(channel, _)| *channel == Channel::Height).unwrap();
                let entry = channels.remove(height);
                channels.insert(0, entry);
            }
            let id = f.project.alloc_id();
            let channels = [Channel::Normal, Channel::Height];
            let mut layer = Layer::new(id, "Paint", LayerKind::Paint, &channels);
            if blurred {
                let mut blur = Effect::new(f.project.alloc_id(), EffectKind::Filter(Filter::Blur { radius: 160.0, wrap: false }));
                blur.off_channels.insert(Channel::Normal);
                layer.content_effects.push(blur);
            }
            layer.content_effects.push(Effect::new(f.project.alloc_id(), EffectKind::Filter(Filter::HeightToNormal(HeightToNormal::LIBRARY))));
            f.project.insert_layer(0, layer, None, false).unwrap();

            // A step in the height: only the blurred step slopes away from the edge
            for y in 0..64 {
                for x in 0..64 {
                    f.pixels.layer_mut(id, Channel::Normal, (64, 64)).set(x, y, &[to_u16(0.5), to_u16(0.5), u16::MAX, u16::MAX]);
                    let height = if x >= 32 { 0.4 } else { 0.0 };
                    f.pixels.layer_mut(id, Channel::Height, (64, 64)).set(x, y, &[to_u16_signed(height), u16::MAX]);
                }
            }
            let out = run(&f, None);
            (24..40).map(|x| out.value(Channel::Normal, x, 20)).collect::<Vec<_>>()
        };

        let (default_order, height_first) = (normals(false, true), normals(true, true));

        assert_eq!(default_order, height_first, "the Normal stage reads the blurred Height in the default order too");
        assert_ne!(height_first, normals(true, false), "the blur changes the normal");
    }

    /// Lighting before a Base Color stage (`lit_prefix`) reads its layer's material after the
    /// material's own neighbourhood stages (a Blur on Metallic, Roughness, Normal and Height),
    /// whatever order the set lists Base Color in.
    #[test]
    fn lighting_before_a_stage_reads_the_blurred_material_in_any_channel_order() {
        use texturecraft_core::StylizedLighting;

        let stylized = Filter::BakedLighting {
            azimuth: 30.0,
            elevation: 50.0,
            light: 1.0,
            ambient: 1.0,
            occlusion: 0.0,
            stylized: Some(Box::new(StylizedLighting::library())),
        };
        let environment = Filter::EnvironmentLighting {
            horizontal: 0.0,
            vertical: 0.0,
            exposure: 0.0,
            height_intensity: 1.0,
            ambient_occlusion: 1.0,
            specular_occlusion: 1.0,
        };
        let lit = |lighting: &Filter, base_color_last: bool, blurred: bool| {
            let mut f = fixture();
            if base_color_last {
                let channels = &mut f.project.texture_sets[0].channels;
                let base_color = channels.iter().position(|(channel, _)| *channel == Channel::BaseColor).unwrap();
                let entry = channels.remove(base_color);
                channels.push(entry);
            }
            let id = f.project.alloc_id();
            let channels = [Channel::BaseColor, Channel::Metallic, Channel::Roughness, Channel::Normal, Channel::Height];
            let mut layer = Layer::new(id, "Paint", LayerKind::Paint, &channels);
            let on = |filter: Filter, only: &[Channel], f: &mut Fixture| {
                let mut effect = Effect::new(f.project.alloc_id(), EffectKind::Filter(filter));
                effect.off_channels = channels.into_iter().filter(|channel| !only.contains(channel)).collect();
                effect
            };
            if blurred {
                layer.content_effects.push(on(Filter::Blur { radius: 160.0, wrap: false }, &channels[1..], &mut f));
            }
            layer.content_effects.push(on(lighting.clone(), &[Channel::BaseColor], &mut f));
            layer.content_effects.push(on(Filter::Blur { radius: 4.0, wrap: false }, &[Channel::BaseColor], &mut f));
            f.project.insert_layer(0, layer, None, false).unwrap();

            // Steps in the material: only the blurred steps change it away from the edge
            for y in 0..64 {
                for x in 0..64 {
                    let right = x >= 32;
                    f.pixels.layer_mut(id, Channel::BaseColor, (64, 64)).set(x, y, &[to_u16(0.6), to_u16(0.45), to_u16(0.3), u16::MAX]);
                    f.pixels.layer_mut(id, Channel::Metallic, (64, 64)).set(x, y, &[to_u16(if right { 1.0 } else { 0.0 }), u16::MAX]);
                    f.pixels.layer_mut(id, Channel::Roughness, (64, 64)).set(x, y, &[to_u16(if right { 0.2 } else { 0.8 }), u16::MAX]);
                    f.pixels.layer_mut(id, Channel::Normal, (64, 64)).set(x, y, &[to_u16(0.5), to_u16(0.5), u16::MAX, u16::MAX]);
                    f.pixels.layer_mut(id, Channel::Height, (64, 64)).set(x, y, &[to_u16_signed(if right { 0.4 } else { 0.0 }), u16::MAX]);
                }
            }
            let out = run(&f, None);
            (24..40).map(|x| out.value(Channel::BaseColor, x, 20)).collect::<Vec<_>>()
        };

        for lighting in [stylized, environment] {
            let base_color_last = lit(&lighting, true, true);
            assert_eq!(lit(&lighting, false, true), base_color_last, "{lighting:?}: the default order reads the blurred material too");
            assert_ne!(base_color_last, lit(&lighting, true, false), "{lighting:?}: the blur changes the lit base color");
        }
    }

    #[test]
    fn paint_layers_unpremultiply_and_preview_and_masks() {
        let mut f = fixture();
        let id = f.project.alloc_id();
        let l = Layer::new(id, "Paint", LayerKind::Paint, &[Channel::BaseColor]);
        f.project.insert_layer(0, l, None, false).unwrap();

        // Half-covered red texel has premultiplied color and 0.5 coverage
        let img = f.pixels.layer_mut(id, Channel::BaseColor, (64, 64));
        img.set(3, 3, &[to_u16(0.5), 0, 0, to_u16(0.5)]);
        let out = run(&f, None);

        assert!(close(out.value(Channel::BaseColor, 3, 3), [0.75, 0.25, 0.25]));
        assert!(close(out.value(Channel::BaseColor, 4, 3), [0.5; 3]));

        // A live stroke paints blue at full alpha on texel (4, 3)
        let mut alpha = TileImage::new(64, 64, 1);
        alpha.set(4, 3, &[to_u16(1.0)]);
        let preview = StrokePreview {
            target: PaintTarget::Layer(id),
            alpha,
            opacity: 1.0,
            erase: false,
            values: [(Channel::BaseColor, [0.0, 0.0, 1.0])].into_iter().collect(),
            mask_gray: MaskGray::Value(1.0),
            stencil: None,
            carried: BTreeMap::new(),
            carried_alpha: BTreeMap::new(),
            carried_mask: None,
        };
        let out = run(&f, Some(&preview));

        assert!(close(out.value(Channel::BaseColor, 4, 3), [0.0, 0.0, 1.0]));

        // A black mask hides the layer
        f.project.layer_mut(id).unwrap().mask = Some(Mask::new(MaskBackground::Black));
        let out = run(&f, None);

        assert!(close(out.value(Channel::BaseColor, 3, 3), [0.5; 3]));
    }

    /// A live erase previews the channels its commit erases: the listed ones, or every painted one.
    #[test]
    fn a_live_erase_previews_only_the_channels_it_erases() {
        let mut f = fixture();
        let id = f.project.alloc_id();
        f.project.insert_layer(0, Layer::new(id, "Paint", LayerKind::Paint, &[Channel::BaseColor, Channel::Height]), None, false).unwrap();
        f.pixels.layer_mut(id, Channel::BaseColor, (64, 64)).set(4, 3, &[to_u16(0.8), 0, 0, to_u16(1.0)]);
        f.pixels.layer_mut(id, Channel::Height, (64, 64)).set(4, 3, &[to_u16_signed(0.6), to_u16(1.0)]);
        let mut alpha = TileImage::new(64, 64, 1);
        alpha.set(4, 3, &[to_u16(1.0)]);
        let erase = |values: BTreeMap<Channel, [f32; 3]>| StrokePreview {
            target: PaintTarget::Layer(id),
            alpha: alpha.clone(),
            opacity: 1.0,
            erase: true,
            values,
            mask_gray: MaskGray::Value(1.0),
            stencil: None,
            carried: BTreeMap::new(),
            carried_alpha: BTreeMap::new(),
            carried_mask: None,
        };
        let before = run(&f, None);

        let height_only = run(&f, Some(&erase(BTreeMap::from([(Channel::Height, [0.0; 3])]))));
        let every_channel = run(&f, Some(&erase(BTreeMap::new())));

        let (color, height) = (before.value(Channel::BaseColor, 4, 3), before.value(Channel::Height, 4, 3));

        assert!(close(height_only.value(Channel::BaseColor, 4, 3), color), "an unlisted channel keeps its paint");
        assert!(!close(height_only.value(Channel::Height, 4, 3), height), "a listed channel is erased");
        assert!(!close(every_channel.value(Channel::BaseColor, 4, 3), color), "with none listed every painted channel is erased");
    }

    #[test]
    fn mask_effects_and_procedural_fills_stay_in_range() {
        let mut f = fixture();
        let id = fill_layer(&mut f.project, [1.0, 1.0, 1.0], 1.0);
        let eid = f.project.alloc_id();
        let mut mask = Mask::new(MaskBackground::Black);
        let pattern = Procedural::new(ProceduralKind::Checker);
        mask.effects.push(Effect::new(
            eid,
            EffectKind::Fill {
                source: Source::Procedural { pattern, low: [0.0; 3], high: [1.0; 3], ramp: Vec::new() },
                projection: Projection::default(),
                sampling: Default::default(),
            },
        ));
        f.project.layer_mut(id).unwrap().mask = Some(mask);
        let out = run(&f, None);
        let vals: Vec<f32> = (0..64).map(|x| out.value(Channel::BaseColor, x, 20)[0]).collect();

        assert!(vals.iter().any(|v| *v > 0.99) && vals.iter().any(|v| *v < 0.51), "{vals:?}");
    }

    fn assert_sparse_mask_matches_image(fixture: &Fixture, layer: LayerId, texels: &[(u32, u32)]) -> Option<Vec<f32>> {
        let images = ImageStore::default();
        let inputs = Inputs {
            project: &fixture.project,
            ts: 0,
            mesh: &fixture.mesh,
            gbuf: &fixture.gbuf,
            pixels: &fixture.pixels,
            baked: &fixture.baked,
            block_scales: fixture.project.texture_sets[0].block_scales(),
            preview: None,
            images: &images,
            graphs: crate::GraphStore::empty(),
            bounds: fixture.mesh.bounds(),
        };
        let sparse = mask_at(&inputs, layer, texels);
        let image = mask_image(&inputs, layer, fixture.gbuf.width);
        assert_eq!(sparse.is_some(), image.is_some());
        let values = sparse?;
        let image = image?;
        assert_eq!(values.len(), texels.len());

        for (&(x, y), &value) in texels.iter().zip(&values) {
            let expected =
                if x < fixture.gbuf.width && y < fixture.gbuf.height { f32::from(image[(y * fixture.gbuf.width + x) as usize]) / 255.0 } else { 0.0 };
            assert!((value - expected).abs() <= 0.5 / 255.0 + 1e-6, "({x}, {y}): {value} vs {expected}");
        }
        Some(values)
    }

    #[test]
    fn mask_at_reads_the_same_values_as_the_mask_image() {
        let mut fixture = fixture();
        fixture.gbuf = UvGBuffer::new(&fixture.mesh, 0, 128, 128).unwrap();
        fixture.project.texture_sets[0].resolution = 128;
        fixture.gbuf.tri[30 * 128 + 90] = NO_TRI;
        let layer = fill_layer(&mut fixture.project, [1.0; 3], 1.0);
        let maskless = fill_layer(&mut fixture.project, [1.0; 3], 1.0);
        let effect = fixture.project.alloc_id();
        let mut mask = Mask::new(MaskBackground::Black);
        let pattern = Procedural::new(ProceduralKind::Checker);
        mask.effects.push(Effect::new(
            effect,
            EffectKind::Fill {
                source: Source::Procedural { pattern, low: [0.0; 3], high: [1.0; 3], ramp: Vec::new() },
                projection: Projection::default(),
                sampling: Default::default(),
            },
        ));
        fixture.project.layer_mut(layer).unwrap().mask = Some(mask);

        // Cross tile boundaries and include duplicates, a UV hole and invalid coordinates
        let texels = [(0, 0), (0, 40), (63, 63), (64, 64), (127, 127), (0, 40), (90, 30), (128, 0), (0, 128), (u32::MAX, u32::MAX)];
        let values = assert_sparse_mask_matches_image(&fixture, layer, &texels).unwrap();

        assert!(values.iter().any(|value| *value > 0.99) && values.iter().take(6).any(|value| *value < 0.01));
        assert_eq!(&values[6..], &[0.0; 4]);
        assert_eq!(assert_sparse_mask_matches_image(&fixture, layer, &[]), Some(Vec::new()));
        assert!(assert_sparse_mask_matches_image(&fixture, maskless, &texels).is_none());

        let missing = fixture.project.alloc_id();
        assert!(assert_sparse_mask_matches_image(&fixture, missing, &texels).is_none());

        fixture.project.layer_mut(layer).unwrap().mask.as_mut().unwrap().enabled = false;

        assert!(assert_sparse_mask_matches_image(&fixture, layer, &texels).is_none());
    }

    #[test]
    fn mask_image_resamples_a_non_square_atlas() {
        let mut fixture = fixture();
        fixture.gbuf = UvGBuffer::new(&fixture.mesh, 0, 128, 64).unwrap();
        fixture.project.texture_sets[0].resolution = 128;
        let layer = fill_layer(&mut fixture.project, [1.0; 3], 1.0);
        let effect = fixture.project.alloc_id();
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects.push(Effect::new(
            effect,
            EffectKind::Fill {
                source: Source::Procedural { pattern: Procedural::new(ProceduralKind::Checker), low: [0.0; 3], high: [1.0; 3], ramp: Vec::new() },
                projection: Projection::default(),
                sampling: Default::default(),
            },
        ));
        fixture.project.layer_mut(layer).unwrap().mask = Some(mask);
        let images = ImageStore::default();
        let inputs = Inputs {
            project: &fixture.project,
            ts: 0,
            mesh: &fixture.mesh,
            gbuf: &fixture.gbuf,
            pixels: &fixture.pixels,
            baked: &fixture.baked,
            block_scales: fixture.project.texture_sets[0].block_scales(),
            preview: None,
            images: &images,
            graphs: GraphStore::empty(),
            bounds: fixture.mesh.bounds(),
        };
        let sampled_texels: Vec<_> = (0..64).flat_map(|y| (0..64).map(move |x| (x * 2, y))).collect();

        let preview = mask_image(&inputs, layer, 64).unwrap();
        let sparse = mask_at(&inputs, layer, &sampled_texels).unwrap();
        let atlas = mask_texels(&inputs, layer).unwrap();

        assert_eq!(preview.len(), 64 * 64);
        assert_eq!(atlas.len(), 128 * 64);
        assert!(preview.contains(&0));
        assert!(preview.contains(&255));

        for ((&preview_value, &sparse_value), &(x, y)) in preview.iter().zip(&sparse).zip(&sampled_texels) {
            assert!((f32::from(preview_value) / 255.0 - sparse_value).abs() <= 0.5 / 255.0 + 1e-6);
            assert!((atlas[(y * 128 + x) as usize] - sparse_value).abs() <= 1e-6);
        }
    }

    #[test]
    fn mask_at_ignores_out_of_range_texels_before_resampling_paint() {
        let mut fixture = fixture();
        let layer = fill_layer(&mut fixture.project, [1.0; 3], 1.0);
        let paint = fixture.project.alloc_id();
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects.push(Effect::new(paint, EffectKind::Paint));
        fixture.project.layer_mut(layer).unwrap().mask = Some(mask);
        fixture.pixels.mask_mut(paint, (32, 32)).set(4, 5, &[u16::MAX; 2]);

        let texels = [(8, 10), (u32::MAX, 0), (0, u32::MAX), (u32::MAX, u32::MAX), (64, 0), (0, 64)];
        let values = assert_sparse_mask_matches_image(&fixture, layer, &texels).unwrap();
        assert!(values[0] > 0.5, "valid texels still read resampled paint");
        assert_eq!(&values[1..], &[0.0; 5]);
        assert_eq!(assert_sparse_mask_matches_image(&fixture, layer, &texels[1..]), Some(vec![0.0; 5]));
    }

    #[test]
    fn mask_at_preserves_anchors_and_neighbourhood_filters_across_tiles() {
        let mut fixture = fixture();
        fixture.gbuf = UvGBuffer::new(&fixture.mesh, 0, 128, 128).unwrap();
        fixture.project.texture_sets[0].resolution = 128;
        let lower = fill_layer(&mut fixture.project, [0.0; 3], 1.0);
        let LayerKind::Fill(fill) = &mut fixture.project.layer_mut(lower).unwrap().kind else { panic!("expected a fill layer") };

        fill.sources.insert(
            Channel::BaseColor,
            Source::Procedural { pattern: Procedural::new(ProceduralKind::Checker), low: [0.0; 3], high: [1.0; 3], ramp: Vec::new() },
        );
        let anchor = content_fx(&mut fixture, lower, EffectKind::Anchor);
        let upper = fill_layer(&mut fixture.project, [1.0; 3], 1.0);
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects.push(Effect::new(
            fixture.project.alloc_id(),
            EffectKind::Fill {
                source: Source::Anchor { anchor, channel: Channel::BaseColor, ramp: Vec::new() },
                projection: Projection::default(),
                sampling: Default::default(),
            },
        ));
        fixture.project.layer_mut(upper).unwrap().mask = Some(mask.clone());
        let texels: Vec<_> = (0..128).map(|x| (x, 63)).collect();
        let original = assert_sparse_mask_matches_image(&fixture, upper, &texels).unwrap();

        assert!(original.iter().any(|value| *value > 0.99) && original.iter().any(|value| *value < 0.01), "the anchor supplies the checker");

        for filter in [Filter::Blur { radius: 64.0, wrap: false }, Filter::DirectionalWarp { intensity: 256.0, angle: 90.0, scale: 4.0, seed: 3, divider: 1 }] {
            let mut filtered = mask.clone();
            filtered.effects.push(Effect::new(fixture.project.alloc_id(), EffectKind::Filter(filter)));
            fixture.project.layer_mut(upper).unwrap().mask = Some(filtered);
            let values = assert_sparse_mask_matches_image(&fixture, upper, &texels).unwrap();

            assert!(values.iter().zip(&original).any(|(value, original)| (value - original).abs() > 0.1), "the filter changes the anchor values");
        }
    }

    #[test]
    fn a_mask_runs_every_neighbourhood_filter_in_order() {
        let mut fixture = fixture();
        fixture.gbuf = UvGBuffer::new(&fixture.mesh, 0, 128, 128).unwrap();
        fixture.project.texture_sets[0].resolution = 128;
        let layer = fill_layer(&mut fixture.project, [1.0; 3], 1.0);
        let checker = Source::Procedural { pattern: Procedural::new(ProceduralKind::Checker), low: [0.0; 3], high: [1.0; 3], ramp: Vec::new() };
        let warp = Filter::DirectionalWarp { intensity: 256.0, angle: 90.0, scale: 4.0, seed: 3, divider: 1 };
        let texels: Vec<_> = (0..128).map(|x| (x, 63)).collect();
        let mut masked = |filters: &[Filter]| {
            let mut mask = Mask::new(MaskBackground::Black);
            mask.effects.push(Effect::new(
                fixture.project.alloc_id(),
                EffectKind::Fill { source: checker.clone(), projection: Projection::default(), sampling: Default::default() },
            ));
            for filter in filters {
                mask.effects.push(Effect::new(fixture.project.alloc_id(), EffectKind::Filter(filter.clone())));
            }
            fixture.project.layer_mut(layer).unwrap().mask = Some(mask);
            assert_sparse_mask_matches_image(&fixture, layer, &texels).unwrap()
        };

        let warped = masked(std::slice::from_ref(&warp));
        let blurred_then_warped = masked(&[Filter::Blur { radius: 64.0, wrap: false }, warp]);
        assert!(blurred_then_warped.iter().zip(&warped).any(|(chained, single)| (chained - single).abs() > 0.1), "the blur under the warp still runs");
        assert!(blurred_then_warped.iter().any(|value| *value > 0.05 && *value < 0.95), "the blur softens the checker before the warp moves it");
    }

    #[test]
    fn a_content_stack_runs_every_neighbourhood_filter_in_order() {
        let mut fixture = fixture();
        let layer = fill_layer(&mut fixture.project, [0.0; 3], 1.0);
        let LayerKind::Fill(fill) = &mut fixture.project.layer_mut(layer).unwrap().kind else { panic!("expected a fill layer") };

        fill.sources.insert(
            Channel::BaseColor,
            Source::Procedural { pattern: Procedural::new(ProceduralKind::Checker), low: [0.0; 3], high: [1.0; 3], ramp: Vec::new() },
        );
        let warp = Filter::DirectionalWarp { intensity: 256.0, angle: 90.0, scale: 4.0, seed: 3, divider: 1 };
        let warp_effect = content_fx(&mut fixture, layer, EffectKind::Filter(warp));
        let row = |fixture: &Fixture| -> Vec<f32> {
            let composite = run(fixture, None);
            (0..64).map(|x| composite.value(Channel::BaseColor, x, 20)[0]).collect()
        };
        let warped = row(&fixture);

        content_fx(&mut fixture, layer, EffectKind::Filter(Filter::Blur { radius: 64.0, wrap: false }));
        let effects = &mut fixture.project.layer_mut(layer).unwrap().content_effects;
        let warp_index = effects.iter().position(|effect| effect.id == warp_effect).unwrap();
        let warp_on_top = effects.remove(warp_index);
        effects.push(warp_on_top);
        let blurred_then_warped = row(&fixture);
        assert!(blurred_then_warped.iter().zip(&warped).any(|(chained, single)| (chained - single).abs() > 0.1), "the blur under the warp still runs");
    }

    #[test]
    fn disabled_content_filters_leave_their_channel_unchanged() {
        let mut fixture = fixture();
        let layer = fill_layer(&mut fixture.project, [0.0; 3], 0.2);
        let LayerKind::Fill(fill) = &mut fixture.project.layer_mut(layer).unwrap().kind else { panic!("expected a fill layer") };
        let checker = Source::Procedural { pattern: Procedural::new(ProceduralKind::Checker), low: [0.1; 3], high: [0.8; 3], ramp: Vec::new() };
        fill.sources.insert(Channel::BaseColor, checker.clone());
        fill.sources.insert(Channel::Roughness, checker);
        let unfiltered = run(&fixture, None);

        for filter in [Filter::Blur { radius: 256.0, wrap: false }, Filter::Invert] {
            let effect_id = content_fx(&mut fixture, layer, EffectKind::Filter(filter));
            let filtered = run(&fixture, None);
            fixture.project.effect_mut(effect_id).unwrap().channel_blends.insert(Channel::Roughness, ChannelBlend { mode: BlendMode::Disable, opacity: 1.0 });
            let disabled = run(&fixture, None);

            assert!(filtered.channels[&Channel::Roughness] != unfiltered.channels[&Channel::Roughness], "the filter changes Roughness");
            assert!(disabled.channels[&Channel::Roughness] == unfiltered.channels[&Channel::Roughness], "Disable bypasses the filter");
            assert!(disabled.channels[&Channel::BaseColor] == filtered.channels[&Channel::BaseColor], "the other channel stays filtered");

            fixture.project.layer_mut(layer).unwrap().content_effects.clear();
        }
    }

    #[test]
    fn compare_mask_on_empty_paint_reads_its_own_position_in_the_stack() {
        let mut fixture = fixture();
        fill_layer(&mut fixture.project, [0.0; 3], 0.8);
        let paint_id = fixture.project.alloc_id();
        let compare_id = fixture.project.alloc_id();
        let mut paint = Layer::new(paint_id, "Empty paint", LayerKind::Paint, &Channel::DEFAULT_SET);
        let mut mask = Mask::new(MaskBackground::White);
        mask.effects.push(Effect::new(
            compare_id,
            EffectKind::Compare {
                op: CompareOp::GreaterThan,
                value: 0.7,
                tolerance: 0.0,
                left: CompareSource::LayersBelow,
                right: CompareSource::Constant,
                channel: Channel::Roughness,
                hardness: 1.0,
            },
        ));
        paint.mask = Some(mask);
        fixture.project.insert_layer(0, paint, None, false).unwrap();
        fill_layer(&mut fixture.project, [1.0; 3], 0.2);

        let images = ImageStore::default();
        let inputs = inputs(&fixture, &images, None);
        let sampled_mask = mask_at(&inputs, paint_id, &[(32, 32)]).unwrap();
        let [below, _] = compare_histograms(&inputs, compare_id, 4).unwrap();

        assert!(sampled_mask[0] > 0.99 && below[3] > 0 && below[..3] == [0; 3], "mask {sampled_mask:?}, histogram {below:?}");
    }

    /// A 256² set whose curvature map has a one-texel ridge in column `ridge_x` (flat elsewhere), and a white fill layer to mask.
    fn ridge_fixture(ridge_x: usize) -> (Fixture, LayerId) {
        let mut fixture = fixture();
        fixture.gbuf = UvGBuffer::new(&fixture.mesh, 0, 256, 256).unwrap();
        fixture.project.texture_sets[0].resolution = 256;
        let ridge: Vec<f32> = (0..256 * 256).map(|texel| if texel % 256 == ridge_x { 1.0 } else { 0.5 }).collect();
        fixture.baked = BakedMaps { resolution: 256, maps: [(BakedMap::Curvature, Arc::new(ridge.into()))].into() };
        let layer = fill_layer(&mut fixture.project, [1.0; 3], 1.0);
        (fixture, layer)
    }

    /// `layer`'s mask made of `effects` (bottom first) on black, read along row 128 over `xs`.
    fn mask_row(fixture: &mut Fixture, layer: LayerId, effects: Vec<Effect>, xs: std::ops::Range<u32>) -> Vec<f32> {
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects = effects;
        fixture.project.layer_mut(layer).unwrap().mask = Some(mask);
        let images = Default::default();
        let inputs = Inputs {
            project: &fixture.project,
            ts: 0,
            mesh: &fixture.mesh,
            gbuf: &fixture.gbuf,
            pixels: &fixture.pixels,
            baked: &fixture.baked,
            block_scales: BlockScales::default(),
            preview: None,
            images: &images,
            graphs: GraphStore::empty(),
            bounds: fixture.mesh.bounds(),
        };
        mask_at(&inputs, layer, &xs.map(|x| (x, 128)).collect::<Vec<_>>()).unwrap()
    }

    /// A generator effect of `fixture`'s project.
    fn generator_effect(fixture: &mut Fixture, generator: Generator) -> Effect {
        Effect::new(fixture.project.alloc_id(), EffectKind::Generator(generator))
    }

    /// An edge wear generator that marks exactly the curvature ridge (the map as baked, a hard step).
    fn ridge_generator() -> Generator {
        Generator { level: 0.5, softness: 0.01, noise_amount: 0.0, detail: None, wear: None, ..Generator::new(GeneratorKind::EdgeWear) }
    }

    #[test]
    fn larger_curvature_detail_sizes_reach_further_from_an_edge() {
        let (mut fixture, layer) = ridge_fixture(128);
        let mut row_with = |weights: [f32; 7]| {
            let detail = CurvatureDetail { mode: CurvatureMode::Edges, weights };
            let generator = Generator { level: 0.5, softness: 0.5, noise_amount: 0.0, detail: Some(detail), ..Generator::new(GeneratorKind::Curvature) };
            let effect = generator_effect(&mut fixture, generator);
            mask_row(&mut fixture, layer, vec![effect], 120..137)
        };

        // The sampled ridge is index 8; five texels to its left is index 3
        let (ridge, five_texels_away) = (8, 3);
        let finest = row_with([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let largest = row_with([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        assert!(finest[ridge] > 0.99 && finest[five_texels_away] < 0.01, "the map itself marks only the ridge: {finest:?}");
        assert!(largest[ridge] > 0.99 && largest[five_texels_away] > 0.5, "the largest size reaches texels away from it: {largest:?}");
    }

    #[test]
    fn a_replaced_curvature_input_is_read_at_its_own_size_only() {
        let (mut fixture, layer) = ridge_fixture(128);
        let detail = CurvatureDetail { mode: CurvatureMode::Edges, weights: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] };
        let mut generator = Generator { level: 0.5, softness: 0.5, noise_amount: 0.0, detail: Some(detail), ..Generator::new(GeneratorKind::Curvature) };
        generator.inputs.insert(BakedMap::Curvature, Source::Uniform([0.5; 3]));
        let effect = generator_effect(&mut fixture, generator);
        let row = mask_row(&mut fixture, layer, vec![effect], 120..137);

        // The largest size alone would mark the ridge and texels around it; the flat input marks nothing
        assert!(row.iter().all(|value| *value < 0.01), "the detail sizes of the mesh map are not read: {row:?}");
    }

    #[test]
    fn generator_blur_softens_only_the_generator_not_the_stack_below() {
        let (mut fixture, layer) = ridge_fixture(100);
        let mut row_with = |blur: f32| {
            let checker = Source::Procedural { pattern: Procedural::new(ProceduralKind::Checker), low: [0.0; 3], high: [1.0; 3], ramp: Vec::new() };
            let below =
                Effect::new(fixture.project.alloc_id(), EffectKind::Fill { source: checker, projection: Projection::default(), sampling: Default::default() });
            let mut generator = ridge_generator();
            generator.global.blur = blur;
            let mut lighten = generator_effect(&mut fixture, generator);
            lighten.blend = BlendMode::Lighten;
            mask_row(&mut fixture, layer, vec![below, lighten], 40..111)
        };

        // The sampled row crosses a checker edge; indices below 30 are outside the blur
        let (ridge, five_texels_away, far) = (60, 55, 0..30);
        let sharp = row_with(0.0);
        let blurred = row_with(1.0);

        assert!(sharp[ridge] > 0.99 && sharp[five_texels_away] < 0.01, "unblurred, the ridge is one texel: {sharp:?}");
        assert!(blurred[ridge] < 0.99 && blurred[ridge] > blurred[five_texels_away], "the blur spreads the ridge: {blurred:?}");
        assert!(blurred[five_texels_away] > 0.01, "and reaches texels away from it: {blurred:?}");

        for texel in far {
            assert_eq!(blurred[texel], sharp[texel], "the checker below keeps its hard edges at texel {texel}");
        }
    }

    #[test]
    fn a_lower_generator_resolution_spreads_a_ridge_over_its_cell() {
        let (mut fixture, layer) = ridge_fixture(100);
        let mut row_with = |factor: i8| {
            let mut generator = ridge_generator();
            generator.resolution.factor = factor;
            let effect = generator_effect(&mut fixture, generator);
            mask_row(&mut fixture, layer, vec![effect], 80..121)
        };

        // At one eighth resolution, each cell spans eight texels
        let (ridge, beside, far) = (20, 18, 0);
        let full = row_with(0);
        let eighth = row_with(-3);
        assert!(full[ridge] > 0.99 && full[beside] < 0.01, "at full resolution the ridge is one texel: {full:?}");
        assert!(eighth[ridge] < 0.5 && eighth[beside] > 0.01, "an eighth of the resolution averages it over its cell: {eighth:?}");
        assert!(eighth[far] < 0.01, "texels a few cells away stay black: {eighth:?}");
    }

    #[test]
    fn every_caller_lists_the_same_generator_stages_whatever_resolution_it_passes() {
        let custom = OutputResolution { mode: ResolutionMode::Custom, custom: 1024, factor: 0 };
        let effects = [Effect::new(LayerId(1), EffectKind::Generator(Generator { resolution: custom, ..Generator::new(GeneratorKind::Dirt) }))];

        // Tile and whole-set resolutions must select the same generator stage
        let at_tile: Vec<usize> = neighbourhood_filters(&effects, 1024, None).map(|stage| stage.0).collect();
        let at_set_width: Vec<usize> = neighbourhood_filters(&effects, 2048, None).map(|stage| stage.0).collect();
        assert_eq!(at_tile, at_set_width);
        assert_eq!(at_tile, [0], "a custom resolution can be coarser than some UV tile, so it is a stage");
    }

    #[test]
    fn a_generator_input_replaced_by_a_value_is_read_instead_of_the_mesh_map() {
        let mut fixture = fixture();
        fixture.baked = BakedMaps { resolution: 64, maps: [(BakedMap::AmbientOcclusion, Arc::new(vec![1.0; 64 * 64].into()))].into() };
        let layer = fill_layer(&mut fixture.project, [1.0; 3], 1.0);
        let value_with = |fixture: &mut Fixture, input: Option<f32>| -> f32 {
            let mut generator = Generator { level: 0.5, softness: 0.1, noise_amount: 0.0, wear: None, ..Generator::new(GeneratorKind::Dirt) };
            if let Some(value) = input {
                generator.inputs.insert(BakedMap::AmbientOcclusion, Source::Uniform([value; 3]));
            }
            let mut mask = Mask::new(MaskBackground::Black);
            mask.effects.push(Effect::new(fixture.project.alloc_id(), EffectKind::Generator(generator)));
            fixture.project.layer_mut(layer).unwrap().mask = Some(mask);
            run(fixture, None).value(Channel::BaseColor, 20, 20)[0]
        };

        // Dark occlusion reveals dirt while the baked white map stays clear
        let (baked, black) = (value_with(&mut fixture, None), value_with(&mut fixture, Some(0.0)));
        assert!(black > 0.99 && baked < black - 0.2, "baked {baked}, black input {black}");
    }

    #[test]
    fn a_generator_input_image_reads_plain_bilinear_as_saved_projects_did() {
        // Every fourth column white: a texel centre reads between two black columns, a mip level a quarter gray
        const SIZE: u32 = 256;
        let striped = (0..SIZE * SIZE).map(|i| if (i % SIZE).is_multiple_of(4) { [1.0; 4] } else { [0.0, 0.0, 0.0, 1.0] }).collect();
        let images: ImageStore = [("ao".to_string(), Arc::new(crate::store::ImageRes::new(SIZE, SIZE, striped, false)))].into_iter().collect();
        let mut generator = Generator::new(GeneratorKind::Dirt);
        generator.inputs.insert(BakedMap::AmbientOcclusion, Source::image("ao"));
        let fixture = fixture();
        let inp = inputs(&fixture, &images, None);
        let projectors = ProjectorDepthCache::default();
        let inp = EvaluationInputs::new(&inp, &projectors);

        let read = Texel::new(&inp, 20, 20, 0, 0.0).generator_input(&generator, BakedMap::AmbientOcclusion);

        assert_eq!(read, Some(0.0));
    }

    #[test]
    fn curvature_detail_noise_keeps_flat_areas_neutral() {
        let mut fixture = fixture();
        fixture.baked = BakedMaps { resolution: 64, maps: [(BakedMap::Curvature, Arc::new(vec![0.5; 64 * 64].into()))].into() };
        let layer = fill_layer(&mut fixture.project, [1.0; 3], 1.0);
        let texels: Vec<_> = (0..64).map(|x| (x, 32)).collect();

        for kind in [GeneratorKind::Curvature, GeneratorKind::EdgeWear] {
            for mode in CurvatureMode::ALL {
                let detail = CurvatureDetail { mode, weights: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] };
                let generator =
                    Generator { level: 0.5, softness: 0.5, noise_amount: 2.0, detail: Some(detail), wear: None, section: None, ..Generator::new(kind) };
                let mut mask = Mask::new(MaskBackground::Black);
                mask.effects.push(Effect::new(fixture.project.alloc_id(), EffectKind::Generator(generator)));
                fixture.project.layer_mut(layer).unwrap().mask = Some(mask);

                let values = assert_sparse_mask_matches_image(&fixture, layer, &texels).unwrap();
                let expected = if mode == CurvatureMode::Raw { 0.5 } else { 0.0 };
                assert!(values.iter().all(|value| (value - expected).abs() < 0.001), "{kind:?} {mode:?} paints noise on flat curvature: {values:?}");
            }
        }
    }

    #[test]
    fn color_selection_picks_from_the_baked_map_it_names() {
        let mut fixture = fixture();
        // curvature flat (0.5) on the left half, a ridge on the right; the ID map black everywhere
        let curvature: Vec<f32> = (0..64 * 64).map(|i| if i % 64 < 32 { 0.5 } else { 0.8 }).collect();
        fixture.baked = BakedMaps {
            resolution: 64,
            maps: [(BakedMap::Curvature, Arc::new(curvature.into())), (BakedMap::Id, Arc::new(vec![0.0; 64 * 64 * 3].into()))].into(),
        };
        let layer = fill_layer(&mut fixture.project, [1.0; 3], 1.0);
        let texels = [(8, 32), (48, 32)];
        for (map, expected) in [(BakedMap::Curvature, [1.0, 0.0]), (BakedMap::Id, [0.0, 0.0])] {
            let mut mask = Mask::new(MaskBackground::Black);
            mask.effects.push(Effect::new(
                fixture.project.alloc_id(),
                EffectKind::ColorSelection(texturecraft_core::ColorSelection { map, ..texturecraft_core::ColorSelection::new(vec![[0.5; 3]], 0.0) }),
            ));
            fixture.project.layer_mut(layer).unwrap().mask = Some(mask);
            let values = assert_sparse_mask_matches_image(&fixture, layer, &texels).unwrap();
            assert!(values.iter().zip(expected).all(|(v, e)| (v - e).abs() < 0.001), "{map:?}: {values:?}");
        }
    }

    #[test]
    fn raw_curvature_reads_mid_gray_without_a_curvature_map() {
        let mut fixture = fixture();
        let layer = fill_layer(&mut fixture.project, [1.0; 3], 1.0);
        let detail = CurvatureDetail { mode: CurvatureMode::Raw, ..CurvatureDetail::default() };
        let generator = Generator { level: 0.5, softness: 0.5, noise_amount: 0.0, detail: Some(detail), ..Generator::new(GeneratorKind::Curvature) };
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects.push(Effect::new(fixture.project.alloc_id(), EffectKind::Generator(generator)));
        fixture.project.layer_mut(layer).unwrap().mask = Some(mask);

        let values = assert_sparse_mask_matches_image(&fixture, layer, &[(32, 32)]).unwrap();
        assert!(values.iter().all(|value| (value - 0.5).abs() < 0.01), "flat curvature is mid gray in raw mode, not black: {values:?}");
    }

    #[test]
    fn stack_reads_neighbours_sees_blurs_in_masks_and_content() {
        let mut f = fixture();
        let id = fill_layer(&mut f.project, [1.0; 3], 1.0);

        assert!(!stack_reads_neighbours(&f.project, 0));

        let mut mask = Mask::new(MaskBackground::White);
        let eid = f.project.alloc_id();
        mask.effects.push(Effect::new(eid, EffectKind::Filter(Filter::Blur { radius: 8.0, wrap: false })));
        f.project.layer_mut(id).unwrap().mask = Some(mask);

        assert!(stack_reads_neighbours(&f.project, 0));

        f.project.layer_mut(id).unwrap().mask = None;

        assert!(!stack_reads_neighbours(&f.project, 0));

        content_fx(&mut f, id, EffectKind::Filter(Filter::Mosaic { size: 8.0, alpha: true }));

        assert!(stack_reads_neighbours(&f.project, 0));
    }

    #[test]
    fn blur_filter_softens_mask_edges() {
        let mut f = fixture();
        let id = fill_layer(&mut f.project, [1.0, 1.0, 1.0], 1.0);
        let mut mask = Mask::new(MaskBackground::Black);
        let pattern = Procedural::new(ProceduralKind::Checker);
        let (e1, e2) = (f.project.alloc_id(), f.project.alloc_id());
        mask.effects.push(Effect::new(
            e1,
            EffectKind::Fill {
                source: Source::Procedural { pattern, low: [0.0; 3], high: [1.0; 3], ramp: Vec::new() },
                projection: Projection::default(),
                sampling: Default::default(),
            },
        ));
        f.project.layer_mut(id).unwrap().mask = Some(mask.clone());
        let hard: Vec<f32> = (0..64).map(|x| run(&f, None).value(Channel::BaseColor, x, 20)[0]).collect();
        mask.effects.push(Effect::new(e2, EffectKind::Filter(Filter::Blur { radius: 64.0, wrap: false })));
        f.project.layer_mut(id).unwrap().mask = Some(mask);
        let soft_img = run(&f, None);
        let soft: Vec<f32> = (0..64).map(|x| soft_img.value(Channel::BaseColor, x, 20)[0]).collect();
        let mids = |v: &[f32]| v.iter().filter(|x| **x > 0.55 && **x < 0.95).count();

        assert!(
            mids(&soft) > mids(&hard) + 4,
            "hard {hard:?}
soft {soft:?}"
        );
    }

    /// A fill of `values` (channel, value, mode, opacity) at the top of the stack, or of folder `parent`.
    fn rule_fill(f: &mut Fixture, values: &[(Channel, f32, BlendMode, f32)], parent: Option<LayerId>) -> LayerId {
        let id = f.project.alloc_id();
        let mut fill = Fill::default();
        for (c, v, ..) in values {
            fill.sources.insert(*c, Source::Uniform([*v; 3]));
        }
        let mut l = Layer::new(id, "F", LayerKind::Fill(fill), &[]);
        for (c, _, mode, opacity) in values {
            l.channels.insert(*c, ChannelBlend { mode: *mode, opacity: *opacity });
        }
        f.project.insert_layer(0, l, parent, parent.is_some()).unwrap()
    }

    /// Roughness and height at one texel under TextureCraft's own and the measured rules.
    fn both_rules(f: &mut Fixture) -> [(f32, f32); 2] {
        let mut out = [(0.0, 0.0); 2];
        for (slot, rules) in out.iter_mut().zip([CompositeRules::default(), CompositeRules::measured(HeightNormal::Backward)]) {
            f.project.rules = rules;
            let c = run(f, None);
            *slot = (c.value(Channel::Roughness, 10, 10)[0], c.value(Channel::Height, 10, 10)[0]);
        }
        f.project.rules = CompositeRules::default();
        out
    }

    fn near(a: f32, b: f32) -> bool {
        (a - b).abs() < 2e-3
    }

    #[test]
    fn measured_rules_lay_a_mode_only_where_something_is_below() {
        let mut f = fixture();
        rule_fill(&mut f, &[(Channel::Roughness, 0.4, BlendMode::Multiply, 1.0)], None);
        let [native, measured] = both_rules(&mut f);
        let d = Channel::Roughness.default_value()[0];
        assert!(near(native.0, d * 0.4), "TextureCraft's own: multiplies the channel default: {native:?}");
        assert!(near(measured.0, 0.4), "measured: over nothing the fill shows: {measured:?}");
        // over a full fill both multiply
        let mut f = fixture();
        rule_fill(&mut f, &[(Channel::Roughness, 0.6, BlendMode::Normal, 1.0)], None);
        rule_fill(&mut f, &[(Channel::Roughness, 0.4, BlendMode::Multiply, 1.0)], None);
        let [native, measured] = both_rules(&mut f);
        assert!(near(native.0, 0.24) && near(measured.0, 0.24), "{native:?} {measured:?}");
    }

    #[test]
    fn measured_rules_clamp_before_opacity_on_unit_channels_only() {
        let mut f = fixture();
        rule_fill(&mut f, &[(Channel::Roughness, 0.8, BlendMode::Normal, 1.0), (Channel::Height, 0.6, BlendMode::Normal, 1.0)], None);
        rule_fill(&mut f, &[(Channel::Roughness, 0.7, BlendMode::LinearDodge, 0.5), (Channel::Height, 0.7, BlendMode::LinearDodge, 0.5)], None);
        let [native, measured] = both_rules(&mut f);
        assert!(near(native.0, 1.0), "0.8 + 0.35 stored as 1: {native:?}");
        assert!(near(measured.0, 0.9), "measured: 1.5 clamped to 1, then half way from 0.8: {measured:?}");
        assert!(near(native.1, 0.95) && near(measured.1, 0.95), "height is a float channel: no clamp {native:?} {measured:?}");
    }

    #[test]
    fn measured_rules_composite_folders_on_their_own() {
        let mut f = fixture();
        rule_fill(&mut f, &[(Channel::Roughness, 0.6, BlendMode::Normal, 1.0), (Channel::Height, 0.25, BlendMode::Normal, 1.0)], None);
        let gid = f.project.alloc_id();
        let mut g =
            Layer::new(gid, "G", LayerKind::Group { children: vec![], collapsed: false, contents: Default::default(), randomized: Default::default() }, &[]);
        g.channels.insert(Channel::Roughness, ChannelBlend { mode: BlendMode::Normal, opacity: 1.0 });
        g.channels.insert(Channel::Height, ChannelBlend { mode: BlendMode::LinearDodge, opacity: 1.0 });
        let gid = f.project.insert_layer(0, g, None, false).unwrap();
        rule_fill(&mut f, &[(Channel::Roughness, 0.5, BlendMode::Multiply, 1.0), (Channel::Height, 0.1, BlendMode::Normal, 1.0)], Some(gid));
        let [native, measured] = both_rules(&mut f);
        // TextureCraft's own: the children blend straight into the stack below
        assert!(near(native.0, 0.3) && near(native.1, 0.1), "{native:?}");
        // measured: the folder's composite (0.5 over nothing; height 0.1) laid normal and added
        assert!(near(measured.0, 0.5) && near(measured.1, 0.35), "{measured:?}");
        // a folder passing through behaves alike under both
        for c in [Channel::Roughness, Channel::Height] {
            f.project.layer_mut(gid).unwrap().channels.insert(c, ChannelBlend { mode: BlendMode::Passthrough, opacity: 1.0 });
        }
        let [native, measured] = both_rules(&mut f);
        assert_eq!(native, measured);
        // at half opacity a folder's composite over nothing mixes by its coverage: 0.5 at half strength over 0.6
        for (c, mode) in [(Channel::Roughness, BlendMode::Normal), (Channel::Height, BlendMode::LinearDodge)] {
            f.project.layer_mut(gid).unwrap().channels.insert(c, ChannelBlend { mode, opacity: 0.5 });
        }
        let [_, measured] = both_rules(&mut f);
        assert!(near(measured.0, 0.55) && near(measured.1, 0.3), "{measured:?}");
    }

    #[test]
    fn measured_rules_effect_layers_over_nothing_add_nothing() {
        // the stack: roughness 0.6; on top an isolating folder holding only an effect layer (a point filter, then a
        // neighbourhood one) that passes roughness through
        for filter in [Filter::Invert, Filter::Sharpen { amount: 1.0 }] {
            let mut f = fixture();
            rule_fill(&mut f, &[(Channel::Roughness, 0.6, BlendMode::Normal, 1.0)], None);
            let gid = f.project.alloc_id();
            let mut g = Layer::new(
                gid,
                "G",
                LayerKind::Group { children: vec![], collapsed: false, contents: Default::default(), randomized: Default::default() },
                &[],
            );
            g.channels.insert(Channel::Roughness, ChannelBlend { mode: BlendMode::Normal, opacity: 1.0 });
            let gid = f.project.insert_layer(0, g, None, false).unwrap();
            let fx = f.project.alloc_id();
            let mut l = Layer::new(fx, "Filter", LayerKind::Paint, &[]);
            l.channels.insert(Channel::Roughness, ChannelBlend { mode: BlendMode::Passthrough, opacity: 1.0 });
            let fx = f.project.insert_layer(0, l, Some(gid), true).unwrap();
            content_fx(&mut f, fx, EffectKind::Filter(filter.clone()));
            let [native, measured] = both_rules(&mut f);
            assert!(near(native.0, 0.6), "an empty native paint layer filters no pixels: {native:?}");
            assert!(near(measured.0, 0.6), "measured: the folder starts from nothing, the filter adds nothing: {measured:?}");

            // with a fill below it inside the folder the filter works on that fill
            let inner = rule_fill(&mut f, &[(Channel::Roughness, 0.3, BlendMode::Normal, 1.0)], Some(gid));
            let LayerKind::Group { children, .. } = &mut f.project.layer_mut(gid).unwrap().kind else { panic!("expected a folder") };
            children.retain(|c| *c != inner);
            children.insert(0, inner);
            let [_, measured] = both_rules(&mut f);
            let want = if matches!(filter, Filter::Invert) { 0.7 } else { 0.3 };
            assert!(near(measured.0, want), "{filter:?}: {measured:?}");
        }
    }

    #[test]
    fn measured_formulas_reach_the_composite() {
        let mut f = fixture();
        rule_fill(&mut f, &[(Channel::Roughness, 0.8, BlendMode::Normal, 1.0)], None);
        rule_fill(&mut f, &[(Channel::Roughness, 0.4, BlendMode::Divide, 1.0)], None);
        let [native, measured] = both_rules(&mut f);
        assert!(near(native.0, 1.0) && near(measured.0, 1.0), "both end at 1 (stored): {native:?} {measured:?}");
        let mut f = fixture();
        rule_fill(&mut f, &[(Channel::Roughness, 0.25, BlendMode::Normal, 1.0)], None);
        rule_fill(&mut f, &[(Channel::Roughness, 0.7, BlendMode::SoftLight, 1.0)], None);
        let [native, measured] = both_rules(&mut f);
        assert!(near(native.0, blend1(BlendMode::SoftLight, 0.25, 0.7)), "{native:?}");
        assert!(near(measured.0, 2.0 * 0.25 * 0.3 + 0.5 * 0.4), "{measured:?}");
    }

    #[test]
    fn groups_pass_through_with_opacity() {
        let mut f = fixture();
        let gid = f.project.alloc_id();
        let g = Layer::new(
            gid,
            "G",
            LayerKind::Group { children: vec![], collapsed: false, contents: Default::default(), randomized: Vec::new() },
            &[Channel::BaseColor],
        );
        f.project.insert_layer(0, g, None, false).unwrap();
        f.project.layer_mut(gid).unwrap().channels.insert(Channel::BaseColor, ChannelBlend { mode: BlendMode::Passthrough, opacity: 0.5 });
        let cid = f.project.alloc_id();
        let mut fill = Fill::default();
        fill.sources.insert(Channel::BaseColor, Source::Uniform([1.0, 1.0, 1.0]));
        let child = Layer::new(cid, "C", LayerKind::Fill(fill), &[Channel::BaseColor]);
        f.project.insert_layer(0, child, Some(gid), true).unwrap();
        let out = run(&f, None);
        assert!(close(out.value(Channel::BaseColor, 1, 1), [0.75; 3]));
    }

    #[test]
    fn padding_copies_nearest_covered_value() {
        let mut out = Composite::new(&[Channel::Roughness], 64);
        out.channels.get_mut(&Channel::Roughness).unwrap().set(10, 10, &[to_u16(0.9)]);
        let mut covered = vec![false; 64 * 64];
        covered[10 * 64 + 10] = true;
        let padding = crate::PaddingMaps {
            flat: texturecraft_texel::DilationMap::new(&covered, 64, 64, Some(4)),
            crossed: Default::default(),
            row_starts: Vec::new(),
            crossed_into: Default::default(),
        };
        pad_tiles(&mut out, &padding, &[(0, 0)]);
        assert!((out.value(Channel::Roughness, 12, 12)[0] - 0.9).abs() < 1e-3);
        assert!(out.value(Channel::Roughness, 30, 30)[0] < 0.1 || !out.channels[&Channel::Roughness].is_allocated(0, 0));
    }

    /// Two islands of one 3D edge, tiles apart: repainting the far island repads the near island's padding past the seam
    #[test]
    fn padding_past_a_seam_follows_a_change_to_its_other_side_tiles_away() {
        use texturecraft_geom::{UvSeam, UvSeamSide};
        let (width, height) = (8 * TILE, TILE);
        let (left, right) = (4..=59u32, 404..=460u32);
        let covered: Vec<bool> = (0..width * height).map(|i| left.contains(&(i % width)) || right.contains(&(i % width))).collect();
        let at = |x: f32, y: f32| Vec2::new(x / width as f32, y / height as f32);
        let seam = UvSeam {
            sides: [
                UvSeamSide { triangle: 0, start: at(60.0, 0.0), end: at(60.0, height as f32), interior: at(4.0, 0.0) },
                UvSeamSide { triangle: 1, start: at(404.0, 0.0), end: at(404.0, height as f32), interior: at(460.0, 0.0) },
            ],
        };
        let triangles: Vec<_> = covered
            .iter()
            .enumerate()
            .map(|(pixel, covered)| if *covered { u32::from(pixel % width as usize > 400) } else { texturecraft_geom::NO_TRI })
            .collect();
        let mesh = texturecraft_geom::primitives::plane(1.0, 1);
        let partition = texturecraft_geom::TrianglePartition::new(&mesh, 0, |_, _| Vec::<u32>::new());
        let seam_input = crate::SeamPaddingInput::new(vec![seam], &triangles, partition);

        let padding = crate::PaddingMaps::new(texturecraft_core::UvPaddingMode::Space3d, &covered, (width, height), Some(4), (0, 0), Some(&seam_input));

        let mut out = Composite::with_size(&[Channel::Roughness], width, height);
        let paint = |out: &mut Composite, xs: std::ops::RangeInclusive<u32>, value: f32| {
            for y in 0..height {
                for x in xs.clone() {
                    out.channels.get_mut(&Channel::Roughness).unwrap().set(x, y, &[to_u16(value)]);
                }
            }
        };
        paint(&mut out, left.clone(), 0.2);
        paint(&mut out, right.clone(), 0.2);
        pad_tiles(&mut out, &padding, &all_tiles(width, height));

        // Past the left island's seam edge, padding continues from the right island six tiles away
        paint(&mut out, right, 0.9);
        let written = pad_tiles(&mut out, &padding, &[(404 / TILE, 0)]);
        assert!((out.value(Channel::Roughness, 61, 3)[0] - 0.9).abs() < 1e-3, "{:?}", out.value(Channel::Roughness, 61, 3));
        assert!(written.contains(&(0, 0)), "the repadded tile is uploaded: {written:?}");
    }

    fn content_fx(f: &mut Fixture, id: LayerId, kind: EffectKind) -> LayerId {
        let eid = f.project.alloc_id();
        f.project.layer_mut(id).unwrap().content_effects.push(Effect::new(eid, kind));
        eid
    }

    #[test]
    fn an_effects_mode_acts_as_far_as_something_is_below() {
        let over = |rules, mode, cov, a| {
            let (v, cov) = over_comps(1, rules, true, mode, [0.6; 3], cov, [0.5; 3], a);
            (v[0], cov)
        };
        let near = |(v, c): (f32, f32), (w, d): (f32, f32)| (v - w).abs() < 1e-5 && (c - d).abs() < 1e-5;
        let (native, measured) = (BlendRules::Native, BlendRules::Measured);
        // over soft paint the measured multiply shows the fill's own value where the paint leaves room
        assert!(near(over(measured, BlendMode::Multiply, 0.4, 1.0), (0.6 * 0.5 + 0.4 * 0.3, 1.0)));
        assert!(near(over(native, BlendMode::Multiply, 0.4, 1.0), (0.3, 1.0)));
        for rules in [native, measured] {
            assert!(near(over(rules, BlendMode::Multiply, 1.0, 1.0), (0.3, 1.0)), "full coverage: all of it");
            assert!(near(over(rules, BlendMode::Multiply, 0.0, 1.0), (0.5, 1.0)), "nothing below: its own value");
            assert!(near(over(rules, BlendMode::Normal, 0.4, 0.5), ((0.4 * 0.5 * 0.6 + 0.5 * 0.5) / 0.7, 0.7)));
        }
    }

    #[test]
    fn content_effects_limited_to_channels_leave_the_others() {
        let mut f = fixture();
        let id = fill_layer(&mut f.project, [0.2, 0.4, 0.6], 0.2);
        let fx = content_fx(&mut f, id, EffectKind::Levels(Levels { out_low: 1.0, out_high: 0.0, ..Levels::default() }));
        let out = run(&f, None);
        assert!(close(out.value(Channel::Roughness, 5, 5), [0.8; 3]), "on every channel by default");
        assert!(close(out.value(Channel::BaseColor, 5, 5), [0.8, 0.6, 0.4]));
        let e = f.project.layer_mut(id).unwrap().content_effects.iter_mut().find(|e| e.id == fx).unwrap();
        e.off_channels = Channel::ALL.into_iter().filter(|channel| *channel != Channel::BaseColor).collect();
        let out = run(&f, None);
        assert!(close(out.value(Channel::BaseColor, 5, 5), [0.8, 0.6, 0.4]));
        assert!(close(out.value(Channel::Roughness, 5, 5), [0.2; 3]), "a channel the effect does not list is left as it is");
    }

    #[test]
    fn content_filters_hsl_and_opacity_change_layer_values() {
        let mut f = fixture();
        let id = fill_layer(&mut f.project, [1.0, 0.0, 0.0], 0.2);
        content_fx(&mut f, id, EffectKind::Filter(Filter::Hsl { hue: 1.0 / 3.0, saturation: 0.0, lightness: 0.0, perceptive: false }));
        let out = run(&f, None);

        assert!(close(out.value(Channel::BaseColor, 5, 5), [0.0, 1.0, 0.0]), "{:?}", out.value(Channel::BaseColor, 5, 5));
        assert!(close(out.value(Channel::Roughness, 5, 5), [0.2; 3]), "a hue shift leaves scalars alone");

        content_fx(&mut f, id, EffectKind::Filter(Filter::Invert));
        let out = run(&f, None);
        assert!(close(out.value(Channel::BaseColor, 5, 5), [1.0, 0.0, 1.0]));
        assert!(close(out.value(Channel::Roughness, 5, 5), [0.8; 3]));

        // Hidden effects are skipped and opacity fades an effect
        let fx = &mut f.project.layer_mut(id).unwrap().content_effects;
        fx[0].visible = false;
        fx[1].opacity = 0.5;
        let out = run(&f, None);
        assert!(close(out.value(Channel::BaseColor, 5, 5), [0.5; 3]));
        assert!(close(out.value(Channel::Roughness, 5, 5), [0.5; 3]));
    }

    /// Posterize steps a paint layer's coverage only with Apply to Alpha
    #[test]
    fn posterize_steps_the_coverage_when_it_applies_to_alpha() {
        let mut f = fixture();
        let id = f.project.alloc_id();
        let l = Layer::new(id, "Paint", LayerKind::Paint, &[Channel::BaseColor]);
        f.project.insert_layer(0, l, None, false).unwrap();

        // Half-covered red over the default mid gray
        f.pixels.layer_mut(id, Channel::BaseColor, (64, 64)).set(3, 3, &[to_u16(0.5), 0, 0, to_u16(0.5)]);
        let posterize = content_fx(&mut f, id, EffectKind::Filter(Filter::Posterize { levels: 2.0, alpha: false }));
        assert!(close(run(&f, None).value(Channel::BaseColor, 3, 3), [0.75, 0.25, 0.25]), "the coverage stays as it is");

        f.project.effect_mut(posterize).unwrap().kind = EffectKind::Filter(Filter::Posterize { levels: 2.0, alpha: true });

        assert!(close(run(&f, None).value(Channel::BaseColor, 3, 3), [1.0, 0.0, 0.0]), "half coverage rounds up to whole");
    }

    /// A paint layer with base color texels set by `paint` (x, y -> Some(linear color, coverage))
    fn painted(f: &mut Fixture, paint: impl Fn(u32, u32) -> Option<([f32; 3], f32)>) -> LayerId {
        let id = f.project.alloc_id();
        let l = Layer::new(id, "Paint", LayerKind::Paint, &[Channel::BaseColor]);
        f.project.insert_layer(0, l, None, false).unwrap();
        let tile = f.pixels.layer_mut(id, Channel::BaseColor, (64, 64));
        for (x, y) in (0..64).flat_map(|y| (0..64).map(move |x| (x, y))) {
            if let Some((color, cover)) = paint(x, y) {
                tile.set(x, y, &[to_u16(color[0] * cover), to_u16(color[1] * cover), to_u16(color[2] * cover), to_u16(cover)]);
            }
        }
        id
    }

    /// Pixelate steps the coverage into its cells only with Apply To Alpha; off, each texel keeps its own
    #[test]
    fn pixelate_keeps_each_texels_coverage_without_apply_to_alpha() {
        let mut f = fixture();

        // One red texel in a cell of 4 × 4 texels (128 texels at 2K at 64 across), whose center reads it a quarter
        let id = painted(&mut f, |x, y| ((x, y) == (1, 1)).then_some(([1.0, 0.0, 0.0], 1.0)));
        let fx = content_fx(&mut f, id, EffectKind::Filter(Filter::Mosaic { size: 128.0, alpha: true }));
        let out = run(&f, None);
        assert!(close(out.value(Channel::BaseColor, 1, 1), [0.625, 0.375, 0.375]), "the cell's coverage: {:?}", out.value(Channel::BaseColor, 1, 1));
        assert!(close(out.value(Channel::BaseColor, 2, 2), [0.625, 0.375, 0.375]), "spread over the cell");

        f.project.effect_mut(fx).unwrap().kind = EffectKind::Filter(Filter::Mosaic { size: 128.0, alpha: false });
        let out = run(&f, None);
        assert!(close(out.value(Channel::BaseColor, 1, 1), [1.0, 0.0, 0.0]), "the texel keeps its whole coverage");
        assert!(close(out.value(Channel::BaseColor, 2, 2), [0.5; 3]), "an uncovered texel stays uncovered");
    }

    /// FXAA blends a stair-stepped edge and leaves flat areas; the coverage only with Affect Alpha Channel
    #[test]
    fn fxaa_smooths_stair_steps() {
        let stairs = |x: u32, y: u32| x >= 20 + y / 4;
        let mids = |out: &Composite| (0..64 * 64).filter(|i| (0.05..0.95).contains(&out.value(Channel::BaseColor, i % 64, i / 64)[0])).count();

        // Black and white, both covered: the edge gets in-between values
        let mut f = fixture();
        let id = painted(&mut f, |x, y| Some((if stairs(x, y) { [1.0; 3] } else { [0.0; 3] }, 1.0)));
        assert_eq!(mids(&run(&f, None)), 0);

        content_fx(&mut f, id, EffectKind::Filter(Filter::Fxaa { alpha: false }));
        let out = run(&f, None);
        assert!(mids(&out) > 16, "{} texels blended", mids(&out));
        assert!(close(out.value(Channel::BaseColor, 2, 30), [0.0; 3]) && close(out.value(Channel::BaseColor, 60, 30), [1.0; 3]), "flat areas stay");

        // White shapes on nothing: the coverage changes only with Affect Alpha Channel
        let mut f = fixture();
        let id = painted(&mut f, |x, y| stairs(x, y).then_some(([1.0; 3], 1.0)));
        let fx = content_fx(&mut f, id, EffectKind::Filter(Filter::Fxaa { alpha: false }));
        let plain = |out: &Composite| (0..64 * 64).all(|i| [0.5, 1.0].iter().any(|v| (out.value(Channel::BaseColor, i % 64, i / 64)[0] - v).abs() < 2e-4));

        assert!(plain(&run(&f, None)), "each texel keeps its coverage");

        f.project.effect_mut(fx).unwrap().kind = EffectKind::Filter(Filter::Fxaa { alpha: true });

        assert!(!plain(&run(&f, None)), "the coverage is smoothed");
    }

    #[test]
    fn hsl_on_a_mask_changes_its_lightness() {
        let mut f = fixture();
        let id = fill_layer(&mut f.project, [1.0; 3], 1.0);
        let mut mask = Mask::new(MaskBackground::White);
        mask.effects.push(Effect::new(f.project.alloc_id(), EffectKind::Filter(Filter::Hsl { hue: 0.3, saturation: 1.0, lightness: -0.5, perceptive: false })));
        f.project.layer_mut(id).unwrap().mask = Some(mask);

        assert!(close(run(&f, None).value(Channel::BaseColor, 5, 5), [0.75; 3]));
    }

    #[test]
    fn content_blur_softens_fill_edges() {
        let mut f = fixture();
        let id = f.project.alloc_id();
        let mut fill = Fill::default();
        fill.sources.insert(
            Channel::Roughness,
            Source::Procedural { pattern: Procedural::new(ProceduralKind::Checker), low: [0.0; 3], high: [1.0; 3], ramp: Vec::new() },
        );
        f.project.insert_layer(0, Layer::new(id, "F", LayerKind::Fill(fill), &[Channel::Roughness]), None, false).unwrap();
        let row = |f: &Fixture| {
            let out = run(f, None);
            (0..64).map(|x| out.value(Channel::Roughness, x, 20)[0]).collect::<Vec<f32>>()
        };
        let hard = row(&f);
        content_fx(&mut f, id, EffectKind::Filter(Filter::Blur { radius: 64.0, wrap: false }));
        let soft = row(&f);
        let mids = |v: &[f32]| v.iter().filter(|x| **x > 0.05 && **x < 0.95).count();
        assert!(mids(&soft) > mids(&hard) + 4, "hard {hard:?}\nsoft {soft:?}");
        assert!(soft.iter().all(|v| (0.0..=1.0).contains(v)));
    }

    /// A fill layer of a black and white checker on Roughness, under `filter` when given
    fn checker_roughness(fixture: &mut Fixture, filter: Option<Filter>) {
        let id = fixture.project.alloc_id();
        let mut fill = Fill::default();
        let checker = Source::Procedural { pattern: Procedural::new(ProceduralKind::Checker), low: [0.0; 3], high: [1.0; 3], ramp: Vec::new() };
        fill.sources.insert(Channel::Roughness, checker);
        fixture.project.insert_layer(0, Layer::new(id, "F", LayerKind::Fill(fill), &[Channel::Roughness]), None, false).unwrap();
        if let Some(filter) = filter {
            content_fx(fixture, id, EffectKind::Filter(filter));
        }
    }

    #[test]
    fn a_wrapping_blur_reads_the_far_side_of_the_texture() {
        let row = |wrap: Option<bool>| {
            let mut f = fixture();
            checker_roughness(&mut f, wrap.map(|wrap| Filter::Blur { radius: 96.0, wrap }));
            let out = run(&f, None);
            (0..64).map(|x| out.value(Channel::Roughness, x, 20)[0]).collect::<Vec<f32>>()
        };

        // The checker tiles: its period P repeats across the whole row
        let hard = row(None);
        let period = (1..64).find(|&p| (0..64 - p).all(|x| (hard[x] - hard[x + p]).abs() < 1e-3)).unwrap();

        assert!(period <= 32, "{hard:?}");

        // Wrapped, the blur at the texture's edge sees the far side, so the result keeps tiling; clipped, the edge differs
        let wrapped = row(Some(true));
        assert!((0..64 - period).all(|x| (wrapped[x] - wrapped[x + period]).abs() < 0.02), "{wrapped:?}");

        let clipped = row(Some(false));
        assert!((clipped[0] - clipped[period]).abs() > 0.05, "{clipped:?}");
        assert!((12..52).all(|x| (clipped[x] - wrapped[x]).abs() < 0.02), "away from the edges, wrap changes nothing");
    }

    #[test]
    fn a_wrapped_blur_spanning_more_than_one_period_keeps_the_full_kernel() {
        let mut fixture = fixture();
        checker_roughness(&mut fixture, None);
        let id = fixture.project.texture_sets[0].stack[0];
        let LayerKind::Fill(fill) = &mut fixture.project.layer_mut(id).unwrap().kind else { panic!("expected fill") };
        let Some(Source::Procedural { pattern, .. }) = fill.sources.get_mut(&Channel::Roughness) else { panic!("expected checker") };
        pattern.scale = 2.0;
        let original = run(&fixture, None);
        let region: Vec<_> = (0..64 * 64).map(|index| original.value(Channel::Roughness, index % 64, index / 64)[0]).collect();
        let radius = 40;
        let reach = radius * BLUR_BOX_PASSES;
        let mut expected = wrap_pad(&region, 1, (64, 64), (reach, reach));
        blur(&mut expected, 64 + 2 * reach, 64 + 2 * reach, radius);
        let expected = unpad(&expected, 1, (64, 64), (reach, reach));

        content_fx(&mut fixture, id, EffectKind::Filter(Filter::Blur { radius: radius as f32 * 2048.0 / 64.0, wrap: true }));
        let output = run(&fixture, None);

        for (index, reference) in expected.iter().enumerate() {
            let sample = output.value(Channel::Roughness, index as u32 % 64, index as u32 / 64)[0];
            assert!((sample - reference).abs() <= 2.0 / 65535.0, "at {index}: {sample} vs {reference}");
        }
    }

    /// A set several tiles wide: a tile at its edge composited alone reads the far side as the whole set does, so the result keeps tiling across the edge
    #[test]
    fn a_wrapping_filter_reads_the_far_side_of_a_set_several_tiles_wide() {
        const WIDTH: u32 = 256;
        const HEIGHT: u32 = 64;
        let row_of = |out: &Composite| (0..WIDTH).map(|x| out.value(Channel::Roughness, x, 20)[0]).collect::<Vec<f32>>();
        let composite = |filter: Option<&Filter>, tiles: &[(u32, u32)]| {
            let mut f = fixture();
            f.gbuf = UvGBuffer::new(&f.mesh, 0, WIDTH, HEIGHT).unwrap();
            f.project.texture_sets[0].resolution = WIDTH;
            checker_roughness(&mut f, filter.cloned());
            let images = ImageStore::default();
            let mut out = Composite::with_size(&f.project.texture_sets[0].channel_list(), WIDTH, HEIGHT);
            composite_tiles(&inputs(&f, &images, None), &mut out, tiles);
            row_of(&out)
        };
        let hard = composite(None, &all_tiles(WIDTH, HEIGHT));
        let period = (1..WIDTH as usize).find(|&p| (0..WIDTH as usize - p).all(|x| (hard[x] - hard[x + p]).abs() < 1e-3)).unwrap();

        assert!(period <= WIDTH as usize / 2, "the checker tiles across the set: {hard:?}");

        let wrapping = [
            Filter::Blur { radius: 96.0, wrap: true },
            Filter::DistanceBevel(Bevel { wrap: true, ..Bevel::LIBRARY }),
            Filter::BevelSmooth(BevelSmooth { wrap: true, ..BevelSmooth::LIBRARY }),
        ];
        for filter in wrapping {
            let whole = composite(Some(&filter), &all_tiles(WIDTH, HEIGHT));
            let edge_tile = composite(Some(&filter), &[(0, 0)]);

            let label = filter.label();
            assert!((0..TILE as usize).all(|x| (edge_tile[x] - whole[x]).abs() < 1e-3), "{label}: the edge tile alone\n{edge_tile:?}\nwhole\n{whole:?}");
            assert!((0..WIDTH as usize - period).all(|x| (whole[x] - whole[x + period]).abs() < 0.02), "{label} keeps tiling: {whole:?}");
        }
    }

    /// A set taller than wide: a mirror or transform reads anywhere down its block, so a tile composited alone near the bottom matches the whole set
    #[test]
    fn a_tile_alone_on_a_tall_set_reads_a_mirror_or_transform_from_the_far_end() {
        const WIDTH: u32 = 64;
        const HEIGHT: u32 = 256;
        let column_of = |out: &Composite| (HEIGHT - TILE..HEIGHT).map(|y| out.value(Channel::Roughness, 20, y)[0]).collect::<Vec<f32>>();
        let composite = |filter: &Filter, tiles: &[(u32, u32)]| {
            let mut f = fixture();
            f.gbuf = UvGBuffer::new(&f.mesh, 0, WIDTH, HEIGHT).unwrap();
            f.project.texture_sets[0].set_size(WIDTH, HEIGHT);
            checker_roughness(&mut f, Some(filter.clone()));
            let images = ImageStore::default();
            let mut out = Composite::with_size(&f.project.texture_sets[0].channel_list(), WIDTH, HEIGHT);
            composite_tiles(&inputs(&f, &images, None), &mut out, tiles);
            column_of(&out)
        };

        let mirror = Filter::Mirror(Mirror { mode: texturecraft_core::MirrorMode::AxisY, ..Mirror::LIBRARY });
        let shift = Filter::Transform(TileTransform { offset: [0.0, 0.25], ..TileTransform::LIBRARY });
        for filter in [mirror, shift] {
            let whole = composite(&filter, &all_tiles(WIDTH, HEIGHT));
            let bottom_tile = composite(&filter, &[(0, HEIGHT / TILE - 1)]);
            let label = filter.label();
            assert!(whole.iter().zip(&bottom_tile).all(|(a, b)| (a - b).abs() < 1e-3), "{label}: the bottom tile alone\n{bottom_tile:?}\nwhole\n{whole:?}");
        }
    }

    #[test]
    fn a_gradients_blur_intensity_blurs_what_it_looks_up() {
        let row = |filter: Option<Filter>| {
            let mut f = fixture();
            checker_roughness(&mut f, filter);
            let out = run(&f, None);
            (16..48).map(|x| out.value(Channel::Roughness, x, 20)[0]).collect::<Vec<f32>>()
        };
        let mut gradient = Filter::even_gradient(vec![[0.0; 3], [1.0; 3]]);
        let hard = row(Some(gradient.clone()));

        assert!(hard.iter().zip(row(None)).all(|(a, b)| (a - b).abs() < 1e-3), "a black to white ramp keeps a scalar as it is");

        // Blurred first, then looked up: the same as a blur of that size
        if let Filter::GradientMap { input, .. } = &mut gradient {
            input.blur = 8.0;
        }
        let blurred = row(Some(gradient));
        let reference = row(Some(Filter::Blur { radius: 8.0, wrap: false }));
        assert!(blurred.iter().zip(&reference).all(|(a, b)| (a - b).abs() < 0.02), "{blurred:?} vs {reference:?}");
        assert!(blurred.iter().zip(&hard).any(|(a, b)| (a - b).abs() > 0.1), "{blurred:?}");
    }

    #[test]
    fn highpass_works_in_its_color_space_and_applies_to_alpha() {
        // Uniform content has no detail: mid gray in the working space, sRGB mid gray (linear 0.214) in sRGB
        let mut f = fixture();
        let below = fill_layer(&mut f.project, [0.0; 3], 0.0);
        let id = fill_layer(&mut f.project, [1.0, 0.0, 0.0], 0.2);
        assert_ne!(below, id);

        let hp = content_fx(&mut f, id, EffectKind::Filter(Filter::HighPass { radius: 64.0, space: HighpassSpace::SrgbFromLinear, alpha: false }));
        let out = run(&f, None);
        assert!(close(out.value(Channel::BaseColor, 30, 30), [texturecraft_texel::srgb_to_linear(0.5); 3]), "{:?}", out.value(Channel::BaseColor, 30, 30));
        assert!(close(out.value(Channel::Roughness, 30, 30), [0.5; 3]), "scalar channels stay in the working space");

        // Apply To Alpha: full coverage minus its blur, around 0.5, lays the layer at half over the black one below
        f.project.effect_mut(hp).unwrap().kind = EffectKind::Filter(Filter::HighPass { radius: 64.0, space: HighpassSpace::Working, alpha: true });
        let out = run(&f, None);
        assert!(close(out.value(Channel::Roughness, 30, 30), [0.25; 3]), "{:?}", out.value(Channel::Roughness, 30, 30));
    }

    #[test]
    fn highpass_in_srgb_applied_to_alpha_decodes_on_the_new_coverage() {
        let mut f = fixture();
        fill_layer(&mut f.project, [0.0; 3], 0.0);
        let id = fill_layer(&mut f.project, [1.0, 0.0, 0.0], 0.2);
        content_fx(&mut f, id, EffectKind::Filter(Filter::HighPass { radius: 64.0, space: HighpassSpace::SrgbFromLinear, alpha: true }));

        let out = run(&f, None);

        // sRGB mid gray (linear 0.214) at half coverage over the black layer below
        let expected = texturecraft_texel::srgb_to_linear(0.5) * 0.5;
        assert!(close(out.value(Channel::BaseColor, 30, 30), [expected; 3]), "{:?}", out.value(Channel::BaseColor, 30, 30));
    }

    #[test]
    fn high_pass_edge_detect_directional_warp_grayscale_and_normal_invert() {
        // Uniform content gives mid gray high pass and black edge detection
        let mut f = fixture();
        let id = fill_layer(&mut f.project, [1.0, 0.0, 0.0], 0.2);
        let high_pass = content_fx(&mut f, id, EffectKind::Filter(Filter::HighPass { radius: 64.0, space: HighpassSpace::Working, alpha: false }));
        let out = run(&f, None);

        assert!(close(out.value(Channel::BaseColor, 30, 30), [0.5; 3]), "{:?}", out.value(Channel::BaseColor, 30, 30));
        assert!(close(out.value(Channel::Roughness, 30, 30), [0.5; 3]));

        f.project.layer_mut(id).unwrap().content_effects.retain(|e| e.id != high_pass);
        content_fx(&mut f, id, EffectKind::Filter(Filter::EdgeDetect { width: 64.0 }));

        assert!(close(run(&f, None).value(Channel::Roughness, 30, 30), [0.0; 3]));

        // A checker's borders light up while cell interiors stay black
        let mut f = fixture();
        let id = f.project.alloc_id();
        let mut fill = Fill::default();
        fill.sources.insert(
            Channel::Roughness,
            Source::Procedural { pattern: Procedural::new(ProceduralKind::Checker), low: [0.0; 3], high: [1.0; 3], ramp: Vec::new() },
        );
        f.project.insert_layer(0, Layer::new(id, "F", LayerKind::Fill(fill), &[Channel::Roughness]), None, false).unwrap();
        let plain = run(&f, None);
        let edges = content_fx(&mut f, id, EffectKind::Filter(Filter::EdgeDetect { width: 32.0 }));
        let out = run(&f, None);
        let vals: Vec<f32> = (0..64).flat_map(|y| (0..64).map(move |x| (x, y))).map(|(x, y)| out.value(Channel::Roughness, x, y)[0]).collect();

        assert!(vals.iter().all(|v| (0.0..=1.0).contains(v)));
        assert!(vals.iter().filter(|v| **v > 0.5).count() > 64 && vals.iter().filter(|v| **v < 0.01).count() > 64, "{vals:?}");

        f.project.layer_mut(id).unwrap().content_effects.retain(|e| e.id != edges);
        content_fx(&mut f, id, EffectKind::Filter(Filter::DirectionalWarp { intensity: 256.0, angle: 90.0, scale: 4.0, seed: 3, divider: 1 }));
        let warped = run(&f, None);
        let differs = (0..64).any(|y| (0..64).any(|x| (warped.value(Channel::Roughness, x, y)[0] - plain.value(Channel::Roughness, x, y)[0]).abs() > 0.2));

        assert!(differs, "the warp moves the checker");

        // Point filters
        assert!(close(Filter::Grayscale.point(ChannelKind::Color, [1.0, 0.0, 0.0]).unwrap(), [lum([1.0, 0.0, 0.0]); 3]));
        assert_eq!(Filter::Grayscale.point(ChannelKind::Scalar, [0.3; 3]), Some([0.3; 3]));
        assert_eq!(Filter::NormalInvert.point(ChannelKind::NormalMap, [0.5, 0.25, 1.0]), Some([0.5, 0.75, 1.0]));
        assert_eq!(Filter::NormalInvert.point(ChannelKind::Color, [0.5, 0.25, 1.0]), Some([0.5, 0.25, 1.0]));

        // Replace color shifts near colors while far colors and scalars stay
        let replacement = Filter::ReplaceColor { from: [0.8, 0.1, 0.1], to: [0.1, 0.1, 0.8], tolerance: 0.1, softness: 0.1 };
        assert!(close(replacement.point(ChannelKind::Color, [0.85, 0.1, 0.1]).unwrap(), [0.15, 0.1, 0.8]));
        assert!(close(replacement.point(ChannelKind::Color, [0.1, 0.8, 0.1]).unwrap(), [0.1, 0.8, 0.1]));

        let half = replacement.point(ChannelKind::Color, [0.8, 0.1 + 0.15 * 3f32.sqrt(), 0.1]).unwrap();

        assert!((half[2] - 0.45).abs() < 0.02, "halfway through the softness: {half:?}");
        assert_eq!(replacement.point(ChannelKind::Scalar, [0.8; 3]), Some([0.8; 3]));
    }

    #[test]
    fn a_halo_glow_lights_around_a_masks_shapes_and_a_drop_shadow_lands_under_them_away_from_the_light() {
        let row_of = |filter: Option<Filter>| {
            let mut f = fixture();
            let id = fill_layer(&mut f.project, [1.0; 3], 1.0);
            let mut mask = Mask::new(MaskBackground::Black);
            let fill = EffectKind::Fill {
                source: Source::Procedural { pattern: Procedural::new(ProceduralKind::Checker), low: [0.0; 3], high: [1.0; 3], ramp: Vec::new() },
                projection: Projection::default(),
                sampling: Default::default(),
            };
            mask.effects.push(Effect::new(f.project.alloc_id(), fill));
            if let Some(filter) = filter {
                mask.effects.push(Effect::new(f.project.alloc_id(), EffectKind::Filter(filter)));
            }
            f.project.layer_mut(id).unwrap().mask = Some(mask);
            let out = run(&f, None);
            (0..64 * 64).map(|i| out.value(Channel::BaseColor, i % 64, i / 64)[0]).collect::<Vec<f32>>()
        };
        let plain = row_of(None);
        let (low, high) = plain.iter().fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
        let dark = |v: f32| v < low + 0.01;

        // A glow only adds, and lights the dark texels beside the shapes
        let glow = Filter::HaloGlow { on_mask: true, precise: false, width: 1.0, spread: 0.0, opacity: 1.0, color: [1.0; 3] };
        let glowing = row_of(Some(glow));
        assert!(glowing.iter().zip(&plain).all(|(g, p)| *g >= p - 1e-4), "a glow only adds");

        let lit = (0..64 * 64).filter(|&i| dark(plain[i]) && glowing[i] > low + 0.1 * (high - low)).count();
        assert!(lit > 64, "{lit} dark texels lit");

        // A shadow from a light above lands below the shapes: dark texels under a shape take it, those above one do not
        let shadow = Filter::DropShadow { angle: 90.0, distance: 0.1, size: 0.0, spread: 0.0, opacity: 0.5, color: [0.0; 3] };
        let shadowed = row_of(Some(shadow));
        assert!(shadowed.iter().zip(&plain).all(|(s, p)| *s >= p - 1e-4), "a shadow only goes under the shapes");

        let reach = 6;
        let at = |x: usize, y: usize| plain[y * 64 + x];
        let (mut below, mut above) = (Vec::new(), Vec::new());
        for y in 8..56 {
            for x in 0..64 {
                if dark(at(x, y)) && !dark(at(x, y - reach)) && (y - 2..=y).all(|row| dark(at(x, row))) {
                    below.push(shadowed[y * 64 + x] - at(x, y));
                }
                if dark(at(x, y)) && !dark(at(x, y + reach)) && dark(at(x, y - reach)) && (y..=y + 2).all(|row| dark(at(x, row))) {
                    above.push(shadowed[y * 64 + x] - at(x, y));
                }
            }
        }

        assert!(!below.is_empty() && !above.is_empty());

        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        assert!(mean(&below) > 0.2 * (high - low), "under: {below:?}");
        assert!(mean(&above) < 0.05 * (high - low), "above: {above:?}");
    }

    #[test]
    fn bevel_glow_and_mosaic() {
        let checker = |f: &mut Fixture| {
            let id = f.project.alloc_id();
            let mut fill = Fill::default();
            fill.sources.insert(
                Channel::Roughness,
                Source::Procedural { pattern: Procedural::new(ProceduralKind::Checker), low: [0.0; 3], high: [1.0; 3], ramp: Vec::new() },
            );
            f.project.insert_layer(0, Layer::new(id, "F", LayerKind::Fill(fill), &[Channel::Roughness]), None, false).unwrap();
            id
        };
        let values = |f: &Fixture| {
            let out = run(f, None);
            (0..64 * 64).map(|i| out.value(Channel::Roughness, i % 64, i / 64)[0]).collect::<Vec<f32>>()
        };
        let mut f = fixture();
        let id = checker(&mut f);
        let plain = values(&f);

        // Bevel stays below the shape and turns edges into ramps
        let fx = content_fx(&mut f, id, EffectKind::Filter(Filter::Bevel { width: 128.0, wrap: false }));
        let bevel = values(&f);
        let mids = |v: &[f32]| v.iter().filter(|x| **x > 0.05 && **x < 0.95).count();

        assert!(bevel.iter().zip(&plain).all(|(b, p)| *b <= p + 1e-4 && *b >= 0.0), "a bevel only lowers values");
        assert!(mids(&bevel) > mids(&plain) + 64, "{} vs {}", mids(&bevel), mids(&plain));

        // Mosaic reduces changes between adjacent texels
        f.project.layer_mut(id).unwrap().content_effects.retain(|e| e.id != fx);
        let fx = content_fx(&mut f, id, EffectKind::Filter(Filter::Mosaic { size: 768.0, alpha: true }));
        let mosaic = values(&f);
        let steps = |v: &[f32]| v.windows(2).filter(|w| (w[0] - w[1]).abs() > 0.01).count();
        assert!(steps(&mosaic) < steps(&plain), "{} vs {}", steps(&mosaic), steps(&plain));
        assert!(mosaic.iter().all(|v| (0.0..=1.0).contains(v)));

        // Glow on uniform content adds its own blur
        f.project.layer_mut(id).unwrap().content_effects.retain(|e| e.id != fx);
        let mut f = fixture();
        let id = fill_layer(&mut f.project, [0.1; 3], 0.2);
        content_fx(&mut f, id, EffectKind::Filter(Filter::Glow { radius: 32.0, amount: 1.0 }));

        assert!(close(run(&f, None).value(Channel::Roughness, 30, 30), [0.4; 3]));
    }

    #[test]
    fn baked_lighting_lights_the_base_color_by_the_normal() {
        let lit = |elevation: f32| {
            let mut f = fixture();
            let id = fill_layer(&mut f.project, [0.5; 3], 0.3);
            let fx = Filter::BakedLighting { azimuth: 0.0, elevation, light: 0.6, ambient: 0.4, occlusion: 1.0, stylized: None };
            content_fx(&mut f, id, EffectKind::Filter(fx));
            let out = run(&f, None);
            (out.value(Channel::BaseColor, 30, 30), out.value(Channel::Roughness, 30, 30))
        };
        let n = primitives::plane(2.0, 2).normals[0];

        // Facing the light adds illumination; facing away keeps ambient only
        let (toward, rough) = lit(if n.y > 0.0 { 90.0 } else { -90.0 });

        assert!(close(toward, [0.5; 3]) && close(rough, [0.3; 3]), "{toward:?} {rough:?}");

        let (away, _) = lit(if n.y > 0.0 { -90.0 } else { 90.0 });
        assert!(close(away, [0.2; 3]), "{away:?}");

        let f = Filter::BakedLighting { azimuth: 0.0, elevation: 0.0, light: 0.0, ambient: 1.0, occlusion: 0.5, stylized: None };
        assert_eq!(f.baked_light([0.0, 1.0, 0.0], 0.2), Some(0.6), "half the occlusion");
        assert_eq!(Filter::Invert.baked_light([0.0; 3], 1.0), None);
    }

    /// Baked Lighting Stylized's highlights read the roughness of the layer it lights: a smooth layer shines brighter than a rough one under the same sun
    #[test]
    fn stylized_baked_lighting_highlights_read_the_layers_roughness() {
        let lit = |rough: f32| {
            let mut f = fixture();
            let id = fill_layer(&mut f.project, [0.2; 3], rough);
            let n = primitives::plane(2.0, 2).normals[0];
            let stylized = Some(Box::new(StylizedLighting { lights: [texturecraft_core::DirectionalLight::off(0.0); 2], ..StylizedLighting::library() }));
            let elevation = if n.y > 0.0 { 90.0 } else { -90.0 };
            let fx = Filter::BakedLighting { azimuth: 0.0, elevation, light: 1.0, ambient: 0.0, occlusion: 0.0, stylized };
            content_fx(&mut f, id, EffectKind::Filter(fx));
            run(&f, None).value(Channel::BaseColor, 30, 30)
        };
        let (smooth, rough) = (lit(0.15), lit(0.9));
        assert!(smooth[0] > rough[0] + 0.05, "smooth {smooth:?} rough {rough:?}");
    }

    #[test]
    fn the_stack_below_a_filter_evaluates_the_channels_read_across_channels_only() {
        use Channel::{BaseColor, Height, Metallic, Normal, Roughness};
        let channels = [BaseColor, Roughness, Metallic, Height, Normal];
        let mut f = fixture();
        let low = fill_layer(&mut f.project, [0.5; 3], 0.8);
        let wanted = |f: &Fixture, job: Job, asked: &[(LayerId, Channel)]| below_channels(&f.project, 0, &channels, job, asked);

        // Nothing reads across channels: the job's own channel and the asked anchors' channels, in the set's order
        assert_eq!(wanted(&f, Job::Content(Normal), &[]), [Normal]);
        assert_eq!(wanted(&f, Job::Content(Normal), &[(low, Roughness)]), [Roughness, Normal]);
        let mask = Mask::new(MaskBackground::White);
        assert_eq!(wanted(&f, Job::Mask(&mask), &[(low, Height)]), [Height]);

        // A fill's Roughness reading an anchor point on Base Color needs Base Color where Roughness is evaluated, and
        // a Base Color reading Height then needs Height too
        let anchor = content_fx(&mut f, low, EffectKind::Anchor);
        let reader = f.project.alloc_id();
        let mut fill = Fill::default();
        fill.sources.insert(Roughness, Source::Anchor { anchor, channel: BaseColor, ramp: Vec::new() });
        f.project.insert_layer(0, Layer::new(reader, "Reader", LayerKind::Fill(fill), &[Roughness]), None, false).unwrap();
        assert_eq!(wanted(&f, Job::Content(Normal), &[]), [Normal]);
        assert_eq!(wanted(&f, Job::Content(Roughness), &[]), [BaseColor, Roughness]);
        let mut material = Fill::default();
        material.sources.insert(BaseColor, Source::Anchor { anchor, channel: Height, ramp: Vec::new() });
        content_fx(&mut f, low, EffectKind::Material(material));
        assert_eq!(wanted(&f, Job::Content(Roughness), &[]), [BaseColor, Roughness, Height]);
        assert_eq!(wanted(&f, Job::Content(Normal), &[(low, Roughness)]), [BaseColor, Roughness, Height, Normal]);

        // A mask comparing a channel, and a height mask, add the channel they read
        let mut compare = Mask::new(MaskBackground::Black);
        compare.effects.push(Effect::new(
            f.project.alloc_id(),
            EffectKind::Compare {
                op: CompareOp::GreaterThan,
                value: 0.5,
                tolerance: 0.0,
                left: CompareSource::LayersBelow,
                right: CompareSource::Constant,
                channel: Metallic,
                hardness: 1.0,
            },
        ));
        f.project.layer_mut(reader).unwrap().mask = Some(compare);
        assert_eq!(wanted(&f, Job::Content(Normal), &[]), [Metallic, Normal]);
        f.project.layer_mut(low).unwrap().height_mask.enabled = true;
        assert_eq!(wanted(&f, Job::Content(Normal), &[]), [Metallic, Height, Normal]);

        // A layer lit by its material reads every channel
        content_fx(&mut f, reader, EffectKind::Filter(Filter::PbrValidate(PbrValidate::LIBRARY)));
        assert_eq!(wanted(&f, Job::Content(Normal), &[]), channels);
    }

    /// A fill under a checker mask, with an anchor point the stack below records, and over it an empty layer on three
    /// channels with levels and then an inverting graph filter reading the stack (its effect 1)
    fn graph_filter_over_a_checker(graphs: &mut GraphStore) -> (Fixture, LayerId) {
        use Channel::{BaseColor, Metallic, Roughness};
        let invert = graphs.add_text(crate::graphs::tests::INVERT);
        let mut f = fixture();
        f.project.rules.blend = BlendRules::Measured;

        // Below: a fill under a checker mask, with an anchor point the stack below records
        let low = fill_layer(&mut f.project, [0.2, 0.4, 0.6], 0.7);
        let layer = f.project.layer_mut(low).unwrap();
        layer.channels.insert(Metallic, ChannelBlend { mode: BlendMode::Normal, opacity: 1.0 });
        if let LayerKind::Fill(fill) = &mut layer.kind {
            fill.sources.insert(Metallic, Source::Uniform([0.6; 3]));
        }
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects.push(Effect::new(
            f.project.alloc_id(),
            EffectKind::Fill {
                source: Source::Procedural { pattern: Procedural::new(ProceduralKind::Checker), low: [0.25; 3], high: [1.0; 3], ramp: Vec::new() },
                projection: Projection::default(),
                sampling: Default::default(),
            },
        ));
        f.project.layer_mut(low).unwrap().mask = Some(mask);
        content_fx(&mut f, low, EffectKind::Anchor);

        // The layer: an empty effect layer on three channels, levels and then a graph filter reading the stack
        let top = f.project.alloc_id();
        let mut layer = Layer::new(top, "Filter", LayerKind::Paint, &[BaseColor, Roughness, Metallic]);
        for channel in [BaseColor, Roughness, Metallic] {
            layer.channels.insert(channel, ChannelBlend { mode: BlendMode::Passthrough, opacity: 0.75 });
        }
        let top = f.project.insert_layer(0, layer, None, false).unwrap();
        content_fx(&mut f, top, EffectKind::Levels(Levels { out_low: 0.2, ..Levels::default() }));
        let mut filter = GraphRef::new(invert, "invert");
        filter.inputs.insert(0, GraphInput::Stack { channel: None });
        content_fx(&mut f, top, EffectKind::Graph { graph: filter, projection: Projection::default() });
        (f, top)
    }

    #[test]
    fn a_layers_channels_evaluate_the_stack_below_a_graph_filter_together_as_each_alone() {
        use Channel::{BaseColor, Height, Metallic, Normal, Roughness};
        let channels = [BaseColor, Roughness, Metallic, Height, Normal];
        let (mut f, top) = graph_filter_over_a_checker(&mut GraphStore::default());

        let images = ImageStore::default();
        let inp = inputs(&f, &images, None);
        let projectors = ProjectorDepthCache::default();
        let inp = EvaluationInputs::new(&inp, &projectors);
        let (below, place, region) = (Fields::new(), DrawPlacement::default(), (0, 0, 64, 64));
        let batch = stack_batch(&inp, &channels, &below, (top, place), BaseColor, region);
        assert_eq!(batch, [BaseColor, Roughness, Metallic], "the channels after it reaching the same filter");
        assert_eq!(stack_batch(&inp, &channels, &below, (top, place), Roughness, region), [Roughness, Metallic], "not the ones before");

        // Bit for bit what each channel evaluated alone gives, the stack below read on each
        let together = stack_regions(&inp, &channels, &below, (top, place), &batch, 1, region);
        assert_eq!(together.len(), batch.len());
        for (channel, (values, cover, recorded)) in batch.iter().zip(&together) {
            let (alone, alone_cover, _) = stack_region(&inp, &channels, &below, (top, place), Job::Content(*channel), 1, region, None, &[]);
            let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(values), bits(&alone), "{channel:?}");
            assert_eq!(bits(cover), bits(&alone_cover), "{channel:?}");
            assert!(recorded.is_empty());
            let distinct: std::collections::BTreeSet<u32> = values.chunks(4).map(|texel| texel[0].to_bits()).collect();
            assert!(distinct.len() > 1, "{channel:?} reads the checker below: {distinct:?}");
        }

        // A channel built already, or one whose filters reach further, is not evaluated with it
        let key = FieldKey::content(top, Roughness, place.offset);
        let built: Fields = [(
            key,
            Arc::new(Field { x0: 0, y0: 0, w: 1, h: 1, comps: 4, data: FieldData::F32(vec![0.0; 4]), grey: false, anchor_stages: Vec::new(), shared: false }),
        )]
        .into();
        assert_eq!(stack_batch(&inp, &channels, &built, (top, place), BaseColor, region), [BaseColor, Metallic]);
        drop(inp);
        let blur = f.project.alloc_id();
        let mut blurred = Effect::new(blur, EffectKind::Filter(Filter::Blur { radius: 4.0, wrap: false }));
        blurred.off_channels = [BaseColor, Roughness].into();
        f.project.layer_mut(top).unwrap().content_effects.push(blurred);
        let inp = inputs(&f, &images, None);
        let inp = EvaluationInputs::new(&inp, &projectors);
        assert_eq!(stack_batch(&inp, &channels, &below, (top, place), BaseColor, region), [BaseColor, Roughness]);

        // Height To Normal reads the Height's field: every channel alone
        drop(inp);
        content_fx(&mut f, top, EffectKind::Filter(Filter::HeightToNormal(HeightToNormal::LIBRARY)));
        let inp = inputs(&f, &images, None);
        let inp = EvaluationInputs::new(&inp, &projectors);
        assert_eq!(stack_batch(&inp, &channels, &below, (top, place), BaseColor, region), [BaseColor]);
    }

    #[test]
    fn a_batchs_channels_cook_a_graph_filter_alongside_the_first_as_each_alone() {
        use Channel::{BaseColor, Height, Metallic, Normal, Roughness};
        let channels = [BaseColor, Roughness, Metallic, Height, Normal];
        let region = (0, 0, 64, 64);
        // Each run on a graph store of its own (nothing cooked before), the filter on `order`'s channels one after another:
        // what each gives, and how many channels the first kept cooks for
        let run = |order: &[Channel]| {
            let mut graphs = GraphStore::default();
            let (f, top) = graph_filter_over_a_checker(&mut graphs);
            let images = ImageStore::default();
            let inp = Inputs {
                project: &f.project,
                ts: 0,
                mesh: &f.mesh,
                gbuf: &f.gbuf,
                pixels: &f.pixels,
                baked: &f.baked,
                block_scales: f.project.texture_sets[0].block_scales(),
                preview: None,
                images: &images,
                graphs: &graphs,
                bounds: f.mesh.bounds(),
            };
            let projectors = ProjectorDepthCache::default();
            let inp = EvaluationInputs::new(&inp, &projectors);
            let effect = &f.project.content_layer(top).unwrap().content_effects[1];
            let (below, place) = (Fields::new(), DrawPlacement::default());
            let mut kept = 0;
            let mut given = Vec::new();
            for (n, &channel) in order.iter().enumerate() {
                let (values, exact) = graph_region(&inp, &channels, &below, (top, place), Job::Content(channel), 1, effect, region, None).unwrap();
                assert!(exact, "{channel:?}");
                if n == 0 {
                    kept = inp.graph_batches.lock().unwrap().len();
                }
                // the graph ran: inverted, not the stack under it
                let (stack, _, _) = stack_region(&inp, &channels, &below, (top, place), Job::Content(channel), 1, region, None, &[]);
                assert_ne!(values, stack, "{channel:?}");
                let distinct: std::collections::BTreeSet<u32> = values.chunks(4).map(|texel| texel[0].to_bits()).collect();
                assert!(distinct.len() > 1, "{channel:?} reads the checker below: {distinct:?}");
                given.push(values.iter().map(|value| value.to_bits()).collect::<Vec<_>>());
            }
            let left = inp.graph_batches.lock().unwrap().len();
            (given, kept, left)
        };

        let (together, kept, left) = run(&[BaseColor, Roughness, Metallic]);
        assert_eq!((kept, left), (2, 0), "Roughness and Metallic cooked with Base Color, and taken");
        for (channel, given) in [BaseColor, Roughness, Metallic].into_iter().zip(&together) {
            let (alone, _, _) = run(&[channel]);
            assert_eq!(given, &alone[0], "{channel:?}: bit for bit what it gives alone");
        }
    }

    #[test]
    fn a_compares_histogram_reads_the_compares_under_it_against_the_stack() {
        let mut f = fixture();
        fill_layer(&mut f.project, [0.5; 3], 0.8);
        let top = fill_layer(&mut f.project, [1.0; 3], 0.2);
        let compare = |left, right| EffectKind::Compare {
            op: CompareOp::GreaterThan,
            value: 0.5,
            tolerance: 0.0,
            left,
            right,
            channel: Channel::Roughness,
            hardness: 1.0,
        };
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects.push(Effect::new(f.project.alloc_id(), compare(CompareSource::LayersBelow, CompareSource::Constant)));
        let reader = Effect::new(f.project.alloc_id(), compare(CompareSource::ThisMask, CompareSource::Constant));
        let reader_id = reader.id;
        mask.effects.push(reader);
        f.project.layer_mut(top).unwrap().mask = Some(mask);
        let images = ImageStore::default();

        let [mask_so_far, _] = compare_histograms(&inputs(&f, &images, None), reader_id, 4).unwrap();

        // The roughness below (0.8) passes the first compare everywhere: the mask so far is white
        let white = *mask_so_far.last().unwrap();

        assert!(white > 0 && mask_so_far.iter().sum::<u32>() == white, "{mask_so_far:?}");
    }

    #[test]
    fn color_match_reads_the_anchor_in_either_image_input() {
        let mut fixture = fixture();
        let original_color = [0.6, 0.19, 0.09];
        let target_color = [0.1, 0.3, 0.8];
        let lower = fill_layer(&mut fixture.project, original_color, 0.5);
        let anchor = content_fx(&mut fixture, lower, EffectKind::Anchor);
        let upper = fill_layer(&mut fixture.project, original_color, 0.5);
        let source = Source::Anchor { anchor, channel: Channel::BaseColor, ramp: Vec::new() };

        let matcher = ColorMatch { source_mode: SourceColorMode::Input, target_color, custom_variation: false, ..ColorMatch::LIBRARY };
        let effect_id = content_fx(&mut fixture, upper, EffectKind::Filter(Filter::ColorMatch(matcher)));
        let effect = fixture.project.effect_mut(effect_id).unwrap();
        effect.inputs.insert(ImageInput::SOURCE_INPUT.id.to_owned(), source.clone());

        let from_anchor = run(&fixture, None).value(Channel::BaseColor, 30, 30);

        assert!(close(from_anchor, target_color), "{from_anchor:?}");

        let effect = fixture.project.effect_mut(effect_id).unwrap();
        effect.kind = EffectKind::Filter(Filter::ColorMatch(ColorMatch {
            source_mode: SourceColorMode::Parameter,
            source_color: original_color,
            target_mode: TargetColorMode::ImageInput,
            ..matcher
        }));
        effect.inputs.clear();
        effect.inputs.insert(ImageInput::TARGET_INPUT.id.to_owned(), source);

        let to_anchor = run(&fixture, None).value(Channel::BaseColor, 30, 30);

        assert!(close(to_anchor, original_color), "{to_anchor:?}");
    }

    #[test]
    fn a_histogram_shares_one_field_of_a_stage_reading_the_whole_set() {
        let mut f = fixture();
        let id = fill_layer(&mut f.project, [0.5; 3], 0.5);
        let matcher = ColorMatch { source_mode: SourceColorMode::Average, ..ColorMatch::LIBRARY };
        content_fx(&mut f, id, EffectKind::Filter(Filter::ColorMatch(matcher)));
        let images = ImageStore::default();
        let inp = inputs(&f, &images, None);
        let channels = f.project.texture_set(0).unwrap().channel_list();

        let projectors = ProjectorDepthCache::default();
        let inputs = EvaluationInputs::new(&inp, &projectors);

        let shared = shared_histogram_fields(&inputs, &channels, &all_tiles(64, 64));

        assert!(
            shared.is_some_and(|fields| fields.contains_key(&FieldKey::content(id, Channel::BaseColor, ContentsOffset::NONE))),
            "every sampled tile reads one field"
        );
    }

    #[test]
    fn masks_reading_nothing_below_built_side_by_side_are_those_built_one_by_one() {
        let mut f = fixture();
        // Fields for one tile at the middle of many: each mask's reach (and the reader's above it) sizes its region
        f.gbuf = UvGBuffer::new(&f.mesh, 0, 8 * TILE, 8 * TILE).unwrap();
        let filtered_checker = |f: &mut Fixture, filter: EffectKind| {
            let mut mask = Mask::new(MaskBackground::Black);
            let pattern = Procedural::new(ProceduralKind::Checker);
            let source = Source::Procedural { pattern, low: [0.0; 3], high: [1.0; 3], ramp: Vec::new() };
            mask.effects.push(Effect::new(f.project.alloc_id(), EffectKind::Fill { source, projection: Projection::default(), sampling: Default::default() }));
            mask.effects.push(Effect::new(f.project.alloc_id(), filter));
            mask
        };
        let mut own = Vec::new();
        let bottom = fill_layer(&mut f.project, [0.2; 3], 0.3);
        f.project.layer_mut(bottom).unwrap().mask = Some(filtered_checker(&mut f, EffectKind::Filter(Filter::Blur { radius: 16.0, wrap: false })));
        own.push(bottom);
        // Reads the roughness below it, blurred: built on the walk, and the masks under it are built wider for it
        let reader = fill_layer(&mut f.project, [0.6; 3], 0.6);
        let compare = EffectKind::Compare {
            op: CompareOp::GreaterThan,
            value: 0.4,
            tolerance: 0.0,
            left: CompareSource::LayersBelow,
            right: CompareSource::Constant,
            channel: Channel::Roughness,
            hardness: 1.0,
        };
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects.push(Effect::new(f.project.alloc_id(), compare));
        mask.effects.push(Effect::new(f.project.alloc_id(), EffectKind::Filter(Filter::Blur { radius: 24.0, wrap: false })));
        f.project.layer_mut(reader).unwrap().mask = Some(mask);
        for (radius, rough) in [(32.0, 0.9), (64.0, 0.1)] {
            let id = fill_layer(&mut f.project, [rough; 3], rough);
            f.project.layer_mut(id).unwrap().mask = Some(filtered_checker(&mut f, EffectKind::Filter(Filter::Blur { radius, wrap: false })));
            own.push(id);
        }
        // Reads nothing below, but its graph filter nests another: built on the walk
        let invert = crate::graphs::tests::INVERT;
        let mut inner = GraphRef::new(texturecraft_core::text_key(invert), "invert");
        inner.inputs.insert(0, GraphInput::Stack { channel: None });
        let mut outer = GraphRef::new(texturecraft_core::text_key(invert), "invert");
        outer.inputs.insert(0, GraphInput::Nested(Box::new(inner)));
        let nesting = fill_layer(&mut f.project, [0.4; 3], 0.4);
        let mut mask = filtered_checker(&mut f, EffectKind::Filter(Filter::Blur { radius: 16.0, wrap: false }));
        mask.effects.push(Effect::new(f.project.alloc_id(), EffectKind::Graph { graph: outer, projection: Projection::default() }));
        f.project.layer_mut(nesting).unwrap().mask = Some(mask);

        // Every field's region and values (bits), as the stack's fields come one way or the other
        let fields = |one_by_one: bool| {
            let images = ImageStore::default();
            let mut graphs = GraphStore::default();
            graphs.add_text(invert);
            let inp = Inputs {
                project: &f.project,
                ts: 0,
                mesh: &f.mesh,
                gbuf: &f.gbuf,
                pixels: &f.pixels,
                baked: &f.baked,
                block_scales: f.project.texture_sets[0].block_scales(),
                preview: None,
                images: &images,
                graphs: &graphs,
                bounds: f.mesh.bounds(),
            };
            OWN_MASKS_ONE_BY_ONE.with(|switch| switch.set(one_by_one));
            OWN_MASKS_SIDE_BY_SIDE.with(|count| count.set(0));
            let fields = neighbourhood_fields(&inp, &[Channel::BaseColor, Channel::Roughness], &[(3, 3)]);
            OWN_MASKS_ONE_BY_ONE.with(|switch| switch.set(false));
            let built = OWN_MASKS_SIDE_BY_SIDE.with(std::cell::Cell::get);
            let bits: std::collections::BTreeMap<String, (u32, u32, u32, u32, Vec<u32>)> = fields
                .iter()
                .map(|(key, field)| {
                    let values = (field.y0..field.y0 + field.h)
                        .flat_map(|y| (field.x0..field.x0 + field.w).map(move |x| (x, y)))
                        .flat_map(|(x, y)| field.get(x, y).unwrap_or([f32::NAN; 4]))
                        .map(f32::to_bits)
                        .collect();
                    (format!("{key:?}"), (field.x0, field.y0, field.w, field.h, values))
                })
                .collect();
            (bits, built)
        };
        let (side_by_side, built) = fields(false);
        let (one_by_one, none) = fields(true);

        assert_eq!((built, none), (own.len(), 0));
        assert_eq!(side_by_side.len(), 5, "{:?}", side_by_side.keys());
        for id in own.into_iter().chain([nesting]) {
            let key = format!("{:?}", FieldKey::mask(id, ContentsOffset::NONE));
            let (.., values) = &side_by_side[&key];
            let distinct: std::collections::BTreeSet<&u32> = values.iter().collect();
            assert!(distinct.len() > 8, "{key}: the blurred checker");
        }
        assert!(side_by_side == one_by_one);
    }

    #[test]
    fn a_filtered_mask_compares_the_layers_filtered_content() {
        let mut f = fixture();
        fill_layer(&mut f.project, [0.5; 3], 0.5);
        let top = fill_layer(&mut f.project, [1.0; 3], 0.9);
        content_fx(&mut f, top, EffectKind::Filter(Filter::EdgeDetect { width: 64.0 }));
        let compare = EffectKind::Compare {
            op: CompareOp::GreaterThan,
            value: 0.7,
            tolerance: 0.0,
            left: CompareSource::ThisLayer,
            right: CompareSource::Constant,
            channel: Channel::Roughness,
            hardness: 1.0,
        };
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects.push(Effect::new(f.project.alloc_id(), compare));
        mask.effects.push(Effect::new(f.project.alloc_id(), EffectKind::Filter(Filter::Blur { radius: 2.0, wrap: true })));
        f.project.layer_mut(top).unwrap().mask = Some(mask);

        let color = run(&f, None).value(Channel::BaseColor, 30, 30);

        // Uniform roughness 0.9 has no edges: black after the edge detection, it fails the compare and the layer below shows
        assert!(close(color, [0.5; 3]), "{color:?}");
    }

    #[test]
    fn a_compare_mask_blends_onto_the_mask_with_its_blend_mode() {
        let mut f = fixture();
        fill_layer(&mut f.project, [0.5; 3], 0.8);
        let top = fill_layer(&mut f.project, [1.0; 3], 0.2);

        // The roughness below (0.8) passes everywhere, but a white compare multiplied onto a black mask stays black
        let mut compare = Effect::new(
            f.project.alloc_id(),
            EffectKind::Compare {
                op: CompareOp::GreaterThan,
                value: 0.5,
                tolerance: 0.0,
                left: CompareSource::LayersBelow,
                right: CompareSource::Constant,
                channel: Channel::Roughness,
                hardness: 1.0,
            },
        );
        compare.blend = BlendMode::Multiply;
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects.push(compare);
        f.project.layer_mut(top).unwrap().mask = Some(mask);

        let color = run(&f, None).value(Channel::BaseColor, 30, 30);

        assert!(close(color, [0.5; 3]), "the layer under shows: {color:?}");
    }

    #[test]
    fn geometry_masks_show_layers_on_chosen_parts_only() {
        let mut f = fixture();

        // The plane's material spans both triangle groups
        let n = f.mesh.indices.len() as u32 / 6 * 3;
        f.mesh.submeshes = vec![
            texturecraft_geom::SubMesh { name: "Lid".into(), material: 0, start: 0, count: n },
            texturecraft_geom::SubMesh { name: "Body".into(), material: 0, start: n, count: f.mesh.indices.len() as u32 - n },
        ];
        let id = fill_layer(&mut f.project, [1.0, 0.0, 0.0], 0.2);
        let red = |f: &Fixture| {
            let out = run(f, None);
            (0..64 * 64).filter(|i| close(out.value(Channel::BaseColor, i % 64, i / 64), [1.0, 0.0, 0.0])).count()
        };
        let all = red(&f);
        f.project.layer_mut(id).unwrap().geometry_mask = Some(GeometryMask::Parts(vec!["Lid".into()]));
        let lid = red(&f);
        f.project.layer_mut(id).unwrap().geometry_mask = Some(GeometryMask::Parts(vec!["Body".into()]));
        let body = red(&f);
        assert!(lid > 0 && body > 0 && lid + body == all, "{lid} + {body} of {all}");
        f.project.layer_mut(id).unwrap().geometry_mask = Some(GeometryMask::Parts(Vec::new()));
        assert_eq!(red(&f), 0, "no parts: hidden everywhere");
    }

    #[test]
    fn geometry_masks_by_uv_tile_show_layers_on_chosen_atlas_blocks_only() {
        let mut f = fixture();
        let id = fill_layer(&mut f.project, [1.0, 0.0, 0.0], 0.2);
        let red = |f: &Fixture| {
            let out = run(f, None);
            (0..64 * 64).filter(|i| close(out.value(Channel::BaseColor, i % 64, i / 64), [1.0, 0.0, 0.0])).map(|i| i % 64).collect::<Vec<_>>()
        };
        let all = red(&f).len();
        assert!(all > 0);
        // A set without UV tiles is tile 1001.
        f.project.layer_mut(id).unwrap().geometry_mask = Some(GeometryMask::UvTiles(vec![1001]));
        assert_eq!(red(&f).len(), all);
        f.project.layer_mut(id).unwrap().geometry_mask = Some(GeometryMask::UvTiles(vec![1002]));
        assert!(red(&f).is_empty(), "tile 1002 is not in a classic set");
        // Two tiles side by side: the right half of the atlas is tile 1002.
        f.project.texture_sets[0].uv_tiles = vec![1001, 1002];
        let right = red(&f);
        assert!(!right.is_empty() && right.iter().all(|x| *x >= 32), "only the right block");
        f.project.layer_mut(id).unwrap().geometry_mask = Some(GeometryMask::UvTiles(vec![1001]));
        assert!(red(&f).iter().all(|x| *x < 32));
    }

    #[test]
    fn placeholder_effects_pass_content_and_masks_through() {
        let mut f = fixture();
        let id = fill_layer(&mut f.project, [0.25, 0.5, 0.75], 0.4);
        let before = run(&f, None);
        content_fx(&mut f, id, EffectKind::Placeholder { label: "Filter \"x\"".into(), reason: "not computed".into() });
        f.project.layer_mut(id).unwrap().mask =
            Some(Mask { effects: vec![Effect::placeholder(LayerId(900), "Generator \"y\"", "not computed")], ..Mask::new(MaskBackground::White) });
        let after = run(&f, None);
        for (x, y) in [(5, 5), (30, 40), (60, 10)] {
            assert_eq!(before.value(Channel::BaseColor, x, y), after.value(Channel::BaseColor, x, y));
            assert_eq!(before.value(Channel::Roughness, x, y), after.value(Channel::Roughness, x, y));
        }
    }

    #[test]
    fn content_paint_and_fill_effects_add_to_layers() {
        let mut f = fixture();
        let id = f.project.alloc_id();
        f.project.insert_layer(0, Layer::new(id, "P", LayerKind::Paint, &[Channel::BaseColor, Channel::Roughness]), None, false).unwrap();
        let mut material = Fill::default();
        material.sources.insert(Channel::Roughness, Source::Uniform([0.2; 3]));
        content_fx(&mut f, id, EffectKind::Material(material));
        let paint = content_fx(&mut f, id, EffectKind::Paint);

        // Roughness 0.9 is painted at half coverage
        f.pixels.layer_mut(paint, Channel::Roughness, (64, 64)).set(3, 3, &[to_u16(0.45), to_u16(0.5)]);
        let out = run(&f, None);

        assert!(close(out.value(Channel::Roughness, 10, 10), [0.2; 3]), "the fill effect covers the empty paint layer");
        assert!(close(out.value(Channel::Roughness, 3, 3), [0.55; 3]), "{:?}", out.value(Channel::Roughness, 3, 3));
        assert!(close(out.value(Channel::BaseColor, 3, 3), [0.5; 3]), "channels without a source stay untouched");

        // Flattening bakes in the content effects
        let images = ImageStore::default();
        let inp = inputs(&f, &images, None);
        let flat = flatten_layer(&inp, id, &all_tiles(64, 64)).unwrap();

        assert!(flat.iter().all(|(c, _, _)| *c == Channel::Roughness));

        let (_, _, data) = flat.iter().find(|(_, t, _)| *t == (0, 0)).unwrap();
        let o = 3 * TILE as usize + 3;
        assert!((from_u16(data[o * 2]) - 0.55).abs() < 1e-3 && (from_u16(data[o * 2 + 1]) - 1.0).abs() < 1e-3);
    }

    #[test]
    fn anchors_feed_masks_above_in_stack_order() {
        let mut f = fixture();
        let low = f.project.alloc_id();
        let mut fill = Fill::default();
        fill.sources.insert(Channel::Height, Source::Uniform([0.4; 3]));
        f.project.insert_layer(0, Layer::new(low, "Low", LayerKind::Fill(fill), &[Channel::Height]), None, false).unwrap();
        let anchor = content_fx(&mut f, low, EffectKind::Anchor);
        let top = fill_layer(&mut f.project, [1.0; 3], 0.5);
        let mut mask = Mask::new(MaskBackground::Black);
        let source = Source::Anchor { anchor, channel: Channel::Height, ramp: Vec::new() };
        mask.effects.push(Effect::new(f.project.alloc_id(), EffectKind::Fill { source, projection: Projection::default(), sampling: Default::default() }));
        f.project.layer_mut(top).unwrap().mask = Some(mask.clone());

        assert!(close(run(&f, None).value(Channel::BaseColor, 5, 5), [0.7; 3]));

        // The field pre-pass reads anchors under blur, preserving flat height
        mask.effects.push(Effect::new(f.project.alloc_id(), EffectKind::Filter(Filter::Blur { radius: 32.0, wrap: false })));
        f.project.layer_mut(top).unwrap().mask = Some(mask);

        assert!(close(run(&f, None).value(Channel::BaseColor, 5, 5), [0.7; 3]));

        // An anchor above its reader is not evaluated yet, so it reads the channel default
        f.project.move_layer(low, 1).unwrap();

        assert!(close(run(&f, None).value(Channel::BaseColor, 5, 5), [0.5; 3]));
    }

    /// A white fill layer on top whose mask reads `anchor` (any channel: a mask anchor is gray)
    fn anchor_reader(fixture: &mut Fixture, anchor: LayerId) -> LayerId {
        let top = fill_layer(&mut fixture.project, [1.0; 3], 0.5);
        let mut mask = Mask::new(MaskBackground::Black);
        let source = Source::Anchor { anchor, channel: Channel::Roughness, ramp: Vec::new() };
        mask.effects
            .push(Effect::new(fixture.project.alloc_id(), EffectKind::Fill { source, projection: Projection::default(), sampling: Default::default() }));
        fixture.project.layer_mut(top).unwrap().mask = Some(mask);
        top
    }

    #[test]
    fn mask_anchors_record_the_mask_value_at_their_place() {
        let mut fixture = fixture();
        let low = fill_layer(&mut fixture.project, [0.0; 3], 0.5);
        let (gray, anchor, full) = (fixture.project.alloc_id(), fixture.project.alloc_id(), fixture.project.alloc_id());
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects
            .push(Effect::new(gray, EffectKind::Fill { source: Source::Uniform([0.4; 3]), projection: Projection::default(), sampling: Default::default() }));
        mask.effects.push(Effect::new(anchor, EffectKind::Anchor));
        mask.effects
            .push(Effect::new(full, EffectKind::Fill { source: Source::Uniform([1.0; 3]), projection: Projection::default(), sampling: Default::default() }));
        fixture.project.layer_mut(low).unwrap().mask = Some(mask.clone());
        anchor_reader(&mut fixture, anchor);

        // The low layer shows fully (black), the top one at the 0.4 the anchor recorded
        assert!(close(run(&fixture, None).value(Channel::BaseColor, 5, 5), [0.4; 3]));

        // Under a blur precomputed over the region the anchor still records its own place
        mask.effects.push(Effect::new(fixture.project.alloc_id(), EffectKind::Filter(Filter::Blur { radius: 32.0, wrap: false })));
        fixture.project.layer_mut(low).unwrap().mask = Some(mask.clone());
        let color = run(&fixture, None).value(Channel::BaseColor, 5, 5);

        assert!(close(color, [0.4; 3]), "{color:?}");

        // An empty paint layer still records its mask anchor for the layer above
        fixture.project.layer_mut(low).unwrap().kind = LayerKind::Paint;
        let color = run(&fixture, None).value(Channel::BaseColor, 5, 5);

        assert!(close(color, [0.7; 3]), "{color:?}");
    }

    #[test]
    fn mask_anchor_between_filters_keeps_the_filtered_value() {
        let mut fixture = fixture();
        fixture.gbuf = UvGBuffer::new(&fixture.mesh, 0, 128, 128).unwrap();
        fixture.project.texture_sets[0].resolution = 128;
        let lower = fill_layer(&mut fixture.project, [0.0; 3], 1.0);
        let anchor = fixture.project.alloc_id();
        let mut mask = Mask::new(MaskBackground::Black);
        let checker = Source::Procedural { pattern: Procedural::new(ProceduralKind::Checker), low: [0.0; 3], high: [1.0; 3], ramp: Vec::new() };
        mask.effects.push(Effect::new(
            fixture.project.alloc_id(),
            EffectKind::Fill { source: checker, projection: Projection::default(), sampling: Default::default() },
        ));
        mask.effects.push(Effect::new(fixture.project.alloc_id(), EffectKind::Filter(Filter::Blur { radius: 64.0, wrap: false })));
        mask.effects.push(Effect::new(anchor, EffectKind::Anchor));
        fixture.project.layer_mut(lower).unwrap().mask = Some(mask.clone());
        let reader = anchor_reader(&mut fixture, anchor);
        let texels: Vec<_> = (0..128).map(|x| (x, 63)).collect();
        let expected = assert_sparse_mask_matches_image(&fixture, reader, &texels).unwrap();

        assert!(expected.iter().any(|value| *value > 0.1 && *value < 0.9), "the anchor records a softened checker");

        mask.effects.push(Effect::new(fixture.project.alloc_id(), EffectKind::Filter(Filter::Blur { radius: 128.0, wrap: false })));
        fixture.project.layer_mut(lower).unwrap().mask = Some(mask);
        let actual = assert_sparse_mask_matches_image(&fixture, reader, &texels).unwrap();

        assert_eq!(actual, expected, "a filter above the anchor must not change its recorded value");
    }

    #[test]
    fn a_content_anchor_records_the_blur_below_it() {
        let mut fixture = fixture();
        let low = fixture.project.alloc_id();
        let mut fill = Fill::default();
        let checker = Source::Procedural { pattern: Procedural::new(ProceduralKind::Checker), low: [0.0; 3], high: [1.0; 3], ramp: Vec::new() };
        fill.sources.insert(Channel::BaseColor, checker);
        let layer = Layer::new(low, "Checker", LayerKind::Fill(fill), &[Channel::BaseColor]);
        fixture.project.insert_layer(0, layer, None, false).unwrap();
        content_fx(&mut fixture, low, EffectKind::Filter(Filter::Blur { radius: 96.0, wrap: false }));
        let anchor = content_fx(&mut fixture, low, EffectKind::Anchor);
        let reader = fixture.project.alloc_id();
        let mut read = Fill::default();
        read.sources.insert(Channel::BaseColor, Source::Anchor { anchor, channel: Channel::BaseColor, ramp: Vec::new() });
        let layer = Layer::new(reader, "Reader", LayerKind::Fill(read), &[Channel::BaseColor]);
        fixture.project.insert_layer(0, layer, None, false).unwrap();
        let before = run(&fixture, None);

        content_fx(&mut fixture, low, EffectKind::Filter(Filter::Blur { radius: 160.0, wrap: false }));
        let after = run(&fixture, None);

        for x in 0..64 {
            assert_eq!(before.value(Channel::BaseColor, x, 32), after.value(Channel::BaseColor, x, 32));
        }
    }

    #[test]
    fn an_anchor_between_content_effects_keeps_the_layers_own_lighting() {
        let mut fixture = fixture();
        let low = fixture.project.alloc_id();
        let mut fill = Fill::default();

        // A gray (sRGB 140) dim for a metal but valid for a dielectric: PBR Validate turns it red only with the layer's own metal
        let dim_metal = [0.26; 3];
        fill.sources.insert(Channel::BaseColor, Source::Uniform(dim_metal));
        fill.sources.insert(Channel::Metallic, Source::Uniform([1.0; 3]));
        let layer = Layer::new(low, "Metal", LayerKind::Fill(fill), &[Channel::BaseColor, Channel::Metallic]);
        fixture.project.insert_layer(0, layer, None, false).unwrap();
        content_fx(&mut fixture, low, EffectKind::Filter(Filter::PbrValidate(PbrValidate::LIBRARY)));
        let anchor = content_fx(&mut fixture, low, EffectKind::Anchor);
        let reader = fixture.project.alloc_id();
        let mut read = Fill::default();
        read.sources.insert(Channel::BaseColor, Source::Anchor { anchor, channel: Channel::BaseColor, ramp: Vec::new() });
        let layer = Layer::new(reader, "Reader", LayerKind::Fill(read), &[Channel::BaseColor]);
        fixture.project.insert_layer(0, layer, None, false).unwrap();
        let uncut = run(&fixture, None).value(Channel::BaseColor, 5, 5);

        // An effect above the anchor cuts the content stack there: the cut is checked against the same metal
        content_fx(&mut fixture, low, EffectKind::Levels(Default::default()));
        let cut = run(&fixture, None).value(Channel::BaseColor, 5, 5);

        assert!(close(uncut, PbrValidate::INVALID), "{uncut:?}");
        assert!(close(cut, uncut), "{cut:?}");
    }

    #[test]
    fn histogram_counts_the_result_after_pbr_validate() {
        let mut fixture = fixture();
        let metal_layer = fixture.project.alloc_id();
        let mut metal = Fill::default();
        metal.sources.insert(Channel::Metallic, Source::Uniform([1.0; 3]));
        let layer = Layer::new(metal_layer, "Metal", LayerKind::Fill(metal), &[Channel::Metallic]);
        fixture.project.insert_layer(0, layer, None, false).unwrap();

        let color_layer = fill_layer(&mut fixture.project, [0.26; 3], 0.5);
        fixture.project.layer_mut(color_layer).unwrap().channels.remove(&Channel::Metallic);
        content_fx(&mut fixture, color_layer, EffectKind::Filter(Filter::PbrValidate(PbrValidate::LIBRARY)));
        let levels = content_fx(&mut fixture, color_layer, EffectKind::Levels(Default::default()));
        let images = ImageStore::default();

        let histogram = effect_histogram(&inputs(&fixture, &images, None), levels, Channel::BaseColor, 16).unwrap();

        let [red, green, blue] = histogram.components.as_slice() else { panic!("expected RGB bins") };
        let samples = red.iter().sum::<u32>();
        assert!(samples > 0);
        assert_eq!(red.last(), Some(&samples));
        assert_eq!(green.first(), Some(&samples));
        assert_eq!(blue.first(), Some(&samples));
    }

    #[test]
    fn a_filter_and_a_flatten_above_pbr_validate_keep_the_layers_own_metal() {
        let mut fixture = fixture();
        let id = fixture.project.alloc_id();
        let mut fill = Fill::default();
        fill.sources.insert(Channel::BaseColor, Source::Uniform([0.26; 3]));
        fill.sources.insert(Channel::Metallic, Source::Uniform([1.0; 3]));
        let layer = Layer::new(id, "Metal", LayerKind::Fill(fill), &[Channel::BaseColor, Channel::Metallic]);
        fixture.project.insert_layer(0, layer, None, false).unwrap();
        content_fx(&mut fixture, id, EffectKind::Filter(Filter::PbrValidate(PbrValidate::LIBRARY)));
        let images = ImageStore::default();
        let flat = flatten_layer(&inputs(&fixture, &images, None), id, &all_tiles(64, 64)).unwrap();
        content_fx(&mut fixture, id, EffectKind::Filter(Filter::Blur { radius: 4.0, wrap: false }));

        let blurred = run(&fixture, None).value(Channel::BaseColor, 30, 30);

        // A dim gray is valid for a dielectric only: the layer's metal makes it red in the filter's prepass and in the flattened layer
        assert!(close(blurred, PbrValidate::INVALID), "{blurred:?}");

        let (_, _, data) = flat.iter().find(|(channel, tile, _)| *channel == Channel::BaseColor && *tile == (0, 0)).unwrap();
        let texel = (30 * TILE as usize + 30) * 4;
        let flattened: [f32; 3] = std::array::from_fn(|i| from_u16(data[texel + i]));
        assert!(flattened.iter().zip(PbrValidate::INVALID).all(|(value, invalid)| (value - invalid).abs() < 1e-3), "{flattened:?}");
    }

    #[test]
    fn a_micro_height_read_from_an_anchor_follows_its_raised_region() {
        let mut fixture = fixture();
        fixture.baked = BakedMaps { resolution: 64, maps: [(BakedMap::Curvature, Arc::new(vec![0.5; 64 * 64].into()))].into() };
        let disc = (0..64 * 64)
            .map(|index| {
                let (x, y) = ((index % 64) as f32 - 31.5, (index / 64) as f32 - 31.5);
                if x * x + y * y < 100.0 { [1.0; 4] } else { [0.0, 0.0, 0.0, 1.0] }
            })
            .collect();
        let images: ImageStore = [("disc".to_string(), Arc::new(ImageRes::new(64, 64, disc, false)))].into();
        let low = fixture.project.alloc_id();
        let mut fill = Fill::default();
        fill.sources.insert(Channel::Height, Source::image("disc"));
        fixture.project.insert_layer(0, Layer::new(low, "Bumps", LayerKind::Fill(fill), &[Channel::Height]), None, false).unwrap();
        let anchor = content_fx(&mut fixture, low, EffectKind::Anchor);
        let top = fill_layer(&mut fixture.project, [1.0; 3], 0.5);
        let colors = |fixture: &mut Fixture, generator: &Generator| -> Vec<f32> {
            let mut mask = Mask::new(MaskBackground::Black);
            mask.effects.push(Effect::new(LayerId(900), EffectKind::Generator(generator.clone())));
            fixture.project.layer_mut(top).unwrap().mask = Some(mask);
            let composite = run_with_images(fixture, None, &images);
            (0..64 * 64).map(|index| composite.value(Channel::BaseColor, index % 64, index / 64)[0]).collect()
        };
        let largest_change = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);

        // Curvature on its section controls, then on the earlier model a project saved before Micro Details keeps
        let section = Generator::new(GeneratorKind::Curvature);
        let earlier = Generator { section: None, level: 0.5, softness: 0.5, noise_amount: 0.0, ..section.clone() };
        for plain in [section, earlier] {
            let off = colors(&mut fixture, &plain);
            let read = Generator { micro: MicroDetails::of_anchor(GeneratorKind::Curvature, anchor, 1.0).map(Box::new), ..plain.clone() };

            let raised = colors(&mut fixture, &read);
            assert!(largest_change(&raised, &off) > 0.05, "the raised disc's rim reads as curvature");

            let mut emptied = read.clone();
            if let Some(micro) = emptied.micro.as_mut() {
                micro.height_source = None;
            }
            assert_eq!(colors(&mut fixture, &emptied), off, "without an anchor the micro details change nothing");
        }
    }

    /// A 64 × 64 disc of raised height in an image named "disc", and a fixture with a flat baked curvature for micro details to read beside
    fn micro_height_fixture() -> (Fixture, ImageStore) {
        let mut fixture = fixture();
        fixture.baked = BakedMaps { resolution: 64, maps: [(BakedMap::Curvature, Arc::new(vec![0.5; 64 * 64].into()))].into() };
        let disc = (0..64 * 64)
            .map(|index| {
                let (x, y) = ((index % 64) as f32 - 31.5, (index / 64) as f32 - 31.5);
                if x * x + y * y < 100.0 { [1.0; 4] } else { [0.0, 0.0, 0.0, 1.0] }
            })
            .collect();
        (fixture, [("disc".to_string(), Arc::new(ImageRes::new(64, 64, disc, false)))].into())
    }

    /// A Curvature generator whose Micro Height reads anchor point `anchor`
    fn reading_micro_height(anchor: LayerId) -> Generator {
        Generator { micro: MicroDetails::of_anchor(GeneratorKind::Curvature, anchor, 1.0).map(Box::new), ..Generator::new(GeneratorKind::Curvature) }
    }

    /// A height fill of `source`, with an anchor point after it: the layer's id and the anchor's
    fn anchored_height(fixture: &mut Fixture, id: LayerId, source: Source) -> (LayerId, LayerId) {
        let mut fill = Fill::default();
        fill.sources.insert(Channel::Height, source);
        let layer = fixture.project.insert_layer(0, Layer::new(id, "Height", LayerKind::Fill(fill), &[Channel::Height]), None, false).unwrap();
        (layer, content_fx(fixture, layer, EffectKind::Anchor))
    }

    fn base_color_reds(composite: &Composite) -> Vec<f32> {
        (0..64 * 64).map(|index| composite.value(Channel::BaseColor, index % 64, index / 64)[0]).collect()
    }

    #[test]
    fn micro_height_anchor_is_read_when_its_mask_is_requested_on_a_hidden_layer() {
        let (mut fixture, images) = micro_height_fixture();
        let height_layer = fixture.project.alloc_id();
        let (_, anchor) = anchored_height(&mut fixture, height_layer, Source::image("disc"));
        let top = fill_layer(&mut fixture.project, [1.0; 3], 0.5);
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects.push(Effect::new(LayerId(900), EffectKind::Generator(reading_micro_height(anchor))));
        let layer = fixture.project.layer_mut(top).unwrap();
        layer.mask = Some(mask);
        layer.visible = false;
        let sample = (28, 23);

        let hidden = mask_at(&inputs(&fixture, &images, None), top, &[sample]).unwrap();
        fixture.project.layer_mut(top).unwrap().visible = true;
        let visible = mask_at(&inputs(&fixture, &images, None), top, &[sample]).unwrap();

        assert_eq!(hidden, visible, "requested masks read their anchors whether or not their layer is displayed");
    }

    #[test]
    fn sampling_a_disabled_mask_for_painting_keeps_its_micro_height() {
        let (mut fixture, images) = micro_height_fixture();
        let height = fixture.project.alloc_id();
        let (_, anchor) = anchored_height(&mut fixture, height, Source::image("disc"));
        let reader = fill_layer(&mut fixture.project, [1.0; 3], 0.5);
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects.push(Effect::new(fixture.project.alloc_id(), EffectKind::Generator(reading_micro_height(anchor))));
        fixture.project.layer_mut(reader).unwrap().mask = Some(mask);

        let sample = |fixture: &Fixture| mask_values(&inputs(fixture, &images, None), reader, &[(0, 0)]).unwrap();
        let unfiltered = sample(&fixture);
        let blur = Effect::new(fixture.project.alloc_id(), EffectKind::Filter(Filter::Blur { radius: 8.0, wrap: false }));
        fixture.project.layer_mut(reader).unwrap().mask.as_mut().unwrap().effects.push(blur);
        let enabled = sample(&fixture);
        fixture.project.layer_mut(reader).unwrap().mask.as_mut().unwrap().enabled = false;
        let disabled = sample(&fixture);

        assert!(enabled.tile(0, 0) != unfiltered.tile(0, 0), "the blur changes the anchored mask");
        assert!(enabled.tile(0, 0).unwrap().windows(2).any(|pair| pair[0] != pair[1]));
        assert!(enabled.tile(0, 0) == disabled.tile(0, 0), "direct sampling must read the anchored mask in either state");
    }

    #[test]
    fn explicit_micro_height_mask_reads_lower_anchors_under_a_hidden_folder() {
        let (mut fixture, images) = micro_height_fixture();
        let height = fixture.project.alloc_id();
        let (_, anchor) = anchored_height(&mut fixture, height, Source::image("disc"));
        let folder = fixture.project.alloc_id();
        let reader = fixture.project.alloc_id();
        let group = LayerKind::Group { children: Vec::new(), collapsed: false, contents: Default::default(), randomized: Vec::new() };
        fixture.project.insert_layer(0, Layer::new(folder, "Folder", group, &[Channel::BaseColor]), None, false).unwrap();
        fixture.project.insert_layer(0, Layer::new(reader, "Reader", LayerKind::Fill(Fill::default()), &[Channel::BaseColor]), Some(folder), true).unwrap();
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects.push(Effect::new(LayerId(900), EffectKind::Generator(reading_micro_height(anchor))));
        fixture.project.layer_mut(reader).unwrap().mask = Some(mask);
        let read = |fixture: &Fixture| mask_texels(&inputs(fixture, &images, None), reader).unwrap();

        assert_eq!(fixture.project.locate(reader).and_then(|(_, parent, _)| parent), Some(folder));
        let visible = read(&fixture);
        fixture.project.layer_mut(folder).unwrap().visible = false;
        let hidden = read(&fixture);

        assert!(hidden.iter().zip(&visible).all(|(hidden, visible)| hidden == visible), "hiding a parent preserves the requested mask's lower external anchor");
    }

    #[test]
    fn micro_height_anchor_changes_when_its_input_image_changes() {
        let (mut fixture, mut images) = micro_height_fixture();
        let height_layer = fixture.project.alloc_id();
        let (_, anchor) = anchored_height(&mut fixture, height_layer, Source::image("disc"));
        let top = fill_layer(&mut fixture.project, [1.0; 3], 0.5);
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects.push(Effect::new(LayerId(900), EffectKind::Generator(reading_micro_height(anchor))));
        fixture.project.layer_mut(top).unwrap().mask = Some(mask);

        let raised = mask_texels(&inputs(&fixture, &images, None), top).unwrap();
        images.insert("disc".to_owned(), Arc::new(ImageRes::new(1, 1, vec![[0.0, 0.0, 0.0, 1.0]], false)));
        let flattened = mask_texels(&inputs(&fixture, &images, None), top).unwrap();

        assert!(raised.iter().zip(flattened).any(|(raised, flat)| (*raised - flat).abs() > 1e-4));
    }

    #[test]
    fn a_cropped_framed_fill_applies_its_image_alpha_once_with_alpha_coverage() {
        let mut f = fixture();
        let mut images = ImageStore::default();
        images.insert("half".to_owned(), Arc::new(ImageRes::new(1, 1, vec![[1.0, 1.0, 1.0, 0.5]], false)));
        let id = fill_layer(&mut f.project, [0.0; 3], 0.5);
        let LayerKind::Fill(fill) = &mut f.project.layer_mut(id).unwrap().kind else { panic!("fill fixture") };
        fill.sources.insert(Channel::BaseColor, Source::image("half"));
        fill.projection = Projection::Planar {
            scale: 1.0,
            axis: 1,
            offset: [0.0; 3],
            uv: Default::default(),
            projector: texturecraft_core::Projector { crop: texturecraft_core::ShapeCrop::Cropped, ..Default::default() },
            placed: Some(texturecraft_core::Decal {
                center: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
                up: [0.0, 0.0, -1.0],
                size: [4.0, 4.0],
                rotation: 0.0,
                offset: [0.0; 2],
                depth: 1.0,
                symmetry: None,
                flip: [false; 2],
            }),
        };
        let plain = run_with_images(&f, None, &images).value(Channel::BaseColor, 32, 32);
        let LayerKind::Fill(fill) = &mut f.project.layer_mut(id).unwrap().kind else { panic!("fill fixture") };
        fill.sampling.alpha_coverage = true;

        let covered = run_with_images(&f, None, &images).value(Channel::BaseColor, 32, 32);

        assert!(!close(plain, Channel::BaseColor.default_value()), "the fill lands on the plane");
        assert!(close(covered, plain), "alpha coverage {covered:?}, image alpha {plain:?}");
    }

    #[test]
    fn micro_height_uses_the_live_stroke_and_restores_the_committed_anchor_after_cancel() {
        let (mut fixture, images) = micro_height_fixture();
        let painted = fixture.project.alloc_id();
        fixture.project.insert_layer(0, Layer::new(painted, "Height paint", LayerKind::Paint, &[Channel::Height]), None, false).unwrap();
        let anchor = content_fx(&mut fixture, painted, EffectKind::Anchor);
        let reader = fill_layer(&mut fixture.project, [1.0; 3], 0.5);
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects.push(Effect::new(LayerId(900), EffectKind::Generator(reading_micro_height(anchor))));
        fixture.project.layer_mut(reader).unwrap().mask = Some(mask);

        let mut alpha = TileImage::new(64, 64, 1);
        for y in 24..40 {
            for x in 24..40 {
                alpha.set(x, y, &[u16::MAX]);
            }
        }

        let preview = StrokePreview {
            target: PaintTarget::Layer(painted),
            alpha,
            opacity: 1.0,
            erase: false,
            values: [(Channel::Height, [1.0; 3])].into_iter().collect(),
            mask_gray: MaskGray::Value(1.0),
            stencil: None,
            carried: BTreeMap::new(),
            carried_alpha: BTreeMap::new(),
            carried_mask: None,
        };
        let mut projectors = ProjectorDepthCache::default();
        let mesh = Arc::new(fixture.mesh.clone());
        let composite = |preview, projectors: &mut ProjectorDepthCache| {
            let mut out = Composite::new(&[Channel::BaseColor], 64);
            let inputs = Inputs { mesh: &mesh, ..inputs(&fixture, &images, preview) };
            composite_tiles_with_projectors(&inputs, &mesh, projectors, &mut out, &[(0, 0)], None);
            base_color_reds(&out)
        };

        let original = composite(None, &mut projectors);
        let painted = composite(Some(&preview), &mut projectors);
        let cancelled = composite(None, &mut projectors);

        assert!(painted.iter().zip(&original).any(|(now, before)| (now - before).abs() > 0.05));
        assert_eq!(cancelled, original);
    }

    #[test]
    fn anchor_cache_releases_distinct_heights_when_readers_and_documents_go_away() {
        let mut projectors = ProjectorDepthCache::default();
        let (mut fixture, images) = micro_height_fixture();
        let lower = fixture.project.alloc_id();
        let (lower, first) = anchored_height(&mut fixture, lower, Source::image("disc"));
        let second = content_fx(&mut fixture, lower, EffectKind::Anchor);
        let third = content_fx(&mut fixture, lower, EffectKind::Anchor);
        let reader = fill_layer(&mut fixture.project, [1.0; 3], 0.5);
        let mut mask = Mask::new(MaskBackground::Black);
        for anchor in [first, second, third] {
            mask.effects.push(Effect::new(fixture.project.alloc_id(), EffectKind::Generator(reading_micro_height(anchor))));
        }
        fixture.project.layer_mut(reader).unwrap().mask = Some(mask);

        let inputs = inputs(&fixture, &images, None);
        let stack = Arc::new(StackKey::new(inputs.project, inputs.pixels, inputs.baked, inputs.images, 0, &inputs.project.texture_sets[0].stack).unwrap());
        let build = || AnchorHeights::new(vec![0.0; 64 * 64], (64, 64), inputs.block_scales.clone());
        let first_mesh = Arc::new(fixture.mesh.clone());
        projectors.bind(&first_mesh);

        // Keep one active evaluation alive through deletion
        let active = projectors.micro_heights.get_or_build(&inputs, (first, 0), &stack, build);
        let removed = Arc::downgrade(&projectors.micro_heights.get_or_build(&inputs, (second, 0), &stack, build));
        let retained = Arc::downgrade(&projectors.micro_heights.get_or_build(&inputs, (third, 0), &stack, build));
        projectors.micro_heights.retain_readers(0, &[(third, 0)]);

        assert!(removed.upgrade().is_none());
        assert!(retained.upgrade().is_some());
        assert_eq!(Arc::strong_count(&active), 1);

        let replacement = Arc::new(fixture.mesh.clone());
        projectors.bind(&replacement);
        assert!(retained.upgrade().is_none());

        let closed = Arc::downgrade(&projectors.micro_heights.get_or_build(&inputs, (third, 0), &stack, build));
        drop(projectors);
        assert!(closed.upgrade().is_none());
    }

    #[test]
    fn every_anchor_height_a_render_reads_stays_prepared_however_many_it_reads() {
        const OTHER_READERS: usize = 8;
        let colors = |others_read: bool| {
            let (mut fixture, images) = micro_height_fixture();
            let id = fixture.project.alloc_id();
            let (low, first) = anchored_height(&mut fixture, id, Source::image("disc"));
            let others: Vec<LayerId> = (0..OTHER_READERS).map(|_| content_fx(&mut fixture, low, EffectKind::Anchor)).collect();
            let top = fill_layer(&mut fixture.project, [1.0; 3], 0.5);
            let mut mask = Mask::new(MaskBackground::Black);
            mask.effects.push(Effect::new(LayerId(900), EffectKind::Generator(reading_micro_height(first))));
            fixture.project.layer_mut(top).unwrap().mask = Some(mask);

            // Readers of eight more anchors on a layer of height only, drawn above
            let id = fixture.project.alloc_id();
            let readers =
                fixture.project.insert_layer(0, Layer::new(id, "Readers", LayerKind::Fill(Fill::default()), &[Channel::Height]), None, false).unwrap();
            let mut mask = Mask::new(MaskBackground::Black);
            for (index, anchor) in others.iter().enumerate().filter(|_| others_read) {
                mask.effects.push(Effect::new(LayerId(901 + index as u64), EffectKind::Generator(reading_micro_height(*anchor))));
            }
            fixture.project.layer_mut(readers).unwrap().mask = Some(mask);
            base_color_reds(&run_with_images(&fixture, None, &images))
        };

        assert_eq!(colors(true), colors(false), "a ninth anchor read keeps the first one's height");
    }

    #[test]
    fn an_anchor_height_holding_a_reader_of_a_lower_anchor_is_built_after_it_whatever_the_layer_ids() {
        let colors = |top_id_first: bool, connected: bool| {
            let (mut fixture, images) = micro_height_fixture();
            let early = fixture.project.alloc_id();
            let late = fixture.project.alloc_id();
            let (top_id, middle_id) = if top_id_first { (early, late) } else { (late, early) };
            let id = fixture.project.alloc_id();
            let (_, lower) = anchored_height(&mut fixture, id, Source::image("disc"));

            // The upper anchor records the middle layer's mask: a reader of the lower anchor
            let middle =
                fixture.project.insert_layer(0, Layer::new(middle_id, "Middle", LayerKind::Fill(Fill::default()), &[Channel::Height]), None, false).unwrap();
            let upper = fixture.project.alloc_id();
            let mut mask = Mask::new(MaskBackground::Black);
            let generator = if connected { reading_micro_height(lower) } else { Generator::new(GeneratorKind::Curvature) };
            mask.effects.push(Effect::new(LayerId(900), EffectKind::Generator(generator)));
            mask.effects.push(Effect::new(upper, EffectKind::Anchor));
            fixture.project.layer_mut(middle).unwrap().mask = Some(mask);

            let mut fill = Fill::default();
            fill.sources.insert(Channel::BaseColor, Source::Uniform([1.0; 3]));
            let top = fixture.project.insert_layer(0, Layer::new(top_id, "Top", LayerKind::Fill(fill), &[Channel::BaseColor]), None, false).unwrap();
            let mut mask = Mask::new(MaskBackground::Black);
            mask.effects.push(Effect::new(LayerId(901), EffectKind::Generator(reading_micro_height(upper))));
            fixture.project.layer_mut(top).unwrap().mask = Some(mask);
            base_color_reds(&run_with_images(&fixture, None, &images))
        };

        let (by_draw_order, against_it) = (colors(false, true), colors(true, true));
        let disconnected = colors(false, false);
        let largest_change = by_draw_order.iter().zip(&against_it).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(largest_change < 1e-4, "{largest_change}");
        assert!(by_draw_order.iter().zip(disconnected).any(|(connected, disconnected)| (*connected - disconnected).abs() > 1e-4));
    }

    #[test]
    fn a_histogram_below_a_reader_leaves_the_anchor_heights_it_reads() {
        let (mut fixture, images) = micro_height_fixture();
        let id = fixture.project.alloc_id();
        let (low, anchor) = anchored_height(&mut fixture, id, Source::image("disc"));
        let levels = content_fx(&mut fixture, low, EffectKind::Levels(Default::default()));
        let top = fill_layer(&mut fixture.project, [1.0; 3], 0.5);
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects.push(Effect::new(LayerId(900), EffectKind::Generator(reading_micro_height(anchor))));
        fixture.project.layer_mut(top).unwrap().mask = Some(mask);
        let anchors = ProjectorDepthCache::default();
        let evaluation = inputs(&fixture, &images, None);
        let mut session = EvaluationInputs::new(&evaluation, &anchors).of_the_session_stack();
        prepare_generators(&mut session, None);

        // The histogram evaluates the stack cut below the levels
        effect_histogram(&inputs(&fixture, &images, None), levels, Channel::Height, 16);

        let stack = StackKey::new(&fixture.project, &fixture.pixels, &fixture.baked, &images, 0, &fixture.project.texture_sets[0].stack)
            .expect("the plane's stack has a key");
        let builds = std::cell::Cell::new(0);
        anchors.micro_heights.get_or_build(&evaluation, (anchor, 0), &Arc::new(stack), || {
            builds.set(builds.get() + 1);
            AnchorHeights::new(vec![0.0; 64 * 64], (64, 64), fixture.project.texture_sets[0].block_scales())
        });
        assert_eq!(builds.get(), 0, "the render's heights are still prepared");
    }

    #[test]
    fn anchor_heights_are_built_again_at_another_working_size() {
        let (mut fixture, images) = micro_height_fixture();
        let id = fixture.project.alloc_id();
        let (_, anchor) = anchored_height(&mut fixture, id, Source::image("disc"));
        let stack = Arc::new(
            StackKey::new(&fixture.project, &fixture.pixels, &fixture.baked, &images, 0, &fixture.project.texture_sets[0].stack)
                .expect("the plane's stack has a key"),
        );
        let cache = ProjectorDepthCache::default();
        let cache = &cache.micro_heights;
        let builds = std::cell::Cell::new(0);
        let build = |size: (u32, u32)| {
            builds.set(builds.get() + 1);
            AnchorHeights::new(vec![0.0; (size.0 * size.1) as usize], size, fixture.project.texture_sets[0].block_scales())
        };
        let half = UvGBuffer::new(&fixture.mesh, 0, 32, 32).unwrap();
        let inputs_at = |gbuf| Inputs { gbuf, ..inputs(&fixture, &images, None) };

        cache.get_or_build(&inputs_at(&fixture.gbuf), (anchor, 0), &stack, || build((64, 64)));
        cache.get_or_build(&inputs_at(&fixture.gbuf), (anchor, 0), &stack, || build((64, 64)));
        assert_eq!(builds.get(), 1, "the same stack and size reuse them");

        cache.get_or_build(&inputs_at(&half), (anchor, 0), &stack, || build((32, 32)));
        assert_eq!(builds.get(), 2, "a smaller working atlas builds them again");
    }

    /// A field build that counts each call in `builds`
    fn counted_build(builds: &std::cell::Cell<usize>) -> impl FnOnce((u32, u32)) -> Vec<f32> + '_ {
        move |_| {
            builds.set(builds.get() + 1);
            vec![0.0; 4]
        }
    }

    #[test]
    fn an_anchor_on_a_layer_blending_no_channel_still_records_the_stack() {
        let mut f = fixture();
        let low = f.project.alloc_id();
        let mut fill = Fill::default();
        fill.sources.insert(Channel::Height, Source::Uniform([0.4; 3]));
        f.project.insert_layer(0, Layer::new(low, "Low", LayerKind::Fill(fill), &[Channel::Height]), None, false).unwrap();
        // an imported anchor layer: an empty paint layer with no channel, holding only the anchor point
        let holder = f.project.alloc_id();
        f.project.insert_layer(0, Layer::new(holder, "Anchor", LayerKind::Paint, &[]), None, false).unwrap();
        let anchor = content_fx(&mut f, holder, EffectKind::Anchor);
        let top = fill_layer(&mut f.project, [1.0; 3], 0.5);
        let mut mask = Mask::new(MaskBackground::Black);
        let source = Source::Anchor { anchor, channel: Channel::Height, ramp: Vec::new() };
        mask.effects.push(Effect::new(f.project.alloc_id(), EffectKind::Fill { source, projection: Projection::default(), sampling: Default::default() }));
        f.project.layer_mut(top).unwrap().mask = Some(mask);
        // 1.0 over 0.5 by the recorded 0.4 (not the channel default)
        assert!(close(run(&f, None).value(Channel::BaseColor, 5, 5), [0.7; 3]));
    }

    #[test]
    fn anchors_inside_masks_record_the_mask_below_them() {
        let mut f = fixture();
        fill_layer(&mut f.project, [0.0; 3], 0.0);
        let low = fill_layer(&mut f.project, [1.0; 3], 0.0);
        let anchor = f.project.alloc_id();
        let uniform = |f: &mut Fixture, v: f32| {
            Effect::new(
                f.project.alloc_id(),
                EffectKind::Fill { source: Source::Uniform([v; 3]), projection: Projection::default(), sampling: Default::default() },
            )
        };
        let read = |f: &mut Fixture| {
            let source = Source::Anchor { anchor, channel: Channel::Height, ramp: Vec::new() };
            Effect::new(f.project.alloc_id(), EffectKind::Fill { source, projection: Projection::default(), sampling: Default::default() })
        };
        // 0.4, recorded, covered by 0, then read back: 0.4
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects = vec![uniform(&mut f, 0.4), Effect::new(anchor, EffectKind::Anchor), uniform(&mut f, 0.0), read(&mut f)];
        f.project.layer_mut(low).unwrap().mask = Some(mask.clone());
        assert!(close(run(&f, None).value(Channel::BaseColor, 5, 5), [0.4; 3]));
        // A neighbourhood filter between the anchor and its reader: the field carries what the anchor recorded
        let blur = Effect::new(f.project.alloc_id(), EffectKind::Filter(Filter::Blur { radius: 32.0, wrap: false }));
        mask.effects.insert(3, blur);
        f.project.layer_mut(low).unwrap().mask = Some(mask);
        assert!(close(run(&f, None).value(Channel::BaseColor, 5, 5), [0.4; 3]));
        // A layer above reads it too: 0.5 over 0.4 at 0.4
        let top = fill_layer(&mut f.project, [0.5; 3], 0.0);
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects = vec![read(&mut f)];
        f.project.layer_mut(top).unwrap().mask = Some(mask);
        assert!(close(run(&f, None).value(Channel::BaseColor, 5, 5), [0.44; 3]));
    }

    #[test]
    fn anchors_inside_hidden_layers_masks_still_record() {
        let mut f = fixture();
        f.project.rules = CompositeRules::measured(HeightNormal::Native);
        fill_layer(&mut f.project, [0.0; 3], 0.0);
        // a hidden layer whose mask records 0.4: it draws nothing, but its anchor is evaluated
        let hidden = fill_layer(&mut f.project, [1.0; 3], 0.0);
        let anchor = f.project.alloc_id();
        let mut mask = Mask::new(MaskBackground::Black);
        let uniform = Effect::new(
            f.project.alloc_id(),
            EffectKind::Fill { source: Source::Uniform([0.4; 3]), projection: Projection::default(), sampling: Default::default() },
        );
        mask.effects = vec![uniform, Effect::new(anchor, EffectKind::Anchor)];
        let l = f.project.layer_mut(hidden).unwrap();
        l.mask = Some(mask);
        l.visible = false;
        assert!(close(run(&f, None).value(Channel::BaseColor, 5, 5), [0.0; 3]), "the hidden layer draws nothing");
        // a layer above reads it: 0.5 at 0.4
        let top = fill_layer(&mut f.project, [0.5; 3], 0.0);
        let mut mask = Mask::new(MaskBackground::Black);
        let source = Source::Anchor { anchor, channel: Channel::Height, ramp: Vec::new() };
        mask.effects = vec![Effect::new(f.project.alloc_id(), EffectKind::Fill { source, projection: Projection::default(), sampling: Default::default() })];
        f.project.layer_mut(top).unwrap().mask = Some(mask);
        assert!(close(run(&f, None).value(Channel::BaseColor, 5, 5), [0.2; 3]));
    }

    #[test]
    fn graphs_read_anchors_inside_masks_as_the_masks_grey() {
        use crate::graphs::tests::INVERT;
        let mut graphs = GraphStore::default();
        let invert = graphs.add_text(INVERT);
        let reader = |anchor: LayerId, channel: Channel| {
            let mut g = GraphRef::new(invert.clone(), "invert");
            g.inputs.insert(0, GraphInput::Anchor { anchor, channel: Some(channel), levels: None });
            EffectKind::Graph { graph: g, projection: Projection::default() }
        };
        let uniform = |f: &mut Fixture, v: f32| {
            Effect::new(
                f.project.alloc_id(),
                EffectKind::Fill { source: Source::Uniform([v; 3]), projection: Projection::default(), sampling: Default::default() },
            )
        };
        // a mask records 0.3 at its anchor; the mask of a layer above runs a graph on it: its grey, not a height
        let mut f = fixture();
        fill_layer(&mut f.project, [0.0; 3], 0.0);
        let low = fill_layer(&mut f.project, [1.0; 3], 0.0);
        let anchor = f.project.alloc_id();
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects = vec![uniform(&mut f, 0.3), Effect::new(anchor, EffectKind::Anchor)];
        f.project.layer_mut(low).unwrap().mask = Some(mask);
        let top = fill_layer(&mut f.project, [1.0; 3], 0.0);
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects = vec![Effect::new(f.project.alloc_id(), reader(anchor, Channel::Height))];
        f.project.layer_mut(top).unwrap().mask = Some(mask);
        let v = run_with(&f, &graphs).value(Channel::BaseColor, 5, 5)[0];
        assert!((v - (0.3 * 0.3 + 0.7)).abs() < 2e-3, "1 over 0.3 through the inverted mask 0.7: {v}");

        // content reading an anchor in its own layer's mask: the mask is evaluated first
        let mut f = fixture();
        let id = fill_layer(&mut f.project, [0.0; 3], 0.0);
        let anchor = f.project.alloc_id();
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects = vec![uniform(&mut f, 0.3), Effect::new(anchor, EffectKind::Anchor), uniform(&mut f, 1.0)];
        let fx = f.project.alloc_id();
        let l = f.project.layer_mut(id).unwrap();
        l.mask = Some(mask);
        l.content_effects.push(Effect::new(fx, reader(anchor, Channel::BaseColor)));
        let v = run_with(&f, &graphs).value(Channel::BaseColor, 5, 5)[0];
        let want = texturecraft_texel::srgb_to_linear(0.7);
        assert!((v - want).abs() < 2e-3, "the content is the inverted grey 0.3: {v} (want {want})");
    }

    #[test]
    fn a_whole_map_field_is_built_again_when_its_mesh_map_is_read_at_another_bake_size() {
        let cache = crate::field_cache::FieldCache::new();
        let builds = std::cell::Cell::new(0);
        let mut fixture = fixture();
        let occlusion = Arc::new(crate::Texels::from(vec![0.5; 16]));
        let images = ImageStore::default();
        for resolution in [4, 4, 8] {
            fixture.baked = BakedMaps { resolution, maps: [(BakedMap::AmbientOcclusion, occlusion.clone())].into() };
            let inputs = inputs(&fixture, &images, None);
            cache.get_or_build(&inputs, crate::field_cache::field_identity(&inputs), &[BakedMap::AmbientOcclusion], Vec::new(), counted_build(&builds));
        }

        assert_eq!(builds.get(), 2, "4 × 4 reuses its field; the same map read as 8 × 2 builds another");
    }

    #[test]
    fn a_whole_map_field_is_built_again_after_any_texel_of_its_coverage_changes() {
        let cache = crate::field_cache::FieldCache::new();
        let builds = std::cell::Cell::new(0);
        let mut fixture = fixture();
        let images = ImageStore::default();
        let build_on = |fixture: &Fixture| {
            let inputs = inputs(fixture, &images, None);
            cache.get_or_build(&inputs, crate::field_cache::field_identity(&inputs), &[], Vec::new(), counted_build(&builds));
        };
        build_on(&fixture);
        build_on(&fixture);

        // The second texel, in place: the same allocation, one triangle different
        fixture.gbuf.tri[1] = if fixture.gbuf.tri[1] == NO_TRI { 0 } else { NO_TRI };
        build_on(&fixture);

        assert_eq!(builds.get(), 2);
    }

    #[test]
    fn uv_checkers_follow_in_place_mesh_edits() {
        let mut fixture = fixture();
        let images = ImageStore::default();
        let checker = texturecraft_core::UvCheckerParameters { random_colors: false, border_width: 0.0, grid_tile: 1, grid_opacity: 0.0, ..Default::default() };
        let render = |fixture: &Fixture| {
            let inputs = inputs(fixture, &images, None);
            let projectors = ProjectorDepthCache::default();
            let evaluation = EvaluationInputs::new(&inputs, &projectors);
            crate::uv_islands::checker_field(&evaluation, evaluation.field_identity(), &checker, 42)
        };
        let first = render(&fixture);

        for uv in &mut fixture.mesh.uvs {
            uv.x += 0.25;
        }
        let edited = render(&fixture);

        let fresh = crate::uv_islands::checker_field(&inputs(&fixture, &images, None), 0, &checker, 42);
        assert_eq!(edited.as_slice(), fresh.as_slice(), "the edited pixels match a cold build");

        assert!(first.iter().zip(edited.iter()).any(|(first, edited)| first != edited), "moving UVs changes the checker pattern");
    }

    #[test]
    fn a_whole_map_field_read_again_outlives_fields_built_before_it() {
        const FIELDS_KEPT: u32 = 8;

        // counted_build makes fields of four floats; the system tells nothing, so only the cap evicts
        let ledger = crate::cache_budget::CacheLedger::new(Box::new(|| crate::cache_budget::Memory { total: 0, available: 0 }));
        ledger.set_cap_bytes(Some(FIELDS_KEPT as usize * 4 * size_of::<f32>()));
        let cache = crate::field_cache::FieldCache::with_ledger(ledger);
        let builds = std::cell::Cell::new(0);
        let fixture = fixture();
        let images = ImageStore::default();
        let inputs = inputs(&fixture, &images, None);
        let coverage = crate::field_cache::field_identity(&inputs);
        let field = |settings: u32| {
            cache.get_or_build(&inputs, coverage, &[], vec![settings], counted_build(&builds));
        };
        (0..FIELDS_KEPT).for_each(field);
        field(0);
        field(FIELDS_KEPT);
        let built = builds.get();
        field(0);

        assert_eq!(builds.get(), built, "the field read again stays when a newer one pushes the oldest out");
    }

    #[test]
    fn a_micro_detail_saved_before_micro_details_renders_as_saved_on_the_earlier_model() {
        const SAVED_AMOUNT: f32 = 0.25;
        const FLAT_CURVATURE: f32 = 0.4;
        let colors = |height: f32, curvature: f32, micro: bool| -> Vec<f32> {
            let mut fixture = fixture();
            fixture.baked = BakedMaps { resolution: 64, maps: [(BakedMap::Curvature, Arc::new(vec![curvature; 64 * 64].into()))].into() };
            let low = fixture.project.alloc_id();
            let mut fill = Fill::default();
            fill.sources.insert(Channel::Height, Source::Uniform([height; 3]));
            fixture.project.insert_layer(0, Layer::new(low, "Flat", LayerKind::Fill(fill), &[Channel::Height]), None, false).unwrap();
            let anchor = content_fx(&mut fixture, low, EffectKind::Anchor);
            let top = fill_layer(&mut fixture.project, [1.0; 3], 0.5);
            let earlier = Generator { section: None, detail: None, level: 0.5, softness: 0.5, noise_amount: 0.0, ..Generator::new(GeneratorKind::Curvature) };
            let micro = MicroDetails::of_anchor(GeneratorKind::Curvature, anchor, SAVED_AMOUNT).filter(|_| micro).map(Box::new);
            let mut mask = Mask::new(MaskBackground::Black);
            mask.effects.push(Effect::new(LayerId(900), EffectKind::Generator(Generator { micro, ..earlier })));
            fixture.project.layer_mut(top).unwrap().mask = Some(mask);
            base_color_reds(&run(&fixture, None))
        };

        // The saved micro detail added the anchor's height times its amount to the curvature signal, even where the height is flat
        for height in [0.0, 0.3, 0.6, 1.0] {
            let saved = colors(0.0, FLAT_CURVATURE + height * SAVED_AMOUNT, false);
            let loaded = colors(height, FLAT_CURVATURE, true);
            let largest_change = saved.iter().zip(&loaded).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(largest_change < 1e-3, "height {height}: {largest_change}");
        }
    }

    #[test]
    fn fills_inside_folders_take_the_folders_scale_and_rotation_on_top_of_their_own() {
        // Nested folders (x2 turned 30, then x1.5 turned -10) around a procedural fill with a procedural mask fill
        let build = |outer: ContentsOffset, inner: ContentsOffset, projection: Projection| {
            let mut f = fixture();
            let folder = |f: &mut Fixture, contents: ContentsOffset| {
                let id = f.project.alloc_id();
                Layer::new(id, "G", LayerKind::Group { children: vec![], collapsed: false, contents, randomized: Vec::new() }, &[Channel::BaseColor])
            };
            let outer = folder(&mut f, outer);
            let outer = f.project.insert_layer(0, outer, None, false).unwrap();
            let inner = folder(&mut f, inner);
            let inner = f.project.insert_layer(0, inner, Some(outer), true).unwrap();
            let pattern = |seed| Source::Procedural {
                pattern: Procedural { seed, ..Procedural::new(ProceduralKind::Perlin) },
                low: [0.0; 3],
                high: [1.0; 3],
                ramp: Vec::new(),
            };
            let mut fill = Fill { projection: projection.clone(), ..Fill::default() };
            fill.sources.insert(Channel::BaseColor, pattern(3));
            let id = f.project.alloc_id();
            let mut layer = Layer::new(id, "C", LayerKind::Fill(fill), &[Channel::BaseColor]);
            let mut mask = Mask::new(MaskBackground::Black);
            mask.effects.push(Effect::new(f.project.alloc_id(), EffectKind::Fill { source: pattern(9), projection, sampling: Default::default() }));
            layer.mask = Some(mask);
            f.project.insert_layer(0, layer, Some(inner), true).unwrap();
            run(&f, None)
        };
        let own = Projection::Uv { scale: [2.0, 1.0], rotation: 15.0, offset: [0.1, 0.0] };
        let (outer, inner) = (ContentsOffset::new(2.0, 30.0), ContentsOffset::new(1.5, -10.0));
        let none = ContentsOffset::NONE;
        let offset = build(outer, inner, own.clone());
        let written = build(none, none, Projection::Uv { scale: [6.0, 3.0], rotation: 35.0, offset: [0.1, 0.0] });
        assert_eq!(offset, written, "the folders' offset renders as if it were written into the fills");
        assert_ne!(offset, build(none, none, own), "without the offset every fill keeps its own");
    }

    #[test]
    fn folder_mask_anchor_points_record_even_where_the_folder_is_masked_out() {
        let mut fixture = fixture();
        let group_id = fixture.project.alloc_id();
        let folder = Layer::new(
            group_id,
            "G",
            LayerKind::Group { children: vec![], collapsed: false, contents: Default::default(), randomized: Vec::new() },
            &[Channel::BaseColor, Channel::Roughness],
        );
        fixture.project.insert_layer(0, folder, None, false).unwrap();
        let child = fixture.project.alloc_id();
        let mut fill = Fill::default();
        fill.sources.insert(Channel::BaseColor, Source::Uniform([0.0; 3]));
        fixture.project.insert_layer(0, Layer::new(child, "C", LayerKind::Fill(fill), &[Channel::BaseColor]), Some(group_id), true).unwrap();
        let (gray, anchor, last) = (fixture.project.alloc_id(), fixture.project.alloc_id(), fixture.project.alloc_id());
        let uniform = |value: f32| EffectKind::Fill { source: Source::Uniform([value; 3]), projection: Projection::default(), sampling: Default::default() };
        let mut mask = Mask::new(MaskBackground::Black);
        mask.effects = vec![Effect::new(gray, uniform(0.4)), Effect::new(anchor, EffectKind::Anchor), Effect::new(last, uniform(0.0))];
        fixture.project.layer_mut(group_id).unwrap().mask = Some(mask);
        anchor_reader(&mut fixture, anchor);

        // The folder's mask ends at 0 (its black child hides), the reader above shows at 0.4 over the 0.5 base
        let color = run(&fixture, None).value(Channel::BaseColor, 5, 5);

        assert!(close(color, [0.7; 3]), "{color:?}");
    }

    /// A fixture under a decal fill of image "decal" framed on the plane's middle, its projection changed by `change`
    fn decal_fixture(change: impl FnOnce(&mut Fill)) -> Fixture {
        let mut fixture = fixture();
        let surface = fixture.gbuf.surface(&fixture.mesh, 32 * 64 + 32).unwrap();
        let frame = texturecraft_core::Decal {
            center: surface.pos.to_array(),
            normal: surface.nrm.to_array(),
            up: surface.nrm.any_orthonormal_vector().to_array(),
            size: [1.0, 1.0],
            rotation: 0.0,
            offset: [0.0; 2],
            depth: 0.5,
            symmetry: None,
            flip: [false; 2],
        };
        let id = fixture.project.alloc_id();
        let mut fill = Fill { projection: Projection::decal(frame), ..Fill::default() };
        fill.sources.insert(Channel::BaseColor, Source::image("decal"));
        change(&mut fill);
        fixture.project.insert_layer(0, Layer::new(id, "Decal", LayerKind::Fill(fill), &[Channel::BaseColor]), None, false).unwrap();
        fixture
    }

    /// `f` composited with `image` as its "decal" image
    fn composite_with_decal(f: &Fixture, image: crate::store::ImageRes) -> Composite {
        let images: ImageStore = [("decal".to_string(), std::sync::Arc::new(image))].into_iter().collect();
        run_with_images(f, None, &images)
    }

    /// Texels of a 64 x 64 composite whose base colour is not the fixture's grey
    fn decal_texels(out: &Composite) -> Vec<[f32; 3]> {
        (0..64 * 64).map(|i| out.value(Channel::BaseColor, i % 64, i / 64)).filter(|v| !close(*v, [0.5; 3])).collect()
    }

    #[test]
    fn decal_fills_cover_only_their_frame_and_image_alpha() {
        let fixture = decal_fixture(|_| {});
        let composite = |alpha: f32| composite_with_decal(&fixture, crate::store::ImageRes::new(2, 2, vec![[1.0, 0.0, 0.0, alpha]; 4], false));

        let opaque = composite(1.0);
        let half = composite(0.5);

        assert!(close(opaque.value(Channel::BaseColor, 32, 32), [1.0, 0.0, 0.0]), "{:?}", opaque.value(Channel::BaseColor, 32, 32));
        assert!(close(opaque.value(Channel::BaseColor, 2, 2), [0.5; 3]), "outside the frame");
        assert!(close(half.value(Channel::BaseColor, 32, 32), [0.75, 0.25, 0.25]), "the image alpha shapes the decal");
    }

    /// Composites a cube with a decal of a four-colored image, and checks each texel of the
    /// faces picked by `expect` against the image at the coordinates it gives (None: the texel
    /// is not part of the check). Returns how many texels were checked.
    fn cube_decal_texels(d: texturecraft_core::Decal, expect: impl Fn(Vec3, Vec3) -> Option<Option<(f32, f32)>>) -> usize {
        let mesh = primitives::cube(2.0).unwrap();
        let gbuf = UvGBuffer::new(&mesh, 0, 64, 64).unwrap();
        let mut project = Project::new("t", "builtin:cube");
        project.texture_sets.push(TextureSet::new("Cube", 0, 64));
        let id = project.alloc_id();
        let mut fill = Fill { projection: Projection::decal(d), ..Fill::default() };
        fill.sources.insert(Channel::BaseColor, Source::image("decal"));
        project.insert_layer(0, Layer::new(id, "Decal", LayerKind::Fill(fill), &[Channel::BaseColor]), None, false).unwrap();

        // Top left red, top right blue, bottom left green, bottom right yellow
        let img = crate::store::ImageRes::new(2, 2, vec![[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0]], false);
        let images: ImageStore = [("decal".to_string(), std::sync::Arc::new(img.clone()))].into_iter().collect();
        let pixels = PixelStore::default();
        let baked = BakedMaps::default();
        let inp = Inputs {
            project: &project,
            ts: 0,
            mesh: &mesh,
            gbuf: &gbuf,
            pixels: &pixels,
            baked: &baked,
            block_scales: project.texture_sets[0].block_scales(),
            preview: None,
            images: &images,
            graphs: GraphStore::empty(),
            bounds: mesh.bounds(),
        };
        let mut out = Composite::new(&project.texture_sets[0].channel_list(), 64);
        composite_tiles(&inp, &mut out, &all_tiles(64, 64));

        let mut checked = 0;
        for i in 0..64 * 64 {
            let Some(surface) = gbuf.surface(&mesh, i) else { continue };
            let Some(want) = expect(surface.pos, surface.nrm) else { continue };
            let got = out.value(Channel::BaseColor, (i % 64) as u32, (i / 64) as u32);
            let want = want.map_or([0.5; 3], |(u, v)| {
                let c = img.sample(u, v);
                [c[0], c[1], c[2]]
            });
            assert!(close(got, want), "texel at {:?} on a face turned to {:?}: {got:?}, expected {want:?}", surface.pos, surface.nrm);
            checked += 1;
        }
        checked
    }

    /// A 1 by 1 decal on the cube's +X face (the image's right runs toward -Z, its up toward +Y)
    fn cube_decal(center: [f32; 3], size: f32, symmetry: Option<texturecraft_core::DecalSymmetry>) -> texturecraft_core::Decal {
        texturecraft_core::Decal {
            center,
            normal: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            size: [size; 2],
            rotation: 0.0,
            offset: [0.0; 2],
            depth: 0.5,
            symmetry,
            flip: [false; 2],
        }
    }

    /// What the decal of `size` centered at (cy, cz) on the +X face gives the point (y, z) of
    /// that face: the image coordinates well inside the frame, None for a bare texel clearly
    /// outside it, and None for texels near its edge (not part of the checks).
    fn face_expect(y: f32, z: f32, (cy, cz): (f32, f32), size: f32) -> Option<Option<(f32, f32)>> {
        let (u, v) = (0.5 - (z - cz) / size, 0.5 - (y - cy) / size);
        let off = (u - 0.5).abs().max((v - 0.5).abs());
        if off < 0.4 {
            Some(Some((u, v)))
        } else if off > 0.6 {
            Some(None)
        } else {
            None
        }
    }

    #[test]
    fn a_mirrored_decal_lands_on_the_opposite_cube_face_with_its_flip() {
        use texturecraft_core::{DecalFlip, DecalSymmetry};
        let at = (0.1, -0.2);
        let on_x = |flip| {
            cube_decal_texels(cube_decal([1.0, at.0, at.1], 1.0, Some(DecalSymmetry { axis: 0, flip, offset: 0.0 })), |p, n| {
                if n.x > 0.99 {
                    face_expect(p.y, p.z, at, 1.0)
                } else if n.x < -0.99 {
                    // The mirror image: the point's reflection, then the flip of the copy
                    face_expect(p.y, p.z, at, 1.0).map(|texel| {
                        texel.map(|(u, v)| match flip {
                            DecalFlip::None => (u, v),
                            DecalFlip::U => (1.0 - u, v),
                            DecalFlip::V => (u, 1.0 - v),
                        })
                    })
                } else {
                    Some(None)
                }
            })
        };
        for flip in [DecalFlip::None, DecalFlip::U, DecalFlip::V] {
            assert!(on_x(flip) > 800, "{flip:?}: most of the cube was checked");
        }

        // No symmetry: the -X face stays bare
        let bare = cube_decal_texels(cube_decal([1.0, at.0, at.1], 1.0, None), |p, n| if n.x > 0.99 { face_expect(p.y, p.z, at, 1.0) } else { Some(None) });
        assert!(bare > 800);

        // Mirrored across Z, the copy sits on the same face on the other side of the Z = 0 plane
        let at = (0.1, -0.5);
        let across_z = Some(DecalSymmetry { axis: 2, flip: DecalFlip::None, offset: 0.0 });
        let on_z = cube_decal_texels(cube_decal([1.0, at.0, at.1], 0.4, across_z), |p, n| {
            if n.x > 0.99 {
                match (face_expect(p.y, p.z, at, 0.4), face_expect(p.y, -p.z, at, 0.4)) {
                    (Some(Some(texel)), _) | (_, Some(Some(texel))) => Some(Some(texel)),
                    (Some(None), Some(None)) => Some(None),
                    _ => None,
                }
            } else {
                Some(None)
            }
        });
        assert!(on_z > 800);
    }

    #[test]
    fn the_mirror_plane_can_be_moved_along_its_axis() {
        use texturecraft_core::{DecalFlip, DecalSymmetry};

        // Mirrored across Z with the plane at z = 0.3: a decal at z = -0.2 gets its copy at z = 0.8
        let at = (0.1, -0.2);
        let moved = Some(DecalSymmetry { axis: 2, flip: DecalFlip::None, offset: 0.3 });
        let checked = cube_decal_texels(cube_decal([1.0, at.0, at.1], 0.4, moved), |p, n| {
            if n.x > 0.99 {
                match (face_expect(p.y, p.z, at, 0.4), face_expect(p.y, 0.6 - p.z, at, 0.4)) {
                    (Some(Some(texel)), _) | (_, Some(Some(texel))) => Some(Some(texel)),
                    (Some(None), Some(None)) => Some(None),
                    _ => None,
                }
            } else {
                Some(None)
            }
        });
        assert!(checked > 800);
    }

    #[test]
    fn moving_the_decal_moves_its_mirrored_copy() {
        use texturecraft_core::{DecalFlip, DecalSymmetry};
        let symmetry = Some(DecalSymmetry { axis: 0, flip: DecalFlip::None, offset: 0.0 });
        for at in [(0.5, 0.3), (-0.4, -0.5)] {
            let checked =
                cube_decal_texels(
                    cube_decal([1.0, at.0, at.1], 0.4, symmetry),
                    |p, n| {
                        if n.x.abs() > 0.99 { face_expect(p.y, p.z, at, 0.4) } else { Some(None) }
                    },
                );
            assert!(checked > 800, "{at:?}");
        }
    }

    #[test]
    fn flipping_a_decal_mirrors_its_image_inside_the_frame() {
        let mut f = fixture();
        let s = f.gbuf.surface(&f.mesh, 32 * 64 + 32).unwrap();

        // Offset the frame right so the texel samples the left half
        let d = texturecraft_core::Decal {
            center: s.pos.to_array(),
            normal: s.nrm.to_array(),
            up: s.nrm.any_orthonormal_vector().to_array(),
            size: [1.0, 1.0],
            rotation: 0.0,
            offset: [0.25, 0.0],
            depth: 0.5,
            symmetry: None,
            flip: [false; 2],
        };
        let id = f.project.alloc_id();
        let mut fill = Fill { projection: Projection::decal(d), ..Fill::default() };
        fill.sources.insert(Channel::BaseColor, Source::image("decal"));
        f.project.insert_layer(0, Layer::new(id, "Decal", LayerKind::Fill(fill), &[Channel::BaseColor]), None, false).unwrap();

        // Left half red, right half blue
        let img = crate::store::ImageRes::new(2, 1, vec![[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]], false);
        let images: ImageStore = [("decal".to_string(), std::sync::Arc::new(img))].into_iter().collect();
        let texel = |f: &Fixture, flip: [bool; 2]| {
            let mut project = f.project.clone();
            if let Ok(layer) = project.layer_mut(id)
                && let LayerKind::Fill(fill) = &mut layer.kind
            {
                fill.projection = Projection::decal(texturecraft_core::Decal { flip, ..d });
            }
            let inp = Inputs {
                project: &project,
                ts: 0,
                mesh: &f.mesh,
                gbuf: &f.gbuf,
                pixels: &f.pixels,
                baked: &f.baked,
                block_scales: project.texture_sets[0].block_scales(),
                preview: None,
                images: &images,
                graphs: GraphStore::empty(),
                bounds: f.mesh.bounds(),
            };
            let mut out = Composite::new(&project.texture_sets[0].channel_list(), 64);
            composite_tiles(&inp, &mut out, &all_tiles(64, 64));
            out.value(Channel::BaseColor, 32, 32)
        };

        assert!(close(texel(&f, [false, false]), [1.0, 0.0, 0.0]), "the left half shows red");
        assert!(close(texel(&f, [true, false]), [0.0, 0.0, 1.0]), "Flip U shows the right half there");
        assert!(close(texel(&f, [false, true]), [1.0, 0.0, 0.0]), "Flip V leaves the left half");
    }

    #[test]
    fn a_fill_image_covers_by_its_alpha() {
        let mut f = fixture();
        f.project.rules = CompositeRules::measured(HeightNormal::Native);
        fill_layer(&mut f.project, [0.2; 3], 1.0);
        let id = f.project.alloc_id();
        let mut fill = Fill::default();
        fill.sources.insert(Channel::BaseColor, Source::image("img"));
        f.project.insert_layer(0, Layer::new(id, "Image", LayerKind::Fill(fill), &[Channel::BaseColor]), None, false).unwrap();
        let composite = |alpha: f32| {
            let img = crate::store::ImageRes::new(2, 2, vec![[1.0, 0.0, 0.0, alpha]; 4], false);
            let images: ImageStore = [("img".to_string(), std::sync::Arc::new(img))].into_iter().collect();
            let inp = Inputs {
                project: &f.project,
                ts: 0,
                mesh: &f.mesh,
                gbuf: &f.gbuf,
                pixels: &f.pixels,
                baked: &f.baked,
                block_scales: f.project.texture_sets[0].block_scales(),
                preview: None,
                images: &images,
                graphs: crate::GraphStore::empty(),
                bounds: f.mesh.bounds(),
            };
            let mut out = Composite::new(&f.project.texture_sets[0].channel_list(), 64);
            composite_tiles(&inp, &mut out, &all_tiles(64, 64));
            out.value(Channel::BaseColor, 9, 9)
        };
        assert!(close(composite(1.0), [1.0, 0.0, 0.0]), "{:?}", composite(1.0));
        assert!(close(composite(0.0), [0.2; 3]), "a transparent image leaves what is below: {:?}", composite(0.0));
        assert!(close(composite(0.5), [0.6, 0.1, 0.1]), "{:?}", composite(0.5));
    }

    #[test]
    fn a_cropped_frames_image_alpha_turns_with_its_image() {
        let f = decal_fixture(|fill| {
            if let Projection::Planar { uv, .. } = &mut fill.projection {
                uv.rotation = 180.0;
            }
        });

        // Opaque red on the left half, see-through green on the right
        let half = (0..8 * 8).map(|i| if i % 8 < 4 { [1.0, 0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0, 0.0] }).collect();
        let shown = decal_texels(&composite_with_decal(&f, crate::store::ImageRes::new(8, 8, half, false)));

        assert!(!shown.is_empty(), "the red half shows");
        assert!(shown.iter().all(|v| v[1] < 0.75), "the see-through green half stays hidden once turned (a seam texel blends some in): {shown:?}");
    }

    #[test]
    fn a_shrunk_cropped_frames_coverage_averages_its_image_alpha_as_its_colour_does() {
        let f = decal_fixture(|fill| fill.sampling.filtering = Filtering::BilinearHq);

        // Alternating alpha stripes exercise minification between source texels
        const SIZE: u32 = 1000;
        let stripes = (0..SIZE * SIZE).map(|i| [1.0, 0.0, 0.0, if i % 2 == 0 { 1.0 } else { 0.0 }]).collect();
        let shown = decal_texels(&composite_with_decal(&f, crate::store::ImageRes::new(SIZE, SIZE, stripes, false)));

        assert!(!shown.is_empty(), "the frame shows");

        let half = [0.75, 0.25, 0.25];
        assert!(
            shown.iter().all(|v| v.iter().zip(half).all(|(got, want)| (got - want).abs() < 0.05)),
            "every texel is half covered, as its averaged stripes are: {shown:?}"
        );
    }

    #[test]
    fn a_minified_srgb_image_averages_color_in_linear_light_and_data_as_stored() {
        let mut fixture = fixture();
        let mut fill = Fill::default();
        fill.sampling.filtering = Filtering::BilinearHq;
        fill.sources.insert(Channel::BaseColor, Source::image("stripes"));
        fill.sources.insert(Channel::Roughness, Source::image("stripes"));
        let id = fixture.project.alloc_id();
        let layer = Layer::new(id, "Stripes", LayerKind::Fill(fill), &[Channel::BaseColor, Channel::Roughness]);
        fixture.project.insert_layer(0, layer, None, false).unwrap();

        let bright = 0.8;
        let pixels = (0..256 * 256).map(|index| [if index % 2 == 0 { 0.0 } else { bright }; 4]).collect();
        let image = std::sync::Arc::new(ImageRes::new(256, 256, pixels, true));
        let images = ImageStore::from([("stripes".to_owned(), image)]);

        let composite = run_with_images(&fixture, None, &images);

        let color = composite.value(Channel::BaseColor, 32, 32);
        let roughness = composite.value(Channel::Roughness, 32, 32);

        assert!(close(roughness, [bright * 0.5; 3]), "roughness reads stored values: {roughness:?}");
        assert!(close(color, [texturecraft_texel::srgb_to_linear(bright) * 0.5; 3]), "color reads linear light: {color:?}");
    }

    #[test]
    fn high_tiling_still_minifies_a_continuous_uv_surface() {
        let mut fixture = fixture();
        const IMAGE_SIDE: u32 = 256;
        let projection = Projection::Uv { scale: [32.0; 2], rotation: 90.0, offset: [0.5 / IMAGE_SIDE as f32, 0.0] };
        let mut fill = Fill { projection, ..Fill::default() };
        fill.sampling.filtering = Filtering::BilinearHq;
        fill.sources.insert(Channel::BaseColor, Source::image("stripes"));
        let id = fixture.project.alloc_id();
        fixture.project.insert_layer(0, Layer::new(id, "Stripes", LayerKind::Fill(fill), &[Channel::BaseColor]), None, false).unwrap();
        let pixels = (0..IMAGE_SIDE * IMAGE_SIDE).map(|index| [(index % 2) as f32; 4]).collect();
        let image = Arc::new(ImageRes::new(IMAGE_SIDE, IMAGE_SIDE, pixels, false));
        let images = ImageStore::from([("stripes".to_owned(), image)]);

        let composite = run_with_images(&fixture, None, &images);

        for (x, y) in [(32, 32), (63, 63)] {
            let color = composite.value(Channel::BaseColor, x, y);

            assert!(close(color, [0.5; 3]), "stripes average at ({x}, {y}): {color:?}");
        }
    }

    #[test]
    fn hq_per_tile_filtering_uses_the_current_tiles_resolution_at_its_edges() {
        let mut fixture = fixture();
        let set = &mut fixture.project.texture_sets[0];
        set.uv_tiles = vec![1001, 1002];
        set.tile_resolutions.insert(1002, 32);
        let grid = set.tile_grid().unwrap();
        let atlas_size = set.size();
        let second = |uv: Vec2| uv + Vec2::X;
        let mut left = primitives::plane(2.0, 1);
        let mut right = left.clone();
        for position in &mut right.positions {
            position.x += 3.0;
        }

        left.map_material_uvs_with(0, |centroid, uv| Vec2::from(set.to_atlas(&grid, centroid.to_array(), uv.to_array()))).unwrap();
        right.map_material_uvs_with(0, |centroid, uv| Vec2::from(set.to_atlas(&grid, second(centroid).to_array(), second(uv).to_array()))).unwrap();
        left.append(&right).unwrap();
        for submesh in &mut left.submeshes {
            submesh.material = 0;
        }

        fixture.mesh = left;
        fixture.gbuf = UvGBuffer::new(&fixture.mesh, 0, atlas_size.0, atlas_size.1).unwrap();

        assert!(fixture.gbuf.covered((31 * atlas_size.0 + 95) as usize));

        let mut fill = Fill { projection: Projection::UvTile, ..Fill::default() };
        fill.sampling.filtering = Filtering::BilinearHq;
        fill.sources.insert(Channel::BaseColor, Source::image("stripes"));
        let id = fixture.project.alloc_id();
        fixture.project.insert_layer(0, Layer::new(id, "Stripes", LayerKind::Fill(fill), &[Channel::BaseColor]), None, false).unwrap();
        let pixels = (0..96).map(|index| [f32::from(index % 4 >= 2); 4]).collect();
        let image = Arc::new(ImageRes::new(96, 1, pixels, false));
        let images = ImageStore::from([("stripes".to_owned(), image)]);
        let mut composite = Composite::with_size(&[Channel::BaseColor], atlas_size.0, atlas_size.1);

        composite_tiles(&inputs(&fixture, &images, None), &mut composite, &all_tiles(atlas_size.0, atlas_size.1));

        let large_tile_edge = composite.value(Channel::BaseColor, 63, 31)[0];
        let small_tile_interior = composite.value(Channel::BaseColor, 92, 30)[0];
        let small_tile_edge = composite.value(Channel::BaseColor, 95, 31)[0];
        assert!((0.85..0.99).contains(&large_tile_edge), "the wrap at the next tile does not dominate the footprint: {large_tile_edge}");
        assert!((0.30..0.49).contains(&small_tile_interior), "the smaller tile minifies more strongly: {small_tile_interior}");
        assert!((0.51..0.70).contains(&small_tile_edge), "the last covered texel still uses its own tile: {small_tile_edge}");
    }

    #[test]
    fn a_cropped_frame_with_wrap_none_shows_one_image_however_it_tiles() {
        let opaque = || crate::store::ImageRes::new(2, 2, vec![[1.0, 0.0, 0.0, 1.0]; 4], false);
        let once = decal_texels(&composite_with_decal(&decal_fixture(|_| {}), opaque())).len();
        let tiled = decal_fixture(|fill| {
            fill.sampling.wrap = texturecraft_core::UvWrap::None;
            if let Projection::Planar { uv, .. } = &mut fill.projection {
                uv.tiling = [2.0, 2.0];
            }
        });

        let quarter = decal_texels(&composite_with_decal(&tiled, opaque())).len();

        assert!(once > 0, "the frame shows");
        assert!(quarter.abs_diff(once / 4) <= once / 16, "tiled twice with no wrap, one image fills a quarter of the frame: {quarter} of {once}");
    }

    #[test]
    fn anchors_read_colors_as_gray_in_fill_layers() {
        let mut f = fixture();
        let low = fill_layer(&mut f.project, [0.2, 0.4, 0.6], 0.5);
        let anchor = content_fx(&mut f, low, EffectKind::Anchor);
        let id = f.project.alloc_id();
        let mut fill = Fill::default();
        fill.sources.insert(Channel::Roughness, Source::Anchor { anchor, channel: Channel::BaseColor, ramp: Vec::new() });
        f.project.insert_layer(0, Layer::new(id, "Top", LayerKind::Fill(fill), &[Channel::Roughness]), None, false).unwrap();
        let expect = texturecraft_core::lum([0.2, 0.4, 0.6]);
        assert!(close(run(&f, None).value(Channel::Roughness, 9, 9), [expect; 3]));
    }

    #[test]
    fn a_hidden_fill_holding_an_anchor_is_a_palette_entry_readers_see_applied() {
        let mut f = fixture();
        f.project.rules = CompositeRules::measured(HeightNormal::Native);
        fill_layer(&mut f.project, [0.1; 3], 0.5);
        // a hidden half-opaque fill with an anchor: it draws nothing, its anchor records it laid over the stack below
        let palette = fill_layer(&mut f.project, [0.9, 0.5, 0.1], 0.5);
        let anchor = content_fx(&mut f, palette, EffectKind::Anchor);
        let l = f.project.layer_mut(palette).unwrap();
        l.visible = false;
        l.channels.insert(Channel::BaseColor, ChannelBlend { mode: BlendMode::Normal, opacity: 0.5 });
        assert!(close(run(&f, None).value(Channel::BaseColor, 9, 9), [0.1; 3]), "the hidden fill draws nothing");

        let id = f.project.alloc_id();
        let mut fill = Fill::default();
        fill.sources.insert(Channel::BaseColor, Source::Anchor { anchor, channel: Channel::BaseColor, ramp: Vec::new() });
        f.project.insert_layer(0, Layer::new(id, "Reader", LayerKind::Fill(fill), &[Channel::BaseColor]), None, false).unwrap();
        assert!(close(run(&f, None).value(Channel::BaseColor, 9, 9), [0.5, 0.3, 0.1]), "the reader sees the fill applied");
    }

    const RAMP: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    #[test]
    fn an_anchor_gradient_map_recolors_the_stack_below_by_its_lightness() {
        // The stops at 0, 0.5 and 1, and halfway between them
        for (gray, want) in [(0.0, [1.0, 0.0, 0.0]), (0.25, [0.5, 0.5, 0.0]), (0.5, [0.0, 1.0, 0.0]), (0.75, [0.0, 0.5, 0.5]), (1.0, [0.0, 0.0, 1.0])] {
            let mut f = fixture();
            let low = fill_layer(&mut f.project, [gray; 3], 0.5);
            let anchor = content_fx(&mut f, low, EffectKind::Anchor);
            let id = f.project.alloc_id();
            let mut fill = Fill::default();
            fill.sources.insert(Channel::BaseColor, Source::Anchor { anchor, channel: Channel::BaseColor, ramp: RAMP.to_vec() });

            // A scalar channel reading the same anchor with stops keeps reading its gray
            fill.sources.insert(Channel::Roughness, Source::Anchor { anchor, channel: Channel::BaseColor, ramp: RAMP.to_vec() });
            fill.sources.insert(Channel::Metallic, Source::Uniform([0.3; 3]));
            let channels = [Channel::BaseColor, Channel::Roughness, Channel::Metallic];
            f.project.insert_layer(0, Layer::new(id, "Top", LayerKind::Fill(fill), &channels), None, false).unwrap();
            let out = run(&f, None);
            assert!(close(out.value(Channel::BaseColor, 9, 9), want), "gray {gray}: {:?}", out.value(Channel::BaseColor, 9, 9));
            assert!(close(out.value(Channel::Roughness, 9, 9), [gray; 3]), "gray {gray}: {:?}", out.value(Channel::Roughness, 9, 9));
            assert!(close(out.value(Channel::Metallic, 9, 9), [0.3; 3]));
        }
    }

    #[test]
    fn an_anchor_gradient_map_reads_signed_height_from_minus_one_to_one() {
        for (height, want) in [(-1.0, [1.0, 0.0, 0.0]), (0.0, [0.0, 1.0, 0.0]), (0.5, [0.0, 0.5, 0.5])] {
            let mut f = fixture();
            let low = f.project.alloc_id();
            let mut below = Fill::default();
            below.sources.insert(Channel::Height, Source::Uniform([height; 3]));
            f.project.insert_layer(0, Layer::new(low, "Below", LayerKind::Fill(below), &[Channel::Height]), None, false).unwrap();
            let anchor = content_fx(&mut f, low, EffectKind::Anchor);
            let id = f.project.alloc_id();
            let mut fill = Fill::default();
            fill.sources.insert(Channel::BaseColor, Source::Anchor { anchor, channel: Channel::Height, ramp: RAMP.to_vec() });
            f.project.insert_layer(0, Layer::new(id, "Top", LayerKind::Fill(fill), &[Channel::BaseColor]), None, false).unwrap();
            let out = run(&f, None);
            assert!(close(out.value(Channel::BaseColor, 9, 9), want), "height {height}: {:?}", out.value(Channel::BaseColor, 9, 9));
        }
    }

    #[test]
    fn a_gradient_map_reads_a_mask_anchors_gray_from_zero_to_one_in_every_channel() {
        for channel in [Channel::BaseColor, Channel::Height] {
            for (gray, want) in [(0.0, [1.0, 0.0, 0.0]), (0.25, [0.5, 0.5, 0.0]), (0.5, [0.0, 1.0, 0.0]), (1.0, [0.0, 0.0, 1.0])] {
                let mut f = fixture();
                let low = fill_layer(&mut f.project, [0.0; 3], 0.5);
                let anchor = f.project.alloc_id();
                let mut mask = Mask::new(MaskBackground::Black);
                mask.effects.push(Effect::new(
                    f.project.alloc_id(),
                    EffectKind::Fill { source: Source::Uniform([gray; 3]), projection: Projection::default(), sampling: Default::default() },
                ));
                mask.effects.push(Effect::new(anchor, EffectKind::Anchor));
                f.project.layer_mut(low).unwrap().mask = Some(mask);
                let id = f.project.alloc_id();
                let mut fill = Fill::default();
                fill.sources.insert(Channel::BaseColor, Source::Anchor { anchor, channel, ramp: RAMP.to_vec() });
                f.project.insert_layer(0, Layer::new(id, "Top", LayerKind::Fill(fill), &[Channel::BaseColor]), None, false).unwrap();
                let out = run(&f, None);

                assert!(close(out.value(Channel::BaseColor, 9, 9), want), "{channel:?}, gray {gray}: {:?}", out.value(Channel::BaseColor, 9, 9));
            }
        }
    }

    #[test]
    fn a_procedural_gradient_map_replaces_low_and_high_and_no_stops_keep_them() {
        let (low, high) = ([0.2, 0.3, 0.4], [0.8, 0.7, 0.6]);
        let composite = |ramp: Vec<[f32; 3]>, lo: [f32; 3], hi: [f32; 3]| {
            let mut f = fixture();
            let id = f.project.alloc_id();
            let mut fill = Fill::default();
            let pattern = Procedural::new(ProceduralKind::Gradient);
            fill.sources.insert(Channel::BaseColor, Source::Procedural { pattern: pattern.clone(), low: lo, high: hi, ramp: ramp.clone() });
            fill.sources.insert(Channel::Roughness, Source::Procedural { pattern, low: lo, high: hi, ramp });
            f.project.insert_layer(0, Layer::new(id, "Fill", LayerKind::Fill(fill), &[Channel::BaseColor, Channel::Roughness]), None, false).unwrap();
            let out = run(&f, None);
            (0..64).map(|x| (out.value(Channel::BaseColor, x, 20), out.value(Channel::Roughness, x, 20))).collect::<Vec<_>>()
        };

        // The pattern's own 0..1 values, then the same pattern through low and high and through the stops
        let gray = composite(Vec::new(), [0.0; 3], [1.0; 3]);
        let plain = composite(Vec::new(), low, high);
        let mapped = composite(RAMP.to_vec(), low, high);
        let near = |a: [f32; 3], b: [f32; 3]| (0..3).all(|i| (a[i] - b[i]).abs() < 1e-3);
        assert!(gray.iter().any(|(v, _)| v[0] < 0.25) && gray.iter().any(|(v, _)| v[0] > 0.75), "the gradient spans dark to light");
        for (((t, _), (p, _)), (m, rough)) in gray.iter().zip(&plain).zip(&mapped) {
            assert!(near(*p, mix3(low, high, t[0])), "no stops: low to high");
            assert!(near(*m, texturecraft_core::gradient(&RAMP, t[0]).unwrap()), "{t:?} -> {m:?}");
            assert!((rough[0] - mix3(low, high, t[0])[0]).abs() < 1e-3, "roughness ignores the stops: {rough:?}");
        }
    }

    /// A placed projection on the 2 × 2 plane (the scene unit is 2): `projection` on a fill of roughness `rough`.
    fn placed_roughness(projection: texturecraft_core::PlacedProjection, source: Source, graphs: &GraphStore, at: (u32, u32)) -> f32 {
        let mut f = fixture();
        let id = fill_layer(&mut f.project, [0.0; 3], 0.0);
        if let Some(LayerKind::Fill(fill)) = f.project.layers.get_mut(&id).map(|l| &mut l.kind) {
            fill.sources.insert(Channel::Roughness, source);
            fill.projection = Projection::Placed(Box::new(projection));
        }
        run_with(&f, graphs).value(Channel::Roughness, at.0, at.1)[0]
    }

    #[test]
    fn a_placed_volume_shows_on_the_copy_nearest_to_its_own_centre() {
        use texturecraft_core::{ImagePlacement, PlacedMode, PlacedProjection, Repeat, Volume};
        // Two copies of a unit square on the same UVs, from x = -1 and from x = 3, and an image that is its own x
        let square = |x: f32| [Vec3::new(x, 0.0, 0.0), Vec3::new(x + 1.0, 0.0, 0.0), Vec3::new(x + 1.0, 1.0, 0.0), Vec3::new(x, 1.0, 0.0)];
        let uv = [Vec2::new(0.0, 1.0), Vec2::new(1.0, 1.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 0.0)];
        let indices = vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
        let mesh = Mesh::from_parts([square(-1.0), square(3.0)].concat(), None, [uv, uv].concat(), indices, "copies").unwrap();
        let ramp = "format 3\nsize 64\nsubgraph c\nmeta kind \"function\"\nnode 2 f_pos\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 1 f_out in=@3\nend\nnode 1 pixel_processor fn=\"c\"\noutput out 1\n";
        let mut graphs = GraphStore::default();
        let key = graphs.add_text(ramp);
        let read = |rules: CompositeRules, centre: f32| {
            let mut f = fixture();
            f.gbuf = uv_surfaces(&mesh, 0, (64, 64), rules).unwrap();
            f.mesh = mesh.clone();
            let id = fill_layer(&mut f.project, [0.0; 3], 0.0);
            // The scene spans 5 units along x about 1.5 and 1 along y about 0.5
            let volume = Volume { offset: [(centre - 1.5) / 5.0, -0.1, 0.0], ..Volume::default() };
            let mode = PlacedMode::TriPlanar { hardness: 0.5 };
            if let Some(LayerKind::Fill(fill)) = f.project.layers.get_mut(&id).map(|layer| &mut layer.kind) {
                fill.sources.insert(Channel::Roughness, Source::Graph(Box::new(GraphRef::new(key.clone(), "ramp"))));
                fill.projection = Projection::Placed(Box::new(PlacedProjection { mode, volume, image: ImagePlacement::default(), repeat: Repeat::Both }));
            }
            run_with(&f, &graphs).value(Channel::Roughness, 32, 32)[0]
        };
        // What the image shows at the middle of the copy from `x`, for a volume about `centre`
        let shown = |x: f32, centre: f32| (0.5 + (x + 0.5 - centre) / 5.0).rem_euclid(1.0);
        let measured = CompositeRules::measured(HeightNormal::Backward);
        for (rules, centre, copy) in [(measured, 0.0, -1.0), (measured, 2.0, 3.0), (measured, 0.5, -1.0), (CompositeRules::default(), 0.5, 3.0)] {
            let (value, expected) = (read(rules, centre), shown(copy, centre));
            assert!((value - expected).abs() < 0.02, "a volume about {centre}: {value}, not {expected}");
        }
    }

    #[test]
    fn placed_tri_planar_prefilters_each_texel_unless_unfiltered() {
        use texturecraft_core::{ImagePlacement, PlacedMode, PlacedProjection, Repeat, Volume};
        // white on the left half of the image, black on the right
        let halves = "format 3\nsize 64\nsubgraph c\nmeta kind \"function\"\nnode 2 f_pos\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 4 f_float v=0.5\nnode 5 f_lt a=@3 b=@4\nnode 1 f_out in=@5\nend\nnode 1 pixel_processor fn=\"c\"\noutput out 1\n";
        let mut graphs = GraphStore::default();
        let key = graphs.add_text(halves);
        let read = |unfiltered: bool| {
            let mut g = GraphRef::new(key.clone(), "halves");
            g.unfiltered = unfiltered;
            // the image once per texel (64 repetitions over the plane), each texel's centre a quarter into the white half
            let image = ImagePlacement { tiling: [64.0, 64.0], rotation: 0.0, offset: [-0.25 / 64.0, 0.0] };
            let p = PlacedProjection { mode: PlacedMode::TriPlanar { hardness: 0.5 }, volume: Volume::default(), image, repeat: Repeat::Both };
            placed_roughness(p, Source::Graph(Box::new(g)), &graphs, (10, 10))
        };
        let filtered = read(false);
        assert!((filtered - 0.5).abs() < 0.03, "a texel spanning the whole image reads its mean: {filtered}");
        let unfiltered = read(true);
        assert!(unfiltered > 0.98, "bilinear at the texel's centre: {unfiltered}");
    }

    #[test]
    fn placed_tri_planar_images_read_their_footprints_level_when_high_quality() {
        use texturecraft_core::{ImagePlacement, PlacedMode, PlacedProjection, Repeat, Volume};
        // white on the left half of the image, black on the right
        const SIDE: u32 = 64;
        let read = |filtering: Filtering, channel: Channel, bright: f32, srgb: bool| {
            let halves = (0..SIDE * SIDE).map(|i| if i % SIDE < SIDE / 2 { [bright, bright, bright, 1.0] } else { [0.0, 0.0, 0.0, 1.0] }).collect();
            let images = ImageStore::from([("halves".to_owned(), Arc::new(ImageRes::new(SIDE, SIDE, halves, srgb)))]);
            let mut f = fixture();
            let id = fill_layer(&mut f.project, [0.0; 3], 0.0);
            if let Some(LayerKind::Fill(fill)) = f.project.layers.get_mut(&id).map(|l| &mut l.kind) {
                fill.sources.insert(channel, Source::image("halves"));
                // the image once per texel (64 repetitions over the plane), each texel's centre a quarter into the white half
                let image = ImagePlacement { tiling: [64.0, 64.0], rotation: 0.0, offset: [-0.25 / 64.0, 0.0] };
                let placed = PlacedProjection { mode: PlacedMode::TriPlanar { hardness: 0.5 }, volume: Volume::default(), image, repeat: Repeat::Both };
                fill.projection = Projection::Placed(Box::new(placed));
                fill.sampling.filtering = filtering;
            }
            run_with_images(&f, None, &images).value(channel, 10, 10)[0]
        };
        let hq = read(Filtering::BilinearHq, Channel::Roughness, 1.0, false);
        assert!((hq - 0.5).abs() < 0.03, "a texel spanning the whole image reads its mean: {hq}");
        let sharp = read(Filtering::BilinearSharp, Channel::Roughness, 1.0, false);
        assert!(sharp > 0.98, "bilinear at the texel's centre of the full image: {sharp}");
        let color = read(Filtering::BilinearHq, Channel::BaseColor, 0.8, true);
        let linear = texturecraft_texel::srgb_to_linear(0.8) * 0.5;
        assert!((color - linear).abs() < 0.02, "an sRGB colour averages in linear light: {color} against {linear}");
    }

    #[test]
    fn images_tiled_over_the_uvs_are_read_nine_times_under_the_measured_rules() {
        // stripes, two image texels per texel of the set
        const SIDE: u32 = 128;
        let stripes = |width: u32| {
            let texels = (0..SIDE * SIDE).map(|i| if i / width % 2 == 1 { [1.0; 4] } else { [0.0, 0.0, 0.0, 1.0] }).collect();
            Arc::new(ImageRes::new(SIDE, SIDE, texels, false))
        };
        let images = ImageStore::from([("thin".to_owned(), stripes(1)), ("wide".to_owned(), stripes(2))]);
        let read = |rules: CompositeRules, name: &str, offset: f32, x: u32| {
            let mut f = fixture();
            f.project.rules = rules;
            let id = fill_layer(&mut f.project, [0.0; 3], 0.0);
            if let Some(LayerKind::Fill(fill)) = f.project.layers.get_mut(&id).map(|l| &mut l.kind) {
                fill.sources.insert(Channel::Roughness, Source::image(name));
                fill.projection = Projection::Uv { scale: [1.0; 2], rotation: 0.0, offset: [offset / SIDE as f32, 0.0] };
                fill.sampling.filtering = Filtering::BilinearHq;
            }
            run_with_images(&f, None, &images).value(Channel::Roughness, x, 10)[0]
        };
        let measured = CompositeRules::measured(HeightNormal::Native);
        let old_document = CompositeRules { minified: MinifiedReads::Once, ..measured };
        // each texel's centre on a white stripe
        for once in [CompositeRules::default(), old_document] {
            let level = read(once, "thin", 0.5, 10);
            assert!((level - 0.5).abs() < 1e-2, "the half-sized level: {level}");
        }
        // of the image itself: white at the centre, a third white two thirds of a pixel to each side
        let nine = read(measured, "thin", 0.5, 10);
        assert!((nine - (9.0 + 7.0 / 3.0) / 16.0).abs() < 1e-2, "{nine}");
        // laid 1:1 a texel is the mean of its own four pixels, all black or all white
        assert!(read(measured, "wide", 0.0, 10) < 1e-3 && read(measured, "wide", 0.0, 11) > 1.0 - 1e-3);
    }

    #[test]
    fn placed_projections_cover_only_their_volume_and_image() {
        use texturecraft_core::{FacingFalloff, Falloff, ImagePlacement, PlacedMode, PlacedProjection, Repeat, Volume};
        let graphs = GraphStore::default();
        // a planar volume a quarter of the scene wide (half a unit of the plane's 2), clipped: texel 32 is inside
        // (x ≈ 0), texel 60 outside (x ≈ 0.9); outside the empty stack's roughness shows
        let planar = PlacedProjection {
            mode: PlacedMode::Planar { depth: Falloff::default(), facing: FacingFalloff::default() },
            volume: Volume { size: [0.25; 3], clip: true, ..Volume::default() },
            image: ImagePlacement::default(),
            repeat: Repeat::Both,
        };
        let empty = run(&fixture(), None).value(Channel::Roughness, 60, 32)[0];
        assert!((placed_roughness(planar.clone(), Source::Uniform([0.9; 3]), &graphs, (32, 32)) - 0.9).abs() < 1e-3);
        assert!((placed_roughness(planar, Source::Uniform([0.9; 3]), &graphs, (60, 32)) - empty).abs() < 1e-3);
        // a UV image placed twice as large without repeat covers the UV square's first half only
        let once = PlacedProjection {
            mode: PlacedMode::Uv { scale: [2.0, 2.0], rotation: 0.0, offset: [0.0, 0.0] },
            volume: Volume::default(),
            image: ImagePlacement::default(),
            repeat: Repeat::None,
        };
        assert!((placed_roughness(once.clone(), Source::Uniform([0.9; 3]), &graphs, (10, 10)) - 0.9).abs() < 1e-3);
        assert!((placed_roughness(once.clone(), Source::Uniform([0.9; 3]), &graphs, (50, 10)) - empty).abs() < 1e-3);
        let along_u = PlacedProjection { repeat: Repeat::U, ..once };
        assert!((placed_roughness(along_u, Source::Uniform([0.9; 3]), &graphs, (50, 10)) - 0.9).abs() < 1e-3);
    }
}
