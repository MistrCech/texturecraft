//! Stamps → stroke alpha in texture space. Every texel whose surface point lies inside a
//! stamp's oriented volume receives paint, so UV seams are seamless by construction.

use std::collections::{BTreeSet, HashMap};

use rayon::prelude::*;

use texturecraft_geom::glam::{DVec2, Vec2, Vec3};
use texturecraft_geom::{Bvh, Mesh, NO_TRI, Surface, UvGBuffer, surface_at, uv_bary, uv_edge_slack, uv_texel_bounds};
use texturecraft_texel::{TILE, TileImage, from_u16, to_u16};

use crate::brush::{Shape, StampBlending};
use crate::pickup::Pickup;
use crate::stamp_source::StampSource;
use crate::stroke::Stamp;
use crate::visibility::EyeDepth;

mod fill_triangle;
mod projected_dab;

use fill_triangle::FillTriangle;
use projected_dab::ProjectedDab;

/// The stroke alpha being accumulated for one texture set.
#[derive(Clone, Debug)]
pub struct StrokeCanvas {
    pub alpha: TileImage,
    /// Every tile the stroke touched.
    pub dirty: BTreeSet<(u32, u32)>,
    /// Tiles touched since the caller last cleared this set (incremental preview updates).
    pub recent: BTreeSet<(u32, u32)>,
    /// Quick mask: paint only where this coverage image (1 component) is set; inverted when
    /// the flag is true.
    pub limit: Option<(TileImage, bool)>,
    /// Clone and smudge: the channel values the stroke carries.
    pub pickup: Option<Pickup>,
    stamp_blending: StampBlending,
    /// Per texel index, how strongly the strongest stamp so far painted the texel and where on the mesh
    /// ([`StrokeCanvas::keep_places`]).
    places: Option<HashMap<u32, (f32, Vec3)>>,
    /// The stamp being added: `(x, y, alpha)` per texel (reused between stamps).
    texels: Vec<(u32, u32, f32)>,
}

impl StrokeCanvas {
    pub fn new(width: u32, height: u32) -> StrokeCanvas {
        StrokeCanvas {
            alpha: TileImage::new(width, height, 1),
            dirty: BTreeSet::new(),
            recent: BTreeSet::new(),
            limit: None,
            pickup: None,
            stamp_blending: StampBlending::Normal,
            places: None,
            texels: Vec::new(),
        }
    }

    /// Keep where on the mesh the world stamps laid from now on reach each texel. Only a mesh whose surfaces share
    /// texels needs it; on any other nothing is kept.
    pub fn keep_places(mut self) -> Self {
        self.places = Some(HashMap::new());
        self
    }

    /// The place on the mesh the stroke's strongest stamp painted at texel `(x, y)`, when the canvas keeps places
    /// ([`StrokeCanvas::keep_places`]). `None` stands for the texel's G-buffer surface.
    pub fn place(&self, x: u32, y: u32) -> Option<Vec3> {
        let (_, place) = self.places.as_ref()?.get(&(y * self.alpha.width() + x))?;
        Some(*place)
    }

    pub fn with_stamp_blending(mut self, stamp_blending: StampBlending) -> Self {
        self.stamp_blending = stamp_blending;
        self
    }

    /// Start over when the canvas is not the size of `gbuf`.
    fn fit(&mut self, gbuf: &UvGBuffer) {
        if (self.alpha.width(), self.alpha.height()) != (gbuf.width, gbuf.height) {
            let places = self.places.as_ref().map(|_| HashMap::new());
            *self = StrokeCanvas { places, ..StrokeCanvas::new(gbuf.width, gbuf.height).with_stamp_blending(self.stamp_blending) };
        }
    }

    /// An empty canvas like this one whose stamps are each limited by `factor(self, x, y)` (clamped to 0..1) on the texels
    /// this one touched, and lay nothing on any other: a stroke laid here first for where it lies, then through a stencil
    /// ([`crate::stencil`]). Takes the place of a quick mask the canvas has.
    pub fn limited(self, factor: impl Fn(&StrokeCanvas, u32, u32) -> f32 + Sync) -> StrokeCanvas {
        let (width, height) = (self.alpha.width(), self.alpha.height());
        let canvas = &self;
        let tiles: Vec<((u32, u32), Vec<u16>)> = canvas
            .dirty
            .par_iter()
            .filter_map(|&(tx, ty)| {
                let mut data = canvas.alpha.tile(tx, ty)?.to_vec();
                for (i, v) in data.iter_mut().enumerate() {
                    let (x, y) = (tx * TILE + i as u32 % TILE, ty * TILE + i as u32 / TILE);
                    if *v == 0 || x >= width || y >= height {
                        continue;
                    }
                    let f = factor(canvas, x, y);
                    *v = to_u16(if f.is_finite() { f.clamp(0.0, 1.0) } else { 0.0 });
                }
                Some(((tx, ty), data))
            })
            .collect();
        let mut limit = TileImage::new(width, height, 1);
        for ((tx, ty), data) in tiles {
            limit.set_tile(tx, ty, Some(std::sync::Arc::new(data)));
        }
        StrokeCanvas {
            limit: Some((limit, false)),
            places: self.places.as_ref().map(|_| HashMap::new()),
            ..StrokeCanvas::new(width, height).with_stamp_blending(self.stamp_blending)
        }
    }

    fn touch(&mut self, x: u32, y: u32) {
        let t = (x / TILE, y / TILE);
        self.dirty.insert(t);
        self.recent.insert(t);
    }

    /// Lays `texels` (`(x, y, alpha)`) as one stamp, "over" what the canvas holds; a canvas not the size of `gbuf`
    /// starts over first (bands along a path, [`crate::ribbon`]).
    pub(crate) fn add_texels(&mut self, gbuf: &UvGBuffer, texels: Vec<(u32, u32, f32)>) {
        self.fit(gbuf);
        self.texels = texels;
        self.add_stamp([0.0; 2], None);
    }

    /// Blend the gathered stamp texels (stamp center `center` in texels) into the stroke: the
    /// quick mask scales them, then the pickup deposits its values or the alpha accumulates
    /// with the brush's stamp blending mode.
    fn add_stamp(&mut self, center: [f32; 2], source: Option<StampSource>) {
        self.add_stamp_with(center, source, |_, _| {});
    }

    fn add_stamp_with(&mut self, center: [f32; 2], source: Option<StampSource>, deposited: impl FnOnce(&TileImage, &[(u32, u32, f32)])) {
        limit_stamp(&mut self.texels, self.limit.as_ref());
        let mut texels = std::mem::take(&mut self.texels);
        let painted = match &mut self.pickup {
            Some(pickup) => pickup.stamp(&mut self.alpha, &texels, center, source, self.stamp_blending),
            None => {
                for &(x, y, strength) in &texels {
                    let previous = from_u16(self.alpha.get(x, y)[0]);
                    self.alpha.set(x, y, &[to_u16(self.stamp_blending.accumulate(previous, strength))]);
                }
                true
            }
        };

        if painted {
            deposited(&self.alpha, self.pickup.as_ref().map_or(texels.as_slice(), Pickup::deposits));
            for &(x, y, strength) in &texels {
                if strength > 0.0 {
                    self.touch(x, y);
                }
            }
        }

        texels.clear();
        self.texels = texels;
    }
}

fn limit_stamp(texels: &mut [(u32, u32, f32)], limit: Option<&(TileImage, bool)>) {
    if let Some((mask, invert)) = limit {
        for (x, y, strength) in texels {
            let factor = from_u16(mask.get(*x, *y)[0]);
            *strength *= if *invert { 1.0 - factor } else { factor };
        }
    }
}

/// Most a texel's eye distance may exceed the nearest surface in its 3×3 pixel neighbourhood, in pixels along the surface
const NEIGHBOUR_REACH: f32 = 1.5;

/// Facing (cosine) below which the allowance stops growing
const MIN_FACING: f32 = 0.05;

/// Height of the view in normalized device coordinates (−1 to 1)
const NDC_HEIGHT: f32 = 2.0;

/// How far toward the eye to test a texel turned `facing` away: at grazing angles the neighbouring pixels of the same surface are much nearer, and the depth test would speckle
fn grazing_allowance(depth: &EyeDepth, point: Vec3, facing: f32, pixels_per_unit: f32) -> f32 {
    // Back faces get none, so painting with culling off doesn't reach through thin parts
    if facing <= 0.0 {
        return 0.0;
    }

    let clip_w = (depth.view_proj * point.extend(1.0)).w.max(0.0);
    let world_per_pixel = clip_w * NDC_HEIGHT / pixels_per_unit;
    let facing = facing.clamp(MIN_FACING, 1.0);
    world_per_pixel * NEIGHBOUR_REACH * (1.0 - facing * facing).sqrt() / facing
}

/// How far off the surface [`ray_reaches_eye`] starts its ray, so it doesn't hit the texel's own
/// triangle, as a fraction of [`EyeDepth::bias`] (itself 0.4 % of the mesh radius: this is
/// 0.001 % of the radius)
const RAY_START_PER_BIAS: f32 = 0.0025;

/// Whether a ray from `point` toward the eye along `to_eye` reaches
/// the eye without hitting the mesh. The coarse depth buffer is checked first; this ray resolves
/// uncertain texels and those made apparently visible only by the grazing allowance. Orthographic
/// rays travel parallel to the view direction up to the eye plane.
fn ray_reaches_eye(context: &RasterCtx, depth: &EyeDepth, point: Vec3, geometric_normal: Vec3, to_eye: Vec3) -> bool {
    let direction = depth.orthographic_to_eye.unwrap_or(to_eye);
    let eye_distance = (context.eye - point).dot(direction);
    let lift = depth.bias * RAY_START_PER_BIAS;
    if !eye_distance.is_finite() {
        return true;
    }

    // Orthographic points on or behind the eye plane cannot be visible
    if eye_distance <= 0.0 {
        return false;
    }

    if lift >= eye_distance {
        return true;
    }

    // Lift off the surface on the eye's side to avoid self-hits without skipping nearby occluders
    let side = if geometric_normal.dot(direction) < 0.0 { -geometric_normal } else { geometric_normal };
    let origin = point + side * lift + direction * lift;
    !context.bvh.occluded(origin, direction, eye_distance - lift)
}

/// Resolve coarse depth uncertainty without letting a grazing allowance hide nearby geometry
fn surface_visible(context: &RasterCtx, depth: &EyeDepth, point: Vec3, geometric_normal: Vec3, to_eye: Vec3, grazing_offset: f32, off_surface: f32) -> bool {
    // Mirror displacement may cross the source surface; grazing displacement may cross an occluder
    let allowed_point = point + to_eye * off_surface;
    let tested = allowed_point + to_eye * grazing_offset;
    let (visible, uncertain) = depth.visibility(tested);
    if visible {
        // Confirm past mirror displacement so a grazing offset cannot skip a foreground sheet
        return (grazing_offset <= 0.0 || depth.visible(allowed_point)) || ray_reaches_eye(context, depth, allowed_point, geometric_normal, to_eye);
    }

    uncertain && ray_reaches_eye(context, depth, allowed_point, geometric_normal, to_eye)
}

/// Which surfaces in a stamp's volume it reaches, by how far their normal turns from the stamp's.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum Facing {
    /// Surfaces on the stamp's side (TextureCraft's own painting).
    #[default]
    Front,
    /// A smooth fade over the cosine between a texel's normal and the stamp's: everything at `full` and above,
    /// nothing at `none` and below (`none` < `full`). Off by default; for strokes replayed from an imported project,
    /// whose brush fades by that angle and not by the view.
    Fade { full: f32, none: f32 },
    /// Every surface in the volume, whichever way it faces.
    Any,
}

/// How far from a stamp's centre a texel lies, and so which surfaces in its volume it reaches.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum Reach {
    /// The texel's offset laid flat on the stamp's plane, cut off at the stamp's depth (TextureCraft's own painting).
    #[default]
    Plane,
    /// The offset laid flat, on a disc that narrows with the texel's distance from the stamp's plane ([`round_reach`]):
    /// the tip reaches full width at the stamp's height and closes one radius in front of it and behind it, so a
    /// surface that falls away from the stamp (a wall past an edge, a sheet behind another) fades out the further off
    /// it lies. A surface no further than `slack` of its texels off the plane counts as on it, and the ones beyond by
    /// what is left, so a stamp a few texels wide reaches deeper for its size than a wide one. The stamp's depth is not
    /// used. Off by default; for strokes replayed from an imported project, whose dabs reach so (measured).
    Round { slack: f32 },
    /// The tip thrown on the surfaces as a slide on a screen: each texel read where the ray to it from the `eye` crosses
    /// the stamp's plane, the cover falling evenly with the way along that ray from the plane to nothing at one radius,
    /// in front of it and behind it, counted from `slack` of a texel as for [`Reach::Round`]. Without an eye (a view without perspective) the rays run along the stamp's normal.
    /// The stamp's depth is not used. For strokes replayed from an imported project whose tip faces the camera (measured
    /// on six projects; at one's own resolution, laid along the normal, a row of small dabs slid off the reference's
    /// where the surface turns from the view).
    Fading { eye: Option<Vec3>, slack: f32 },
}

impl Reach {
    /// The offset from the stamp's centre at which `position` reads the tip: on the stamp's plane for [`Reach::Fading`],
    /// the texel's own otherwise.
    pub fn read_at(self, stamp: &Stamp, position: Vec3) -> Vec3 {
        let offset = position - stamp.center;
        let Reach::Fading { eye, .. } = self else { return offset };
        if let Some(eye) = eye {
            let (to_plane, to_texel) = ((eye - stamp.center).dot(stamp.normal), (eye - position).dot(stamp.normal));
            // a texel beside the eye or behind it lies on no ray through the plane
            if to_plane > 0.0 && to_texel > to_plane * 0.01 {
                return eye + (position - eye) * (to_plane / to_texel) - stamp.center;
            }
        }
        offset - stamp.normal * offset.dot(stamp.normal)
    }
}

/// The disc's width at a height of `x` radii off the stamp's plane is `(1 − x²)` to this power (measured together with
/// the slack on two whole projects at their own resolutions: 0.87 to 0.9 fit both best).
const ROUND_REACH_POWER: f32 = 0.87;

/// Half the side of the box a stamp's surfaces are gathered in, in its radii.
const GATHERED: f32 = 1.42;

/// How far from a stamp's centre a texel lies, as a share of the tip's width at the texel's height (infinite: out of
/// reach). `offset` goes from the centre to the texel, `normal` is the stamp's unit normal, `radius` its radius. Heights
/// count from `slack` off the stamp's plane (at most as far as surfaces are gathered).
pub fn round_reach(offset: Vec3, normal: Vec3, radius: f32, slack: f32) -> f32 {
    if radius.is_nan() || radius <= 0.0 {
        return f32::INFINITY;
    }
    let along = offset.dot(normal);
    let flat = (offset - normal * along).length();
    let height = past_slack(along.abs(), radius, slack) / radius;
    if height >= 1.0 || height.is_nan() {
        return f32::INFINITY;
    }
    flat / radius * (1.0 - height * height).powf(-ROUND_REACH_POWER)
}

/// What is left of a `height` off the plane of a stamp of `radius` past `slack` (at most as far as surfaces are gathered).
fn past_slack(height: f32, radius: f32, slack: f32) -> f32 {
    let past = height - slack.clamp(0.0, (GATHERED - 1.0) * radius);
    // a NaN height stays one
    if past < 0.0 { 0.0 } else { past }
}

/// What the rasterizer reads.
pub struct RasterCtx<'a> {
    pub mesh: &'a Mesh,
    pub bvh: &'a Bvh,
    pub gbuf: &'a UvGBuffer,
    pub material: usize,
    /// Camera visibility (None paints hidden surfaces too, e.g. for scripted strokes).
    pub depth: Option<&'a EyeDepth>,
    pub eye: Vec3,
    pub backface_culling: bool,
    /// Angle fade from/to in degrees.
    pub angle_fade: (f32, f32),
    pub shape: Shape<'a>,
    /// Which surfaces a stamp reaches by their turn from its normal ([`Facing::Front`] for painting).
    pub facing: Facing,
    /// How far a stamp reaches ([`Reach::Plane`] for painting).
    pub reach: Reach,
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Accumulate `stamps` using the canvas's stamp blending mode.
pub fn rasterize(canvas: &mut StrokeCanvas, context: &RasterCtx, stamps: &[Stamp]) {
    rasterize_with_stencil(canvas, context, stamps, None);
}

/// Capture a screen stencil at each contributing surface of a shared-UV world stroke.
/// Pass the same stroke-local stencil for each batch and a fresh stencil for the next stroke.
pub fn rasterize_with_stencil(canvas: &mut StrokeCanvas, context: &RasterCtx, stamps: &[Stamp], stencil: Option<&mut texturecraft_compose::Stencil>) {
    let mut stencil = stencil.filter(|_| context.gbuf.shared_surfaces);
    if (canvas.alpha.width(), canvas.alpha.height()) != (context.gbuf.width, context.gbuf.height)
        && let Some(stencil) = stencil.as_deref_mut()
    {
        stencil.surface_samples = None;
    }

    canvas.fit(context.gbuf);
    let scan = Scan::new(context);
    let mut triangles = Vec::new();
    for stamp in stamps {
        if !scan.triangles(stamp, &mut triangles) {
            continue;
        }

        if let Some(stencil) = stencil.as_deref_mut() {
            let sample = |position, alpha, owner| ProjectedDab::sample(stencil, position, alpha, owner);
            let parts = scan.scan(stamp, &triangles, &sample);
            add_projected_stamp(canvas, context, stencil, parts, stamp.source);
        } else if context.gbuf.shared_surfaces
            && let Some(mut places) = canvas.places.take()
        {
            let mut hits = Vec::new();
            let center = scan.placed_footprint(stamp, &triangles, &mut hits);
            for (x, y, (alpha, place)) in hits {
                canvas.texels.push((x, y, alpha));
                let kept = places.entry(y * context.gbuf.width + x).or_insert((alpha, place));
                if alpha > kept.0 {
                    *kept = (alpha, place);
                }
            }
            canvas.places = Some(places);
            canvas.add_stamp(center, stamp.source);
        } else {
            let center = scan.footprint(stamp, &triangles, &mut canvas.texels);
            canvas.add_stamp(center, stamp.source);
        }
    }
}

/// The texels one stamp reaches, `(x, y, alpha)` with its shape, flow and fades: what [`rasterize`] lays for it,
/// without laying it (for tools that use a stamp's texels themselves, such as replayed smudging).
pub fn footprint(context: &RasterCtx, stamp: &Stamp) -> Vec<(u32, u32, f32)> {
    let mut texels = Vec::new();
    let scan = Scan::new(context);
    let mut triangles = Vec::new();
    if scan.triangles(stamp, &mut triangles) {
        scan.footprint(stamp, &triangles, &mut texels);
    }
    texels
}

/// [`footprint`] with the place on the mesh each texel is painted at: where surfaces share a texel, the one the stamp
/// reaches with the stronger alpha.
pub fn placed_footprint(context: &RasterCtx, stamp: &Stamp) -> Vec<(u32, u32, (f32, Vec3))> {
    let mut texels = Vec::new();
    let scan = Scan::new(context);
    let mut triangles = Vec::new();
    if scan.triangles(stamp, &mut triangles) {
        scan.placed_footprint(stamp, &triangles, &mut texels);
    }
    texels
}

/// What every stamp of a batch shares while its texels are found.
struct Scan<'c, 'a> {
    context: &'c RasterCtx<'a>,
    fade_lo: f32,
    fade_hi: f32,
    /// The camera's scale, shared by every candidate texel.
    pixels_per_unit: f32,
}

impl<'c, 'a> Scan<'c, 'a> {
    fn new(context: &'c RasterCtx<'a>) -> Scan<'c, 'a> {
        let pixels_per_unit = context.depth.map_or(1.0, |depth| {
            let ndc_per_unit = depth.view_proj.row(1).truncate().length();
            (depth.height as f32 * ndc_per_unit).max(f32::EPSILON)
        });
        Scan { context, fade_lo: context.angle_fade.1.to_radians().cos(), fade_hi: context.angle_fade.0.to_radians().cos(), pixels_per_unit }
    }

    /// The triangles that may touch the stamp's volume, stored in the scratch buffer
    fn triangles(&self, stamp: &Stamp, triangles: &mut Vec<u32>) -> bool {
        let context = self.context;
        if stamp.radius.is_nan() || stamp.radius <= 0.0 || !stamp.center.is_finite() {
            return false;
        }

        let extent = match context.reach {
            Reach::Plane => stamp.world_extent(),
            Reach::Round { .. } | Reach::Fading { .. } => Vec3::splat(stamp.radius * stamp.depth.max(1.0) * GATHERED),
        };
        triangles.clear();
        context.bvh.query_box(stamp.center - extent, stamp.center + extent, |triangle| triangles.push(triangle));

        true
    }

    fn footprint(&self, stamp: &Stamp, triangles: &[u32], texels: &mut Vec<(u32, u32, f32)>) -> [f32; 2] {
        self.gather(self.scan(stamp, triangles, &|_, alpha, _| Some(alpha)), |alpha| *alpha, texels)
    }

    fn placed_footprint(&self, stamp: &Stamp, triangles: &[u32], texels: &mut Vec<(u32, u32, (f32, Vec3))>) -> [f32; 2] {
        self.gather(self.scan(stamp, triangles, &|place, alpha, _| Some((alpha, place))), |(alpha, _)| *alpha, texels)
    }

    /// Joins a stamp's hits into `texels`, one per texel, and gives its center texel.
    fn gather<T>(&self, parts: Vec<TriTexels<T>>, alpha: impl Fn(&T) -> f32, texels: &mut Vec<(u32, u32, T)>) -> [f32; 2] {
        let center = Nearest::center(parts.iter().map(|(_, nearest, _)| nearest), self.context.gbuf.width);
        let mut has_non_owner_coverage = false;
        for (found, _, non_owner_coverage) in parts {
            has_non_owner_coverage |= non_owner_coverage;
            texels.extend(found);
        }

        if has_non_owner_coverage {
            // Apply the strongest coverage once per texel before blending this stamp
            texels.sort_unstable_by(|a, b| (a.1, a.0).cmp(&(b.1, b.0)).then_with(|| alpha(&b.2).total_cmp(&alpha(&a.2))));
            texels.dedup_by_key(|t| (t.0, t.1));
        }

        center
    }

    fn scan<T: Send>(&self, stamp: &Stamp, triangles: &[u32], sample: &(impl Fn(Vec3, f32, bool) -> Option<T> + Sync)) -> Vec<TriTexels<T>> {
        scan_triangles(triangles, |triangle| scan_triangle(self.context, stamp, triangle, (self.fade_lo, self.fade_hi), self.pixels_per_unit, sample))
    }
}

fn scan_triangles<T: Send>(triangles: &[u32], scan: impl Fn(u32) -> Option<TriTexels<T>> + Sync) -> Vec<TriTexels<T>> {
    // Keep small batches serial to avoid scheduling overhead
    const PARALLEL_TRIANGLE_THRESHOLD: usize = 16;

    if triangles.len() > PARALLEL_TRIANGLE_THRESHOLD {
        triangles.par_iter().filter_map(|&triangle| scan(triangle)).collect()
    } else {
        triangles.iter().filter_map(|&triangle| scan(triangle)).collect()
    }
}

fn add_projected_stamp(
    canvas: &mut StrokeCanvas,
    context: &RasterCtx,
    stencil: &mut texturecraft_compose::Stencil,
    parts: Vec<TriTexels<ProjectedDab>>,
    source: Option<StampSource>,
) {
    let center = Nearest::center(parts.iter().map(|(_, nearest, _)| nearest), context.gbuf.width);
    let shared = parts.iter().any(|(_, _, non_owner)| *non_owner);
    if !shared && stencil.surface_samples.is_none() {
        // The owner can be sampled on demand throughout preview and commit
        canvas.texels.extend(parts.into_iter().flat_map(|(hits, _, _)| hits).map(|(x, y, hit)| (x, y, hit.strength)));
        canvas.add_stamp(center, source);
        return;
    }

    let mut hits: Vec<_> = parts.into_iter().flat_map(|(hits, _, _)| hits).collect();
    if shared {
        // Choose the strongest visible stencil contribution before blending the dab
        hits.sort_unstable_by(|a, b| (a.1, a.0).cmp(&(b.1, b.0)).then_with(|| b.2.coverage().total_cmp(&a.2.coverage())));
        hits.dedup_by_key(|hit| (hit.0, hit.1));
    }

    for (x, y, hit) in &mut hits {
        hit.previous_alpha = from_u16(canvas.alpha.get(*x, *y)[0]);
        canvas.texels.push((*x, *y, hit.strength));
    }

    let blending = canvas.stamp_blending;
    canvas.add_stamp_with(center, source, |alpha, deposits| {
        let mut overrides = stencil.surface_samples.take().unwrap_or_default();
        let samples = std::sync::Arc::make_mut(&mut overrides);
        let mut hits = hits.into_iter();

        // Pickup may skip texels or reduce their weight, and preserves footprint order
        for &(x, y, strength) in deposits {
            let Some((_, _, hit)) = hits.find(|(column, row, _)| (*column, *row) == (x, y)) else { break };
            if strength <= 0.0 {
                continue;
            }

            samples.update(x, y, hit.owner, |stored| {
                let previous = stored.unwrap_or_else(|| {
                    // A previous owner-only dab can be reconstructed from the original projection
                    if hit.previous_alpha > 0.0
                        && let Some(surface) = context.gbuf.surface(context.mesh, (y * context.gbuf.width + x) as usize)
                        && let Some((color, factor)) = stencil.paint_world(surface.pos)
                    {
                        let [red, green, blue] = color.unwrap_or_default();
                        return [red, green, blue, factor];
                    }

                    [0.0; 4]
                });
                hit.blend(previous, strength, from_u16(alpha.get(x, y)[0]), blending)
            });
        }

        stencil.surface_samples = Some(overrides);
    });
}

/// Texels of one triangle a stamp covers, and those nearest the stamp center.
/// The flag is set when some painted texels are owned by another triangle in the G-buffer
/// (the mesh has parts sharing UVs).
type TriTexels<T> = (Vec<(u32, u32, T)>, Nearest, bool);

/// How close (in squared texels of the triangle) a texel's squared distance to a stamp center may
/// come to the nearest one and still count as tied with it. Of tied texels the first row-major is
/// the center, so a stamp centered on a texel edge or corner picks the same texel whatever the
/// rounding there (the GPU smudge finds the same one; distances near the allowance's edge may
/// still round apart, far rarer than at a texel edge).
const CENTER_TIE: f32 = 1.0 / 16.0;

mod nearest;
use nearest::Nearest;

/// Barycentric tolerance for identifying an indexed edge shared with the owner.
const SHARED_EDGE_WEIGHT_SLACK: f32 = 1e-6;

fn scan_triangle<T>(
    context: &RasterCtx,
    stamp: &Stamp,
    triangle: u32,
    (fade_start_cosine, fade_end_cosine): (f32, f32),
    pixels_per_unit: f32,
    sample: &impl Fn(Vec3, f32, bool) -> Option<T>,
) -> Option<TriTexels<T>> {
    if context.mesh.material_of(triangle as usize) != Some(context.material) {
        return None;
    }

    let [first, second, third] = context.mesh.tri(triangle as usize)?;
    let (uv_a, uv_b, uv_c) = (context.mesh.uvs.get(first)?, context.mesh.uvs.get(second)?, context.mesh.uvs.get(third)?);
    let (position_a, position_b, position_c) = (context.mesh.positions.get(first)?, context.mesh.positions.get(second)?, context.mesh.positions.get(third)?);
    let (normal_a, normal_b, normal_c) = (context.mesh.normals.get(first)?, context.mesh.normals.get(second)?, context.mesh.normals.get(third)?);
    let (width, height) = (context.gbuf.width, context.gbuf.height);
    let world_cross = (*position_b - *position_a).cross(*position_c - *position_a);
    let seen_geometric_normal = world_cross.try_normalize().map(|normal| stamp.source.map_or(normal, |source| source.direction(normal)));
    let (left, top, right, bottom) = uv_texel_bounds([*uv_a, *uv_b, *uv_c], (width, height));

    // Stamp radius in texels on this triangle: texel area over world area
    let uv_area = (*uv_b - *uv_a).perp_dot(*uv_c - *uv_a).abs() * width as f32 * height as f32;
    let world_area = world_cross.length();
    // A step of one texel across and down on this triangle, in stamp coordinates
    let texel_size = Vec2::new(width as f32, height as f32);
    let (uv_first, uv_second) = ((*uv_b - *uv_a) * texel_size, (*uv_c - *uv_a) * texel_size);
    let (edge_first, edge_second) = (*position_b - *position_a, *position_c - *position_a);
    let turn = uv_first.perp_dot(uv_second);
    let steps = [(edge_first * uv_second.y - edge_second * uv_first.y) / turn, (edge_second * uv_first.x - edge_first * uv_second.x) / turn]
        .map(|step| Vec2::new(step.dot(stamp.tangent), step.dot(stamp.bitangent)) / stamp.radius);
    let shape = context.shape.at_steps(stamp.radius * (uv_area / world_area).sqrt(), steps);

    // A texel's side on this triangle in world units
    let texel_side = if uv_area > 0.0 { (world_area / uv_area).sqrt() } else { 0.0 };

    // The center's tie allowance in squared world units
    let tie = if uv_area > 0.0 { CENTER_TIE * world_area / uv_area } else { 0.0 };

    // Layouts without UV overlaps only scan texels owned by this triangle
    let shared_uvs = context.gbuf.shared_surfaces;
    let texel_size = DVec2::new(f64::from(width), f64::from(height));
    let uv_texels = [*uv_a, *uv_b, *uv_c].map(|uv| uv.as_dvec2() * texel_size);
    let edge_slack = uv_edge_slack(width.max(height));

    let mut texels = Vec::new();
    let mut center = Nearest::new();
    let mut has_non_owner_coverage = false;

    for y in top..bottom {
        for x in left..right {
            let texel = (y * width + x) as usize;
            let owner = context.gbuf.tri.get(texel).copied().unwrap_or(NO_TRI);
            let [b1, b2] = if owner == triangle {
                let Some(bary) = context.gbuf.bary.get(texel).copied() else { continue };

                bary
            } else if owner != NO_TRI && shared_uvs {
                let Some(bary) = uv_bary(uv_texels, (x, y), edge_slack) else { continue };

                // An indexed edge belongs to one continuous surface
                if shares_texel_edge(context.mesh, owner, [first, second, third], bary) {
                    continue;
                }

                bary
            } else {
                continue;
            };

            let b0 = 1.0 - b1 - b2;
            let position = *position_a * b0 + *position_b * b1 + *position_c * b2;
            let offset = position - stamp.center;
            let read_at = context.reach.read_at(stamp, position);
            let mut local_x = read_at.dot(stamp.tangent) / stamp.radius;
            let mut local_y = read_at.dot(stamp.bitangent) / stamp.radius;
            let flat_squared = local_x * local_x + local_y * local_y;
            // the round reach is never shorter than the flat one, so this bound holds for both
            if flat_squared > 2.0 {
                continue;
            }

            if context.reach == Reach::Plane && offset.dot(stamp.normal).abs() > stamp.radius * stamp.depth {
                continue;
            }

            let height_fade = match context.reach {
                Reach::Fading { slack, .. } => 1.0 - past_slack(offset.distance(read_at), stamp.radius, slack * texel_side) / stamp.radius,
                _ => 1.0,
            };
            if height_fade.is_nan() || height_fade <= 0.0 {
                continue;
            }

            let normal = (*normal_a * b0 + *normal_b * b1 + *normal_c * b2).try_normalize().unwrap_or(stamp.normal);
            if let Reach::Round { slack } = context.reach {
                // the tip is read at that distance, in the offset's direction on the stamp's plane
                let distance = round_reach(offset, stamp.normal, stamp.radius, slack * texel_side);
                if distance.is_nan() || distance * distance > 2.0 {
                    continue;
                }
                let flat = flat_squared.sqrt();
                let scale = if flat > 1e-6 { distance / flat } else { 1.0 };
                local_x *= scale;
                local_y *= scale;
            }

            center.add(u64::from(y) * u64::from(width) + u64::from(x), offset.length_squared(), tie);

            let turn = match context.facing {
                Facing::Front if normal.dot(stamp.normal) <= 0.0 => continue,
                Facing::Front | Facing::Any => 1.0,
                Facing::Fade { full, none } => smoothstep(none, full, normal.dot(stamp.normal)),
            };
            if turn <= 0.0 {
                continue;
            }

            // Allow half the stamp depth when the mirrored point is off an asymmetric surface
            let (seen, seen_normal) = stamp.source.map_or((position, normal), |source| (source.point(position), source.direction(normal)));
            let off_surface = if stamp.source.is_some() { stamp.radius * stamp.depth } else { 0.0 };
            let to_eye =
                context.depth.and_then(|depth| depth.orthographic_to_eye).unwrap_or_else(|| (context.eye - seen).try_normalize().unwrap_or(seen_normal));
            let facing = seen_normal.dot(to_eye);
            if context.backface_culling && facing <= 0.0 {
                continue;
            }

            if let Some(depth) = context.depth {
                let grazing_offset = grazing_allowance(depth, seen, facing, pixels_per_unit);
                if !surface_visible(context, depth, seen, seen_geometric_normal.unwrap_or(seen_normal), to_eye, grazing_offset, off_surface) {
                    continue;
                }
            }

            let fade = if context.backface_culling { smoothstep(fade_start_cosine, fade_end_cosine, facing) } else { 1.0 };
            let alpha = shape.sample(local_x, local_y, stamp.hardness, stamp.seed) * stamp.flow * fade * turn * height_fade;
            if alpha > 0.0
                && let Some(hit) = sample(position, alpha, owner == triangle)
            {
                texels.push((x, y, hit));
                has_non_owner_coverage |= owner != triangle;
            }
        }
    }

    (center.distance < f32::MAX || !texels.is_empty()).then_some((texels, center, has_non_owner_coverage))
}

/// Whether this cover sits on the indexed edge shared with the G-buffer owner.
fn shares_texel_edge(mesh: &Mesh, owner: u32, vertices: [usize; 3], [second_weight, third_weight]: [f32; 2]) -> bool {
    let Some(owner_vertices) = mesh.tri(owner as usize) else { return false };

    let weights = [1.0 - second_weight - third_weight, second_weight, third_weight];
    let mut unshared_weights = vertices.into_iter().zip(weights).filter_map(|(vertex, weight)| (!owner_vertices.contains(&vertex)).then_some(weight));
    matches!((unshared_weights.next(), unshared_weights.next()), (Some(weight), None) if weight.abs() <= SHARED_EDGE_WEIGHT_SLACK)
}

/// Fill texels whose G-buffer owner is one of the selected triangles.
pub fn fill_triangles(canvas: &mut StrokeCanvas, gbuf: &UvGBuffer, selected: &BTreeSet<u32>) {
    fill_coverage(canvas, gbuf, |_, triangle| f32::from(selected.contains(&triangle)));
}

/// Fill every texel a selected triangle covers, including those owned by another UV surface.
pub fn fill_triangle_surfaces(canvas: &mut StrokeCanvas, mesh: &Mesh, material: usize, gbuf: &UvGBuffer, selected: &BTreeSet<u32>) {
    if !gbuf.shared_surfaces {
        fill_triangles(canvas, gbuf, selected);
        return;
    }

    let triangles = selected.iter().copied().filter(|&triangle| mesh.material_of(triangle as usize) == Some(material));
    fill_overlapping_texels(canvas, mesh, gbuf, triangles, |_, triangle, bary| f32::from(bary.is_some() || selected.contains(&triangle)));
}

/// One-shot fill of the texture set's texels: `coverage(texel index, triangle)` gives each
/// covered texel's alpha from the G-buffer owner.
pub fn fill_coverage(canvas: &mut StrokeCanvas, gbuf: &UvGBuffer, coverage: impl Fn(usize, u32) -> f32 + Sync) {
    let width = gbuf.width.max(1);
    canvas.fit(gbuf);

    canvas.texels = gbuf
        .tri
        .par_iter()
        .enumerate()
        .filter(|(_, triangle)| **triangle != NO_TRI)
        .filter_map(|(texel, &triangle)| {
            let alpha = coverage(texel, triangle).min(1.0);
            let texel = texel as u32;
            (alpha > 0.0).then_some((texel % width, texel / width, alpha))
        })
        .collect();
    canvas.add_stamp([0.0; 2], None);
}

/// One-shot fill using the strongest coverage returned for the surfaces at each texel.
/// The callback can be skipped once that texel has full coverage.
pub fn fill_coverage_surfaces(canvas: &mut StrokeCanvas, mesh: &Mesh, material: usize, gbuf: &UvGBuffer, coverage: impl Fn(usize, &Surface) -> f32 + Sync) {
    let owner_coverage = |texel| gbuf.surface(mesh, texel).map_or(0.0, |surface| coverage(texel, &surface));
    if !gbuf.shared_surfaces {
        fill_coverage(canvas, gbuf, |texel, _| owner_coverage(texel));
        return;
    }

    let triangles = mesh.triangles_of(material).map(|triangle| triangle as u32);
    fill_overlapping_texels(canvas, mesh, gbuf, triangles, |texel, triangle, bary| match bary {
        Some([second, third]) => surface_at(mesh, triangle, second, third).map_or(0.0, |surface| coverage(texel, &surface)),
        None => owner_coverage(texel),
    });
}

fn fill_overlapping_texels(
    canvas: &mut StrokeCanvas,
    mesh: &Mesh,
    gbuf: &UvGBuffer,
    triangles: impl Iterator<Item = u32>,
    coverage: impl Fn(usize, u32, Option<[f32; 2]>) -> f32 + Sync,
) {
    // One working coverage value per texel in each active band
    const BAND_ROWS: u32 = 32;

    let width = gbuf.width.max(1) as usize;
    let band_texels = width * BAND_ROWS as usize;
    let triangles: Vec<_> = triangles.filter_map(|index| FillTriangle::new(mesh, index, gbuf.width, gbuf.height)).collect();
    let mut bands = vec![Vec::new(); gbuf.height.div_ceil(BAND_ROWS) as usize];
    for triangle in &triangles {
        let first_band = (triangle.rows.start / BAND_ROWS) as usize;
        let after_last_band = triangle.rows.end.div_ceil(BAND_ROWS) as usize;
        for band in &mut bands[first_band..after_last_band] {
            band.push(triangle);
        }
    }

    canvas.fit(gbuf);
    let edge_slack = uv_edge_slack(gbuf.width.max(gbuf.height));
    canvas.texels = gbuf
        .tri
        .par_chunks(band_texels)
        .zip(bands.into_par_iter())
        .enumerate()
        .flat_map_iter(|(band_index, (owners, triangles))| {
            let first_texel = band_index * band_texels;
            let first_row = band_index as u32 * BAND_ROWS;
            let last_row = first_row + (owners.len() / width) as u32;
            let mut alphas: Vec<_> = owners
                .iter()
                .enumerate()
                .map(|(local, &owner)| if owner == NO_TRI { 0.0 } else { coverage(first_texel + local, owner, None).min(1.0) })
                .collect();

            for triangle in triangles {
                for y in triangle.rows.start.max(first_row)..triangle.rows.end.min(last_row) {
                    for x in triangle.columns.clone() {
                        let local = (y - first_row) as usize * width + x as usize;
                        let owner = owners[local];
                        if owner == NO_TRI || owner == triangle.index || alphas[local] >= 1.0 {
                            continue;
                        }

                        let Some(bary) = uv_bary(triangle.texel_uvs, (x, y), edge_slack) else { continue };

                        let alpha = coverage(first_texel + local, triangle.index, Some(bary)).min(1.0);
                        alphas[local] = alphas[local].max(alpha);
                    }
                }
            }

            alphas.into_iter().enumerate().filter_map(move |(local, alpha)| {
                let texel = first_texel + local;
                (alpha > 0.0).then_some(((texel % width) as u32, (texel / width) as u32, alpha))
            })
        })
        .collect();
    canvas.add_stamp([0.0; 2], None);
}

/// Non-owner covers beyond the indexed edges shared with their owners, in triangle order:
/// (texel index, covering triangle, barycentric weights of its vertices 1 and 2 at the texel
/// centre). Returns None if the GPU brush could not store the complete list.
pub fn non_owner_covers(mesh: &Mesh, material: usize, gbuf: &UvGBuffer, max_entries: usize) -> Option<Vec<(usize, u32, [f32; 2])>> {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    let triangles: Vec<_> = mesh.triangles_of(material).filter_map(|index| FillTriangle::new(mesh, index as u32, gbuf.width, gbuf.height)).collect();
    let edge_slack = uv_edge_slack(gbuf.width.max(gbuf.height));
    let entry_count = AtomicUsize::new(0);
    let batches = triangles
        .par_iter()
        .flat_map_iter(|triangle| {
            let mut covers = Vec::new();
            let Some(vertices) = mesh.tri(triangle.index as usize) else { return covers };

            for y in triangle.rows.clone() {
                if entry_count.load(Relaxed) > max_entries {
                    return Vec::new();
                }

                let previous_len = covers.len();
                for x in triangle.columns.clone() {
                    let texel = (y * gbuf.width + x) as usize;
                    let owner = gbuf.tri[texel];
                    if owner == NO_TRI || owner == triangle.index {
                        continue;
                    }

                    let Some(bary) = uv_bary(triangle.texel_uvs, (x, y), edge_slack) else { continue };

                    if !shares_texel_edge(mesh, owner, vertices, bary) {
                        covers.push((texel, triangle.index, bary));
                    }
                }

                // Count one row at a time to avoid contending on every covered texel
                let added = covers.len() - previous_len;
                if added != 0 && entry_count.fetch_add(added, Relaxed).saturating_add(added) > max_entries {
                    return Vec::new();
                }
            }

            covers
        })
        .collect_vec_list();
    let entry_count = entry_count.into_inner();
    if entry_count > max_entries {
        return None;
    }

    let mut covers = Vec::with_capacity(entry_count);
    for mut batch in batches {
        covers.append(&mut batch);
    }
    Some(covers)
}

/// A dab in texture space (2D view painting): center and radius in UV units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UvStamp {
    /// Half-open atlas bounds of the tile this part of a dab belongs to.
    pub clip: Option<[u32; 4]>,
    pub center: texturecraft_geom::glam::Vec2,
    pub radius: f32,
    pub angle: f32,
    pub flow: f32,
    pub hardness: f32,
    pub seed: u32,
    /// The symmetry copy this dab belongs to (None: the stroke itself), so a smudge's copies each
    /// drag their own trail as in the 3D view
    pub source: Option<StampSource>,
}

impl UvStamp {
    /// This stamp as a stamp on the mesh, at the surface under its centre: its texture's x and up as the tip's axes
    /// (turned by its angle), its radius `world_per_uv` mesh units per unit of texture. For laying a 2D-view stamp
    /// where only the mesh can say where it goes, such as a symmetry copy. `None` off the texture set.
    pub fn on_mesh(&self, mesh: &Mesh, gbuf: &UvGBuffer, world_per_uv: f32) -> Option<Stamp> {
        self.placed(mesh, gbuf, world_per_uv, |_, along_u, up| (along_u, up))
    }

    /// [`UvStamp::on_mesh`] with the mesh's own tangent there, interpolated between the vertices, as the tip's x: it
    /// turns from the texture's where neighbouring triangles' textures run differently. The tip reads in the texture
    /// as it lies there, on a mirrored island too.
    pub fn along_tangent(&self, mesh: &Mesh, gbuf: &UvGBuffer, world_per_uv: f32) -> Option<Stamp> {
        self.placed(mesh, gbuf, world_per_uv, |surface, _, up| {
            let across = surface.nrm.cross(surface.tangent.truncate());
            (surface.tangent.truncate(), if across.dot(up) < 0.0 { -across } else { across })
        })
    }

    /// The stamp on the mesh: `axes` gives the unturned tip's x and up from the surface there and the texture's own.
    fn placed(&self, mesh: &Mesh, gbuf: &UvGBuffer, world_per_uv: f32, axes: impl Fn(&Surface, Vec3, Vec3) -> (Vec3, Vec3)) -> Option<Stamp> {
        let (w, h) = (gbuf.width, gbuf.height);
        let (x, y) = (self.center.x * w as f32, self.center.y * h as f32);
        if !(x >= 0.0 && y >= 0.0 && x < w as f32 && y < h as f32) {
            return None;
        }
        let i = y as usize * w as usize + x as usize;
        let surface = gbuf.surface(mesh, i)?;
        let triangle = *gbuf.tri.get(i)?;
        let [a, b, c] = mesh.tri(triangle as usize)?;
        let (pa, pb, pc) = (mesh.positions.get(a)?, mesh.positions.get(b)?, mesh.positions.get(c)?);
        let (ua, ub, uc) = (mesh.uvs.get(a)?, mesh.uvs.get(b)?, mesh.uvs.get(c)?);
        // the surface's change along the texture's u and v
        let (e1, e2, d1, d2) = (*pb - *pa, *pc - *pa, *ub - *ua, *uc - *ua);
        let det = d1.perp_dot(d2);
        if det.abs() < f32::MIN_POSITIVE {
            return None;
        }
        let along_u = (e1 * d2.y - e2 * d1.y) / det;
        let along_v = (e2 * d1.x - e1 * d2.x) / det;
        let normal = surface.nrm.try_normalize()?;
        let flat = |v: Vec3| (v - normal * normal.dot(v)).try_normalize();
        // texel rows run down: the tip's up is against v
        let (right, up) = axes(&surface, along_u, -along_v);
        let (right, up) = (flat(right)?, flat(up)?);
        let (sin, cos) = self.angle.to_radians().sin_cos();
        let tangent = (right * cos + up * sin).try_normalize()?;
        let side = if normal.cross(right).dot(up) < 0.0 { -1.0 } else { 1.0 };
        let radius = self.radius * world_per_uv;
        // the surface is the one under the texel's middle, the centre anywhere within the texel
        let (du, dv) = (self.center.x - (x.floor() + 0.5) / w as f32, self.center.y - (y.floor() + 0.5) / h as f32);
        (radius.is_finite() && radius > 0.0).then_some(Stamp {
            center: surface.pos + along_u * du + along_v * dv,
            normal,
            tangent,
            bitangent: normal.cross(tangent) * side,
            radius,
            flow: self.flow,
            hardness: self.hardness,
            depth: 1.0,
            seed: self.seed,
            source: self.source,
        })
    }
}

/// Accumulate UV-space stamps into `canvas` (only texels covered by the texture set).
pub fn rasterize_uv(canvas: &mut StrokeCanvas, gbuf: &UvGBuffer, shape: Shape, stamps: &[UvStamp]) {
    lay_uv(canvas, gbuf, shape, stamps, true);
}

/// [`rasterize_uv`] over every texel a stamp reaches, on the UV islands or between them: a brush in the 2D view of
/// an imported project paints the texture itself, so a filter that reads a painted mask finds the paint past the
/// islands' borders.
pub fn rasterize_uv_unclipped(canvas: &mut StrokeCanvas, gbuf: &UvGBuffer, shape: Shape, stamps: &[UvStamp]) {
    lay_uv(canvas, gbuf, shape, stamps, false);
}

fn lay_uv(canvas: &mut StrokeCanvas, gbuf: &UvGBuffer, shape: Shape, stamps: &[UvStamp], islands_only: bool) {
    canvas.fit(gbuf);
    for stamp in stamps {
        if let Some(center) = uv_stamp_texels(&mut canvas.texels, gbuf, shape, stamp, islands_only) {
            canvas.add_stamp(center, stamp.source);
        }
    }
}

/// The texels one UV-space stamp reaches, `(x, y, alpha)`: what [`rasterize_uv`] lays for it, without laying it.
pub fn footprint_uv(gbuf: &UvGBuffer, shape: Shape, stamp: &UvStamp) -> Vec<(u32, u32, f32)> {
    let mut texels = Vec::new();
    uv_stamp_texels(&mut texels, gbuf, shape, stamp, true);
    texels
}

/// [`footprint_uv`] over every texel the stamp reaches, on the UV islands or between them: what
/// [`rasterize_uv_unclipped`] lays.
pub fn footprint_uv_unclipped(gbuf: &UvGBuffer, shape: Shape, stamp: &UvStamp) -> Vec<(u32, u32, f32)> {
    let mut texels = Vec::new();
    uv_stamp_texels(&mut texels, gbuf, shape, stamp, false);
    texels
}

/// Smudge one mixed-resolution UV dab. Every tile part reads from the same pre-dab canvas.
pub fn rasterize_uv_smudge(canvas: &mut StrokeCanvas, gbuf: &UvGBuffer, shape: Shape, source: Option<StampSource>, parts: impl IntoIterator<Item = UvStamp>) {
    canvas.fit(gbuf);
    let Some(mut pickup) = canvas.pickup.take() else { return };

    let painted = pickup.dab(&mut canvas.alpha, source, canvas.stamp_blending, |gather| {
        for part in parts {
            let Some(center) = uv_stamp_texels(&mut canvas.texels, gbuf, shape, &part, true) else { continue };

            limit_stamp(&mut canvas.texels, canvas.limit.as_ref());
            gather(&canvas.texels, center);
            canvas.texels.clear();
        }
    });

    if painted {
        for &(x, y, _) in pickup.deposits() {
            canvas.touch(x, y);
        }
    }
    canvas.pickup = Some(pickup);
}

/// Appends the texels `stamp` reaches to `texels` (on the texture set's islands only, when `islands_only`); its centre
/// in texels, `None` for a stamp that is no stamp.
fn uv_stamp_texels(texels: &mut Vec<(u32, u32, f32)>, gbuf: &UvGBuffer, shape: Shape, stamp: &UvStamp, islands_only: bool) -> Option<[f32; 2]> {
    if stamp.radius.is_nan() || stamp.radius <= 0.0 || !stamp.center.is_finite() {
        return None;
    }

    let (width, height) = (gbuf.width, gbuf.height);
    let (cx, cy, radius) = (stamp.center.x * width as f32, stamp.center.y * height as f32, stamp.radius * width as f32);
    let [left, top, right, bottom] = stamp.clip.unwrap_or([0, 0, width, height]);
    let reach = radius * Stamp::PLANAR_RADIUS_SCALE;
    let x0 = ((cx - reach).floor() as u32).max(left);
    let x1 = ((cx + reach).ceil() as u32).min(width).min(right);
    let y0 = ((cy - reach).floor() as u32).max(top);
    let y1 = ((cy + reach).ceil() as u32).min(height).min(bottom);
    let (sin, cos) = stamp.angle.to_radians().sin_cos();
    let shape = shape.at_steps(radius, [Vec2::new(cos, -sin) / radius, Vec2::new(-sin, -cos) / radius]);
    for y in y0..y1 {
        for x in x0..x1 {
            if islands_only && gbuf.tri.get((y * width + x) as usize).copied().unwrap_or(NO_TRI) == NO_TRI {
                continue;
            }

            // Orient the brush with y up while texel rows grow downward
            let (dx, dy) = ((x as f32 + 0.5 - cx) / radius, (cy - y as f32 - 0.5) / radius);
            let (brush_x, brush_y) = (dx * cos + dy * sin, -dx * sin + dy * cos);
            let alpha = shape.sample(brush_x, brush_y, stamp.hardness, stamp.seed) * stamp.flow;
            if alpha > 0.0 {
                texels.push((x, y, alpha));
            }
        }
    }

    Some([cx, cy])
}

#[cfg(test)]
mod tests {
    /// A stamp centered on a texel corner ties four texels: the first row-major one is the
    /// center, from whichever triangle it comes; a nearer texel beyond the allowance wins alone
    #[test]
    fn tied_stamp_centers_pick_the_first_row_major_texel() {
        let mut first = super::Nearest::new();
        let mut second = super::Nearest::new();
        let width = 8;
        let tie = super::CENTER_TIE;
        second.add(3 * 8 + 3, 0.5, tie);
        second.add(3 * 8 + 4, 0.5 + 1e-6, tie);
        first.add(4 * 8 + 3, 0.5 - 1e-6, tie);
        first.add(4 * 8 + 4, 0.5, tie);
        assert_eq!(super::Nearest::center([&first, &second].into_iter(), width), [3.5, 3.5]);

        first.add(5 * 8 + 5, 0.5 - 2.0 * tie, tie);
        assert_eq!(super::Nearest::center([&first, &second].into_iter(), width), [5.5, 5.5]);
    }

    use super::*;
    use texturecraft_geom::primitives;

    #[test]
    fn disconnected_edges_through_texel_centers_fill_the_selected_surface() {
        let positions = [-Vec3::X, Vec3::X, Vec3::Z];

        // Slivers on opposite sides of the diagonal, each with its own vertices along it
        let uvs = [Vec2::ZERO, Vec2::ONE, Vec2::new(0.0, 0.001), Vec2::ZERO, Vec2::ONE, Vec2::new(0.001, 0.0)];
        let mesh = Mesh::from_parts(
            positions.into_iter().chain(positions.map(|point| point + Vec3::Y)).collect(),
            Some(vec![Vec3::Y; 6]),
            uvs.to_vec(),
            (0..6).collect(),
            "two thin parts",
        )
        .unwrap();
        let gbuf = UvGBuffer::new(&mesh, 0, 256, 256).unwrap();
        let center = 128 * gbuf.width as usize + 128;
        let mut canvas = StrokeCanvas::new(gbuf.width, gbuf.height);

        fill_triangle_surfaces(&mut canvas, &mesh, 0, &gbuf, &BTreeSet::from([0]));

        assert_eq!(gbuf.tri[center], 1);
        assert_eq!(gbuf.overlaps, 0, "parts that only meet along an edge do not overlap");
        assert!(canvas.alpha.get(128, 128)[0] > 0, "the selected triangle shares the diagonal through this texel center");
    }

    #[test]
    fn tilted_normals_do_not_hide_a_visible_grazing_plane() {
        let mut plane = primitives::plane(2.0, 8);
        plane.normals.fill(Vec3::new(0.0, 0.866_025_4, -0.5));
        let camera = looking_down(3.0);
        let all = painted(&plane, &camera, Vec3::ZERO, 0.3, false, false);
        let visible = painted(&plane, &camera, Vec3::ZERO, 0.3, false, true);

        let to_eye = camera.eye().normalize();
        assert!(plane.normals.first().is_some_and(|normal| normal.dot(to_eye) < 0.0));
        assert!(Vec3::Y.dot(to_eye) > 0.0, "the geometric plane faces the eye");
        assert!(all > 1000, "the stamp reaches the plane");
        assert_eq!(visible, all, "tilted shading normals must not move the ray below the plane");
    }

    #[test]
    fn mirrored_stamp_accepts_a_source_behind_its_surface() {
        use texturecraft_geom::glam::{Mat3, Vec2};

        let corners = [Vec3::new(-1.0, 0.03, -1.0), Vec3::new(1.0, 0.03, -1.0), Vec3::new(1.0, 0.03, 1.0), Vec3::new(-1.0, 0.03, 1.0)];
        let source_corners = corners.map(|point| Vec3::new(point.x, -0.02, point.z));
        let uvs = [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y].into_iter().chain([Vec2::ZERO; 4]).collect();
        let indices = [0, 2, 1, 0, 3, 2, 4, 6, 5, 4, 7, 6].to_vec();
        let mesh = Mesh::from_parts(corners.into_iter().chain(source_corners).collect(), None, uvs, indices, "asymmetric mirror").unwrap();
        let camera = looking_down(45.0);
        let bvh = Bvh::new(&mesh);
        let gbuf = UvGBuffer::new(&mesh, 0, 128, 128).unwrap();
        let depth = EyeDepth::render(&mesh, &camera, 480, 270);
        let context = RasterCtx {
            mesh: &mesh,
            bvh: &bvh,
            gbuf: &gbuf,
            material: 0,
            depth: Some(&depth),
            eye: camera.eye(),
            backface_culling: false,
            angle_fade: (89.0, 90.0),
            shape: Shape::new(crate::BrushAlpha::Round, None, None, Default::default()),
            facing: Facing::Front,
            reach: Reach::Plane,
        };
        let stamp = Stamp {
            center: Vec3::new(0.0, 0.03, 0.0),
            normal: Vec3::Y,
            tangent: Vec3::X,
            bitangent: Vec3::Z,
            radius: 0.3,
            flow: 1.0,
            hardness: 0.9,
            depth: 1.0,
            seed: 0,
            source: Some(crate::StampSource { origin: Vec3::ZERO, to_source: Mat3::from_diagonal(Vec3::new(1.0, -1.0, 1.0)) }),
        };
        let mut canvas = StrokeCanvas::new(128, 128);
        let mapped = Vec3::new(0.0, -0.03, 0.0);
        let to_eye = (camera.eye() - mapped).normalize();

        assert_eq!(stamp.source.map(|source| source.point(stamp.center)), Some(mapped));
        assert!(stamp.radius * stamp.depth > 0.01, "the mapped point is inside the off-surface allowance");
        assert!(bvh.closest(mapped, to_eye, stamp.radius * stamp.depth).is_some(), "the old exact ray hits the source surface");
        assert!(!depth.visible(mapped), "the unshifted depth query rejects the mapped point");
        assert!(depth.visible(mapped + to_eye * stamp.radius * stamp.depth), "the off-surface query accepts it");
        rasterize(&mut canvas, &context, &[stamp]);

        assert!(from_u16(canvas.alpha.get(64, 64)[0]) > 0.9, "the mirrored stamp paints the visible copy texel");
    }

    #[test]
    fn grazing_ray_detects_a_sheet_inside_the_depth_allowance() {
        let positions = vec![Vec3::new(-0.2, -0.2, 0.005), Vec3::new(0.2, -0.2, 0.005), Vec3::new(0.0, 0.2, 0.005)];
        let mesh = Mesh::from_parts(positions, None, vec![texturecraft_geom::glam::Vec2::ZERO; 3], vec![0, 1, 2], "thin sheet").unwrap();
        let camera = looking_down(3.0);
        let mesh_bvh = Bvh::new(&mesh);
        let uv_buffer = UvGBuffer::new(&mesh, 0, 4, 4).unwrap();
        let depth = EyeDepth::render(&mesh, &camera, 480, 270);
        let context = RasterCtx {
            mesh: &mesh,
            bvh: &mesh_bvh,
            gbuf: &uv_buffer,
            material: 0,
            depth: Some(&depth),
            eye: camera.eye(),
            backface_culling: true,
            angle_fade: (89.0, 90.0),
            shape: Shape::new(crate::BrushAlpha::Round, None, None, Default::default()),
            facing: Facing::Front,
            reach: Reach::Plane,
        };
        let point = Vec3::ZERO;
        let to_eye = (camera.eye() - point).normalize();
        let pixels_per_unit = depth.height as f32 * depth.view_proj.row(1).truncate().length();
        let facing = Vec3::Y.dot(to_eye);
        let skip = grazing_allowance(&depth, point, facing, pixels_per_unit);

        assert!(skip > 0.005 / to_eye.z, "the sheet lies inside the allowance band");
        assert_eq!(depth.visibility(point), (false, true));
        assert!(depth.visible(point + to_eye * skip), "the allowance alone marks the hidden point visible");
        assert!(!surface_visible(&context, &depth, point, Vec3::Y, to_eye, skip, 0.0));
    }

    #[test]
    fn orthographic_occlusion_ray_stays_above_an_off_axis_point() {
        let positions = vec![Vec3::new(0.9, -0.2, 1.0), Vec3::new(1.1, -0.2, 1.0), Vec3::new(1.0, 0.2, 1.0)];
        let mesh = Mesh::from_parts(positions, None, vec![texturecraft_geom::glam::Vec2::ZERO; 3], vec![0, 1, 2], "blocker").unwrap();
        let camera = texturecraft_geom::OrbitCamera { pitch: 0.0, ortho: true, ..Default::default() };
        let mesh_bvh = Bvh::new(&mesh);
        let uv_buffer = UvGBuffer::new(&mesh, 0, 4, 4).unwrap();
        let depth = EyeDepth::render(&mesh, &camera, 128, 128);
        let context = RasterCtx {
            mesh: &mesh,
            bvh: &mesh_bvh,
            gbuf: &uv_buffer,
            material: 0,
            depth: Some(&depth),
            eye: camera.eye(),
            backface_culling: true,
            angle_fade: (89.0, 90.0),
            shape: Shape::new(crate::BrushAlpha::Round, None, None, Default::default()),
            facing: Facing::Front,
            reach: Reach::Plane,
        };
        let point = Vec3::new(1.0, 0.0, 0.0);
        let to_eye = (camera.eye() - point).normalize();

        assert!(!ray_reaches_eye(&context, &depth, point, Vec3::Z, to_eye));
    }

    #[test]
    fn orthographic_ray_rejects_points_on_or_behind_the_eye_plane() {
        let mesh = primitives::plane(2.0, 8);
        let camera = texturecraft_geom::OrbitCamera { ortho: true, ..Default::default() };
        let bvh = Bvh::new(&mesh);
        let gbuf = UvGBuffer::new(&mesh, 0, 4, 4).unwrap();
        let mut depth = EyeDepth::render(&mesh, &camera, 4, 4);
        depth.dist.fill(0.1);
        depth.dist[10] = f32::MAX;
        let context = RasterCtx {
            mesh: &mesh,
            bvh: &bvh,
            gbuf: &gbuf,
            material: 0,
            depth: Some(&depth),
            eye: camera.eye(),
            backface_culling: false,
            angle_fade: (89.0, 90.0),
            shape: Shape::new(crate::BrushAlpha::Round, None, None, Default::default()),
            facing: Facing::Front,
            reach: Reach::Plane,
        };
        let to_eye = -camera.forward();
        let behind = context.eye + to_eye;
        let near = context.eye - to_eye * (depth.bias * RAY_START_PER_BIAS * 0.5);

        assert_eq!(depth.visibility(behind), (false, true), "the uncertain depth reaches the exact ray fallback");
        assert!(!surface_visible(&context, &depth, behind, to_eye, to_eye, 0.0, 0.0));
        assert!(!ray_reaches_eye(&context, &depth, context.eye, to_eye, to_eye));
        assert!(ray_reaches_eye(&context, &depth, near, to_eye, to_eye), "the existing near-eye fallback remains accepted");
        assert!(ray_reaches_eye(&context, &depth, Vec3::splat(f32::NAN), to_eye, to_eye), "nonfinite input retains its fallback");
    }

    #[test]
    fn orthographic_stamps_do_not_paint_behind_an_off_axis_shelf() {
        let floor = [Vec3::new(-2.0, 0.0, -2.0), Vec3::new(2.0, 0.0, -2.0), Vec3::new(2.0, 0.0, 2.0), Vec3::new(-2.0, 0.0, 2.0)];
        let shelf = [Vec3::new(0.95, 0.025, -2.0), Vec3::new(1.05, 0.025, -2.0), Vec3::new(1.05, 0.025, 2.0), Vec3::new(0.95, 0.025, 2.0)];
        let floor_uvs = floor.iter().map(|point| texturecraft_geom::glam::Vec2::new((point.x + 2.0) / 4.0, (point.z + 2.0) / 4.0));
        let uvs = floor_uvs.chain([texturecraft_geom::glam::Vec2::ZERO; 4]).collect();
        let quad_indices = [0u32, 2, 1, 0, 3, 2];
        let indices = quad_indices.iter().copied().chain(quad_indices.iter().map(|index| index + 4)).collect();
        let mesh = Mesh::from_parts(floor.into_iter().chain(shelf).collect(), None, uvs, indices, "floor and shelf").unwrap();
        let camera = texturecraft_geom::OrbitCamera { ortho: true, ..looking_down(3.0) };
        let center = Vec3::new(1.0, 0.0, 0.0);
        let depth = EyeDepth::render(&mesh, &camera, 480, 270);
        let to_eye = -camera.forward();
        let pixels_per_unit = depth.height as f32 * depth.view_proj.row(1).truncate().length();
        let skip = grazing_allowance(&depth, center, Vec3::Y.dot(to_eye), pixels_per_unit);

        assert_eq!(depth.visibility(center + to_eye * skip), (false, true), "the stamp center requires the exact visibility test");

        let all = painted_texels(&mesh, &camera, center, 0.2, false, false);
        let visible = painted_texels(&mesh, &camera, center, 0.2, false, true);

        // Columns 191 and 192 lie strictly beneath the shelf at x = 1
        assert!(all.iter().any(|&(x, _)| (191..=192).contains(&x)), "the stamp covers the hidden floor");
        assert!(!visible.is_empty(), "the floor beside the shelf remains paintable");
        assert!(!visible.iter().any(|&(x, _)| (191..=192).contains(&x)), "the shelf hides the floor in the orthographic view");
    }

    /// Texels a stamp of `radius` at `center` paints (alpha above 1 %) on `mesh` seen by `camera`,
    /// with the brush's visibility test (as a 3D stroke) or without it.
    fn painted(mesh: &Mesh, camera: &texturecraft_geom::OrbitCamera, center: Vec3, radius: f32, culling: bool, visibility: bool) -> usize {
        painted_texels(mesh, camera, center, radius, culling, visibility).len()
    }

    fn painted_texels(mesh: &Mesh, camera: &texturecraft_geom::OrbitCamera, center: Vec3, radius: f32, culling: bool, visibility: bool) -> Vec<(u32, u32)> {
        let mesh_bvh = Bvh::new(mesh);
        let uv_buffer = UvGBuffer::new(mesh, 0, 256, 256).unwrap();
        let mut canvas = StrokeCanvas::new(256, 256);

        // Half a 960×540 viewport, as the session renders it for a stroke
        let depth = EyeDepth::render(mesh, camera, 480, 270);
        let context = RasterCtx {
            mesh,
            bvh: &mesh_bvh,
            gbuf: &uv_buffer,
            material: 0,
            depth: visibility.then_some(&depth),
            eye: camera.eye(),
            backface_culling: culling,
            angle_fade: (89.0, 90.0),
            shape: Shape::new(crate::BrushAlpha::Round, None, None, Default::default()),
            facing: Facing::Front,
            reach: Reach::Plane,
        };
        let stamp =
            Stamp { center, normal: Vec3::Y, tangent: Vec3::X, bitangent: Vec3::Z, radius, flow: 1.0, hardness: 0.9, depth: 1.0, seed: 0, source: None };

        rasterize(&mut canvas, &context, &[stamp]);

        (0..256).flat_map(|y| (0..256).map(move |x| (x, y))).filter(|&(x, y)| from_u16(canvas.alpha.get(x, y)[0]) > 0.01).collect()
    }

    fn looking_down(pitch_degrees: f32) -> texturecraft_geom::OrbitCamera {
        texturecraft_geom::OrbitCamera { pitch: pitch_degrees.to_radians(), ..Default::default() }
    }

    /// A plane seen almost edge-on: every texel of the stamp is in plain view, so the brush must
    /// paint all of them. The coarse depth buffer used to call many hidden, and strokes painted at
    /// a steep angle came out in stripes and jagged gaps.
    #[test]
    fn a_surface_seen_at_a_grazing_angle_takes_the_whole_stamp() {
        let plane = primitives::plane(2.0, 8);

        for pitch in [10.0, 3.0, 1.0] {
            let all = painted(&plane, &looking_down(pitch), Vec3::ZERO, 0.3, true, false);
            let seen = painted(&plane, &looking_down(pitch), Vec3::ZERO, 0.3, true, true);

            assert!(all > 1000, "the stamp covers the plane: {all}");
            assert_eq!(seen, all, "at {pitch}° every texel the stamp covers is visible");
        }
    }

    /// A shelf over half of a floor: under it the brush paints nothing, steep angle or not, while
    /// the open half takes the stamp.
    #[test]
    fn geometry_in_front_still_hides_what_is_behind_it() {
        let floor = [Vec3::new(-1.0, 0.0, -1.0), Vec3::new(1.0, 0.0, -1.0), Vec3::new(1.0, 0.0, 1.0), Vec3::new(-1.0, 0.0, 1.0)];
        let shelf = [Vec3::new(-1.0, 0.3, -1.0), Vec3::new(0.0, 0.3, -1.0), Vec3::new(0.0, 0.3, 1.0), Vec3::new(-1.0, 0.3, 1.0)];
        let uv = |point: Vec3| texturecraft_geom::glam::Vec2::new((point.x + 1.0) / 2.0, (point.z + 1.0) / 2.0);

        // The shelf maps to one corner point of the texture, so only the floor has texels
        let uvs = floor.iter().map(|p| uv(*p)).chain([texturecraft_geom::glam::Vec2::ONE; 4]).collect();

        // Wound to face up (+Y), toward the camera
        let quad_indices = [0u32, 2, 1, 0, 3, 2];
        let indices = quad_indices.iter().copied().chain(quad_indices.iter().map(|i| i + 4)).collect();
        let mesh = Mesh::from_parts(floor.into_iter().chain(shelf).collect(), None, uvs, indices, "floor and shelf").unwrap();

        for pitch in [60.0, 30.0] {
            let camera = looking_down(pitch);
            let open = Vec3::new(0.5, 0.0, -0.5);
            let open_coverage = painted(&mesh, &camera, open, 0.2, true, false);
            let visible_coverage = painted(&mesh, &camera, open, 0.2, true, true);

            assert!(open_coverage > 100, "the stamp covers the open half");
            assert_eq!(visible_coverage, open_coverage, "the open half takes the stamp at {pitch}°");

            let under = Vec3::new(-0.5, 0.0, -0.5);

            assert!(painted(&mesh, &camera, under, 0.2, true, false) > 100, "the stamp reaches under the shelf");
            assert_eq!(painted(&mesh, &camera, under, 0.2, true, true), 0, "the shelf hides the floor under it at {pitch}°");

            // The depth buffer cannot resolve the shelf edge; the exact ray decides
            let edge = Vec3::new(0.0, 0.0, -0.5);
            let all = painted_texels(&mesh, &camera, edge, 0.2, true, false);
            let seen = painted_texels(&mesh, &camera, edge, 0.2, true, true);
            let open: Vec<_> = all.iter().filter(|t| t.0 >= 129).copied().collect();

            assert!(open.len() > 100 && all.len() > open.len() + 100, "the stamp straddles the edge");
            assert!(open.iter().all(|t| seen.contains(t)), "every open texel is painted at {pitch}°");
            assert!(seen.iter().all(|t| t.0 >= 127), "nothing under the shelf is painted at {pitch}°");
        }
    }

    /// A stamp at the far edge of a grazing plane: the pixels beyond the edge are empty, so the
    /// texels at the edge lie farther than every finite neighbour. They are in plain view, so they
    /// must still be painted (the buffer can't prove them hidden, the exact test must decide).
    #[test]
    fn the_far_edge_of_a_grazing_surface_takes_paint() {
        let plane = primitives::plane(2.0, 8);

        for culling in [true, false] {
            for pitch in [10.0, 3.0, 1.0, -3.0] {
                if culling && pitch < 0.0 {
                    continue;
                }

                for edge in [Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 0.0, 1.0), Vec3::new(-1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)] {
                    let all = painted_texels(&plane, &looking_down(pitch), edge, 0.3, culling, false);
                    let seen = painted_texels(&plane, &looking_down(pitch), edge, 0.3, culling, true);

                    assert!(all.len() > 200, "the stamp covers part of the plane: {}", all.len());
                    assert_eq!(seen.len(), all.len(), "edge {edge} at {pitch} degrees (culling {culling}): every texel is in view");
                }
            }
        }
    }

    /// With backface culling off, a single-sided surface seen from behind still takes paint: the
    /// exact test starts on the eye's side of the surface, so it doesn't hit the surface itself.
    #[test]
    fn a_back_face_with_culling_off_takes_paint() {
        let plane = primitives::plane(2.0, 8);

        for pitch in [-45.0, -3.0] {
            let all = painted(&plane, &looking_down(pitch), Vec3::ZERO, 0.3, false, false);

            assert!(all > 1000);
            assert_eq!(painted(&plane, &looking_down(pitch), Vec3::ZERO, 0.3, false, true), all, "from below at {pitch}°");
        }
    }

    /// Stamps straddling a sphere's perspective silhouette exercise visible and hidden texels.
    /// `cargo test --release -p texturecraft-paint --lib -- --ignored benchmark_silhouette --nocapture`
    #[test]
    #[ignore = "release performance measurement"]
    fn benchmark_silhouette_stamps() {
        let sphere = primitives::sphere(1.0, 256, 128);
        let mesh_bvh = Bvh::new(&sphere);
        let uv_buffer = UvGBuffer::new(&sphere, 0, 2048, 2048).unwrap();
        let camera = looking_down(0.0);
        let depth = EyeDepth::render(&sphere, &camera, 960, 540);
        let context = RasterCtx {
            mesh: &sphere,
            bvh: &mesh_bvh,
            gbuf: &uv_buffer,
            material: 0,
            depth: Some(&depth),
            eye: camera.eye(),
            backface_culling: false,
            angle_fade: (89.0, 90.0),
            shape: Shape::new(crate::BrushAlpha::Round, None, None, Default::default()),
            facing: Facing::Front,
            reach: Reach::Plane,
        };

        // A silhouette normal is perpendicular to the direction from the surface to the eye
        let silhouette_z = 1.0 / camera.eye().z;
        let silhouette_radius = (1.0 - silhouette_z * silhouette_z).sqrt();
        let stamps: Vec<Stamp> = (0..64)
            .map(|stamp_index| {
                let angle = stamp_index as f32 / 64.0 * std::f32::consts::TAU;
                let center = Vec3::new(silhouette_radius * angle.cos(), silhouette_radius * angle.sin(), silhouette_z);
                let tangent = (camera.eye() - center).normalize();
                Stamp {
                    center,
                    normal: center,
                    tangent,
                    bitangent: center.cross(tangent),
                    radius: 0.15,
                    flow: 1.0,
                    hardness: 0.9,
                    depth: 1.0,
                    seed: stamp_index,
                    source: None,
                }
            })
            .collect();

        let painted_count = |canvas: &StrokeCanvas| {
            canvas.alpha.allocated().filter_map(|(x, y)| canvas.alpha.tile(x, y)).map(|tile| tile.iter().filter(|&&alpha| alpha > 0).count()).sum::<usize>()
        };
        let mut visible = StrokeCanvas::new(2048, 2048);
        rasterize(&mut visible, &context, &stamps);
        let visible_texels = painted_count(&visible);
        drop(visible);
        let mut all = StrokeCanvas::new(2048, 2048);
        rasterize(&mut all, &RasterCtx { depth: None, ..context }, &stamps);
        let all_texels = painted_count(&all);
        drop(all);

        assert!(visible_texels > 0, "the benchmark must exercise visible paint");
        assert!(visible_texels < all_texels, "the benchmark must also reject hidden texels");
        eprintln!("silhouette coverage: {visible_texels} visible texels / {all_texels} without visibility");

        let mut elapsed_ms = Vec::new();
        for _ in 0..9 {
            let mut canvas = StrokeCanvas::new(2048, 2048);
            let start = std::time::Instant::now();
            rasterize(&mut canvas, &context, &stamps);
            elapsed_ms.push(start.elapsed().as_secs_f64() * 1000.0);
        }

        eprintln!("elapsed milliseconds: {elapsed_ms:?}");
        elapsed_ms.sort_by(f64::total_cmp);
        eprintln!("64 silhouette stamps at 2048²: median {:.2} ms, range {:.2}..{:.2} ms", elapsed_ms[4], elapsed_ms[0], elapsed_ms[8]);
    }

    #[test]
    fn a_2d_view_stamp_lies_along_the_meshs_tangent_or_the_textures_u() {
        // a wall facing +Z with the texture's u along x, or against it, its stored tangents turned by 10° at one side only
        for flip in [1.0f32, -1.0] {
            let p = |x: f32, y: f32| Vec3::new(x, y, 0.0);
            let uv = |x: f32, y: f32| Vec2::new(0.5 + flip * (x - 0.5), 1.0 - y);
            let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
            let mut m = Mesh::from_parts(
                corners.map(|(x, y)| p(x, y)).to_vec(),
                Some(vec![Vec3::Z; 4]),
                corners.map(|(x, y)| uv(x, y)).to_vec(),
                vec![0, 1, 2, 0, 2, 3],
                "m",
            )
            .unwrap();
            let (sin, cos) = 10f32.to_radians().sin_cos();
            m.tangents = corners.map(|(x, _)| if x > 0.5 { Vec3::new(flip * cos, sin, 0.0) } else { Vec3::X * flip }.extend(flip)).to_vec();
            let gbuf = UvGBuffer::new(&m, 0, 64, 64).unwrap();
            let stamp = |angle| UvStamp { clip: None, center: uv(0.75, 0.5), radius: 0.1, angle, flow: 1.0, hardness: 1.0, seed: 0, source: None };
            let turn = |v: Vec3| (v.y).atan2(v.x * flip).to_degrees();
            let (flat, along) = (stamp(0.0).on_mesh(&m, &gbuf, 1.0).unwrap(), stamp(0.0).along_tangent(&m, &gbuf, 1.0).unwrap());
            assert!(turn(flat.tangent).abs() < 0.01 && (turn(along.tangent) - 7.5).abs() < 0.3, "{flip}: {} {}", turn(flat.tangent), turn(along.tangent));
            assert_eq!(flat.center, along.center);
            assert!(flat.bitangent.y > 0.99 && along.bitangent.y > 0.98, "up as the texture shows it, on a mirrored island too");
            let turned = stamp(30.0).along_tangent(&m, &gbuf, 1.0).unwrap();
            assert!((turn(turned.tangent) - 37.5).abs() < 0.3, "{flip}: {}", turn(turned.tangent));
        }
    }

    #[test]
    fn one_stamp_on_a_plane_paints_a_disc() {
        let mesh = primitives::plane(2.0, 8);
        let bvh = Bvh::new(&mesh);
        let uv_buffer = UvGBuffer::new(&mesh, 0, 128, 128).unwrap();
        let mut canvas = StrokeCanvas::new(128, 128);
        let context = RasterCtx {
            mesh: &mesh,
            bvh: &bvh,
            gbuf: &uv_buffer,
            material: 0,
            depth: None,
            eye: Vec3::new(0.0, 5.0, 0.0),
            backface_culling: true,
            angle_fade: (70.0, 85.0),
            shape: Shape::new(crate::BrushAlpha::Round, None, None, Default::default()),
            facing: Facing::Front,
            reach: Reach::Plane,
        };
        let stamp = Stamp {
            center: Vec3::ZERO,
            normal: Vec3::Y,
            tangent: Vec3::X,
            bitangent: Vec3::Z,
            radius: 0.25,
            flow: 1.0,
            hardness: 0.9,
            depth: 1.0,
            seed: 0,
            source: None,
        };

        rasterize(&mut canvas, &context, &[stamp]);

        // Plane is 2 units over 128 texels: radius 0.25 = 16 texels around the center (64, 64)
        let at = |x: u32, y: u32| from_u16(canvas.alpha.get(x, y)[0]);
        assert!(at(64, 64) > 0.99);
        assert!(at(64 + 12, 64) > 0.9);
        assert!(at(64 + 20, 64) < 0.01);
        assert!(!canvas.dirty.is_empty());

        // Backface culling keeps the underside unpainted
        let mut underside = StrokeCanvas::new(128, 128);
        let below = RasterCtx { eye: Vec3::new(0.0, -5.0, 0.0), ..context };

        rasterize(&mut underside, &below, &[stamp]);

        assert!(underside.dirty.is_empty());

        // its footprint is what it lays
        let texels = footprint(&context, &stamp);
        assert!(!texels.is_empty());
        assert!(texels.iter().all(|&(x, y, a)| (from_u16(canvas.alpha.get(x, y)[0]) - a.min(1.0)).abs() < 1e-4));
        let uv = UvStamp {
            clip: None,
            center: texturecraft_geom::glam::Vec2::splat(0.5),
            radius: 0.125,
            angle: 0.0,
            flow: 0.5,
            hardness: 0.9,
            seed: 0,
            source: None,
        };
        let mut c3 = StrokeCanvas::new(128, 128);
        rasterize_uv(&mut c3, &uv_buffer, context.shape, &[uv]);
        let texels = footprint_uv(&uv_buffer, context.shape, &uv);
        assert!(!texels.is_empty() && texels.iter().all(|&(x, y, a)| (from_u16(c3.alpha.get(x, y)[0]) - a).abs() < 1e-4));
    }

    #[test]
    fn facing_fades_or_reaches_surfaces_turned_from_the_stamp() {
        // a folded strip: the left half faces +Y, the right half turns down to face +X (a wall at x = 0)
        let mut m = primitives::plane(2.0, 16);
        for (p, n) in m.positions.iter_mut().zip(m.normals.iter_mut()) {
            if p.x > 0.0 {
                *p = Vec3::new(0.0, -p.x, p.z);
                *n = Vec3::X;
            }
        }
        let bvh = Bvh::new(&m);
        let g = UvGBuffer::new(&m, 0, 128, 128).unwrap();
        let ctx = |facing| RasterCtx {
            mesh: &m,
            bvh: &bvh,
            gbuf: &g,
            material: 0,
            depth: None,
            eye: Vec3::new(1.0, 5.0, 0.0),
            backface_culling: false,
            angle_fade: (70.0, 85.0),
            shape: Shape::new(crate::BrushAlpha::Round, None, None, Default::default()),
            facing,
            reach: Reach::Plane,
        };
        // a stamp on the fold, facing up: the wall turns a quarter from it (cosine 0)
        let st = Stamp {
            center: Vec3::new(0.0, 0.0, 0.0),
            normal: Vec3::Y,
            tangent: Vec3::X,
            bitangent: Vec3::Z,
            radius: 0.6,
            flow: 1.0,
            hardness: 0.9,
            depth: 1.0,
            seed: 0,
            source: None,
        };
        let wall = |facing| {
            let mut c = StrokeCanvas::new(128, 128);
            rasterize(&mut c, &ctx(facing), &[st]);
            // a wall texel a quarter below the fold (past the triangles whose normals blend across it), and a floor
            // texel as far the other way
            (from_u16(c.alpha.get(64 + 16, 64)[0]), from_u16(c.alpha.get(64 - 16, 64)[0]))
        };
        let (front, floor) = wall(Facing::Front);
        assert_eq!(front, 0.0, "a quarter turn is not on the stamp's side");
        assert!(floor > 0.9);
        let (half, floor) = wall(Facing::Fade { full: 0.25, none: -0.25 });
        assert!((half - 0.5).abs() < 0.05 && floor > 0.9, "cosine 0 sits halfway through the fade: {half}");
        let (none, _) = wall(Facing::Fade { full: 1.0, none: 0.5 });
        assert_eq!(none, 0.0);
        assert!(wall(Facing::Any).0 > 0.9);
    }

    #[test]
    fn round_reach_narrows_with_the_height_off_the_stamp() {
        let n = Vec3::Z;
        let reach = |x: f32, height: f32| round_reach(Vec3::new(x, 0.0, height), n, 0.5, 0.0);
        // on the stamp's plane it is the flat offset, whatever the direction
        assert!((reach(0.25, 0.0) - 0.5).abs() < 1e-6);
        assert!((round_reach(Vec3::new(0.15, 0.2, 0.0), n, 0.5, 0.0) - 0.5).abs() < 1e-6);
        // half a radius off, in front or behind, the same offset lies nearer the rim: 0.5 / 0.75^0.87
        for height in [-0.25, 0.25] {
            assert!((reach(0.25, height) - 0.642_183).abs() < 1e-4, "{}", reach(0.25, height));
        }
        // straight under the centre stays at the centre until a radius off, which is out of reach
        assert!(reach(0.0, -0.45) < 1e-6);
        assert!(reach(0.0, -0.5).is_infinite() && reach(0.1, 0.6).is_infinite());
        // no radius, no reach (and no panic on hostile values)
        for radius in [0.0, -1.0, f32::NAN] {
            assert!(round_reach(Vec3::X, n, radius, 0.1).is_infinite());
        }
        assert!(round_reach(Vec3::splat(f32::NAN), n, 1.0, 0.1).is_infinite(), "a hostile offset reaches nothing");
    }

    #[test]
    fn round_reach_counts_heights_from_its_slack() {
        let reach = |height: f32, slack: f32| round_reach(Vec3::new(0.25, 0.0, height), Vec3::Z, 0.5, slack);
        // within the slack it is the flat offset, beyond it the height counts from there, in front and behind
        assert!((reach(0.1, 0.1) - 0.5).abs() < 1e-6 && (reach(-0.05, 0.1) - 0.5).abs() < 1e-6);
        for side in [-1.0, 1.0] {
            assert!((reach(side * 0.35, 0.1) - reach(side * 0.25, 0.0)).abs() < 1e-5);
        }
        // a surface over a radius off is reached by as much, but never further than surfaces are gathered
        assert!(reach(-0.55, 0.0).is_infinite() && reach(-0.55, 0.1).is_finite() && reach(-0.61, 0.1).is_infinite());
        assert!(reach(-0.7, 9.0).is_finite() && reach(-0.72, 9.0).is_infinite());
        assert!((reach(0.25, -1.0) - reach(0.25, 0.0)).abs() < 1e-6, "a negative slack takes nothing");
    }

    #[test]
    fn a_coarse_texture_is_reached_deeper_than_a_fine_one() {
        // the wall lies 1.1 radii behind the stamp: with three quarters of a texel of slack it is reached where the
        // texels are over 0.13 radii wide
        let radius = 0.2;
        let m = primitives::plane(2.0, 4);
        let bvh = Bvh::new(&m);
        let stamp = Stamp {
            center: Vec3::Y * 1.1 * radius,
            normal: Vec3::Y,
            tangent: Vec3::X,
            bitangent: Vec3::Z,
            radius,
            flow: 1.0,
            hardness: 1.0,
            depth: 1.0,
            seed: 0,
            source: None,
        };
        let laid = |side: u32, reach: Reach| {
            let g = UvGBuffer::new(&m, 0, side, side).unwrap();
            let ctx = RasterCtx {
                mesh: &m,
                bvh: &bvh,
                gbuf: &g,
                material: 0,
                depth: None,
                eye: Vec3::Y * 5.0,
                backface_culling: false,
                angle_fade: (90.0, 90.0),
                shape: Shape::new(crate::BrushAlpha::Round, None, None, Default::default()),
                facing: Facing::Any,
                reach,
            };
            footprint(&ctx, &stamp).iter().map(|(_, _, cover)| cover).sum::<f32>()
        };
        // 2 units over 32 texels: 0.31 radii a texel; over 128 texels: 0.08
        for reach in [|slack| Reach::Round { slack }, |slack| Reach::Fading { eye: None, slack }] {
            assert!(laid(32, reach(0.75)) > 0.5, "{}", laid(32, reach(0.75)));
            assert_eq!((laid(32, reach(0.0)), laid(128, reach(0.75))), (0.0, 0.0));
        }
    }

    #[test]
    fn round_reach_fades_down_a_wall_past_an_edge() {
        // a wall falling away square to the painted face, 0.4 radii from the stamp: the tip fades out with the depth
        let down = |depth: f32| round_reach(Vec3::new(0.4, 0.0, -depth), Vec3::Z, 1.0, 0.0);
        let steps = [0.0, 0.2, 0.4, 0.6, 0.8].map(down);
        assert!(steps.windows(2).all(|pair| pair[0] < pair[1]), "{steps:?}");
        assert!((steps[0] - 0.4).abs() < 1e-6 && steps[4] > 0.9, "{steps:?}");
    }

    #[test]
    fn round_and_fading_reach_fade_a_sheet_behind_and_plane_reach_does_not() {
        // two 2 × 2 sheets facing +Y, one `gap` under the other; the top on the left half of the texture, the bottom on the right
        let radius = 0.4;
        let gap = 0.5 * radius;
        let mut m = primitives::plane(2.0, 16);
        let mut under = m.clone();
        for uv in &mut m.uvs {
            uv.x *= 0.5;
        }
        for (p, uv) in under.positions.iter_mut().zip(under.uvs.iter_mut()) {
            p.y = -gap;
            uv.x = 0.5 + uv.x * 0.5;
        }
        under.materials.clear();
        under.submeshes.clear();
        m.append(&under).unwrap();
        let count = m.indices.len() as u32;
        if let Some(s) = m.submeshes.first_mut() {
            s.count = count;
        }
        let bvh = Bvh::new(&m);
        let g = UvGBuffer::new(&m, 0, 256, 128).unwrap();
        let st = Stamp {
            center: Vec3::ZERO,
            normal: Vec3::Y,
            tangent: Vec3::X,
            bitangent: Vec3::Z,
            radius,
            flow: 1.0,
            hardness: 0.5,
            depth: 1.0,
            seed: 0,
            source: None,
        };
        let laid = |reach| {
            let ctx = RasterCtx {
                mesh: &m,
                bvh: &bvh,
                gbuf: &g,
                material: 0,
                depth: None,
                eye: Vec3::new(0.0, 5.0, 0.0),
                backface_culling: false,
                angle_fade: (90.0, 90.0),
                shape: Shape::new(crate::BrushAlpha::Round, None, None, Default::default()),
                facing: Facing::Any,
                reach,
            };
            let mut c = StrokeCanvas::new(256, 128);
            rasterize(&mut c, &ctx, &[st]);
            let sum = |x0: u32| (x0..x0 + 128).flat_map(|x| (0..128).map(move |y| (x, y))).map(|(x, y)| from_u16(c.alpha.get(x, y)[0])).sum::<f32>();
            // the top sheet, the sheet behind, and a texel of the sheet behind about 0.6 radii off the centre (15 texels of 64 per unit)
            (sum(0), sum(128), from_u16(c.alpha.get(128 + 64, 64 + 15)[0]))
        };
        let (top_plane, under_plane, side_plane) = laid(Reach::Plane);
        let (top_round, under_round, side_round) = laid(Reach::Round { slack: 0.0 });
        assert!((top_plane - top_round).abs() < 1e-3 * top_plane, "the dab's own surface is the same: {top_plane} vs {top_round}");
        assert!((under_plane - top_plane).abs() < 0.02 * top_plane, "the plane reach lays the same disc on the sheet behind");
        assert!(under_round < 0.8 * under_plane && under_round > 0.0, "the sheet behind fades: {under_round} vs {under_plane}");
        let (top_fading, under_fading, side_fading) = laid(Reach::Fading { eye: None, slack: 0.0 });
        assert!((top_plane - top_fading).abs() < 1e-3 * top_plane, "the dab's own surface is the same: {top_plane} vs {top_fading}");
        assert!((under_fading - 0.5 * under_plane).abs() < 0.01 * under_plane, "half a radius off, half the cover: {under_fading} vs {under_plane}");
        assert!((side_fading - 0.5 * side_plane).abs() < 1e-3, "at every offset: {side_fading} vs {side_plane}");
        assert!(side_round < side_plane, "off the centre the sheet behind nears the rim: {side_round} vs {side_plane}");
        assert_eq!(Reach::default(), Reach::Plane);
    }

    #[test]
    fn fading_reach_reads_the_tip_along_the_rays_from_the_eye() {
        let stamp = Stamp {
            center: Vec3::ZERO,
            normal: Vec3::Y,
            tangent: Vec3::X,
            bitangent: Vec3::Z,
            radius: 1.0,
            flow: 1.0,
            hardness: 1.0,
            depth: 1.0,
            seed: 0,
            source: None,
        };
        let eye = Some(Vec3::Y * 4.0);
        let read = |eye, at| Reach::Fading { eye, slack: 0.0 }.read_at(&stamp, at);
        // on the plane every texel reads its own place
        assert!((read(eye, Vec3::X * 0.5) - Vec3::X * 0.5).length() < 1e-6);
        // a unit behind it, five from the eye, the ray crossed the plane at four fifths of the way; in front it goes on
        assert!((read(eye, Vec3::new(0.5, -1.0, 0.0)) - Vec3::X * 0.4).length() < 1e-6);
        assert!((read(eye, Vec3::new(0.3, 1.0, 0.3)) - Vec3::new(0.4, 0.0, 0.4)).length() < 1e-6);
        // without an eye, beside it, behind it and with one behind the stamp: straight along the normal
        for (eye, height) in [(None, -1.0), (eye, 4.0), (eye, 9.0), (Some(Vec3::Y * -4.0), -1.0)] {
            assert!((read(eye, Vec3::new(0.5, height, 0.0)) - Vec3::X * 0.5).length() < 1e-6, "{eye:?} {height}");
        }
        // the other reaches take the texel's own offset
        assert_eq!(Reach::Plane.read_at(&stamp, Vec3::splat(0.5)), Vec3::splat(0.5));
    }

    /// A mesh part mapped to the same UVs as another part (a mirrored/symmetric model): a
    /// stroke on either part must paint the shared texels, not only the part that owns them
    /// in the G-buffer.
    #[test]
    fn parts_sharing_uvs_are_both_paintable() {
        // Two subdivided quads share UVs while lying apart along Z
        let part = primitives::plane(2.0, 2);
        let vertex_count = part.positions.len() as u32;
        let positions: Vec<Vec3> = part.positions.iter().copied().chain(part.positions.iter().map(|p| *p + Vec3::new(0.0, 0.0, 10.0))).collect();
        let uvs: Vec<Vec2> = part.uvs.iter().chain(part.uvs.iter()).copied().collect();
        let indices: Vec<u32> = part.indices.iter().copied().chain(part.indices.iter().map(|i| i + vertex_count)).collect();
        let mesh = Mesh::from_parts(positions, None, uvs, indices, "two parts").unwrap();
        let bvh = Bvh::new(&mesh);
        let gbuf = UvGBuffer::new(&mesh, 0, 128, 128).unwrap();
        assert!(gbuf.overlaps > 0, "both parts cover the same texels");

        // The lone quad supplies the reference footprint
        let lone = primitives::plane(2.0, 2);
        let lone_bvh = Bvh::new(&lone);
        let lone_gbuf = UvGBuffer::new(&lone, 0, 128, 128).unwrap();

        let stamp = |z: f32| Stamp {
            center: Vec3::new(0.0, 0.0, z),
            normal: Vec3::Y,
            tangent: Vec3::X,
            bitangent: Vec3::Z,
            radius: 0.25,
            flow: 1.0,
            hardness: 0.9,
            depth: 1.0,
            seed: 0,
            source: None,
        };

        fn context<'a>(mesh: &'a Mesh, bvh: &'a Bvh, gbuf: &'a UvGBuffer, z: f32) -> RasterCtx<'a> {
            RasterCtx {
                mesh,
                bvh,
                gbuf,
                material: 0,
                depth: None,
                eye: Vec3::new(0.0, 5.0, z),
                backface_culling: true,
                angle_fade: (70.0, 85.0),
                shape: Shape::new(crate::BrushAlpha::Round, None, None, Default::default()),
                facing: Facing::Front,
                reach: Reach::Plane,
            }
        }

        let painted = |canvas: &StrokeCanvas| {
            (0..128).flat_map(|y| (0..128).map(move |x| (x, y))).filter(|&(x, y)| from_u16(canvas.alpha.get(x, y)[0]) > 0.01).collect::<Vec<_>>()
        };

        let mut reference = StrokeCanvas::new(128, 128);
        rasterize(&mut reference, &context(&lone, &lone_bvh, &lone_gbuf, 0.0), &[stamp(0.0)]);
        let reference_texels = painted(&reference);
        assert!(reference_texels.len() > 200, "the lone part takes the stamp: {}", reference_texels.len());

        for z in [0.0, 10.0] {
            let mut canvas = StrokeCanvas::new(128, 128);

            rasterize(&mut canvas, &context(&mesh, &bvh, &gbuf, z), &[stamp(z)]);

            assert_eq!(painted(&canvas), reference_texels, "a stroke on the part at z={z} paints the same texels as on a lone part");

            assert!(from_u16(canvas.alpha.get(64, 64)[0]) > 0.99, "the part at z={z} takes the stamp center");
            assert!(!canvas.dirty.is_empty(), "the stroke on the part at z={z} touches tiles");
        }
    }

    /// Scan every triangle of `mesh` with a stamp at its center; asserts that no triangle
    /// counts a texel as shared-UV (which would send the stamp through the sort/dedup path)
    /// and returns how many texels the stamp painted.
    fn scan_all_triangles(mesh: &Mesh, bvh: &Bvh, gbuf: &UvGBuffer, radius: f32) -> usize {
        let stamp = Stamp {
            center: Vec3::ZERO,
            normal: Vec3::Y,
            tangent: Vec3::X,
            bitangent: Vec3::Z,
            radius,
            flow: 1.0,
            hardness: 0.9,
            depth: 1.0,
            seed: 0,
            source: None,
        };
        let context = RasterCtx {
            mesh,
            bvh,
            gbuf,
            material: 0,
            depth: None,
            eye: Vec3::new(0.0, 5.0, 0.0),
            backface_culling: true,
            angle_fade: (70.0, 85.0),
            shape: Shape::new(crate::BrushAlpha::Round, None, None, Default::default()),
            facing: Facing::Front,
            reach: Reach::Plane,
        };
        let (fade_hi, fade_lo) = (70.0f32.to_radians().cos(), 85.0f32.to_radians().cos());

        let mut texels = 0;
        for t in 0..mesh.triangle_count() as u32 {
            if let Some((t_texels, _, shared)) = scan_triangle(&context, &stamp, t, (fade_lo, fade_hi), 1.0, &|_, alpha, _| Some(alpha)) {
                assert!(!shared, "triangle {t} counts a texel owned by a neighbour as shared-UV");
                texels += t_texels.len();
            }
        }
        texels
    }

    /// A mesh without overlapping UVs never takes the shared-UV path: with no overlaps in
    /// the G-buffer, stamps keep the single-owner scan.
    #[test]
    fn a_mesh_without_shared_uvs_never_takes_the_shared_path() {
        let mesh = primitives::plane(2.0, 8);
        let bvh = Bvh::new(&mesh);
        let gbuf = UvGBuffer::new(&mesh, 0, 128, 128).unwrap();
        assert_eq!(gbuf.overlaps, 0, "a plain subdivided plane has no overlapping UVs");
        assert!(scan_all_triangles(&mesh, &bvh, &gbuf, 0.6) > 500, "the stamp covers a good part of the plane");
    }

    /// A mesh that has shared UVs somewhere (a far-away triangle with the first triangle's
    /// UVs) still keeps ordinary stamps off the shared path: a texel a triangle's edge runs
    /// through belongs to the neighbouring triangle but is the same surface point, painted
    /// once by its owner.
    #[test]
    fn regular_parts_of_a_mesh_with_shared_uvs_do_not_take_the_shared_path() {
        let plane = primitives::plane(2.0, 8);
        let [a, b, c] = plane.tri(0).unwrap();
        let vertex_count = plane.positions.len() as u32;
        let positions: Vec<Vec3> = plane.positions.iter().copied().chain([a, b, c].iter().map(|&i| plane.positions[i] + Vec3::new(0.0, 0.0, 10.0))).collect();
        let uvs: Vec<Vec2> = plane.uvs.iter().copied().chain([a, b, c].iter().map(|&i| plane.uvs[i])).collect();
        let indices: Vec<u32> = plane.indices.iter().copied().chain([vertex_count, vertex_count + 1, vertex_count + 2]).collect();
        let mesh = Mesh::from_parts(positions, None, uvs, indices, "plane plus a shared-UV triangle").unwrap();
        let bvh = Bvh::new(&mesh);
        let gbuf = UvGBuffer::new(&mesh, 0, 128, 128).unwrap();
        assert!(gbuf.overlaps > 0, "the far-away triangle shares the first triangle's UVs");
        assert!(scan_all_triangles(&mesh, &bvh, &gbuf, 0.6) > 500, "the stamp covers a good part of the plane");
    }

    /// A double-sided card: a front quad and a coincident back quad facing the other way, with
    /// the same UVs. Whichever of them owns the texels in the G-buffer, a stamp on the front
    /// paints them (the back owner rejects them for its normal, so the front must not skip them).
    #[test]
    fn a_double_sided_card_is_paintable_whichever_side_owns_the_texels() {
        let front = primitives::plane(2.0, 2);
        let vertex_count = front.positions.len() as u32;
        let back_indices: Vec<u32> = front.indices.chunks(3).flat_map(|t| [t[0], t[2], t[1]]).collect();
        for back_first in [false, true] {
            let (first, second): (Vec<u32>, Vec<u32>) = if back_first {
                (back_indices.clone(), front.indices.iter().map(|i| i + vertex_count).collect())
            } else {
                (front.indices.clone(), back_indices.iter().map(|i| i + vertex_count).collect())
            };
            let (first_normal, second_normal) = if back_first { (Vec3::NEG_Y, Vec3::Y) } else { (Vec3::Y, Vec3::NEG_Y) };
            let positions: Vec<Vec3> = front.positions.iter().chain(front.positions.iter()).copied().collect();
            let normals: Vec<Vec3> =
                std::iter::repeat_n(first_normal, vertex_count as usize).chain(std::iter::repeat_n(second_normal, vertex_count as usize)).collect();
            let uvs: Vec<Vec2> = front.uvs.iter().chain(front.uvs.iter()).copied().collect();
            let indices: Vec<u32> = first.into_iter().chain(second).collect();
            let mesh = Mesh::from_parts(positions, Some(normals), uvs, indices, "double-sided card").unwrap();
            let bvh = Bvh::new(&mesh);
            let gbuf = UvGBuffer::new(&mesh, 0, 128, 128).unwrap();
            assert!(gbuf.overlaps > 0, "both sides cover the same texels");

            let stamp = Stamp {
                center: Vec3::ZERO,
                normal: Vec3::Y,
                tangent: Vec3::X,
                bitangent: Vec3::Z,
                radius: 0.25,
                flow: 1.0,
                hardness: 0.9,
                depth: 1.0,
                seed: 0,
                source: None,
            };
            let context = RasterCtx {
                mesh: &mesh,
                bvh: &bvh,
                gbuf: &gbuf,
                material: 0,
                depth: None,
                eye: Vec3::new(0.0, 5.0, 0.0),
                backface_culling: true,
                angle_fade: (70.0, 85.0),
                shape: Shape::new(crate::BrushAlpha::Round, None, None, Default::default()),
                facing: Facing::Front,
                reach: Reach::Plane,
            };
            let mut canvas = StrokeCanvas::new(128, 128);

            rasterize(&mut canvas, &context, &[stamp]);

            assert!(from_u16(canvas.alpha.get(64, 64)[0]) > 0.99, "the front takes the stamp center (back listed first: {back_first})");
        }
    }

    /// Two same-facing shells with identical UVs, closer together than the old position tolerance but farther apart
    /// than the dab is deep. The front shell receives paint in either owner order.
    #[test]
    fn a_thin_dab_on_the_front_of_two_close_shells_paints_whichever_owns_the_texels() {
        let shell = primitives::plane(2.0, 2);
        let vertex_count = shell.positions.len() as u32;
        let gap = Vec3::new(0.0, -6e-4, 0.0);
        for rear_first in [false, true] {
            let rear: Vec<Vec3> = shell.positions.iter().map(|p| *p + gap).collect();
            let positions: Vec<Vec3> = if rear_first {
                rear.iter().chain(shell.positions.iter()).copied().collect()
            } else {
                shell.positions.iter().chain(rear.iter()).copied().collect()
            };
            let uvs: Vec<Vec2> = shell.uvs.iter().chain(shell.uvs.iter()).copied().collect();
            let indices: Vec<u32> = shell.indices.iter().copied().chain(shell.indices.iter().map(|i| i + vertex_count)).collect();
            let mesh = Mesh::from_parts(positions, None, uvs, indices, "close shells").unwrap();
            let bvh = Bvh::new(&mesh);
            let gbuf = UvGBuffer::new(&mesh, 0, 256, 256).unwrap();
            assert!(gbuf.overlaps > 0, "both shells cover the same texels");

            let stamp = Stamp {
                center: Vec3::ZERO,
                normal: Vec3::Y,
                tangent: Vec3::X,
                bitangent: Vec3::Z,
                radius: 0.05,
                flow: 1.0,
                hardness: 0.9,
                depth: 0.01,
                seed: 0,
                source: None,
            };
            let context = RasterCtx {
                mesh: &mesh,
                bvh: &bvh,
                gbuf: &gbuf,
                material: 0,
                depth: None,
                eye: Vec3::new(0.0, 5.0, 0.0),
                backface_culling: true,
                angle_fade: (70.0, 85.0),
                shape: Shape::new(crate::BrushAlpha::Round, None, None, Default::default()),
                facing: Facing::Front,
                reach: Reach::Plane,
            };
            let mut canvas = StrokeCanvas::new(256, 256);

            rasterize(&mut canvas, &context, &[stamp]);

            assert!(from_u16(canvas.alpha.get(128, 128)[0]) > 0.99, "the front shell takes the dab center (rear listed first: {rear_first})");
        }
    }

    #[test]
    fn a_close_uv_copy_paints_when_its_owner_is_inside_the_dab_bounds_but_outside_the_tip() {
        const TEXEL_ROW: u32 = 65;
        const TEXEL_COLUMN: u32 = 64;
        const SIZE: u32 = 128;
        let mut mesh = two_parts_sharing_uvs();
        let vertices_per_part = mesh.positions.len() / 2;
        let (first, second) = mesh.positions.split_at_mut(vertices_per_part);
        let shift = Vec3::X * 0.0006;
        second.iter_mut().zip(first).for_each(|(destination, source)| *destination = *source + shift);
        let gbuf = UvGBuffer::new(&mesh, 0, SIZE, SIZE).unwrap();
        let bvh = Bvh::new(&mesh);
        let texel = (TEXEL_ROW * SIZE + TEXEL_COLUMN) as usize;
        let owner = gbuf.surface(&mesh, texel).unwrap();
        assert!(owner.tri as usize >= mesh.triangle_count() / 2);
        let stamp = Stamp {
            center: owner.pos - shift,
            normal: Vec3::Y,
            tangent: Vec3::X,
            bitangent: Vec3::Z,
            radius: shift.x / 1.1,
            flow: 1.0,
            hardness: 0.9,
            depth: 1.0,
            seed: 0,
            source: None,
        };
        let context = RasterCtx {
            mesh: &mesh,
            bvh: &bvh,
            gbuf: &gbuf,
            material: 0,
            depth: None,
            eye: Vec3::Y * 5.0,
            backface_culling: false,
            angle_fade: (70.0, 85.0),
            shape: Shape::new(crate::BrushAlpha::Round, None, None, Default::default()),
            facing: Facing::Front,
            reach: Reach::Plane,
        };
        let mut canvas = StrokeCanvas::new(SIZE, SIZE);

        rasterize(&mut canvas, &context, &[stamp]);

        assert!(from_u16(canvas.alpha.get(TEXEL_COLUMN, TEXEL_ROW)[0]) > 0.99);
    }

    /// Two copies of one subdivided quad, 10 units apart along Z, with identical UVs: two mesh
    /// parts sharing one UV island.
    fn two_parts_sharing_uvs() -> Mesh {
        let part = primitives::plane(2.0, 2);
        let vertex_count = part.positions.len() as u32;
        let positions: Vec<Vec3> = part.positions.iter().copied().chain(part.positions.iter().map(|p| *p + Vec3::new(0.0, 0.0, 10.0))).collect();
        let uvs: Vec<Vec2> = part.uvs.iter().chain(part.uvs.iter()).copied().collect();
        let indices: Vec<u32> = part.indices.iter().copied().chain(part.indices.iter().map(|i| i + vertex_count)).collect();
        Mesh::from_parts(positions, None, uvs, indices, "two parts").unwrap()
    }

    #[test]
    fn repeated_dabs_keep_fractional_stencil_opacity_on_either_surface() {
        use texturecraft_compose::{ImageRes, Stencil};
        use texturecraft_geom::glam::Mat4;

        let mesh = two_parts_sharing_uvs();
        let bvh = Bvh::new(&mesh);
        let gbuf = UvGBuffer::new(&mesh, 0, 64, 64).unwrap();
        let context = RasterCtx {
            mesh: &mesh,
            bvh: &bvh,
            gbuf: &gbuf,
            material: 0,
            depth: None,
            eye: Vec3::Y * 5.0,
            backface_culling: false,
            angle_fade: (70.0, 85.0),
            shape: Shape::new(crate::BrushAlpha::Round, None, None, Default::default()),
            facing: Facing::Front,
            reach: Reach::Plane,
        };
        let image = std::sync::Arc::new(ImageRes::new(1, 1, vec![[1.0, 0.0, 0.0, 0.5]], false));
        let stamp = Stamp {
            center: Vec3::ZERO,
            normal: Vec3::Y,
            tangent: Vec3::X,
            bitangent: Vec3::Z,
            radius: 0.5,
            flow: 0.4,
            hardness: 1.0,
            depth: 0.1,
            seed: 0,
            source: None,
        };
        let owner = gbuf.surface(&mesh, 32 * 64 + 32).unwrap();

        for mode in [StampBlending::Normal, StampBlending::Lighten, StampBlending::Add] {
            let mut canvas = StrokeCanvas::new(64, 64).with_stamp_blending(mode);
            let mut stencil = Stencil {
                image: image.clone(),
                view_proj: Mat4::IDENTITY,
                center: [0.0; 2],
                half: [1.0; 2],
                rotation: 0.0,
                tile: true,
                colors: true,
                surface_samples: None,
            };

            for depth in [10.0, 0.0, 0.0, 10.0] {
                let dab = Stamp { center: Vec3::Z * depth, ..stamp };
                rasterize_with_stencil(&mut canvas, &context, &[dab], Some(&mut stencil));

                let raw = from_u16(canvas.alpha.get(32, 32)[0]);
                let (color, factor) = stencil.paint_texel(32, 32, || Some(owner.pos)).unwrap();
                assert!(raw > 0.0);
                assert_eq!(color, Some([1.0, 0.0, 0.0]));
                assert!((raw * factor - raw * 0.5).abs() < 1.0 / u16::MAX as f32, "fractional stencil across {mode:?} dabs");
            }
        }
    }

    /// Texels of `canvas` with alpha above 1 %
    fn filled_texels(canvas: &StrokeCanvas) -> Vec<(u32, u32)> {
        (0..128).flat_map(|y| (0..128).map(move |x| (x, y))).filter(|&(x, y)| from_u16(canvas.alpha.get(x, y)[0]) > 0.01).collect()
    }

    /// A fill (lasso or polygon) must reach the parts that share UVs but do not own the texels:
    /// coverage coming from a non-owner part paints the shared texels, and a texel takes the
    /// strongest coverage of any part covering it.
    #[test]
    fn a_fill_reaches_parts_sharing_uvs_that_do_not_own_the_texels() {
        let mesh = two_parts_sharing_uvs();
        let gbuf = UvGBuffer::new(&mesh, 0, 128, 128).unwrap();
        assert!(gbuf.overlaps > 0, "both parts cover the same texels");

        let half = mesh.triangle_count() / 2;
        let middle = 64 * gbuf.width as usize + 64;
        let owner_part = usize::from(gbuf.tri[middle] >= half as u32);
        let other_part = 1 - owner_part;
        let tris_of = |part: usize| -> BTreeSet<u32> {
            let (lo, hi) = if part == 0 { (0, half) } else { (half, mesh.triangle_count()) };
            (lo as u32..hi as u32).collect()
        };

        // A polygon fill selecting only the part that does NOT own the texels fills them
        let mut canvas = StrokeCanvas::new(128, 128);
        fill_triangle_surfaces(&mut canvas, &mesh, 0, &gbuf, &tris_of(other_part));
        assert_eq!(from_u16(canvas.alpha.get(64, 64)[0]), 1.0, "the non-owning part's triangles fill the shared texels");
        assert!(!canvas.dirty.is_empty(), "the fill touches tiles");

        // The strongest coverage of any part covering a texel wins, whichever part owns it
        let owner_tris = tris_of(owner_part);
        for (owner_alpha, other_alpha, expected) in [(0.25, 0.75, 0.75), (0.9, 0.5, 0.9)] {
            let mut canvas = StrokeCanvas::new(128, 128);
            fill_coverage_surfaces(&mut canvas, &mesh, 0, &gbuf, |_, surface| if owner_tris.contains(&surface.tri) { owner_alpha } else { other_alpha });
            let alpha = from_u16(canvas.alpha.get(64, 64)[0]);
            assert!(
                (alpha - expected).abs() < 0.01,
                "the strongest coverage {expected} wins over the other part's (owner {owner_alpha}, other {other_alpha}): {alpha}"
            );
        }
    }

    /// Two coincident, same-facing copies of one quad with the same UVs: a polygon fill that
    /// selects only one copy fills the texels whichever copy owns them (the owner, not selected,
    /// has no coverage there, so the selected copy must not be skipped as "same as the owner").
    #[test]
    fn a_fill_selecting_one_of_two_coincident_parts_fills_whichever_owns_the_texels() {
        let part = primitives::plane(2.0, 2);
        let vertex_count = part.positions.len() as u32;
        let positions: Vec<Vec3> = part.positions.iter().chain(part.positions.iter()).copied().collect();
        let uvs: Vec<Vec2> = part.uvs.iter().chain(part.uvs.iter()).copied().collect();
        let indices: Vec<u32> = part.indices.iter().copied().chain(part.indices.iter().map(|i| i + vertex_count)).collect();
        let mesh = Mesh::from_parts(positions, None, uvs, indices, "coincident parts").unwrap();
        let gbuf = UvGBuffer::new(&mesh, 0, 128, 128).unwrap();
        assert!(gbuf.overlaps > 0, "both parts cover the same texels");

        let half = mesh.triangle_count() as u32 / 2;
        for selected in [(0..half).collect::<BTreeSet<u32>>(), (half..2 * half).collect()] {
            let mut canvas = StrokeCanvas::new(128, 128);

            fill_triangle_surfaces(&mut canvas, &mesh, 0, &gbuf, &selected);

            assert!(from_u16(canvas.alpha.get(64, 64)[0]) > 0.99, "the selected copy fills the shared texel (first triangle {:?})", selected.first());
        }
    }

    #[test]
    fn a_coincident_non_owner_can_supply_stronger_fractional_coverage() {
        let mut mesh = two_parts_sharing_uvs();
        let first_part_vertices = mesh.positions.len() / 2;
        let (first, second) = mesh.positions.split_at_mut(first_part_vertices);
        second.copy_from_slice(first);
        let gbuf = UvGBuffer::new(&mesh, 0, 129, 101).unwrap();
        assert!(gbuf.overlaps > 0);
        let mut canvas = StrokeCanvas::new(gbuf.width, gbuf.height);
        let owner_alpha = 0.25;
        let other_alpha = 0.75;

        fill_coverage_surfaces(&mut canvas, &mesh, 0, &gbuf, |texel, surface| if surface.tri == gbuf.tri[texel] { owner_alpha } else { other_alpha });

        for row in [0, 31, 32, gbuf.height - 1] {
            assert_eq!(canvas.alpha.get(64, row)[0], to_u16(other_alpha), "row {row}");
        }
    }

    #[test]
    fn a_fill_without_overlapping_uvs_keeps_the_single_owner_path() {
        let mesh = primitives::plane(2.0, 8);
        let gbuf = UvGBuffer::new(&mesh, 0, 128, 128).unwrap();
        assert_eq!(gbuf.overlaps, 0, "a plain subdivided plane has no overlapping UVs");
        assert!(non_owner_covers(&mesh, 0, &gbuf, 0).unwrap().is_empty(), "no texel has a non-owner cover, so fills scan owners only");

        // A coverage that would paint every non-owner surface paints nothing: only owners count
        let mut canvas = StrokeCanvas::new(128, 128);
        fill_coverage_surfaces(&mut canvas, &mesh, 0, &gbuf, |texel, surface| if surface.tri != gbuf.tri[texel] { 1.0 } else { 0.0 });
        assert!(canvas.dirty.is_empty(), "without overlaps no fill ever looks past the owner");

        // A triangle fill paints exactly what the single-owner fill paints
        let tris: BTreeSet<u32> = [0, 1].into_iter().collect();
        let mut via_surfaces = StrokeCanvas::new(128, 128);
        fill_triangle_surfaces(&mut via_surfaces, &mesh, 0, &gbuf, &tris);
        let mut single = StrokeCanvas::new(128, 128);
        fill_triangles(&mut single, &gbuf, &tris);
        assert_eq!(filled_texels(&via_surfaces), filled_texels(&single), "the same texels as the single-owner fill");
        assert!(!single.dirty.is_empty());
    }

    /// A mesh that has shared UVs somewhere (a far-away triangle with the first triangle's
    /// UVs) still leaves ordinary parts on the single-owner path: an edge two neighbours share
    /// is the owner's own surface, so it is no non-owner cover.
    #[test]
    fn regular_parts_of_a_mesh_with_shared_uvs_have_no_non_owner_covers() {
        let plane = primitives::plane(2.0, 8);
        let [a, b, c] = plane.tri(0).unwrap();
        let vertex_count = plane.positions.len() as u32;
        let positions: Vec<Vec3> = plane.positions.iter().copied().chain([a, b, c].iter().map(|&i| plane.positions[i] + Vec3::new(0.0, 0.0, 10.0))).collect();
        let uvs: Vec<Vec2> = plane.uvs.iter().copied().chain([a, b, c].iter().map(|&i| plane.uvs[i])).collect();
        let indices: Vec<u32> = plane.indices.iter().copied().chain([vertex_count, vertex_count + 1, vertex_count + 2]).collect();
        let mesh = Mesh::from_parts(positions, None, uvs, indices, "plane plus a shared-UV triangle").unwrap();
        let gbuf = UvGBuffer::new(&mesh, 0, 128, 128).unwrap();
        assert!(gbuf.overlaps > 0, "the far-away triangle shares the first triangle's UVs");

        let plane_triangles = plane.triangle_count() as u32;
        let covers = non_owner_covers(&mesh, 0, &gbuf, gbuf.tri.len()).unwrap();
        assert!(!covers.is_empty(), "the UV-sharing triangles cover texels the other part owns");

        // The distant copy adds covers only in the UV footprint of triangle zero
        let size = DVec2::new(f64::from(gbuf.width), f64::from(gbuf.height));
        let shared_uv = [plane.uvs[a], plane.uvs[b], plane.uvs[c]].map(|uv| uv.as_dvec2() * size);
        let edge_slack = uv_edge_slack(gbuf.width.max(gbuf.height));
        let outside: Vec<usize> = covers
            .iter()
            .filter(|&&(texel, _, _)| {
                let x = (texel as u32) % gbuf.width;
                let y = (texel as u32) / gbuf.width;
                uv_bary(shared_uv, (x, y), edge_slack).is_none()
            })
            .map(|&(texel, _, _)| texel)
            .collect();
        assert!(outside.is_empty(), "no cover outside the shared UV island (triangle {plane_triangles} is the far one): {outside:?}");
    }

    #[test]
    fn non_owner_coverage_keeps_centers_on_edges_and_rejects_nearby_outside_centers() {
        let (width, height) = (256, 32);
        let y = height / 4;
        let x = y;
        let texel = (y * width + x) as usize;
        let positions = vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z, Vec3::X + Vec3::Z, Vec3::Y + Vec3::Z];
        for (offset, covered) in [(0.0, true), (1.4e-5, false)] {
            // The diagonal crosses the center at zero offset
            let uvs = vec![
                Vec2::new(offset / width as f32, 0.0),
                Vec2::X,
                Vec2::new((height as f32 + offset) / width as f32, 1.0),
                Vec2::splat(-1.0),
                Vec2::new(2.0, -1.0),
                Vec2::new(-1.0, 2.0),
            ];
            let mesh = Mesh::from_parts(positions.clone(), None, uvs, vec![0, 1, 2, 3, 4, 5], "shared UV triangles").unwrap();
            let gbuf = UvGBuffer::new(&mesh, 0, width, height).unwrap();
            assert!(gbuf.shared_surfaces);
            assert_eq!(gbuf.tri[texel], 1);

            let mut canvas = StrokeCanvas::new(width, height);
            fill_triangle_surfaces(&mut canvas, &mesh, 0, &gbuf, &BTreeSet::from([0]));
            assert_eq!(filled_texels(&canvas).contains(&(x, y)), covered);

            let covers = non_owner_covers(&mesh, 0, &gbuf, usize::MAX).unwrap();
            assert_eq!(covers.iter().any(|&(index, triangle, _)| index == texel && triangle == 0), covered);
        }
    }

    #[test]
    fn shared_uv_covers_respect_the_entry_limit() {
        let mesh = two_parts_sharing_uvs();
        let gbuf = UvGBuffer::new(&mesh, 0, 128, 128).unwrap();
        let full = non_owner_covers(&mesh, 0, &gbuf, usize::MAX).unwrap();
        assert!(full.len() > 1, "both surfaces share many texels");

        let fitting = non_owner_covers(&mesh, 0, &gbuf, full.len());
        let too_many = non_owner_covers(&mesh, 0, &gbuf, full.len() - 1);

        assert_eq!(fitting, Some(full));
        assert!(too_many.is_none());
    }
}
