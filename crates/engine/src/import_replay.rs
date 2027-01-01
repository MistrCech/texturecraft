//! Replays an imported project's brush strokes with TextureCraft's brush ([`BrushReplayer`]): the engine step of
//! `file.importProject` that turns the translator's replay jobs ([`texturecraft_import::replay`]) into pixels.
//!
//! The translator sits below the brush engine and rasterises nothing; it hands every job to this replayer per texture
//! set, before its safety net composites. Each stroke is laid as TextureCraft paints:
//!
//! - **3D view**: the stroke's recorded camera becomes an orbit camera (its roll turned into the recorded points, an
//!   off-centre projection shifted out, its near plane kept) on a view [`VIEWPORT_HEIGHT`] pixels high; the pen's
//!   points feed a [`texturecraft_paint::Stroke`] (picking, lazy mouse, jitter drawn from the stroke's seed as the
//!   file's app draws it), picking only the set's own triangles (measured: a pen landing on every set's paints where the
//!   reference has nothing); the step to each next dab measured on the tangent plane at the last one (across the view
//!   for a tip facing the camera) and walked on the view ([`Stroke::stepped_on_view`], measured on five projects:
//!   counted along the line in space between the pen's hits, every bolt hole a small brush crossed took a pile of
//!   dabs for its depth, and counted on the view alone, a wall turned from the view took too few); a dab with no
//!   direction to follow turned so its up looks straight up on the recorded view, roll included (measured: a logo
//!   stamped on a surface tilted across and up the view sat 2° off with the view's up projected along the normal, the
//!   error of the project 18 % lower level); a size on the texture in the UVs of the tile where the stroke starts, at
//!   the density of the triangle there.
//!   A tip aligned to the texture's axes is laid flat on the texture instead, where the pen's dabs lie ([`on_texture`]).
//! - **2D view**: dabs walked along the path in the view's UVs, at the texels of the tile the stroke starts on, each
//!   laid in the texels of the tile it lands on at that tile's size, jittered from the stroke's seed, laid on every
//!   texel they reach, between the islands too, by [`texturecraft_paint::rasterize_uv_unclipped`] (measured: a blurred
//!   mask over a narrow island of one mesh reaches its full value at the island's border only with the paint past it).
//!   A tip not aligned to the texture's axes is laid on the mesh instead, as the 3D view lays it, at the surface under
//!   each of those dabs and along the mesh's own tangent there ([`uv_dabs_on_mesh`]).
//! - **Symmetry**: copies of either view's dabs are the recorded matrix applied once more per copy. A 3D-view copy is
//!   the recorded pen moved over the mesh, laid on what its own ray meets first (measured: on a mesh whose halves
//!   differ, the dabs moved from where the recorded pen met it lay off the reference's); a 2D-view copy is a 2D-view
//!   dab again, at the UV of the surface its place on the mesh ([`texturecraft_paint::UvStamp::on_mesh`]) moves to
//!   (measured: laid on the mesh, a copy in a narrow throat reached the throat's far wall and whitened a mask the
//!   reference leaves dark).
//! - **Dynamic alphas**: dab `k` lays stamp `k + start` of the cycle (`start` drawn from the seed where the alpha says).
//! - **Stencil**: each dab is multiplied by the stencil where the texel lies on the stroke's view
//!   ([`texturecraft_paint::ViewStencil`]), minified by how far the next texels lie there, so overlapping dabs fill in
//!   where the stencil is grey (measured: the soft edges of runes painted through a stencil; limiting the finished
//!   stroke leaves them up to 150 levels off).
//! - **Projection painting** (masks): the grey laid at each texel is the projected image's where the texel lies on the
//!   stroke's view, placed as a stencil is ([`texturecraft_paint::commit_mask_texels`]).
//! - **Smudge**: dab by dab, in order, each dab's texels (as the brush lays them, times the effect's opacity) draw what
//!   lies at the previous dab's centre over their own, in place in the pixels the job's earlier steps laid, values and
//!   coverage alike ([`texturecraft_paint::smudge_in_place`], the rule measured on the file's app). A dab further than
//!   [`SMUDGE_JUMP`] radii from the previous one on the mesh, or [`SMUDGE_SEAM`] radii away in the texture (a seam),
//!   moves nothing; symmetry copies are not smudged.
//! - **Clone**: laid as paint; each texel takes what lies on the stroke's view at the recorded offset from it (3D view:
//!   on the surface the camera sees there; 2D view: at that place of the texture), from the job's ground with what its
//!   earlier strokes laid over it, read between texels ([`cloned_from`], [`commit_clone`]). Nothing where the view shows
//!   no surface there. A symmetry copy in the 3D view is a stroke of its own after the recorded one and takes its values
//!   from the view moved with it, on its own side of the mesh (measured on two projects' seams: read on the recorded
//!   view, a copy past the model's middle took what that view shows in front of it).
//! - **Path strokes** (curves on the mesh, no view): dabs walked along the stored cubic curve by its length in the
//!   mesh's space, the first on the first anchor, each next `spacing × diameter` further, none forced onto the last
//!   (measured to 0.02 texels on flat paths); each dab where the curve's normal through its place meets the surface,
//!   the nearer way, else at the surface point nearest that place (measured: a dab of a path passing 0.016 off a fold,
//!   at the nearest point, sat 4 texels short and 3 % too large; the error of the project 34 % lower level), the tip
//!   along the path (or its top towards the brush's up direction), jitter drawn from the path's seed as for strokes,
//!   the anchors' size as the pen's pressure. Where the curve passes under or over a curved surface, its dabs shrink
//!   with the depth ([`PATH_DEPTH`], fitted on a sphere). Laid after the step's strokes, each path on its own.
//! - **Ribbons**: a ribbon brush lays its tip along each path as a band ([`texturecraft_paint::rasterize_ribbon`]).
//! - **Brushes painting an image or a graph** ([`texturecraft_import::replay::source`]): a stroke's texels take the
//!   source's value texel for texel; a path's and a ribbon's take it at their place on the band, or in the tip's square
//!   of the last dab reaching them, with the source's coverage ([`texturecraft_paint::commit_layer_texels`]).
//!   Projection painting on content reads each channel's source where the texel lies on the stroke's view, placed as a
//!   mask's projected image is.
//! - **Particles**: a particle brush's strokes lay the dabs of their particles ([`particles`]).
//! - Dabs reach every surface in their volume whatever the view sees (measured: nothing occludes), a surface lying off
//!   the dab's plane fading out with its distance from it, counted from [`REACH_SLACK`] of a texel ([`Reach::Round`];
//!   a tip facing the camera is thrown along the view's rays, [`Reach::Fading`]), faded by the turn from the dab's
//!   normal as the brush's culling says ([`Facing::Fade`]); each stroke is laid on its own and committed with the
//!   effect's opacity ("over" for paint, coverage lowered for the eraser).
//!
//! Everything runs on rayon; no files, threads or clocks, so it works in the web build.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, OnceLock};

use rayon::prelude::*;
use texturecraft_compose::store::decode;
use texturecraft_compose::{MaskGray, PixelStore};
use texturecraft_core::{Channel, ChannelKind, TextureSet, TileGrid, udim_at};
use texturecraft_geom::glam::{Mat3, Mat4, Vec2, Vec3};
use texturecraft_geom::{Bvh, Hit, Mesh, NO_TRI, OrbitCamera, SubMesh, UvGBuffer, triangle_texels};
use texturecraft_import::replay::{
    PaintMode, ReplayBrush, ReplayJob, ReplayPath, ReplayRibbon, ReplayScene, ReplaySource, ReplayStencil, ReplayStep, ReplayStroke, ReplayTarget,
    ReplayTexels, ReplayTip, ReplayedPixels, RibbonTiling as ReplayTiling, SizeSpace, StencilImage, StrokeReplayer, StrokeSpace, TipAlignment,
};
use texturecraft_paint::alphas::AlphaImage;
use texturecraft_paint::jitter::{Jittered, StrokeRandom, cycle_start};
use texturecraft_paint::{
    Alignment, BrushAlpha, BrushSettings, ChannelTexels, CommitSource, Facing, PickCtx, RasterCtx, Reach, Ribbon, RibbonTiling, SeededJitter, Shape,
    SpaceCurve, SpacePiece, Staging, Stamp, StencilLevels, Stroke, StrokeCanvas, UvStamp, ViewStencil, commit_layer, commit_layer_texels, commit_mask,
    commit_mask_texels, footprint, footprint_uv, footprint_uv_unclipped, placed_footprint, pressure_scale, rasterize, rasterize_ribbon_at,
    rasterize_uv_unclipped, smudge_in_place,
};
use texturecraft_texel::TileImage;

/// Height of the view 3D-view strokes are placed on, in pixels: the scale the pen's path is followed at.
pub const VIEWPORT_HEIGHT: f32 = 2048.0;
/// 2D-view steps run this much short of `spacing × 2R` (measured on a long stroke; not explained).
const UV_STEP: f32 = 0.99986;
/// Off the surface, a 2D-view stroke goes on in steps of this share of the texture (measured).
const OFF_SURFACE_STEP: f32 = 0.01;
/// Culling fades over this half width in the cosine around the culling angle's (measured).
const CULLING_HALF_WIDTH: f32 = 0.25;
/// Most dabs one stroke lays (a guard against degenerate steps in hostile files).
const MAX_DABS: usize = 1 << 20;
/// Pen points fed to the brush per batch before its dabs are laid (bounds the memory one stroke holds).
const POINTS_PER_BATCH: usize = 64;
/// Steepest pitch the orbit camera takes (it looks along the vertical badly).
const MAX_PITCH_DEGREES: f32 = 89.95;
/// A smudge dab further than this many radii from the previous one on the mesh draws nothing (the pen jumped; measured
/// rule of the file's app).
pub const SMUDGE_JUMP: f32 = 4.0;
/// A smudge dab whose previous one lies further than this many radii away in the texture draws nothing (a seam).
pub const SMUDGE_SEAM: f32 = 16.0;

/// How deep under (or over) the surface a path stroke may pass and still lay a dab, in radii of the dab: a dab `d` deep
/// lays a footprint of radius `r·√(1 − (d / (PATH_DEPTH·r))²)` (fitted on a path through a sphere at spacing 200 %: dabs
/// 0.025 … 0.08 deep with radius 0.05 shrink from full size to about 0.4).
pub const PATH_DEPTH: f32 = 1.75;
/// A path's dab looks for the surface within this many radii of its place on the curve (at least [`PATH_REACH_TEXELS`]).
const PATH_REACH: f32 = 4.0;
const PATH_REACH_TEXELS: f32 = 8.0;

/// The replayer `file.importProject` gives the import.
#[derive(Debug, Clone, Copy, Default)]
pub struct BrushReplayer;

impl StrokeReplayer for BrushReplayer {
    fn replay(&self, scene: &ReplayScene, jobs: &[ReplayJob]) -> Vec<Result<ReplayedPixels, String>> {
        replay_jobs(scene, jobs, &|| false, None)
    }
}

/// [`BrushReplayer`] that stops when its flag is set: the stroke being laid finishes, the job fails as cancelled, and
/// so do the jobs not started (the import checks the same flag and discards the set). It counts the strokes it laid,
/// for the import's progress.
pub struct CancellableReplayer(pub texturecraft_import::Cancel, pub std::sync::atomic::AtomicUsize);

impl CancellableReplayer {
    pub fn new(cancel: texturecraft_import::Cancel) -> CancellableReplayer {
        CancellableReplayer(cancel, std::sync::atomic::AtomicUsize::new(0))
    }
}

impl StrokeReplayer for CancellableReplayer {
    fn replay(&self, scene: &ReplayScene, jobs: &[ReplayJob]) -> Vec<Result<ReplayedPixels, String>> {
        replay_jobs(scene, jobs, &|| self.0.is_cancelled(), Some(&self.1))
    }

    fn strokes_done(&self) -> Option<usize> {
        Some(self.1.load(std::sync::atomic::Ordering::Relaxed))
    }
}

fn replay_jobs(
    scene: &ReplayScene,
    jobs: &[ReplayJob],
    stop: &(dyn Fn() -> bool + Sync),
    done: Option<&std::sync::atomic::AtomicUsize>,
) -> Vec<Result<ReplayedPixels, String>> {
    let set = match SetMesh::new(scene) {
        Ok(set) => set,
        Err(why) => return jobs.iter().map(|_| Err(why.clone())).collect(),
    };
    jobs.par_iter()
        .map(|job| {
            let out = replay_job(&set, job, stop);
            if let Some(done) = done {
                done.fetch_add(job.strokes(), std::sync::atomic::Ordering::Relaxed);
            }
            out
        })
        .collect()
}

/// How near each other, as a share of the scene's radius, two pieces' open edges' corners lie for the pen to pick the
/// pieces as one surface (measured on one project: the lips' pieces meet along seams whose corners lie up to 5e-5 of the
/// radius apart, the next open corners 3e-4 and more; through a seam's crack, a pixel wide on a view close to the
/// face, the pen reached the inside of the mouth, where the reference has no paint).
const SEAM_SHARE: f32 = 1e-4;

/// `mesh` with the corners of its open edges that lie within `reach` of each other moved onto one of them: its pieces
/// closed along their seams. `None` when no corner moves.
fn sealed(mesh: &Mesh, reach: f32) -> Option<Mesh> {
    if reach.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    // a corner's place: the corners of a vertex split along a UV seam are one
    let mut places: HashMap<[u32; 3], u32> = HashMap::new();
    let mut at = Vec::new();
    let place: Vec<u32> = mesh
        .positions
        .iter()
        .map(|p| {
            *places.entry(p.to_array().map(f32::to_bits)).or_insert_with(|| {
                at.push(*p);
                (at.len() - 1) as u32
            })
        })
        .collect();
    let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
    for t in mesh.indices.as_chunks::<3>().0 {
        let [Some(a), Some(b), Some(c)] = t.map(|i| place.get(i as usize).copied()) else { continue };
        for (p, q) in [(a, b), (b, c), (c, a)] {
            *edges.entry((p.min(q), p.max(q))).or_default() += 1;
        }
    }
    let mut open: Vec<u32> = edges.iter().filter(|&(_, &n)| n == 1).flat_map(|(&(a, b), _)| [a, b]).collect();
    open.sort_unstable();
    open.dedup();
    // cells `reach` wide counted from the open corners' lowest one, so a small mesh far from the origin has small
    // numbers too (counted from the origin they passed what an integer holds, and the neighbours' overflowed)
    let from = open.iter().map(|&v| at[v as usize]).filter(|p| p.is_finite()).fold(Vec3::INFINITY, Vec3::min);
    let cell = |p: Vec3| ((p - from).as_dvec3() / f64::from(reach)).floor().to_array().map(|c| c as i64);
    let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
    for &v in &open {
        grid.entry(cell(at[v as usize])).or_default().push(v);
    }
    // each place joins the lowest of the places within reach, through any chain of them
    let mut parent: Vec<u32> = (0..at.len() as u32).collect();
    fn root(parent: &mut [u32], mut v: u32) -> u32 {
        while parent[v as usize] != v {
            parent[v as usize] = parent[parent[v as usize] as usize];
            v = parent[v as usize];
        }
        v
    }
    for &v in &open {
        let p = at[v as usize];
        let [x, y, z] = cell(p);
        let beside = |c: i64| [c.saturating_sub(1), c, c.saturating_add(1)];
        for near in beside(x).into_iter().flat_map(|x| beside(y).into_iter().flat_map(move |y| beside(z).into_iter().map(move |z| [x, y, z]))) {
            for &w in grid.get(&near).map_or(&[][..], Vec::as_slice) {
                if w > v && at[w as usize].distance(p) <= reach {
                    let (a, b) = (root(&mut parent, v), root(&mut parent, w));
                    parent[a.max(b) as usize] = a.min(b);
                }
            }
        }
    }
    let mut out = mesh.clone();
    let mut moved = false;
    for (p, &v) in out.positions.iter_mut().zip(&place) {
        let to = at[root(&mut parent, v) as usize];
        moved |= *p != to;
        *p = to;
    }
    moved.then_some(out)
}

/// The texture set's own triangles with what painting them needs.
struct SetMesh {
    mesh: Mesh,
    bvh: Bvh,
    /// The mesh the pen picks on and its hierarchy, when it differs from `mesh`: `mesh` sealed along its seams
    /// ([`sealed`]).
    pick: Option<(Mesh, Bvh)>,
    gbuf: UvGBuffer,
    material: usize,
    width: u32,
    height: u32,
    /// A UV-tiled set's atlas (the mesh's UVs are in it), to lay places the file records in UV space in their tile.
    atlas: Option<(TileGrid, TextureSet)>,
    /// A texel of the file's own resolution, as a share of one here ([`ReplayScene::texel`]).
    texel: f32,
    /// A texel's side on the mesh, on average over the set.
    world_per_texel: f32,
    /// A texel's side on the mesh at each texel, once asked for ([`SetMesh::world_per_texel_at`]).
    densities: OnceLock<Vec<f32>>,
    center: Vec3,
    radius: f32,
}

impl SetMesh {
    fn new(scene: &ReplayScene) -> Result<SetMesh, String> {
        const NO_TRIANGLES: &str = "the texture set has no triangles to paint";
        let source = scene.mesh;
        let mut mesh = Mesh { positions: source.positions.clone(), normals: source.normals.clone(), uvs: source.uvs.clone(), ..Mesh::default() };
        mesh.tangents = source.tangents.clone();
        mesh.materials = source.materials.clone();
        for s in source.submeshes.iter().filter(|s| s.material == scene.material) {
            let range = s.start as usize..(s.start as usize).saturating_add(s.count as usize);
            let Some(indices) = source.indices.get(range) else { continue };
            let start = u32::try_from(mesh.indices.len()).map_err(|_| NO_TRIANGLES)?;
            mesh.indices.extend_from_slice(indices);
            mesh.submeshes.push(SubMesh { name: s.name.clone(), material: s.material, start, count: s.count });
        }
        if mesh.indices.is_empty() {
            return Err(NO_TRIANGLES.to_string());
        }
        let (width, height) = (scene.size.0.max(1), scene.size.1.max(1));
        let gbuf = UvGBuffer::new(&mesh, scene.material, width, height).map_err(|e| format!("the texture set's UV layout cannot be rasterised: {e}"))?;
        let bvh = Bvh::new(&mesh);
        let (mut world, mut uv) = (0.0f64, 0.0f64);
        for t in mesh.triangles_of(scene.material) {
            let Some([a, b, c]) = mesh.tri(t) else { continue };
            let (Some(pa), Some(pb), Some(pc)) = (mesh.positions.get(a), mesh.positions.get(b), mesh.positions.get(c)) else { continue };
            let (Some(ua), Some(ub), Some(uc)) = (mesh.uvs.get(a), mesh.uvs.get(b), mesh.uvs.get(c)) else { continue };
            world += f64::from((*pb - *pa).cross(*pc - *pa).length());
            uv += f64::from((*ub - *ua).perp_dot(*uc - *ua).abs());
        }
        // a texel covers 1 / (width × height) of the UV square
        let texels = f64::from(width) * f64::from(height);
        let world_per_texel = if uv > 0.0 && world > 0.0 { (world / (uv * texels)).sqrt() as f32 } else { 1.0 / width as f32 };
        let (lo, hi) = source.bounds();
        let radius = ((hi - lo).length() * 0.5).max(1e-3);
        let pick = sealed(&mesh, SEAM_SHARE * radius).map(|m| {
            let bvh = Bvh::new(&m);
            (m, bvh)
        });
        Ok(SetMesh {
            gbuf,
            bvh,
            pick,
            material: scene.material,
            width,
            height,
            texel: scene.texel,
            atlas: scene.tiles.and_then(|set| Some((set.tile_grid()?, set.clone()))),
            world_per_texel: world_per_texel.max(1e-9),
            densities: OnceLock::new(),
            center: (lo + hi) * 0.5,
            radius,
            mesh,
        })
    }

    /// What the pen picks on through `camera`: the set sealed along its seams.
    fn pick_ctx<'a>(&'a self, camera: &'a ViewCamera) -> PickCtx<'a> {
        let (mesh, bvh) = self.pick.as_ref().map_or((&self.mesh, &self.bvh), |(m, b)| (m, b));
        PickCtx { mesh, bvh, camera: &camera.orbit, viewport: camera.viewport }
    }

    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// The index of texel `(x, y)` in the set's buffers.
    fn index(&self, x: u32, y: u32) -> usize {
        y as usize * self.width as usize + x as usize
    }

    /// Texels along one unit of UV: the set's side, or a UV-tiled set's atlas block.
    fn texels_per_uv(&self) -> f32 {
        match &self.atlas {
            Some((_, set)) => set.block_resolution() as f32,
            None => self.width as f32,
        }
    }

    /// Texels along one unit of UV in the UV tile holding `uv` (a place as the file records it, rows down): a smaller
    /// tile's own side, not its atlas block's.
    fn texels_per_uv_at(&self, uv: Vec2) -> f32 {
        match &self.atlas {
            Some((_, set)) => udim_at(uv.to_array()).map_or(1.0, |tile| set.tile_scale(tile)) * set.block_resolution() as f32,
            None => self.width as f32,
        }
    }

    /// A texel's side on the mesh on triangle `t`, `None` for one without area on the mesh or in UVs.
    fn world_per_texel_on(&self, t: usize) -> Option<f32> {
        let [a, b, c] = self.mesh.tri(t)?;
        let (pa, pb, pc) = (*self.mesh.positions.get(a)?, *self.mesh.positions.get(b)?, *self.mesh.positions.get(c)?);
        let (ua, ub, uc) = (*self.mesh.uvs.get(a)?, *self.mesh.uvs.get(b)?, *self.mesh.uvs.get(c)?);
        let (world, uv) = ((pb - pa).cross(pc - pa).length(), (ub - ua).perp_dot(uc - ua).abs());
        if !(world > 0.0 && uv > 0.0) {
            return None;
        }
        Some((world / (uv * self.width as f32 * self.height as f32)).sqrt()).filter(|side| side.is_finite())
    }

    /// The mesh's units along one unit of UV of its tile at a surface point: the density of the triangle hit there, or
    /// None on a triangle without area.
    fn world_per_uv_at(&self, hit: &texturecraft_paint::SurfaceHit) -> Option<f32> {
        let per_texel = self.world_per_texel_on(hit.tri as usize)?;
        let place = match &self.atlas {
            Some((grid, set)) => Vec2::from(set.from_atlas(grid, hit.uv.to_array())),
            None => hit.uv,
        };
        Some(per_texel * self.texels_per_uv_at(place)).filter(|r| r.is_finite())
    }

    /// A texel's side on the mesh at texel `i`, `None` off the islands: of several surfaces sharing the texel, the
    /// mesh's first one's (measured on one project: where six overlap at densities up to 2.7 times apart, an eraser
    /// reaches as far as the first one's has it; and a copy of its head two hundred times smaller on the head's UVs,
    /// after it in the mesh, sizes nothing).
    fn world_per_texel_at(&self, i: usize) -> Option<f32> {
        let densities = self.densities.get_or_init(|| {
            let mut out = vec![0.0f32; self.gbuf.tri.len()];
            for t in self.mesh.triangles_of(self.material) {
                let Some(side) = self.world_per_texel_on(t) else { continue };
                triangle_texels(&self.mesh, t, self.width, self.height, |x, y| {
                    if let Some(o) = out.get_mut(self.index(x, y))
                        && *o == 0.0
                    {
                        *o = side;
                    }
                });
            }
            out
        });
        densities.get(i).copied().filter(|side| *side > 0.0)
    }

    /// A brush's radius in the mesh's units: a size on the texture through the set's average density (a 3D-view stroke
    /// takes the density where it starts, see [`mesh_dabs`]). A size on the view as it is: only a 3D view's stroke knows
    /// its view.
    fn mesh_radius(&self, brush: &ReplayBrush) -> f32 {
        match brush.size_space {
            SizeSpace::Texture => brush.radius * self.texels_per_uv() * self.world_per_texel,
            SizeSpace::Object | SizeSpace::Viewport => brush.radius,
        }
    }

    /// The texel (continuous) of a place in UV space as the file records it (rows down; a UV tile's places past 0..1).
    fn uv_texel(&self, uv: Vec2) -> Vec2 {
        let atlas = match &self.atlas {
            Some((grid, set)) => Vec2::from(set.to_atlas(grid, uv.to_array(), uv.to_array())),
            None => uv,
        };
        atlas * Vec2::new(self.width as f32, self.height as f32)
    }

    /// Texel `(x, y)`'s place in the 2D view: its UV with V up (a UV tile's past 0..1).
    fn view_place(&self, x: u32, y: u32) -> Vec2 {
        let at = [(x as f32 + 0.5) / self.width as f32, (y as f32 + 0.5) / self.height as f32];
        let [u, v] = match &self.atlas {
            Some((grid, set)) => set.from_atlas(grid, at),
            None => at,
        };
        Vec2::new(u, 1.0 - v)
    }

    /// Texel `(x, y)` in its own UV tile and that tile's size: a source read texel for texel covers each tile once.
    fn tile_texel(&self, x: u32, y: u32) -> (u32, u32, (u32, u32)) {
        let Some((grid, set)) = &self.atlas else { return (x, y, self.size()) };
        let block = set.block_resolution().max(1);
        let (column, row) = (x / block, y / block);
        let side = set.tile_resolution(grid.udim(column, row)).clamp(1, block);
        ((x - column * block).min(side - 1), (y - row * block).min(side - 1), (side, side))
    }
}

/// A step's tip, ready to sample.
struct Tip {
    alpha: BrushAlpha,
    hardness: f32,
    image: Option<Arc<AlphaImage>>,
    /// A dynamic alpha's stamps, laid in turn (empty: every dab lays the tip).
    cycle: Vec<Arc<AlphaImage>>,
    drawn_start: bool,
}

/// The pixels an image is made from: their address and count, width and height.
type Pixels = (usize, usize, u32, u32);

/// Tip and stencil images made for a job's steps, by the pixels they are made from: steps share their pixels (one
/// project's biggest mask: 1301 steps, 5 tips), and one made per step stretched its image and built its mips again each
/// time.
#[derive(Default)]
struct StepImages {
    tips: HashMap<Pixels, Option<Arc<AlphaImage>>>,
    /// Of the batch at hand only: a stencil is far bigger than a tip.
    stencils: HashMap<Pixels, Option<StencilLevels>>,
}

/// Tip images kept besides a batch's own.
const TIP_IMAGES_KEPT: usize = 64;

impl StepImages {
    fn key(width: u32, height: u32, values: &Arc<[f32]>) -> Pixels {
        (values.as_ptr() as usize, values.len(), width, height)
    }

    /// Makes the images of `steps` not made yet, side by side; forgets the other stencils, and past
    /// [`TIP_IMAGES_KEPT`] the other tips.
    fn make(&mut self, steps: &[ReplayStep]) {
        let mut wanted = HashMap::new();
        for step in steps {
            for tip in std::iter::once(&step.brush.tip).chain(&step.brush.cycle) {
                if let ReplayTip::Image { width, height, values } = tip {
                    wanted.entry(StepImages::key(*width, *height, values)).or_insert((*width, *height, values));
                }
            }
        }
        if self.tips.len() + wanted.len() > TIP_IMAGES_KEPT {
            self.tips.retain(|key, _| wanted.contains_key(key));
        }
        let todo: Vec<_> = wanted.into_iter().filter(|(key, _)| !self.tips.contains_key(key)).collect();
        let made: Vec<_> = todo
            .into_par_iter()
            .map(|(key, (width, height, values))| (key, AlphaImage::from_pixels(width as usize, height as usize, values).map(Arc::new)))
            .collect();
        self.tips.extend(made);

        let mut wanted = HashMap::new();
        for stencil in steps.iter().flat_map(|s| s.stencil.iter().chain(&s.projection)) {
            if let StencilImage::Image { width, height, values } = &stencil.image {
                wanted.entry(StepImages::key(*width, *height, values)).or_insert((*width, *height, values));
            }
        }
        self.stencils.retain(|key, _| wanted.contains_key(key));
        for (key, (width, height, values)) in wanted {
            self.stencils.entry(key).or_insert_with(|| StencilLevels::new(width as usize, height as usize, values.clone()));
        }
    }

    /// The levels of a stencil's image: those made, or made now.
    fn levels(&self, width: u32, height: u32, values: &Arc<[f32]>) -> Option<StencilLevels> {
        match self.stencils.get(&StepImages::key(width, height, values)) {
            Some(made) => made.clone(),
            None => StencilLevels::new(width as usize, height as usize, values.clone()),
        }
    }

    /// The image of a tip's `width × height` `values`: the one made, or made now.
    fn get(&self, width: u32, height: u32, values: &Arc<[f32]>) -> Result<Arc<AlphaImage>, String> {
        let made = match self.tips.get(&StepImages::key(width, height, values)) {
            Some(made) => made.clone(),
            None => AlphaImage::from_pixels(width as usize, height as usize, values).map(Arc::new),
        };
        made.ok_or_else(|| "the brush tip image is empty".to_string())
    }
}

impl Tip {
    fn of(brush: &ReplayBrush) -> Result<Tip, String> {
        Tip::with(brush, &StepImages::default())
    }

    /// `brush`'s tip, its images from `images` where they are made.
    fn with(brush: &ReplayBrush, images: &StepImages) -> Result<Tip, String> {
        let mut cycle = Vec::with_capacity(brush.cycle.len());
        for stamp in &brush.cycle {
            match stamp {
                ReplayTip::Image { width, height, values } => cycle.push(images.get(*width, *height, values)?),
                ReplayTip::Round { .. } => return Err("a dynamic alpha's stamp is not an image".into()),
            }
        }
        let drawn_start = brush.cycle_drawn_start;
        match &brush.tip {
            ReplayTip::Round { hardness } => Ok(Tip { alpha: BrushAlpha::Round, hardness: *hardness, image: None, cycle, drawn_start }),
            ReplayTip::Image { width, height, values } => {
                Ok(Tip { alpha: BrushAlpha::Round, hardness: 0.5, image: Some(images.get(*width, *height, values)?), cycle, drawn_start })
            }
        }
    }

    fn shape(&self) -> Shape<'_> {
        Shape::new(self.alpha, None, self.image.as_deref(), Default::default())
    }

    /// Where a stroke with `seed` starts the cycle.
    fn start(&self, seed: u32) -> usize {
        if self.drawn_start { cycle_start(seed, self.cycle.len()) } else { 0 }
    }

    /// The shape dab `seed` lays: stamp `seed + start` of the cycle, or the tip.
    fn shape_of(&self, seed: u32, start: usize) -> Shape<'_> {
        match self.cycle.len() {
            0 => self.shape(),
            n => Shape::new(self.alpha, None, self.cycle.get((seed as usize).wrapping_add(start) % n).map(|i| &**i), Default::default()),
        }
    }

    /// `dabs` by the shape they lay: dab `k` (its `seed(dab)`) lays stamp `k + start` of the cycle; without a cycle,
    /// all lay the tip.
    fn by_stamp<T: Copy>(&self, dabs: &[T], start: usize, seed: impl Fn(&T) -> u32) -> Vec<(Shape<'_>, Vec<T>)> {
        let n = self.cycle.len();
        if n == 0 {
            return vec![(self.shape(), dabs.to_vec())];
        }
        let mut groups: Vec<Vec<T>> = vec![Vec::new(); n];
        for d in dabs {
            if let Some(g) = groups.get_mut((seed(d) as usize).wrapping_add(start) % n) {
                g.push(*d);
            }
        }
        groups
            .into_iter()
            .zip(&self.cycle)
            .filter(|(g, _)| !g.is_empty())
            .map(|(g, image)| (Shape::new(self.alpha, None, Some(&**image), Default::default()), g))
            .collect()
    }
}

/// A step's stencil, ready to sample.
fn view_stencil(stencil: &ReplayStencil, images: &StepImages) -> Result<ViewStencil, String> {
    match &stencil.image {
        StencilImage::Uniform(v) => Ok(ViewStencil::uniform(*v)),
        StencilImage::Image { width, height, values } => images
            .levels(*width, *height, values)
            .and_then(|levels| ViewStencil::image(levels, stencil.matrix))
            .ok_or_else(|| "the stencil image is empty".to_string()),
    }
}

/// Where a stroke's texels lie on its view.
enum OnView<'a> {
    /// Through the recorded camera (view times projection).
    Mesh(&'a SetMesh, Mat4),
    /// The 2D view: the place is the texel's texture coordinates, 0..1 with V up, which `projMatrix` maps onto its
    /// image (a 2D-view dab of an image brush lands its centre on the image's centre; measured on a feather card).
    Texture(&'a SetMesh),
}

impl OnView<'_> {
    fn of<'a>(set: &'a SetMesh, stroke: &ReplayStroke) -> OnView<'a> {
        match &stroke.space {
            StrokeSpace::Mesh { view, projection } => OnView::Mesh(set, Mat4::from_cols_array(projection) * Mat4::from_cols_array(view)),
            StrokeSpace::Uv => OnView::Texture(set),
        }
    }

    /// Texel `(x, y)` on the view (y up), where `canvas` painted it: normalised device coordinates through a camera,
    /// texture coordinates in the 2D view; `None` off the set or behind the camera.
    fn at(&self, canvas: &StrokeCanvas, x: u32, y: u32) -> Option<Vec2> {
        match self {
            OnView::Mesh(set, view_projection) => {
                let place = canvas.place(x, y).or_else(|| Some(set.gbuf.surface(&set.mesh, set.index(x, y))?.pos))?;
                let clip = *view_projection * place.extend(1.0);
                (clip.w > 1e-6).then(|| Vec2::new(clip.x / clip.w, clip.y / clip.w))
            }
            OnView::Texture(set) => Some(set.view_place(x, y)),
        }
    }

    /// How far the texels next to `(x, y)`, which lies at `at` on the view, lie from it there: along its row and its
    /// column, to the nearer of the two neighbours (the other may be on another island); 0 where neither is on the view.
    fn steps(&self, canvas: &StrokeCanvas, x: u32, y: u32, at: Vec2) -> [Vec2; 2] {
        let (w, h) = (canvas.alpha.width(), canvas.alpha.height());
        let step = |a: Option<(u32, u32)>, b: Option<(u32, u32)>| {
            let away = |p: Option<(u32, u32)>| p.filter(|(x, y)| *x < w && *y < h).and_then(|(x, y)| self.at(canvas, x, y)).map(|p| p - at);
            [away(a), away(b)].into_iter().flatten().min_by(|a, b| a.length_squared().total_cmp(&b.length_squared())).unwrap_or(Vec2::ZERO)
        };
        [step(x.checked_sub(1).map(|x| (x, y)), Some((x + 1, y))), step(y.checked_sub(1).map(|y| (x, y)), Some((x, y + 1)))]
    }
}

/// An empty canvas that lays the stroke already on `canvas` through `stencil`: every dab limited by it where the texel
/// lies on the stroke's view (nothing behind the camera).
fn through(set: &SetMesh, stroke: &ReplayStroke, stencil: &ViewStencil, canvas: StrokeCanvas) -> StrokeCanvas {
    let on = OnView::of(set, stroke);
    canvas.limited(|canvas, x, y| on.at(canvas, x, y).map_or(0.0, |p| stencil.at(p, on.steps(canvas, x, y, p))))
}

/// Lays every step of `job` into its target. A stroke's or a path's dabs do not depend on what earlier strokes painted,
/// so a run of them is laid ahead on every thread and committed one by one in their order: the same pixels as laying
/// each just before its commit. A smudge step reads the pixels, so it runs alone.
fn replay_job(set: &SetMesh, job: &ReplayJob, stop: &(dyn Fn() -> bool + Sync)) -> Result<ReplayedPixels, String> {
    let mut pixels = PixelStore::default();
    let id = job.target.id();
    // strokes laid ahead at once; each holds a canvas of the set's size until its commit
    let ahead = rayon::current_num_threads().clamp(1, 16);
    let pieces = |s: &ReplayStep| s.strokes.len() + s.paths.len();
    let mut tips = StepImages::default();
    let mut k = 0;
    while k < job.steps.len() {
        // the batch: steps k..end, up to `ahead` strokes (at least one step); a smudge step alone
        let mut end = k + 1;
        if job.steps[k].mode != PaintMode::Smudge {
            let mut count = pieces(&job.steps[k]);
            while let Some(next) = job.steps.get(end)
                && next.mode != PaintMode::Smudge
                && end - k < ahead
                && count + pieces(next) <= ahead
            {
                count += pieces(next);
                end += 1;
            }
        }
        let batch = &job.steps[k..end];
        tips.make(batch);
        let ready: Vec<Result<Ready, String>> = batch.par_iter().map(|step| Ready::of(step, &tips)).collect();
        // what to lay: the strokes, then the paths, of each step up to the first that is not ready
        let todo: Vec<Piece> = batch
            .iter()
            .zip(&ready)
            .map_while(|(step, r)| r.as_ref().ok().map(|r| (step, r)))
            .filter_map(|(step, r)| r.paint.as_ref().map(|p| (step, &r.tip, p)))
            .flat_map(|(step, tip, paint)| {
                let strokes = step.strokes.iter().flat_map(move |s| {
                    let copies = copies_apart(step, s).into_iter().map(move |by| Laying::Copy(s, by));
                    std::iter::once(Laying::Stroke(s)).chain(copies).map(move |what| Piece { step, tip, paint, what })
                });
                strokes.chain(step.paths.iter().map(move |p| Piece { step, tip, paint, what: Laying::Path(p) }))
            })
            .collect();
        let mut laid: std::collections::VecDeque<Laid> = std::collections::VecDeque::new();
        let mut next = 0;
        let mut take = |laid: &mut std::collections::VecDeque<Laid>| -> Result<Laid, String> {
            if laid.is_empty() {
                if stop() {
                    return Err("cancelled".into());
                }
                let chunk = todo.get(next..(next + ahead).min(todo.len())).unwrap_or_default();
                next += chunk.len();
                laid.extend(chunk.par_iter().map(|piece| piece.lay(set)).collect::<Vec<_>>());
            }
            laid.pop_front().ok_or_else(|| "a stroke was not laid".to_string())
        };
        for ((i, step), ready) in batch.iter().enumerate().zip(&ready) {
            lay_images(&mut pixels, set, job, k + i)?;
            let ready = ready.as_ref().map_err(Clone::clone)?;
            let Some(paint) = &ready.paint else {
                smudge_step(set, step, &ready.tip, job.target, &mut pixels, stop)?;
                continue;
            };
            for stroke in &step.strokes {
                if stop() {
                    return Err("cancelled".into());
                }
                if step.mode == PaintMode::Clone {
                    for _ in 0..=copies_apart(step, stroke).len() {
                        let Laid { canvas, from, .. } = take(&mut laid)?;
                        if !canvas.dirty.is_empty() {
                            commit_clone(&mut pixels, set, job, step, &canvas, &from);
                        }
                    }
                    continue;
                }
                let Laid { canvas, reading, .. } = take(&mut laid)?;
                if canvas.dirty.is_empty() {
                    continue;
                }
                match (&paint.projection, job.target) {
                    (Some(image), ReplayTarget::Mask(id)) => {
                        let on = OnView::of(set, stroke);
                        let grey = |x: u32, y: u32| Some((on.at(&canvas, x, y).map_or(0.0, |p| image.at(p, on.steps(&canvas, x, y, p))), 1.0));
                        commit_mask_texels(&mut pixels, id, set.size(), &grey, source(step, &canvas, 1.0));
                    }
                    _ => {
                        // projection on content: each channel's image where the texel lies on the view
                        let reading = match step.placed {
                            Some(m) => Reading::View(OnView::of(set, stroke), &canvas, Mat3::from_cols_array(&m)),
                            None => reading,
                        };
                        commit(&mut pixels, set, job.target, step, &canvas, &paint.sources, &reading)
                    }
                }
            }
            for _ in &step.paths {
                if stop() {
                    return Err("cancelled".into());
                }
                let Laid { canvas, reading, .. } = take(&mut laid)?;
                if !canvas.dirty.is_empty() {
                    commit(&mut pixels, set, job.target, step, &canvas, &paint.sources, &reading);
                }
            }
        }
        k = end;
    }
    lay_images(&mut pixels, set, job, job.steps.len())?;
    Ok(match job.target {
        ReplayTarget::Content(_) => {
            let mut images: Vec<(Channel, TileImage)> =
                pixels.layers.into_iter().filter(|((owner, _), _)| *owner == id).map(|((_, c), img)| (c, img)).collect();
            images.sort_by_key(|(c, _)| *c);
            ReplayedPixels::Content(images)
        }
        ReplayTarget::Mask(_) => ReplayedPixels::Mask(pixels.masks.remove(&id).unwrap_or_else(|| TileImage::new(set.width, set.height, 2))),
    })
}

/// A step ready to lay: its tip and, unless it smudges, what its strokes paint.
struct Ready {
    tip: Tip,
    paint: Option<Paint>,
}

/// A painting step's sources, stencil and projected image.
struct Paint {
    sources: Sources,
    stencil: Option<ViewStencil>,
    projection: Option<ViewStencil>,
}

impl Ready {
    /// `step` ready to lay; the first error of its tip, sources, stencil and projection, in that order.
    fn of(step: &ReplayStep, tips: &StepImages) -> Result<Ready, String> {
        let tip = Tip::with(&step.brush, tips)?;
        if step.mode == PaintMode::Smudge {
            return Ok(Ready { tip, paint: None });
        }
        let sources = Sources::of(step)?;
        let stencil = step.stencil.as_ref().map(|s| view_stencil(s, tips)).transpose()?;
        let projection = step.projection.as_ref().map(|s| view_stencil(s, tips)).transpose()?;
        Ok(Ready { tip, paint: Some(Paint { sources, stencil, projection }) })
    }
}

/// A stroke or a path of a step, to lay.
struct Piece<'a> {
    step: &'a ReplayStep,
    tip: &'a Tip,
    paint: &'a Paint,
    what: Laying<'a>,
}

#[derive(Clone, Copy)]
enum Laying<'a> {
    /// With its symmetry copies, unless those are laid on their own ([`copies_apart`]).
    Stroke(&'a ReplayStroke),
    /// One symmetry copy of a stroke, its pen and view moved by the matrix.
    Copy(&'a ReplayStroke, Mat4),
    Path(&'a ReplayPath),
}

/// The symmetry copies of a stroke laid each on its own: a clone stroke's laid on the mesh in the 3D view, which each
/// take their values from their own view.
fn copies_apart(step: &ReplayStep, stroke: &ReplayStroke) -> Vec<Mat4> {
    let on_mesh = matches!(stroke.space, StrokeSpace::Mesh { .. }) && step.brush.alignment != TipAlignment::Uv;
    let apart = step.mode == PaintMode::Clone && on_mesh && step.particles.is_none();
    if apart { symmetry(stroke) } else { Vec::new() }
}

/// The pens that lay a 3D-view stroke's dabs.
#[derive(Clone, Copy)]
enum Pens {
    Recorded,
    /// The recorded one and its symmetry copies.
    All,
    /// The recorded one moved by the matrix, alone.
    Moved(Mat4),
}

/// A laid stroke or path: its coverage, and how its texels read the step's sources.
struct Laid {
    canvas: StrokeCanvas,
    reading: Reading<'static>,
    /// A clone stroke's: where each texel takes its values from, in texels ([`cloned_from`]).
    from: HashMap<usize, Vec2>,
}

impl Piece<'_> {
    fn lay(&self, set: &SetMesh) -> Laid {
        let (step, tip, sources) = (self.step, self.tip, &self.paint.sources);
        let mut canvas = StrokeCanvas::new(set.width, set.height);
        let clone = step.mode == PaintMode::Clone;
        if clone || self.paint.stencil.is_some() || self.paint.projection.is_some() || step.placed.is_some() {
            // the view's image is read where the stroke painted, on whichever of the surfaces sharing a texel
            canvas = canvas.keep_places();
        }
        let reading = match self.what {
            Laying::Stroke(stroke) | Laying::Copy(stroke, _) => {
                let pens = match self.what {
                    Laying::Copy(_, by) => Pens::Moved(by),
                    _ if clone => Pens::Recorded,
                    _ => Pens::All,
                };
                if let Some(stencil) = &self.paint.stencil {
                    // laid once for where its texels lie on the view
                    lay_stroke(set, step, tip, stroke, pens, &mut canvas);
                    canvas = through(set, stroke, stencil, canvas);
                }
                // a material with its own coverage is a stamp: laid dab over dab, read in each one's square
                let stamped = sources.stamps() && step.particles.is_none() && step.placed.is_none();
                match stamped.then(|| lay_stamped_stroke(set, &step.brush, tip, stroke, &mut canvas)).flatten() {
                    Some(dabs) => Reading::Stamped(Stamped::of(set, &step.brush, tip, Some(stroke.seed), &dabs, sources, canvas.limit.as_ref())),
                    None => {
                        lay_stroke(set, step, tip, stroke, pens, &mut canvas);
                        Reading::Places(HashMap::new())
                    }
                }
            }
            // a source painted along the path is read at each texel's place on the band or in its dabs' squares
            Laying::Path(path) => match &step.ribbon {
                Some(ribbon) => {
                    let laid = lay_ribbon(set, ribbon, tip, path, &mut canvas);
                    Reading::Places(match sources.is_empty() {
                        true => HashMap::new(),
                        false => laid.into_iter().map(|(x, y, uv)| (set.index(x, y), Place { uv, footprint: 0.0, axes: None })).collect(),
                    })
                }
                None => {
                    let dabs = path_dabs(set, &step.brush, tip, path);
                    lay_dabs(set, &step.brush, tip, 0, None, &dabs, &mut canvas);
                    match sources.is_empty() {
                        true => Reading::Places(HashMap::new()),
                        false => Reading::Stamped(Stamped::of(set, &step.brush, tip, None, &[Dabs::Mesh(dabs, None)], sources, None)),
                    }
                }
            },
        };
        let from = match self.what {
            Laying::Stroke(stroke) if clone => cloned_from(set, stroke, None, &canvas),
            Laying::Copy(stroke, by) if clone => cloned_from(set, stroke, Some(by), &canvas),
            _ => HashMap::new(),
        };
        Laid { canvas, reading, from }
    }
}

/// Where each texel `canvas` painted takes a clone stroke's values from, in texels (a texel's middle at .5): at the
/// stroke's offset from it on the stroke's view, on the surface seen there; the view moved by `moved` for a symmetry
/// copy. Texels whose place shows no surface are left out.
fn cloned_from(set: &SetMesh, stroke: &ReplayStroke, moved: Option<Mat4>, canvas: &StrokeCanvas) -> HashMap<usize, Vec2> {
    let on = match (OnView::of(set, stroke), moved) {
        (OnView::Mesh(set, view_projection), Some(by)) => OnView::Mesh(set, view_projection * by.inverse()),
        (on, _) => on,
    };
    let camera = match &stroke.space {
        StrokeSpace::Mesh { view, projection } => match ViewCamera::new(view, projection, set.center, set.radius) {
            Some(camera) => Some(camera),
            None => return HashMap::new(),
        },
        StrokeSpace::Uv => None,
    };
    let pick = camera.as_ref().map(|camera| (camera, set.pick_ctx(camera)));
    let shift = Vec2::from(stroke.clone);
    let (w, h) = set.size();
    let side = texturecraft_texel::TILE;
    let tiles: Vec<(u32, u32)> = canvas.dirty.iter().copied().collect();
    let texels = |(tx, ty): (u32, u32)| (ty * side..((ty + 1) * side).min(h)).flat_map(move |y| (tx * side..((tx + 1) * side).min(w)).map(move |x| (x, y)));
    tiles
        .into_par_iter()
        .flat_map_iter(|tile| {
            texels(tile).filter(|&(x, y)| canvas.alpha.get(x, y)[0] > 0).filter_map(|(x, y)| {
                let at = on.at(canvas, x, y)?;
                let uv = match &pick {
                    Some((camera, ctx)) => {
                        let screen = camera.screen((at + shift).to_array());
                        let seen = match moved {
                            Some(by) => texturecraft_paint::pick_from_moved(ctx, screen, by, camera.near),
                            None => texturecraft_paint::pick_beyond(ctx, screen, camera.near),
                        };
                        seen?.uv * Vec2::new(w as f32, h as f32)
                    }
                    // the 2D view's points have V down
                    None => set.uv_texel(Vec2::new(at.x, 1.0 - at.y) + shift),
                };
                uv.is_finite().then(|| (set.index(x, y), uv))
            })
        })
        .collect()
}

/// Commits a clone stroke: each texel's values from its place in `from`, as `job`'s ground and its earlier strokes show
/// them there before this one.
fn commit_clone(pixels: &mut PixelStore, set: &SetMesh, job: &ReplayJob, step: &ReplayStep, canvas: &StrokeCanvas, from: &HashMap<usize, Vec2>) {
    let id = job.target.id();
    let shown: Vec<(Channel, f32, Shown)> = step
        .values
        .iter()
        .map(|(c, _, o)| {
            let ground = job.ground.iter().find(|(g, _)| g == c).map(|(_, image)| image);
            (*c, *o, Shown { set, kind: c.kind(), values: c.components(), ground, laid: pixels.layers.get(&(id, *c)).cloned() })
        })
        .collect();
    for (c, o, shown) in &shown {
        let read = |x: u32, y: u32| shown.at(*from.get(&set.index(x, y))?);
        commit_layer_texels(pixels, id, set.size(), &[(*c, &read as ChannelTexels)], source(step, canvas, *o));
    }
}

/// One channel as a clone reads it: what a job's strokes laid so far over its ground.
struct Shown<'a> {
    set: &'a SetMesh,
    kind: ChannelKind,
    values: usize,
    ground: Option<&'a TileImage>,
    laid: Option<TileImage>,
}

impl Shown<'_> {
    /// The value and coverage at `place` (texels, a texel's middle at .5), between the texels there that lie on the mesh.
    fn at(&self, place: Vec2) -> Option<([f32; 3], f32)> {
        let (w, h) = self.set.size();
        let corner = place - Vec2::splat(0.5);
        let (low, part) = (corner.floor(), corner - corner.floor());
        // premultiplied
        let (mut value, mut cover, mut weight) = ([0.0f32; 3], 0.0f32, 0.0f32);
        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let share = (if dx == 1 { part.x } else { 1.0 - part.x }) * (if dy == 1 { part.y } else { 1.0 - part.y });
            let (x, y) = (low.x as i64 + dx, low.y as i64 + dy);
            if share <= 0.0 || x < 0 || y < 0 || x >= i64::from(w) || y >= i64::from(h) {
                continue;
            }
            let (x, y) = (x as u32, y as u32);
            if self.set.gbuf.tri.get(self.set.index(x, y)).is_none_or(|t| *t == NO_TRI) {
                continue;
            }
            // a tile never written holds nothing (signed channels' zero is not the stored 0)
            let texel = |image: &TileImage| image.tile(x / texturecraft_texel::TILE, y / texturecraft_texel::TILE).map(|_| image.get(x, y));
            let laid = self.laid.as_ref().and_then(texel);
            let over = laid.map_or(0.0, |t| texturecraft_texel::from_u16(t[self.values]));
            let ground = self.ground.and_then(texel);
            for (i, v) in value.iter_mut().enumerate().take(self.values) {
                let top = laid.map_or(0.0, |t| decode(self.kind, t[i]));
                *v += share * (top + ground.map_or(0.0, |g| decode(self.kind, g[i]) * (1.0 - over)));
            }
            cover += share * if self.ground.is_some() { 1.0 } else { over };
            weight += share;
        }
        (cover > 1e-6 && weight > 0.0).then(|| (value.map(|v| v / cover), cover / weight))
    }
}

/// Lays `job`'s images due before step `k` (`k` the step count: those over every step) over the pixels its earlier steps
/// painted: premultiplied values and coverage, each over what lies below as a stroke lays its coverage.
fn lay_images(pixels: &mut PixelStore, set: &SetMesh, job: &ReplayJob, k: usize) -> Result<(), String> {
    let last = k == job.steps.len();
    for (_, channel, image) in job.laid.iter().filter(|(at, ..)| *at == k || (last && *at > k)) {
        let comps = channel.map_or(1, Channel::components);
        let (w, h) = set.size();
        if (image.width(), image.height(), image.comps()) != (w, h, comps + 1) {
            let size = (image.width(), image.height(), image.comps());
            return Err(format!("pixels laid among the strokes are {}x{}x{}, not {w}x{h}x{}", size.0, size.1, size.2, comps + 1));
        }
        let blank = || TileImage::new(w, h, comps + 1);
        let below = match (job.target, *channel) {
            (ReplayTarget::Mask(id), None) => pixels.masks.entry(id).or_insert_with(blank),
            (ReplayTarget::Content(id), Some(c)) if c.kind() != ChannelKind::Signed => pixels.layers.entry((id, c)).or_insert_with(blank),
            _ => return Err("pixels laid among the strokes do not fit the target".into()),
        };
        let side = texturecraft_texel::TILE;
        for (tx, ty) in image.allocated().collect::<Vec<_>>() {
            for y in ty * side..((ty + 1) * side).min(h) {
                for x in tx * side..((tx + 1) * side).min(w) {
                    let top = image.get(x, y);
                    let cover = u32::from(top[comps]);
                    if cover == 0 {
                        continue;
                    }
                    let mut px = below.get(x, y);
                    for (v, t) in px.iter_mut().zip(top).take(comps + 1) {
                        *v = (u32::from(t) + (u32::from(*v) * (65535 - cover) + 32767) / 65535).min(65535) as u16;
                    }
                    below.set(x, y, &px[..comps + 1]);
                }
            }
        }
    }
    Ok(())
}

/// A step's images and graphs, ready to sample: per channel with its opacity (content), or the mask's grey.
#[derive(Default)]
struct Sources {
    channels: Vec<(Channel, Arc<ReplayTexels>, f32)>,
    mask: Option<Arc<ReplayTexels>>,
}

impl Sources {
    /// `step`'s sources; an error for one that did not render.
    fn of(step: &ReplayStep) -> Result<Sources, String> {
        let ready = |s: &ReplaySource| match s {
            ReplaySource::Texels(t) => Ok(t.clone()),
            ReplaySource::Failed(why) => Err(why.clone()),
            ReplaySource::Graph(g) => Err(format!("brush source \"{}\" was not rendered", g.graph.name)),
        };
        let mut out = Sources { mask: step.mask_source.as_ref().map(ready).transpose()?, ..Sources::default() };
        for (c, s, o) in &step.sources {
            out.channels.push((*c, ready(s)?, *o));
        }
        Ok(out)
    }

    fn is_empty(&self) -> bool {
        self.channels.is_empty() && self.mask.is_none()
    }

    /// Whether a source is a material with its own coverage output: a stamp the reference app lays in each dab's
    /// square, transparent where that output is (a zipper's tape at opacity 0 paints nothing; measured on one project).
    fn stamps(&self) -> bool {
        self.each().any(|(_, t)| t.covers())
    }

    /// Every source as what it is read, the mask's first: a source's number is its place here.
    fn each(&self) -> impl Iterator<Item = (ChannelKind, &ReplayTexels)> {
        let channels = self.channels.iter().map(|(c, t, _)| (c.kind(), &**t));
        self.mask.iter().map(|t| (ChannelKind::Scalar, &**t)).chain(channels)
    }
}

/// Where a stroke's texels read the step's sources.
enum Reading<'a> {
    /// At a place of the source's own image by texel index (the place on a path's band, 0..1 rows down); texels without
    /// one read it texel for texel.
    Places(HashMap<usize, Place>),
    /// In the squares of the dabs, laid over one another.
    Stamped(Stamped),
    /// Projection painting on content: where the texel lies on the stroke's view, through the matrix to the image's
    /// place (y up); nothing outside the image or behind the camera.
    View(OnView<'a>, &'a StrokeCanvas, Mat3),
}

impl Reading<'_> {
    /// The step's `source`, number `k` of them ([`Sources::each`]), at texel `(x, y)` as a channel of `kind` holds it,
    /// with its coverage factor.
    fn read(&self, set: &SetMesh, (k, source): (usize, &ReplayTexels), kind: ChannelKind, x: u32, y: u32) -> Option<([f32; 3], f32)> {
        match self {
            Reading::Stamped(stamped) => stamped.at(k, x, y),
            Reading::Places(places) => match places.get(&set.index(x, y)) {
                Some(at) => source.at_uv(kind, at.uv, at.footprint),
                None => {
                    let (x, y, size) = set.tile_texel(x, y);
                    source.at_texel(kind, x, y, size)
                }
            },
            Reading::View(on, canvas, to_image) => {
                let ndc = on.at(canvas, x, y)?;
                let p = *to_image * Vec3::new(ndc.x, ndc.y, 1.0);
                // the image's rows run down
                let uv = [p.x, 1.0 - p.y];
                uv.iter().all(|v| (0.0..=1.0).contains(v)).then(|| source.at_uv(kind, uv, 0.0)).flatten()
            }
        }
    }
}

/// A texel's place in a source's own image (0..1, rows down) and its size there: how far the place moves from the texel
/// to the next (0: not known, read unfiltered).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Place {
    uv: [f32; 2],
    footprint: f32,
    /// The directions on the texture (u, v up; unit length) of the image's right and up there; `None` on a path's band
    /// and where the place does not move
    axes: Option<[[f32; 2]; 2]>,
}

/// A packed tangent normal read from an image laid with `axes` ([`Place::axes`]), in the texture's own directions: it
/// turns with the dab and mirrors on a mirrored island (measured on a public project's stamped hair and fur: the stored
/// normals follow the dab's angle and correlate 0.24 to 0.46 with the turned material, 0 with the unturned one).
fn turned_normal([r, g, b]: [f32; 3], [right, up]: [[f32; 2]; 2]) -> [f32; 3] {
    let (x, y) = (r - 0.5, g - 0.5);
    let along = |i: usize| (0.5 + x * right[i] + y * up[i]).clamp(0.0, 1.0);
    [along(0), along(1), b]
}

/// [`Place::axes`] from how the place `[u, v]` (rows down) changes a texel to the right and a texel up the texture.
fn axes_of(right: [f32; 2], up: [f32; 2]) -> Option<[[f32; 2]; 2]> {
    let unit = |x: f32, y: f32| {
        let length = x.hypot(y);
        (length.is_finite() && length > 1e-12).then_some([x / length, y / length])
    };
    Some([unit(right[0], up[0])?, unit(-right[1], -up[1])?])
}

/// Dabs in the order they are laid.
enum Dabs {
    /// On the mesh, seen from the eye as in [`raster_ctx`].
    Mesh(Vec<Stamp>, Option<Vec3>),
    Texture(Vec<UvStamp>),
}

/// A texel a dab paints: how strongly, and its place in the dab's square.
struct Reached {
    texel: (u32, u32),
    alpha: f32,
    place: Place,
}

/// The texels dab `d` of `ctx` paints: `0.5 + offset·x / 2r` along the tip's columns, `0.5 + offset·y / 2r` down its
/// rows (measured replay rule). Each texel's size in the square is how far the place moves to its neighbours in the dab
/// (the nearer of the two along each axis, the larger axis): a material stamped into a dab a few texels wide is read
/// prefiltered, as a GPU reads a minified texture, not point-sampled into noise.
fn dab_texels(ctx: &RasterCtx, d: &Stamp) -> Vec<Reached> {
    if d.radius.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Vec::new();
    }
    let mut dab: HashMap<(u32, u32), [f32; 2]> = HashMap::new();
    let mut painted = Vec::new();
    for (x, y, (alpha, place)) in placed_footprint(ctx, d) {
        let off = ctx.reach.read_at(d, place);
        let uv = [0.5 + off.dot(d.tangent) / (2.0 * d.radius), 0.5 - off.dot(d.bitangent) / (2.0 * d.radius)];
        dab.insert((x, y), uv);
        if alpha > 0.0 && uv.iter().all(|v| (0.0..=1.0).contains(v)) {
            painted.push(((x, y), alpha, uv));
        }
    }
    let texel = |((x, y), alpha, [u, v]): ((u32, u32), f32, [f32; 2])| {
        let at = |dx: i64, dy: i64| dab.get(&(u32::try_from(i64::from(x) + dx).ok()?, u32::try_from(i64::from(y) + dy).ok()?)).copied();
        let step = |dx: i64, dy: i64| at(dx, dy).map(|[nu, nv]| (nu - u).hypot(nv - v));
        let axis = |a: Option<f32>, b: Option<f32>| match (a, b) {
            (Some(a), Some(b)) => a.min(b),
            (a, b) => a.or(b).unwrap_or(0.0),
        };
        let size = axis(step(1, 0), step(-1, 0)).max(axis(step(0, 1), step(0, -1)));
        // between the texels on both sides in the same dab, or this one and the only one there
        let change = |dx: i64, dy: i64| {
            let (ahead, behind) = (at(dx, dy), at(-dx, -dy));
            let ([au, av], [bu, bv]) = (ahead.unwrap_or([u, v]), behind.unwrap_or([u, v]));
            [au - bu, av - bv]
        };
        let axes = axes_of(change(1, 0), change(0, -1));
        Reached { texel: (x, y), alpha, place: Place { uv: [u, v], footprint: if size.is_finite() { size } else { 0.0 }, axes } }
    };
    painted.into_iter().map(texel).collect()
}

/// The texels a texture-space dab of `shape` paints, as [`dab_texels`] gives them for one on the mesh.
fn uv_dab_texels(set: &SetMesh, shape: Shape, d: &UvStamp) -> Vec<Reached> {
    let radius = d.radius * set.width as f32;
    let (cx, cy) = (d.center.x * set.width as f32, d.center.y * set.height as f32);
    let (sin, cos) = d.angle.to_radians().sin_cos();
    let texel = |(x, y, alpha): (u32, u32, f32)| {
        // y up, against the rows
        let (dx, dy) = (x as f32 + 0.5 - cx, cy - y as f32 - 0.5);
        let uv = [0.5 + (dx * cos + dy * sin) / (2.0 * radius), 0.5 - (dy * cos - dx * sin) / (2.0 * radius)];
        let place = Place { uv, footprint: 0.5 / radius, axes: Some([[cos, sin], [-sin, cos]]) };
        uv.iter().all(|v| (0.0..=1.0).contains(v)).then_some(Reached { texel: (x, y), alpha, place })
    };
    footprint_uv_unclipped(&set.gbuf, shape, d).into_iter().filter_map(texel).collect()
}

/// A step's sources as a stroke's dabs lay them: each dab's square over those before it, as far as the source covers it
/// there. Measured on one project's zipper, whose dabs lie ten to their width: a tooth stays where the later dabs'
/// squares are transparent.
struct Stamped {
    /// Per tile of the canvas, for each of its texels what the dabs leave of the ground, then for each source what it
    /// leaves of it and the premultiplied value; `None`: no dab reaches the tile.
    tiles: Vec<Option<Vec<f32>>>,
    across: u32,
    /// Numbers per texel.
    stride: usize,
}

/// Dabs whose texels are found at once.
const DABS_AT_ONCE: usize = 32;

/// What is left of the ground below which the dabs further down do not show.
const HIDDEN: f32 = 1.0 / 65536.0;

impl Stamped {
    /// `sources` as `dabs` of the stroke with `seed` (none: a path) lay them, each limited by the canvas's `limit`.
    fn of(set: &SetMesh, brush: &ReplayBrush, tip: &Tip, seed: Option<u32>, dabs: &[Dabs], sources: &Sources, limit: Option<&(TileImage, bool)>) -> Stamped {
        let side = texturecraft_texel::TILE;
        let (width, height) = set.size();
        let sources: Vec<(ChannelKind, &ReplayTexels, usize)> =
            sources.each().map(|(kind, texels)| (kind, texels, seed.map_or(0, |seed| cycle_start(seed, texels.drawn_from())))).collect();
        let across = width.div_ceil(side);
        let mut out = Stamped { tiles: vec![None; (across * height.div_ceil(side)) as usize], across, stride: 1 + 4 * sources.len() };
        let start = seed.map_or(0, |seed| tip.start(seed));
        // from the last dab down, until nothing shows through
        let all: Vec<(&Dabs, usize)> = dabs.iter().flat_map(|batch| (0..batch.len()).map(move |i| (batch, i))).rev().collect();
        for some in all.chunks(DABS_AT_ONCE) {
            let found: Vec<(u32, Vec<Reached>)> = some.par_iter().filter_map(|(batch, i)| batch.texels(set, brush, tip, start, *i)).collect();
            let mut by_tile: BTreeMap<usize, Vec<(u32, Reached)>> = BTreeMap::new();
            for (dab, texels) in found {
                for t in texels {
                    by_tile.entry(((t.texel.1 / side) * across + t.texel.0 / side) as usize).or_default().push((dab, t));
                }
            }
            let stride = out.stride;
            let laid: Vec<(usize, Vec<f32>)> = by_tile
                .into_iter()
                .map(|(tile, texels)| (tile, texels, out.tiles.get_mut(tile).and_then(Option::take)))
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|(tile, texels, held)| {
                    let mut held = held.unwrap_or_else(|| {
                        (0..(side * side) as usize).flat_map(|_| (0..stride).map(|i| if i % 4 == 1 || i == 0 { 1.0 } else { 0.0 })).collect()
                    });
                    for (dab, Reached { texel: (x, y), alpha, place }) in texels {
                        let alpha = match limit {
                            None => alpha,
                            Some((mask, inverted)) => {
                                let through = texturecraft_texel::from_u16(mask.get(x, y)[0]);
                                alpha * if *inverted { 1.0 - through } else { through }
                            }
                        };
                        let at = ((y % side * side + x % side) as usize) * stride;
                        let Some((left, laid)) = held.get_mut(at..at + stride).and_then(|t| t.split_first_mut()) else { continue };
                        *left *= 1.0 - alpha;
                        for ((kind, source, start), laid) in sources.iter().zip(laid.as_chunks_mut::<4>().0) {
                            let [left, value @ ..] = laid;
                            if *left <= HIDDEN || alpha <= 0.0 {
                                continue;
                            }
                            let Some((v, cover)) = source.in_dab(*kind, place.uv, place.footprint, (dab as usize).wrapping_add(*start)) else { continue };
                            let v = place.axes.filter(|_| *kind == ChannelKind::NormalMap).map_or(v, |axes| turned_normal(v, axes));
                            let share = *left * alpha * cover;
                            value.iter_mut().zip(v).for_each(|(value, v)| *value += share * v);
                            *left *= 1.0 - alpha * cover;
                        }
                    }
                    (tile, held)
                })
                .collect();
            for (tile, held) in laid {
                if let Some(slot) = out.tiles.get_mut(tile) {
                    *slot = Some(held);
                }
            }
        }
        out
    }

    /// Source `k` at texel `(x, y)`: its value, and how much of what the dabs cover there it covers.
    fn at(&self, k: usize, x: u32, y: u32) -> Option<([f32; 3], f32)> {
        let side = texturecraft_texel::TILE;
        let tile = self.tiles.get(((y / side) * self.across + x / side) as usize)?.as_ref()?;
        let texel = tile.get(((y % side * side + x % side) as usize) * self.stride..)?;
        let covered = 1.0 - texel.first()?;
        let [left, r, g, b] = *texel.get(1 + 4 * k..)?.first_chunk()?;
        let cover = 1.0 - left;
        (cover > 1e-6 && covered > 0.0).then(|| ([r, g, b].map(|v| v / cover), (cover / covered).min(1.0)))
    }
}

impl Dabs {
    fn len(&self) -> usize {
        match self {
            Dabs::Mesh(dabs, _) => dabs.len(),
            Dabs::Texture(dabs) => dabs.len(),
        }
    }

    /// Dab `i`'s number in its stroke and the texels it paints with its stamp of the tip's cycle.
    fn texels(&self, set: &SetMesh, brush: &ReplayBrush, tip: &Tip, start: usize, i: usize) -> Option<(u32, Vec<Reached>)> {
        Some(match self {
            Dabs::Mesh(dabs, eye) => {
                let d = dabs.get(i)?;
                (d.seed, dab_texels(&raster_ctx(set, brush, *eye, tip.shape_of(d.seed, start)), d))
            }
            Dabs::Texture(dabs) => {
                let d = dabs.get(i)?;
                (d.seed, uv_dab_texels(set, tip.shape_of(d.seed, start), d))
            }
        })
    }
}

/// A laid stroke as a commit source with the step's opacity times `opacity`.
fn source<'a>(step: &ReplayStep, canvas: &'a StrokeCanvas, opacity: f32) -> CommitSource<'a> {
    CommitSource {
        alpha: &canvas.alpha,
        tiles: &canvas.dirty,
        opacity: (step.opacity * opacity).clamp(0.0, 1.0),
        erase: step.mode == PaintMode::Erase,
        per_texel: None,
        carried: None,
        carried_alpha: None,
        carried_mask: None,
    }
}

/// A channel's value and coverage factor read at a texel.
type TexelRead<'a> = dyn Fn(u32, u32) -> Option<([f32; 3], f32)> + Sync + 'a;

/// Commits one stroke's coverage into the target with the step's values and opacity, its sources read as `places` says.
fn commit(pixels: &mut PixelStore, set: &SetMesh, target: ReplayTarget, step: &ReplayStep, canvas: &StrokeCanvas, sources: &Sources, places: &Reading) {
    let source = |opacity: f32| source(step, canvas, opacity);
    match target {
        ReplayTarget::Mask(id) => match &sources.mask {
            Some(m) => {
                let grey = |x: u32, y: u32| places.read(set, (0, m), ChannelKind::Scalar, x, y).map(|(v, a)| (v[0], a));
                commit_mask_texels(pixels, id, set.size(), &grey, source(1.0));
            }
            None => commit_mask(pixels, id, set.size(), &MaskGray::Value(step.mask_value), source(1.0), &mut Staging::default()),
        },
        ReplayTarget::Content(id) => {
            // channels with their own opacity commit apart
            let mut groups: Vec<(f32, BTreeMap<Channel, [f32; 3]>)> = Vec::new();
            for (c, v, o) in &step.values {
                match groups.iter_mut().find(|(g, _)| (*g - *o).abs() < 1e-6) {
                    Some((_, values)) => {
                        values.insert(*c, *v);
                    }
                    None => groups.push((*o, BTreeMap::from([(*c, *v)]))),
                }
            }
            for (o, values) in groups {
                commit_layer(pixels, id, set.size(), &values, source(o), &mut Staging::default());
            }
            if sources.channels.is_empty() {
                return;
            }
            let reads: Vec<(Channel, f32, Box<TexelRead>)> = sources
                .channels
                .iter()
                .zip(usize::from(sources.mask.is_some())..)
                .map(|((c, texels, o), k)| {
                    let (kind, texels) = (c.kind(), texels.as_ref());
                    let read: Box<TexelRead> = Box::new(move |x, y| places.read(set, (k, texels), kind, x, y));
                    (*c, *o, read)
                })
                .collect();
            let mut opacities: Vec<f32> = Vec::new();
            for (_, o, _) in &reads {
                if !opacities.iter().any(|g| (g - o).abs() < 1e-6) {
                    opacities.push(*o);
                }
            }
            for o in opacities {
                let channels: Vec<(Channel, ChannelTexels)> =
                    reads.iter().filter(|(_, g, _)| (g - o).abs() < 1e-6).map(|(c, _, f)| (*c, f.as_ref() as ChannelTexels)).collect();
                commit_layer_texels(pixels, id, set.size(), &channels, source(o));
            }
        }
    }
}

/// Lays one stroke's dabs into `canvas`, those of `pens` in the 3D view.
fn lay_stroke(set: &SetMesh, step: &ReplayStep, tip: &Tip, stroke: &ReplayStroke, pens: Pens, canvas: &mut StrokeCanvas) {
    if let Some(p) = &step.particles {
        return particles::lay(set, &step.brush, tip, p, stroke, canvas);
    }
    match &stroke.space {
        StrokeSpace::Mesh { view, projection } => {
            if let Some(camera) = ViewCamera::new(view, projection, set.center, set.radius) {
                lay_mesh_stroke(set, &step.brush, tip, stroke, &camera, pens, canvas);
            }
        }
        StrokeSpace::Uv => lay_uv_stroke(set, &step.brush, tip, stroke, canvas),
    }
}

/// The fade by the turn from the dab's normal the brush's culling asks for (measured): a smoothstep 0.5 wide in the
/// cosine around the culling angle's; without culling every surface in reach.
fn facing(brush: &ReplayBrush) -> Facing {
    match brush.culling {
        Some(share) => {
            let limit = (share.clamp(0.0, 1.0) * std::f32::consts::PI).cos();
            Facing::Fade { full: limit + CULLING_HALF_WIDTH, none: limit - CULLING_HALF_WIDTH }
        }
        None => Facing::Any,
    }
}

/// TextureCraft's brush settings for `brush`: the file's jitter ranges mapped onto TextureCraft's (size `1 − J·u`
/// becomes a radius scaled by `1 − J/2` with TextureCraft's symmetric jitter `±(J/2)/(1 − J/2)`, the same draw for
/// draw; rotation in turns of a half turn; position in radii); pen pressure on size and flow; the rotation turned
/// counter-clockwise as TextureCraft's angle is.
pub(crate) fn settings(brush: &ReplayBrush, lazy_pixels: f32) -> (BrushSettings, f32) {
    let size_scale = 1.0 - brush.size_jitter * 0.5;
    let settings = BrushSettings {
        min_size: brush.size_pressure.unwrap_or(1.0),
        min_flow: brush.flow_pressure.unwrap_or(1.0),
        flow: brush.flow,
        opacity: 1.0,
        spacing: brush.spacing,
        hardness: 0.5,
        angle: -brush.rotation.to_degrees(),
        follow_path: brush.follow,
        alignment: match brush.alignment {
            TipAlignment::Camera => Alignment::Camera,
            TipAlignment::Tangent | TipAlignment::Uv => Alignment::Tangent,
        },
        lazy: lazy_pixels,
        jitter_size: if size_scale > 0.0 { brush.size_jitter * 0.5 / size_scale } else { 0.0 },
        jitter_angle: brush.rotation_jitter / std::f32::consts::PI,
        jitter_flow: brush.flow_jitter,
        jitter_position: brush.position_jitter * 2.0,
        backface_culling: false,
        ..BrushSettings::default()
    };
    (settings, size_scale.max(0.0))
}

/// How far behind the scene centre, in scene radii, an orthographic view's orbit camera sits.
const ORTHO_BACK: f32 = 3.0;

/// A recorded 3D-view camera as an orbit camera with the place of its points on the orbit camera's view.
struct ViewCamera {
    orbit: OrbitCamera,
    /// Where the recorded camera starts to see ([`texturecraft_paint::pick_beyond`]).
    near: Option<f32>,
    viewport: Vec2,
    aspect: f32,
    /// The recorded camera's roll from the orbit camera's up (sine, cosine).
    roll: (f32, f32),
    /// The projection's off-centre shift in normalised device coordinates.
    shift: Vec2,
}

impl ViewCamera {
    /// `None` for matrices that are no camera.
    fn new(view: &[f32; 16], projection: &[f32; 16], center: Vec3, radius: f32) -> Option<ViewCamera> {
        if !view.iter().chain(projection.iter()).all(|v| v.is_finite()) {
            return None;
        }
        let v = Mat4::from_cols_array(view);
        let p = Mat4::from_cols_array(projection);
        if v.determinant().abs() < 1e-12 {
            return None;
        }
        let inv = v.inverse();
        let eye = inv.transform_point3(Vec3::ZERO);
        let forward = inv.transform_vector3(Vec3::NEG_Z).try_normalize()?;
        let up = inv.transform_vector3(Vec3::Y).try_normalize()?;
        let (m00, m11) = (p.x_axis.x, p.y_axis.y);
        if m00.is_nan() || m11.is_nan() || m00 <= 1e-9 || m11 <= 1e-9 {
            return None;
        }
        let aspect = m11 / m00;
        let ortho = p.w_axis.w.abs() > 0.5 && p.z_axis.w.abs() < 0.5;
        let depth = (center - eye).dot(forward);
        // an orthographic view sees the same wherever its eye sits on the view axis, and the recorded eye may sit inside
        // or in front of the mesh (its depth range reaches behind the eye): the orbit camera looks from behind the
        // whole scene, at the scene centre's depth, so every surface on the view lies in front of it
        let (eye, distance) = match ortho {
            true if depth.is_finite() => (eye + forward * (depth - ORTHO_BACK * radius), ORTHO_BACK * radius),
            _ => (eye, depth.max(radius * 0.05).max(1e-4)),
        };
        if !distance.is_finite() || distance <= 0.0 {
            return None;
        }
        let (fov, shift) = match ortho {
            true => ((2.0 * (1.0 / m11 / distance).atan()).to_degrees(), Vec2::new(-p.w_axis.x, -p.w_axis.y)),
            false => ((2.0 * (1.0 / m11).atan()).to_degrees(), Vec2::new(p.z_axis.x, p.z_axis.y)),
        };
        if !fov.is_finite() || fov <= 0.0 || !aspect.is_finite() {
            return None;
        }
        let back = -forward;
        let limit = MAX_PITCH_DEGREES.to_radians();
        let pitch = back.y.clamp(-1.0, 1.0).asin().clamp(-limit, limit);
        let yaw = back.x.atan2(back.z);
        let orbit = OrbitCamera {
            target: eye + forward * distance,
            yaw,
            pitch,
            distance,
            fov,
            scene_radius: radius,
            ortho,
            free: false,
            orient: OrbitCamera::orientation_from_angles(yaw, pitch),
        };
        let near = if ortho { None } else { recorded_near(&p) };
        let f0 = orbit.forward();
        let right0 = f0.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X);
        let up0 = right0.cross(f0);
        let roll = (-up.dot(right0), up.dot(up0));
        Some(ViewCamera { orbit, near, viewport: Vec2::new(VIEWPORT_HEIGHT * aspect, VIEWPORT_HEIGHT), aspect, roll, shift })
    }

    /// Where the view's rays come from; `None` for one without perspective.
    fn eye(&self) -> Option<Vec3> {
        (!self.orbit.ortho).then(|| self.orbit.eye())
    }

    /// The height the view spans, in the mesh's units, at the orbit camera's distance.
    fn view_height(&self) -> f32 {
        2.0 * self.orbit.distance * (self.orbit.fov.to_radians() * 0.5).tan()
    }

    /// The recorded view's right: the orbit camera's turned by the roll.
    fn right(&self) -> Vec3 {
        let forward = self.orbit.forward();
        let right = forward.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X);
        let (s, c) = self.roll;
        right * c + right.cross(forward) * s
    }

    /// The pixel on the orbit camera's view of a recorded point (normalised device coordinates).
    fn screen(&self, ndc: [f32; 2]) -> Vec2 {
        let (x, y) = (ndc[0] + self.shift.x, ndc[1] + self.shift.y);
        let (s, c) = self.roll;
        let (a, b) = (x * self.aspect, y);
        let (x0, y0) = ((a * c - b * s) / self.aspect, a * s + b * c);
        Vec2::new((x0 * 0.5 + 0.5) * self.viewport.x, (0.5 - y0 * 0.5) * self.viewport.y)
    }
}

/// A perspective projection's near plane (OpenGL depth, −1 … 1): the pen picks what lies beyond it (measured on one
/// project: over a surface 0.017 from the eye, inside the orbit camera's own near plane of 0.01 of the scene's radius but
/// beyond the recorded 0.0104, the pen reached through to a mouth decal behind it; the reference has none of that
/// paint, and the error of its colour drops with the recorded plane). `None` for a projection with no plane in front of
/// the eye.
fn recorded_near(projection: &Mat4) -> Option<f32> {
    let near = projection.w_axis.z / (projection.z_axis.z - 1.0);
    (near.is_finite() && near > 0.0).then_some(near)
}

/// What the stroke's seed drives: TextureCraft's brush draws the jitter from it as the file's app does.
fn seeded(brush: &ReplayBrush, stroke: &ReplayStroke) -> SeededJitter {
    SeededJitter { seed: stroke.seed, both_axes: brush.position_both, normal: brush.position_normal }
}

/// How far off a dab's plane a surface still counts as on it, in texels of the file's own resolution (measured: over one
/// layer with one tip in three sizes the smallest reached 1.2 radii deep, the largest 0.9; 0.65 to 0.8 fit a project of
/// 1024 texels a side and one of 2048 best, and one of 4096 gains by it too). The same for a tip facing the camera
/// (measured on six sets: seven of the thirteen channels it changes gain by 2 to 26 %, the others of over a thousand
/// texels lose 0.6 % at most).
const REACH_SLACK: f32 = 0.75;

/// The rasteriser's view of the set for `shape`: every surface in a dab's round reach (measured: a surface lying off
/// the dab's plane fades out; a tip facing the camera is thrown on it from the `eye`), faded as the brush culls. Without
/// an `eye` (a view without perspective, the 2D view, a path) such a tip is laid along the dab's normal.
fn raster_ctx<'a>(set: &'a SetMesh, brush: &ReplayBrush, eye: Option<Vec3>, shape: Shape<'a>) -> RasterCtx<'a> {
    let slack = REACH_SLACK * set.texel;
    RasterCtx {
        mesh: &set.mesh,
        bvh: &set.bvh,
        gbuf: &set.gbuf,
        material: set.material,
        depth: None,
        eye: eye.unwrap_or(set.center),
        backface_culling: false,
        angle_fade: (90.0, 90.0),
        shape,
        facing: facing(brush),
        reach: if brush.alignment == TipAlignment::Camera { Reach::Fading { eye, slack } } else { Reach::Round { slack } },
    }
}

/// Lays mesh-space `dabs` into `canvas`, each with its stamp of the tip's cycle.
fn lay_dabs(set: &SetMesh, brush: &ReplayBrush, tip: &Tip, start: usize, eye: Option<Vec3>, dabs: &[Stamp], canvas: &mut StrokeCanvas) {
    for (shape, group) in tip.by_stamp(dabs, start, |d| d.seed) {
        rasterize(canvas, &raster_ctx(set, brush, eye, shape), &group);
    }
}

/// A 3D-view stroke laid as [`lay_mesh_stroke`] lays it, and its dabs; a 2D-view stroke likewise when its tip lies on
/// the mesh ([`lies_on_mesh`]). `None` for any other 2D-view stroke and without a camera: nothing laid.
fn lay_stamped_stroke(set: &SetMesh, brush: &ReplayBrush, tip: &Tip, stroke: &ReplayStroke, canvas: &mut StrokeCanvas) -> Option<Vec<Dabs>> {
    let StrokeSpace::Mesh { view, projection } = &stroke.space else {
        return lies_on_mesh(brush).then(|| vec![Dabs::Mesh(lay_uv_stroke_on_mesh(set, brush, tip, stroke, canvas), None)]);
    };
    let camera = ViewCamera::new(view, projection, set.center, set.radius)?;
    if brush.alignment == TipAlignment::Uv {
        let dabs = on_texture(set, brush, tip, stroke, &camera);
        return Some(vec![Dabs::Texture(lay_uv_dabs(set, tip, stroke, dabs, canvas))]);
    }
    let start = tip.start(stroke.seed);
    let mut laid = Vec::new();
    mesh_dabs(set, brush, tip, stroke, &camera, Pens::All, |dabs, eye| {
        lay_dabs(set, brush, tip, start, eye, dabs, canvas);
        laid.push(Dabs::Mesh(dabs.to_vec(), eye));
    });
    Some(laid)
}

/// A 3D-view stroke through TextureCraft's [`Stroke`], fed point by point, dabs laid batch by batch; those of a tip
/// aligned to the texture's axes on the texture.
fn lay_mesh_stroke(set: &SetMesh, brush: &ReplayBrush, tip: &Tip, stroke: &ReplayStroke, camera: &ViewCamera, pens: Pens, canvas: &mut StrokeCanvas) {
    if brush.alignment == TipAlignment::Uv {
        lay_uv_dabs(set, tip, stroke, on_texture(set, brush, tip, stroke, camera), canvas);
        return;
    }
    let start = tip.start(stroke.seed);
    mesh_dabs(set, brush, tip, stroke, camera, pens, |dabs, eye| lay_dabs(set, brush, tip, start, eye, dabs, canvas));
}

/// A 3D-view stroke's dabs through TextureCraft's [`Stroke`], fed point by point, handed to `lay` in order batch by
/// batch with the eye they are seen from ([`ViewCamera::eye`]): the dabs of `pens`, each batch's symmetry copies after
/// its originals, seen from the eye moved with them. A stroke that never moves lays nothing when its tip follows the
/// path: there is no way to follow (measured: a zipper stamp clicked once with its symmetry copy leaves nothing in the
/// reference's result, on one project).
fn mesh_dabs(
    set: &SetMesh,
    brush: &ReplayBrush,
    tip: &Tip,
    stroke: &ReplayStroke,
    camera: &ViewCamera,
    pens: Pens,
    mut lay: impl FnMut(&[Stamp], Option<Vec3>),
) {
    if brush.follow && stroke.points.windows(2).all(|w| w[0].position == w[1].position) {
        return;
    }
    let (mut settings, size_scale) = settings(brush, stroke.lazy * VIEWPORT_HEIGHT);
    settings.hardness = tip.hardness;
    settings.alpha = tip.alpha;
    // a size on the view: a share of the view's height where the dab lies, which grows with its distance from the eye
    // in a perspective view
    let ctx = set.pick_ctx(camera);
    let radius = match brush.size_space {
        SizeSpace::Viewport => {
            settings.screen_space = !camera.orbit.ortho;
            brush.radius * camera.view_height()
        }
        // a size on the texture: UVs of the tile, at the density of the triangle where the stroke starts (measured on
        // one project's irises, whose triangles hold far more UV than the set's average: at its density their gradients'
        // strokes ran some three texels (at 512) too wide)
        SizeSpace::Texture => stroke
            .points
            .iter()
            .find_map(|p| texturecraft_paint::pick_beyond(&ctx, camera.screen(p.position), camera.near))
            .and_then(|hit| set.world_per_uv_at(&hit))
            .map_or_else(|| set.mesh_radius(brush), |w| brush.radius * w),
        _ => set.mesh_radius(brush),
    };
    let mut pen = Stroke::new(&settings, &set.mesh).seeded(seeded(brush, stroke)).level_with(camera.right()).stepped_on_view().seeing_beyond(camera.near);
    pen.radius = radius * size_scale;
    // a copy's pen goes over the mesh on its own
    let (recorded, copies) = match pens {
        Pens::Recorded => (true, Vec::new()),
        Pens::All => (true, symmetry(stroke)),
        Pens::Moved(by) => (false, vec![by]),
    };
    let mut copies: Vec<(Mat4, Stroke)> = copies.into_iter().filter_map(|m| Some((m, pen.clone().moved_by(m)?))).collect();
    let mut laid = 0usize;
    for points in stroke.points.chunks(POINTS_PER_BATCH) {
        let walk = |pen: &mut Stroke| -> Vec<Stamp> {
            let dabs = points.iter().flat_map(|p| pen.add(&ctx, camera.screen(p.position), p.pressure)).collect();
            pen.stamps.clear();
            dabs
        };
        let eye = camera.eye();
        if recorded {
            let dabs = walk(&mut pen);
            laid = laid.saturating_add(dabs.len());
            lay(&dabs, eye);
        }
        for (m, pen) in &mut copies {
            let dabs: Vec<Stamp> = walk(pen).iter().filter_map(|d| copied(d, m)).collect();
            laid = laid.saturating_add(dabs.len());
            lay(&dabs, eye.map(|eye| m.project_point3(eye)));
        }
        if laid > MAX_DABS {
            break;
        }
    }
}

/// The dabs of a 3D-view stroke whose tip is aligned to the texture's axes, flat on the texture as a 2D-view stroke's:
/// each at the UV of the surface under it, as wide in texels as its size at the density of the triangle there, its
/// turn counted from the texture's u (measured on one project's two sets, 1700 strokes: laid on the mesh and read in
/// the view's directions, the hair a brush stamps ran across the reference's and onto islands it leaves bare; the
/// errors of the one's height went from 0.97 to 0.56 levels, of the other's colour from 2.36 to 0.33, and the set's
/// average density or a size 5 % off matched worse). Without symmetry copies.
fn on_texture(set: &SetMesh, brush: &ReplayBrush, tip: &Tip, stroke: &ReplayStroke, camera: &ViewCamera) -> Vec<UvStamp> {
    let (right, forward) = (camera.right(), camera.orbit.forward());
    let mut out = Vec::new();
    mesh_dabs(set, brush, tip, stroke, camera, Pens::Recorded, |dabs, _| {
        out.extend(dabs.iter().filter_map(|d| {
            let hit = set.bvh.nearest(d.center, d.radius.max(set.world_per_texel), &|_| true)?;
            let radius = d.radius / set.world_per_texel_on(hit.tri as usize)?;
            let angle = if brush.follow {
                // along the path as it runs on the texture
                uv_angle(set, &hit, d.tangent)?
            } else {
                // the turn from the level tip on the dab's plane, whose x is the view's right there
                let level = (right - d.normal * d.normal.dot(right)).try_normalize()?;
                let level = if d.normal.cross(level).dot(right.cross(forward)) < 0.0 { -level } else { level };
                level.cross(d.tangent).dot(d.normal).atan2(level.dot(d.tangent)).to_degrees()
            };
            let (center, radius) = (uv_of(set, &hit)?, radius / set.width as f32);
            Some(UvStamp { clip: None, center, radius, angle, flow: d.flow, hardness: d.hardness, seed: d.seed, source: None })
        }));
    });
    out
}

/// The symmetry copies' matrices of a stroke: the recorded step applied once, twice, … `copies` times.
fn symmetry(stroke: &ReplayStroke) -> Vec<Mat4> {
    copy_matrices(stroke.copies, &stroke.copy_matrix)
}

/// `step` applied once, twice, … `copies` times.
fn copy_matrices(copies: u32, step: &[f32; 16]) -> Vec<Mat4> {
    let step = Mat4::from_cols_array(step);
    if copies == 0 || !step.is_finite() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut power = step;
    for _ in 0..copies {
        out.push(power);
        power = step * power;
    }
    out
}

/// A dab moved by a symmetry matrix: its centre as a point, its axes as directions.
fn copied(d: &Stamp, m: &Mat4) -> Option<Stamp> {
    let center = m.project_point3(d.center);
    let normal = m.transform_vector3(d.normal).try_normalize()?;
    let tangent = m.transform_vector3(d.tangent).try_normalize()?;
    let bitangent = m.transform_vector3(d.bitangent).try_normalize()?;
    center.is_finite().then_some(Stamp { center, normal, tangent, bitangent, ..*d })
}

/// The lazy mouse on a path: the brush stays put until the string of `length` is taut.
fn trail(points: &[(Vec2, f32)], length: f32) -> Vec<(Vec2, f32)> {
    if length.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return points.to_vec();
    }
    let mut out = Vec::with_capacity(points.len());
    let Some(&(mut brush, p0)) = points.first() else { return out };
    out.push((brush, p0));
    for &(p, pressure) in points.iter().skip(1) {
        let d = p - brush;
        let l = d.length();
        if l > length {
            brush += d * ((l - length) / l);
        }
        out.push((brush, pressure));
    }
    out
}

/// A 2D-view stroke: dabs walked along the path in the view's UVs at the texels of the tile it starts on, each step
/// `spacing × 2R` (measured; `R` the dab's radius after pressure and jitter), a fixed share of the texture while the
/// path is off the islands. Every spot draws its jitter from the stroke's seed, on the islands or not (measured); a
/// dab off them is laid when it reaches one, and any dab paints past their borders too. Symmetry copies are 2D-view
/// dabs where the dabs' places on the mesh move to ([`uv_copy`]).
fn lay_uv_stroke(set: &SetMesh, brush: &ReplayBrush, tip: &Tip, stroke: &ReplayStroke, canvas: &mut StrokeCanvas) {
    if lies_on_mesh(brush) {
        lay_uv_stroke_on_mesh(set, brush, tip, stroke, canvas);
        return;
    }
    lay_uv_dabs(set, tip, stroke, uv_dabs(set, brush, tip, stroke), canvas);
}

/// Whether a 2D-view stroke's dabs are laid on the mesh: the tip not aligned to the texture's axes, whatever its size
/// is measured in.
fn lies_on_mesh(brush: &ReplayBrush) -> bool {
    brush.alignment != TipAlignment::Uv
}

/// Lays a 2D-view stroke whose tip lies on the mesh ([`lies_on_mesh`]): its dabs and their symmetry copies, returned.
/// Measured on two projects: a cone of height laid from the 2D view reached the islands beside the dab's own, as far as
/// a ball about its place on the mesh; and where it changed a head's painted occlusion the error halved. On a third
/// the labels stamped from the 2D view, sized on the texture, lie turned by up to 0.46° as the mesh's stored tangents
/// do, to a hundredth of a degree, and two stripes sized on the view come nearer the reference laid this way.
fn lay_uv_stroke_on_mesh(set: &SetMesh, brush: &ReplayBrush, tip: &Tip, stroke: &ReplayStroke, canvas: &mut StrokeCanvas) -> Vec<Stamp> {
    let dabs = uv_dabs_on_mesh(set, brush, tip, stroke);
    lay_dabs(set, brush, tip, tip.start(stroke.seed), None, &dabs, canvas);
    dabs
}

/// A 2D-view stroke's dabs ([`uv_dabs`]) on the mesh, at the surface under each one's centre and as large as the brush
/// is there, the tip along the mesh's tangent, then their symmetry copies. A dab whose centre is off the islands has no
/// surface and is dropped (what the file's app does with it is not measured; nor whether a tip on a mirrored island
/// reads as in the 2D view, as laid here).
fn uv_dabs_on_mesh(set: &SetMesh, brush: &ReplayBrush, tip: &Tip, stroke: &ReplayStroke) -> Vec<Stamp> {
    let (width, height) = (set.width as f32, set.height as f32);
    let on_mesh = |d: &UvStamp| {
        let (x, y) = ((d.center.x * width).floor(), (d.center.y * height).floor());
        if !(x >= 0.0 && y >= 0.0 && x < width && y < height) {
            return None;
        }
        d.along_tangent(&set.mesh, &set.gbuf, set.world_per_texel_at(set.index(x as u32, y as u32))? * width)
    };
    let mut dabs: Vec<Stamp> = uv_dabs(set, brush, tip, stroke).iter().filter_map(on_mesh).collect();
    let copies: Vec<Stamp> = symmetry(stroke).iter().flat_map(|m| dabs.iter().filter_map(move |d| copied(d, m))).collect();
    dabs.extend(copies);
    dabs
}

/// Lays a stroke's texture-space `dabs`, then their symmetry copies: all of them, in the order laid.
fn lay_uv_dabs(set: &SetMesh, tip: &Tip, stroke: &ReplayStroke, mut dabs: Vec<UvStamp>, canvas: &mut StrokeCanvas) -> Vec<UvStamp> {
    let start = tip.start(stroke.seed);
    let mut lay = |dabs: &[UvStamp]| {
        for (shape, group) in tip.by_stamp(dabs, start, |d| d.seed) {
            rasterize_uv_unclipped(canvas, &set.gbuf, shape, &group);
        }
    };
    lay(&dabs);
    let copies = symmetry(stroke);
    if !copies.is_empty() {
        let on_mesh: Vec<(&UvStamp, Stamp)> =
            dabs.iter().filter_map(|d| Some((d, d.on_mesh(&set.mesh, &set.gbuf, set.world_per_texel * set.width as f32)?))).collect();
        let copied: Vec<UvStamp> = copies.iter().flat_map(|m| on_mesh.iter().filter_map(move |(d, on)| uv_copy(set, d, on, m))).collect();
        lay(&copied);
        dabs.extend(copied);
    }
    dabs
}

/// The UV of a hit's point.
fn uv_of(set: &SetMesh, hit: &Hit) -> Option<Vec2> {
    let [a, b, c] = set.mesh.tri(hit.tri as usize)?;
    let uv = *set.mesh.uvs.get(a)? * (1.0 - hit.u - hit.v) + *set.mesh.uvs.get(b)? * hit.u + *set.mesh.uvs.get(c)? * hit.v;
    uv.is_finite().then_some(uv)
}

/// The direction `along` on the surface at `hit` as a dab's angle on the texture, in degrees counter-clockwise from u
/// (the tip's up is against v). `None` on a triangle that has no direction there.
fn uv_angle(set: &SetMesh, hit: &Hit, along: Vec3) -> Option<f32> {
    let [a, b, c] = set.mesh.tri(hit.tri as usize)?;
    let (pa, pb, pc) = (*set.mesh.positions.get(a)?, *set.mesh.positions.get(b)?, *set.mesh.positions.get(c)?);
    let (ua, ub, uc) = (*set.mesh.uvs.get(a)?, *set.mesh.uvs.get(b)?, *set.mesh.uvs.get(c)?);
    // the direction as `s·e1 + r·e2` over the triangle's edges
    let (e1, e2) = (pb - pa, pc - pa);
    let (g11, g12, g22) = (e1.dot(e1), e1.dot(e2), e2.dot(e2));
    let det = g11 * g22 - g12 * g12;
    let (t1, t2) = (along.dot(e1), along.dot(e2));
    let uv = ((ub - ua) * (g22 * t1 - g12 * t2) + (uc - ua) * (g11 * t2 - g12 * t1)) / det;
    let (x, y) = (uv.x * set.width as f32, -uv.y * set.height as f32);
    (x.is_finite() && y.is_finite() && (x != 0.0 || y != 0.0)).then(|| y.atan2(x).to_degrees())
}

/// A 2D-view dab's symmetry copy: dab `d` (at `on` on the mesh) as wide in texels at the UV of the surface nearest its
/// place moved by `m`, its tip turned as the move turns the surface there (a mirror's flip of the tip image itself is
/// not kept). `None` with no surface within the dab's reach of the moved place.
fn uv_copy(set: &SetMesh, d: &UvStamp, on: &Stamp, m: &Mat4) -> Option<UvStamp> {
    let moved = copied(on, m)?;
    let hit = set.bvh.nearest(moved.center, on.radius.max(set.world_per_texel), &|_| true)?;
    let angle = uv_angle(set, &hit, moved.tangent).unwrap_or(d.angle);
    Some(UvStamp { center: uv_of(set, &hit)?, angle, ..*d })
}

/// A 2D-view stroke's dabs in order (see [`lay_uv_stroke`]), without symmetry copies.
fn uv_dabs(set: &SetMesh, brush: &ReplayBrush, tip: &Tip, stroke: &ReplayStroke) -> Vec<UvStamp> {
    // a size on the texture, the lazy string and the step off the islands are lengths in UVs (measured on one project's
    // second tile, half its block's side: the size by its throat's gradient, the string by its ears' stripes)
    let per_uv = stroke.points.first().map_or(set.texels_per_uv(), |p| set.texels_per_uv_at(Vec2::from_array(p.position)));
    let (width, height) = (set.width as f32, set.height as f32);
    // the path is walked in the 2D view, where every UV tile is one unit whatever its texels, at the texels of the
    // tile the stroke starts on; a dab is laid in the texels of the tile it lands on. A stroke crossing into a tile of
    // another size goes on straight there, at that tile's size (measured on one project: the irises' gradients, drawn
    // as lines from the first tile across the half-sized second). A set without tiles walks its texels.
    let walk = |uv: Vec2| if set.atlas.is_some() { uv * per_uv } else { set.uv_texel(uv) };
    let laid = |at: Vec2, r: f32| {
        if set.atlas.is_some() {
            let uv = at / per_uv;
            (set.uv_texel(uv), r * set.texels_per_uv_at(uv) / per_uv)
        } else {
            (at, r)
        }
    };
    let points: Vec<(Vec2, f32)> = stroke.points.iter().map(|p| (walk(Vec2::from_array(p.position)), p.pressure)).collect();
    let points = trail(&points, stroke.lazy * per_uv);
    let (settings, _) = settings(brush, 0.0);
    // a size on the view: a share of the 2D view's height, taken as the tile's side, the file keeping no zoom of that
    // view (measured on one project's first tile: its erasers' straight lines cut the stripes' edges where the
    // reference has them, about a texel off at 512 in the mesh's units)
    let radius = match brush.size_space {
        SizeSpace::Texture | SizeSpace::Viewport => brush.radius * per_uv,
        SizeSpace::Object => brush.radius / set.world_per_texel,
    };
    let texel = |at: Vec2| {
        let p = laid(at, 0.0).0;
        let (x, y) = (p.x.floor(), p.y.floor());
        (x >= 0.0 && y >= 0.0 && x < width && y < height).then(|| set.index(x as u32, y as u32))
    };
    let on_surface = |at: Vec2| texel(at).and_then(|i| set.gbuf.tri.get(i)).is_some_and(|t| *t != NO_TRI);
    // a size in the mesh's units: each dab at the density of the surface under it, off the islands at the last one's
    // (measured on one project's 700 strokes over islands from a fourth to nearly twice the set's average density: at
    // the average a fifth of the texture the reference paints stayed bare, at the density under each stroke's start a
    // fifteenth, under each dab half a hundredth)
    let object_radius = |at: Vec2| {
        let tile = if set.atlas.is_some() { set.texels_per_uv_at(at / per_uv) / per_uv } else { 1.0 };
        Some(brush.radius / (set.world_per_texel_at(texel(at)?)? * tile))
    };
    let by_place = brush.size_space == SizeSpace::Object;
    let mut radius = if by_place { points.iter().find_map(|(at, _)| object_radius(*at)).unwrap_or(radius) } else { radius };
    // a dab whose centre is off the islands is laid when it reaches one (measured on one project: the discs beside its
    // irises take their dark tops from a line drawn just above them, between the islands)
    let reaches = |at: Vec2, r: f32| {
        let (p, r) = laid(at, r);
        let (x0, x1) = ((p.x - r).floor().max(0.0), (p.x + r).ceil().min(width - 1.0));
        let (y0, y1) = ((p.y - r).floor().max(0.0), (p.y + r).ceil().min(height - 1.0));
        if !(x0 <= x1 && y0 <= y1) {
            return false;
        }
        (y0 as u32..=y1 as u32).any(|y| {
            (x0 as u32..=x1 as u32).any(|x| {
                (Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - p).length_squared() <= r * r && set.gbuf.tri.get(set.index(x, y)).is_some_and(|t| *t != NO_TRI)
            })
        })
    };
    let mut random = StrokeRandom::new(seeded(brush, stroke));
    let jittered =
        Jittered { size: brush.size_jitter > 0.0, flow: brush.flow_jitter > 0.0, rotation: brush.rotation_jitter > 0.0, position: brush.position_jitter > 0.0 };
    let mut dabs: Vec<UvStamp> = Vec::new();
    let mut spots = 0u32;
    let mut lay = |at: Vec2, heading: Vec2, pressure: f32, dabs: &mut Vec<UvStamp>| -> f32 {
        let d = random.draw(jittered);
        if by_place {
            radius = object_radius(at).unwrap_or(radius);
        }
        let r = radius * pressure_scale(brush.size_pressure.unwrap_or(1.0), pressure) * (1.0 - brush.size_jitter * (1.0 - d.size));
        let flow = brush.flow * pressure_scale(brush.flow_pressure.unwrap_or(1.0), pressure) * (1.0 - brush.flow_jitter * (1.0 - d.flow));
        // moved by shares of the diameter: along both axes in a drawn direction, or across the stroke (rows down)
        let distance = brush.position_jitter * d.distance;
        let (moved, across) = match (jittered.position, brush.position_both) {
            (false, _) => (Vec2::ZERO, 0.0),
            (true, true) => {
                let (sin, cos) = (std::f32::consts::PI * (d.direction - 0.5)).sin_cos();
                (Vec2::new(distance * sin, distance * cos), 0.0)
            }
            (true, false) => (Vec2::ZERO, distance),
        };
        let center = at + (moved + Vec2::new(-heading.y, heading.x) * across) * 2.0 * r;
        // the file's turn is clockwise on the screen, TextureCraft's angle counter-clockwise; y up on the screen, rows down
        let turn = brush.rotation_jitter * (1.0 - 2.0 * d.rotation);
        let follow = if settings.follow_path { (-heading.y).atan2(heading.x).to_degrees() - 90.0 } else { 0.0 };
        let angle = settings.angle - turn.to_degrees() + follow;
        if on_surface(center) || reaches(center, r) {
            let (center, r) = laid(center, r);
            dabs.push(UvStamp {
                clip: None,
                center: center / Vec2::new(width, height),
                radius: r / width,
                angle,
                flow: flow.clamp(0.0, 1.0),
                hardness: tip.hardness,
                seed: spots,
                source: None,
            });
        }
        spots = spots.wrapping_add(1);
        if on_surface(at) { (brush.spacing.max(0.01) * 2.0 * r * UV_STEP).max(1e-3) } else { OFF_SURFACE_STEP * per_uv }
    };
    let Some(&(first, p0)) = points.first() else { return dabs };
    // the first spot faces along the path's first move
    let heading = points.windows(2).find_map(|w| match w {
        [(a, _), (b, _)] => (*b - *a).try_normalize(),
        _ => None,
    });
    let mut left = lay(first, heading.unwrap_or(Vec2::X), p0, &mut dabs);
    let mut walked = 0usize;
    'walk: for pair in points.windows(2) {
        let &[(a, pa), (b, pb)] = pair else { continue };
        let d = b - a;
        let l = d.length();
        if l.is_nan() || l <= 0.0 {
            continue;
        }
        let u = d / l;
        let mut t = 0.0;
        while l - t >= left {
            t += left;
            let f = t / l;
            left = lay(a + u * t, u, pa + (pb - pa) * f, &mut dabs);
            walked += 1;
            if walked > MAX_DABS {
                break 'walk;
            }
        }
        left -= l - t;
    }
    dabs
}

/// A path stroke's curve in the mesh's space.
fn path_curve(path: &ReplayPath) -> SpaceCurve {
    let v = Vec3::from_array;
    let pieces: Vec<SpacePiece> = path.pieces.iter().map(|p| SpacePiece { points: p.points.map(v), normals: p.normals.map(v), size: p.size }).collect();
    SpaceCurve::new(&pieces, path.anchor.map(|(p, n, size)| (v(p), v(n), size)))
}

/// The surface point of the set nearest `p` within `reach`, with the surface's normal there.
fn surface_near(set: &SetMesh, p: Vec3, reach: f32) -> Option<(Vec3, Vec3)> {
    surface_at(set, set.bvh.nearest(p, reach.max(1e-6), &|_| true)?)
}

/// Where the line through `p` along `normal` meets the set's surface within `reach`, the nearer way, with the surface's
/// normal there. `None` where it meets none (or `p` lies on the surface).
fn surface_along(set: &SetMesh, p: Vec3, normal: Vec3, reach: f32) -> Option<(Vec3, Vec3)> {
    let normal = normal.try_normalize()?;
    let hit = match (set.bvh.closest(p, normal, reach), set.bvh.closest(p, -normal, reach)) {
        (Some(a), Some(b)) => {
            if a.t <= b.t {
                a
            } else {
                b
            }
        }
        (a, b) => a.or(b)?,
    };
    surface_at(set, hit)
}

/// A hit's point on the set's surface and the surface's normal there.
fn surface_at(set: &SetMesh, hit: Hit) -> Option<(Vec3, Vec3)> {
    let [a, b, c] = set.mesh.tri(hit.tri as usize)?;
    let w = 1.0 - hit.u - hit.v;
    let at = |v: &[Vec3]| Some(*v.get(a)? * w + *v.get(b)? * hit.u + *v.get(c)? * hit.v);
    let (point, normal) = (at(&set.mesh.positions)?, at(&set.mesh.normals)?.try_normalize()?);
    point.is_finite().then_some((point, normal))
}

/// Axes `x`, `y` (right and down on a view) turned clockwise by `angle` radians.
fn turned(x: Vec3, y: Vec3, angle: f32) -> (Vec3, Vec3) {
    let (s, c) = angle.sin_cos();
    (x * c + y * s, y * c - x * s)
}

/// A path stroke's dabs (see the module's notes), symmetry copies after the originals. Dab `k` lays stamp `k` of a
/// dynamic alpha's cycle.
fn path_dabs(set: &SetMesh, brush: &ReplayBrush, tip: &Tip, path: &ReplayPath) -> Vec<Stamp> {
    let curve = path_curve(path);
    let mut random = StrokeRandom::new(SeededJitter { seed: path.seed, both_axes: brush.position_both, normal: brush.position_normal });
    let jittered =
        Jittered { size: brush.size_jitter > 0.0, flow: brush.flow_jitter > 0.0, rotation: brush.rotation_jitter > 0.0, position: brush.position_jitter > 0.0 };
    let up = brush.up.map(Vec3::from_array);
    let mut out: Vec<Stamp> = Vec::new();
    curve.walk(MAX_DABS, |p, heading, curve_normal, size| {
        let d = random.draw(jittered);
        let r = set.mesh_radius(brush) * pressure_scale(brush.size_pressure.unwrap_or(1.0), size) * (1.0 - brush.size_jitter * (1.0 - d.size));
        let flow = brush.flow * pressure_scale(brush.flow_pressure.unwrap_or(1.0), size) * (1.0 - brush.flow_jitter * (1.0 - d.flow));
        if !(r > 0.0 && r.is_finite()) {
            // a dab of no size lays nothing and ends the walk
            return f32::MAX;
        }
        let step = brush.spacing.max(0.01) * 2.0 * r;
        let reach = (PATH_REACH * r).max(PATH_REACH_TEXELS * set.world_per_texel);
        let Some((on, n)) = surface_along(set, p, curve_normal, reach).or_else(|| surface_near(set, p, reach)) else { return step };
        // the path's frame: x along it on the tangent plane, y a quarter turn clockwise (right and down on a view)
        let along = (heading - n * heading.dot(n)).try_normalize().unwrap_or_else(|| n.any_orthonormal_vector());
        let (x0, y0) = (along, along.cross(n));
        // the tip's: along the path, or with its top towards the brush's up direction when it does not follow the path
        let up = up.map(|v| v - n * v.dot(n)).and_then(|v| (v.length() > 1e-4).then_some(v)).and_then(Vec3::try_normalize);
        let (tx, ty) = match (brush.follow, up) {
            (false, Some(up)) => (n.cross(-up), -up),
            _ => (x0, y0),
        };
        let turn = if jittered.rotation { brush.rotation_jitter * (1.0 - 2.0 * d.rotation) } else { 0.0 };
        let follow = if brush.follow { std::f32::consts::FRAC_PI_2 } else { 0.0 };
        let (x, y) = turned(tx, ty, brush.rotation + turn + follow);
        // position jitter in shares of the diameter: both axes in a drawn direction, or across the path
        let distance = brush.position_jitter * d.distance;
        let moved = match (jittered.position, brush.position_both) {
            (false, _) => Vec3::ZERO,
            (true, true) => {
                let (sin, cos) = (std::f32::consts::PI * (d.direction - 0.5)).sin_cos();
                x0 * (distance * sin) + y0 * (distance * cos)
            }
            (true, false) => -y0 * distance,
        } * (2.0 * r);
        let placed = if moved == Vec3::ZERO { Some((on, n)) } else { surface_near(set, on + moved, reach + 2.0 * r) };
        // a curve off the surface lays smaller dabs the deeper it is
        let shrink = 1.0 - ((p - on).length() / (PATH_DEPTH * r)).powi(2);
        if let (Some((center, normal)), true) = (placed, shrink > 0.0) {
            let seed = u32::try_from(out.len()).unwrap_or(u32::MAX);
            out.push(Stamp {
                center,
                normal,
                tangent: x,
                bitangent: -y,
                radius: r * shrink.sqrt(),
                flow: flow.clamp(0.0, 1.0),
                hardness: tip.hardness,
                depth: 1.0,
                seed,
                source: None,
            });
        }
        step
    });
    let originals = out.len();
    for m in copy_matrices(path.copies, &path.copy_matrix) {
        for i in 0..originals {
            if let Some(d) = out.get(i).and_then(|d| copied(d, &m)) {
                out.push(d);
            }
        }
    }
    out
}

/// A ribbon along one path: the tip as a band (see [`texturecraft_paint::ribbon`]); every texel laid with its place on
/// the band.
fn lay_ribbon(set: &SetMesh, ribbon: &ReplayRibbon, tip: &Tip, path: &ReplayPath, canvas: &mut StrokeCanvas) -> Vec<(u32, u32, [f32; 2])> {
    let tiling = match ribbon.tiling {
        ReplayTiling::Repeat => RibbonTiling::Repeat,
        ReplayTiling::Whole => RibbonTiling::Whole,
        ReplayTiling::Caps { guides } => RibbonTiling::Caps { guides },
    };
    let band = Ribbon { width: ribbon.width, copy: ribbon.copy, tiling, depth: ribbon.depth };
    // the tip's detail for a copy's shorter side in texels
    let radius = ribbon.width.min(ribbon.copy) * 0.5 / set.world_per_texel;
    rasterize_ribbon_at(canvas, &set.mesh, &set.gbuf, &path_curve(path), &band, tip.shape().at_radius(radius), tip.hardness)
}

/// A smudge dab: its texels' coverage (the brush's shape, flow and culling), its centre in texels, and its centre and
/// radius on the mesh.
struct SmudgeDab {
    texels: Vec<(u32, u32, f32)>,
    texel: Vec2,
    center: Vec3,
    radius: f32,
}

/// The texel (continuous, texel centres at halves) under a point on the set's surface; `None` off it.
fn texel_under(set: &SetMesh, p: Vec3, reach: f32) -> Option<Vec2> {
    let hit = set.bvh.nearest(p, reach.max(1e-4), &|_| true)?;
    let [a, b, c] = set.mesh.tri(hit.tri as usize)?;
    let (ua, ub, uc) = (set.mesh.uvs.get(a)?, set.mesh.uvs.get(b)?, set.mesh.uvs.get(c)?);
    let uv = *ua * (1.0 - hit.u - hit.v) + *ub * hit.u + *uc * hit.v;
    let t = uv * Vec2::new(set.width as f32, set.height as f32);
    t.is_finite().then_some(t)
}

/// One smudge step: each stroke's dabs in order, every dab after the first moving what lies at the previous dab's
/// centre over its own texels, in place in the target's images the job's earlier steps laid (a step's channels with
/// their own opacity, or the mask's grey). Images that hold nothing yet have nothing to move.
fn smudge_step(
    set: &SetMesh,
    step: &ReplayStep,
    tip: &Tip,
    target: ReplayTarget,
    pixels: &mut PixelStore,
    stop: &(dyn Fn() -> bool + Sync),
) -> Result<(), String> {
    // the images moved, each with the share of a dab's coverage it takes
    let mut images: Vec<(Option<Channel>, f32, TileImage)> = match target {
        ReplayTarget::Content(id) => {
            step.values.iter().filter_map(|(c, _, o)| pixels.layers.remove(&(id, *c)).map(|img| (Some(*c), step.opacity * o.clamp(0.0, 1.0), img))).collect()
        }
        ReplayTarget::Mask(id) => pixels.masks.remove(&id).map(|img| (None, step.opacity, img)).into_iter().collect(),
    };
    let mut result = Ok(());
    if !images.is_empty() {
        for stroke in &step.strokes {
            if stop() {
                result = Err("cancelled".into());
                break;
            }
            smudge_stroke(set, step, tip, stroke, &mut images);
        }
    }
    for (c, _, img) in images {
        match (target, c) {
            (ReplayTarget::Content(id), Some(c)) => {
                pixels.layers.insert((id, c), img);
            }
            (ReplayTarget::Mask(id), _) => {
                pixels.masks.insert(id, img);
            }
            (ReplayTarget::Content(_), None) => {}
        }
    }
    result
}

/// Smudges one stroke into `images` (see [`smudge_step`]).
fn smudge_stroke(set: &SetMesh, step: &ReplayStep, tip: &Tip, stroke: &ReplayStroke, images: &mut [(Option<Channel>, f32, TileImage)]) {
    let brush = &step.brush;
    let start = tip.start(stroke.seed);
    let mut last: Option<(Vec2, Vec3)> = None;
    let mut smudge = |dab: Option<SmudgeDab>| {
        let Some(dab) = dab else { return };
        let previous = last.replace((dab.texel, dab.center));
        let Some((from, center)) = previous else { return };
        let shift = from - dab.texel;
        if (center - dab.center).length() > SMUDGE_JUMP * dab.radius || shift.length() * set.world_per_texel > SMUDGE_SEAM * dab.radius {
            return;
        }
        images.par_iter_mut().for_each(|(c, share, img)| {
            let texels: Vec<(u32, u32, f32)> = dab.texels.iter().map(|&(x, y, a)| (x, y, a * *share)).collect();
            smudge_in_place(img, c.as_ref().map_or(texturecraft_core::ChannelKind::Scalar, |c| c.kind()), &texels, shift.to_array());
        });
    };
    match &stroke.space {
        StrokeSpace::Mesh { view, projection } => {
            let Some(camera) = ViewCamera::new(view, projection, set.center, set.radius) else { return };
            mesh_dabs(set, brush, tip, stroke, &camera, Pens::Recorded, |dabs, eye| {
                for d in dabs {
                    let texels = footprint(&raster_ctx(set, brush, eye, tip.shape_of(d.seed, start)), d);
                    smudge(texel_under(set, d.center, 2.0 * d.radius).map(|texel| SmudgeDab { texels, texel, center: d.center, radius: d.radius }));
                }
            });
        }
        StrokeSpace::Uv => {
            for d in uv_dabs(set, brush, tip, stroke) {
                let texel = d.center * Vec2::new(set.width as f32, set.height as f32);
                let (x, y) = (texel.x.floor(), texel.y.floor());
                if x < 0.0 || y < 0.0 || x >= set.width as f32 || y >= set.height as f32 {
                    continue;
                }
                let Some(surface) = set.gbuf.surface(&set.mesh, set.index(x as u32, y as u32)) else { continue };
                let texels = footprint_uv(&set.gbuf, tip.shape_of(d.seed, start), &d);
                smudge(Some(SmudgeDab { texels, texel, center: surface.pos, radius: d.radius * set.width as f32 * set.world_per_texel }));
            }
        }
    }
}

mod particles;
#[cfg(test)]
mod tests;
