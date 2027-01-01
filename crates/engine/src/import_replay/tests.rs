//! Replays of synthetic strokes on a synthetic wall.

use std::sync::Arc;

use texturecraft_core::LayerId;
use texturecraft_core::strokes::MaskGrey;
use texturecraft_geom::glam::Mat4;
use texturecraft_geom::primitives;
use texturecraft_import::replay::{PathPiece, ReplayPath, ReplayRibbon, RibbonTiling as Tiling, StrokePoint, StrokeSpace};
use texturecraft_paint::{SurfaceHit, pick_beyond};
use texturecraft_texel::from_u16;

use super::*;

const RES: u32 = 128;

/// `ndc` (a placement from the view's normalised device coordinates) as the stroke's view takes it: the 2D view places
/// by texture coordinates (0..1, V up), so the matrix is composed with texture coordinates → device coordinates.
fn on_view(space: &StrokeSpace, ndc: [f32; 9]) -> [f32; 9] {
    match space {
        StrokeSpace::Uv => (Mat3::from_cols_array(&ndc) * Mat3::from_cols_array(&[2.0, 0.0, 0.0, 0.0, 2.0, 0.0, -1.0, -1.0, 1.0])).to_cols_array(),
        StrokeSpace::Mesh { .. } => ndc,
    }
}

/// A 2 × 2 wall at z = 0 facing +z; texture coordinates from its corners, the top row up.
fn wall() -> Mesh {
    let mut m = primitives::plane(2.0, 16);
    for p in &mut m.positions {
        *p = Vec3::new(p.x, -p.z, 0.0);
    }
    m.normals.fill(Vec3::Z);
    m
}

fn camera(up: Vec3) -> StrokeSpace {
    let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, up);
    let projection = Mat4::perspective_rh_gl(40f32.to_radians(), 1.0, 0.1, 100.0);
    StrokeSpace::Mesh { view: view.to_cols_array(), projection: projection.to_cols_array() }
}

fn stroke(space: StrokeSpace, points: &[[f32; 2]]) -> ReplayStroke {
    ReplayStroke {
        space,
        points: points.iter().map(|p| StrokePoint { position: *p, pressure: 1.0 }).collect(),
        seed: 1,
        lazy: 0.0,
        copies: 0,
        copy_matrix: [0.0; 16],
        clone: [0.0; 2],
    }
}

fn brush(radius: f32) -> ReplayBrush {
    ReplayBrush {
        radius,
        size_space: SizeSpace::Object,
        spacing: 0.1,
        flow: 1.0,
        size_pressure: None,
        flow_pressure: None,
        size_jitter: 0.0,
        flow_jitter: 0.0,
        position_jitter: 0.0,
        position_both: true,
        position_normal: true,
        rotation: 0.0,
        rotation_jitter: 0.0,
        follow: false,
        alignment: TipAlignment::Tangent,
        culling: Some(0.5),
        tip: ReplayTip::Round { hardness: 0.9 },
        cycle: vec![],
        cycle_drawn_start: false,
        up: None,
    }
}

fn step(mode: PaintMode, strokes: Vec<ReplayStroke>) -> ReplayStep {
    ReplayStep {
        mode,
        values: vec![(Channel::BaseColor, [1.0, 0.0, 0.0], 1.0)],
        sources: vec![],
        mask_value: 0.5,
        mask_source: None,
        opacity: 1.0,
        brush: brush(0.1),
        stencil: None,
        projection: None,
        placed: None,
        strokes,
        paths: vec![],
        ribbon: None,
        particles: None,
        notes: vec![],
    }
}

fn mask_job(strokes: Vec<ReplayStroke>) -> ReplayJob {
    ReplayJob {
        target: ReplayTarget::Mask(LayerId(7)),
        label: "test".into(),
        steps: vec![step(PaintMode::Paint, strokes)],
        laid: Vec::new(),
        ground: Vec::new(),
    }
}

fn replay(mesh: &Mesh, jobs: &[ReplayJob]) -> Vec<Result<ReplayedPixels, String>> {
    BrushReplayer.replay(&ReplayScene::square(mesh, 0, RES), jobs)
}

/// The mask's (grey, coverage) at texel `(x, y)`.
fn mask_at(r: &Result<ReplayedPixels, String>, x: u32, y: u32) -> (f32, f32) {
    let Ok(ReplayedPixels::Mask(img)) = r else { panic!("a mask: {r:?}") };
    let t = img.get(x, y);
    (from_u16(t[0]), from_u16(t[1]))
}

#[test]
fn a_3d_view_stroke_paints_where_its_camera_saw_it() {
    let mesh = wall();
    let out = replay(&mesh, &[mask_job(vec![stroke(camera(Vec3::Y), &[[-0.3, 0.0], [0.3, 0.0]])])]);
    let c = RES / 2;
    let (grey, cover) = mask_at(&out[0], c, c);
    assert!(cover > 0.95 && (grey - 0.5 * cover).abs() < 0.01, "premultiplied grey {grey}, coverage {cover}");
    // the stroke spans about 0.3 · tan 20° · 5 = 0.55 either side of the centre (0.55 of a half texture)
    assert!(mask_at(&out[0], c + 30, c).1 > 0.9 && mask_at(&out[0], c - 30, c).1 > 0.9);
    assert_eq!(mask_at(&out[0], c + 50, c).1, 0.0);
    assert_eq!(mask_at(&out[0], c, c - 30).1, 0.0, "nothing above the stroke");
}

#[test]
fn a_3d_view_click_lays_a_dab_unless_the_tip_follows_the_path() {
    let mesh = wall();
    let c = RES / 2;
    let mut click = mask_job(vec![stroke(camera(Vec3::Y), &[[0.0, 0.0]])]);
    assert!(mask_at(&replay(&mesh, &[click.clone()])[0], c, c).1 > 0.9, "a click lays a dab");
    click.steps[0].brush.follow = true;
    assert_eq!(mask_at(&replay(&mesh, &[click.clone()])[0], c, c).1, 0.0, "following the path, a click lays nothing");
    click.steps[0].strokes[0] = stroke(camera(Vec3::Y), &[[0.0, 0.0], [0.0, 0.0]]);
    assert_eq!(mask_at(&replay(&mesh, &[click.clone()])[0], c, c).1, 0.0, "nor does a stroke that never moves");
    click.steps[0].strokes[0] = stroke(camera(Vec3::Y), &[[-0.1, 0.0], [0.1, 0.0]]);
    assert!(mask_at(&replay(&mesh, &[click])[0], c, c).1 > 0.9, "a drag does");
}

#[test]
fn a_rolled_camera_turns_its_strokes_on_the_mesh() {
    // the camera's up is +x: its right is −y, so a stroke across the view runs down the wall
    let mesh = wall();
    let out = replay(&mesh, &[mask_job(vec![stroke(camera(Vec3::X), &[[-0.3, 0.0], [0.3, 0.0]])])]);
    let c = RES / 2;
    assert!(mask_at(&out[0], c, c - 30).1 > 0.9 && mask_at(&out[0], c, c + 30).1 > 0.9);
    assert_eq!(mask_at(&out[0], c - 30, c).1, 0.0);
}

#[test]
fn a_rolled_camera_levels_its_dabs_with_its_own_right() {
    for (up, right) in [(Vec3::Y, Vec3::X), (Vec3::X, -Vec3::Y), (Vec3::new(1.0, 1.0, 0.0).normalize(), Vec3::new(1.0, -1.0, 0.0).normalize())] {
        let StrokeSpace::Mesh { view, projection } = camera(up) else { panic!("a camera is a 3D view") };
        let c = ViewCamera::new(&view, &projection, Vec3::ZERO, 1.0).unwrap();
        assert!(c.right().distance(right) < 1e-4, "up {up}: right {}", c.right());
    }
}

#[test]
fn the_pen_sees_what_lies_beyond_the_recorded_near_plane() {
    // 0.012 from the wall: nearer than 0.01 of its radius (0.014), the orbit camera's own near plane
    let mesh = wall();
    let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 0.012), Vec3::ZERO, Vec3::Y);
    let click = |near: f32| {
        let projection = Mat4::perspective_rh_gl(40f32.to_radians(), 1.0, near, 100.0);
        let space = StrokeSpace::Mesh { view: view.to_cols_array(), projection: projection.to_cols_array() };
        mask_at(&replay(&mesh, &[mask_job(vec![stroke(space, &[[0.0, 0.0]])])])[0], RES / 2, RES / 2).1
    };
    assert!(click(0.001) > 0.9);
    assert_eq!(click(0.02), 0.0, "nothing before the recorded plane");
}

#[test]
fn symmetry_copies_apply_the_recorded_matrix() {
    let mesh = wall();
    let mut s = stroke(camera(Vec3::Y), &[[-0.3, 0.2]]);
    s.copies = 1;
    s.copy_matrix = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)).to_cols_array();
    let out = replay(&mesh, &[mask_job(vec![s])]);
    let c = RES / 2;
    // the dab lands left of the centre and above it; its mirror right of it
    let left = (0..c).find(|x| mask_at(&out[0], *x, c - 22).1 > 0.5).unwrap();
    let right = (c..RES).rev().find(|x| mask_at(&out[0], *x, c - 22).1 > 0.5).unwrap();
    assert!((c as i32 - left as i32 - (right as i32 + 1 - c as i32)).abs() <= 1, "{left} {right}");
    assert_eq!(mask_at(&out[0], c, c - 22).1, 0.0);
}

#[test]
fn a_copy_of_a_tip_facing_the_camera_is_seen_from_the_moved_eye() {
    // a roof, its ridge up the middle, seen from the left
    let mut mesh = wall();
    for p in &mut mesh.positions {
        p.z = -1.5 * p.x.abs();
    }
    let view = Mat4::look_at_rh(Vec3::new(-2.0, 0.0, 2.0), Vec3::new(-0.5, 0.0, -0.75), Vec3::Y);
    let projection = Mat4::perspective_rh_gl(40f32.to_radians(), 1.0, 0.1, 100.0);
    let space = StrokeSpace::Mesh { view: view.to_cols_array(), projection: projection.to_cols_array() };
    let mut s = stroke(space, &[[-0.05, 0.0], [0.05, 0.0]]);
    s.copies = 1;
    s.copy_matrix = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)).to_cols_array();
    let mut job = mask_job(vec![s]);
    (job.steps[0].brush.radius, job.steps[0].brush.alignment) = (0.4, TipAlignment::Camera);
    let out = replay(&mesh, &[job]);
    let covers = |x: u32| (0..RES).map(|y| mask_at(&out[0], x, y).1).collect::<Vec<f32>>();
    assert!(covers(RES / 4)[RES as usize / 2] > 0.5);
    for x in 0..RES / 2 {
        for (left, right) in covers(x).into_iter().zip(covers(RES - 1 - x)) {
            assert!((left - right).abs() < 0.02, "{x}: {left} {right}");
        }
    }
}

#[test]
fn a_2d_view_stroke_walks_the_texture() {
    let mesh = wall();
    let out = replay(&mesh, &[mask_job(vec![stroke(StrokeSpace::Uv, &[[0.25, 0.5], [0.75, 0.5]])])]);
    let c = RES / 2;
    assert!(mask_at(&out[0], c, c).1 > 0.95 && mask_at(&out[0], 40, c).1 > 0.95);
    assert_eq!(mask_at(&out[0], c, c - 20).1, 0.0, "a radius of 0.1 on a 2 wide wall is 6.4 texels");
    assert_eq!(mask_at(&out[0], 10, c).1, 0.0);
}

#[test]
fn a_brush_size_on_the_view_or_the_texture_is_measured_there() {
    let mesh = wall();
    let c = RES / 2;
    let cover = |space: StrokeSpace, points: &[[f32; 2]], size_space: SizeSpace, y: u32| {
        let mut job = mask_job(vec![stroke(space, points)]);
        job.steps[0].brush.radius = 0.05;
        job.steps[0].brush.size_space = size_space;
        mask_at(&replay(&mesh, &[job])[0], c, y).1
    };
    let (view, across) = (camera(Vec3::Y), [[-0.1, 0.0], [0.1, 0.0]]);
    // the mesh's units: 0.05 on a 2 wide wall of 128 texels is 3.2 texels
    assert_eq!(cover(view.clone(), &across, SizeSpace::Object, c - 5), 0.0);
    // the view: 0.05 of the 3.64 high view (40° at 5 away) is 0.18, 11.6 texels
    assert!(cover(view.clone(), &across, SizeSpace::Viewport, c - 9) > 0.9);
    assert_eq!(cover(view.clone(), &across, SizeSpace::Viewport, c - 14), 0.0);
    // the texture: 0.05 of the texture's side is 6.4 texels, in either view
    let uv = [[0.45, 0.5], [0.55, 0.5]];
    assert_eq!(cover(StrokeSpace::Uv, &uv, SizeSpace::Object, c - 5), 0.0);
    for (space, points) in [(StrokeSpace::Uv, &uv), (view, &across)] {
        assert!(cover(space.clone(), points, SizeSpace::Texture, c - 5) > 0.9, "{space:?}");
        assert_eq!(cover(space.clone(), points, SizeSpace::Texture, c - 8), 0.0, "{space:?}");
    }
    // a 2D view's: a share of its height, taken as the tile's side (the file keeps no zoom of that view), 6.4 texels
    assert!(cover(StrokeSpace::Uv, &uv, SizeSpace::Viewport, c - 5) > 0.9);
    assert_eq!(cover(StrokeSpace::Uv, &uv, SizeSpace::Viewport, c - 8), 0.0);
}

#[test]
fn a_3d_view_strokes_size_on_the_texture_is_taken_at_the_density_where_it_starts() {
    // the wall on the texture's middle half, and a part out of the view ten times its size on a corner of a fifth: the
    // set's average density is nine times coarser than the wall's
    let mut mesh = wall();
    mesh.map_material_uvs(0, |uv| uv * 0.5 + Vec2::splat(0.25)).unwrap();
    let mut far = wall();
    for p in &mut far.positions {
        *p = *p * 10.0 + Vec3::new(100.0, 0.0, 0.0);
    }
    far.map_material_uvs(0, |uv| uv * 0.2).unwrap();
    mesh.append(&far).unwrap();
    mesh.submeshes.iter_mut().for_each(|s| s.material = 0);
    mesh.materials.truncate(1);
    let mut job = mask_job(vec![stroke(camera(Vec3::Y), &[[-0.1, 0.0], [0.1, 0.0]])]);
    job.steps[0].brush.radius = 0.05;
    job.steps[0].brush.size_space = SizeSpace::Texture;
    let out = replay(&mesh, &[job]);
    // 0.05 of the texture's side is 6.4 texels, on the wall as anywhere
    let c = RES / 2;
    assert!(mask_at(&out[0], c, c - 5).1 > 0.9);
    assert_eq!(mask_at(&out[0], c, c - 8).1, 0.0);
}

#[test]
fn a_2d_view_strokes_size_in_the_meshs_units_is_taken_at_the_density_under_each_dab() {
    // the wall on the texture's left half (32 texels a unit), one twice its size on the right half (16 texels a unit)
    let mut mesh = wall();
    mesh.map_material_uvs(0, |uv| uv * 0.5).unwrap();
    let mut large = wall();
    for p in &mut large.positions {
        *p = *p * 2.0 + Vec3::new(100.0, 0.0, 0.0);
    }
    large.map_material_uvs(0, |uv| uv * 0.5 + Vec2::new(0.5, 0.0)).unwrap();
    mesh.append(&large).unwrap();
    mesh.submeshes.iter_mut().for_each(|s| s.material = 0);
    mesh.materials.truncate(1);
    // one line across both: 0.2 units are 6.4 texels on the first and 3.2 on the second (4 at the set's average)
    let mut job = mask_job(vec![stroke(StrokeSpace::Uv, &[[0.1, 0.25], [0.9, 0.25]])]);
    job.steps[0].brush.radius = 0.2;
    let out = replay(&mesh, &[job]);
    let y = RES / 4;
    assert!(mask_at(&out[0], 32, y - 5).1 > 0.9);
    assert_eq!(mask_at(&out[0], 32, y - 8).1, 0.0);
    assert!(mask_at(&out[0], 96, y - 2).1 > 0.9);
    assert_eq!(mask_at(&out[0], 96, y - 5).1, 0.0);
}

#[test]
fn a_2d_view_dab_on_shared_uvs_is_sized_by_the_meshs_first_surface_there() {
    // the wall, then copies of it a hundred times smaller and twice as large on the same UVs
    let mut mesh = wall();
    for size in [0.01, 2.0] {
        let mut copy = wall();
        for p in &mut copy.positions {
            *p *= size;
        }
        mesh.append(&copy).unwrap();
    }
    mesh.submeshes.iter_mut().for_each(|s| s.material = 0);
    mesh.materials.truncate(1);
    let mut job = mask_job(vec![stroke(StrokeSpace::Uv, &[[0.25, 0.5], [0.75, 0.5]])]);
    job.steps[0].brush.alignment = TipAlignment::Uv;
    let out = replay(&mesh, &[job]);
    let c = RES / 2;
    assert!(mask_at(&out[0], c, c - 5).1 > 0.9, "a radius of 0.1 on the 2 wide wall is 6.4 texels");
    assert_eq!(mask_at(&out[0], c, c - 8).1, 0.0);
}

/// Two walls side by side on UV tiles 1001 and 1002, their UVs in `set`'s atlas as the session's tiled mesh has them.
fn udim_wall(set: &TextureSet) -> Mesh {
    let mut m = primitives::udim_plane().unwrap();
    for p in &mut m.positions {
        *p = Vec3::new(p.x, -p.z, 0.0);
    }
    m.normals.fill(Vec3::Z);
    let grid = set.tile_grid().expect("a UV-tiled set");
    m.map_material_uvs_with(0, |c, uv| Vec2::from(set.to_atlas(&grid, c.to_array(), uv.to_array()))).unwrap();
    m
}

#[test]
fn a_2d_view_stroke_on_the_second_uv_tile_lands_in_its_atlas_block() {
    let mut set = TextureSet::new("udim", 0, RES);
    set.uv_tiles = vec![1001, 1002];
    let mesh = udim_wall(&set);
    let scene = ReplayScene { mesh: &mesh, material: 0, size: set.size(), texel: 1.0, tiles: Some(&set) };
    let out = BrushReplayer.replay(&scene, &[mask_job(vec![stroke(StrokeSpace::Uv, &[[1.25, 0.5], [1.75, 0.5]])])]);
    let Ok(ReplayedPixels::Mask(img)) = &out[0] else { panic!("a mask: {:?}", out[0]) };
    assert_eq!((img.width(), img.height()), (2 * RES, RES), "the atlas holds both tiles");
    let c = RES / 2;
    assert!(mask_at(&out[0], RES + c, c).1 > 0.95 && mask_at(&out[0], RES + 40, c).1 > 0.95);
    assert_eq!(mask_at(&out[0], RES + c, c - 20).1, 0.0, "a radius of 0.1 on a 2 wide tile is 6.4 texels, as on one tile");
    assert_eq!(mask_at(&out[0], c, c).1, 0.0, "nothing on the first tile");
}

#[test]
fn a_2d_view_stroke_on_a_smaller_uv_tile_keeps_to_its_corner_of_the_block() {
    let mut set = TextureSet::new("udim", 0, RES);
    set.uv_tiles = vec![1001, 1002];
    set.tile_resolutions.insert(1002, RES / 2);
    let mesh = udim_wall(&set);
    let scene = ReplayScene { mesh: &mesh, material: 0, size: set.size(), texel: 1.0, tiles: Some(&set) };
    let out = BrushReplayer.replay(&scene, &[mask_job(vec![stroke(StrokeSpace::Uv, &[[1.25, 0.5], [1.75, 0.5]])])]);
    let q = RES / 4;
    assert!(mask_at(&out[0], RES + q, q).1 > 0.95, "the tile's middle is a quarter into the block");
    assert_eq!(mask_at(&out[0], RES + q, q - 10).1, 0.0, "a radius of 0.1 on a 2 wide tile of 64 texels is 3.2 texels");
    assert_eq!(mask_at(&out[0], RES + 2 * q, 2 * q).1, 0.0, "the block's rest stays empty");
}

#[test]
fn lengths_on_a_smaller_uv_tile_are_shares_of_that_tile() {
    let mut set = TextureSet::new("udim", 0, RES);
    set.uv_tiles = vec![1001, 1002];
    set.tile_resolutions.insert(1002, RES / 2);
    let mesh = udim_wall(&set);
    let scene = ReplayScene { mesh: &mesh, material: 0, size: set.size(), texel: 1.0, tiles: Some(&set) };
    let lay = |points: &[[f32; 2]], lazy: f32| {
        let mut s = stroke(StrokeSpace::Uv, points);
        s.lazy = lazy;
        let mut job = mask_job(vec![s]);
        job.steps[0].brush.radius = 0.05;
        (job.steps[0].brush.size_space, job.steps[0].brush.alignment) = (SizeSpace::Texture, TipAlignment::Uv);
        BrushReplayer.replay(&scene, &[job]).remove(0)
    };
    let q = RES / 4;
    // a size on the texture: 0.05 of the tile's 64 texels is 3.2, not 6.4 of the block's 128
    let out = lay(&[[1.25, 0.5], [1.75, 0.5]], 0.0);
    assert!(mask_at(&out, RES + q, q - 2).1 > 0.9);
    assert_eq!(mask_at(&out, RES + q, q - 5).1, 0.0);
    // the lazy string: 0.2 of the tile leaves the brush at u 1.55, 35 texels in, not at 1.35
    let out = lay(&[[1.25, 0.5], [1.75, 0.5]], 0.2);
    assert!(mask_at(&out, RES + 32, q).1 > 0.9);
    assert_eq!(mask_at(&out, RES + 40, q).1, 0.0);
}

#[test]
fn a_2d_view_stroke_crossing_into_a_smaller_uv_tile_goes_on_straight_at_its_size() {
    let mut set = TextureSet::new("udim", 0, RES);
    set.uv_tiles = vec![1001, 1002];
    set.tile_resolutions.insert(1002, RES / 2);
    let mesh = udim_wall(&set);
    let scene = ReplayScene { mesh: &mesh, material: 0, size: set.size(), texel: 1.0, tiles: Some(&set) };
    let mut job = mask_job(vec![stroke(StrokeSpace::Uv, &[[0.75, 0.5], [1.75, 0.5]])]);
    job.steps[0].brush.radius = 0.05;
    (job.steps[0].brush.size_space, job.steps[0].brush.alignment) = (SizeSpace::Texture, TipAlignment::Uv);
    let out = BrushReplayer.replay(&scene, &[job]).remove(0);
    let (c, q) = (RES / 2, RES / 4);
    // on the first tile: its middle row, 0.05 of its 128 texels is 6.4
    assert!(mask_at(&out, 3 * RES / 4 + 8, c - 5).1 > 0.9);
    // on the second: its middle row, a quarter into the block, not a line slanting there from the first tile's middle
    assert!(mask_at(&out, RES + q, q - 2).1 > 0.9, "on the line");
    // 0.05 of its 64 texels is 3.2
    assert_eq!(mask_at(&out, RES + q, q - 5).1, 0.0, "the second tile's size");
    assert_eq!(mask_at(&out, RES + q, q + 5).1, 0.0, "the second tile's size");
}

#[test]
fn a_2d_view_dab_paints_past_the_islands_border() {
    let mut set = TextureSet::new("udim", 0, RES);
    set.uv_tiles = vec![1001, 1002];
    set.tile_resolutions.insert(1002, RES / 2);
    let mesh = udim_wall(&set);
    let scene = ReplayScene { mesh: &mesh, material: 0, size: set.size(), texel: 1.0, tiles: Some(&set) };
    // a dab 2 texels above the smaller tile's lower border, 3.2 texels wide
    let mut job = mask_job(vec![stroke(StrokeSpace::Uv, &[[1.5, 62.0 / 64.0]])]);
    job.steps[0].brush.radius = 0.05;
    (job.steps[0].brush.size_space, job.steps[0].brush.alignment) = (SizeSpace::Texture, TipAlignment::Uv);
    let out = BrushReplayer.replay(&scene, &[job]).remove(0);
    let x = RES + RES / 4;
    assert!(mask_at(&out, x, 62).1 > 0.9, "on the island");
    assert!(mask_at(&out, x, 64).1 > 0.9, "past its border, where no triangle lies");
    assert_eq!(mask_at(&out, x, 67).1, 0.0, "not past the dab");
}

#[test]
fn a_2d_view_dab_off_the_islands_is_laid_where_it_reaches_one() {
    // the wall on the texture's upper half (rows 0..64); a line 3.8 texels below it, 6.4 texels wide
    let mut mesh = wall();
    mesh.map_material_uvs(0, |uv| Vec2::new(uv.x, uv.y * 0.5)).unwrap();
    let below = 67.8 / RES as f32;
    let mut job = mask_job(vec![stroke(StrokeSpace::Uv, &[[0.3, below], [0.7, below]])]);
    job.steps[0].brush.radius = 0.05;
    (job.steps[0].brush.size_space, job.steps[0].brush.alignment) = (SizeSpace::Texture, TipAlignment::Uv);
    let out = replay(&mesh, &[job]).remove(0);
    let c = RES / 2;
    assert!(mask_at(&out, c, 63).1 > 0.9, "the island's edge under the dabs");
    assert!(mask_at(&out, c, 70).1 > 0.9, "past it, where no triangle lies");
    assert_eq!(mask_at(&out, c, 60).1, 0.0, "not past the dabs");
}

#[test]
fn content_paints_values_and_the_eraser_lowers_coverage() {
    let mesh = wall();
    let line = |y: f32| stroke(StrokeSpace::Uv, &[[0.2, y], [0.8, y]]);
    let job = ReplayJob {
        target: ReplayTarget::Content(LayerId(3)),
        label: "test".into(),
        steps: vec![step(PaintMode::Paint, vec![line(0.5)]), step(PaintMode::Erase, vec![stroke(StrokeSpace::Uv, &[[0.5, 0.3], [0.5, 0.7]])])],
        laid: Vec::new(),
        ground: Vec::new(),
    };
    let out = replay(&mesh, &[job]);
    let Ok(ReplayedPixels::Content(images)) = &out[0] else { panic!("content: {:?}", out[0]) };
    let (c, img) = &images[0];
    assert_eq!(*c, Channel::BaseColor);
    let px = |x: u32, y: u32| img.get(x, y).iter().map(|v| from_u16(*v)).collect::<Vec<f32>>();
    let painted = px(40, RES / 2);
    assert!(painted[0] > 0.99 && painted[1] < 0.01 && painted[3] > 0.95, "{painted:?}");
    assert!(px(RES / 2, RES / 2)[3] < 0.05, "erased where the strokes cross");
}

#[test]
fn a_mask_group_eraser_lowers_coverage_and_keeps_the_grey() {
    // a mask group's layer: a brush then an eraser across it; the straight grey stays where coverage is left
    let mesh = wall();
    let job = ReplayJob {
        target: ReplayTarget::Mask(LayerId(9)),
        label: "test".into(),
        steps: vec![
            step(PaintMode::Paint, vec![stroke(StrokeSpace::Uv, &[[0.2, 0.5], [0.8, 0.5]])]),
            step(PaintMode::Erase, vec![stroke(StrokeSpace::Uv, &[[0.5, 0.3], [0.5, 0.7]])]),
        ],
        laid: Vec::new(),
        ground: Vec::new(),
    };
    let out = replay(&mesh, &[job]);
    let (grey, cover) = mask_at(&out[0], 40, RES / 2);
    assert!(cover > 0.95 && (grey - 0.5 * cover).abs() < 0.01, "{grey} {cover}");
    let (grey, cover) = mask_at(&out[0], RES / 2, RES / 2);
    assert!(cover < 0.05 && grey < 0.03, "erased, not painted black at full coverage: {grey} {cover}");
}

#[test]
fn pixels_laid_among_a_mask_groups_steps_lie_under_the_strokes_after_them() {
    // a white fill laid between a brush and an eraser: the eraser lowers it too; laid after every step, it covers them
    let mesh = wall();
    let white = || {
        let mut img = TileImage::new(RES, RES, 2);
        for y in 0..RES {
            for x in 0..RES {
                img.set(x, y, &[u16::MAX, u16::MAX]);
            }
        }
        img
    };
    let job = |at: usize| ReplayJob {
        target: ReplayTarget::Mask(LayerId(9)),
        label: "test".into(),
        steps: vec![
            step(PaintMode::Paint, vec![stroke(StrokeSpace::Uv, &[[0.2, 0.5], [0.8, 0.5]])]),
            step(PaintMode::Erase, vec![stroke(StrokeSpace::Uv, &[[0.5, 0.3], [0.5, 0.7]])]),
        ],
        laid: vec![(at, None, white())],
        ground: Vec::new(),
    };
    let out = replay(&mesh, &[job(1), job(2), job(5)]);
    let (grey, cover) = mask_at(&out[0], RES / 2, RES / 2);
    assert!(cover < 0.05 && grey < 0.05, "erased with the strokes before it: {grey} {cover}");
    let (grey, cover) = mask_at(&out[0], 10, 10);
    assert!(cover > 0.99 && grey > 0.99, "{grey} {cover}");
    for late in &out[1..] {
        let (grey, cover) = mask_at(late, RES / 2, RES / 2);
        assert!(cover > 0.99 && grey > 0.99, "over every step: {grey} {cover}");
    }
    // pixels of another size are refused
    let mut wrong = job(0);
    wrong.laid = vec![(0, None, TileImage::new(RES / 2, RES / 2, 2))];
    assert!(replay(&mesh, &[wrong])[0].is_err());
}

#[test]
fn a_content_targets_images_are_laid_between_its_strokes() {
    let mesh = wall();
    let mut red = TileImage::new(RES, RES, 4);
    (0..RES * RES).for_each(|i| red.set(i % RES, i / RES, &[u16::MAX, 0, 0, u16::MAX]));
    let id = LayerId(3);
    let across = |mode, value| {
        let mut s = step(mode, vec![stroke(StrokeSpace::Uv, &[[0.2, 0.5], [0.8, 0.5]])]);
        s.values = vec![(Channel::BaseColor, value, 1.0)];
        s
    };
    let job = |at, mode, channel| ReplayJob {
        target: ReplayTarget::Content(id),
        label: "test".into(),
        steps: vec![across(PaintMode::Paint, [0.0, 1.0, 0.0]), across(mode, [0.0, 0.0, 1.0])],
        laid: vec![(at, channel, red.clone())],
        ground: Vec::new(),
    };
    let base = Some(Channel::BaseColor);
    let out = replay(&mesh, &[job(1, PaintMode::Paint, base), job(1, PaintMode::Erase, base), job(2, PaintMode::Paint, base)]);
    let at = |k: usize, x| match &out[k] {
        Ok(ReplayedPixels::Content(c)) => c.iter().find(|(c, _)| *c == Channel::BaseColor).unwrap().1.get(x, RES / 2),
        other => panic!("content: {other:?}"),
    };
    assert_eq!(at(0, 1), [u16::MAX, 0, 0, u16::MAX], "beside the strokes");
    let [r, g, b, a] = at(0, RES / 2);
    assert!(r < 3000 && g == 0 && b > 62000 && a > 65000, "the image hides the stroke before it, not the one after: {r} {g} {b} {a}");
    assert!(at(1, RES / 2)[3] < 3000, "erased with what it lies on");
    assert_eq!(at(2, RES / 2), [u16::MAX, 0, 0, u16::MAX], "over every step");
    // an image for a mask, or of another channel's size, does not fit
    assert!(replay(&mesh, &[job(1, PaintMode::Paint, None), job(1, PaintMode::Paint, Some(Channel::Roughness))]).iter().all(Result::is_err));
}

#[test]
fn hostile_jobs_do_not_crash() {
    let mesh = wall();
    let nan = StrokeSpace::Mesh { view: [f32::NAN; 16], projection: [0.0; 16] };
    let flat = StrokeSpace::Mesh { view: [0.0; 16], projection: [0.0; 16] };
    let mut copies = stroke(camera(Vec3::Y), &[[0.0, 0.0], [1e9, -1e9], [f32::MAX, 0.0]]);
    copies.copies = 64;
    copies.copy_matrix = [f32::INFINITY; 16];
    let mut tiny = step(PaintMode::Paint, vec![stroke(StrokeSpace::Uv, &[[0.0, 0.0], [1.0, 1.0]])]);
    tiny.brush.spacing = 0.0;
    tiny.brush.radius = 1e-9;
    tiny.brush.tip = ReplayTip::Image { width: 0, height: 0, values: Arc::from(Vec::new()) };
    let jobs = vec![
        mask_job(vec![stroke(nan, &[[0.0, 0.0]]), stroke(flat, &[[0.0, 0.0]]), copies, stroke(StrokeSpace::Uv, &[])]),
        ReplayJob { target: ReplayTarget::Mask(LayerId(1)), label: String::new(), steps: vec![tiny], laid: Vec::new(), ground: Vec::new() },
    ];
    let out = replay(&mesh, &jobs);
    assert!(out[0].is_ok());
    assert!(out[1].is_err(), "an empty tip image is an error");
    // a set without triangles
    let empty = BrushReplayer.replay(&ReplayScene::square(&mesh, 5, RES), &jobs);
    assert!(empty.iter().all(Result::is_err));
}

#[test]
fn a_cancelled_replayer_paints_nothing_more() {
    let mesh = wall();
    let jobs = vec![mask_job(vec![stroke(camera(Vec3::Y), &[[0.3, 0.5], [0.7, 0.5]])]); 3];
    let scene = ReplayScene::square(&mesh, 0, RES);
    let cancel = texturecraft_import::Cancel::new();
    let running = CancellableReplayer::new(cancel.clone()).replay(&scene, &jobs);
    assert!(running.iter().all(Result::is_ok), "an unset flag replays as the plain replayer does");
    cancel.cancel();
    let stopped = CancellableReplayer::new(cancel).replay(&scene, &jobs);
    assert_eq!(stopped.len(), jobs.len());
    assert!(stopped.iter().all(|r| r.as_ref().is_err_and(|e| e == "cancelled")), "{stopped:?}");
}

/// The mask's coverage along row `y`.
fn row(r: &Result<ReplayedPixels, String>, y: u32) -> Vec<f32> {
    (0..RES).map(|x| mask_at(r, x, y).1).collect()
}

fn job_of(step: ReplayStep) -> ReplayJob {
    ReplayJob { target: ReplayTarget::Mask(LayerId(7)), label: "test".into(), steps: vec![step], laid: Vec::new(), ground: Vec::new() }
}

#[test]
fn pen_pressure_lowers_the_flow_in_both_views() {
    let mesh = wall();
    let c = RES / 2;
    for space in [StrokeSpace::Uv, camera(Vec3::Y)] {
        let at = if space == StrokeSpace::Uv { [0.5, 0.5] } else { [0.0, 0.0] };
        let mut light = stroke(space, &[at]);
        light.points[0].pressure = 0.0;
        let mut s = step(PaintMode::Paint, vec![light]);
        s.brush.flow_pressure = Some(0.25);
        let out = replay(&mesh, &[job_of(s.clone())]);
        let (_, cover) = mask_at(&out[0], c, c);
        assert!((cover - 0.25).abs() < 0.02, "flow at the minimum under no pressure: {cover}");
        // without pressure on flow the same stroke lays full flow
        s.brush.flow_pressure = None;
        assert!(mask_at(&replay(&mesh, &[job_of(s)])[0], c, c).1 > 0.95);
    }
}

#[test]
fn jitter_is_drawn_from_the_stroke_seed() {
    let mesh = wall();
    let painted = |space: StrokeSpace, seed: u32, jitter: bool| {
        let mut s = stroke(space.clone(), if space == StrokeSpace::Uv { &[[0.2, 0.5], [0.8, 0.5]] } else { &[[-0.3, 0.0], [0.3, 0.0]] });
        s.seed = seed;
        let mut st = step(PaintMode::Paint, vec![s]);
        st.brush.spacing = 1.0;
        if jitter {
            (st.brush.size_jitter, st.brush.flow_jitter, st.brush.position_jitter) = (0.8, 0.5, 0.3);
        }
        let out = replay(&mesh, &[job_of(st)]);
        (0..RES).flat_map(|y| row(&out[0], y)).collect::<Vec<f32>>()
    };
    for space in [StrokeSpace::Uv, camera(Vec3::Y)] {
        assert_eq!(painted(space.clone(), 5, true), painted(space.clone(), 5, true), "the same seed lays the same dabs");
        assert_ne!(painted(space.clone(), 5, true), painted(space.clone(), 6, true), "another seed other dabs");
        assert_eq!(painted(space.clone(), 5, false), painted(space, 6, false), "without jitter the seed changes nothing");
    }
}

/// A quad of corners `corners` (counter-clockwise seen from +z) with texture coordinates `uvs`, facing +z.
fn quad(m: &mut Mesh, corners: [Vec3; 4], uvs: [Vec2; 4]) {
    let base = m.positions.len() as u32;
    m.positions.extend(corners);
    m.normals.extend([Vec3::Z; 4]);
    m.tangents.extend([texturecraft_geom::glam::Vec4::new(1.0, 0.0, 0.0, 1.0); 4]);
    m.uvs.extend(uvs);
    m.indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
}

#[test]
fn a_tip_aligned_to_the_texture_lies_flat_on_it_where_the_pen_hits() {
    // a unit wall on the texture's top left quarter, the view's up along u, and another 0.02 behind it elsewhere
    let mut mesh = Mesh::default();
    let (v, w) = (Vec3::new, Vec2::new);
    let wall = |z: f32| [v(-0.5, 0.5, z), v(-0.5, -0.5, z), v(0.5, -0.5, z), v(0.5, 0.5, z)];
    quad(&mut mesh, wall(0.0), [w(0.5, 0.0), w(0.0, 0.0), w(0.0, 0.5), w(0.5, 0.5)]);
    quad(&mut mesh, wall(-0.02), [w(1.0, 0.5), w(0.5, 0.5), w(0.5, 1.0), w(1.0, 1.0)]);
    mesh.submeshes.push(SubMesh { name: "walls".into(), material: 0, start: 0, count: mesh.indices.len() as u32 });
    let q = RES / 4;
    // a tip of its left half alone, 0.2 in the mesh's units: 12.8 texels at the wall's density
    let stamp = |alignment: TipAlignment| {
        let mut s = step(PaintMode::Paint, vec![stroke(camera(Vec3::Y), &[[0.0, 0.0]])]);
        (s.brush.radius, s.brush.alignment) = (0.2, alignment);
        s.brush.tip = ReplayTip::Image { width: 4, height: 1, values: Arc::from(vec![1.0, 1.0, 0.0, 0.0]) };
        s
    };
    let at = |out: &[Result<ReplayedPixels, String>], x: u32, y: u32| mask_at(&out[0], x, y).1;
    let flat = replay(&mesh, &[job_of(stamp(TipAlignment::Uv))]);
    assert!(at(&flat, q - 10, q) > 0.9 && at(&flat, q - 6, q - 6) > 0.9 && at(&flat, q - 6, q + 6) > 0.9, "the texture's left is painted");
    assert_eq!((at(&flat, q + 6, q - 6), at(&flat, q + 6, q + 6), at(&flat, q - 15, q)), (0.0, 0.0, 0.0), "not its right, nor past the size");
    assert_eq!(at(&flat, 3 * q - 6, 3 * q - 6), 0.0, "nor the wall behind");
    let laid = replay(&mesh, &[job_of(stamp(TipAlignment::Tangent))]);
    assert!(at(&laid, q - 6, q - 6) > 0.9 && at(&laid, q + 6, q - 6) > 0.9, "on the mesh the view's left is painted");
    assert!(at(&laid, 3 * q - 6, 3 * q - 6) > 0.9, "on the wall behind too");
    // a source stamped with it is read in the same square
    let (set, s) = (wall_set(&mesh), stamp(TipAlignment::Uv));
    let mut canvas = StrokeCanvas::new(RES, RES);
    let tip = Tip::of(&s.brush).unwrap();
    let dabs = lay_stamped_stroke(&set, &s.brush, &tip, &s.strokes[0], &mut canvas).unwrap();
    let place = last_place(&set, &s.brush, &tip, &dabs, (q - 7, q));
    assert!((place.uv[0] - 0.246).abs() < 0.01 && (place.uv[1] - 0.52).abs() < 0.01 && (place.footprint - 1.0 / 25.6).abs() < 0.001, "{place:?}");
}

#[test]
fn a_2d_view_stroke_of_a_tip_on_the_surface_is_laid_on_the_mesh() {
    // a unit wall in two halves meeting at x = 0, apart in the texture: the left one on its left, the right one on its right
    let mut mesh = Mesh::default();
    let (v, w) = (Vec3::new, Vec2::new);
    let half = |x: f32| [v(x, 0.5, 0.0), v(x, -0.5, 0.0), v(x + 0.5, -0.5, 0.0), v(x + 0.5, 0.5, 0.0)];
    let island = |u: f32| [w(u, 0.0), w(u, 0.5), w(u + 0.25, 0.5), w(u + 0.25, 0.0)];
    quad(&mut mesh, half(-0.5), island(0.0));
    quad(&mut mesh, half(0.0), island(0.5));
    mesh.submeshes.push(SubMesh { name: "wall".into(), material: 0, start: 0, count: mesh.indices.len() as u32 });
    // a dab of radius 0.1 (6.4 texels) 0.05 left of the joint, mirrored to y = -0.25 → 0.25
    let stamp = |alignment: TipAlignment| {
        let mut stroke = stroke(StrokeSpace::Uv, &[[0.225, 0.375]]);
        stroke.copies = 1;
        stroke.copy_matrix = Mat4::from_scale(Vec3::new(1.0, -1.0, 1.0)).to_cols_array();
        let mut s = step(PaintMode::Paint, vec![stroke]);
        (s.brush.radius, s.brush.alignment) = (0.1, alignment);
        s
    };
    let at = |out: &[Result<ReplayedPixels, String>], u: f32, v: f32| mask_at(&out[0], (u * RES as f32) as u32, (v * RES as f32) as u32).1;
    let flat = replay(&mesh, &[job_of(stamp(TipAlignment::Uv))]);
    // half the texture is a unit of the wall
    for (space, radius) in [(SizeSpace::Object, 0.1), (SizeSpace::Texture, 0.05), (SizeSpace::Viewport, 0.05)] {
        let mut s = stamp(TipAlignment::Tangent);
        (s.brush.size_space, s.brush.radius) = (space, radius);
        let laid = replay(&mesh, &[job_of(s)]);
        for y in [0.375, 0.125] {
            assert!(at(&laid, 0.225, y) > 0.9 && at(&flat, 0.225, y) > 0.9, "under the dab and its copy");
            assert!(at(&laid, 0.505, y) > 0.9, "over the joint, on the other island");
            assert_eq!((at(&laid, 0.56, y), at(&flat, 0.505, y)), (0.0, 0.0), "not past its radius, nor from the texture");
        }
    }
    // a source stamped with it is read in the square of the dab on the mesh
    let (set, s) = (wall_set(&mesh), stamp(TipAlignment::Tangent));
    let mut canvas = StrokeCanvas::new(RES, RES);
    let tip = Tip::of(&s.brush).unwrap();
    let dabs = lay_stamped_stroke(&set, &s.brush, &tip, &s.strokes[0], &mut canvas).unwrap();
    let texel = (RES / 2 + 1, RES * 3 / 8);
    // the texel's centre lies 1.5 / 64 right of the joint, 0.0734 of the dab's 0.2 from its centre
    let place = last_place(&set, &s.brush, &tip, &dabs, texel);
    assert!((place.uv[0] - 0.867).abs() < 0.001, "{place:?}");
    let s = stamp(TipAlignment::Uv);
    assert!(lay_stamped_stroke(&set, &s.brush, &Tip::of(&s.brush).unwrap(), &s.strokes[0], &mut canvas).is_none());
}

#[test]
fn a_2d_view_symmetry_copy_is_a_2d_view_dab_where_its_place_moves() {
    // a 2 × 2 wall on the texture's left half, and a small patch 0.02 in front of its right half on the texture's right
    let mut mesh = Mesh::default();
    let (v, w) = (Vec3::new, Vec2::new);
    quad(&mut mesh, [v(-1.0, 1.0, 0.0), v(-1.0, -1.0, 0.0), v(1.0, -1.0, 0.0), v(1.0, 1.0, 0.0)], [w(0.0, 0.0), w(0.0, 1.0), w(0.5, 1.0), w(0.5, 0.0)]);
    quad(&mut mesh, [v(0.3, 0.2, 0.02), v(0.3, -0.2, 0.02), v(0.7, -0.2, 0.02), v(0.7, 0.2, 0.02)], [w(0.6, 0.4), w(0.6, 0.6), w(0.9, 0.6), w(0.9, 0.4)]);
    mesh.submeshes.push(SubMesh { name: "walls".into(), material: 0, start: 0, count: mesh.indices.len() as u32 });
    // a dab on the wall at x = -0.5, mirrored to x = 0.5: on the wall, the patch in front of it within the dab's 0.1
    let mut s = stroke(StrokeSpace::Uv, &[[0.125, 0.5]]);
    s.copies = 1;
    s.copy_matrix = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)).to_cols_array();
    let mut job = mask_job(vec![s]);
    job.steps[0].brush.alignment = TipAlignment::Uv;
    let out = replay(&mesh, &[job]);
    let line = row(&out[0], RES / 2);
    assert!(line[(RES / 8) as usize] > 0.95, "the dab itself");
    assert!(line[(RES * 3 / 8) as usize] > 0.95, "its copy where the wall's mirrored place lies in the texture");
    assert_eq!(line[(RES * 3 / 4) as usize], 0.0, "the patch near the copy on the mesh stays clean");
}

#[test]
fn symmetry_copies_of_2d_view_strokes_land_on_the_mesh() {
    let mesh = wall();
    // a dab left of the centre in the texture: the wall's x runs with the texture's u
    let mut s = stroke(StrokeSpace::Uv, &[[0.25, 0.5]]);
    s.copies = 1;
    s.copy_matrix = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)).to_cols_array();
    let out = replay(&mesh, &[mask_job(vec![s])]);
    let c = RES / 2;
    let line = row(&out[0], c);
    assert!(line[(RES / 4) as usize] > 0.95, "the dab itself");
    assert!(line[(RES * 3 / 4) as usize] > 0.95, "its mirror on the other side");
    assert_eq!(line[c as usize], 0.0);
}

#[test]
fn a_stencil_limits_the_stroke_on_its_view() {
    let mesh = wall();
    // left half of the image white, right half black, spanning the view
    let stencil = ReplayStencil {
        image: StencilImage::Image { width: 8, height: 1, values: Arc::from(vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]) },
        matrix: [0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.5, 1.0],
    };
    for (space, points) in [(StrokeSpace::Uv, [[0.2, 0.5], [0.8, 0.5]]), (camera(Vec3::Y), [[-0.3, 0.0], [0.3, 0.0]])] {
        let mut s = step(PaintMode::Paint, vec![stroke(space.clone(), &points)]);
        s.stencil = Some(ReplayStencil { matrix: on_view(&space, stencil.matrix), ..stencil.clone() });
        let out = replay(&mesh, &[job_of(s)]);
        let line = row(&out[0], RES / 2);
        assert!(line[40] > 0.95, "painted through the white half: {}", line[40]);
        assert!(line[(RES - 40) as usize] < 0.01, "held back by the black half: {}", line[(RES - 40) as usize]);
    }
}

#[test]
fn a_stencil_limits_each_dab() {
    let mesh = wall();
    // square dabs half their width apart: two on each texel of the stroke's middle, each let through by half
    for (spacing, expected) in [(1.0, 0.5), (0.5, 0.75)] {
        let mut s = step(PaintMode::Paint, vec![stroke(StrokeSpace::Uv, &[[0.2, 0.5], [0.8, 0.5]])]);
        s.brush.spacing = spacing;
        s.brush.tip = ReplayTip::Image { width: 1, height: 1, values: Arc::from(vec![1.0]) };
        s.stencil = Some(ReplayStencil { image: StencilImage::Uniform(0.5), matrix: [0.0; 9] });
        let line = row(&replay(&mesh, &[job_of(s)])[0], RES / 2);
        let middle = line[(RES / 2 - 3) as usize];
        assert!((middle - expected).abs() < 0.01, "dabs {spacing} of their width apart: {middle}");
    }
}

#[test]
fn a_stencil_finer_than_the_texture_is_read_minified() {
    let mesh = wall();
    // black and white columns, 15 to a texel in the 2D view (fewer through the camera): read at single points they
    // alternate from texel to texel
    let width = RES * 15;
    let columns: Arc<[f32]> = (0..width * width).map(|i| (i % width % 2) as f32).collect();
    let stencil = ReplayStencil { image: StencilImage::Image { width, height: width, values: columns }, matrix: [0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.5, 1.0] };
    // one dab: more would fill in the grey
    for (space, point) in [(StrokeSpace::Uv, [0.5, 0.5]), (camera(Vec3::Y), [0.0, 0.0])] {
        let mut s = step(PaintMode::Paint, vec![stroke(space.clone(), &[point])]);
        s.brush.radius = 0.2;
        s.brush.tip = ReplayTip::Image { width: 1, height: 1, values: Arc::from(vec![1.0]) };
        s.stencil = Some(ReplayStencil { matrix: on_view(&space, stencil.matrix), ..stencil.clone() });
        let line = row(&replay(&mesh, &[job_of(s)])[0], RES / 2);
        for x in RES / 2 - 8..RES / 2 + 8 {
            assert!((line[x as usize] - 0.5).abs() < 0.05, "texel {x}: {}", line[x as usize]);
        }
    }
}

#[test]
fn a_dynamic_alpha_lays_its_stamps_in_turn() {
    let mesh = wall();
    let full = ReplayTip::Image { width: 1, height: 1, values: Arc::from(vec![1.0]) };
    let empty = ReplayTip::Image { width: 1, height: 1, values: Arc::from(vec![0.0]) };
    // dabs a diameter apart along the row: every other one lays the empty stamp
    let mut s = step(PaintMode::Paint, vec![stroke(StrokeSpace::Uv, &[[0.2, 0.5], [0.8, 0.5]])]);
    (s.brush.spacing, s.brush.radius) = (1.0, 0.05);
    s.brush.tip = full.clone();
    s.brush.cycle = vec![full, empty];
    let out = replay(&mesh, &[job_of(s)]);
    let line = row(&out[0], RES / 2);
    // dabs 6.4 texels wide every 6.4 texels from texel 25.6: the first laid, the second not, the third laid
    let at = |k: f32| line[(25.6 + 6.4 * k) as usize];
    assert!(at(0.0) > 0.95 && at(1.0) < 0.01 && at(2.0) > 0.95, "{} {} {}", at(0.0), at(1.0), at(2.0));
}

/// A job painting a band down the texture at `u` (2D view, or its place through the camera), then smudging along
/// `smudge` in `space`.
fn smudge_job(target: ReplayTarget, space: StrokeSpace, band: [[f32; 2]; 2], smudge: [[f32; 2]; 2]) -> ReplayJob {
    let mut paint = step(PaintMode::Paint, vec![stroke(space.clone(), &band)]);
    paint.brush.radius = 0.25;
    let mut smudging = step(PaintMode::Smudge, vec![stroke(space, &smudge)]);
    smudging.values = vec![(Channel::BaseColor, [0.0; 3], 1.0)];
    (smudging.brush.spacing, smudging.brush.culling) = (0.05, None);
    ReplayJob { target, label: "test".into(), steps: vec![paint, smudging], laid: Vec::new(), ground: Vec::new() }
}

#[test]
fn a_smudge_drags_what_the_steps_before_it_laid_in_both_views() {
    let mesh = wall();
    let c = RES / 2;
    // a band down the left of the wall (texels about 10 to 42), smudged to the right along the middle row
    let views =
        [(StrokeSpace::Uv, [[0.2, 0.2], [0.2, 0.8]], [[0.2, 0.5], [0.7, 0.5]]), (camera(Vec3::Y), [[-0.3, -0.3], [-0.3, 0.3]], [[-0.3, 0.0], [0.25, 0.0]])];
    for (space, band, along) in views {
        let out = replay(&mesh, &[smudge_job(ReplayTarget::Mask(LayerId(7)), space.clone(), band, along)]);
        let mut band_only = smudge_job(ReplayTarget::Mask(LayerId(7)), space.clone(), band, along);
        band_only.steps.truncate(1);
        let before = replay(&mesh, &[band_only]);
        let (dragged, untouched) = (mask_at(&out[0], 70, c), mask_at(&out[0], 70, c - 25));
        assert!(dragged.1 > 0.3 && (dragged.0 / dragged.1 - 0.5).abs() < 0.01, "{space:?}: the band's grey dragged right: {dragged:?}");
        assert_eq!(untouched.1, 0.0, "{space:?}: nothing off the smudge's path");
        assert!(mask_at(&before[0], 70, c).1 == 0.0, "{space:?}: the band alone does not reach there");
        // smudged the other way: the empty right drawn into the band thins it
        let back = replay(&mesh, &[smudge_job(ReplayTarget::Mask(LayerId(7)), space.clone(), band, [along[1], along[0]])]);
        let x = if space == StrokeSpace::Uv { 30 } else { 32 };
        assert!(mask_at(&back[0], x, c).1 < 0.9 * mask_at(&before[0], x, c).1, "{space:?}: {:?}", mask_at(&back[0], x, c));
    }
}

#[test]
fn a_smudge_moves_content_values_with_their_coverage_and_alone_moves_nothing() {
    let mesh = wall();
    let c = RES / 2;
    let out = replay(&mesh, &[smudge_job(ReplayTarget::Content(LayerId(3)), StrokeSpace::Uv, [[0.2, 0.2], [0.2, 0.8]], [[0.2, 0.5], [0.7, 0.5]])]);
    let Ok(ReplayedPixels::Content(images)) = &out[0] else { panic!("content: {:?}", out[0]) };
    let (channel, img) = &images[0];
    assert_eq!(*channel, Channel::BaseColor);
    let px: Vec<f32> = img.get(70, c).iter().map(|v| from_u16(*v)).collect();
    assert!(px[3] > 0.3 && (px[0] / px[3] - 1.0).abs() < 0.01 && px[1] < 0.01, "red dragged right, premultiplied: {px:?}");
    // a smudge with nothing laid before it in its job leaves the target empty
    let mut alone = smudge_job(ReplayTarget::Mask(LayerId(7)), StrokeSpace::Uv, [[0.2, 0.2], [0.2, 0.8]], [[0.2, 0.5], [0.7, 0.5]]);
    alone.steps.remove(0);
    let out = replay(&mesh, &[alone]);
    let Ok(ReplayedPixels::Mask(img)) = &out[0] else { panic!("a mask: {:?}", out[0]) };
    assert_eq!(img.allocated_count(), 0);
}

/// Base colour's red (straight) and coverage at texel `(x, y)`.
fn red_at(r: &Result<ReplayedPixels, String>, x: u32, y: u32) -> (f32, f32) {
    let Ok(ReplayedPixels::Content(images)) = r else { panic!("content: {r:?}") };
    let t = images.iter().find(|(c, _)| *c == Channel::BaseColor).map(|(_, i)| i.get(x, y)).unwrap_or_default();
    let cover = from_u16(t[3]);
    (from_u16(t[0]) / cover.max(1e-6), cover)
}

#[test]
fn a_clone_lays_what_lies_at_its_offset_on_the_view() {
    let mesh = wall();
    let c = RES / 2;
    // the ground: red growing along u
    let mut ramp = TileImage::new(RES, RES, 3);
    for y in 0..RES {
        for x in 0..RES {
            ramp.set(x, y, &[texturecraft_texel::to_u16((x as f32 + 0.5) / RES as f32), 0, 0]);
        }
    }
    let there = |x: f32| (x + 0.5) / RES as f32;
    let cloning = |space: StrokeSpace, points: &[[f32; 2]], clone: [f32; 2]| {
        let mut stroke = stroke(space, points);
        stroke.clone = clone;
        ReplayJob { target: ReplayTarget::Content(LayerId(7)), ..job_of(step(PaintMode::Clone, vec![stroke])) }
    };
    // 3D view: 0.2 of the view's half width is 0.2 · 5 · tan 20° of the wall, half of it in the texture
    let mut job = cloning(camera(Vec3::Y), &[[0.0, 0.0]], [0.2, 0.0]);
    job.ground = vec![(Channel::BaseColor, ramp.clone())];
    let shift = 0.2 * 5.0 * 20f32.to_radians().tan() * 0.5 * RES as f32;
    let (red, cover) = red_at(&replay(&mesh, &[job.clone()])[0], c, c);
    assert!(cover > 0.95 && (red - there(c as f32 + shift)).abs() < 0.005, "{red} {cover}");
    // an offset past the wall: nothing is seen there, nothing is laid
    job.steps[0].strokes[0].clone = [0.9, 0.0];
    assert_eq!(red_at(&replay(&mesh, &[job])[0], c, c).1, 0.0);
    // a symmetry copy sees with the view mirrored too: its offset points the other way
    let mut job = cloning(camera(Vec3::Y), &[[-0.3, 0.0]], [0.2, 0.0]);
    job.ground = vec![(Channel::BaseColor, ramp.clone())];
    job.steps[0].strokes[0].copies = 1;
    job.steps[0].strokes[0].copy_matrix = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)).to_cols_array();
    let out = replay(&mesh, &[job]);
    let left = c - (1.5 * shift).round() as u32;
    for (x, seen) in [(left, left as f32 + shift), (RES - 1 - left, (RES - 1 - left) as f32 - shift)] {
        let (red, cover) = red_at(&out[0], x, c);
        assert!(cover > 0.95 && (red - there(seen)).abs() < 0.005, "{x}: {red} {cover}");
    }
    // 2D view: the offset in the texture
    let mut job = cloning(StrokeSpace::Uv, &[[0.5, 0.5]], [-0.25, 0.0]);
    job.ground = vec![(Channel::BaseColor, ramp)];
    let (red, cover) = red_at(&replay(&mesh, &[job.clone()])[0], c, c);
    assert!(cover > 0.95 && (red - there(c as f32 - 0.25 * RES as f32)).abs() < 0.005, "{red} {cover}");
    // without a ground it reads the job's own strokes, with their coverage: one at the offset, nothing elsewhere
    job.ground.clear();
    let blank = red_at(&replay(&mesh, &[job.clone()])[0], c, c);
    assert_eq!(blank.1, 0.0);
    let mut dab = step(PaintMode::Paint, vec![stroke(StrokeSpace::Uv, &[[0.25, 0.5]])]);
    dab.values[0].1 = [0.6, 0.0, 0.0];
    job.steps.insert(0, dab);
    let (red, cover) = red_at(&replay(&mesh, &[job])[0], c, c);
    assert!(cover > 0.95 && (red - 0.6).abs() < 0.005, "{red} {cover}");
}

#[test]
fn projection_painting_lays_its_image_grey_on_the_view() {
    let mesh = wall();
    // the image: left half white, right half black, spanning the view
    let image = ReplayStencil {
        image: StencilImage::Image { width: 8, height: 1, values: Arc::from(vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]) },
        matrix: [0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.5, 1.0],
    };
    for (space, points) in [(StrokeSpace::Uv, [[0.2, 0.5], [0.8, 0.5]]), (camera(Vec3::Y), [[-0.3, 0.0], [0.3, 0.0]])] {
        let mut s = step(PaintMode::Paint, vec![stroke(space.clone(), &points)]);
        s.projection = Some(ReplayStencil { matrix: on_view(&space, image.matrix), ..image.clone() });
        let out = replay(&mesh, &[job_of(s)]);
        let (white, black) = (mask_at(&out[0], 40, RES / 2), mask_at(&out[0], RES - 40, RES / 2));
        assert!(white.1 > 0.95 && (white.0 - white.1).abs() < 0.01, "{space:?}: the image's white: {white:?}");
        assert!(black.1 > 0.95 && black.0 < 0.01, "{space:?}: its black, laid at full coverage: {black:?}");
    }
}

#[test]
fn projected_images_are_read_on_the_surface_the_stroke_painted() {
    // two walls side by side on the same UVs, the mesh's last triangles owning the texels
    let copies = |painted_first: bool| {
        let mut m = Mesh::default();
        let mut wall_at = |x: f32| {
            let corners = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)].map(|(a, b)| Vec3::new(x + a, b, 0.0));
            quad(&mut m, corners, [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)].map(|(u, v)| Vec2::new(u, v)));
        };
        let (painted, other) = (0.0, 1.5);
        for x in if painted_first { [painted, other] } else { [other, painted] } {
            wall_at(x);
        }
        m.submeshes = vec![SubMesh { name: "walls".into(), material: 0, start: 0, count: m.indices.len() as u32 }];
        m.materials = wall().materials;
        m
    };
    // white left of the painted wall's middle, black from there on, spanning the view
    let image = ReplayStencil {
        image: StencilImage::Image { width: 8, height: 1, values: Arc::from(vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]) },
        matrix: [0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.5, 1.0],
    };
    let painted = |painted_first: bool, projected: bool| {
        let mut s = step(PaintMode::Paint, vec![stroke(camera(Vec3::Y), &[[-0.1, 0.0], [0.1, 0.0]])]);
        s.brush.radius = 0.3;
        if projected {
            s.projection = Some(image.clone())
        } else {
            s.stencil = Some(image.clone())
        }
        let out = replay(&copies(painted_first), &[job_of(s)]);
        [RES / 4, RES * 3 / 4].map(|x| mask_at(&out[0], x, RES / 2))
    };
    for projected in [true, false] {
        let own = painted(false, projected);
        assert!(own[0].1 > 0.5, "the wall under the pen owns its texels: {own:?}");
        assert!(own[1].0 < 0.01, "black right of the middle: {own:?}");
        assert_eq!(painted(true, projected), own, "another wall owns them");
    }
}

/// A path on the wall through `anchors` (mesh x, y) with the handles given between them (`out`, `in` per piece).
fn path_of(anchors: &[[f32; 2]], handles: &[[[f32; 2]; 2]]) -> ReplayPath {
    let p = |a: [f32; 2]| [a[0], a[1], 0.0];
    let pieces = anchors
        .windows(2)
        .zip(handles)
        .map(|(w, h)| PathPiece { points: [p(w[0]), p(h[0]), p(h[1]), p(w[1])], normals: [[0.0, 0.0, 1.0]; 2], size: [1.0; 2] })
        .collect();
    ReplayPath { pieces, anchor: None, seed: 0, copies: 0, copy_matrix: [0.0; 16] }
}

/// A straight path with a click's handles (a third of the way from each end).
fn line_path(from: [f32; 2], to: [f32; 2]) -> ReplayPath {
    let at = |k: f32| [from[0] + (to[0] - from[0]) * k, from[1] + (to[1] - from[1]) * k];
    path_of(&[from, to], &[[at(1.0 / 3.0), at(2.0 / 3.0)]])
}

/// The set of the wall for calling the path code directly.
fn wall_set(mesh: &Mesh) -> SetMesh {
    SetMesh::new(&ReplayScene::square(mesh, 0, RES)).unwrap()
}

/// Mesh coordinates of texel positions measured on a 2 × 2 sheet at 512.
fn from_texels(t: [f32; 2]) -> [f32; 2] {
    [t[0] / 256.0 - 1.0, 1.0 - t[1] / 256.0]
}

#[test]
#[allow(clippy::excessive_precision, reason = "the coordinates as the file stores them")]
fn path_dabs_follow_the_curve_by_its_length() {
    let mesh = wall();
    let set = wall_set(&mesh);
    let tip = Tip::of(&brush(0.05)).unwrap();
    let mut b = brush(0.05);
    b.size_pressure = Some(0.05);
    // three clicks with the handles the reference app placed; its dab centres at spacing 300 % (texels of 512, measured)
    let arch = path_of(
        &[[-0.34138179, 0.0], [0.0, 0.36623982], [0.34138179, 0.0]],
        &[[[-0.26959929, 0.15066466], [-0.16689089, 0.36623982]], [[0.16689089, 0.36623982], [0.26959929, 0.15066466]]],
    );
    b.spacing = 3.0;
    let dabs = path_dabs(&set, &b, &tip, &arch);
    let measured = [[168.62, 256.02], [207.1, 189.78], [274.32, 165.81], [325.73, 220.93]];
    assert_eq!(dabs.len(), measured.len());
    for (d, m) in dabs.iter().zip(measured) {
        let m = from_texels(m);
        assert!((d.center.x - m[0]).abs() < 0.15 / 256.0 && (d.center.y - m[1]).abs() < 0.15 / 256.0, "{} vs {m:?}", d.center);
        assert!(d.center.z.abs() < 1e-5 && (d.radius - 0.05).abs() < 1e-6);
    }
    // a straight path: steps of spacing × diameter from the first anchor, none forced onto the last
    b.spacing = 1.5;
    let xs: Vec<f32> = path_dabs(&set, &b, &tip, &line_path([-0.34138179, 0.0], [0.34138179, 0.0])).iter().map(|d| d.center.x).collect();
    assert_eq!(xs.len(), 5);
    for (x, m) in xs.iter().zip([168.62, 207.03, 245.43, 283.83, 322.23]) {
        assert!((x - from_texels([m, 0.0])[0]).abs() < 0.15 / 256.0, "{xs:?}");
    }
    // one anchor: one dab
    let one = ReplayPath { pieces: vec![], anchor: Some(([0.1, 0.2, 0.0], [0.0, 0.0, 1.0], 1.0)), seed: 0, copies: 0, copy_matrix: [0.0; 16] };
    assert_eq!(path_dabs(&set, &b, &tip, &one).len(), 1);
}

#[test]
fn a_path_off_the_surface_lays_its_dabs_along_the_curve_s_normal() {
    let mesh = wall();
    let set = wall_set(&mesh);
    let mut b = brush(0.05);
    b.spacing = 2.0;
    let tip = Tip::of(&b).unwrap();
    // a straight path 0.05 over the wall, its anchors' normals leaning towards +x: each dab lies where the normal
    // meets the wall, 0.05 · 0.6 / 0.8 = 0.0375 short of the point under the curve
    let mut path = line_path([-0.5, 0.0], [0.5, 0.0]);
    for piece in &mut path.pieces {
        for p in &mut piece.points {
            p[2] = 0.05;
        }
        piece.normals = [[0.6, 0.0, 0.8]; 2];
    }
    let dabs = path_dabs(&set, &b, &tip, &path);
    assert_eq!(dabs.len(), 5);
    for (k, d) in dabs.iter().enumerate() {
        let under = -0.5 + 0.2 * k as f32;
        assert!((d.center.x - (under - 0.0375)).abs() < 1e-4 && d.center.z.abs() < 1e-5, "dab {k}: {}", d.center);
    }
    // a normal along the wall meets nothing: the nearest point
    for piece in &mut path.pieces {
        piece.normals = [[1.0, 0.0, 0.0]; 2];
    }
    assert!((path_dabs(&set, &b, &tip, &path)[1].center.x + 0.3).abs() < 1e-4);
}

#[test]
fn replayed_dabs_reach_along_the_surface_and_live_painting_keeps_the_plane() {
    let mesh = wall();
    let set = wall_set(&mesh);
    let mut b = brush(0.1);
    let tip = Tip::of(&b).unwrap();
    assert_eq!(raster_ctx(&set, &b, Some(Vec3::Z), tip.shape()).reach, Reach::Round { slack: 0.75 });
    // painted at half the file's own resolution, its texels are half as wide as the ones here
    let half = SetMesh::new(&ReplayScene { texel: 0.5, ..ReplayScene::square(&set.mesh, 0, RES) }).unwrap();
    assert_eq!(raster_ctx(&half, &b, Some(Vec3::Z), tip.shape()).reach, Reach::Round { slack: 0.375 });
    b.alignment = TipAlignment::Camera;
    assert_eq!(raster_ctx(&set, &b, Some(Vec3::Z), tip.shape()).reach, Reach::Fading { eye: Some(Vec3::Z), slack: 0.75 });
    assert_eq!(Reach::default(), Reach::Plane);
}

#[test]
fn path_dabs_lie_along_the_path_shrink_off_the_surface_and_take_symmetry() {
    let mesh = wall();
    let set = wall_set(&mesh);
    let tip = Tip::of(&brush(0.05)).unwrap();
    let b = brush(0.05);
    let dabs = path_dabs(&set, &b, &tip, &line_path([-0.5, 0.0], [0.5, 0.0]));
    // the tip lies along the path (x along it, its top up the wall) unless the brush says where its top points
    assert!(dabs[0].tangent.abs_diff_eq(Vec3::X, 1e-5) && dabs[0].bitangent.abs_diff_eq(Vec3::Y, 1e-5), "{:?}", dabs[0]);
    let mut turned = b.clone();
    turned.up = Some([1.0, 0.0, 0.0]);
    let d = path_dabs(&set, &turned, &tip, &line_path([-0.5, 0.0], [0.5, 0.0]));
    assert!(d[0].bitangent.abs_diff_eq(Vec3::X, 1e-5), "its top towards the up direction: {:?}", d[0]);
    let mut follows = turned.clone();
    follows.follow = true;
    let d = path_dabs(&set, &follows, &tip, &line_path([-0.5, 0.0], [0.5, 0.0]));
    assert!(d[0].bitangent.abs_diff_eq(Vec3::X, 1e-5), "following the path, its top ahead: {:?}", d[0]);
    // a path 0.07 above the wall: dabs r·√(1 − (0.07 / 1.75r)²) = 0.6·r; 0.1 above: none
    let lift = |path: ReplayPath, z: f32| ReplayPath {
        pieces: path.pieces.iter().map(|p| PathPiece { points: p.points.map(|q| [q[0], q[1], z]), ..*p }).collect(),
        ..path
    };
    let high = path_dabs(&set, &b, &tip, &lift(line_path([-0.5, 0.0], [0.5, 0.0]), 0.07));
    assert!(!high.is_empty() && high.iter().all(|d| (d.radius - 0.03).abs() < 1e-4 && d.center.z.abs() < 1e-5), "{:?}", high[0]);
    assert!(path_dabs(&set, &b, &tip, &lift(line_path([-0.5, 0.0], [0.5, 0.0]), 0.1)).is_empty());
    // symmetry: the recorded matrix applied to every dab
    let mut mirrored = line_path([0.2, 0.3], [0.6, 0.3]);
    mirrored.copies = 1;
    mirrored.copy_matrix = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)).to_cols_array();
    let d = path_dabs(&set, &b, &tip, &mirrored);
    let n = d.len() / 2;
    assert!(n > 0 && d.len() == 2 * n);
    assert!(d[n].center.abs_diff_eq(Vec3::new(-d[0].center.x, d[0].center.y, 0.0), 1e-5));
}

#[test]
fn path_strokes_and_ribbons_paint_into_their_target() {
    let mesh = wall();
    let c = RES / 2;
    // a brush along a path, after the step's strokes
    let mut s = step(PaintMode::Paint, vec![]);
    s.brush.radius = 0.05;
    s.paths = vec![line_path([-0.5, 0.0], [0.5, 0.0])];
    let out = replay(&mesh, &[job_of(s.clone())]);
    let (grey, cover) = mask_at(&out[0], c, c);
    assert!(cover > 0.95 && (grey - 0.5 * cover).abs() < 0.01, "{grey} {cover}");
    assert!(mask_at(&out[0], c - 30, c).1 > 0.9 && mask_at(&out[0], c, c - 6).1 == 0.0);
    // a ribbon: a band 0.2 wide (6.4 texels either side), a square tip repeated in copies with gaps between them
    s.ribbon = Some(ReplayRibbon { width: 0.2, copy: 0.2, tiling: Tiling::Repeat, depth: 0.1 });
    s.brush.tip = ReplayTip::Image { width: 4, height: 1, values: Arc::from(vec![0.0, 1.0, 1.0, 0.0]) };
    let out = replay(&mesh, &[job_of(s.clone())]);
    let along = row(&out[0], c);
    assert!(along.iter().filter(|v| **v > 0.9).count() > 12, "{along:?}");
    // copies of 0.2 along a path 1 long: five, each with a gap at both ends (texels 32..96)
    let gaps = (33..95).filter(|x| along[*x as usize] < 0.1).count();
    assert!(gaps >= 8, "{along:?}");
    assert!(mask_at(&out[0], c, c + 5).1 > 0.5 || mask_at(&out[0], c + 2, c + 5).1 > 0.5, "the band's width");
    assert_eq!(mask_at(&out[0], c, c + 8).1, 0.0);
    // content targets take the band too
    let content = ReplayJob { target: ReplayTarget::Content(LayerId(3)), label: String::new(), steps: vec![s], laid: Vec::new(), ground: Vec::new() };
    let Ok(ReplayedPixels::Content(images)) = &replay(&mesh, &[content])[0] else { panic!("content") };
    assert!(images.iter().any(|(ch, img)| *ch == Channel::BaseColor && from_u16(img.get(c + 1, c)[3]) > 0.5));
}

/// An image source 16 × 16 (grey, linear): `value(x, y)` per pixel.
fn image_source(value: impl Fn(u32, u32) -> f32) -> ReplaySource {
    let rgba = (0..256u32).map(|i| [value(i % 16, i / 16); 3]).map(|v| [v[0], v[1], v[2], 1.0]).collect();
    let image = texturecraft_compose::ImageRes::new(16, 16, rgba, false);
    ReplaySource::Texels(Arc::new(ReplayTexels::Image(Arc::new(image))))
}

/// Dark on the image's left half, bright on its right.
fn halves(x: u32, _y: u32) -> f32 {
    if x < 8 { 0.2 } else { 0.8 }
}

/// A content job painting roughness from `source` (and nothing else).
fn source_job(mut s: ReplayStep, source: ReplaySource) -> ReplayJob {
    s.values.clear();
    s.sources = vec![(Channel::Roughness, source, 1.0)];
    ReplayJob { target: ReplayTarget::Content(LayerId(3)), label: "test".into(), steps: vec![s], laid: Vec::new(), ground: Vec::new() }
}

/// Roughness (straight value, coverage) at texel `(x, y)`.
fn roughness_at(r: &Result<ReplayedPixels, String>, x: u32, y: u32) -> (f32, f32) {
    let Ok(ReplayedPixels::Content(images)) = r else { panic!("content: {r:?}") };
    let Some((_, img)) = images.iter().find(|(c, _)| *c == Channel::Roughness) else { return (0.0, 0.0) };
    let t = img.get(x, y);
    let cover = from_u16(t[1]);
    (if cover > 0.0 { from_u16(t[0]) / cover } else { 0.0 }, cover)
}

/// `texel`'s place in the square of the last of `dabs` that paints it.
fn last_place(set: &SetMesh, brush: &ReplayBrush, tip: &Tip, dabs: &[Dabs], texel: (u32, u32)) -> Place {
    let each = dabs.iter().flat_map(|batch| (0..batch.len()).filter_map(|i| batch.texels(set, brush, tip, 0, i)));
    each.flat_map(|(_, reached)| reached).filter(|r| r.texel == texel).last().unwrap().place
}

#[test]
fn a_brush_painting_an_image_lays_it_texel_for_texel() {
    let mesh = wall();
    let c = RES / 2;
    // the image: dark on the texture's left half, bright on its right; a stroke across the middle
    let job = source_job(step(PaintMode::Paint, vec![stroke(StrokeSpace::Uv, &[[0.2, 0.5], [0.8, 0.5]])]), image_source(halves));
    let out = replay(&mesh, &[job]);
    let (left, right) = (roughness_at(&out[0], 40, c), roughness_at(&out[0], 90, c));
    assert!(left.1 > 0.95 && (left.0 - 0.2).abs() < 0.01, "{left:?}");
    assert!(right.1 > 0.95 && (right.0 - 0.8).abs() < 0.01, "{right:?}");
    assert_eq!(roughness_at(&out[0], c, c - 20).1, 0.0, "only where the stroke reaches");
    // an image's alpha scales the coverage
    let mut half = image_source(|_, _| 0.5);
    if let ReplaySource::Texels(t) = &mut half
        && let ReplayTexels::Image(i) = Arc::make_mut(t)
    {
        Arc::make_mut(i).rgba.iter_mut().for_each(|p| p[3] = 0.5);
    }
    let out = replay(&mesh, &[source_job(step(PaintMode::Paint, vec![stroke(StrokeSpace::Uv, &[[0.2, 0.5], [0.8, 0.5]])]), half)]);
    assert!((roughness_at(&out[0], 40, c).1 - 0.5).abs() < 0.02);
}

#[test]
fn a_graph_source_paints_its_render_and_one_that_failed_fails_the_job() {
    let mesh = wall();
    let c = RES / 2;
    // a render of the texture's size: 0.3 above the middle row, 0.7 below
    let mut out_img = TileImage::new(RES, RES, 4);
    for y in 0..RES {
        for x in 0..RES {
            let v = if y < c { 0.3 } else { 0.7 };
            out_img.set(x, y, &[texturecraft_texel::to_u16(v), 0, 0, 65535]);
        }
    }
    let cooked = Arc::new(texturecraft_compose::Cooked::new(BTreeMap::from([("o".to_string(), out_img)]), Default::default()));
    let graph = ReplaySource::Texels(Arc::new(ReplayTexels::Graph { cooked, output: Some("o".into()), alpha: None }));
    let up_down = stroke(StrokeSpace::Uv, &[[0.5, 0.2], [0.5, 0.8]]);
    let out = replay(&mesh, &[source_job(step(PaintMode::Paint, vec![up_down.clone()]), graph)]);
    assert!((roughness_at(&out[0], c, 40).0 - 0.3).abs() < 0.01 && (roughness_at(&out[0], c, 90).0 - 0.7).abs() < 0.01);
    let failed = source_job(step(PaintMode::Paint, vec![up_down]), ReplaySource::Failed("did not render".into()));
    assert_eq!(replay(&mesh, &[failed])[0].as_ref().err().map(String::as_str), Some("did not render"));
}

#[test]
fn a_source_along_a_ribbon_is_read_at_each_texels_place_on_the_band() {
    let mesh = wall();
    let c = RES / 2;
    let mut s = step(PaintMode::Paint, vec![]);
    s.paths = vec![line_path([-0.5, 0.0], [0.5, 0.0])];
    s.ribbon = Some(ReplayRibbon { width: 0.2, copy: 0.2, tiling: Tiling::Repeat, depth: 0.1 });
    s.brush.tip = ReplayTip::Image { width: 1, height: 1, values: Arc::from(vec![1.0]) };
    // dark on each copy's first half, bright on its second: five copies along the path switch nine times
    let out = replay(&mesh, &[source_job(s.clone(), image_source(halves))]);
    let along: Vec<f32> = (33..95).map(|x| roughness_at(&out[0], x, c).0).collect();
    let switches = along.windows(2).filter(|w| (w[0] - 0.5).signum() != (w[1] - 0.5).signum()).count();
    assert!((8..=10).contains(&switches), "{along:?}");
    // across the band: the image's top row on the path's left (up the wall), its bottom row on its right
    let out = replay(&mesh, &[source_job(s, image_source(|_, y| if y < 8 { 0.2 } else { 0.8 }))]);
    assert!(roughness_at(&out[0], c, c - 4).0 < 0.4 && roughness_at(&out[0], c, c + 4).0 > 0.6);
}

#[test]
fn a_source_along_path_dabs_is_read_in_the_last_dabs_square() {
    let mesh = wall();
    let c = RES / 2;
    let mut s = step(PaintMode::Paint, vec![]);
    s.brush.radius = 0.1;
    s.brush.spacing = 3.0;
    s.brush.tip = ReplayTip::Image { width: 1, height: 1, values: Arc::from(vec![1.0]) };
    // dabs 0.6 apart from x = −0.6: at texels 25.6, 64 and 102.4, 6.4 texels a side; each reads the image over its square
    s.paths = vec![line_path([-0.6, 0.0], [0.7, 0.0])];
    let out = replay(&mesh, &[source_job(s.clone(), image_source(halves))]);
    for centre in [c - 38, c, c + 38] {
        let (l, r) = (roughness_at(&out[0], centre - 4, c), roughness_at(&out[0], centre + 3, c));
        assert!(l.1 > 0.9 && (l.0 - 0.2).abs() < 0.05 && (r.0 - 0.8).abs() < 0.05, "{centre}: {l:?} {r:?}");
    }
    // a mask painted with a graph along the path reads its grey the same way
    let mut m = s;
    m.mask_source = Some(image_source(halves));
    let out = replay(&mesh, &[job_of(m)]);
    let (grey, cover) = mask_at(&out[0], c + 3, c);
    assert!(cover > 0.9 && (grey / cover - 0.8).abs() < 0.05, "{grey} {cover}");
}

#[test]
fn a_normal_stamped_with_a_dab_turns_and_mirrors_with_it() {
    // a render bright on its right half, whose normals lean to its right
    let image = |value: &dyn Fn(u32) -> [f32; 3]| {
        let mut out = TileImage::new(16, 16, 4);
        for (x, y) in (0..16).flat_map(|x| (0..16).map(move |y| (x, y))) {
            let [r, g, b] = value(x).map(texturecraft_texel::to_u16);
            out.set(x, y, &[r, g, b, 65535]);
        }
        out
    };
    let outputs = [("grey", image(&|x| [if x < 8 { 0.0 } else { 1.0 }; 3])), ("normal", image(&|_| [0.9, 0.5, 0.8])), ("cover", image(&|_| [1.0; 3]))];
    let cooked = Arc::new(texturecraft_compose::Cooked::new(outputs.map(|(n, i)| (n.to_string(), i)).into(), Default::default()));
    let graph = |output: &str| {
        let alpha = Some("cover".to_string());
        ReplaySource::Texels(Arc::new(ReplayTexels::Graph { cooked: cooked.clone(), output: Some(output.into()), alpha }))
    };
    let mut mirrored = wall();
    mirrored.uvs.iter_mut().for_each(|uv| uv.x = 1.0 - uv.x);
    let c = RES / 2;
    for (mesh, turn, lean) in
        [(wall(), 0.0, [1.0, 0.0]), (wall(), 0.5, [0.0, -1.0]), (wall(), 1.0, [-1.0, 0.0]), (mirrored.clone(), 0.0, [-1.0, 0.0]), (mirrored, 0.5, [0.0, -1.0])]
    {
        let mut s = step(PaintMode::Paint, vec![stroke(camera(Vec3::Y), &[[0.0, 0.0]])]);
        s.brush.tip = ReplayTip::Image { width: 1, height: 1, values: Arc::from(vec![1.0]) };
        (s.brush.radius, s.brush.rotation) = (0.2, turn * std::f32::consts::PI);
        let mut job = source_job(s, graph("grey"));
        job.steps[0].sources.push((Channel::Normal, graph("normal"), 1.0));
        let out = replay(&mesh, &[job]);
        let Ok(ReplayedPixels::Content(images)) = &out[0] else { panic!("content") };
        let normal = &images.iter().find(|(c, _)| *c == Channel::Normal).unwrap().1;
        let n = normal.get(c + 2, c + 2);
        let n = [0, 1, 2].map(|i| from_u16(n[i]) / from_u16(n[3]));
        // which way the image's right runs on the texture (v up)
        let bright = |x: i32, y: i32| roughness_at(&out[0], c.strict_add_signed(x * 6), c.strict_add_signed(-y * 6)).0;
        let right = [bright(1, 0) - bright(-1, 0), bright(0, 1) - bright(0, -1)].map(f32::round);
        assert_eq!(right, lean, "{turn}");
        let expected = [0.5 + 0.4 * lean[0], 0.5 + 0.4 * lean[1], 0.8];
        assert!(n.iter().zip(expected).all(|(a, b)| (a - b).abs() < 0.02), "{turn}: {n:?}, the image's right {lean:?}");
    }
}

#[test]
fn a_stamped_graph_stays_where_later_dabs_do_not_cover_and_changes_from_dab_to_dab() {
    // two renders covering the left quarter of a dab's square, one dark, one bright
    let render = |value: f32| {
        let image = |v: &dyn Fn(u32) -> f32| {
            let mut out = TileImage::new(16, 16, 4);
            for (x, y) in (0..16).flat_map(|x| (0..16).map(move |y| (x, y))) {
                out.set(x, y, &[texturecraft_texel::to_u16(v(x)), 0, 0, 65535]);
            }
            out
        };
        let outputs = BTreeMap::from([("grey".to_string(), image(&|_| value)), ("cover".to_string(), image(&|x| if x < 4 { 1.0 } else { 0.0 }))]);
        Arc::new(texturecraft_compose::Cooked::new(outputs, Default::default()))
    };
    let stamps = vec![render(0.2), render(0.8)];
    let source = |grey: Option<MaskGrey>| {
        let (output, alpha) = (Some("grey".to_string()), Some("cover".to_string()));
        ReplaySource::Texels(Arc::new(ReplayTexels::Stamps { stamps: stamps.clone(), drawn_start: false, grey, output, alpha }))
    };
    // dabs 25.6 texels across, each half of that from the last
    let mut s = step(PaintMode::Paint, vec![stroke(camera(Vec3::Y), &[[-0.3, 0.0], [0.3, 0.0]])]);
    s.brush.tip = ReplayTip::Image { width: 1, height: 1, values: Arc::from(vec![1.0]) };
    (s.brush.radius, s.brush.spacing) = (0.2, 0.5);
    // the stripes along the middle row: the value and coverage of each (a render repeats, so a stripe shows faintly at the
    // far side of its square)
    let stripes = |texel: &dyn Fn(u32) -> (f32, f32)| {
        let mut out: Vec<(f32, f32)> = Vec::new();
        let mut inside = false;
        for (value, cover) in (0..RES).map(texel) {
            match out.last_mut() {
                Some(last) if inside && cover > last.1 => *last = (value, cover),
                _ if !inside && cover > 0.3 => out.push((value, cover)),
                _ => {}
            }
            inside = cover > 0.3;
        }
        out
    };
    let near = |found: &[(f32, f32)], values: [f32; 2], cover: f32| {
        assert!(found.len() >= 5, "a stripe for every dab: {found:?}");
        for (i, (v, a)) in found.iter().enumerate() {
            assert!((v - values[i % 2]).abs() < 0.01 && (a - cover).abs() < 0.02, "stripe {i} of {found:?}");
        }
    };
    let out = replay(&wall(), &[source_job(s.clone(), source(None))]);
    near(&stripes(&|x| roughness_at(&out[0], x, RES / 2)), [0.2, 0.8], 1.0);
    // through a stencil
    let mut half = s.clone();
    half.stencil = Some(ReplayStencil { image: StencilImage::Uniform(0.5), matrix: Mat3::IDENTITY.to_cols_array() });
    let out = replay(&wall(), &[source_job(half, source(None))]);
    near(&stripes(&|x| roughness_at(&out[0], x, RES / 2)), [0.2, 0.8], 0.5);
    // a colour's grey in a mask: the mean of its red, the only one here, as it is or in linear light
    let light = texturecraft_texel::srgb_to_linear;
    for (grey, values) in [(MaskGrey::Mean, [0.2, 0.8]), (MaskGrey::LightMean, [light(0.2), light(0.8)])] {
        let mut job = mask_job(vec![]);
        s.mask_source = Some(source(Some(grey)));
        job.steps = vec![s.clone()];
        let out = replay(&wall(), &[job]);
        let texel = |x| {
            let (grey, cover) = mask_at(&out[0], x, RES / 2);
            (3.0 * grey, cover)
        };
        near(&stripes(&texel), values, 1.0);
    }
}

#[test]
fn a_graph_stamped_into_small_dabs_is_read_prefiltered() {
    let mesh = wall();
    let c = RES / 2;
    // a render of stripes one pixel wide, 200 a side: a dab 12.8 texels across holds 15.6 of its pixels in each texel
    let mut stripes = TileImage::new(200, 200, 4);
    for y in 0..200 {
        for x in 0..200 {
            stripes.set(x, y, &[texturecraft_texel::to_u16(if x % 2 == 0 { 0.0 } else { 1.0 }), 0, 0, 65535]);
        }
    }
    let cooked = Arc::new(texturecraft_compose::Cooked::new(BTreeMap::from([("o".to_string(), stripes)]), Default::default()));
    let graph = ReplaySource::Texels(Arc::new(ReplayTexels::Graph { cooked, output: Some("o".into()), alpha: None }));
    let mut s = step(PaintMode::Paint, vec![]);
    s.brush.radius = 0.1;
    s.brush.spacing = 3.0;
    s.brush.tip = ReplayTip::Image { width: 1, height: 1, values: Arc::from(vec![1.0]) };
    s.paths = vec![line_path([-0.6, 0.0], [0.7, 0.0])];
    // each texel's size in the dab's square: one texel of the 12.8
    let set = wall_set(&mesh);
    let tip = Tip::of(&s.brush).unwrap();
    let dabs = path_dabs(&set, &s.brush, &tip, &s.paths[0]);
    let at = last_place(&set, &s.brush, &tip, &[Dabs::Mesh(dabs, None)], (c, c));
    assert!((at.footprint - 1.0 / 12.8).abs() < 0.01, "{at:?}");
    // the stripes average out to their grey instead of reading as noise
    let out = replay(&mesh, &[source_job(s, graph)]);
    for x in c - 4..=c + 4 {
        let (v, cover) = roughness_at(&out[0], x, c);
        assert!(cover > 0.9 && (v - 0.5).abs() < 0.05, "{x}: {v} {cover}");
    }
}

#[test]
fn projection_painting_on_content_lays_each_channels_source_on_the_view() {
    let mesh = wall();
    // the image spans the view, its left half dark: in the 2D view the texture's left, in the 3D view the wall's left
    for (space, points) in [(StrokeSpace::Uv, [[0.2, 0.5], [0.8, 0.5]]), (camera(Vec3::Y), [[-0.3, 0.0], [0.3, 0.0]])] {
        let mut s = step(PaintMode::Paint, vec![stroke(space.clone(), &points)]);
        s.placed = Some(on_view(&space, [0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.5, 1.0]));
        let out = replay(&mesh, &[source_job(s.clone(), image_source(halves))]);
        let (dark, bright) = (roughness_at(&out[0], 40, RES / 2), roughness_at(&out[0], RES - 40, RES / 2));
        assert!(dark.1 > 0.95 && (dark.0 - 0.2).abs() < 0.02, "{space:?}: {dark:?}");
        assert!(bright.1 > 0.95 && (bright.0 - 0.8).abs() < 0.02, "{space:?}: {bright:?}");
        // an image placed on the view's right half only: nothing on its left
        s.placed = Some(on_view(&space, [0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 1.0]));
        let out = replay(&mesh, &[source_job(s, image_source(halves))]);
        assert_eq!(roughness_at(&out[0], 40, RES / 2).1, 0.0, "{space:?}");
    }
}

#[test]
fn a_2d_view_image_dab_lands_on_its_image_centre_through_the_recorded_matrix() {
    // the feather card of a real project: one 2D-view dab at (0.663, 0.714) (texture coordinates, V up) with this
    // `projMatrix`; the reference app shows the whole feather centred on the dab
    let matrix = [-1.5838053, 1.3170246, 0.0, -1.3170246, -1.5838053, 0.0, 2.4961915, 0.7766184, 1.0];
    let centre = Mat3::from_cols_array(&matrix) * Vec3::new(0.66268516, 0.71387213, 1.0);
    assert!((centre.x - 0.5).abs() < 0.01 && (centre.y - 0.5).abs() < 0.03, "{centre}");
    // replayed: the texel under a dab at the texture's centre reads the image's centre (an identity placement), and
    // an image placed on the texture's right half leaves its left half unpainted
    let mesh = wall();
    let mut s = step(PaintMode::Paint, vec![stroke(StrokeSpace::Uv, &[[0.5, 0.5]])]);
    s.brush = brush(0.6);
    s.placed = Some([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    let out = replay(&mesh, &[source_job(s.clone(), image_source(halves))]);
    let (left, right) = (roughness_at(&out[0], RES / 2 - 8, RES / 2), roughness_at(&out[0], RES / 2 + 8, RES / 2));
    assert!((left.0 - 0.2).abs() < 0.02 && (right.0 - 0.8).abs() < 0.02, "{left:?} {right:?}");
    s.placed = Some([2.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0]);
    let out = replay(&mesh, &[source_job(s, image_source(halves))]);
    assert_eq!(roughness_at(&out[0], RES / 2 - 8, RES / 2).1, 0.0);
    assert!(roughness_at(&out[0], RES / 2 + 8, RES / 2).1 > 0.5);
}

#[test]
fn an_orthographic_view_paints_surfaces_behind_its_recorded_eye() {
    // the reference app's orthographic eye may sit past the mesh, its depth range reaching behind it: here the eye is
    // 0.5 past the wall looking on along -z, the wall's front 0.5 behind the eye
    let mesh = wall();
    // as stored: symmetric depth around the eye (z scale only, no translation), the view 1.2 high
    let projection = Mat4::from_cols_array(&[1.0 / 0.6, 0.0, 0.0, 0.0, 0.0, 1.0 / 0.6, 0.0, 0.0, 0.0, 0.0, -0.03, 0.0, 0.0, 0.0, 0.0, 1.0]);
    let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, -0.5), Vec3::new(0.0, 0.0, -1.5), Vec3::Y);
    let space = StrokeSpace::Mesh { view: view.to_cols_array(), projection: projection.to_cols_array() };
    let out = replay(&mesh, &[mask_job(vec![stroke(space, &[[-0.3, 0.0], [0.3, 0.0]])])]);
    let c = RES / 2;
    assert!(mask_at(&out[0], c, c).1 > 0.95, "painted through the orthographic view: {:?}", mask_at(&out[0], c, c));
    // ±0.3 of a view 1.2 high is ±0.18 on the 2 wide wall: 0.18 of a half texture either side
    assert!(mask_at(&out[0], c + 8, c).1 > 0.95 && mask_at(&out[0], c + 20, c).1 == 0.0);
}

/// Two pieces of a wall at z = 0 facing +z, meeting along x = 0 with a crack `gap` wide, and a wall at z = −1 behind
/// them: one set.
fn cracked_wall(gap: f32) -> Mesh {
    let (mut positions, mut uvs, mut indices) = (Vec::new(), Vec::new(), Vec::new());
    let h = gap * 0.5;
    for (x0, x1, z) in [(-1.0, -h, 0.0), (h, 1.0, 0.0), (-1.0, 1.0, -1.0)] {
        let base = positions.len() as u32;
        for (x, y) in [(x0, -1.0), (x1, -1.0), (x1, 1.0), (x0, 1.0)] {
            positions.push(Vec3::new(x, y, z));
            uvs.push(Vec2::new((x + 1.0) * 0.5, (y + 1.0) * 0.25 + if z < 0.0 { 0.5 } else { 0.0 }));
        }
        indices.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
    }
    Mesh::from_parts(positions, None, uvs, indices, "wall").unwrap()
}

/// The pen's pick through the middle of the view of `camera(Vec3::Y)` on `set`, and through the set unsealed.
fn picks_at_centre(set: &SetMesh) -> (SurfaceHit, SurfaceHit) {
    let StrokeSpace::Mesh { view, projection } = camera(Vec3::Y) else { panic!("a camera is a 3D view") };
    let view = ViewCamera::new(&view, &projection, set.center, set.radius).unwrap();
    let at = view.screen([0.0, 0.0]);
    let unsealed = PickCtx { mesh: &set.mesh, bvh: &set.bvh, camera: &view.orbit, viewport: view.viewport };
    (pick_beyond(&set.pick_ctx(&view), at, view.near).unwrap(), pick_beyond(&unsealed, at, view.near).unwrap())
}

#[test]
fn a_small_mesh_far_from_the_origin_is_sealed_as_one_at_it() {
    // its corners' cells, counted from the origin, pass what a 32-bit integer holds
    let far = |gap: f32, by: Vec3| {
        let mut mesh = cracked_wall(gap);
        mesh.positions.iter_mut().for_each(|p| *p += by);
        mesh
    };
    assert!(sealed(&far(0.5, Vec3::splat(1e6)), 1e-4).is_none(), "nothing within reach, and no overflow");
    assert!(sealed(&far(0.5, Vec3::new(-3e9, 2e30, f32::MAX)), 1e-30).is_none());
    // a seam two steps of the coordinates wide, 4096 from the origin, closes as at the origin
    let (at_origin, moved) = (sealed(&cracked_wall(1e-3), 2e-3).unwrap(), sealed(&far(1e-3, Vec3::splat(4096.0)), 2e-3).unwrap());
    let joined = |mesh: &Mesh| mesh.positions.iter().map(|p| p.to_array().map(f32::to_bits)).collect::<std::collections::BTreeSet<_>>().len();
    assert_eq!((joined(&at_origin), joined(&moved)), (10, 10), "two corners of each side of the crack are one");
}

#[test]
fn the_pen_picks_across_a_seam_not_through_its_crack() {
    let mesh = cracked_wall(1e-4);
    let set = SetMesh::new(&ReplayScene::square(&mesh, 0, RES)).unwrap();
    assert!(set.pick.is_some());
    let (hit, unsealed) = picks_at_centre(&set);
    assert!((unsealed.pos.z + 1.0).abs() < 1e-4, "the ray passes the crack of the pieces as they are: {unsealed:?}");
    assert!(hit.pos.z.abs() < 1e-4, "{hit:?}");
}

#[test]
fn an_opening_wider_than_a_seam_stays_open() {
    let mesh = cracked_wall(0.01);
    let set = SetMesh::new(&ReplayScene::square(&mesh, 0, RES)).unwrap();
    assert!(set.pick.is_none());
    let (hit, _) = picks_at_centre(&set);
    assert!((hit.pos.z + 1.0).abs() < 1e-4, "{hit:?}");
    // a mesh of one piece has nothing to seal
    let wall = wall();
    assert!(SetMesh::new(&ReplayScene::square(&wall, 0, RES)).unwrap().pick.is_none());
}

#[test]
fn steps_sharing_a_tip_s_pixels_share_its_image() {
    let pixels = || Arc::from(vec![0.0, 0.5, 1.0, 0.25]);
    let mut a = step(PaintMode::Paint, vec![]);
    a.brush.tip = ReplayTip::Image { width: 2, height: 2, values: pixels() };
    let b = a.clone();
    // the same values in pixels of their own: an image of their own
    let mut c = a.clone();
    c.brush.tip = ReplayTip::Image { width: 2, height: 2, values: pixels() };
    let steps = [a, b, c];
    let mut tips = StepImages::default();
    tips.make(&steps);
    let image = |s: &ReplayStep| Ready::of(s, &tips).unwrap().tip.image.unwrap();
    assert!(Arc::ptr_eq(&image(&steps[0]), &image(&steps[1])));
    assert!(!Arc::ptr_eq(&image(&steps[0]), &image(&steps[2])));
    // the image a step's tip makes alone
    let alone = Tip::of(&steps[0].brush).unwrap().image.unwrap();
    assert!(alone.mip_pixels().eq(image(&steps[0]).mip_pixels()));
    // pixels that do not fill the image: the same error, made or not
    let mut bad = steps[0].clone();
    bad.brush.tip = ReplayTip::Image { width: 2, height: 2, values: Arc::from(vec![1.0; 3]) };
    tips.make(std::slice::from_ref(&bad));
    assert_eq!(Ready::of(&bad, &tips).err().as_deref(), Some("the brush tip image is empty"));
    assert_eq!(Ready::of(&bad, &StepImages::default()).err().as_deref(), Some("the brush tip image is empty"));
}
