//! Image fill bindings, world-space decal frames and projector depth grids for the GPU compositor.

use std::sync::Arc;

use texturecraft_compose::{
    ImageRes, ImageStore,
    graphs::{Cooked, Mip},
    pattern::{decal_axes, mesh_frame},
    placed::{
        moved_centre, rotation_xyz,
        warp::{self, WarpSurface},
    },
};
use texturecraft_core::{Decal, DecalFlip, Falloff, FillSymmetry, ImagePlacement, PlacedProjection, Projection, Sampling, Volume, WarpGrid};
use texturecraft_geom::{Mesh, glam::Vec3};

use crate::gpu_tile_pattern::{AtlasMips, ColorImage, RawPlane, TileImageAtlas};
use texturecraft_texel::TileImage;

#[path = "gpu_depth_grid.rs"]
mod depth_grid;
pub(crate) use depth_grid::{DepthGrid, GpuProjectorDepth};
use depth_grid::{FillGrids, depth_grids, missing_entry};

pub(crate) const IMAGE_SOURCE_OPCODE: u32 = 14;
pub(crate) const DECAL_PROJECTION: u32 = 9;
// Placed projections of imported fills: after the UV tile selector (10), before P1's (16..32)
pub(crate) const PLACED_UV_PROJECTION: u32 = 11;
pub(crate) const PLACED_TRIPLANAR_PROJECTION: u32 = 12;
pub(crate) const PLACED_WARP_PROJECTION: u32 = 13;

mod decal_source;
mod image_use;
mod material_images;

pub(crate) use decal_source::DecalAlpha;
use decal_source::DecalSource;

#[derive(Debug)]
enum MaterialSource {
    Named(String, ImageUse),
    /// A graph's output; `light`: its levels are of its colour in linear light
    Graph {
        key: Arc<str>,
        name: String,
        image: TileImage,
        srgb: bool,
        light: bool,
        levels: Option<Arc<Vec<Mip>>>,
    },
}

#[derive(Debug, PartialEq)]
struct VolumeSource {
    volume: Volume,
    image: ImagePlacement,
    settings: [f32; 3],
    warp: Option<Arc<WarpSurface>>,
}
pub(crate) use image_use::ImageUse;
pub(crate) use material_images::MaterialImages;

/// The word of a decal's alpha image (`composite_projection.wgsl` reads it for P1's frames)
const DECAL_ALPHA_WORD: usize = 11;

/// An alpha word with this bit names a list of alpha candidates (its count, then each image
/// record, or this bit and a tile-image table's offset) instead of one image record
/// (`DECAL_ALPHA_LIST` and `decal_alpha_image` in composite.wgsl)
const DECAL_ALPHA_LIST: u32 = 0x8000_0000;

/// The words of a decal that projects nothing (the built-in decal path skips it), keeping its
/// alpha image for P1's frames
fn unplaced_decal_words(alpha: u32) -> [u32; 16] {
    let mut words = [0; 16];
    words[DECAL_ALPHA_WORD] = alpha;
    words
}

/// Geometry shared by the inverse queries for every texel of a warp.
fn append_warp(words: &mut Vec<u32>, surface: &WarpSurface) {
    let grid = surface.inverse_grid();
    words.extend([grid.rows as u32, grid.columns as u32, grid.size[0] as u32, grid.size[1] as u32]);
    words.extend([grid.origin[0], grid.origin[1], grid.cell_size].map(|v| (v as f32).to_bits()));
    words.extend(grid.controls.iter().flatten().map(|&v| (v as f32).to_bits()));
    words.extend(grid.image_uvs.iter().flatten().map(|&v| (v as f32).to_bits()));
    for seed in grid.seeds() {
        words.extend(seed.unwrap_or([-1.0; 2]).map(f32::to_bits));
    }
}

fn normalized_hardness(hardness: f32) -> f32 {
    if hardness.is_finite() { hardness.clamp(0.0, 1.0) } else { 0.5 }
}

/// This grid's Bézier surface is the plane z=0 with affine image coordinates. Imported
/// grids can start at either end of either axis and can store their regular handles explicitly.
fn flat_regular_grid(grid: &WarpGrid) -> bool {
    let maximum = texturecraft_compose::placed::warp::MAX_SIDE;
    if !(2..=maximum).contains(&grid.rows) || !(2..=maximum).contains(&grid.columns) {
        return false;
    }
    let rows = grid.rows as usize;
    let columns = grid.columns as usize;
    let Some(first) = grid.points.first() else { return true };
    if grid.points.len() != rows * columns || first.pos[0].abs() != 1.0 || first.pos[1].abs() != 1.0 {
        return false;
    }
    let [left, top, _] = first.pos;
    let dx = -2.0 * left / (columns - 1) as f32;
    let dy = -2.0 * top / (rows - 1) as f32;
    let close = |actual: f32, expected: f32| (actual - expected).abs() <= 4.0 * f32::EPSILON;
    grid.points.iter().enumerate().all(|(index, point)| {
        let x = left + dx * (index % columns) as f32;
        let y = top + dy * (index / columns) as f32;
        let handles = [[-dx / 3.0, 0.0, 0.0], [dx / 3.0, 0.0, 0.0], [0.0, -dy / 3.0, 0.0], [0.0, dy / 3.0, 0.0]];
        [x, y, 0.0].into_iter().zip(point.pos).all(|(expected, actual)| close(actual, expected))
            && [0.5 + 0.5 * x, 0.5 - 0.5 * y].into_iter().zip(point.uv).all(|(expected, actual)| close(actual, expected))
            && handles
                .into_iter()
                .zip(point.tangents)
                .all(|(expected, actual)| actual == [0.0; 3] || expected.into_iter().zip(actual).all(|(e, a)| close(a, e)))
    })
}

fn volume_words(source: &VolumeSource, mesh: &Mesh) -> [u32; 24] {
    let (lo, hi) = mesh.bounds();
    let extent = hi - lo;
    let radius = (extent.length() * 0.5).max(1e-4);
    let unit = extent.max_element().max(1e-6);
    let world_to_local = rotation_xyz(source.volume.rotation);
    let inverse_size = source.volume.size.map(|size| {
        let size = if size.is_finite() { size } else { 1.0 };
        1.0 / size.abs().max(1e-6).copysign(size)
    });
    let offset = Vec3::from(source.volume.offset.map(|v| if v.is_finite() { v } else { 0.0 }));
    let frame = [world_to_local.x_axis, world_to_local.y_axis, world_to_local.z_axis];
    let rows: [[f32; 4]; 3] = std::array::from_fn(|i| {
        let axis = frame[i];
        let basis = axis * (inverse_size[i] * (radius / unit));
        [basis.x, basis.y, basis.z, -axis.dot(offset) * inverse_size[i]]
    });
    let angle = if source.image.rotation.is_finite() { source.image.rotation } else { 0.0 };
    let (sin, cos) = angle.to_radians().sin_cos();
    let [u, v] = source.image.tiling.map(|s| if s.is_finite() { s } else { 1.0 });
    let [x, y] = source.image.offset.map(|s| if s.is_finite() { s } else { 0.0 });
    let [setting, falloff, hardness] = source.settings;
    let [a, b, c] = rows;
    [
        a[0],
        a[1],
        a[2],
        a[3],
        b[0],
        b[1],
        b[2],
        b[3],
        c[0],
        c[1],
        c[2],
        c[3],
        cos * u,
        sin * u,
        -sin * v,
        cos * v,
        x,
        y,
        setting,
        f32::from(u8::from(source.volume.clip)),
        falloff,
        hardness,
        0.0,
        0.0,
    ]
    .map(f32::to_bits)
}

fn decal_words(decal: &Decal, alpha: u32, center: Vec3, radius: f32) -> [u32; 16] {
    let Some((origin, right, up, normal)) = decal_axes(decal) else {
        return unplaced_decal_words(alpha);
    };

    // The UV surface buffer already stores positions relative to this center and radius
    let origin = (origin - center) / radius;
    let right = right * (radius / decal.size[0].max(1e-6));
    let up = up * (radius / decal.size[1].max(1e-6));
    let depth = decal.depth.max(1e-6) / radius;
    let flags = 1 | (u32::from(decal.flip[0]) << 1) | (u32::from(decal.flip[1]) << 2);
    let (flags, mirror) = decal.symmetry.map_or((flags, 0.0), |symmetry| {
        let flip = match symmetry.flip {
            DecalFlip::None => 0,
            DecalFlip::U => 1 << 5,
            DecalFlip::V => 1 << 6,
        };
        (flags | ((u32::from(symmetry.axis.min(2)) + 1) << 3) | flip, symmetry.offset / radius)
    });
    [
        origin.x.to_bits(),
        origin.y.to_bits(),
        origin.z.to_bits(),
        flags,
        right.x.to_bits(),
        right.y.to_bits(),
        right.z.to_bits(),
        mirror.to_bits(),
        up.x.to_bits(),
        up.y.to_bits(),
        up.z.to_bits(),
        alpha,
        normal.x.to_bits(),
        normal.y.to_bits(),
        normal.z.to_bits(),
        depth.to_bits(),
    ]
}
