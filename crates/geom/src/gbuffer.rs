//! The UV-space G-buffer of craft-mesh-ops, with the rule for texels several surfaces cover (overlapping UVs) and the
//! surfaces that rule hides.

use std::collections::TryReserveError;
use std::ops::{Deref, DerefMut};

use craft::mesh_ops;
/// The shared library's G-buffer, for building one from its fields.
pub use craft::mesh_ops::UvGBuffer as Texels;
pub use craft::mesh_ops::{MAX_BAND_ENTRIES, MAX_EXACT_SIDE, MAX_SIDE, MAX_TEXELS};
use glam::{DVec2, Vec3};
use rayon::prelude::*;

use crate::uv_coverage::corner_uvs;
use crate::{GBufferLimits, GeomError, Mesh, NO_TRI, Result, Surface, surface_at, uv_bary, uv_edge_slack, uv_texel_bounds};

const BAND_ROWS: u32 = 32;

/// Which surface owns a texel that several cover (overlapping UVs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SharedTexel {
    /// The last triangle in the mesh's order.
    #[default]
    Last,
    /// The surface nearest to the mesh's origin at the texel, the last triangle among equals.
    NearestToOrigin,
}

/// The shared G-buffer (its fields and methods read through), knowing the surfaces that do not own their texel.
#[derive(Clone, Debug, PartialEq)]
pub struct UvGBuffer {
    texels: mesh_ops::UvGBuffer,
    /// Under [`SharedTexel::NearestToOrigin`], the covers that do not own their texel, for [`UvGBuffer::surface_nearest`]:
    /// (texel index, triangle), sorted.
    pub hidden: Vec<(u32, u32)>,
}

impl From<mesh_ops::UvGBuffer> for UvGBuffer {
    fn from(texels: mesh_ops::UvGBuffer) -> UvGBuffer {
        UvGBuffer { texels, hidden: Vec::new() }
    }
}

impl Deref for UvGBuffer {
    type Target = mesh_ops::UvGBuffer;

    fn deref(&self) -> &mesh_ops::UvGBuffer {
        &self.texels
    }
}

impl DerefMut for UvGBuffer {
    fn deref_mut(&mut self) -> &mut mesh_ops::UvGBuffer {
        &mut self.texels
    }
}

impl UvGBuffer {
    /// The shared library's G-buffer within its default limits.
    pub fn new(mesh: &Mesh, material: usize, width: u32, height: u32) -> Result<UvGBuffer> {
        mesh_ops::UvGBuffer::new(mesh, material, width, height).map(UvGBuffer::from)
    }

    /// [`UvGBuffer::new`] within `limits`.
    pub fn with_limits(mesh: &Mesh, material: usize, width: u32, height: u32, limits: GBufferLimits) -> Result<UvGBuffer> {
        mesh_ops::UvGBuffer::with_limits(mesh, material, width, height, limits).map(UvGBuffer::from)
    }

    /// Gives every texel several surfaces cover to the one nearest to the mesh's origin, and keeps the others as hidden.
    pub(crate) fn give_to_nearest(&mut self, mesh: &Mesh, material: usize) -> Result<()> {
        // Triangles that only meet along edges are one surface
        if self.shared_surfaces {
            self.hidden = self.nearest_owners(mesh, material).map_err(|_| GeomError::OutOfMemory("UV G-buffer"))?;
        }
        Ok(())
    }

    fn nearest_owners(&mut self, mesh: &Mesh, material: usize) -> std::result::Result<Vec<(u32, u32)>, TryReserveError> {
        let (width, height) = (self.width, self.height);
        let (size, slack) = (DVec2::new(f64::from(width), f64::from(height)), uv_edge_slack(width.max(height)));

        // Triangles by bands of rows, each band on its own thread
        let mut bands = filled(Vec::new(), height.div_ceil(BAND_ROWS) as usize)?;
        for triangle in mesh.triangles_of(material) {
            let Some(uvs) = corner_uvs(mesh, triangle) else { continue };
            let (_, top, _, bottom) = uv_texel_bounds(uvs, (width, height));
            for band in bands.iter_mut().take(bottom.div_ceil(BAND_ROWS) as usize).skip((top / BAND_ROWS) as usize) {
                band.try_reserve(1)?;
                band.push(triangle as u32);
            }
        }

        let band_texels = height.min(BAND_ROWS) as usize * width as usize;
        let mesh_ops::UvGBuffer { tri, bary, .. } = &mut self.texels;
        tri.par_chunks_mut(band_texels)
            .zip(bary.par_chunks_mut(band_texels))
            .zip(bands.par_iter())
            .enumerate()
            .map(|(band, ((tri, bary), triangles))| {
                let first_row = band as u32 * BAND_ROWS;
                let last_row = first_row + (tri.len() / width as usize) as u32;
                // The nearest surface so far at each texel: its triangle, weights and squared distance to the origin
                let mut nearest = filled((NO_TRI, [0.0f32; 2], f32::INFINITY), tri.len())?;
                let mut hidden = Vec::new();
                for &triangle in triangles {
                    let Some(uvs) = corner_uvs(mesh, triangle as usize) else { continue };
                    let corners = uvs.map(|uv| uv.as_dvec2() * size);
                    let (left, top, right, bottom) = uv_texel_bounds(uvs, (width, height));
                    for y in top.max(first_row)..bottom.min(last_row) {
                        for x in left..right {
                            let Some(weights) = uv_bary(corners, (x, y), slack) else { continue };
                            let Some(slot) = nearest.get_mut(((y - first_row) * width + x) as usize) else { continue };
                            let Some(surface) = surface_at(mesh, triangle, weights[0], weights[1]) else { continue };
                            let distance = surface.pos.length_squared();
                            let farther = distance > slot.2;
                            let lost = if farther { triangle } else { slot.0 };
                            if lost != NO_TRI {
                                hidden.try_reserve(1)?;
                                hidden.push((y * width + x, lost));
                            }
                            if !farther {
                                *slot = (triangle, weights, distance);
                            }
                        }
                    }
                }
                for ((tri, bary), (triangle, weights, _)) in tri.iter_mut().zip(bary).zip(nearest) {
                    if triangle != NO_TRI && *tri != triangle {
                        (*tri, *bary) = (triangle, weights);
                    }
                }
                hidden.sort_unstable();
                Ok(hidden)
            })
            .try_reduce(Vec::new, |mut hidden, mut other| {
                hidden.try_reserve(other.len())?;
                hidden.append(&mut other);
                Ok(hidden)
            })
    }

    /// [`UvGBuffer::surface`], but of all the surfaces that cover texel `i` the one nearest to `centre` (the last triangle
    /// among equals). The owner unless the buffer was made under [`SharedTexel::NearestToOrigin`].
    pub fn surface_nearest(&self, mesh: &Mesh, i: usize, centre: Vec3) -> Option<Surface> {
        // Mirrored copies lie equally far from a centre on their mirror plane, but for rounding
        const ROUNDING: f32 = 1e-5;
        let owner = self.surface(mesh, i)?;
        let first = self.hidden.partition_point(|(texel, _)| (*texel as usize) < i);
        let hidden = self.hidden.get(first..).unwrap_or_default().iter().take_while(|(texel, _)| *texel as usize == i);
        let nearest = hidden.filter_map(|(_, triangle)| self.cover(mesh, i, *triangle)).fold((owner, owner.pos.distance_squared(centre)), |best, cover| {
            let distance = cover.pos.distance_squared(centre);
            let slack = ROUNDING * best.1;
            if distance < best.1 - slack || distance <= best.1 + slack && cover.tri > best.0.tri { (cover, distance) } else { best }
        });
        Some(nearest.0)
    }

    /// [`UvGBuffer::surface`], but of all the surfaces that cover texel `i` the last triangle's, as a render of the mesh into
    /// its UVs leaves it. The owner unless the buffer was made under [`SharedTexel::NearestToOrigin`].
    pub fn surface_last(&self, mesh: &Mesh, i: usize) -> Option<Surface> {
        let owner = self.surface(mesh, i)?;
        let end = self.hidden.partition_point(|(texel, _)| (*texel as usize) <= i);
        let hidden = end.checked_sub(1).and_then(|last| self.hidden.get(last));
        let last = hidden.filter(|(texel, triangle)| *texel as usize == i && *triangle > owner.tri);
        Some(last.and_then(|(_, triangle)| self.cover(mesh, i, *triangle)).unwrap_or(owner))
    }

    /// The surface of `triangle` at the centre of texel `i`.
    fn cover(&self, mesh: &Mesh, i: usize, triangle: u32) -> Option<Surface> {
        let (width, height) = (self.width, self.height);
        let size = DVec2::new(f64::from(width), f64::from(height));
        let corners = corner_uvs(mesh, triangle as usize)?.map(|uv| uv.as_dvec2() * size);
        let texel = ((i % width as usize) as u32, (i / width as usize) as u32);
        let [b1, b2] = uv_bary(corners, texel, uv_edge_slack(width.max(height)))?;
        surface_at(mesh, triangle, b1, b2)
    }
}

fn filled<T: Clone>(value: T, count: usize) -> std::result::Result<Vec<T>, TryReserveError> {
    let mut values = Vec::new();
    values.try_reserve_exact(count)?;
    values.resize(count, value);
    Ok(values)
}

#[cfg(test)]
mod tests {
    use glam::Vec2;

    use super::*;
    use crate::{build_shared_uv_gbuffer, primitives, triangle_texels};

    #[test]
    fn a_shared_texel_goes_to_the_last_triangle_or_to_the_surface_nearest_to_the_origin() {
        // Two copies of a triangle on the same UVs; the first leans across the second, so each is nearer on its side
        let uv = [Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)];
        let leaning = [Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 3.0), Vec3::new(0.0, 1.0, 1.0)];
        let level = [Vec3::new(0.0, 0.0, 2.0), Vec3::new(1.0, 0.0, 2.0), Vec3::new(0.0, 1.0, 2.0)];
        let owners = |copies: [[Vec3; 3]; 2], shared| {
            let m = Mesh::from_parts(copies.concat(), None, [uv, uv].concat(), vec![0, 1, 2, 3, 4, 5], "m").unwrap();
            build_shared_uv_gbuffer(&m, 0, 16, 16, shared).unwrap()
        };
        for (copies, first_leans) in [([leaning, level], true), ([level, leaning], false)] {
            let last = owners(copies, SharedTexel::Last);
            assert!(last.tri.iter().all(|t| *t == 1 || *t == NO_TRI), "the last triangle takes every texel");
            let nearest = owners(copies, SharedTexel::NearestToOrigin);
            assert_eq!(nearest.coverage_mask(), last.coverage_mask());
            assert_eq!((nearest.overlaps, nearest.shared_surfaces), (last.overlaps, last.shared_surfaces));
            assert_eq!(nearest.tri[1] == 0, first_leans, "the leaning copy is nearer on the left");
            assert_eq!(nearest.tri[13] == 0, !first_leans, "the level copy is nearer on the right");
        }
        // From another centre the other copy can be nearer, whichever owns the texel
        let m = Mesh::from_parts([leaning, level].concat(), None, [uv, uv].concat(), vec![0, 1, 2, 3, 4, 5], "m").unwrap();
        let shared = build_shared_uv_gbuffer(&m, 0, 16, 16, SharedTexel::NearestToOrigin).unwrap();
        let from = |i: usize, z: f32| shared.surface_nearest(&m, i, Vec3::new(0.0, 0.0, z)).unwrap().tri;
        assert_eq!([from(1, 0.0), from(13, 0.0)], [0, 1], "from the origin, the owners");
        assert_eq!([from(1, 9.0), from(13, 9.0)], [1, 0], "from the far side, the others");
        assert_eq!(shared.surface_nearest(&m, 1, Vec3::ZERO), shared.surface(&m, 1));
        assert_eq!(shared.surface_nearest(&m, 255, Vec3::ZERO), None);
        let last = build_shared_uv_gbuffer(&m, 0, 16, 16, SharedTexel::Last).unwrap();
        assert_eq!(last.surface_nearest(&m, 1, Vec3::ZERO), last.surface(&m, 1), "the last triangle's rule knows no other surface");
        // The last triangle's, whichever owns the texel
        for i in [1, 13] {
            assert_eq!(shared.surface_last(&m, i), last.surface(&m, i));
            assert_eq!(last.surface_last(&m, i), last.surface(&m, i));
        }
        assert_eq!(shared.surface_last(&m, 255), None);
        // Copies in the same place: the last one, as before
        assert_eq!(owners([level, level], SharedTexel::NearestToOrigin).tri, owners([level, level], SharedTexel::Last).tri);
    }

    #[test]
    fn triangle_texels_follow_the_g_buffer_rule_and_include_hidden_overlaps() {
        // Every texel the G-buffer gives a triangle is one of that triangle's texels, and together they cover the same
        let grid = primitives::plane(1.0, 8);
        let g = UvGBuffer::new(&grid, 0, 64, 64).unwrap();
        let mut union = vec![false; 64 * 64];
        for t in grid.triangles_of(0) {
            let mut mine = vec![false; 64 * 64];
            triangle_texels(&grid, t, 64, 64, |x, y| mine[(y * 64 + x) as usize] = true);
            for (i, owner) in g.tri.iter().enumerate() {
                assert!(*owner != t as u32 || mine[i], "triangle {t} texel {i}");
            }
            union.iter_mut().zip(&mine).for_each(|(u, m)| *u |= m);
        }
        assert_eq!(union, g.coverage_mask());

        // Two triangles on the same UVs: the G-buffer keeps one, each covers all of it
        let uv = vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)];
        let m = Mesh::from_parts(vec![Vec3::ZERO, Vec3::X, Vec3::Y], None, uv, vec![0, 1, 2, 0, 1, 2], "m").unwrap();
        let g = UvGBuffer::new(&m, 0, 16, 16).unwrap();
        for t in 0..2 {
            let mut n = 0;
            triangle_texels(&m, t, 16, 16, |_, _| n += 1);
            assert_eq!(n, g.covered_count(), "triangle {t}");
        }
    }
}
