//! The UV-space G-buffer: which triangle (and where on it) each texel of a texture set maps
//! to. Painting, compositing, baking and padding all work from this one buffer, so they agree
//! on which texel is which surface point.

use glam::{Vec2, Vec3, Vec4};
use rayon::prelude::*;

use crate::{GeomError, Mesh};

/// Texel not covered by any triangle.
pub const NO_TRI: u32 = u32::MAX;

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

#[derive(Clone, Debug, PartialEq)]
pub struct UvGBuffer {
    pub width: u32,
    pub height: u32,
    /// Triangle under each texel center, [`NO_TRI`] when uncovered.
    pub tri: Vec<u32>,
    /// Barycentric weights of the triangle's second and third vertices.
    pub bary: Vec<[f32; 2]>,
    /// Covers past the first on texels where any cover has the texel center strictly inside (overlapping UVs; an edge two neighbours share is no overlap)
    pub overlaps: u32,
    /// Whether a painted texel can refer to distinct surfaces, including disconnected edges.
    pub shared_surfaces: bool,
    /// Under [`SharedTexel::NearestToOrigin`], the covers that do not own their texel, for [`UvGBuffer::surface_nearest`]:
    /// (texel index, triangle), sorted.
    pub hidden: Vec<(u32, u32)>,
}

/// Interpolated surface attributes at a texel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Surface {
    pub pos: Vec3,
    /// Interpolated shading normal (normalized).
    pub nrm: Vec3,
    /// Flat triangle normal (for ray offsets).
    pub geo_nrm: Vec3,
    pub tangent: Vec4,
    pub uv: Vec2,
    pub tri: u32,
}

fn edge(a: Vec2, b: Vec2, p: Vec2) -> f32 {
    (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x)
}

/// Twice-areas (in texels²) below this are degenerate triangles, which cover nothing
const MIN_DOUBLE_AREA: f32 = 1e-12;

/// How far outside a triangle (as a share of its double area) a texel center may sit and still count as covered, so shared edges leave no gaps
const EDGE_TOLERANCE: f32 = 1e-6;

/// Calls `texel` with every texel of a `width × height` texture whose center triangle `triangle` of `mesh` covers in UV
/// space, by the rule [`UvGBuffer`] rasterizes with, whichever triangle the G-buffer keeps there: where UVs overlap, each
/// of the overlapping triangles covers the texel
pub fn triangle_texels(mesh: &Mesh, triangle: usize, width: u32, height: u32, mut texel: impl FnMut(u32, u32)) {
    let size = Vec2::new(width as f32, height as f32);
    let Some([a, b, c]) = mesh.tri(triangle).and_then(|[i, j, k]| Some([*mesh.uvs.get(i)?, *mesh.uvs.get(j)?, *mesh.uvs.get(k)?])) else {
        return;
    };
    if ![a, b, c].iter().all(|uv| uv.is_finite()) {
        return;
    }
    let [a, b, c] = [a, b, c].map(|uv| uv * size);
    let double_area = edge(a, b, c);
    if double_area.abs() < MIN_DOUBLE_AREA {
        return;
    }
    let (tolerance, sign) = (EDGE_TOLERANCE * double_area.abs(), double_area.signum());
    let left = a.x.min(b.x).min(c.x).floor().max(0.0) as u32;
    let right = (a.x.max(b.x).max(c.x).ceil().min(size.x) as u32).min(width);
    let top = a.y.min(b.y).min(c.y).floor().max(0.0) as u32;
    let bottom = (a.y.max(b.y).max(c.y).ceil().min(size.y) as u32).min(height);
    for y in top..bottom {
        for x in left..right {
            let center = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            if [edge(b, c, center), edge(c, a, center), edge(a, b, center)].iter().all(|w| w * sign >= -tolerance) {
                texel(x, y);
            }
        }
    }
}

fn filled_vec<T: Clone>(value: T, count: usize) -> Result<Vec<T>, std::collections::TryReserveError> {
    let mut values = Vec::new();
    values.try_reserve_exact(count)?;
    values.resize(count, value);

    Ok(values)
}

impl UvGBuffer {
    /// Rasterize the triangles of material `material` at `width × height`. Fixed small sizes only:
    /// a size the user chooses goes through [`UvGBuffer::try_new`], which reports a lack of memory
    pub fn new(mesh: &Mesh, material: usize, width: u32, height: u32) -> UvGBuffer {
        Self::try_new(mesh, material, width, height).unwrap_or_else(|_| {
            let texels = (width.max(1) as usize).saturating_mul(height.max(1) as usize);
            std::alloc::handle_alloc_error(std::alloc::Layout::array::<[f32; 2]>(texels).unwrap_or(std::alloc::Layout::new::<Self>()))
        })
    }

    /// [`UvGBuffer::new`] that fails with [`GeomError::OutOfMemory`] instead of aborting when the
    /// texel buffers do not fit in memory
    pub fn try_new(mesh: &Mesh, material: usize, width: u32, height: u32) -> crate::Result<UvGBuffer> {
        Self::try_new_shared(mesh, material, width, height, SharedTexel::default())
    }

    /// [`UvGBuffer::try_new`] with the rule for texels several surfaces cover
    pub fn try_new_shared(mesh: &Mesh, material: usize, width: u32, height: u32, shared: SharedTexel) -> crate::Result<UvGBuffer> {
        let (width, height) = (width.max(1), height.max(1));
        let out_of_memory = || GeomError::OutOfMemory { width, height };

        // The byte count is checked by `try_reserve_exact`; the texel count must not wrap (32-bit usize)
        let texel_count = (width as usize).checked_mul(height as usize).ok_or_else(out_of_memory)?;
        let tri = filled_vec(NO_TRI, texel_count).map_err(|_| out_of_memory())?;
        let bary = filled_vec([0.0f32; 2], texel_count).map_err(|_| out_of_memory())?;

        Self::rasterize(mesh, material, (width, height), shared, tri, bary).map_err(|_| out_of_memory())
    }

    /// Rasterize into cleared triangle and barycentric buffers, returning working allocation failures to the caller.
    fn rasterize(
        mesh: &Mesh,
        material: usize,
        (width, height): (u32, u32),
        shared: SharedTexel,
        mut tri: Vec<u32>,
        mut bary: Vec<[f32; 2]>,
    ) -> Result<UvGBuffer, std::collections::TryReserveError> {
        let size = Vec2::new(width as f32, height as f32);
        let corner_uvs = |[first, second, third]: [usize; 3]| Some([*mesh.uvs.get(first)?, *mesh.uvs.get(second)?, *mesh.uvs.get(third)?]);

        let corner_positions =
            |[first, second, third]: [usize; 3]| Some([*mesh.positions.get(first)?, *mesh.positions.get(second)?, *mesh.positions.get(third)?]);

        // Sort triangles into bands of rows so each band rasterizes on its own thread
        let mut bands = filled_vec(Vec::new(), height.div_ceil(BAND_ROWS) as usize)?;
        for triangle in mesh.triangles_of(material) {
            let Some(uvs) = mesh.tri(triangle).and_then(corner_uvs) else { continue };
            let top = (uvs.iter().map(|uv| uv.y).fold(f32::INFINITY, f32::min) * size.y).floor().max(0.0) as i64;
            let bottom = (uvs.iter().map(|uv| uv.y).fold(f32::NEG_INFINITY, f32::max) * size.y).ceil().min(size.y) as i64;
            if bottom <= top || !uvs.iter().all(|uv| uv.is_finite()) {
                continue;
            }

            let (first_band, last_band) = ((top / BAND_ROWS as i64) as usize, ((bottom - 1).max(0) / BAND_ROWS as i64) as usize);
            for band in bands.iter_mut().take(last_band + 1).skip(first_band) {
                band.try_reserve(1)?;
                band.push(triangle as u32);
            }
        }

        let band_texels = height.min(BAND_ROWS) as usize * width as usize;
        let (overlaps, shared_surfaces, hidden) = tri
            .par_chunks_mut(band_texels)
            .zip(bary.par_chunks_mut(band_texels))
            .zip(bands.par_iter())
            .enumerate()
            .map(|(band_index, ((band_tri, band_bary), triangles))| -> Result<_, std::collections::TryReserveError> {
                if triangles.is_empty() {
                    return Ok((0, false, Vec::new()));
                }

                // Keep cover counts and strict interiors independent of triangle order
                let mut covers = filled_vec(0u32, band_tri.len())?;
                let mut shared_surfaces = false;
                let mut strict_cover = filled_vec(false, band_tri.len())?;
                // Squared distance of the owner to the origin
                let mut distances = filled_vec(f32::INFINITY, if shared == SharedTexel::NearestToOrigin { band_tri.len() } else { 0 })?;
                // Covers that lost their texel to a nearer surface
                let mut hidden = Vec::new();
                let first_row = band_index as u32 * BAND_ROWS;
                let band_rows = (band_tri.len() / width as usize) as u32;
                for &triangle in triangles {
                    let Some(vertices) = mesh.tri(triangle as usize) else { continue };
                    let Some(uvs) = corner_uvs(vertices) else { continue };
                    let [a, b, c] = uvs.map(|uv| uv * size);
                    let double_area = edge(a, b, c);
                    if double_area.abs() < MIN_DOUBLE_AREA {
                        continue;
                    }

                    let tolerance = EDGE_TOLERANCE * double_area.abs();
                    let (sign, inverse_area) = (double_area.signum(), 1.0 / double_area.abs());
                    let left = a.x.min(b.x).min(c.x).floor().max(0.0) as u32;
                    let right = (a.x.max(b.x).max(c.x).ceil().min(width as f32) as u32).min(width);
                    let top = (a.y.min(b.y).min(c.y).floor().max(first_row as f32) as u32).max(first_row);
                    let bottom = (a.y.max(b.y).max(c.y).ceil() as u32).min(first_row + band_rows);
                    for y in top..bottom {
                        for x in left..right {
                            let center = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                            let weights = [edge(b, c, center) * sign, edge(c, a, center) * sign, edge(a, b, center) * sign];
                            if weights.iter().any(|weight| *weight < -tolerance) {
                                continue;
                            }

                            let index = (y - first_row) as usize * width as usize + x as usize;
                            let (Some(slot), Some(slot_bary), Some(cover_count), Some(strict)) =
                                (band_tri.get_mut(index), band_bary.get_mut(index), covers.get_mut(index), strict_cover.get_mut(index))
                            else {
                                continue;
                            };

                            *cover_count = cover_count.saturating_add(1);
                            *strict |= weights.iter().all(|weight| *weight > tolerance);
                            if !shared_surfaces && *cover_count > 1 {
                                // At an indexed edge or vertex, every contributing corner also belongs to the owner
                                shared_surfaces = *strict
                                    || mesh.tri(*slot as usize).is_some_and(|previous| {
                                        vertices.iter().zip(weights).any(|(vertex, weight)| weight > tolerance && !previous.contains(vertex))
                                    });
                            }

                            let shares = weights.map(|weight| weight * inverse_area);
                            if let (Some(nearest), Some([a, b, c])) = (distances.get_mut(index), corner_positions(vertices)) {
                                let distance = (a * shares[0] + b * shares[1] + c * shares[2]).length_squared();
                                let farther = distance > *nearest;
                                let lost = if farther { triangle } else { *slot };
                                if lost != NO_TRI {
                                    hidden.try_reserve(1)?;
                                    hidden.push((y * width + x, lost));
                                }
                                if farther {
                                    continue;
                                }
                                *nearest = distance;
                            }

                            *slot = triangle;
                            *slot_bary = [shares[1], shares[2]];
                        }
                    }
                }

                // Every repeated cover with a strict interior already marked the band as shared
                if !shared_surfaces {
                    return Ok((0, false, Vec::new()));
                }

                let overlaps =
                    covers.iter().zip(&strict_cover).filter(|(_, strict)| **strict).map(|(count, _)| count.saturating_sub(1)).fold(0u32, u32::saturating_add);
                hidden.sort_unstable();
                Ok((overlaps, shared_surfaces, hidden))
            })
            .try_reduce(
                || (0u32, false, Vec::new()),
                |(count, shared, mut hidden), (other_count, other_shared, mut other_hidden)| {
                    hidden.try_reserve(other_hidden.len())?;
                    hidden.append(&mut other_hidden);
                    Ok((count.saturating_add(other_count), shared || other_shared, hidden))
                },
            )?;

        Ok(UvGBuffer { width, height, tri, bary, overlaps, shared_surfaces, hidden })
    }

    pub fn covered(&self, i: usize) -> bool {
        self.tri.get(i).is_some_and(|t| *t != NO_TRI)
    }

    pub fn coverage_mask(&self) -> Vec<bool> {
        self.tri.iter().map(|t| *t != NO_TRI).collect()
    }

    pub fn covered_count(&self) -> usize {
        self.tri.iter().filter(|t| **t != NO_TRI).count()
    }

    /// Surface attributes at texel index `i` (None when uncovered).
    pub fn surface(&self, mesh: &Mesh, i: usize) -> Option<Surface> {
        let t = *self.tri.get(i)?;
        if t == NO_TRI {
            return None;
        }

        let [b1, b2] = *self.bary.get(i)?;
        surface_at(mesh, t, b1, b2)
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

    /// The surface of `triangle` at the centre of texel `i`, as the rasterizer computes it.
    fn cover(&self, mesh: &Mesh, i: usize, triangle: u32) -> Option<Surface> {
        let size = Vec2::new(self.width as f32, self.height as f32);
        let [a, b, c] = mesh.tri(triangle as usize)?;
        let (a, b, c) = (*mesh.uvs.get(a)? * size, *mesh.uvs.get(b)? * size, *mesh.uvs.get(c)? * size);
        let center = Vec2::new((i % self.width as usize) as f32 + 0.5, (i / self.width as usize) as f32 + 0.5);
        let double_area = edge(a, b, c);
        let (sign, inverse_area) = (double_area.signum(), 1.0 / double_area.abs());
        surface_at(mesh, triangle, edge(c, a, center) * sign * inverse_area, edge(a, b, center) * sign * inverse_area)
    }
}

/// Interpolate triangle `t` at barycentrics (weights of vertices 1 and 2).
pub fn surface_at(mesh: &Mesh, t: u32, b1: f32, b2: f32) -> Option<Surface> {
    let [a, b, c] = mesh.tri(t as usize)?;
    let b0 = 1.0 - b1 - b2;
    let p = |v: &[Vec3]| -> Option<Vec3> { Some(*v.get(a)? * b0 + *v.get(b)? * b1 + *v.get(c)? * b2) };
    let pos = p(&mesh.positions)?;
    let nrm = p(&mesh.normals)?.try_normalize().unwrap_or(Vec3::Y);
    let (pa, pb, pc) = (*mesh.positions.get(a)?, *mesh.positions.get(b)?, *mesh.positions.get(c)?);
    let geo_nrm = (pb - pa).cross(pc - pa).try_normalize().unwrap_or(nrm);
    let tan = *mesh.tangents.get(a)? * b0 + *mesh.tangents.get(b)? * b1 + *mesh.tangents.get(c)? * b2;
    let uv = *mesh.uvs.get(a)? * b0 + *mesh.uvs.get(b)? * b1 + *mesh.uvs.get(c)? * b2;
    let tdir = tan.truncate().try_normalize().unwrap_or_else(|| nrm.any_orthonormal_vector());
    let w = mesh.tangents.get(a).map(|t| if t.w < 0.0 { -1.0 } else { 1.0 }).unwrap_or(1.0);
    Some(Surface { pos, nrm, geo_nrm, tangent: tdir.extend(w), uv, tri: t })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;

    #[test]
    fn half_triangle_covers_texels_with_centers_inside() {
        // UV v increases down, so this triangle covers the lower-left half
        let m =
            Mesh::from_parts(vec![Vec3::ZERO, Vec3::X, Vec3::Y], None, vec![Vec2::new(0.0, 0.0), Vec2::new(0.0, 1.0), Vec2::new(1.0, 1.0)], vec![0, 1, 2], "m")
                .unwrap();
        let g = UvGBuffer::new(&m, 0, 8, 8);
        for y in 0..8u32 {
            for x in 0..8u32 {
                let inside = (x as f32 + 0.5) <= (y as f32 + 0.5);
                assert_eq!(g.covered((y * 8 + x) as usize), inside, "({x},{y})");
            }
        }
        assert_eq!(g.overlaps, 0);
    }

    #[test]
    fn neighbours_sharing_an_edge_through_texel_centers_do_not_overlap() {
        // An 8×8 grid of quads at 512 texels: each quad's diagonal runs through 64 texel centers
        let grid = primitives::plane(1.0, 8);
        let gbuffer = UvGBuffer::new(&grid, 0, 512, 512);
        assert_eq!(gbuffer.covered_count(), 512 * 512);
        assert_eq!(gbuffer.overlaps, 0);
        assert!(!gbuffer.shared_surfaces);
    }

    #[test]
    fn an_edge_through_a_covered_texel_center_counts_both_edge_covers() {
        // The texel center (0.5, 0.5) lies inside the first triangle and on the diagonal the other two share
        let uv = vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.2), Vec2::new(0.2, 1.0), Vec2::new(1.0, 1.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)];
        let positions = vec![Vec3::ZERO; uv.len()];

        // In either order: the inside cover first, or the two edge covers first
        for indices in [vec![0, 1, 2, 0, 3, 4, 0, 5, 3], vec![0, 3, 4, 0, 5, 3, 0, 1, 2]] {
            let m = Mesh::from_parts(positions.clone(), None, uv.clone(), indices.clone(), "m").unwrap();
            assert_eq!(UvGBuffer::new(&m, 0, 1, 1).overlaps, 2, "{indices:?}");
        }
    }

    #[test]
    fn overlapping_and_degenerate_triangles() {
        let uv = vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0), Vec2::new(0.5, 0.5)];
        let m = Mesh::from_parts(vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z], None, uv, vec![0, 1, 2, 0, 1, 2, 0, 3, 3], "m").unwrap();
        let g = UvGBuffer::new(&m, 0, 16, 16);
        assert!(g.overlaps > 0);
        assert!(g.covered_count() > 0);
    }

    #[test]
    fn a_shared_texel_goes_to_the_last_triangle_or_to_the_surface_nearest_to_the_origin() {
        // Two copies of a triangle on the same UVs; the first leans across the second, so each is nearer on its side
        let uv = [Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)];
        let leaning = [Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 3.0), Vec3::new(0.0, 1.0, 1.0)];
        let level = [Vec3::new(0.0, 0.0, 2.0), Vec3::new(1.0, 0.0, 2.0), Vec3::new(0.0, 1.0, 2.0)];
        let owners = |copies: [[Vec3; 3]; 2], shared| {
            let m = Mesh::from_parts(copies.concat(), None, [uv, uv].concat(), vec![0, 1, 2, 3, 4, 5], "m").unwrap();
            UvGBuffer::try_new_shared(&m, 0, 16, 16, shared).unwrap()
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
        let shared = UvGBuffer::try_new_shared(&m, 0, 16, 16, SharedTexel::NearestToOrigin).unwrap();
        let from = |i: usize, z: f32| shared.surface_nearest(&m, i, Vec3::new(0.0, 0.0, z)).unwrap().tri;
        assert_eq!([from(1, 0.0), from(13, 0.0)], [0, 1], "from the origin, the owners");
        assert_eq!([from(1, 9.0), from(13, 9.0)], [1, 0], "from the far side, the others");
        assert_eq!(shared.surface_nearest(&m, 1, Vec3::ZERO), shared.surface(&m, 1));
        assert_eq!(shared.surface_nearest(&m, 255, Vec3::ZERO), None);
        let last = UvGBuffer::try_new_shared(&m, 0, 16, 16, SharedTexel::Last).unwrap();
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
        let g = UvGBuffer::new(&grid, 0, 64, 64);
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
        let g = UvGBuffer::new(&m, 0, 16, 16);
        for t in 0..2 {
            let mut n = 0;
            triangle_texels(&m, t, 16, 16, |_, _| n += 1);
            assert_eq!(n, g.covered_count(), "triangle {t}");
        }
    }

    #[test]
    fn sphere_surface_lies_on_the_sphere() {
        let m = primitives::sphere(2.0, 64, 32);
        let g = UvGBuffer::new(&m, 0, 128, 128);
        assert!(g.covered_count() > 128 * 128 * 9 / 10, "{}", g.covered_count());
        for i in (0..g.tri.len()).step_by(97) {
            if let Some(s) = g.surface(&m, i) {
                assert!((s.pos.length() - 2.0).abs() < 0.02);
                assert!(s.nrm.dot(s.pos.normalize()) > 0.99);
            }
        }
    }
}
