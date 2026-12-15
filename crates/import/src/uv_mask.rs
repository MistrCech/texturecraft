//! The mesh's UV mask: white where a texture set's UV triangles cover a texel's centre, black elsewhere. The original
//! feeds it to the graph inputs named [`INPUT`] without the file naming a source (the auto stitcher reads the island
//! borders from it).

use crate::image::Rgba;
use crate::polygon_fill::geometry::SetGeometry;

/// The graph input the original feeds with the UV mask (file data: the input name in the starter mask generators).
pub const INPUT: &str = "mesh_uv_mask";

/// Whether a graph input of this name reads the UV mask.
pub fn feeds(name: &str) -> bool {
    name.eq_ignore_ascii_case(INPUT)
}

/// A key naming the set's mask at `side`: the triangle ranges of its parts.
pub fn key(geometry: &SetGeometry, side: u32) -> String {
    let parts: Vec<String> = geometry.parts.iter().map(|p| format!("{}+{}", p.first, p.count)).collect();
    format!("{INPUT}:{side}:{}", parts.join(","))
}

/// The set's UV mask at `side` × `side`, rows top first (glTF's V down, as the texture is laid out): a texel is white
/// when its centre lies in one of the set's triangles in the 0–1 tile (edges included).
pub fn draw(geometry: &SetGeometry, side: u32) -> Rgba {
    let n = side as usize;
    let mut cover = vec![false; n * n];
    let mesh = geometry.mesh;
    for p in &geometry.parts {
        for t in 0..p.count {
            let Some(ids) = mesh.tri(p.first + t) else { continue };
            let Some(uv) = ids.iter().map(|&i| mesh.uvs.get(i).map(|v| [v.x * side as f32, v.y * side as f32])).collect::<Option<Vec<_>>>() else {
                continue;
            };
            fill_triangle(&mut cover, n, [uv[0], uv[1], uv[2]]);
        }
    }
    let px = cover.iter().map(|&c| if c { [1.0, 1.0, 1.0, 1.0] } else { [0.0, 0.0, 0.0, 1.0] }).collect();
    Rgba { width: side, height: side, px }
}

/// Marks the texels of the `n` × `n` grid whose centres `t` (in texels) covers.
fn fill_triangle(cover: &mut [bool], n: usize, t: [[f32; 2]; 3]) {
    if t.iter().flatten().any(|v| !v.is_finite()) {
        return;
    }
    let edge = |a: [f32; 2], b: [f32; 2], p: [f32; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let area = edge(t[0], t[1], t[2]);
    if area == 0.0 {
        return;
    }
    let lo = |i: usize| t.iter().map(|v| v[i]).fold(f32::INFINITY, f32::min);
    let hi = |i: usize| t.iter().map(|v| v[i]).fold(f32::NEG_INFINITY, f32::max);
    let first = |v: f32| (v - 0.5).ceil().clamp(0.0, n as f32) as usize;
    let last = |v: f32| ((v - 0.5).floor() + 1.0).clamp(0.0, n as f32) as usize;
    let (x0, x1, y0, y1) = (first(lo(0)), last(hi(0)), first(lo(1)), last(hi(1)));
    let sign = area.signum();
    for y in y0..y1 {
        for x in x0..x1 {
            let p = [x as f32 + 0.5, y as f32 + 0.5];
            let inside = [edge(t[0], t[1], p), edge(t[1], t[2], p), edge(t[2], t[0], p)].iter().all(|w| w * sign >= 0.0);
            if inside {
                cover[y * n + x] = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_triangle_covers_the_texels_whose_centres_it_holds() {
        let n = 4;
        let mut cover = vec![false; n * n];
        // the lower-left half of the grid, the diagonal included
        fill_triangle(&mut cover, n, [[0.0, 0.0], [4.0, 4.0], [0.0, 4.0]]);
        let rows: Vec<String> = cover.chunks(n).map(|r| r.iter().map(|&c| if c { '#' } else { '.' }).collect()).collect();
        assert_eq!(rows, ["#...", "##..", "###.", "####"]);
    }

    #[test]
    fn winding_does_not_matter_and_degenerate_triangles_cover_nothing() {
        let n = 4;
        let (mut a, mut b) = (vec![false; n * n], vec![false; n * n]);
        fill_triangle(&mut a, n, [[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]]);
        fill_triangle(&mut b, n, [[0.0, 0.0], [0.0, 4.0], [4.0, 0.0]]);
        assert_eq!(a, b);
        let mut c = vec![false; n * n];
        fill_triangle(&mut c, n, [[0.0, 0.0], [2.0, 2.0], [4.0, 4.0]]);
        assert!(c.iter().all(|&v| !v));
    }

    #[test]
    fn the_mask_covers_the_sets_triangles_with_rows_top_first() {
        use glam::{Vec2, Vec3};
        // the top-left half of the texture (glTF V down), as part "A" of material 0; part "B" is another set's
        let mesh = texturecraft_geom::Mesh {
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::ONE],
            normals: vec![Vec3::Z; 4],
            uvs: vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0), Vec2::new(1.0, 1.0)],
            indices: vec![0, 1, 2, 1, 3, 2],
            submeshes: vec![
                texturecraft_geom::SubMesh { name: "A".into(), material: 0, start: 0, count: 3 },
                texturecraft_geom::SubMesh { name: "B".into(), material: 1, start: 3, count: 3 },
            ],
            materials: vec!["a".into(), "b".into()],
            ..texturecraft_geom::Mesh::default()
        };
        let geometry = SetGeometry::new(&mesh, 0, &[]);
        let image = draw(&geometry, 4);
        let rows: Vec<String> = image.px.chunks(4).map(|r| r.iter().map(|p| if p[0] > 0.5 { '#' } else { '.' }).collect()).collect();
        assert_eq!(rows, ["####", "###.", "##..", "#..."]);
        assert_ne!(key(&geometry, 4), key(&SetGeometry::new(&mesh, 1, &[]), 4), "each set its own mask");
    }

    #[test]
    fn the_input_name_is_matched_without_case() {
        assert!(feeds("mesh_uv_mask") && feeds("Mesh_UV_Mask") && !feeds("uv_mask"));
    }
}
