//! Which texel centres a triangle covers in UV space, by the rule the shared G-buffer rasterizes with.

use glam::{DVec2, Vec2};

use crate::Mesh;

/// A texel-space triangle with less double area than this (texels squared) has no usable barycentrics.
const MIN_UV_TRIANGLE_AREA: f64 = 1e-12;

/// The G-buffer's edge slack in texels, with room for rounding at the atlas size.
pub fn uv_edge_slack(max_side: u32) -> f64 {
    1e-6 + 8.0 * f64::EPSILON * f64::from(max_side)
}

/// Barycentric weights of vertices 1 and 2, with the G-buffer's texel-space coverage rule.
pub fn uv_bary([first, second, third]: [DVec2; 3], (x, y): (u32, u32), max_slack: f64) -> Option<[f32; 2]> {
    let area = (second - first).perp_dot(third - first);
    if !area.is_finite() || area.abs() < MIN_UV_TRIANGLE_AREA {
        return None;
    }

    let center = DVec2::new(f64::from(x) + 0.5, f64::from(y) + 0.5);
    let edges = [(second, third), (third, first), (first, second)];
    let weights = edges.map(|(start, end)| (end - start).perp_dot(center - start) * area.signum());
    if weights.iter().all(|&weight| weight >= 0.0) {
        return Some([(weights[1] / area.abs()) as f32, (weights[2] / area.abs()) as f32]);
    }

    let lengths = edges.map(|(start, end)| (end - start).length());
    let longest_edge = lengths.into_iter().fold(0.0, f64::max);
    // Limit the slack to a thousandth of the smallest height of a thin triangle
    let slack = max_slack.min(1e-3 * (area.abs() / longest_edge));
    if weights.into_iter().zip(lengths).any(|(weight, length)| weight < -slack * length) {
        return None;
    }

    // Slack follows the edge segments and stops at their ends
    let mut nearest = None;
    let mut nearest_distance = slack;
    for (index, (start, end)) in edges.into_iter().enumerate() {
        let edge = end - start;
        let length = lengths[index];
        let along = (center - start).dot(edge);
        let (fraction, distance) = if along <= 0.0 {
            (0.0, (center - start).length())
        } else if (center - end).dot(edge) >= 0.0 {
            (1.0, (center - end).length())
        } else {
            (along / (length * length), weights[index].abs() / length)
        };
        if distance <= nearest_distance {
            let mut bary = [0.0; 3];
            bary[(index + 1) % 3] = (1.0 - fraction) as f32;
            bary[(index + 2) % 3] = fraction as f32;
            nearest = Some([bary[1], bary[2]]);
            nearest_distance = distance;
        }
    }

    nearest
}

/// The texels `(left, top, right, bottom)`, right and bottom excluded, whose centres a triangle can cover.
pub fn uv_texel_bounds([a, b, c]: [Vec2; 3], (width, height): (u32, u32)) -> (u32, u32, u32, u32) {
    let size = DVec2::new(f64::from(width), f64::from(height));
    let reach = 2.0 * uv_edge_slack(width.max(height));
    let low = (a.min(b).min(c).as_dvec2() * size - 0.5 - reach).ceil().max(DVec2::ZERO).as_uvec2();
    let high = ((a.max(b).max(c).as_dvec2() * size - 0.5 + reach).floor() + 1.0).clamp(DVec2::ZERO, size).as_uvec2();
    (low.x, low.y, high.x, high.y)
}

/// Calls `texel` with every texel of a `width × height` texture whose center triangle `triangle` of `mesh` covers in UV
/// space, whichever triangle the G-buffer keeps there: where UVs overlap, each of the overlapping triangles covers the
/// texel.
pub fn triangle_texels(mesh: &Mesh, triangle: usize, width: u32, height: u32, mut texel: impl FnMut(u32, u32)) {
    let Some(uvs) = corner_uvs(mesh, triangle) else { return };
    let size = DVec2::new(f64::from(width), f64::from(height));
    let (corners, slack) = (uvs.map(|uv| uv.as_dvec2() * size), uv_edge_slack(width.max(height)));
    let (left, top, right, bottom) = uv_texel_bounds(uvs, (width, height));
    for y in top..bottom {
        for x in left..right {
            if uv_bary(corners, (x, y), slack).is_some() {
                texel(x, y);
            }
        }
    }
}

/// The finite UVs of a triangle's corners.
pub(crate) fn corner_uvs(mesh: &Mesh, triangle: usize) -> Option<[Vec2; 3]> {
    let [a, b, c] = mesh.tri(triangle)?;
    let uvs = [*mesh.uvs.get(a)?, *mesh.uvs.get(b)?, *mesh.uvs.get(c)?];
    uvs.iter().all(|uv| uv.is_finite()).then_some(uvs)
}
