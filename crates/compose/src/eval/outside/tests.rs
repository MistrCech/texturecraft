use super::*;

const SIDE: u32 = 32;

/// Two unit squares meeting at one edge on the mesh: the first at texels 4..12 (its seam at x = 12), the second at texels
/// 20..28 (its seam at x = 20) and `deep` times as deep on the mesh. Rows 4..28 in both.
fn two_squares(deep: f32) -> (Mesh, Vec<bool>) {
    use texturecraft_geom::glam::Vec3;
    let at = |x: f32, y: f32| Vec2::new(x, y) / SIDE as f32;
    let mut mesh = texturecraft_geom::primitives::plane(1.0, 2);
    mesh.positions = vec![
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 3.0),
        Vec3::new(-1.0, 0.0, 3.0),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(deep, 0.0, 0.0),
        Vec3::new(deep, 0.0, 3.0),
        Vec3::new(0.0, 0.0, 3.0),
    ];
    mesh.uvs = vec![at(4.0, 4.0), at(12.0, 4.0), at(12.0, 28.0), at(4.0, 28.0), at(20.0, 4.0), at(28.0, 4.0), at(28.0, 28.0), at(20.0, 28.0)];
    mesh.normals = vec![Vec3::Y; 8];
    mesh.tangents.truncate(8);
    mesh.indices = vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
    mesh.diagonals = Vec::new();
    mesh.submeshes.truncate(1);
    for part in &mut mesh.submeshes {
        (part.start, part.count) = (0, 12);
    }
    let covered = (0..SIDE * SIDE).map(|i| (4..28).contains(&(i / SIDE)) && matches!(i % SIDE, 4..=11 | 20..=27)).collect();
    (mesh, covered)
}

fn sources(mesh: &Mesh, covered: &[bool]) -> Outside {
    Outside::new(covered, (SIDE, SIDE), (0, 0)).across_seams(mesh, 0, (SIDE, SIDE), (0, 0))
}

/// The column as the value, nothing outside the islands.
fn columns(covered: &[bool]) -> Vec<f32> {
    covered.iter().enumerate().map(|(i, c)| if *c { (i as u32 % SIDE) as f32 } else { 0.0 }).collect()
}

fn row(data: &[f32], y: u32) -> Vec<f32> {
    data.iter().skip((y * SIDE) as usize).take(SIDE as usize).copied().collect()
}

#[test]
fn the_ring_shows_the_seams_other_side_and_the_rest_copies_it() {
    let (mesh, covered) = two_squares(1.0);
    let outside = sources(&mesh, &covered);
    let filled = row(&outside.filled(&columns(&covered), 1, true), 16);
    // half a texel outside one seam lies half a texel inside the other: the first texel there
    assert_eq!(filled.get(12), Some(&20.0));
    assert_eq!(filled.get(19), Some(&11.0));
    // farther out the same value goes on, up to the texels nearer to the other island
    assert_eq!(filled.get(13..16), Some([20.0; 3].as_slice()));
    assert_eq!(filled.get(16..19), Some([11.0; 3].as_slice()));
    // the outer sides are no seams
    assert_eq!((filled.first(), filled.last()), (Some(&4.0), Some(&27.0)));
    assert_eq!(filled.get(4..12), row(&columns(&covered), 16).get(4..12), "the islands keep their values");
    let at = (16 * SIDE + 14) as usize;
    assert_eq!(outside.source(at), Some(16 * SIDE + 20), "a mask's fills are read at the far texel's surface");
}

#[test]
fn normals_stay_on_their_side_of_a_seam() {
    let (mesh, covered) = two_squares(1.0);
    let filled = row(&sources(&mesh, &covered).filled(&columns(&covered), 1, false), 16);
    assert_eq!((filled.get(12), filled.get(19)), (Some(&11.0), Some(&20.0)));
}

#[test]
fn the_depth_past_a_seam_is_measured_on_the_mesh() {
    // half a texel outside is an eighth of a texel into a side four times as deep: the point lies between the far
    // island's first texel and its ring, which shows this side
    let (mesh, covered) = two_squares(4.0);
    let outside = sources(&mesh, &covered);
    let point = outside.seams.as_ref().and_then(|seams| seams.crossed.iter().find(|(texel, _)| *texel == 16 * SIDE + 12)).map(|(_, point)| *point);
    assert!(point.is_some_and(|point| point.distance(Vec2::new(20.125, 16.5)) < 1e-3), "{point:?}");
    let filled = row(&outside.filled(&columns(&covered), 1, true), 16);
    assert!(filled.get(12).is_some_and(|value| (15.0..20.0).contains(value)), "{filled:?}");
}

#[test]
fn a_mesh_without_seams_is_padded_from_its_islands() {
    let (mut mesh, covered) = two_squares(1.0);
    for position in mesh.positions.iter_mut().skip(4) {
        position.y += 1.0;
    }
    let filled = row(&sources(&mesh, &covered).filled(&columns(&covered), 1, true), 16);
    assert_eq!((filled.get(12), filled.get(15), filled.get(16), filled.get(19)), (Some(&11.0), Some(&11.0), Some(&20.0), Some(&20.0)));
    assert!(sources(&mesh, &vec![true; (SIDE * SIDE) as usize]).is_empty(), "a full texture needs nothing");
}

#[test]
fn the_nearest_marked_texel_is_found_by_the_straight_distance_inside_its_block() {
    let (width, height) = (24u32, 16u32);
    let marked: Vec<bool> = (0..width * height).map(|i| i * 7919 % 41 == 3 && i % width < 20).collect();
    for block in [(0, 0), (12, 8)] {
        let found = nearest_marked(&marked, (width, height), block);
        let cell = |i: u32| ((i % width).checked_div(block.0), (i / width).checked_div(block.1));
        let away = |a: u32, b: u32| (a % width).abs_diff(b % width).pow(2) + (a / width).abs_diff(b / width).pow(2);
        for (i, &source) in (0..).zip(&found) {
            let best = (0..width * height).filter(|&j| marked[j as usize] && cell(j) == cell(i)).map(|j| away(i, j)).min();
            assert_eq!((source != NONE).then(|| away(i, source)), best, "texel {i} in blocks of {block:?}");
            assert!(source == NONE || (marked[source as usize] && cell(source) == cell(i)));
        }
    }
}
