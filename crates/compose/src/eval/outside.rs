//! What graphs reading the stack find outside the UV islands: the nearest island texel's value, or, in a set padded across
//! seams (3D), the surface on the seam's other side

use rayon::prelude::*;
use texturecraft_geom::glam::Vec2;
use texturecraft_geom::{Mesh, UvSeam, UvSeamSide};
use texturecraft_texel::DilationMap;
use texturecraft_texel::dilate::NONE;

/// Farthest a texel next to an island (diagonally too) lies from the island's border, in texels.
const RING_REACH: f32 = 1.5;
/// Rounds of reading the seams' other sides: a far point half a texel from the border reads the far island's own ring too,
/// which holds this side in turn (measured: a second round comes closer to the reference, further ones change nothing).
const RING_ROUNDS: usize = 2;
/// Most a depth is stretched or shrunk between the two sides of a seam.
const MAX_DEPTH_SCALE: f32 = 5.0;

/// For the texels of a region the source of each texel outside the UV islands.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Outside {
    /// The nearest evaluated texel (itself where evaluated); empty when every texel was evaluated or none was.
    flat: Vec<u32>,
    /// Across seams; `None` in a set padded from island edges only.
    seams: Option<SeamRing>,
}

/// The reference app's padding across seams, measured on the channels it stores: the ring of texels next to an island
/// (diagonally too) continues the surface past the seam, read between texels at the same depth on the seam's other side,
/// and every texel farther out copies the nearest texel of the ring.
#[derive(Clone, Debug, PartialEq)]
struct SeamRing {
    width: u32,
    height: u32,
    /// The ring's texels past a seam, each with the point it shows, in texels.
    crossed: Vec<(u32, Vec2)>,
    /// The ring texel each texel past the ring copies ([`NONE`]: it keeps its value).
    ring: Vec<u32>,
    /// The evaluated texel nearest to what each texel shows.
    nearest: Vec<u32>,
}

impl Outside {
    /// The sources in a region of `width` texels, `evaluated` ones holding values, never across the borders of its `block`s
    /// (0: one block).
    pub(super) fn new(evaluated: &[bool], (width, height): (u32, u32), block: (u32, u32)) -> Self {
        if evaluated.iter().all(|c| *c) || !evaluated.contains(&true) {
            return Self::default();
        }
        Self { flat: DilationMap::in_rectangular_blocks(evaluated, width, height, None, block).src, seams: None }
    }

    /// These sources in the reference app's padding across the seams of `mesh` material `material`, for the whole texture.
    pub(super) fn across_seams(mut self, mesh: &Mesh, material: usize, (width, height): (u32, u32), block: (u32, u32)) -> Self {
        if self.flat.len() != width as usize * height as usize {
            return self;
        }
        let ring = ring_of(&self.flat, (width, height), block);
        let crossed = crossed(&UvSeam::of_material(mesh, material), mesh, &ring, (width, height), block);
        let mut copied = nearest_marked(&ring, (width, height), block);
        let mut nearest = self.flat.clone();
        for &(texel, point) in &crossed {
            let at = texel_at(point, (width, height));
            if let (Some(slot), Some(&source)) = (nearest.get_mut(texel as usize), self.flat.get(at)) {
                *slot = source;
            }
        }
        for (i, slot) in copied.iter_mut().enumerate() {
            // The islands and the ring keep their own values
            if self.flat.get(i).is_some_and(|source| *source as usize == i) || *slot as usize == i {
                *slot = NONE;
            }
            if *slot != NONE
                && let Some(&source) = nearest.get(*slot as usize)
                && let Some(near) = nearest.get_mut(i)
            {
                *near = source;
            }
        }
        self.seams = Some(SeamRing { width, height, crossed, ring: copied, nearest });
        self
    }

    /// Whether every texel keeps its own value.
    pub(super) fn is_empty(&self) -> bool {
        self.flat.is_empty()
    }

    /// The evaluated texel whose surface texel `i` shows (itself where evaluated, [`NONE`] without any).
    pub(super) fn source(&self, i: usize) -> Option<u32> {
        self.seams.as_ref().map_or(&self.flat, |seams| &seams.nearest).get(i).copied()
    }

    /// `data` (`comps` values per texel) with the texels outside the islands filled; `across` the seams, or from the nearest
    /// evaluated texel (tangent space normals turn with their island, and the reference keeps them on their side).
    pub(super) fn filled(&self, data: &[f32], comps: usize, across: bool) -> Vec<f32> {
        let mut out = data.to_vec();
        copy_from(&mut out, comps, &self.flat);
        let Some(seams) = self.seams.as_ref().filter(|_| across) else { return out };
        for _ in 0..RING_ROUNDS {
            let shown: Vec<f32> = seams.crossed.iter().flat_map(|&(_, point)| seams.between_texels(&out, comps, point)).collect();
            for (&(texel, _), values) in seams.crossed.iter().zip(shown.chunks_exact(comps)) {
                let at = texel as usize * comps;
                if let Some(slot) = out.get_mut(at..at + comps) {
                    slot.copy_from_slice(values);
                }
            }
        }
        copy_from(&mut out, comps, &seams.ring);
        out
    }
}

impl SeamRing {
    /// The values of `data` at `point` (texels), blended between the four texels around it.
    fn between_texels<'a>(&self, data: &'a [f32], comps: usize, point: Vec2) -> impl Iterator<Item = f32> + 'a {
        let place = point - Vec2::splat(0.5);
        let (low, part) = (place.floor(), place - place.floor());
        let (width, size) = (self.width, (self.width, self.height));
        let corners = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].map(|(dx, dy)| {
            let weight = (if dx > 0.0 { part.x } else { 1.0 - part.x }) * (if dy > 0.0 { part.y } else { 1.0 - part.y });
            (clamped(low + Vec2::new(dx, dy), size), weight)
        });
        (0..comps).map(move |k| corners.iter().map(|&((x, y), weight)| data.get((y * width + x) as usize * comps + k).copied().unwrap_or(0.0) * weight).sum())
    }
}

/// `place` as a texel of a `size` texture.
fn clamped(place: Vec2, (width, height): (u32, u32)) -> (u32, u32) {
    ((place.x.max(0.0) as u32).min(width.saturating_sub(1)), (place.y.max(0.0) as u32).min(height.saturating_sub(1)))
}

/// Index of the texel holding `point`.
fn texel_at(point: Vec2, size: (u32, u32)) -> usize {
    let (x, y) = clamped(point.floor(), size);
    (y * size.0 + x) as usize
}

/// Each texel of `out` with a source in `sources` takes that source's value; a source never takes one itself.
fn copy_from(out: &mut [f32], comps: usize, sources: &[u32]) {
    for (i, &source) in sources.iter().enumerate() {
        if source == NONE || source as usize == i {
            continue;
        }
        let from = source as usize * comps;
        if from + comps <= out.len() && (i + 1) * comps <= out.len() {
            out.copy_within(from..from + comps, i * comps);
        }
    }
}

/// The texels outside the islands (`flat` sends them elsewhere) with an island texel among their eight neighbours in the same
/// block.
fn ring_of(flat: &[u32], (width, height): (u32, u32), block: (u32, u32)) -> Vec<bool> {
    let inside = |x: u32, y: u32| flat.get((y * width + x) as usize).is_some_and(|source| *source == y * width + x);
    let blocks = |x: u32, y: u32| (x.checked_div(block.0), y.checked_div(block.1));
    (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .map(|(x, y)| {
            !inside(x, y)
                && (y.saturating_sub(1)..=(y + 1).min(height - 1))
                    .any(|ny| (x.saturating_sub(1)..=(x + 1).min(width - 1)).any(|nx| inside(nx, ny) && blocks(nx, ny) == blocks(x, y)))
        })
        .collect()
}

/// For each texel the nearest one of `marked` in its block, by the straight distance ([`NONE`] in a block without any): the
/// reference's stripes run square to an island's border, where a [`DilationMap`] steps along the diagonals too.
fn nearest_marked(marked: &[bool], (width, height): (u32, u32), block: (u32, u32)) -> Vec<u32> {
    let (across, down) = (if block.0 == 0 { width } else { block.0 }.max(1) as usize, if block.1 == 0 { height } else { block.1 }.max(1) as usize);
    let (width, height) = (width as usize, height as usize);
    // The nearest marked row of each texel's column, inside the block
    let mut rows = vec![NONE; marked.len()];
    for x in 0..width {
        for top in (0..height).step_by(down) {
            let column = top..(top + down).min(height);
            let mut last: Option<usize> = None;
            for y in column.clone() {
                if marked.get(y * width + x).copied().unwrap_or(false) {
                    last = Some(y);
                }
                if let (Some(row), Some(slot)) = (last, rows.get_mut(y * width + x)) {
                    *slot = row as u32;
                }
            }
            last = None;
            for y in column.rev() {
                if marked.get(y * width + x).copied().unwrap_or(false) {
                    last = Some(y);
                }
                if let (Some(row), Some(slot)) = (last, rows.get_mut(y * width + x))
                    && (*slot == NONE || row - y < y.abs_diff(*slot as usize))
                {
                    *slot = row as u32;
                }
            }
        }
    }
    let mut nearest = vec![NONE; marked.len()];
    nearest.par_chunks_mut(width.max(1)).zip(rows.par_chunks(width.max(1))).enumerate().for_each(|(y, (out, rows))| {
        for (strip, (out, rows)) in out.chunks_mut(across).zip(rows.chunks(across)).enumerate() {
            // The columns whose marked texel is the nearest somewhere along the row, each from where it takes over
            // (the lower envelope of the parabolas of their distances)
            let mut kept: Vec<(usize, f64, f64)> = Vec::new();
            for (x, &row) in rows.iter().enumerate().filter(|(_, row)| **row != NONE) {
                let rise = (y.abs_diff(row as usize) as f64).powi(2);
                let mut from = f64::NEG_INFINITY;
                while let Some(&(other, other_rise, other_from)) = kept.last() {
                    let (here, there) = (x as f64, other as f64);
                    from = ((rise + here * here) - (other_rise + there * there)) / (2.0 * (here - there));
                    if from > other_from {
                        break;
                    }
                    kept.pop();
                    from = f64::NEG_INFINITY;
                }
                kept.push((x, rise, from));
            }
            let mut current = 0;
            for (x, slot) in out.iter_mut().enumerate() {
                while kept.get(current + 1).is_some_and(|(_, _, from)| *from <= x as f64) {
                    current += 1;
                }
                if let Some(&(column, ..)) = kept.get(current)
                    && let Some(&row) = rows.get(column)
                {
                    *slot = row * width as u32 + (strip * across + column) as u32;
                }
            }
        }
    });
    nearest
}

/// One side of a seam in texels.
struct Border {
    start: Vec2,
    along: Vec2,
    /// Unit vector into the island.
    inward: Vec2,
    /// Area of the side's triangle on the mesh for one in the texture, by the seam's length in the texture: how much
    /// surface a texel of depth covers, up to the seam's own length (the same on both sides).
    depth: f32,
}

impl Border {
    fn new(side: UvSeamSide, mesh: &Mesh, size: Vec2) -> Option<Self> {
        let (start, end, apex) = (side.start * size, side.end * size, side.interior * size);
        let along = end - start;
        let length = along.length();
        let height = along.perp_dot(apex - start) / length;
        if length < 1e-6 || height.abs() < 1e-6 || !height.is_finite() {
            return None;
        }
        let [a, b, c] = mesh.tri(side.triangle as usize)?.map(|corner| mesh.positions.get(corner).copied());
        let (a, b, c) = (a?, b?, c?);
        Some(Self { start, along, inward: along.perp() / length * height.signum(), depth: (b - a).cross(c - a).length() / height.abs() })
    }
}

/// The texels of `ring` past a seam, each with the point it shows: as deep on the other side as the texel lies outside,
/// measured on the mesh.
fn crossed(seams: &[UvSeam], mesh: &Mesh, ring: &[bool], (width, height): (u32, u32), block: (u32, u32)) -> Vec<(u32, Vec2)> {
    let size = Vec2::new(width as f32, height as f32);
    let block_of = |point: Vec2| {
        let (x, y) = clamped(point.floor(), (width, height));
        (x.checked_div(block.0), y.checked_div(block.1))
    };
    // Each texel's nearest seam so far
    let mut nearest: std::collections::BTreeMap<u32, (f32, Vec2)> = std::collections::BTreeMap::new();
    for seam in seams {
        let [Some(first), Some(second)] = seam.sides.map(|side| Border::new(side, mesh, size)) else { continue };
        for (near, far) in [(&first, &second), (&second, &first)] {
            let scale = near.depth / far.depth;
            let scale = if scale.is_finite() { scale.clamp(1.0 / MAX_DEPTH_SCALE, MAX_DEPTH_SCALE) } else { 1.0 };
            let end = near.start + near.along;
            let (low, high) = (near.start.min(end) - Vec2::splat(RING_REACH), near.start.max(end) + Vec2::splat(RING_REACH));
            let ((x0, y0), (x1, y1)) = (clamped(low.floor(), (width, height)), clamped(high.floor(), (width, height)));
            for (x, y) in (y0..=y1).flat_map(|y| (x0..=x1).map(move |x| (x, y))) {
                let texel = y * width + x;
                if !ring.get(texel as usize).copied().unwrap_or(false) {
                    continue;
                }
                let point = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let share = ((point - near.start).dot(near.along) / near.along.length_squared()).clamp(0.0, 1.0);
                let foot = near.start + near.along * share;
                let distance = point.distance(foot);
                if distance > RING_REACH || nearest.get(&texel).is_some_and(|(nearer, _)| distance >= *nearer) {
                    continue;
                }
                // Padding stays inside its UV tile
                if block_of(foot + near.inward * 0.5) != block_of(point) {
                    continue;
                }
                nearest.insert(texel, (distance, far.start + far.along * share + far.inward * distance * scale));
            }
        }
    }
    nearest.into_iter().map(|(texel, (_, point))| (texel, point)).collect()
}

#[cfg(test)]
#[path = "outside/tests.rs"]
mod tests;
