//! A paint effect's brush alpha (`sourceTransparent`) as a [`ReplayTip`].
//!
//! - The newer round shape (`shape_v2`) is TextureCraft's round alpha: full inside the hardness, a smoothstep to the rim
//!   (measured).
//! - The older round shape (`shape`): rendered from its own graph like any other ([`graph_tip`]): its versions differ at
//!   full hardness. Without the project's graphs it is drawn as a smoothstep from 1 at 0.2 of the radius to 0 at the
//!   rim, divided by `1 − hardness` and cut at 1 (measured; the versions agree below full hardness).
//! - A bitmap alpha: its red × alpha, as an image. A uniform alpha: a full square of its value.
//! - Any other alpha is a compiled graph: [`graph_tip`] renders its grey output with its tweaks and the sources feeding
//!   its image inputs at [`TIP_SIDE`] from the project's decompiled graphs; without them it is a `brush-alpha:<graph>`
//!   blocker. The legacy `gaussian` alpha of the oldest packages, which does not render, is drawn from its name
//!   ([`legacy_gaussian`]).
//! - A dynamic alpha (a graph with a `stampIndex` input, or a source wired to the stroke's seed) cycles through stamps:
//!   [`cycle`] renders each.
//! - A stencil ([`stencil`]): a uniform source is its grey everywhere; a bitmap its red × alpha; a graph its grey output
//!   at [`STENCIL_SIDE`].
//!
//! A tip drawn from its shape (the older round shape, the legacy Gaussian) is drawn once while any step holds it: the
//! steps of a project share it ([`drawn`]).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use rayon::prelude::*;

use texturecraft_compose::ImageRes;
use texturecraft_core::strokes::StampCycle;
use texturecraft_import_reader::blockers::{Blocker, BlockerKey, BlockerKind};
use texturecraft_import_reader::format_names::LEGACY_ALPHA_SUFFIX;
use texturecraft_import_reader::model::{Procedural, ProceduralSource, ProjectSource, STROKE_WIRE_RANDOM_START, STROKE_WIRE_SEED, Tweak, TweakValue};

use super::brush::refused;
use super::{ReplayTip, StencilImage};
use crate::graph_library::GraphLibrary;
use crate::resources::{GreyImage, ProjectImages};

/// Side of a drawn tip image (Measured: an `arrow_circle` stamp ~470 texels across on a 2048 set comes out with edges
/// ~2 texels softer than the original's from 256; 512, 1024 and 2048 all match its edges, 512 the closest).
pub const TIP_SIDE: u32 = 512;
/// Longest side a bitmap tip keeps (larger ones are box-reduced).
pub const MAX_BITMAP_SIDE: u32 = 1024;
/// Side of a stencil drawn by its graph (it spans the whole view, so finer than a tip).
pub const STENCIL_SIDE: u32 = 1024;
/// Longest side a bitmap stencil keeps (Measured on a project painted through photo stencils up to 6K: fingerprints and
/// chips came out softer from 2048; from the full 6K hardly closer than from this, for four times the pixels).
pub const MAX_STENCIL_SIDE: u32 = 4096;
/// Most stamps of a dynamic alpha's cycle rendered.
pub const MAX_CYCLE: u32 = 256;
/// The graph input taking the random seed (file data).
const SEED: &str = "$randomseed";
/// The older round shape: the share of the radius where its smoothstep starts (measured).
const OLD_SHAPE_START: f32 = 0.2;
/// Name of the newer and the older round shape graphs (file data: the graph names the file refers to).
const ROUND_SHAPE: &str = "shape_v2";
const OLD_ROUND_SHAPE: &str = "shape";
/// Name of the legacy Gaussian alpha (file data: the graph name the file refers to).
const LEGACY_GAUSSIAN: &str = "gaussian";
/// The legacy Gaussian alpha's spread: `σ` in halves of the tip's side (Inferred from the name only).
const GAUSSIAN_SIGMA: f32 = 1.0 / 3.0;
/// The note a tip drawn from its name carries.
pub const GAUSSIAN_NOTE: &str = "brush alpha \"gaussian\" (legacy package) drawn as a Gaussian blob, not rendered";

/// The tip of `alpha` (the first entry is the alpha) and a note when it is approximated; or why it cannot be had.
pub fn tip(alpha: &[ProjectSource], images: &ProjectImages, graphs: Option<&GraphLibrary>) -> Result<(ReplayTip, Option<String>), Blocker> {
    match alpha.first() {
        // no alpha: the older round shape, soft
        None => Ok((old_round(0.0), None)),
        Some(ProjectSource::Procedural(p)) => {
            let q = p.procedural.as_ref().ok_or_else(|| refused("alpha-without-procedural", "brush alpha without a graph"))?;
            match (q.name(), round_hardness(&q.tweaks)) {
                (ROUND_SHAPE, Some(h)) => Ok((ReplayTip::Round { hardness: h }, None)),
                // its own graph where the project's graphs are at hand: the versions differ at full hardness (one
                // caps it at 0.995, its edge then soft over the outer 3 % of the radius; measured on its graph)
                (OLD_ROUND_SHAPE, Some(h)) => Ok((graph_tip(q, images, graphs).unwrap_or_else(|_| old_round(h)), None)),
                _ => match graph_tip(q, images, graphs) {
                    Err(_) if is_legacy_gaussian(q) => Ok((legacy_gaussian(), Some(GAUSSIAN_NOTE.to_string()))),
                    tip => Ok((tip?, None)),
                },
            }
        }
        Some(ProjectSource::Bitmap(b)) => {
            let read = images.grey(&b.url, MAX_BITMAP_SIDE, grey).map_err(|e| refused("alpha-bitmap-unreadable", format!("brush alpha {e}")))?;
            let (width, height, values) = read.ok_or_else(|| refused("alpha-bitmap-empty", "brush alpha bitmap is empty"))?;
            Ok((ReplayTip::Image { width, height, values }, None))
        }
        Some(ProjectSource::Uniform(u)) => {
            let v = u.color[0] * u.opacity;
            let v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
            Ok((ReplayTip::Image { width: 1, height: 1, values: Arc::from(vec![v]) }, None))
        }
        Some(other) => Err(refused(&format!("alpha-source-{}", other.kind()), format!("brush alpha source {}", other.kind()))),
    }
}

/// The tip a compiled-graph alpha renders: its grey output with the graph's own tweaks at [`TIP_SIDE`]. Without the
/// project's graphs decompiled, or when the graph does not render, the graph's blocker.
pub fn graph_tip(graph: &Procedural, images: &ProjectImages, graphs: Option<&GraphLibrary>) -> Result<ReplayTip, Blocker> {
    rendered(graph, images, graphs, crate::graph_uses::render_grey)
}

/// The tip of a graph that is its own shape, stamped whole in a mask ([`crate::graph_uses::render_own_shape`]). Blocked
/// as [`graph_tip`] is.
pub fn own_shape_tip(graph: &Procedural, images: &ProjectImages, graphs: Option<&GraphLibrary>) -> Result<ReplayTip, Blocker> {
    rendered(graph, images, graphs, crate::graph_uses::render_own_shape)
}

type Render = fn(&GraphLibrary, &Procedural, u32, &ProjectImages) -> Option<Arc<[f32]>>;

fn rendered(graph: &Procedural, images: &ProjectImages, graphs: Option<&GraphLibrary>, render: Render) -> Result<ReplayTip, Blocker> {
    let name = graph.name();
    let blocked = |why: &str| Blocker::new(BlockerKey::new(BlockerKind::BrushAlpha, name), format!("brush alpha \"{name}\" {why}"));
    let lib = graphs.ok_or_else(|| blocked("is a compiled graph (graphs are kept as placeholders)"))?;
    let values = render(lib, graph, TIP_SIDE, images).ok_or_else(|| blocked("is a compiled graph that does not render"))?;
    Ok(ReplayTip::Image { width: TIP_SIDE, height: TIP_SIDE, values })
}

/// Whether `p` is the legacy Gaussian alpha of the oldest packages.
fn is_legacy_gaussian(p: &Procedural) -> bool {
    p.name() == LEGACY_GAUSSIAN && p.url.contains(LEGACY_ALPHA_SUFFIX)
}

/// The legacy Gaussian alpha drawn from its name: `exp(−r² / 2σ²)`, `r` 1 at the middle of the tip's sides, `σ`
/// [`GAUSSIAN_SIGMA`] (Inferred from the name only, not measured; seen in one project).
pub fn legacy_gaussian() -> ReplayTip {
    let n = TIP_SIDE as usize;
    let values = drawn(DrawnTip::LegacyGaussian, || {
        (0..n * n)
            .map(|i| {
                let u = ((i % n) as f32 + 0.5) / n as f32 * 2.0 - 1.0;
                let v = ((i / n) as f32 + 0.5) / n as f32 * 2.0 - 1.0;
                (-(u * u + v * v) / (2.0 * GAUSSIAN_SIGMA * GAUSSIAN_SIGMA)).exp()
            })
            .collect()
    });
    ReplayTip::Image { width: TIP_SIDE, height: TIP_SIDE, values }
}

/// The stamps a dynamic alpha cycles through, and whether the cycle starts at a stamp drawn from the stroke's seed
/// (measured): as many as the source's `stampCycleCount` says (without one, the graph's own), stamp `i` rendered with
/// `stampIndex` `i` and the count set to that number too (the graph's stored count is not used). A source wired to the
/// stroke's seed gets a cycle too, stamp `i` rendered with seed `i` (inferred: only that the stamps differ is known).
/// Empty for any other alpha, or when a stamp does not render (every dab then lays the tip).
pub fn cycle(alpha: &[ProjectSource], images: &ProjectImages, graphs: Option<&GraphLibrary>) -> (Vec<ReplayTip>, bool) {
    let (Some(ProjectSource::Procedural(p)), Some(lib)) = (alpha.first(), graphs) else { return (Vec::new(), false) };
    let Some(q) = p.procedural.as_ref() else { return (Vec::new(), false) };
    if matches!(q.name(), ROUND_SHAPE | OLD_ROUND_SHAPE) && round_hardness(&q.tweaks).is_some() {
        // one tip, the same for every stamp
        return (Vec::new(), false);
    }
    let Some(StampCycle { count, numbered, seeded, drawn_start }) = stamp_cycle(p) else { return (Vec::new(), false) };
    let mut stamps = Vec::with_capacity(count as usize);
    for i in 0..count as i32 {
        let mut stamp = q.clone();
        let mut set = |id: &str, v: i32| match stamp.tweaks.iter_mut().find(|t| t.identifier == id) {
            Some(t) => t.value = TweakValue::Int(v),
            None => stamp.tweaks.push(Tweak { identifier: id.to_string(), value: TweakValue::Int(v) }),
        };
        if numbered {
            set(StampCycle::INDEX, i);
            set(StampCycle::COUNT, count as i32);
        }
        if seeded {
            set(SEED, i);
        }
        stamps.push(stamp);
    }

    // Each stamp is a small graph that keeps few cores busy: render them side by side
    let rendered: Option<Vec<_>> = stamps.par_iter().map(|stamp| crate::graph_uses::render_grey(lib, stamp, TIP_SIDE, images)).collect();
    let Some(rendered) = rendered else { return (Vec::new(), false) };
    let out = rendered.into_iter().map(|values| ReplayTip::Image { width: TIP_SIDE, height: TIP_SIDE, values }).collect();
    (out, drawn_start)
}

/// The cycle of stamps the strokes give graph source `p`, a brush's alpha or what it paints ([`cycle`]).
pub fn stamp_cycle(p: &ProceduralSource) -> Option<StampCycle> {
    let q = p.procedural.as_ref()?;
    let int = |id: &str| {
        q.tweaks.iter().find(|t| t.identifier == id).map(|t| match &t.value {
            TweakValue::Int(n) => *n,
            TweakValue::Floats(f) => f.first().copied().filter(|v| v.is_finite()).unwrap_or(0.0) as i32,
            _ => 0,
        })
    };
    let numbered = int(StampCycle::INDEX).is_some();
    let seeded = p.stroke_wires & STROKE_WIRE_SEED != 0;
    if !numbered && !seeded {
        return None;
    }
    let count = match p.stamp_cycle {
        0 => int(StampCycle::COUNT).unwrap_or(1),
        n => n.min(MAX_CYCLE) as i32,
    }
    .clamp(1, MAX_CYCLE as i32);
    Some(StampCycle { count: count as u32, numbered, seeded, drawn_start: p.stroke_wires & STROKE_WIRE_RANDOM_START != 0 })
}

/// Most stamps rendered of what a brush paints when only their seeds differ.
const MAX_SEEDED_STAMPS: u32 = 4;

/// The cycle of stamps of graph source `p`, a material a brush paints: [`stamp_cycle`], but where only the seeds differ no more
/// than [`MAX_SEEDED_STAMPS`]. Which seed a dab of the original has is not known, so more stamps only cost time: a character's
/// fur (33 settings of one brush of 16 stamps) came as close to the stored result with 4 as with 16 (its colour's error 3.92
/// and 3.94 levels, 4.91 with 1) and its import took nine minutes with 16, under one without a cycle.
pub fn material_cycle(p: &ProceduralSource) -> Option<StampCycle> {
    stamp_cycle(p).map(|cycle| if cycle.numbered { cycle } else { StampCycle { count: cycle.count.min(MAX_SEEDED_STAMPS), ..cycle } })
}

/// The note for a dynamic alpha whose stamps could not be rendered (`cycled` of them were): every dab lays the first.
pub fn uncycled(alpha: &[ProjectSource], cycled: usize) -> Option<String> {
    let Some(ProjectSource::Procedural(p)) = alpha.first() else { return None };
    let q = p.procedural.as_ref()?;
    (cycled == 0 && p.stamp_cycle > 1).then(|| format!("brush alpha \"{}\" rendered once (its {} stamps do not cycle)", q.name(), p.stamp_cycle))
}

/// A stencil's image from its source; or why it cannot be had.
pub fn stencil(source: &ProjectSource, images: &ProjectImages, graphs: Option<&GraphLibrary>) -> Result<StencilImage, Blocker> {
    match source {
        ProjectSource::Uniform(u) => {
            let v = u.color[0] * u.opacity;
            Ok(StencilImage::Uniform(if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }))
        }
        ProjectSource::Bitmap(b) => {
            let read = images.grey(&b.url, MAX_STENCIL_SIDE, grey).map_err(|e| refused("stencil-bitmap-unreadable", format!("stencil {e}")))?;
            let (width, height, values) = read.ok_or_else(|| refused("stencil-bitmap-empty", "stencil bitmap is empty"))?;
            Ok(StencilImage::Image { width, height, values })
        }
        ProjectSource::Procedural(p) => {
            let q = p.procedural.as_ref().ok_or_else(|| refused("stencil-without-procedural", "stencil without a graph"))?;
            let name = q.name();
            let blocked = |why: &str| Blocker::new(BlockerKey::new(BlockerKind::BrushAlpha, name), format!("stencil \"{name}\" {why}"));
            let lib = graphs.ok_or_else(|| blocked("is a compiled graph (graphs are kept as placeholders)"))?;
            let values = crate::graph_uses::render_grey(lib, q, STENCIL_SIDE, images).ok_or_else(|| blocked("is a compiled graph that does not render"))?;
            Ok(StencilImage::Image { width: STENCIL_SIDE, height: STENCIL_SIDE, values })
        }
        other => Err(refused(&format!("stencil-source-{}", other.kind()), format!("stencil source {}", other.kind()))),
    }
}

/// The round shape `alpha` is (the first entry is the alpha), as the hardness of TextureCraft's round tip, and whether
/// that is the same curve: the newer round shape is, the older one is approximated by a falloff starting where its own
/// does. No alpha is the older shape, soft. `None` for any other alpha (bitmaps, other graphs, constants).
pub fn round_tip_hardness(alpha: &[ProjectSource]) -> Option<(f32, bool)> {
    let old = |h: f32| (OLD_SHAPE_START + (1.0 - OLD_SHAPE_START) * h, false);
    match alpha.first() {
        None => Some(old(0.0)),
        Some(ProjectSource::Procedural(p)) => {
            let q = p.procedural.as_ref()?;
            match (q.name(), round_hardness(&q.tweaks)) {
                (ROUND_SHAPE, Some(h)) => Some((h, true)),
                (OLD_ROUND_SHAPE, Some(h)) => Some(old(h)),
                _ => None,
            }
        }
        Some(_) => None,
    }
}

/// The hardness of a round shape with no other setting away from its default; `None` for any other shape.
fn round_hardness(tweaks: &[Tweak]) -> Option<f32> {
    let mut hardness = 0.0;
    let off = |v: &[f32], d: f32| v.iter().any(|r| (r - d).abs() > 1e-3);
    for t in tweaks {
        match (t.identifier.as_str(), &t.value) {
            ("hardness", TweakValue::Floats(v)) => hardness = v.first().copied().filter(|h| h.is_finite()).unwrap_or(0.0).clamp(0.0, 1.0),
            ("roundness" | "size" | "size_ratio", TweakValue::Floats(v)) if off(v, 1.0) => return None,
            ("shape", TweakValue::Int(n)) if *n != 0 => return None,
            ("angle" | "rotation", TweakValue::Floats(v)) if off(v, 0.0) => return None,
            _ => {}
        }
    }
    Some(hardness)
}

/// The older round shape at `hardness` (measured): `min(1, (1 − S((r − 0.2) / 0.8)) / (1 − h))`, `r` the share of the
/// radius. Its graph's versions agree with it below full hardness; at full hardness one of them caps the hardness at
/// 0.995, which this does not (the tip is drawn from it only when the graph is not at hand).
pub fn old_round_at(r: f32, hardness: f32) -> f32 {
    if r.is_nan() || r >= 1.0 {
        return 0.0;
    }
    let t = ((r - OLD_SHAPE_START) / (1.0 - OLD_SHAPE_START)).clamp(0.0, 1.0);
    let v = 1.0 - t * t * (3.0 - 2.0 * t);
    let keep = (1.0 - hardness.clamp(0.0, 1.0)).max(1e-4);
    (v / keep).min(1.0)
}

/// [`old_round_at`] drawn over the tip's square.
fn old_round(hardness: f32) -> ReplayTip {
    let n = TIP_SIDE as usize;
    let values = drawn(DrawnTip::OldRound(hardness.to_bits()), || {
        (0..n * n)
            .map(|i| {
                let x = ((i % n) as f32 + 0.5) / n as f32 * 2.0 - 1.0;
                let y = ((i / n) as f32 + 0.5) / n as f32 * 2.0 - 1.0;
                old_round_at((x * x + y * y).sqrt(), hardness)
            })
            .collect()
    });
    ReplayTip::Image { width: TIP_SIDE, height: TIP_SIDE, values }
}

/// A tip drawn from its shape alone, at [`TIP_SIDE`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum DrawnTip {
    /// The older round shape at a hardness (its bits).
    OldRound(u32),
    LegacyGaussian,
}

/// The values of the tip `key` (drawn by `draw`), shared with every step still holding the same tip: a project's steps
/// would otherwise hold one copy each (thousands of 1 MB tips in a large one).
fn drawn(key: DrawnTip, draw: impl FnOnce() -> Vec<f32>) -> Arc<[f32]> {
    static DRAWN: Mutex<Option<HashMap<DrawnTip, Weak<[f32]>>>> = Mutex::new(None);
    let mut guard = DRAWN.lock().unwrap_or_else(|e| e.into_inner());
    let held = guard.get_or_insert_with(HashMap::new);
    if let Some(values) = held.get(&key).and_then(Weak::upgrade) {
        return values;
    }
    let values: Arc<[f32]> = Arc::from(draw());
    held.retain(|_, w| w.strong_count() > 0);
    held.insert(key, Arc::downgrade(&values));
    values
}

/// A bitmap's red × alpha, box-reduced to at most `max_side` a side: `(width, height, values)`; `None` when empty.
fn grey(image: &ImageRes, max_side: u32) -> Option<GreyImage> {
    let (w, h) = (image.width, image.height);
    if w == 0 || h == 0 {
        return None;
    }
    let step = w.max(h).div_ceil(max_side.max(1)).max(1);
    let (tw, th) = (w.div_ceil(step), h.div_ceil(step));
    let mut values = Vec::with_capacity(tw as usize * th as usize);
    for ty in 0..th {
        for tx in 0..tw {
            let (mut sum, mut n) = (0.0, 0.0);
            for y in ty * step..((ty + 1) * step).min(h) {
                for x in tx * step..((tx + 1) * step).min(w) {
                    let p = image.rgba.get(y as usize * w as usize + x as usize).copied().unwrap_or([0.0; 4]);
                    let g = p[0] * p[3];
                    sum += if g.is_finite() { g.clamp(0.0, 1.0) } else { 0.0 };
                    n += 1.0;
                }
            }
            values.push(if n > 0.0 { sum / n } else { 0.0 });
        }
    }
    Some((tw, th, Arc::from(values)))
}
