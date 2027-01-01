//! Graph sources and graph effects ([`texturecraft_core::GraphRef`]) evaluated through the graph runtime
//! (`texturecraft-graph`), and their cooked outputs.
//!
//! A document's [`GraphStore`] holds the graph texts by key and the cooked outputs. A cook is one render of a graph for
//! one texture set: every output it keeps, as 16-bit tiles like painted pixels ([`Cooked`]). Cooks are keyed by
//! everything that decides their pixels ([`GraphStore::cook_key`]), so a cook found under its key is used as it is,
//! with no render, and a reference whose key changed (another parameter value, a re-baked mesh map, an evaluator change
//! in a node kind the graph uses) is rendered again alone. A project file stores the cooks it uses
//! (`texturecraft-formats`), so a converted project opens without rendering its graphs.
//!
//! Renders run their parallel work on a pool of their own: the compositor's threads ask for cooks while they composite
//! in parallel, and a thread of its pool must never wait for a render running on its own pool ([`once`]). Values reach
//! the compositor at the boundary ([`graph_to_channel`], [`channel_to_graph`]): a graph's images hold display values
//! (colour sRGB, height 0..1 around 0.5, normals with green pointing down), TextureCraft's channels linear colour,
//! signed height and normals with green up.

pub mod budget;
mod cook_use;
pub mod kept;
pub mod once;
mod outputs;
mod parameters;
mod plans;
mod profiling;
pub mod spill;
pub use parameters::GraphParameter;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, PoisonError, Weak};

use rayon::prelude::*;

use texturecraft_core::{BakedMap, Channel, ChannelKind, GraphInput, GraphRef, LayerId, MAX_GRAPH_NESTING, MinifiedReads, StableHash};
use texturecraft_geom::glam::Vec2;
pub use texturecraft_graph::context::Cancel;
use texturecraft_graph::context::{EvalContext, Files};
pub use texturecraft_graph::graph::Graph as RuntimeGraph;
use texturecraft_graph::graph::{Graph, GraphInstance, PreparedGraph};
use texturecraft_graph::rayon::ThreadPool;
pub use texturecraft_graph::tex::Tex;
use texturecraft_texel::{TILE, TileImage, from_u16, linear_to_srgb, srgb_to_linear, to_u16};

use crate::minify::{Minify, pixel_pair};
use crate::store::{BakedMaps, ImageRes, ImageStore, Texels};
use cook_use::CookUse;
pub use kept::KeptCooks;
use once::Slots;

/// Largest side a graph is rendered at: renders of larger texture sets are sampled up. A guard of ours (memory and
/// time), not a measured rule. Graphs with fine grain look different at another size, so a 4K texture set needs its
/// graphs at 4K; the web build, with 4 GB of memory at most, keeps 2K.
pub const MAX_SIDE: usize = if cfg!(target_arch = "wasm32") { 2048 } else { 4096 };

/// Parsed graphs kept for re-rendering with other values.
const PARSED_KEPT: usize = 32;

/// One use of a graph in a document: the texture set, the layer (a fill's source) or effect running it and the channel
/// it is read for (`None`: a mask or a nested read). The cook each use read last is remembered (and saved), so that a
/// use whose key changed and cannot be rendered again keeps its last pixels.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub struct GraphUse {
    pub set: usize,
    pub id: LayerId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel: Option<Channel>,
}

/// One render of a graph: its kept outputs as 16-bit tiles (one component for grey outputs, else RGBA), and which of
/// them the graph declares linear (`meta working`).
#[derive(Clone, Debug, PartialEq)]
pub struct Cooked {
    pub outputs: BTreeMap<String, TileImage>,
    pub linear: BTreeSet<String>,
    /// The outputs' mip levels, built when a projection first reads one smaller than it is rendered.
    mips: Mips,
    /// The same with the outputs' colour taken from sRGB to linear light first.
    light_mips: Mips,
}

impl Cooked {
    pub fn new(outputs: BTreeMap<String, TileImage>, linear: BTreeSet<String>) -> Cooked {
        let mips = || Mips(outputs.keys().map(|k| (k.clone(), OnceLock::new())).collect());
        let (mips, light_mips) = (mips(), mips());
        Cooked { outputs, linear, mips, light_mips }
    }

    /// Every output stored as it is rendered: the same data whether rendered here or loaded from a file.
    pub fn from_textures(outs: BTreeMap<String, Tex>, linear: BTreeSet<String>) -> Cooked {
        let outputs = outs.into_iter().map(|(name, t)| (name, quantize(&t))).collect();
        Cooked::new(outputs, linear)
    }

    /// Output `name` (`None`: the first) at texture coordinates (u, v), prefiltered over `footprint` (the texel's size in
    /// texture coordinates): bilinear where a texel covers at most one pixel of the output, else trilinear between the
    /// mip levels around the footprint, as a GPU reads a minified texture (a pattern repeated many times over the
    /// texture set averages out instead of aliasing).
    pub fn sample_filtered(&self, name: Option<&str>, u: f32, v: f32, footprint: f32) -> Option<[f32; 4]> {
        let (key, image) = match name {
            Some(n) => self.outputs.get_key_value(n)?,
            None => self.outputs.iter().next()?,
        };
        let size = image.width().max(image.height()) as f32;
        let lod = (footprint * size).log2();
        if !lod.is_finite() || lod <= 0.0 {
            return Some(sample(image, u, v));
        }
        let mut spare = Vec::new();
        let levels = self.mips.of(key, image, false, &mut spare);
        let at =
            |k: usize| if k == 0 { sample(image, u, v) } else { levels.get(k - 1).or(levels.last()).map_or_else(|| sample(image, u, v), |m| m.sample(u, v)) };
        let lo = lod.floor() as usize;
        let t = lod - lod.floor();
        let (a, b) = (at(lo), at(lo + 1));
        Some(std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t))
    }

    /// [`Cooked::sample_filtered`] repeating only along the axes `wrap` names (u, v): along the others the edge pixels
    /// extend and coordinates outside 0..1 have no value (`None`, as for a missing output).
    pub fn sample_wrapped(&self, name: Option<&str>, u: f32, v: f32, footprint: f32, wrap: [bool; 2]) -> Option<[f32; 4]> {
        if wrap == [true, true] {
            return self.sample_filtered(name, u, v, footprint);
        }
        if !u.is_finite() || !v.is_finite() || !(wrap[0] || (0.0..=1.0).contains(&u)) || !(wrap[1] || (0.0..=1.0).contains(&v)) {
            return None;
        }
        let (key, image) = match name {
            Some(n) => self.outputs.get_key_value(n)?,
            None => self.outputs.iter().next()?,
        };
        let size = image.width().max(image.height()) as f32;
        let lod = (footprint * size).log2();
        if !lod.is_finite() || lod <= 0.0 {
            return Some(sample_wrap(image, u, v, wrap));
        }
        let mut spare = Vec::new();
        let levels = self.mips.of(key, image, false, &mut spare);
        let at = |k: usize| {
            if k == 0 {
                sample_wrap(image, u, v, wrap)
            } else {
                levels.get(k - 1).or(levels.last()).map_or_else(|| sample_wrap(image, u, v, wrap), |m| m.sample_wrap(u, v, wrap))
            }
        };
        let lo = lod.floor() as usize;
        let t = lod - lod.floor();
        let (a, b) = (at(lo), at(lo + 1));
        Some(std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t))
    }

    /// Output `name` (`None`: the first) at `uv` as a texel spanning `across` and `down` (image units) reads it under the
    /// measured rules ([`Minify`]), repeating along the axes `wrap` names as [`Cooked::sample_wrapped`]. `light`: the
    /// output is sRGB colour, read and returned in linear light.
    pub fn sample_minified(&self, name: Option<&str>, uv: Vec2, sides: [Vec2; 2], wrap: [bool; 2], light: bool, reads: MinifiedReads) -> Option<[f32; 4]> {
        if !uv.is_finite() || !(wrap[0] || (0.0..=1.0).contains(&uv.x)) || !(wrap[1] || (0.0..=1.0).contains(&uv.y)) {
            return None;
        }
        let (key, image) = match name {
            Some(n) => self.outputs.get_key_value(n)?,
            None => self.outputs.iter().next()?,
        };
        let minify = Minify::new(reads, sides, Vec2::new(image.width() as f32, image.height() as f32));
        let mut spare = Vec::new();
        let levels = match (minify.reads_mips(), light) {
            (false, _) => &[],
            (true, false) => self.mips.of(key, image, false, &mut spare),
            (true, true) => self.light_mips.of(key, image, true, &mut spare),
        };
        Some(minify.read(uv, |at, level| match level.checked_sub(1).and_then(|k| levels.get(k).or(levels.last())) {
            Some(mip) => mip.sample_wrap(at.x, at.y, wrap),
            None if light => sample_light(image, at.x, at.y, wrap),
            None => sample_wrap(image, at.x, at.y, wrap),
        }))
    }

    pub fn bytes(&self) -> usize {
        self.outputs.values().map(TileImage::bytes).sum()
    }

    /// Bytes the cook holds in memory: its tiles and the mip levels built so far.
    pub fn resident_bytes(&self) -> usize {
        self.bytes() + self.mips.bytes() + self.light_mips.bytes()
    }

    /// Output `name` (`None`: the first).
    pub fn output(&self, name: Option<&str>) -> Option<&TileImage> {
        match name {
            Some(n) => self.outputs.get(n),
            None => self.outputs.values().next(),
        }
    }

    /// Cached mip levels below the base image, in the graph's stored colour space or (`light`) of its sRGB colour in
    /// linear light.
    pub fn output_mips(&self, name: &str, light: bool) -> Option<Arc<Vec<Mip>>> {
        let image = self.outputs.get(name)?;
        let mips = if light { &self.light_mips } else { &self.mips };
        Some(match mips.0.get(name) {
            Some(slot) => Arc::clone(slot.get_or_init(|| Arc::new(mip_levels(image, light)))),
            None => Arc::new(mip_levels(image, light)),
        })
    }

    /// Whether output `name` holds linear colour.
    pub fn is_linear(&self, name: Option<&str>) -> bool {
        let first = || self.outputs.keys().next().map(String::as_str);
        name.or_else(first).is_some_and(|n| self.linear.contains(n))
    }
}

/// The mip levels of a cook's outputs, by output, each built when that output is first read smaller than it is
/// rendered (a cache: cooks holding the same outputs compare equal whatever it holds).
#[derive(Clone, Debug, Default)]
struct Mips(BTreeMap<String, OnceLock<Arc<Vec<Mip>>>>);

impl Mips {
    /// The levels of output `key` (`image`), built now if they are not yet (`light`: from its colour in linear light).
    fn of<'a>(&'a self, key: &str, image: &TileImage, light: bool, spare: &'a mut Vec<Mip>) -> &'a [Mip] {
        match self.0.get(key) {
            Some(slot) => slot.get_or_init(|| Arc::new(mip_levels(image, light))),
            // an output put in after the cook was made: built for this read only
            None => {
                *spare = mip_levels(image, light);
                spare
            }
        }
    }
}

impl Mips {
    /// Bytes of the levels built so far.
    fn bytes(&self) -> usize {
        let level_bytes = |level: &Mip| match &level.px {
            MipPixels::Rgba(px) => px.len() * std::mem::size_of::<[f32; 4]>(),
            MipPixels::Grey(px) => px.len() * std::mem::size_of::<f32>(),
        };
        self.0.values().filter_map(|slot| slot.get()).flat_map(|levels| levels.iter()).map(level_bytes).sum()
    }
}

impl PartialEq for Mips {
    fn eq(&self, _: &Mips) -> bool {
        true
    }
}

/// One mip level, row by row.
#[derive(Debug)]
pub struct Mip {
    w: usize,
    h: usize,
    px: MipPixels,
}

impl Mip {
    pub fn size(&self) -> [u32; 2] {
        [self.w as u32, self.h as u32]
    }

    pub fn pixels(&self) -> &MipPixels {
        &self.px
    }
}

/// A level's pixels: RGBA, or one value for a grey opaque output (read as that value three times and alpha 1, which is
/// what the RGBA form of such an output holds bit for bit: the mean of four equal channels is the same in each, and
/// the mean of four ones is one).
#[derive(Debug)]
pub enum MipPixels {
    Rgba(Vec<[f32; 4]>),
    Grey(Vec<f32>),
}

impl Mip {
    fn at(&self, x: i64, y: i64) -> [f32; 4] {
        let (w, h) = (self.w.max(1) as i64, self.h.max(1) as i64);
        let i = (y.rem_euclid(h) * w + x.rem_euclid(w)) as usize;
        match &self.px {
            MipPixels::Rgba(px) => px.get(i).copied().unwrap_or([0.0; 4]),
            MipPixels::Grey(px) => px.get(i).map_or([0.0; 4], |g| [*g, *g, *g, 1.0]),
        }
    }

    /// Bilinear sample repeating along the axes `wrap` names, the edge extended along the others.
    fn sample_wrap(&self, u: f32, v: f32, wrap: [bool; 2]) -> [f32; 4] {
        match &self.px {
            MipPixels::Rgba(px) => bilinear(u, v, [self.w, self.h], wrap, |x, y| px.get(y * self.w + x).copied().unwrap_or([0.0; 4])),
            MipPixels::Grey(px) => bilinear(u, v, [self.w, self.h], wrap, |x, y| px.get(y * self.w + x).map_or([0.0; 4], |g| [*g, *g, *g, 1.0])),
        }
    }

    /// Bilinear sample with wrap-around (v down), as [`sample`].
    fn sample(&self, u: f32, v: f32) -> [f32; 4] {
        self.sample_wrap(u, v, [true, true])
    }

    /// Half the size (at least one pixel): each pixel the mean of the two by two it covers.
    fn halved(&self) -> Mip {
        let (w, h) = ((self.w / 2).max(1), (self.h / 2).max(1));
        let mean = |i: usize| -> [f32; 4] {
            let (x, y) = ((i % w) as i64 * 2, (i / w) as i64 * 2);
            let q = [self.at(x, y), self.at(x + 1, y), self.at(x, y + 1), self.at(x + 1, y + 1)];
            std::array::from_fn(|k| (q[0][k] + q[1][k] + q[2][k] + q[3][k]) * 0.25)
        };
        let px = match &self.px {
            MipPixels::Rgba(_) => MipPixels::Rgba((0..w * h).map(mean).collect()),
            MipPixels::Grey(_) => MipPixels::Grey((0..w * h).map(|i| mean(i)[0]).collect()),
        };
        Mip { w, h, px }
    }
}

/// The mip levels of `img` below itself, halving down to one pixel (`light`: of its colour in linear light).
fn mip_levels(img: &TileImage, light: bool) -> Vec<Mip> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let at = |i: usize| {
        let (x, y) = (i % w.max(1), i / w.max(1));
        if light { light_pixel(img, x, y) } else { texel(img, x as i64, y as i64) }
    };
    // a one-component output reads as its value three times and alpha 1
    let px = if img.comps() == 1 { MipPixels::Grey((0..w * h).map(|i| at(i)[0]).collect()) } else { MipPixels::Rgba((0..w * h).map(at).collect()) };
    let base = Mip { w, h, px };
    let mut levels = vec![base];
    while let Some(last) = levels.last()
        && (last.w > 1 || last.h > 1)
    {
        let next = last.halved();
        levels.push(next);
    }
    levels.remove(0);
    levels
}

/// A float image as tiles of 16-bit values (0..1; values outside are clamped). Grey opaque images keep one component.
fn quantize(t: &Tex) -> TileImage {
    let grey = t.px.iter().all(|p| p[0] == p[1] && p[1] == p[2] && p[3] == 1.0);
    let comps = if grey { 1 } else { 4 };
    let (w, h) = (t.w as u32, t.h as u32);
    let mut img = TileImage::new(w, h, comps);
    for ty in 0..img.tiles_y() {
        for tx in 0..img.tiles_x() {
            let mut data = vec![0u16; TILE as usize * TILE as usize * comps];
            for ly in 0..TILE {
                for lx in 0..TILE {
                    let (x, y) = (tx * TILE + lx, ty * TILE + ly);
                    if x >= w || y >= h {
                        continue;
                    }
                    let p = t.px.get((y * w + x) as usize).copied().unwrap_or([0.0; 4]);
                    let o = (ly * TILE + lx) as usize * comps;
                    for (k, slot) in data.iter_mut().skip(o).take(comps).enumerate() {
                        *slot = to_u16(p.get(k).copied().unwrap_or(0.0));
                    }
                }
            }
            img.set_tile(tx, ty, Some(Arc::new(data)));
        }
    }
    img
}

/// Texel (x, y) of an image as RGBA (wrapping around).
fn texel(img: &TileImage, x: i64, y: i64) -> [f32; 4] {
    let (w, h) = (i64::from(img.width().max(1)), i64::from(img.height().max(1)));
    let v = img.get(x.rem_euclid(w) as u32, y.rem_euclid(h) as u32);
    match img.comps() {
        1 => {
            let g = from_u16(v[0]);
            [g, g, g, 1.0]
        }
        _ => v.map(from_u16),
    }
}

/// Bilinear value at texture coordinates (`u`, `v`) (v down) of an image of `size` pixels that `at` gives, repeating along
/// the axes `wrap` names, the edge pixels extended along the others.
fn bilinear(u: f32, v: f32, size: [usize; 2], wrap: [bool; 2], at: impl Fn(usize, usize) -> [f32; 4]) -> [f32; 4] {
    if !u.is_finite() || !v.is_finite() {
        return [0.0; 4];
    }
    let (fx, fy) = (u * size[0] as f32 - 0.5, v * size[1] as f32 - 0.5);
    let (tx, ty) = (fx - fx.floor(), fy - fy.floor());
    let [left, right] = pixel_pair(fx.floor() as i64, size[0], wrap[0]);
    let [top, bottom] = pixel_pair(fy.floor() as i64, size[1], wrap[1]);
    let (a, b, c, d) = (at(left, top), at(right, top), at(left, bottom), at(right, bottom));
    std::array::from_fn(|k| {
        let top = a[k] + (b[k] - a[k]) * tx;
        let bot = c[k] + (d[k] - c[k]) * tx;
        top + (bot - top) * ty
    })
}

/// The linear light of every stored sRGB value.
static LIGHT: LazyLock<Vec<f32>> = LazyLock::new(|| (0..=u16::MAX).map(|value| srgb_to_linear(from_u16(value))).collect());

/// Pixel (x, y) of an sRGB colour image in linear light, its alpha as it is.
fn light_pixel(img: &TileImage, x: usize, y: usize) -> [f32; 4] {
    let light = |value: u16| LIGHT.get(usize::from(value)).copied().unwrap_or(0.0);
    let [red, green, blue, alpha] = img.get(x as u32, y as u32);
    if img.comps() == 1 { [light(red), light(red), light(red), 1.0] } else { [light(red), light(green), light(blue), from_u16(alpha)] }
}

/// [`sample`] repeating along the axes `wrap` names (u, v), the edge pixels extended along the others.
pub fn sample_wrap(img: &TileImage, u: f32, v: f32, wrap: [bool; 2]) -> [f32; 4] {
    bilinear(u, v, [img.width() as usize, img.height() as usize], wrap, |x, y| texel(img, x as i64, y as i64))
}

/// [`sample_wrap`] of an sRGB colour image in linear light.
fn sample_light(img: &TileImage, u: f32, v: f32, wrap: [bool; 2]) -> [f32; 4] {
    bilinear(u, v, [img.width() as usize, img.height() as usize], wrap, |x, y| light_pixel(img, x, y))
}

/// Bilinear sample with wrap-around at texture coordinates (v down).
pub fn sample(img: &TileImage, u: f32, v: f32) -> [f32; 4] {
    sample_wrap(img, u, v, [true, true])
}

/// The value at texel (x, y) of an image covering `size`: the very texel when the sizes agree, else sampled.
pub fn at_texel(img: &TileImage, x: u32, y: u32, size: (u32, u32)) -> [f32; 4] {
    if (img.width(), img.height()) == size {
        return texel(img, i64::from(x), i64::from(y));
    }
    sample(img, (x as f32 + 0.5) / size.0.max(1) as f32, (y as f32 + 0.5) / size.1.max(1) as f32)
}

/// A graph's value as channel `kind` holds it. Colour: the graph's display (sRGB) values made linear, unless the output
/// is declared linear. Data (user channels): as the graph gives it. Height: the graph's 0..1 over the signed −1..1,
/// 0.5 the flat surface (a filter giving floating point values has them laid so by its cook, [`RenderEnv::signed`]).
/// Normal: green flipped (a graph's normals point green down) and blue rebuilt from red and green as a unit normal's.
pub fn graph_to_channel(kind: ChannelKind, v: [f32; 4], linear: bool) -> [f32; 3] {
    match kind {
        ChannelKind::Color if linear => [v[0], v[1], v[2]],
        ChannelKind::Data => [v[0], v[1], v[2]],
        ChannelKind::Color => [srgb_to_linear(v[0]), srgb_to_linear(v[1]), srgb_to_linear(v[2])],
        ChannelKind::Signed => [2.0 * v[0] - 1.0; 3],
        ChannelKind::NormalMap => {
            let (x, y) = (2.0 * v[0] - 1.0, 2.0 * (1.0 - v[1]) - 1.0);
            [v[0], 1.0 - v[1], 0.5 + 0.5 * (1.0 - x * x - y * y).max(0.0).sqrt()]
        }
        ChannelKind::Scalar => [v[0]; 3],
    }
}

/// [`graph_to_channel`] undone: a channel value as a graph's input reads it (`linear`: the input is declared linear).
pub fn channel_to_graph(kind: ChannelKind, v: [f32; 3], linear: bool) -> [f32; 3] {
    match kind {
        ChannelKind::Color if linear => v,
        ChannelKind::Data => v,
        ChannelKind::Color => v.map(linear_to_srgb),
        ChannelKind::Signed => [(v[0] + 1.0) * 0.5; 3],
        ChannelKind::NormalMap => [v[0], 1.0 - v[1], v[2]],
        ChannelKind::Scalar => [v[0]; 3],
    }
}

/// What a render reads of the texture set besides the graph.
#[derive(Clone, Copy)]
pub struct RenderEnv<'a> {
    pub baked: &'a BakedMaps,
    pub images: &'a ImageStore,
    /// Texels across and down the graph is rendered at.
    pub size: [usize; 2],
    /// The graph filters a signed channel (height) through one of its [`GraphRef::float_outputs`]: what it reads of the
    /// stack and what it gives are laid over 0..1 (as a cook keeps them) only outside the graph, which sees the signed
    /// values.
    pub signed: bool,
}

impl RenderEnv<'_> {
    /// The render size for a texture set of `size` (a UV-tiled one: a tile's): the set's own (halved until it fits the
    /// limit), as the reference app renders a graph in the shape of its set, so a noise as fine as a texel stays that fine
    /// both ways; square, of the longer side, where the render is laid on UV tiles (`tiled`), each showing the whole of it.
    pub fn size_for(size: (u32, u32), tiled: bool) -> [usize; 2] {
        let (w, h) = (size.0.max(1) as usize, size.1.max(1) as usize);
        let longer = w.max(h);
        if tiled || w == h {
            return [longer.min(MAX_SIDE); 2];
        }
        let over = longer.div_ceil(MAX_SIDE);
        [(w / over).max(1), (h / over).max(1)]
    }
}

/// The slot of a cook's `given` holding the texture set's UV mask ([`GraphInput::UvMask`]): every input reading it gets
/// it, the graphs nested in the cooked one too (no input of a graph has this index). Without it, they read black.
pub const UV_MASK_GIVEN: u32 = u32::MAX;

/// The slot of a cook's `given` holding the surface's position ([`GraphInput::MeshPosition`]), read as [`UV_MASK_GIVEN`] is.
pub const MESH_POSITION_GIVEN: u32 = u32::MAX - 1;

/// The slot of a cook's `given` holding baked map `map` as the cook's own UV tile has it ([`GraphInput::Baked`]), read
/// as [`UV_MASK_GIVEN`] is. Without it, the inputs read the whole set's map.
pub const fn baked_given(map: BakedMap) -> u32 {
    MESH_POSITION_GIVEN - 1 - map as u32
}

/// Whether `slot` of a cook's `given` holds something of the mesh (read by what an input is, not by its index).
fn given_of_mesh(slot: u32) -> bool {
    slot >= MESH_POSITION_GIVEN - BakedMap::ALL.len() as u32
}

/// What of the mesh a cook's `given` holds that graph `inner`, nested in the cooked one, reads.
fn mesh_given_to(given: &[(u32, Tex)], inner: &GraphRef) -> Vec<(u32, Tex)> {
    let baked = inner.baked_read();
    let read = |slot: u32| match slot {
        UV_MASK_GIVEN => inner.reads_uv_mask(),
        MESH_POSITION_GIVEN => inner.reads_mesh_position(),
        _ => baked.iter().any(|map| baked_given(*map) == slot),
    };
    given.iter().filter(|(slot, _)| read(*slot)).cloned().collect()
}

/// `map` on the values of `t`, its alpha left as it is.
fn per_value(t: &mut Tex, map: impl Fn(f32) -> f32) {
    t.px.iter_mut().flat_map(|p| p.iter_mut().take(3)).for_each(|v| *v = map(*v));
}

/// `t` at `width` × `height` (nearest texel).
fn at_size(t: &Tex, [width, height]: [usize; 2]) -> Tex {
    if (t.w, t.h) == (width, height) {
        return t.clone();
    }
    let (w, h) = (t.w.max(1), t.h.max(1));
    let px = (0..width * height)
        .map(|i| {
            let (x, y) = ((i % width) * w / width, (i / width) * h / height);
            t.px.get(y * w + x).copied().unwrap_or([0.0, 0.0, 0.0, 1.0])
        })
        .collect();
    Tex { w: width, h: height, px }
}

/// One UV tile of a UV-tiled set as a graph cooked tile by tile is cooked for it (see [`GraphStore::cook_tiles_for`]): the
/// tile's top-left texel in the set's atlas, its side in texels, and what the graph is given there (`side` × `side`).
pub struct TileCook {
    pub origin: (u32, u32),
    pub side: u32,
    pub given: Vec<(u32, Tex)>,
}

/// The cooks of a set's UV tiles laid where the tiles sit in its atlas of `size` texels; 0 between them.
fn laid(parts: &[(&TileCook, Arc<Cooked>)], size: (u32, u32)) -> Cooked {
    let mut outputs: BTreeMap<String, TileImage> = BTreeMap::new();
    let mut linear = BTreeSet::new();
    for (tile, cooked) in parts {
        linear.extend(cooked.linear.iter().cloned());
        for (name, image) in &cooked.outputs {
            let out = outputs.entry(name.clone()).or_insert_with(|| TileImage::new(size.0, size.1, image.comps()));
            let rendered = (image.width(), image.height()) == (tile.side, tile.side);
            for y in 0..tile.side {
                for x in 0..tile.side {
                    let v = if rendered { image.get(x, y) } else { at_texel(image, x, y, (tile.side, tile.side)).map(to_u16) };
                    out.set(tile.origin.0 + x, tile.origin.1 + y, &v[..out.comps()]);
                }
            }
        }
    }
    Cooked::new(outputs, linear)
}

/// The images a cook is given: whole, or each UV tile's.
pub enum Given {
    Whole(Vec<(u32, Tex)>),
    Tiles(Vec<TileCook>),
}

/// `value`'s `output` with what `coverage`'s holds (0 lying in the middle, [`RenderEnv::signed`]) as its alpha, 0..1.
fn covered_by(value: &Cooked, coverage: &Cooked, output: &str) -> Cooked {
    let mut outputs = value.outputs.clone();
    if let (Some(image), Some(cover)) = (value.outputs.get(output), coverage.outputs.get(output)) {
        let size = (image.width(), image.height());
        let mut out = TileImage::new(size.0, size.1, 4);
        for (x, y) in (0..size.1).flat_map(|y| (0..size.0).map(move |x| (x, y))) {
            let [r, g, b, _] = texel(image, i64::from(x), i64::from(y));
            let alpha = 2.0 * at_texel(cover, x, y, size)[0] - 1.0;
            out.set(x, y, &[r, g, b, alpha.clamp(0.0, 1.0)].map(to_u16));
        }
        outputs.insert(output.to_string(), out);
    }
    Cooked::new(outputs, value.linear.clone())
}

/// What went wrong with one use, for `project.inspect` and the import report.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct UseProblem {
    pub graph: String,
    /// True when the use shows the pixels it was cooked with before (its key changed and it could not be rendered
    /// again); false when it shows nothing.
    pub stale: bool,
    pub reason: String,
}

/// Listeners for cold graph cooks and for CPU nodes encountered while a GPU backend is available.
#[derive(Clone)]
pub struct CookTrace {
    pub line: Arc<dyn Fn(String) + Send + Sync>,
    pub cpu_report: Option<Arc<dyn Fn(GraphCpuReport) + Send + Sync>>,
}
pub use profiling::{GraphCpuNode, GraphCpuReport};
pub use texturecraft_graph::accelerator::Accelerator as GraphAccelerator;

/// Cooked outputs and what is known about them, shared by every snapshot of a document (a cook's key decides its
/// pixels, so snapshots never disagree about one).
#[derive(Default)]
pub struct CookCache {
    cooks: Slots<String, Result<Arc<Cooked>, String>>,
    /// Results a background resize can read without changing the live document's graph uses.
    resize_source: Option<Arc<CookCache>>,
    resize_cache_hits: AtomicUsize,
    /// The cook each use read last.
    uses: Mutex<BTreeMap<GraphUse, CookUse>>,
    problems: Mutex<BTreeMap<GraphUse, UseProblem>>,
    renders: AtomicUsize,
    parsed: Mutex<HashMap<String, Arc<PreparedGraph>>>,
    outputs: Mutex<outputs::OutputCache>,
    parameters: Mutex<HashMap<String, Arc<[GraphParameter]>>>,
    kinds: Mutex<HashMap<String, u128>>,
    baked_fingerprints: Mutex<Fingerprints<Texels>>,
    image_fingerprints: Mutex<Fingerprints<ImageRes>>,
    pool: OnceLock<Option<Arc<ThreadPool>>>,
    trace: Mutex<Option<CookTrace>>,
    accelerator: Mutex<Option<Arc<dyn GraphAccelerator>>>,
    /// Where cooks are also kept between documents and runs ([`kept`]), if anywhere.
    kept: Mutex<Option<Arc<dyn KeptCooks>>>,
    /// Cooks found there instead of rendered.
    kept_found: AtomicUsize,
    /// Cooks moved out of memory ([`GraphStore::spill_cooks`]).
    spilled: spill::Spill,
    /// Cooks made available since the store was made: rendered, found where kept or read back from a spill.
    filled: AtomicUsize,
    /// Renders running now: their finished nodes and the nodes they run (see [`GraphStore::cook_progress`]).
    running: Mutex<Vec<RunningCook>>,
    /// Stops renders running for this document.
    pub cancel: Cancel,
}

impl std::fmt::Debug for CookCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CookCache").field("cooks", &self.cooks.values().len()).field("renders", &self.renders.load(Ordering::Relaxed)).finish_non_exhaustive()
    }
}

/// A document's graphs: texts by key and the cooks (see the module docs).
#[derive(Clone, Debug, Default)]
pub struct GraphStore {
    /// Graph texts by text key ([`texturecraft_core::text_key`]).
    pub texts: BTreeMap<String, Arc<str>>,
    pub cooks: Arc<CookCache>,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

type Fingerprints<T> = HashMap<usize, (Weak<T>, u128)>;

fn fingerprint<T>(cache: &Mutex<Fingerprints<T>>, source: &Arc<T>, values: impl FnOnce(&T) -> u128) -> u128 {
    let key = Arc::as_ptr(source) as usize;
    if let Some((_, digest)) = lock(cache).get(&key) {
        return *digest;
    }
    let digest = values(source);
    let mut cached = lock(cache);
    if cached.len() >= 256 {
        cached.retain(|_, (source, _)| source.strong_count() != 0);
    }
    // The weak reference prevents this address from being recycled while the hash is cached.
    cached.insert(key, (Arc::downgrade(source), digest));
    digest
}

pub(crate) fn trace_name(name: &str) -> &str {
    name.rsplit(['/', '\\']).next().unwrap_or_default()
}

/// The kinds of the nodes a graph text has (the third word of its `node` lines, nested graphs included).
fn node_kinds(text: &str) -> BTreeSet<&str> {
    text.lines().filter_map(|l| l.trim_start().strip_prefix("node ")).filter_map(|rest| rest.split_whitespace().nth(1)).collect()
}

impl GraphStore {
    /// A store with no graphs, for composites of documents without any.
    pub fn empty() -> &'static GraphStore {
        static EMPTY: OnceLock<GraphStore> = OnceLock::new();
        EMPTY.get_or_init(GraphStore::default)
    }

    /// An empty store whose renders stop when `cancel` is set (a render in progress stops at its next node; later ones
    /// do not start). The flag stays set: once it is, the store renders nothing more.
    pub fn with_cancel(cancel: Cancel) -> GraphStore {
        GraphStore { texts: BTreeMap::new(), cooks: Arc::new(CookCache { cancel, ..CookCache::default() }) }
    }

    /// Evaluate a candidate resolution without updating the current view's graph usage or cancellation state.
    pub fn for_resize(&self, cancel: Cancel, set: usize) -> GraphStore {
        let store = GraphStore {
            texts: self.texts.clone(),
            cooks: Arc::new(CookCache {
                resize_source: Some(self.cooks.clone()),
                uses: Mutex::new(lock(&self.cooks.uses).iter().filter(|(use_, _)| use_.set == set).map(|(u, k)| (u.clone(), k.clone())).collect()),
                cancel,
                ..CookCache::default()
            }),
        };
        store.set_accelerator(self.accelerator());
        store
    }

    /// Preserve completed results and install the new uses only after the resize has been accepted.
    pub fn accept_resize(&self, prepared: &GraphStore, set: usize) {
        for (key, result) in prepared.cooks.cooks.values() {
            self.cooks.cooks.insert(key, result);
        }
        let uses = lock(&prepared.cooks.uses).clone();
        let problems = prepared.problems();
        {
            let mut previous = lock(&self.cooks.uses);
            previous.retain(|use_, _| use_.set != set);
            previous.extend(uses);
        }
        {
            let mut previous = lock(&self.cooks.problems);
            previous.retain(|use_, _| use_.set != set);
            previous.extend(problems);
        }
        self.cooks.renders.fetch_add(prepared.renders(), Ordering::Relaxed);
        self.cooks.kept_found.fetch_add(prepared.kept_found(), Ordering::Relaxed);
    }

    /// Park older resolutions on disk when preparing another view would keep too much of their output in memory.
    /// The currently shown and incoming results stay resident so neither view reads them back tile by tile.
    pub fn park_old_resize_results(&self, limit: usize) {
        let Some(source) = self.cooks.resize_source.as_ref() else { return };
        let incoming: HashMap<_, _> =
            self.cooks.cooks.values().into_iter().filter_map(|(key, result)| result.ok().map(|cook| (key, cook.resident_bytes()))).collect();
        let previous: Vec<_> = source.cooks.values().into_iter().filter_map(|(key, result)| result.ok().map(|cook| (key, cook))).collect();
        let held: usize = previous.iter().filter(|(key, _)| !incoming.contains_key(key)).map(|(_, cook)| cook.resident_bytes()).sum();
        let mut occupied = held.saturating_add(incoming.values().sum());
        if occupied <= limit {
            return;
        }
        let active: BTreeSet<_> = lock(&source.uses).values().map(|cook| cook.key.clone()).collect();
        for (key, cook) in previous {
            if !active.contains(&key) && !incoming.contains_key(&key) && (source.spilled.outline(&key).is_some() || source.spilled.put(&key, &cook)) {
                source.cooks.remove(&key);
                occupied = occupied.saturating_sub(cook.resident_bytes());
                if occupied <= limit {
                    break;
                }
            }
        }
    }

    /// Adds a graph text, under its key.
    pub fn add_text(&mut self, text: &str) -> String {
        let key = texturecraft_core::text_key(text);
        self.texts.entry(key.clone()).or_insert_with(|| Arc::from(text));
        key
    }

    /// Also keeps cooks in `kept` (and looks there before rendering), for every snapshot sharing this store's cooks.
    pub fn keep_cooks_in(&self, kept: Option<Arc<dyn KeptCooks>>) {
        *lock(&self.cooks.kept) = kept;
    }

    /// Report diagnostics from uncached graph renders until the listener is removed.
    pub fn trace_cooks(&self, trace: Option<CookTrace>) {
        *lock(&self.cooks.trace) = trace;
    }

    pub(crate) fn cook_trace(&self) -> Option<CookTrace> {
        lock(&self.cooks.trace).clone()
    }

    pub fn accelerator(&self) -> Option<Arc<dyn GraphAccelerator>> {
        lock(&self.cooks.accelerator).clone()
    }

    pub fn set_accelerator(&self, accelerator: Option<Arc<dyn GraphAccelerator>>) {
        *lock(&self.cooks.accelerator) = accelerator;
    }

    /// Cooks found where they are kept ([`GraphStore::keep_cooks_in`]) instead of rendered.
    pub fn kept_found(&self) -> usize {
        self.cooks.kept_found.load(Ordering::Relaxed)
    }

    /// Matching results read from the live cache or disk during a background resize.
    pub fn resize_cache_hits(&self) -> usize {
        self.cooks.resize_cache_hits.load(Ordering::Relaxed) + self.kept_found()
    }

    /// Renders made since the store was made (by every snapshot sharing its cooks).
    pub fn renders(&self) -> usize {
        self.cooks.renders.load(Ordering::Relaxed)
    }

    /// How far cooking has come since the store was made, in cooks: one per cook made available (rendered, found where
    /// kept or read back), plus each running render's share of its nodes finished (at most 0.95). For a progress
    /// display; it only grows while nothing is cancelled.
    pub fn cook_progress(&self) -> f32 {
        let running: f32 = lock(&self.cooks.running).iter().map(|cook| (cook.done.load(Ordering::Relaxed) as f32 / cook.nodes.max(1) as f32).min(0.95)).sum();
        self.cooks.filled.load(Ordering::Relaxed) as f32 + running
    }

    /// Name and node progress of the latest graph currently evaluating.
    pub fn active_cook(&self) -> Option<(String, usize, usize)> {
        let running = lock(&self.cooks.running);
        let cook = running.last()?;
        Some((cook.name.clone(), cook.done.load(Ordering::Relaxed).min(cook.nodes), cook.nodes))
    }

    /// Uses whose graph showed nothing, or showed stale pixels, the last time they were composited.
    pub fn problems(&self) -> Vec<(GraphUse, UseProblem)> {
        lock(&self.cooks.problems).iter().map(|(u, p)| (u.clone(), p.clone())).collect()
    }

    /// Whether the last cook of `use_` failed (see [`GraphStore::cook_for`]).
    pub fn has_problem(&self, use_: &GraphUse) -> bool {
        lock(&self.cooks.problems).contains_key(use_)
    }

    /// The cook each use read last.
    pub fn uses(&self) -> BTreeMap<GraphUse, String> {
        lock(&self.cooks.uses).iter().map(|(use_, cook)| (use_.clone(), cook.key.clone())).collect()
    }

    /// Attaches cook keys whose definitions are unknown.
    pub fn set_uses(&self, uses: BTreeMap<GraphUse, String>) {
        *lock(&self.cooks.uses) = uses.into_iter().map(|(use_, key)| (use_, CookUse::new(key, None))).collect();
    }

    /// The last complete cook read by an effect or source, including a stack-dependent effect.
    pub fn use_cook_key(&self, use_: &GraphUse) -> Option<String> {
        lock(&self.cooks.uses).get(use_).map(|cook| cook.key.clone())
    }

    /// Record a resolved source as used for this document, including when the GPU binds a cached result.
    pub fn note_use(&self, use_: GraphUse, key: &str, graph: &GraphRef) {
        let mut uses = lock(&self.cooks.uses);
        if uses.get(&use_).is_none_or(|previous| previous.key != key || previous.source.is_none()) {
            uses.insert(use_.clone(), CookUse::new(key.to_owned(), Some(graph)));
        }
        drop(uses);
        lock(&self.cooks.problems).remove(&use_);
    }

    /// Look up a result without paging in a disk cook on the UI thread.
    pub fn resident_cook(&self, key: &str) -> Option<Arc<Cooked>> {
        let key = key.to_owned();
        self.cooks.cooks.get(&key).or_else(|| self.cooks.resize_source.as_ref()?.cooks.get(&key)).and_then(Result::ok)
    }

    pub fn failed_cook(&self, key: &str) -> bool {
        self.cooks.cooks.get(&key.to_owned()).is_some_and(|cook| cook.is_err())
    }

    /// The cook under `key`, if one is held (rendered or loaded; a spilled one is read back, not held again).
    pub fn cooked(&self, key: &str) -> Option<Arc<Cooked>> {
        match self.cooks.cooks.get(&key.to_string()) {
            Some(held) => held.ok(),
            None => self.cooks.spilled.get(key).map(Arc::new).or_else(|| {
                let source = self.cooks.resize_source.as_ref()?;
                source.cooks.get(&key.to_owned()).and_then(Result::ok).or_else(|| source.spilled.get(key).map(Arc::new))
            }),
        }
    }

    /// Read a saved set's recorded graph results on the preparation worker. A matching
    /// archive snapshot can use these results without evaluating its stack again.
    pub fn warm_saved_uses(&self, set: usize) {
        let keys: BTreeSet<String> = self.uses().into_iter().filter_map(|(use_, key)| (use_.set == set).then_some(key)).collect();
        for key in keys {
            if self.cooks.cancel.is_cancelled() {
                break;
            }
            if self.cooks.cooks.get(&key).is_none()
                && let Some(cooked) = self.cooked(&key)
            {
                self.cooks.cooks.insert(key, Ok(cooked));
            }
        }
    }

    /// What the cook under `key` holds (outputs, their tiles, linear ones), without reading a spilled one back.
    pub fn cook_outline(&self, key: &str) -> Option<spill::CookOutline> {
        match self.cooks.cooks.get(&key.to_string()) {
            Some(held) => held.ok().map(|c| spill::CookOutline::of(&c)),
            None => self.cooks.spilled.outline(key),
        }
    }

    /// Moves every cook held in memory out to a file of its own (read back when something needs it), so that what
    /// was cooked so far stops taking memory: an import does this after each texture set. Cooks that cannot be written
    /// out stay. Returns how many moved; none in the web build.
    pub fn spill_cooks(&self) -> usize {
        let mut moved = 0;
        for (key, held) in self.cooks.cooks.values() {
            let Ok(cooked) = held else { continue };
            // (one read back from its file is there already)
            if self.cooks.spilled.outline(&key).is_some() || self.cooks.spilled.put(&key, &cooked) {
                self.cooks.cooks.remove(&key);
                moved += 1;
            }
        }
        moved
    }

    /// The cooks `source` holds (their outlines by key) are read from it when something needs them, instead of being
    /// held from the start: what a document opened from a project file does with the file's cooks.
    pub fn read_cooks_from(&self, source: Arc<dyn spill::CookSource>, outlines: HashMap<String, spill::CookOutline>) {
        self.cooks.spilled.set_source(source, outlines);
    }

    /// Bytes of the cooks held in memory.
    pub fn held_bytes(&self) -> usize {
        self.cooks.cooks.values().into_iter().filter_map(|(_, v)| v.ok()).map(|c| c.resident_bytes()).sum()
    }

    /// When the cooks held in memory take more than `limit` bytes, lets go of those that can be read again (spilled,
    /// or kept by the project file); they come back when a composite or a save needs them. Returns how many went.
    pub fn release_reloadable(&self, limit: usize) -> usize {
        if self.held_bytes() <= limit {
            return 0;
        }
        let mut gone = 0;
        for (key, held) in self.cooks.cooks.values() {
            if held.is_ok() && self.cooks.spilled.outline(&key).is_some() {
                self.cooks.cooks.remove(&key);
                gone += 1;
            }
        }
        gone
    }

    /// The keys of the cooks the uses read that are held or spilled (what a project file saves), sorted.
    pub fn used_cook_keys(&self) -> Vec<String> {
        let keys: BTreeSet<String> = self.uses().into_values().collect();
        keys.into_iter().filter(|k| self.cook_outline(k).is_some()).collect()
    }

    /// Puts a cook in under `key` (loading a project file).
    pub fn insert_cooked(&self, key: String, cooked: Cooked) {
        self.cooks.cooks.insert(key, Ok(Arc::new(cooked)));
    }

    /// The cooks the uses read, by key, sorted (spilled ones read back: [`GraphStore::used_cook_keys`] and
    /// [`GraphStore::cooked`] read them one at a time).
    pub fn used_cooks(&self) -> Vec<(String, Arc<Cooked>)> {
        let keys: BTreeSet<String> = self.uses().into_values().collect();
        keys.into_iter().filter_map(|k| self.cooked(&k).map(|c| (k, c))).collect()
    }

    /// Forgets uses of layers and effects that no longer exist, and cooks no use reads (failed renders are kept, so that
    /// they are not tried again on every composite).
    pub fn prune(&self, alive: impl Fn(LayerId) -> bool) {
        lock(&self.cooks.uses).retain(|u, _| alive(u.id));
        lock(&self.cooks.problems).retain(|u, _| alive(u.id));
        let used: BTreeSet<String> = self.uses().into_values().collect();
        let failed: BTreeSet<String> = self.cooks.cooks.values().into_iter().filter(|(_, v)| v.is_err()).map(|(k, _)| k).collect();
        self.cooks.cooks.retain(|k| used.contains(k) || failed.contains(k));
        self.cooks.spilled.retain(|k| used.contains(k));
    }

    fn read_cache(&self) -> &CookCache {
        self.cooks.resize_source.as_deref().unwrap_or(&self.cooks)
    }

    fn pool(&self) -> Option<Arc<ThreadPool>> {
        self.read_cache().pool.get_or_init(|| texturecraft_graph::context::own_pool("graph")).clone()
    }

    /// A digest of the evaluator versions of the node kinds text `key` uses ([`texturecraft_graph::versions`]).
    fn kind_digest(&self, key: &str) -> u128 {
        if let Some(d) = lock(&self.read_cache().kinds).get(key) {
            return *d;
        }
        let mut h = StableHash::new();
        if let Some(text) = self.texts.get(key) {
            for kind in node_kinds(text) {
                h.str(kind).str(texturecraft_graph::versions::of_kind(kind));
            }
        }
        let d = h.finish();
        lock(&self.read_cache().kinds).insert(key.to_string(), d);
        d
    }

    fn fingerprint_texels(&self, data: &Arc<Texels>) -> u128 {
        fingerprint(&self.read_cache().baked_fingerprints, data, |data| {
            let mut h = StableHash::new();
            data.iter().for_each(|v| {
                h.f32(v);
            });
            h.finish()
        })
    }

    fn fingerprint_image(&self, image: &Arc<ImageRes>) -> u128 {
        fingerprint(&self.read_cache().image_fingerprints, image, |image| {
            let mut h = StableHash::new();
            image.rgba.as_flattened().iter().for_each(|&v| {
                h.f32(v);
            });
            h.finish()
        })
    }

    /// Hashes what decides `g`'s render besides the pixels a filter is given: the text by its key, the evaluator
    /// versions of the node kinds it uses, the parameters, seed and rendered outputs, and what feeds each input (baked
    /// maps and images by their contents, nested graphs by the same, recursively). False when the nesting is too deep.
    fn digest(&self, h: &mut StableHash, g: &GraphRef, env: &RenderEnv, depth: usize) -> bool {
        if depth > MAX_GRAPH_NESTING {
            return false;
        }
        h.str(&g.key).bytes(&self.kind_digest(&g.key).to_le_bytes());
        h.u64(g.params.len() as u64);
        for (name, value) in &g.params {
            h.str(name);
            let lanes = value.lanes();
            h.u64(lanes.len() as u64);
            lanes.iter().for_each(|v| {
                h.f32(*v);
            });
            if let texturecraft_core::GraphValue::Text(t) = value {
                h.str(t);
            }
        }
        h.u64(u64::from(g.seed));
        let rendered = g.rendered();
        h.u64(rendered.len() as u64);
        rendered.iter().for_each(|o| {
            h.str(o);
        });
        // Where each level's inputs end, so a constant wired at the parent and one wired at the child hash apart
        h.u64(g.inputs.len() as u64);
        for (k, input) in &g.inputs {
            h.u64(u64::from(*k));
            match input {
                GraphInput::Baked(m) => match env.baked.maps.get(m) {
                    Some(texels) => {
                        h.str("baked").str(m.id());
                        h.u64(u64::from(env.baked.resolution)).bytes(&self.fingerprint_texels(texels).to_le_bytes());
                    }
                    None => {
                        h.str("unbaked").str(m.id());
                    }
                },
                GraphInput::Constant(c) => {
                    h.str("constant").f32(c[0]).f32(c[1]).f32(c[2]);
                }
                GraphInput::Image(name) => {
                    h.str("image").str(name);
                    let fp = env.images.get(name).map_or(0, |img| self.fingerprint_image(img));
                    h.bytes(&fp.to_le_bytes());
                }
                // the mask itself is hashed with what the cook is given (`UV_MASK_GIVEN`)
                GraphInput::UvMask => {
                    h.str("uv-mask");
                }
                // likewise (`MESH_POSITION_GIVEN`)
                GraphInput::MeshPosition => {
                    h.str("mesh-position");
                }
                GraphInput::Nested(inner) => {
                    h.str("nested").str(inner.output.as_deref().unwrap_or(""));
                    if !self.digest(h, inner, env, depth + 1) {
                        return false;
                    }
                }
                GraphInput::Stack { channel } => {
                    h.str("stack").str(channel.map_or("", Channel::id));
                }
                GraphInput::StackAlpha { channel } => {
                    h.str("stack-alpha").str(channel.map_or("", Channel::id));
                }
                GraphInput::Anchor { anchor, channel, levels } => {
                    h.str("anchor").u64(anchor.0).str(channel.map_or("", Channel::id));
                    if let Some(l) = levels {
                        h.f32(l.in_low).f32(l.in_high).f32(l.gamma).f32(l.out_low).f32(l.out_high);
                    }
                }
            }
        }
        true
    }

    /// The key of `g`'s cook at `env.size`, given the images a filter reads (`given`, by input index). It holds the
    /// graph runtime's [`texturecraft_graph::versions::EPOCH`] and the versions of the node kinds the graph uses, but
    /// not [`texturecraft_graph::versions::TOOLCHAIN`]. The reference evaluator takes its maths from one library.
    /// A host accelerator adds its own version to newly computed results. `None` for graphs nested too deeply.
    pub fn cook_key(&self, g: &GraphRef, env: &RenderEnv, given: &[(u32, Tex)]) -> Option<String> {
        let base = self.reference_key(g, env, given)?;
        Some(self.backend_key(base, self.accelerator().as_deref()))
    }

    fn reference_key(&self, g: &GraphRef, env: &RenderEnv, given: &[(u32, Tex)]) -> Option<String> {
        let mut h = StableHash::new();
        h.str("cook").u64(u64::from(texturecraft_graph::versions::EPOCH)).u64(env.size[0] as u64);
        if env.size[1] != env.size[0] {
            h.str("height").u64(env.size[1] as u64);
        }
        if !self.digest(&mut h, g, env, 0) {
            return None;
        }
        if env.signed {
            h.str("signed").u64(g.float_outputs.len() as u64);
            g.float_outputs.iter().for_each(|o| {
                h.str(o);
            });
        }
        for (k, t) in given {
            h.u64(u64::from(*k)).u64(t.w as u64).u64(t.h as u64);
            for p in &t.px {
                for v in p {
                    // what the graph is given, at the precision a cook keeps: the same stack read on another machine
                    // finds the same cook
                    h.bytes(&to_u16(*v).to_le_bytes());
                }
            }
        }
        Some(h.key())
    }

    fn backend_key(&self, base: String, accelerator: Option<&dyn GraphAccelerator>) -> String {
        let Some(accelerator) = accelerator else { return base };
        // Retain results already saved by the reference evaluator for this precise request.
        let held = |cache: &CookCache| cache.cooks.get(&base).is_some_and(|v| v.is_ok()) || cache.spilled.outline(&base).is_some();
        if held(&self.cooks) || self.cooks.resize_source.as_ref().is_some_and(|cache| held(cache)) {
            return base;
        }
        let mut h = StableHash::new();
        h.str("accelerated cook").str(accelerator.cache_tag()).str(&base);
        h.key()
    }

    /// The image inputs graph `key` declares linear (`input … working=1`): they take a colour channel's values as they
    /// are, the others as display (sRGB) values.
    pub fn working_inputs(&self, key: &str) -> BTreeSet<u32> {
        let Ok(g) = self.parsed(key) else { return BTreeSet::new() };
        g.nodes
            .values()
            .filter(|n| n.kind == "input" && n.nums.get("working").is_some_and(|w| *w > 0.5))
            .map(|n| n.nums.get("idx").copied().unwrap_or(0.0) as u32)
            .collect()
    }

    fn parsed(&self, key: &str) -> Result<Arc<PreparedGraph>, String> {
        if let Some(g) = lock(&self.read_cache().parsed).get(key) {
            return Ok(g.clone());
        }
        let text = self.texts.get(key).ok_or_else(|| format!("the text of graph {key} is not in the project"))?;
        let g = plans::get(key, text)?;
        let mut parsed = lock(&self.read_cache().parsed);
        if parsed.len() >= PARSED_KEPT {
            parsed.clear();
        }
        parsed.insert(key.to_string(), g.clone());
        Ok(g)
    }

    /// The plan of graph `key` rendered at `width` × `height`: its own, or for a render that is not square one of that shape
    /// (what a node reads as its graph's size, and every size relative to it, follows the shape).
    fn shaped(&self, key: &str, [width, height]: [usize; 2]) -> Result<Arc<PreparedGraph>, String> {
        let plan = self.parsed(key)?;
        if width == height {
            return Ok(plan);
        }
        let text = self.texts.get(key).ok_or_else(|| format!("the text of graph {key} is not in the project"))?;
        plans::shaped(key, text, plan.size, [width, height])
    }

    /// The cook of `g` (no stack inputs, or with them in `given`), from the cache or rendered now. Errors say why
    /// there is none.
    pub fn cook(&self, g: &GraphRef, env: &RenderEnv, given: &[(u32, Tex)]) -> Result<(String, Arc<Cooked>), String> {
        self.cook_at(g, env, given, 0)
    }

    /// Drops the cook `key` ([`GraphStore::cook`]) from the cache: only who holds it keeps it.
    pub fn forget(&self, key: &str) {
        self.cooks.cooks.remove(&key.to_owned());
    }

    fn cook_at(&self, g: &GraphRef, env: &RenderEnv, given: &[(u32, Tex)], depth: usize) -> Result<(String, Arc<Cooked>), String> {
        let accelerator = self.accelerator();
        let base = self.reference_key(g, env, given).ok_or_else(|| format!("graphs nested deeper than {MAX_GRAPH_NESTING}"))?;
        let key = self.backend_key(base, accelerator.as_deref());
        if let Some(Ok(done)) = self.cooks.cooks.get(&key) {
            return Ok((key, done));
        }
        let pool = self.pool();
        // One reader restores a cached cook. A miss drops its claim before waiting on a
        // render budget that another cook needing this same key may already hold.
        let restored = self.cooks.cooks.get_or_load_own_pool(&key, || once::wait_outside(pool.as_deref(), || self.restore_cook(g, &key)).transpose());
        let got = restored.unwrap_or_else(|| {
            let _share =
                if depth == 0 { self.parsed(&g.key).ok().map(|plan| budget::acquire(budget::estimate(&plan, env.size[0].max(env.size[1])))) } else { None };
            // Another renderer may have filled the slot in the meantime.
            self.cooks.cooks.get_or_fill_own_pool(&key, || once::wait_outside(pool.as_deref(), || self.fill_cook(g, env, given, depth, &key, accelerator)))
        });
        // a cancelled render (not started, or stopped part way) is not remembered as a failure
        if got.is_err() && self.cooks.cancel.is_cancelled() {
            self.cooks.cooks.remove(&key);
        }
        got.map(|c| (key, c))
    }

    fn kept_cache(&self) -> Option<Arc<dyn KeptCooks>> {
        lock(&self.cooks.kept).clone().or_else(|| self.cooks.resize_source.as_ref().and_then(|source| lock(&source.kept).clone()))
    }

    /// Restore a cook without reserving any rendering memory.
    fn restore_cook(&self, g: &GraphRef, key: &str) -> Result<Option<Arc<Cooked>>, String> {
        if self.cooks.cancel.is_cancelled() {
            return Err("cancelled".to_string());
        }
        let trace = self.cook_trace();
        let name = trace_name(&g.name);
        if let Some(source) = &self.cooks.resize_source {
            let result = source.cooks.get(&key.to_owned()).or_else(|| source.spilled.get(key).map(|result| Ok(Arc::new(result))));
            if let Some(result) = result {
                self.cooks.filled.fetch_add(1, Ordering::Relaxed);
                self.cooks.resize_cache_hits.fetch_add(1, Ordering::Relaxed);
                return result.map(Some);
            }
        }
        if let Some(back) = self.cooks.spilled.get(key) {
            if let Some(emit) = &trace {
                (emit.line)(format!("Graph {name:?}: loaded from project cache ({key})"));
            }
            self.cooks.filled.fetch_add(1, Ordering::Relaxed);
            return Ok(Some(Arc::new(back)));
        }
        let kept = self.kept_cache();
        if let Some(found) = kept.as_ref().and_then(|k| k.get(key)).and_then(|bytes| kept::decode(&bytes)) {
            if let Some(emit) = &trace {
                (emit.line)(format!("Graph {name:?}: result cache hit ({key})"));
            }
            self.cooks.kept_found.fetch_add(1, Ordering::Relaxed);
            self.cooks.filled.fetch_add(1, Ordering::Relaxed);
            return Ok(Some(Arc::new(found)));
        }
        Ok(None)
    }

    /// Render a cook after a cache miss.
    fn fill_cook(
        &self,
        g: &GraphRef,
        env: &RenderEnv,
        given: &[(u32, Tex)],
        depth: usize,
        key: &str,
        accelerator: Option<Arc<dyn GraphAccelerator>>,
    ) -> Result<Arc<Cooked>, String> {
        if self.cooks.cancel.is_cancelled() {
            return Err("cancelled".to_string());
        }
        let trace = self.cook_trace();
        let name = trace_name(&g.name);
        self.cooks.renders.fetch_add(1, Ordering::Relaxed);
        if let Some(emit) = &trace {
            (emit.line)(format!("Graph {name:?}: preparing {}×{} px cook ({key})", env.size[0], env.size[1]));
        }
        let cooked = self.render(g, env, given, depth, trace.clone(), accelerator);
        if let Some(emit) = &trace {
            let status = if cooked.is_ok() { "finished" } else { "stopped" };
            (emit.line)(format!("Graph {name:?}: {status} ({key})"));
        }
        let (cooked, output_keys) = cooked?;
        // a render stopped part way never gets here: it is an error
        if let Some(k) = self.kept_cache() {
            k.put(key, &kept::encode(&cooked));
        }
        self.cooks.filled.fetch_add(1, Ordering::Relaxed);
        let cooked = Arc::new(cooked);
        lock(&self.read_cache().outputs).remember(&cooked, output_keys);
        Ok(cooked)
    }

    /// The cook `use_` reads for `g` (see [`GraphStore::cook`]), remembered as the use's; when there is none now, the one
    /// the use read last, flagged stale. `None` when there is neither.
    pub fn cook_for(&self, use_: GraphUse, g: &GraphRef, env: &RenderEnv, given: &[(u32, Tex)]) -> Option<Arc<Cooked>> {
        match self.cook(g, env, given) {
            Ok((key, cooked)) => {
                self.note_use(use_, &key, g);
                Some(cooked)
            }
            Err(reason) => self.use_failed(use_, g, reason),
        }
    }

    /// [`GraphStore::cook_for`] of a graph reading the stack or the mesh of a UV-tiled set: each UV tile cooked alone at
    /// its own side, as the reference app computes each tile as a texture of its own (a blur's width is a share of the
    /// tile, and nothing crosses to the next tile), then laid where the tile sits in the set's atlas of `size` texels (0
    /// between the tiles). The use reads the laid cook, so the GPU and a saved project find it as any other use's.
    pub fn cook_tiles_for(&self, use_: GraphUse, g: &GraphRef, env: &RenderEnv, size: (u32, u32), tiles: &[TileCook]) -> Option<Arc<Cooked>> {
        match self.cook_tiles(g, env, size, tiles) {
            Ok((key, cooked)) => {
                self.note_use(use_, &key, g);
                Some(cooked)
            }
            Err(reason) => self.use_failed(use_, g, reason),
        }
    }

    /// [`GraphStore::cook_for`] of a filter that filters the coverage below it too ([`GraphRef::filters_coverage`]): `g`
    /// cooked on `value` and on `coverage` (the same images, but the stack's coverage in place of its value), the second's
    /// `output` laid as the alpha of the first's. `env` is [`RenderEnv::signed`].
    pub fn cook_covered_for(
        &self,
        use_: GraphUse,
        g: &GraphRef,
        env: &RenderEnv,
        size: (u32, u32),
        [value, coverage]: [&Given; 2],
        output: &str,
    ) -> Option<Arc<Cooked>> {
        let cook = |given: &Given| match given {
            Given::Whole(images) => self.cook(g, env, images),
            Given::Tiles(tiles) => self.cook_tiles(g, env, size, tiles),
        };
        let covered = || {
            let ((value_key, value), (coverage_key, coverage)) = (cook(value)?, cook(coverage)?);
            let mut h = StableHash::new();
            h.str("covered cook").str(output).str(&value_key).str(&coverage_key);
            let key = h.key();
            let cooked = self.cooks.cooks.get_or_fill_own_pool(&key, || Ok(Arc::new(covered_by(&value, &coverage, output))))?;
            Ok((key, cooked))
        };
        match covered() {
            Ok((key, cooked)) => {
                self.note_use(use_, &key, g);
                Some(cooked)
            }
            Err(reason) => self.use_failed(use_, g, reason),
        }
    }

    /// The laid cook of [`GraphStore::cook_tiles_for`] and its key.
    fn cook_tiles(&self, g: &GraphRef, env: &RenderEnv, size: (u32, u32), tiles: &[TileCook]) -> Result<(String, Arc<Cooked>), String> {
        let mut parts = Vec::with_capacity(tiles.len());
        let mut h = StableHash::new();
        h.str("tiled cook").u64(u64::from(size.0)).u64(u64::from(size.1));
        for tile in tiles {
            let (key, cooked) = self.cook(g, &RenderEnv { size: [tile.side as usize; 2], ..*env }, &tile.given)?;
            h.u64(u64::from(tile.origin.0)).u64(u64::from(tile.origin.1)).u64(u64::from(tile.side)).str(&key);
            parts.push((tile, cooked));
        }
        let key = h.key();
        let cooked = self.cooks.cooks.get_or_fill_own_pool(&key, || Ok(Arc::new(laid(&parts, size))))?;
        Ok((key, cooked))
    }

    /// A use whose cook failed for `reason`: noted as its problem; the cook it read last, if any, flagged stale.
    fn use_failed(&self, use_: GraphUse, g: &GraphRef, reason: String) -> Option<Arc<Cooked>> {
        let last = self.use_cook_key(&use_).and_then(|k| self.cooked(&k));
        let problem = UseProblem { graph: g.name.clone(), stale: last.is_some(), reason };
        let mut problems = lock(&self.cooks.problems);
        if problems.get(&use_) != Some(&problem) {
            problems.insert(use_, problem);
        }
        last
    }

    /// Renders `g` (see the module docs).
    fn render(
        &self,
        g: &GraphRef,
        env: &RenderEnv,
        given: &[(u32, Tex)],
        depth: usize,
        trace: Option<CookTrace>,
        accelerator: Option<Arc<dyn GraphAccelerator>>,
    ) -> Result<(Cooked, outputs::OutputKeys), String> {
        let size = env.size;
        let pool = self.pool();
        let plan = self.shaped(&g.key, size)?;
        let mut graph = plan.instance(g.seed);
        for binding in parameter_bindings(&plan, &g.params) {
            match binding {
                ParameterBinding::Number(id, slot, value) => graph.bind_number(id, slot, value),
                ParameterBinding::Text(id, value) => graph.bind_text(id, value),
            }
        }
        let have = plan.output_idents();
        let mut names: Vec<&str> = g.rendered().into_iter().filter(|n| have.iter().any(|h| h == n)).collect();
        // The default output is read by every channel the graph writes without naming an output
        let reads_default = names.is_empty() || (g.output.is_none() && g.outputs.is_empty());
        if reads_default && let Some(first) = have.first().map(String::as_str).filter(|first| !names.contains(first)) {
            names.insert(0, first);
        }
        let output_keys = if given.is_empty() && !env.signed { self.output_keys(g, env, &plan, &names, accelerator.as_deref()) } else { Vec::new() };
        let reused = lock(&self.read_cache().outputs).find(&output_keys);
        if let Some(emit) = &trace
            && !reused.is_empty()
        {
            (emit.line)(format!("Graph {:?}: reused {} unchanged outputs", trace_name(&g.name), reused.len()));
        }
        names.retain(|name| !reused.contains_key(*name));
        let linear: BTreeSet<String> =
            plan.meta.get("working").map(|w| w.trim_matches('"').split(',').filter(|s| !s.is_empty()).map(str::to_string).collect()).unwrap_or_default();
        if names.is_empty() {
            return Ok((Cooked::new(reused, linear), output_keys));
        }
        let inputs = graph.image_inputs(&names);
        let needed = |id| inputs.as_ref().is_none_or(|inputs| inputs.contains(id));
        let mut images: Vec<Option<Tex>> = Vec::new();
        let mut put = |k: u32, t: Tex| {
            let k = k as usize;
            if images.len() <= k {
                images.resize(k + 1, None);
            }
            if let Some(slot) = images.get_mut(k) {
                *slot = Some(t);
            }
        };
        let of_mesh = |slot: u32| given.iter().find(|(k, _)| *k == slot).map(|(_, t)| t);
        let (uv_mask, mesh_position) = (of_mesh(UV_MASK_GIVEN), of_mesh(MESH_POSITION_GIVEN));
        for (k, input) in g.inputs.iter().filter(|(k, _)| needed(k)) {
            match input {
                GraphInput::Baked(m) => match of_mesh(baked_given(*m)) {
                    Some(tile) => put(*k, at_size(tile, size)),
                    None => put(*k, baked_tex(env.baked, *m, size, pool.as_deref())),
                },
                GraphInput::Constant(c) => put(*k, Tex::solid(size[0], size[1], [c[0], c[1], c[2], 1.0])),
                GraphInput::Image(name) => {
                    if let Some(img) = env.images.get(name) {
                        put(*k, sampled_tex(size, pool.as_deref(), |u, v| img.sample(u, v)));
                    }
                }
                GraphInput::UvMask => {
                    if let Some(mask) = uv_mask {
                        put(*k, at_size(mask, size));
                    }
                }
                GraphInput::MeshPosition => {
                    if let Some(position) = mesh_position {
                        put(*k, at_size(position, size));
                    }
                }
                GraphInput::Nested(inner) if depth < MAX_GRAPH_NESTING && !inner.reads_stack() => {
                    let mesh = mesh_given_to(given, inner);
                    let (_, cooked) = self.cook_at(inner, &RenderEnv { signed: false, ..*env }, &mesh, depth + 1)?;
                    let out = cooked.output(inner.output.as_deref()).ok_or_else(|| format!("graph {} has no output {:?}", inner.name, inner.output))?;
                    put(*k, sampled_tex(size, pool.as_deref(), |u, v| sample(out, u, v)));
                }
                // read black: what a stack input reads is given by the compositor
                GraphInput::Nested(_) | GraphInput::Stack { .. } | GraphInput::StackAlpha { .. } | GraphInput::Anchor { .. } => {}
            }
        }
        for (k, t) in given.iter().filter(|(k, _)| !given_of_mesh(*k) && needed(k)) {
            let mut t = t.clone();
            if env.signed && matches!(g.inputs.get(k), Some(GraphInput::Stack { channel }) if channel.is_none_or(|c| c.kind() == ChannelKind::Signed)) {
                per_value(&mut t, |v| 2.0 * v - 1.0);
            }
            put(*k, t);
        }
        // the render's nodes as they finish, for the store's progress (nothing computed depends on it)
        let done = Arc::new(AtomicUsize::new(0));
        let nodes = graph.work_nodes(&names);
        let _running = Running::start(&self.cooks.running, done.clone(), nodes, trace_name(&g.name));
        let profiler = trace.map(|emit| {
            let graph = trace_name(&g.name).to_owned();
            (emit.line)(format!("Graph {graph:?}: evaluating {nodes} nodes"));
            let profile = profiling::CookProfiler::new(emit, graph, g, size[0].max(size[1]), accelerator.is_some());
            Arc::new(profile) as Arc<dyn texturecraft_graph::profile::Profiler>
        });
        let ec = EvalContext {
            cancel: self.cooks.cancel.clone(),
            pool,
            files: Files::none(),
            nodes_done: Some(done),
            profiler,
            accelerator,
            ..EvalContext::default()
        };
        let mut outs = evaluate(&graph, &ec, size[0], images, given, &names)?;
        if env.signed {
            outs.iter_mut().filter(|(name, _)| g.float_outputs.contains(*name)).for_each(|(_, t)| per_value(t, |v| (v + 1.0) * 0.5));
        }
        let mut tiles = reused;
        tiles.extend(outs.into_iter().map(|(name, tex)| (name, quantize(&tex))));
        Ok((Cooked::new(tiles, linear), output_keys))
    }
}

/// A render listed among the running ones (see [`GraphStore::cook_progress`]) until dropped.
struct Running<'a> {
    list: &'a Mutex<Vec<RunningCook>>,
    done: Arc<AtomicUsize>,
}

struct RunningCook {
    done: Arc<AtomicUsize>,
    nodes: usize,
    name: String,
}

impl<'a> Running<'a> {
    fn start(list: &'a Mutex<Vec<RunningCook>>, done: Arc<AtomicUsize>, nodes: usize, name: &str) -> Running<'a> {
        lock(list).push(RunningCook { done: done.clone(), nodes, name: name.to_owned() });
        Running { list, done }
    }
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        lock(self.list).retain(|cook| !Arc::ptr_eq(&cook.done, &self.done));
    }
}

/// Sets the graph's parameters to `values`. A parameter is every `input_value` node of its name, set to the value as it
/// is stored, whatever range a slider exposing it offers (a decompiled graph exposes each parameter with its slider
/// range, and files hold values outside it); a graph without such nodes takes it through its exposed parameter of that
/// label. A value for a parameter the graph does not have changes nothing.
pub fn apply_values(graph: &mut Graph, values: &BTreeMap<String, texturecraft_core::GraphValue>) {
    // Collect node IDs before mutating the graph, the same binding path the immutable plan uses.
    let bindings: Vec<_> = parameter_bindings(graph, values)
        .into_iter()
        .map(|binding| match binding {
            ParameterBinding::Number(id, slot, value) => (id, slot.to_owned(), Ok(value)),
            ParameterBinding::Text(id, value) => (id, "v".to_owned(), Err(value.to_owned())),
        })
        .collect();
    for (id, slot, value) in bindings {
        if let Some(node) = graph.nodes.get_mut(&id) {
            match value {
                Ok(value) => {
                    node.nums.insert(slot, value);
                }
                Err(value) => {
                    node.strs.insert(slot, value);
                }
            }
        }
    }
}

enum ParameterBinding<'a> {
    Number(u32, &'a str, f32),
    Text(u32, &'a str),
}

fn parameter_bindings<'a>(graph: &'a Graph, values: &'a BTreeMap<String, texturecraft_core::GraphValue>) -> Vec<ParameterBinding<'a>> {
    use texturecraft_core::GraphValue;
    let mut bindings = Vec::new();
    for (name, value) in values {
        let inputs = graph.nodes.iter().filter(|(_, node)| node.kind == "input_value" && node.strs.get("name") == Some(name));
        if let GraphValue::Text(text) = value {
            bindings.extend(inputs.map(|(&id, _)| ParameterBinding::Text(id, text)));
            continue;
        }
        let lanes = value.lanes();
        let mut found = false;
        for (&id, _) in inputs {
            found = true;
            if let Some(&v) = lanes.first() {
                bindings.push(ParameterBinding::Number(id, "v", v));
            }
            bindings.extend(["x", "y", "z", "w"].into_iter().zip(lanes.iter().copied()).map(|(slot, v)| ParameterBinding::Number(id, slot, v)));
        }
        if !found
            && let [v] = lanes.as_slice()
            && v.is_finite()
            && let Some(exposure) = graph.exposed.iter().find(|exposure| exposure.label == *name)
        {
            bindings.push(ParameterBinding::Number(exposure.node, &exposure.param, v.clamp(exposure.min.min(exposure.max), exposure.min.max(exposure.max))));
        }
    }
    bindings
}

/// Whether the graph's input `idx` is one its package reads as grey.
fn reads_grey(graph: &GraphInstance<'_>, idx: u32) -> bool {
    graph.nodes().any(|n| n.kind == "input" && n.nums.get("idx").copied().unwrap_or(0.0) as u32 == idx && n.nums.get("gray").copied().unwrap_or(0.0) > 0.5)
}

/// Evaluates `graph` with `images`. A graph that reads a given input as grey and is given colour there runs once for
/// each of red, green and blue, each as a grey image, and the results make up the colour (measured against the
/// reference app with filters on base colour: 14 of the 16 filters that came out grey matched this way). `width` is the
/// render's; its height follows the plan's shape.
fn evaluate(
    graph: &GraphInstance<'_>,
    ec: &EvalContext,
    width: usize,
    images: Vec<Option<Tex>>,
    given: &[(u32, Tex)],
    outputs: &[&str],
) -> Result<BTreeMap<String, Tex>, String> {
    let colour: Vec<u32> = given
        .iter()
        .filter(|(k, t)| images.get(*k as usize).is_some_and(Option::is_some) && reads_grey(graph, *k) && !t.px.iter().all(|p| p[0] == p[1] && p[1] == p[2]))
        .map(|(k, _)| *k)
        .collect();
    if colour.is_empty() {
        // (the images handed over: the runtime holds them without a copy)
        return graph.evaluate_owned(ec, width, images, outputs).map_err(|e| e.to_string());
    }
    let mut merged: BTreeMap<String, Tex> = BTreeMap::new();
    for c in 0..3 {
        let mut one = images.clone();
        for k in &colour {
            if let Some(Some(t)) = one.get_mut(*k as usize) {
                t.px.iter_mut().for_each(|p| *p = [p[c], p[c], p[c], p[3]]);
            }
        }
        for (name, t) in graph.evaluate_owned(ec, width, one, outputs).map_err(|e| e.to_string())? {
            match merged.get_mut(&name) {
                Some(m) if (m.w, m.h) == (t.w, t.h) => m.px.iter_mut().zip(&t.px).for_each(|(a, b)| {
                    if let (Some(slot), Some(v)) = (a.get_mut(c), b.get(c)) {
                        *slot = *v;
                    }
                }),
                Some(_) => return Err(format!("output {name} changes size between channels")),
                None => {
                    merged.insert(name, t);
                }
            }
        }
    }
    Ok(merged)
}

/// `texel` at `width` × `height`, worked out on the graph's pool. The caller often waits for a render on a plain thread
/// ([`once::wait_outside`]) while its own worker blocks: work sent from there to the shared pool never runs once every
/// worker of that pool waits for a render.
fn sampled_tex([width, height]: [usize; 2], pool: Option<&ThreadPool>, texel: impl Fn(f32, f32) -> [f32; 4] + Sync) -> Tex {
    match pool {
        Some(pool) => pool.install(|| Tex::from_fn(width, height, &texel)),
        None => Tex::from_fn(width, height, texel),
    }
}

/// What a graph reads from a mesh map the set doesn't have: white, whichever the map (measured on sets without mesh maps:
/// with the map's neutral value the mask of a paint worn by curvature covers all of a part the original leaves bare).
pub(crate) const UNBAKED: [f32; 4] = [1.0; 4];

/// A baked map as a graph reads it, at `across` × `down` (normal maps with green pointing down, as the graph's own normals), [`UNBAKED`] when the set has none.
fn baked_tex(baked: &BakedMaps, map: BakedMap, [across, down]: [usize; 2], pool: Option<&ThreadPool>) -> Tex {
    let mut tex = Tex::solid(across, down, UNBAKED);
    let Some(data) = baked.maps.get(&map).filter(|_| across > 0 && down > 0) else { return tex };

    // Match BakedMaps::sample's integer nearest-texel mapping. The source map and
    // horizontal sampling offsets are the same for every output row.
    let width = u64::from(baked.resolution.max(1));
    let height = u64::from(baked.height(map).max(1));
    let components = map.components();
    let columns: Vec<_> = (0..across).map(|x| (x as u64 * width / across as u64) as usize).collect();
    let normal = map == BakedMap::Normal;
    let row = |(y, pixels): (usize, &mut [[f32; 4]])| {
        let start = (y as u64 * height / down as u64 * width) as usize;
        for (p, x) in pixels.iter_mut().zip(&columns) {
            let Some(i) = (start + x).checked_mul(components) else { continue };
            if components == 3 {
                if let (Some(r), Some(g), Some(b)) = (data.get(i), data.get(i + 1), data.get(i + 2)) {
                    *p = [r, if normal { 1.0 - g } else { g }, b, 1.0];
                }
            } else if let Some(v) = data.get(i) {
                *p = [v, v, v, 1.0];
            }
        }
    };
    // A compositor worker can be waiting for this cook. Use the graph's pool
    // so preparing its inputs never waits on the compositor's pool.
    if let Some(pool) = pool.filter(|_| across.max(down) >= 256) {
        pool.install(|| tex.px.par_chunks_mut(across).with_min_len(32).enumerate().for_each(row));
    } else {
        tex.px.chunks_mut(across).enumerate().for_each(row);
    }
    tex
}

#[cfg(test)]
pub(crate) mod tests;
