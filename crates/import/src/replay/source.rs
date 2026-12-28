//! What a brush paints when its colour source is not a uniform: an image or a compiled graph ([`ReplaySource`]).
//!
//! - A **bitmap** source is laid on the texture's UV space once, unscaled and repeating, converted as a bitmap fill
//!   converts its image (sRGB integer images made linear in colour channels, a one-value channel reads the grey, height
//!   signed); its alpha scales the coverage. The reference app's placement of a brush's image is not measured: it is the
//!   placement a brush's graph gets too, and the one a bitmap fill gets without a transform.
//! - A **graph** source runs the graph a fill of it runs ([`crate::graph_uses::fill_sources`] per channel, a mask its
//!   grey output), rendered before the strokes are laid ([`render`]). With a coverage output it is a stamp, read in each
//!   dab's square and rendered at a tip's side, and its renders can change from dab to dab ([`StrokeGraph::cycle`]); without one
//!   it renders at the texture's side and is laid on texel for texel (its placement is not read).
//! - Along **path strokes and ribbons** either source is read at the texel's place on the band or in the tip's squares of
//!   the dabs reaching it (a material laid along a path), with the source's coverage (a graph's coverage output, a
//!   bitmap's alpha). Measured replay rules of an earlier importer; the place itself is the brush's.

use std::sync::Arc;

use rayon::prelude::*;
use texturecraft_compose::graphs::{RenderEnv, at_texel, graph_to_channel};
use texturecraft_compose::{Cooked, GraphStore, ImageRes};
use texturecraft_core::strokes::{MaskGrey, StrokeGraph};
use texturecraft_core::{ChannelKind, GraphInput, GraphRef, lum};

use super::tip::TIP_SIDE;
use super::{ReplayJob, ReplayStep};

/// What a brush paints per texel instead of a uniform value.
#[derive(Debug, Clone, PartialEq)]
pub enum ReplaySource {
    /// A compiled graph as a fill of it runs, not rendered yet: the import renders it before the strokes are laid
    /// ([`render`]).
    Graph(Box<StrokeGraph>),
    /// Ready to sample.
    Texels(Arc<ReplayTexels>),
    /// A graph that did not render, and why: the job cannot be laid.
    Failed(String),
}

/// An image a brush paints, ready to sample as a channel holds it.
#[derive(Debug, Clone, PartialEq)]
pub enum ReplayTexels {
    /// An image resource laid on the texture once, repeating (values in its file's encoding; `srgb` integer images).
    Image(Arc<ImageRes>),
    /// A graph's render covering the texture: the output painted and the output that is its coverage.
    Graph { cooked: Arc<Cooked>, output: Option<String>, alpha: Option<String> },
    /// The renders a stamped graph's dabs take turns with ([`StrokeGraph`]).
    Stamps {
        stamps: Vec<Arc<Cooked>>,
        /// A stroke starts at a render drawn from its seed (else at the first).
        drawn_start: bool,
        /// What a mask is painted with; `None` for a channel.
        grey: Option<MaskGrey>,
        output: Option<String>,
        alpha: Option<String>,
    },
}

impl ReplayTexels {
    /// The value painted at texel `(x, y)` of a texture of `size`, as a channel of `kind` holds it, and the coverage
    /// factor there (a graph's is 1: laid texel for texel, its coverage output is not read).
    pub fn at_texel(&self, kind: ChannelKind, x: u32, y: u32, size: (u32, u32)) -> Option<([f32; 3], f32)> {
        match self {
            ReplayTexels::Image(image) => {
                let (w, h) = (size.0.max(1) as f32, size.1.max(1) as f32);
                Some(image_value(image, kind, image.sample((x as f32 + 0.5) / w, (y as f32 + 0.5) / h)))
            }
            ReplayTexels::Graph { .. } | ReplayTexels::Stamps { .. } => {
                let (cooked, output, _) = self.render(0)?;
                let v = at_texel(cooked.output(output)?, x, y, size);
                Some((self.graph_value(kind, v, cooked.is_linear(output)), 1.0))
            }
        }
    }

    /// The render dab `dab` lays, the output painted and its coverage output; `None` for an image.
    fn render(&self, dab: usize) -> Option<(&Cooked, Option<&str>, Option<&str>)> {
        match self {
            ReplayTexels::Image(_) => None,
            ReplayTexels::Graph { cooked, output, alpha } => Some((cooked, output.as_deref(), alpha.as_deref())),
            ReplayTexels::Stamps { stamps, output, alpha, .. } => Some((stamps.get(dab.checked_rem(stamps.len())?)?, output.as_deref(), alpha.as_deref())),
        }
    }

    /// The renders its dabs take turns with, when a stroke starts at one drawn from its seed; else 0.
    pub fn drawn_from(&self) -> usize {
        match self {
            ReplayTexels::Stamps { stamps, drawn_start: true, .. } => stamps.len(),
            _ => 0,
        }
    }

    /// A graph's value `v` as a channel of `kind` holds it, `linear` if its output is.
    fn graph_value(&self, kind: ChannelKind, v: [f32; 4], linear: bool) -> [f32; 3] {
        let ReplayTexels::Stamps { grey: Some(grey), .. } = self else { return graph_to_channel(kind, v, linear) };
        let of = match grey {
            MaskGrey::Mean => ChannelKind::Data,
            MaskGrey::LightMean => ChannelKind::Color,
        };
        [graph_to_channel(of, v, linear).iter().sum::<f32>() / 3.0; 3]
    }

    /// Whether a source is a material with its own coverage output.
    pub fn covers(&self) -> bool {
        matches!(self, ReplayTexels::Graph { alpha: Some(_), .. } | ReplayTexels::Stamps { alpha: Some(_), .. })
    }

    /// The value at place `uv` of the source's own image (0..1 repeating, rows down), as a channel of `kind` holds it,
    /// with the source's coverage there (a graph's coverage output, an image's alpha). `footprint` is the reading texel's
    /// size in the image (0: not known): a graph is read prefiltered over it ([`Cooked::sample_filtered`]).
    pub fn at_uv(&self, kind: ChannelKind, uv: [f32; 2], footprint: f32) -> Option<([f32; 3], f32)> {
        self.in_dab(kind, uv, footprint, 0)
    }

    /// [`Self::at_uv`] as dab `dab` of a cycle lays it.
    pub fn in_dab(&self, kind: ChannelKind, uv: [f32; 2], footprint: f32, dab: usize) -> Option<([f32; 3], f32)> {
        match self {
            ReplayTexels::Image(image) => Some(image_value(image, kind, image.sample(uv[0], uv[1]))),
            ReplayTexels::Graph { .. } | ReplayTexels::Stamps { .. } => {
                let (cooked, output, alpha) = self.render(dab)?;
                let read = |name: Option<&str>| cooked.sample_filtered(name, uv[0], uv[1], footprint);
                let a = alpha.and_then(|a| read(Some(a))).map_or(1.0, |s| s[0]);
                let a = if a.is_finite() { a.clamp(0.0, 1.0) } else { 0.0 };
                // most of a hair's square is bare: its colour is not read where nothing covers
                let v = if a > 0.0 { read(output)? } else { [0.0; 4] };
                Some((self.graph_value(kind, v, cooked.is_linear(output)), a))
            }
        }
    }
}

/// An image's sample as a channel of `kind` holds it (as a bitmap fill reads its image), with its alpha.
fn image_value(image: &ImageRes, kind: ChannelKind, s: [f32; 4]) -> ([f32; 3], f32) {
    let rgb = [s[0], s[1], s[2]];
    let v = match kind {
        ChannelKind::Color if image.srgb => rgb.map(texturecraft_texel::srgb_to_linear),
        ChannelKind::Color | ChannelKind::NormalMap | ChannelKind::Data => rgb,
        ChannelKind::Scalar => [lum(rgb); 3],
        ChannelKind::Signed => [lum(rgb) * 2.0 - 1.0; 3],
    };
    let a = if s[3].is_finite() { s[3].clamp(0.0, 1.0) } else { 0.0 };
    (v, a)
}

/// The graph sources of `step`.
fn graphs_of(step: &ReplayStep) -> impl Iterator<Item = &StrokeGraph> {
    step.sources.iter().map(|(_, source, _)| source).chain(&step.mask_source).filter_map(|source| match source {
        ReplaySource::Graph(graph) => Some(&**graph),
        _ => None,
    })
}

/// Whether the replayer reads the sources of `step` in its dabs' squares: one of them has a coverage output, and neither
/// particles nor a placed image lays them.
fn stamps(step: &ReplayStep) -> bool {
    step.particles.is_none() && step.placed.is_none() && graphs_of(step).any(|g| g.graph.alpha_output.is_some())
}

/// A render and its key in the store, or why there is none.
type Rendered = Result<(String, Arc<Cooked>), String>;

/// Renders every graph source of `jobs` with `store` in `env` (the texture set's baked maps and images, the texture's
/// side), in place: each becomes [`ReplaySource::Texels`], or [`ReplaySource::Failed`] with why it did not render.
///
/// A graph stamped into dabs renders at [`TIP_SIDE`] as the tips do, whatever the texture's side (measured on a public
/// project's hair, whose strands depend on the side: of 128 to 4096, 512 comes closest to the stored height and normals
/// at every width of a dab from 64 to 512 texels), once for every stamp of its cycle.
///
/// Each distinct graph renders once, several at a time: a graph's pattern nodes render on one thread, minutes at a 4K
/// texture's side, and a set's strokes can paint dozens of graphs (a fur project's 40 took 2 h 45 min one after
/// another). A graph nesting another renders after them, alone: a render that holds a graph's slot while it waits for
/// the store's memory budget can wait on a render nesting that graph.
pub fn render(jobs: &mut [ReplayJob], store: &GraphStore, env: &RenderEnv) {
    let mut graphs: Vec<(StrokeGraph, bool)> = Vec::new();
    for step in jobs.iter().flat_map(|j| &j.steps) {
        let stamped = stamps(step);
        for graph in graphs_of(step) {
            if !graphs.iter().any(|(g, s)| *s == stamped && g == graph) {
                graphs.push((graph.clone(), stamped));
            }
        }
    }
    let renders: Vec<(usize, bool, GraphRef)> = graphs.iter().enumerate().flat_map(|(i, (g, s))| renders(g, *s).into_iter().map(move |r| (i, *s, r))).collect();
    let stamp_env = RenderEnv { baked: env.baked, images: env.images, size: [TIP_SIDE as usize; 2], signed: env.signed };
    let cook = |(_, stamped, graph): &(usize, bool, GraphRef)| {
        store.cook(graph, if *stamped { &stamp_env } else { env }, &[]).map_err(|why| format!("brush source \"{}\" did not render: {why}", graph.name))
    };
    let nests = |graph: &GraphRef| graph.inputs.values().any(|input| matches!(input, GraphInput::Nested(_)));
    let mut rendered: Vec<Option<Rendered>> = renders.par_iter().map(|r| (!nests(&r.2)).then(|| cook(r))).collect();
    for (render, slot) in renders.iter().zip(&mut rendered) {
        if slot.is_none() {
            *slot = Some(cook(render));
        }
    }
    let mut stamps_of: Vec<Result<Vec<Arc<Cooked>>, String>> = graphs.iter().map(|_| Ok(Vec::new())).collect();
    for ((i, stamped, _), cooked) in renders.iter().zip(rendered) {
        let (Some(of), Some(cooked), Some((graph, _))) = (stamps_of.get_mut(*i), cooked, graphs.get(*i)) else { continue };
        match cooked {
            // the renders of a cycle are held by the strokes alone: nothing else reads them, and they are many
            Ok((key, cooked)) => {
                if *stamped && graph.cycle.is_some() {
                    store.forget(&key);
                }
                if let Ok(of) = of {
                    of.push(cooked);
                }
            }
            Err(why) => *of = Err(why),
        }
    }
    for step in jobs.iter_mut().flat_map(|j| j.steps.iter_mut()) {
        let stamped = stamps(step);
        for source in step.sources.iter_mut().map(|(_, source, _)| source).chain(step.mask_source.as_mut()) {
            let ReplaySource::Graph(graph) = source else { continue };
            let Some(stamps) = graphs.iter().position(|(g, s)| *s == stamped && *g == **graph).and_then(|i| stamps_of.get(i)) else { continue };
            let (output, alpha) = (graph.graph.output.clone(), graph.graph.alpha_output.clone());
            *source = match stamps {
                Err(why) => ReplaySource::Failed(why.clone()),
                Ok(stamps) => ReplaySource::Texels(Arc::new(match (graph.grey, stamps.as_slice()) {
                    (None, [cooked]) => ReplayTexels::Graph { cooked: cooked.clone(), output, alpha },
                    (grey, _) => {
                        let drawn_start = graph.cycle.is_some_and(|cycle| cycle.drawn_start);
                        ReplayTexels::Stamps { stamps: stamps.clone(), drawn_start, grey, output, alpha }
                    }
                })),
            };
        }
    }
}

/// The graphs to render for `graph`: its stamps when it is laid in dabs, else itself.
fn renders(graph: &StrokeGraph, stamped: bool) -> Vec<GraphRef> {
    if stamped { graph.stamps() } else { vec![graph.graph.clone()] }
}

/// Splits `jobs` into groups to render and lay one after another, each with at most `limit` renders of cycled graphs (a
/// job that needs more is a group of its own): a character's fur painted with 33 settings of a brush of 16 stamps held
/// 528 renders at once, over 4 GB. A job goes where the most of its renders are already.
pub fn groups(jobs: Vec<ReplayJob>, limit: usize) -> Vec<Vec<ReplayJob>> {
    let mut groups: Vec<(Vec<ReplayJob>, Vec<StrokeGraph>)> = vec![Default::default()];
    let count = |graphs: &[StrokeGraph]| graphs.iter().filter_map(|g| g.cycle).map(|cycle| cycle.count as usize).sum::<usize>();
    for job in jobs {
        // the outputs of a graph come from the same renders
        let mut needs: Vec<StrokeGraph> = Vec::new();
        for graph in job.steps.iter().filter(|step| stamps(step)).flat_map(graphs_of).filter(|g| g.cycle.is_some()) {
            let mut render = StrokeGraph { grey: None, ..graph.clone() };
            (render.graph.output, render.graph.alpha_output) = (None, None);
            if !needs.contains(&render) {
                needs.push(render);
            }
        }
        let added = |held: &[StrokeGraph]| count(&needs.iter().filter(|g| !held.contains(g)).cloned().collect::<Vec<_>>());
        let fits = groups.iter_mut().map(|g| (added(&g.1), g)).filter(|(more, g)| *more == 0 || count(&g.1) + more <= limit).min_by_key(|(more, _)| *more);
        match fits {
            Some((_, (jobs, held))) => {
                jobs.push(job);
                needs.retain(|g| !held.contains(g));
                held.append(&mut needs);
            }
            None => groups.push((vec![job], needs)),
        }
    }
    groups.into_iter().map(|(jobs, _)| jobs).filter(|jobs| !jobs.is_empty()).collect()
}

/// Drops the renders `jobs` hold once they are laid.
pub fn release(jobs: &mut [ReplayJob]) {
    for step in jobs.iter_mut().flat_map(|j| j.steps.iter_mut()) {
        step.sources.clear();
        step.mask_source = None;
    }
}

/// The graph texts every graph source of `jobs` runs, by key.
pub fn text_keys(jobs: &[ReplayJob]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let steps = jobs.iter().flat_map(|j| &j.steps);
    for source in steps.flat_map(|s| s.sources.iter().map(|(_, src, _)| src).chain(&s.mask_source)) {
        if let ReplaySource::Graph(g) = source {
            for k in g.graph.text_keys() {
                if !out.iter().any(|o| o == k) {
                    out.push(k.to_string());
                }
            }
        }
    }
    out
}
