//! What a job with clone steps works on ([`ReplayJob::ground`]): the stack below its target as the compositor shows it,
//! the pixels of the jobs replayed so far included.
//!
//! - A content effect: the layer's content below it, laid on what the layer lies on. The layer's own mask, opacity and
//!   blending do not come into it: they act on the finished content.
//! - A paint layer's own brush work: what the layer lies on, for the channels the layer passes through (a paint layer
//!   that repairs what is below it); on the others the layer starts from nothing, and a clone reads its own strokes only.
//! - What a layer lies on: the layers below it in its folder, and on the channels the folder passes through, those the
//!   folder lies on.

use std::collections::BTreeMap;

use texturecraft_core::{BlendMode, Channel, ChannelBlend, GeometryMask, Layer, LayerId, LayerKind, Project};
use texturecraft_texel::TileImage;

use super::ReplayJob;
use crate::ImportError;
use crate::layers::ImportedStack;
use crate::safety_net::{self, SetScene};

/// A place in the stack a job paints at: its layer, and the content effect of it (`None`: the layer's own pixels).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Place {
    layer: LayerId,
    effect: Option<usize>,
}

/// Splits `stack`'s jobs: those that clone go out, in the order of the stack, bottom to top (each reads what the ones
/// below it painted).
pub fn take_clones(stack: &mut ImportedStack) -> Vec<ReplayJob> {
    let (clones, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut stack.jobs).into_iter().partition(|j| !j.cloned().is_empty());
    stack.jobs = rest;
    if clones.is_empty() {
        return clones;
    }
    let order = drawn(stack);
    let mut clones: Vec<_> = clones
        .into_iter()
        .map(|job| {
            let at = place(stack, job.target.id()).map(|p| (order.iter().position(|id| *id == p.layer), p.effect));
            (at, job)
        })
        .collect();
    clones.sort_by_key(|(at, _)| *at);
    clones.into_iter().map(|(_, job)| job).collect()
}

/// The stack's layers in the order they are drawn, each folder after what it holds.
fn drawn(stack: &ImportedStack) -> Vec<LayerId> {
    fn walk(layers: &BTreeMap<LayerId, &Layer>, ids: &[LayerId], out: &mut Vec<LayerId>) {
        for id in ids {
            if let Some(LayerKind::Group { children, .. }) = layers.get(id).map(|l| &l.kind) {
                walk(layers, children, out);
            }
            out.push(*id);
        }
    }
    let layers = stack.layers.iter().map(|l| (l.id, l)).collect();
    let mut out = Vec::new();
    walk(&layers, &stack.roots, &mut out);
    out
}

fn place(stack: &ImportedStack, target: LayerId) -> Option<Place> {
    stack.layers.iter().find_map(|l| match l.content_effects.iter().position(|e| e.id == target) {
        Some(at) => Some(Place { layer: l.id, effect: Some(at) }),
        None => (l.id == target).then_some(Place { layer: l.id, effect: None }),
    })
}

/// The layers `channel` shows below `layer`, bottom to top.
fn below(stack: &ImportedStack, layer: LayerId, channel: Channel) -> Vec<LayerId> {
    let folder = stack.layers.iter().find(|l| matches!(&l.kind, LayerKind::Group { children, .. } if children.contains(&layer)));
    let (siblings, mut out) = match folder.map(|f| (f, &f.kind)) {
        Some((f, LayerKind::Group { children, .. })) => {
            let through = f.blend(channel).is_some_and(|b| b.mode == BlendMode::Passthrough);
            (children, if through { below(stack, f.id, channel) } else { Vec::new() })
        }
        _ => (&stack.roots, Vec::new()),
    };
    out.extend(siblings.iter().copied().take_while(|id| *id != layer));
    out
}

/// The layers `channel` of a job at `place` works on, bottom to top; `None` where it starts from nothing.
fn under(stack: &ImportedStack, place: Place, channel: Channel) -> Option<Vec<LayerId>> {
    let layer = stack.layers.iter().find(|l| l.id == place.layer)?;
    if place.effect.is_none() && layer.blend(channel).is_none_or(|b| b.mode != BlendMode::Passthrough) {
        return None;
    }
    let mut out = below(stack, layer.id, channel);
    if place.effect.is_some() {
        out.push(layer.id);
    }
    Some(out)
}

/// The layers `channel` of the job painting into `target` works on, bottom to top (the target's layer last when the
/// target is one of its effects); `None` where it starts from nothing.
#[cfg(test)]
pub(crate) fn under_target(stack: &ImportedStack, target: LayerId, channel: Channel) -> Option<Vec<LayerId>> {
    under(stack, place(stack, target)?, channel)
}

/// `layer`'s content below its effect `at`, on its own: shown everywhere at full strength.
fn content_below(layer: &Layer, at: usize) -> Layer {
    let mut out = layer.clone();
    out.visible = true;
    out.content_effects.truncate(at);
    out.mask = None;
    out.geometry_mask = None::<GeometryMask>;
    for blend in out.channels.values_mut() {
        let mode = if blend.mode == BlendMode::Passthrough { BlendMode::Passthrough } else { BlendMode::Normal };
        *blend = ChannelBlend { mode, opacity: 1.0 };
    }
    out
}

/// Fills `job`'s ground from `stack` over `defaults` (the channels' values where nothing covers). `scene` is the set
/// without its stack.
pub fn fill(job: &mut ReplayJob, stack: &ImportedStack, defaults: &Layer, scene: &SetScene) -> Result<(), ImportError> {
    job.ground.clear();
    let Some(place) = place(stack, job.target.id()) else { return Ok(()) };
    // channels lying on the same layers composite together
    let mut stacks: Vec<(Vec<LayerId>, Vec<Channel>)> = Vec::new();
    for c in job.cloned() {
        let Some(ids) = under(stack, place, c) else { continue };
        match stacks.iter_mut().find(|(known, _)| *known == ids) {
            Some((_, channels)) => channels.push(c),
            None => stacks.push((ids, vec![c])),
        }
    }
    if stacks.is_empty() {
        return Ok(());
    }
    let mut draft: Project = scene.project.clone();
    for l in &stack.layers {
        let holds = place.effect.filter(|_| l.id == place.layer);
        draft.layers.insert(l.id, holds.map_or_else(|| l.clone(), |at| content_below(l, at)));
    }
    draft.layers.insert(defaults.id, defaults.clone());
    for (mut ids, channels) in stacks {
        ids.push(defaults.id);
        if let Ok(set) = draft.texture_set_mut(scene.ts) {
            set.stack = ids;
        }
        let (shown, _) = safety_net::composite(&SetScene { project: &draft, ..*scene }, &channels)?;
        let images: Vec<(Channel, TileImage)> = shown.channels.into_iter().collect();
        job.ground.extend(images);
    }
    Ok(())
}
