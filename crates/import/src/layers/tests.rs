//! Stacks built from synthetic models.

use texturecraft_core::{BlendMode, Channel, ChannelFormat, EffectKind, Fidelity, GeometryMask, LayerKind, MaskBackground, SafetyFlagKind, Source};
use texturecraft_import_reader::model::{
    BitmapSource, ChannelBlending, ChannelMask, EffectGroup, EffectHeader, FillEffect, FillPlacement, GeometryMaskKind, LayerKind as ProjectLayerKind,
    Levels as ProjectLevels, LevelsEffect, MaskInitial, PaintEffect, PaintTool, Procedural, ProceduralSource, ProjectBlendMode, ProjectEffect,
    ProjectGeometryMask, ProjectLayer, ProjectMask, ProjectSource, ProjectStroke, ProjectTextureSet, RawEntry, ReferenceSource, StrokeView, UniformSource,
};

use super::*;
use crate::channels::SetChannels;
use crate::options::ImportOptions;
use crate::resources::ProjectImages;

const BASE: u64 = 1;
const HEIGHT: u64 = 2;
const ROUGH: u64 = 128;
/// The file's code for the pass-through blend.
const PASSTHROUGH: u64 = 25;

fn channels() -> SetChannels {
    let mut c = SetChannels::default();
    c.declare(Channel::BaseColor, ChannelFormat::Srgb8);
    c.declare(Channel::Height, ChannelFormat::L16F);
    c.declare(Channel::Roughness, ChannelFormat::L8);
    c
}

fn header(uid: u64, channels: u64, blending: Vec<ChannelBlending>) -> EffectHeader {
    EffectHeader { uid: Some(uid), enabled: true, label: String::new(), channels: ChannelMask(channels), blending, unhandled: Vec::new() }
}

fn blend(channels: u64, mode: u64, opacity: f32) -> ChannelBlending {
    ChannelBlending { channels: ChannelMask(channels), mode: ProjectBlendMode::from_raw(mode), opacity }
}

fn uniform(channel: u64, v: [f32; 3]) -> ProjectSource {
    ProjectSource::Uniform(UniformSource { uid: None, channels: ChannelMask(channel), color: v, opacity: 1.0 })
}

fn procedural(channels: u64, name: &str) -> ProjectSource {
    let p = Procedural {
        uid: None,
        url: format!("resource://shelf/{name}/{name}?version=1"),
        tweaks: vec![],
        outputs: vec![],
        inputs: vec![],
        alpha_output: String::new(),
        mono_output: 0,
    };
    ProjectSource::Procedural(ProceduralSource { uid: None, channels: ChannelMask(channels), mode: 0, stamp_cycle: 0, stroke_wires: 0, procedural: Some(p) })
}

fn fill(uid: u64, channels: u64, sources: Vec<ProjectSource>, blending: Vec<ChannelBlending>) -> ProjectEffect {
    ProjectEffect::Fill(FillEffect {
        header: header(uid, channels, blending),
        sources,
        projection: 6,
        filtering: 2,
        uv_transform: None,
        placement: FillPlacement::default(),
    })
}

fn layer(uid: u64, name: &str, kind: ProjectLayerKind, content: Vec<ProjectEffect>) -> ProjectLayer {
    ProjectLayer { uid: Some(uid), name: name.into(), kind, visible: true, blending: Vec::new(), mask: None, geometry: None, content, unhandled: Vec::new() }
}

fn stroke() -> ProjectStroke {
    ProjectStroke {
        uid: None,
        points: Vec::new(),
        pressure: Vec::new(),
        tilt_keys: 0,
        complete: true,
        view_matrix: [0.0; 16],
        projection_matrix: [0.0; 16],
        view: StrokeView::Uv,
        duplicate_count: 0,
        duplicate_matrix: [0.0; 16],
        random_seed: 0,
        lazy_distance: 0.0,
        clone_translation: [0.0; 2],
    }
}

fn paint(uid: u64, channels: u64) -> ProjectEffect {
    ProjectEffect::Paint(PaintEffect {
        header: header(uid, channels, vec![]),
        tool: PaintTool::Brush,
        opacity: 1.0,
        strokes: vec![stroke(), stroke()],
        paths: vec![],
        brush_uid: None,
        brush: None,
        stamp_blending: 0,
        colors: vec![],
        alpha: vec![],
        stencil: None,
        stencil_matrix: None,
    })
}

fn set(layers: Vec<ProjectLayer>) -> ProjectTextureSet {
    ProjectTextureSet {
        uid: Some(1),
        material_uid: Some(7),
        name: "S".into(),
        resolution_log2: Some([10, 10]),
        channels: vec![],
        shader_model: None,
        layers,
        mesh_maps: vec![],
        uses_uv_tiles: false,
        uv_tiles: vec![],
        padding_mode: None,
        unhandled: vec![],
    }
}

fn build(layers: Vec<ProjectLayer>) -> ImportedStack {
    let channels = channels();
    let images = ProjectImages::none();
    let options = ImportOptions::default();
    let parts = ["Body".to_string(), "Eyes".to_string()];
    let input = SetInput {
        format_version: 81,
        channels: &channels,
        images: &images,
        mesh_maps: &[],
        parts: &parts,
        options: &options,
        replay: false,
        graphs: None,
        geometry: None,
        resolution: 256,
        layers_done: None,
        text: None,
    };
    import(&set(layers), &input, 10)
}

fn by_name<'s>(stack: &'s ImportedStack, name: &str) -> &'s texturecraft_core::Layer {
    stack.layers.iter().find(|l| l.name == name).unwrap()
}

#[test]
fn a_full_uniform_fill_is_a_fill_layer_with_its_blending_and_exact() {
    let mut l =
        layer(1, "Paint it", ProjectLayerKind::Fill, vec![fill(2, BASE | ROUGH, vec![uniform(BASE, [0.2, 0.4, 0.6]), uniform(ROUGH, [0.3; 3])], vec![])]);
    l.blending = vec![blend(BASE, 4, 0.5)];
    let stack = build(vec![l]);
    let ours = by_name(&stack, "Paint it");
    let LayerKind::Fill(f) = &ours.kind else { panic!("fill layer expected: {:?}", ours.kind) };
    assert_eq!(f.sources.get(&Channel::BaseColor), Some(&Source::Uniform([0.2, 0.4, 0.6])));
    assert_eq!(f.sources.get(&Channel::Roughness), Some(&Source::Uniform([0.3; 3])));
    let b = ours.blend(Channel::BaseColor).unwrap();
    assert_eq!((b.mode, b.opacity), (BlendMode::Multiply, 0.5), "layer opacity lives in each channel's opacity");
    assert_eq!(ours.blend(Channel::Roughness).unwrap().mode, BlendMode::Normal);
    assert!(ours.blend(Channel::Height).is_none(), "only written channels are enabled");
    assert!(!ours.is_locked() && stack.verdict.all_exact());
    assert_eq!(stack.reports[&ours.id].fidelity, Fidelity::Exact);
    assert_eq!(stack.roots, vec![ours.id]);
    assert!(stack.next_id > ours.id.0);
}

#[test]
fn folders_keep_children_order_paths_and_visibility() {
    let a = layer(2, "A", ProjectLayerKind::Fill, vec![fill(3, ROUGH, vec![uniform(ROUGH, [0.1; 3])], vec![])]);
    let mut b = layer(4, "B", ProjectLayerKind::Fill, vec![fill(5, ROUGH, vec![uniform(ROUGH, [0.9; 3])], vec![])]);
    b.visible = false;
    let mut folder = layer(1, "Folder", ProjectLayerKind::Group(vec![a, b]), vec![]);
    folder.blending = vec![blend(ROUGH, 2, 0.25)];
    let stack = build(vec![folder]);
    let f = by_name(&stack, "Folder");
    let kids = f.children().to_vec();
    let names: Vec<&str> = kids.iter().map(|id| stack.layers.iter().find(|l| l.id == *id).unwrap().name.as_str()).collect();
    assert_eq!(names, ["A", "B"]);
    assert_eq!(f.blend(Channel::Roughness).unwrap().opacity, 0.25);
    assert!(f.blend(Channel::BaseColor).is_some(), "folders blend every declared channel");
    assert!(!by_name(&stack, "B").visible);
    assert_eq!(stack.reports[&kids[1]].path, "Folder / B");
    assert_eq!(stack.verdict.layer_count, 3);
}

#[test]
fn an_empty_folder_with_content_effects_is_a_layer_with_those_effects() {
    let fx = vec![fill(2, BASE, vec![uniform(BASE, [0.2, 0.4, 0.6])], vec![]), filter(3, BASE, "warp")];
    let mut folder = layer(1, "Override", ProjectLayerKind::Group(vec![]), fx);
    folder.blending = vec![blend(BASE, 2, 0.5)];
    let stack = build(vec![folder]);
    let l = by_name(&stack, "Override");
    assert!(!l.is_group() && matches!(l.kind, LayerKind::Paint), "{:?}", l.kind);
    let EffectKind::Material(f) = &l.content_effects[0].kind else { panic!("the fill first: {:?}", l.content_effects) };
    assert_eq!(f.sources.get(&Channel::BaseColor), Some(&Source::Uniform([0.2, 0.4, 0.6])));
    assert_eq!(l.content_effects.len(), 2, "the fill, then the filter");
    let folder_fx = |e: &texturecraft_core::Effect| matches!(&e.kind, EffectKind::Placeholder { label, .. } if label.starts_with("folder effect"));
    assert!(!l.content_effects.iter().any(folder_fx), "mapped as a layer's effects are: {:?}", l.content_effects);
    assert_eq!(l.blend(Channel::BaseColor).unwrap().opacity, 0.5);
}

#[test]
fn a_folders_effects_go_into_a_pass_through_layer_on_top_inside_it() {
    let kid = layer(5, "Kid", ProjectLayerKind::Fill, vec![fill(6, BASE, vec![uniform(BASE, [0.1; 3])], vec![])]);
    let fx = vec![filter(2, BASE, "color_correct"), ProjectEffect::Anchor(header(3, u64::MAX, vec![]))];
    let stack = build(vec![layer(1, "Folder", ProjectLayerKind::Group(vec![kid]), fx)]);
    let f = by_name(&stack, "Folder");
    assert!(f.is_group() && f.content_effects.is_empty() && !f.is_locked(), "{f:?}");
    let top = by_name(&stack, "Folder (folder effects)");
    assert_eq!(f.children(), [by_name(&stack, "Kid").id, top.id], "on top of the folder's layers");
    assert!(top.content_effects.iter().any(|e| matches!(e.kind, EffectKind::Anchor)), "{:?}", top.content_effects);
    assert!(!top.channels.is_empty() && top.channels.values().all(|b| b.mode == BlendMode::Passthrough), "{:?}", top.channels);
    assert_eq!(stack.reports[&top.id].path, "Folder / Folder (folder effects)");
    assert_eq!(stack.verdict.layer_count, 2, "the original's layers only");
}

#[test]
fn a_procedural_fill_is_a_locked_placeholder_keyed_by_its_graph() {
    let l =
        layer(1, "Rust", ProjectLayerKind::Fill, vec![fill(2, BASE | ROUGH, vec![procedural(BASE | ROUGH, "rust_fine"), uniform(HEIGHT, [0.0; 3])], vec![])]);
    let stack = build(vec![l]);
    let ours = by_name(&stack, "Rust");
    assert!(matches!(ours.kind, LayerKind::Paint), "not a full fill: an empty base with effects");
    let ph: Vec<_> = ours.placeholders().collect();
    assert_eq!(ph.len(), 1);
    assert!(matches!(&ph[0].kind, EffectKind::Placeholder { label, .. } if label.contains("rust_fine")));
    assert_eq!(ours.lock.as_ref().unwrap().keys(), ["graph:rust_fine"]);
    let report = &stack.reports[&ours.id];
    assert_eq!(report.fidelity, Fidelity::Baked);
    assert!(report.flags.iter().any(|f| f.kind == SafetyFlagKind::ContentNotComputable && f.key == "graph:rust_fine"));
    assert!(!stack.verdict.channels[&Channel::BaseColor].is_computable());
    assert!(stack.graphs.contains("rust_fine"));
    assert!(ours.blend(Channel::BaseColor).is_some(), "the graph's channels keep their blending for when graphs compute");
}

#[test]
fn a_mask_generator_hides_and_locks_the_layer() {
    let mut l = layer(1, "Dirt", ProjectLayerKind::Fill, vec![fill(2, ROUGH, vec![uniform(ROUGH, [0.8; 3])], vec![])]);
    l.mask = Some(ProjectMask { enabled: true, initial: MaskInitial::Black, effects: vec![fill(3, 0, vec![procedural(0, "mg_dirt")], vec![])] });
    let stack = build(vec![l]);
    let ours = by_name(&stack, "Dirt");
    assert!(!ours.visible, "without its mask it would cover the whole set");
    let m = ours.mask.as_ref().unwrap();
    assert_eq!((m.background, m.effects.len()), (MaskBackground::Black, 1));
    assert!(m.effects[0].is_placeholder());
    assert_eq!(ours.lock.as_ref().unwrap().keys(), ["graph:mg_dirt"]);
    assert!(stack.reports[&ours.id].flags.iter().any(|f| f.kind == SafetyFlagKind::MaskNotComputable));
    assert_eq!(stack.verdict.mask_failures.len(), 1);
}

#[test]
fn brush_strokes_stay_in_the_stored_result_and_lock_the_layer() {
    let group = ProjectEffect::Group(EffectGroup { header: header(2, u64::MAX, vec![]), effects: vec![paint(3, BASE), paint(9, BASE)] });
    let stack = build(vec![layer(1, "Paint", ProjectLayerKind::Paint, vec![group])]);
    let ours = by_name(&stack, "Paint");
    assert!(matches!(ours.kind, LayerKind::Paint));
    assert_eq!(ours.lock.as_ref().unwrap().keys(), ["strokes:brush"]);
    let ph: Vec<_> = ours.placeholders().collect();
    assert_eq!(ph.len(), 1, "consecutive paint effects share one placeholder");
    assert_eq!(ph[0].name, "brush strokes (4 strokes in 2 paint effects)");
    assert_eq!(stack.reports[&ours.id].fidelity, Fidelity::Baked);
}

fn reference(anchor: Option<u64>) -> ReferenceSource {
    ReferenceSource {
        uid: None,
        channels: ChannelMask(0),
        anchor_uid: anchor,
        anchor_label: String::new(),
        levels: None,
        bindings: vec![(HEIGHT, 0)],
        mode: 2,
        alpha_matte: 0,
    }
}

#[test]
fn references_read_the_anchor_effect_by_its_id() {
    let mut anchor = layer(1, "Base", ProjectLayerKind::Fill, vec![fill(2, HEIGHT, vec![uniform(HEIGHT, [0.5; 3])], vec![])]);
    anchor.content.push(ProjectEffect::Anchor(EffectHeader { uid: Some(99), enabled: true, ..EffectHeader::default() }));
    let mut reader = layer(3, "Reader", ProjectLayerKind::Fill, vec![fill(4, ROUGH, vec![uniform(ROUGH, [1.0; 3])], vec![])]);
    reader.mask = Some(ProjectMask {
        enabled: true,
        initial: MaskInitial::Black,
        effects: vec![fill(5, 0, vec![ProjectSource::Reference(reference(Some(99)))], vec![])],
    });
    let stack = build(vec![anchor, reader]);
    let base = by_name(&stack, "Base");
    let anchor_id = base.content_effects.iter().find(|e| matches!(e.kind, EffectKind::Anchor)).unwrap().id;
    let m = by_name(&stack, "Reader").mask.as_ref().unwrap();
    assert!(matches!(&m.effects[0].kind, EffectKind::Fill { source: Source::Anchor { anchor, channel: Channel::Height, .. }, .. } if *anchor == anchor_id));
    assert!(stack.verdict.all_exact(), "{:?}", stack.verdict);
    // a missing anchor is not computable
    let mut lost = layer(6, "Lost", ProjectLayerKind::Fill, vec![fill(7, ROUGH, vec![uniform(ROUGH, [1.0; 3])], vec![])]);
    lost.mask =
        Some(ProjectMask { enabled: true, initial: MaskInitial::White, effects: vec![fill(8, 0, vec![ProjectSource::Reference(reference(Some(5)))], vec![])] });
    let stack = build(vec![lost]);
    assert_eq!(by_name(&stack, "Lost").lock.as_ref().unwrap().keys(), ["feature:missing-anchor"]);
}

#[test]
fn a_read_anchor_keeps_the_channels_its_layer_switches_off_in_a_folder_of_its_own() {
    // a fur setup's data layer: it lays roughness and base colour with roughness switched off, and a layer above reads
    // its anchor
    let data = || {
        let mut l = layer(1, "Data", ProjectLayerKind::Fill, vec![fill(2, BASE | ROUGH, vec![uniform(BASE, [0.2; 3]), uniform(ROUGH, [0.9; 3])], vec![])]);
        l.content.push(ProjectEffect::Anchor(EffectHeader { uid: Some(99), enabled: true, ..EffectHeader::default() }));
        l.blending = vec![blend(ROUGH, 21, 1.0)];
        l
    };
    let mut reader = layer(3, "Reader", ProjectLayerKind::Fill, vec![fill(4, ROUGH, vec![uniform(ROUGH, [1.0; 3])], vec![])]);
    reader.mask = Some(ProjectMask {
        enabled: true,
        initial: MaskInitial::Black,
        effects: vec![fill(5, 0, vec![ProjectSource::Reference(reference(Some(99)))], vec![])],
    });
    let stack = build(vec![data(), reader]);
    let is_folder = |l: &texturecraft_core::Layer| l.is_group();
    let folder = stack.layers.iter().find(|l| is_folder(l)).expect("a folder holds the data layer");
    let inner = stack.layers.iter().find(|l| l.name == "Data" && !is_folder(l)).unwrap();
    assert_eq!(folder.name, "Data");
    assert_eq!(folder.children(), [inner.id]);
    assert_eq!(stack.roots, vec![folder.id, by_name(&stack, "Reader").id], "the folder takes the layer's place");
    assert_eq!(folder.blend(Channel::Roughness).unwrap().mode, BlendMode::Disable, "the stack outside stays without it");
    assert_eq!(folder.blend(Channel::BaseColor).unwrap().mode, BlendMode::Passthrough);
    assert!(folder.blend(Channel::Height).is_none());
    assert_eq!(inner.blend(Channel::Roughness).unwrap().mode, BlendMode::Normal, "inside, the anchor records it");
    assert_eq!(inner.blend(Channel::BaseColor).unwrap().mode, BlendMode::Normal);
    assert_eq!(stack.reports[&folder.id].path, stack.reports[&inner.id].path);
    assert!(stack.next_id > folder.id.0);

    // nobody reads the anchor: the layer stays as it is
    let stack = build(vec![data()]);
    assert!(stack.layers.iter().all(|l| !l.is_group()));
    assert_eq!(by_name(&stack, "Data").blend(Channel::Roughness).unwrap().mode, BlendMode::Disable);
}

#[test]
fn unclamped_levels_keep_their_power_above_the_upper_handle() {
    let file = |handles: [f32; 5], clamp: u64| {
        let [input_minimum, input_maximum, gamma, output_minimum, output_maximum] = handles.map(|v| [v; 3]);
        ProjectLevels { input_minimum, input_maximum, gamma, output_minimum, output_maximum, clamp }
    };
    let ours = |handles, clamp| content::levels(Some(&file(handles, clamp))).0;
    // the file's own curve: its gamma is the exponent
    let curve = |[low, high, gamma, out_low, out_high]: [f32; 5], v: f32| {
        let t = ((v - low) / (high - low)).max(0.0);
        (out_low + (out_high - out_low) * t.powf(gamma)).clamp(0.0, 1.0)
    };

    // rising to below 1, falling to above 0 (reaching it before the input 1), and between two inner outputs
    for handles in [[0.0, 0.885, 0.981, 0.0, 0.597], [0.17, 0.488, 0.609, 1.0, 0.095], [0.25, 0.733, 0.751, 0.0, 0.378], [0.0, 0.668, 1.0, 0.321, 0.973]] {
        let open = ours(handles, 0);
        for v in (0..=100).map(|i| i as f32 / 100.0) {
            assert!((open.apply(v) - curve(handles, v)).abs() < 1e-3, "{handles:?} at {v}: {} for {}", open.apply(v), curve(handles, v));
        }
        assert_eq!((ours(handles, 1).in_high, ours(handles, 1).out_high), (handles[1], handles[4]), "levels the file clamps stop at the handle");
    }

    // an output at the channel's end has nowhere to go on to
    for handles in [[0.2, 0.6, 2.0, 0.0, 1.0], [0.2, 0.6, 2.0, 1.0, 0.0], [0.2, 0.6, 2.0, 0.4, 0.4], [0.5, 0.5, 1.0, 0.0, 0.7]] {
        assert_eq!(ours(handles, 0), ours(handles, 1), "{handles:?}");
    }
}

#[test]
fn levels_of_a_mask_reference_become_a_levels_effect_where_the_fill_replaces_the_mask() {
    const MULTIPLY: u64 = 4;
    let raised =
        ProjectLevels { input_minimum: [0.332; 3], input_maximum: [1.0; 3], gamma: [1.0; 3], output_minimum: [0.0; 3], output_maximum: [1.0; 3], clamp: 0 };
    let neutral = ProjectLevels { input_minimum: [0.0; 3], ..raised.clone() };
    let read = |levels: &ProjectLevels, blending: Vec<ChannelBlending>| {
        let mut low = layer(1, "Low", ProjectLayerKind::Fill, vec![fill(2, ROUGH, vec![uniform(ROUGH, [1.0; 3])], vec![])]);
        let mark = ProjectEffect::Anchor(EffectHeader { uid: Some(42), enabled: true, ..EffectHeader::default() });
        low.mask = Some(ProjectMask { enabled: true, initial: MaskInitial::Black, effects: vec![fill(3, 0, vec![uniform(0, [0.4; 3])], vec![]), mark] });
        let mut top = layer(5, "Top", ProjectLayerKind::Fill, vec![fill(6, ROUGH, vec![uniform(ROUGH, [0.5; 3])], vec![])]);
        let source = ProjectSource::Reference(ReferenceSource { levels: Some(levels.clone()), ..reference(Some(42)) });
        top.mask = Some(ProjectMask { enabled: true, initial: MaskInitial::Black, effects: vec![fill(7, 0, vec![source], blending)] });
        build(vec![low, top])
    };
    let effects = |stack: &ImportedStack| by_name(stack, "Top").mask.as_ref().unwrap().effects.clone();

    let stack = read(&raised, vec![]);
    assert!(stack.verdict.all_exact(), "{:?}", stack.verdict);
    let [anchor, levels] = effects(&stack).try_into().unwrap();
    assert!(matches!(anchor.kind, EffectKind::Fill { source: Source::Anchor { .. }, .. }));
    let EffectKind::Levels(l) = levels.kind else { panic!("{levels:?}") };
    assert_eq!((l.in_low, l.in_high, l.clamp), (0.332, 1.0, true));

    // levels that change nothing add nothing
    assert_eq!(effects(&read(&neutral, vec![])).len(), 1);

    // over a mask the fill only blends with, levels would reach what is below too: left out, and said so
    let blended = read(&raised, vec![ChannelBlending { channels: ChannelMask(0), mode: ProjectBlendMode::from_raw(MULTIPLY), opacity: 1.0 }]);
    assert_eq!(effects(&blended).len(), 1);
    assert!(!blended.verdict.all_exact());
}

#[test]
fn anchors_inside_masks_are_recorded_and_read() {
    let mark = || ProjectEffect::Anchor(EffectHeader { uid: Some(42), enabled: true, ..EffectHeader::default() });
    let read = |uid: u64| fill(uid, 0, vec![ProjectSource::Reference(reference(Some(42)))], vec![]);
    // the anchor and a fill reading it in the same mask, and a layer above reading it
    let mut low = layer(1, "Low", ProjectLayerKind::Fill, vec![fill(2, ROUGH, vec![uniform(ROUGH, [1.0; 3])], vec![])]);
    low.mask = Some(ProjectMask { enabled: true, initial: MaskInitial::Black, effects: vec![fill(3, 0, vec![uniform(0, [0.4; 3])], vec![]), mark(), read(4)] });
    let mut top = layer(5, "Top", ProjectLayerKind::Fill, vec![fill(6, ROUGH, vec![uniform(ROUGH, [0.5; 3])], vec![])]);
    top.mask = Some(ProjectMask { enabled: true, initial: MaskInitial::Black, effects: vec![read(7)] });
    let stack = build(vec![low, top]);
    assert!(stack.verdict.all_exact(), "{:?}", stack.verdict);
    let low = by_name(&stack, "Low");
    assert!(low.lock.is_none(), "{:?}", low.lock);
    let m = low.mask.as_ref().unwrap();
    let anchor_id = m.effects.iter().find(|e| matches!(e.kind, EffectKind::Anchor)).unwrap().id;
    assert!(matches!(&m.effects[2].kind, EffectKind::Fill { source: Source::Anchor { anchor, .. }, .. } if *anchor == anchor_id));
    let t = by_name(&stack, "Top");
    assert!(
        t.lock.is_none()
            && matches!(&t.mask.as_ref().unwrap().effects[0].kind, EffectKind::Fill { source: Source::Anchor { anchor, .. }, .. } if *anchor == anchor_id)
    );
}

#[test]
fn an_anchor_switched_off_is_still_read() {
    let mark = |uid: u64| ProjectEffect::Anchor(EffectHeader { uid: Some(uid), enabled: false, ..EffectHeader::default() });
    let mut low = layer(1, "Low", ProjectLayerKind::Fill, vec![fill(2, ROUGH, vec![uniform(ROUGH, [1.0; 3])], vec![]), mark(41)]);
    low.mask = Some(ProjectMask { enabled: true, initial: MaskInitial::Black, effects: vec![fill(3, 0, vec![uniform(0, [0.4; 3])], vec![]), mark(42)] });
    let mut top = layer(5, "Top", ProjectLayerKind::Fill, vec![fill(6, ROUGH, vec![uniform(ROUGH, [0.5; 3])], vec![])]);
    let read = fill(7, 0, vec![ProjectSource::Reference(reference(Some(42)))], vec![]);
    top.mask = Some(ProjectMask { enabled: true, initial: MaskInitial::Black, effects: vec![read] });
    let stack = build(vec![low, top]);
    assert!(stack.verdict.all_exact(), "{:?}", stack.verdict);
    let low = by_name(&stack, "Low");
    let anchors: Vec<_> = low.content_effects.iter().chain(&low.mask.as_ref().unwrap().effects).filter(|e| matches!(e.kind, EffectKind::Anchor)).collect();
    assert_eq!(anchors.len(), 2);
    assert!(anchors.iter().all(|e| e.visible), "{anchors:?}");
}

#[test]
fn an_alpha_matted_mask_reading_its_own_content_anchor_is_full_coverage() {
    let matted = |anchor: u64| ReferenceSource { alpha_matte: 1, bindings: vec![(BASE, 0)], ..reference(Some(anchor)) };
    // one project's logo layers: content, an anchor, and a mask reading that anchor alpha-matted
    let mut logo = layer(1, "Logo", ProjectLayerKind::Paint, vec![fill(2, BASE, vec![uniform(BASE, [0.9; 3])], vec![])]);
    logo.content.push(ProjectEffect::Anchor(EffectHeader { uid: Some(50), enabled: true, ..EffectHeader::default() }));
    logo.mask = Some(ProjectMask { enabled: true, initial: MaskInitial::Black, effects: vec![fill(3, 0, vec![ProjectSource::Reference(matted(50))], vec![])] });
    // a layer above reading the same anchor alpha-matted keeps the anchor, approximated
    let mut top = layer(4, "Top", ProjectLayerKind::Fill, vec![fill(5, ROUGH, vec![uniform(ROUGH, [0.5; 3])], vec![])]);
    top.mask = Some(ProjectMask { enabled: true, initial: MaskInitial::Black, effects: vec![fill(6, 0, vec![ProjectSource::Reference(matted(50))], vec![])] });
    let stack = build(vec![logo, top]);
    let ours = by_name(&stack, "Logo");
    assert!(ours.lock.is_none(), "{:?}", ours.lock);
    let m = ours.mask.as_ref().unwrap();
    assert!(matches!(&m.effects[0].kind, EffectKind::Fill { source: Source::Uniform(v), .. } if *v == [1.0; 3]), "{:?}", m.effects[0].kind);
    assert_eq!(stack.reports[&ours.id].fidelity, Fidelity::Approximated);
    let t = by_name(&stack, "Top");
    assert!(matches!(&t.mask.as_ref().unwrap().effects[0].kind, EffectKind::Fill { source: Source::Anchor { .. }, .. }));
    assert_eq!(stack.reports[&t.id].fidelity, Fidelity::Approximated);
}

#[test]
fn fills_split_by_blend_and_levels_take_the_reciprocal_gamma() {
    let fx = fill(3, BASE | ROUGH, vec![uniform(BASE, [1.0, 0.0, 0.0]), uniform(ROUGH, [0.5; 3])], vec![blend(BASE, 4, 1.0), blend(ROUGH, 2, 0.5)]);
    let levels = ProjectEffect::Levels(LevelsEffect {
        header: header(4, ROUGH | BASE, vec![]),
        levels: Some(ProjectLevels {
            input_minimum: [0.0; 3],
            input_maximum: [1.0; 3],
            gamma: [0.5; 3],
            output_minimum: [0.0; 3],
            output_maximum: [1.0; 3],
            clamp: 1,
        }),
    });
    let base = fill(2, ROUGH | BASE, vec![uniform(ROUGH, [0.2; 3]), uniform(BASE, [0.2; 3])], vec![]);
    let stack = build(vec![layer(1, "L", ProjectLayerKind::Fill, vec![base, fx, levels])]);
    let ours = by_name(&stack, "L");
    assert!(matches!(ours.kind, LayerKind::Fill(_)));
    let materials: Vec<_> = ours.content_effects.iter().filter(|e| matches!(e.kind, EffectKind::Material(_))).collect();
    assert_eq!(materials.len(), 2, "one material fill per blend group");
    assert_eq!((materials[0].blend, materials[1].blend, materials[1].opacity), (BlendMode::Multiply, BlendMode::Normal, 0.5));
    let lv = ours.content_effects.iter().find_map(|e| match &e.kind {
        EffectKind::Levels(l) => Some(*l),
        _ => None,
    });
    assert_eq!(lv.map(|l| l.gamma), Some(2.0));
    assert!(stack.verdict.all_exact(), "{:?}", stack.verdict.channels);
}

#[test]
fn geometry_masks_list_included_parts_and_unknown_blends_are_flagged() {
    let mut l = layer(1, "Eyes only", ProjectLayerKind::Fill, vec![fill(2, ROUGH, vec![uniform(ROUGH, [0.4; 3])], vec![])]);
    l.geometry = Some(ProjectGeometryMask {
        enabled: true,
        kind: GeometryMaskKind::Meshes,
        mesh_default: true,
        mesh_list: vec!["Body".into()],
        uv_tile_default: true,
        uv_tile_entries: 0,
    });
    l.blending = vec![blend(ROUGH, 77, 1.0)];
    let stack = build(vec![l]);
    let ours = by_name(&stack, "Eyes only");
    assert_eq!(ours.geometry_mask, Some(GeometryMask::Parts(vec!["Eyes".into()])));
    let r = &stack.reports[&ours.id];
    assert!(r.flags.iter().any(|f| f.kind == SafetyFlagKind::Guessed), "{:?}", r.flags);
    assert_eq!(r.fidelity, Fidelity::Approximated);
}

#[test]
fn unreadable_bitmaps_and_unknown_classes_are_not_computable_and_ids_are_unique() {
    let bitmap = ProjectSource::Bitmap(BitmapSource { uid: None, channels: ChannelMask(BASE), url: "/Wood?version=abc".into() });
    let other = ProjectEffect::Other(RawEntry { class: "DataActionNew".into(), uid: None });
    let w = layer(1, "W", ProjectLayerKind::Fill, vec![fill(2, BASE, vec![bitmap], vec![]), other]);
    let stack = build(vec![w, layer(3, "X", ProjectLayerKind::Other("DataLayerNew".into()), vec![])]);
    assert_eq!(by_name(&stack, "W").lock.as_ref().unwrap().keys(), ["feature:unreadable-bitmap", "class:DataActionNew"]);
    assert_eq!(by_name(&stack, "X").lock.as_ref().unwrap().keys(), ["class:DataLayerNew"]);
    let mut ids: Vec<u64> = stack.layers.iter().map(|l| l.id.0).collect();
    ids.extend(stack.layers.iter().flat_map(|l| l.content_effects.iter().chain(l.mask.iter().flat_map(|m| m.effects.iter())).map(|e| e.id.0)));
    let unique: std::collections::BTreeSet<u64> = ids.iter().copied().collect();
    assert_eq!(unique.len(), ids.len(), "{ids:?}");
    assert!(ids.iter().all(|id| *id >= 10 && *id < stack.next_id));
}

fn build_replaying(layers: Vec<ProjectLayer>) -> ImportedStack {
    let channels = channels();
    let images = ProjectImages::none();
    let options = ImportOptions::default();
    let parts = ["Body".to_string()];
    let input = SetInput {
        format_version: 81,
        channels: &channels,
        images: &images,
        mesh_maps: &[],
        parts: &parts,
        options: &options,
        replay: true,
        graphs: None,
        geometry: None,
        resolution: 256,
        layers_done: None,
        text: None,
    };
    import(&set(layers), &input, 10)
}

fn painting(uid: u64, channels: u64, tool: PaintTool, colors: Vec<ProjectSource>) -> ProjectEffect {
    match paint(uid, channels) {
        ProjectEffect::Paint(mut p) => {
            p.tool = tool;
            p.colors = colors;
            ProjectEffect::Paint(p)
        }
        other => other,
    }
}

#[test]
fn with_a_replayer_brush_work_becomes_the_layers_pixels_unlocked() {
    let group = ProjectEffect::Group(EffectGroup {
        header: header(2, u64::MAX, vec![]),
        effects: vec![
            painting(3, BASE | ROUGH, PaintTool::Brush, vec![uniform(BASE, [1.0, 0.0, 0.0]), uniform(ROUGH, [0.25; 3])]),
            painting(9, BASE, PaintTool::Eraser, vec![]),
        ],
    });
    let stack = build_replaying(vec![layer(1, "Paint", ProjectLayerKind::Paint, vec![group])]);
    let ours = by_name(&stack, "Paint");
    assert!(ours.lock.is_none() && ours.placeholders().count() == 0 && ours.content_effects.is_empty(), "{ours:?}");
    assert_eq!(stack.jobs.len(), 1);
    let job = &stack.jobs[0];
    assert_eq!(job.target, crate::replay::ReplayTarget::Content(ours.id));
    assert_eq!(job.steps.len(), 2);
    assert_eq!(job.steps[0].values, vec![(Channel::BaseColor, [1.0, 0.0, 0.0], 1.0), (Channel::Roughness, [0.25; 3], 1.0)]);
    assert_eq!(job.steps[1].mode, crate::replay::PaintMode::Erase);
    assert_eq!(stack.reports[&ours.id].fidelity, Fidelity::Approximated);
    assert!(matches!(stack.verdict.channels[&Channel::BaseColor], Status::Approximated(_)));
    assert!(ours.channels.contains_key(&Channel::Roughness));
}

#[test]
fn with_a_replayer_painted_masks_become_paint_effects() {
    let mut l = layer(1, "Masked", ProjectLayerKind::Fill, vec![fill(2, ROUGH, vec![uniform(ROUGH, [1.0; 3])], vec![])]);
    l.mask = Some(ProjectMask { enabled: true, initial: MaskInitial::Black, effects: vec![painting(5, 0, PaintTool::Brush, vec![uniform(0, [0.5; 3])])] });
    let stack = build_replaying(vec![l]);
    let ours = by_name(&stack, "Masked");
    assert!(ours.lock.is_none() && ours.visible, "{:?}", ours.lock);
    let m = ours.mask.as_ref().unwrap();
    assert!(matches!(m.effects[0].kind, EffectKind::Paint));
    assert_eq!(stack.jobs.len(), 1);
    assert_eq!(stack.jobs[0].target, crate::replay::ReplayTarget::Mask(m.effects[0].id));
    assert_eq!(stack.jobs[0].steps[0].mask_value, 0.5);
}

#[test]
fn strokes_that_cannot_be_replayed_stay_placeholders_with_their_reason() {
    // projection painting without an image among the brush work keeps all of it a placeholder: they paint one image in
    // order
    let group = ProjectEffect::Group(EffectGroup {
        header: header(2, u64::MAX, vec![]),
        effects: vec![painting(3, BASE, PaintTool::Brush, vec![uniform(BASE, [1.0; 3])]), painting(9, BASE, PaintTool::Projection, vec![])],
    });
    let mut l = layer(1, "Paint", ProjectLayerKind::Paint, vec![group]);
    let mut emitterless = paint(5, 0);
    if let ProjectEffect::Paint(p) = &mut emitterless {
        p.brush = Some(texturecraft_import_reader::model::ProjectBrush {
            emitter: texturecraft_import_reader::model::StampEmitter::Other(String::new()),
            ..Default::default()
        });
    }
    l.mask = Some(ProjectMask { enabled: true, initial: MaskInitial::White, effects: vec![emitterless] });
    let stack = build_replaying(vec![l]);
    let ours = by_name(&stack, "Paint");
    let keys = ours.lock.as_ref().unwrap().keys();
    assert!(keys.contains(&"brush:projection") && keys.contains(&"strokes:brush") && keys.contains(&"brush:no-emitter"), "{keys:?}");
    assert!(stack.jobs.is_empty());
    let reasons: Vec<String> = ours
        .placeholders()
        .chain(ours.mask.iter().flat_map(|m| m.effects.iter()).filter(|e| matches!(e.kind, EffectKind::Placeholder { .. })))
        .filter_map(|e| match &e.kind {
            EffectKind::Placeholder { reason, .. } => Some(reason.clone()),
            _ => None,
        })
        .collect();
    assert!(reasons.iter().any(|r| r.contains("without an emitter")), "{reasons:?}");
}

/// With the project's graphs decompiled, a procedural fill whose channels blend differently becomes one graph source
/// per channel, each in the fill effect of its own blend (a material laid on whole with its first channel's blend
/// added every channel's output), and the layer is not locked.
#[test]
fn a_decompiled_fill_lays_each_channel_with_its_own_blend() {
    use crate::graph_library::GraphLibrary;
    use texturecraft_import_reader::decompile::Decompiled;
    let mut lib = GraphLibrary::default();
    let d = Decompiled {
        text: "format 3\nnode 1 color r=0.5 g=0.5 b=0.5\noutput grey 1\n".into(),
        images: vec![],
        image_defaults: vec![],
        outputs: vec![("grey".into(), 1)],
        warnings: vec![],
        colour_outputs: vec![],
    };
    lib.insert_as(&["strata".to_string()], "", d);
    let (channels, images, options) = (channels(), ProjectImages::none(), ImportOptions::default());
    let parts = ["Body".to_string()];
    let input = SetInput {
        format_version: 81,
        channels: &channels,
        images: &images,
        mesh_maps: &[],
        parts: &parts,
        options: &options,
        replay: false,
        graphs: Some(&lib),
        geometry: None,
        resolution: 256,
        layers_done: None,
        text: None,
    };
    let blending = vec![blend(BASE, 2, 1.0), blend(HEIGHT, 4, 1.0)];
    let l = layer(1, "Strata", ProjectLayerKind::Paint, vec![fill(2, BASE | HEIGHT, vec![procedural(BASE | HEIGHT, "strata")], blending)]);
    let stack = import(&set(vec![l]), &input, 10);
    let strata = by_name(&stack, "Strata");
    assert!(!strata.is_locked() && strata.placeholders().next().is_none());
    let by_channel = |c: Channel| {
        strata.content_effects.iter().find_map(|e| match &e.kind {
            texturecraft_core::EffectKind::Material(f) => f.sources.get(&c).map(|s| (e.blend, s.graph().is_some())),
            _ => None,
        })
    };
    let (base, height) = (by_channel(Channel::BaseColor).unwrap_or_else(|| panic!("{:#?}", strata.content_effects)), by_channel(Channel::Height).unwrap());
    assert!(base.1 && height.1, "graph sources");
    assert_ne!(base.0, height.0, "each channel keeps its own blend");
}

fn mask_group(uid: u64, mode: texturecraft_import_reader::model::ProjectBlendMode, opacity: f32, effects: Vec<ProjectEffect>) -> ProjectEffect {
    ProjectEffect::Group(EffectGroup { header: header(uid, u64::MAX, vec![blend(0, mode.raw(), opacity)]), effects })
}

#[test]
fn a_mask_group_with_its_own_blend_is_one_paint_effect_with_that_blend() {
    use texturecraft_import_reader::model::ProjectBlendMode;
    let group = mask_group(
        4,
        ProjectBlendMode::Subtract,
        0.5,
        vec![painting(5, 0, PaintTool::Brush, vec![uniform(0, [1.0; 3])]), painting(6, 0, PaintTool::Brush, vec![uniform(0, [0.0; 3])])],
    );
    let mut l = layer(1, "Masked", ProjectLayerKind::Fill, vec![fill(2, ROUGH, vec![uniform(ROUGH, [1.0; 3])], vec![])]);
    l.mask = Some(ProjectMask { enabled: true, initial: MaskInitial::White, effects: vec![group] });
    let stack = build_replaying(vec![l]);
    let m = by_name(&stack, "Masked").mask.as_ref().unwrap();
    // not one effect per brush laid normally over the mask: one layer of the group's strokes, subtracted at half strength
    assert_eq!(m.effects.len(), 1, "{:?}", m.effects);
    assert!(matches!(m.effects[0].kind, EffectKind::Paint));
    assert_eq!(m.effects[0].blend, texturecraft_core::BlendMode::Subtract);
    assert!((m.effects[0].opacity - 0.5).abs() < 1e-6);
    assert_eq!(stack.jobs.len(), 1);
    let job = &stack.jobs[0];
    assert_eq!(job.target, crate::replay::ReplayTarget::Mask(m.effects[0].id));
    assert_eq!(job.steps.iter().map(|s| s.mask_value).collect::<Vec<_>>(), vec![1.0, 0.0]);
    assert!(job.steps.iter().all(|s| s.mode == crate::replay::PaintMode::Paint));
}

#[test]
fn an_eraser_in_a_mask_group_lowers_the_groups_coverage_and_outside_one_paints_black() {
    use texturecraft_import_reader::model::ProjectBlendMode;
    let erasing = mask_group(
        4,
        ProjectBlendMode::Normal,
        1.0,
        vec![painting(5, 0, PaintTool::Brush, vec![uniform(0, [1.0; 3])]), painting(6, 0, PaintTool::Eraser, vec![])],
    );
    let mut l = layer(1, "Masked", ProjectLayerKind::Fill, vec![fill(2, ROUGH, vec![uniform(ROUGH, [1.0; 3])], vec![])]);
    l.mask = Some(ProjectMask { enabled: true, initial: MaskInitial::Black, effects: vec![erasing, painting(7, 0, PaintTool::Eraser, vec![])] });
    let stack = build_replaying(vec![l]);
    let m = by_name(&stack, "Masked").mask.as_ref().unwrap();
    assert_eq!(m.effects.len(), 2, "{:?}", m.effects);
    assert_eq!(stack.jobs.len(), 2);
    assert_eq!(stack.jobs[0].steps.len(), 2);
    assert_eq!(stack.jobs[0].steps[1].mode, crate::replay::PaintMode::Erase);
    // the lone eraser paints black over the whole mask
    assert_eq!(stack.jobs[1].steps[0].mode, crate::replay::PaintMode::Paint);
    assert_eq!(stack.jobs[1].steps[0].mask_value, 0.0);
}

#[test]
fn a_mask_group_holding_more_than_brush_work_or_without_replay_stays_flat() {
    use texturecraft_import_reader::model::ProjectBlendMode;
    let mixed = || {
        mask_group(
            4,
            ProjectBlendMode::Subtract,
            1.0,
            vec![painting(5, 0, PaintTool::Brush, vec![uniform(0, [1.0; 3])]), fill(6, 0, vec![uniform(0, [0.5; 3])], vec![])],
        )
    };
    let masked = |group: ProjectEffect| {
        let mut l = layer(1, "Masked", ProjectLayerKind::Fill, vec![fill(2, ROUGH, vec![uniform(ROUGH, [1.0; 3])], vec![])]);
        l.mask = Some(ProjectMask { enabled: true, initial: MaskInitial::White, effects: vec![group] });
        l
    };
    let stack = build_replaying(vec![masked(mixed())]);
    assert_eq!(by_name(&stack, "Masked").mask.as_ref().unwrap().effects.len(), 2);
    let only_brush = mask_group(4, ProjectBlendMode::Subtract, 1.0, vec![painting(5, 0, PaintTool::Brush, vec![uniform(0, [1.0; 3])])]);
    let stack = build(vec![masked(only_brush)]);
    let m = by_name(&stack, "Masked").mask.as_ref().unwrap();
    assert!(m.effects.iter().all(|e| matches!(e.kind, EffectKind::Placeholder { .. })), "{m:?}");
}

/// One quad over the whole UV square as part "Body" of material 0 (two triangles, one polygon).
fn quad_mesh() -> texturecraft_geom::Mesh {
    use glam::{Vec2, Vec3};
    texturecraft_geom::Mesh {
        positions: vec![Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0), Vec3::Y],
        normals: vec![Vec3::Z; 4],
        uvs: vec![Vec2::new(0.0, 1.0), Vec2::new(1.0, 1.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 0.0)],
        indices: vec![0, 1, 2, 0, 2, 3],
        submeshes: vec![texturecraft_geom::SubMesh { name: "Body".into(), material: 0, start: 0, count: 6 }],
        materials: vec!["m".into()],
        ..texturecraft_geom::Mesh::default()
    }
}

fn polygon_fill(uid: u64, grey: f32, q: [f32; 2], blending: Vec<ChannelBlending>) -> ProjectEffect {
    use texturecraft_import_reader::model::{DecalHit, HitGranularity, HitShape, PolygonFillEffect};
    let hit = DecalHit {
        uid: None,
        shape: HitShape::Point(q),
        color: [grey; 3],
        granularity: HitGranularity::Triangle,
        view: StrokeView::Uv,
        proj_view_inv: [0.0; 16],
        duplicate_count: 0,
        duplicate_matrix: [0.0; 16],
        paint_through: false,
        collision: None,
        occlusion_culling: None,
    };
    ProjectEffect::PolygonFill(PolygonFillEffect { header: header(uid, u64::MAX, blending), hits: vec![hit], unread: 0 })
}

fn build_with_mesh(layers: Vec<ProjectLayer>, mesh: &texturecraft_geom::Mesh) -> ImportedStack {
    build_on_mesh(layers, mesh, false)
}

fn build_on_mesh(layers: Vec<ProjectLayer>, mesh: &texturecraft_geom::Mesh, replay: bool) -> ImportedStack {
    let channels = channels();
    let images = ProjectImages::none();
    let options = ImportOptions::default();
    let parts = ["Body".to_string()];
    let geometry = crate::polygon_fill::geometry::SetGeometry::new(mesh, 0, &[vec![true, false]]);
    let input = SetInput {
        format_version: 81,
        channels: &channels,
        images: &images,
        mesh_maps: &[],
        parts: &parts,
        options: &options,
        replay,
        graphs: None,
        geometry: Some(&geometry),
        resolution: 256,
        layers_done: None,
        text: None,
    };
    import(&set(layers), &input, 10)
}

#[test]
fn a_mask_group_of_strokes_with_polygon_fills_above_them_is_one_paint_effect() {
    use texturecraft_import_reader::model::ProjectBlendMode;
    let mesh = quad_mesh();
    let build = |group: ProjectEffect| {
        let mut l = layer(1, "Masked", ProjectLayerKind::Fill, vec![fill(2, ROUGH, vec![uniform(ROUGH, [1.0; 3])], vec![])]);
        l.mask = Some(ProjectMask { enabled: true, initial: MaskInitial::White, effects: vec![group] });
        let (channels, images, options, parts) = (channels(), ProjectImages::none(), ImportOptions::default(), ["Body".to_string()]);
        let geometry = crate::polygon_fill::geometry::SetGeometry::new(&mesh, 0, &[vec![true, false]]);
        let input = SetInput {
            format_version: 81,
            channels: &channels,
            images: &images,
            mesh_maps: &[],
            parts: &parts,
            options: &options,
            replay: true,
            graphs: None,
            geometry: Some(&geometry),
            resolution: 256,
            layers_done: None,
            text: None,
        };
        import(&set(vec![l]), &input, 10)
    };
    let brush = || painting(5, 0, PaintTool::Brush, vec![uniform(0, [1.0; 3])]);
    let stack = build(mask_group(4, ProjectBlendMode::Subtract, 1.0, vec![brush(), polygon_fill(6, 1.0, [0.9, 0.1], vec![])]));
    let m = by_name(&stack, "Masked").mask.as_ref().unwrap();
    assert_eq!(m.effects.len(), 1, "{:?}", m.effects);
    assert_eq!((m.effects[0].kind.clone(), m.effects[0].blend), (EffectKind::Paint, BlendMode::Subtract));
    assert_eq!(stack.jobs.len(), 1);
    assert_eq!(stack.fills.len(), 1);
    assert!(stack.fills[0].before_step == Some(1) && stack.fills[0].effect == m.effects[0].id, "over the one step: {:?}", stack.fills);
    // strokes above a polygon fill: still one paint effect with the group's blending (laid flat, a subtracting group
    // would add its strokes and picks), the picks laid before the strokes, fills in a row together
    let fill = |uid| polygon_fill(uid, 1.0, [0.9, 0.1], vec![]);
    let stack = build(mask_group(4, ProjectBlendMode::Subtract, 1.0, vec![fill(6), fill(7), brush(), fill(8)]));
    let m = by_name(&stack, "Masked").mask.as_ref().unwrap();
    assert_eq!(m.effects.len(), 1, "{:?}", m.effects);
    assert_eq!((m.effects[0].kind.clone(), m.effects[0].blend), (EffectKind::Paint, BlendMode::Subtract));
    let places: Vec<(Option<usize>, usize)> = stack.fills.iter().map(|f| (f.before_step, f.runs.len())).collect();
    assert_eq!(places, [(Some(0), 2), (Some(1), 1)]);
    assert_eq!(stack.jobs[0].steps.len(), 1);
}

#[test]
fn mask_polygon_fills_become_paint_effects_with_their_picks() {
    use texturecraft_import_reader::model::ProjectBlendMode;
    let mesh = quad_mesh();
    let masked = |effects: Vec<ProjectEffect>| {
        let mut l = layer(1, "Masked", ProjectLayerKind::Fill, vec![fill(2, ROUGH, vec![uniform(ROUGH, [1.0; 3])], vec![])]);
        l.mask = Some(ProjectMask { enabled: true, initial: MaskInitial::Black, effects });
        l
    };
    // a white click on the lower-right triangle (the file's UV, V up), then a click beside the mesh
    let stack = build_with_mesh(vec![masked(vec![polygon_fill(3, 1.0, [0.9, 0.1], vec![]), polygon_fill(4, 1.0, [3.0, 3.0], vec![])])], &mesh);
    let l = by_name(&stack, "Masked");
    let m = l.mask.as_ref().unwrap();
    assert_eq!(m.effects.len(), 2);
    assert!(m.effects.iter().all(|e| matches!(e.kind, EffectKind::Paint)), "{m:?}");
    assert!(!l.is_locked() && stack.verdict.all_exact(), "{:?}", stack.verdict);
    assert_eq!(stack.fills.len(), 1, "the fill picking nothing paints nothing");
    assert_eq!((stack.fills[0].effect, stack.fills[0].runs[0].triangles.iter().copied().collect::<Vec<_>>()), (m.effects[0].id, vec![0]));
    // the pixels: the picked triangle white at full coverage
    let img = stack.fills[0].paint(&mesh, 0, 16, 16).unwrap();
    assert_eq!(img.get(14, 14)[..2], [u16::MAX, u16::MAX]);
    assert_eq!(img.get(1, 1)[..2], [0, 0]);
    // a group of polygon fills with its own blending is one paint effect with the group's blend
    let group = mask_group(5, ProjectBlendMode::Subtract, 1.0, vec![polygon_fill(6, 1.0, [0.9, 0.1], vec![]), polygon_fill(7, 0.5, [0.1, 0.9], vec![])]);
    let stack = build_with_mesh(vec![masked(vec![group])], &mesh);
    let m = by_name(&stack, "Masked").mask.as_ref().unwrap();
    assert_eq!(m.effects.len(), 1);
    assert_eq!((m.effects[0].blend, stack.fills[0].runs.len()), (BlendMode::Subtract, 2));
    assert!(stack.verdict.all_exact(), "{:?}", stack.verdict);
    // without the mesh it stays a locked placeholder
    let stack = build(vec![masked(vec![polygon_fill(3, 1.0, [0.9, 0.1], vec![])])]);
    let l = by_name(&stack, "Masked");
    assert!(l.is_locked() && matches!(l.mask.as_ref().unwrap().effects[0].kind, EffectKind::Placeholder { .. }));
}

#[test]
fn content_polygon_fills_paint_base_colour_on_their_picks() {
    let mesh = quad_mesh();
    let painted = |effects: Vec<ProjectEffect>| layer(1, "Painted", ProjectLayerKind::Paint, effects);
    // a red click on the lower-right triangle, writing every channel: only base colour gets pixels
    let mut red = polygon_fill(3, 0.0, [0.9, 0.1], vec![]);
    if let ProjectEffect::PolygonFill(p) = &mut red {
        p.hits[0].color = [1.0, 0.0, 0.0];
    }
    let stack = build_with_mesh(vec![painted(vec![red])], &mesh);
    let l = by_name(&stack, "Painted");
    assert_eq!(l.content_effects.len(), 1);
    assert!(matches!(l.content_effects[0].kind, EffectKind::Paint) && !l.is_locked(), "{l:?}");
    assert_eq!(stack.fills.len(), 1);
    assert_eq!((stack.fills[0].effect, stack.fills[0].channel), (l.content_effects[0].id, Some(Channel::BaseColor)));
    let img = stack.fills[0].paint(&mesh, 0, 16, 16).unwrap();
    assert_eq!(img.get(14, 14)[..4], [u16::MAX, 0, 0, u16::MAX], "red at full coverage on the picked triangle");
    assert_eq!(img.get(1, 1)[..4], [0, 0, 0, 0], "nothing on the other triangle");
    // a fill picking nothing writes nothing (no pixels, no lock)
    let stack = build_with_mesh(vec![painted(vec![polygon_fill(3, 1.0, [3.0, 3.0], vec![])])], &mesh);
    assert!(stack.fills.is_empty() && !by_name(&stack, "Painted").is_locked());
    // without the mesh it stays a locked placeholder
    let stack = build(vec![painted(vec![polygon_fill(3, 1.0, [0.9, 0.1], vec![])])]);
    let l = by_name(&stack, "Painted");
    assert!(l.is_locked() && matches!(l.content_effects[0].kind, EffectKind::Placeholder { .. }), "{l:?}");
}

#[test]
fn polygon_fills_among_a_layers_strokes_are_laid_between_them() {
    let mesh = quad_mesh();
    let strokes = |uid, tool| painting(uid, BASE | ROUGH, tool, if tool == PaintTool::Brush { vec![uniform(BASE | ROUGH, [1.0; 3])] } else { vec![] });
    // the file's masks: base colour, or a channel a polygon fill never paints
    let picks = |uid, channels| {
        let mut e = polygon_fill(uid, 1.0, [0.9, 0.1], vec![]);
        if let ProjectEffect::PolygonFill(p) = &mut e {
            p.header = header(uid, channels, vec![]);
        }
        e
    };
    let group = |uid, effects| ProjectEffect::Group(EffectGroup { header: header(uid, u64::MAX, vec![]), effects });
    let effects = |channels| vec![strokes(3, PaintTool::Brush), picks(4, channels), picks(5, channels), strokes(6, PaintTool::Eraser), picks(7, channels)];
    let places = |stack: &ImportedStack| -> Vec<_> { stack.fills.iter().map(|f| (f.effect, f.channel, f.before_step, f.runs.len())).collect() };
    let base = Some(Channel::BaseColor);
    // the layer's own brush work
    let stack = build_on_mesh(vec![layer(1, "Paint", ProjectLayerKind::Paint, vec![group(2, effects(BASE))])], &mesh, true);
    let l = by_name(&stack, "Paint");
    assert!(!l.is_locked() && l.content_effects.is_empty(), "{l:?}");
    assert_eq!((stack.jobs.len(), stack.jobs[0].steps.len()), (1, 2));
    assert_eq!(places(&stack), [(l.id, base, Some(1), 2), (l.id, base, Some(2), 1)]);
    // a group of them above another effect
    let above = vec![fill(8, BASE, vec![uniform(BASE, [0.5; 3])], vec![]), group(2, effects(BASE))];
    let stack = build_on_mesh(vec![layer(1, "Paint", ProjectLayerKind::Paint, above)], &mesh, true);
    let l = by_name(&stack, "Paint");
    let paint = l.content_effects.last().unwrap().id;
    assert!(!l.is_locked() && l.content_effects.len() == 2, "{l:?}");
    assert_eq!(places(&stack), [(paint, base, Some(1), 2), (paint, base, Some(2), 1)]);
    // a fill that paints nothing here does not hold the strokes back
    let stack = build_on_mesh(vec![layer(1, "Paint", ProjectLayerKind::Paint, vec![group(2, effects(ROUGH))])], &mesh, true);
    assert!(!by_name(&stack, "Paint").is_locked() && stack.jobs.len() == 1 && stack.fills.is_empty());
}

fn filter(uid: u64, channels: u64, name: &str) -> ProjectEffect {
    let procedural = Procedural {
        uid: None,
        url: format!("resource://shelf/{name}/{name}?version=1"),
        tweaks: vec![],
        outputs: vec![],
        inputs: vec![],
        alpha_output: String::new(),
        mono_output: 0,
    };
    ProjectEffect::Filter(texturecraft_import_reader::model::FilterEffect {
        header: header(uid, channels, vec![]),
        procedural: Some(procedural),
        inputs: vec![],
        input_alphas: vec![],
    })
}

#[test]
fn a_fill_layer_whose_filter_writes_channels_the_fill_does_not_hold_lays_its_fill_as_an_effect() {
    // the filter works on every channel; the fill holds base colour only: on height the original's fill covers nothing
    let l = layer(1, "Filtered", ProjectLayerKind::Fill, vec![fill(2, BASE, vec![uniform(BASE, [0.2, 0.4, 0.6])], vec![]), filter(3, 0, "warp")]);
    let stack = build(vec![l]);
    let ours = by_name(&stack, "Filtered");
    assert!(matches!(ours.kind, LayerKind::Paint), "{:?}", ours.kind);
    let EffectKind::Material(f) = &ours.content_effects[0].kind else { panic!("the fill first: {:?}", ours.content_effects) };
    assert_eq!(f.sources.get(&Channel::BaseColor), Some(&Source::Uniform([0.2, 0.4, 0.6])));
    assert!(!f.sources.contains_key(&Channel::Height));
    assert!(ours.blend(Channel::Height).is_some(), "the filter still writes height");
    assert_eq!(ours.content_effects.len(), 2, "the fill, then the filter");

    // a filter on the fill's own channels only keeps the fill layer
    let l = layer(1, "Own", ProjectLayerKind::Fill, vec![fill(2, BASE, vec![uniform(BASE, [0.2, 0.4, 0.6])], vec![]), filter(3, BASE, "warp")]);
    let stack = build(vec![l]);
    assert!(matches!(by_name(&stack, "Own").kind, LayerKind::Fill(_)));
}

#[test]
fn levels_act_on_the_channels_they_list_only() {
    let invert =
        ProjectLevels { input_minimum: [0.0; 3], input_maximum: [1.0; 3], gamma: [1.0; 3], output_minimum: [1.0; 3], output_maximum: [0.0; 3], clamp: 1 };
    let levels = ProjectEffect::Levels(LevelsEffect { header: header(3, ROUGH, vec![]), levels: Some(invert.clone()) });
    let base = fill(2, ROUGH | BASE, vec![uniform(ROUGH, [0.2; 3]), uniform(BASE, [0.2; 3])], vec![]);
    let stack = build(vec![layer(1, "L", ProjectLayerKind::Fill, vec![base, levels])]);
    let ours = by_name(&stack, "L");
    let lv = ours.content_effects.iter().find(|e| matches!(e.kind, EffectKind::Levels(_))).unwrap();
    assert!(lv.acts_on(Channel::Roughness) && !lv.acts_on(Channel::BaseColor), "base colour is left as it is");
    assert!(lv.visible);
    assert!(stack.verdict.all_exact(), "{:?}", stack.verdict.channels);
    // levels on a channel the set does not hold (64: glossiness) change nothing
    let gloss = ProjectEffect::Levels(LevelsEffect { header: header(3, 64, vec![]), levels: Some(invert) });
    let base = fill(2, ROUGH | BASE, vec![uniform(ROUGH, [0.2; 3]), uniform(BASE, [0.2; 3])], vec![]);
    let stack = build(vec![layer(1, "L", ProjectLayerKind::Fill, vec![base, gloss])]);
    let lv = by_name(&stack, "L").content_effects.iter().find(|e| matches!(e.kind, EffectKind::Levels(_))).unwrap();
    assert!(!lv.visible, "switched off");
}

#[test]
fn levels_on_height_keep_its_signed_range() {
    // Signs' hammered relief: the file counts height levels in −1..1 (out inverted, 0.205 → −0.419)
    let file =
        ProjectLevels { input_minimum: [-1.0; 3], input_maximum: [1.0; 3], gamma: [1.0; 3], output_minimum: [0.205; 3], output_maximum: [-0.419; 3], clamp: 0 };
    let levels = ProjectEffect::Levels(LevelsEffect { header: header(3, HEIGHT, vec![]), levels: Some(file) });
    let base = fill(2, HEIGHT, vec![uniform(HEIGHT, [0.0; 3])], vec![]);
    let stack = build(vec![layer(1, "L", ProjectLayerKind::Fill, vec![base, levels])]);
    let lv = by_name(&stack, "L").content_effects.iter().find_map(|e| match &e.kind {
        EffectKind::Levels(l) => Some(*l),
        _ => None,
    });
    let lv = lv.unwrap();
    // applied as the compositor does on a signed channel: −1 → 0.205, 1 → −0.419, 0 halfway; negatives stay negative
    let at = |h: f32| texturecraft_core::per_unit(texturecraft_core::ChannelKind::Signed, [h; 3], |x| lv.apply(x))[0];
    assert!((at(-1.0) - 0.205).abs() < 1e-5 && (at(1.0) + 0.419).abs() < 1e-5, "{} {}", at(-1.0), at(1.0));
    assert!((at(0.0) - (0.205 - 0.419) / 2.0).abs() < 1e-5);
}

#[test]
fn a_smudge_moves_the_brush_work_before_it_and_alone_changes_nothing() {
    use crate::replay::PaintMode;
    use texturecraft_import_reader::model::ProjectBlendMode;
    // in a paint layer's brush work: one job, the smudge after the brush
    let group = ProjectEffect::Group(EffectGroup {
        header: header(2, u64::MAX, vec![]),
        effects: vec![painting(3, BASE, PaintTool::Brush, vec![uniform(BASE, [1.0; 3])]), painting(9, BASE, PaintTool::Smudge, vec![])],
    });
    let stack = build_replaying(vec![layer(1, "Paint", ProjectLayerKind::Paint, vec![group])]);
    let ours = by_name(&stack, "Paint");
    assert!(ours.lock.is_none() && ours.placeholders().count() == 0, "{ours:?}");
    assert_eq!(stack.jobs.len(), 1);
    assert_eq!(stack.jobs[0].steps.iter().map(|s| s.mode).collect::<Vec<_>>(), [PaintMode::Paint, PaintMode::Smudge]);
    assert_eq!(stack.jobs[0].steps[1].values.iter().map(|v| v.0).collect::<Vec<_>>(), [Channel::BaseColor]);
    // in a mask: a group holding a smudge is one paint effect even when it blends normally; a smudge on its own is not
    // replayed (what it moves lies below its effect)
    let smudging = mask_group(4, ProjectBlendMode::Normal, 1.0, vec![painting(5, 0, PaintTool::Brush, vec![]), painting(6, 0, PaintTool::Smudge, vec![])]);
    let mut l = layer(1, "Masked", ProjectLayerKind::Fill, vec![fill(2, ROUGH, vec![uniform(ROUGH, [1.0; 3])], vec![])]);
    l.mask = Some(ProjectMask { enabled: true, initial: MaskInitial::Black, effects: vec![smudging, painting(7, 0, PaintTool::Smudge, vec![])] });
    let stack = build_replaying(vec![l]);
    let ours = by_name(&stack, "Masked");
    let m = ours.mask.as_ref().unwrap();
    assert_eq!(m.effects.len(), 2, "{:?}", m.effects);
    assert!(matches!(m.effects[0].kind, EffectKind::Paint));
    assert_eq!(stack.jobs.len(), 1);
    assert_eq!(stack.jobs[0].steps.iter().map(|s| s.mode).collect::<Vec<_>>(), [PaintMode::Paint, PaintMode::Smudge]);
    assert!(matches!(m.effects[1].kind, EffectKind::Paint), "an empty paint effect: it changes nothing");
    assert!(ours.lock.is_none() && ours.placeholders().count() == 0, "{:?}", ours.lock);
    // in layer content, above other content effects: an empty paint effect as well, and so is an eraser there
    let base = fill(2, BASE, vec![uniform(BASE, [0.5; 3])], vec![]);
    let effects = vec![base, painting(3, BASE, PaintTool::Smudge, vec![]), painting(4, BASE, PaintTool::Eraser, vec![])];
    let stack = build_replaying(vec![layer(1, "Content", ProjectLayerKind::Fill, effects)]);
    let ours = by_name(&stack, "Content");
    assert!(ours.lock.is_none() && ours.placeholders().count() == 0, "{:?}", ours.lock);
    assert!(stack.jobs.is_empty(), "nothing replayed into them");
    assert_eq!(ours.content_effects.iter().filter(|e| matches!(e.kind, EffectKind::Paint)).count(), 2, "{:?}", ours.content_effects);
}

#[test]
fn strokes_above_other_effects_replace_what_is_below_on_every_channel() {
    let strokes = |uid, tool| painting(uid, HEIGHT, tool, if tool == PaintTool::Clone { vec![] } else { vec![uniform(HEIGHT, [0.5; 3])] });
    let effects = |last| vec![fill(2, HEIGHT, vec![uniform(HEIGHT, [0.25; 3])], vec![]), strokes(3, PaintTool::Brush), strokes(4, last)];
    for (last, paints) in [(PaintTool::Brush, 2), (PaintTool::Clone, 1)] {
        let stack = build_replaying(vec![layer(1, "Dents", ProjectLayerKind::Paint, effects(last))]);
        let ours = by_name(&stack, "Dents");
        let modes: Vec<_> = ours.content_effects.iter().filter(|e| matches!(e.kind, EffectKind::Paint)).map(|e| e.blend).collect();
        assert_eq!(modes, vec![BlendMode::Normal; paints], "{ours:?}");
    }
}

#[test]
fn a_group_of_strokes_above_other_effects_is_one_paint_effect_with_its_erasers() {
    use crate::replay::PaintMode;
    let strokes = |uid, tool| painting(uid, BASE, tool, if tool == PaintTool::Brush { vec![uniform(BASE, [1.0; 3])] } else { vec![] });
    let work = |second, blending| {
        let effects = vec![strokes(4, PaintTool::Brush), strokes(5, second), strokes(6, PaintTool::Brush)];
        let group = ProjectEffect::Group(EffectGroup { header: header(3, u64::MAX, blending), effects });
        build_replaying(vec![layer(1, "Paint", ProjectLayerKind::Paint, vec![fill(2, BASE, vec![uniform(BASE, [0.5; 3])], vec![]), group])])
    };
    let paints = |stack: &ImportedStack| -> Vec<_> {
        by_name(stack, "Paint").content_effects.iter().filter(|e| matches!(e.kind, EffectKind::Paint)).map(|e| (e.blend, e.opacity)).collect()
    };
    let through = work(PaintTool::Eraser, vec![]);
    assert_eq!(paints(&through), [(BlendMode::Normal, 1.0)]);
    assert_eq!(through.jobs.len(), 1);
    assert_eq!(through.jobs[0].steps.iter().map(|s| s.mode).collect::<Vec<_>>(), [PaintMode::Paint, PaintMode::Erase, PaintMode::Paint]);
    assert_eq!(paints(&work(PaintTool::Eraser, vec![blend(u64::MAX, 4, 0.5)])), [(BlendMode::Multiply, 0.5)], "the group's own blending");
    // clones read what lies below the group only when it passes through
    assert_eq!(paints(&work(PaintTool::Clone, vec![])).len(), 1);
    assert!(paints(&work(PaintTool::Clone, vec![blend(u64::MAX, 4, 0.5)])).iter().all(|p| p.0 == BlendMode::Normal), "laid flat");
}

#[test]
fn clones_wait_for_what_lies_below_them_and_read_it() {
    use crate::replay::ground::{take_clones, under_target};
    let base = |uid| layer(uid, &format!("Base {uid}"), ProjectLayerKind::Fill, vec![fill(uid + 1, BASE, vec![uniform(BASE, [0.5; 3])], vec![])]);
    let plain = |uid| painting(uid, BASE, PaintTool::Brush, vec![uniform(BASE, [1.0; 3])]);
    let clone = |uid| painting(uid, BASE, PaintTool::Clone, vec![]);
    let group = |uid, effects| ProjectEffect::Group(EffectGroup { header: header(uid, u64::MAX, vec![]), effects });
    // effects of a fill layer: the strokes around the clones and they are one effect, the levels end the run
    let levels = ProjectEffect::Levels(LevelsEffect { header: header(38, BASE, vec![]), levels: None });
    let effects = vec![fill(31, BASE, vec![uniform(BASE, [0.5; 3])], vec![]), plain(32), clone(33), clone(34), levels, plain(35)];
    let effects = layer(30, "Effects", ProjectLayerKind::Fill, effects);
    // a paint layer passing through on base colour, in a folder that passes through; one that blends normally
    let mut repair = layer(20, "Repair", ProjectLayerKind::Paint, vec![group(21, vec![clone(22), clone(23)])]);
    repair.blending = vec![blend(BASE, PASSTHROUGH, 1.0)];
    let mut folder = layer(40, "Folder", ProjectLayerKind::Group(vec![base(41), repair, base(44)]), vec![]);
    folder.blending = vec![blend(BASE, PASSTHROUGH, 1.0)];
    let alone = layer(50, "Alone", ProjectLayerKind::Paint, vec![group(51, vec![plain(52), clone(53)])]);
    let mut stack = build_replaying(vec![base(10), effects, folder, alone]);
    let ids = |stack: &ImportedStack, names: &[&str]| names.iter().map(|n| by_name(stack, n).id).collect::<Vec<_>>();
    let ours = by_name(&stack, "Effects").clone();
    assert!(ours.lock.is_none() && ours.placeholders().count() == 0, "{ours:?}");
    let paints: Vec<_> = ours.content_effects.iter().filter(|e| matches!(e.kind, EffectKind::Paint)).map(|e| e.id).collect();
    assert_eq!(paints.len(), 2, "{:?}", ours.content_effects);
    let clones = take_clones(&mut stack);
    assert_eq!(stack.jobs.len(), 1, "the paint effect above the levels is laid with the others");
    assert_eq!(
        clones.iter().map(|j| (j.target.id(), j.steps.len())).collect::<Vec<_>>(),
        [(paints[0], 3), (by_name(&stack, "Repair").id, 2), (by_name(&stack, "Alone").id, 2)]
    );
    let under = |job: usize| under_target(&stack, clones[job].target.id(), Channel::BaseColor);
    assert_eq!(under(0), Some(ids(&stack, &["Base 10", "Effects"])));
    assert_eq!(under(1), Some(ids(&stack, &["Base 10", "Effects", "Base 41"])), "through the folder");
    assert_eq!(under(2), None, "a layer that starts from nothing");
}
