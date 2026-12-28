use super::*;
use texturecraft_core::{GraphValue, text_key};

/// A colour and a grey output; parameter `gain` sets the colour's red.
pub(crate) const COLOUR: &str =
    "format 3\nsize 16\nnode 1 color r=0.25 g=0.5 b=0.75\nnode 2 color r=0.5 g=0.5 b=0.5\noutput colour 1\noutput grey 2\nexpose gain 1 r 0 1\n";

/// Inverts its input 0.
pub(crate) const INVERT: &str = "format 3\nsize 16\nnode 1 input idx=0\nnode 2 invert in=@1\noutput out 2\n";

fn store(texts: &[&str]) -> GraphStore {
    let mut s = GraphStore::default();
    for t in texts {
        s.add_text(t);
    }
    s
}

fn env<'a>(baked: &'a BakedMaps, images: &'a ImageStore) -> RenderEnv<'a> {
    RenderEnv { baked, images, size: [8; 2], signed: false }
}

#[test]
fn a_4k_texture_set_renders_its_graphs_at_4k() {
    assert_eq!(RenderEnv::size_for((1024, 512), false), [1024, 512]);
    assert_eq!(RenderEnv::size_for((4096, 4096), false), [4096, 4096]);
    assert_eq!(RenderEnv::size_for((8192, 4096), false), [4096, 2048]);
    assert_eq!(RenderEnv::size_for((8192, 8192), false), [4096, 4096]);
    assert_eq!(RenderEnv::size_for((1024, 1024), true), [1024, 1024]);
    // a brush's stamp is square, whatever the set's shape
    assert_eq!(RenderEnv::size_for((2048, 1024), true), [2048, 2048]);
}

#[test]
fn a_render_keeps_its_outputs_and_is_found_again_without_rendering() {
    let s = store(&[COLOUR]);
    let (baked, images) = (BakedMaps::default(), ImageStore::default());
    let mut g = GraphRef::new(text_key(COLOUR), "colour");
    g.output = Some("colour".into());
    g.keep.insert("grey".into());
    let (key, cooked) = s.cook(&g, &env(&baked, &images), &[]).unwrap();
    assert_eq!(cooked.outputs.keys().collect::<Vec<_>>(), ["colour", "grey"]);
    assert_eq!(cooked.outputs["grey"].comps(), 1, "grey outputs keep one component");
    let v = at_texel(&cooked.outputs["colour"], 3, 3, (8, 8));
    assert!((v[0] - 0.25).abs() < 1e-4 && (v[2] - 0.75).abs() < 1e-4, "{v:?}");
    assert_eq!(s.renders(), 1);
    // the other channel of the same fill reads the other output of the same render
    let mut grey = g.clone();
    grey.output = Some("grey".into());
    grey.keep = ["colour".to_string()].into();
    assert_eq!(s.cook(&grey, &env(&baked, &images), &[]).unwrap().0, key, "the output read is not part of the key");
    assert_eq!(s.renders(), 1);
}

#[test]
fn a_graph_renders_in_the_shape_of_its_set() {
    // a grey of the graph's height in pixels, over 64; a subgraph's own size line is not the graph's
    let text = "format 3\nsize 32\nsubgraph c\nmeta kind \"function\"\nnode 2 f_size\nnode 3 f_swizzle a=@2 mask=\"y\"\nnode 4 f_float v=64\nnode 5 f_div a=@3 b=@4\nnode 1 f_out in=@5\nend\nnode 1 pixel_processor fn=\"c\"\nnode 2 input idx=0\noutput out 1\noutput read 2\n";
    let s = store(&[text]);
    let columns = Arc::new(Texels::new((0..32).map(|i| if i % 8 < 4 { 0.0 } else { 1.0 }).collect()));
    let baked = BakedMaps { resolution: 8, maps: [(BakedMap::AmbientOcclusion, columns)].into() };
    let images = ImageStore::default();
    let mut g = GraphRef::new(text_key(text), "shape");
    g.inputs.insert(0, GraphInput::Baked(BakedMap::AmbientOcclusion));
    g.keep = ["out".to_string(), "read".to_string()].into();
    let cook = |size| s.cook(&g, &RenderEnv { size, ..env(&baked, &images) }, &[]).unwrap();
    let mut keys = BTreeSet::new();
    for [w, h] in [[16, 16], [16, 8], [8, 16]] {
        let (key, cooked) = cook([w, h]);
        assert!(keys.insert(key));
        let (out, read) = (&cooked.outputs["out"], &cooked.outputs["read"]);
        assert_eq!((out.width(), out.height()), (w as u32, h as u32));
        let v = at_texel(out, 0, 0, (w as u32, h as u32))[0];
        assert!((v - h as f32 / 64.0).abs() < 1e-3, "{w}x{h}: {v}");
        // what the graph reads of the set lies over the whole render
        assert_eq!((read.width(), read.height()), (w as u32, h as u32));
        for y in [0, h as u32 - 1] {
            assert_eq!([0, w as u32 / 2 - 1, w as u32 / 2].map(|x| at_texel(read, x, y, (w as u32, h as u32))[0]), [0.0, 0.0, 1.0]);
        }
    }
}

#[test]
fn a_mesh_map_the_set_does_not_have_reads_white() {
    let text = "format 3\nsize 32\nnode 2 input idx=0\noutput read 2\n";
    let s = store(&[text]);
    let images = ImageStore::default();
    for map in [BakedMap::Curvature, BakedMap::Position, BakedMap::WorldNormal] {
        let mut g = GraphRef::new(text_key(text), "map");
        g.inputs.insert(0, GraphInput::Baked(map));
        g.keep = ["read".to_string()].into();
        let (missing, cooked) = s.cook(&g, &env(&BakedMaps::default(), &images), &[]).unwrap();
        assert!(at_texel(&cooked.outputs["read"], 3, 3, (8, 8))[..map.components()].iter().all(|v| *v == 1.0), "{map:?}");
        let baked = BakedMaps { resolution: 8, maps: [(map, Arc::new(Texels::new(vec![0.0; 64 * map.components()])))].into() };
        let (there, cooked) = s.cook(&g, &env(&baked, &images), &[]).unwrap();
        assert!(there != missing && at_texel(&cooked.outputs["read"], 3, 3, (8, 8))[0] == 0.0, "{map:?}");
    }
}

#[test]
fn parameters_seed_and_size_change_the_key_and_the_pixels() {
    let s = store(&[COLOUR]);
    let (baked, images) = (BakedMaps::default(), ImageStore::default());
    let e = env(&baked, &images);
    let g = GraphRef::new(text_key(COLOUR), "colour");
    let base = s.cook_key(&g, &e, &[]).unwrap();
    let mut gain = g.clone();
    gain.params.insert("gain".into(), GraphValue::Float(0.9));
    assert_ne!(s.cook_key(&gain, &e, &[]).unwrap(), base);
    let (_, cooked) = s.cook(&gain, &e, &[]).unwrap();
    assert!((at_texel(&cooked.outputs["colour"], 0, 0, (8, 8))[0] - 0.9).abs() < 1e-4);
    let mut seeded = g.clone();
    seeded.seed = 3;
    assert_ne!(s.cook_key(&seeded, &e, &[]).unwrap(), base);
    assert_ne!(s.cook_key(&g, &RenderEnv { size: [16; 2], ..e }, &[]).unwrap(), base);
    // a parameter the graph does not have renders as if it were not given
    let mut unknown = g.clone();
    unknown.params.insert("nothing".into(), GraphValue::Vector(vec![f32::NAN, 2.0]));
    assert!(s.cook(&unknown, &e, &[]).is_ok());
}

/// A text parameter feeding a text node through a function, as a decompiled font graph has it.
const TEXT: &str = "format 3\nsize 32\nsubgraph t\nmeta kind \"function\"\nnode 2 f_graph_input name=\"text\" type=9\nnode 1 f_out in=@2\nend\nnode 100 input_value name=\"text\" type=9 v=\"\"\nnode 1 text fn.text=\"t\" size=0.8\noutput o 1\n";

#[test]
fn text_parameters_reach_text_nodes_and_the_key() {
    let s = store(&[TEXT]);
    let (baked, images) = (BakedMaps::default(), ImageStore::default());
    let e = env(&baked, &images);
    let g = GraphRef::new(text_key(TEXT), "text");
    let ink = |g: &GraphRef| {
        let (_, cooked) = s.cook(g, &e, &[]).unwrap();
        (0..8 * 8).map(|i| at_texel(&cooked.outputs["o"], i % 8, i / 8, (8, 8))[0]).sum::<f32>()
    };
    assert!(ink(&g) < 1e-6, "no text, no ink");
    let mut written = g.clone();
    written.params.insert("text".into(), GraphValue::Text("H".into()));
    assert!(ink(&written) > 0.5, "the text is drawn");
    let mut other = g.clone();
    other.params.insert("text".into(), GraphValue::Text("I".into()));
    assert_ne!(s.cook_key(&written, &e, &[]), s.cook_key(&other, &e, &[]), "the text is part of the key");
}

#[test]
fn keys_are_stable_across_stores() {
    let (baked, images) = (BakedMaps::default(), ImageStore::default());
    let g = GraphRef::new(text_key(COLOUR), "colour");
    let a = store(&[COLOUR]).cook_key(&g, &env(&baked, &images), &[]);
    let b = store(&[COLOUR, INVERT]).cook_key(&g, &env(&baked, &images), &[]);
    assert_eq!(a, b);
}

#[test]
fn a_filter_renders_what_it_is_given_and_inputs_take_part_in_the_key() {
    let s = store(&[INVERT]);
    let (baked, images) = (BakedMaps::default(), ImageStore::default());
    let e = env(&baked, &images);
    let mut g = GraphRef::new(text_key(INVERT), "invert");
    g.inputs.insert(0, GraphInput::Stack { channel: None });
    let given = |v: f32| vec![(0u32, Tex::solid(8, 8, [v, v, v, 1.0]))];
    let (k1, c1) = s.cook(&g, &e, &given(0.25)).unwrap();
    let (k2, _) = s.cook(&g, &e, &given(0.5)).unwrap();
    assert_ne!(k1, k2);
    assert!((at_texel(&c1.outputs["out"], 1, 1, (8, 8))[0] - 0.75).abs() < 1e-4);
    // a nested graph feeds an input
    let mut nested = GraphRef::new(text_key(INVERT), "invert");
    let s2 = store(&[INVERT, COLOUR]);
    let mut inner = GraphRef::new(text_key(COLOUR), "colour");
    inner.output = Some("grey".into());
    nested.inputs.insert(0, GraphInput::Nested(Box::new(inner)));
    let (_, c) = s2.cook(&nested, &e, &[]).unwrap();
    assert!((at_texel(&c.outputs["out"], 0, 0, (8, 8))[0] - 0.5).abs() < 1e-4);
    nested.inputs.insert(0, GraphInput::Constant([0.2, 0.2, 0.2]));
    let (_, c) = s2.cook(&nested, &e, &[]).unwrap();
    assert!((at_texel(&c.outputs["out"], 0, 0, (8, 8))[0] - 0.8).abs() < 1e-4);
}

#[test]
fn hostile_references_fail_without_panicking() {
    let s = store(&[COLOUR, "format 3\nnode 1 nonsense_kind\noutput x 1\n", "node 1 invert in=@7\noutput y 1\n"]);
    let (baked, images) = (BakedMaps::default(), ImageStore::default());
    let e = env(&baked, &images);
    assert!(s.cook(&GraphRef::new(text_key("not stored"), "missing"), &e, &[]).is_err());
    assert!(s.cook(&GraphRef::new(text_key("format 3\nnode 1 nonsense_kind\noutput x 1\n"), "bad"), &e, &[]).is_err());
    assert!(s.cook(&GraphRef::new(text_key("node 1 invert in=@7\noutput y 1\n"), "dangling"), &e, &[]).is_err());
    // nesting past the bound
    let mut deep = GraphRef::new(text_key(COLOUR), "colour");
    for _ in 0..(MAX_GRAPH_NESTING + 3) {
        let mut outer = GraphRef::new(text_key(COLOUR), "colour");
        outer.inputs.insert(0, GraphInput::Nested(Box::new(deep)));
        deep = outer;
    }
    assert!(s.cook_key(&deep, &e, &[]).is_none() && s.cook(&deep, &e, &[]).is_err());
    // a huge side is refused by the runtime, not allocated
    assert!(s.cook(&GraphRef::new(text_key(COLOUR), "colour"), &RenderEnv { size: [1 << 20; 2], ..e }, &[]).is_err());
    // cancelled: nothing rendered, nothing remembered
    s.cooks.cancel.cancel();
    let mut other = GraphRef::new(text_key(COLOUR), "colour");
    other.seed = 99;
    assert_eq!(s.cook(&other, &e, &[]).unwrap_err(), "cancelled");
}

#[test]
fn a_use_that_cannot_render_again_keeps_its_last_pixels_flagged() {
    let s = store(&[COLOUR]);
    let (baked, images) = (BakedMaps::default(), ImageStore::default());
    let e = env(&baked, &images);
    let use_ = GraphUse { set: 0, id: LayerId(4), channel: Some(Channel::BaseColor) };
    let g = GraphRef::new(text_key(COLOUR), "colour");
    assert!(s.cook_for(use_.clone(), &g, &e, &[]).is_some());
    assert!(s.problems().is_empty());
    // a project file holding the cook and the use but not the text (a resource that is missing): another value
    // changes the key, there is nothing to render it from, and the last pixels stay, flagged stale
    let loaded = GraphStore::default();
    for (key, cooked) in s.used_cooks() {
        loaded.insert_cooked(key, (*cooked).clone());
    }
    loaded.set_uses(s.uses());
    let mut changed = g.clone();
    changed.seed = 5;
    assert!(loaded.cook_for(use_.clone(), &changed, &e, &[]).is_some());
    let problems = loaded.problems();
    assert!(problems.len() == 1 && problems[0].1.stale, "{problems:?}");
    assert_eq!(loaded.renders(), 1, "one attempt, with no text to render from");
    // with the text (as a project file holds it) the unchanged key is found without a render
    let mut reopened = GraphStore::default();
    reopened.add_text(COLOUR);
    for (key, cooked) in s.used_cooks() {
        reopened.insert_cooked(key, (*cooked).clone());
    }
    assert!(reopened.cook_for(use_.clone(), &g, &e, &[]).is_some() && reopened.problems().is_empty());
    assert_eq!(reopened.renders(), 0);
    // a use with no earlier cook shows nothing, flagged
    let other = GraphUse { id: LayerId(5), ..use_ };
    assert!(loaded.cook_for(other, &changed, &e, &[]).is_none());
    assert_eq!(loaded.problems().iter().filter(|(_, p)| !p.stale).count(), 1);
    loaded.prune(|id| id == LayerId(4));
    assert_eq!(loaded.uses().len(), 1);
    assert_eq!(loaded.used_cooks().len(), 1);
}

#[test]
fn values_cross_the_boundary_both_ways() {
    let v = [0.75, 0.25, 1.0, 1.0];
    assert_eq!(graph_to_channel(ChannelKind::Signed, v, false), [0.5; 3]);
    assert_eq!(graph_to_channel(ChannelKind::Scalar, v, false), [0.75; 3]);
    let lin = graph_to_channel(ChannelKind::Color, [0.5, 0.5, 0.5, 1.0], false);
    assert!((lin[0] - 0.214).abs() < 1e-3);
    assert_eq!(graph_to_channel(ChannelKind::Color, v, true), [0.75, 0.25, 1.0]);
    let n = graph_to_channel(ChannelKind::NormalMap, [0.5, 0.5, 1.0, 1.0], false);
    assert_eq!(n, [0.5, 0.5, 1.0], "a flat normal stays flat");
    for kind in [ChannelKind::Color, ChannelKind::Signed, ChannelKind::Scalar] {
        let there = graph_to_channel(kind, v, false);
        let back = channel_to_graph(kind, there, false);
        let again = graph_to_channel(kind, [back[0], back[1], back[2], 1.0], false);
        assert!(there.iter().zip(again).all(|(a, b)| (a - b).abs() < 1e-5), "{kind:?}");
    }
}

#[test]
fn quantized_cooks_sample_their_texels() {
    let t = Tex { w: 2, h: 1, px: vec![[0.0, 0.0, 0.0, 1.0], [1.0, 0.5, 0.25, 1.0]] };
    let c = Cooked::from_textures([("o".to_string(), t)].into(), BTreeSet::new());
    let img = &c.outputs["o"];
    assert_eq!(img.comps(), 4);
    assert_eq!(at_texel(img, 1, 0, (2, 1))[0], 1.0);
    assert!((sample(img, 0.5, 0.5)[0] - 0.5).abs() < 1e-3, "halfway between the texels");
    assert_eq!(sample(img, f32::NAN, 0.0), [0.0; 4]);
    assert_eq!(c.output(None).map(TileImage::width), Some(2));
}

#[test]
fn minified_reads_average_the_output_instead_of_aliasing() {
    // an 8 × 8 checker of single pixels
    let px = (0..64).map(|i| if (i % 8 + i / 8) % 2 == 0 { [1.0; 4] } else { [0.0, 0.0, 0.0, 1.0] }).collect();
    let cooked = Cooked::from_textures([("out".to_string(), Tex { w: 8, h: 8, px })].into(), BTreeSet::new());
    let centre = |x: f32| (x + 0.5) / 8.0;
    // a texel no larger than a pixel reads the pixel
    let fine = cooked.sample_filtered(None, centre(0.0), centre(0.0), 1.0 / 8.0).unwrap();
    assert!((fine[0] - 1.0).abs() < 1e-3, "{fine:?}");
    // a texel spanning four pixels or more reads their mean
    for footprint in [0.5, 1.0, 4.0] {
        let v = cooked.sample_filtered(None, centre(3.0), centre(1.0), footprint).unwrap();
        assert!((v[0] - 0.5).abs() < 1e-3, "{footprint}: {v:?}");
    }
    // between levels it blends: √2 pixels across sits halfway between the pixel and the two-by-two mean
    let half = cooked.sample_filtered(Some("out"), centre(0.0), centre(0.0), 2f32.sqrt() / 8.0).unwrap();
    assert!((half[0] - 0.75).abs() < 1e-3, "{half:?}");
    assert!(cooked.sample_filtered(Some("absent"), 0.0, 0.0, 1.0).is_none());
}

#[test]
fn spilled_cooks_are_read_back_exactly_and_not_rendered_again() {
    let s = store(&[COLOUR]);
    let (baked, images) = (BakedMaps::default(), ImageStore::default());
    let e = env(&baked, &images);
    let use_ = GraphUse { set: 0, id: LayerId(4), channel: Some(Channel::BaseColor) };
    let g = GraphRef::new(text_key(COLOUR), "colour");
    let before = s.cook_for(use_.clone(), &g, &e, &[]).unwrap();
    let key = s.used_cook_keys().pop().unwrap();
    let outline = s.cook_outline(&key).unwrap();
    assert_eq!(s.spill_cooks(), 1);
    // out of memory, still known, read back to the bit
    assert_eq!(s.used_cook_keys(), std::slice::from_ref(&key));
    assert_eq!(s.cook_outline(&key), Some(outline));
    assert_eq!(*s.cooked(&key).unwrap(), *before);
    let again = s.cook_for(use_, &g, &e, &[]).unwrap();
    assert_eq!(*again, *before);
    assert_eq!(s.renders(), 1, "read back, not rendered again");
    // spilling again does not write it twice; pruned, it is gone
    assert_eq!(s.spill_cooks(), 1);
    s.prune(|_| false);
    assert!(s.used_cook_keys().is_empty() && s.cooked(&key).is_none());
}

#[test]
fn a_grey_output_reads_minified_exactly_as_its_rgba_form() {
    use texturecraft_texel::TileImage;
    // the same picture as one component and as four (grey three times, alpha 1)
    let (w, h) = (96u32, 80u32);
    let (mut grey, mut rgba) = (TileImage::new(w, h, 1), TileImage::new(w, h, 4));
    for y in 0..h {
        for x in 0..w {
            let v = (x.wrapping_mul(2654435761u32.wrapping_mul(y + 7)) >> 11) as u16;
            grey.set(x, y, &[v]);
            rgba.set(x, y, &[v, v, v, u16::MAX]);
        }
    }
    let cook = |img: TileImage| Cooked::new([("out".to_string(), img)].into(), Default::default());
    let (g, c) = (cook(grey), cook(rgba));
    for i in 0..400u32 {
        let (u, v) = ((i as f32 * 0.137).fract() * 1.4 - 0.2, (i as f32 * 0.311).fract() * 1.4 - 0.2);
        for footprint in [0.0, 0.004, 0.02, 0.07, 0.3, 1.0, 5.0] {
            let (a, b) = (g.sample_filtered(Some("out"), u, v, footprint), c.sample_filtered(Some("out"), u, v, footprint));
            assert_eq!(a.map(|p| p.map(f32::to_bits)), b.map(|p| p.map(f32::to_bits)), "at {u},{v} footprint {footprint}");
            for wrap in [[true, false], [false, true], [false, false]] {
                let (a, b) = (g.sample_wrapped(Some("out"), u, v, footprint, wrap), c.sample_wrapped(Some("out"), u, v, footprint, wrap));
                assert_eq!(a.map(|p| p.map(f32::to_bits)), b.map(|p| p.map(f32::to_bits)), "wrapped {wrap:?} at {u},{v} footprint {footprint}");
            }
        }
    }
}
