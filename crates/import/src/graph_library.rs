//! [`GraphLibrary`]: compiled graphs referenced by imported texture sets, decompiled into graph text once per import
//! and looked up by name and package version.
//!
//! The import decompiles by default ([`crate::ImportOptions::graphs`]): a placeholder stands for nothing and locks its
//! layer, a decompiled graph computes. Keeping graphs as placeholders remains an option.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Weak};

use texturecraft_compose::graphs::CookCache;
use texturecraft_core::{BakedMap, GraphValue};
use texturecraft_import_reader::decode::graph_package::GraphPackage;
use texturecraft_import_reader::decompile::{Decompiled, decompile};
use texturecraft_import_reader::format_names::PACKAGE_SUFFIX;
use texturecraft_import_reader::model::{Procedural, ProjectEffect, ProjectSource, ProjectTextureSet};
use texturecraft_import_reader::project::ProjectFile;

use crate::native_graphs::{NativeGraph, recognize};
use crate::{Cancel, ImportError};

/// Nominal size of decompiled graphs (they render at the texture set's resolution).
const NOMINAL: usize = 512;

pub(crate) fn package_version(p: &Procedural) -> Option<&str> {
    p.url.split_once("?version=").map(|(_, version)| version.trim_end_matches(PACKAGE_SUFFIX))
}

/// The coverage output the reference app names on a material source (`outputIdentifierAlpha`): the alpha of the
/// material's base colour, which no output of the package carries on its own (a zipper with its tape at opacity 0 lays
/// only its teeth; measured on one project, both its zipper graphs).
pub const COLOUR_ALPHA: &str = "channels_Alpha";

/// The output [`with_colour_alpha`] adds for the coverage of colour output `output`.
pub fn coverage_output(output: &str) -> String {
    format!("{output}_{COLOUR_ALPHA}")
}

/// `d` with a [`COLOUR_ALPHA`] output, when it has none and has a colour output: a grey node reading the alpha of its
/// base colour (the colour output so named, else its first). Every other colour output gets one of its own
/// ([`coverage_output`]): the original lays each channel under the alpha of its own output, and grey outputs, which
/// have none, under the base colour's. Measured on a decal of a bolt whose height, normal and occlusion reach into the
/// groove around it and whose colour, roughness and metallic stop at the head.
fn with_colour_alpha(mut d: Decompiled) -> Decompiled {
    use std::fmt::Write as _;
    if d.outputs.iter().any(|(o, _)| o == COLOUR_ALPHA) {
        return d;
    }
    let node_of = |c: &String| d.outputs.iter().find(|(o, _)| o == c).map(|(_, n)| *n);
    let base = d.colour_outputs.iter().find(|o| o.eq_ignore_ascii_case("basecolor")).or(d.colour_outputs.first());
    let Some((base, node)) = base.and_then(|c| Some((c, node_of(c)?))) else { return d };
    let own = d.colour_outputs.iter().filter(|c| *c != base).filter_map(|c| Some((coverage_output(c), node_of(c)?)));
    let added: Vec<(String, usize)> = std::iter::once((COLOUR_ALPHA.to_string(), node)).chain(own).collect();
    let ids = d.text.lines().filter_map(|l| l.strip_prefix("node ")?.split_whitespace().next()?.parse::<usize>().ok());
    let first = ids.max().map_or(1, |m| m + 1);
    let mut text = String::with_capacity(d.text.len() + 96 * added.len());
    text.push_str(&d.text);
    if !text.is_empty() && !text.ends_with('\n') {
        text.push('\n');
    }
    for (id, (output, node)) in (first..).zip(added) {
        let _ = writeln!(text, "node {id} grayscale_conversion in=@{node} r=0 g=0 b=0 a=1");
        let _ = writeln!(text, "output {output} {id}");
        d.outputs.push((output, id));
    }
    d.text = text.into();
    d
}

/// A decompiled graph with its text key.
#[derive(Debug, Clone)]
pub struct LibraryGraph {
    pub graph: Arc<Decompiled>,
    /// [`texturecraft_core::text_key`] of its text.
    pub key: String,
    pub(crate) package_version: Option<String>,
    pub(crate) native: Option<NativeGraph>,
    /// See [`GraphRef::float_outputs`](texturecraft_core::GraphRef::float_outputs).
    pub(crate) float_outputs: BTreeSet<String>,
}

/// The bit of an output's pixel format in a package's description that says its values are floating point (file-format
/// data: 0 8-bit, 0x10 16-bit, 0x40 and 0x50 floating point, over the bits naming the components).
const FLOAT_FORMAT: u32 = 0x40;

/// See the module docs.
#[derive(Debug, Default)]
pub struct GraphLibrary {
    /// One graph is found under several names (its name, its package path): they share it, as a graph's text carries
    /// its embedded images.
    by_name: BTreeMap<String, LibraryGraph>,
    /// By package version and graph name.
    by_version: BTreeMap<(String, String), LibraryGraph>,
    by_key: BTreeMap<String, Arc<Decompiled>>,
    /// Grey renders already made ([`crate::graph_uses::render_grey`]), by cook key, output and side: a brush tip is
    /// rendered once and shared by every brush and stamp using it (a project lays one tip thousands of times).
    grey: std::sync::Mutex<GreyRenders>,
    /// See [`GraphLibrary::grey_keys`]: nothing is cooked with it.
    grey_keys: Arc<CookCache>,
}

/// See [`GraphLibrary::shared_grey`].
#[derive(Debug, Default)]
struct GreyRenders {
    by_key: HashMap<String, Option<Arc<[f32]>>>,
    /// Bytes of values held.
    bytes: usize,
    /// Renders past [`MAX_GREY_BYTES`]: shared while a brush holds them. One no brush holds still takes its memory
    /// (the values lie in the reference count's allocation), so they are dropped with the next render
    /// ([`GreyRenders::forget_unused`]).
    in_use: HashMap<String, Weak<[f32]>>,
}

/// Most bytes of grey renders the library itself keeps for sharing; past it a render is shared only while in use.
const MAX_GREY_BYTES: usize = 1 << 30;

impl GreyRenders {
    /// The render made under `key` (`Some(None)`: it failed), when it is still around.
    fn get(&self, key: &str) -> Option<Option<Arc<[f32]>>> {
        self.by_key.get(key).cloned().or_else(|| self.in_use.get(key)?.upgrade().map(Some))
    }

    /// Keeps `values` under `key`, the library holding at most `most` bytes itself; returns the values to use: those
    /// another thread made meanwhile, if any.
    fn keep(&mut self, key: String, values: Option<Arc<[f32]>>, most: usize) -> Option<Arc<[f32]>> {
        if let Some(made) = self.get(&key) {
            return made;
        }
        self.forget_unused();
        let bytes = values.as_ref().map_or(0, |v| size_of_val::<[f32]>(v));
        match &values {
            Some(v) if self.bytes + bytes > most => {
                self.in_use.insert(key, Arc::downgrade(v));
            }
            _ => {
                self.bytes += bytes;
                self.by_key.insert(key, values.clone());
            }
        }
        values
    }

    fn forget_unused(&mut self) {
        self.in_use.retain(|_, v| v.strong_count() > 0);
    }
}

fn used_graph_names<'a>(sets: impl Iterator<Item = &'a ProjectTextureSet>) -> HashSet<&'a str> {
    let mut names = HashSet::new();
    let mut effects = Vec::new();
    let mut sources = Vec::new();
    let mut procedurals = Vec::new();

    for layer in sets.flat_map(|set| set.layers.iter().flat_map(|layer| layer.walk())) {
        effects.extend(&layer.content);
        if let Some(mask) = &layer.mask {
            effects.extend(&mask.effects);
        }
        while let Some(effect) = effects.pop() {
            match effect {
                ProjectEffect::Fill(fill) => sources.extend(&fill.sources),
                ProjectEffect::Paint(paint) => {
                    sources.extend(&paint.colors);
                    sources.extend(&paint.alpha);
                    sources.extend(paint.stencil.iter());
                }
                ProjectEffect::Group(group) => effects.extend(&group.effects),
                ProjectEffect::Filter(filter) => procedurals.extend(filter.procedural.iter()),
                _ => {}
            }
        }
        while let Some(source) = sources.pop() {
            if let ProjectSource::Procedural(source) = source {
                procedurals.extend(source.procedural.iter());
            }
        }
        while let Some(procedural) = procedurals.pop() {
            names.insert(procedural.name());
            for input in &procedural.inputs {
                if let Some(ProjectSource::Procedural(source)) = input.source.as_deref() {
                    procedurals.extend(source.procedural.iter());
                }
            }
        }
    }
    names
}

impl GraphLibrary {
    /// Decompiles candidate graphs for the sets being imported, one package at a time.
    pub(crate) fn for_sets<'a>(project: &ProjectFile, sets: impl Iterator<Item = &'a ProjectTextureSet>, cancel: &Cancel) -> Result<GraphLibrary, ImportError> {
        let names = used_graph_names(sets);
        let mut lib = GraphLibrary::default();
        if names.is_empty() {
            return Ok(lib);
        }
        for r in project.resources().iter().filter(|r| r.file_name.ends_with(PACKAGE_SUFFIX)) {
            if cancel.is_cancelled() {
                return Err(ImportError::Cancelled);
            }
            if let Ok(data) = project.read(&r.path) {
                // Some references omit a version or name a version that is missing. Keep matching
                // names in their original package order so both versioned and fallback lookups work.
                lib.add_matching_package(r.file_name.trim_end_matches(PACKAGE_SUFFIX), &data, |name, path| {
                    names.contains(name) || path.is_some_and(|path| names.contains(path))
                });
            }
        }
        Ok(lib)
    }

    /// Decompiles every graph of one package (its bytes) with its version (empty when unknown).
    pub fn add_package(&mut self, version: &str, data: &[u8]) {
        self.add_matching_package(version, data, |_, _| true);
    }

    fn add_matching_package(&mut self, version: &str, data: &[u8], wanted: impl Fn(&str, Option<&str>) -> bool) {
        let Ok(archive) = GraphPackage::read(data) else { return };
        for g in archive.graphs() {
            let Ok(descs) = g.descriptions() else { continue };
            let assembly = std::cell::OnceCell::new();
            // one assembly can compile several graphs: each is found by its own url, the member's name finds the first
            for (k, desc) in descs.iter().enumerate() {
                let member = (k == 0).then(|| g.name());
                let package_path = desc.pkg_url.strip_prefix("pkg://").map(|p| p.trim_start_matches('/'));
                let found = match member {
                    Some(m) => wanted(m, package_path),
                    None => package_path.is_some_and(|p| wanted(p, Some(p))),
                };
                if !found {
                    continue;
                }
                let Ok(asm) = assembly.get_or_init(|| g.assembly()) else { continue };
                let d = decompile(desc, asm, NOMINAL);
                // recognized by the package's own text, before the reference app's coverage output is added
                let native = recognize(version, &desc.pkg_url, &texturecraft_core::text_key(&d.text), g.compiled_graph);
                let d = with_colour_alpha(d);
                let key = texturecraft_core::text_key(&d.text);
                let mut names: Vec<String> = member.map(str::to_owned).into_iter().collect();
                names.extend(package_path.map(str::to_owned));
                let float = desc.outputs.iter().filter(|o| o.format.is_some_and(|f| f & FLOAT_FORMAT != 0)).map(|o| o.identifier.clone()).collect();
                self.insert_graph(&names, version, d, key, native, float);
            }
        }
    }

    /// Adds a graph under `names` (keeping graphs already there), and under `version` when it is not empty.
    pub fn insert_as(&mut self, names: &[String], version: &str, d: Decompiled) {
        let key = texturecraft_core::text_key(&d.text);
        self.insert_graph(names, version, d, key, None, BTreeSet::new());
    }

    fn insert_graph(&mut self, names: &[String], version: &str, d: Decompiled, key: String, native: Option<NativeGraph>, float_outputs: BTreeSet<String>) {
        let graph = self.by_key.entry(key.clone()).or_insert_with(|| Arc::new(d)).clone();
        let entry = LibraryGraph { graph, key, package_version: (!version.is_empty()).then(|| version.to_owned()), native, float_outputs };
        for name in names {
            if !version.is_empty() {
                self.by_version.insert((version.to_string(), name.clone()), entry.clone());
            }
            self.by_name.entry(name.clone()).or_insert_with(|| entry.clone());
        }
    }

    /// The graph a procedural runs: of the package version its URL names, else any of its name.
    pub fn of(&self, p: &Procedural) -> Option<&LibraryGraph> {
        let name = p.name();
        package_version(p).and_then(|v| self.by_version.get(&(v.to_owned(), name.to_owned()))).or_else(|| self.by_name.get(name))
    }

    /// The text under `key`, if a graph of the library has it.
    pub fn text(&self, key: &str) -> Option<Arc<str>> {
        self.by_key.get(key).map(|g| g.text.clone())
    }

    /// The grey render made under `key`, or `render()` shared under it from now on (past [`MAX_GREY_BYTES`] only while
    /// in use). A render depends only on what its cook key covers, so a shared one is the same values.
    pub fn shared_grey(&self, key: String, render: impl FnOnce() -> Option<Arc<[f32]>>) -> Option<Arc<[f32]>> {
        if let Some(hit) = self.grey.lock().ok().and_then(|m| m.get(&key)) {
            return hit;
        }
        let values = render();
        match self.grey.lock() {
            Ok(mut m) => m.keep(key, values, MAX_GREY_BYTES),
            Err(_) => values,
        }
    }

    /// What [`crate::graph_uses::render_grey`] works its keys out with: the graphs' digests and the input images'
    /// fingerprints, each worked out once.
    pub(crate) fn grey_keys(&self) -> Arc<CookCache> {
        self.grey_keys.clone()
    }

    pub fn len(&self) -> usize {
        self.by_key.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_key.is_empty()
    }
}

/// The baked map a graph's image input of this name reads, if it names a mesh map (file data: the input identifiers the
/// reference app's graphs use, a misspelt one included).
pub fn baked_map_for(identifier: &str) -> Option<BakedMap> {
    Some(match identifier.to_ascii_lowercase().as_str() {
        "position" | "position_map" => BakedMap::Position,
        "world_space_normals" | "world_normal" | "worldspacenormals" | "normal_world" | "normaws" | "normalws" => BakedMap::WorldNormal,
        "ambient_occlusion" | "ambientocclusion" | "ao" => BakedMap::AmbientOcclusion,
        "curvature" => BakedMap::Curvature,
        "thickness" => BakedMap::Thickness,
        "normal" | "normal_map" => BakedMap::Normal,
        "id" | "id_map" => BakedMap::Id,
        _ => return None,
    })
}

/// A tweak's value as a graph parameter value; `None` for values of unknown classes.
pub fn tweak_value(v: &texturecraft_import_reader::model::TweakValue) -> Option<GraphValue> {
    use texturecraft_import_reader::model::TweakValue;
    let finite = |x: f32| if x.is_finite() { x } else { 0.0 };
    Some(match v {
        TweakValue::Int(i) => GraphValue::Int(*i),
        TweakValue::Int2(v) => GraphValue::Int2(*v),
        TweakValue::Floats(f) => match f.as_slice() {
            [] => return None,
            [x] => GraphValue::Float(finite(*x)),
            many => GraphValue::Vector(many.iter().copied().map(finite).collect()),
        },
        TweakValue::Text(t) => GraphValue::Text(t.clone()),
        TweakValue::Other(_) => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(text: &str) -> Decompiled {
        Decompiled { text: text.into(), images: Vec::new(), image_defaults: Vec::new(), outputs: Vec::new(), warnings: Vec::new(), colour_outputs: Vec::new() }
    }

    fn procedural(url: &str) -> Procedural {
        Procedural { uid: None, url: url.into(), tweaks: Vec::new(), outputs: Vec::new(), inputs: Vec::new(), alpha_output: String::new(), mono_output: 0 }
    }

    #[test]
    fn the_package_version_a_procedural_names_wins_over_the_name() {
        let mut lib = GraphLibrary::default();
        lib.insert_as(&["g".into()], "", graph("first"));
        lib.insert_as(&["g".into()], "v2", graph("second"));
        let text = |p: &Procedural| lib.of(p).map(|g| g.graph.text.to_string());
        assert_eq!(text(&procedural(&format!("resource://shelf/g/g?version=v2{PACKAGE_SUFFIX}"))).as_deref(), Some("second"));
        assert_eq!(text(&procedural("resource://shelf/g/g?version=unknown")).as_deref(), Some("first"));
        assert_eq!(text(&procedural("/g")).as_deref(), Some("first"));
        assert!(lib.of(&procedural("/missing")).is_none());
        assert_eq!(lib.len(), 2);
        let key = texturecraft_core::text_key("second");
        assert_eq!(lib.text(&key).as_deref(), Some("second"));
    }

    #[test]
    fn a_material_gets_the_alpha_of_its_base_colour_as_its_coverage_output() {
        let mut d =
            graph("size 512\nnode 3 color r=1 g=0 b=0\nnode 5 color r=0 g=1 b=0\nnode 100000 f_float\noutput diffuse 3\noutput baseColor 5\noutput height 3");
        d.outputs = vec![("diffuse".into(), 3), ("baseColor".into(), 5), ("height".into(), 3)];
        d.colour_outputs = vec!["diffuse".into(), "baseColor".into()];
        let d = with_colour_alpha(d);
        assert_eq!(d.outputs[3..], [(COLOUR_ALPHA.to_string(), 100_001), (coverage_output("diffuse"), 100_002)]);
        assert!(d.text.ends_with(
            "output height 3\nnode 100001 grayscale_conversion in=@5 r=0 g=0 b=0 a=1\noutput channels_Alpha 100001\n\
             node 100002 grayscale_conversion in=@3 r=0 g=0 b=0 a=1\noutput diffuse_channels_Alpha 100002\n"
        ));
        // one already there, or no colour output: unchanged
        let again = with_colour_alpha(d.clone());
        assert_eq!(again, d);
        let mut grey = graph("node 1 color r=1 g=1 b=1\noutput mask 1\n");
        grey.outputs = vec![("mask".into(), 1)];
        assert_eq!(with_colour_alpha(grey.clone()), grey);
    }

    #[test]
    fn grey_renders_past_the_share_kept_are_shared_while_in_use() {
        let made = || Some(Arc::<[f32]>::from(vec![0.5f32; 4]));
        let same = |a: &Option<Arc<[f32]>>, b: &Option<Arc<[f32]>>| Arc::ptr_eq(a.as_ref().unwrap(), b.as_ref().unwrap());
        // room for one
        let (mut renders, most) = (GreyRenders::default(), 16);
        let first = renders.keep("first".into(), made(), most);
        let second = renders.keep("second".into(), made(), most);
        assert_eq!((renders.bytes, renders.by_key.len(), renders.in_use.len()), (16, 1, 1));
        assert!(same(&renders.get("second").unwrap(), &second), "past the share kept, shared while in use");
        assert!(same(&renders.keep("second".into(), made(), most), &second), "a render made twice at once is kept once");
        drop((first, second));
        assert!(renders.get("first").is_some() && renders.get("second").is_none());
        renders.forget_unused();
        assert!(renders.in_use.is_empty(), "no memory held for what nothing uses");
        assert!(renders.keep("failed".into(), None, most).is_none() && renders.get("failed") == Some(None), "a failure is remembered");
    }

    #[test]
    fn unreadable_packages_add_nothing() {
        let mut lib = GraphLibrary::default();
        lib.add_package("v", b"not a package");
        lib.add_package("v", &[]);
        assert!(lib.is_empty());
    }

    #[test]
    fn mesh_map_inputs_and_tweaks_map_over() {
        assert_eq!(baked_map_for("normaWS"), Some(BakedMap::WorldNormal), "the misspelt channel tag some graphs use");
        assert_eq!(baked_map_for("Ambient_Occlusion"), Some(BakedMap::AmbientOcclusion));
        assert_eq!(baked_map_for("texture"), None);
        use texturecraft_import_reader::model::TweakValue;
        assert_eq!(tweak_value(&TweakValue::Floats(vec![0.5])), Some(GraphValue::Float(0.5)));
        assert_eq!(tweak_value(&TweakValue::Floats(vec![1.0, f32::NAN])), Some(GraphValue::Vector(vec![1.0, 0.0])));
        assert_eq!(tweak_value(&TweakValue::Int2([8, 8])), Some(GraphValue::Int2([8, 8])));
        assert_eq!(tweak_value(&TweakValue::Text("x".into())), Some(GraphValue::Text("x".into())));
        assert_eq!(tweak_value(&TweakValue::Floats(Vec::new())), None);
    }
}
