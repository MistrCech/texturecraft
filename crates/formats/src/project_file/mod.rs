//! The `.tcraft` project file: a deflate zip holding
//!
//! | entry | content |
//! |---|---|
//! | `project.json` | serde JSON of [`Project`] |
//! | `mesh.<ext>` | the original imported mesh file (absent for built-in meshes, `Project.mesh = "builtin:<id>"`) |
//! | `uv_layout.bin` | the UV of every triangle corner of a mesh whose UVs were rebuilt (format 4+, see `uv_layout`) |
//! | `highpoly/<name>` | a high-definition mesh file for baking, in list order |
//! | `cage/<name>` | the baking cage mesh file |
//! | `bake_paint/<ts>_<target>.bin` | cage or skew paint, stored as a one-component baked map |
//! | `pixels/layer_<id>_<channelId>.bin` | painted pixels of a paint layer (or content paint effect) channel |
//! | `pixels/mask_<id>.bin` | painted pixels of a mask paint effect |
//! | `baked/<ts>_<mapId>.bin` | a baked mesh map of texture set `<ts>` |
//! | `thumbnail.png` | optional preview supplied by the caller |
//! | `graphs/<key>.txt` | the text of a graph the layers run, once per distinct graph, named by its text key |
//! | `cooked/<key>_n<output>.bin` | one output of a graph's cooked render (pixel tiles), named by the cook's key |
//! | `cooked/index.json` | the cooks' outputs (and which hold linear colour) and the cook each graph use read last |
//! | `paint_strokes.json` | the native brush operations retained for resolution changes |
//! | `strokes/<id>.bin` | the imported stroke record behind the pixels keyed by `<id>` (see [`strokes`]) |
//! | `stroke_images/<key>.bin` | a tip or stencil image stroke records lay, kept once (see [`strokes`]) |
//!
//! Pixel `.bin` files are sparse and lossless: a header (magic `TCTX`, version, width, height,
//! components, tile count; u32 LE each) followed, for every allocated 64×64 tile, by `tx`, `ty`
//! (u32 LE) and the tile's raw `u16` LE components. Baked maps use the same header with a tile
//! count of 0, followed by `width × height × components` f32 LE. Pixels of a UV-tiled texture
//! set cover its whole atlas (`resolution` per tile, see `TileGrid`).
//!
//! Graph texts are saved once per distinct text, only those the layers reference; a text whose bytes do not hash to its
//! entry's key is refused. Cooked renders are saved for the uses the last composite read (see
//! `texturecraft_compose::graphs`): a project opened again finds them by their keys and renders nothing. Cooks whose
//! entries are missing or malformed are left out with a warning: they are only renders, made again on demand.
//!
//! Stroke records are saved for the paint layers and paint effects that still exist; a record that cannot be read is
//! kept as its bytes and saved again unchanged. They add entries only, so a project without them is written as before
//! and older builds open a project with them (they skip the entries).

use std::borrow::{Borrow, Cow};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::{Cursor, Read, Seek, Write};
use std::sync::Arc;

use texturecraft_compose::graphs::{Cooked, GraphUse};
use texturecraft_compose::{BakedMaps, GraphStore, PixelStore, Texels};
use texturecraft_core::{BakePaintTarget, BakedMap, FORMAT_VERSION, LayerId, Project, StoredStrokes, TANGENT_BENT_NORMAL_VERSION};
use texturecraft_geom::glam::Vec2;
use texturecraft_texel::{TILE, TILE_AREA, TileImage};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use self::decoded_entry::decode_entry;
use self::entries::Entry;
use self::import_entries::ImportEntries;
use self::load_budget::LoadBudget;
use self::uv_layout::{UV_LAYOUT_ENTRY, uv_layout_bytes, write_uv_layout};
use crate::{FormatError, MAX_IMAGE_SIZE, Result, malformed};
#[cfg(test)]
use texturecraft_core::project::REBUILT_MESH_UVS_VERSION;

mod decoded_entry;
mod entries;
mod import_entries;
mod load_budget;
mod load_threads;
mod project_open_limit;
mod ram_operation;
mod ram_reservation;
mod save_progress;
#[cfg(not(target_arch = "wasm32"))]
mod shared_file;
pub mod strokes;
#[cfg(not(target_arch = "wasm32"))]
use self::shared_file::SharedFile as Origin;
#[cfg(target_arch = "wasm32")]
type Origin = ();
mod uv_layout;
#[cfg(not(target_arch = "wasm32"))]
pub use entries::{
    DEFAULT_RAM_PERCENT, DEFAULT_RESERVED_CORES, available_save_resources, configured_ram_budget, reserved_cores, save_ram_budget, set_save_resources,
};
pub use project_open_limit::{DEFAULT_PROJECT_OPEN_LIMIT_GIB, project_open_limit_gib, set_project_open_limit_gib};
pub use ram_reservation::RamReservation;
pub use save_progress::SaveProgress;

const KIND: &str = "project file";
const MAGIC: &[u8; 4] = b"TCTX";
const BIN_VERSION: u32 = craft::tcraft::VERSION;
const BIN_HEADER_BYTES: usize = craft::tcraft::HEADER_BYTES as usize;
const STROKE_REPLAY_ENTRY: &str = "paint_strokes.json";
const MAX_THUMBNAIL: u64 = 64 << 20;
/// Bound ZIP index parsing before the archive exposes its entry count.
const MAX_ZIP_METADATA_BYTES: u64 = 32 << 20;
/// Largest graph text (they carry the images their graph embeds).
const MAX_GRAPH_TEXT: u64 = 512 << 20;
/// Largest index of cooked graph outputs.
const MAX_COOK_INDEX: u64 = 16 << 20;
/// Largest side of a cooked graph output's block (the graph runtime renders at most this for a set or one UV tile).
const MAX_COOK_SIDE: u32 = 8192;
/// Most 64×64 tiles of a cooked graph output: what the table of an image with none of them allocated holds (8 MiB).
const MAX_COOK_TILES: u64 = 1 << 20;
/// Version of `cooked/index.json`.
const COOK_INDEX_VERSION: u32 = 1;

mod bake_paint_data;
mod recovery;
mod stroke_replay_data;
mod stroke_replay_source;
pub use bake_paint_data::BakePaintData;
pub use stroke_replay_data::StrokeReplayData;

/// Everything a project file holds.
#[derive(Clone, Debug)]
pub struct ProjectFile<Resource = Vec<u8>, MeshBytes = Vec<u8>> {
    pub project: Project,
    pub pixels: PixelStore,
    /// Optional paint operations. Raster pixels are still saved for compatible readers.
    pub stroke_replay: Option<StrokeReplayData>,
    /// Baked mesh maps per texture set index.
    pub baked: BTreeMap<usize, BakedMaps>,
    /// Original mesh file: (extension, bytes).
    pub mesh: Option<(String, MeshBytes)>,
    /// Saved UV layout of `mesh` when its UVs were rebuilt: the UV of every triangle corner, in
    /// index order, as the mesh was first imported.
    pub mesh_uvs: Option<Vec<Vec2>>,
    /// High-definition mesh files for baking: (file name, bytes). Names are
    /// [`sanitize_resource_name`]d on save.
    pub high_poly: Vec<(String, MeshBytes)>,
    /// Baking cage mesh file: (file name, bytes).
    pub cage: Option<(String, MeshBytes)>,
    pub bake_paint: BTreeMap<(usize, BakePaintTarget), BakePaintData>,
    pub thumbnail: Option<Vec<u8>>,
    /// Imported resources (images used by fills, alphas, stencils), by name: original bytes.
    pub resources: BTreeMap<String, Resource>,
    /// Texts of the graphs the layers run, and their cooked outputs.
    pub graphs: GraphStore,
    /// Stroke records by the id of the pixels they belong to (a paint layer, a content or mask paint effect).
    pub strokes: BTreeMap<LayerId, StoredStrokes>,
    /// Import warnings for the caller's log; never saved in the archive
    pub warnings: Vec<String>,
}

impl<Resource, MeshBytes> ProjectFile<Resource, MeshBytes> {
    /// Check that the mesh source and the rebuild setting agree with the saved layout.
    pub fn validate_mesh_uvs(&self) -> Result<()> {
        if self.project.mesh_rebuild_uvs != self.mesh_uvs.is_some() {
            return Err(malformed(KIND, format!("{UV_LAYOUT_ENTRY} is required exactly when mesh UVs were rebuilt")));
        }

        if self.mesh_uvs.is_some() && (self.mesh.is_none() || self.project.mesh.starts_with("builtin:")) {
            return Err(malformed(KIND, format!("{UV_LAYOUT_ENTRY} requires a stored mesh")));
        }

        Ok(())
    }
}

/// Maximum length of a resource name after sanitization.
pub const MAX_RESOURCE_NAME_LEN: usize = 120;

/// A resource name safe as a zip entry and a file name: `[A-Za-z0-9_.-]`, at most 120 chars.
pub fn sanitize_resource_name(name: &str) -> String {
    let s: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-') { c } else { '_' }).take(MAX_RESOURCE_NAME_LEN).collect();
    let s = s.trim_start_matches('.').to_string();
    if s.is_empty() { "resource".into() } else { s }
}

// ---------------------------------------------------------------------------------------------
// Save.

pub fn save_project_bytes(pf: &ProjectFile) -> Result<Vec<u8>> {
    RamReservation::for_save()?.save_bytes(pf)
}

/// Save atomically through a newly created temporary file beside `path`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_project(path: &std::path::Path, project_file: &ProjectFile) -> Result<()> {
    RamReservation::for_save()?.save(path, project_file)
}

#[cfg(not(target_arch = "wasm32"))]
fn write_project_atomic(
    path: &std::path::Path,
    project_file: &ProjectFile<impl Borrow<Vec<u8>>, impl Borrow<Vec<u8>>>,
    progress: Option<&SaveProgress>,
) -> Result<()> {
    let (temporary_path, file) = crate::create_temp(path)?;
    let result = (|| -> Result<()> {
        let mut file = std::io::BufWriter::new(file);
        write_project(&mut file, project_file, progress)?;
        file.into_inner().map_err(|error| error.into_error())?.sync_all()?;
        std::fs::rename(&temporary_path, path)?;
        Ok(())
    })();

    if result.is_err() {
        let _ = std::fs::remove_file(&temporary_path);
    }

    result
}

fn zip_err(e: zip::result::ZipError) -> FormatError {
    match e {
        zip::result::ZipError::Io(e) => FormatError::Io(e),
        e => malformed(KIND, e),
    }
}

fn header(w: u32, h: u32, comps: usize, count: usize) -> Vec<u8> {
    let mut b = MAGIC.to_vec();
    for v in [BIN_VERSION, w, h, comps as u32, count as u32] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

fn codec_write_error(error: craft::tcraft::Error) -> std::io::Error {
    match error {
        craft::tcraft::Error::Io(error) => error,
        other => std::io::Error::other(other),
    }
}

fn write_tiles(w: &mut impl Write, img: &TileImage) -> std::io::Result<()> {
    let expected = img.allocated_count();
    let img = img.temporarily_loaded().ok_or_else(|| std::io::Error::other("could not read the saved paint tiles"))?;
    if img.allocated_count() != expected {
        return Err(std::io::Error::other("could not read the saved paint tiles"));
    }
    let layout = craft::tcraft::Layout { width: img.width(), height: img.height(), components: img.comps() };
    let count = u32::try_from(img.allocated_count()).map_err(std::io::Error::other)?;
    let tiles = img.allocated().map(|(x, y)| (x, y, img.tile(x, y).unwrap_or_default()));
    craft::tcraft::write_tiles(w, layout, count, tiles).map_err(codec_write_error)
}

/// Keep `[a-z0-9]`, at most 8 characters (the mesh entry's extension).
fn sanitize_ext(ext: &str) -> String {
    let e: String = ext.trim_start_matches('.').chars().filter(char::is_ascii_alphanumeric).take(8).collect::<String>().to_ascii_lowercase();
    if e.is_empty() { "bin".into() } else { e }
}

/// The sanitized `name`, with a numeric suffix before the extension when `used` already holds it.
fn unique_entry_name(dir: &str, name: &str, used: &mut HashSet<String>) -> String {
    let base = sanitize_resource_name(name);
    let mut entry = format!("{dir}/{base}");
    let mut n = 2u32;
    while !used.insert(entry.clone()) {
        let (stem, ext) = match base.rfind('.') {
            Some(i) if i > 0 => base.split_at(i),
            _ => (base.as_str(), ""),
        };
        entry = format!("{dir}/{stem}_{n}{ext}");
        n += 1;
    }
    entry
}

const BAKED_CHUNK: usize = 1 << 16;

fn write_baked(w: &mut dyn Write, res: u32, h: u32, comps: usize, data: &[f32]) -> std::io::Result<()> {
    let layout = craft::tcraft::Layout { width: res, height: h, components: comps };
    craft::tcraft::write_baked(w, layout, data).map_err(codec_write_error)
}

/// A baked map's entry: its header, then its values as little-endian floats (also those held as 16-bit steps).
fn write_texels(w: &mut dyn Write, res: u32, h: u32, comps: usize, data: &Texels) -> std::io::Result<()> {
    w.write_all(&header(res, h, comps, 0))?;
    let mut buf = Vec::with_capacity(BAKED_CHUNK * 4);
    data.try_for_chunks(BAKED_CHUNK, |chunk| {
        buf.clear();
        buf.extend(chunk.iter().flat_map(|v| v.to_le_bytes()));
        w.write_all(&buf)
    })
}

/// The zip entries of a project file, in file order. Bodies run later, possibly on other threads.
fn entries(project_file: &ProjectFile<impl Borrow<Vec<u8>>, impl Borrow<Vec<u8>>>) -> Result<Vec<Entry<'_>>> {
    project_file.validate_mesh_uvs()?;

    let deflate = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated).large_file(true);
    let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    let mut project = Cow::Borrowed(&project_file.project);

    // Callers can supply a document directly instead of a versioned save snapshot
    let version = project.save_format_version();
    if project.format_version != version {
        project.to_mut().format_version = version;
    }

    let json = serde_json::to_vec_pretty(project.as_ref()).map_err(|e| FormatError::Invalid(e.to_string()))?;
    let mut out = vec![Entry { name: "project.json".into(), options: deflate, weight: json.len() as u64, body: Box::new(move |w| w.write_all(&json)) }];

    if let Some(replay) = &project_file.stroke_replay {
        let bytes = replay.bytes()?;
        let weight = bytes.len() as u64;
        out.push(Entry { name: STROKE_REPLAY_ENTRY.into(), options: deflate, weight, body: Box::new(move |w| w.write_all(&bytes)) });
    }
    if let Some((ext, bytes)) = &project_file.mesh {
        let bytes = bytes.borrow();
        out.push(Entry {
            name: format!("mesh.{}", sanitize_ext(ext)),
            options: deflate,
            weight: bytes.len() as u64,
            body: Box::new(move |w| w.write_all(bytes)),
        });
    }

    if let Some(layout) = &project_file.mesh_uvs {
        out.push(Entry {
            name: UV_LAYOUT_ENTRY.into(),
            options: deflate,
            weight: uv_layout_bytes(layout.len()),
            body: Box::new(move |w| write_uv_layout(w, layout)),
        });
    }

    let mut used = HashSet::new();
    for (dir, (name, bytes)) in project_file.high_poly.iter().map(|m| ("highpoly", m)).chain(project_file.cage.iter().map(|m| ("cage", m))) {
        let bytes = bytes.borrow();
        out.push(Entry {
            name: unique_entry_name(dir, name, &mut used),
            options: deflate,
            weight: bytes.len() as u64,
            body: Box::new(move |w| w.write_all(bytes)),
        });
    }

    for ((texture_set, target), map) in &project_file.bake_paint {
        if map.width == 0 || map.height == 0 || map.values.len() as u64 != u64::from(map.width) * u64::from(map.height) {
            return Err(FormatError::Invalid("bake paint map dimensions do not match its values".into()));
        }

        let target_name = match target {
            BakePaintTarget::Cage => "cage",
            BakePaintTarget::Skew => "skew",
        };

        out.push(Entry {
            name: format!("bake_paint/{texture_set}_{target_name}.bin"),
            options: deflate,
            weight: map.values.len() as u64 * 4,
            body: Box::new(move |w| write_baked(w, map.width, map.height, 1, &map.values)),
        });
    }

    let mut layers: Vec<_> = project_file.pixels.layers.iter().collect();
    layers.sort_by_key(|(k, _)| **k);
    for ((id, c), img) in layers {
        let weight = (img.allocated_count() * (TILE_AREA * img.comps() * 2 + 8)) as u64;
        out.push(Entry {
            name: format!("pixels/layer_{}_{}.bin", id.0, c.id()),
            options: deflate,
            weight,
            body: Box::new(move |mut w| write_tiles(&mut w, img)),
        });
    }

    let mut masks: Vec<_> = project_file.pixels.masks.iter().collect();
    masks.sort_by_key(|(k, _)| **k);
    for (id, img) in masks {
        let weight = (img.allocated_count() * (TILE_AREA * img.comps() * 2 + 8)) as u64;
        out.push(Entry { name: format!("pixels/mask_{}.bin", id.0), options: deflate, weight, body: Box::new(move |mut w| write_tiles(&mut w, img)) });
    }
    for (ts, maps) in &project_file.baked {
        let r = maps.resolution;
        for (m, data) in &maps.maps {
            // Skip inconsistent maps so the saved project can reopen and bake them again
            let h = maps.height(*m);
            if h == 0 || data.len() != (r as usize) * (h as usize) * m.components() {
                continue;
            }

            let comps = m.components();
            out.push(Entry {
                name: format!("baked/{ts}_{}.bin", m.id()),
                options: deflate,
                weight: data.len() as u64 * 4,
                body: Box::new(move |w| write_texels(w, r, h, comps, data)),
            });
        }
    }

    if let Some(png) = &project_file.thumbnail {
        out.push(Entry { name: "thumbnail.png".into(), options: stored, weight: png.len() as u64, body: Box::new(move |w| w.write_all(png)) });
    }

    used.clear();
    for (name, resource) in &project_file.resources {
        let bytes = resource.borrow();
        out.push(Entry {
            name: unique_entry_name("resources", name, &mut used),
            options: stored,
            weight: bytes.len() as u64,
            body: Box::new(move |w| w.write_all(bytes)),
        });
    }

    graph_entries(project_file, deflate, &mut out)?;
    // the images the records lay, each once however many records and stamps lay it
    let mut images = strokes::ImageTable::default();
    for (id, stored) in &project_file.strokes {
        if texture_set_of(&project_file.project, *id).is_none() {
            continue;
        }
        let bytes = strokes::entry_bytes(stored, &mut images).map_err(FormatError::Invalid)?;
        if bytes.is_empty() {
            continue;
        }
        out.push(Entry { name: strokes::entry_name(*id), options: deflate, weight: bytes.len() as u64, body: Box::new(move |w| w.write_all(&bytes)) });
    }
    for (key, values) in images.by_key {
        out.push(Entry {
            name: strokes::image_entry_name(&key),
            options: deflate,
            weight: values.len() as u64 * 4,
            body: Box::new(move |w| w.write_all(&strokes::encode_image(&values))),
        });
    }
    Ok(out)
}

fn write_project<W: Write + Seek>(out: W, pf: &ProjectFile<impl Borrow<Vec<u8>>, impl Borrow<Vec<u8>>>, progress: Option<&SaveProgress>) -> Result<()> {
    let mut zip = ZipWriter::new(out);
    let mut entries = entries(pf)?;
    if let Some(progress) = progress {
        progress.track(&mut entries);
    }
    entries::write_entries(&mut zip, entries)?;
    zip.finish().map_err(zip_err)?;
    Ok(())
}

/// What `cooked/index.json` holds.
#[derive(serde::Serialize, serde::Deserialize, Default)]
struct CookIndex {
    version: u32,
    /// By cook key: its outputs (output name → entry) and which of them hold linear colour.
    cooks: BTreeMap<String, CookEntry>,
    /// The cook each graph use read last.
    #[serde(default)]
    uses: Vec<(GraphUse, String)>,
}

#[derive(serde::Serialize, serde::Deserialize, Default, Clone)]
struct CookEntry {
    outputs: BTreeMap<String, String>,
    #[serde(default)]
    linear: Vec<String>,
}

/// An output name as part of an entry name: as it is when it is plain (marked `n`), else hex (marked `x`), so the two never meet.
fn output_entry(key: &str, output: &str) -> String {
    let plain = !output.is_empty() && output.len() <= 64 && output.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if plain { format!("cooked/{key}_n{output}.bin") } else { format!("cooked/{key}_x{}.bin", output.bytes().map(|b| format!("{b:02x}")).collect::<String>()) }
}

/// The graph texts the project references and the cooks its uses read.
fn graph_entries<'a>(
    project_file: &'a ProjectFile<impl Borrow<Vec<u8>>, impl Borrow<Vec<u8>>>,
    deflate: SimpleFileOptions,
    out: &mut Vec<Entry<'a>>,
) -> Result<()> {
    let graphs = &project_file.graphs;
    let mut keys = project_file.project.graph_keys();
    // the graphs stroke records paint, so that the strokes can be laid again
    let painted = project_file.strokes.values().filter_map(StoredStrokes::record).flat_map(|r| r.graphs()).flat_map(|g| g.text_keys());
    keys.extend(painted.map(str::to_string));
    for key in &keys {
        if !texturecraft_core::is_key(key) {
            continue;
        }
        let Some(text) = graphs.texts.get(key) else { continue };
        out.push(Entry {
            name: format!("graphs/{key}.txt"),
            options: deflate,
            weight: text.len() as u64,
            body: Box::new(move |w| w.write_all(text.as_bytes())),
        });
    }
    let uses = graphs.archive_uses(&project_file.project);
    if uses.is_empty() {
        return Ok(());
    }
    let mut index = CookIndex { version: COOK_INDEX_VERSION, ..CookIndex::default() };
    // cooks one at a time: a spilled one is read back only while its outputs are written
    let keys: BTreeSet<_> = uses.values().cloned().collect();
    for key in keys {
        if !texturecraft_core::is_key(&key) {
            continue;
        }
        let Some(outline) = graphs.cook_outline(&key) else { continue };
        let mut entry = CookEntry { linear: outline.linear.iter().cloned().collect(), ..CookEntry::default() };
        // the cook read once for all its outputs, and let go when the last is written
        let shared: Arc<std::sync::Mutex<(Option<Arc<Cooked>>, usize)>> = Arc::new(std::sync::Mutex::new((None, outline.outputs.len())));
        for (output, (comps, allocated)) in &outline.outputs {
            let name = output_entry(&key, output);
            let weight = (allocated * (TILE_AREA * comps * 2 + 8)) as u64;
            let (key_of_cook, name_of_output, shared) = (key.clone(), output.clone(), Arc::clone(&shared));
            out.push(Entry {
                name: name.clone(),
                options: deflate,
                weight,
                body: Box::new(move |mut w| {
                    let cooked = {
                        let mut s = shared.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        if s.0.is_none() {
                            s.0 = graphs.cooked(&key_of_cook);
                        }
                        let c = s.0.clone();
                        s.1 = s.1.saturating_sub(1);
                        if s.1 == 0 {
                            s.0 = None;
                        }
                        c
                    };
                    match cooked.as_ref().and_then(|c| c.outputs.get(&name_of_output)) {
                        Some(img) => write_tiles(&mut w, img),
                        None => Err(std::io::Error::other("could not read the cached graph output")),
                    }
                }),
            });
            entry.outputs.insert(output.clone(), name);
        }
        index.cooks.insert(key, entry);
    }
    index.uses = uses.into_iter().filter(|(_, k)| index.cooks.contains_key(k)).collect();
    let json = serde_json::to_vec_pretty(&index).map_err(|e| FormatError::Invalid(e.to_string()))?;
    out.push(Entry { name: "cooked/index.json".into(), options: deflate, weight: json.len() as u64, body: Box::new(move |w| w.write_all(&json)) });
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Load.

pub fn load_project_bytes(bytes: &[u8]) -> Result<ProjectFile> {
    crate::guard(KIND, || load(Cursor::new(bytes), &|| Ok(Cursor::new(bytes))))
}

/// Open a project, deferring only regenerable cooked graph results.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_project(path: &std::path::Path) -> Result<ProjectFile> {
    let file = std::fs::File::open(path).and_then(shared_file::SharedFile::new).map_err(|error| read_path_error(path, error))?;

    load_open_project(path, &file)
}

#[cfg(not(target_arch = "wasm32"))]
fn read_path_error(path: &std::path::Path, error: std::io::Error) -> std::io::Error {
    std::io::Error::new(error.kind(), format!("cannot read {}: {error}", path.display()))
}

#[cfg(not(target_arch = "wasm32"))]
fn load_open_project(path: &std::path::Path, file: &shared_file::SharedFile) -> Result<ProjectFile> {
    let limit = u64::from(project_open_limit_gib()) << 30;
    let project = crate::guard(KIND, || load_with_budget(std::io::BufReader::new(file.clone()), LoadBudget::new(limit), &|| file.open_worker(), Some(file)));

    // Compare with the length used by the reader's end-relative seeks
    if file.current_len().map_err(|error| read_path_error(path, error))? != file.len() {
        return Err(FormatError::Invalid(format!("{} changed while it was read: try again once it is saved", path.display())));
    }

    project
}

/// Read a native smart material in place. MaterialCraft packages go to the bounded cook reader.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_smart_material_project(file: std::fs::File) -> Result<Option<ProjectFile>> {
    let file = shared_file::SharedFile::new(file)?;
    crate::guard(KIND, || {
        let archive = open_archive(std::io::BufReader::new(file.clone()), MAX_ZIP_METADATA_BYTES)?;
        if archive.index_for_name(craft::mcmat::MANIFEST_ENTRY).is_some()
            || archive.index_for_name("package.json").is_some()
            || archive.file_names().any(|name| name.is_ok_and(|name| crate::mcmat::is_root_sbs(&name)))
        {
            return Ok(None);
        }

        let budget = LoadBudget::new(u64::from(project_open_limit_gib()) << 30);
        load_archive(archive, budget, &|| file.open_worker(), None).map(Some)
    })
}

/// The number of bytes to charge before checking the decode result.
type Charged<T> = (u64, Result<T>);

fn charge<T>(budget: &mut LoadBudget, (bytes, result): Charged<T>) -> Result<T> {
    budget.take(bytes).map_err(FormatError::TooLarge)?;
    result
}

fn read_all(reader: &mut impl Read, cap: u64, budget: &LoadBudget, entry_name: &str) -> Charged<Vec<u8>> {
    let mut out = Vec::new();

    // Read at most one byte beyond either limit to detect overflow without a full entry allocation
    let read_limit = cap.min(budget.remaining()).saturating_add(1);
    let read_result = reader.take(read_limit).read_to_end(&mut out);

    let bytes = out.len() as u64;

    // The ordered budget check can take precedence even when the entry cap is exceeded
    if bytes > cap {
        return (bytes, Err(FormatError::TooLarge(format!("{entry_name} is larger than {cap} bytes"))));
    }

    // Charge partial reads before a caller can recover from a damaged optional entry
    if let Err(error) = read_result {
        return (bytes, Err(malformed(KIND, format!("{entry_name}: {error}"))));
    }

    // Spare capacity otherwise accumulates across the entries kept in the project
    out.shrink_to_fit();

    (bytes, Ok(out))
}

/// The bytes charged by the shared codec, for this project's one load budget.
fn codec_result<T>(result: std::result::Result<T, craft::tcraft::Error>, shared: &craft::zip::Budget, budget: &LoadBudget, entry_name: &str) -> Charged<T> {
    let result = result.map_err(|error| match error {
        craft::tcraft::Error::Budget(_) => FormatError::TooLarge(budget.exceeded_message()),
        craft::tcraft::Error::Limit(message) => FormatError::TooLarge(format!("{entry_name}: {message}")),
        craft::tcraft::Error::NewerVersion(found) => FormatError::NewerVersion { found, supported: craft::tcraft::VERSION },
        other => malformed(KIND, format!("{entry_name}: {other}")),
    });
    (shared.used(), result)
}

/// Read the layout without retaining the payload of a lazy entry.
fn read_header(reader: &mut impl Read, name: &str) -> Result<(u32, u32, usize, usize)> {
    let mut header = [0u8; BIN_HEADER_BYTES];
    reader.read_exact(&mut header).map_err(|error| malformed(KIND, format!("{name}: {error}")))?;
    let word = |index: usize| {
        let offset = index * 4;
        u32::from_le_bytes([header[offset], header[offset + 1], header[offset + 2], header[offset + 3]])
    };
    if header.get(..4) != Some(MAGIC.as_slice()) {
        return Err(malformed(KIND, format!("{name}: bad magic")));
    }
    let version = word(1);
    if version > BIN_VERSION {
        return Err(FormatError::NewerVersion { found: version, supported: BIN_VERSION });
    }
    Ok((word(2), word(3), word(4) as usize, word(5) as usize))
}

fn check_tile_header(w: u32, h: u32, comps: usize, count: usize, declared_bytes: u64, name: &str) -> Result<()> {
    let max_tiles = u64::from(w.div_ceil(TILE)) * u64::from(h.div_ceil(TILE));
    if count as u64 > max_tiles {
        return Err(malformed(KIND, format!("{name}: {count} tiles is more than the image holds")));
    }
    let expected_bytes = BIN_HEADER_BYTES as u64 + count as u64 * (TILE_AREA * comps * 2 + 8) as u64;
    if declared_bytes != expected_bytes {
        return Err(malformed(KIND, format!("{name}: {declared_bytes} bytes for {count} tiles, expected {expected_bytes}")));
    }
    Ok(())
}

fn read_tiles(reader: &mut impl Read, (width, height): (u32, u32), components: usize, budget: &LoadBudget, entry_name: &str) -> Charged<TileImage> {
    let layout = craft::tcraft::Layout { width, height, components };
    let mut shared = craft::zip::Budget::new("project", budget.remaining());
    let mut image = None;
    let result = craft::tcraft::read_tiles(reader, layout, u64::MAX, &mut shared, |x, y, values| {
        image.get_or_insert_with(|| TileImage::new(width, height, components)).set_tile(x, y, Some(Arc::new(values)));
        Ok(())
    });
    let (bytes, result) = codec_result(result, &shared, budget, entry_name);

    (bytes, result.map(|()| image.unwrap_or_else(|| TileImage::new(width, height, components))))
}

fn read_baked(reader: &mut impl Read, declared_bytes: u64, components: usize, budget: &LoadBudget, entry_name: &str) -> Charged<(u32, u32, Vec<f32>)> {
    let mut shared = craft::zip::Budget::new("project", budget.remaining());
    let result = craft::tcraft::read_baked(reader, declared_bytes, components, u64::MAX, &mut shared);
    let (bytes, result) = codec_result(result, &shared, budget, entry_name);

    (bytes, result.map(|(layout, values)| (layout.width, layout.height, values)))
}

/// One cook of the index read whole from the archive, or `None` when an output is missing or malformed.
fn read_cook<R: Read + Seek>(zip: &mut ZipArchive<R>, entry: &CookEntry, budget: &mut LoadBudget) -> Option<Cooked> {
    let mut outputs = BTreeMap::new();
    for (output, file) in &entry.outputs {
        let (w, h, comps, _) = cook_output_head(zip, file).ok()?;
        let mut f = zip.by_name(file).ok()?;
        let tiles = read_tiles(&mut f, (w, h), comps, budget, file);
        outputs.insert(output.clone(), charge(budget, tiles).ok()?);
    }
    let linear = entry.linear.iter().filter(|l| outputs.contains_key(*l)).cloned().collect();
    Some(Cooked::new(outputs, linear))
}

/// Whether a cooked output can be `w × h`: one block of at most [`MAX_COOK_SIDE`], or the atlas of a UV-tiled set the
/// graph is laid on (blocks of that side, ten across at most, as many down as [`MAX_COOK_TILES`] leaves).
fn cook_size_fits(w: u32, h: u32) -> bool {
    let tiles = u64::from(w.div_ceil(TILE)) * u64::from(h.div_ceil(TILE));
    w > 0 && h > 0 && w <= MAX_COOK_SIDE * 10 && tiles <= MAX_COOK_TILES
}

/// The size, components and tile count the cooked output entry `file` declares.
fn cook_output_head<R: Read + Seek>(zip: &mut ZipArchive<R>, file: &str) -> Result<(u32, u32, usize, usize)> {
    if !file.starts_with("cooked/") || file.contains("..") {
        return Err(malformed(KIND, format!("bad cooked entry {file}")));
    }
    let mut f = zip.by_name(file).map_err(zip_err)?;
    let declared_bytes = f.size();
    let (w, h, comps, count) = read_header(&mut f, file)?;
    if !cook_size_fits(w, h) || !matches!(comps, 1 | 4) {
        return Err(malformed(KIND, format!("{file}: bad size {w}×{h}×{comps}")));
    }
    check_tile_header(w, h, comps, count, declared_bytes, file)?;
    Ok((w, h, comps, count))
}

/// The cooks `index` lists, each whole or not at all; a cook with a missing or malformed output is left out with a
/// warning (it is rendered again when it is needed). With `lazy` (the file the archive is read from) the cooks are
/// not read now: the store is told what the file holds and reads each when it is needed.
fn load_cooks<R: Read + Seek>(zip: &mut ZipArchive<R>, index: CookIndex, pf: &mut ProjectFile, budget: &mut LoadBudget, lazy: Option<&Origin>) {
    let mut dropped = 0usize;
    let mut kept: BTreeMap<String, CookEntry> = BTreeMap::new();
    let mut outlines = std::collections::HashMap::new();
    for (key, entry) in index.cooks {
        if !texturecraft_core::is_key(&key) || entry.outputs.is_empty() {
            dropped += 1;
            continue;
        }
        if lazy.is_some() {
            // what the cook holds, from its outputs' headers
            let heads: Option<BTreeMap<String, (usize, usize)>> = entry
                .outputs
                .iter()
                .map(|(output, file)| cook_output_head(zip, file).ok().map(|(_, _, comps, count)| (output.clone(), (comps, count))))
                .collect();
            match heads {
                Some(outputs) => {
                    let linear = entry.linear.iter().filter(|l| outputs.contains_key(*l)).cloned().collect();
                    outlines.insert(key.clone(), texturecraft_compose::graphs::spill::CookOutline { outputs, linear });
                    kept.insert(key, entry);
                }
                None => dropped += 1,
            }
            continue;
        }
        match read_cook(zip, &entry, budget) {
            Some(cooked) => pf.graphs.insert_cooked(key, cooked),
            None => dropped += 1,
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(origin) = lazy
        && !kept.is_empty()
    {
        pf.graphs.read_cooks_from(Arc::new(FileCooks { origin: origin.clone(), cooks: kept }), outlines);
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (kept, outlines);
    pf.graphs.set_archive_uses(&pf.project, index.uses.into_iter().collect());
    if dropped > 0 {
        pf.warnings.push(format!("Note: {dropped} cooked graph result(s) could not be read; they will be rendered again when needed."));
    }
}

/// Read cooked graph results on demand from the archive opened by this document, including after a save replaces it.
#[cfg(not(target_arch = "wasm32"))]
struct FileCooks {
    origin: Origin,
    cooks: BTreeMap<String, CookEntry>,
}

#[cfg(not(target_arch = "wasm32"))]
impl texturecraft_compose::graphs::spill::CookSource for FileCooks {
    fn get(&self, key: &str) -> Option<Cooked> {
        let entry = self.cooks.get(key)?;
        let limit_bytes = u64::from(project_open_limit_gib()) << 30;
        crate::guard(KIND, || {
            let mut zip = open_archive(self.origin.open_worker()?, MAX_ZIP_METADATA_BYTES)?;
            Ok(read_cook(&mut zip, entry, &mut LoadBudget::new(limit_bytes)))
        })
        .ok()
        .flatten()
    }
}

/// Texture set holding a paint layer, a content effect or a mask effect id.
fn texture_set_of(project: &Project, id: LayerId) -> Option<usize> {
    let owner = if project.layers.contains_key(&id) { id } else { project.effect(id)?.0 };
    project.locate(owner).map(|(texture_set, _, _)| texture_set)
}

fn load<R: Read + Seek, O: Read + Seek>(reader: R, open: &load_threads::OpenWorker<'_, O>) -> Result<ProjectFile> {
    let limit_bytes = u64::from(project_open_limit_gib()) << 30;
    load_with_budget(reader, LoadBudget::new(limit_bytes), open, None)
}

/// Cooked graph outputs can be regenerated, so only their headers count in the initial open.
fn is_cook_output(name: &str) -> bool {
    name.starts_with("cooked/") && name.ends_with(".bin")
}

/// Checks the archive before any decompression. With `lazy` an entry read lazily is charged its header only: the open
/// does not hold the rest, so the limit counts what the open actually holds.
fn check_archive<R: Read + Seek>(zip: &mut ZipArchive<R>, limit_bytes: u64, lazy: bool) -> Result<()> {
    let declared_limit = if lazy { u64::MAX } else { limit_bytes };
    craft::zip::inspect_seekable(zip, usize::MAX, declared_limit).map_err(|error| match error {
        craft::zip::InspectError::TooManyEntries { actual, .. } => FormatError::TooLarge(format!("project file has {actual} entries")),
        craft::zip::InspectError::DeclaredBytesExceeded { .. } => FormatError::TooLarge(LoadBudget::new(limit_bytes).exceeded_message()),
        craft::zip::InspectError::OverlappingEntries => malformed(KIND, "overlapping ZIP entries are not supported"),
        craft::zip::InspectError::Zip(error) => zip_err(error),
    })?;
    if !lazy {
        return Ok(());
    }
    let mut declared_budget = LoadBudget::new(limit_bytes);
    for index in 0..zip.len() {
        let entry = zip.by_index_raw(index).map_err(zip_err)?;
        let held = if entry.name().is_ok_and(|name| is_cook_output(&name)) { entry.size().min(BIN_HEADER_BYTES as u64) } else { entry.size() };
        declared_budget.take(held).map_err(FormatError::TooLarge)?;
    }
    Ok(())
}

fn open_archive<R: Read + Seek>(reader: R, metadata_bytes: u64) -> Result<ZipArchive<craft::zip::MetadataReader<R>>> {
    let (reader, indexing) = craft::zip::MetadataReader::new(reader, metadata_bytes)?;
    // Project archives start at byte zero; avoid scanning payloads to guess an embedded ZIP offset
    let config = zip::read::Config { archive_offset: zip::read::ArchiveOffset::Known(0) };
    let archive = ZipArchive::with_config(config, reader).map_err(zip_err)?;
    indexing.finish();
    Ok(archive)
}

fn load_with_budget<R: Read + Seek, O: Read + Seek>(
    reader: R,
    budget: LoadBudget,
    open: &load_threads::OpenWorker<'_, O>,
    origin: Option<&Origin>,
) -> Result<ProjectFile> {
    load_archive(open_archive(reader, MAX_ZIP_METADATA_BYTES)?, budget, open, origin)
}

fn load_archive<R: Read + Seek, O: Read + Seek>(
    zip: ZipArchive<R>,
    budget: LoadBudget,
    open: &load_threads::OpenWorker<'_, O>,
    origin: Option<&Origin>,
) -> Result<ProjectFile> {
    let workers = load_threads::workers(zip.len());
    load_archive_on(zip, budget, open, workers, load_threads::MAX_PENDING_BYTES, origin)
}

/// Load on `workers` threads; `open` gives each worker its own view of the archive.
fn load_archive_on<R: Read + Seek, O: Read + Seek>(
    mut zip: ZipArchive<R>,
    mut budget: LoadBudget,
    open: &load_threads::OpenWorker<'_, O>,
    workers: usize,
    pending_bytes: u64,
    origin: Option<&Origin>,
) -> Result<ProjectFile> {
    check_archive(&mut zip, budget.remaining(), origin.is_some())?;

    let json = read_all(&mut zip.by_name("project.json").map_err(zip_err)?, u64::MAX, &budget, "project.json");
    let json = charge(&mut budget, json)?;
    let version = craft::tcraft::project_version(&json).map_err(|e| malformed(KIND, format!("project.json: {e}")))?;
    if version > FORMAT_VERSION {
        return Err(FormatError::NewerVersion { found: version, supported: FORMAT_VERSION });
    }

    let (project, mut recovered) = recovery::read_project(&json).map_err(|e| malformed(KIND, format!("project.json: {e}")))?;
    drop(json);

    project.validate()?;
    if let Some(set) = project.texture_sets.iter().find(|set| set.resolution == 0 || set.resolution > MAX_IMAGE_SIZE) {
        return Err(malformed(KIND, format!("texture set \"{}\" has resolution {} over {} UV tiles", set.name, set.resolution, set.uv_tiles.len().max(1))));
    }

    let mut project_file = ProjectFile {
        pixels: PixelStore::default(),
        stroke_replay: None,
        baked: BTreeMap::new(),
        mesh: None,
        mesh_uvs: None,
        high_poly: Vec::new(),
        cage: None,
        bake_paint: BTreeMap::new(),
        thumbnail: None,
        resources: BTreeMap::new(),
        graphs: GraphStore::default(),
        strokes: BTreeMap::new(),
        warnings: Vec::new(),
        project,
    };
    let mut imported = ImportEntries::default();

    let mut start = 0;
    while start < zip.len() {
        let end = load_threads::window_end(&zip, start, workers, pending_bytes);
        let mut decoded =
            load_threads::decode_window(&zip, start..end, open, workers, |entry| decode_entry(entry, &project_file.project, version, &budget)).into_iter();

        for index in start..end {
            let entry = decoded.next().flatten().unwrap_or_else(|| decode_entry(zip.by_index(index), &project_file.project, version, &budget));
            charge(&mut budget, entry)?.apply(&mut project_file, &mut recovered, &mut imported)?;
        }

        start = end;
    }

    imported.finish(&mut zip, &mut project_file, &mut budget, origin);

    // Rerunning the unwrapper could lay the saved paint over a different layout
    project_file.validate_mesh_uvs()?;

    if version < TANGENT_BENT_NORMAL_VERSION {
        drop_world_space_bent_normals(&mut project_file);
    }

    project_file.project.format_version = version.max(TANGENT_BENT_NORMAL_VERSION);
    if recovered {
        project_file.warnings.push(
            "Warning: Some project settings or mesh maps could not be imported. TextureCraft recovered what it could, using defaults where needed.".into(),
        );
    }

    Ok(project_file)
}

/// Older files hold bent normal maps in world space, which every reader now takes as tangent
/// space: drop them (the bake settings stay) and ask for a re-bake.
fn drop_world_space_bent_normals(pf: &mut ProjectFile) {
    // Pixels and declaration go for every set, either one alone is enough to name the set in the warning
    let mut names = Vec::new();
    for (i, set) in pf.project.texture_sets.iter_mut().enumerate() {
        let had_pixels = pf.baked.get_mut(&i).is_some_and(|maps| maps.maps.remove(&BakedMap::BentNormal).is_some());
        if set.baked.remove(&BakedMap::BentNormal) || had_pixels {
            names.push(format!("\"{}\"", set.name));
        }
    }
    pf.baked.retain(|_, maps| !maps.maps.is_empty());
    if !names.is_empty() {
        pf.warnings.push(format!(
            "Warning: This project was saved with bent normal maps in world space. TextureCraft now bakes them in tangent space and removed the old ones from texture set {}. Bake the Bent Normals map again, or set its image again if it came from a file.",
            names.join(", ")
        ));
    }
}

#[cfg(test)]
mod tests;
