//! The file's embedded resources and texture cache as images, and the image resources the imported project carries.
//!
//! The file refers to its own image resources as `/<name>?version=<id>`, where `<id>` names the dataset
//! `/resources/<id>` (sometimes with an extension appended). Shelf resources (`resource://<shelf>/<name>?version=<id>`)
//! are usually not stored, but the file often embeds the images it uses under the same `/resources/<id>`.
//! `resourcealias:<Map>` names one of the texture set's mesh map slots.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, Weak};

use texturecraft_compose::{ImageRes, ImageStore};
use texturecraft_core::udim_at;
use texturecraft_import_reader::decode::image::ImageResource;
use texturecraft_import_reader::decode::pixels::{RowOrder, SourceFormat};
use texturecraft_import_reader::decode::texture_cache::{CacheHeader, CacheTexture};
use texturecraft_import_reader::decode::tile_images::{self, TileImageRef, is_tile_list};
use texturecraft_import_reader::model::MeshMapRef;
use texturecraft_import_reader::project::{CacheEntryRef, ProjectFile, paths};

use crate::error::PartError;
use crate::image::{ImageError, MAX_SIDE, Rgba};

/// URL scheme of shelf resources (file-format data).
pub(crate) const SHELF_SCHEME: &str = "resource://";
/// URL scheme naming a texture set's mesh map slot (file-format data).
const ALIAS_SCHEME: &str = "resourcealias:";
/// What separates a resource's name from its id in a URL (file-format data).
const VERSION_MARK: &str = "?version=";

/// One decoded image resource.
#[derive(Debug, Clone)]
pub struct ResourceImage {
    /// Straight values in the stored encoding (float formats: linear), rows top first.
    pub image: Rgba,
    /// True for float formats.
    pub float: bool,
    /// Bytes the stored block was short by (padded with zeros).
    pub missing_bytes: usize,
}

/// One decoded texture-cache entry.
pub struct CacheImage {
    pub bit: u64,
    /// Straight values as TextureCraft holds them (sRGB entries made linear), coverage as alpha, rows top first.
    pub image: Rgba,
    /// True for entries stored sRGB-encoded (compared in that encoding).
    pub srgb: bool,
    pub missing_bytes: usize,
}

/// Splits `/<name>?version=<id>` into name and resource id; `None` for other URLs.
pub fn split_resource_url(url: &str) -> Option<(&str, &str)> {
    if url.starts_with(SHELF_SCHEME) || url.starts_with(ALIAS_SCHEME) {
        return None;
    }
    let (name, id) = url.strip_prefix('/').unwrap_or(url).rsplit_once(VERSION_MARK)?;
    (!id.is_empty()).then_some((name, id))
}

/// The version id of a shelf URL: the name of the dataset under `/resources` when the file embedded it.
pub fn shelf_version(url: &str) -> Option<&str> {
    let rest = url.strip_prefix(SHELF_SCHEME)?;
    let (_, id) = rest.rsplit_once(VERSION_MARK)?;
    (!id.is_empty() && !id.contains('/')).then_some(id)
}

/// The display name of a resource URL (no scheme, shelf path or version).
pub fn url_name(url: &str) -> &str {
    let path = url.split(VERSION_MARK).next().unwrap_or(url);
    let path = path.strip_prefix(ALIAS_SCHEME).unwrap_or(path);
    path.rsplit('/').next().unwrap_or(path)
}

/// What a bitmap URL naming one of the set's mesh map slots reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshMapAlias<'a> {
    /// Not a slot name: the URL itself.
    NotAlias,
    /// The slot holds no map.
    Unassigned(&'a str),
    /// The URL of the map assigned to the slot.
    Assigned(&'a str),
    /// A slot name we don't know, or a slot the set doesn't list.
    Unknown,
}

/// Resolves `resourcealias:<Map>` through the set's mesh map slots.
pub fn mesh_map_alias<'a>(url: &'a str, maps: &'a [MeshMapRef]) -> MeshMapAlias<'a> {
    let Some(name) = url.strip_prefix(ALIAS_SCHEME) else { return MeshMapAlias::NotAlias };
    // File-format data: the slot names of `additionalMaps`, by usage (`normalMapBitmap` for the normal map).
    let usage = match name {
        "ID" => Some(0),
        "AmbientOcclusion" => Some(1),
        "Curvature" => Some(2),
        "NormalWorldSpace" => Some(3),
        "Position" => Some(4),
        "Thickness" => Some(5),
        "Normal" => None,
        _ => return MeshMapAlias::Unknown,
    };
    match maps.iter().find(|m| m.usage == usage) {
        Some(m) if m.url.starts_with(ALIAS_SCHEME) => MeshMapAlias::Unassigned(name),
        Some(m) => MeshMapAlias::Assigned(&m.url),
        // A set that lists no mesh map slot at all has no mesh maps: what reads one reads an empty slot. Measured on a
        // format 81 set with `additionalMaps` empty: its light generators come out in the original's result as they do
        // fed white, not as fed black (nothing lit) or an upward world normal (partly dimmed).
        None if usage.is_some() && maps.iter().all(|m| m.usage.is_none()) => MeshMapAlias::Unassigned(name),
        None => MeshMapAlias::Unknown,
    }
}

/// `/resources/<id>`, possibly with an extension the file appended.
pub fn resource_dataset(project: &ProjectFile, id: &str) -> Result<String, PartError> {
    let exact = format!("{}/{id}", paths::RESOURCES);
    let layout = project.layout();
    if layout.dataset(&exact).is_some() {
        return Ok(exact);
    }
    let prefix = format!("{exact}.");
    layout
        .datasets_under(paths::RESOURCES)
        .find(|d| d.path.starts_with(&prefix))
        .map(|d| d.path.to_string())
        .ok_or_else(|| PartError::Missing(format!("resource {id}")))
}

/// The images of resource `/resources/<id>` by UV tile (UDIM number; tiles outside the UDIM range left out) when it holds
/// one per tile; `None` for a plain image.
pub fn tile_images(project: &ProjectFile, id: &str) -> Result<Option<Vec<(u32, String)>>, PartError> {
    let data = project.read(&resource_dataset(project, id)?)?;
    if !is_tile_list(&data) {
        return Ok(None);
    }
    let by_tile = |t: TileImageRef| Some((udim_at(t.indices.map(|i| i as f32 + 0.5))?, t.resource));
    Ok(Some(tile_images::parse(&data)?.into_iter().filter_map(by_tile).collect()))
}

/// Reads and decodes the image resource `/resources/<id>`.
pub fn read_image(project: &ProjectFile, id: &str) -> Result<ResourceImage, PartError> {
    let dataset = resource_dataset(project, id)?;
    let data = project.read(&dataset)?;
    let res = ImageResource::parse(&data)?;
    let format = SourceFormat::from_image(&res.format).ok_or_else(|| PartError::UnknownFormat(res.format.name().to_string()))?;
    let pixels = res.decompress_padded()?;
    let float = matches!(format, SourceFormat::Rgba16F | SourceFormat::Rgba32F);
    Ok(ResourceImage { image: Rgba::decode_resource(format, res.width, res.height, &pixels.bytes)?, float, missing_bytes: pixels.missing })
}

/// Reads and decodes one texture-cache entry (stored bottom row first, as textures are).
pub fn read_cache(project: &ProjectFile, entry: &CacheEntryRef) -> Result<CacheImage, PartError> {
    const HEADER_PREFIX: usize = 4096;

    // Reject unsupported pixel layouts and oversized dimensions before loading the payload.
    // A longer header can still be read by the complete parser.
    if let Ok(prefix) = project.read_prefix(&entry.path, HEADER_PREFIX)
        && let Ok(header) = CacheHeader::parse(&prefix)
    {
        cache_format(header.width, header.height, header.gl_internal_format, header.gl_format_name())?;
    }
    let data = project.read(&entry.path)?;
    let texture = CacheTexture::parse(&data)?;
    let format = cache_format(texture.width, texture.height, texture.gl_internal_format, texture.gl_format_name())?;
    let pixels = texture.decompress_padded()?;
    let image = Rgba::decode(format, RowOrder::BottomFirst, texture.width, texture.height, &pixels.bytes)?;
    Ok(CacheImage { bit: entry.channel_bit, image, srgb: format == SourceFormat::CacheSrgb8Alpha8, missing_bytes: pixels.missing })
}

fn cache_format(width: u32, height: u32, format: u32, name: &str) -> Result<SourceFormat, PartError> {
    let format = SourceFormat::from_gl(format).ok_or_else(|| PartError::UnknownFormat(name.to_string()))?;
    if width == 0 || height == 0 || width > MAX_SIDE || height > MAX_SIDE {
        return Err(ImageError(format!("image is {width}x{height}")).into());
    }
    Ok(format)
}

/// A resource of the imported project: its file bytes, and the image the compositor samples while it is held (see
/// [`ProjectImages::release`]).
type Resource = (Vec<u8>, Option<Arc<ImageRes>>);

/// The grey of a bitmap at most a side long, for a brush tip or a stencil: `(width, height, values)`.
pub type GreyImage = (u32, u32, Arc<[f32]>);

/// The project's images as the import uses them: each bitmap URL read once, and the resources the imported project
/// carries (by name, as files) with the decoded images the safety net composites with. The decoded images are held
/// until [`ProjectImages::release`] (after each texture set), and read from the file again when a later set uses them.
pub struct ProjectImages<'a> {
    /// `None` for a stack built without a file (tests): no bitmap can be read.
    project: Option<&'a ProjectFile>,
    /// By URL: the resource name, or why it cannot be read.
    loaded: Mutex<HashMap<String, Result<String, String>>>,
    /// By URL: the decoded images held (those the project's resources use are the same allocation).
    held: Mutex<HashMap<String, Arc<ImageRes>>>,
    /// By URL: the decoded images something else still holds ([`ProjectImages::peek`]).
    in_use: Mutex<HashMap<String, Weak<ImageRes>>>,
    /// By URL and longest side: the greys made ([`ProjectImages::grey`]); `None` for an empty bitmap.
    greys: Mutex<HashMap<(String, u32), Option<GreyImage>>>,
    out: Mutex<BTreeMap<String, Resource>>,
}

impl<'a> ProjectImages<'a> {
    pub fn new(project: &'a ProjectFile) -> Self {
        ProjectImages { project: Some(project), ..ProjectImages::none() }
    }

    /// Images of no file: every bitmap is missing.
    pub fn none() -> ProjectImages<'static> {
        ProjectImages {
            project: None,
            loaded: Mutex::default(),
            held: Mutex::default(),
            in_use: Mutex::default(),
            greys: Mutex::default(),
            out: Mutex::default(),
        }
    }

    /// The bitmap a `urlToBitmapRes` URL names, added to the project's resources: its name there; or why it cannot be
    /// read.
    pub fn load(&self, url: &str) -> Result<String, String> {
        let hit = self.loaded.lock().ok().and_then(|l| l.get(url).cloned());
        let name = match hit {
            Some(Err(why)) => return Err(why),
            Some(Ok(name)) => name,
            None => {
                let result = self.read(url);
                if let Ok(mut l) = self.loaded.lock() {
                    l.insert(url.to_string(), result.clone());
                }
                return result;
            }
        };
        // read before and let go since: read again (the same pixels)
        let image = self.held(url)?;
        if let Ok(mut out) = self.out.lock()
            && let Some(resource) = out.get_mut(&name)
        {
            resource.1.get_or_insert(image);
        }
        Ok(name)
    }

    /// The bitmap a `urlToBitmapRes` URL names, decoded once and held until [`ProjectImages::release`], but not added to
    /// the project's resources (an image a brush's graph reads: every brush of a kind reads the same one, once for each
    /// stamp); or why it cannot be read.
    pub fn held(&self, url: &str) -> Result<Arc<ImageRes>, String> {
        let image = self.peek(url)?;
        // another thread may have read it meanwhile: the one held first stays
        Ok(match self.held.lock() {
            Ok(mut h) => h.entry(url.to_string()).or_insert(image).clone(),
            Err(_) => image,
        })
    }

    /// The bitmap a `urlToBitmapRes` URL names, decoded but not added to the project's resources (an image a brush
    /// paints), and shared while anything holds it; or why it cannot be read.
    pub fn peek(&self, url: &str) -> Result<Arc<ImageRes>, String> {
        let around = || self.held.lock().ok()?.get(url).cloned().or_else(|| self.in_use.lock().ok()?.get(url)?.upgrade());
        if let Some(image) = around() {
            return Ok(image);
        }
        if let Some(Err(why)) = self.loaded.lock().ok().and_then(|l| l.get(url).cloned()) {
            return Err(why);
        }
        let (_, read) = self.decode(url)?;
        if let Some(image) = around() {
            return Ok(image);
        }
        let image = Arc::new(read.image.into_image_res(!read.float));
        if let Ok(mut used) = self.in_use.lock() {
            used.retain(|_, w| w.strong_count() > 0);
            used.insert(url.to_string(), Arc::downgrade(&image));
        }
        Ok(image)
    }

    /// The bitmap `url` names as `grey` makes it at most `max_side` a side long (`Ok(None)` when it is empty), made once
    /// and shared until [`ProjectImages::release`]; or why the bitmap cannot be read. The many paint effects through the
    /// same stencil would otherwise hold a copy each.
    pub fn grey(&self, url: &str, max_side: u32, grey: impl FnOnce(&ImageRes, u32) -> Option<GreyImage>) -> Result<Option<GreyImage>, String> {
        let key = (url.to_string(), max_side);
        if let Some(made) = self.greys.lock().ok().and_then(|g| g.get(&key).cloned()) {
            return Ok(made);
        }
        let made = grey(&*self.peek(url)?, max_side);
        Ok(match self.greys.lock() {
            Ok(mut g) => g.entry(key).or_insert(made).clone(),
            Err(_) => made,
        })
    }

    /// Lets go of the decoded images (a texture set is done); the resources' files stay, and a later set that uses an
    /// image reads it again.
    pub fn release(&self) {
        if let Ok(mut h) = self.held.lock() {
            h.clear();
        }
        if let Ok(mut g) = self.greys.lock() {
            g.clear();
        }
        if let Ok(mut out) = self.out.lock() {
            for resource in out.values_mut() {
                resource.1 = None;
            }
        }
    }

    /// The bitmap `url` names and its dataset id.
    fn decode(&self, url: &str) -> Result<(String, ResourceImage), String> {
        let (id, shelf) = match split_resource_url(url) {
            Some((_, id)) => (id, false),
            None => match shelf_version(url) {
                Some(id) => (id, true),
                None => return Err(format!("bitmap \"{}\" is a shelf resource, not stored in the file", url_name(url))),
            },
        };
        let Some(project) = self.project else { return Err(format!("bitmap \"{}\" is not available", url_name(url))) };
        let read = read_image(project, id).map_err(|e| match e {
            PartError::Missing(_) if shelf => format!("bitmap \"{}\" is a shelf resource, not stored in the file", url_name(url)),
            e => format!("bitmap \"{}\": {e}", url_name(url)),
        })?;
        if read.missing_bytes > 0 {
            return Err(format!("bitmap \"{}\": stored data {} bytes short", url_name(url), read.missing_bytes));
        }
        Ok((id.to_string(), read))
    }

    fn read(&self, url: &str) -> Result<String, String> {
        let (id, read) = self.decode(url)?;
        let name = resource_name(url_name(url), &id, read.float);
        let bytes = read.image.resource_bytes(!read.float).map_err(|e| format!("bitmap \"{}\": {e}", url_name(url)))?;
        let image = Arc::new(read.image.into_image_res(!read.float));
        let image = match self.held.lock() {
            Ok(mut h) => h.entry(url.to_string()).or_insert(image).clone(),
            Err(_) => image,
        };
        if let Ok(mut out) = self.out.lock() {
            out.insert(name.clone(), (bytes, Some(image)));
        }
        Ok(name)
    }

    /// The bytes of a resource the file carries (a font), by its URL.
    pub fn resource_file(&self, url: &str) -> Result<Vec<u8>, String> {
        // a shelf font the file embedded (`resource://starter_assets/<name>?version=<id>.ttf`) is under its version id
        let (id, shelf) = match split_resource_url(url) {
            Some((_, id)) => (id, false),
            None => match shelf_version(url) {
                Some(id) => (id, true),
                None => return Err(format!("resource \"{}\" is not stored in the file", url_name(url))),
            },
        };
        let Some(project) = self.project else { return Err(format!("resource \"{}\" is not available", url_name(url))) };
        let dataset = resource_dataset(project, id).map_err(|e| match e {
            PartError::Missing(_) if shelf => format!("resource \"{}\" is a shelf resource, not stored in the file", url_name(url)),
            e => format!("resource \"{}\": {e}", url_name(url)),
        })?;
        project.read(&dataset).map_err(|e| format!("resource \"{}\": {e}", url_name(url)))
    }

    /// An image the import draws itself (text), added to the project's resources once per `key` (named after `stem`);
    /// `draw` runs again when a later texture set uses it after [`ProjectImages::release`]. Or why it cannot be drawn.
    pub fn drawn(&self, key: &str, stem: &str, draw: impl FnOnce() -> Result<Rgba, String>) -> Result<String, String> {
        let key = format!("drawn:{key}");
        let hit = self.loaded.lock().ok().and_then(|l| l.get(&key).cloned());
        if let Some(Err(why)) = &hit {
            return Err(why.clone());
        }
        if let Some(Ok(name)) = &hit
            && self.held.lock().is_ok_and(|h| h.contains_key(&key))
        {
            return Ok(name.clone());
        }
        let image = match draw() {
            Ok(image) => image,
            Err(why) => {
                if let Ok(mut l) = self.loaded.lock() {
                    l.insert(key, Err(why.clone()));
                }
                return Err(why);
            }
        };
        let name = match hit {
            Some(Ok(name)) => name,
            _ => resource_name(stem, &format!("{:016x}", fnv1a(key.as_bytes())), false),
        };
        let bytes = match self.out.lock().ok().and_then(|mut out| out.remove(&name)) {
            Some((bytes, _)) => bytes,
            None => image.resource_bytes(true).map_err(|e| format!("text image: {e}"))?,
        };
        let image = Arc::new(image.into_image_res(true));
        if let Ok(mut out) = self.out.lock() {
            out.insert(name.clone(), (bytes, Some(image.clone())));
        }
        if let Ok(mut l) = self.loaded.lock() {
            l.insert(key.clone(), Ok(name.clone()));
        }
        if let Ok(mut h) = self.held.lock() {
            h.insert(key, image);
        }
        Ok(name)
    }

    /// The resources the imported project carries: name → file bytes.
    pub fn files(&self) -> BTreeMap<String, Vec<u8>> {
        self.out.lock().map(|o| o.iter().map(|(k, (b, _))| (k.clone(), b.clone())).collect()).unwrap_or_default()
    }

    /// The resources decoded and held (those the texture set being built uses), as the compositor samples them.
    pub fn store(&self) -> ImageStore {
        self.out.lock().map(|o| o.iter().filter_map(|(k, (_, r))| Some((k.clone(), r.clone()?))).collect()).unwrap_or_default()
    }
}

/// A stable 64-bit hash (FNV-1a) naming drawn images.
fn fnv1a(bytes: &[u8]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;
    bytes.iter().fold(OFFSET, |h, b| (h ^ u64::from(*b)).wrapping_mul(PRIME))
}

/// A resource name safe as a file name: `[A-Za-z0-9_.-]`, the bitmap's name and a short id, with the extension of the
/// file it is stored as.
pub fn resource_name(name: &str, id: &str, float: bool) -> String {
    let clean =
        |s: &str, n: usize| -> String { s.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') { c } else { '_' }).take(n).collect() };
    let stem = clean(name, 60);
    let id = clean(id.split('.').next().unwrap_or(id), 12);
    let ext = if float { "exr" } else { "png" };
    format!("{}_{id}.{ext}", if stem.is_empty() { "image" } else { &stem })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_embedded_urls_only() {
        assert_eq!(split_resource_url("/Curvature Map from Mesh Cup?version=81ae"), Some(("Curvature Map from Mesh Cup", "81ae")));
        assert_eq!(split_resource_url("resource://shelf/a?version=1.x"), None);
        assert_eq!(split_resource_url("resourcealias:Normal"), None);
        assert_eq!(split_resource_url("/x?version="), None);
        assert_eq!(shelf_version("resource://shelf/Cutlery1?version=c51e.image"), Some("c51e.image"));
        assert_eq!(shelf_version("resource://shelf/a"), None);
        assert_eq!(url_name("resource://shelf/dirt/dirt_a?version=1"), "dirt_a");
        assert_eq!(url_name("resourcealias:Curvature"), "Curvature");
    }

    #[test]
    fn an_image_is_held_once_and_its_grey_made_once() {
        let images = ProjectImages::none();
        let draw = || Ok(Rgba { width: 2, height: 1, px: vec![[0.5; 4]; 2] });
        let name = images.drawn("text", "Text", draw).unwrap();
        assert_eq!(images.drawn("text", "Text", || Err("drawn twice".into())).unwrap(), name);
        let held = images.held("drawn:text").unwrap();
        assert!(Arc::ptr_eq(&held, images.store().get(&name).unwrap()), "the resource is the image held, not a copy");

        let grey = |image: &ImageRes, side: u32| Some((side, image.height, Arc::from(vec![0.25f32])));
        let first = images.grey("drawn:text", 8, grey).unwrap().unwrap();
        let again = images.grey("drawn:text", 8, |_, _| None).unwrap().unwrap();
        assert!(Arc::ptr_eq(&first.2, &again.2));
        assert_eq!(images.grey("drawn:text", 4, grey).unwrap().unwrap().0, 4, "another side is another grey");
        assert!(images.grey("/missing?version=1", 8, grey).is_err());

        images.release();
        assert_eq!(Arc::strong_count(&held), 1, "let go of");
        let files = images.files();
        assert_eq!(images.drawn("text", "Text", draw).unwrap(), name);
        assert_eq!(images.files(), files, "drawn again for a later set, the same file");
        assert!(images.store().get(&name).is_some());
    }

    #[test]
    fn mesh_map_slots_resolve() {
        let maps = vec![MeshMapRef { usage: Some(1), url: "/AO?version=1".into() }, MeshMapRef { usage: Some(5), url: "resourcealias:Thickness".into() }];
        assert_eq!(mesh_map_alias("resourcealias:AmbientOcclusion", &maps), MeshMapAlias::Assigned("/AO?version=1"));
        assert_eq!(mesh_map_alias("resourcealias:Thickness", &maps), MeshMapAlias::Unassigned("Thickness"));
        assert_eq!(mesh_map_alias("resourcealias:Curvature", &maps), MeshMapAlias::Unknown);
        assert_eq!(mesh_map_alias("resourcealias:Nonsense", &maps), MeshMapAlias::Unknown);
        assert_eq!(mesh_map_alias("/a?version=2", &maps), MeshMapAlias::NotAlias);
        // a set without mesh map slots (only its normal map entry, empty) has every slot empty
        let none = vec![MeshMapRef { usage: None, url: String::new() }];
        assert_eq!(mesh_map_alias("resourcealias:NormalWorldSpace", &none), MeshMapAlias::Unassigned("NormalWorldSpace"));
        assert_eq!(mesh_map_alias("resourcealias:Position", &[]), MeshMapAlias::Unassigned("Position"));
        assert_eq!(mesh_map_alias("resourcealias:Nonsense", &none), MeshMapAlias::Unknown);
    }

    #[test]
    fn resource_names_are_file_safe() {
        assert_eq!(resource_name("My bitmap (2)", "81aeffffffffffffff.image", false), "My_bitmap__2__81aeffffffff.png");
        assert_eq!(resource_name("", "x", true), "image_x.exr");
    }
}
