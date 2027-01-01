//! The original's stored results, per texture set and channel, read for comparing (`import.verify`): the texture
//! cache the original keeps of every set's final channels, bound to texture sets exactly as the import binds them, so
//! a set of the imported project finds its stored result by name.
//!
//! [`StoredChannel::final_look`] gives a stored texel as the original shows it (its value over the channel's uncovered
//! default) in the stored encoding, and [`StoredChannel::encode`] puts TextureCraft's value in the same encoding: the
//! same comparison as the import's safety net ([`crate::safety_net::score`]).

use std::collections::BTreeSet;

use texturecraft_core::{Channel, MAX_RESOLUTION, MIN_RESOLUTION, TextureSet};
use texturecraft_import_reader::decode::assbin::{AssbinGeometry, AssbinScene};
use texturecraft_import_reader::project::{ProjectFile, paths};
use texturecraft_texel::linear_to_srgb;

use crate::ImportError;
use crate::channels::{self, uncovered_default};
use crate::resources::{CacheImage, read_cache};
use crate::sets::SetBinding;
use crate::uv_tiles;

/// One channel's stored result.
pub struct StoredChannel {
    pub channel: Channel,
    /// The original's name for the channel.
    pub label: String,
    pub image: CacheImage,
    /// What the original shows where the stored result is uncovered (as TextureCraft holds it).
    pub default: [f32; 3],
}

/// One texture set's stored results.
pub struct StoredSet {
    /// The set's name, as the import names the texture set.
    pub name: String,
    pub channels: Vec<StoredChannel>,
    /// Channels whose stored result could not be read whole, each with why (a per-tile set's: the UV tiles that could
    /// not): they are not among `channels`, and nothing they hold is compared.
    pub unreadable: Vec<(Channel, String)>,
    /// How a per-tile set's channels are laid out (the atlas of its UV tiles at the sizes the file records); `None` for
    /// a set painted once over UV 0..1.
    pub layout: Option<TextureSet>,
    /// Channels left out (no TextureCraft channel).
    pub notes: Vec<String>,
}

/// Every texture set of a file that has stored results.
pub struct StoredResults {
    pub sets: Vec<StoredSet>,
    /// Texture sets without a stored result and other file-wide notes.
    pub notes: Vec<String>,
}

impl StoredResults {
    pub fn set(&self, name: &str) -> Option<&StoredSet> {
        self.sets.iter().find(|s| s.name == name)
    }

    pub fn set_mut(&mut self, name: &str) -> Option<&mut StoredSet> {
        self.sets.iter_mut().find(|s| s.name == name)
    }
}

/// Reads the stored results of the project file `bytes`.
pub fn read_bytes(bytes: Vec<u8>) -> Result<StoredResults, ImportError> {
    read(&ProjectFile::from_bytes(bytes)?)
}

/// Reads the stored results of the project file at `path` (read lazily).
#[cfg(not(target_arch = "wasm32"))]
pub fn read_path(path: &std::path::Path) -> Result<StoredResults, ImportError> {
    read(&ProjectFile::open(path)?)
}

/// Reads the stored results of `file`, set by set as the import binds them.
pub fn read(file: &ProjectFile) -> Result<StoredResults, ImportError> {
    let scene = file.read(paths::SCENE)?;
    let decode = |source| ImportError::Decode { part: "mesh", source };
    let materials = AssbinScene::parse(&scene).map_err(decode)?.materials;
    let records = file.document_materials().unwrap_or_default();
    let entries = file.cache_entries();
    let cache_sets: BTreeSet<String> = entries.iter().map(|e| e.set.clone()).collect();
    let binding = SetBinding::bind(&materials, &records, &cache_sets);
    // the stack's shader model decides one default (base colour); without the layer document the older one applies
    let model = file.model().ok().map(|(document, _)| document);
    let mut out = StoredResults { sets: Vec::new(), notes: Vec::new() };
    // the mesh, with its slots merged as the import merges them, once a per-tile set needs it
    let mut mesh: Option<texturecraft_geom::Mesh> = None;
    for source in &binding.sets {
        let name = source.record.name.clone();
        let Some(folder) = &source.cache_set else {
            out.notes.push(format!("texture set \"{name}\": no stored result (the original never rendered it)"));
            continue;
        };
        let shader_model = source.record.scene_uid.filter(|_| source.in_document).and_then(|uid| model.as_ref()?.texture_set(uid)).and_then(|s| s.shader_model);
        let mut set = StoredSet { name, channels: Vec::new(), unreadable: Vec::new(), layout: None, notes: Vec::new() };
        let project_set = source.record.scene_uid.filter(|_| source.in_document).and_then(|uid| model.as_ref()?.texture_set(uid));
        if let Some(per_tile) = project_set.filter(|s| s.uses_uv_tiles) {
            if mesh.is_none() {
                let geometry = AssbinGeometry::parse(&scene).map_err(decode)?;
                let mut m = crate::mesh::mesh_of(&geometry).map_err(ImportError::Invalid)?;
                for s in &binding.sets {
                    crate::mesh::merge_slots(&mut m, s.slot, &s.merged_slots);
                }
                mesh = Some(m);
            }
            let m = mesh.as_ref().ok_or_else(|| ImportError::Invalid("no mesh".into()))?;
            if let Some((tiles, own)) = uv_tiles::set_tiles(per_tile, &uv_tiles::mesh_tiles(m, source.slot)) {
                // at the size the import gives it without a cap
                let recorded = crate::import::recorded_resolution(&source.record);
                let resolution = recorded.unwrap_or(crate::import::FALLBACK_RESOLUTION).next_power_of_two().clamp(MIN_RESOLUTION, MAX_RESOLUTION);
                let layout = uv_tiles::layout(source.slot, resolution, recorded, MAX_RESOLUTION, tiles, own);
                let (by_bit, folders) = uv_tiles::tile_entries(file, m, source.slot, &layout, entries.iter().filter(|e| &e.set == folder).collect());
                set.notes.push(uv_tiles::atlas_note(&layout, &folders));
                set.notes.extend(uv_tiles::reduced_note(&layout, resolution));
                for (bit, tiles) in by_bit {
                    let label = channels::project_channel_name(bit);
                    let Some(channel) = channels::channel_for_bit(bit) else {
                        set.notes.push(format!("channel {label}: no matching channel in TextureCraft; not compared"));
                        continue;
                    };
                    // a channel short of a tile is not compared: its atlas is uncovered where the original stored a result
                    match uv_tiles::read_atlas(file, &layout, &tiles) {
                        (Some(image), unread) if unread.is_empty() => {
                            set.channels.push(StoredChannel { channel, label, image, default: uncovered_default(channel, shader_model) });
                        }
                        (Some(_), unread) => set.unreadable.push((channel, format!("unreadable stored result of {}", uv_tiles::unread_note(&unread)))),
                        (None, unread) if unread.is_empty() => set.unreadable.push((channel, "unreadable stored result".to_string())),
                        (None, unread) => set.unreadable.push((channel, format!("unreadable stored result ({})", uv_tiles::unread_note(&unread)))),
                    }
                }
                set.layout = Some(layout);
                out.sets.push(set);
                continue;
            }
        }
        let (mut mine, other_tiles) = crate::uv_tiles::one_tile(entries.iter().filter(|e| &e.set == folder).collect());
        if other_tiles > 0 {
            set.notes.push(crate::uv_tiles::other_tiles_note(other_tiles));
        }
        mine.sort_by_key(|e| e.channel_bit);
        for e in mine {
            let label = channels::project_channel_name(e.channel_bit);
            let Some(channel) = channels::channel_for_bit(e.channel_bit) else {
                set.notes.push(format!("channel {label}: no matching channel in TextureCraft; not compared"));
                continue;
            };
            match read_cache(file, e) {
                Ok(image) => set.channels.push(StoredChannel { channel, label, image, default: uncovered_default(channel, shader_model) }),
                Err(err) => set.unreadable.push((channel, format!("unreadable stored result ({err})"))),
            }
        }
        out.sets.push(set);
    }
    Ok(out)
}

impl StoredChannel {
    pub fn size(&self) -> (u32, u32) {
        (self.image.image.width, self.image.image.height)
    }

    /// The stored result at `width` x `height`, as the import resamples it for a set of that size (square, or an atlas
    /// of UV tiles).
    pub fn resampled(&mut self, width: u32, height: u32) {
        if self.size() != (width, height) {
            self.image.image = crate::import::resample_to(&self.image.image, width, height);
        }
    }

    /// The stored result of a per-tile set, laid out as `from` ([`StoredSet::layout`]), laid out as the set `to`: each
    /// UV tile's square at the size `to` gives that tile, where `to` has it ([`uv_tiles::relaid`]; the atlas resized
    /// as a whole lays a tile of another share of its block wrongly). False, with the result as it was, when it cannot
    /// be: it is not laid out as `from`, or `to` has no UV tiles.
    pub fn laid_out_as(&mut self, from: &TextureSet, to: &TextureSet) -> bool {
        if uv_tiles::same_layout(from, to) && self.size() == to.size() {
            return true;
        }
        match uv_tiles::relaid(&self.image.image, from, to) {
            Some(image) => {
                self.image.image = image;
                true
            }
            None => false,
        }
    }

    /// A TextureCraft value (colours linear) in the stored encoding: sRGB for channels stored sRGB.
    pub fn encode(&self, v: [f32; 3]) -> [f32; 3] {
        match self.image.srgb {
            true => v.map(|c| linear_to_srgb(c.clamp(0.0, 1.0))),
            false => v,
        }
    }

    /// The stored texel `(x, y)` as the original shows it, over the uncovered default, in the stored encoding.
    pub fn final_look(&self, x: u32, y: u32) -> [f32; 3] {
        let c = self.image.image.get(x, y);
        let a = if c[3].is_finite() { c[3].clamp(0.0, 1.0) } else { 0.0 };
        let d = self.default;
        self.encode([c[0] * a + (1.0 - a) * d[0], c[1] * a + (1.0 - a) * d[1], c[2] * a + (1.0 - a) * d[2]])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Rgba;

    fn stored(srgb: bool, v: [f32; 4], channel: Channel) -> StoredChannel {
        let image = CacheImage { bit: 0, image: Rgba::solid(4, 4, v), srgb, missing_bytes: 0 };
        StoredChannel { channel, label: "x".into(), image, default: uncovered_default(channel, None) }
    }

    #[test]
    fn uncovered_stored_texels_show_the_default_and_srgb_channels_compare_encoded() {
        let rough = stored(false, [0.8, 0.8, 0.8, 0.0], Channel::Roughness);
        assert_eq!(rough.final_look(0, 0), uncovered_default(Channel::Roughness, None));
        let half = stored(false, [0.8, 0.8, 0.8, 0.5], Channel::Metallic);
        assert!((half.final_look(1, 1)[0] - 0.4).abs() < 1e-6);
        let colour = stored(true, [0.25, 0.5, 1.0, 1.0], Channel::BaseColor);
        let look = colour.final_look(0, 0);
        assert!((look[0] - linear_to_srgb(0.25)).abs() < 1e-6 && (look[2] - 1.0).abs() < 1e-6);
        let clipped = colour.encode([2.0, -1.0, 0.0]);
        assert!((clipped[0] - 1.0).abs() < 1e-6 && clipped[1] == 0.0, "{clipped:?}");
        assert_eq!(rough.encode([2.0, -1.0, 0.0]), [2.0, -1.0, 0.0]);
    }

    #[test]
    fn resampling_follows_the_set_size() {
        let mut s = stored(false, [0.5, 0.5, 0.5, 1.0], Channel::Roughness);
        s.resampled(4, 4);
        assert_eq!(s.size(), (4, 4));
        s.resampled(2, 2);
        assert_eq!(s.size(), (2, 2));
        assert!((s.final_look(1, 1)[0] - 0.5).abs() < 1e-6);
        // an atlas of two UV tiles side by side
        s.resampled(4, 2);
        assert_eq!(s.size(), (4, 2));
        assert!((s.final_look(3, 1)[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn a_per_tile_result_follows_the_sets_tiles_not_the_atlas_size() {
        // stored in blocks of 512 with tile 1002 at 128; the set capped to blocks of 256, the tile still 128
        let from = uv_tiles::layout(0, 512, Some(512), 8192, vec![1001, 1002], [(1002, 128)].into());
        let to = uv_tiles::layout(0, 256, Some(512), 256, vec![1001, 1002], [(1002, 128)].into());
        let mut s = stored(false, [0.0; 4], Channel::Roughness);
        s.image.image = Rgba::solid(1024, 512, [0.0; 4]);
        for (x, y) in (0..128).flat_map(|y| (512..640).map(move |x| (x, y))) {
            s.image.image.px[(y * 1024 + x) as usize] = [0.5, 0.5, 0.5, 1.0];
        }
        assert!(s.laid_out_as(&from, &to));
        assert_eq!(s.size(), (512, 256));
        assert!((s.final_look(383, 127)[0] - 0.5).abs() < 1e-6 && (s.final_look(256, 0)[0] - 0.5).abs() < 1e-6, "the tile's whole square");
        assert_eq!(s.final_look(384, 0), uncovered_default(Channel::Roughness, None));
        assert!(s.laid_out_as(&to, &to) && s.size() == (512, 256), "already laid out so");
        assert!(!s.laid_out_as(&from, &to), "not laid out as the first layout any more");
        assert!(!s.laid_out_as(&to, &TextureSet::new("", 0, 256)), "a set without UV tiles");
    }

    #[test]
    fn a_file_that_is_not_a_project_is_an_error_not_a_crash() {
        assert!(read_bytes(vec![0; 64]).is_err());
        assert!(read_bytes(Vec::new()).is_err());
    }
}
