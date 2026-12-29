//! Texture sets the original paints per UV tile (one texture per tile) instead of once over UV 0..1.
//!
//! TextureCraft holds such a set as an atlas of its tiles ([`texturecraft_core::TextureSet::uv_tiles`]): the import lays
//! out the tiles the file lists ([`set_tiles`]) with their own resolutions, and assembles each channel's stored result
//! from the tiles' cache folders. The cache keeps one folder per tile under the set's folder, named by a hash of the
//! tile's indices ([`tile_folder`]); a folder of any other name is matched to a tile by what its
//! stored result covers ([`match_folders`]). A set that paints tile 1001 alone is a classic set (that tile is UV 0..1).

use std::collections::{BTreeMap, BTreeSet};

use texturecraft_core::{MIN_RESOLUTION, TextureSet, TileGrid, UDIM_RANGE, udim_at};
use texturecraft_geom::glam::Vec2;
use texturecraft_geom::{Mesh, NO_TRI, UvGBuffer};
use texturecraft_import_reader::model::ProjectTextureSet;
use texturecraft_import_reader::project::{CacheEntryRef, ProjectFile};

use crate::image::Rgba;
use crate::resources::{CacheImage, read_cache};

/// The UDIM numbers of the tiles mesh material `slot`'s UVs reach (by triangle centroid), ascending; tiles outside the
/// UDIM range are left out.
pub fn mesh_tiles(mesh: &Mesh, slot: usize) -> BTreeSet<u32> {
    mesh.uv_tiles(slot).into_iter().filter_map(|(c, r)| udim_at([c as f32 + 0.5, r as f32 + 0.5])).collect()
}

/// The tiles per-tile set `set` paints, ascending, with their own resolutions (texels a side, from the tiles whose size
/// is overridden): the set's active `uvTiles`, else the tiles `mesh_tiles` (the mesh's UVs reach). `None` for a classic
/// set and for one that paints tile 1001 alone.
pub fn set_tiles(set: &ProjectTextureSet, mesh_tiles: &BTreeSet<u32>) -> Option<(Vec<u32>, BTreeMap<u32, u32>)> {
    if !set.uses_uv_tiles {
        return None;
    }
    let mut own = BTreeMap::new();
    let mut tiles = BTreeSet::new();
    for tile in set.uv_tiles.iter().filter(|t| t.active) {
        let [u, v] = tile.indices;
        let (Ok(u), Ok(v)) = (u32::try_from(u), u32::try_from(v)) else { continue };
        let udim = 1001 + u.min(10) + 10 * v.min(100);
        if u > 9 || !UDIM_RANGE.contains(&udim) {
            continue;
        }
        tiles.insert(udim);
        if let Some([w, h]) = tile.resolution_log2.filter(|r| r.iter().all(|v| (0..=14).contains(v))) {
            own.insert(udim, 1u32 << w.max(h));
        }
    }
    if tiles.is_empty() {
        tiles = mesh_tiles.clone();
    }
    (tiles.iter().any(|t| *t != 1001)).then(|| (tiles.into_iter().collect(), own))
}

/// The report note of a per-tile set laid out as an atlas: its tiles, their sizes and how its stored result was found.
pub fn atlas_note(set: &TextureSet, folders: &[FolderMatch]) -> String {
    let (w, h) = set.size();
    let tiles: Vec<String> = set
        .uv_tiles
        .iter()
        .map(|t| match set.tile_resolutions.get(t) {
            Some(r) if *r != set.block_resolution() => format!("{t} at {r}"),
            _ => t.to_string(),
        })
        .collect();
    let mut note = format!("painted per UV tile: tiles {} as one atlas of {w}x{h}", tiles.join(", "));
    if !folders.is_empty() {
        let found: Vec<String> = folders
            .iter()
            .map(|f| match (f.udim, f.score) {
                (Some(t), Some(s)) => format!("{t} (coverage match {s:.2})"),
                (Some(t), None) => format!("{t} (by its folder name)"),
                (None, Some(s)) => format!("folder {} left out (best match {s:.2})", f.folder),
                (None, None) => format!("folder {} left out", f.folder),
            })
            .collect();
        note.push_str(&format!("; stored result per tile: {}", found.join(", ")));
    }
    note
}

/// The cache folder of UV tile 1001 (tile indices [0, 0]), the folder every set has, classic or per tile: its
/// [`tile_folder`].
pub const FIRST_TILE_FOLDER: &str = "3864292196";

/// The cache folder of UV tile `udim`: the tile's row hashed into its column with Boost's 64-bit `hash_combine` (found on
/// files holding tiles 1001 and 1002).
pub fn tile_folder(udim: u32) -> String {
    const MULTIPLIER: u64 = 0xc6a4_a793_5bd1_e995;
    const ADDEND: u64 = 0xe654_6b64;
    let index = udim.saturating_sub(1001);
    let (column, row) = (u64::from(index % 10), u64::from(index / 10));
    let mut k = row.wrapping_mul(MULTIPLIER);
    k ^= k >> 47;
    ((column ^ k.wrapping_mul(MULTIPLIER)).wrapping_mul(MULTIPLIER)).wrapping_add(ADDEND).to_string()
}

/// The entries of the one cache tile folder used, and the number of tile folders left out: tile 1001's folder, the one
/// a texture over UV 0..1 shows; without it the folder with the most entries (the first by name on a tie).
pub fn one_tile<'a>(entries: Vec<&'a CacheEntryRef>) -> (Vec<&'a CacheEntryRef>, usize) {
    let mut by_tile: BTreeMap<Option<&str>, Vec<&'a CacheEntryRef>> = BTreeMap::new();
    for e in entries {
        by_tile.entry(e.tile.as_deref()).or_default().push(e);
    }
    let others = by_tile.len().saturating_sub(1);
    if let Some(first) = by_tile.remove(&Some(FIRST_TILE_FOLDER)) {
        return (first, others);
    }
    let mut best: Option<Vec<&'a CacheEntryRef>> = None;
    for list in by_tile.into_values() {
        if best.as_ref().is_none_or(|b| list.len() > b.len()) {
            best = Some(list);
        }
    }
    (best.unwrap_or_default(), others)
}

/// The report note for cache tile folders left out by [`one_tile`].
pub fn other_tiles_note(others: usize) -> String {
    format!("stored results for {} UV tiles; one is used (the one with most channels) and {others} left out", others + 1)
}

/// Texels a side each tile's coverage is compared at by [`match_folders`].
pub const MATCH_SIDE: u32 = 64;

/// The least coverage match (intersection over union) for a cache folder to be taken as a tile's.
pub const MIN_MATCH: f32 = 0.5;

/// Which mesh triangles of material `slot` cover each tile of `grid`, [`MATCH_SIDE`] texels a side (rows top first), by
/// UDIM number.
pub fn tile_masks(mesh: &Mesh, slot: usize, grid: &TileGrid) -> BTreeMap<u32, Vec<bool>> {
    let mut atlas = mesh.clone();
    if atlas.map_material_uvs_with(slot, |_, uv| Vec2::from(grid.to_atlas(uv.to_array()))).is_err() {
        return BTreeMap::new();
    }
    let n = MATCH_SIDE;
    let Ok(gbuf) = UvGBuffer::new(&atlas, slot, n * grid.cols, n * grid.rows) else { return BTreeMap::new() };
    let mut masks = BTreeMap::new();
    for by in 0..grid.rows {
        for bx in 0..grid.cols {
            let mask = (0..n * n)
                .map(|i| {
                    let (x, y) = (bx * n + i % n, by * n + i / n);
                    gbuf.tri.get((y * gbuf.width + x) as usize).is_some_and(|t| *t != NO_TRI)
                })
                .collect();
            masks.insert(grid.udim(bx, by), mask);
        }
    }
    masks
}

/// Intersection over union of two masks (0 when both are empty).
fn overlap(a: &[bool], b: &[bool]) -> f32 {
    let (mut both, mut either) = (0usize, 0usize);
    for (x, y) in a.iter().zip(b) {
        both += usize::from(*x && *y);
        either += usize::from(*x || *y);
    }
    if either == 0 { 0.0 } else { both as f32 / either as f32 }
}

/// A cache tile folder and the UV tile found to hold it.
#[derive(Debug, Clone, PartialEq)]
pub struct FolderMatch {
    pub folder: String,
    /// The tile it holds (`None`: left out).
    pub udim: Option<u32>,
    /// Its coverage match with that tile (or with its best tile when left out); `None` for a folder known by its name
    /// and for one whose coverage could not be read.
    pub score: Option<f32>,
}

/// Which UV tile of `masks` (the mesh's coverage of each tile, see [`tile_masks`]) each cache folder holds: by its name
/// ([`tile_folder`]), one of another name by how well their stored result's coverage (`coverage`, at [`MATCH_SIDE`] square)
/// matches each tile's, best pairs first; a folder matching no free tile by [`MIN_MATCH`] is left out.
pub fn match_folders(folders: &[String], masks: &BTreeMap<u32, Vec<bool>>, coverage: impl Fn(&str) -> Option<Vec<bool>>) -> Vec<FolderMatch> {
    let mut out: Vec<FolderMatch> = folders.iter().map(|f| FolderMatch { folder: f.clone(), udim: None, score: None }).collect();
    let mut free: BTreeSet<u32> = masks.keys().copied().collect();
    for udim in masks.keys() {
        let name = tile_folder(*udim);
        if let Some(named) = out.iter_mut().find(|f| f.folder == name) {
            free.remove(udim);
            named.udim = Some(*udim);
        }
    }
    let mut pairs = Vec::new();
    for (i, f) in out.iter_mut().enumerate().filter(|(_, f)| f.udim.is_none()) {
        let Some(cover) = coverage(&f.folder) else { continue };
        for (udim, mask) in masks.iter().filter(|(t, _)| free.contains(t)) {
            let s = overlap(&cover, mask);
            f.score = Some(f.score.map_or(s, |b: f32| b.max(s)));
            pairs.push((s, i, *udim));
        }
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (s, i, udim) in pairs {
        if s < MIN_MATCH || !free.contains(&udim) || out.get(i).is_none_or(|f| f.udim.is_some()) {
            continue;
        }
        free.remove(&udim);
        if let Some(f) = out.get_mut(i) {
            (f.udim, f.score) = (Some(udim), Some(s));
        }
    }
    out
}

/// The atlas layout of a per-tile set: `tiles` on a set of `resolution` with their `own` sizes (see [`set_tiles`]). A
/// tile's own size scales with the set when the set's `recorded` size was capped, within the resolution limits and
/// `cap`.
pub fn layout(slot: usize, resolution: u32, recorded: Option<u32>, cap: u32, tiles: Vec<u32>, own: BTreeMap<u32, u32>) -> TextureSet {
    let mut layout = TextureSet::new(String::new(), slot, resolution);
    layout.uv_tiles = tiles;
    for (udim, side) in own {
        let side = match recorded {
            Some(r) if r != resolution => ((u64::from(side) * u64::from(resolution)) / u64::from(r.max(1))) as u32,
            _ => side,
        };
        let side = side.clamp(MIN_RESOLUTION, cap.max(MIN_RESOLUTION));
        if side != resolution {
            layout.tile_resolutions.insert(udim, side);
        }
    }
    layout
}

/// Each channel bit's cache entries by UV tile (UDIM number).
pub type TileEntries<'a> = BTreeMap<u64, Vec<(u32, &'a CacheEntryRef)>>;

/// A per-tile set's stored result in the cache `entries` of its folder: each channel bit's entries by UV tile, and
/// which tile each tile folder holds ([`match_folders`], against the coverage of `mesh` material `slot` in `layout`'s
/// tiles; a folder's coverage is its first channel's).
pub fn tile_entries<'a>(
    file: &ProjectFile,
    mesh: &Mesh,
    slot: usize,
    layout: &TextureSet,
    entries: Vec<&'a CacheEntryRef>,
) -> (TileEntries<'a>, Vec<FolderMatch>) {
    let folders = by_folder(entries);
    let Some(grid) = layout.tile_grid() else { return (BTreeMap::new(), Vec::new()) };
    let mut masks = tile_masks(mesh, slot, &grid);
    masks.retain(|udim, _| layout.uv_tiles.contains(udim));
    let coverage = |tile: &str| {
        let first = folders.get(tile)?.iter().min_by_key(|e| e.channel_bit)?;
        let image = crate::import::resample(&read_cache(file, first).ok()?.image, MATCH_SIDE);
        Some(image.px.iter().map(|p| p[3] > 0.5).collect::<Vec<bool>>())
    };
    let names: Vec<String> = folders.keys().cloned().collect();
    let matches = match_folders(&names, &masks, coverage);
    let mut by_bit: TileEntries<'a> = BTreeMap::new();
    for m in &matches {
        let Some(udim) = m.udim else { continue };
        for e in folders.get(&m.folder).into_iter().flatten() {
            by_bit.entry(e.channel_bit).or_default().push((udim, *e));
        }
    }
    (by_bit, matches)
}

/// A per-tile set's stored channel as its atlas: each tile's image at the tile's size in the corner of its block, the
/// rest uncovered (`None` without tiles).
pub fn atlas_image(set: &TextureSet, tiles: impl Iterator<Item = (u32, CacheImage)>) -> Option<CacheImage> {
    let grid = set.tile_grid()?;
    let (w, h) = set.size();
    let block = set.block_resolution().max(1);
    let mut out: Option<CacheImage> = None;
    for (udim, tile) in tiles {
        let Some((bx, by)) = grid.block(udim) else { continue };
        let side = set.tile_resolution(udim).clamp(1, block);
        let tile = crate::import::resized_cache_image(tile, (side, side));
        let atlas = out.get_or_insert_with(|| CacheImage { bit: tile.bit, image: Rgba::solid(w, h, [0.0; 4]), srgb: tile.srgb, missing_bytes: 0 });
        atlas.missing_bytes += tile.missing_bytes;
        let (x0, y0) = ((bx * block) as usize, (by * block) as usize);
        for (y, row) in tile.image.px.chunks_exact(side as usize).enumerate() {
            let at = (y0 + y) * w as usize + x0;
            if let Some(dst) = atlas.image.px.get_mut(at..at + row.len()) {
                dst.copy_from_slice(row);
            }
        }
    }
    out
}

/// The cache entries of a per-tile set grouped by tile folder.
pub fn by_folder<'a>(entries: Vec<&'a CacheEntryRef>) -> BTreeMap<String, Vec<&'a CacheEntryRef>> {
    let mut folders: BTreeMap<String, Vec<&'a CacheEntryRef>> = BTreeMap::new();
    for e in entries {
        folders.entry(e.tile.clone().unwrap_or_default()).or_default().push(e);
    }
    folders
}

#[cfg(test)]
mod tests {
    use super::*;
    use texturecraft_import_reader::model::UvTile;

    fn entry(tile: Option<&str>, bit: u64) -> CacheEntryRef {
        CacheEntryRef { path: format!("/c/s/{tile:?}/{bit}"), set: "s".into(), tile: tile.map(str::to_string), channel_bit: bit, len: 1 }
    }

    fn set(uses: bool, tiles: &[([i32; 2], Option<i32>, bool)]) -> ProjectTextureSet {
        ProjectTextureSet {
            uid: None,
            material_uid: None,
            name: "S".into(),
            resolution_log2: None,
            channels: Vec::new(),
            shader_model: None,
            layers: Vec::new(),
            mesh_maps: Vec::new(),
            uses_uv_tiles: uses,
            uv_tiles: tiles.iter().map(|&(indices, own, active)| UvTile { indices, resolution_log2: own.map(|r| [r, r]), active }).collect(),
            padding_mode: None,
            unhandled: Vec::new(),
        }
    }

    #[test]
    fn one_cache_tile_is_read_per_set() {
        let a = [entry(Some("7"), 1), entry(Some("7"), 2), entry(Some("3"), 1)];
        let (kept, others) = one_tile(a.iter().collect());
        assert_eq!((kept.len(), others), (2, 1));
        assert!(kept.iter().all(|e| e.tile.as_deref() == Some("7")));
        // a tie keeps the first folder by name; a classic set keeps everything
        let b = [entry(Some("9"), 1), entry(Some("4"), 2)];
        let (kept, others) = one_tile(b.iter().collect());
        assert_eq!((kept[0].tile.as_deref(), others), (Some("4"), 1));
        // tile 1001's folder wins over a fuller one: a texture over UV 0..1 shows that tile
        let d = [entry(Some("14313749770897085689"), 1), entry(Some("14313749770897085689"), 2), entry(Some(FIRST_TILE_FOLDER), 1)];
        let (kept, others) = one_tile(d.iter().collect());
        assert_eq!((kept.len(), kept[0].tile.as_deref(), others), (1, Some(FIRST_TILE_FOLDER), 1));
        let c = [entry(None, 1), entry(None, 2)];
        assert_eq!(one_tile(c.iter().collect()).0.len(), 2);
        let (none, others) = one_tile(Vec::new());
        assert!(none.is_empty() && others == 0);
        assert!(other_tiles_note(2).contains("3 UV tiles"));
    }

    #[test]
    fn per_tile_sets_lay_out_their_listed_tiles_with_their_own_sizes() {
        let mesh = texturecraft_geom::primitives::udim_plane().unwrap();
        let reached = mesh_tiles(&mesh, 0);
        assert_eq!(reached.iter().copied().collect::<Vec<_>>(), [1001, 1002]);
        assert_eq!(set_tiles(&set(false, &[([1, 0], None, true)]), &reached), None, "a classic set");
        let (tiles, own) = set_tiles(&set(true, &[([0, 0], None, true), ([1, 0], Some(11), true), ([2, 1], None, false)]), &reached).unwrap();
        assert_eq!((tiles, own.into_iter().collect::<Vec<_>>()), (vec![1001, 1002], vec![(1002, 2048)]), "inactive tiles left out");
        assert_eq!(set_tiles(&set(true, &[([0, 0], None, true)]), &reached), None, "tile 1001 alone is UV 0..1");
        assert_eq!(set_tiles(&set(true, &[]), &reached).map(|t| t.0), Some(vec![1001, 1002]), "no list: the mesh's tiles");
        assert_eq!(set_tiles(&set(true, &[([10, 0], None, true), ([0, -1], None, true)]), &BTreeSet::from([1001])), None, "out of range");
        let classic = texturecraft_geom::primitives::plane(1.0, 1);
        assert_eq!(mesh_tiles(&classic, 0).into_iter().collect::<Vec<_>>(), [1001]);
    }

    #[test]
    fn cache_folders_go_to_the_tiles_their_coverage_matches() {
        let mesh = texturecraft_geom::primitives::udim_plane().unwrap();
        let grid = TileGrid::of(&[1001, 1002]).unwrap();
        let masks = tile_masks(&mesh, 0, &grid);
        assert_eq!(masks.keys().copied().collect::<Vec<_>>(), [1001, 1002]);
        assert!(masks.values().all(|m| m.iter().all(|c| *c)), "each plane covers its whole tile");
        // a third tile the mesh does not reach: a folder covering everything matches 1002, not it
        let mut three = masks.clone();
        three.insert(1003, vec![false; (MATCH_SIDE * MATCH_SIDE) as usize]);
        assert_eq!([1001, 1002].map(tile_folder), [FIRST_TILE_FOLDER, "14313749770897085689"]);
        let named = match_folders(&[tile_folder(1002), "7".to_string()], &masks, |_| None);
        assert_eq!(named.iter().map(|m| (m.udim, m.score)).collect::<Vec<_>>(), [(Some(1002), None), (None, None)], "by its name alone");
        let folders = ["5".to_string(), FIRST_TILE_FOLDER.to_string(), "7".to_string()];
        let full = vec![true; (MATCH_SIDE * MATCH_SIDE) as usize];
        let matched = match_folders(&folders, &three, |f| (f != "7").then(|| full.clone()));
        let got: Vec<_> = matched.iter().map(|m| (m.folder.as_str(), m.udim, m.score)).collect();
        assert_eq!(got, [("5", Some(1002), Some(1.0)), (FIRST_TILE_FOLDER, Some(1001), None), ("7", None, None)]);
        // a folder covering what no free tile covers is left out with its best match
        let half: Vec<bool> = (0..MATCH_SIDE * MATCH_SIDE).map(|i| i % 4 == 0).collect();
        let left = match_folders(&folders[..1], &masks, |_| Some(half.clone()));
        assert_eq!((left[0].udim, left[0].score), (None, Some(0.25)));
        let mut layout = TextureSet::new("", 0, 4096);
        layout.uv_tiles = vec![1001, 1002];
        layout.tile_resolutions.insert(1002, 2048);
        let note = atlas_note(&layout, &matched);
        assert!(note.contains("tiles 1001, 1002 at 2048 as one atlas of 8192x4096") && note.contains("1002 (coverage match 1.00)"), "{note}");
        assert!(note.contains("1001 (by its folder name)") && note.contains("folder 7 left out"), "{note}");
    }
}
