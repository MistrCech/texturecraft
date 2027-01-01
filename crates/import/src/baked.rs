//! The mesh maps the file baked (ambient occlusion, curvature, normal, …) as TextureCraft's baked maps of a texture set.
//!
//! The document lists them per texture set (`additionalMaps` and `normalMapBitmap`, by resource URL, or
//! `resourcealias:<Map>` when nothing is assigned, which the original then ignores). Sets the document does not
//! describe fall back to resource names of the form `<Map> from Mesh <set>`. Baked normal maps are stored in the
//! project's normal map convention and become OpenGL here.

use std::collections::BTreeMap;
use std::sync::Arc;

use texturecraft_compose::{BakedMaps, Texels};
use texturecraft_core::{BakedMap, TextureSet};
use texturecraft_graph::tex::Tex;
use texturecraft_import_reader::decode::document::{BitmapRef, NormalMapSyscoord};
use texturecraft_import_reader::project::ProjectFile;

use crate::image::Rgba;
use crate::resources::{read_image, split_resource_url, tile_images};

/// File-format data: resource-name prefixes of baked maps, for sets the document does not describe.
const NAME_PREFIXES: &[(&str, Option<u64>)] = &[
    ("Normal Map from Mesh ", None),
    ("Color Map from Mesh ", Some(0)),
    ("Ambient Occlusion Map from Mesh ", Some(1)),
    ("Curvature Map from Mesh ", Some(2)),
    ("World Space Normals ", Some(3)),
    ("Position ", Some(4)),
    ("Thickness Map from Mesh ", Some(5)),
];

/// TextureCraft's map for a `DataAdditionalMap.usage` (`None` = the normal map); `None` for usages it has no map for.
pub fn baked_kind(usage: Option<u64>) -> Option<BakedMap> {
    Some(match usage {
        None => BakedMap::Normal,
        Some(0) => BakedMap::Id,
        Some(1) => BakedMap::AmbientOcclusion,
        Some(2) => BakedMap::Curvature,
        Some(3) => BakedMap::WorldNormal,
        Some(4) => BakedMap::Position,
        Some(5) => BakedMap::Thickness,
        Some(_) => return None,
    })
}

/// The map a resource name (or a URL without its leading slash) says it is.
pub fn baked_kind_of_name(name: &str) -> Option<BakedMap> {
    NAME_PREFIXES.iter().find(|(prefix, _)| name.starts_with(prefix)).and_then(|(_, usage)| baked_kind(*usage))
}

/// A baked map to read.
#[derive(Debug, Clone, PartialEq)]
pub struct BakedSource {
    /// `None` for a usage TextureCraft has no map for.
    pub kind: Option<BakedMap>,
    pub usage: Option<u64>,
    pub name: String,
    pub resource: String,
}

/// The baked maps of a set: from the document's references when it has any (empty slots skipped), else from resource
/// names.
pub fn sources(project: &ProjectFile, set_name: &str, refs: &[BitmapRef]) -> Vec<BakedSource> {
    if !refs.is_empty() {
        return refs
            .iter()
            .filter_map(|r| {
                let (name, id) = split_resource_url(&r.url)?;
                Some(BakedSource { kind: baked_kind(r.usage), usage: r.usage, name: name.to_string(), resource: id.to_string() })
            })
            .collect();
    }
    let Some(toc) = project.resource_toc().ok().flatten() else { return Vec::new() };
    toc.entries
        .iter()
        .filter_map(|e| {
            let usage = NAME_PREFIXES.iter().find(|(prefix, _)| e.name.strip_prefix(prefix) == Some(set_name))?.1;
            Some(BakedSource { kind: baked_kind(usage), usage, name: e.name.clone(), resource: e.version.clone()? })
        })
        .collect()
}

/// One map read and laid out as TextureCraft holds it at `size` (texels across and down; resampled bilinearly when the bake has another
/// size), the normal map in OpenGL convention. Returns the dense values and how many bytes the stored block was short.
pub fn read(
    project: &ProjectFile,
    source: &BakedSource,
    kind: BakedMap,
    size: (u32, u32),
    syscoord: Option<NormalMapSyscoord>,
) -> Result<(Vec<f32>, usize), String> {
    let read = read_image(project, &source.resource).map_err(|e| e.to_string())?;
    let flip_green = kind == BakedMap::Normal && syscoord == Some(NormalMapSyscoord::DirectX);
    Ok((dense(&read.image, kind, size, flip_green), read.missing_bytes))
}

/// A per-tile set's map laid out as the set's bake atlas (`layout`): the resource lists one image per UV tile, each
/// read at its tile's size as [`read`] reads one and laid over its whole block ([`lay_out_tiles`]). White (what a graph
/// reads where there is no map) on a tile without an image. Returns the values, how many bytes the stored blocks were
/// short, and those tiles.
pub fn read_tiles(
    project: &ProjectFile,
    source: &BakedSource,
    kind: BakedMap,
    layout: &TextureSet,
    syscoord: Option<NormalMapSyscoord>,
) -> Result<(Vec<f32>, usize, Vec<u32>), String> {
    let images = tile_images(project, &source.resource).map_err(|e| e.to_string())?.ok_or("one image for a set painted per UV tile")?;
    lay_out_tiles(layout, kind.components(), |udim, side| {
        let Some((_, resource)) = images.iter().find(|(tile, _)| *tile == udim) else { return Ok(None) };
        let tile = BakedSource { resource: resource.clone(), ..source.clone() };
        read(project, &tile, kind, (side, side), syscoord).map(Some).map_err(|e| format!("tile {udim}: {e}"))
    })
}

/// The bake atlas of `layout` from what `read` gives for each of its tiles at its side in texels: the values (`comps` a
/// texel) and the bytes they were short, `None` for a tile without an image. See [`read_tiles`].
///
/// Every tile fills its block, as the compositor reads a set's bakes ([`texturecraft_compose::BakedMaps`]: it takes a
/// texel of the working atlas, where a smaller tile has the corner of its block, to the bake's whole block). A tile
/// smaller than the block has each of its texels repeated over the block's texels it covers, so the compositor's
/// nearest read gives a texture of the tile's size the tile's own texels back, none of them mixed.
fn lay_out_tiles(
    layout: &TextureSet,
    comps: usize,
    mut read: impl FnMut(u32, u32) -> Result<Option<(Vec<f32>, usize)>, String>,
) -> Result<(Vec<f32>, usize, Vec<u32>), String> {
    let grid = layout.tile_grid().ok_or("the set has no UV tiles")?;
    if !crate::uv_tiles::fits(layout) {
        return Err("the set's UV tiles span too large an atlas".to_string());
    }
    let (width, block) = (layout.size().0 as usize, layout.block_resolution().max(1));
    let mut out = vec![1.0; width * layout.size().1 as usize * comps];
    let (mut short, mut without) = (0, Vec::new());
    for udim in &layout.uv_tiles {
        let Some((bx, by)) = grid.block(*udim) else { continue };
        let side = layout.tile_resolution(*udim).clamp(1, block);
        let Some((values, missing)) = read(*udim, side)? else {
            without.push(*udim);
            continue;
        };
        short += missing;
        let (left, top, side, block) = ((bx * block) as usize, (by * block) as usize, side as usize, block as usize);
        for y in 0..block {
            let (from, at) = ((y * side / block) * side * comps, ((top + y) * width + left) * comps);
            let (Some(texels), Some(row)) = (out.get_mut(at..at + block * comps), values.get(from..from + side * comps)) else { continue };
            if side == block {
                texels.copy_from_slice(row);
                continue;
            }
            for (x, texel) in texels.chunks_exact_mut(comps).enumerate() {
                if let Some(value) = row.get(x * side / block * comps..(x * side / block + 1) * comps) {
                    texel.copy_from_slice(value);
                }
            }
        }
    }
    if without.len() == layout.uv_tiles.len() {
        return Err("no image for any of the set's UV tiles".to_string());
    }
    Ok((out, short, without))
}

/// `image` as `kind.components()` floats per texel at `size` texels across and down. A bake of another size is resampled
/// bilinearly at texel centres, wrapping at the edges: the way the graph runtime samples an image of another size, and
/// so the way a graph reads a mesh map baked smaller or larger than its set (nearest sampling turned each texel of a
/// half-size bake into a 2×2 block, and graphs reading it, ambient-occlusion masks among them, steps off along edges).
pub fn dense(image: &Rgba, kind: BakedMap, size: (u32, u32), flip_green: bool) -> Vec<f32> {
    let comps = kind.components();
    let (w, h) = (size.0.max(1) as usize, size.1.max(1) as usize);
    let same = image.width as usize == w && image.height as usize == h;
    let resampled = (!same && image.width > 0 && image.height > 0).then(|| {
        let src = Tex { w: image.width as usize, h: image.height as usize, px: image.px.clone() };
        Tex::from_fn(w, h, |u, v| src.sample(u, v))
    });
    let mut out = Vec::with_capacity(w * h * comps);
    for y in 0..h {
        for x in 0..w {
            let p = match &resampled {
                Some(t) => t.px.get(y * w + x).copied().unwrap_or([0.0; 4]),
                None => image.get(x as u32, y as u32),
            };
            let p = p.map(|v| if v.is_finite() { v } else { 0.0 });
            if comps == 3 {
                out.extend([p[0], if flip_green { 1.0 - p[1] } else { p[1] }, p[2]]);
            } else {
                out.push(p[0]);
            }
        }
    }
    out
}

/// Collects a set's maps, `width` texels across.
pub fn maps(width: u32, maps: BTreeMap<BakedMap, Texels>) -> BakedMaps {
    BakedMaps { resolution: width, maps: maps.into_iter().map(|(k, v)| (k, Arc::new(v))).collect() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_per_tile_sets_map_is_laid_out_as_its_atlas() {
        let mut layout = TextureSet::new("", 0, 256);
        layout.uv_tiles = vec![1001, 1002, 1011];
        layout.tile_resolutions.insert(1002, 128);
        let (width, height) = layout.size();
        assert_eq!((width, height), (512, 512));
        // two values a texel: the tile's number, and the row it is in
        let read = |udim: u32, side: u32| {
            let texels = (0..side * side).flat_map(|i| [(udim - 1001) as f32 * 0.01, (i / side) as f32]).collect();
            Ok((udim != 1011).then_some((texels, 3)))
        };
        let (atlas, short, without) = lay_out_tiles(&layout, 2, read).unwrap();
        assert_eq!((atlas.len(), short, without), (512 * 512 * 2, 6, vec![1011]));
        let at = |x: usize, y: usize| [atlas[(y * 512 + x) * 2], atlas[(y * 512 + x) * 2 + 1]];
        // tile 1011 lies above 1001 and 1002 in UV space: they are the atlas's lower row
        assert_eq!([at(0, 256), at(255, 511)], [[0.0, 0.0], [0.0, 255.0]]);
        assert_eq!(
            [at(256, 256), at(257, 257), at(383, 383), at(511, 511)],
            [[0.01, 0.0], [0.01, 0.0], [0.01, 63.0], [0.01, 127.0]],
            "a smaller tile fills its block"
        );
        assert_eq!([at(300, 10), at(10, 10)], [[1.0; 2]; 2], "white where there is no image");
        assert!(lay_out_tiles(&layout, 1, |_, _| Ok(None)).is_err(), "no tile has an image");
        // the compositor reads the smaller tile's own rows back, one for each of its working texels
        let rows: Vec<f32> = atlas.as_chunks::<2>().0.iter().map(|texel| texel[1]).collect();
        let maps = maps(512, [(BakedMap::AmbientOcclusion, rows.into())].into());
        let scales = layout.block_scales();
        for row in [0, 1, 77, 127] {
            assert_eq!(maps.sample_working(BakedMap::AmbientOcclusion, 256 + row, 256 + row, (512, 512), &scales), Some([row as f32; 3]), "row {row}");
        }
        assert_eq!(maps.sample_working(BakedMap::AmbientOcclusion, 3, 256 + 200, (512, 512), &scales), Some([200.0; 3]));
        // no atlas past the limit is allocated
        let mut far = TextureSet::new("", 0, 8192);
        far.uv_tiles = vec![1001, 2000];
        assert!(lay_out_tiles(&far, 1, |_, _| Ok(None)).is_err());
    }

    #[test]
    fn usages_and_names_map_to_maps() {
        assert_eq!(baked_kind(None), Some(BakedMap::Normal));
        assert_eq!(baked_kind(Some(3)), Some(BakedMap::WorldNormal));
        assert_eq!(baked_kind(Some(9)), None);
        assert_eq!(baked_kind_of_name("Ambient Occlusion Map from Mesh Cup"), Some(BakedMap::AmbientOcclusion));
        assert_eq!(baked_kind_of_name("Something"), None);
    }

    #[test]
    fn maps_are_resampled_and_normals_flipped() {
        let img = Rgba { width: 2, height: 1, px: vec![[0.2, 0.3, 1.0, 1.0], [0.8, 0.9, 1.0, 1.0]] };
        let ao = dense(&img, BakedMap::AmbientOcclusion, (4, 4), false);
        assert_eq!(ao.len(), 16);
        // texel centres 1/8 and 3/8 of the way across: bilinear between the two texels, wrapping at the left edge
        assert!((ao[0] - 0.35).abs() < 1e-6 && (ao[1] - 0.35).abs() < 1e-6, "{ao:?}");
        assert!((ao[2] - 0.65).abs() < 1e-6 && (ao[3] - 0.65).abs() < 1e-6, "{ao:?}");
        let n = dense(&img, BakedMap::Normal, (2, 2), true);
        assert!((n[1] - 0.7).abs() < 1e-6, "green flipped: {n:?}");
        let m = maps(2, [(BakedMap::Normal, n.into())].into());
        assert_eq!(m.height(BakedMap::Normal), 2);
    }

    #[test]
    fn a_bake_of_the_set_size_is_copied() {
        let px: Vec<[f32; 4]> = (0..9).map(|i| [i as f32 / 8.0, 0.0, 0.0, 1.0]).collect();
        let img = Rgba { width: 3, height: 3, px: px.clone() };
        let ao = dense(&img, BakedMap::AmbientOcclusion, (3, 3), false);
        assert_eq!(ao, px.iter().map(|p| p[0]).collect::<Vec<_>>());
    }

    #[test]
    fn a_half_size_bake_is_smooth_not_blocky() {
        // a horizontal ramp baked at 8 texels, read by a 16-texel set: nearest sampling repeated every value twice
        let img = Rgba { width: 8, height: 8, px: (0..64).map(|i| [(i % 8) as f32 / 7.0, 0.0, 0.0, 1.0]).collect() };
        let ao = dense(&img, BakedMap::AmbientOcclusion, (16, 16), false);
        let row: Vec<f32> = ao[16 * 5..16 * 6].to_vec();
        for x in 1..14 {
            assert!(row[x + 1] > row[x], "strictly rising inside the ramp at {x}: {row:?}");
        }
        // between source texels 2 and 3 (values 2/7 and 3/7), a quarter and three quarters of the way
        assert!((row[5] - (2.25 / 7.0)).abs() < 1e-5 && (row[6] - (2.75 / 7.0)).abs() < 1e-5, "{row:?}");
    }

    #[test]
    fn a_double_size_bake_averages_texel_pairs() {
        let img = Rgba { width: 4, height: 4, px: (0..16).map(|i| [if i % 2 == 0 { 0.0 } else { 1.0 }, 0.0, 0.0, 1.0]).collect() };
        let ao = dense(&img, BakedMap::AmbientOcclusion, (2, 2), false);
        assert!(ao.iter().all(|v| (v - 0.5).abs() < 1e-6), "{ao:?}");
    }

    #[test]
    fn a_set_wider_than_tall_reads_a_map_of_its_shape() {
        let px: Vec<[f32; 4]> = (0..8).map(|i| [i as f32 / 8.0, 0.0, 0.0, 1.0]).collect();
        let img = Rgba { width: 4, height: 2, px: px.clone() };
        let ao = dense(&img, BakedMap::AmbientOcclusion, (4, 2), false);
        assert_eq!(ao, px.iter().map(|p| p[0]).collect::<Vec<_>>());
        assert_eq!(maps(4, [(BakedMap::AmbientOcclusion, ao.into())].into()).height(BakedMap::AmbientOcclusion), 2);
    }
}
