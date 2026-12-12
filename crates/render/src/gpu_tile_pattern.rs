//! Settings and authored images for the GPU Tile Generator. Placement and random draws
//! are constant per cell. The shader evaluates shapes and blends at each material texel.

use std::collections::BTreeMap;
use std::sync::{Arc, Weak};
use texturecraft_compose::{
    ImageRes, ImageStore, TileLayout,
    graphs::{Mip, MipPixels},
    prepare_tile_layout,
};
use texturecraft_core::{TileBlending, TileGenerator, TileShape};
use texturecraft_texel::{TILE, TileImage};

use crate::gpu_memory::upload_budget::UploadBudget;

pub(crate) const TILE_GENERATOR_OPCODE: u32 = 80;
const NO_IMAGE: u32 = u32::MAX;

// Keep uploads banded even for an image that fills an entire atlas slice
const IMAGE_ROWS: usize = 64;

mod atlas_mips;
mod image_region;
mod raw_plane;
mod rgba_encoding;
mod rgba_level;
mod rgba_region;
mod tile_image_atlas;
mod tile_pattern;
mod tile_patterns;

pub(crate) use atlas_mips::AtlasMips;
use image_region::ImageRegion;
pub(crate) use raw_plane::RawPlane;
use rgba_encoding::RgbaEncoding;
use rgba_level::RgbaLevel;
use rgba_region::RgbaRegion;
pub(crate) use tile_image_atlas::TileImageAtlas;
use tile_pattern::TilePattern;
pub(crate) use tile_patterns::TilePatterns;

#[derive(Clone, Copy)]
pub(crate) enum ColorImage<'a> {
    Authored(&'a Arc<ImageRes>),
    Cooked { key: &'a Arc<str>, name: &'a str, image: &'a TileImage, srgb: bool, levels: Option<&'a Arc<Vec<Mip>>> },
}

impl<'a> ColorImage<'a> {
    fn size(self) -> [u32; 2] {
        match self {
            Self::Authored(image) => [image.width, image.height],
            Self::Cooked { image, .. } => [image.width(), image.height()],
        }
        .map(|side| side.max(1))
    }

    pub(crate) fn srgb(self) -> bool {
        match self {
            Self::Authored(image) => image.srgb,
            Self::Cooked { srgb, .. } => srgb,
        }
    }

    /// The image and the requested halved levels, each with its own encoding
    fn parts(self, mips: AtlasMips, budget: Option<&UploadBudget>) -> Result<Vec<ColorPart<'a>>, String> {
        if let Some(budget) = budget {
            budget.check()?;
        }
        match self {
            Self::Authored(image) => std::iter::once((image.rgba.as_slice(), self.size()))
                .chain(levels_of(image, mips))
                .map(|(texels, size)| Ok((PartTexels::Rgba(texels), size, RgbaEncoding::for_texels(texels, budget)?)))
                .collect(),
            Self::Cooked { image, levels, .. } => {
                let encoding = if image.comps() == 1 { RgbaEncoding::Gray16 } else { RgbaEncoding::Shorts };
                let base = (PartTexels::Cooked(image), self.size(), encoding);

                Ok(std::iter::once(base)
                    .chain(levels.into_iter().flat_map(|levels| levels.iter()).map(|level| {
                        let (texels, encoding) = match level.pixels() {
                            MipPixels::Grey(texels) => (PartTexels::Gray(texels), RgbaEncoding::GrayFloat),
                            MipPixels::Rgba(texels) => (PartTexels::Rgba(texels), RgbaEncoding::Floats),
                        };
                        (texels, level.size(), encoding)
                    }))
                    .collect())
            }
        }
    }

    /// Retain the graph tiles and mip pixels while a background upload owns the sources.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn retain(self) -> OwnedColorImage {
        match self {
            Self::Authored(image) => OwnedColorImage::Authored(image.clone()),
            Self::Cooked { key, name, image, srgb, levels } => {
                OwnedColorImage::Cooked { key: key.clone(), name: name.to_owned(), image: image.clone(), srgb, levels: levels.cloned() }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) enum OwnedColorImage {
    Authored(Arc<ImageRes>),
    Cooked { key: Arc<str>, name: String, image: TileImage, srgb: bool, levels: Option<Arc<Vec<Mip>>> },
}

#[cfg(not(target_arch = "wasm32"))]
impl OwnedColorImage {
    pub(crate) fn borrow(&self) -> ColorImage<'_> {
        match self {
            Self::Authored(image) => ColorImage::Authored(image),
            Self::Cooked { key, name, image, srgb, levels } => ColorImage::Cooked { key, name, image, srgb: *srgb, levels: levels.as_ref() },
        }
    }
}

enum AtlasIdentity {
    Authored(Weak<ImageRes>),
    Cooked(Arc<str>, String),
}

impl AtlasIdentity {
    fn of(image: ColorImage<'_>) -> Self {
        match image {
            ColorImage::Authored(image) => Self::Authored(Arc::downgrade(image)),
            ColorImage::Cooked { key, name, .. } => Self::Cooked(key.clone(), name.to_owned()),
        }
    }

    fn matches(&self, image: ColorImage<'_>) -> bool {
        match (self, image) {
            (Self::Authored(old), ColorImage::Authored(new)) => old.ptr_eq(&Arc::downgrade(new)),
            (Self::Cooked(k, n), ColorImage::Cooked { key, name, .. }) => k == key && n == name,
            _ => false,
        }
    }

    fn is_live(&self) -> bool {
        match self {
            Self::Authored(image) => image.strong_count() != 0,
            // A cooked image can be evicted from host memory while its atlas is still useful.
            Self::Cooked(..) => true,
        }
    }
}

/// Upper bound on cell visits and periodic copies per sample in tile_generator.wgsl.
fn placement_work(layout: &TileLayout) -> u64 {
    let cells = |reach: f32, count: u32| ((reach * 2.0).ceil() + 2.0).min(count as f32) as u64;

    // The shader checks offsets −3 through 3 on each axis for a wrapped shape
    let copies = |radius: f32| ((radius * 2.0).floor() + 1.0).clamp(1.0, 7.0) as u64;
    let wrapped_copies = layout.placements.iter().flatten().map(|tile| copies(tile.radius.x) * copies(tile.radius.y)).max().unwrap_or(1);
    cells(layout.reach.x, layout.amount[0]) * cells(layout.reach.y, layout.amount[1]) * wrapped_copies
}

/// The texels, size and encoding of a colour image or one of its halved levels.
type ColorPart<'a> = (PartTexels<'a>, [u32; 2], RgbaEncoding);

/// The texels of one colour atlas entry: authored RGBA, or a cooked graph output's stored tiles
#[derive(Clone, Copy)]
enum PartTexels<'a> {
    Rgba(&'a [[f32; 4]]),
    Gray(&'a [f32]),
    Cooked(&'a TileImage),
}

impl PartTexels<'_> {
    fn pack_rows(self, encoding: RgbaEncoding, lane: usize, top: u32, rows: u32, width: u32, words: &mut Vec<u32>) {
        let width = width as usize;
        match self {
            Self::Rgba(texels) => {
                let first = top as usize * width;
                let end = first + rows as usize * width;
                words.extend((first..end).map(|index| encoding.word(texels.get(index).copied().unwrap_or_default(), lane)));
            }
            Self::Gray(texels) => {
                let first = top as usize * width;
                let end = first + rows as usize * width;
                words.extend(texels[first..end].iter().map(|value| value.to_bits()));
            }
            Self::Cooked(image) => {
                let side = TILE as usize;
                let components = image.comps();
                words.resize(rows as usize * width, 0);
                // A graph has 64×64 stored tiles. Read each tile once per band and
                // write directly to the upload rows, without expanding the image to floats.
                for (tx, left) in (0..width).step_by(side).enumerate() {
                    for (ty, output_top) in (top..top + rows).step_by(side).enumerate() {
                        let Some(tile) = image.tile(tx as u32, top / TILE + ty as u32) else { continue };
                        let row_count = (top + rows - output_top).min(TILE) as usize;
                        let row_width = side.min(width - left);
                        for r in 0..row_count {
                            let local = ((output_top % TILE) as usize + r) * side * components;
                            let at = ((output_top - top) as usize + r) * width + left;
                            let Some(source) = tile.get(local..local + row_width * components) else { continue };
                            let destination = &mut words[at..at + row_width];
                            if components == 1 {
                                destination.iter_mut().zip(source).for_each(|(dst, val)| *dst = u32::from(*val));
                            } else {
                                let offset = lane * 2;
                                destination.iter_mut().zip(source.chunks_exact(components)).for_each(|(dst, texel)| {
                                    let low = u32::from(texel.get(offset).copied().unwrap_or(0));
                                    let high = u32::from(texel.get(offset + 1).copied().unwrap_or(0));
                                    *dst = low | (high << 16);
                                });
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The halved levels `mips` asks for, as texels and size.
fn levels_of(image: &ImageRes, mips: AtlasMips) -> Vec<(&[[f32; 4]], [u32; 2])> {
    let chain = match mips {
        AtlasMips::None => &[][..],
        AtlasMips::Stored => image.mip_chain(),
        AtlasMips::LinearColor => image.linear_mip_chain(),
    };
    chain.iter().map(|level| (level.rgba.as_slice(), [level.width.max(1), level.height.max(1)])).collect()
}

fn arrange_images(images: &[[u32; 2]], side_limit: u32, layer_limit: u32, backend: wgpu::Backend) -> Result<([u32; 3], Vec<ImageRegion>), String> {
    let mut order: Vec<_> = images.iter().enumerate().map(|(i, &[w, h])| (i, w, h)).collect();
    order.sort_by_key(|&(_, _, height)| std::cmp::Reverse(height));
    let widest = order.iter().map(|&(_, width, _)| width).max().unwrap_or(1);
    let tallest = order.first().map_or(1, |&(_, _, height)| height);
    if widest.max(tallest) > side_limit {
        return Err("An authored image exceeds the GPU texture dimension limit.".into());
    }

    let area: u64 = order.iter().map(|&(_, width, height)| u64::from(width) * u64::from(height)).sum();
    let width = (area as f64).sqrt().ceil().min(f64::from(side_limit)) as u32;
    let width = width.max(widest);
    let (mut x, mut y, mut layer) = (0, 0, 0);
    let (mut used_w, mut used_h, mut row_height) = (1, 1, 0);
    let mut regions = vec![ImageRegion::default(); images.len()];
    for (index, w, h) in order {
        if x + w > width {
            x = 0;
            y += row_height;
            row_height = 0;
        }
        if y + h > side_limit {
            x = 0;
            y = 0;
            layer += 1;
            row_height = 0;
        }
        if layer >= layer_limit {
            return Err("The authored image atlas exceeds the GPU array limit.".into());
        }

        regions[index] = ImageRegion { origin: [x, y, layer], size: [w, h] };
        x += w;
        row_height = row_height.max(h);
        used_w = used_w.max(x);
        used_h = used_h.max(y + row_height);
    }
    let mut layers = layer + 1;

    // GL derives the array texture target from the allocated extent
    if backend == wgpu::Backend::Gl && (layers == 1 || (used_w == used_h && layers.is_multiple_of(6))) {
        layers += 1;
        if layers > layer_limit {
            return Err("The authored image atlas exceeds the GPU array limit.".into());
        }
    }
    Ok(([used_w, used_h, layers], regions))
}

fn atlas_texture(device: &wgpu::Device, width: u32, height: u32, layers: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tc_tile_images"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: layers },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two 8K images fill two array slices; only the device's slice count refuses a third
    #[test]
    fn image_atlas_holds_what_the_device_limits_allow() {
        let large = [8192; 2];

        let (extent, _) = arrange_images(&[large, large], 8192, 2, wgpu::Backend::Vulkan).unwrap();
        let error = arrange_images(&[large; 3], 8192, 2, wgpu::Backend::Vulkan).err();

        assert_eq!(extent, [8192, 8192, 2]);
        assert!(error.is_some_and(|error| error.contains("array limit")));
    }

    /// Without mips or raw planes the atlas words are exactly the old ones and the cache still
    /// matches; mip levels and raw planes add their words and invalidate the cache.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn atlas_mips_and_raw_planes_extend_the_old_layout() {
        let Some(gpu) = crate::gpu_composite::oracle::headless() else { return };
        let image = Arc::new(ImageRes::new(8, 4, (0..32).map(|i| [i as f32 / 31.0, 0.5, 0.25, 1.0]).collect(), true));
        let bytes = Arc::new(ImageRes::new(2, 2, vec![[1.0, 0.0, 0.0, 1.0]; 4], true));
        let plain = [(ColorImage::Authored(&image), AtlasMips::None), (ColorImage::Authored(&bytes), AtlasMips::None)];
        let atlas = TileImageAtlas::new((&gpu.device, &gpu.queue), &[], &plain, &[], None, None, false).unwrap();
        assert!(atlas.matches(&[], &plain, &[]));
        for (index, image) in [&image, &bytes].into_iter().enumerate() {
            let mut words = Vec::new();
            atlas.append_rgba(&mut words, index, true);
            let region = &atlas.color[index];
            let mut old = vec![image.width, image.height, region.encoding as u32 | (1 << 8)];
            old.extend(region.planes.iter().flat_map(|plane| plane.origin));
            assert_eq!(words, old, "image {index}");
        }

        let with_mips = [(ColorImage::Authored(&image), AtlasMips::LinearColor), (ColorImage::Authored(&bytes), AtlasMips::None)];
        assert!(!atlas.matches(&[], &with_mips, &[]));
        let plane = RawPlane { size: [3, 2], texels: Arc::new(vec![0.5, -1.0, f32::NEG_INFINITY, 2.0, 3.0, 4.0]), raster: None };
        let atlas = TileImageAtlas::new((&gpu.device, &gpu.queue), &[], &with_mips, std::slice::from_ref(&plane), None, None, false).unwrap();
        assert!(atlas.matches(&[], &with_mips, std::slice::from_ref(&plane)));
        assert!(!atlas.matches(&[], &with_mips, &[RawPlane { texels: Arc::new(plane.texels.to_vec()), ..plane.clone() }]));
        let mut words = Vec::new();
        atlas.append_rgba(&mut words, 0, true);

        assert_ne!(words[2] & (1 << 9), 0);
        let levels = image.linear_mip_chain();
        let planes = atlas.color[0].planes.len();

        assert_eq!(words[3 + planes * 3] as usize, levels.len());
        let first_level = words[4 + planes * 3] as usize;

        assert_eq!(words[first_level..first_level + 2], [levels[0].width, levels[0].height]);
        let mut raw = Vec::new();
        atlas.append_raw(&mut raw, 0);

        assert_eq!(raw[..2], [3, 2]);
    }

    #[test]
    fn gl_image_atlas_uses_a_2d_array_target() {
        let image = [4; 2];
        let (extent, _) = arrange_images(&[image], 4, 16, wgpu::Backend::Gl).unwrap();
        assert_eq!(extent, [4, 4, 2]);
        let (extent, _) = arrange_images(&[image; 6], 4, 16, wgpu::Backend::Gl).unwrap();
        assert_eq!(extent, [4, 4, 7]);
    }
}
