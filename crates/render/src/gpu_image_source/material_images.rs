use super::{
    Arc, AtlasMips, DECAL_ALPHA_LIST, Decal, DecalAlpha, DecalSource, FillGrids, FillSymmetry, ImageRes, ImageStore, ImageUse, Mesh, Projection, RawPlane,
    Sampling, TileImageAtlas, Vec3, decal_words, depth_grids, mesh_frame, missing_entry, unplaced_decal_words,
};
use super::{
    ColorImage, Cooked, Falloff, MaterialSource, PlacedProjection, TileImage, VolumeSource, WarpGrid, WarpSurface, append_warp, flat_regular_grid,
    moved_centre, normalized_hardness, volume_words, warp,
};

#[derive(Debug, Default)]
pub(crate) struct MaterialImages {
    /// Each registered image with what it is read for, or an imported graph's cooked output
    pub(super) sources: Vec<MaterialSource>,
    /// The decoded image of each named source (`set_images`)
    pub(super) images: Vec<Option<Arc<ImageRes>>>,
    /// The atlas's colour images, each image and chain once (`set_images`), and each registered
    /// image's entry among them; the cooked graph outputs follow them in the atlas
    pub(super) atlas: Vec<(Arc<ImageRes>, AtlasMips)>,
    pub(super) entries: Vec<Option<usize>>,
    pub(super) decals: Vec<DecalSource>,
    pub(super) volumes: Vec<VolumeSource>,
    /// The composited mesh's centre and radius (`set_surface`): P1's band uniform turns positions
    /// in mesh radii back into world positions with them
    pub(super) mesh_frame: Option<(Vec3, f32)>,
    /// Depth-culled fills: projection, symmetry, and the side-table word their depth directory's
    /// offset goes in
    pub(super) depths: Vec<(Projection, Option<FillSymmetry>, u32)>,
    /// Each depth-culled fill's grids over the mesh (`set_surface`), with each copy's raw plane
    pub(super) depth_grids: Vec<Option<(FillGrids, Vec<Option<usize>>)>>,
    pub(super) raw_planes: Vec<RawPlane>,
}

impl MaterialImages {
    pub(crate) fn register_image(&mut self, name: &str, usage: ImageUse) -> u32 {
        if let Some(index) = self
            .sources
            .iter()
            .position(|source| matches!(source, MaterialSource::Named(existing, existing_usage) if existing == name && *existing_usage == usage))
        {
            return index as u32;
        }

        let index = self.sources.len() as u32;
        self.sources.push(MaterialSource::Named(name.to_owned(), usage));
        index
    }

    pub(crate) fn register_graph(&mut self, key: &Arc<str>, (name, image): (&str, &TileImage), cooked: &Cooked, (mipmapped, light): (bool, bool)) -> u32 {
        for (index, source) in self.sources.iter_mut().enumerate() {
            if let MaterialSource::Graph { key: existing_key, name: existing_name, light: existing_light, levels, .. } = source
                && existing_key == key
                && existing_name == name
                && (*existing_light == light || !mipmapped)
            {
                if mipmapped && levels.is_none() {
                    *levels = cooked.output_mips(name, light);
                }
                return index as u32;
            }
        }

        let index = self.sources.len() as u32;
        let srgb = !cooked.is_linear(Some(name));
        let levels = mipmapped.then(|| cooked.output_mips(name, light)).flatten();
        self.sources.push(MaterialSource::Graph { key: key.clone(), name: name.to_owned(), image: image.clone(), srgb, light, levels });
        index
    }

    /// A frame and the images whose alpha crops it (`alpha_images`, the first one there at a
    /// texel).
    pub(crate) fn register_decal(&mut self, frame: Decal, alpha_images: Vec<DecalAlpha>) -> u32 {
        let decal = DecalSource { frame, alpha_images };
        if let Some(index) = self.decals.iter().position(|existing| *existing == decal) {
            return index as u32;
        }

        let index = self.decals.len() as u32;
        self.decals.push(decal);
        index
    }

    /// A depth-culled fill with `sampling`: its grids are built over the mesh in
    /// [`Self::set_surface`], and side-table word `directory_word` gets its depth directory's
    /// offset when the program uploads.
    pub(crate) fn register_depth(&mut self, projection: &Projection, sampling: Sampling, directory_word: u32) {
        self.depths.push((projection.clone(), sampling.symmetry.on.then_some(sampling.symmetry), directory_word));
    }

    pub(crate) fn register_triplanar(&mut self, placed: &PlacedProjection, hardness: f32) -> u32 {
        let edge = 0.5 + 0.5 * normalized_hardness(hardness);
        self.register_volume(placed, [edge, 0.0, 0.0], None)
    }

    pub(crate) fn register_warp(&mut self, placed: &PlacedProjection, grid: &WarpGrid, depth: Falloff) -> Option<u32> {
        let surface = if flat_regular_grid(grid) { None } else { Some(warp::surface_for(grid).ok()?) };
        let reach = if grid.depth.is_finite() { grid.depth.max(0.0) } else { 0.0 };
        Some(self.register_volume(placed, [reach, f32::from(u8::from(depth.on)), normalized_hardness(depth.hardness)], surface))
    }

    fn register_volume(&mut self, placed: &PlacedProjection, settings: [f32; 3], warp: Option<Arc<WarpSurface>>) -> u32 {
        let source = VolumeSource { volume: placed.volume, image: placed.image, settings, warp };
        if let Some(index) = self.volumes.iter().position(|existing| *existing == source) {
            return index as u32;
        }
        let index = self.volumes.len() as u32;
        self.volumes.push(source);
        index
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.sources.is_empty() && self.decals.is_empty() && self.volumes.is_empty() && self.depths.is_empty()
    }

    /// Whether a projection's volume is moved off the origin of a scene of `bounds`: over UVs that overlap it shows on
    /// surfaces of its own (compose `placed::moved_centre`), which the shaders do not look up.
    pub(crate) fn has_moved_volume(&self, bounds: (Vec3, Vec3)) -> bool {
        self.volumes.iter().any(|source| moved_centre(&source.volume, bounds).is_some())
    }

    pub(crate) fn has_curved_warp(&self) -> bool {
        self.volumes.iter().any(|volume| volume.warp.is_some())
    }

    /// Resolve the registered images and lay out the atlas's colour images: each image once per
    /// chain of halved levels its reads need (`ImageRes::mip_chain`, or `linear_mip_chain` for an
    /// sRGB colour read). An alpha read takes any chain the image already has, and a read of the
    /// image's own texels any entry at all.
    pub(crate) fn set_images(&mut self, images: &ImageStore) {
        self.images = self
            .sources
            .iter()
            .map(|source| match source {
                MaterialSource::Named(name, _) => images.get(name).cloned(),
                MaterialSource::Graph { .. } => None,
            })
            .collect();
        self.atlas.clear();
        self.entries = vec![None; self.sources.len()];

        // The chains first, then the reads an existing entry may serve
        for pass in 0..3 {
            for (slot, (source, image)) in self.sources.iter().zip(&self.images).enumerate() {
                let (MaterialSource::Named(_, usage), Some(image)) = (source, image) else { continue };
                let mips = match (pass, usage) {
                    (0, ImageUse::Mipmapped) => AtlasMips::Stored,
                    (0, ImageUse::MipmappedColor) => AtlasMips::LinearColor,
                    (1, ImageUse::MipmappedAlpha) => AtlasMips::Stored,
                    (2, ImageUse::Material) => AtlasMips::None,
                    _ => continue,
                };

                // An sRGB colour read needs the linear chain, which a stored image does not differ from
                let mips = if mips == AtlasMips::LinearColor && !image.srgb { AtlasMips::Stored } else { mips };
                let serves = |entry: &(Arc<ImageRes>, AtlasMips)| {
                    Arc::ptr_eq(&entry.0, image)
                        && match usage {
                            ImageUse::Material => true,
                            ImageUse::MipmappedAlpha => entry.1 != AtlasMips::None,
                            ImageUse::Mipmapped | ImageUse::MipmappedColor => entry.1 == mips,
                        }
                };
                let entry = self.atlas.iter().position(serves).unwrap_or_else(|| {
                    self.atlas.push((image.clone(), mips));
                    self.atlas.len() - 1
                });
                self.entries[slot] = Some(entry);
            }
        }
    }

    /// The colour images for the atlas with the halved levels each holds, then the cooked graph outputs
    pub(crate) fn atlas_images(&self) -> impl Iterator<Item = (ColorImage<'_>, AtlasMips)> {
        let authored = self.atlas.iter().map(|(image, mips)| (ColorImage::Authored(image), *mips));
        authored.chain(self.sources.iter().filter_map(|source| match source {
            MaterialSource::Graph { key, name, image, srgb, light, levels } => {
                let mips = match levels {
                    Some(levels) if !levels.is_empty() => {
                        if *light {
                            AtlasMips::LinearColor
                        } else {
                            AtlasMips::Stored
                        }
                    }
                    _ => AtlasMips::None,
                };
                Some((ColorImage::Cooked { key, name, image, srgb: *srgb, levels: levels.as_ref() }, mips))
            }
            MaterialSource::Named(..) => None,
        }))
    }

    /// Exact-f32 planes for the atlas: the projector depth grids built in [`Self::set_surface`].
    pub(crate) fn raw_planes(&self) -> &[RawPlane] {
        &self.raw_planes
    }

    /// The mesh the program composites: its frame, and the depth grids of the depth-culled
    /// fills, one raw plane per distinct grid. Called by `CompositeProgram::set_surface_inputs`
    /// before the atlas reads [`Self::raw_planes`].
    pub(crate) fn set_surface(&mut self, mesh: &Arc<Mesh>, bounds: (Vec3, Vec3)) {
        self.mesh_frame = Some(mesh_frame(bounds));
        let requests: Vec<_> = self.depths.iter().map(|(projection, symmetry, _)| (projection.clone(), *symmetry)).collect();
        let mut planes: Vec<RawPlane> = Vec::new();
        let grids = depth_grids(mesh, bounds, &requests)
            .into_iter()
            .map(|grids| {
                let grids = grids?;
                let indices = grids
                    .iter()
                    .map(|grid| {
                        let grid = grid.as_ref()?;
                        let index = planes.iter().position(|plane| Arc::ptr_eq(&plane.texels, &grid.identity)).unwrap_or_else(|| {
                            planes.push(grid.plane());
                            planes.len() - 1
                        });
                        Some(index)
                    })
                    .collect();
                Some((grids, indices))
            })
            .collect();
        self.depth_grids = grids;
        self.raw_planes = planes;
    }

    /// The composited mesh's centre and radius, once [`Self::set_surface`] has run.
    pub(crate) fn mesh_frame(&self) -> Option<(Vec3, f32)> {
        self.mesh_frame
    }

    pub(crate) fn append_words(&self, words: &mut Vec<u32>, atlas: Option<&TileImageAtlas>, mesh: Option<&Mesh>) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let entry_offsets: Vec<u32> = atlas
            .map_or_else(Vec::new, |atlas| self.atlas_images().enumerate().map(|(index, (image, _))| atlas.append_rgba(words, index, image.srgb())).collect());
        let mut graphs = self.atlas.len();
        let image_offsets: Vec<_> = self
            .sources
            .iter()
            .enumerate()
            .map(|(slot, source)| {
                let entry = match source {
                    MaterialSource::Named(..) => self.entries.get(slot).copied().flatten(),
                    MaterialSource::Graph { .. } => {
                        graphs += 1;
                        Some(graphs - 1)
                    }
                };
                entry.and_then(|entry| entry_offsets.get(entry).copied()).unwrap_or(u32::MAX)
            })
            .collect();
        let normalization = self.mesh_frame.filter(|_| mesh.is_some());
        let decal_offsets = self
            .decals
            .iter()
            .map(|decal| {
                let image = |slot: u32| image_offsets.get(slot as usize).copied().unwrap_or(u32::MAX);
                let alpha = if decal.alpha_images.iter().all(|alpha| matches!(alpha, DecalAlpha::Image(_))) {
                    let mut images = decal.alpha_images.iter().filter_map(|alpha| if let DecalAlpha::Image(slot) = alpha { Some(image(*slot)) } else { None });
                    images.find(|&offset| offset != u32::MAX).unwrap_or(u32::MAX)
                } else {
                    // One image per UV tile: the shader finds the first image there at each texel
                    let list = words.len() as u32;
                    words.push(decal.alpha_images.len() as u32);
                    words.extend(decal.alpha_images.iter().map(|alpha| match *alpha {
                        DecalAlpha::Image(slot) => image(slot),
                        DecalAlpha::Tiles(table) => DECAL_ALPHA_LIST | table,
                    }));
                    DECAL_ALPHA_LIST | list
                };
                let offset = words.len() as u32;
                words.extend(normalization.map_or_else(|| unplaced_decal_words(alpha), |(center, radius)| decal_words(&decal.frame, alpha, center, radius)));
                offset
            })
            .collect();
        let volume_offsets = self
            .volumes
            .iter()
            .map(|source| {
                let offset = words.len() as u32;
                let start = words.len();
                words.extend(mesh.map_or([0; 24], |mesh| volume_words(source, mesh)));
                if let Some(warp) = &source.warp {
                    let data = words.len() as u32;
                    words[start + 22] = data;
                    append_warp(words, warp);
                }
                offset
            })
            .collect();
        self.append_depth_directories(words, atlas);
        (image_offsets, decal_offsets, volume_offsets)
    }

    /// Each depth-culled fill's directory (its copy count, then one entry per copy) after the
    /// grids' plane descriptors, its offset written into the fill's side-table word.
    pub(super) fn append_depth_directories(&self, words: &mut Vec<u32>, atlas: Option<&TileImageAtlas>) {
        let plane_offsets: Vec<u32> = atlas.map_or_else(Vec::new, |atlas| (0..self.raw_planes.len()).map(|index| atlas.append_raw(words, index)).collect());
        for ((_, _, directory_word), grids) in self.depths.iter().zip(&self.depth_grids) {
            let Some((grids, indices)) = grids else { continue };

            let directory = words.len() as u32;
            words.push(grids.len() as u32);
            for (grid, index) in grids.iter().zip(indices) {
                let plane = index.and_then(|index| plane_offsets.get(index).copied());
                words.extend(grid.as_ref().zip(plane).map_or_else(missing_entry, |(grid, plane)| grid.entry(plane)));
            }
            if let Some(word) = words.get_mut(*directory_word as usize) {
                *word = directory;
            }
        }
    }
}
