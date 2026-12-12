mod bake_window;
mod geometry;

use crate::tracing::Tracer;
use crate::{BakeError, BakeOutput, BakeRequest, Progress, RegionBake};
pub(crate) use bake_window::BakeWindow;
use geometry::Geometry;
use std::sync::atomic::Ordering::Relaxed;
use texturecraft_core::{BakeSettings, BakedMap};

pub struct BakePasses<'a> {
    request: BakeRequest<'a>,
    geometry: Option<Geometry<'a>>,
}

impl<'a> BakePasses<'a> {
    pub fn new(request: BakeRequest<'a>) -> Self {
        Self { request, geometry: None }
    }

    /// Bake one selected map, including the CPU fallback used by a normal bake.
    pub fn bake_map(
        &mut self,
        map: BakedMap,
        progress: &Progress,
        excluded_tiles: &[(u32, u32)],
        tracer: Option<&dyn Tracer>,
    ) -> Result<BakeOutput, BakeError> {
        self.bake_map_in(map, progress, excluded_tiles, None, tracer)
    }

    pub fn bake_map_in(
        &mut self,
        map: BakedMap,
        progress: &Progress,
        excluded_tiles: &[(u32, u32)],
        region: Option<RegionBake>,
        tracer: Option<&dyn Tracer>,
    ) -> Result<BakeOutput, BakeError> {
        let mut settings = self.request.settings.clone();
        settings.maps.select([map]);

        self.run(&settings, progress, excluded_tiles, region, tracer, super::STRIP_TEXELS)
    }

    fn prepare(&mut self, excluded_tiles: &[(u32, u32)]) -> Result<&Geometry<'a>, BakeError> {
        // Each pass borrows the same immutable meshes and cage paint
        if self.geometry.is_none() {
            super::validate_geometry(&self.request)?;
        }

        let (columns, rows) = self.request.tiles;
        if excluded_tiles.iter().any(|&(column, row)| column >= columns || row >= rows) {
            return Err(BakeError::Invalid("excluded UV tile lies outside the bake atlas".into()));
        }

        match self.geometry {
            Some(ref geometry) => Ok(geometry),
            None => Ok(self.geometry.insert(Geometry::new(&self.request)?)),
        }
    }

    /// Yield finished maps in order and retain the scene only for this immutable request.
    pub fn maps_in<'work>(
        &'work mut self,
        progress: &'work Progress,
        excluded_tiles: &'work [(u32, u32)],
        region: Option<RegionBake<'work>>,
        tracer: Option<&'work dyn Tracer>,
    ) -> Result<impl Iterator<Item = (BakedMap, Result<BakeOutput, BakeError>)> + 'work, BakeError> {
        self.maps_in_with_budget(progress, excluded_tiles, region, tracer, 0)
    }

    /// Yield the first map immediately, then share high-poly transfers between maps whose
    /// output buffers fit together in the caller's working budget. Zero keeps one map per pass.
    pub fn maps_in_with_budget<'work>(
        &'work mut self,
        progress: &'work Progress,
        excluded_tiles: &'work [(u32, u32)],
        region: Option<RegionBake<'work>>,
        tracer: Option<&'work dyn Tracer>,
        output_budget: u64,
    ) -> Result<impl Iterator<Item = (BakedMap, Result<BakeOutput, BakeError>)> + 'work, BakeError> {
        let original = self.request;
        let maps: Vec<_> = original.settings.maps.enabled().collect();
        let mut settings = original.settings.clone();
        if let Some(&first) = maps.first() {
            settings.maps.select([first]);
        }

        validate_pass(&BakeRequest { settings: &settings, ..original }, progress)?;
        let geometry = self.prepare(excluded_tiles)?;
        progress.done.store(0, Relaxed);
        let mut scene = None;
        let mut ready = std::collections::BTreeMap::new();
        let mut share = original.high.is_some() && region.is_none() && output_budget > 0;
        let (width, height) = settings.common.output_size();
        let pixels = u64::from(width) * u64::from(original.tiles.0) * u64::from(height) * u64::from(original.tiles.1);
        let available_components = output_budget / size_of::<f32>() as u64 / pixels;

        Ok((0..maps.len()).map(move |index| {
            let map = maps[index];
            if progress.cancel.load(Relaxed) {
                ready.clear();
                return (map, Err(BakeError::Cancelled));
            }
            if let Some(output) = ready.remove(&map) {
                return (map, Ok(output));
            }

            let mut bake = |group: &[BakedMap]| {
                settings.maps.select(group.iter().copied());
                let request = BakeRequest { settings: &settings, ..original };
                validate_pass(&request, progress)?;
                let points = |maps_done: usize| (maps_done as u32 * Progress::DONE) / maps.len() as u32;
                let window =
                    BakeWindow { excluded_tiles, region, strip_texels: super::STRIP_TEXELS, progress_range: [points(index), points(index + group.len())] };
                geometry.bake(&request, progress, window, tracer, &mut scene, group.len() == 1)
            };
            let remaining = &maps[index..];
            let count = if index > 0 && share { group_len(remaining, available_components) } else { 1 };
            if count > 1 {
                match bake(&remaining[..count]) {
                    Ok(output) => {
                        for (other, pixels) in output.maps {
                            ready.insert(
                                other,
                                BakeOutput {
                                    resolution: output.resolution,
                                    height: output.height,
                                    tracer: output.tracer.clone(),
                                    maps: [(other, pixels)].into(),
                                },
                            );
                        }
                        if let Some(first) = ready.remove(&map) {
                            return (map, Ok(first));
                        }
                    }
                    Err(BakeError::Cancelled) => return (map, Err(BakeError::Cancelled)),
                    Err(_) => {}
                }
                // Retry singly so an invalid later map or an allocation failure does not hide a finished map
                share = false;
            }
            (map, bake(&[map]))
        }))
    }

    pub(super) fn run(
        &mut self,
        settings: &BakeSettings,
        progress: &Progress,
        excluded_tiles: &[(u32, u32)],
        region: Option<RegionBake>,
        tracer: Option<&dyn Tracer>,
        strip_texels: usize,
    ) -> Result<BakeOutput, BakeError> {
        let request = BakeRequest { settings, ..self.request };
        validate_pass(&request, progress)?;
        let geometry = self.prepare(excluded_tiles)?;

        progress.done.store(0, Relaxed);
        let window = BakeWindow { excluded_tiles, region, strip_texels, progress_range: [0, Progress::DONE] };
        geometry.bake(&request, progress, window, tracer, &mut None, true)
    }
}

fn validate_pass(request: &BakeRequest, progress: &Progress) -> Result<(), BakeError> {
    if progress.cancel.load(Relaxed) {
        return Err(BakeError::Cancelled);
    }

    super::validate_settings(request)
}

fn group_len(maps: &[BakedMap], available_components: u64) -> usize {
    // Curvature has its own probe batch size and can require a temporary world-normal map
    let mut components = 0;
    maps.iter()
        .take_while(|map| {
            components += map.components() as u64;
            **map != BakedMap::Curvature && components <= available_components
        })
        .count()
        .max(1)
}
