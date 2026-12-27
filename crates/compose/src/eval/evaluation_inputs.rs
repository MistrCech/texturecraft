use std::collections::HashMap;
use std::ops::Deref;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use texturecraft_core::{Channel, FillSymmetry, Filter, GraphRef, LayerId, PreparedGradient, Project, Projection, Sampling, TileGrid, udim_at};
use texturecraft_geom::glam::Vec2;

use super::Inputs;
use super::outside::Outside;
use crate::ProjectorDepthCache;
use crate::environment_sh::EnvironmentSh;
use crate::fill_depth::FillDepth;
use crate::generator_maps::GeneratorMaps;
use crate::graphs::Cooked;
use crate::pattern::mesh_frame;
use crate::projector_depth_cache::ViewDepth;
use crate::projector_view::ProjectorView;

pub(super) struct EvaluationInputs<'a> {
    inputs: &'a Inputs<'a>,
    pub(super) tile_grid: Option<TileGrid>,
    pub(super) projectors: &'a ProjectorDepthCache,
    environment: OnceLock<EnvironmentSh>,
    instance_draws: OnceLock<HashMap<(usize, LayerId), usize>>,
    depth_maps: Mutex<Vec<ViewDepth>>,
    /// The disabled mask being sampled directly by clone or smudge
    pub(super) sampled_disabled_mask: Option<LayerId>,
    pub(super) anchor_readers: HashMap<((LayerId, usize), LayerId), usize>,
    pub(super) whole_maps: HashMap<LayerId, GeneratorMaps>,
    pub(super) anchor_maps: HashMap<(LayerId, usize), GeneratorMaps>,
    gradients: Mutex<HashMap<usize, Arc<PreparedGradient>>>,
    field_geometry: OnceLock<u64>,
    /// The cooks of graphs made from what only the compositor knows ([`super::cooked_by_compositor`]), by use and graph
    /// address (the borrowed project keeps them for this evaluation): their inputs are drawn and hashed once, not again
    /// for each tile plan.
    static_cooks: StaticCooks,
    /// The project is the session's own stack as the viewport composites it, not one cut down (a histogram's, a thumbnail's, a solo layer's)
    session_stack: bool,
    /// The stacks under a graph filter evaluated with an earlier channel of the same layer, kept for the channels still to
    /// come ([`super::batched_stack_region`])
    pub(super) stack_batches: Mutex<HashMap<super::StackBatchKey, super::StackRegion>>,
    /// What a graph filter gave on those channels, cooked alongside the first ([`super::graph_region`])
    pub(super) graph_batches: Mutex<HashMap<super::StackBatchKey, super::GraphRegion>>,
    /// What the texels outside the UV islands show the graphs reading the stack, with the texels evaluated it is for
    outside: Mutex<Option<(Vec<bool>, Arc<Outside>)>>,
}

type StaticCooks = Mutex<HashMap<(LayerId, Option<Channel>, usize), Option<Arc<Cooked>>>>;

impl<'a> EvaluationInputs<'a> {
    pub(super) fn new(inputs: &'a Inputs<'a>, projectors: &'a ProjectorDepthCache) -> Self {
        Self {
            inputs,
            tile_grid: inputs.tile_grid(),
            projectors,
            environment: OnceLock::new(),
            instance_draws: OnceLock::new(),
            depth_maps: Mutex::new(Vec::new()),
            sampled_disabled_mask: None,
            anchor_readers: HashMap::new(),
            whole_maps: HashMap::new(),
            anchor_maps: HashMap::new(),
            gradients: Mutex::default(),
            field_geometry: OnceLock::new(),
            static_cooks: Mutex::default(),
            session_stack: false,
            stack_batches: Mutex::default(),
            graph_batches: Mutex::default(),
            outside: Mutex::default(),
        }
    }

    /// The current UV tile can occupy only part of its atlas block
    pub(super) fn tile_res_at(&self, x: u32, y: u32) -> u32 {
        let block_width = self.gbuf.width / self.tile_grid.map_or(1, |grid| grid.cols.max(1));
        ((block_width as f32 * self.block_scales.at(x, y)).round() as u32).max(1)
    }

    /// Mesh UV units per atlas texel along each axis, within the tile containing `(x, y)`.
    pub(super) fn mesh_uv_step(&self, x: u32, y: u32) -> Vec2 {
        let atlas_step = Vec2::new(self.gbuf.width.max(1) as f32, self.gbuf.height.max(1) as f32).recip();
        let Ok(set) = self.project.texture_set(self.ts) else { return atlas_step };
        let Some(grid) = self.tile_grid else { return atlas_step };

        let grid_step = atlas_step * Vec2::new(grid.cols as f32, grid.rows as f32);
        if set.tile_resolutions.is_empty() {
            return grid_step;
        }

        // Locate the atlas cell before undoing the tile scale
        let atlas_uv = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) * atlas_step;
        let tile_scale = udim_at(grid.from_atlas(atlas_uv.to_array())).map_or(1.0, |tile| set.tile_scale(tile));
        grid_step / tile_scale
    }

    /// These inputs evaluating the session's own stack: they keep the anchor heights the stack reads and drop the rest
    pub(super) fn of_the_session_stack(self) -> Self {
        Self { session_stack: true, ..self }
    }

    /// Whether the project evaluated is the session's own stack (see [`EvaluationInputs::of_the_session_stack`])
    pub(super) fn is_session_stack(&self) -> bool {
        self.session_stack
    }

    /// The whole texture's [`Outside`] kept by [`EvaluationInputs::keep_outside`], when it was made for the same `evaluated` texels
    pub(super) fn kept_outside(&self, evaluated: &[bool]) -> Option<Arc<Outside>> {
        let kept = self.outside.lock().unwrap_or_else(PoisonError::into_inner);
        kept.as_ref().filter(|(texels, _)| texels == evaluated).map(|(_, outside)| outside.clone())
    }

    /// Keep `outside` for the filters still to come: they read the same islands
    pub(super) fn keep_outside(&self, evaluated: Vec<bool>, outside: &Arc<Outside>) {
        *self.outside.lock().unwrap_or_else(PoisonError::into_inner) = Some((evaluated, outside.clone()));
    }

    /// The whole-map fields share one fingerprint of the sampled geometry and layout
    pub(super) fn field_identity(&self) -> u64 {
        *self.field_geometry.get_or_init(|| crate::field_cache::field_identity(self.inputs))
    }

    pub(super) fn environment(&self) -> EnvironmentSh {
        if let Some(environment) = self.environment.get() {
            return *environment;
        }

        // Rayon may enter another plan while taking samples for the first one
        let environment = EnvironmentSh::of(&self.project.display, self.images);
        let _ = self.environment.set(environment);
        environment
    }

    /// Each path through nested folder instances gets a stable identity within an evaluation.
    pub(super) fn instance_draw(&self, parent: usize, id: LayerId) -> usize {
        let draws = self.instance_draws.get_or_init(|| {
            let mut draws = HashMap::new();
            if let Ok(set) = self.project.texture_set(self.ts) {
                collect_instance_draws(self.project, &set.stack, 0, 0, &mut draws);
            }

            draws
        });

        draws.get(&(parent, id)).copied().unwrap_or_default()
    }

    pub(super) fn projector_depth(&self, projection: &Projection, sampling: Sampling) -> Option<Arc<FillDepth>> {
        let view = ProjectorView::of(projection, self.bounds)?;
        let copies = sampling.symmetry.on.then(|| {
            let (center, radius) = mesh_frame(self.bounds);

            // Flipping the image leaves the projector's depth view unchanged
            (FillSymmetry { flip: [false; 2], ..sampling.symmetry }, center, radius)
        });
        let key = (view, copies);

        let mut depth_maps = self.depth_maps.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((_, map)) = depth_maps.iter().find(|(cached_key, _)| *cached_key == key) {
            return map.clone();
        }

        // Hold views through an evaluation while the caches have room; later views use the shared cache
        let held_bytes = depth_maps.iter().filter_map(|(_, map)| map.as_ref()).map(|map| map.bytes()).fold(0usize, usize::saturating_add);
        if !depth_maps.is_empty() && held_bytes >= crate::cache_budget::headroom() {
            // Keep overflow work out of the evaluation lock
            drop(depth_maps);
            return self.projectors.get(self.mesh, key);
        }

        let depth = self.projectors.get(self.mesh, key);
        depth_maps.push((key, depth.clone()));
        depth
    }

    /// [`Inputs::static_cook`], once per evaluation for a graph whose cook the compositor makes.
    pub(super) fn static_cook(&self, id: LayerId, channel: Option<Channel>, g: &GraphRef, projection: &Projection) -> Option<Arc<Cooked>> {
        let tiles = self.tile_grid.map_or(1, |grid| grid.cols * grid.rows);
        if !super::cooked_by_compositor(g, projection, tiles) {
            return self.inputs.static_cook(id, channel, g, projection);
        }
        let key = (id, channel, std::ptr::from_ref(g) as usize);
        if let Some(cooked) = self.static_cooks.lock().unwrap_or_else(PoisonError::into_inner).get(&key) {
            return cooked.clone();
        }
        let cooked = self.inputs.static_cook(id, channel, g, projection);
        self.static_cooks.lock().unwrap_or_else(PoisonError::into_inner).insert(key, cooked.clone());
        cooked
    }

    pub(super) fn gradient(&self, filter: &'a Filter) -> Option<Arc<PreparedGradient>> {
        if !matches!(filter, Filter::GradientMap { linear: false, .. }) {
            return None;
        }

        // The borrowed project keeps filter addresses stable for this evaluation
        let key = std::ptr::from_ref(filter) as usize;
        let mut gradients = self.gradients.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(prepared) = gradients.get(&key) {
            return Some(Arc::clone(prepared));
        }

        let prepared = Arc::new(PreparedGradient::of(filter)?);
        gradients.insert(key, Arc::clone(&prepared));
        Some(prepared)
    }
}

impl<'a> Deref for EvaluationInputs<'a> {
    type Target = Inputs<'a>;

    fn deref(&self) -> &Self::Target {
        self.inputs
    }
}

fn collect_instance_draws(project: &Project, layers: &[LayerId], parent: usize, depth: usize, draws: &mut HashMap<(usize, LayerId), usize>) {
    if depth > texturecraft_core::project::MAX_DEPTH {
        return;
    }

    for &id in layers {
        let Some(source) = project.content_layer(id).filter(|layer| !layer.children().is_empty()) else { continue };
        let instance = if id == source.id {
            parent
        } else {
            let next = draws.len() + 1;
            *draws.entry((parent, id)).or_insert(next)
        };
        collect_instance_draws(project, source.children(), instance, depth + 1, draws);
    }
}
