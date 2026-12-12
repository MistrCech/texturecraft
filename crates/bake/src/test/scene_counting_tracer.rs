use crate::BakeError;
use crate::tracing::{CpuTracer, Hemisphere, Query, Ray, RayScene, TraceMesh, Tracer};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Default)]
pub(super) struct SceneCountingTracer {
    scenes: AtomicUsize,
    pub(super) transfer_rays: AtomicUsize,
}

impl SceneCountingTracer {
    pub(super) fn scenes(&self) -> usize {
        self.scenes.load(Ordering::Relaxed)
    }
}

impl Tracer for SceneCountingTracer {
    fn name(&self) -> String {
        "counted".into()
    }

    fn scene<'a>(&'a self, meshes: &[TraceMesh<'a>]) -> Result<Box<dyn RayScene + 'a>, BakeError> {
        self.scenes.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(CountedScene { inner: CpuTracer.scene(meshes)?, transfer_rays: &self.transfer_rays }))
    }
}

struct CountedScene<'a> {
    inner: Box<dyn RayScene + 'a>,
    transfer_rays: &'a AtomicUsize,
}

impl RayScene for CountedScene<'_> {
    fn closest(&mut self, mesh: usize, rays: &[Ray], ignore_backface: bool) -> Result<Vec<Option<texturecraft_geom::Hit>>, BakeError> {
        self.transfer_rays.fetch_add(rays.len(), Ordering::Relaxed);
        self.inner.closest(mesh, rays, ignore_backface)
    }

    fn hemispheres(&mut self, passes: &[Hemisphere], queries: &[Query]) -> Result<Vec<Vec<[f32; 4]>>, BakeError> {
        self.inner.hemispheres(passes, queries)
    }
}
