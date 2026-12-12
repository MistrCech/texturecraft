use super::*;
use crate::tracing::{Hemisphere, ProjectedHemispheres, ProjectedQuery, Query, Ray, TraceMesh};
use std::sync::{Mutex, atomic::AtomicBool};
use texturecraft_geom::Hit;

#[derive(Clone, Copy, PartialEq)]
enum Route {
    Projected,
    Declined,
    Fails,
    Cancels,
}

struct Probe {
    route: Route,
    available: AtomicBool,
    calls: Mutex<Vec<&'static str>>,
}

impl Probe {
    fn new(route: Route) -> Self {
        Self { route, available: AtomicBool::new(route != Route::Declined), calls: Mutex::default() }
    }

    fn record(&self, step: &'static str) {
        self.calls.lock().unwrap().push(step);
    }
}

impl Tracer for Probe {
    fn name(&self) -> String {
        "probe".into()
    }

    fn scene<'a>(&'a self, _: &[TraceMesh<'a>]) -> Result<Box<dyn RayScene + 'a>, BakeError> {
        Ok(Box::new(self))
    }
}

impl RayScene for &Probe {
    fn closest(&mut self, _: usize, rays: &[Ray], _: bool) -> Result<Vec<Option<Hit>>, BakeError> {
        self.record("closest");
        Ok(vec![None; rays.len()])
    }

    fn hemispheres(&mut self, passes: &[Hemisphere], queries: &[Query]) -> Result<Vec<Vec<[f32; 4]>>, BakeError> {
        self.record("hemispheres");
        Ok(vec![vec![[1.0; 4]; queries.len()]; passes.len()])
    }

    fn projected_hemispheres(&mut self) -> Option<&mut dyn ProjectedHemispheres> {
        self.available.load(Relaxed).then_some(self)
    }
}

impl ProjectedHemispheres for &Probe {
    fn disable(&mut self) {
        self.available.store(false, Relaxed);
        self.record("disable");
    }

    fn trace_projected(&mut self, passes: &[Hemisphere], queries: &[ProjectedQuery], _: bool) -> Result<Vec<Vec<[f32; 4]>>, BakeError> {
        self.record("projected");
        match self.route {
            Route::Projected => Ok(vec![vec![[1.0; 4]; queries.len()]; passes.len()]),
            Route::Fails => Err(BakeError::Tracer("projection failed".into())),
            Route::Cancels => Err(BakeError::Cancelled),
            Route::Declined => unreachable!(),
        }
    }
}

#[test]
fn high_poly_bake_selects_projected_rays_and_retries_projection_errors_on_the_same_tracer() {
    use BakedMap::{AmbientOcclusion, Position, Thickness};

    let mesh = quad();
    let bvh = Bvh::new(&mesh);
    let s = settings(16, &[AmbientOcclusion, Thickness]);
    let request = BakeRequest {
        mesh: &mesh,
        bvh: &bvh,
        settings: &s,
        material: 0,
        tiles: (1, 1),
        low_base_color: &[],
        high: Some(HighPoly { file_ids: &[], mesh: &mesh, bvh: &bvh, base_color: &[] }),
        cage: None,
        skew: None,
        cage_paint: None,
    };
    let mixed = settings(16, &[AmbientOcclusion, Position]);
    let progress = Progress::new();
    for (settings, route, calls) in [
        (&s, Route::Projected, &["projected"][..]),
        (&s, Route::Declined, &["closest", "hemispheres"]),
        (&mixed, Route::Projected, &["closest", "hemispheres"]),
        (&s, Route::Cancels, &["projected"]),
    ] {
        let tracer = Probe::new(route);
        let output = bake_on(&BakeRequest { settings, ..request }, &progress, &tracer);
        if route == Route::Cancels {
            assert!(matches!(output, Err(BakeError::Cancelled)));
        } else {
            assert_eq!(output.unwrap().tracer, "probe");
        }
        assert_eq!(*tracer.calls.lock().unwrap(), calls);
    }

    let tracer = Probe::new(Route::Fails);
    let mut passes = BakePasses::new(request);
    let mut outputs = passes.maps_in(&progress, &[], None, Some(&tracer)).unwrap();
    for map in [AmbientOcclusion, Thickness] {
        let (actual, output) = outputs.next().unwrap();
        assert_eq!(actual, map);
        assert_eq!(output.unwrap().tracer, "probe");
    }
    assert_eq!(*tracer.calls.lock().unwrap(), ["projected", "disable", "closest", "hemispheres", "closest", "hemispheres"]);
}
