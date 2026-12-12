use super::{Hemisphere, ProjectedHemispheres, Query, Ray};
use crate::BakeError;
use texturecraft_geom::Hit;

pub trait RayScene: Send {
    /// An optional device path for batches where only secondary-ray results are needed.
    fn projected_hemispheres(&mut self) -> Option<&mut dyn ProjectedHemispheres> {
        None
    }

    fn closest(&mut self, mesh: usize, rays: &[Ray], ignore_backface: bool) -> Result<Vec<Option<Hit>>, BakeError>;

    /// Return one row per pass, in pass order, with one result per query in each row.
    fn hemispheres(&mut self, passes: &[Hemisphere], queries: &[Query]) -> Result<Vec<Vec<[f32; 4]>>, BakeError>;
}
