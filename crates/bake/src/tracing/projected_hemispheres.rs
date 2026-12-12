use super::{Hemisphere, ProjectedQuery};
use crate::BakeError;

/// Cast high-poly transfer rays and their secondary rays on the same backend.
/// A miss uses mesh 0 and the provided low surface. A hit uses mesh 1's interpolated surface.
pub trait ProjectedHemispheres {
    /// Release resources for this optional route and leave the scene available for separate ray casts.
    fn disable(&mut self);

    fn trace_projected(&mut self, passes: &[Hemisphere], queries: &[ProjectedQuery], ignore_backface: bool) -> Result<Vec<Vec<[f32; 4]>>, BakeError>;
}
