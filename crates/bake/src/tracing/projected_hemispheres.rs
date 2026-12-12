use super::{Hemisphere, ProjectedQuery};
use crate::BakeError;

/// Cast high-poly transfer rays and their secondary rays on the same backend.
/// A miss uses mesh 0 and the provided low surface. A hit uses mesh 1's interpolated surface.
pub trait ProjectedHemispheres {
    fn trace_projected(&mut self, passes: &[Hemisphere], queries: &[ProjectedQuery], ignore_backface: bool) -> Result<Vec<Vec<[f32; 4]>>, BakeError>;
}
