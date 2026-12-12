use super::{Query, Ray};
use texturecraft_geom::glam::Vec3;

/// A cage ray and the low-poly query used when it misses. Both carry the same sample rotation.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ProjectedQuery {
    pub ray: Ray,
    pub position: Vec3,
    pub rotation_u: f32,
    pub normal: Vec3,
    pub rotation_v: f32,
    pub geometric_normal: Vec3,
    pub part_key: u32,
}

impl ProjectedQuery {
    pub fn new(ray: Ray, low: Query) -> Self {
        Self { ray, position: low.pos, rotation_u: low.rot[0], normal: low.nrm, rotation_v: low.rot[1], geometric_normal: low.geo, part_key: low.key }
    }
}
