use super::{Texels, Weak};

pub(super) struct BakeCache {
    pub(super) size: (u32, u32),
    /// The built-in maps, then the second row block's
    pub(super) maps: Vec<Option<Weak<Texels>>>,
    pub(super) view: wgpu::TextureView,
    /// Bytes of its texture, counted against the memory budget
    pub(super) bytes: u64,
}
