use crate::{Progress, RegionBake};
use std::sync::atomic::Ordering::Relaxed;

#[derive(Clone, Copy)]
pub(crate) struct BakeWindow<'a> {
    pub(crate) excluded_tiles: &'a [(u32, u32)],
    pub(crate) region: Option<RegionBake<'a>>,
    pub(crate) strip_texels: usize,
    /// Start and end of this pass in basis points of the whole texture set
    pub(crate) progress_range: [u32; 2],
}

impl BakeWindow<'_> {
    pub(crate) fn report_rows(&self, progress: &Progress, done: u64, total: u64) {
        let [start, end] = self.progress_range;
        let points = u64::from(end - start) * done / total;
        // A backend retry can revisit work already reported
        progress.done.fetch_max(start + points as u32, Relaxed);
    }
}
