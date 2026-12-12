use super::{Channel, CompareSource, ContentsOffset, StackKey};

/// What the selected effect actually reads, excluding its own remap and the stages above it.
#[derive(PartialEq)]
pub struct HistogramInput {
    pub(super) stack: StackKey,
    pub(super) placement: ContentsOffset,
    pub(super) compare: Option<(CompareSource, CompareSource, Channel, u32)>,
}
