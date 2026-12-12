use std::{sync::mpsc, time::Instant};

use texturecraft_engine::painting::PreparedPaint;

use super::{AfterPaintCommit, DeferredSave};

pub(super) struct ReleaseJob {
    pub(super) after_commit: AfterPaintCommit,
    pub(super) project: u64,
    pub(super) stroke: u64,
    pub(super) result: mpsc::Receiver<Result<PreparedPaint, String>>,
    pub(super) started: Instant,
    pub(super) tiles: usize,
    pub(super) save: Option<DeferredSave>,
}
