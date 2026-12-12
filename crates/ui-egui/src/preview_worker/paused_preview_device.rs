use std::sync::{Arc, mpsc};

use texturecraft_engine::{
    compose::{DisplayKind, ThumbImage, ThumbOutput},
    composite_device::{CompositeDevice, CompositeJob, DisplayMaps},
    gpu_failure::GpuFailure,
};

use crate::user_activity::UserActivity;

/// Pauses a submitted preview at the same idle wait as the viewport's preview device.
pub(super) struct PausedPreviewDevice {
    pub(super) activity: Arc<UserActivity>,
    pub(super) entered: mpsc::Sender<()>,
    pub(super) finished: mpsc::Sender<bool>,
}

impl CompositeDevice for PausedPreviewDevice {
    fn display_maps(&self, job: &CompositeJob, _: &[DisplayKind]) -> Result<DisplayMaps, GpuFailure> {
        self.activity.set_active(true);
        self.entered.send(()).map_err(|error| GpuFailure::Device(error.to_string()))?;
        let cancelled = !self.activity.wait_until_idle(job.cancel);
        self.finished.send(cancelled).map_err(|error| GpuFailure::Device(error.to_string()))?;
        Err(GpuFailure::Device("paused preview finished".into()))
    }

    fn thumbnail(&self, _: &CompositeJob, _: ThumbOutput) -> Result<ThumbImage, GpuFailure> {
        Err(GpuFailure::Refused("shelf filters and materials require display maps".into()))
    }
}
