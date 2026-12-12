//! The device the preview workers composite shelf and orb material previews on, set by the app
//! each frame (None: GPU compositing off or no GPU, the previews composite on the CPU)

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, PoisonError, RwLock, Weak};

use texturecraft_engine::composite_device::CompositeDevice;

type Device = Option<Arc<dyn CompositeDevice>>;

static DEVICE: RwLock<Option<Weak<dyn CompositeDevice>>> = RwLock::new(None);

/// The preview GPU errors logged since the device was set
static REPORTED: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

/// Reported preview GPU errors the UI has not shown yet ([`take_errors`])
static PENDING: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Composite the next previews on `device`
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) fn set(device: Device) {
    let mut registered = DEVICE.write().unwrap_or_else(PoisonError::into_inner);
    let next = device.as_ref().map(Arc::downgrade);
    let same = match (&*registered, &next) {
        (Some(current), Some(next)) => current.ptr_eq(next),
        (None, None) => true,
        _ => false,
    };
    if same {
        return;
    }

    *registered = next;
    REPORTED.lock().unwrap_or_else(PoisonError::into_inner).clear();
}

/// The device previews composite on now
pub(crate) fn current() -> Device {
    DEVICE.read().unwrap_or_else(PoisonError::into_inner).as_ref().and_then(Weak::upgrade)
}

/// Log the GPU error of preview `id` and hand it to the UI ([`take_errors`]), once per distinct
/// error: when the device fails, every preview reports the same error. True when it was new.
pub(crate) fn report_error(id: &str, error: &str) -> bool {
    let new = REPORTED.lock().unwrap_or_else(PoisonError::into_inner).insert(error.to_string());
    if new {
        let message = format!("The preview of {id} failed on the GPU: {error}");
        show_error(message);
    }
    new
}

/// Queue a preview failure for the app's accessible error toast.
pub(crate) fn show_error(message: String) {
    log::error!("{message}");
    PENDING.lock().unwrap_or_else(PoisonError::into_inner).push(message);
}

/// The preview GPU errors reported since the last call, for the UI to show (no preview falls
/// back to the CPU, so the user learns why it stays empty)
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) fn take_errors() -> Vec<String> {
    std::mem::take(&mut *PENDING.lock().unwrap_or_else(PoisonError::into_inner))
}

#[cfg(test)]
mod tests {
    /// The same GPU error from several previews is logged once; another error is logged too
    #[test]
    fn a_preview_gpu_error_is_logged_once() {
        assert!(super::report_error("filter:a", "test device lost"));
        assert!(!super::report_error("filter:b", "test device lost"));
        assert!(super::report_error("filter:b", "test out of memory"));
    }

    /// A reported preview error reaches the UI once
    #[test]
    fn a_preview_gpu_error_reaches_the_ui() {
        assert!(super::report_error("material:a", "test adapter lost"));
        assert!(!super::report_error("material:b", "test adapter lost"));
        let shown = super::take_errors();
        let message = "The preview of material:a failed on the GPU: test adapter lost";
        assert_eq!(shown.iter().filter(|error| error.as_str() == message).count(), 1, "{shown:?}");
        assert!(!super::take_errors().iter().any(|error| error == message), "an error is shown once");
    }
}
