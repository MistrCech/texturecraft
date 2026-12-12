use egui::Event;

pub(super) enum InputFrame {
    /// Events, files, and the time of the frame that brought them. Held modifiers replay as
    /// their `ModifiersChanged` events, in order.
    Raw(Vec<Event>, Vec<egui::DroppedFileHandle>, Option<f64>),
    #[cfg(not(target_arch = "wasm32"))]
    Shortcuts(Vec<Event>, egui::Modifiers),
}
