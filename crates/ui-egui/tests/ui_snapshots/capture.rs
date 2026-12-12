use std::path::Path;

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use texturecraft_ui_egui::TextureCraftApp;

/// Save the frame and its control tree without advancing the simulation.
pub(super) fn capture(harness: &mut Harness<'_, TextureCraftApp>, dir: &Path, name: &str) {
    let img = harness.render().unwrap_or_else(|e| panic!("{name}: {e}"));
    let path = dir.join(format!("{name}.png"));
    img.save(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));

    let control_roles = [egui::Role::Button, egui::Role::CheckBox, egui::Role::ComboBox, egui::Role::Slider, egui::Role::SpinButton, egui::Role::TextInput];
    let control_tree = control_roles
        .into_iter()
        .flat_map(|role| harness.query_all_by_role(role).map(move |control| (role, control)))
        .filter_map(|(role, control)| {
            let node = control.accesskit_node();
            node.label().map(|label| format!("{role:?} {label}: disabled={}, checked={:?}", node.is_disabled(), node.toggled()))
        })
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(dir.join(format!("{name}.txt")), control_tree).unwrap();
    eprintln!("wrote {}", path.display());
}
