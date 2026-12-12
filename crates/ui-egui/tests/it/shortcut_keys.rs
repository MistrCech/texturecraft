//! Key presses run the commands bound to exactly that chord.

use egui::{Event, Key, Modifiers, OutputCommand};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable as _;
use texturecraft_ui_egui::TextureCraftApp;
use texturecraft_ui_egui::docking::Panel;
use texturecraft_ui_egui::state::ViewLayout;

fn harness() -> Harness<'static, TextureCraftApp> {
    let session = texturecraft_engine::sample_session(256, 64).unwrap();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1600.0, 960.0))
        .with_context_setup(texturecraft_ui_egui::framework::install_headless)
        .build_eframe(|cc| TextureCraftApp::new(cc, session));
    h.run_steps(4);
    h
}

fn press(key: Key, modifiers: Modifiers, repeat: bool) -> Event {
    Event::Key { key, physical_key: None, pressed: true, repeat, modifiers }
}

fn hidden(h: &Harness<'_, TextureCraftApp>) -> bool {
    h.state().ui.hide_ui
}

#[test]
fn a_bound_key_runs_its_command() {
    let mut h = harness();
    h.event(press(Key::Tab, Modifiers::NONE, false));
    h.run_steps(2);
    assert!(hidden(&h), "Tab hides the UI");
}

#[test]
fn extra_shift_or_alt_does_not_run_a_plain_key_shortcut() {
    let mut h = harness();
    h.event(press(Key::Tab, Modifiers::SHIFT, false));
    h.event(press(Key::Tab, Modifiers::ALT, false));
    h.run_steps(2);
    assert!(!hidden(&h));
}

#[test]
fn a_held_key_runs_its_command_again() {
    let mut h = harness();
    // Tab also moves egui's keyboard focus, and a focused text field stops the second press.
    h.state_mut().ui.keymap.insert("ui.hideUi".into(), "F7".into());
    h.run_steps(2);
    h.event(press(Key::F7, Modifiers::NONE, false));
    h.run_steps(2);
    assert!(hidden(&h));
    h.event(press(Key::F7, Modifiers::NONE, true));
    h.run_steps(2);
    assert!(!hidden(&h), "the repeat toggled it back");
}

#[test]
fn browser_capture_follows_redo_changes_in_the_stored_keymap() {
    use texturecraft_ui_egui::keymap::{Keymap, captured, sync_captured};

    let mut keymap = Keymap::from([("edit.undo".into(), String::new())]);
    let redo_modifiers = Modifiers::COMMAND | Modifiers::SHIFT;

    sync_captured(&keymap);
    assert!(captured(redo_modifiers, Key::Z));

    keymap.insert("edit.redo".into(), String::new());
    sync_captured(&keymap);
    assert!(!captured(redo_modifiers, Key::Z));

    // Fill the shared resolver before the saved file command is admitted
    for index in 0..craft_keymap::MAX_COMMANDS {
        keymap.insert(format!("expired.{index}"), String::new());
    }
    keymap.insert("file.save".into(), "Ctrl+Shift+Z".into());
    sync_captured(&keymap);

    assert!(!captured(redo_modifiers, Key::Z), "an ignored binding leaves the browser shortcut free");

    sync_captured(&Keymap::new());
    assert!(captured(redo_modifiers, Key::Z), "reset restores capture");
}

#[test]
fn ctrl_shift_z_redoes_the_undone_step() {
    let mut harness = harness();
    texturecraft_engine::execute(&mut harness.state_mut().session, "layer.add.fill", &serde_json::Value::Null).unwrap();
    let labels_after_add = harness.state().session.history_labels();

    harness.state_mut().session.undo().unwrap();
    harness.run_steps(2);

    assert_ne!(harness.state().session.history_labels(), labels_after_add, "the step is undone");

    harness.event(press(Key::Z, Modifiers::COMMAND | Modifiers::SHIFT, false));
    harness.run_steps(2);

    assert_eq!(harness.state().session.history_labels(), labels_after_add);
}

#[test]
fn a_shortcut_stored_in_the_settings_replaces_the_default() {
    let mut h = harness();
    assert_ne!(h.state().ui.layout, ViewLayout::Only3D);
    h.state_mut().ui.keymap.insert("ui.layout.3d".into(), "Ctrl+Shift+H".into());
    h.run_steps(2);
    h.event(press(Key::F2, Modifiers::NONE, false));
    h.run_steps(2);
    assert_ne!(h.state().ui.layout, ViewLayout::Only3D, "the default no longer runs it");
    h.event(press(Key::H, Modifiers::COMMAND | Modifiers::SHIFT, false));
    h.run_steps(2);
    assert_eq!(h.state().ui.layout, ViewLayout::Only3D);
}

#[test]
fn copy_with_a_log_line_selected_puts_its_text_on_the_clipboard() {
    let mut h = harness();
    h.state_mut().session.log.push("a line to copy".into());
    h.state_mut().ui.dock.focus(Panel::Log);
    h.run_steps(4);
    let line = h.get_all_by_label("[TextureCraft] a line to copy").next().unwrap().rect();
    h.get_all_by_label("[TextureCraft] a line to copy").next().unwrap().click();
    h.run_steps(2);
    h.hover_at(line.center());
    h.step();
    h.event(Event::Copy);
    h.step();
    let last_copied = h.output().platform_output.commands.iter().rev().find_map(|c| match c {
        OutputCommand::CopyText(text) => Some(text.clone()),
        _ => None,
    });
    assert_eq!(last_copied.as_deref(), Some("[TextureCraft] a line to copy"), "the selected line is the last text copied");
}

#[test]
fn a_pasted_image_counts_as_the_paste_shortcut() {
    let mut h = harness();
    let before = h.state().session.doc.project.layers.len();
    h.event(Event::Copy);
    h.run_steps(3);
    assert!(h.state().session.clipboard.is_some());
    let image = std::sync::Arc::new(egui::ColorImage::filled([1, 1], egui::Color32::WHITE));
    h.event(Event::PasteImage(image));
    h.run_steps(3);
    assert!(h.state().session.doc.project.layers.len() > before, "the paste ran layer.paste");
}

#[test]
fn a_command_without_a_default_key_runs_from_the_key_it_is_bound_to() {
    let mut h = harness();
    let before = h.state().session.doc.project.layers.len();
    h.event(press(Key::F7, Modifiers::NONE, false));
    h.run_steps(2);
    assert_eq!(h.state().session.doc.project.layers.len(), before, "F7 is free");
    h.state_mut().ui.keymap.insert("layer.add.fill".into(), "F7".into());
    h.run_steps(2);
    h.event(press(Key::F7, Modifiers::NONE, false));
    h.run_steps(2);
    assert_eq!(h.state().session.doc.project.layers.len(), before + 1, "F7 added a fill layer");
}

#[test]
fn ctrl_shift_v_pastes_the_copied_layer_as_an_instance_only_when_one_is_copied() {
    let mut h = harness();
    let paste_instance = Modifiers::COMMAND | Modifiers::SHIFT;
    let layers_before = h.state().session.doc.project.layers.len();

    h.event(press(Key::V, paste_instance, false));
    h.run_steps(2);

    assert_eq!(h.state().session.doc.project.layers.len(), layers_before, "nothing is copied, so the key does nothing");

    texturecraft_engine::execute(&mut h.state_mut().session, "layer.copy", &serde_json::Value::Null).unwrap();
    h.run_steps(2);
    h.event(press(Key::V, paste_instance, false));
    h.run_steps(2);

    let session = &h.state().session;
    assert_eq!(session.doc.project.layers.len(), layers_before + 1);
    assert!(
        session.selected_layer().is_some_and(|layer| session.doc.project.layer(layer).is_ok_and(|layer| layer.instance_source().is_some())),
        "the new layer is an instance"
    );
}
