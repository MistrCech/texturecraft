//! Shader Settings shows each of its settings once: the height strength lives in the texture set settings

use egui::{Event, Modifiers, PointerButton, Role, pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use texturecraft_ui_egui::TextureCraftApp;
use texturecraft_ui_egui::docking::Panel;

const WINDOW_SIZE: egui::Vec2 = egui::vec2(1600.0, 960.0);

/// Small texture and bake sizes keep the sample session fast; the panel doesn't depend on them
const TEXTURE_RESOLUTION: u32 = 256;
const BAKE_RESOLUTION: u32 = 64;

/// Frames for the first layout and fonts to settle
const STARTUP_FRAMES: usize = 4;

fn shader_panel() -> Harness<'static, TextureCraftApp> {
    let session = texturecraft_engine::sample_session(TEXTURE_RESOLUTION, BAKE_RESOLUTION).unwrap();
    let mut harness = Harness::builder()
        .with_size(WINDOW_SIZE)
        .with_context_setup(texturecraft_ui_egui::framework::install_headless)
        .build_eframe(|cc| TextureCraftApp::new(cc, session));

    // The labels below are English; a first run would speak the system's language
    harness.state_mut().ui.prefs.language = "en".into();
    harness.state_mut().ui.dock.focus(Panel::Shader);
    harness.run_steps(STARTUP_FRAMES);
    harness
}

#[test]
fn shader_settings_leave_the_height_strength_to_the_texture_set_settings() {
    let harness = shader_panel();
    assert!(harness.query_by_label("AO Intensity").is_some(), "the Shader Settings panel is shown");

    // Only Shader Settings can show the slider while Texture Set Settings is hidden
    assert!(!harness.state().ui.dock.is_visible(Panel::TextureSetSettings), "Texture Set Settings is behind Layers");
    assert!(harness.query_by_label("Height to normal strength").is_none());
}

#[test]
fn a_press_inside_the_native_checkbox_hit_radius_can_start_a_sweep() {
    let mut harness = shader_panel();
    harness.get_by_role_and_label(Role::Button, "Displacement & tessellation").click();
    harness.run_steps(STARTUP_FRAMES);
    let enable = harness.get_by_role_and_label(Role::CheckBox, "Enable").rect();
    let parallax = harness.get_by_label("Parallax occlusion (height channel)").rect().center();
    let hit = |pos| harness.ctx.widgets_at(harness.ctx.viewport_id(), pos).and_then(|(_, click, _)| click);
    let source = hit(enable.center()).unwrap();
    let target = harness.ctx.widget_rect_last_pass(source).unwrap();
    let rect = harness.ctx.layer_transform_to_global(target.layer_id).map_or(target.interact_rect, |transform| transform * target.interact_rect);
    let press = pos2(rect.right() + 1.0, rect.center().y);
    assert_eq!(hit(press), Some(source), "egui accepts the press one point beyond the widget");
    let display = &harness.state().session.doc.project.display;
    assert!(!display.displacement && !display.parallax);

    harness.hover_at(press);
    harness.run_steps(1);
    harness.event(Event::PointerButton { pos: press, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    harness.run_steps(1);
    harness.hover_at(parallax);
    harness.event(Event::PointerButton { pos: parallax, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    harness.run_steps(2);

    let display = &harness.state().session.doc.project.display;
    assert!(display.displacement && display.parallax);
}
