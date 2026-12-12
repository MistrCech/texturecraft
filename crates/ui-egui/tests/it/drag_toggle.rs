use egui::{Event, Modifiers, PointerButton, Pos2, Role};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use texturecraft_engine::core::TextureSet;
use texturecraft_ui_egui::TextureCraftApp;
use texturecraft_ui_egui::docking::Panel;
use texturecraft_ui_egui::state::Mode;

fn bake_sets() -> Harness<'static, TextureCraftApp> {
    let mut session = texturecraft_engine::sample_session(256, 64).unwrap();
    session.doc.project.texture_sets.push(TextureSet::new("Third set", 2, 64));
    for (index, set) in session.doc.project.texture_sets.iter_mut().enumerate() {
        set.visible = index != 1;
        set.bake.common.is_enabled = index != 1;
        set.uv_tiles.clear();
    }

    let mut harness = Harness::builder()
        .with_size(egui::vec2(1600.0, 1500.0))
        .with_context_setup(texturecraft_ui_egui::framework::install_headless)
        .build_eframe(|context| TextureCraftApp::new(context, session));
    harness.state_mut().ui.mode = Mode::Baking;
    harness.run_steps(4);
    harness.state_mut().ui.dock.focus(Panel::TextureSetList);
    harness.run_steps(3);
    harness
}

// The app's input filter distributes button events across frames. Draw the same bake panel
// directly when testing events delivered together by egui
fn unfiltered_bake_sets() -> Harness<'static, TextureCraftApp> {
    let app = bake_sets().into_state();
    let mut harness = Harness::builder()
        .with_size(egui::vec2(640.0, 480.0))
        .with_context_setup(texturecraft_ui_egui::theme::install)
        .build_ui_state(|ui, app| texturecraft_ui_egui::bake_mode::texture_sets(app, ui), app);
    harness.run_steps(3);
    harness
}

fn eyes(harness: &Harness<'_, TextureCraftApp>) -> [Pos2; 3] {
    let mut positions: Vec<_> = harness.get_all_by_label("Show or hide the texture set").map(|node| node.rect().center()).collect();
    positions.sort_by(|first, second| first.y.total_cmp(&second.y));
    positions.try_into().expect("one eye per texture set")
}

fn bake_checks(harness: &Harness<'_, TextureCraftApp>) -> [Pos2; 3] {
    eyes(harness).map(|eye| {
        harness
            .get_all_by_role(Role::CheckBox)
            .map(|node| node.rect())
            .filter(|check| check.y_range().contains(eye.y) && check.left() > eye.x)
            .min_by(|first, second| first.left().total_cmp(&second.left()))
            .expect("an Include in Bake checkbox just right of the eye")
            .center()
    })
}

fn button(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE }
}

fn batch(harness: &mut Harness<'_, TextureCraftApp>, events: impl IntoIterator<Item = Event>) {
    // Harness::event schedules a separate frame per event; raw input delivers one backend batch
    let events: Vec<_> = events.into_iter().collect();
    harness.input_mut().events.extend(events.iter().cloned());
    harness.step();
    assert_eq!(harness.ctx.input(|i| i.raw.events.clone()), events, "the panel received this exact batch in a single frame");
}

fn start(harness: &mut Harness<'_, TextureCraftApp>, at: Pos2) {
    harness.hover_at(at);
    harness.run_steps(1);
    harness.event(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    harness.run_steps(1);
}

fn release(harness: &mut Harness<'_, TextureCraftApp>, at: Pos2) {
    harness.event(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    harness.run_steps(2);
}

fn visibility(harness: &Harness<'_, TextureCraftApp>) -> Vec<bool> {
    harness.state().session.doc.project.texture_sets.iter().map(|set| set.visible).collect()
}

fn included(harness: &Harness<'_, TextureCraftApp>) -> Vec<bool> {
    harness.state().session.doc.project.texture_sets.iter().map(|set| set.bake.common.is_enabled).collect()
}

#[test]
fn dragging_bake_eyes_hides_and_shows_crossed_sets_without_changing_bake_inclusion() {
    let mut harness = bake_sets();
    let [first, middle, last] = eyes(&harness);

    start(&mut harness, first);
    harness.hover_at(middle);
    harness.run_steps(1);
    harness.hover_at(last);
    harness.run_steps(1);
    harness.hover_at(first);
    release(&mut harness, first);
    assert_eq!(visibility(&harness), [false, false, false]);

    start(&mut harness, last);
    harness.hover_at(first);
    release(&mut harness, first);

    assert_eq!(visibility(&harness), [true, true, true]);
    assert_eq!(included(&harness), [true, false, true]);
    assert_eq!(harness.state().session.ts(), 0, "editing visibility does not select a different set");
}

#[test]
fn dragging_bake_inclusion_crosses_rows_on_the_release_frame() {
    let mut harness = bake_sets();
    let [first, _, last] = bake_checks(&harness);

    start(&mut harness, last);
    harness.hover_at(first);
    release(&mut harness, first);

    assert_eq!(included(&harness), [false, false, false]);
    assert_eq!(visibility(&harness), [true, false, true]);
}

#[test]
fn a_bake_inclusion_click_still_changes_only_its_set() {
    let mut harness = bake_sets();
    let [_, middle, _] = bake_checks(&harness);

    start(&mut harness, middle);
    release(&mut harness, middle);

    assert_eq!(included(&harness), [true, true, true]);
    assert_eq!(visibility(&harness), [true, false, true]);
}

#[test]
fn hover_after_release_does_not_extend_an_eye_drag() {
    let mut harness = bake_sets();
    let [first, middle, last] = eyes(&harness);
    harness.state_mut().session.doc.project.texture_sets[1].visible = true;

    start(&mut harness, first);
    harness.hover_at(middle);
    harness.event(Event::PointerButton { pos: middle, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    harness.hover_at(last);
    harness.run_steps(2);

    assert_eq!(visibility(&harness), [false, false, true]);
}

#[test]
fn a_press_in_the_same_frame_as_release_uses_the_completed_eye_state() {
    let mut harness = unfiltered_bake_sets();
    let [first, middle, last] = eyes(&harness);
    harness.state_mut().session.doc.project.texture_sets[1].visible = true;

    start(&mut harness, first);
    batch(&mut harness, [Event::PointerMoved(middle), button(middle, false), button(middle, true)]);
    assert_eq!(visibility(&harness), [false, false, true], "the first sweep reached the new gesture's source");

    harness.hover_at(last);
    release(&mut harness, last);

    assert_eq!(visibility(&harness), [false, true, true]);
}

#[test]
fn a_click_after_a_sweep_in_one_frame_toggles_the_resulting_visibility() {
    let mut harness = unfiltered_bake_sets();
    let [first, middle, _] = eyes(&harness);
    harness.state_mut().session.doc.project.texture_sets[1].visible = true;

    start(&mut harness, first);
    batch(&mut harness, [Event::PointerMoved(middle), button(middle, false), button(middle, true), button(middle, false)]);

    assert_eq!(visibility(&harness), [false, true, true]);
}

#[test]
fn a_new_sweep_starts_from_the_previous_frames_clicked_eye_value() {
    let mut harness = unfiltered_bake_sets();
    let [first, middle, _] = eyes(&harness);
    start(&mut harness, first);
    batch(&mut harness, [button(first, false)]);
    assert_eq!(visibility(&harness), [false, false, true]);

    batch(&mut harness, [button(first, true)]);
    batch(&mut harness, [Event::PointerMoved(middle), button(middle, false)]);

    assert_eq!(visibility(&harness), [true, true, true]);
}

#[test]
fn batched_eye_clicks_allow_release_within_click_slop_outside_the_widget() {
    let mut harness = unfiltered_bake_sets();
    let [first, middle, _] = eyes(&harness);
    let rect = harness.get_all_by_label("Show or hide the texture set").find(|node| node.rect().contains(first)).unwrap().rect();
    let inside = egui::pos2(rect.right() - 1.0, first.y);
    let outside = egui::pos2(rect.right() + 1.0, first.y);

    batch(&mut harness, [button(inside, true), button(outside, false), button(middle, true), button(middle, false)]);

    assert_eq!(visibility(&harness), [false, true, true]);
}

#[test]
fn two_sweeps_in_one_frame_use_the_value_left_by_the_first_sweep() {
    let mut harness = unfiltered_bake_sets();
    let [first, middle, last] = eyes(&harness);
    harness.state_mut().session.doc.project.texture_sets[1].visible = true;
    harness.step();

    batch(
        &mut harness,
        [button(first, true), Event::PointerMoved(middle), button(middle, false), button(middle, true), Event::PointerMoved(last), button(last, false)],
    );

    assert_eq!(visibility(&harness), [false, true, true]);
}

#[test]
fn the_bake_window_drains_two_queued_sweeps_in_order() {
    let mut harness = bake_sets();
    let [first, middle, last] = eyes(&harness);
    harness.state_mut().session.doc.project.texture_sets[1].visible = true;
    harness.step();

    harness.input_mut().events.extend([
        button(first, true),
        Event::PointerMoved(middle),
        button(middle, false),
        button(middle, true),
        Event::PointerMoved(last),
        button(last, false),
    ]);
    harness.run_steps(4);

    assert_eq!(visibility(&harness), [false, true, true]);
}
