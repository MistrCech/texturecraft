//! A primary drag across toggle rows applies the state chosen at the first control

use egui::{Context, Event, Id, IdMap, LayerId, PointerButton, Pos2, Rect, Response, Ui, WidgetText};

use crate::drag_toggle_kind::DragToggleKind;

#[derive(Clone, Copy)]
struct Control {
    id: Id,
    kind: DragToggleKind,
    layer: LayerId,
    sweep: Rect,
    on: bool,
}

#[derive(Clone)]
struct Gesture {
    source: Control,
    origin: Pos2,
    last: Option<Pos2>,
    time: f64,
    dragging: bool,
}

#[derive(Clone, Default)]
struct Toggles {
    frame: Option<u64>,
    pass: u64,
    controls: Vec<Control>,
    gesture: Option<Gesture>,
    values: IdMap<bool>,
}

/// Keep egui's checkbox layout, focus, and click behavior, and let a drag change the same value.
pub(crate) fn checkbox(ui: &mut Ui, on: &mut bool, label: impl Into<WidgetText>) -> Response {
    checkbox_enabled(ui, true, on, label)
}

pub(crate) fn checkbox_enabled(ui: &mut Ui, enabled: bool, on: &mut bool, label: impl Into<WidgetText>) -> Response {
    let response = ui.add_enabled(enabled, egui::Checkbox::new(on, label.into()));
    checkbox_response(ui, response, on)
}

/// Apply a sweep over the previous layout even when the checkbox disappears this frame.
pub(crate) fn checkbox_visible(ui: &mut Ui, visible: bool, on: &mut bool, label: impl Into<WidgetText>) {
    if visible {
        checkbox(ui, on, label);
    } else {
        let id = ui.next_auto_id();
        ui.skip_ahead_auto_ids(1);
        if ui.is_enabled() {
            let ctx = ui.ctx();
            let state_id = frame_state(ctx);
            ui.data_mut(|data| {
                if let Some(value) = data.get_temp_mut_or_default::<Toggles>(state_id).values.get(&id) {
                    *on = *value;
                }
            });
        }
    }
}

pub(crate) fn checkbox_response(ui: &Ui, mut response: Response, on: &mut bool) -> Response {
    if let Some(value) = swept(ui, &response, DragToggleKind::Checkbox, *on, response.interact_rect)
        && *on != value
    {
        *on = value;
        response.mark_changed();
        ui.ctx().accesskit_node_builder(response.id, |node| {
            node.set_toggled(if value { egui::accesskit::Toggled::True } else { egui::accesskit::Toggled::False });
        });
    }
    response
}

/// The new value for a hand-drawn checkbox or eye, including an ordinary mouse or keyboard click.
pub(crate) fn value(ui: &Ui, response: &Response, kind: DragToggleKind, on: bool) -> Option<bool> {
    value_in(ui, response, kind, on, response.interact_rect)
}

/// Let a list's checkbox column take drag hits for the whole row without enlarging its click target.
pub(crate) fn value_in(ui: &Ui, response: &Response, kind: DragToggleKind, on: bool, hit: Rect) -> Option<bool> {
    let clicked = response.enabled() && response.clicked();
    match swept(ui, response, kind, on ^ clicked, hit) {
        Some(value) => (on != value).then_some(value),
        None => clicked.then_some(!on),
    }
}

fn swept(ui: &Ui, response: &Response, kind: DragToggleKind, on: bool, hit: Rect) -> Option<bool> {
    if !response.enabled() || !response.visible() {
        return None;
    }

    // Reserve the drag from scroll areas and draggable rows, retaining the original click response
    let _ = response.interact(egui::Sense::drag());
    let ctx = ui.ctx();
    let pass = ctx.cumulative_pass_nr();
    let id = frame_state(ctx);

    let global = |rect: Rect| {
        let clipped = rect.intersect(ui.clip_rect());
        ctx.layer_transform_to_global(response.layer_id).map_or(clipped, |transform| transform * clipped)
    };
    let sweep = global(hit);
    let value = ui.data_mut(|data| {
        let toggles = data.get_temp_mut_or_default::<Toggles>(id);
        if pass != toggles.pass {
            toggles.controls.clear();
            toggles.pass = pass;
        }
        let value = toggles.values.get(&response.id).copied();
        toggles.controls.push(Control { id: response.id, kind, layer: response.layer_id, sweep, on: value.unwrap_or(on) });
        value
    });
    if value.is_some_and(|value| value != on) {
        ctx.request_repaint();
    }
    value
}

/// Replay input once per frame against the previously drawn controls.
fn frame_state(ctx: &Context) -> Id {
    let frame = ctx.cumulative_frame_nr();
    let id = Id::unique(("drag_toggle", ctx.viewport_id()));
    let old = ctx.data_mut(|data| {
        let toggles = data.get_temp_mut_or_default::<Toggles>(id);
        (toggles.frame != Some(frame)).then(|| std::mem::take(toggles))
    });
    if let Some(mut toggles) = old {
        toggles.begin_frame(ctx, frame);
        ctx.data_mut(|data| data.insert_temp(id, toggles));
    }
    id
}

impl Toggles {
    fn begin_frame(&mut self, ctx: &Context, frame: u64) {
        self.values.clear();
        let consecutive = self.frame == frame.checked_sub(1);
        self.frame = Some(frame);
        let focused = ctx.input(|input| input.focused);
        if !consecutive || !focused {
            self.gesture = None;
            self.controls.clear();
            return;
        }

        // Egui hit-tests the previous layout. Replay the same layout in input order so the
        // next press sees all changes from the previous sweep, regardless of widget draw order
        let (events, time, held) = ctx.input(|i| {
            let events: Vec<_> = i
                .raw
                .events
                .iter()
                .filter(|e| matches!(e, Event::PointerMoved(_) | Event::PointerGone | Event::PointerButton { button: PointerButton::Primary, .. }))
                .cloned()
                .collect();
            (events, i.time, i.pointer.primary_down())
        });
        let options = ctx.options(|o| o.input_options);
        let release = events.iter().position(|event| matches!(event, Event::PointerButton { pressed: false, .. }));
        let compound = release.is_some_and(|index| events[index + 1..].iter().any(|event| matches!(event, Event::PointerButton { pressed: true, .. })));
        if !held && release.is_none() {
            self.gesture = None;
        }
        for event in events {
            match event {
                Event::PointerButton { pos, button: PointerButton::Primary, pressed: true, .. } => {
                    self.gesture = self.source_at(ctx, pos).map(|source| Gesture { source, origin: pos, last: Some(pos), time, dragging: false });
                }
                Event::PointerMoved(pos) | Event::PointerButton { pos, button: PointerButton::Primary, pressed: false, .. } => {
                    if let Some(gesture) = &mut self.gesture {
                        gesture.move_to(ctx, pos, options.max_click_dist, &self.controls, &mut self.values);
                    }
                    if matches!(event, Event::PointerButton { .. })
                        && let Some(gesture) = self.gesture.take()
                        && compound
                        && !gesture.dragging
                        && time - gesture.time <= options.max_click_duration
                    {
                        // A compound batch can contain more clicks than egui's single clicked widget
                        self.values.insert(gesture.source.id, !gesture.source.on);
                    }
                }
                Event::PointerGone => {
                    if let Some(gesture) = &mut self.gesture {
                        gesture.last = None;
                    }
                }
                _ => {}
            }
        }
        self.controls.clear();
    }

    fn source_at(&self, ctx: &Context, pos: Pos2) -> Option<Control> {
        let (_, clicked, _) = ctx.widgets_at(ctx.viewport_id(), pos)?;
        let id = clicked?;
        let layer = ctx.layer_id_at(pos)?;
        let source = self.controls.iter().find(|c| c.id == id && c.layer == layer)?;
        Some(Control { on: self.values.get(&id).copied().unwrap_or(source.on), ..*source })
    }
}

impl Gesture {
    fn move_to(&mut self, ctx: &Context, pos: Pos2, max_click_dist: f32, controls: &[Control], values: &mut IdMap<bool>) {
        let mut from = self.last.replace(pos);
        if !self.dragging {
            if self.origin.distance(pos) <= max_click_dist {
                return;
            }
            self.dragging = true;
            from = from.map(|_| self.origin);
            values.insert(self.source.id, !self.source.on);
        }
        if from == Some(pos) {
            return;
        }
        let from = from.unwrap_or(pos);
        for control in controls {
            if control.kind == self.source.kind
                && control.layer == self.source.layer
                && control.sweep.is_positive()
                && crosses(control.sweep, from, pos)
                && ctx.layer_id_at(control.sweep.center()) == Some(control.layer)
            {
                values.insert(control.id, !self.source.on);
            }
        }
    }
}

/// A pointer can cross several controls between two frames.
fn crosses(rect: Rect, from: Pos2, to: Pos2) -> bool {
    if !rect.intersects(Rect::from_two_pos(from, to)) {
        return false;
    }

    // Test the separating axis perpendicular to the drag
    let normal = (to - from).rot90();
    (rect.center() - from).dot(normal).abs() <= (rect.size() * 0.5).dot(normal.abs())
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Modifiers, pos2, vec2};
    use egui_kittest::Harness;
    use egui_kittest::kittest::Queryable;

    #[test]
    fn a_press_inside_the_native_checkbox_hit_radius_can_start_a_sweep() {
        let mut harness = Harness::builder().with_size(vec2(300.0, 160.0)).build_ui_state(
            |ui, toggles| {
                checkbox(ui, &mut toggles[0], "First");
                checkbox(ui, &mut toggles[1], "Second");
            },
            [false, false],
        );
        harness.run_steps(2);
        let first = harness.get_by_label("First").rect();
        let second = harness.get_by_label("Second").rect().center();
        let press = pos2(first.right() + 1.0, first.center().y);
        let hit = |pos| harness.ctx.widgets_at(harness.ctx.viewport_id(), pos).and_then(|(_, click, _)| click);
        let id = hit(first.center()).unwrap();
        let rect = harness.ctx.widget_rect_last_pass(id).unwrap().interact_rect;
        assert!(!rect.contains(press), "the pointer is outside the actual checkbox bounds");
        assert_eq!(hit(press), Some(id), "egui accepts the press near the checkbox");

        for (pos, pressed) in [(press, true), (second, false)] {
            harness.event(Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
            harness.run_steps(1);
        }

        assert_eq!(*harness.state(), [true, true]);
    }
}
