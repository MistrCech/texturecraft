//! A primary drag across toggle rows applies the state chosen at the first control

use egui::{Context, Event, Id, IdMap, LayerId, PointerButton, Pos2, Rect, Response, Ui, WidgetText};

use crate::drag_toggle_kind::DragToggleKind;

#[derive(Clone, Copy)]
struct Control {
    id: Id,
    kind: DragToggleKind,
    layer: LayerId,
    click: Rect,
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
    let frame = ctx.cumulative_frame_nr();
    let pass = ctx.cumulative_pass_nr();
    let id = Id::unique(("drag_toggle", ctx.viewport_id()));
    let old = ui.data_mut(|data| {
        let toggles = data.get_temp_mut_or_default::<Toggles>(id);
        (toggles.frame != Some(frame)).then(|| std::mem::take(toggles))
    });
    if let Some(mut toggles) = old {
        toggles.begin_frame(ctx, frame);
        ui.data_mut(|data| data.insert_temp(id, toggles));
    }

    let global = |rect: Rect| {
        let clipped = rect.intersect(ui.clip_rect());
        ctx.layer_transform_to_global(response.layer_id).map_or(clipped, |transform| transform * clipped)
    };
    let click = global(response.interact_rect);
    let sweep = global(hit);
    let value = ui.data_mut(|data| {
        let toggles = data.get_temp_mut_or_default::<Toggles>(id);
        if pass != toggles.pass {
            toggles.controls.clear();
            toggles.pass = pass;
        }
        let value = toggles.values.get(&response.id).copied();
        toggles.controls.push(Control { id: response.id, kind, layer: response.layer_id, click, sweep, on: value.unwrap_or(on) });
        value
    });
    if value.is_some_and(|value| value != on) {
        ctx.request_repaint();
    }
    value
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
        let mut released = false;
        let compound = events.iter().any(|event| match event {
            Event::PointerButton { button: PointerButton::Primary, pressed, .. } if *pressed => released,
            Event::PointerButton { button: PointerButton::Primary, .. } => {
                released = true;
                false
            }
            _ => false,
        });

        let single_held_press = held && !released;
        for event in events {
            match event {
                Event::PointerButton { pos, button: PointerButton::Primary, pressed: true, .. } => {
                    let layer = ctx.layer_id_at(pos);
                    self.gesture = self
                        .controls
                        .iter()
                        .rev()
                        .find(|c| {
                            Some(c.layer) == layer
                                && c.click.contains(pos)
                                && (!single_held_press || ctx.read_response(c.id).is_some_and(|r| r.is_pointer_button_down_on()))
                        })
                        .map(|source| {
                            let mut source = *source;
                            source.on = self.values.get(&source.id).copied().unwrap_or(source.on);
                            Gesture { source, origin: pos, last: Some(pos), time, dragging: false }
                        });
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
                        && gesture.source.click.contains(pos)
                        && ctx.layer_id_at(pos) == Some(gesture.source.layer)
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
}

impl Gesture {
    fn move_to(&mut self, ctx: &Context, pos: Pos2, max_click_dist: f32, controls: &[Control], values: &mut IdMap<bool>) {
        let mut from = self.last.replace(pos).unwrap_or(pos);
        if !self.dragging {
            if self.origin.distance(pos) <= max_click_dist {
                return;
            }
            self.dragging = true;
            from = self.origin;
            values.insert(self.source.id, !self.source.on);
        }
        if from == pos {
            return;
        }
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
