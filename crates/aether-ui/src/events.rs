//! Pointer hit-testing and interaction state machine producing retained [`UiEvent`]s.

use serde::{Deserialize, Serialize};

use crate::layout::{UiLayoutTree, UiRect};
use crate::model::{UiDocument, UiNodeId, UiWidget};

/// High-level interaction events emitted when pointer input manipulates retained widgets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum UiEvent {
    Clicked {
        node_id: UiNodeId,
        signal: String,
    },
    ValueChanged {
        node_id: UiNodeId,
        signal: String,
        value: f32,
    },
    Toggled {
        node_id: UiNodeId,
        signal: String,
        checked: bool,
    },
}

/// Persistent hover, press, and focus state across frames.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UiInteractionState {
    pub hovered: Option<UiNodeId>,
    pub pressed: Option<UiNodeId>,
    pub focused: Option<UiNodeId>,
}

fn is_interactive(widget: &UiWidget) -> bool {
    matches!(
        widget,
        UiWidget::Button { .. } | UiWidget::Slider { .. } | UiWidget::CheckBox { .. }
    )
}

fn slider_value_at_pointer(rect: UiRect, px: f32, min: f32, max: f32) -> f32 {
    let t = if rect.w > 1e-5 {
        ((px - rect.x) / rect.w).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let lo = min.min(max);
    let hi = min.max(max);
    (min + (max - min) * t).clamp(lo, hi)
}

fn update_slider_if_changed(
    doc: &mut UiDocument,
    layout: &UiLayoutTree,
    node_id: UiNodeId,
    px: f32,
    events: &mut Vec<UiEvent>,
) {
    let Some(rect) = layout.rects.get(&node_id).copied() else {
        return;
    };
    let Some(node) = doc.find_node_mut(node_id) else {
        return;
    };
    if let UiWidget::Slider {
        value,
        min,
        max,
        signal,
        ..
    } = &mut node.widget
    {
        let next = slider_value_at_pointer(rect, px, *min, *max);
        if (next - *value).abs() > 1e-6 {
            *value = next;
            events.push(UiEvent::ValueChanged {
                node_id,
                signal: signal.clone(),
                value: next,
            });
        }
    }
}

/// Processes pointer state for a single frame against the computed layout tree.
///
/// Mutates interactive widget state in `doc` (slider values and checkbox toggles) and returns
/// all resulting [`UiEvent`]s.
pub fn process_pointer_events(
    doc: &mut UiDocument,
    layout: &UiLayoutTree,
    state: &mut UiInteractionState,
    pointer_pos: [f32; 2],
    mouse_down: bool,
    just_pressed: bool,
    just_released: bool,
) -> Vec<UiEvent> {
    let [px, py] = pointer_pos;
    let mut events = Vec::new();

    // Hit-test topmost interactive visible widget first.
    let hit = layout.draw_order.iter().rev().copied().find(|id| {
        let Some(rect) = layout.rects.get(id) else {
            return false;
        };
        if !rect.contains(px, py) {
            return false;
        }
        doc.find_node(*id)
            .is_some_and(|node| node.style.visible && is_interactive(&node.widget))
    });

    state.hovered = hit;

    if just_pressed {
        state.pressed = hit;
        state.focused = hit;
        if let Some(id) = hit {
            update_slider_if_changed(doc, layout, id, px, &mut events);
        }
    } else if mouse_down {
        if let Some(pressed_id) = state.pressed {
            update_slider_if_changed(doc, layout, pressed_id, px, &mut events);
        }
    }

    if just_released {
        if let Some(pressed_id) = state.pressed.take() {
            // Ensure sliders capture the final drag coordinate on release frame.
            update_slider_if_changed(doc, layout, pressed_id, px, &mut events);

            if hit == Some(pressed_id) {
                if let Some(node) = doc.find_node_mut(pressed_id) {
                    match &mut node.widget {
                        UiWidget::Button { signal, .. } => {
                            events.push(UiEvent::Clicked {
                                node_id: pressed_id,
                                signal: signal.clone(),
                            });
                        }
                        UiWidget::CheckBox {
                            checked, signal, ..
                        } => {
                            *checked = !*checked;
                            events.push(UiEvent::Toggled {
                                node_id: pressed_id,
                                signal: signal.clone(),
                                checked: *checked,
                            });
                        }
                        _ => {}
                    }
                }
            }
        }
    } else if !mouse_down && !just_pressed {
        state.pressed = None;
    }

    events
}
