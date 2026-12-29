//! Action-based Input Map editor panel: action list, keyboard/mouse/gamepad binding chips,
//! interactive key capture rebinding, conflict detection warnings, and `.input.ron` persistence.

use std::collections::HashMap;
use std::path::Path;

use aether_core::{
    binding_display_label, ActionKind, GamepadButton, InputActionDef, InputBinding, InputConflict,
    InputMap, KeyCode, MouseButton,
};
use egui::{Button, Color32, ComboBox, CornerRadius, RichText, ScrollArea, Stroke, TextEdit};

use crate::state::EditorApp;
use crate::theme;

/// Editor state for the Input Action Mapper panel.
pub struct InputEditorState {
    pub map: InputMap,
    pub path: String,
    /// `(action_name, Some(slot_index))` to replace a binding, or `None` to append.
    pub rebinding: Option<(String, Option<usize>)>,
    pub new_action_name: String,
    pub new_action_kind: ActionKind,
    pub dirty: bool,
    pub status_msg: String,
}

impl Default for InputEditorState {
    fn default() -> Self {
        Self {
            map: InputMap::preset_default_gameplay(),
            path: "input/default_gameplay.input.ron".to_string(),
            rebinding: None,
            new_action_name: String::new(),
            new_action_kind: ActionKind::Digital,
            dirty: false,
            status_msg: "Default Gameplay input map ready".to_string(),
        }
    }
}

impl InputEditorState {
    /// Loads an `.input.ron` file from disk if valid.
    pub fn load_input_ron(&mut self, abs_path: &Path, rel_path: String) -> bool {
        if let Ok(map) = InputMap::load_ron(abs_path) {
            self.map = map;
            self.path = rel_path;
            self.rebinding = None;
            self.dirty = false;
            self.status_msg = format!("Loaded {}", self.path);
            true
        } else {
            false
        }
    }

    /// Resets the input map back to the default gameplay preset.
    pub fn reset_defaults(&mut self) {
        self.map = InputMap::preset_default_gameplay();
        self.rebinding = None;
        self.dirty = false;
        self.status_msg = "Reset to Default Gameplay bindings".to_string();
    }

    /// Adds a new named gameplay action if the name is non-empty.
    pub fn add_action(&mut self, name: &str, kind: ActionKind) -> bool {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return false;
        }
        self.map.add_action(InputActionDef {
            name: trimmed.to_string(),
            kind,
            bindings: Vec::new(),
        });
        self.dirty = true;
        self.status_msg = format!("Added action '{trimmed}'");
        true
    }

    /// Applies `binding` to the currently targeted rebind slot (or appends it).
    pub fn apply_rebind(&mut self, action_name: &str, slot: Option<usize>, binding: InputBinding) -> bool {
        let ok = if let Some(idx) = slot {
            if let Some(def) = self.map.get_action_mut(action_name) {
                if idx < def.bindings.len() {
                    def.bindings[idx] = binding.clone();
                    true
                } else {
                    def.bindings.push(binding.clone());
                    true
                }
            } else {
                false
            }
        } else {
            self.map.add_binding(action_name, binding.clone())
        };
        if ok {
            self.dirty = true;
            self.status_msg = format!(
                "Bound '{action_name}' -> {}",
                binding_display_label(&binding)
            );
            self.rebinding = None;
        }
        ok
    }

    /// Returns all currently detected binding conflicts across distinct actions.
    pub fn conflicts(&self) -> Vec<InputConflict> {
        self.map.find_conflicts()
    }
}

fn kind_badge(kind: ActionKind) -> (&'static str, Color32) {
    match kind {
        ActionKind::Digital => ("DIGITAL", theme::ACCENT_CYAN),
        ActionKind::Axis1D => ("AXIS 1D", theme::ACCENT_VIOLET),
        ActionKind::Axis2D => ("AXIS 2D", theme::ACCENT_AMBER),
    }
}

fn binding_chip_color(binding: &InputBinding) -> Color32 {
    match binding {
        InputBinding::Key(_) => theme::ACCENT_CYAN,
        InputBinding::Mouse(_) => theme::ACCENT_VIOLET,
        InputBinding::GamepadButton { .. } | InputBinding::GamepadAxis { .. } => {
            theme::ACCENT_GREEN
        }
        InputBinding::Composite1D { .. } | InputBinding::Composite2D { .. } => theme::ACCENT_AMBER,
    }
}

fn egui_key_to_aether(key: egui::Key) -> Option<KeyCode> {
    Some(match key {
        egui::Key::A => KeyCode::A,
        egui::Key::B => KeyCode::B,
        egui::Key::C => KeyCode::C,
        egui::Key::D => KeyCode::D,
        egui::Key::E => KeyCode::E,
        egui::Key::F => KeyCode::F,
        egui::Key::G => KeyCode::G,
        egui::Key::H => KeyCode::H,
        egui::Key::I => KeyCode::I,
        egui::Key::J => KeyCode::J,
        egui::Key::K => KeyCode::K,
        egui::Key::L => KeyCode::L,
        egui::Key::M => KeyCode::M,
        egui::Key::N => KeyCode::N,
        egui::Key::O => KeyCode::O,
        egui::Key::P => KeyCode::P,
        egui::Key::Q => KeyCode::Q,
        egui::Key::R => KeyCode::R,
        egui::Key::S => KeyCode::S,
        egui::Key::T => KeyCode::T,
        egui::Key::U => KeyCode::U,
        egui::Key::V => KeyCode::V,
        egui::Key::W => KeyCode::W,
        egui::Key::X => KeyCode::X,
        egui::Key::Y => KeyCode::Y,
        egui::Key::Z => KeyCode::Z,
        egui::Key::Num0 => KeyCode::Num0,
        egui::Key::Num1 => KeyCode::Num1,
        egui::Key::Num2 => KeyCode::Num2,
        egui::Key::Num3 => KeyCode::Num3,
        egui::Key::Num4 => KeyCode::Num4,
        egui::Key::Num5 => KeyCode::Num5,
        egui::Key::Num6 => KeyCode::Num6,
        egui::Key::Num7 => KeyCode::Num7,
        egui::Key::Num8 => KeyCode::Num8,
        egui::Key::Num9 => KeyCode::Num9,
        egui::Key::Space => KeyCode::Space,
        egui::Key::Enter => KeyCode::Enter,
        egui::Key::Escape => KeyCode::Escape,
        egui::Key::ArrowUp => KeyCode::Up,
        egui::Key::ArrowDown => KeyCode::Down,
        egui::Key::ArrowLeft => KeyCode::Left,
        egui::Key::ArrowRight => KeyCode::Right,
        egui::Key::Tab => KeyCode::Tab,
        egui::Key::Backspace => KeyCode::Backspace,
        egui::Key::Delete => KeyCode::Delete,
        egui::Key::F1 => KeyCode::F1,
        egui::Key::F2 => KeyCode::F2,
        egui::Key::F3 => KeyCode::F3,
        egui::Key::F4 => KeyCode::F4,
        egui::Key::F5 => KeyCode::F5,
        egui::Key::F6 => KeyCode::F6,
        egui::Key::F7 => KeyCode::F7,
        egui::Key::F8 => KeyCode::F8,
        egui::Key::F9 => KeyCode::F9,
        egui::Key::F10 => KeyCode::F10,
        egui::Key::F11 => KeyCode::F11,
        egui::Key::F12 => KeyCode::F12,
        _ => return None,
    })
}

/// Renders the Input Map dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    // Capture live keypress while actively rebinding.
    if let Some((action_name, slot)) = app.input_editor.rebinding.clone() {
        let mut cancel = false;
        let mut captured: Option<InputBinding> = None;
        ui.input(|i| {
            for ev in &i.events {
                if let egui::Event::Key {
                    key,
                    pressed: true,
                    repeat: false,
                    ..
                } = ev
                {
                    if *key == egui::Key::Escape {
                        cancel = true;
                        break;
                    }
                    if let Some(code) = egui_key_to_aether(*key) {
                        captured = Some(InputBinding::Key(code));
                        break;
                    }
                }
            }
        });
        if cancel {
            app.input_editor.rebinding = None;
            app.input_editor.status_msg = "Rebind cancelled".to_string();
        } else if let Some(binding) = captured {
            app.input_editor.apply_rebind(&action_name, slot, binding);
        }
    }

    let conflicts = app.input_editor.conflicts();
    let mut conflict_by_action: HashMap<String, Vec<String>> = HashMap::new();
    for c in &conflicts {
        for act in &c.actions {
            let others: Vec<&str> = c
                .actions
                .iter()
                .filter(|other| *other != act)
                .map(String::as_str)
                .collect();
            conflict_by_action
                .entry(act.clone())
                .or_default()
                .push(format!("{} ↔ {}", c.binding_label, others.join(", ")));
        }
    }

    let mut save_requested = false;
    theme::header_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            theme::badge(ui, "INPUT", theme::ACCENT_CYAN);
            ui.label(
                RichText::new(&app.input_editor.map.name)
                    .strong()
                    .color(theme::TEXT_PRIMARY)
                    .size(12.0),
            );
            if conflicts.is_empty() {
                theme::badge(ui, "0 Conflicts", theme::ACCENT_GREEN);
            } else {
                theme::badge(
                    ui,
                    &format!("{} Conflict(s)", conflicts.len()),
                    theme::ACCENT_RED,
                );
            }
            if app.input_editor.dirty {
                theme::badge(ui, "UNSAVED", theme::ACCENT_AMBER);
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Reset Defaults").clicked() {
                    app.input_editor.reset_defaults();
                    app.set_toast("Reset input bindings to defaults");
                }
                if ui
                    .add(
                        Button::new(RichText::new("Save .input.ron").size(10.5).color(theme::ACCENT_CYAN))
                            .fill(theme::BG_CARD),
                    )
                    .clicked()
                {
                    save_requested = true;
                }
            });
        });
    });

    if save_requested {
        let rel = app.input_editor.path.clone();
        let abs = app.assets.resolve_path(&rel);
        match app.input_editor.map.save_ron(&abs) {
            Ok(()) => {
                app.input_editor.dirty = false;
                let _ = app.assets.scan();
                app.console.info("input", format!("Saved '{rel}'"));
                app.set_toast(format!("Saved {rel}"));
            }
            Err(err) => app.console.error("input", format!("InputMap save failed: {err}")),
        }
    }

    ui.add_space(4.0);

    // + Add Action row
    ui.horizontal_wrapped(|ui| {
        ui.add_sized(
            egui::vec2(160.0, 22.0),
            TextEdit::singleline(&mut app.input_editor.new_action_name).hint_text("New action name..."),
        );
        ComboBox::from_id_salt("input_new_kind")
            .width(86.0)
            .selected_text(format!("{:?}", app.input_editor.new_action_kind))
            .show_ui(ui, |ui| {
                for k in [ActionKind::Digital, ActionKind::Axis1D, ActionKind::Axis2D] {
                    ui.selectable_value(&mut app.input_editor.new_action_kind, k, format!("{k:?}"));
                }
            });
        if ui
            .add(
                Button::new(RichText::new("+ Add Action").size(10.5).color(theme::ACCENT_GREEN))
                    .fill(theme::BG_CARD),
            )
            .clicked()
        {
            let name = app.input_editor.new_action_name.clone();
            let kind = app.input_editor.new_action_kind;
            if app.input_editor.add_action(&name, kind) {
                app.input_editor.new_action_name.clear();
            }
        }
    });

    // Active rebind capture banner + quick-picks
    if let Some((action_name, slot)) = app.input_editor.rebinding.clone() {
        ui.add_space(4.0);
        egui::Frame::NONE
            .fill(Color32::from_rgb(0x3B, 0x2A, 0x0A))
            .stroke(Stroke::new(1.2, theme::ACCENT_AMBER))
            .corner_radius(CornerRadius::same(5))
            .inner_margin(egui::Margin::symmetric(8, 5))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "Listening for '{action_name}' — press any key (Esc cancels) or quick-pick:"
                        ))
                        .size(10.5)
                        .strong()
                        .color(theme::ACCENT_AMBER),
                    );
                    for (lbl, binding) in [
                        ("Space", InputBinding::Key(KeyCode::Space)),
                        ("E", InputBinding::Key(KeyCode::E)),
                        ("F", InputBinding::Key(KeyCode::F)),
                        ("LShift", InputBinding::Key(KeyCode::LShift)),
                        ("Escape", InputBinding::Key(KeyCode::Escape)),
                        ("Mouse L", InputBinding::Mouse(MouseButton::Left)),
                        (
                            "Pad South",
                            InputBinding::GamepadButton {
                                gamepad: 0,
                                button: GamepadButton::South,
                            },
                        ),
                    ] {
                        if ui.small_button(lbl).clicked() {
                            app.input_editor.apply_rebind(&action_name, slot, binding);
                        }
                    }
                    if ui.small_button("Cancel").clicked() {
                        app.input_editor.rebinding = None;
                    }
                });
            });
    }

    ui.add_space(4.0);

    let mut pending_remove_action: Option<String> = None;
    let mut pending_remove_binding: Option<(String, usize)> = None;
    let mut pending_clear_action: Option<String> = None;
    let mut pending_rebind: Option<(String, Option<usize>)> = None;

    ScrollArea::vertical()
        .id_salt("input_actions_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 5.0;
            for action in &app.input_editor.map.actions {
                let (k_label, k_col) = kind_badge(action.kind);
                let action_conflicts = conflict_by_action.get(&action.name);

                theme::card_frame().show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(&action.name)
                                .strong()
                                .size(11.5)
                                .color(theme::TEXT_PRIMARY),
                        );
                        theme::badge(ui, k_label, k_col);
                        if action_conflicts.is_some() {
                            theme::badge(ui, "⚠ CONFLICT", theme::ACCENT_RED);
                        }

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("×").on_hover_text("Delete action").clicked() {
                                pending_remove_action = Some(action.name.clone());
                            }
                            if ui.small_button("Clear").clicked() {
                                pending_clear_action = Some(action.name.clone());
                            }
                            if ui.small_button("+ Bind").clicked() {
                                pending_rebind = Some((action.name.clone(), None));
                            }
                            let is_rebinding_this = app
                                .input_editor
                                .rebinding
                                .as_ref()
                                .is_some_and(|(n, s)| n == &action.name && s.is_some());
                            if ui
                                .add(
                                    Button::new(
                                        RichText::new(if is_rebinding_this {
                                            "Press Key..."
                                        } else {
                                            "Rebind"
                                        })
                                        .size(10.0)
                                        .color(if is_rebinding_this {
                                            theme::ACCENT_AMBER
                                        } else {
                                            theme::ACCENT_CYAN
                                        }),
                                    )
                                    .fill(theme::BG_INPUT),
                                )
                                .clicked()
                            {
                                let slot = if action.bindings.is_empty() {
                                    None
                                } else {
                                    Some(0)
                                };
                                pending_rebind = Some((action.name.clone(), slot));
                            }
                        });
                    });

                    ui.add_space(3.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(5.0, 3.0);
                        if action.bindings.is_empty() {
                            ui.label(
                                RichText::new("Unbound")
                                    .italics()
                                    .size(10.0)
                                    .color(theme::TEXT_DIM),
                            );
                        }
                        for (idx, binding) in action.bindings.iter().enumerate() {
                            let label = binding_display_label(binding);
                            let col = binding_chip_color(binding);
                            let chip_fill =
                                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 0x24);
                            let chip_stroke = Stroke::new(
                                1.0,
                                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 0x9C),
                            );
                            egui::Frame::NONE
                                .fill(chip_fill)
                                .stroke(chip_stroke)
                                .corner_radius(CornerRadius::same(4))
                                .inner_margin(egui::Margin::symmetric(6, 2))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 4.0;
                                        if ui
                                            .add(
                                                Button::new(
                                                    RichText::new(&label)
                                                        .monospace()
                                                        .size(9.8)
                                                        .color(col),
                                                )
                                                .frame(false),
                                            )
                                            .on_hover_text("Click to rebind this slot")
                                            .clicked()
                                        {
                                            pending_rebind = Some((action.name.clone(), Some(idx)));
                                        }
                                        if ui
                                            .add(
                                                Button::new(
                                                    RichText::new("×")
                                                        .size(9.5)
                                                        .color(theme::TEXT_DIM),
                                                )
                                                .frame(false),
                                            )
                                            .clicked()
                                        {
                                            pending_remove_binding = Some((action.name.clone(), idx));
                                        }
                                    });
                                });
                        }
                    });

                    if let Some(warnings) = action_conflicts {
                        ui.add_space(2.0);
                        for w in warnings {
                            ui.label(
                                RichText::new(format!("⚠ {w}"))
                                    .monospace()
                                    .size(9.2)
                                    .color(theme::ACCENT_RED),
                            );
                        }
                    }
                });
            }
        });

    if let Some(name) = pending_remove_action {
        app.input_editor.map.remove_action(&name);
        app.input_editor.dirty = true;
    }
    if let Some(name) = pending_clear_action {
        app.input_editor.map.clear_bindings(&name);
        app.input_editor.dirty = true;
    }
    if let Some((name, idx)) = pending_remove_binding {
        if let Some(def) = app.input_editor.map.get_action_mut(&name) {
            if idx < def.bindings.len() {
                def.bindings.remove(idx);
                app.input_editor.dirty = true;
            }
        }
    }
    if let Some(req) = pending_rebind {
        app.input_editor.rebinding = Some(req);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_map_rebinding_add_action_conflicts_and_reset() {
        let mut ed = InputEditorState::default();
        assert!(ed.conflicts().is_empty(), "preset defaults should be conflict-free");
        assert!(ed.map.get_action("Jump").is_some());
        assert!(ed.map.get_action("Move").is_some());

        // Rebind Interact to Space (already used by Jump) -> expect conflict detection!
        assert!(ed.apply_rebind("Interact", Some(0), InputBinding::Key(KeyCode::Space)));
        let conflicts = ed.conflicts();
        assert!(!conflicts.is_empty(), "expected Space conflict between Jump and Interact");
        assert!(conflicts.iter().any(|c| {
            c.actions.contains(&"Jump".to_string()) && c.actions.contains(&"Interact".to_string())
        }));

        // Add custom action and bind it cleanly.
        assert!(ed.add_action("Dash", ActionKind::Digital));
        assert!(ed.apply_rebind("Dash", None, InputBinding::Key(KeyCode::C)));
        assert!(ed.map.get_action("Dash").is_some());

        // Reset restores conflict-free defaults.
        ed.reset_defaults();
        assert!(ed.conflicts().is_empty());
        assert!(ed.map.get_action("Dash").is_none());
    }
}
