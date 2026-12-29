//! Action-based input mapping supporting keyboard, mouse, gamepad, composites, conflict detection, and RON persistence.

use crate::input::{GamepadAxis, GamepadButton, InputState, KeyCode, MouseButton};
use glam::Vec2;
use ron::ser::PrettyConfig;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::Path;

/// Threshold (on raw oriented axis magnitude outside deadzone) at which an analog axis counts as digitally pressed.
const AXIS_DIGITAL_THRESHOLD: f32 = 0.5;

/// Sign/direction sampled from a [`GamepadAxis`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AxisDir {
    Positive,
    Negative,
}

/// Physical or composite input binding attached to an [`InputActionDef`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum InputBinding {
    Key(KeyCode),
    Mouse(MouseButton),
    GamepadButton {
        gamepad: u8,
        button: GamepadButton,
    },
    GamepadAxis {
        gamepad: u8,
        axis: GamepadAxis,
        direction: AxisDir,
        deadzone: f32,
    },
    Composite1D {
        negative: Box<InputBinding>,
        positive: Box<InputBinding>,
    },
    Composite2D {
        up: Box<InputBinding>,
        down: Box<InputBinding>,
        left: Box<InputBinding>,
        right: Box<InputBinding>,
    },
}

/// Logical dimensionality of an [`InputActionDef`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActionKind {
    Digital,
    Axis1D,
    Axis2D,
}

/// Named gameplay action with one or more bound physical or composite inputs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InputActionDef {
    pub name: String,
    pub kind: ActionKind,
    #[serde(default)]
    pub bindings: Vec<InputBinding>,
}

/// Reported binding collision shared across two or more distinct actions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputConflict {
    pub binding_label: String,
    pub actions: Vec<String>,
}

/// Errors returned while saving or loading an [`InputMap`] RON asset.
#[derive(Debug)]
pub enum InputMapError {
    Io(std::io::Error),
    Serialize(String),
    Deserialize(String),
}

impl fmt::Display for InputMapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Serialize(msg) => write!(f, "RON serialization error: {msg}"),
            Self::Deserialize(msg) => write!(f, "RON deserialization error: {msg}"),
        }
    }
}

impl std::error::Error for InputMapError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Serialize(_) | Self::Deserialize(_) => None,
        }
    }
}

impl From<std::io::Error> for InputMapError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// Serializable collection of named gameplay actions and their input bindings (`.input.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InputMap {
    pub name: String,
    pub actions: Vec<InputActionDef>,
}

impl Default for InputMap {
    fn default() -> Self {
        Self {
            name: "Default".to_string(),
            actions: Vec::new(),
        }
    }
}

impl InputMap {
    /// Creates an empty input map with the given name.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            actions: Vec::new(),
        }
    }

    /// Returns the default gameplay input map covering movement, look, jump, sprint, interact, fire, and pause.
    pub fn preset_default_gameplay() -> Self {
        Self {
            name: "Default Gameplay".to_string(),
            actions: vec![
                InputActionDef {
                    name: "Move".to_string(),
                    kind: ActionKind::Axis2D,
                    bindings: vec![
                        InputBinding::Composite2D {
                            up: Box::new(InputBinding::Key(KeyCode::W)),
                            down: Box::new(InputBinding::Key(KeyCode::S)),
                            left: Box::new(InputBinding::Key(KeyCode::A)),
                            right: Box::new(InputBinding::Key(KeyCode::D)),
                        },
                        InputBinding::Composite2D {
                            up: Box::new(InputBinding::Key(KeyCode::Up)),
                            down: Box::new(InputBinding::Key(KeyCode::Down)),
                            left: Box::new(InputBinding::Key(KeyCode::Left)),
                            right: Box::new(InputBinding::Key(KeyCode::Right)),
                        },
                        InputBinding::Composite2D {
                            up: Box::new(InputBinding::GamepadAxis {
                                gamepad: 0,
                                axis: GamepadAxis::LeftY,
                                direction: AxisDir::Positive,
                                deadzone: 0.15,
                            }),
                            down: Box::new(InputBinding::GamepadAxis {
                                gamepad: 0,
                                axis: GamepadAxis::LeftY,
                                direction: AxisDir::Negative,
                                deadzone: 0.15,
                            }),
                            left: Box::new(InputBinding::GamepadAxis {
                                gamepad: 0,
                                axis: GamepadAxis::LeftX,
                                direction: AxisDir::Negative,
                                deadzone: 0.15,
                            }),
                            right: Box::new(InputBinding::GamepadAxis {
                                gamepad: 0,
                                axis: GamepadAxis::LeftX,
                                direction: AxisDir::Positive,
                                deadzone: 0.15,
                            }),
                        },
                    ],
                },
                InputActionDef {
                    name: "Look".to_string(),
                    kind: ActionKind::Axis2D,
                    bindings: vec![InputBinding::Composite2D {
                        up: Box::new(InputBinding::GamepadAxis {
                            gamepad: 0,
                            axis: GamepadAxis::RightY,
                            direction: AxisDir::Positive,
                            deadzone: 0.15,
                        }),
                        down: Box::new(InputBinding::GamepadAxis {
                            gamepad: 0,
                            axis: GamepadAxis::RightY,
                            direction: AxisDir::Negative,
                            deadzone: 0.15,
                        }),
                        left: Box::new(InputBinding::GamepadAxis {
                            gamepad: 0,
                            axis: GamepadAxis::RightX,
                            direction: AxisDir::Negative,
                            deadzone: 0.15,
                        }),
                        right: Box::new(InputBinding::GamepadAxis {
                            gamepad: 0,
                            axis: GamepadAxis::RightX,
                            direction: AxisDir::Positive,
                            deadzone: 0.15,
                        }),
                    }],
                },
                InputActionDef {
                    name: "Jump".to_string(),
                    kind: ActionKind::Digital,
                    bindings: vec![
                        InputBinding::Key(KeyCode::Space),
                        InputBinding::GamepadButton {
                            gamepad: 0,
                            button: GamepadButton::South,
                        },
                    ],
                },
                InputActionDef {
                    name: "Sprint".to_string(),
                    kind: ActionKind::Digital,
                    bindings: vec![
                        InputBinding::Key(KeyCode::LShift),
                        InputBinding::GamepadButton {
                            gamepad: 0,
                            button: GamepadButton::LeftThumb,
                        },
                    ],
                },
                InputActionDef {
                    name: "Interact".to_string(),
                    kind: ActionKind::Digital,
                    bindings: vec![
                        InputBinding::Key(KeyCode::E),
                        InputBinding::GamepadButton {
                            gamepad: 0,
                            button: GamepadButton::West,
                        },
                    ],
                },
                InputActionDef {
                    name: "Fire".to_string(),
                    kind: ActionKind::Digital,
                    bindings: vec![
                        InputBinding::Mouse(MouseButton::Left),
                        InputBinding::GamepadAxis {
                            gamepad: 0,
                            axis: GamepadAxis::RightTrigger,
                            direction: AxisDir::Positive,
                            deadzone: 0.25,
                        },
                    ],
                },
                InputActionDef {
                    name: "Pause".to_string(),
                    kind: ActionKind::Digital,
                    bindings: vec![
                        InputBinding::Key(KeyCode::Escape),
                        InputBinding::GamepadButton {
                            gamepad: 0,
                            button: GamepadButton::Start,
                        },
                    ],
                },
            ],
        }
    }

    /// Serializes this input map to a pretty-printed RON string.
    pub fn to_ron_string(&self) -> Result<String, InputMapError> {
        let cfg = PrettyConfig::new()
            .depth_limit(8)
            .compact_arrays(true)
            .enumerate_arrays(false);
        ron::ser::to_string_pretty(self, cfg).map_err(|e| InputMapError::Serialize(e.to_string()))
    }

    /// Deserializes an input map from RON text.
    pub fn from_ron_string(source: &str) -> Result<Self, InputMapError> {
        ron::from_str(source).map_err(|e| InputMapError::Deserialize(e.to_string()))
    }

    /// Saves this input map to disk in RON format, creating parent directories if needed.
    pub fn save_ron(&self, path: impl AsRef<Path>) -> Result<(), InputMapError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let text = self.to_ron_string()?;
        fs::write(path, text)?;
        Ok(())
    }

    /// Loads an input map from a RON file on disk.
    pub fn load_ron(path: impl AsRef<Path>) -> Result<Self, InputMapError> {
        let text = fs::read_to_string(path)?;
        Self::from_ron_string(&text)
    }

    /// Looks up an action definition by exact name.
    pub fn get_action(&self, name: &str) -> Option<&InputActionDef> {
        self.actions.iter().find(|a| a.name == name)
    }

    /// Looks up a mutable action definition by exact name.
    pub fn get_action_mut(&mut self, name: &str) -> Option<&mut InputActionDef> {
        self.actions.iter_mut().find(|a| a.name == name)
    }

    /// Adds an action definition, replacing any existing entry with the same name.
    pub fn add_action(&mut self, action: InputActionDef) {
        if let Some(existing) = self.actions.iter_mut().find(|a| a.name == action.name) {
            *existing = action;
        } else {
            self.actions.push(action);
        }
    }

    /// Removes the action with the given name, returning `true` if one was removed.
    pub fn remove_action(&mut self, name: &str) -> bool {
        let before = self.actions.len();
        self.actions.retain(|a| a.name != name);
        self.actions.len() != before
    }

    /// Replaces the primary (index 0) binding on `action_name`, or pushes it if none exist.
    pub fn rebind_primary(&mut self, action_name: &str, new_binding: InputBinding) -> bool {
        let Some(action) = self.get_action_mut(action_name) else {
            return false;
        };
        if action.bindings.is_empty() {
            action.bindings.push(new_binding);
        } else {
            action.bindings[0] = new_binding;
        }
        true
    }

    /// Appends a binding to `action_name`, returning `false` if the action does not exist.
    pub fn add_binding(&mut self, action_name: &str, binding: InputBinding) -> bool {
        let Some(action) = self.get_action_mut(action_name) else {
            return false;
        };
        action.bindings.push(binding);
        true
    }

    /// Removes all bindings from `action_name`, returning `false` if the action does not exist.
    pub fn clear_bindings(&mut self, action_name: &str) -> bool {
        let Some(action) = self.get_action_mut(action_name) else {
            return false;
        };
        action.bindings.clear();
        true
    }

    /// Detects leaf physical bindings shared by two or more distinct actions.
    pub fn find_conflicts(&self) -> Vec<InputConflict> {
        let mut by_binding: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for action in &self.actions {
            for binding in &action.bindings {
                collect_leaf_labels(binding, &action.name, &mut by_binding);
            }
        }
        by_binding
            .into_iter()
            .filter_map(|(binding_label, actions)| {
                if actions.len() > 1 {
                    Some(InputConflict {
                        binding_label,
                        actions: actions.into_iter().collect(),
                    })
                } else {
                    None
                }
            })
            .collect()
    }

    /// Formats a human-readable label for a binding or composite binding.
    pub fn binding_display_label(binding: &InputBinding) -> String {
        binding_display_label(binding)
    }

    /// Returns `true` while any binding mapped to `action` is currently active.
    ///
    /// Analog [`InputBinding::GamepadAxis`] bindings trigger when outside `deadzone` and raw oriented
    /// magnitude is at least `0.5`.
    pub fn action_pressed(&self, action: &str, input: &InputState) -> bool {
        self.get_action(action)
            .is_some_and(|def| def.bindings.iter().any(|b| binding_pressed(b, input)))
    }

    /// Returns `true` on the frame any binding mapped to `action` transitioned to active.
    ///
    /// Analog [`InputBinding::GamepadAxis`] bindings detect crossing the `0.5` threshold (outside `deadzone`)
    /// relative to the previous frame snapshot captured by [`InputState::begin_frame`].
    pub fn action_just_pressed(&self, action: &str, input: &InputState) -> bool {
        self.get_action(action)
            .is_some_and(|def| def.bindings.iter().any(|b| binding_just_pressed(b, input)))
    }

    /// Returns `true` on the frame any binding mapped to `action` transitioned from active to inactive.
    ///
    /// Analog [`InputBinding::GamepadAxis`] bindings detect falling below the `0.5` threshold (or inside
    /// `deadzone`) relative to the previous frame snapshot captured by [`InputState::begin_frame`].
    pub fn action_just_released(&self, action: &str, input: &InputState) -> bool {
        self.get_action(action)
            .is_some_and(|def| def.bindings.iter().any(|b| binding_just_released(b, input)))
    }

    /// Evaluates `action` as a 1D axis in `[-1.0, 1.0]`, picking the strongest binding by magnitude.
    pub fn action_axis_1d(&self, action: &str, input: &InputState) -> f32 {
        let Some(def) = self.get_action(action) else {
            return 0.0;
        };
        let mut best = 0.0f32;
        for binding in &def.bindings {
            let value = eval_binding_1d(binding, input);
            if value.abs() > best.abs() {
                best = value;
            }
        }
        best.clamp(-1.0, 1.0)
    }

    /// Evaluates `action` as a 2D vector with unit-circle clamping, picking the strongest binding by length.
    pub fn action_axis_2d(&self, action: &str, input: &InputState) -> Vec2 {
        let Some(def) = self.get_action(action) else {
            return Vec2::ZERO;
        };
        let mut best = Vec2::ZERO;
        for binding in &def.bindings {
            let value = eval_binding_2d(binding, input);
            if value.length_squared() > best.length_squared() {
                best = value;
            }
        }
        if best.length_squared() > 1.0 {
            best.normalize()
        } else {
            best
        }
    }
}

/// Formats a human-readable label for a binding or composite binding.
pub fn binding_display_label(binding: &InputBinding) -> String {
    match binding {
        InputBinding::Key(key) => format!("{key:?}"),
        InputBinding::Mouse(button) => format!("Mouse {button:?}"),
        InputBinding::GamepadButton { gamepad, button } => format!("Pad{gamepad} {button:?}"),
        InputBinding::GamepadAxis {
            gamepad,
            axis,
            direction,
            ..
        } => {
            let sign = match direction {
                AxisDir::Positive => "+",
                AxisDir::Negative => "-",
            };
            format!("Pad{gamepad} {axis:?}{sign}")
        }
        InputBinding::Composite1D { negative, positive } => format!(
            "{}/{}",
            binding_display_label(negative),
            binding_display_label(positive)
        ),
        InputBinding::Composite2D {
            up,
            down,
            left,
            right,
        } => format!(
            "{}/{}/{}/{}",
            binding_display_label(up),
            binding_display_label(down),
            binding_display_label(left),
            binding_display_label(right)
        ),
    }
}

fn collect_leaf_labels(
    binding: &InputBinding,
    action_name: &str,
    out: &mut BTreeMap<String, BTreeSet<String>>,
) {
    match binding {
        InputBinding::Composite1D { negative, positive } => {
            collect_leaf_labels(negative, action_name, out);
            collect_leaf_labels(positive, action_name, out);
        }
        InputBinding::Composite2D {
            up,
            down,
            left,
            right,
        } => {
            collect_leaf_labels(up, action_name, out);
            collect_leaf_labels(down, action_name, out);
            collect_leaf_labels(left, action_name, out);
            collect_leaf_labels(right, action_name, out);
        }
        leaf => {
            out.entry(binding_display_label(leaf))
                .or_default()
                .insert(action_name.to_string());
        }
    }
}

fn oriented_axis_value(raw: f32, direction: AxisDir) -> f32 {
    match direction {
        AxisDir::Positive => raw.max(0.0),
        AxisDir::Negative => (-raw).max(0.0),
    }
}

fn apply_axis_deadzone(raw: f32, direction: AxisDir, deadzone: f32) -> f32 {
    let mag = oriented_axis_value(raw, direction);
    let dz = if deadzone.is_finite() {
        deadzone.clamp(0.0, 0.9999)
    } else {
        0.0
    };
    if mag <= dz {
        0.0
    } else {
        ((mag - dz) / (1.0 - dz)).clamp(0.0, 1.0)
    }
}

fn axis_digital_pressed(raw: f32, direction: AxisDir, deadzone: f32) -> bool {
    let oriented = oriented_axis_value(raw, direction);
    apply_axis_deadzone(raw, direction, deadzone) > 0.0 && oriented >= AXIS_DIGITAL_THRESHOLD
}

fn binding_pressed(binding: &InputBinding, input: &InputState) -> bool {
    match binding {
        InputBinding::Key(key) => input.key_down(*key),
        InputBinding::Mouse(button) => input.mouse_button_down(*button),
        InputBinding::GamepadButton { gamepad, button } => {
            input.gamepad_button_down(*gamepad, *button)
        }
        InputBinding::GamepadAxis {
            gamepad,
            axis,
            direction,
            deadzone,
        } => axis_digital_pressed(input.gamepad_axis(*gamepad, *axis), *direction, *deadzone),
        InputBinding::Composite1D { negative, positive } => {
            binding_pressed(negative, input) || binding_pressed(positive, input)
        }
        InputBinding::Composite2D {
            up,
            down,
            left,
            right,
        } => {
            binding_pressed(up, input)
                || binding_pressed(down, input)
                || binding_pressed(left, input)
                || binding_pressed(right, input)
        }
    }
}

fn binding_just_pressed(binding: &InputBinding, input: &InputState) -> bool {
    match binding {
        InputBinding::Key(key) => input.key_just_pressed(*key),
        InputBinding::Mouse(button) => input.mouse_button_just_pressed(*button),
        InputBinding::GamepadButton { gamepad, button } => {
            input.gamepad_button_just_pressed(*gamepad, *button)
        }
        InputBinding::GamepadAxis {
            gamepad,
            axis,
            direction,
            deadzone,
        } => {
            !axis_digital_pressed(input.gamepad_axis_prev(*gamepad, *axis), *direction, *deadzone)
                && axis_digital_pressed(input.gamepad_axis(*gamepad, *axis), *direction, *deadzone)
        }
        InputBinding::Composite1D { negative, positive } => {
            binding_just_pressed(negative, input) || binding_just_pressed(positive, input)
        }
        InputBinding::Composite2D {
            up,
            down,
            left,
            right,
        } => {
            binding_just_pressed(up, input)
                || binding_just_pressed(down, input)
                || binding_just_pressed(left, input)
                || binding_just_pressed(right, input)
        }
    }
}

fn binding_just_released(binding: &InputBinding, input: &InputState) -> bool {
    match binding {
        InputBinding::Key(key) => input.key_just_released(*key),
        InputBinding::Mouse(button) => input.mouse_button_just_released(*button),
        InputBinding::GamepadButton { gamepad, button } => {
            input.gamepad_button_just_released(*gamepad, *button)
        }
        InputBinding::GamepadAxis {
            gamepad,
            axis,
            direction,
            deadzone,
        } => {
            axis_digital_pressed(input.gamepad_axis_prev(*gamepad, *axis), *direction, *deadzone)
                && !axis_digital_pressed(input.gamepad_axis(*gamepad, *axis), *direction, *deadzone)
        }
        InputBinding::Composite1D { negative, positive } => {
            binding_just_released(negative, input) || binding_just_released(positive, input)
        }
        InputBinding::Composite2D {
            up,
            down,
            left,
            right,
        } => {
            binding_just_released(up, input)
                || binding_just_released(down, input)
                || binding_just_released(left, input)
                || binding_just_released(right, input)
        }
    }
}

fn eval_binding_magnitude(binding: &InputBinding, input: &InputState) -> f32 {
    match binding {
        InputBinding::Key(key) => {
            if input.key_down(*key) {
                1.0
            } else {
                0.0
            }
        }
        InputBinding::Mouse(button) => {
            if input.mouse_button_down(*button) {
                1.0
            } else {
                0.0
            }
        }
        InputBinding::GamepadButton { gamepad, button } => {
            if input.gamepad_button_down(*gamepad, *button) {
                1.0
            } else {
                0.0
            }
        }
        InputBinding::GamepadAxis {
            gamepad,
            axis,
            direction,
            deadzone,
        } => apply_axis_deadzone(input.gamepad_axis(*gamepad, *axis), *direction, *deadzone),
        InputBinding::Composite1D { negative, positive } => {
            (eval_binding_magnitude(positive, input) - eval_binding_magnitude(negative, input))
                .abs()
                .clamp(0.0, 1.0)
        }
        InputBinding::Composite2D {
            up,
            down,
            left,
            right,
        } => {
            let x = eval_binding_magnitude(right, input) - eval_binding_magnitude(left, input);
            let y = eval_binding_magnitude(up, input) - eval_binding_magnitude(down, input);
            Vec2::new(x, y).length().clamp(0.0, 1.0)
        }
    }
}

fn eval_binding_1d(binding: &InputBinding, input: &InputState) -> f32 {
    match binding {
        InputBinding::GamepadAxis {
            gamepad,
            axis,
            direction,
            deadzone,
        } => {
            let mag =
                apply_axis_deadzone(input.gamepad_axis(*gamepad, *axis), *direction, *deadzone);
            match direction {
                AxisDir::Positive => mag,
                AxisDir::Negative => -mag,
            }
        }
        InputBinding::Composite1D { negative, positive } => {
            (eval_binding_magnitude(positive, input) - eval_binding_magnitude(negative, input))
                .clamp(-1.0, 1.0)
        }
        InputBinding::Composite2D { left, right, .. } => {
            (eval_binding_magnitude(right, input) - eval_binding_magnitude(left, input))
                .clamp(-1.0, 1.0)
        }
        other => eval_binding_magnitude(other, input),
    }
}

fn eval_binding_2d(binding: &InputBinding, input: &InputState) -> Vec2 {
    match binding {
        InputBinding::Composite2D {
            up,
            down,
            left,
            right,
        } => {
            let x = eval_binding_magnitude(right, input) - eval_binding_magnitude(left, input);
            let y = eval_binding_magnitude(up, input) - eval_binding_magnitude(down, input);
            let v = Vec2::new(x, y);
            if v.length_squared() > 1.0 {
                v.normalize()
            } else {
                v
            }
        }
        other => Vec2::new(eval_binding_1d(other, input), 0.0),
    }
}
