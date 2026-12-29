//! Platform-agnostic keyboard, mouse, and gamepad input state.

use glam::Vec2;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Engine-canonical keyboard key codes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KeyCode {
    A,
    B,
    C,
    D,
    E,
    F,
    G,
    H,
    I,
    J,
    K,
    L,
    M,
    N,
    O,
    P,
    Q,
    R,
    S,
    T,
    U,
    V,
    W,
    X,
    Y,
    Z,
    Num0,
    Num1,
    Num2,
    Num3,
    Num4,
    Num5,
    Num6,
    Num7,
    Num8,
    Num9,
    Space,
    Enter,
    Escape,
    LShift,
    RShift,
    LCtrl,
    RCtrl,
    LAlt,
    RAlt,
    Up,
    Down,
    Left,
    Right,
    Tab,
    Backspace,
    Delete,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
}

impl KeyCode {
    /// Parses a key name case-insensitively (for scripting and Blueprints).
    pub fn from_name(name: &str) -> Option<Self> {
        let key = match name.trim().to_ascii_lowercase().as_str() {
            "a" => Self::A,
            "b" => Self::B,
            "c" => Self::C,
            "d" => Self::D,
            "e" => Self::E,
            "f" => Self::F,
            "g" => Self::G,
            "h" => Self::H,
            "i" => Self::I,
            "j" => Self::J,
            "k" => Self::K,
            "l" => Self::L,
            "m" => Self::M,
            "n" => Self::N,
            "o" => Self::O,
            "p" => Self::P,
            "q" => Self::Q,
            "r" => Self::R,
            "s" => Self::S,
            "t" => Self::T,
            "u" => Self::U,
            "v" => Self::V,
            "w" => Self::W,
            "x" => Self::X,
            "y" => Self::Y,
            "z" => Self::Z,
            "0" | "num0" => Self::Num0,
            "1" | "num1" => Self::Num1,
            "2" | "num2" => Self::Num2,
            "3" | "num3" => Self::Num3,
            "4" | "num4" => Self::Num4,
            "5" | "num5" => Self::Num5,
            "6" | "num6" => Self::Num6,
            "7" | "num7" => Self::Num7,
            "8" | "num8" => Self::Num8,
            "9" | "num9" => Self::Num9,
            "space" | " " => Self::Space,
            "enter" | "return" => Self::Enter,
            "escape" | "esc" => Self::Escape,
            "lshift" | "leftshift" | "shift" => Self::LShift,
            "rshift" | "rightshift" => Self::RShift,
            "lctrl" | "leftctrl" | "ctrl" | "control" => Self::LCtrl,
            "rctrl" | "rightctrl" => Self::RCtrl,
            "lalt" | "leftalt" | "alt" => Self::LAlt,
            "ralt" | "rightalt" => Self::RAlt,
            "up" | "arrowup" => Self::Up,
            "down" | "arrowdown" => Self::Down,
            "left" | "arrowleft" => Self::Left,
            "right" | "arrowright" => Self::Right,
            "tab" => Self::Tab,
            "backspace" => Self::Backspace,
            "delete" | "del" => Self::Delete,
            "f1" => Self::F1,
            "f2" => Self::F2,
            "f3" => Self::F3,
            "f4" => Self::F4,
            "f5" => Self::F5,
            "f6" => Self::F6,
            "f7" => Self::F7,
            "f8" => Self::F8,
            "f9" => Self::F9,
            "f10" => Self::F10,
            "f11" => Self::F11,
            "f12" => Self::F12,
            _ => return None,
        };
        Some(key)
    }
}

/// Mouse buttons tracked by [`InputState`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

/// Engine-canonical gamepad buttons tracked by [`InputState`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GamepadButton {
    South,
    East,
    West,
    North,
    LeftBumper,
    RightBumper,
    Back,
    Start,
    LeftThumb,
    RightThumb,
    DPadUp,
    DPadDown,
    DPadLeft,
    DPadRight,
}

/// Engine-canonical gamepad analog axes tracked by [`InputState`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GamepadAxis {
    LeftX,
    LeftY,
    RightX,
    RightY,
    LeftTrigger,
    RightTrigger,
}

/// Per-frame snapshot of keyboard, pointer, and gamepad state.
#[derive(Clone, Debug, Default)]
pub struct InputState {
    keys_down: HashSet<KeyCode>,
    keys_just_pressed: HashSet<KeyCode>,
    keys_just_released: HashSet<KeyCode>,
    mouse_buttons_down: HashSet<MouseButton>,
    mouse_buttons_just_pressed: HashSet<MouseButton>,
    mouse_buttons_just_released: HashSet<MouseButton>,
    gamepad_buttons_down: HashSet<(u8, GamepadButton)>,
    gamepad_buttons_just_pressed: HashSet<(u8, GamepadButton)>,
    gamepad_buttons_just_released: HashSet<(u8, GamepadButton)>,
    gamepad_axes: HashMap<(u8, GamepadAxis), f32>,
    gamepad_axes_prev: HashMap<(u8, GamepadAxis), f32>,
    pub mouse_pos: Vec2,
    pub mouse_delta: Vec2,
    pub scroll_delta: Vec2,
}

impl InputState {
    /// Creates an empty input state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears per-frame edge-triggered states, snapshots analog axes, and resets pointer/scroll deltas.
    pub fn begin_frame(&mut self) {
        self.keys_just_pressed.clear();
        self.keys_just_released.clear();
        self.mouse_buttons_just_pressed.clear();
        self.mouse_buttons_just_released.clear();
        self.gamepad_buttons_just_pressed.clear();
        self.gamepad_buttons_just_released.clear();
        self.gamepad_axes_prev = self.gamepad_axes.clone();
        self.mouse_delta = Vec2::ZERO;
        self.scroll_delta = Vec2::ZERO;
    }

    /// Updates pressed state of a keyboard key and records edge transitions.
    pub fn set_key(&mut self, key: KeyCode, pressed: bool) {
        if pressed {
            if self.keys_down.insert(key) {
                self.keys_just_pressed.insert(key);
            }
        } else if self.keys_down.remove(&key) {
            self.keys_just_released.insert(key);
        }
    }

    /// Returns `true` while `key` is held down.
    pub fn key_down(&self, key: KeyCode) -> bool {
        self.keys_down.contains(&key)
    }

    /// Returns `true` on the frame `key` transitioned from up to down.
    pub fn key_just_pressed(&self, key: KeyCode) -> bool {
        self.keys_just_pressed.contains(&key)
    }

    /// Returns `true` on the frame `key` transitioned from down to up.
    pub fn key_just_released(&self, key: KeyCode) -> bool {
        self.keys_just_released.contains(&key)
    }

    /// Returns `true` if the named key (case-insensitive) is currently held down.
    ///
    /// Handles `"shift"`, `"ctrl"`, and `"alt"` by checking either left or right key.
    pub fn is_key_down_str(&self, name: &str) -> bool {
        match name.trim().to_ascii_lowercase().as_str() {
            "shift" => self.key_down(KeyCode::LShift) || self.key_down(KeyCode::RShift),
            "ctrl" | "control" => self.key_down(KeyCode::LCtrl) || self.key_down(KeyCode::RCtrl),
            "alt" => self.key_down(KeyCode::LAlt) || self.key_down(KeyCode::RAlt),
            _ => KeyCode::from_name(name).is_some_and(|k| self.key_down(k)),
        }
    }

    /// Updates pressed state of a mouse button and records edge transitions.
    pub fn set_mouse_button(&mut self, button: MouseButton, pressed: bool) {
        if pressed {
            if self.mouse_buttons_down.insert(button) {
                self.mouse_buttons_just_pressed.insert(button);
            }
        } else if self.mouse_buttons_down.remove(&button) {
            self.mouse_buttons_just_released.insert(button);
        }
    }

    /// Returns `true` while `button` is held down.
    pub fn mouse_button_down(&self, button: MouseButton) -> bool {
        self.mouse_buttons_down.contains(&button)
    }

    /// Returns `true` on the frame `button` was pressed.
    pub fn mouse_button_just_pressed(&self, button: MouseButton) -> bool {
        self.mouse_buttons_just_pressed.contains(&button)
    }

    /// Returns `true` on the frame `button` was released.
    pub fn mouse_button_just_released(&self, button: MouseButton) -> bool {
        self.mouse_buttons_just_released.contains(&button)
    }

    /// Updates pressed state of a gamepad button and records edge transitions.
    pub fn set_gamepad_button(&mut self, gamepad: u8, button: GamepadButton, pressed: bool) {
        let id = (gamepad, button);
        if pressed {
            if self.gamepad_buttons_down.insert(id) {
                self.gamepad_buttons_just_pressed.insert(id);
            }
        } else if self.gamepad_buttons_down.remove(&id) {
            self.gamepad_buttons_just_released.insert(id);
        }
    }

    /// Updates the analog value of a gamepad axis, clamping finite inputs to `[-1.0, 1.0]`.
    pub fn set_gamepad_axis(&mut self, gamepad: u8, axis: GamepadAxis, value: f32) {
        let id = (gamepad, axis);
        let clamped = if value.is_finite() {
            value.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        if clamped == 0.0 {
            self.gamepad_axes.remove(&id);
        } else {
            self.gamepad_axes.insert(id, clamped);
        }
    }

    /// Returns `true` while `button` on `gamepad` is held down.
    pub fn gamepad_button_down(&self, gamepad: u8, button: GamepadButton) -> bool {
        self.gamepad_buttons_down.contains(&(gamepad, button))
    }

    /// Returns `true` on the frame `button` on `gamepad` transitioned from up to down.
    pub fn gamepad_button_just_pressed(&self, gamepad: u8, button: GamepadButton) -> bool {
        self.gamepad_buttons_just_pressed
            .contains(&(gamepad, button))
    }

    /// Returns `true` on the frame `button` on `gamepad` transitioned from down to up.
    pub fn gamepad_button_just_released(&self, gamepad: u8, button: GamepadButton) -> bool {
        self.gamepad_buttons_just_released
            .contains(&(gamepad, button))
    }

    /// Returns the current value of `axis` on `gamepad`, defaulting to `0.0`.
    pub fn gamepad_axis(&self, gamepad: u8, axis: GamepadAxis) -> f32 {
        self.gamepad_axes.get(&(gamepad, axis)).copied().unwrap_or(0.0)
    }

    /// Returns the previous-frame value of `axis` on `gamepad`, defaulting to `0.0`.
    pub(crate) fn gamepad_axis_prev(&self, gamepad: u8, axis: GamepadAxis) -> f32 {
        self.gamepad_axes_prev
            .get(&(gamepad, axis))
            .copied()
            .unwrap_or(0.0)
    }
}
