use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt;
use uuid::Uuid;

/// Dynamic value carried across scripting hosts, Blueprint variables, and signals.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum ScriptValue {
    #[default]
    None,
    Bool(bool),
    Int(i64),
    Float(f32),
    Vec2(Vec2),
    Vec3(Vec3),
    String(String),
    Entity(Uuid),
}

impl ScriptValue {
    pub fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            Self::Float(v) => Some(*v as i64),
            _ => None,
        }
    }

    pub fn as_float(&self) -> Option<f32> {
        match self {
            Self::Float(v) => Some(*v),
            Self::Int(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_vec2(&self) -> Option<Vec2> {
        match self {
            Self::Vec2(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_vec3(&self) -> Option<Vec3> {
        match self {
            Self::Vec3(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_entity(&self) -> Option<Uuid> {
        match self {
            Self::Entity(id) => Some(*id),
            _ => None,
        }
    }

    pub fn coerce_bool(&self) -> bool {
        match self {
            Self::None => false,
            Self::Bool(v) => *v,
            Self::Int(v) => *v != 0,
            Self::Float(v) => *v != 0.0,
            Self::Vec2(v) => *v != Vec2::ZERO,
            Self::Vec3(v) => *v != Vec3::ZERO,
            Self::String(s) => !s.is_empty(),
            Self::Entity(id) => !id.is_nil(),
        }
    }

    pub fn coerce_int(&self) -> i64 {
        match self {
            Self::Int(v) => *v,
            Self::Float(v) => *v as i64,
            Self::Bool(v) => i64::from(*v),
            _ => 0,
        }
    }

    pub fn coerce_float(&self) -> f32 {
        match self {
            Self::Float(v) => *v,
            Self::Int(v) => *v as f32,
            Self::Bool(true) => 1.0,
            Self::Bool(false) => 0.0,
            _ => 0.0,
        }
    }

    pub fn coerce_vec3(&self) -> Vec3 {
        match self {
            Self::Vec3(v) => *v,
            Self::Vec2(v) => Vec3::new(v.x, v.y, 0.0),
            _ => Vec3::ZERO,
        }
    }
}

impl fmt::Display for ScriptValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => write!(f, "None"),
            Self::Bool(v) => write!(f, "{v}"),
            Self::Int(v) => write!(f, "{v}"),
            Self::Float(v) => write!(f, "{v}"),
            Self::Vec2(v) => write!(f, "({}, {})", v.x, v.y),
            Self::Vec3(v) => write!(f, "({}, {}, {})", v.x, v.y, v.z),
            Self::String(s) => write!(f, "{s}"),
            Self::Entity(id) => write!(f, "{id}"),
        }
    }
}

/// Engine host interface exposed to Blueprints, Rhai scripts, and native Rust scripts.
pub trait ScriptHost {
    fn entity_id(&self) -> Uuid;
    fn delta_time(&self) -> f32;
    fn elapsed_time(&self) -> f32;

    fn get_position(&self) -> Vec3;
    fn set_position(&mut self, pos: Vec3);
    fn translate(&mut self, delta: Vec3);

    fn get_rotation_euler_deg(&self) -> Vec3;
    fn set_rotation_euler_deg(&mut self, deg: Vec3);
    fn rotate_euler_deg(&mut self, delta_deg: Vec3);

    fn get_scale(&self) -> Vec3;
    fn set_scale(&mut self, scale: Vec3);

    fn apply_impulse_3d(&mut self, impulse: Vec3);
    fn apply_impulse_2d(&mut self, impulse: Vec2);

    fn emit_signal(&mut self, name: &str, value: ScriptValue);
    fn is_key_down(&self, key: &str) -> bool;

    fn log_info(&mut self, msg: &str);
    fn log_warn(&mut self, msg: &str);
    fn log_error(&mut self, msg: &str);
}

/// In-memory [`ScriptHost`] implementation for unit tests and headless script verification.
#[derive(Clone, Debug)]
pub struct MockScriptHost {
    pub entity_id: Uuid,
    pub delta_time: f32,
    pub elapsed_time: f32,
    pub position: Vec3,
    pub rotation_euler_deg: Vec3,
    pub scale: Vec3,
    pub impulses_3d: Vec<Vec3>,
    pub impulses_2d: Vec<Vec2>,
    pub emitted_signals: Vec<(String, ScriptValue)>,
    pub keys_down: HashSet<String>,
    pub logs_info: Vec<String>,
    pub logs_warn: Vec<String>,
    pub logs_error: Vec<String>,
}

impl Default for MockScriptHost {
    fn default() -> Self {
        Self {
            entity_id: Uuid::new_v4(),
            delta_time: 1.0 / 60.0,
            elapsed_time: 0.0,
            position: Vec3::ZERO,
            rotation_euler_deg: Vec3::ZERO,
            scale: Vec3::ONE,
            impulses_3d: Vec::new(),
            impulses_2d: Vec::new(),
            emitted_signals: Vec::new(),
            keys_down: HashSet::new(),
            logs_info: Vec::new(),
            logs_warn: Vec::new(),
            logs_error: Vec::new(),
        }
    }
}

impl MockScriptHost {
    pub fn new(entity_id: Uuid) -> Self {
        Self {
            entity_id,
            ..Self::default()
        }
    }

    pub fn set_key_down(&mut self, key: impl Into<String>, down: bool) {
        let k = key.into().to_ascii_lowercase();
        if down {
            self.keys_down.insert(k);
        } else {
            self.keys_down.remove(&k);
        }
    }
}

impl ScriptHost for MockScriptHost {
    fn entity_id(&self) -> Uuid {
        self.entity_id
    }

    fn delta_time(&self) -> f32 {
        self.delta_time
    }

    fn elapsed_time(&self) -> f32 {
        self.elapsed_time
    }

    fn get_position(&self) -> Vec3 {
        self.position
    }

    fn set_position(&mut self, pos: Vec3) {
        self.position = pos;
    }

    fn translate(&mut self, delta: Vec3) {
        self.position += delta;
    }

    fn get_rotation_euler_deg(&self) -> Vec3 {
        self.rotation_euler_deg
    }

    fn set_rotation_euler_deg(&mut self, deg: Vec3) {
        self.rotation_euler_deg = deg;
    }

    fn rotate_euler_deg(&mut self, delta_deg: Vec3) {
        self.rotation_euler_deg += delta_deg;
    }

    fn get_scale(&self) -> Vec3 {
        self.scale
    }

    fn set_scale(&mut self, scale: Vec3) {
        self.scale = scale;
    }

    fn apply_impulse_3d(&mut self, impulse: Vec3) {
        self.impulses_3d.push(impulse);
    }

    fn apply_impulse_2d(&mut self, impulse: Vec2) {
        self.impulses_2d.push(impulse);
    }

    fn emit_signal(&mut self, name: &str, value: ScriptValue) {
        self.emitted_signals.push((name.to_string(), value));
    }

    fn is_key_down(&self, key: &str) -> bool {
        self.keys_down.contains(key) || self.keys_down.contains(&key.to_ascii_lowercase())
    }

    fn log_info(&mut self, msg: &str) {
        self.logs_info.push(msg.to_string());
    }

    fn log_warn(&mut self, msg: &str) {
        self.logs_warn.push(msg.to_string());
    }

    fn log_error(&mut self, msg: &str) {
        self.logs_error.push(msg.to_string());
    }
}
