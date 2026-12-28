//! Bridge implementing `aether_scripting::ScriptHost` for Blueprints and Rhai inside PIE.

use aether_core::{ConsoleLogBuffer, EntityGuid, InputState, SignalBus, SignalPayload};
use aether_physics::{PhysicsWorld2D, PhysicsWorld3D};
use aether_scene::{Scene, Transform};
use aether_scripting::{ScriptHost, ScriptValue};
use glam::{Vec2, Vec3};
use hecs::Entity;
use uuid::Uuid;

/// Mutable borrow bundle exposing the active editor simulation state to scripts and Blueprints.
pub struct EditorScriptHost<'a> {
    pub scene: &'a mut Scene,
    pub entity: Entity,
    pub physics_3d: &'a mut PhysicsWorld3D,
    pub physics_2d: &'a mut PhysicsWorld2D,
    pub signals: &'a mut SignalBus,
    pub input: &'a InputState,
    pub console: &'a ConsoleLogBuffer,
    pub dt: f32,
    pub elapsed: f32,
}

impl<'a> EditorScriptHost<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        scene: &'a mut Scene,
        entity: Entity,
        physics_3d: &'a mut PhysicsWorld3D,
        physics_2d: &'a mut PhysicsWorld2D,
        signals: &'a mut SignalBus,
        input: &'a InputState,
        console: &'a ConsoleLogBuffer,
        dt: f32,
        elapsed: f32,
    ) -> Self {
        Self {
            scene,
            entity,
            physics_3d,
            physics_2d,
            signals,
            input,
            console,
            dt,
            elapsed,
        }
    }

    fn transform_copy(&self) -> Transform {
        self.scene
            .world
            .get::<&Transform>(self.entity)
            .map(|t| *t)
            .unwrap_or_default()
    }
}

fn script_value_to_payload(value: ScriptValue) -> SignalPayload {
    match value {
        ScriptValue::None => SignalPayload::None,
        ScriptValue::Bool(v) => SignalPayload::Bool(v),
        ScriptValue::Int(v) => SignalPayload::Int(v),
        ScriptValue::Float(v) => SignalPayload::Float(v),
        ScriptValue::Vec2(v) => SignalPayload::Vec2(v),
        ScriptValue::Vec3(v) => SignalPayload::Vec3(v),
        ScriptValue::String(s) => SignalPayload::String(s),
        ScriptValue::Entity(id) => SignalPayload::Entity(EntityGuid(id)),
    }
}

impl ScriptHost for EditorScriptHost<'_> {
    fn entity_id(&self) -> Uuid {
        self.scene
            .guid_of(self.entity)
            .map(|g| g.0)
            .unwrap_or_else(Uuid::nil)
    }

    fn delta_time(&self) -> f32 {
        self.dt
    }

    fn elapsed_time(&self) -> f32 {
        self.elapsed
    }

    fn get_position(&self) -> Vec3 {
        self.transform_copy().position
    }

    fn set_position(&mut self, pos: Vec3) {
        if let Ok(mut tf) = self.scene.world.get::<&mut Transform>(self.entity) {
            tf.position = pos;
        }
    }

    fn translate(&mut self, delta: Vec3) {
        if let Ok(mut tf) = self.scene.world.get::<&mut Transform>(self.entity) {
            tf.position += delta;
        }
    }

    fn get_rotation_euler_deg(&self) -> Vec3 {
        self.transform_copy().euler_degrees()
    }

    fn set_rotation_euler_deg(&mut self, deg: Vec3) {
        if let Ok(mut tf) = self.scene.world.get::<&mut Transform>(self.entity) {
            tf.set_euler_degrees(deg);
        }
    }

    fn rotate_euler_deg(&mut self, delta_deg: Vec3) {
        if let Ok(mut tf) = self.scene.world.get::<&mut Transform>(self.entity) {
            let next = tf.euler_degrees() + delta_deg;
            tf.set_euler_degrees(next);
        }
    }

    fn get_scale(&self) -> Vec3 {
        self.transform_copy().scale
    }

    fn set_scale(&mut self, scale: Vec3) {
        if let Ok(mut tf) = self.scene.world.get::<&mut Transform>(self.entity) {
            tf.scale = scale;
        }
    }

    fn apply_impulse_3d(&mut self, impulse: Vec3) {
        let _ = self.physics_3d.apply_impulse(self.entity, impulse);
    }

    fn apply_impulse_2d(&mut self, impulse: Vec2) {
        let _ = self.physics_2d.apply_impulse(self.entity, impulse);
    }

    fn emit_signal(&mut self, name: &str, value: ScriptValue) {
        let source = self.scene.guid_of(self.entity);
        self.signals
            .emit(name, source, script_value_to_payload(value));
    }

    fn is_key_down(&self, key: &str) -> bool {
        self.input.is_key_down_str(key)
    }

    fn log_info(&mut self, msg: &str) {
        self.console.info("script", msg);
    }

    fn log_warn(&mut self, msg: &str) {
        self.console.warn("script", msg);
    }

    fn log_error(&mut self, msg: &str) {
        self.console.error("script", msg);
    }
}
