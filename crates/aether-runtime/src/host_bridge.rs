//! Bridge connecting `aether-scripting` (`ScriptHost`) to live ECS, physics, signals, input, and logs.

use aether_core::{ConsoleLogBuffer, EntityGuid, InputState, SignalBus, SignalPayload};
use aether_physics::{PhysicsWorld2D, PhysicsWorld3D};
use aether_scene::{Scene, Transform};
use aether_scripting::{ScriptHost, ScriptValue};
use glam::{Vec2, Vec3};
use uuid::Uuid;

/// Per-entity [`ScriptHost`] adapter backed by the runtime's ECS scene, physics worlds,
/// signal bus, input snapshot, and console log buffer.
pub struct SceneScriptHost<'a> {
    pub scene: &'a mut Scene,
    pub physics3d: &'a mut PhysicsWorld3D,
    pub physics2d: &'a mut PhysicsWorld2D,
    pub signals: &'a mut SignalBus,
    pub input: &'a InputState,
    pub logs: &'a ConsoleLogBuffer,
    pub entity: aether_core::hecs::Entity,
    pub guid: EntityGuid,
    pub dt: f32,
    pub elapsed: f32,
}

impl<'a> SceneScriptHost<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        scene: &'a mut Scene,
        physics3d: &'a mut PhysicsWorld3D,
        physics2d: &'a mut PhysicsWorld2D,
        signals: &'a mut SignalBus,
        input: &'a InputState,
        logs: &'a ConsoleLogBuffer,
        entity: aether_core::hecs::Entity,
        guid: EntityGuid,
        dt: f32,
        elapsed: f32,
    ) -> Self {
        Self {
            scene,
            physics3d,
            physics2d,
            signals,
            input,
            logs,
            entity,
            guid,
            dt,
            elapsed,
        }
    }

    fn ensure_transform_and_mutate<F: FnOnce(&mut Transform)>(&mut self, f: F) {
        if let Ok(mut tf) = self.scene.world.get::<&mut Transform>(self.entity) {
            f(&mut tf);
            return;
        }
        let mut tf = Transform::default();
        f(&mut tf);
        let _ = self.scene.world.insert_one(self.entity, tf);
    }
}

impl ScriptHost for SceneScriptHost<'_> {
    fn entity_id(&self) -> Uuid {
        self.guid.0
    }

    fn delta_time(&self) -> f32 {
        self.dt
    }

    fn elapsed_time(&self) -> f32 {
        self.elapsed
    }

    fn get_position(&self) -> Vec3 {
        self.scene
            .world
            .get::<&Transform>(self.entity)
            .map(|t| t.position)
            .unwrap_or(Vec3::ZERO)
    }

    fn set_position(&mut self, pos: Vec3) {
        self.ensure_transform_and_mutate(|tf| tf.position = pos);
    }

    fn translate(&mut self, delta: Vec3) {
        self.ensure_transform_and_mutate(|tf| tf.position += delta);
    }

    fn get_rotation_euler_deg(&self) -> Vec3 {
        self.scene
            .world
            .get::<&Transform>(self.entity)
            .map(|t| t.euler_degrees())
            .unwrap_or(Vec3::ZERO)
    }

    fn set_rotation_euler_deg(&mut self, deg: Vec3) {
        self.ensure_transform_and_mutate(|tf| tf.set_euler_degrees(deg));
    }

    fn rotate_euler_deg(&mut self, delta_deg: Vec3) {
        self.ensure_transform_and_mutate(|tf| {
            let next = tf.euler_degrees() + delta_deg;
            tf.set_euler_degrees(next);
        });
    }

    fn get_scale(&self) -> Vec3 {
        self.scene
            .world
            .get::<&Transform>(self.entity)
            .map(|t| t.scale)
            .unwrap_or(Vec3::ONE)
    }

    fn set_scale(&mut self, scale: Vec3) {
        self.ensure_transform_and_mutate(|tf| tf.scale = scale);
    }

    fn apply_impulse_3d(&mut self, impulse: Vec3) {
        self.physics3d.apply_impulse(self.entity, impulse);
    }

    fn apply_impulse_2d(&mut self, impulse: Vec2) {
        self.physics2d.apply_impulse(self.entity, impulse);
    }

    fn emit_signal(&mut self, name: &str, value: ScriptValue) {
        self.signals
            .emit(name, Some(self.guid), script_value_to_payload(value));
    }

    fn is_key_down(&self, key: &str) -> bool {
        self.input.is_key_down_str(key)
    }

    fn log_info(&mut self, msg: &str) {
        tracing::info!(target: "aether_runtime::script", entity = %self.guid, "{msg}");
        self.logs.info("script", msg);
    }

    fn log_warn(&mut self, msg: &str) {
        tracing::warn!(target: "aether_runtime::script", entity = %self.guid, "{msg}");
        self.logs.warn("script", msg);
    }

    fn log_error(&mut self, msg: &str) {
        tracing::error!(target: "aether_runtime::script", entity = %self.guid, "{msg}");
        self.logs.error("script", msg);
    }
}

/// Converts a dynamic [`ScriptValue`] into a [`SignalPayload`].
pub fn script_value_to_payload(value: ScriptValue) -> SignalPayload {
    match value {
        ScriptValue::None => SignalPayload::None,
        ScriptValue::Bool(v) => SignalPayload::Bool(v),
        ScriptValue::Int(v) => SignalPayload::Int(v),
        ScriptValue::Float(v) => SignalPayload::Float(v),
        ScriptValue::Vec2(v) => SignalPayload::Vec2(v),
        ScriptValue::Vec3(v) => SignalPayload::Vec3(v),
        ScriptValue::String(v) => SignalPayload::String(v),
        ScriptValue::Entity(id) => SignalPayload::Entity(EntityGuid(id)),
    }
}
