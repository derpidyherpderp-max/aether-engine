//! Core ECS components with serialization and runtime reflection.

use aether_core::reflect::{FieldMeta, FieldValue, FieldWidget, Reflect};
use glam::{EulerRot, Mat4, Quat, Vec2, Vec3};
use hecs::Entity;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Human-readable entity name displayed in the scene hierarchy and inspector.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Name(pub String);

impl Default for Name {
    fn default() -> Self {
        Self("Entity".to_string())
    }
}

/// Optional gameplay tag for filtering and scripting lookups.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tag(pub String);

/// Enables or disables an entity in simulation and rendering queries.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Active(pub bool);

impl Default for Active {
    fn default() -> Self {
        Self(true)
    }
}

/// 32-bit layer bitmask for rendering, cameras, and physics filtering.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LayerMask(pub u32);

impl Default for LayerMask {
    fn default() -> Self {
        Self(1)
    }
}

/// Local-space spatial transform using right-handed Y-up coordinates (`+X` right, `+Y` up, `-Z` forward).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Transform {
    pub position: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl Transform {
    /// Creates a transform at `position` with identity rotation and unit scale.
    pub fn from_position(position: Vec3) -> Self {
        Self {
            position,
            ..Self::default()
        }
    }

    /// Creates a transform from explicit position, rotation, and scale.
    pub fn from_pos_rot_scale(position: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            position,
            rotation,
            scale,
        }
    }

    /// Computes the local TRS transformation matrix.
    pub fn local_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.position)
    }

    /// Returns Euler angles in degrees as `(pitch_x, yaw_y, roll_z)` using `YXZ` order.
    pub fn euler_degrees(&self) -> Vec3 {
        let (y, x, z) = self.rotation.to_euler(EulerRot::YXZ);
        Vec3::new(x.to_degrees(), y.to_degrees(), z.to_degrees())
    }

    /// Sets rotation from Euler angles in degrees `(pitch_x, yaw_y, roll_z)` using `YXZ` order.
    pub fn set_euler_degrees(&mut self, degrees: Vec3) {
        self.rotation = Quat::from_euler(
            EulerRot::YXZ,
            degrees.y.to_radians(),
            degrees.x.to_radians(),
            degrees.z.to_radians(),
        )
        .normalize();
    }

    /// Unit forward vector (`-Z` in local space).
    pub fn forward(&self) -> Vec3 {
        (self.rotation * Vec3::NEG_Z).normalize_or_zero()
    }

    /// Unit right vector (`+X` in local space).
    pub fn right(&self) -> Vec3 {
        (self.rotation * Vec3::X).normalize_or_zero()
    }

    /// Unit up vector (`+Y` in local space).
    pub fn up(&self) -> Vec3 {
        (self.rotation * Vec3::Y).normalize_or_zero()
    }
}

const TRANSFORM_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("position", FieldWidget::DragSpeed(0.05), false),
    FieldMeta::new("rotation_euler", FieldWidget::DragSpeed(0.5), false),
    FieldMeta::new("scale", FieldWidget::DragSpeed(0.05), false),
];

impl Reflect for Transform {
    fn type_name(&self) -> &'static str {
        "Transform"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        TRANSFORM_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "position" => Some(FieldValue::Vec3(self.position)),
            "rotation_euler" => Some(FieldValue::Vec3(self.euler_degrees())),
            "scale" => Some(FieldValue::Vec3(self.scale)),
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match (name, value) {
            ("position", FieldValue::Vec3(v)) => {
                self.position = v;
                true
            }
            ("rotation_euler", FieldValue::Vec3(v)) => {
                self.set_euler_degrees(v);
                true
            }
            ("scale", FieldValue::Vec3(v)) => {
                self.scale = v;
                true
            }
            _ => false,
        }
    }
}

/// World-space transformation matrix computed by [`crate::Scene::propagate_transforms`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlobalTransform(pub Mat4);

impl Default for GlobalTransform {
    fn default() -> Self {
        Self(Mat4::IDENTITY)
    }
}

/// Runtime-only parent/children links inside the scene tree. Serialized via [`aether_core::EntityGuid`].
#[derive(Clone, Debug, Default)]
pub struct Hierarchy {
    pub parent: Option<Entity>,
    pub children: Vec<Entity>,
}

/// Built-in procedural primitive mesh shapes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrimitiveKind {
    Cube,
    Sphere,
    Plane,
    Cylinder,
    Capsule,
    Torus,
    Quad,
}

/// Source geometry referenced by a [`MeshRenderer`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MeshSource {
    Primitive(PrimitiveKind),
    Asset(String),
}

impl Default for MeshSource {
    fn default() -> Self {
        Self::Primitive(PrimitiveKind::Cube)
    }
}

/// Physically-based metallic/roughness material parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaterialData {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub emissive_strength: f32,
    pub albedo_texture: Option<String>,
}

impl Default for MaterialData {
    fn default() -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 1.0,
            albedo_texture: None,
        }
    }
}

const MATERIAL_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("base_color", FieldWidget::ColorRgba, false),
    FieldMeta::new(
        "metallic",
        FieldWidget::Slider { min: 0.0, max: 1.0 },
        false,
    ),
    FieldMeta::new(
        "roughness",
        FieldWidget::Slider { min: 0.0, max: 1.0 },
        false,
    ),
    FieldMeta::new("emissive", FieldWidget::ColorRgba, false),
    FieldMeta::new("emissive_strength", FieldWidget::DragSpeed(0.1), false),
    FieldMeta::new(
        "albedo_texture",
        FieldWidget::AssetPath("png,jpg,jpeg,bmp,tga"),
        false,
    ),
];

impl Reflect for MaterialData {
    fn type_name(&self) -> &'static str {
        "MaterialData"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        MATERIAL_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "base_color" => Some(FieldValue::Color(self.base_color)),
            "metallic" => Some(FieldValue::Float(self.metallic)),
            "roughness" => Some(FieldValue::Float(self.roughness)),
            "emissive" => Some(FieldValue::Color([
                self.emissive[0],
                self.emissive[1],
                self.emissive[2],
                1.0,
            ])),
            "emissive_strength" => Some(FieldValue::Float(self.emissive_strength)),
            "albedo_texture" => Some(FieldValue::String(
                self.albedo_texture.clone().unwrap_or_default(),
            )),
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match name {
            "base_color" => match value.as_color() {
                Some(c) => {
                    self.base_color = c;
                    true
                }
                None => false,
            },
            "metallic" => match value {
                FieldValue::Float(v) => {
                    self.metallic = v.clamp(0.0, 1.0);
                    true
                }
                _ => false,
            },
            "roughness" => match value {
                FieldValue::Float(v) => {
                    self.roughness = v.clamp(0.0, 1.0);
                    true
                }
                _ => false,
            },
            "emissive" => match value.as_color() {
                Some(c) => {
                    self.emissive = [c[0], c[1], c[2]];
                    true
                }
                None => false,
            },
            "emissive_strength" => match value {
                FieldValue::Float(v) => {
                    self.emissive_strength = v.max(0.0);
                    true
                }
                _ => false,
            },
            "albedo_texture" => match value {
                FieldValue::String(s) => {
                    self.albedo_texture = if s.is_empty() { None } else { Some(s) };
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

/// 3D mesh renderable component.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshRenderer {
    pub mesh: MeshSource,
    pub material: MaterialData,
    pub cast_shadows: bool,
    pub visible: bool,
}

impl Default for MeshRenderer {
    fn default() -> Self {
        Self {
            mesh: MeshSource::default(),
            material: MaterialData::default(),
            cast_shadows: true,
            visible: true,
        }
    }
}

/// Camera projection model.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CameraProjection {
    Perspective { fov_y_deg: f32 },
    Orthographic { size: f32 },
}

impl Default for CameraProjection {
    fn default() -> Self {
        Self::Perspective { fov_y_deg: 60.0 }
    }
}

/// Camera component supporting perspective and orthographic projections.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraComponent {
    pub projection: CameraProjection,
    pub near: f32,
    pub far: f32,
    pub is_primary: bool,
    pub clear_color: [f32; 4],
}

impl Default for CameraComponent {
    fn default() -> Self {
        Self {
            projection: CameraProjection::default(),
            near: 0.1,
            far: 1000.0,
            is_primary: true,
            clear_color: [0.08, 0.09, 0.12, 1.0],
        }
    }
}

const CAMERA_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("near", FieldWidget::DragSpeed(0.01), false),
    FieldMeta::new("far", FieldWidget::DragSpeed(1.0), false),
    FieldMeta::new("is_primary", FieldWidget::Default, false),
    FieldMeta::new("clear_color", FieldWidget::ColorRgba, false),
    FieldMeta::new(
        "fov_y_deg",
        FieldWidget::Slider {
            min: 1.0,
            max: 170.0,
        },
        false,
    ),
    FieldMeta::new("ortho_size", FieldWidget::DragSpeed(0.1), false),
];

impl Reflect for CameraComponent {
    fn type_name(&self) -> &'static str {
        "CameraComponent"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        CAMERA_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "near" => Some(FieldValue::Float(self.near)),
            "far" => Some(FieldValue::Float(self.far)),
            "is_primary" => Some(FieldValue::Bool(self.is_primary)),
            "clear_color" => Some(FieldValue::Color(self.clear_color)),
            "fov_y_deg" => match self.projection {
                CameraProjection::Perspective { fov_y_deg } => Some(FieldValue::Float(fov_y_deg)),
                CameraProjection::Orthographic { .. } => None,
            },
            "ortho_size" => match self.projection {
                CameraProjection::Orthographic { size } => Some(FieldValue::Float(size)),
                CameraProjection::Perspective { .. } => None,
            },
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match name {
            "near" => match value {
                FieldValue::Float(v) => {
                    self.near = v.max(0.001);
                    true
                }
                _ => false,
            },
            "far" => match value {
                FieldValue::Float(v) => {
                    self.far = v.max(self.near + 0.001);
                    true
                }
                _ => false,
            },
            "is_primary" => match value {
                FieldValue::Bool(v) => {
                    self.is_primary = v;
                    true
                }
                _ => false,
            },
            "clear_color" => match value.as_color() {
                Some(c) => {
                    self.clear_color = c;
                    true
                }
                None => false,
            },
            "fov_y_deg" => match (&mut self.projection, value) {
                (CameraProjection::Perspective { fov_y_deg }, FieldValue::Float(v)) => {
                    *fov_y_deg = v.clamp(1.0, 170.0);
                    true
                }
                _ => false,
            },
            "ortho_size" => match (&mut self.projection, value) {
                (CameraProjection::Orthographic { size }, FieldValue::Float(v)) => {
                    *size = v.max(0.01);
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

/// Analytical light source type.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum LightKind {
    #[default]
    Directional,
    Point {
        range: f32,
    },
    Spot {
        range: f32,
        inner_deg: f32,
        outer_deg: f32,
    },
}

/// Scene light component for directional, point, and spot illumination.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LightComponent {
    pub kind: LightKind,
    pub color: [f32; 3],
    pub intensity: f32,
    pub cast_shadows: bool,
}

impl Default for LightComponent {
    fn default() -> Self {
        Self {
            kind: LightKind::default(),
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            cast_shadows: true,
        }
    }
}

const LIGHT_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("color", FieldWidget::ColorRgba, false),
    FieldMeta::new("intensity", FieldWidget::DragSpeed(0.1), false),
    FieldMeta::new("cast_shadows", FieldWidget::Default, false),
    FieldMeta::new("range", FieldWidget::DragSpeed(0.25), false),
    FieldMeta::new(
        "inner_deg",
        FieldWidget::Slider {
            min: 0.0,
            max: 90.0,
        },
        false,
    ),
    FieldMeta::new(
        "outer_deg",
        FieldWidget::Slider {
            min: 0.0,
            max: 90.0,
        },
        false,
    ),
];

impl Reflect for LightComponent {
    fn type_name(&self) -> &'static str {
        "LightComponent"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        LIGHT_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "color" => Some(FieldValue::Color([
                self.color[0],
                self.color[1],
                self.color[2],
                1.0,
            ])),
            "intensity" => Some(FieldValue::Float(self.intensity)),
            "cast_shadows" => Some(FieldValue::Bool(self.cast_shadows)),
            "range" => match self.kind {
                LightKind::Directional => None,
                LightKind::Point { range } | LightKind::Spot { range, .. } => {
                    Some(FieldValue::Float(range))
                }
            },
            "inner_deg" => match self.kind {
                LightKind::Spot { inner_deg, .. } => Some(FieldValue::Float(inner_deg)),
                _ => None,
            },
            "outer_deg" => match self.kind {
                LightKind::Spot { outer_deg, .. } => Some(FieldValue::Float(outer_deg)),
                _ => None,
            },
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match name {
            "color" => match value.as_color() {
                Some(c) => {
                    self.color = [c[0], c[1], c[2]];
                    true
                }
                None => false,
            },
            "intensity" => match value {
                FieldValue::Float(v) => {
                    self.intensity = v.max(0.0);
                    true
                }
                _ => false,
            },
            "cast_shadows" => match value {
                FieldValue::Bool(v) => {
                    self.cast_shadows = v;
                    true
                }
                _ => false,
            },
            "range" => match (&mut self.kind, value) {
                (LightKind::Point { range } | LightKind::Spot { range, .. }, FieldValue::Float(v)) => {
                    *range = v.max(0.0);
                    true
                }
                _ => false,
            },
            "inner_deg" => match (&mut self.kind, value) {
                (LightKind::Spot { inner_deg, .. }, FieldValue::Float(v)) => {
                    *inner_deg = v.clamp(0.0, 90.0);
                    true
                }
                _ => false,
            },
            "outer_deg" => match (&mut self.kind, value) {
                (LightKind::Spot { outer_deg, .. }, FieldValue::Float(v)) => {
                    *outer_deg = v.clamp(0.0, 90.0);
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

/// 2D sprite component rendered on the dedicated sprite pipeline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sprite2D {
    pub texture: Option<String>,
    pub color: [f32; 4],
    pub size: Vec2,
    pub pivot: Vec2,
    pub z_order: i32,
    pub flip_x: bool,
    pub flip_y: bool,
    pub uv_rect: [f32; 4],
}

impl Default for Sprite2D {
    fn default() -> Self {
        Self {
            texture: None,
            color: [1.0, 1.0, 1.0, 1.0],
            size: Vec2::ONE,
            pivot: Vec2::splat(0.5),
            z_order: 0,
            flip_x: false,
            flip_y: false,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
        }
    }
}

const SPRITE2D_FIELDS: &[FieldMeta] = &[
    FieldMeta::new(
        "texture",
        FieldWidget::AssetPath("png,jpg,jpeg,bmp,tga"),
        false,
    ),
    FieldMeta::new("color", FieldWidget::ColorRgba, false),
    FieldMeta::new("size", FieldWidget::DragSpeed(0.05), false),
    FieldMeta::new("pivot", FieldWidget::DragSpeed(0.02), false),
    FieldMeta::new("z_order", FieldWidget::Default, false),
    FieldMeta::new("flip_x", FieldWidget::Default, false),
    FieldMeta::new("flip_y", FieldWidget::Default, false),
];

impl Reflect for Sprite2D {
    fn type_name(&self) -> &'static str {
        "Sprite2D"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        SPRITE2D_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "texture" => Some(FieldValue::String(self.texture.clone().unwrap_or_default())),
            "color" => Some(FieldValue::Color(self.color)),
            "size" => Some(FieldValue::Vec2(self.size)),
            "pivot" => Some(FieldValue::Vec2(self.pivot)),
            "z_order" => Some(FieldValue::Int(i64::from(self.z_order))),
            "flip_x" => Some(FieldValue::Bool(self.flip_x)),
            "flip_y" => Some(FieldValue::Bool(self.flip_y)),
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match name {
            "texture" => match value {
                FieldValue::String(s) => {
                    self.texture = if s.is_empty() { None } else { Some(s) };
                    true
                }
                _ => false,
            },
            "color" => match value.as_color() {
                Some(c) => {
                    self.color = c;
                    true
                }
                None => false,
            },
            "size" => match value {
                FieldValue::Vec2(v) => {
                    self.size = v;
                    true
                }
                _ => false,
            },
            "pivot" => match value {
                FieldValue::Vec2(v) => {
                    self.pivot = v;
                    true
                }
                _ => false,
            },
            "z_order" => match value {
                FieldValue::Int(v) => {
                    self.z_order = v as i32;
                    true
                }
                _ => false,
            },
            "flip_x" => match value {
                FieldValue::Bool(v) => {
                    self.flip_x = v;
                    true
                }
                _ => false,
            },
            "flip_y" => match value {
                FieldValue::Bool(v) => {
                    self.flip_y = v;
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

/// Shared rigid-body simulation mode for 3D and 2D physics.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BodyType {
    #[default]
    Dynamic,
    Fixed,
    KinematicPosition,
}

/// Declarative descriptor for a 3D rigid body.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RigidBody3DDesc {
    pub body_type: BodyType,
    pub mass: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    pub lock_rotations: bool,
}

impl Default for RigidBody3DDesc {
    fn default() -> Self {
        Self {
            body_type: BodyType::Dynamic,
            mass: 1.0,
            linear_damping: 0.0,
            angular_damping: 0.05,
            gravity_scale: 1.0,
            lock_rotations: false,
        }
    }
}

/// 3D collider primitive shape. `Cuboid` stores half-extents.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Collider3DShape {
    Cuboid(Vec3),
    Ball(f32),
    CapsuleY { half_height: f32, radius: f32 },
}

impl Default for Collider3DShape {
    fn default() -> Self {
        Self::Cuboid(Vec3::splat(0.5))
    }
}

/// Declarative descriptor for a 3D collider.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Collider3DDesc {
    pub shape: Collider3DShape,
    pub restitution: f32,
    pub friction: f32,
    pub is_sensor: bool,
}

impl Default for Collider3DDesc {
    fn default() -> Self {
        Self {
            shape: Collider3DShape::default(),
            restitution: 0.1,
            friction: 0.5,
            is_sensor: false,
        }
    }
}

/// Declarative descriptor for a 2D rigid body.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RigidBody2DDesc {
    pub body_type: BodyType,
    pub mass: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    pub lock_rotation: bool,
}

impl Default for RigidBody2DDesc {
    fn default() -> Self {
        Self {
            body_type: BodyType::Dynamic,
            mass: 1.0,
            linear_damping: 0.0,
            angular_damping: 0.05,
            gravity_scale: 1.0,
            lock_rotation: false,
        }
    }
}

/// 2D collider primitive shape. `Cuboid` stores half-extents.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Collider2DShape {
    Cuboid(Vec2),
    Ball(f32),
}

impl Default for Collider2DShape {
    fn default() -> Self {
        Self::Cuboid(Vec2::splat(0.5))
    }
}

/// Declarative descriptor for a 2D collider.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Collider2DDesc {
    pub shape: Collider2DShape,
    pub restitution: f32,
    pub friction: f32,
    pub is_sensor: bool,
}

impl Default for Collider2DDesc {
    fn default() -> Self {
        Self {
            shape: Collider2DShape::default(),
            restitution: 0.1,
            friction: 0.5,
            is_sensor: false,
        }
    }
}

/// Reference to an Aether Blueprint graph asset attached to an entity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlueprintRef {
    pub path: String,
    pub enabled: bool,
}

impl Default for BlueprintRef {
    fn default() -> Self {
        Self {
            path: String::new(),
            enabled: true,
        }
    }
}

/// Reference to a Rhai script asset attached to an entity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RhaiScriptRef {
    pub path: String,
    pub enabled: bool,
}

impl Default for RhaiScriptRef {
    fn default() -> Self {
        Self {
            path: String::new(),
            enabled: true,
        }
    }
}

/// Declarative descriptor for a sound source attached to an entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioSourceDesc {
    pub clip: String,
    pub volume: f32,
    pub looping: bool,
    pub spatial: bool,
    pub play_on_start: bool,
}

impl Default for AudioSourceDesc {
    fn default() -> Self {
        Self {
            clip: String::new(),
            volume: 1.0,
            looping: false,
            spatial: true,
            play_on_start: false,
        }
    }
}

/// Marker component designating the active audio listener entity.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioListenerTag;

/// Tracks the prefab asset origin and per-instance reflected field overrides.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PrefabInstance {
    pub source: String,
    pub overrides: HashMap<String, FieldValue>,
}
