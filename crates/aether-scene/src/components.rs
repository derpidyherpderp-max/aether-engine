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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shader_graph: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_texture: Option<String>,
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
            shader_graph: None,
            normal_texture: None,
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
    FieldMeta::new(
        "shader_graph",
        FieldWidget::AssetPath("matgraph.ron"),
        false,
    ),
    FieldMeta::new("normal_texture", FieldWidget::AssetPath("png"), false),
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
            "shader_graph" => Some(FieldValue::String(
                self.shader_graph.clone().unwrap_or_default(),
            )),
            "normal_texture" => Some(FieldValue::String(
                self.normal_texture.clone().unwrap_or_default(),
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
            "shader_graph" => match value {
                FieldValue::String(s) => {
                    self.shader_graph = if s.is_empty() { None } else { Some(s) };
                    true
                }
                _ => false,
            },
            "normal_texture" => match value {
                FieldValue::String(s) => {
                    self.normal_texture = if s.is_empty() { None } else { Some(s) };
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
    #[serde(default)]
    pub use_meshlets: bool,
}

impl Default for MeshRenderer {
    fn default() -> Self {
        Self {
            mesh: MeshSource::default(),
            material: MaterialData::default(),
            cast_shadows: true,
            visible: true,
            use_meshlets: false,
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

/// Tile palette entry referenced by 1-based tile IDs in [`Tilemap2D`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TileDef {
    pub name: String,
    pub color: [f32; 4],
    pub solid: bool,
    pub auto_tile_group: Option<u8>,
}

/// 2D tile grid with 4-bit cardinal auto-tiling (Y-up: N=1, E=2, S=4, W=8) and greedy collider baking.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tilemap2D {
    pub width: u32,
    pub height: u32,
    pub tile_size: f32,
    pub z_order: i32,
    pub palette: Vec<TileDef>,
    pub tiles: Vec<u16>,
    #[serde(default)]
    pub auto_tile_masks: Vec<u8>,
}

impl Default for Tilemap2D {
    fn default() -> Self {
        Self::new(16, 16, 1.0)
    }
}

impl Tilemap2D {
    /// Creates an empty tilemap filled with tile ID `0` (Empty) and [`Self::default_palette`].
    pub fn new(width: u32, height: u32, tile_size: f32) -> Self {
        let len = (width as usize).saturating_mul(height as usize);
        Self {
            width,
            height,
            tile_size,
            z_order: 0,
            palette: Self::default_palette(),
            tiles: vec![0; len],
            auto_tile_masks: vec![0; len],
        }
    }

    /// Default 5-entry solid palette where index 0 corresponds to tile ID 1 (`0` is implied Empty).
    pub fn default_palette() -> Vec<TileDef> {
        vec![
            TileDef {
                name: "Slate Stone".to_string(),
                color: [0.24, 0.28, 0.36, 1.0],
                solid: true,
                auto_tile_group: Some(1),
            },
            TileDef {
                name: "Neon Cyan Trim".to_string(),
                color: [0.12, 0.80, 0.96, 1.0],
                solid: true,
                auto_tile_group: Some(2),
            },
            TileDef {
                name: "Amber Brick".to_string(),
                color: [0.82, 0.44, 0.16, 1.0],
                solid: true,
                auto_tile_group: Some(3),
            },
            TileDef {
                name: "Moss Platform".to_string(),
                color: [0.26, 0.62, 0.34, 1.0],
                solid: true,
                auto_tile_group: Some(4),
            },
            TileDef {
                name: "Hazard Gold".to_string(),
                color: [0.94, 0.74, 0.14, 1.0],
                solid: true,
                auto_tile_group: Some(5),
            },
        ]
    }

    fn cell_index(&self, x: u32, y: u32) -> Option<usize> {
        if x < self.width && y < self.height {
            let idx = (y as usize)
                .checked_mul(self.width as usize)?
                .checked_add(x as usize)?;
            (idx < self.tiles.len()).then_some(idx)
        } else {
            None
        }
    }

    fn tile_def(&self, tile_id: u16) -> Option<&TileDef> {
        if tile_id == 0 {
            None
        } else {
            self.palette.get((tile_id - 1) as usize)
        }
    }

    fn tile_auto_group(&self, x: u32, y: u32) -> Option<u8> {
        let id = self.get_tile(x, y);
        self.tile_def(id).and_then(|d| d.auto_tile_group)
    }

    fn compute_mask(&self, x: u32, y: u32) -> u8 {
        let Some(group) = self.tile_auto_group(x, y) else {
            return 0;
        };
        let mut mask = 0u8;
        // Y-up coordinates: N = y + 1, E = x + 1, S = y - 1, W = x - 1.
        if y + 1 < self.height && self.tile_auto_group(x, y + 1) == Some(group) {
            mask |= 1;
        }
        if x + 1 < self.width && self.tile_auto_group(x + 1, y) == Some(group) {
            mask |= 2;
        }
        if y > 0 && self.tile_auto_group(x, y - 1) == Some(group) {
            mask |= 4;
        }
        if x > 0 && self.tile_auto_group(x - 1, y) == Some(group) {
            mask |= 8;
        }
        mask
    }

    /// Returns the tile ID at `(x, y)`, or `0` (Empty) if out of bounds.
    pub fn get_tile(&self, x: u32, y: u32) -> u16 {
        self.cell_index(x, y).map_or(0, |idx| self.tiles[idx])
    }

    /// Sets the tile ID at `(x, y)` and recomputes 4-bit auto-tile masks for self and cardinal neighbors.
    pub fn set_tile(&mut self, x: u32, y: u32, tile_id: u16) {
        let Some(idx) = self.cell_index(x, y) else {
            return;
        };
        self.tiles[idx] = tile_id;

        if self.auto_tile_masks.len() != self.tiles.len() {
            self.recompute_auto_tiles();
            return;
        }

        self.auto_tile_masks[idx] = self.compute_mask(x, y);
        if y + 1 < self.height {
            if let Some(n_idx) = self.cell_index(x, y + 1) {
                self.auto_tile_masks[n_idx] = self.compute_mask(x, y + 1);
            }
        }
        if x + 1 < self.width {
            if let Some(e_idx) = self.cell_index(x + 1, y) {
                self.auto_tile_masks[e_idx] = self.compute_mask(x + 1, y);
            }
        }
        if y > 0 {
            if let Some(s_idx) = self.cell_index(x, y - 1) {
                self.auto_tile_masks[s_idx] = self.compute_mask(x, y - 1);
            }
        }
        if x > 0 {
            if let Some(w_idx) = self.cell_index(x - 1, y) {
                self.auto_tile_masks[w_idx] = self.compute_mask(x - 1, y);
            }
        }
    }

    /// Recomputes 4-bit cardinal auto-tile masks for every cell in the tilemap.
    pub fn recompute_auto_tiles(&mut self) {
        self.auto_tile_masks.resize(self.tiles.len(), 0);
        for y in 0..self.height {
            for x in 0..self.width {
                if let Some(idx) = self.cell_index(x, y) {
                    self.auto_tile_masks[idx] = self.compute_mask(x, y);
                }
            }
        }
    }

    /// Flood-fills the 4-connected region starting at `(x, y)` with `tile_id`, returning cells changed.
    pub fn flood_fill(&mut self, x: u32, y: u32, tile_id: u16) -> usize {
        if self.cell_index(x, y).is_none() {
            return 0;
        }
        let target = self.get_tile(x, y);
        if target == tile_id {
            return 0;
        }

        let mut stack = vec![(x, y)];
        let mut changed = 0usize;
        while let Some((cx, cy)) = stack.pop() {
            let Some(idx) = self.cell_index(cx, cy) else {
                continue;
            };
            if self.tiles[idx] != target {
                continue;
            }
            self.tiles[idx] = tile_id;
            changed += 1;

            if cy + 1 < self.height {
                stack.push((cx, cy + 1));
            }
            if cx + 1 < self.width {
                stack.push((cx + 1, cy));
            }
            if cy > 0 {
                stack.push((cx, cy - 1));
            }
            if cx > 0 {
                stack.push((cx - 1, cy));
            }
        }

        if changed > 0 {
            self.recompute_auto_tiles();
        }
        changed
    }

    fn is_solid_cell(&self, x: u32, y: u32) -> bool {
        let id = self.get_tile(x, y);
        self.tile_def(id).is_some_and(|d| d.solid)
    }

    /// Greedily merges contiguous solid tiles into axis-aligned `(center_local, half_extents)` rectangles.
    pub fn bake_collider_rects(&self) -> Vec<(Vec2, Vec2)> {
        if self.width == 0 || self.height == 0 || self.tile_size <= 0.0 {
            return Vec::new();
        }
        let origin_x = -(self.width as f32) * self.tile_size * 0.5;
        let origin_y = -(self.height as f32) * self.tile_size * 0.5;
        let mut visited = vec![false; self.tiles.len()];
        let mut rects = Vec::new();

        for y in 0..self.height {
            for x in 0..self.width {
                let Some(start_idx) = self.cell_index(x, y) else {
                    continue;
                };
                if visited[start_idx] || !self.is_solid_cell(x, y) {
                    continue;
                }

                let mut rect_w = 1u32;
                while x + rect_w < self.width {
                    let Some(next_idx) = self.cell_index(x + rect_w, y) else {
                        break;
                    };
                    if visited[next_idx] || !self.is_solid_cell(x + rect_w, y) {
                        break;
                    }
                    rect_w += 1;
                }

                let mut rect_h = 1u32;
                'expand_h: while y + rect_h < self.height {
                    for dx in 0..rect_w {
                        let Some(check_idx) = self.cell_index(x + dx, y + rect_h) else {
                            break 'expand_h;
                        };
                        if visited[check_idx] || !self.is_solid_cell(x + dx, y + rect_h) {
                            break 'expand_h;
                        }
                    }
                    rect_h += 1;
                }

                for dy in 0..rect_h {
                    for dx in 0..rect_w {
                        if let Some(mark_idx) = self.cell_index(x + dx, y + dy) {
                            visited[mark_idx] = true;
                        }
                    }
                }

                let center = Vec2::new(
                    origin_x + (x as f32 + rect_w as f32 * 0.5) * self.tile_size,
                    origin_y + (y as f32 + rect_h as f32 * 0.5) * self.tile_size,
                );
                let half_extents = Vec2::new(
                    rect_w as f32 * self.tile_size * 0.5,
                    rect_h as f32 * self.tile_size * 0.5,
                );
                rects.push((center, half_extents));
            }
        }

        rects
    }

    /// Converts a local-space position (centered around `(0, 0)`) to tile coordinates `(x, y)`.
    pub fn world_to_tile(&self, local_pos: Vec2) -> Option<(u32, u32)> {
        if self.width == 0 || self.height == 0 || self.tile_size <= 0.0 {
            return None;
        }
        let origin_x = -(self.width as f32) * self.tile_size * 0.5;
        let origin_y = -(self.height as f32) * self.tile_size * 0.5;
        let gx = ((local_pos.x - origin_x) / self.tile_size).floor();
        let gy = ((local_pos.y - origin_y) / self.tile_size).floor();
        if !gx.is_finite() || !gy.is_finite() || gx < 0.0 || gy < 0.0 {
            return None;
        }
        let tx = gx as u32;
        let ty = gy as u32;
        (tx < self.width && ty < self.height).then_some((tx, ty))
    }

    /// Returns the local-space center position of tile `(x, y)` with the tilemap centered at `(0, 0)`.
    pub fn tile_to_local_center(&self, x: u32, y: u32) -> Vec2 {
        let origin_x = -(self.width as f32) * self.tile_size * 0.5;
        let origin_y = -(self.height as f32) * self.tile_size * 0.5;
        Vec2::new(
            origin_x + (x as f32 + 0.5) * self.tile_size,
            origin_y + (y as f32 + 0.5) * self.tile_size,
        )
    }
}

/// 2D illumination mode for [`Light2D`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum Light2DKind {
    #[default]
    Point,
    Spot {
        direction_deg: f32,
        cone_deg: f32,
    },
    Ambient,
}

/// 2D light source component for point, spot, and ambient 2D lighting.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Light2D {
    pub kind: Light2DKind,
    pub color: [f32; 3],
    pub intensity: f32,
    pub radius: f32,
    pub falloff: f32,
    pub cast_shadows: bool,
}

impl Default for Light2D {
    fn default() -> Self {
        Self {
            kind: Light2DKind::Point,
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            radius: 6.0,
            falloff: 1.5,
            cast_shadows: true,
        }
    }
}

const LIGHT2D_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("color", FieldWidget::ColorRgba, false),
    FieldMeta::new("intensity", FieldWidget::DragSpeed(0.05), false),
    FieldMeta::new("radius", FieldWidget::DragSpeed(0.1), false),
    FieldMeta::new("falloff", FieldWidget::DragSpeed(0.05), false),
    FieldMeta::new("cast_shadows", FieldWidget::Default, false),
    FieldMeta::new(
        "direction_deg",
        FieldWidget::Slider {
            min: -180.0,
            max: 180.0,
        },
        false,
    ),
    FieldMeta::new(
        "cone_deg",
        FieldWidget::Slider {
            min: 1.0,
            max: 180.0,
        },
        false,
    ),
];

impl Reflect for Light2D {
    fn type_name(&self) -> &'static str {
        "Light2D"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        LIGHT2D_FIELDS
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
            "radius" => Some(FieldValue::Float(self.radius)),
            "falloff" => Some(FieldValue::Float(self.falloff)),
            "cast_shadows" => Some(FieldValue::Bool(self.cast_shadows)),
            "direction_deg" => match self.kind {
                Light2DKind::Spot { direction_deg, .. } => Some(FieldValue::Float(direction_deg)),
                _ => None,
            },
            "cone_deg" => match self.kind {
                Light2DKind::Spot { cone_deg, .. } => Some(FieldValue::Float(cone_deg)),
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
            "radius" => match value {
                FieldValue::Float(v) => {
                    self.radius = v.max(0.01);
                    true
                }
                _ => false,
            },
            "falloff" => match value {
                FieldValue::Float(v) => {
                    self.falloff = v.max(0.0);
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
            "direction_deg" => match (&mut self.kind, value) {
                (Light2DKind::Spot { direction_deg, .. }, FieldValue::Float(v)) => {
                    *direction_deg = v.clamp(-180.0, 180.0);
                    true
                }
                _ => false,
            },
            "cone_deg" => match (&mut self.kind, value) {
                (Light2DKind::Spot { cone_deg, .. }, FieldValue::Float(v)) => {
                    *cone_deg = v.clamp(1.0, 180.0);
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

/// Skeletal mesh instance referencing a skeleton asset, optional animation controller, and cached skinning matrices.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkinnedMesh {
    pub skeleton_asset: String,
    pub animator_asset: Option<String>,
    pub active_clip: Option<String>,
    pub speed: f32,
    pub playing: bool,
    #[serde(default)]
    pub blend_param: f32,
    #[serde(skip)]
    pub bone_matrices: Vec<Mat4>,
}

impl Default for SkinnedMesh {
    fn default() -> Self {
        Self {
            skeleton_asset: String::new(),
            animator_asset: None,
            active_clip: None,
            speed: 1.0,
            playing: true,
            blend_param: 0.0,
            bone_matrices: Vec::new(),
        }
    }
}

/// Reference to a timeline/sequencer asset played by an entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SequencePlayerRef {
    pub path: String,
    pub playing: bool,
    pub looping: bool,
    pub time: f32,
}

impl Default for SequencePlayerRef {
    fn default() -> Self {
        Self {
            path: String::new(),
            playing: true,
            looping: true,
            time: 0.0,
        }
    }
}

/// Global or bounded-box post-processing override volume.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PostProcessVolume {
    pub is_global: bool,
    pub bounds_half_extents: Vec3,
    pub priority: i32,
    pub blend_distance: f32,
    pub exposure: f32,
    pub bloom_intensity: f32,
    pub bloom_threshold: f32,
    pub ssao_strength: f32,
    pub ssgi_intensity: f32,
    pub fog_enabled: bool,
    pub fog_density: f32,
    pub fog_color: [f32; 3],
    pub fog_height_falloff: f32,
    pub fog_scattering: f32,
    pub vignette_intensity: f32,
    pub chromatic_aberration: f32,
    pub saturation: f32,
    pub contrast: f32,
    pub temperature: f32,
    pub tint: f32,
}

impl Default for PostProcessVolume {
    fn default() -> Self {
        Self {
            is_global: true,
            bounds_half_extents: Vec3::splat(5.0),
            priority: 0,
            blend_distance: 2.0,
            exposure: 1.0,
            bloom_intensity: 0.38,
            bloom_threshold: 1.0,
            ssao_strength: 0.55,
            ssgi_intensity: 0.45,
            fog_enabled: true,
            fog_density: 0.008,
            fog_color: [0.58, 0.68, 0.84],
            fog_height_falloff: 0.18,
            fog_scattering: 0.55,
            vignette_intensity: 0.14,
            chromatic_aberration: 0.001,
            saturation: 1.05,
            contrast: 1.03,
            temperature: 0.0,
            tint: 0.0,
        }
    }
}

const POST_PROCESS_VOLUME_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("is_global", FieldWidget::Default, false),
    FieldMeta::new("bounds_half_extents", FieldWidget::DragSpeed(0.1), false),
    FieldMeta::new("priority", FieldWidget::Default, false),
    FieldMeta::new("blend_distance", FieldWidget::DragSpeed(0.1), false),
    FieldMeta::new("exposure", FieldWidget::DragSpeed(0.05), false),
    FieldMeta::new(
        "bloom_intensity",
        FieldWidget::Slider { min: 0.0, max: 4.0 },
        false,
    ),
    FieldMeta::new("bloom_threshold", FieldWidget::DragSpeed(0.05), false),
    FieldMeta::new(
        "ssao_strength",
        FieldWidget::Slider { min: 0.0, max: 2.0 },
        false,
    ),
    FieldMeta::new(
        "ssgi_intensity",
        FieldWidget::Slider { min: 0.0, max: 2.0 },
        false,
    ),
    FieldMeta::new("fog_enabled", FieldWidget::Default, false),
    FieldMeta::new("fog_density", FieldWidget::DragSpeed(0.001), false),
    FieldMeta::new("fog_color", FieldWidget::ColorRgba, false),
    FieldMeta::new("fog_height_falloff", FieldWidget::DragSpeed(0.01), false),
    FieldMeta::new(
        "fog_scattering",
        FieldWidget::Slider { min: 0.0, max: 1.0 },
        false,
    ),
    FieldMeta::new(
        "vignette_intensity",
        FieldWidget::Slider { min: 0.0, max: 1.0 },
        false,
    ),
    FieldMeta::new(
        "chromatic_aberration",
        FieldWidget::Slider {
            min: 0.0,
            max: 0.02,
        },
        false,
    ),
    FieldMeta::new(
        "saturation",
        FieldWidget::Slider { min: 0.0, max: 2.0 },
        false,
    ),
    FieldMeta::new(
        "contrast",
        FieldWidget::Slider { min: 0.0, max: 2.0 },
        false,
    ),
    FieldMeta::new(
        "temperature",
        FieldWidget::Slider {
            min: -1.0,
            max: 1.0,
        },
        false,
    ),
    FieldMeta::new(
        "tint",
        FieldWidget::Slider {
            min: -1.0,
            max: 1.0,
        },
        false,
    ),
];

impl Reflect for PostProcessVolume {
    fn type_name(&self) -> &'static str {
        "PostProcessVolume"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        POST_PROCESS_VOLUME_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "is_global" => Some(FieldValue::Bool(self.is_global)),
            "bounds_half_extents" => Some(FieldValue::Vec3(self.bounds_half_extents)),
            "priority" => Some(FieldValue::Int(i64::from(self.priority))),
            "blend_distance" => Some(FieldValue::Float(self.blend_distance)),
            "exposure" => Some(FieldValue::Float(self.exposure)),
            "bloom_intensity" => Some(FieldValue::Float(self.bloom_intensity)),
            "bloom_threshold" => Some(FieldValue::Float(self.bloom_threshold)),
            "ssao_strength" => Some(FieldValue::Float(self.ssao_strength)),
            "ssgi_intensity" => Some(FieldValue::Float(self.ssgi_intensity)),
            "fog_enabled" => Some(FieldValue::Bool(self.fog_enabled)),
            "fog_density" => Some(FieldValue::Float(self.fog_density)),
            "fog_color" => Some(FieldValue::Color([
                self.fog_color[0],
                self.fog_color[1],
                self.fog_color[2],
                1.0,
            ])),
            "fog_height_falloff" => Some(FieldValue::Float(self.fog_height_falloff)),
            "fog_scattering" => Some(FieldValue::Float(self.fog_scattering)),
            "vignette_intensity" => Some(FieldValue::Float(self.vignette_intensity)),
            "chromatic_aberration" => Some(FieldValue::Float(self.chromatic_aberration)),
            "saturation" => Some(FieldValue::Float(self.saturation)),
            "contrast" => Some(FieldValue::Float(self.contrast)),
            "temperature" => Some(FieldValue::Float(self.temperature)),
            "tint" => Some(FieldValue::Float(self.tint)),
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match name {
            "is_global" => match value {
                FieldValue::Bool(v) => {
                    self.is_global = v;
                    true
                }
                _ => false,
            },
            "bounds_half_extents" => match value {
                FieldValue::Vec3(v) => {
                    self.bounds_half_extents = v.max(Vec3::ZERO);
                    true
                }
                _ => false,
            },
            "priority" => match value {
                FieldValue::Int(v) => {
                    self.priority = v as i32;
                    true
                }
                _ => false,
            },
            "blend_distance" => match value {
                FieldValue::Float(v) => {
                    self.blend_distance = v.max(0.0);
                    true
                }
                _ => false,
            },
            "exposure" => match value {
                FieldValue::Float(v) => {
                    self.exposure = v.max(0.01);
                    true
                }
                _ => false,
            },
            "bloom_intensity" => match value {
                FieldValue::Float(v) => {
                    self.bloom_intensity = v.max(0.0);
                    true
                }
                _ => false,
            },
            "bloom_threshold" => match value {
                FieldValue::Float(v) => {
                    self.bloom_threshold = v.max(0.0);
                    true
                }
                _ => false,
            },
            "ssao_strength" => match value {
                FieldValue::Float(v) => {
                    self.ssao_strength = v.clamp(0.0, 2.0);
                    true
                }
                _ => false,
            },
            "ssgi_intensity" => match value {
                FieldValue::Float(v) => {
                    self.ssgi_intensity = v.clamp(0.0, 2.0);
                    true
                }
                _ => false,
            },
            "fog_enabled" => match value {
                FieldValue::Bool(v) => {
                    self.fog_enabled = v;
                    true
                }
                _ => false,
            },
            "fog_density" => match value {
                FieldValue::Float(v) => {
                    self.fog_density = v.max(0.0);
                    true
                }
                _ => false,
            },
            "fog_color" => match value.as_color() {
                Some(c) => {
                    self.fog_color = [c[0], c[1], c[2]];
                    true
                }
                None => false,
            },
            "fog_height_falloff" => match value {
                FieldValue::Float(v) => {
                    self.fog_height_falloff = v.max(0.0);
                    true
                }
                _ => false,
            },
            "fog_scattering" => match value {
                FieldValue::Float(v) => {
                    self.fog_scattering = v.clamp(0.0, 1.0);
                    true
                }
                _ => false,
            },
            "vignette_intensity" => match value {
                FieldValue::Float(v) => {
                    self.vignette_intensity = v.clamp(0.0, 1.0);
                    true
                }
                _ => false,
            },
            "chromatic_aberration" => match value {
                FieldValue::Float(v) => {
                    self.chromatic_aberration = v.max(0.0);
                    true
                }
                _ => false,
            },
            "saturation" => match value {
                FieldValue::Float(v) => {
                    self.saturation = v.max(0.0);
                    true
                }
                _ => false,
            },
            "contrast" => match value {
                FieldValue::Float(v) => {
                    self.contrast = v.max(0.0);
                    true
                }
                _ => false,
            },
            "temperature" => match value {
                FieldValue::Float(v) => {
                    self.temperature = v.clamp(-1.0, 1.0);
                    true
                }
                _ => false,
            },
            "tint" => match value {
                FieldValue::Float(v) => {
                    self.tint = v.clamp(-1.0, 1.0);
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

/// Blended post-processing parameters evaluated at a camera position.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ResolvedPostProcess {
    pub exposure: f32,
    pub bloom_intensity: f32,
    pub bloom_threshold: f32,
    pub ssao_strength: f32,
    pub ssgi_intensity: f32,
    pub fog_enabled: bool,
    pub fog_density: f32,
    pub fog_color: [f32; 3],
    pub fog_height_falloff: f32,
    pub fog_scattering: f32,
    pub vignette_intensity: f32,
    pub chromatic_aberration: f32,
    pub saturation: f32,
    pub contrast: f32,
    pub temperature: f32,
    pub tint: f32,
}

impl Default for ResolvedPostProcess {
    fn default() -> Self {
        let vol = PostProcessVolume::default();
        Self {
            exposure: vol.exposure,
            bloom_intensity: vol.bloom_intensity,
            bloom_threshold: vol.bloom_threshold,
            ssao_strength: vol.ssao_strength,
            ssgi_intensity: vol.ssgi_intensity,
            fog_enabled: vol.fog_enabled,
            fog_density: vol.fog_density,
            fog_color: vol.fog_color,
            fog_height_falloff: vol.fog_height_falloff,
            fog_scattering: vol.fog_scattering,
            vignette_intensity: vol.vignette_intensity,
            chromatic_aberration: vol.chromatic_aberration,
            saturation: vol.saturation,
            contrast: vol.contrast,
            temperature: vol.temperature,
            tint: vol.tint,
        }
    }
}

impl ResolvedPostProcess {
    fn blend_from_volume(&mut self, vol: &PostProcessVolume, weight: f32) {
        let w = weight.clamp(0.0, 1.0);
        if w <= 0.0 {
            return;
        }
        let lerp = |a: f32, b: f32| a + (b - a) * w;
        self.exposure = lerp(self.exposure, vol.exposure);
        self.bloom_intensity = lerp(self.bloom_intensity, vol.bloom_intensity);
        self.bloom_threshold = lerp(self.bloom_threshold, vol.bloom_threshold);
        self.ssao_strength = lerp(self.ssao_strength, vol.ssao_strength);
        self.ssgi_intensity = lerp(self.ssgi_intensity, vol.ssgi_intensity);
        if w >= 0.5 {
            self.fog_enabled = vol.fog_enabled;
        }
        self.fog_density = lerp(self.fog_density, vol.fog_density);
        self.fog_color = [
            lerp(self.fog_color[0], vol.fog_color[0]),
            lerp(self.fog_color[1], vol.fog_color[1]),
            lerp(self.fog_color[2], vol.fog_color[2]),
        ];
        self.fog_height_falloff = lerp(self.fog_height_falloff, vol.fog_height_falloff);
        self.fog_scattering = lerp(self.fog_scattering, vol.fog_scattering);
        self.vignette_intensity = lerp(self.vignette_intensity, vol.vignette_intensity);
        self.chromatic_aberration = lerp(self.chromatic_aberration, vol.chromatic_aberration);
        self.saturation = lerp(self.saturation, vol.saturation);
        self.contrast = lerp(self.contrast, vol.contrast);
        self.temperature = lerp(self.temperature, vol.temperature);
        self.tint = lerp(self.tint, vol.tint);
    }
}

/// Resolves active [`PostProcessVolume`] components at `camera_pos`.
///
/// Global volumes blend first in ascending `priority` order, followed by bounded box volumes in
/// ascending `priority` order using smooth signed-distance falloff over `blend_distance`.
pub fn resolve_post_process(scene: &crate::scene::Scene, camera_pos: Vec3) -> ResolvedPostProcess {
    let mut globals: Vec<(i32, [u8; 16], PostProcessVolume)> = Vec::new();
    let mut locals: Vec<(i32, [u8; 16], PostProcessVolume, Mat4)> = Vec::new();

    for (vol, gt, tf, active, guid) in scene
        .world
        .query::<(
            &PostProcessVolume,
            Option<&GlobalTransform>,
            Option<&Transform>,
            Option<&Active>,
            Option<&aether_core::EntityGuid>,
        )>()
        .iter()
    {
        if active.is_some_and(|a| !a.0) {
            continue;
        }
        let guid_bytes = guid.map_or([0u8; 16], |g| *g.as_uuid().as_bytes());
        if vol.is_global {
            globals.push((vol.priority, guid_bytes, *vol));
        } else {
            let world = gt
                .map(|g| g.0)
                .unwrap_or_else(|| tf.map_or(Mat4::IDENTITY, |t| t.local_matrix()));
            locals.push((vol.priority, guid_bytes, *vol, world));
        }
    }

    globals.sort_by_key(|(priority, guid_bytes, _)| (*priority, *guid_bytes));
    locals.sort_by_key(|(priority, guid_bytes, _, _)| (*priority, *guid_bytes));

    let mut resolved = ResolvedPostProcess::default();
    for (_, _, vol) in &globals {
        resolved.blend_from_volume(vol, 1.0);
    }

    for (_, _, vol, world) in &locals {
        let weight = box_volume_weight(camera_pos, *world, vol.bounds_half_extents, vol.blend_distance);
        resolved.blend_from_volume(vol, weight);
    }

    resolved
}

fn box_volume_weight(camera_pos: Vec3, world: Mat4, half_extents: Vec3, blend_distance: f32) -> f32 {
    let (scale, raw_rot, pos) = world.to_scale_rotation_translation();
    let rot = if raw_rot.length_squared() > 1e-8 {
        raw_rot.normalize()
    } else {
        Quat::IDENTITY
    };
    let scaled_half = half_extents.max(Vec3::ZERO) * scale.abs();
    let local_p = rot.conjugate() * (camera_pos - pos);
    let q = local_p.abs() - scaled_half;
    let outside_dist = q.max(Vec3::ZERO).length();

    if outside_dist <= 0.0 {
        return 1.0;
    }
    if blend_distance <= 0.0 || outside_dist >= blend_distance {
        return 0.0;
    }
    let t = (1.0 - outside_dist / blend_distance).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Priority-driven virtual camera component evaluated by [`crate::VirtualCameraBrain`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VirtualCamera {
    pub priority: i32,
    pub active: bool,
    pub fov_y_deg: f32,
    pub near: f32,
    pub far: f32,
    pub follow_target: Option<aether_core::EntityGuid>,
    pub follow_offset: Vec3,
    pub look_at_target: Option<aether_core::EntityGuid>,
    pub damping: f32,
    pub blend_time: f32,
    pub shake_amplitude: f32,
    pub shake_frequency: f32,
}

impl Default for VirtualCamera {
    fn default() -> Self {
        Self {
            priority: 0,
            active: true,
            fov_y_deg: 48.0,
            near: 0.1,
            far: 400.0,
            follow_target: None,
            follow_offset: Vec3::new(0.0, 2.5, 7.0),
            look_at_target: None,
            damping: 6.0,
            blend_time: 0.75,
            shake_amplitude: 0.0,
            shake_frequency: 8.0,
        }
    }
}

const VIRTUAL_CAMERA_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("priority", FieldWidget::Default, false),
    FieldMeta::new("active", FieldWidget::Default, false),
    FieldMeta::new(
        "fov_y_deg",
        FieldWidget::Slider {
            min: 1.0,
            max: 170.0,
        },
        false,
    ),
    FieldMeta::new("near", FieldWidget::DragSpeed(0.01), false),
    FieldMeta::new("far", FieldWidget::DragSpeed(1.0), false),
    FieldMeta::new("follow_target", FieldWidget::Default, false),
    FieldMeta::new("follow_offset", FieldWidget::DragSpeed(0.1), false),
    FieldMeta::new("look_at_target", FieldWidget::Default, false),
    FieldMeta::new("damping", FieldWidget::DragSpeed(0.1), false),
    FieldMeta::new("blend_time", FieldWidget::DragSpeed(0.05), false),
    FieldMeta::new("shake_amplitude", FieldWidget::DragSpeed(0.01), false),
    FieldMeta::new("shake_frequency", FieldWidget::DragSpeed(0.25), false),
];

fn parse_optional_guid(s: &str) -> Option<Option<aether_core::EntityGuid>> {
    if s.is_empty() {
        Some(None)
    } else {
        aether_core::uuid::Uuid::parse_str(s)
            .ok()
            .map(|u| Some(aether_core::EntityGuid::from_uuid(u)))
    }
}

impl Reflect for VirtualCamera {
    fn type_name(&self) -> &'static str {
        "VirtualCamera"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        VIRTUAL_CAMERA_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "priority" => Some(FieldValue::Int(i64::from(self.priority))),
            "active" => Some(FieldValue::Bool(self.active)),
            "fov_y_deg" => Some(FieldValue::Float(self.fov_y_deg)),
            "near" => Some(FieldValue::Float(self.near)),
            "far" => Some(FieldValue::Float(self.far)),
            "follow_target" => Some(FieldValue::String(
                self.follow_target.map_or_else(String::new, |g| g.to_string()),
            )),
            "follow_offset" => Some(FieldValue::Vec3(self.follow_offset)),
            "look_at_target" => Some(FieldValue::String(
                self.look_at_target.map_or_else(String::new, |g| g.to_string()),
            )),
            "damping" => Some(FieldValue::Float(self.damping)),
            "blend_time" => Some(FieldValue::Float(self.blend_time)),
            "shake_amplitude" => Some(FieldValue::Float(self.shake_amplitude)),
            "shake_frequency" => Some(FieldValue::Float(self.shake_frequency)),
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match name {
            "priority" => match value {
                FieldValue::Int(v) => {
                    self.priority = v as i32;
                    true
                }
                _ => false,
            },
            "active" => match value {
                FieldValue::Bool(v) => {
                    self.active = v;
                    true
                }
                _ => false,
            },
            "fov_y_deg" => match value {
                FieldValue::Float(v) => {
                    self.fov_y_deg = v.clamp(1.0, 170.0);
                    true
                }
                _ => false,
            },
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
            "follow_target" => match value {
                FieldValue::String(s) => match parse_optional_guid(&s) {
                    Some(g) => {
                        self.follow_target = g;
                        true
                    }
                    None => false,
                },
                _ => false,
            },
            "follow_offset" => match value {
                FieldValue::Vec3(v) => {
                    self.follow_offset = v;
                    true
                }
                _ => false,
            },
            "look_at_target" => match value {
                FieldValue::String(s) => match parse_optional_guid(&s) {
                    Some(g) => {
                        self.look_at_target = g;
                        true
                    }
                    None => false,
                },
                _ => false,
            },
            "damping" => match value {
                FieldValue::Float(v) => {
                    self.damping = v.max(0.0);
                    true
                }
                _ => false,
            },
            "blend_time" => match value {
                FieldValue::Float(v) => {
                    self.blend_time = v.max(0.0);
                    true
                }
                _ => false,
            },
            "shake_amplitude" => match value {
                FieldValue::Float(v) => {
                    self.shake_amplitude = v.max(0.0);
                    true
                }
                _ => false,
            },
            "shake_frequency" => match value {
                FieldValue::Float(v) => {
                    self.shake_frequency = v.max(0.0);
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

/// Particle emitter component referencing a `.fx.ron` asset or optional fallback preset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ParticleEmitterComponent {
    pub asset_path: String,
    pub playing: bool,
    pub seed: u32,
    pub intensity_scale: f32,
    pub preset_fallback: Option<String>,
}

impl Default for ParticleEmitterComponent {
    fn default() -> Self {
        Self {
            asset_path: String::new(),
            playing: true,
            seed: 1,
            intensity_scale: 1.0,
            preset_fallback: None,
        }
    }
}

/// Terrain component referencing a `.terrain.ron` heightfield/biome asset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TerrainComponent {
    pub asset_path: String,
    pub cast_shadows: bool,
    pub enable_foliage: bool,
    pub foliage_seed: u64,
    pub foliage_density: f32,
    pub show_splines: bool,
}

impl Default for TerrainComponent {
    fn default() -> Self {
        Self {
            asset_path: String::new(),
            cast_shadows: true,
            enable_foliage: true,
            foliage_seed: 1,
            foliage_density: 1.0,
            show_splines: true,
        }
    }
}

const TERRAIN_COMPONENT_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("asset_path", FieldWidget::AssetPath("terrain.ron"), false),
    FieldMeta::new("cast_shadows", FieldWidget::Default, false),
    FieldMeta::new("enable_foliage", FieldWidget::Default, false),
    FieldMeta::new("foliage_seed", FieldWidget::Default, false),
    FieldMeta::new(
        "foliage_density",
        FieldWidget::Slider { min: 0.0, max: 4.0 },
        false,
    ),
    FieldMeta::new("show_splines", FieldWidget::Default, false),
];

impl Reflect for TerrainComponent {
    fn type_name(&self) -> &'static str {
        "TerrainComponent"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        TERRAIN_COMPONENT_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "asset_path" => Some(FieldValue::String(self.asset_path.clone())),
            "cast_shadows" => Some(FieldValue::Bool(self.cast_shadows)),
            "enable_foliage" => Some(FieldValue::Bool(self.enable_foliage)),
            "foliage_seed" => Some(FieldValue::Int(self.foliage_seed as i64)),
            "foliage_density" => Some(FieldValue::Float(self.foliage_density)),
            "show_splines" => Some(FieldValue::Bool(self.show_splines)),
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match name {
            "asset_path" => match value {
                FieldValue::String(s) => {
                    self.asset_path = s;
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
            "enable_foliage" => match value {
                FieldValue::Bool(v) => {
                    self.enable_foliage = v;
                    true
                }
                _ => false,
            },
            "foliage_seed" => match value {
                FieldValue::Int(v) => {
                    self.foliage_seed = v.max(0) as u64;
                    true
                }
                _ => false,
            },
            "foliage_density" => match value {
                FieldValue::Float(v) => {
                    self.foliage_density = v.max(0.0);
                    true
                }
                _ => false,
            },
            "show_splines" => match value {
                FieldValue::Bool(v) => {
                    self.show_splines = v;
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

/// Procedural voxel terrain component.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VoxelTerrainComponent {
    pub visible: bool,
    pub preset: String,
    pub voxel_size: f32,
    pub seed: u64,
}

impl Default for VoxelTerrainComponent {
    fn default() -> Self {
        Self {
            visible: true,
            preset: "default".to_string(),
            voxel_size: 1.0,
            seed: 1,
        }
    }
}

const VOXEL_TERRAIN_COMPONENT_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("visible", FieldWidget::Default, false),
    FieldMeta::new("preset", FieldWidget::Default, false),
    FieldMeta::new("voxel_size", FieldWidget::DragSpeed(0.1), false),
    FieldMeta::new("seed", FieldWidget::Default, false),
];

impl Reflect for VoxelTerrainComponent {
    fn type_name(&self) -> &'static str {
        "VoxelTerrainComponent"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        VOXEL_TERRAIN_COMPONENT_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "visible" => Some(FieldValue::Bool(self.visible)),
            "preset" => Some(FieldValue::String(self.preset.clone())),
            "voxel_size" => Some(FieldValue::Float(self.voxel_size)),
            "seed" => Some(FieldValue::Int(self.seed as i64)),
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match name {
            "visible" => match value {
                FieldValue::Bool(v) => {
                    self.visible = v;
                    true
                }
                _ => false,
            },
            "preset" => match value {
                FieldValue::String(s) => {
                    self.preset = s;
                    true
                }
                _ => false,
            },
            "voxel_size" => match value {
                FieldValue::Float(v) => {
                    self.voxel_size = v.max(0.05);
                    true
                }
                _ => false,
            },
            "seed" => match value {
                FieldValue::Int(v) => {
                    self.seed = v.max(0) as u64;
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

/// Editable 3D spline component used for roads, rivers, fences, or terrain shaping.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SplineComponent {
    pub name: String,
    pub closed: bool,
    pub width: f32,
    pub kind: String,
    pub points: Vec<[f32; 3]>,
    pub conform_to_terrain: bool,
}

impl Default for SplineComponent {
    fn default() -> Self {
        Self {
            name: "Spline".to_string(),
            closed: false,
            width: 4.0,
            kind: "road".to_string(),
            points: Vec::new(),
            conform_to_terrain: true,
        }
    }
}

const SPLINE_COMPONENT_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("name", FieldWidget::Default, false),
    FieldMeta::new("closed", FieldWidget::Default, false),
    FieldMeta::new("width", FieldWidget::DragSpeed(0.1), false),
    FieldMeta::new("kind", FieldWidget::Default, false),
    FieldMeta::new("conform_to_terrain", FieldWidget::Default, false),
    FieldMeta::new("point_count", FieldWidget::Default, true),
];

impl Reflect for SplineComponent {
    fn type_name(&self) -> &'static str {
        "SplineComponent"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        SPLINE_COMPONENT_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "name" => Some(FieldValue::String(self.name.clone())),
            "closed" => Some(FieldValue::Bool(self.closed)),
            "width" => Some(FieldValue::Float(self.width)),
            "kind" => Some(FieldValue::String(self.kind.clone())),
            "conform_to_terrain" => Some(FieldValue::Bool(self.conform_to_terrain)),
            "point_count" => Some(FieldValue::Int(self.points.len() as i64)),
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match name {
            "name" => match value {
                FieldValue::String(s) => {
                    self.name = s;
                    true
                }
                _ => false,
            },
            "closed" => match value {
                FieldValue::Bool(v) => {
                    self.closed = v;
                    true
                }
                _ => false,
            },
            "width" => match value {
                FieldValue::Float(v) => {
                    self.width = v.max(0.05);
                    true
                }
                _ => false,
            },
            "kind" => match value {
                FieldValue::String(s) => {
                    self.kind = s;
                    true
                }
                _ => false,
            },
            "conform_to_terrain" => match value {
                FieldValue::Bool(v) => {
                    self.conform_to_terrain = v;
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

/// Open-world streaming cell configuration component.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldPartitionComponent {
    pub cell_size: f32,
    pub load_radius: f32,
    pub unload_radius: f32,
    pub enabled: bool,
}

impl Default for WorldPartitionComponent {
    fn default() -> Self {
        Self {
            cell_size: 64.0,
            load_radius: 192.0,
            unload_radius: 256.0,
            enabled: true,
        }
    }
}

const WORLD_PARTITION_COMPONENT_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("cell_size", FieldWidget::DragSpeed(1.0), false),
    FieldMeta::new("load_radius", FieldWidget::DragSpeed(1.0), false),
    FieldMeta::new("unload_radius", FieldWidget::DragSpeed(1.0), false),
    FieldMeta::new("enabled", FieldWidget::Default, false),
];

impl Reflect for WorldPartitionComponent {
    fn type_name(&self) -> &'static str {
        "WorldPartitionComponent"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        WORLD_PARTITION_COMPONENT_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "cell_size" => Some(FieldValue::Float(self.cell_size)),
            "load_radius" => Some(FieldValue::Float(self.load_radius)),
            "unload_radius" => Some(FieldValue::Float(self.unload_radius)),
            "enabled" => Some(FieldValue::Bool(self.enabled)),
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match name {
            "cell_size" => match value {
                FieldValue::Float(v) => {
                    self.cell_size = v.max(1.0);
                    true
                }
                _ => false,
            },
            "load_radius" => match value {
                FieldValue::Float(v) => {
                    self.load_radius = v.max(0.0);
                    self.unload_radius = self.unload_radius.max(self.load_radius);
                    true
                }
                _ => false,
            },
            "unload_radius" => match value {
                FieldValue::Float(v) => {
                    self.unload_radius = v.max(self.load_radius);
                    true
                }
                _ => false,
            },
            "enabled" => match value {
                FieldValue::Bool(v) => {
                    self.enabled = v;
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

/// Navigation agent parameters for pathfinding on a navmesh.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NavAgentComponent {
    pub radius: f32,
    pub height: f32,
    pub max_speed: f32,
    pub acceleration: f32,
    pub target: Option<[f32; 3]>,
    pub active: bool,
}

impl Default for NavAgentComponent {
    fn default() -> Self {
        Self {
            radius: 0.4,
            height: 1.8,
            max_speed: 4.5,
            acceleration: 12.0,
            target: None,
            active: true,
        }
    }
}

const NAV_AGENT_COMPONENT_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("radius", FieldWidget::DragSpeed(0.02), false),
    FieldMeta::new("height", FieldWidget::DragSpeed(0.05), false),
    FieldMeta::new("max_speed", FieldWidget::DragSpeed(0.1), false),
    FieldMeta::new("acceleration", FieldWidget::DragSpeed(0.25), false),
    FieldMeta::new("target", FieldWidget::Default, false),
    FieldMeta::new("active", FieldWidget::Default, false),
];

fn parse_optional_vec3(s: &str) -> Option<Option<[f32; 3]>> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Some(None);
    }
    let mut parts = trimmed.split(',').map(str::trim);
    let x = parts.next()?.parse::<f32>().ok()?;
    let y = parts.next()?.parse::<f32>().ok()?;
    let z = parts.next()?.parse::<f32>().ok()?;
    if parts.next().is_some() || !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return None;
    }
    Some(Some([x, y, z]))
}

impl Reflect for NavAgentComponent {
    fn type_name(&self) -> &'static str {
        "NavAgentComponent"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        NAV_AGENT_COMPONENT_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "radius" => Some(FieldValue::Float(self.radius)),
            "height" => Some(FieldValue::Float(self.height)),
            "max_speed" => Some(FieldValue::Float(self.max_speed)),
            "acceleration" => Some(FieldValue::Float(self.acceleration)),
            "target" => Some(match self.target {
                Some(t) => FieldValue::Vec3(Vec3::from_array(t)),
                None => FieldValue::String(String::new()),
            }),
            "active" => Some(FieldValue::Bool(self.active)),
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match name {
            "radius" => match value {
                FieldValue::Float(v) => {
                    self.radius = v.max(0.05);
                    true
                }
                _ => false,
            },
            "height" => match value {
                FieldValue::Float(v) => {
                    self.height = v.max(0.1);
                    true
                }
                _ => false,
            },
            "max_speed" => match value {
                FieldValue::Float(v) => {
                    self.max_speed = v.max(0.0);
                    true
                }
                _ => false,
            },
            "acceleration" => match value {
                FieldValue::Float(v) => {
                    self.acceleration = v.max(0.0);
                    true
                }
                _ => false,
            },
            "target" => match value {
                FieldValue::Vec3(v) => {
                    self.target = Some(v.to_array());
                    true
                }
                FieldValue::String(s) => match parse_optional_vec3(&s) {
                    Some(t) => {
                        self.target = t;
                        true
                    }
                    None => false,
                },
                _ => false,
            },
            "active" => match value {
                FieldValue::Bool(v) => {
                    self.active = v;
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

/// Reference to a behavior tree asset (`.bt.ron`) attached to an entity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BehaviorTreeRef {
    pub path: String,
    pub enabled: bool,
}

impl Default for BehaviorTreeRef {
    fn default() -> Self {
        Self {
            path: String::new(),
            enabled: true,
        }
    }
}

const BEHAVIOR_TREE_REF_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("path", FieldWidget::AssetPath("bt.ron"), false),
    FieldMeta::new("enabled", FieldWidget::Default, false),
];

impl Reflect for BehaviorTreeRef {
    fn type_name(&self) -> &'static str {
        "BehaviorTreeRef"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        BEHAVIOR_TREE_REF_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "path" => Some(FieldValue::String(self.path.clone())),
            "enabled" => Some(FieldValue::Bool(self.enabled)),
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match name {
            "path" => match value {
                FieldValue::String(s) => {
                    self.path = s;
                    true
                }
                _ => false,
            },
            "enabled" => match value {
                FieldValue::Bool(v) => {
                    self.enabled = v;
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

/// Reference to a finite state machine asset (`.fsm.ron`) attached to an entity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FsmRef {
    pub path: String,
    pub enabled: bool,
}

impl Default for FsmRef {
    fn default() -> Self {
        Self {
            path: String::new(),
            enabled: true,
        }
    }
}

const FSM_REF_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("path", FieldWidget::AssetPath("fsm.ron"), false),
    FieldMeta::new("enabled", FieldWidget::Default, false),
];

impl Reflect for FsmRef {
    fn type_name(&self) -> &'static str {
        "FsmRef"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        FSM_REF_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "path" => Some(FieldValue::String(self.path.clone())),
            "enabled" => Some(FieldValue::Bool(self.enabled)),
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match name {
            "path" => match value {
                FieldValue::String(s) => {
                    self.path = s;
                    true
                }
                _ => false,
            },
            "enabled" => match value {
                FieldValue::Bool(v) => {
                    self.enabled = v;
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

/// UI canvas component referencing a `.ui.ron` document asset.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiCanvasComponent {
    pub asset_path: String,
    pub enabled: bool,
    pub sort_order: i32,
}

impl Default for UiCanvasComponent {
    fn default() -> Self {
        Self {
            asset_path: String::new(),
            enabled: true,
            sort_order: 0,
        }
    }
}

const UI_CANVAS_COMPONENT_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("asset_path", FieldWidget::AssetPath("ui.ron"), false),
    FieldMeta::new("enabled", FieldWidget::Default, false),
    FieldMeta::new("sort_order", FieldWidget::Default, false),
];

impl Reflect for UiCanvasComponent {
    fn type_name(&self) -> &'static str {
        "UiCanvasComponent"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        UI_CANVAS_COMPONENT_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "asset_path" => Some(FieldValue::String(self.asset_path.clone())),
            "enabled" => Some(FieldValue::Bool(self.enabled)),
            "sort_order" => Some(FieldValue::Int(i64::from(self.sort_order))),
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match name {
            "asset_path" => match value {
                FieldValue::String(s) => {
                    self.asset_path = s;
                    true
                }
                _ => false,
            },
            "enabled" => match value {
                FieldValue::Bool(v) => {
                    self.enabled = v;
                    true
                }
                _ => false,
            },
            "sort_order" => match value {
                FieldValue::Int(v) => {
                    self.sort_order = v as i32;
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

fn default_wasm_fuel() -> u64 {
    500_000
}

/// Reference to a sandboxed WebAssembly script module (`.wasm`) attached to an entity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct WasmScriptRef {
    pub path: String,
    pub enabled: bool,
    #[serde(default = "default_wasm_fuel")]
    pub fuel_budget: u64,
}

impl Default for WasmScriptRef {
    fn default() -> Self {
        Self {
            path: String::new(),
            enabled: true,
            fuel_budget: default_wasm_fuel(),
        }
    }
}

const WASM_SCRIPT_REF_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("path", FieldWidget::AssetPath("wasm"), false),
    FieldMeta::new("enabled", FieldWidget::Default, false),
    FieldMeta::new("fuel_budget", FieldWidget::Default, false),
];

impl Reflect for WasmScriptRef {
    fn type_name(&self) -> &'static str {
        "WasmScriptRef"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        WASM_SCRIPT_REF_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "path" => Some(FieldValue::String(self.path.clone())),
            "enabled" => Some(FieldValue::Bool(self.enabled)),
            "fuel_budget" => Some(FieldValue::Int(
                i64::try_from(self.fuel_budget).unwrap_or(i64::MAX),
            )),
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match name {
            "path" => match value {
                FieldValue::String(s) => {
                    self.path = s;
                    true
                }
                _ => false,
            },
            "enabled" => match value {
                FieldValue::Bool(v) => {
                    self.enabled = v;
                    true
                }
                _ => false,
            },
            "fuel_budget" => match value {
                FieldValue::Int(v) => {
                    self.fuel_budget = v.max(0) as u64;
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

/// Reference to a native hot-reloadable gameplay plugin library (`.so`/`.dylib`/`.dll`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NativePluginRef {
    pub library_path: String,
    pub enabled: bool,
}

impl Default for NativePluginRef {
    fn default() -> Self {
        Self {
            library_path: String::new(),
            enabled: true,
        }
    }
}

const NATIVE_PLUGIN_REF_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("library_path", FieldWidget::AssetPath("so,dylib,dll"), false),
    FieldMeta::new("enabled", FieldWidget::Default, false),
];

impl Reflect for NativePluginRef {
    fn type_name(&self) -> &'static str {
        "NativePluginRef"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        NATIVE_PLUGIN_REF_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "library_path" => Some(FieldValue::String(self.library_path.clone())),
            "enabled" => Some(FieldValue::Bool(self.enabled)),
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match name {
            "library_path" => match value {
                FieldValue::String(s) => {
                    self.library_path = s;
                    true
                }
                _ => false,
            },
            "enabled" => match value {
                FieldValue::Bool(v) => {
                    self.enabled = v;
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

/// Replication authority mode for networked and collaborative editing entities.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NetworkAuthority {
    #[default]
    Server,
    ClientOwned,
    SharedCoDev,
}

/// Stable network identity and replication settings attached to an entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NetworkIdentity {
    pub net_id: u64,
    pub owner_peer: u64,
    pub authority: NetworkAuthority,
    pub replicate_transform: bool,
    pub relevance_radius: f32,
}

impl Default for NetworkIdentity {
    fn default() -> Self {
        Self {
            net_id: 0,
            owner_peer: 0,
            authority: NetworkAuthority::Server,
            replicate_transform: true,
            relevance_radius: 120.0,
        }
    }
}

const NETWORK_IDENTITY_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("net_id", FieldWidget::Default, false),
    FieldMeta::new("owner_peer", FieldWidget::Default, false),
    FieldMeta::new("replicate_transform", FieldWidget::Default, false),
    FieldMeta::new("relevance_radius", FieldWidget::DragSpeed(1.0), false),
];

impl Reflect for NetworkIdentity {
    fn type_name(&self) -> &'static str {
        "NetworkIdentity"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        NETWORK_IDENTITY_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "net_id" => Some(FieldValue::Int(
                i64::try_from(self.net_id).unwrap_or(i64::MAX),
            )),
            "owner_peer" => Some(FieldValue::Int(
                i64::try_from(self.owner_peer).unwrap_or(i64::MAX),
            )),
            "replicate_transform" => Some(FieldValue::Bool(self.replicate_transform)),
            "relevance_radius" => Some(FieldValue::Float(self.relevance_radius)),
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match name {
            "net_id" => match value {
                FieldValue::Int(v) => {
                    self.net_id = v.max(0) as u64;
                    true
                }
                _ => false,
            },
            "owner_peer" => match value {
                FieldValue::Int(v) => {
                    self.owner_peer = v.max(0) as u64;
                    true
                }
                _ => false,
            },
            "replicate_transform" => match value {
                FieldValue::Bool(v) => {
                    self.replicate_transform = v;
                    true
                }
                _ => false,
            },
            "relevance_radius" => match value {
                FieldValue::Float(v) if v.is_finite() => {
                    self.relevance_radius = v.max(0.0);
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

/// Snapshot interpolation, local prediction, and send rate parameters for replicated entities.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NetworkSyncState {
    pub interpolate: bool,
    pub predict_local: bool,
    pub send_rate_hz: u32,
}

impl Default for NetworkSyncState {
    fn default() -> Self {
        Self {
            interpolate: true,
            predict_local: false,
            send_rate_hz: 20,
        }
    }
}

const NETWORK_SYNC_STATE_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("interpolate", FieldWidget::Default, false),
    FieldMeta::new("predict_local", FieldWidget::Default, false),
    FieldMeta::new("send_rate_hz", FieldWidget::Default, false),
];

impl Reflect for NetworkSyncState {
    fn type_name(&self) -> &'static str {
        "NetworkSyncState"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        NETWORK_SYNC_STATE_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "interpolate" => Some(FieldValue::Bool(self.interpolate)),
            "predict_local" => Some(FieldValue::Bool(self.predict_local)),
            "send_rate_hz" => Some(FieldValue::Int(i64::from(self.send_rate_hz))),
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match name {
            "interpolate" => match value {
                FieldValue::Bool(v) => {
                    self.interpolate = v;
                    true
                }
                _ => false,
            },
            "predict_local" => match value {
                FieldValue::Bool(v) => {
                    self.predict_local = v;
                    true
                }
                _ => false,
            },
            "send_rate_hz" => match value {
                FieldValue::Int(v) => {
                    self.send_rate_hz = v.clamp(1, 120) as u32;
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
}

