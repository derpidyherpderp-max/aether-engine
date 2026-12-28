//! Lightweight runtime reflection for inspector widgets, serialization, and prefab overrides.

use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::any::TypeId;
use std::collections::HashMap;

/// Editor widget hint attached to a reflected field.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum FieldWidget {
    Default,
    Slider { min: f32, max: f32 },
    ColorRgba,
    DragSpeed(f32),
    AssetPath(&'static str),
    Multiline,
}

/// Dynamically typed reflected field value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum FieldValue {
    Bool(bool),
    Int(i64),
    Float(f32),
    Vec2(Vec2),
    Vec3(Vec3),
    Color([f32; 4]),
    String(String),
}

impl FieldValue {
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_float(&self) -> Option<f32> {
        match self {
            Self::Float(v) => Some(*v),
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

    pub fn as_color(&self) -> Option<[f32; 4]> {
        match self {
            Self::Color(v) => Some(*v),
            Self::Vec3(v) => Some([v.x, v.y, v.z, 1.0]),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(v) => Some(v.as_str()),
            _ => None,
        }
    }
}

/// Static metadata describing a single reflected field.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FieldMeta {
    pub name: &'static str,
    pub widget: FieldWidget,
    pub read_only: bool,
}

impl FieldMeta {
    pub const fn new(name: &'static str, widget: FieldWidget, read_only: bool) -> Self {
        Self {
            name,
            widget,
            read_only,
        }
    }
}

/// Runtime field inspection and mutation trait for engine components and resources.
pub trait Reflect: Send + Sync + 'static {
    fn type_name(&self) -> &'static str;
    fn fields(&self) -> &'static [FieldMeta];
    fn get_field(&self, name: &str) -> Option<FieldValue>;
    fn set_field(&mut self, name: &str, value: FieldValue) -> bool;
}

/// Factory function constructing a default reflected instance.
pub type ReflectFactory = Box<dyn Fn() -> Box<dyn Reflect> + Send + Sync>;

/// Metadata entry stored in [`TypeRegistry`].
pub struct TypeRegistration {
    pub type_id: TypeId,
    pub type_name: &'static str,
    pub fields: &'static [FieldMeta],
    default_factory: Option<ReflectFactory>,
}

impl TypeRegistration {
    /// Instantiates a default value if a factory was registered.
    pub fn instantiate(&self) -> Option<Box<dyn Reflect>> {
        self.default_factory.as_ref().map(|f| f())
    }
}

/// Registry mapping type names and [`TypeId`]s to reflection metadata and factories.
#[derive(Default)]
pub struct TypeRegistry {
    by_name: HashMap<&'static str, TypeRegistration>,
    by_id: HashMap<TypeId, &'static str>,
}

impl TypeRegistry {
    /// Creates an empty type registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a [`Reflect`] type that implements [`Default`].
    pub fn register<T: Reflect + Default + 'static>(&mut self) {
        let sample = T::default();
        let type_name = sample.type_name();
        let fields = sample.fields();
        let type_id = TypeId::of::<T>();
        self.by_id.insert(type_id, type_name);
        self.by_name.insert(
            type_name,
            TypeRegistration {
                type_id,
                type_name,
                fields,
                default_factory: Some(Box::new(|| Box::new(T::default()))),
            },
        );
    }

    /// Registers reflection metadata for a type without requiring [`Default`].
    pub fn register_meta(
        &mut self,
        type_id: TypeId,
        type_name: &'static str,
        fields: &'static [FieldMeta],
    ) {
        self.by_id.insert(type_id, type_name);
        self.by_name.insert(
            type_name,
            TypeRegistration {
                type_id,
                type_name,
                fields,
                default_factory: None,
            },
        );
    }

    /// Looks up type registration by name.
    pub fn get(&self, type_name: &str) -> Option<&TypeRegistration> {
        self.by_name.get(type_name)
    }

    /// Looks up type registration by [`TypeId`].
    pub fn get_by_id(&self, type_id: TypeId) -> Option<&TypeRegistration> {
        let name = self.by_id.get(&type_id)?;
        self.by_name.get(name)
    }

    /// Instantiates a default boxed [`Reflect`] object by type name.
    pub fn instantiate(&self, type_name: &str) -> Option<Box<dyn Reflect>> {
        self.by_name.get(type_name)?.instantiate()
    }

    /// Returns all registered type names in sorted order.
    pub fn type_names(&self) -> Vec<&'static str> {
        let mut names: Vec<&'static str> = self.by_name.keys().copied().collect();
        names.sort_unstable();
        names
    }

    pub fn len(&self) -> usize {
        self.by_name.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_name.is_empty()
    }
}
