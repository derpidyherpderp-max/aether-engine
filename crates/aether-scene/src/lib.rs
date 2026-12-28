//! Aether Engine scene crate: hierarchical ECS scene tree, components, prefabs, RON serialization, undo/redo, PIE snapshots.

pub mod components;
pub mod scene;
pub mod serialization;
pub mod undo;

pub use components::{
    Active, AudioListenerTag, AudioSourceDesc, BlueprintRef, BodyType, CameraComponent,
    CameraProjection, Collider2DDesc, Collider2DShape, Collider3DDesc, Collider3DShape,
    GlobalTransform, Hierarchy, LayerMask, LightComponent, LightKind, MaterialData, MeshRenderer,
    MeshSource, Name, PrefabInstance, PrimitiveKind, RhaiScriptRef, RigidBody2DDesc,
    RigidBody3DDesc, Sprite2D, Tag, Transform,
};
pub use scene::{Scene, SceneError};
pub use serialization::{
    from_ron_string, instantiate_prefab, load_prefab_ron, load_scene_ron, save_prefab_ron,
    save_scene_ron, to_ron_string, PrefabData, SceneSnapshot, SerializedEntity, SerializedScene,
};
pub use undo::{CommandHistory, EditorCommand};
