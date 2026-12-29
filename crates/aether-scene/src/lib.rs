//! Aether Engine scene crate: hierarchical ECS scene tree, components, prefabs, RON serialization, undo/redo, PIE snapshots.

pub mod components;
pub mod prefab_diff;
pub mod scene;
pub mod serialization;
pub mod undo;
pub mod virtual_camera;

pub use components::{
    resolve_post_process, Active, AudioListenerTag, AudioSourceDesc, BehaviorTreeRef, BlueprintRef,
    BodyType, CameraComponent, CameraProjection, Collider2DDesc, Collider2DShape, Collider3DDesc,
    Collider3DShape, FsmRef, GlobalTransform, Hierarchy, LayerMask, Light2D, Light2DKind,
    LightComponent, LightKind, MaterialData, MeshRenderer, MeshSource, Name, NativePluginRef,
    NavAgentComponent, NetworkAuthority, NetworkIdentity, NetworkSyncState,
    ParticleEmitterComponent, PostProcessVolume, PrefabInstance, PrimitiveKind,
    ResolvedPostProcess, RhaiScriptRef, RigidBody2DDesc, RigidBody3DDesc, SequencePlayerRef,
    SkinnedMesh, SplineComponent, Sprite2D, Tag, TerrainComponent, TileDef, Tilemap2D, Transform,
    UiCanvasComponent, VirtualCamera, VoxelTerrainComponent, WasmScriptRef,
    WorldPartitionComponent,
};
pub use prefab_diff::{
    apply_all_overrides_to_prefab, apply_override_to_prefab, compute_prefab_diff,
    create_prefab_variant, revert_all_prefab_overrides, revert_prefab_field, FieldDiff,
};
pub use scene::{Scene, SceneError};
pub use serialization::{
    from_ron_string, instantiate_prefab, load_prefab_ron, load_scene_ron, save_prefab_ron,
    save_scene_ron, to_ron_string, PrefabData, SceneSnapshot, SerializedEntity, SerializedScene,
};
pub use undo::{CommandHistory, EditorCommand};
pub use virtual_camera::{ResolvedCameraPose, VirtualCameraBrain};
