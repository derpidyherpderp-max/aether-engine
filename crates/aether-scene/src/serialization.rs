//! RON scene/prefab serialization, prefab instantiation with overrides, and PIE snapshots.

use crate::components::{
    Active, AudioListenerTag, AudioSourceDesc, BehaviorTreeRef, BlueprintRef, CameraComponent,
    Collider2DDesc, Collider3DDesc, FsmRef, GlobalTransform, LayerMask, Light2D, LightComponent,
    MeshRenderer, Name, NativePluginRef, NavAgentComponent, NetworkIdentity, NetworkSyncState,
    ParticleEmitterComponent, PostProcessVolume, PrefabInstance, RhaiScriptRef, RigidBody2DDesc,
    RigidBody3DDesc, SequencePlayerRef, SkinnedMesh, SplineComponent, Sprite2D, Tag,
    TerrainComponent, Tilemap2D, Transform, UiCanvasComponent, VirtualCamera,
    VoxelTerrainComponent, WasmScriptRef, WorldPartitionComponent,
};
use crate::scene::{Scene, SceneError};
use aether_core::{EntityGuid, FieldValue, Reflect};
use hecs::Entity;
use ron::ser::PrettyConfig;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::Path;

const SCENE_FORMAT_VERSION: u32 = 1;

/// Serializable representation of a single entity and all built-in components.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SerializedEntity {
    pub guid: EntityGuid,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<EntityGuid>,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<Tag>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active: Option<Active>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_mask: Option<LayerMask>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transform: Option<Transform>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_transform: Option<GlobalTransform>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_renderer: Option<MeshRenderer>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<CameraComponent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light: Option<LightComponent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sprite_2d: Option<Sprite2D>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rigid_body_3d: Option<RigidBody3DDesc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collider_3d: Option<Collider3DDesc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rigid_body_2d: Option<RigidBody2DDesc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collider_2d: Option<Collider2DDesc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blueprint_ref: Option<BlueprintRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rhai_script_ref: Option<RhaiScriptRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_source: Option<AudioSourceDesc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_listener: Option<AudioListenerTag>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefab_instance: Option<PrefabInstance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tilemap_2d: Option<Tilemap2D>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light_2d: Option<Light2D>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skinned_mesh: Option<SkinnedMesh>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence_player: Option<SequencePlayerRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_process_volume: Option<PostProcessVolume>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub virtual_camera: Option<VirtualCamera>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub particle_emitter: Option<ParticleEmitterComponent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terrain: Option<TerrainComponent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voxel_terrain: Option<VoxelTerrainComponent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spline: Option<SplineComponent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_partition: Option<WorldPartitionComponent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nav_agent: Option<NavAgentComponent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub behavior_tree_ref: Option<BehaviorTreeRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fsm_ref: Option<FsmRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ui_canvas: Option<UiCanvasComponent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wasm_script_ref: Option<WasmScriptRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_plugin_ref: Option<NativePluginRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub network_identity: Option<NetworkIdentity>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub network_sync_state: Option<NetworkSyncState>,
}

/// Serializable full scene document (`.aether.ron`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SerializedScene {
    pub version: u32,
    pub name: String,
    pub entities: Vec<SerializedEntity>,
}

impl SerializedScene {
    /// Extracts a serializable snapshot of `scene`, preserving root and sibling order.
    pub fn from_scene(scene: &Scene) -> Self {
        let mut entities = Vec::with_capacity(scene.entity_count());
        let mut queue = VecDeque::new();
        let mut visited = HashSet::new();

        for &root in scene.roots() {
            if scene.is_alive(root) {
                queue.push_back(root);
            }
        }

        while let Some(entity) = queue.pop_front() {
            if !visited.insert(entity) {
                continue;
            }
            if let Some(data) = extract_entity(scene, entity) {
                entities.push(data);
            }
            for child in scene.children_of(entity) {
                if scene.is_alive(child) {
                    queue.push_back(child);
                }
            }
        }

        Self {
            version: SCENE_FORMAT_VERSION,
            name: scene.name.clone(),
            entities,
        }
    }

    /// Rebuilds a live [`Scene`] from serialized entity records and propagates transforms.
    pub fn into_scene(self) -> Result<Scene, SceneError> {
        let mut scene = Scene::new(self.name);
        let mut seen_guids = HashSet::with_capacity(self.entities.len());
        let mut pending_parents = Vec::new();

        for record in self.entities {
            if !seen_guids.insert(record.guid) {
                return Err(SceneError::DuplicateGuid(record.guid));
            }
            let parent_guid = record.parent;
            let entity = scene.spawn_with_guid(record.guid, record.name.clone());
            apply_entity_components(&mut scene, entity, record);
            if let Some(pg) = parent_guid {
                pending_parents.push((entity, pg));
            }
        }

        for (child, parent_guid) in pending_parents {
            let parent = scene
                .entity_by_guid(parent_guid)
                .ok_or(SceneError::GuidNotFound(parent_guid))?;
            scene.set_parent(child, Some(parent))?;
        }

        scene.propagate_transforms();
        Ok(scene)
    }
}

/// Extracts all known components from a live entity.
fn extract_entity(scene: &Scene, entity: Entity) -> Option<SerializedEntity> {
    let guid = scene.guid_of(entity)?;
    let parent = scene.parent_of(entity).and_then(|p| scene.guid_of(p));
    let name = scene
        .world
        .get::<&Name>(entity)
        .map(|n| n.0.clone())
        .unwrap_or_else(|_| "Entity".to_string());

    Some(SerializedEntity {
        guid,
        parent,
        name,
        tag: scene.world.get::<&Tag>(entity).ok().map(|c| (*c).clone()),
        active: scene.world.get::<&Active>(entity).ok().map(|c| *c),
        layer_mask: scene.world.get::<&LayerMask>(entity).ok().map(|c| *c),
        transform: scene.world.get::<&Transform>(entity).ok().map(|c| *c),
        global_transform: scene.world.get::<&GlobalTransform>(entity).ok().map(|c| *c),
        mesh_renderer: scene
            .world
            .get::<&MeshRenderer>(entity)
            .ok()
            .map(|c| (*c).clone()),
        camera: scene
            .world
            .get::<&CameraComponent>(entity)
            .ok()
            .map(|c| *c),
        light: scene.world.get::<&LightComponent>(entity).ok().map(|c| *c),
        sprite_2d: scene
            .world
            .get::<&Sprite2D>(entity)
            .ok()
            .map(|c| (*c).clone()),
        rigid_body_3d: scene
            .world
            .get::<&RigidBody3DDesc>(entity)
            .ok()
            .map(|c| *c),
        collider_3d: scene.world.get::<&Collider3DDesc>(entity).ok().map(|c| *c),
        rigid_body_2d: scene
            .world
            .get::<&RigidBody2DDesc>(entity)
            .ok()
            .map(|c| *c),
        collider_2d: scene.world.get::<&Collider2DDesc>(entity).ok().map(|c| *c),
        blueprint_ref: scene
            .world
            .get::<&BlueprintRef>(entity)
            .ok()
            .map(|c| (*c).clone()),
        rhai_script_ref: scene
            .world
            .get::<&RhaiScriptRef>(entity)
            .ok()
            .map(|c| (*c).clone()),
        audio_source: scene
            .world
            .get::<&AudioSourceDesc>(entity)
            .ok()
            .map(|c| (*c).clone()),
        audio_listener: scene
            .world
            .get::<&AudioListenerTag>(entity)
            .ok()
            .map(|c| *c),
        prefab_instance: scene
            .world
            .get::<&PrefabInstance>(entity)
            .ok()
            .map(|c| (*c).clone()),
        tilemap_2d: scene
            .world
            .get::<&Tilemap2D>(entity)
            .ok()
            .map(|c| (*c).clone()),
        light_2d: scene.world.get::<&Light2D>(entity).ok().map(|c| *c),
        skinned_mesh: scene
            .world
            .get::<&SkinnedMesh>(entity)
            .ok()
            .map(|c| (*c).clone()),
        sequence_player: scene
            .world
            .get::<&SequencePlayerRef>(entity)
            .ok()
            .map(|c| (*c).clone()),
        post_process_volume: scene
            .world
            .get::<&PostProcessVolume>(entity)
            .ok()
            .map(|c| *c),
        virtual_camera: scene
            .world
            .get::<&VirtualCamera>(entity)
            .ok()
            .map(|c| *c),
        particle_emitter: scene
            .world
            .get::<&ParticleEmitterComponent>(entity)
            .ok()
            .map(|c| (*c).clone()),
        terrain: scene
            .world
            .get::<&TerrainComponent>(entity)
            .ok()
            .map(|c| (*c).clone()),
        voxel_terrain: scene
            .world
            .get::<&VoxelTerrainComponent>(entity)
            .ok()
            .map(|c| (*c).clone()),
        spline: scene
            .world
            .get::<&SplineComponent>(entity)
            .ok()
            .map(|c| (*c).clone()),
        world_partition: scene
            .world
            .get::<&WorldPartitionComponent>(entity)
            .ok()
            .map(|c| *c),
        nav_agent: scene
            .world
            .get::<&NavAgentComponent>(entity)
            .ok()
            .map(|c| *c),
        behavior_tree_ref: scene
            .world
            .get::<&BehaviorTreeRef>(entity)
            .ok()
            .map(|c| (*c).clone()),
        fsm_ref: scene
            .world
            .get::<&FsmRef>(entity)
            .ok()
            .map(|c| (*c).clone()),
        ui_canvas: scene
            .world
            .get::<&UiCanvasComponent>(entity)
            .ok()
            .map(|c| (*c).clone()),
        wasm_script_ref: scene
            .world
            .get::<&WasmScriptRef>(entity)
            .ok()
            .map(|c| (*c).clone()),
        native_plugin_ref: scene
            .world
            .get::<&NativePluginRef>(entity)
            .ok()
            .map(|c| (*c).clone()),
        network_identity: scene
            .world
            .get::<&NetworkIdentity>(entity)
            .ok()
            .map(|c| (*c).clone()),
        network_sync_state: scene
            .world
            .get::<&NetworkSyncState>(entity)
            .ok()
            .map(|c| (*c).clone()),
    })
}

/// Inserts every serialized component present on `record` onto `entity`.
fn apply_entity_components(scene: &mut Scene, entity: Entity, record: SerializedEntity) {
    let _ = scene.world.insert_one(entity, Name(record.name));
    if let Some(c) = record.tag {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.active {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.layer_mask {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.transform {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.global_transform {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.mesh_renderer {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.camera {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.light {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.sprite_2d {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.rigid_body_3d {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.collider_3d {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.rigid_body_2d {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.collider_2d {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.blueprint_ref {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.rhai_script_ref {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.audio_source {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.audio_listener {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.prefab_instance {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.tilemap_2d {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.light_2d {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.skinned_mesh {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.sequence_player {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.post_process_volume {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.virtual_camera {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.particle_emitter {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.terrain {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.voxel_terrain {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.spline {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.world_partition {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.nav_agent {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.behavior_tree_ref {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.fsm_ref {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.ui_canvas {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.wasm_script_ref {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.native_plugin_ref {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.network_identity {
        let _ = scene.world.insert_one(entity, c);
    }
    if let Some(c) = record.network_sync_state {
        let _ = scene.world.insert_one(entity, c);
    }
}

/// Duplicates `root` and its descendants with fresh GUIDs, preserving all built-in components.
pub(crate) fn clone_entity_subtree_components(
    scene: &mut Scene,
    root: Entity,
    target_parent: Option<Entity>,
) -> Result<Entity, SceneError> {
    let mut records = Vec::new();
    let mut queue = VecDeque::from([root]);
    let mut visited = HashSet::new();

    while let Some(entity) = queue.pop_front() {
        if !visited.insert(entity) {
            continue;
        }
        let mut record = extract_entity(scene, entity).ok_or(SceneError::EntityNotFound(entity))?;
        if entity == root {
            record.parent = None;
            record.name = format!("{} (Copy)", record.name);
        }
        records.push(record);
        for child in scene.children_of(entity) {
            if scene.is_alive(child) {
                queue.push_back(child);
            }
        }
    }

    let root_old_guid = records[0].guid;
    let mut guid_remap = HashMap::with_capacity(records.len());
    for record in &records {
        guid_remap.insert(record.guid, EntityGuid::new());
    }

    let mut pending_parents = Vec::new();
    for mut record in records {
        let new_guid = guid_remap[&record.guid];
        let old_parent = record.parent;
        record.guid = new_guid;
        record.parent = old_parent.and_then(|pg| guid_remap.get(&pg).copied());
        let entity = scene.spawn_with_guid(new_guid, record.name.clone());
        let remapped_parent = record.parent;
        apply_entity_components(scene, entity, record);
        if let Some(pg) = remapped_parent {
            pending_parents.push((entity, pg));
        }
    }

    for (child, parent_guid) in pending_parents {
        if let Some(parent) = scene.entity_by_guid(parent_guid) {
            scene.set_parent(child, Some(parent))?;
        }
    }

    let new_root = scene
        .entity_by_guid(guid_remap[&root_old_guid])
        .ok_or(SceneError::GuidNotFound(guid_remap[&root_old_guid]))?;
    if let Some(parent) = target_parent {
        scene.set_parent(new_root, Some(parent))?;
    }
    Ok(new_root)
}

/// Returns the canonical human-readable RON pretty-printing configuration.
pub fn pretty_config() -> PrettyConfig {
    PrettyConfig::new()
        .depth_limit(usize::MAX)
        .struct_names(false)
        .separate_tuple_members(false)
        .compact_arrays(true)
}

/// Serializes `scene` into a pretty-printed RON string.
pub fn to_ron_string(scene: &Scene) -> Result<String, SceneError> {
    let serialized = SerializedScene::from_scene(scene);
    ron::ser::to_string_pretty(&serialized, pretty_config())
        .map_err(|e| SceneError::Serialize(e.to_string()))
}

/// Deserializes a [`Scene`] from a RON string.
pub fn from_ron_string(ron_str: &str) -> Result<Scene, SceneError> {
    let serialized: SerializedScene =
        ron::from_str(ron_str).map_err(|e| SceneError::Deserialize(e.to_string()))?;
    serialized.into_scene()
}

/// Saves `scene` to disk as a pretty-printed `.aether.ron` file.
pub fn save_scene_ron(scene: &Scene, path: impl AsRef<Path>) -> Result<(), SceneError> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let content = to_ron_string(scene)?;
    fs::write(path, content)?;
    Ok(())
}

/// Loads a [`Scene`] from a `.aether.ron` file on disk.
pub fn load_scene_ron(path: impl AsRef<Path>) -> Result<Scene, SceneError> {
    let content = fs::read_to_string(path)?;
    from_ron_string(&content)
}

/// Reusable hierarchical prefab asset with optional reflected field overrides on instantiation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrefabData {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_prefab: Option<String>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub variant_overrides: HashMap<String, FieldValue>,
    pub entities: Vec<SerializedEntity>,
}

impl PrefabData {
    /// Captures `root` and all its descendants from `scene` into a reusable prefab definition.
    pub fn from_subtree(
        scene: &Scene,
        root: Entity,
        name: impl Into<String>,
    ) -> Result<Self, SceneError> {
        if !scene.is_alive(root) {
            return Err(SceneError::EntityNotFound(root));
        }

        let mut entities = Vec::new();
        let mut queue = VecDeque::from([root]);
        let mut visited = HashSet::new();

        while let Some(entity) = queue.pop_front() {
            if !visited.insert(entity) {
                continue;
            }
            let mut record =
                extract_entity(scene, entity).ok_or(SceneError::EntityNotFound(entity))?;
            if entity == root {
                record.parent = None;
            }
            entities.push(record);
            for child in scene.children_of(entity) {
                if scene.is_alive(child) {
                    queue.push_back(child);
                }
            }
        }

        Ok(Self {
            name: name.into(),
            source_path: None,
            base_prefab: None,
            variant_overrides: HashMap::new(),
            entities,
        })
    }
}

/// Saves a [`PrefabData`] asset to disk as pretty-printed RON.
pub fn save_prefab_ron(prefab: &PrefabData, path: impl AsRef<Path>) -> Result<(), SceneError> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let content = ron::ser::to_string_pretty(prefab, pretty_config())
        .map_err(|e| SceneError::Serialize(e.to_string()))?;
    fs::write(path, content)?;
    Ok(())
}

/// Loads a [`PrefabData`] asset from disk.
pub fn load_prefab_ron(path: impl AsRef<Path>) -> Result<PrefabData, SceneError> {
    let content = fs::read_to_string(path)?;
    ron::from_str(&content).map_err(|e| SceneError::Deserialize(e.to_string()))
}

/// Instantiates a prefab hierarchy into `scene` with fresh GUIDs and applies `overrides` to the root.
///
/// Override keys accept either qualified prefixes (`"transform.position"`, `"material.base_color"`,
/// `"light.intensity"`, `"camera.fov_y_deg"`, `"sprite.color"`, `"name"`, `"tag"`, `"active"`) or
/// bare reflected field names matching a component on the prefab root.
pub fn instantiate_prefab(
    scene: &mut Scene,
    prefab: &PrefabData,
    overrides: &HashMap<String, FieldValue>,
) -> Result<Entity, SceneError> {
    if prefab.entities.is_empty() {
        return Err(SceneError::PrefabInvalid(
            "prefab contains no entities".to_string(),
        ));
    }

    let root_idx = prefab
        .entities
        .iter()
        .position(|e| e.parent.is_none())
        .unwrap_or(0);
    let root_old_guid = prefab.entities[root_idx].guid;

    let mut guid_remap = HashMap::with_capacity(prefab.entities.len());
    for record in &prefab.entities {
        guid_remap.insert(record.guid, EntityGuid::new());
    }

    let mut pending_parents = Vec::new();
    for mut record in prefab.entities.clone() {
        let new_guid = guid_remap[&record.guid];
        let old_parent = record.parent;
        record.guid = new_guid;
        record.parent = old_parent.and_then(|pg| guid_remap.get(&pg).copied());
        let entity = scene.spawn_with_guid(new_guid, record.name.clone());
        let remapped_parent = record.parent;
        apply_entity_components(scene, entity, record);
        if let Some(pg) = remapped_parent {
            pending_parents.push((entity, pg));
        }
    }

    for (child, parent_guid) in pending_parents {
        if let Some(parent) = scene.entity_by_guid(parent_guid) {
            scene.set_parent(child, Some(parent))?;
        }
    }

    let root_guid = guid_remap[&root_old_guid];
    let root_entity = scene
        .entity_by_guid(root_guid)
        .ok_or(SceneError::GuidNotFound(root_guid))?;

    for (key, value) in overrides {
        apply_prefab_override(scene, root_entity, key, value.clone());
    }

    let source = prefab
        .source_path
        .clone()
        .unwrap_or_else(|| prefab.name.clone());
    let _ = scene.world.insert_one(
        root_entity,
        PrefabInstance {
            source,
            overrides: overrides.clone(),
        },
    );

    scene.propagate_transforms();
    Ok(root_entity)
}

fn apply_prefab_override(scene: &mut Scene, entity: Entity, key: &str, value: FieldValue) {
    if let Some((prefix, field)) = key.split_once('.') {
        match prefix.to_ascii_lowercase().as_str() {
            "transform" => {
                if let Ok(mut c) = scene.world.get::<&mut Transform>(entity) {
                    c.set_field(field, value);
                }
            }
            "material" | "materialdata" | "meshrenderer" => {
                if let Ok(mut c) = scene.world.get::<&mut MeshRenderer>(entity) {
                    c.material.set_field(field, value);
                }
            }
            "light" | "lightcomponent" => {
                if let Ok(mut c) = scene.world.get::<&mut LightComponent>(entity) {
                    c.set_field(field, value);
                }
            }
            "camera" | "cameracomponent" => {
                if let Ok(mut c) = scene.world.get::<&mut CameraComponent>(entity) {
                    c.set_field(field, value);
                }
            }
            "sprite" | "sprite2d" => {
                if let Ok(mut c) = scene.world.get::<&mut Sprite2D>(entity) {
                    c.set_field(field, value);
                }
            }
            "light2d" | "light_2d" => {
                if let Ok(mut c) = scene.world.get::<&mut Light2D>(entity) {
                    c.set_field(field, value);
                }
            }
            _ => {}
        }
        return;
    }

    match key {
        "name" => {
            if let FieldValue::String(s) = value {
                let _ = scene.world.insert_one(entity, Name(s));
            }
        }
        "tag" => {
            if let FieldValue::String(s) = value {
                if s.is_empty() {
                    let _ = scene.world.remove_one::<Tag>(entity);
                } else {
                    let _ = scene.world.insert_one(entity, Tag(s));
                }
            }
        }
        "active" => {
            if let FieldValue::Bool(b) = value {
                let _ = scene.world.insert_one(entity, Active(b));
            }
        }
        field => {
            if let Ok(mut c) = scene.world.get::<&mut Transform>(entity) {
                if c.set_field(field, value.clone()) {
                    return;
                }
            }
            if let Ok(mut c) = scene.world.get::<&mut MeshRenderer>(entity) {
                if c.material.set_field(field, value.clone()) {
                    return;
                }
            }
            if let Ok(mut c) = scene.world.get::<&mut LightComponent>(entity) {
                if c.set_field(field, value.clone()) {
                    return;
                }
            }
            if let Ok(mut c) = scene.world.get::<&mut CameraComponent>(entity) {
                if c.set_field(field, value.clone()) {
                    return;
                }
            }
            if let Ok(mut c) = scene.world.get::<&mut Sprite2D>(entity) {
                if c.set_field(field, value.clone()) {
                    return;
                }
            }
            if let Ok(mut c) = scene.world.get::<&mut Light2D>(entity) {
                let _ = c.set_field(field, value);
            }
        }
    }
}

/// Applies a prefab override directly to a serialized entity record.
pub(crate) fn apply_override_to_record(record: &mut SerializedEntity, key: &str, value: FieldValue) {
    if let Some((prefix, field)) = key.split_once('.') {
        match prefix.to_ascii_lowercase().as_str() {
            "transform" => {
                if let Some(c) = record.transform.as_mut() {
                    c.set_field(field, value);
                }
            }
            "material" | "materialdata" | "meshrenderer" => {
                if let Some(c) = record.mesh_renderer.as_mut() {
                    c.material.set_field(field, value);
                }
            }
            "light" | "lightcomponent" => {
                if let Some(c) = record.light.as_mut() {
                    c.set_field(field, value);
                }
            }
            "camera" | "cameracomponent" => {
                if let Some(c) = record.camera.as_mut() {
                    c.set_field(field, value);
                }
            }
            "sprite" | "sprite2d" => {
                if let Some(c) = record.sprite_2d.as_mut() {
                    c.set_field(field, value);
                }
            }
            "light2d" | "light_2d" => {
                if let Some(c) = record.light_2d.as_mut() {
                    c.set_field(field, value);
                }
            }
            _ => {}
        }
        return;
    }

    match key {
        "name" => {
            if let FieldValue::String(s) = value {
                record.name = s;
            }
        }
        "tag" => {
            if let FieldValue::String(s) = value {
                record.tag = if s.is_empty() { None } else { Some(Tag(s)) };
            }
        }
        "active" => {
            if let FieldValue::Bool(b) = value {
                record.active = Some(Active(b));
            }
        }
        field => {
            if let Some(c) = record.transform.as_mut() {
                if c.set_field(field, value.clone()) {
                    return;
                }
            }
            if let Some(c) = record.mesh_renderer.as_mut() {
                if c.material.set_field(field, value.clone()) {
                    return;
                }
            }
            if let Some(c) = record.light.as_mut() {
                if c.set_field(field, value.clone()) {
                    return;
                }
            }
            if let Some(c) = record.camera.as_mut() {
                if c.set_field(field, value.clone()) {
                    return;
                }
            }
            if let Some(c) = record.sprite_2d.as_mut() {
                if c.set_field(field, value.clone()) {
                    return;
                }
            }
            if let Some(c) = record.light_2d.as_mut() {
                let _ = c.set_field(field, value);
            }
        }
    }
}

/// Complete in-memory scene snapshot used for instant Play-In-Editor (PIE) capture/restore and undo.
#[derive(Clone, Debug)]
pub struct SceneSnapshot {
    data: SerializedScene,
}

impl SceneSnapshot {
    /// Captures the full state of `scene` into memory.
    pub fn capture(scene: &Scene) -> Self {
        Self {
            data: SerializedScene::from_scene(scene),
        }
    }

    /// Restores a fresh [`Scene`] matching the captured state, with propagated world transforms.
    pub fn restore(&self) -> Scene {
        let mut scene = Scene::new(self.data.name.clone());
        let mut pending_parents = Vec::new();
        for record in self.data.entities.clone() {
            let parent_guid = record.parent;
            let entity = scene.spawn_with_guid(record.guid, record.name.clone());
            apply_entity_components(&mut scene, entity, record);
            if let Some(pg) = parent_guid {
                pending_parents.push((entity, pg));
            }
        }
        for (child, parent_guid) in pending_parents {
            if let Some(parent) = scene.entity_by_guid(parent_guid) {
                let _ = scene.set_parent(child, Some(parent));
            }
        }
        scene.propagate_transforms();
        scene
    }
}
