//! Standalone fixed-timestep game runner orchestrating ECS, physics, Blueprints, Rhai, audio, and rendering.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use aether_animation::{
    AnimStateMachine, AnimationClip, KeyframeValue, SequenceAsset, SequencePlayer, TrackProperty,
};
use aether_assets::AssetServer;
use aether_audio::{AudioBus, AudioEngine, SoundInstanceId};
use aether_core::hecs::Entity;
use aether_core::{ConsoleLogBuffer, EngineTime, EntityGuid, InputState, SignalBus, SignalPayload};
use aether_fx::FxSystemAsset;
use aether_material::MaterialGraph;
use aether_physics::{PhysicsWorld2D, PhysicsWorld3D};
use aether_render::{
    GpuContext, RenderOptions, RenderPath, RenderStats, ShadingMode, ViewportCamera,
    ViewportRenderer,
};
use aether_scene::{
    load_scene_ron, resolve_post_process, Active, AudioListenerTag, AudioSourceDesc,
    BlueprintRef, CameraComponent, CameraProjection, GlobalTransform, LightComponent,
    MeshRenderer, ParticleEmitterComponent, ResolvedCameraPose, ResolvedPostProcess,
    RhaiScriptRef, Scene, SequencePlayerRef, SkinnedMesh, Sprite2D, Tilemap2D, Transform,
    VirtualCameraBrain,
};
use aether_scripting::{
    compile_blueprint, BlueprintGraph, BlueprintInstance, BlueprintProgram, BlueprintVm, BpEvent,
    RhaiScriptRuntime,
};
use anyhow::{Context, Result};
use glam::{Quat, Vec3};

use crate::host_bridge::SceneScriptHost;
use crate::showcase;

/// Maximum fixed-timestep catch-up substeps allowed per interactive frame.
const MAX_FIXED_SUBSTEPS: usize = 8;

/// Configuration for initializing a [`GameRunner`].
#[derive(Clone, Debug)]
pub struct RunnerConfig {
    pub scene_path: Option<PathBuf>,
    pub assets_root: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub show_grid: bool,
    pub fixed_dt: f32,
    pub render_path: RenderPath,
    pub shading_mode: ShadingMode,
}

impl Default for RunnerConfig {
    fn default() -> Self {
        Self {
            scene_path: None,
            assets_root: None,
            width: 1280,
            height: 720,
            show_grid: false,
            fixed_dt: 1.0 / 60.0,
            render_path: RenderPath::ForwardPlus,
            shading_mode: ShadingMode::Lit,
        }
    }
}

/// Default canonical 3D showcase scene path relative to the workspace root.
pub fn default_scene_path() -> PathBuf {
    PathBuf::from("examples/showcase/assets/scenes/demo_3d.aether.ron")
}

/// Default canonical showcase assets root relative to the workspace root.
pub fn default_assets_root() -> PathBuf {
    PathBuf::from("examples/showcase/assets")
}

/// Infers an asset root from `scene_path`.
///
/// When `scene_path` lives under `.../assets/scenes/<file>`, returns `.../assets`;
/// otherwise returns `examples/showcase/assets`.
pub fn infer_assets_root(scene_path: &Path) -> PathBuf {
    if let Some(scenes_dir) = scene_path.parent() {
        if scenes_dir.file_name().and_then(|s| s.to_str()) == Some("scenes") {
            if let Some(assets_dir) = scenes_dir.parent() {
                if assets_dir.file_name().and_then(|s| s.to_str()) == Some("assets") {
                    return assets_dir.to_path_buf();
                }
            }
        }
    }
    default_assets_root()
}

/// Returns `true` when `scene` should be rendered in 2D orthographic sprite/tilemap mode:
/// either the primary camera uses `CameraProjection::Orthographic`, or the scene contains
/// at least one active `Sprite2D` or `Tilemap2D` entity and zero active visible `MeshRenderer` entities.
pub fn detect_2d_mode(scene: &Scene) -> bool {
    if let Some((_, _, cam)) = scene.primary_camera() {
        if matches!(cam.projection, CameraProjection::Orthographic { .. }) {
            return true;
        }
    }

    let mut has_2d = false;
    for (_, _, active) in scene
        .world
        .query::<(Entity, &Sprite2D, Option<&Active>)>()
        .iter()
    {
        if active.is_none_or(|a| a.0) {
            has_2d = true;
            break;
        }
    }
    if !has_2d {
        for (_, _, active) in scene
            .world
            .query::<(Entity, &Tilemap2D, Option<&Active>)>()
            .iter()
        {
            if active.is_none_or(|a| a.0) {
                has_2d = true;
                break;
            }
        }
    }
    if !has_2d {
        return false;
    }

    for (_, mr, active) in scene
        .world
        .query::<(Entity, &MeshRenderer, Option<&Active>)>()
        .iter()
    {
        if active.is_none_or(|a| a.0) && mr.visible {
            return false;
        }
    }
    true
}

/// Standalone zero-editor game simulation runner.
pub struct GameRunner {
    pub scene: Scene,
    pub assets: AssetServer,
    pub physics3d: PhysicsWorld3D,
    pub physics2d: PhysicsWorld2D,
    pub signals: SignalBus,
    pub input: InputState,
    pub time: EngineTime,
    pub logs: ConsoleLogBuffer,
    pub audio: AudioEngine,
    pub rhai: RhaiScriptRuntime,
    pub show_grid: bool,
    pub render_path: RenderPath,
    pub shading_mode: ShadingMode,
    mode_2d: bool,
    started: bool,
    blueprint_vm: BlueprintVm,
    blueprint_programs: HashMap<String, BlueprintProgram>,
    blueprint_instances: HashMap<Entity, (String, BlueprintInstance)>,
    rhai_bindings: HashMap<Entity, String>,
    started_rhai: HashSet<Entity>,
    started_audio: HashSet<Entity>,
    active_audio_emitters: HashMap<Entity, SoundInstanceId>,
    loaded_material_graphs: HashMap<String, MaterialGraph>,
    failed_material_graphs: HashSet<String>,
    loaded_fx_systems: HashMap<String, FxSystemAsset>,
    failed_fx_systems: HashSet<String>,
    anim_machines: HashMap<Entity, (String, AnimStateMachine)>,
    anim_times: HashMap<Entity, f32>,
    failed_anim_assets: HashSet<String>,
    sequences: HashMap<String, SequenceAsset>,
    sequence_players: HashMap<Entity, (String, SequencePlayer)>,
    failed_sequences: HashSet<String>,
    virtual_camera_brain: VirtualCameraBrain,
    active_vcam_pose: Option<ResolvedCameraPose>,
    last_render_stats: RenderStats,
}

impl GameRunner {
    /// Builds a runner from CLI/runtime configuration, loading the requested scene or falling
    /// back to the canonical 3D showcase scene.
    pub fn from_config(config: &RunnerConfig) -> Result<Self> {
        Self::from_config_inner(config, false)
    }

    /// Builds a runner using a guaranteed silent mock audio backend (ideal for headless runs and tests).
    pub fn from_config_headless(config: &RunnerConfig) -> Result<Self> {
        Self::from_config_inner(config, true)
    }

    fn from_config_inner(config: &RunnerConfig, force_headless_audio: bool) -> Result<Self> {
        let (scene, resolved_scene_path) = if let Some(explicit) = &config.scene_path {
            let loaded = load_scene_ron(explicit)
                .with_context(|| format!("failed to load scene {}", explicit.display()))?;
            (loaded, Some(explicit.clone()))
        } else {
            let candidate = default_scene_path();
            if candidate.exists() {
                let loaded = load_scene_ron(&candidate)
                    .with_context(|| format!("failed to load default scene {}", candidate.display()))?;
                (loaded, Some(candidate))
            } else {
                tracing::info!(
                    "Default scene {} not found; launching programmatic 3D showcase",
                    candidate.display()
                );
                (showcase::build_demo_3d_scene(), None)
            }
        };

        let assets_root = match &config.assets_root {
            Some(root) => root.clone(),
            None => resolved_scene_path
                .as_deref()
                .map(infer_assets_root)
                .unwrap_or_else(default_assets_root),
        };

        let audio = if force_headless_audio {
            AudioEngine::new_headless()
        } else {
            AudioEngine::new()
        };

        let mut runner = Self::from_scene_with_audio(
            scene,
            assets_root,
            config.show_grid,
            config.fixed_dt,
            audio,
        );
        runner.render_path = config.render_path;
        runner.shading_mode = config.shading_mode;
        Ok(runner)
    }

    /// Builds a runner directly from an in-memory [`Scene`] with default audio fallback.
    pub fn from_scene(scene: Scene, assets_root: PathBuf, show_grid: bool, fixed_dt: f32) -> Self {
        Self::from_scene_with_audio(scene, assets_root, show_grid, fixed_dt, AudioEngine::new())
    }

    /// Builds a runner directly from an in-memory [`Scene`] using the provided [`AudioEngine`].
    pub fn from_scene_with_audio(
        mut scene: Scene,
        assets_root: PathBuf,
        show_grid: bool,
        fixed_dt: f32,
        audio: AudioEngine,
    ) -> Self {
        scene.propagate_transforms();
        let mut assets = AssetServer::new(&assets_root);
        if assets_root.is_dir() {
            if let Err(err) = assets.scan() {
                tracing::warn!(
                    "AssetServer scan failed for {}: {err}",
                    assets_root.display()
                );
            }
        }
        let mut time = EngineTime::new();
        if fixed_dt.is_finite() && fixed_dt > 0.0 {
            time.fixed_dt = fixed_dt;
        }
        let mode_2d = detect_2d_mode(&scene);

        Self {
            scene,
            assets,
            physics3d: PhysicsWorld3D::new(),
            physics2d: PhysicsWorld2D::new(),
            signals: SignalBus::new(),
            input: InputState::new(),
            time,
            logs: ConsoleLogBuffer::new(),
            audio,
            rhai: RhaiScriptRuntime::new(),
            show_grid,
            render_path: RenderPath::ForwardPlus,
            shading_mode: ShadingMode::Lit,
            mode_2d,
            started: false,
            blueprint_vm: BlueprintVm::default(),
            blueprint_programs: HashMap::new(),
            blueprint_instances: HashMap::new(),
            rhai_bindings: HashMap::new(),
            started_rhai: HashSet::new(),
            started_audio: HashSet::new(),
            active_audio_emitters: HashMap::new(),
            loaded_material_graphs: HashMap::new(),
            failed_material_graphs: HashSet::new(),
            loaded_fx_systems: HashMap::new(),
            failed_fx_systems: HashSet::new(),
            anim_machines: HashMap::new(),
            anim_times: HashMap::new(),
            failed_anim_assets: HashSet::new(),
            sequences: HashMap::new(),
            sequence_players: HashMap::new(),
            failed_sequences: HashSet::new(),
            virtual_camera_brain: VirtualCameraBrain::new(),
            active_vcam_pose: None,
            last_render_stats: RenderStats::default(),
        }
    }

    /// Returns `true` when running in 2D orthographic sprite mode.
    pub fn is_2d_mode(&self) -> bool {
        self.mode_2d
    }

    /// Returns render stats from the most recent frame rendered with [`Self::render_into`].
    pub fn last_render_stats(&self) -> RenderStats {
        self.last_render_stats
    }

    /// Returns the number of cached compiled Blueprint programs.
    pub fn loaded_blueprint_count(&self) -> usize {
        self.blueprint_programs.len()
    }

    /// Returns the number of live Blueprint entity instances.
    pub fn blueprint_instance_count(&self) -> usize {
        self.blueprint_instances.len()
    }

    /// Returns the number of entities bound to compiled Rhai scripts.
    pub fn rhai_binding_count(&self) -> usize {
        self.rhai_bindings.len()
    }

    /// Returns the number of `.matgraph.ron` shader graphs loaded from scene materials.
    pub fn loaded_material_graph_count(&self) -> usize {
        self.loaded_material_graphs.len()
    }

    /// Returns the number of `.fx.ron` particle system assets loaded from scene emitters.
    pub fn loaded_fx_system_count(&self) -> usize {
        self.loaded_fx_systems.len()
    }

    /// Returns the number of loaded `.seq.ron` sequence assets.
    pub fn loaded_sequence_count(&self) -> usize {
        self.sequences.len()
    }

    /// Returns the number of active skeletal animation state machine instances.
    pub fn active_anim_machine_count(&self) -> usize {
        self.anim_machines.len()
    }

    /// Returns the GUID of the currently active `VirtualCamera`, if any.
    pub fn active_virtual_camera_guid(&self) -> Option<EntityGuid> {
        self.virtual_camera_brain.active_camera_guid()
    }

    /// Evaluates blended post-processing settings at the active camera position.
    pub fn resolved_post_process(&self) -> ResolvedPostProcess {
        resolve_post_process(&self.scene, self.active_camera().position)
    }

    /// Resolves an asset path relative to the asset root (falling back to absolute path as-is).
    fn resolve_asset_path(&self, rel_or_abs: &str) -> PathBuf {
        let p = Path::new(rel_or_abs);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.assets.root().join(p)
        }
    }

    /// Performs idempotent simulation startup: compiles Blueprints/Rhai, syncs physics bodies,
    /// fires `OnStart` / `on_start`, triggers `play_on_start` audio, and propagates transforms.
    pub fn start(&mut self) {
        if self.started {
            return;
        }
        self.started = true;

        self.scene.propagate_transforms();
        self.mode_2d = detect_2d_mode(&self.scene);

        self.sync_script_assets();
        self.sync_material_graphs();
        self.sync_fx_systems();
        self.physics3d.sync_from_scene(&self.scene);
        self.physics2d.sync_from_scene(&self.scene);

        // Apply initial sequence & skeletal poses so frame 0 renders accurately.
        self.step_sequences(0.0);

        // Fire Blueprint OnStart once per entity in deterministic entity-id order.
        let bp_entities = self.sorted_blueprint_entities();
        for entity in bp_entities {
            self.fire_blueprint_event(entity, &BpEvent::OnStart);
        }

        // Fire Rhai on_start once per entity in deterministic entity-id order.
        let rhai_entities = self.sorted_rhai_entities();
        for entity in rhai_entities {
            if self.started_rhai.contains(&entity) {
                continue;
            }
            if let Some(script_key) = self.rhai_bindings.get(&entity).cloned() {
                let guid = self.scene.guid_of(entity).unwrap_or_default();
                let mut host = SceneScriptHost::new(
                    &mut self.scene,
                    &mut self.physics3d,
                    &mut self.physics2d,
                    &mut self.signals,
                    &self.input,
                    &self.logs,
                    entity,
                    guid,
                    self.time.fixed_dt,
                    self.time.elapsed_secs as f32,
                );
                if let Err(diag) = self.rhai.call_on_start(&script_key, &mut host) {
                    self.logs.error(
                        "rhai",
                        format!("on_start failed for {}: {}", diag.key, diag.message),
                    );
                }
                self.started_rhai.insert(entity);
            }
        }

        self.step_skinned_meshes(0.0);
        self.scene.propagate_transforms();
        self.active_vcam_pose = self.virtual_camera_brain.evaluate(&self.scene, 0.0);
        self.sync_audio(true);
    }

    /// Advances simulation by one exact fixed timestep `dt`, keeping `EngineTime` in sync.
    pub fn step_fixed(&mut self, dt: f32) {
        if !self.started {
            self.start();
        }
        let clamped_dt = if dt.is_finite() && dt > 0.0 {
            dt
        } else {
            self.time.fixed_dt
        };
        self.time.delta_secs = clamped_dt;
        self.time.elapsed_secs += f64::from(clamped_dt);
        self.time.frame_count += 1;
        self.step_sim(clamped_dt);
    }

    /// Advances timing by `raw_dt` and runs up to `MAX_FIXED_SUBSTEPS` fixed simulation steps.
    pub fn update_frame(&mut self, raw_dt: f32) {
        if !self.started {
            self.start();
        }
        self.time.tick(raw_dt);
        let mut steps = 0usize;
        while self.time.consume_fixed_step() && steps < MAX_FIXED_SUBSTEPS {
            self.step_sim(self.time.fixed_dt);
            steps += 1;
        }
        // Prevent runaway accumulator backlog after long pauses.
        if steps == MAX_FIXED_SUBSTEPS {
            self.time.accumulator = 0.0;
        }
    }

    fn step_sim(&mut self, dt: f32) {
        self.sync_script_assets();
        self.sync_material_graphs();
        self.sync_fx_systems();

        // 1. Advance unified 3D & 2D physics worlds.
        self.physics3d.step(dt, &mut self.scene, &mut self.signals);
        self.physics2d.step(dt, &mut self.scene, &mut self.signals);

        // 2. Drain queued signals (firing Blueprint OnCollision & matching OnSignal handlers).
        let pending_signals = self.signals.drain();
        if !pending_signals.is_empty() {
            let bp_entities = self.sorted_blueprint_entities();
            for sig in &pending_signals {
                if sig.name == "physics.collision_enter" || sig.name == "physics.collision_exit" {
                    if let Some(sender_guid) = sig.sender {
                        if let Some(entity) = self.scene.entity_by_guid(sender_guid) {
                            if self.blueprint_instances.contains_key(&entity) {
                                self.fire_blueprint_event(entity, &BpEvent::OnCollision);
                            }
                        }
                    }
                }
                let sig_event = BpEvent::OnSignal(sig.name.clone());
                for &entity in &bp_entities {
                    let has_handler = self
                        .blueprint_instances
                        .get(&entity)
                        .and_then(|(path, _)| self.blueprint_programs.get(path))
                        .is_some_and(|prog| !prog.entry_pcs(&sig_event).is_empty());
                    if has_handler {
                        self.fire_blueprint_event(entity, &sig_event);
                    }
                }
            }
        }

        // 3. Step timeline sequences before Blueprints/Rhai so additive gameplay scripts stay harmonious
        //    while emitted EventSignals remain visible on SignalBus until the next step's drain.
        self.step_sequences(dt);

        // 4. Fire Blueprint OnUpdate for every enabled Blueprint entity.
        let bp_entities = self.sorted_blueprint_entities();
        for entity in bp_entities {
            self.fire_blueprint_event(entity, &BpEvent::OnUpdate);
        }

        // 5. Fire Rhai on_update for every enabled Rhai entity.
        let rhai_entities = self.sorted_rhai_entities();
        for entity in rhai_entities {
            if let Some(script_key) = self.rhai_bindings.get(&entity).cloned() {
                let guid = self.scene.guid_of(entity).unwrap_or_default();
                let mut host = SceneScriptHost::new(
                    &mut self.scene,
                    &mut self.physics3d,
                    &mut self.physics2d,
                    &mut self.signals,
                    &self.input,
                    &self.logs,
                    entity,
                    guid,
                    dt,
                    self.time.elapsed_secs as f32,
                );
                if let Err(diag) = self.rhai.call_on_update(&script_key, &mut host) {
                    self.logs.error(
                        "rhai",
                        format!("on_update failed for {}: {}", diag.key, diag.message),
                    );
                }
            }
        }

        // 6. Step skeletal animation state machines & clips, writing skinning matrices.
        self.step_skinned_meshes(dt);

        // 7. Propagate final world transforms, refresh 2D mode, step virtual cameras, sync spatial audio & decay meters.
        self.scene.propagate_transforms();
        self.mode_2d = detect_2d_mode(&self.scene);
        self.active_vcam_pose = self.virtual_camera_brain.evaluate(&self.scene, dt);
        self.sync_audio(false);
        self.audio.tick_meters(dt);
    }

    /// Ensures all active entities with `BlueprintRef` or `RhaiScriptRef` have compiled assets
    /// loaded and instances bound.
    fn sync_script_assets(&mut self) {
        let bp_refs: Vec<(Entity, String)> = self
            .scene
            .world
            .query::<(Entity, &BlueprintRef, Option<&Active>)>()
            .iter()
            .filter_map(|(entity, bp, active)| {
                if !bp.enabled || bp.path.trim().is_empty() || active.is_some_and(|a| !a.0) {
                    return None;
                }
                Some((entity, bp.path.clone()))
            })
            .collect();

        let live_bp_entities: HashSet<Entity> = bp_refs.iter().map(|(e, _)| *e).collect();
        self.blueprint_instances
            .retain(|e, _| live_bp_entities.contains(e));

        for (entity, path) in bp_refs {
            if !self.blueprint_programs.contains_key(&path) {
                let full_path = self.resolve_asset_path(&path);
                match self.load_and_compile_blueprint(&full_path) {
                    Ok(program) => {
                        self.blueprint_programs.insert(path.clone(), program);
                    }
                    Err(msg) => {
                        self.logs.error("blueprint", format!("{path}: {msg}"));
                        tracing::warn!(target: "aether_runtime::blueprint", path = %path, "{msg}");
                        continue;
                    }
                }
            }
            let needs_insert = self
                .blueprint_instances
                .get(&entity)
                .is_none_or(|(bound_path, _)| bound_path != &path);
            if needs_insert {
                self.blueprint_instances
                    .insert(entity, (path, BlueprintInstance::new()));
            }
        }

        let rhai_refs: Vec<(Entity, String)> = self
            .scene
            .world
            .query::<(Entity, &RhaiScriptRef, Option<&Active>)>()
            .iter()
            .filter_map(|(entity, sr, active)| {
                if !sr.enabled || sr.path.trim().is_empty() || active.is_some_and(|a| !a.0) {
                    return None;
                }
                Some((entity, sr.path.clone()))
            })
            .collect();

        let live_rhai_entities: HashSet<Entity> = rhai_refs.iter().map(|(e, _)| *e).collect();
        self.rhai_bindings
            .retain(|e, _| live_rhai_entities.contains(e));
        self.started_rhai
            .retain(|e| live_rhai_entities.contains(e));

        for (entity, path) in rhai_refs {
            let full_path = self.resolve_asset_path(&path);
            let key = full_path.to_string_lossy().into_owned();
            if !self.rhai.has_script(&key) {
                if let Err(diag) = self.rhai.load_file(&full_path) {
                    self.logs.error("rhai", format!("{path}: {}", diag.message));
                    continue;
                }
            }
            let prev = self.rhai_bindings.insert(entity, key.clone());
            if prev.as_deref() != Some(key.as_str()) {
                self.started_rhai.remove(&entity);
            }
        }
    }

    /// Ensures all active entities with `MaterialData::shader_graph` have their `.matgraph.ron`
    /// asset loaded and cached for registration into [`ViewportRenderer`].
    fn sync_material_graphs(&mut self) {
        let mut graph_paths: Vec<String> = self
            .scene
            .world
            .query::<(Entity, &MeshRenderer, Option<&Active>)>()
            .iter()
            .filter_map(|(_, mr, active)| {
                if active.is_some_and(|a| !a.0) || !mr.visible {
                    return None;
                }
                mr.material
                    .shader_graph
                    .as_deref()
                    .filter(|p| !p.trim().is_empty())
                    .map(str::to_string)
            })
            .collect();
        graph_paths.sort();
        graph_paths.dedup();

        for key in graph_paths {
            if self.loaded_material_graphs.contains_key(&key)
                || self.failed_material_graphs.contains(&key)
            {
                continue;
            }
            let full_path = self.resolve_asset_path(&key);
            match MaterialGraph::load_ron(&full_path) {
                Ok(graph) => {
                    self.loaded_material_graphs.insert(key, graph);
                }
                Err(err) => {
                    self.failed_material_graphs.insert(key.clone());
                    let msg = format!(
                        "failed to load material graph '{key}' ({}): {err}",
                        full_path.display()
                    );
                    self.logs.warn("material", msg.clone());
                    tracing::warn!(target: "aether_runtime::material", "{msg}");
                }
            }
        }
    }

    /// Ensures all active entities with `ParticleEmitterComponent::asset_path` have their
    /// `.fx.ron` asset loaded and cached for registration into [`ViewportRenderer`].
    fn sync_fx_systems(&mut self) {
        let mut fx_paths: Vec<String> = self
            .scene
            .world
            .query::<(Entity, &ParticleEmitterComponent, Option<&Active>)>()
            .iter()
            .filter_map(|(_, emitter, active)| {
                if active.is_some_and(|a| !a.0) || emitter.asset_path.trim().is_empty() {
                    return None;
                }
                Some(emitter.asset_path.clone())
            })
            .collect();
        fx_paths.sort();
        fx_paths.dedup();

        for key in fx_paths {
            if self.loaded_fx_systems.contains_key(&key) || self.failed_fx_systems.contains(&key) {
                continue;
            }
            let full_path = self.resolve_asset_path(&key);
            match FxSystemAsset::load_ron(&full_path) {
                Ok(asset) => {
                    self.loaded_fx_systems.insert(key, asset);
                }
                Err(err) => {
                    self.failed_fx_systems.insert(key.clone());
                    let msg = format!(
                        "failed to load FX system '{key}' ({}): {err}",
                        full_path.display()
                    );
                    self.logs.warn("fx", msg.clone());
                    tracing::warn!(target: "aether_runtime::fx", "{msg}");
                }
            }
        }
    }

    /// Advances active `SkinnedMesh` entities via `AnimStateMachine` or direct clip sampling
    /// and writes evaluated skinning matrices onto `SkinnedMesh::bone_matrices`.
    fn step_skinned_meshes(&mut self, dt: f32) {
        struct SkinnedEntry {
            entity: Entity,
            skeleton_asset: String,
            animator_asset: Option<String>,
            active_clip: Option<String>,
            speed: f32,
            playing: bool,
            blend_param: f32,
        }

        let mut entries: Vec<SkinnedEntry> = self
            .scene
            .world
            .query::<(Entity, &SkinnedMesh, Option<&Active>)>()
            .iter()
            .filter_map(|(entity, sm, active)| {
                if active.is_some_and(|a| !a.0) || sm.skeleton_asset.trim().is_empty() {
                    return None;
                }
                Some(SkinnedEntry {
                    entity,
                    skeleton_asset: sm.skeleton_asset.clone(),
                    animator_asset: sm.animator_asset.clone(),
                    active_clip: sm.active_clip.clone(),
                    speed: sm.speed,
                    playing: sm.playing,
                    blend_param: sm.blend_param,
                })
            })
            .collect();
        entries.sort_by_key(|e| e.entity.to_bits());

        let live_entities: HashSet<Entity> = entries.iter().map(|e| e.entity).collect();
        self.anim_machines.retain(|e, _| live_entities.contains(e));
        self.anim_times.retain(|e, _| live_entities.contains(e));

        for SkinnedEntry {
            entity,
            skeleton_asset,
            animator_asset,
            active_clip,
            speed,
            playing,
            blend_param,
        } in entries
        {
            let rigged = match self.assets.load_rigged_model(&skeleton_asset) {
                Ok(model) => model,
                Err(err) => {
                    if self.failed_anim_assets.insert(skeleton_asset.clone()) {
                        let msg = format!("failed to load rigged model '{skeleton_asset}': {err}");
                        self.logs.warn("animation", msg.clone());
                        tracing::warn!(target: "aether_runtime::animation", "{msg}");
                    }
                    continue;
                }
            };

            let clips_map: HashMap<String, AnimationClip> = rigged
                .clips
                .iter()
                .map(|c| (c.name.clone(), c.clone()))
                .collect();

            let scaled_dt = if playing && speed.is_finite() {
                (dt * speed).max(0.0)
            } else {
                0.0
            };

            let mut used_state_machine = false;
            let mut local_poses = None;

            if let Some(anim_path) = animator_asset.as_deref().filter(|p| !p.trim().is_empty()) {
                let needs_load = self
                    .anim_machines
                    .get(&entity)
                    .is_none_or(|(bound_path, _)| bound_path != anim_path);
                if needs_load && !self.failed_anim_assets.contains(anim_path) {
                    let full_path = self.resolve_asset_path(anim_path);
                    match AnimStateMachine::load_ron(&full_path) {
                        Ok(sm) => {
                            self.anim_machines
                                .insert(entity, (anim_path.to_string(), sm));
                        }
                        Err(err) => {
                            self.failed_anim_assets.insert(anim_path.to_string());
                            let msg = format!(
                                "failed to load animator '{anim_path}' ({}): {err}",
                                full_path.display()
                            );
                            self.logs.warn("animation", msg.clone());
                            tracing::warn!(target: "aether_runtime::animation", "{msg}");
                        }
                    }
                }

                if let Some((_, sm)) = self.anim_machines.get_mut(&entity) {
                    sm.set_float("speed", blend_param);
                    if let Some(clip_name) = active_clip.as_deref() {
                        if clip_name.eq_ignore_ascii_case("wave") {
                            sm.set_bool("wave", true);
                        } else if clip_name.eq_ignore_ascii_case("idle")
                            || clip_name.eq_ignore_ascii_case("walk")
                            || clip_name.eq_ignore_ascii_case("locomotion")
                        {
                            sm.set_bool("wave", false);
                        }
                    } else {
                        sm.set_bool("wave", false);
                    }
                    local_poses = Some(sm.step(scaled_dt, &clips_map, &rigged.skeleton));
                    used_state_machine = true;
                }
            }

            if !used_state_machine {
                self.anim_machines.remove(&entity);
                let time = self.anim_times.entry(entity).or_insert(0.0);
                *time += scaled_dt;
                let selected_clip = active_clip
                    .as_deref()
                    .and_then(|name| clips_map.get(name))
                    .or_else(|| rigged.clips.first());
                local_poses = Some(match selected_clip {
                    Some(clip) => clip.sample_poses(*time, &rigged.skeleton),
                    None => rigged.skeleton.rest_poses(),
                });
            }

            if let Some(poses) = local_poses {
                let skin_mats = rigged.skeleton.compute_skin_matrices(&poses);
                if let Ok(mut sm_comp) = self.scene.world.get::<&mut SkinnedMesh>(entity) {
                    sm_comp.bone_matrices = skin_mats;
                }
            }
        }
    }

    /// Loads and steps active `SequencePlayerRef` timeline assets, applying evaluated tracks to
    /// matching `EntityGuid` entities and emitting `EventSignal` keyframes onto [`SignalBus`].
    fn step_sequences(&mut self, dt: f32) {
        let mut refs: Vec<(Entity, String, bool, bool, f32)> = self
            .scene
            .world
            .query::<(Entity, &SequencePlayerRef, Option<&Active>)>()
            .iter()
            .filter_map(|(entity, sr, active)| {
                if active.is_some_and(|a| !a.0) || sr.path.trim().is_empty() {
                    return None;
                }
                Some((entity, sr.path.clone(), sr.playing, sr.looping, sr.time))
            })
            .collect();
        refs.sort_by_key(|r| r.0.to_bits());

        let live_entities: HashSet<Entity> = refs.iter().map(|r| r.0).collect();
        self.sequence_players
            .retain(|e, _| live_entities.contains(e));

        for (entity, path, playing, looping, ref_time) in refs {
            if !self.sequences.contains_key(&path) && !self.failed_sequences.contains(&path) {
                let full_path = self.resolve_asset_path(&path);
                match SequenceAsset::load_ron(&full_path) {
                    Ok(asset) => {
                        self.sequences.insert(path.clone(), asset);
                    }
                    Err(err) => {
                        self.failed_sequences.insert(path.clone());
                        let msg = format!(
                            "failed to load sequence '{path}' ({}): {err}",
                            full_path.display()
                        );
                        self.logs.warn("sequencer", msg.clone());
                        tracing::warn!(target: "aether_runtime::sequencer", "{msg}");
                        continue;
                    }
                }
            }

            let Some(seq) = self.sequences.get(&path) else {
                continue;
            };

            let needs_init = self
                .sequence_players
                .get(&entity)
                .is_none_or(|(bound_path, _)| bound_path != &path);
            if needs_init {
                let mut player = SequencePlayer::new();
                player.playing = playing;
                player.seek(ref_time, seq);
                self.sequence_players.insert(entity, (path.clone(), player));
            }

            let Some((_, player)) = self.sequence_players.get_mut(&entity) else {
                continue;
            };

            let was_playing = playing;
            player.playing = playing;
            if (player.current_time - ref_time).abs() > 1e-3 {
                player.seek(ref_time, seq);
            }

            let (prev_t, curr_t) = step_sequence_player(player, dt, seq, looping);
            let next_playing = player.playing;

            if let Ok(mut sr) = self.scene.world.get::<&mut SequencePlayerRef>(entity) {
                sr.time = curr_t;
                sr.playing = next_playing;
            }

            if was_playing && dt > 0.0 {
                let events = if seq.looping == looping || curr_t >= prev_t {
                    seq.collect_events(prev_t, curr_t)
                } else {
                    let mut patched = seq.clone();
                    patched.looping = looping;
                    patched.collect_events(prev_t, curr_t)
                };
                for (target_guid, signal_name) in events {
                    self.signals
                        .emit(signal_name, Some(target_guid), SignalPayload::None);
                }
            }

            if was_playing || dt == 0.0 {
                let samples = if seq.looping == looping {
                    seq.evaluate_at(curr_t)
                } else {
                    let mut patched = seq.clone();
                    patched.looping = looping;
                    patched.evaluate_at(curr_t)
                };
                for sample in samples {
                    if let Some(target_entity) = self.scene.entity_by_guid(sample.target_guid) {
                        apply_sequence_sample(
                            &mut self.scene,
                            target_entity,
                            sample.property,
                            &sample.value,
                        );
                    }
                }
            }
        }
    }

    fn load_and_compile_blueprint(&self, path: &Path) -> std::result::Result<BlueprintProgram, String> {
        let content = fs::read_to_string(path).map_err(|e| format!("I/O error: {e}"))?;
        let graph =
            BlueprintGraph::from_ron_string(&content).map_err(|e| format!("parse error: {e}"))?;
        compile_blueprint(&graph).map_err(|diags| {
            diags
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ")
        })
    }

    fn sorted_blueprint_entities(&self) -> Vec<Entity> {
        let mut entities: Vec<Entity> = self.blueprint_instances.keys().copied().collect();
        entities.sort_by_key(|e| e.to_bits());
        entities
    }

    fn sorted_rhai_entities(&self) -> Vec<Entity> {
        let mut entities: Vec<Entity> = self.rhai_bindings.keys().copied().collect();
        entities.sort_by_key(|e| e.to_bits());
        entities
    }

    fn fire_blueprint_event(&mut self, entity: Entity, event: &BpEvent) {
        let Some((path, mut instance)) = self.blueprint_instances.remove(&entity) else {
            return;
        };
        let Some(program) = self.blueprint_programs.get(&path) else {
            self.blueprint_instances.insert(entity, (path, instance));
            return;
        };
        let guid = self.scene.guid_of(entity).unwrap_or_default();
        let mut host = SceneScriptHost::new(
            &mut self.scene,
            &mut self.physics3d,
            &mut self.physics2d,
            &mut self.signals,
            &self.input,
            &self.logs,
            entity,
            guid,
            self.time.delta_secs.max(self.time.fixed_dt),
            self.time.elapsed_secs as f32,
        );
        if let Err(err) = self
            .blueprint_vm
            .execute_event(program, &mut instance, event, &mut host)
        {
            self.logs
                .error("blueprint", format!("{path} ({event:?}) failed: {err}"));
        }
        self.blueprint_instances.insert(entity, (path, instance));
    }

    fn sync_audio(&mut self, start_clips: bool) {
        // Update listener from first active AudioListenerTag, else primary camera.
        let listener_gt = self
            .scene
            .world
            .query::<(Entity, &GlobalTransform, &AudioListenerTag, Option<&Active>)>()
            .iter()
            .find(|(_, _, _, active)| active.is_none_or(|a| a.0))
            .map(|(_, gt, _, _)| *gt)
            .or_else(|| self.scene.primary_camera().map(|(_, gt, _)| gt));
        if let Some(gt) = listener_gt {
            let (_, rot, pos) = gt.0.to_scale_rotation_translation();
            let clean_rot = if rot.length_squared() > 1e-8 {
                rot.normalize()
            } else {
                Quat::IDENTITY
            };
            self.audio.update_listener(pos, clean_rot);
        }

        if start_clips {
            let to_start: Vec<(Entity, AudioSourceDesc, Vec3)> = self
                .scene
                .world
                .query::<(Entity, &AudioSourceDesc, &GlobalTransform, Option<&Active>)>()
                .iter()
                .filter_map(|(entity, src, gt, active)| {
                    if !src.play_on_start
                        || src.clip.trim().is_empty()
                        || active.is_some_and(|a| !a.0)
                        || self.started_audio.contains(&entity)
                    {
                        return None;
                    }
                    Some((entity, src.clone(), gt.0.w_axis.truncate()))
                })
                .collect();

            for (entity, src, pos) in to_start {
                let path = self.resolve_asset_path(&src.clip);
                let result = if src.spatial {
                    self.audio
                        .play_spatial_file(&path, pos, src.volume, src.looping)
                } else {
                    self.audio
                        .play_file(&path, AudioBus::Sfx, src.volume, src.looping)
                };
                match result {
                    Ok(id) => {
                        self.started_audio.insert(entity);
                        if src.spatial {
                            self.active_audio_emitters.insert(entity, id);
                        }
                    }
                    Err(err) => {
                        self.logs
                            .warn("audio", format!("failed to play {}: {err}", src.clip));
                    }
                }
            }
        }

        let emitter_updates: Vec<(SoundInstanceId, Vec3)> = self
            .active_audio_emitters
            .iter()
            .filter_map(|(&entity, &sound_id)| {
                self.scene
                    .world
                    .get::<&GlobalTransform>(entity)
                    .ok()
                    .map(|gt| (sound_id, gt.0.w_axis.truncate()))
            })
            .collect();
        for (sound_id, pos) in emitter_updates {
            self.audio.update_emitter(sound_id, pos);
        }
    }

    /// Resolves the active [`ViewportCamera`] from the highest-priority active `VirtualCamera`
    /// evaluated by [`VirtualCameraBrain`], falling back to the scene's primary camera or a
    /// sensible default perspective/orthographic camera.
    pub fn active_camera(&self) -> ViewportCamera {
        if let Some(pose) = self.active_vcam_pose {
            return ViewportCamera {
                position: pose.position,
                rotation: if pose.rotation.length_squared() > 1e-8 {
                    pose.rotation.normalize()
                } else {
                    Quat::IDENTITY
                },
                fov_y_deg: pose.fov_y_deg.clamp(1.0, 170.0),
                near: pose.near.max(0.001),
                far: pose.far.max(pose.near.max(0.001) + 0.01),
                ortho: false,
                ortho_size: 10.0,
            };
        }
        if let Some((_, gt, cam)) = self.scene.primary_camera() {
            ViewportCamera::from_transform_and_component(&gt, &cam)
        } else if self.mode_2d {
            ViewportCamera {
                position: Vec3::new(0.0, 0.0, 10.0),
                rotation: Quat::IDENTITY,
                fov_y_deg: 60.0,
                near: 0.1,
                far: 100.0,
                ortho: true,
                ortho_size: 10.0,
            }
        } else {
            ViewportCamera::from_look_at(
                Vec3::new(0.0, 5.2, 12.0),
                Vec3::new(0.0, 1.5, 0.0),
                Vec3::Y,
                46.0,
            )
        }
    }

    /// Builds [`RenderOptions`] matching the active scene mode (2D vs 3D), M3 render features,
    /// resolved `PostProcessVolume` settings, and CLI path/shading selections.
    pub fn render_options(&self) -> RenderOptions {
        let clear_color = if self.mode_2d {
            self.scene
                .primary_camera()
                .map(|(_, _, cam)| cam.clear_color)
                .or(Some([0.08, 0.10, 0.16, 1.0]))
        } else {
            None
        };
        let cam_pos = self.active_camera().position;
        let post = resolve_post_process(&self.scene, cam_pos);
        let dt = if self.time.delta_secs.is_finite() && self.time.delta_secs > 0.0 {
            self.time.delta_secs
        } else {
            self.time.fixed_dt
        };
        RenderOptions {
            show_grid: self.show_grid && !self.mode_2d,
            shading_mode: self.shading_mode,
            selected_entity: None,
            mode_2d: self.mode_2d,
            clear_color,
            enable_csm: true,
            enable_ibl: true,
            enable_ssao: true,
            enable_bloom: true,
            bloom_intensity: post.bloom_intensity,
            ssao_strength: post.ssao_strength,
            elapsed_time: self.time.elapsed_secs as f32,
            debug_cascades: false,
            render_path: self.render_path,
            enable_gi: true,
            gi_intensity: post.ssgi_intensity,
            enable_volumetric_fog: post.fog_enabled,
            enable_particles: true,
            enable_gpu_culling: true,
            post_process: post,
            delta_time: dt,
        }
    }

    /// Renders the current scene state into `renderer`, registering any loaded `.matgraph.ron`
    /// shader graphs and `.fx.ron` particle systems before drawing.
    pub fn render_into(&mut self, renderer: &mut ViewportRenderer) -> RenderStats {
        self.sync_material_graphs();
        let mut graph_keys: Vec<String> = self.loaded_material_graphs.keys().cloned().collect();
        graph_keys.sort();
        for key in graph_keys {
            if self.failed_material_graphs.contains(&key) {
                continue;
            }
            if let Some(graph) = self.loaded_material_graphs.get(&key) {
                if let Err(err) = renderer.register_material_graph(&key, graph) {
                    self.failed_material_graphs.insert(key.clone());
                    let msg = format!("failed to compile material graph '{key}': {err}");
                    self.logs.warn("material", msg.clone());
                    tracing::warn!(target: "aether_runtime::material", "{msg}");
                }
            }
        }

        self.sync_fx_systems();
        let mut fx_keys: Vec<String> = self.loaded_fx_systems.keys().cloned().collect();
        fx_keys.sort();
        for key in fx_keys {
            if self.failed_fx_systems.contains(&key) {
                continue;
            }
            if let Some(asset) = self.loaded_fx_systems.get(&key) {
                renderer.register_fx_system(&key, asset);
            }
        }

        let camera = self.active_camera();
        let opts = self.render_options();
        let stats = renderer.render_scene(&self.scene, &mut self.assets, &camera, &opts);
        self.last_render_stats = stats;
        stats
    }

    /// Executes a deterministic headless simulation for `frames` fixed steps (`1.0 / 60.0`s),
    /// renders the final frame using `GpuContext::new_headless()` + `ViewportRenderer`, and
    /// optionally writes a PNG screenshot to `screenshot`.
    pub fn run_headless(
        &mut self,
        frames: u32,
        width: u32,
        height: u32,
        screenshot: Option<&Path>,
    ) -> Result<RenderStats> {
        let ctx = GpuContext::new_headless().context("failed to initialize headless GPU context")?;
        let mut renderer = ViewportRenderer::new_headless(&ctx, width.max(1), height.max(1))
            .context("failed to create headless ViewportRenderer")?;

        self.start();
        let dt = self.time.fixed_dt;
        for _ in 0..frames {
            self.step_fixed(dt);
        }

        let stats = self.render_into(&mut renderer);
        if let Some(out_path) = screenshot {
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .with_context(|| format!("failed to create {}", parent.display()))?;
                }
            }
            renderer
                .save_png(out_path)
                .with_context(|| format!("failed to save screenshot {}", out_path.display()))?;
            tracing::info!("Saved headless screenshot to {}", out_path.display());
        }

        Ok(stats)
    }
}

fn step_sequence_player(
    player: &mut SequencePlayer,
    dt: f32,
    seq: &SequenceAsset,
    looping: bool,
) -> (f32, f32) {
    if !player.playing || seq.duration <= 0.0 || !dt.is_finite() || dt <= 0.0 {
        return (player.current_time, player.current_time);
    }
    if seq.looping == looping {
        return player.step(dt, seq);
    }
    let prev = player.current_time;
    let next = prev + dt * player.speed;
    if looping {
        player.current_time = next.rem_euclid(seq.duration);
    } else if next >= seq.duration {
        player.current_time = seq.duration;
        player.playing = false;
    } else if next < 0.0 {
        player.current_time = 0.0;
        player.playing = false;
    } else {
        player.current_time = next;
    }
    (prev, player.current_time)
}

fn apply_sequence_sample(
    scene: &mut Scene,
    entity: Entity,
    property: TrackProperty,
    value: &KeyframeValue,
) {
    match (property, value) {
        (TrackProperty::Position, KeyframeValue::Vec3(v)) => {
            if let Ok(mut tf) = scene.world.get::<&mut Transform>(entity) {
                tf.position = *v;
            }
        }
        (TrackProperty::RotationEuler, KeyframeValue::Vec3(v)) => {
            if let Ok(mut tf) = scene.world.get::<&mut Transform>(entity) {
                tf.set_euler_degrees(*v);
            }
        }
        (TrackProperty::Scale, KeyframeValue::Vec3(v)) => {
            if let Ok(mut tf) = scene.world.get::<&mut Transform>(entity) {
                tf.scale = *v;
            }
        }
        (TrackProperty::BaseColor, KeyframeValue::Color(c)) => {
            if let Ok(mut mr) = scene.world.get::<&mut MeshRenderer>(entity) {
                mr.material.base_color = *c;
            }
        }
        (TrackProperty::EmissiveStrength, KeyframeValue::Float(v)) => {
            if let Ok(mut mr) = scene.world.get::<&mut MeshRenderer>(entity) {
                mr.material.emissive_strength = v.max(0.0);
            }
        }
        (TrackProperty::LightIntensity, KeyframeValue::Float(v)) => {
            if let Ok(mut light) = scene.world.get::<&mut LightComponent>(entity) {
                light.intensity = v.max(0.0);
            }
        }
        (TrackProperty::LightColor, KeyframeValue::Color(c)) => {
            if let Ok(mut light) = scene.world.get::<&mut LightComponent>(entity) {
                light.color = [c[0], c[1], c[2]];
            }
        }
        (TrackProperty::CameraFov, KeyframeValue::Float(v)) => {
            if let Ok(mut cam) = scene.world.get::<&mut CameraComponent>(entity) {
                if let CameraProjection::Perspective { fov_y_deg } = &mut cam.projection {
                    *fov_y_deg = v.clamp(1.0, 170.0);
                }
            }
        }
        _ => {}
    }
}
