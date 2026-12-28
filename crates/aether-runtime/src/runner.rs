//! Standalone fixed-timestep game runner orchestrating ECS, physics, Blueprints, Rhai, audio, and rendering.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use aether_assets::AssetServer;
use aether_audio::{AudioBus, AudioEngine, SoundInstanceId};
use aether_core::hecs::Entity;
use aether_core::{ConsoleLogBuffer, EngineTime, InputState, SignalBus};
use aether_physics::{PhysicsWorld2D, PhysicsWorld3D};
use aether_render::{
    GpuContext, RenderOptions, RenderStats, ShadingMode, ViewportCamera, ViewportRenderer,
};
use aether_scene::{
    load_scene_ron, Active, AudioListenerTag, AudioSourceDesc, BlueprintRef, CameraProjection,
    GlobalTransform, MeshRenderer, RhaiScriptRef, Scene, Sprite2D,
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

/// Returns `true` when `scene` should be rendered in 2D orthographic sprite mode:
/// either the primary camera uses `CameraProjection::Orthographic`, or the scene contains
/// at least one active `Sprite2D` entity and zero active `MeshRenderer` entities.
pub fn detect_2d_mode(scene: &Scene) -> bool {
    if let Some((_, _, cam)) = scene.primary_camera() {
        if matches!(cam.projection, CameraProjection::Orthographic { .. }) {
            return true;
        }
    }

    let mut has_sprite = false;
    let mut has_mesh = false;
    for (_, _, active) in scene.world.query::<(Entity, &Sprite2D, Option<&Active>)>().iter() {
        if active.is_none_or(|a| a.0) {
            has_sprite = true;
            break;
        }
    }
    for (_, mr, active) in scene
        .world
        .query::<(Entity, &MeshRenderer, Option<&Active>)>()
        .iter()
    {
        if active.is_none_or(|a| a.0) && mr.visible {
            has_mesh = true;
            break;
        }
    }
    has_sprite && !has_mesh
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
    mode_2d: bool,
    started: bool,
    blueprint_vm: BlueprintVm,
    blueprint_programs: HashMap<String, BlueprintProgram>,
    blueprint_instances: HashMap<Entity, (String, BlueprintInstance)>,
    rhai_bindings: HashMap<Entity, String>,
    started_rhai: HashSet<Entity>,
    started_audio: HashSet<Entity>,
    active_audio_emitters: HashMap<Entity, SoundInstanceId>,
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

        Ok(Self::from_scene_with_audio(
            scene,
            assets_root,
            config.show_grid,
            config.fixed_dt,
            audio,
        ))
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
            mode_2d,
            started: false,
            blueprint_vm: BlueprintVm::default(),
            blueprint_programs: HashMap::new(),
            blueprint_instances: HashMap::new(),
            rhai_bindings: HashMap::new(),
            started_rhai: HashSet::new(),
            started_audio: HashSet::new(),
            active_audio_emitters: HashMap::new(),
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
        self.physics3d.sync_from_scene(&self.scene);
        self.physics2d.sync_from_scene(&self.scene);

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

        self.scene.propagate_transforms();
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

        // 3. Fire Blueprint OnUpdate for every enabled Blueprint entity.
        let bp_entities = self.sorted_blueprint_entities();
        for entity in bp_entities {
            self.fire_blueprint_event(entity, &BpEvent::OnUpdate);
        }

        // 4. Fire Rhai on_update for every enabled Rhai entity.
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

        // 5. Propagate final world transforms & sync spatial audio.
        self.scene.propagate_transforms();
        self.mode_2d = detect_2d_mode(&self.scene);
        self.sync_audio(false);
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

    /// Resolves the active [`ViewportCamera`] from the scene's primary camera, falling back
    /// to a sensible default perspective or orthographic camera.
    pub fn active_camera(&self) -> ViewportCamera {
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

    /// Builds [`RenderOptions`] matching the active scene mode (2D vs 3D) and grid flag.
    pub fn render_options(&self) -> RenderOptions {
        let clear_color = if self.mode_2d {
            self.scene
                .primary_camera()
                .map(|(_, _, cam)| cam.clear_color)
                .or(Some([0.08, 0.10, 0.16, 1.0]))
        } else {
            None
        };
        RenderOptions {
            show_grid: self.show_grid && !self.mode_2d,
            shading_mode: ShadingMode::Lit,
            selected_entity: None,
            mode_2d: self.mode_2d,
            clear_color,
        }
    }

    /// Renders the current scene state into `renderer`.
    pub fn render_into(&mut self, renderer: &mut ViewportRenderer) -> RenderStats {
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
