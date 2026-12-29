//! Central editor state, camera controller, PIE lifecycle, scripting cache, and scene commands.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use aether_animation::{AnimStateMachine, AnimationClip, SequenceAsset};
use aether_assets::{AssetKind, AssetServer};
use aether_audio::AudioEngine;
use aether_core::{
    ConsoleLogBuffer, EngineTime, EntityGuid, FrameProfiler, InputState, KeyCode, SignalBus,
    SpanCategory,
};
use aether_fx::FxSystemAsset;
use aether_material::MaterialGraph;
use aether_net::{CoDevOp, CoDevRole};
use aether_physics::{PhysicsWorld2D, PhysicsWorld3D};
use aether_plugin::PluginHost;
use aether_render::{RenderOptions, RenderPath, RenderStats, ShadingMode, ViewportCamera};
use aether_sdk::EditorExtensionRegistry;
use aether_scene::{
    instantiate_prefab, load_prefab_ron, load_scene_ron, resolve_post_process, save_prefab_ron,
    save_scene_ron, Active, BehaviorTreeRef, BlueprintRef, CameraComponent, CameraProjection,
    CommandHistory, EditorCommand, FsmRef, GlobalTransform, Light2D, LightComponent, LightKind,
    MaterialData, MeshRenderer, MeshSource, Name, NativePluginRef, ParticleEmitterComponent,
    PostProcessVolume, PrefabData, PrimitiveKind, ResolvedCameraPose, ResolvedPostProcess,
    RhaiScriptRef, Scene, SceneSnapshot, SequencePlayerRef, SkinnedMesh, SplineComponent,
    Sprite2D, Tag, TerrainComponent, Tilemap2D, Transform, UiCanvasComponent, VirtualCamera,
    VirtualCameraBrain, VoxelTerrainComponent, WasmScriptRef, WorldPartitionComponent,
};
use aether_scripting::{
    compile_blueprint, BlueprintGraph, BlueprintInstance, BlueprintProgram, BlueprintVm, BpEvent,
    CompileDiagnostic, NodeId, PinId, RhaiScriptRuntime, ScriptDiagnostic,
};
use aether_templates::{
    build_template_input_map, build_template_scene, build_template_ui_document, StarterTemplate,
};
use aether_terrain::{Spline3D, SplineControlPoint, SplineKind, WorldPartitionConfig};
use aether_wasm::{demo_orbital_beacon_wat, WasmSandboxConfig, WasmScriptRuntime};
use glam::{Quat, Vec2, Vec3};
use hecs::Entity;

use crate::ai_panel::AiEditorState;
use crate::default_scene::{build_default_2d_scene, build_default_3d_scene};
use crate::dock::{focus_tab, EditorTab, LayoutPreset};
use crate::export_panel::ExportEditorState;
use crate::extensions_panel::ExtensionsEditorState;
use crate::fx_panel::{FxEditorState, FxPreset};
use crate::gizmo::{GizmoAxis, GizmoDragState, GizmoSpace, GizmoTool};
use crate::host_bridge::EditorScriptHost;
use crate::input_panel::InputEditorState;
use crate::net_panel::NetEditorState;
use crate::plugins_panel::PluginsEditorState;
use crate::profiler_panel::ProfilerUiState;
use crate::sequencer_panel::{apply_sequence_to_scene, emit_sequence_events, SequencerEditorState};
use crate::shader_graph_panel::ShaderGraphEditorState;
use crate::terrain_panel::TerrainEditorState;
use crate::tilemap_panel::TilemapEditorState;
use crate::ui_panel::UiEditorState;

/// Play-in-Editor simulation state.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum PlayState {
    #[default]
    Editing,
    Playing,
    Paused,
}

/// Interactive editor viewport camera state (supports 3D orbit/fly and 2D pan/zoom).
#[derive(Clone, Debug)]
pub struct ViewportCameraState {
    pub pivot: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y_deg: f32,
    pub near: f32,
    pub far: f32,
    pub ortho_center: Vec2,
    pub ortho_size: f32,
    pub mode_2d: bool,
}

impl Default for ViewportCameraState {
    fn default() -> Self {
        Self::hero_3d()
    }
}

impl ViewportCameraState {
    pub fn hero_3d() -> Self {
        let eye = Vec3::new(-0.8, 5.1, 13.0);
        let pivot = Vec3::new(0.0, 1.45, 0.0);
        let offset = eye - pivot;
        let distance = offset.length();
        let yaw = offset.x.atan2(offset.z);
        let pitch = (offset.y / distance).clamp(-0.99, 0.99).asin();
        Self {
            pivot,
            yaw,
            pitch,
            distance,
            fov_y_deg: 46.0,
            near: 0.1,
            far: 400.0,
            ortho_center: Vec2::ZERO,
            ortho_size: 10.5,
            mode_2d: false,
        }
    }

    pub fn default_2d() -> Self {
        Self {
            ortho_center: Vec2::ZERO,
            ortho_size: 10.5,
            mode_2d: true,
            ..Self::hero_3d()
        }
    }

    /// Initializes the viewport camera from the scene's primary `CameraComponent` transform.
    pub fn from_scene_camera(scene: &Scene) -> Option<Self> {
        let (_e, gt, cam_cmp) = scene.primary_camera()?;
        let (_, rot, pos) = gt.0.to_scale_rotation_translation();
        let rot = if rot.length_squared() > 1e-8 {
            rot.normalize()
        } else {
            Quat::IDENTITY
        };
        let forward = (rot * -Vec3::Z).normalize_or(Vec3::NEG_Z);
        let distance = 22.0_f32;
        let pivot = pos + forward * distance;
        let offset = pos - pivot;
        let yaw = offset.x.atan2(offset.z);
        let pitch = (offset.y / distance).clamp(-0.99, 0.99).asin();
        let (fov_y_deg, ortho_size, mode_2d) = match cam_cmp.projection {
            CameraProjection::Perspective { fov_y_deg } => (fov_y_deg, 10.5, false),
            CameraProjection::Orthographic { size } => (46.0, size, true),
        };
        Some(Self {
            pivot,
            yaw,
            pitch,
            distance,
            fov_y_deg,
            near: cam_cmp.near,
            far: cam_cmp.far.max(400.0),
            ortho_center: pos.truncate(),
            ortho_size,
            mode_2d,
        })
    }

    pub fn position_3d(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let offset = Vec3::new(
            self.yaw.sin() * cp,
            self.pitch.sin(),
            self.yaw.cos() * cp,
        ) * self.distance.max(0.5);
        self.pivot + offset
    }

    pub fn to_viewport_camera(&self) -> ViewportCamera {
        if self.mode_2d {
            ViewportCamera {
                position: Vec3::new(self.ortho_center.x, self.ortho_center.y, 12.0),
                rotation: Quat::IDENTITY,
                fov_y_deg: 60.0,
                near: self.near,
                far: self.far.min(100.0).max(self.near + 10.0),
                ortho: true,
                ortho_size: self.ortho_size.max(0.5),
            }
        } else {
            let mut cam = ViewportCamera::from_look_at(
                self.position_3d(),
                self.pivot,
                Vec3::Y,
                self.fov_y_deg,
            );
            cam.near = self.near;
            cam.far = self.far;
            cam
        }
    }

    pub fn orbit(&mut self, delta_px: Vec2) {
        self.yaw -= delta_px.x * 0.0075;
        self.pitch = (self.pitch + delta_px.y * 0.0065).clamp(-1.48, 1.48);
    }

    pub fn pan(&mut self, delta_px: Vec2, viewport_h: f32) {
        let vh = viewport_h.max(1.0);
        if self.mode_2d {
            let units_per_px = self.ortho_size / vh;
            self.ortho_center.x -= delta_px.x * units_per_px;
            self.ortho_center.y += delta_px.y * units_per_px;
        } else {
            let cam = self.to_viewport_camera();
            let scale = self.distance * 0.0022;
            self.pivot -= cam.right() * (delta_px.x * scale);
            self.pivot += cam.up() * (delta_px.y * scale);
        }
    }

    pub fn zoom(&mut self, scroll_y: f32) {
        let factor = (1.0 - scroll_y * 0.08).clamp(0.7, 1.35);
        if self.mode_2d {
            self.ortho_size = (self.ortho_size * factor).clamp(1.0, 120.0);
        } else {
            self.distance = (self.distance * factor).clamp(1.2, 160.0);
        }
    }

    pub fn fly(&mut self, forward: f32, right: f32, up: f32, speed: f32) {
        if self.mode_2d {
            self.ortho_center.x += right * speed;
            self.ortho_center.y += up * speed;
            return;
        }
        let cam = self.to_viewport_camera();
        let move_vec = cam.forward() * forward + cam.right() * right + Vec3::Y * up;
        self.pivot += move_vec * speed;
    }

    pub fn focus_on(&mut self, target: Vec3, radius: f32) {
        if self.mode_2d {
            self.ortho_center = target.truncate();
            self.ortho_size = (radius * 4.5).clamp(4.0, 40.0);
        } else {
            self.pivot = target;
            self.distance = (radius * 3.8).clamp(3.0, 40.0);
        }
    }
}

/// Visual Blueprint Editor state.
pub struct BlueprintEditorState {
    pub graph: BlueprintGraph,
    pub path: Option<String>,
    pub pan: egui::Vec2,
    pub zoom: f32,
    pub selected_node: Option<NodeId>,
    pub dragging_wire_from: Option<(NodeId, PinId)>,
    pub compiled_ok: Option<bool>,
    pub diagnostics: Vec<CompileDiagnostic>,
    pub status_msg: String,
    pub search_add: String,
    pub dirty: bool,
}

impl Default for BlueprintEditorState {
    fn default() -> Self {
        let graph = BlueprintGraph::demo_spin_and_bob();
        let initial_compile = compile_blueprint(&graph);
        let (compiled_ok, diagnostics, status_msg) = match initial_compile {
            Ok(prog) => (
                Some(true),
                Vec::new(),
                format!("Compiled OK · {} ops", prog.ops.len()),
            ),
            Err(errs) => (
                Some(false),
                errs.clone(),
                format!("{} compile error(s)", errs.len()),
            ),
        };
        Self {
            graph,
            path: Some("blueprints/spin_and_bob.bp.ron".to_string()),
            pan: egui::vec2(30.0, 24.0),
            zoom: 0.85,
            selected_node: None,
            dragging_wire_from: None,
            compiled_ok,
            diagnostics,
            status_msg,
            search_add: String::new(),
            dirty: false,
        }
    }
}

/// Rhai Script Editor state.
pub struct ScriptEditorState {
    pub key: String,
    pub code: String,
    pub status_msg: String,
    pub last_error: Option<String>,
    pub dirty: bool,
}

impl Default for ScriptEditorState {
    fn default() -> Self {
        Self {
            key: "scripts/orbit_light.rhai".to_string(),
            code: RhaiScriptRuntime::demo_orbit_light_source().to_string(),
            status_msg: "Ready".to_string(),
            last_error: None,
            dirty: false,
        }
    }
}

/// Outliner UI state.
#[derive(Default)]
pub struct OutlinerState {
    pub search: String,
    pub collapsed: HashSet<Entity>,
}

/// Content browser UI state.
#[derive(Default)]
pub struct ContentBrowserState {
    pub search: String,
    pub selected_folder: String,
    pub kind_filter: Option<AssetKind>,
}

/// Console log filter state.
pub struct ConsoleState {
    pub show_info: bool,
    pub show_warn: bool,
    pub show_error: bool,
    pub search: String,
    pub auto_scroll: bool,
}

impl Default for ConsoleState {
    fn default() -> Self {
        Self {
            show_info: true,
            show_warn: true,
            show_error: true,
            search: String::new(),
            auto_scroll: true,
        }
    }
}

/// Inspector edit snapshot for undo-safe continuous drags.
#[derive(Clone, Debug)]
pub struct TransformEditSnapshot {
    pub entity_guid: EntityGuid,
    pub before: Transform,
}

/// Complete editor application state (independent from GPU/window handles).
pub struct EditorApp {
    pub scene: Scene,
    pub assets: AssetServer,
    pub assets_root: PathBuf,
    pub scene_path: Option<PathBuf>,
    pub physics_3d: PhysicsWorld3D,
    pub physics_2d: PhysicsWorld2D,
    pub signals: SignalBus,
    pub input: InputState,
    pub time: EngineTime,
    pub console: ConsoleLogBuffer,
    pub profiler: FrameProfiler,
    pub audio: AudioEngine,
    pub selected_audio_bus: aether_audio::AudioBus,
    pub history: CommandHistory,
    pub rhai_runtime: RhaiScriptRuntime,
    pub wasm: WasmScriptRuntime,
    pub plugins: PluginHost,
    pub blueprint_vm: BlueprintVm,
    pub blueprint_programs: HashMap<String, BlueprintProgram>,
    pub blueprint_instances: HashMap<EntityGuid, BlueprintInstance>,
    pub pie_snapshot: Option<SceneSnapshot>,
    pub pie_selected_guid: Option<EntityGuid>,
    pub play_state: PlayState,
    pub pie_elapsed: f32,
    pub pie_started_scripts: HashSet<EntityGuid>,
    pub started_wasm: HashSet<Entity>,

    pub selected_entity: Option<Entity>,
    pub gizmo_tool: GizmoTool,
    pub gizmo_space: GizmoSpace,
    pub gizmo_hovered_axis: Option<GizmoAxis>,
    pub gizmo_drag: Option<GizmoDragState>,
    pub transform_edit_snapshot: Option<TransformEditSnapshot>,

    pub camera: ViewportCameraState,
    pub mode_2d: bool,
    pub render_path: RenderPath,
    pub shading_mode: ShadingMode,
    pub show_grid: bool,
    pub enable_csm: bool,
    pub enable_ibl: bool,
    pub enable_ssao: bool,
    pub enable_bloom: bool,
    pub enable_gi: bool,
    pub gi_intensity: f32,
    pub enable_volumetric_fog: bool,
    pub override_fog_density: bool,
    pub fog_density: f32,
    pub enable_particles: bool,
    pub enable_gpu_culling: bool,
    pub bloom_intensity: f32,
    pub ssao_strength: f32,
    pub debug_cascades: bool,
    pub elapsed_time: f32,
    pub last_delta_time: f32,

    // M3 Virtual Camera brain & preview state
    pub preview_virtual_camera: bool,
    pub virtual_camera_brain: VirtualCameraBrain,
    pub active_vcam_pose: Option<ResolvedCameraPose>,

    pub dock_state: egui_dock::DockState<EditorTab>,
    pub current_preset: LayoutPreset,
    pub shader_graph_editor: ShaderGraphEditorState,
    pub fx_editor: FxEditorState,
    pub terrain_editor: TerrainEditorState,
    pub ai_editor: AiEditorState,
    pub ui_editor: UiEditorState,
    pub input_editor: InputEditorState,
    pub export_editor: ExportEditorState,
    pub plugins_editor: PluginsEditorState,
    pub net_editor: NetEditorState,
    pub extensions: EditorExtensionRegistry,
    pub extensions_editor: ExtensionsEditorState,
    pub profiler_ui: ProfilerUiState,
    pub show_navmesh: bool,
    pub show_ui_overlay: bool,
    pub show_quick_guide: bool,
    pub blueprint_editor: BlueprintEditorState,
    pub script_editor: ScriptEditorState,
    pub sequencer_editor: SequencerEditorState,
    pub tilemap_editor: TilemapEditorState,
    pub outliner_state: OutlinerState,
    pub content_state: ContentBrowserState,
    pub console_state: ConsoleState,

    // M2/M3 live caches & GPU bridge queues
    pub pending_material_graphs: Vec<(String, MaterialGraph)>,
    pub pending_fx_systems: Vec<(String, FxSystemAsset)>,
    pub prefab_cache: HashMap<String, Option<PrefabData>>,
    pub prefab_variant_name: String,
    pub sequence_cache: HashMap<String, Option<SequenceAsset>>,
    pub skinned_anim_times: HashMap<EntityGuid, f32>,
    pub anim_state_machines: HashMap<EntityGuid, AnimStateMachine>,
    pub failed_rigged_assets: HashSet<String>,
    pub failed_anim_assets: HashSet<String>,

    // GPU bridge coordination fields
    pub viewport_texture_id: Option<egui::TextureId>,
    pub viewport_desired_size: (u32, u32),
    pub viewport_rect_px: Option<egui::Rect>,
    pub pending_pick_px: Option<(u32, u32)>,
    pub last_render_stats: RenderStats,
    pub adapter_name: String,
    pub backend_name: String,
    pub should_exit: bool,
    pub status_toast: Option<(String, f32)>,
}

impl EditorApp {
    /// Creates a new editor instance, optionally loading `scene_override` or canonical showcase assets.
    pub fn new(scene_override: Option<PathBuf>, initial_width: u32, initial_height: u32) -> Self {
        let assets_root = infer_assets_root(scene_override.as_deref());
        let mut assets = AssetServer::new(&assets_root);
        let _ = assets.scan();

        let console = ConsoleLogBuffer::new();
        let mut scene_path: Option<PathBuf> = None;

        let candidate_scene = scene_override.or_else(|| {
            let p = PathBuf::from("examples/showcase/assets/scenes/demo_3d.aether.ron");
            p.exists().then_some(p)
        });

        let (scene, selected_entity, mode_2d) = if let Some(path) = candidate_scene {
            match load_scene_ron(&path) {
                Ok(mut loaded) => {
                    loaded.propagate_transforms();
                    let is_2d = detect_scene_2d(&loaded);
                    let hero = pick_default_selected(&loaded);
                    console.info("scene", format!("Loaded scene '{}'", path.display()));
                    scene_path = Some(path);
                    (loaded, hero, is_2d)
                }
                Err(err) => {
                    console.warn(
                        "scene",
                        format!("Failed to load '{}': {err} — using fallback 3D showcase", path.display()),
                    );
                    let (s, hero) = build_default_3d_scene();
                    (s, hero, false)
                }
            }
        } else {
            let (s, hero) = build_default_3d_scene();
            (s, hero, false)
        };

        let has_terrain = scene_has_terrain(&scene);
        let has_ui_canvas = scene_has_ui_canvas(&scene);
        let camera = if mode_2d {
            ViewportCameraState::default_2d()
        } else if has_terrain {
            ViewportCameraState::from_scene_camera(&scene)
                .unwrap_or_else(ViewportCameraState::hero_3d)
        } else {
            ViewportCameraState::hero_3d()
        };

        let mut rhai_runtime = RhaiScriptRuntime::new();
        let mut script_editor = ScriptEditorState::default();
        let script_path = assets_root.join(&script_editor.key);
        if script_path.exists() {
            if let Ok(text) = std::fs::read_to_string(&script_path) {
                script_editor.code = text;
            }
        }
        match rhai_runtime.compile_source(script_editor.key.clone(), &script_editor.code) {
            Ok(()) => {
                script_editor.status_msg = "Compiled OK".to_string();
                script_editor.last_error = None;
            }
            Err(d) => {
                script_editor.status_msg = "Compile Error".to_string();
                script_editor.last_error = Some(d.message);
            }
        }

        let mut blueprint_editor = BlueprintEditorState::default();
        if let Some(ref rel) = blueprint_editor.path {
            let bp_path = assets_root.join(rel);
            if bp_path.exists() {
                if let Ok(graph) = BlueprintGraph::load_ron(&bp_path) {
                    blueprint_editor.graph = graph;
                    if let Ok(prog) = compile_blueprint(&blueprint_editor.graph) {
                        blueprint_editor.compiled_ok = Some(true);
                        blueprint_editor.diagnostics.clear();
                        blueprint_editor.status_msg = format!("Compiled OK · {} ops", prog.ops.len());
                    }
                }
            }
        }

        let mut blueprint_programs = HashMap::new();
        if let Some(ref rel) = blueprint_editor.path {
            if let Ok(prog) = compile_blueprint(&blueprint_editor.graph) {
                blueprint_programs.insert(rel.clone(), prog);
            }
        }

        let shader_graph_editor = ShaderGraphEditorState::default();
        let mut pending_material_graphs = Vec::new();
        if shader_graph_editor.compiled_ok == Some(true) {
            pending_material_graphs.push((
                shader_graph_editor.path.clone(),
                shader_graph_editor.graph.clone(),
            ));
        }

        let fx_editor = FxEditorState::default();
        let pending_fx_systems = vec![(fx_editor.path.clone(), fx_editor.asset.clone())];

        let sequencer_editor = init_sequencer_for_scene(&scene, &assets);
        let terrain_editor = TerrainEditorState::default();
        let ai_editor = AiEditorState::default();
        let ui_editor = UiEditorState::default();
        let input_editor = InputEditorState::default();
        let export_editor = ExportEditorState::new(&assets_root);
        let mut plugins_editor = PluginsEditorState::default();
        let profiler_ui = ProfilerUiState::default();
        let mut wasm = WasmScriptRuntime::new(WasmSandboxConfig {
            fuel_per_call: plugins_editor.wasm_fuel_budget,
            ..WasmSandboxConfig::default()
        })
        .unwrap_or_default();
        match wasm.load_bytes(
            plugins_editor.wasm_source_key.clone(),
            plugins_editor.wasm_code.as_bytes(),
        ) {
            Ok(()) => {
                plugins_editor.status_msg =
                    format!("Compiled '{}' (Rev #1)", plugins_editor.wasm_source_key);
                console.info(
                    "wasm",
                    format!(
                        "Pre-compiled demo module '{}'",
                        plugins_editor.wasm_source_key
                    ),
                );
            }
            Err(err) => {
                plugins_editor.status_msg = "Compile Error".to_string();
                plugins_editor.last_error = Some(err.to_string());
                console.warn("wasm", format!("Demo module compile failed: {err}"));
            }
        }
        let plugins = PluginHost::new();

        let entity_count = scene.entity_count();
        console.info("engine", "Aether Engine Studio v0.5.0 ready");
        console.info(
            "scene",
            format!("Active scene '{}' ({} entities)", scene.name, entity_count),
        );

        let mut profiler = FrameProfiler::new();
        profiler.entity_count = entity_count;
        profiler.record_frame_ms(16.2);

        let mut app = Self {
            scene,
            assets,
            assets_root,
            scene_path,
            physics_3d: PhysicsWorld3D::new(),
            physics_2d: PhysicsWorld2D::new(),
            signals: SignalBus::new(),
            input: InputState::new(),
            time: EngineTime::new(),
            console,
            profiler,
            audio: AudioEngine::new_headless(),
            selected_audio_bus: aether_audio::AudioBus::Master,
            history: CommandHistory::default(),
            rhai_runtime,
            wasm,
            plugins,
            blueprint_vm: BlueprintVm::default(),
            blueprint_programs,
            blueprint_instances: HashMap::new(),
            pie_snapshot: None,
            pie_selected_guid: None,
            play_state: PlayState::Editing,
            pie_elapsed: 0.0,
            pie_started_scripts: HashSet::new(),
            started_wasm: HashSet::new(),

            selected_entity,
            gizmo_tool: GizmoTool::Move,
            gizmo_space: GizmoSpace::World,
            gizmo_hovered_axis: None,
            gizmo_drag: None,
            transform_edit_snapshot: None,

            camera,
            mode_2d,
            render_path: RenderPath::ForwardPlus,
            shading_mode: ShadingMode::Lit,
            show_grid: !mode_2d && !has_terrain,
            enable_csm: true,
            enable_ibl: true,
            enable_ssao: true,
            enable_bloom: true,
            enable_gi: true,
            gi_intensity: 0.45,
            enable_volumetric_fog: true,
            override_fog_density: false,
            fog_density: 0.008,
            enable_particles: true,
            enable_gpu_culling: true,
            bloom_intensity: 0.38,
            ssao_strength: 0.55,
            debug_cascades: false,
            elapsed_time: 0.0,
            last_delta_time: 1.0 / 60.0,

            preview_virtual_camera: false,
            virtual_camera_brain: VirtualCameraBrain::new(),
            active_vcam_pose: None,

            dock_state: LayoutPreset::DefaultStudio.build(),
            current_preset: LayoutPreset::DefaultStudio,
            shader_graph_editor,
            fx_editor,
            terrain_editor,
            ai_editor,
            ui_editor,
            input_editor,
            export_editor,
            plugins_editor,
            net_editor: NetEditorState::default(),
            extensions: EditorExtensionRegistry::with_builtins(),
            extensions_editor: ExtensionsEditorState::default(),
            profiler_ui,
            show_navmesh: false,
            show_ui_overlay: has_ui_canvas || has_terrain,
            show_quick_guide: false,
            blueprint_editor,
            script_editor,
            sequencer_editor,
            tilemap_editor: TilemapEditorState::default(),
            outliner_state: OutlinerState::default(),
            content_state: ContentBrowserState::default(),
            console_state: ConsoleState::default(),

            pending_material_graphs,
            pending_fx_systems,
            prefab_cache: HashMap::new(),
            prefab_variant_name: String::new(),
            sequence_cache: HashMap::new(),
            skinned_anim_times: HashMap::new(),
            anim_state_machines: HashMap::new(),
            failed_rigged_assets: HashSet::new(),
            failed_anim_assets: HashSet::new(),

            viewport_texture_id: None,
            viewport_desired_size: ((initial_width * 56 / 100).max(320), (initial_height * 60 / 100).max(240)),
            viewport_rect_px: None,
            pending_pick_px: None,
            last_render_stats: RenderStats::default(),
            adapter_name: "initializing...".to_string(),
            backend_name: "wgpu".to_string(),
            should_exit: false,
            status_toast: None,
        };
        app.sync_m4_from_scene();
        app
    }

    pub fn set_adapter_info(&mut self, name: String, backend: String) {
        self.adapter_name = name.clone();
        self.backend_name = backend.clone();
        self.console.info("render", format!("GPU adapter: {name} ({backend})"));
    }

    pub fn set_toast(&mut self, msg: impl Into<String>) {
        self.status_toast = Some((msg.into(), 3.0));
    }

    /// Returns the active rendering camera, routing through `VirtualCameraBrain` when PIE is
    /// playing or `preview_virtual_camera` is enabled in 3D mode.
    pub fn active_viewport_camera(&self) -> ViewportCamera {
        if !self.mode_2d && (self.play_state == PlayState::Playing || self.preview_virtual_camera) {
            if let Some(pose) = self.active_vcam_pose {
                return ViewportCamera {
                    position: pose.position,
                    rotation: pose.rotation,
                    fov_y_deg: pose.fov_y_deg,
                    near: pose.near,
                    far: pose.far,
                    ortho: false,
                    ortho_size: self.camera.ortho_size,
                };
            }
        }
        self.camera.to_viewport_camera()
    }

    /// Resolves scene [`PostProcessVolume`] components at the active viewport camera position.
    pub fn resolved_post_process(&self) -> ResolvedPostProcess {
        let cam_pos = self.active_viewport_camera().position;
        resolve_post_process(&self.scene, cam_pos)
    }

    pub fn render_options(&self) -> RenderOptions {
        let clear_color = if self.mode_2d {
            self.scene
                .primary_camera()
                .map(|(_, _, c)| c.clear_color)
                .or(Some([0.08, 0.10, 0.16, 1.0]))
        } else {
            None
        };
        let mut post_process = self.resolved_post_process();
        if !self.enable_volumetric_fog {
            post_process.fog_enabled = false;
        }
        if self.override_fog_density {
            post_process.fog_density = self.fog_density.max(0.0);
        }
        RenderOptions {
            show_grid: self.show_grid && !self.mode_2d,
            shading_mode: self.shading_mode,
            selected_entity: self.selected_entity,
            mode_2d: self.mode_2d,
            clear_color,
            enable_csm: self.enable_csm,
            enable_ibl: self.enable_ibl,
            enable_ssao: self.enable_ssao,
            enable_bloom: self.enable_bloom,
            bloom_intensity: self.bloom_intensity,
            ssao_strength: self.ssao_strength,
            elapsed_time: self.elapsed_time,
            debug_cascades: self.debug_cascades,
            render_path: self.render_path,
            enable_gi: self.enable_gi,
            gi_intensity: self.gi_intensity,
            enable_volumetric_fog: self.enable_volumetric_fog,
            enable_particles: self.enable_particles,
            enable_gpu_culling: self.enable_gpu_culling,
            post_process,
            delta_time: self.last_delta_time.clamp(0.0, 0.25),
            show_navmesh: self.show_navmesh && !self.mode_2d,
            show_ui_overlay: self.show_ui_overlay,
        }
    }

    /// Returns `true` when the active scene contains terrain, voxel, spline, or `dynamic://` world meshes.
    pub fn has_world_scene_content(&self) -> bool {
        if scene_has_terrain(&self.scene)
            || self
                .scene
                .world
                .query::<&VoxelTerrainComponent>()
                .iter()
                .next()
                .is_some()
            || self
                .scene
                .world
                .query::<&SplineComponent>()
                .iter()
                .next()
                .is_some()
        {
            return true;
        }
        self.scene
            .world
            .query::<&MeshRenderer>()
            .iter()
            .any(|mr| match &mr.mesh {
                MeshSource::Asset(p) => {
                    p.contains("dynamic://terrain")
                        || p.contains("dynamic://voxel_cave")
                        || p.contains("dynamic://spline_road")
                }
                MeshSource::Primitive(_) => false,
            })
    }

    /// Starts or resumes Play-in-Editor (PIE) simulation.
    pub fn pie_play(&mut self) {
        match self.play_state {
            PlayState::Playing => {}
            PlayState::Paused => {
                self.play_state = PlayState::Playing;
                self.console.info("pie", "Simulation resumed");
            }
            PlayState::Editing => {
                self.pie_snapshot = Some(SceneSnapshot::capture(&self.scene));
                self.pie_selected_guid = self.selected_entity.and_then(|e| self.scene.guid_of(e));
                self.gizmo_drag = None;
                self.pie_elapsed = 0.0;
                self.pie_started_scripts.clear();
                self.started_wasm.clear();
                self.wasm.clear_instances();
                self.blueprint_instances.clear();
                self.signals.clear();

                // Compile/sync Blueprint editor graph if matching its path
                self.sync_blueprint_program_from_editor();
                self.ensure_all_attached_scripts_loaded();

                self.physics_3d.reset();
                self.physics_2d.reset();
                self.physics_3d.sync_from_scene(&self.scene);
                self.physics_2d.sync_from_scene(&self.scene);
                self.virtual_camera_brain.reset();

                self.play_state = PlayState::Playing;
                self.console.info("pie", "Play-in-Editor started (snapshot captured)");
                self.run_start_events();
            }
        }
    }

    pub fn pie_pause(&mut self) {
        if self.play_state == PlayState::Playing {
            self.play_state = PlayState::Paused;
            self.console.info("pie", "Simulation paused");
        }
    }

    pub fn pie_step(&mut self) {
        if self.play_state == PlayState::Editing {
            self.pie_play();
            self.play_state = PlayState::Paused;
        }
        let dt = self.time.fixed_dt.max(1.0 / 120.0);
        self.step_simulation(dt);
    }

    pub fn pie_stop(&mut self) {
        if self.play_state == PlayState::Editing {
            return;
        }
        if let Some(snap) = self.pie_snapshot.take() {
            self.scene = snap.restore();
            self.scene.propagate_transforms();
            self.selected_entity = self
                .pie_selected_guid
                .take()
                .and_then(|g| self.scene.entity_by_guid(g));
        }
        self.physics_3d.reset();
        self.physics_2d.reset();
        self.blueprint_instances.clear();
        self.pie_started_scripts.clear();
        self.started_wasm.clear();
        self.wasm.clear_instances();
        self.signals.clear();
        self.audio.stop_all();
        self.virtual_camera_brain.reset();
        if !self.preview_virtual_camera {
            self.active_vcam_pose = None;
        }
        self.pie_elapsed = 0.0;
        self.play_state = PlayState::Editing;
        self.console.info("pie", "Play-in-Editor stopped (scene restored)");
    }

    /// Advances live M2/M3/M4/M5 systems (shaders, audio meters, skinning, sequencer, virtual cameras,
    /// World Partition streaming, crowd AI, plugin hot-reload watch), PIE simulation, profiler, and toasts.
    pub fn tick_frame(&mut self, raw_dt: f32) {
        self.time.tick(raw_dt);
        let dt = self.time.delta_secs;
        self.last_delta_time = dt;
        self.elapsed_time += dt;
        self.audio.tick_meters(dt);

        if let Some((_, ref mut rem)) = self.status_toast {
            *rem -= dt;
            if *rem <= 0.0 {
                self.status_toast = None;
            }
        }

        if self.plugins_editor.auto_watch {
            self.profiler
                .begin_span("PluginWatch", SpanCategory::Plugin);
            for res in self.plugins.poll_hot_reload() {
                match res {
                    Ok(ev) => {
                        let msg = format!(
                            "Auto-reloaded '{}' rev #{} ({} B state preserved)",
                            ev.name, ev.reload_count, ev.state_bytes_preserved
                        );
                        self.plugins_editor.status_msg = msg.clone();
                        self.plugins_editor.last_error = None;
                        self.console.info("plugin", msg);
                    }
                    Err(err) => {
                        let msg = format!("Auto-reload failed: {err}");
                        self.plugins_editor.last_error = Some(msg.clone());
                        self.console.error("plugin", msg);
                    }
                }
            }
            self.profiler.end_span();
        }

        self.profiler
            .begin_span("WorldTick", SpanCategory::Simulation);

        // Advance active skeletal meshes and sequencer tracks in both Edit and PIE modes
        // so live previews (waving biped, plasma shader, timeline playback) animate smoothly.
        self.profiler
            .begin_span("Skinning", SpanCategory::Simulation);
        self.tick_skinned_meshes(dt);
        self.profiler.end_span();

        self.profiler
            .begin_span("Sequencer", SpanCategory::Simulation);
        self.tick_sequencer(dt);
        self.profiler.end_span();

        // Keep World Partition cell statuses streaming live around the camera pivot.
        self.profiler
            .begin_span("WorldPartition", SpanCategory::Simulation);
        self.terrain_editor.tick_world_partition(self.camera.pivot);
        self.profiler.end_span();

        if self.ai_editor.crowd_sim_running && !self.ai_editor.navmesh.polygons.is_empty() {
            self.profiler.begin_span("CrowdAI", SpanCategory::Ai);
            self.ai_editor.crowd.step(dt, &self.ai_editor.navmesh);
            self.profiler.end_span();
        }

        // Advance Co-Dev UDP session, optional demo teammate, and Multi-Client PIE harness.
        self.profiler
            .begin_span("NetCoDev", SpanCategory::Simulation);
        let cam_pos = self.active_viewport_camera().position;
        let cam_target = self.camera.pivot;
        let selected_guid = self.selected_entity.and_then(|e| self.scene.guid_of(e));
        self.net_editor
            .tick(&mut self.scene, dt, cam_pos, cam_target, selected_guid);
        self.profiler.end_span();

        if self.play_state == PlayState::Playing {
            let mut steps = 0usize;
            while self.time.consume_fixed_step() && steps < 4 {
                self.step_simulation(self.time.fixed_dt);
                steps += 1;
            }
        } else {
            self.time.accumulator = 0.0;
        }

        if self.play_state == PlayState::Playing || self.preview_virtual_camera {
            self.active_vcam_pose = self.virtual_camera_brain.evaluate(&self.scene, dt);
        } else {
            self.active_vcam_pose = None;
        }

        self.profiler.end_span(); // WorldTick

        self.profiler.record_frame_ms((raw_dt * 1000.0).clamp(0.1, 250.0));
        self.profiler.entity_count = self.scene.entity_count();
    }

    fn tick_skinned_meshes(&mut self, dt: f32) {
        struct SkinnedTickItem {
            entity: Entity,
            guid: EntityGuid,
            skel_asset: String,
            animator_asset: Option<String>,
            active_clip: Option<String>,
            speed: f32,
            playing: bool,
            blend_param: f32,
            needs_init: bool,
        }
        let items: Vec<SkinnedTickItem> = self
            .scene
            .world
            .query::<(Entity, &SkinnedMesh)>()
            .iter()
            .filter_map(|(entity, sm)| {
                if sm.skeleton_asset.is_empty() {
                    return None;
                }
                let guid = self.scene.guid_of(entity)?;
                Some(SkinnedTickItem {
                    entity,
                    guid,
                    skel_asset: sm.skeleton_asset.clone(),
                    animator_asset: sm.animator_asset.clone(),
                    active_clip: sm.active_clip.clone(),
                    speed: sm.speed,
                    playing: sm.playing,
                    blend_param: sm.blend_param,
                    needs_init: sm.bone_matrices.is_empty(),
                })
            })
            .collect();

        for item in items {
            let SkinnedTickItem {
                entity,
                guid,
                skel_asset,
                animator_asset,
                active_clip,
                speed,
                playing,
                blend_param,
                needs_init,
            } = item;
            if !playing && !needs_init {
                continue;
            }
            if self.failed_rigged_assets.contains(&skel_asset) {
                continue;
            }
            let rigged = match self.assets.load_rigged_model(&skel_asset) {
                Ok(r) => r,
                Err(err) => {
                    self.console
                        .warn("animation", format!("Failed loading rigged asset '{skel_asset}': {err}"));
                    self.failed_rigged_assets.insert(skel_asset);
                    continue;
                }
            };

            let time_entry = self.skinned_anim_times.entry(guid).or_insert(0.0);
            if playing {
                *time_entry += dt * speed;
            }
            let anim_t = *time_entry;

            let poses = if let Some(ref anim_path) = animator_asset.filter(|p| !p.is_empty()) {
                if !self.anim_state_machines.contains_key(&guid)
                    && !self.failed_anim_assets.contains(anim_path)
                {
                    let abs = self.assets.resolve_path(anim_path);
                    match AnimStateMachine::load_ron(&abs) {
                        Ok(sm) => {
                            self.anim_state_machines.insert(guid, sm);
                        }
                        Err(err) => {
                            self.console.warn(
                                "animation",
                                format!("Failed loading state machine '{anim_path}': {err}"),
                            );
                            self.failed_anim_assets.insert(anim_path.clone());
                        }
                    }
                }
                if let Some(sm) = self.anim_state_machines.get_mut(&guid) {
                    sm.set_float("blend", blend_param);
                    sm.set_float("speed", blend_param);
                    sm.set_bool("wave", active_clip.as_deref() == Some("Wave"));
                    let clip_map: HashMap<String, AnimationClip> = rigged
                        .clips
                        .iter()
                        .map(|c| (c.name.clone(), c.clone()))
                        .collect();
                    sm.step(if playing { dt * speed } else { 0.0 }, &clip_map, &rigged.skeleton)
                } else {
                    sample_clip_or_rest(&rigged.clips, active_clip.as_deref(), anim_t, &rigged.skeleton)
                }
            } else {
                sample_clip_or_rest(&rigged.clips, active_clip.as_deref(), anim_t, &rigged.skeleton)
            };

            let matrices = rigged.skeleton.compute_skin_matrices(&poses);
            if let Ok(mut sm) = self.scene.world.get::<&mut SkinnedMesh>(entity) {
                sm.bone_matrices = matrices;
            }
        }
    }

    fn tick_sequencer(&mut self, dt: f32) {
        if self.sequencer_editor.player.playing && dt > 0.0 {
            let (prev_t, curr_t) = self
                .sequencer_editor
                .player
                .step(dt, &self.sequencer_editor.asset);
            apply_sequence_to_scene(&mut self.scene, &self.sequencer_editor.asset, curr_t);
            for ev in emit_sequence_events(&self.sequencer_editor.asset, prev_t, curr_t, &mut self.signals) {
                self.console.info("sequencer", format!("Signal '{ev}'"));
            }
        }

        // Also drive any scene SequencePlayerRef components marked playing.
        let active_refs: Vec<(Entity, String, bool, f32)> = self
            .scene
            .world
            .query::<(Entity, &SequencePlayerRef)>()
            .iter()
            .filter_map(|(e, sp)| {
                if !sp.playing || sp.path.is_empty() {
                    return None;
                }
                Some((e, sp.path.clone(), sp.looping, sp.time))
            })
            .collect();

        for (entity, path, looping, curr) in active_refs {
            if !self.sequence_cache.contains_key(&path) {
                let abs = self.assets.resolve_path(&path);
                let loaded = SequenceAsset::load_ron(&abs).ok();
                if loaded.is_none() {
                    self.console
                        .warn("sequencer", format!("Could not load sequence '{path}'"));
                }
                self.sequence_cache.insert(path.clone(), loaded);
            }
            let Some(Some(mut seq)) = self.sequence_cache.get(&path).cloned() else {
                continue;
            };
            seq.looping = looping;
            if seq.duration <= 0.0 {
                continue;
            }
            let prev = curr;
            let raw_next = curr + dt;
            let (next_t, still_playing) = if looping {
                (raw_next.rem_euclid(seq.duration), true)
            } else if raw_next >= seq.duration {
                (seq.duration, false)
            } else {
                (raw_next, true)
            };
            if let Ok(mut sp) = self.scene.world.get::<&mut SequencePlayerRef>(entity) {
                sp.time = next_t;
                sp.playing = still_playing;
            }
            apply_sequence_to_scene(&mut self.scene, &seq, next_t);
            for ev in emit_sequence_events(&seq, prev, next_t, &mut self.signals) {
                self.console.info("sequencer", format!("Signal '{ev}' ({path})"));
            }
        }
    }

    fn step_simulation(&mut self, dt: f32) {
        self.pie_elapsed += dt;
        self.profiler
            .begin_span("Simulation", SpanCategory::Simulation);

        let t_phys = std::time::Instant::now();
        self.profiler.begin_span("Physics", SpanCategory::Physics);
        self.physics_3d.step(dt, &mut self.scene, &mut self.signals);
        self.physics_2d.step(dt, &mut self.scene, &mut self.signals);
        self.profiler.end_span();
        self.profiler
            .record_scope("Physics", t_phys.elapsed().as_secs_f32() * 1000.0);

        let t_script = std::time::Instant::now();
        self.profiler.begin_span("Scripts", SpanCategory::Script);
        let events = self.signals.drain();
        let mut collided: HashSet<EntityGuid> = HashSet::new();
        for ev in events {
            if ev.name == "physics.collision_enter" {
                if let Some(src) = ev.sender {
                    collided.insert(src);
                }
            }
        }

        let bp_entities: Vec<(Entity, EntityGuid, String)> = self
            .scene
            .world
            .query::<(Entity, &BlueprintRef, Option<&Active>)>()
            .iter()
            .filter_map(|(e, bp, active)| {
                if !bp.enabled || bp.path.is_empty() || active.is_some_and(|a| !a.0) {
                    return None;
                }
                let guid = self.scene.guid_of(e)?;
                Some((e, guid, bp.path.clone()))
            })
            .collect();

        for (entity, guid, path) in bp_entities {
            if let Some(program) = self.blueprint_programs.get(&path).cloned() {
                let mut instance = self
                    .blueprint_instances
                    .remove(&guid)
                    .unwrap_or_default();
                let mut host = EditorScriptHost::new(
                    &mut self.scene,
                    entity,
                    &mut self.physics_3d,
                    &mut self.physics_2d,
                    &mut self.signals,
                    &self.input,
                    &self.console,
                    dt,
                    self.pie_elapsed,
                );
                if let Err(err) =
                    self.blueprint_vm
                        .execute_event(&program, &mut instance, &BpEvent::OnUpdate, &mut host)
                {
                    self.console
                        .error("blueprint", format!("{path}: {err}"));
                }
                if collided.contains(&guid) {
                    let _ = self.blueprint_vm.execute_event(
                        &program,
                        &mut instance,
                        &BpEvent::OnCollision,
                        &mut host,
                    );
                }
                self.blueprint_instances.insert(guid, instance);
            }
        }

        let rhai_entities: Vec<(Entity, String)> = self
            .scene
            .world
            .query::<(Entity, &RhaiScriptRef, Option<&Active>)>()
            .iter()
            .filter_map(|(e, sr, active)| {
                if !sr.enabled || sr.path.is_empty() || active.is_some_and(|a| !a.0) {
                    return None;
                }
                Some((e, sr.path.clone()))
            })
            .collect();

        for (entity, path) in rhai_entities {
            if self.rhai_runtime.has_script(&path) {
                let mut host = EditorScriptHost::new(
                    &mut self.scene,
                    entity,
                    &mut self.physics_3d,
                    &mut self.physics_2d,
                    &mut self.signals,
                    &self.input,
                    &self.console,
                    dt,
                    self.pie_elapsed,
                );
                if let Err(err) = self.rhai_runtime.call_on_update(&path, &mut host) {
                    self.console
                        .error("rhai", format!("{path}: {}", err.message));
                }
            }
        }
        self.profiler.end_span(); // Scripts
        self.profiler
            .record_scope("Scripts", t_script.elapsed().as_secs_f32() * 1000.0);

        // Sandboxed WASM scripts (wasmtime)
        let t_wasm = std::time::Instant::now();
        self.profiler.begin_span("Wasm", SpanCategory::Wasm);
        let wasm_entities: Vec<(Entity, EntityGuid, String, u64)> = self
            .scene
            .world
            .query::<(Entity, &WasmScriptRef, Option<&Active>)>()
            .iter()
            .filter_map(|(e, ws, active)| {
                if !ws.enabled || ws.path.is_empty() || active.is_some_and(|a| !a.0) {
                    return None;
                }
                let guid = self.scene.guid_of(e)?;
                Some((e, guid, ws.path.clone(), ws.fuel_budget))
            })
            .collect();

        for (entity, guid, path, fuel_budget) in wasm_entities {
            if self.wasm.has_module(&path) {
                let needs_start = self.started_wasm.insert(entity);
                let mut host = EditorScriptHost::new(
                    &mut self.scene,
                    entity,
                    &mut self.physics_3d,
                    &mut self.physics_2d,
                    &mut self.signals,
                    &self.input,
                    &self.console,
                    dt,
                    self.pie_elapsed,
                );
                if needs_start {
                    if let Err(err) = self.wasm.run_on_start(guid.0, &path, &mut host) {
                        self.console.error("wasm", format!("{path} on_start: {err}"));
                    }
                }
                if let Err(err) =
                    self.wasm
                        .run_on_update_with_fuel(guid.0, &path, dt, fuel_budget, &mut host)
                {
                    self.console.error("wasm", format!("{path}: {err}"));
                }
            }
        }
        self.profiler.end_span(); // Wasm
        self.profiler
            .record_scope("Wasm", t_wasm.elapsed().as_secs_f32() * 1000.0);

        // Native hot-reloadable gameplay plugins (cdylib C ABI)
        let t_plugin = std::time::Instant::now();
        self.profiler.begin_span("Plugins", SpanCategory::Plugin);
        let plugin_entities: Vec<(Entity, String)> = self
            .scene
            .world
            .query::<(Entity, &NativePluginRef, Option<&Active>)>()
            .iter()
            .filter_map(|(e, np, active)| {
                if !np.enabled || np.library_path.is_empty() || active.is_some_and(|a| !a.0) {
                    return None;
                }
                Some((e, np.library_path.clone()))
            })
            .collect();

        let loaded_plugins = self.plugins.plugins();
        if !loaded_plugins.is_empty() {
            if !plugin_entities.is_empty() {
                for (entity, lib_path) in plugin_entities {
                    let target_path = Path::new(&lib_path);
                    let matched_id = loaded_plugins
                        .iter()
                        .find(|p| p.source_path == target_path)
                        .map(|p| p.id);
                    if let Some(id) = matched_id {
                        let mut host = EditorScriptHost::new(
                            &mut self.scene,
                            entity,
                            &mut self.physics_3d,
                            &mut self.physics_2d,
                            &mut self.signals,
                            &self.input,
                            &self.console,
                            dt,
                            self.pie_elapsed,
                        );
                        if let Err(err) = self.plugins.tick_plugin(id, &mut host, dt) {
                            self.console.error("plugin", format!("{id}: {err}"));
                        }
                    }
                }
            } else if let Some(target_entity) = self
                .selected_entity
                .filter(|&e| self.scene.is_alive(e))
            {
                let mut host = EditorScriptHost::new(
                    &mut self.scene,
                    target_entity,
                    &mut self.physics_3d,
                    &mut self.physics_2d,
                    &mut self.signals,
                    &self.input,
                    &self.console,
                    dt,
                    self.pie_elapsed,
                );
                for (id, err) in self.plugins.tick_all(&mut host, dt) {
                    self.console.error("plugin", format!("{id}: {err}"));
                }
            }
        }
        self.profiler.end_span(); // Plugins
        self.profiler
            .record_scope("Plugins", t_plugin.elapsed().as_secs_f32() * 1000.0);

        self.scene.propagate_transforms();
        self.profiler.end_span(); // Simulation
    }

    fn run_start_events(&mut self) {
        let bp_entities: Vec<(Entity, EntityGuid, String)> = self
            .scene
            .world
            .query::<(Entity, &BlueprintRef, Option<&Active>)>()
            .iter()
            .filter_map(|(e, bp, active)| {
                if !bp.enabled || bp.path.is_empty() || active.is_some_and(|a| !a.0) {
                    return None;
                }
                let guid = self.scene.guid_of(e)?;
                Some((e, guid, bp.path.clone()))
            })
            .collect();

        for (entity, guid, path) in bp_entities {
            if let Some(program) = self.blueprint_programs.get(&path).cloned() {
                let mut instance = self.blueprint_instances.remove(&guid).unwrap_or_default();
                let mut host = EditorScriptHost::new(
                    &mut self.scene,
                    entity,
                    &mut self.physics_3d,
                    &mut self.physics_2d,
                    &mut self.signals,
                    &self.input,
                    &self.console,
                    self.time.fixed_dt,
                    self.pie_elapsed,
                );
                if let Err(err) =
                    self.blueprint_vm
                        .execute_event(&program, &mut instance, &BpEvent::OnStart, &mut host)
                {
                    self.console.error("blueprint", format!("{path}: {err}"));
                }
                self.blueprint_instances.insert(guid, instance);
            }
        }

        let rhai_entities: Vec<(Entity, EntityGuid, String)> = self
            .scene
            .world
            .query::<(Entity, &RhaiScriptRef, Option<&Active>)>()
            .iter()
            .filter_map(|(e, sr, active)| {
                if !sr.enabled || sr.path.is_empty() || active.is_some_and(|a| !a.0) {
                    return None;
                }
                let guid = self.scene.guid_of(e)?;
                Some((e, guid, sr.path.clone()))
            })
            .collect();

        for (entity, guid, path) in rhai_entities {
            if self.pie_started_scripts.insert(guid) && self.rhai_runtime.has_script(&path) {
                let mut host = EditorScriptHost::new(
                    &mut self.scene,
                    entity,
                    &mut self.physics_3d,
                    &mut self.physics_2d,
                    &mut self.signals,
                    &self.input,
                    &self.console,
                    self.time.fixed_dt,
                    self.pie_elapsed,
                );
                if let Err(err) = self.rhai_runtime.call_on_start(&path, &mut host) {
                    self.console
                        .error("rhai", format!("{path}: {}", err.message));
                }
            }
        }

        let wasm_entities: Vec<(Entity, EntityGuid, String)> = self
            .scene
            .world
            .query::<(Entity, &WasmScriptRef, Option<&Active>)>()
            .iter()
            .filter_map(|(e, ws, active)| {
                if !ws.enabled || ws.path.is_empty() || active.is_some_and(|a| !a.0) {
                    return None;
                }
                let guid = self.scene.guid_of(e)?;
                Some((e, guid, ws.path.clone()))
            })
            .collect();

        for (entity, guid, path) in wasm_entities {
            if self.started_wasm.insert(entity) && self.wasm.has_module(&path) {
                let mut host = EditorScriptHost::new(
                    &mut self.scene,
                    entity,
                    &mut self.physics_3d,
                    &mut self.physics_2d,
                    &mut self.signals,
                    &self.input,
                    &self.console,
                    self.time.fixed_dt,
                    self.pie_elapsed,
                );
                if let Err(err) = self.wasm.run_on_start(guid.0, &path, &mut host) {
                    self.console.error("wasm", format!("{path}: {err}"));
                }
            }
        }
        self.scene.propagate_transforms();
    }

    fn ensure_all_attached_scripts_loaded(&mut self) {
        let bp_paths: Vec<String> = self
            .scene
            .world
            .query::<&BlueprintRef>()
            .iter()
            .map(|bp| bp.path.clone())
            .filter(|p| !p.is_empty())
            .collect();
        for path in bp_paths {
            if !self.blueprint_programs.contains_key(&path) {
                let abs = self.assets.resolve_path(&path);
                let graph = if abs.exists() {
                    BlueprintGraph::load_ron(&abs).ok()
                } else if path.contains("spin_and_bob") {
                    Some(BlueprintGraph::demo_spin_and_bob())
                } else {
                    None
                };
                if let Some(g) = graph {
                    if let Ok(prog) = compile_blueprint(&g) {
                        self.blueprint_programs.insert(path, prog);
                    }
                }
            }
        }

        let rhai_paths: Vec<String> = self
            .scene
            .world
            .query::<&RhaiScriptRef>()
            .iter()
            .map(|sr| sr.path.clone())
            .filter(|p| !p.is_empty())
            .collect();
        for path in rhai_paths {
            if !self.rhai_runtime.has_script(&path) {
                let abs = self.assets.resolve_path(&path);
                if abs.exists() {
                    if let Ok(src) = std::fs::read_to_string(&abs) {
                        let _ = self.rhai_runtime.compile_source(path, &src);
                    }
                } else if path.contains("orbit_light") {
                    let _ = self
                        .rhai_runtime
                        .compile_source(path, RhaiScriptRuntime::demo_orbit_light_source());
                }
            }
        }

        let wasm_paths: Vec<String> = self
            .scene
            .world
            .query::<&WasmScriptRef>()
            .iter()
            .map(|ws| ws.path.clone())
            .filter(|p| !p.is_empty())
            .collect();
        for path in wasm_paths {
            if !self.wasm.has_module(&path) {
                if let Ok(bytes) = self.assets.read_bytes(&path) {
                    if let Err(err) = self.wasm.load_bytes(path.clone(), &bytes) {
                        self.console.error("wasm", format!("Load '{path}' failed: {err}"));
                    }
                } else if path.contains("orbital_beacon") {
                    let _ = self
                        .wasm
                        .load_bytes(path, demo_orbital_beacon_wat().as_bytes());
                }
            }
        }

        let plugin_paths: Vec<String> = self
            .scene
            .world
            .query::<&NativePluginRef>()
            .iter()
            .map(|np| np.library_path.clone())
            .filter(|p| !p.is_empty())
            .collect();
        for lib_path in plugin_paths {
            let path = Path::new(&lib_path);
            let already_loaded = self.plugins.plugins().iter().any(|p| p.source_path == path);
            if !already_loaded && path.exists() {
                if let Err(err) = self.plugins.load_plugin(path) {
                    self.console
                        .error("plugin", format!("Load '{}' failed: {err}", path.display()));
                }
            }
        }
    }

    pub fn sync_blueprint_program_from_editor(&mut self) {
        match compile_blueprint(&self.blueprint_editor.graph) {
            Ok(prog) => {
                if let Some(ref rel) = self.blueprint_editor.path {
                    self.blueprint_programs.insert(rel.clone(), prog.clone());
                }
                self.blueprint_editor.compiled_ok = Some(true);
                self.blueprint_editor.diagnostics.clear();
                self.blueprint_editor.status_msg = format!("Compiled OK · {} ops", prog.ops.len());
            }
            Err(errs) => {
                self.blueprint_editor.compiled_ok = Some(false);
                self.blueprint_editor.status_msg = format!("{} compile error(s)", errs.len());
                self.blueprint_editor.diagnostics = errs;
            }
        }
    }

    pub fn save_and_reload_script(&mut self) {
        let key = self.script_editor.key.clone();
        let abs = self.assets.resolve_path(&key);
        if self.assets_root.exists() {
            if let Some(parent) = abs.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Err(err) = std::fs::write(&abs, &self.script_editor.code) {
                self.console.warn("rhai", format!("Could not write script to disk: {err}"));
            }
        }
        match self.rhai_runtime.compile_source(key.clone(), &self.script_editor.code) {
            Ok(()) => {
                self.script_editor.last_error = None;
                self.script_editor.status_msg = "Compiled & Hot-Reloaded".to_string();
                self.script_editor.dirty = false;
                self.console.info("rhai", format!("Hot-reloaded '{key}'"));
                self.set_toast(format!("Reloaded {key}"));
            }
            Err(ScriptDiagnostic { message, .. }) => {
                self.script_editor.last_error = Some(message.clone());
                self.script_editor.status_msg = "Compile Error".to_string();
                self.console.error("rhai", format!("{key}: {message}"));
            }
        }
    }

    pub fn open_blueprint(&mut self, rel_path: &str) {
        let abs = self.assets.resolve_path(rel_path);
        if abs.exists() {
            match BlueprintGraph::load_ron(&abs) {
                Ok(graph) => {
                    self.blueprint_editor.graph = graph;
                    self.blueprint_editor.path = Some(rel_path.to_string());
                    self.blueprint_editor.dirty = false;
                    self.sync_blueprint_program_from_editor();
                    self.console.info("blueprint", format!("Opened '{rel_path}'"));
                }
                Err(err) => {
                    self.console.error("blueprint", format!("Load failed for '{rel_path}': {err}"));
                }
            }
        } else if rel_path.contains("spin_and_bob") {
            self.blueprint_editor.graph = BlueprintGraph::demo_spin_and_bob();
            self.blueprint_editor.path = Some(rel_path.to_string());
            self.sync_blueprint_program_from_editor();
        }
        focus_tab(&mut self.dock_state, EditorTab::Blueprint);
    }

    pub fn save_blueprint(&mut self) {
        let rel = self
            .blueprint_editor
            .path
            .clone()
            .unwrap_or_else(|| format!("blueprints/{}.bp.ron", self.blueprint_editor.graph.name));
        let abs = self.assets.resolve_path(&rel);
        match self.blueprint_editor.graph.save_ron(&abs) {
            Ok(()) => {
                self.blueprint_editor.path = Some(rel.clone());
                self.blueprint_editor.dirty = false;
                let _ = self.assets.scan();
                self.console.info("blueprint", format!("Saved '{rel}'"));
                self.set_toast(format!("Saved {rel}"));
            }
            Err(err) => {
                self.console.error("blueprint", format!("Save failed: {err}"));
            }
        }
    }

    pub fn open_script(&mut self, rel_path: &str) {
        let abs = self.assets.resolve_path(rel_path);
        if abs.exists() {
            match std::fs::read_to_string(&abs) {
                Ok(code) => {
                    self.script_editor.key = rel_path.to_string();
                    self.script_editor.code = code;
                    self.script_editor.dirty = false;
                    match self.rhai_runtime.compile_source(rel_path.to_string(), &self.script_editor.code) {
                        Ok(()) => {
                            self.script_editor.last_error = None;
                            self.script_editor.status_msg = "Compiled OK".to_string();
                        }
                        Err(d) => {
                            self.script_editor.last_error = Some(d.message);
                            self.script_editor.status_msg = "Compile Error".to_string();
                        }
                    }
                    self.console.info("rhai", format!("Opened '{rel_path}'"));
                }
                Err(err) => {
                    self.console.error("rhai", format!("Failed reading '{rel_path}': {err}"));
                }
            }
        }
        focus_tab(&mut self.dock_state, EditorTab::Script);
    }

    pub fn queue_current_material_graph(&mut self) {
        self.pending_material_graphs.push((
            self.shader_graph_editor.path.clone(),
            self.shader_graph_editor.graph.clone(),
        ));
    }

    pub fn compile_and_apply_material_graph(&mut self) -> bool {
        let ok = self.shader_graph_editor.recompile_local();
        if ok {
            self.queue_current_material_graph();
            let key = self.shader_graph_editor.path.clone();
            self.console
                .info("shader_graph", format!("Compiled & queued '{key}'"));
            self.set_toast(format!("Shader compiled: {key}"));
        } else {
            let n = self.shader_graph_editor.diagnostics.len();
            self.console
                .error("shader_graph", format!("Material graph compile failed ({n} error(s))"));
        }
        ok
    }

    pub fn open_material_graph(&mut self, rel_path: &str) {
        let abs = self.assets.resolve_path(rel_path);
        if abs.exists() {
            match MaterialGraph::load_ron(&abs) {
                Ok(graph) => {
                    self.shader_graph_editor.graph = graph;
                    self.shader_graph_editor.path = rel_path.to_string();
                    self.shader_graph_editor.dirty = false;
                    self.shader_graph_editor.needs_fit = true;
                    self.compile_and_apply_material_graph();
                    self.console
                        .info("shader_graph", format!("Opened '{rel_path}'"));
                }
                Err(err) => {
                    self.console
                        .error("shader_graph", format!("Load failed for '{rel_path}': {err}"));
                }
            }
        } else if rel_path.contains("iridescent") {
            self.shader_graph_editor
                .load_preset(crate::shader_graph_panel::ShaderPreset::IridescentMetal);
            self.shader_graph_editor.path = rel_path.to_string();
            self.queue_current_material_graph();
        } else if rel_path.contains("checker") {
            self.shader_graph_editor
                .load_preset(crate::shader_graph_panel::ShaderPreset::ProceduralChecker);
            self.shader_graph_editor.path = rel_path.to_string();
            self.queue_current_material_graph();
        } else if rel_path.contains("plasma") {
            self.shader_graph_editor
                .load_preset(crate::shader_graph_panel::ShaderPreset::PlasmaEnergy);
            self.shader_graph_editor.path = rel_path.to_string();
            self.queue_current_material_graph();
        }
        focus_tab(&mut self.dock_state, EditorTab::ShaderGraph);
    }

    pub fn save_material_graph(&mut self) {
        let rel = if self.shader_graph_editor.path.trim().is_empty() {
            let slug = self
                .shader_graph_editor
                .graph
                .name
                .to_lowercase()
                .replace(' ', "_");
            format!("materials/{slug}.matgraph.ron")
        } else {
            self.shader_graph_editor.path.clone()
        };
        let abs = self.assets.resolve_path(&rel);
        if let Some(parent) = abs.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match self.shader_graph_editor.graph.save_ron(&abs) {
            Ok(()) => {
                self.shader_graph_editor.path = rel.clone();
                self.shader_graph_editor.dirty = false;
                let _ = self.assets.scan();
                self.queue_current_material_graph();
                self.console
                    .info("shader_graph", format!("Saved '{rel}'"));
                self.set_toast(format!("Saved {rel}"));
            }
            Err(err) => {
                self.console
                    .error("shader_graph", format!("Save failed: {err}"));
            }
        }
    }

    pub fn open_sequence(&mut self, rel_path: &str) {
        let abs = self.assets.resolve_path(rel_path);
        if abs.exists() {
            match SequenceAsset::load_ron(&abs) {
                Ok(seq) => {
                    let first_track = seq.tracks.first().map(|t| t.id);
                    self.sequencer_editor.asset = seq;
                    self.sequencer_editor.path = rel_path.to_string();
                    self.sequencer_editor.player.stop();
                    self.sequencer_editor.selected_track = first_track;
                    self.sequencer_editor.selected_key = first_track.map(|id| (id, 0));
                    self.sequencer_editor.dirty = false;
                    self.console
                        .info("sequencer", format!("Opened '{rel_path}'"));
                }
                Err(err) => {
                    self.console
                        .error("sequencer", format!("Load failed for '{rel_path}': {err}"));
                }
            }
        }
        focus_tab(&mut self.dock_state, EditorTab::Sequencer);
    }

    pub fn save_sequence(&mut self) {
        let rel = if self.sequencer_editor.path.trim().is_empty() {
            let slug = self
                .sequencer_editor
                .asset
                .name
                .to_lowercase()
                .replace(' ', "_");
            format!("sequences/{slug}.seq.ron")
        } else {
            self.sequencer_editor.path.clone()
        };
        let abs = self.assets.resolve_path(&rel);
        match self.sequencer_editor.asset.save_ron(&abs) {
            Ok(()) => {
                self.sequencer_editor.path = rel.clone();
                self.sequencer_editor.dirty = false;
                self.sequence_cache.remove(&rel);
                let _ = self.assets.scan();
                self.console.info("sequencer", format!("Saved '{rel}'"));
                self.set_toast(format!("Saved {rel}"));
            }
            Err(err) => {
                self.console
                    .error("sequencer", format!("Save failed: {err}"));
            }
        }
    }

    pub fn queue_current_fx_system(&mut self) {
        self.pending_fx_systems.push((
            self.fx_editor.path.clone(),
            self.fx_editor.asset.clone(),
        ));
    }

    pub fn open_fx_system(&mut self, rel_path: &str) {
        let abs = self.assets.resolve_path(rel_path);
        if abs.exists() {
            match FxSystemAsset::load_ron(&abs) {
                Ok(asset) => {
                    self.fx_editor.asset = asset;
                    self.fx_editor.path = rel_path.to_string();
                    if let Some(p) = FxPreset::from_name(&self.fx_editor.asset.name) {
                        self.fx_editor.selected_preset = p;
                    }
                    self.fx_editor.dirty = false;
                    self.fx_editor.last_error = None;
                    self.fx_editor.status_msg = format!("Loaded {rel_path}");
                    self.queue_current_fx_system();
                    self.console.info("fx", format!("Opened '{rel_path}'"));
                }
                Err(err) => {
                    let msg = format!("Load failed for '{rel_path}': {err}");
                    self.fx_editor.last_error = Some(msg.clone());
                    self.console.error("fx", msg);
                }
            }
        } else {
            let stem = Path::new(rel_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(rel_path)
                .trim_end_matches(".fx.ron");
            if let Some(preset) = FxPreset::from_name(stem) {
                self.fx_editor.load_preset(preset);
                if !rel_path.trim().is_empty() {
                    self.fx_editor.path = rel_path.to_string();
                }
                self.queue_current_fx_system();
            } else {
                let msg = format!("FX asset '{rel_path}' not found on disk");
                self.fx_editor.last_error = Some(msg.clone());
                self.console.warn("fx", msg);
            }
        }
        focus_tab(&mut self.dock_state, EditorTab::AetherFx);
    }

    pub fn save_fx_system(&mut self) {
        let rel = if self.fx_editor.path.trim().is_empty() {
            let slug = self
                .fx_editor
                .asset
                .name
                .trim()
                .to_ascii_lowercase()
                .replace(' ', "_");
            format!("fx/{slug}.fx.ron")
        } else {
            self.fx_editor.path.clone()
        };
        let abs = self.assets.resolve_path(&rel);
        match self.fx_editor.asset.save_ron(&abs) {
            Ok(()) => {
                self.fx_editor.path = rel.clone();
                self.fx_editor.dirty = false;
                self.fx_editor.last_error = None;
                self.fx_editor.status_msg = format!("Saved {rel}");
                let _ = self.assets.scan();
                self.queue_current_fx_system();
                self.console.info("fx", format!("Saved '{rel}'"));
                self.set_toast(format!("Saved {rel}"));
            }
            Err(err) => {
                let msg = format!("Save failed: {err}");
                self.fx_editor.last_error = Some(msg.clone());
                self.console.error("fx", msg);
            }
        }
    }

    pub fn assign_fx_to_selected(&mut self) {
        let Some(entity) = self.selected_entity.filter(|&e| self.scene.is_alive(e)) else {
            self.set_toast("Select an entity to assign FX");
            return;
        };
        let before = SceneSnapshot::capture(&self.scene);
        let existing = self
            .scene
            .world
            .get::<&ParticleEmitterComponent>(entity)
            .ok()
            .map(|c| (*c).clone())
            .unwrap_or_default();
        let updated = ParticleEmitterComponent {
            asset_path: self.fx_editor.path.clone(),
            playing: true,
            seed: existing.seed.max(1),
            intensity_scale: existing.intensity_scale,
            preset_fallback: Some(self.fx_editor.selected_preset.slug().to_string()),
        };
        let _ = self.scene.world.insert_one(entity, updated);
        let after = SceneSnapshot::capture(&self.scene);
        self.history.push(EditorCommand::Snapshot {
            label: "Assign FX Emitter".to_string(),
            before,
            after,
        });
        self.queue_current_fx_system();
        let name = self.entity_name(entity);
        self.set_toast(format!("Assigned FX to {name}"));
    }

    pub fn load_base_prefab_cached(&mut self, rel_path: &str) -> Option<PrefabData> {
        if let Some(cached) = self.prefab_cache.get(rel_path) {
            return cached.clone();
        }
        let abs = self.assets.resolve_path(rel_path);
        let loaded = abs.exists().then(|| load_prefab_ron(&abs).ok()).flatten();
        self.prefab_cache.insert(rel_path.to_string(), loaded.clone());
        loaded
    }

    fn reset_m2_scene_caches(&mut self) {
        self.skinned_anim_times.clear();
        self.anim_state_machines.clear();
        self.sequence_cache.clear();
        self.prefab_cache.clear();
        self.prefab_variant_name.clear();
        self.virtual_camera_brain.reset();
        self.active_vcam_pose = None;
        self.sequencer_editor = init_sequencer_for_scene(&self.scene, &self.assets);
    }

    /// Loads referenced `.terrain.ron`, `.navmesh.ron`, `.bt.ron`, `.fsm.ron`, `.ui.ron`,
    /// `.input.ron`, spline, and World Partition settings from the active scene (falling back to presets).
    pub fn sync_m4_from_scene(&mut self) {
        // 1. TerrainComponent
        let terrain_cmp = self
            .scene
            .world
            .query::<&TerrainComponent>()
            .iter()
            .next()
            .cloned();
        if let Some(tc) = terrain_cmp {
            if !tc.asset_path.is_empty() {
                let abs = self.assets.resolve_path(&tc.asset_path);
                if abs.exists() {
                    self.terrain_editor
                        .load_terrain_ron(&abs, tc.asset_path.clone());
                }
            }
            if tc.foliage_density > 0.0 {
                self.terrain_editor.foliage_density = tc.foliage_density;
            }
            if tc.foliage_seed != 0 {
                self.terrain_editor.foliage_seed = tc.foliage_seed;
            }
            if tc.enable_foliage {
                self.terrain_editor.rescatter_foliage();
            } else {
                self.terrain_editor.foliage_instances.clear();
                self.terrain_editor.foliage_dirty = true;
            }
            self.terrain_editor.terrain_dirty = true;
            self.terrain_editor.voxel_dirty = true;
            self.terrain_editor.road_dirty = true;
            self.terrain_editor.preview_dirty = true;
        }

        // 2. SplineComponent
        if let Some(sc) = self
            .scene
            .world
            .query::<&SplineComponent>()
            .iter()
            .next()
            .cloned()
        {
            if sc.points.len() >= 2 {
                let kind = match sc.kind.to_ascii_lowercase().as_str() {
                    "river" => SplineKind::River,
                    "path" => SplineKind::Path,
                    _ => SplineKind::Road,
                };
                self.terrain_editor.road = Spline3D {
                    name: sc.name.clone(),
                    kind,
                    closed: sc.closed,
                    points: sc
                        .points
                        .iter()
                        .map(|p| SplineControlPoint {
                            position: Vec3::from_array(*p),
                            width: sc.width.max(1.0),
                            roll: 0.0,
                        })
                        .collect(),
                };
                if sc.conform_to_terrain {
                    self.terrain_editor
                        .road
                        .conform_to_terrain(&self.terrain_editor.terrain, 0.06);
                }
                self.terrain_editor.road_dirty = true;
            }
        }

        // 3. WorldPartitionComponent
        if let Some(wp) = self
            .scene
            .world
            .query::<&WorldPartitionComponent>()
            .iter()
            .next()
            .copied()
        {
            if wp.enabled {
                let cfg = WorldPartitionConfig {
                    cell_size: wp.cell_size.max(8.0),
                    load_radius: wp.load_radius.max(wp.cell_size * 0.5),
                    unload_radius: wp.unload_radius.max(wp.load_radius),
                    max_concurrent_loads: 4,
                };
                self.terrain_editor.reset_world_partition(cfg);
                self.terrain_editor.tick_world_partition(self.camera.pivot);
            }
        }

        // 4. BehaviorTreeRef & FsmRef
        if let Some(bt_ref) = self
            .scene
            .world
            .query::<&BehaviorTreeRef>()
            .iter()
            .next()
            .cloned()
        {
            if !bt_ref.path.is_empty() {
                let abs = self.assets.resolve_path(&bt_ref.path);
                if abs.exists() {
                    self.ai_editor.load_bt_ron(&abs, bt_ref.path);
                }
            }
        }
        if let Some(fsm_ref) = self
            .scene
            .world
            .query::<&FsmRef>()
            .iter()
            .next()
            .cloned()
        {
            if !fsm_ref.path.is_empty() {
                let abs = self.assets.resolve_path(&fsm_ref.path);
                if abs.exists() {
                    self.ai_editor.load_fsm_ron(&abs, fsm_ref.path);
                }
            }
        }

        // 5. UiCanvasComponent
        if let Some(ui_cmp) = self
            .scene
            .world
            .query::<&UiCanvasComponent>()
            .iter()
            .next()
            .cloned()
        {
            if !ui_cmp.asset_path.is_empty() {
                let abs = self.assets.resolve_path(&ui_cmp.asset_path);
                if abs.exists() {
                    self.ui_editor.load_ui_ron(&abs, ui_cmp.asset_path);
                }
            }
        }

        // 6. Optional NavMesh & InputMap from scanned asset database
        if let Some(entry) = self
            .assets
            .entries_of_kind(AssetKind::NavMesh)
            .first()
            .copied()
        {
            self.ai_editor
                .load_navmesh_ron(&entry.abs_path, entry.rel_path.clone());
        }
        if let Some(entry) = self
            .assets
            .entries_of_kind(AssetKind::InputMap)
            .first()
            .copied()
        {
            self.input_editor
                .load_input_ron(&entry.abs_path, entry.rel_path.clone());
        }
    }

    pub fn open_terrain_asset(&mut self, rel_path: &str) {
        let abs = self.assets.resolve_path(rel_path);
        if abs.exists()
            && self
                .terrain_editor
                .load_terrain_ron(&abs, rel_path.to_string())
        {
            self.terrain_editor.force_preview_in_viewport = true;
            self.console.info("terrain", format!("Opened '{rel_path}'"));
        }
        focus_tab(&mut self.dock_state, EditorTab::Terrain);
    }

    pub fn open_navmesh_asset(&mut self, rel_path: &str) {
        let abs = self.assets.resolve_path(rel_path);
        if abs.exists() && self.ai_editor.load_navmesh_ron(&abs, rel_path.to_string()) {
            self.show_navmesh = true;
            self.console.info("ai", format!("Opened '{rel_path}'"));
        }
        self.ai_editor.mode = crate::ai_panel::AiPanelMode::NavMesh;
        focus_tab(&mut self.dock_state, EditorTab::BehaviorTree);
    }

    pub fn open_bt_asset(&mut self, rel_path: &str) {
        let abs = self.assets.resolve_path(rel_path);
        if abs.exists() && self.ai_editor.load_bt_ron(&abs, rel_path.to_string()) {
            self.console.info("ai", format!("Opened '{rel_path}'"));
        }
        self.ai_editor.mode = crate::ai_panel::AiPanelMode::BehaviorTree;
        focus_tab(&mut self.dock_state, EditorTab::BehaviorTree);
    }

    pub fn open_fsm_asset(&mut self, rel_path: &str) {
        let abs = self.assets.resolve_path(rel_path);
        if abs.exists() && self.ai_editor.load_fsm_ron(&abs, rel_path.to_string()) {
            self.console.info("ai", format!("Opened '{rel_path}'"));
        }
        self.ai_editor.mode = crate::ai_panel::AiPanelMode::Fsm;
        focus_tab(&mut self.dock_state, EditorTab::BehaviorTree);
    }

    pub fn open_ui_asset(&mut self, rel_path: &str) {
        let abs = self.assets.resolve_path(rel_path);
        if abs.exists() && self.ui_editor.load_ui_ron(&abs, rel_path.to_string()) {
            self.show_ui_overlay = true;
            self.console.info("ui", format!("Opened '{rel_path}'"));
        }
        focus_tab(&mut self.dock_state, EditorTab::UiDesigner);
    }

    pub fn open_input_asset(&mut self, rel_path: &str) {
        let abs = self.assets.resolve_path(rel_path);
        if abs.exists() && self.input_editor.load_input_ron(&abs, rel_path.to_string()) {
            self.console.info("input", format!("Opened '{rel_path}'"));
        }
        focus_tab(&mut self.dock_state, EditorTab::InputMap);
    }

    // Scene actions
    pub fn new_scene(&mut self) {
        self.pie_stop();
        let before = SceneSnapshot::capture(&self.scene);
        let mut s = Scene::new("Untitled Scene");
        let cam = s.spawn_entity("MainCamera");
        if let Ok(mut tf) = s.world.get::<&mut Transform>(cam) {
            let vc = ViewportCamera::from_look_at(Vec3::new(0.0, 4.0, 10.0), Vec3::ZERO, Vec3::Y, 50.0);
            tf.position = vc.position;
            tf.rotation = vc.rotation;
        }
        let _ = s.world.insert_one(cam, CameraComponent::default());
        let sun = s.spawn_entity("DirectionalSun");
        if let Ok(mut tf) = s.world.get::<&mut Transform>(sun) {
            tf.set_euler_degrees(Vec3::new(-45.0, 35.0, 0.0));
        }
        let _ = s.world.insert_one(sun, LightComponent::default());
        s.propagate_transforms();
        let after = SceneSnapshot::capture(&s);
        self.history.push(EditorCommand::Snapshot {
            label: "New Scene".to_string(),
            before,
            after,
        });
        self.scene = s;
        self.scene_path = None;
        self.selected_entity = None;
        self.mode_2d = false;
        self.show_ui_overlay = false;
        self.show_navmesh = false;
        self.terrain_editor.force_preview_in_viewport = false;
        self.camera = ViewportCameraState::hero_3d();
        self.reset_m2_scene_caches();
        self.console.info("scene", "Created new empty scene");
        self.set_toast("New scene created");
    }

    pub fn load_demo_3d(&mut self) {
        self.pie_stop();
        let p = PathBuf::from("examples/showcase/assets/scenes/demo_3d.aether.ron");
        let (scene, selected, loaded_path) = if p.exists() {
            match load_scene_ron(&p) {
                Ok(mut s) => {
                    s.propagate_transforms();
                    let sel = pick_default_selected(&s);
                    (s, sel, Some(p))
                }
                Err(_) => {
                    let (s, sel) = build_default_3d_scene();
                    (s, sel, None)
                }
            }
        } else {
            let (s, sel) = build_default_3d_scene();
            (s, sel, None)
        };
        self.scene = scene;
        self.scene_path = loaded_path;
        self.selected_entity = selected;
        self.mode_2d = false;
        self.show_grid = true;
        self.show_ui_overlay = false;
        self.terrain_editor.force_preview_in_viewport = false;
        self.camera = ViewportCameraState::hero_3d();
        self.history.clear();
        self.reset_m2_scene_caches();
        self.console.info("scene", "Loaded 3D PBR showcase scene");
        self.set_toast("Loaded 3D Demo");
    }

    pub fn load_demo_2d(&mut self) {
        self.pie_stop();
        let p = PathBuf::from("examples/showcase/assets/scenes/demo_2d.aether.ron");
        let (scene, selected, loaded_path) = if p.exists() {
            match load_scene_ron(&p) {
                Ok(mut s) => {
                    s.propagate_transforms();
                    let sel = pick_default_selected(&s);
                    (s, sel, Some(p))
                }
                Err(_) => {
                    let (s, sel) = build_default_2d_scene();
                    (s, sel, None)
                }
            }
        } else {
            let (s, sel) = build_default_2d_scene();
            (s, sel, None)
        };
        self.scene = scene;
        self.scene_path = loaded_path;
        self.selected_entity = selected;
        self.mode_2d = true;
        self.show_grid = false;
        self.show_ui_overlay = false;
        self.terrain_editor.force_preview_in_viewport = false;
        self.camera = ViewportCameraState::default_2d();
        self.history.clear();
        self.reset_m2_scene_caches();
        self.console.info("scene", "Loaded 2D sprite showcase scene");
        self.set_toast("Loaded 2D Demo");
    }

    pub fn load_demo_world(&mut self) {
        let p = PathBuf::from("examples/showcase/assets/scenes/demo_world.aether.ron");
        if p.exists() {
            self.load_scene_file(&p);
        } else {
            self.terrain_editor.reset_valley();
            self.terrain_editor.force_preview_in_viewport = true;
            self.show_ui_overlay = true;
            self.show_grid = false;
            self.console
                .warn("scene", "demo_world.aether.ron not found — loaded Highland Valley preset");
            self.set_toast("Loaded Highland Valley preset");
        }
    }

    /// Loads one of the 4 built-in Genre Starter Kits (`aether-templates`) into the studio.
    pub fn load_starter_template(&mut self, template: StarterTemplate) {
        self.pie_stop();

        let mut scene = build_template_scene(template);
        scene.propagate_transforms();
        let is_2d = template.is_2d();

        let camera = if is_2d {
            let mut cam = ViewportCameraState::default_2d();
            if let Some((_e, gt, cam_cmp)) = scene.primary_camera() {
                let (_, _, pos) = gt.0.to_scale_rotation_translation();
                cam.ortho_center = pos.truncate();
                if let CameraProjection::Orthographic { size } = cam_cmp.projection {
                    cam.ortho_size = size;
                }
                cam.near = cam_cmp.near;
                cam.far = cam_cmp.far.max(100.0);
            }
            cam.mode_2d = true;
            cam
        } else {
            ViewportCameraState::from_scene_camera(&scene)
                .unwrap_or_else(ViewportCameraState::hero_3d)
        };

        let ui_doc = build_template_ui_document(template);
        self.ui_editor.selected_node = Some(ui_doc.root);
        self.ui_editor.doc = ui_doc;
        self.ui_editor.path = format!("ui/{}_hud.ui.ron", template.id());
        self.ui_editor.dirty = false;
        self.ui_editor.status_msg = format!("Loaded {} HUD", template.title());

        self.input_editor.map = build_template_input_map(template);
        self.input_editor.path = format!("input/{}_controls.input.ron", template.id());
        self.input_editor.rebinding = None;
        self.input_editor.dirty = false;
        self.input_editor.status_msg = format!("Loaded {} controls", template.title());

        self.scene = scene;
        self.scene_path = None;
        self.selected_entity = None;
        self.gizmo_drag = None;
        self.gizmo_hovered_axis = None;
        self.transform_edit_snapshot = None;
        self.camera = camera;
        self.mode_2d = is_2d;
        self.show_grid = !is_2d;
        self.show_ui_overlay = true;
        self.show_navmesh = false;
        self.override_fog_density = false;
        self.preview_virtual_camera = false;
        self.terrain_editor.force_preview_in_viewport = false;
        self.history.clear();
        self.reset_m2_scene_caches();

        let msg = format!("Loaded Starter Kit: {}", template.title());
        self.extensions_editor.last_status = msg.clone();
        self.extensions_editor.last_error = None;
        self.console.info("templates", msg.clone());
        self.set_toast(msg);
    }

    pub fn load_scene_file(&mut self, path: &Path) {
        self.pie_stop();
        match load_scene_ron(path) {
            Ok(mut s) => {
                s.propagate_transforms();
                let is_2d = detect_scene_2d(&s);
                let has_terrain = scene_has_terrain(&s);
                let has_ui = scene_has_ui_canvas(&s);
                self.selected_entity = pick_default_selected(&s);
                self.camera = if is_2d {
                    ViewportCameraState::default_2d()
                } else if has_terrain {
                    ViewportCameraState::from_scene_camera(&s)
                        .unwrap_or_else(ViewportCameraState::hero_3d)
                } else {
                    ViewportCameraState::hero_3d()
                };
                self.scene = s;
                self.scene_path = Some(path.to_path_buf());
                self.mode_2d = is_2d;
                self.show_grid = !is_2d && !has_terrain;
                self.show_ui_overlay = has_ui || has_terrain;
                self.terrain_editor.force_preview_in_viewport = false;
                self.history.clear();
                self.reset_m2_scene_caches();
                self.sync_m4_from_scene();
                self.console.info("scene", format!("Opened '{}'", path.display()));
                self.set_toast(format!("Opened {}", path.file_name().unwrap_or_default().to_string_lossy()));
            }
            Err(err) => {
                self.console.error("scene", format!("Failed to open '{}': {err}", path.display()));
            }
        }
    }

    pub fn save_scene(&mut self) {
        let target = self.scene_path.clone().unwrap_or_else(|| {
            let slug = self.scene.name.to_lowercase().replace(' ', "_");
            self.assets_root.join("scenes").join(format!("{slug}.aether.ron"))
        });
        match save_scene_ron(&self.scene, &target) {
            Ok(()) => {
                self.scene_path = Some(target.clone());
                let _ = self.assets.scan();
                self.console.info("scene", format!("Saved scene to '{}'", target.display()));
                self.set_toast(format!("Saved {}", target.file_name().unwrap_or_default().to_string_lossy()));
            }
            Err(err) => {
                self.console.error("scene", format!("Save failed: {err}"));
            }
        }
    }

    pub fn undo(&mut self) {
        if let Some(label) = self.history.undo(&mut self.scene) {
            if let Some(sel) = self.selected_entity {
                if !self.scene.is_alive(sel) {
                    self.selected_entity = None;
                }
            }
            self.console.info("edit", format!("Undo: {label}"));
            self.set_toast(format!("Undo: {label}"));
        }
    }

    pub fn redo(&mut self) {
        if let Some(label) = self.history.redo(&mut self.scene) {
            if let Some(sel) = self.selected_entity {
                if !self.scene.is_alive(sel) {
                    self.selected_entity = None;
                }
            }
            self.console.info("edit", format!("Redo: {label}"));
            self.set_toast(format!("Redo: {label}"));
        }
    }

    pub fn apply_layout_preset(&mut self, preset: LayoutPreset) {
        self.current_preset = preset;
        self.dock_state = preset.build();
        if preset == LayoutPreset::Mode2D {
            self.mode_2d = true;
            self.camera.mode_2d = true;
            self.show_grid = false;
        }
        self.set_toast(format!("Layout: {}", preset.label()));
    }

    /// Broadcasts a local Co-Dev edit operation when connected to a Co-Dev session.
    pub fn broadcast_codev_op(&mut self, op: CoDevOp) {
        if self.net_editor.codev.role() != CoDevRole::Offline {
            let _ = self.net_editor.codev.apply_local_op(&mut self.scene, op);
        }
    }

    pub fn spawn_primitive(&mut self, kind: PrimitiveKind) -> Entity {
        let before = SceneSnapshot::capture(&self.scene);
        let name = format!("{kind:?}");
        let e = self.scene.spawn_entity(name.clone());
        let pos = self.camera.pivot + Vec3::new(0.0, 0.5, 0.0);
        if let Ok(mut tf) = self.scene.world.get::<&mut Transform>(e) {
            tf.position = pos;
        }
        let _ = self.scene.world.insert_one(
            e,
            MeshRenderer {
                mesh: MeshSource::Primitive(kind),
                material: MaterialData {
                    base_color: [0.45, 0.72, 0.96, 1.0],
                    metallic: 0.25,
                    roughness: 0.4,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );
        self.scene.propagate_transforms();
        if let Some(guid) = self.scene.guid_of(e) {
            self.broadcast_codev_op(CoDevOp::SpawnEntity {
                guid,
                name,
                position: pos,
                primitive_name: format!("{kind:?}"),
            });
        }
        let after = SceneSnapshot::capture(&self.scene);
        self.history.push(EditorCommand::Snapshot {
            label: format!("Add {kind:?}"),
            before,
            after,
        });
        self.selected_entity = Some(e);
        e
    }

    pub fn spawn_light(&mut self, kind: LightKind, name: &str) -> Entity {
        let before = SceneSnapshot::capture(&self.scene);
        let e = self.scene.spawn_entity(name);
        if let Ok(mut tf) = self.scene.world.get::<&mut Transform>(e) {
            tf.position = Vec3::new(0.0, 4.0, 2.0);
            if matches!(kind, LightKind::Directional | LightKind::Spot { .. }) {
                tf.set_euler_degrees(Vec3::new(-45.0, 35.0, 0.0));
            }
        }
        let _ = self.scene.world.insert_one(
            e,
            LightComponent {
                kind,
                color: [1.0, 0.97, 0.90],
                intensity: match kind {
                    LightKind::Directional => 2.8,
                    LightKind::Point { .. } => 10.0,
                    LightKind::Spot { .. } => 12.0,
                },
                cast_shadows: matches!(kind, LightKind::Directional),
            },
        );
        self.scene.propagate_transforms();
        let after = SceneSnapshot::capture(&self.scene);
        self.history.push(EditorCommand::Snapshot {
            label: format!("Add {name}"),
            before,
            after,
        });
        self.selected_entity = Some(e);
        e
    }

    pub fn spawn_camera(&mut self) -> Entity {
        let before = SceneSnapshot::capture(&self.scene);
        let e = self.scene.spawn_entity("Camera");
        if let Ok(mut tf) = self.scene.world.get::<&mut Transform>(e) {
            let vc = self.camera.to_viewport_camera();
            tf.position = vc.position;
            tf.rotation = vc.rotation;
        }
        let _ = self.scene.world.insert_one(
            e,
            CameraComponent {
                projection: if self.mode_2d {
                    CameraProjection::Orthographic { size: 10.0 }
                } else {
                    CameraProjection::Perspective { fov_y_deg: 50.0 }
                },
                is_primary: false,
                ..Default::default()
            },
        );
        self.scene.propagate_transforms();
        let after = SceneSnapshot::capture(&self.scene);
        self.history.push(EditorCommand::Snapshot {
            label: "Add Camera".to_string(),
            before,
            after,
        });
        self.selected_entity = Some(e);
        e
    }

    pub fn spawn_sprite_entity(&mut self) -> Entity {
        let before = SceneSnapshot::capture(&self.scene);
        let e = self.scene.spawn_entity("Sprite2D");
        let _ = self.scene.world.insert_one(
            e,
            Sprite2D {
                color: [0.32, 0.80, 0.98, 1.0],
                size: Vec2::splat(1.2),
                ..Default::default()
            },
        );
        self.scene.propagate_transforms();
        let after = SceneSnapshot::capture(&self.scene);
        self.history.push(EditorCommand::Snapshot {
            label: "Add Sprite2D".to_string(),
            before,
            after,
        });
        self.selected_entity = Some(e);
        e
    }

    pub fn spawn_empty(&mut self) -> Entity {
        let before = SceneSnapshot::capture(&self.scene);
        let e = self.scene.spawn_entity("Node");
        let after = SceneSnapshot::capture(&self.scene);
        self.history.push(EditorCommand::Snapshot {
            label: "Add Empty Node".to_string(),
            before,
            after,
        });
        self.selected_entity = Some(e);
        e
    }

    pub fn spawn_tilemap_entity(&mut self) -> Entity {
        let before = SceneSnapshot::capture(&self.scene);
        let e = self.scene.spawn_entity("Tilemap2D");
        let _ = self.scene.world.insert_one(e, Tilemap2D::new(24, 12, 0.75));
        self.scene.propagate_transforms();
        let after = SceneSnapshot::capture(&self.scene);
        self.history.push(EditorCommand::Snapshot {
            label: "Add Tilemap2D".to_string(),
            before,
            after,
        });
        self.selected_entity = Some(e);
        self.set_toast("Created 24×12 Tilemap2D");
        e
    }

    pub fn spawn_light2d_entity(&mut self) -> Entity {
        let before = SceneSnapshot::capture(&self.scene);
        let e = self.scene.spawn_entity("Light2D");
        let _ = self.scene.world.insert_one(e, Light2D::default());
        self.scene.propagate_transforms();
        let after = SceneSnapshot::capture(&self.scene);
        self.history.push(EditorCommand::Snapshot {
            label: "Add Light2D".to_string(),
            before,
            after,
        });
        self.selected_entity = Some(e);
        self.set_toast("Created Light2D");
        e
    }

    pub fn spawn_skinned_biped(&mut self) -> Entity {
        let before = SceneSnapshot::capture(&self.scene);
        let e = self.scene.spawn_entity("RiggedBiped");
        if let Ok(mut tf) = self.scene.world.get::<&mut Transform>(e) {
            tf.position = self.camera.pivot;
        }
        let _ = self.scene.world.insert_one(
            e,
            MeshRenderer {
                mesh: MeshSource::Asset(aether_assets::BUILTIN_RIGGED_BIPED.to_string()),
                material: MaterialData {
                    base_color: [0.85, 0.90, 0.96, 1.0],
                    metallic: 0.78,
                    roughness: 0.24,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );
        let _ = self.scene.world.insert_one(
            e,
            SkinnedMesh {
                skeleton_asset: aether_assets::BUILTIN_RIGGED_BIPED.to_string(),
                active_clip: Some("Wave".to_string()),
                playing: true,
                speed: 1.0,
                ..Default::default()
            },
        );
        self.scene.propagate_transforms();
        let after = SceneSnapshot::capture(&self.scene);
        self.history.push(EditorCommand::Snapshot {
            label: "Add Rigged Biped".to_string(),
            before,
            after,
        });
        self.selected_entity = Some(e);
        self.set_toast("Spawned Rigged Biped");
        e
    }

    pub fn spawn_post_process_volume(&mut self) -> Entity {
        let before = SceneSnapshot::capture(&self.scene);
        let e = self.scene.spawn_entity("PostProcessVolume");
        let _ = self.scene.world.insert_one(e, PostProcessVolume::default());
        self.scene.propagate_transforms();
        let after = SceneSnapshot::capture(&self.scene);
        self.history.push(EditorCommand::Snapshot {
            label: "Add Post-Process Volume".to_string(),
            before,
            after,
        });
        self.selected_entity = Some(e);
        self.set_toast("Created Post-Process Volume");
        e
    }

    pub fn spawn_virtual_camera(&mut self) -> Entity {
        let before = SceneSnapshot::capture(&self.scene);
        let e = self.scene.spawn_entity("VirtualCamera");
        if let Ok(mut tf) = self.scene.world.get::<&mut Transform>(e) {
            let vc = self.camera.to_viewport_camera();
            tf.position = vc.position;
            tf.rotation = vc.rotation;
        }
        let _ = self.scene.world.insert_one(e, VirtualCamera::default());
        self.scene.propagate_transforms();
        let after = SceneSnapshot::capture(&self.scene);
        self.history.push(EditorCommand::Snapshot {
            label: "Add Virtual Camera".to_string(),
            before,
            after,
        });
        self.selected_entity = Some(e);
        self.set_toast("Created Virtual Camera");
        e
    }

    pub fn spawn_fx_emitter(&mut self) -> Entity {
        let before = SceneSnapshot::capture(&self.scene);
        let e = self.scene.spawn_entity("FxEmitter");
        if let Ok(mut tf) = self.scene.world.get::<&mut Transform>(e) {
            tf.position = self.camera.pivot + Vec3::new(0.0, 0.75, 0.0);
        }
        let _ = self.scene.world.insert_one(
            e,
            ParticleEmitterComponent {
                asset_path: self.fx_editor.path.clone(),
                playing: true,
                seed: 1,
                intensity_scale: 1.0,
                preset_fallback: Some(self.fx_editor.selected_preset.slug().to_string()),
            },
        );
        self.scene.propagate_transforms();
        let after = SceneSnapshot::capture(&self.scene);
        self.history.push(EditorCommand::Snapshot {
            label: "Add FX Emitter".to_string(),
            before,
            after,
        });
        self.queue_current_fx_system();
        self.selected_entity = Some(e);
        self.set_toast("Created FX Emitter");
        e
    }

    pub fn spawn_wasm_beacon(&mut self) -> Entity {
        let key = "scripts/orbital_beacon.wat".to_string();
        if !self.wasm.has_module(&key) {
            let _ = self
                .wasm
                .load_bytes(key.clone(), demo_orbital_beacon_wat().as_bytes());
        }
        let before = SceneSnapshot::capture(&self.scene);
        let e = self.scene.spawn_entity("WasmOrbitalBeacon");
        if let Ok(mut tf) = self.scene.world.get::<&mut Transform>(e) {
            tf.position = Vec3::new(6.0, 5.5, -4.0);
            tf.scale = Vec3::splat(0.65);
        }
        let _ = self.scene.world.insert_one(
            e,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Sphere),
                material: MaterialData {
                    base_color: [0.35, 0.85, 1.0, 1.0],
                    metallic: 0.2,
                    roughness: 0.25,
                    emissive: [0.15, 0.75, 1.0],
                    emissive_strength: 2.5,
                    ..Default::default()
                },
                cast_shadows: false,
                visible: true,
                use_meshlets: false,
            },
        );
        let _ = self.scene.world.insert_one(
            e,
            WasmScriptRef {
                path: key,
                enabled: true,
                fuel_budget: self.plugins_editor.wasm_fuel_budget,
            },
        );
        self.scene.propagate_transforms();
        let after = SceneSnapshot::capture(&self.scene);
        self.history.push(EditorCommand::Snapshot {
            label: "Add WASM Beacon".to_string(),
            before,
            after,
        });
        self.selected_entity = Some(e);
        self.set_toast("Created WASM Orbital Beacon");
        e
    }

    pub fn duplicate_entity(&mut self, entity: Entity) {
        if !self.scene.is_alive(entity) {
            return;
        }
        let before = SceneSnapshot::capture(&self.scene);
        match self.scene.duplicate_subtree(entity) {
            Ok(new_e) => {
                if let Ok(mut tf) = self.scene.world.get::<&mut Transform>(new_e) {
                    tf.position.x += 1.0;
                }
                self.scene.propagate_transforms();
                if let Some(guid) = self.scene.guid_of(new_e) {
                    let name = self.entity_name(new_e);
                    let pos = self
                        .scene
                        .world
                        .get::<&Transform>(new_e)
                        .map(|t| t.position)
                        .unwrap_or(Vec3::ZERO);
                    let primitive_name = self
                        .scene
                        .world
                        .get::<&MeshRenderer>(new_e)
                        .map(|mr| match &mr.mesh {
                            MeshSource::Primitive(p) => format!("{p:?}"),
                            MeshSource::Asset(_) => "Cube".to_string(),
                        })
                        .unwrap_or_else(|_| "Cube".to_string());
                    self.broadcast_codev_op(CoDevOp::SpawnEntity {
                        guid,
                        name,
                        position: pos,
                        primitive_name,
                    });
                }
                let after = SceneSnapshot::capture(&self.scene);
                self.history.push(EditorCommand::Snapshot {
                    label: "Duplicate Entity".to_string(),
                    before,
                    after,
                });
                self.selected_entity = Some(new_e);
                self.set_toast("Duplicated entity");
            }
            Err(err) => {
                self.console.error("scene", format!("Duplicate failed: {err}"));
            }
        }
    }

    pub fn delete_entity(&mut self, entity: Entity) {
        if !self.scene.is_alive(entity) {
            return;
        }
        let del_guid = self.scene.guid_of(entity);
        if let Some(guid) = del_guid {
            if self.net_editor.codev.is_locked_by_other(guid) {
                self.set_toast("Entity is soft-locked by another Co-Dev peer");
                return;
            }
        }
        let before = SceneSnapshot::capture(&self.scene);
        self.scene.despawn_recursive(entity);
        self.scene.propagate_transforms();
        if let Some(guid) = del_guid {
            self.broadcast_codev_op(CoDevOp::DeleteEntity { guid });
        }
        let after = SceneSnapshot::capture(&self.scene);
        self.history.push(EditorCommand::Snapshot {
            label: "Delete Entity".to_string(),
            before,
            after,
        });
        if self.selected_entity == Some(entity) {
            self.selected_entity = None;
        }
        self.set_toast("Deleted entity");
    }

    pub fn save_entity_as_prefab(&mut self, entity: Entity) {
        let name = self.entity_name(entity);
        let slug = name.to_lowercase().replace(' ', "_");
        match PrefabData::from_subtree(&self.scene, entity, &name) {
            Ok(prefab) => {
                let path = self
                    .assets_root
                    .join("prefabs")
                    .join(format!("{slug}.prefab.ron"));
                match save_prefab_ron(&prefab, &path) {
                    Ok(()) => {
                        let _ = self.assets.scan();
                        self.console.info("prefab", format!("Saved prefab '{}'", path.display()));
                        self.set_toast(format!("Saved prefab {slug}"));
                    }
                    Err(err) => {
                        self.console.error("prefab", format!("Failed saving prefab: {err}"));
                    }
                }
            }
            Err(err) => {
                self.console.error("prefab", format!("Failed building prefab: {err}"));
            }
        }
    }

    pub fn spawn_prefab_asset(&mut self, rel_path: &str) {
        let abs = self.assets.resolve_path(rel_path);
        match load_prefab_ron(&abs) {
            Ok(prefab) => {
                let before = SceneSnapshot::capture(&self.scene);
                match instantiate_prefab(&mut self.scene, &prefab, &HashMap::new()) {
                    Ok(e) => {
                        self.scene.propagate_transforms();
                        let after = SceneSnapshot::capture(&self.scene);
                        self.history.push(EditorCommand::Snapshot {
                            label: format!("Spawn {rel_path}"),
                            before,
                            after,
                        });
                        self.selected_entity = Some(e);
                        self.set_toast(format!("Spawned {}", prefab.name));
                    }
                    Err(err) => self.console.error("prefab", format!("Instantiate failed: {err}")),
                }
            }
            Err(err) => self.console.error("prefab", format!("Load failed: {err}")),
        }
    }

    pub fn spawn_mesh_asset(&mut self, rel_path: &str) {
        let before = SceneSnapshot::capture(&self.scene);
        let name = Path::new(rel_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Mesh")
            .to_string();
        let e = self.scene.spawn_entity(name);
        let _ = self.scene.world.insert_one(
            e,
            MeshRenderer {
                mesh: MeshSource::Asset(rel_path.to_string()),
                material: MaterialData::default(),
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );
        self.scene.propagate_transforms();
        let after = SceneSnapshot::capture(&self.scene);
        self.history.push(EditorCommand::Snapshot {
            label: format!("Spawn Mesh {rel_path}"),
            before,
            after,
        });
        self.selected_entity = Some(e);
    }

    pub fn entity_name(&self, entity: Entity) -> String {
        self.scene
            .world
            .get::<&Name>(entity)
            .map(|n| n.0.clone())
            .unwrap_or_else(|_| format!("Entity {:?}", entity.id()))
    }

    pub fn selected_world_pose(&self) -> Option<(EntityGuid, Transform, Vec3, Quat)> {
        let e = self.selected_entity?;
        if !self.scene.is_alive(e) {
            return None;
        }
        let guid = self.scene.guid_of(e)?;
        let tf = self.scene.world.get::<&Transform>(e).map(|t| *t).ok()?;
        let gt = self
            .scene
            .world
            .get::<&GlobalTransform>(e)
            .map(|g| *g)
            .unwrap_or_default();
        let (_, wrot, wpos) = gt.0.to_scale_rotation_translation();
        let rot = if wrot.length_squared() > 1e-8 {
            wrot.normalize()
        } else {
            Quat::IDENTITY
        };
        Some((guid, tf, wpos, rot))
    }

    pub fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }

        // Sync engine InputState for scripts/blueprints during PIE.
        sync_input_from_egui(ctx, &mut self.input);

        let (ctrl, q, w, e, r, f, del, s, z, y, d, f1, f5) = ctx.input(|i| {
            let ctrl = i.modifiers.command || i.modifiers.ctrl;
            (
                ctrl,
                i.key_pressed(egui::Key::Q),
                i.key_pressed(egui::Key::W),
                i.key_pressed(egui::Key::E),
                i.key_pressed(egui::Key::R),
                i.key_pressed(egui::Key::F),
                i.key_pressed(egui::Key::Delete),
                i.key_pressed(egui::Key::S),
                i.key_pressed(egui::Key::Z),
                i.key_pressed(egui::Key::Y),
                i.key_pressed(egui::Key::D),
                i.key_pressed(egui::Key::F1),
                i.key_pressed(egui::Key::F5),
            )
        });

        // Allow WASD fly while RMB is held without hijacking tool switches.
        let rmb_held = ctx.input(|i| i.pointer.secondary_down());

        if f1 {
            self.show_quick_guide = !self.show_quick_guide;
            return;
        }

        if f5 {
            if self.play_state == PlayState::Editing {
                self.pie_play();
            } else {
                self.pie_stop();
            }
            return;
        }

        if ctrl {
            if s {
                self.save_scene();
            } else if z {
                self.undo();
            } else if y {
                self.redo();
            } else if d {
                if let Some(sel) = self.selected_entity {
                    self.duplicate_entity(sel);
                }
            }
            return;
        }

        if !rmb_held {
            if q {
                self.gizmo_tool = GizmoTool::Select;
            } else if w {
                self.gizmo_tool = GizmoTool::Move;
            } else if e {
                self.gizmo_tool = GizmoTool::Rotate;
            } else if r {
                self.gizmo_tool = GizmoTool::Scale;
            } else if f {
                if let Some((_, _, pos, _)) = self.selected_world_pose() {
                    self.camera.focus_on(pos, 1.5);
                }
            } else if del {
                if let Some(sel) = self.selected_entity {
                    self.delete_entity(sel);
                }
            }
        }
    }
}

fn infer_assets_root(scene_path: Option<&Path>) -> PathBuf {
    if let Some(path) = scene_path {
        if let Some(scenes_dir) = path.parent() {
            if scenes_dir.file_name().and_then(|s| s.to_str()) == Some("scenes") {
                if let Some(root) = scenes_dir.parent() {
                    return root.to_path_buf();
                }
            }
        }
    }
    let default = PathBuf::from("examples/showcase/assets");
    if default.exists() {
        default
    } else {
        PathBuf::from("assets")
    }
}

fn scene_has_terrain(scene: &Scene) -> bool {
    scene.world.query::<&TerrainComponent>().iter().next().is_some()
}

fn scene_has_ui_canvas(scene: &Scene) -> bool {
    scene.world.query::<&UiCanvasComponent>().iter().next().is_some()
}

fn detect_scene_2d(scene: &Scene) -> bool {
    if let Some((_, _, cam)) = scene.primary_camera() {
        if matches!(cam.projection, CameraProjection::Orthographic { .. }) {
            return true;
        }
    }
    let has_sprite = scene.world.query::<&Sprite2D>().iter().next().is_some();
    let has_tilemap = scene.world.query::<&Tilemap2D>().iter().next().is_some();
    let has_mesh = scene.world.query::<&MeshRenderer>().iter().next().is_some();
    (has_sprite || has_tilemap) && !has_mesh
}

fn pick_default_selected(scene: &Scene) -> Option<Entity> {
    if let Some(e) = scene.find_by_name("CrystalMonolith") {
        return Some(e);
    }
    scene
        .world
        .query::<(Entity, &Tag, &MeshRenderer)>()
        .iter()
        .find(|(_, tag, _)| tag.0 == "hero")
        .map(|(e, _, _)| e)
        .or_else(|| {
            scene
                .world
                .query::<(Entity, &MeshRenderer)>()
                .iter()
                .find(|(e, _)| {
                    scene
                        .world
                        .get::<&Name>(*e)
                        .map(|n| !n.0.to_lowercase().contains("ground") && !n.0.to_lowercase().contains("floor"))
                        .unwrap_or(true)
                })
                .map(|(e, _)| e)
        })
        .or_else(|| {
            scene
                .world
                .query::<(Entity, &Sprite2D)>()
                .iter()
                .find(|(e, _)| {
                    scene
                        .world
                        .get::<&Name>(*e)
                        .map(|n| n.0.to_lowercase().contains("hero"))
                        .unwrap_or(false)
                })
                .map(|(e, _)| e)
        })
        .or_else(|| scene.roots().first().copied())
}

fn sync_input_from_egui(ctx: &egui::Context, input: &mut InputState) {
    input.begin_frame();
    ctx.input(|i| {
        let keys = [
            (egui::Key::W, KeyCode::W),
            (egui::Key::A, KeyCode::A),
            (egui::Key::S, KeyCode::S),
            (egui::Key::D, KeyCode::D),
            (egui::Key::Space, KeyCode::Space),
            (egui::Key::ArrowUp, KeyCode::Up),
            (egui::Key::ArrowDown, KeyCode::Down),
            (egui::Key::ArrowLeft, KeyCode::Left),
            (egui::Key::ArrowRight, KeyCode::Right),
        ];
        for (ek, ak) in keys {
            input.set_key(ak, i.key_down(ek));
        }
    });
}

fn init_sequencer_for_scene(scene: &Scene, assets: &AssetServer) -> SequencerEditorState {
    if let Some((_, sp)) = scene.world.query::<(Entity, &SequencePlayerRef)>().iter().next() {
        if !sp.path.is_empty() {
            let abs = assets.resolve_path(&sp.path);
            if abs.exists() {
                if let Ok(seq) = SequenceAsset::load_ron(&abs) {
                    let first_track = seq.tracks.first().map(|t| t.id);
                    return SequencerEditorState {
                        asset: seq,
                        player: aether_animation::SequencePlayer::new(),
                        path: sp.path.clone(),
                        selected_track: first_track,
                        selected_key: first_track.map(|id| (id, 0)),
                        add_track_property: aether_animation::TrackProperty::Position,
                        dragging_key: None,
                        dirty: false,
                    };
                }
            }
        }
    }
    SequencerEditorState::for_scene(scene)
}

fn sample_clip_or_rest(
    clips: &[AnimationClip],
    clip_name: Option<&str>,
    time: f32,
    skeleton: &aether_animation::Skeleton,
) -> Vec<aether_animation::JointPose> {
    let selected = clip_name
        .and_then(|name| clips.iter().find(|c| c.name == name))
        .or_else(|| clips.first());
    match selected {
        Some(clip) => clip.sample_poses(time, skeleton),
        None => skeleton.rest_poses(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_scene_camera_sync_matches_primary_camera_pose() {
        let mut scene = Scene::new("WorldTest");
        let terrain_e = scene.spawn_entity("Terrain");
        let _ = scene.world.insert_one(terrain_e, TerrainComponent::default());

        let cam_e = scene.spawn_entity("WorldCam");
        let eye = Vec3::new(0.0, 14.5, 34.0);
        let look = Vec3::new(0.0, 3.0, -4.0);
        let vc = ViewportCamera::from_look_at(eye, look, Vec3::Y, 54.0);
        if let Ok(mut tf) = scene.world.get::<&mut Transform>(cam_e) {
            tf.position = vc.position;
            tf.rotation = vc.rotation;
        }
        let _ = scene.world.insert_one(
            cam_e,
            CameraComponent {
                projection: CameraProjection::Perspective { fov_y_deg: 54.0 },
                is_primary: true,
                ..Default::default()
            },
        );
        scene.propagate_transforms();

        assert!(scene_has_terrain(&scene));
        let synced = ViewportCameraState::from_scene_camera(&scene).expect("primary camera synced");
        assert!(synced.position_3d().distance(eye) < 1e-2);
        assert!((synced.fov_y_deg - 54.0).abs() < 1e-3);
        let fwd_expected = (look - eye).normalize();
        let fwd_actual = synced.to_viewport_camera().forward();
        assert!(fwd_actual.dot(fwd_expected) > 0.999);
    }
}
