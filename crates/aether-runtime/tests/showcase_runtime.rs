use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use aether_animation::{
    AnimStateMachine, InterpMode, Keyframe, KeyframeValue, SequenceAsset, TrackProperty,
};
use aether_core::{FieldValue, LogLevel};
use aether_fx::FxSystemAsset;
use aether_material::{compile_material_graph, MaterialGraph};
use aether_render::{GpuContext, RenderPath, ShadingMode, ViewportRenderer};
use aether_runtime::{
    detect_2d_mode, infer_assets_root, write_showcase_assets, GameRunner, RunnerConfig,
};
use aether_scene::{
    compute_prefab_diff, instantiate_prefab, load_prefab_ron, load_scene_ron, save_scene_ron,
    Active, BlueprintRef, BodyType, CameraComponent, CameraProjection, Collider3DDesc,
    Collider3DShape, Light2D, Light2DKind, LightComponent, MaterialData, MeshRenderer,
    MeshSource, PrimitiveKind, RigidBody3DDesc, Scene, SequencePlayerRef, SkinnedMesh, Sprite2D,
    Tilemap2D, Transform, VirtualCamera,
};
use aether_scripting::{compile_blueprint, BlueprintGraph, BpNodeKind, RhaiScriptRuntime};
use glam::{Mat4, Quat, Vec2, Vec3};
use uuid::Uuid;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let path = std::env::temp_dir().join(format!("{prefix}_{}", Uuid::new_v4()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn showcase_assets_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/showcase/assets")
}

#[test]
fn infer_assets_root_handles_canonical_and_fallback_paths() {
    let inferred = infer_assets_root(std::path::Path::new(
        "/game/examples/showcase/assets/scenes/demo_3d.aether.ron",
    ));
    assert_eq!(inferred, PathBuf::from("/game/examples/showcase/assets"));

    let fallback = infer_assets_root(std::path::Path::new("/tmp/custom_scene.aether.ron"));
    assert_eq!(fallback, PathBuf::from("examples/showcase/assets"));
}

#[test]
fn detect_2d_mode_handles_sprites_tilemaps_and_3d_meshes() {
    let mut scene = Scene::new("sprites_only");
    let e = scene.spawn_entity("Hero");
    let _ = scene.world.insert_one(
        e,
        Sprite2D {
            color: [1.0, 0.5, 0.2, 1.0],
            size: Vec2::new(2.0, 2.0),
            ..Default::default()
        },
    );
    assert!(detect_2d_mode(&scene));

    let _ = scene.world.insert_one(e, Active(false));
    assert!(!detect_2d_mode(&scene));

    // Active Tilemap2D alone enables 2D mode.
    let mut tile_scene = Scene::new("tilemap_only");
    let tm = tile_scene.spawn_entity("Map");
    let _ = tile_scene.world.insert_one(tm, Tilemap2D::new(4, 4, 1.0));
    assert!(detect_2d_mode(&tile_scene));

    // Visible active 3D MeshRenderer disables implicit 2D mode.
    let mesh = tile_scene.spawn_entity("Cube");
    let _ = tile_scene.world.insert_one(
        mesh,
        MeshRenderer {
            mesh: MeshSource::Primitive(PrimitiveKind::Cube),
            material: MaterialData::default(),
            cast_shadows: true,
            visible: true,
            use_meshlets: false,
        },
    );
    assert!(!detect_2d_mode(&tile_scene));

    // Inactive Tilemap2D stays 3D mode even without meshes.
    let _ = tile_scene.world.insert_one(mesh, Active(false));
    assert!(detect_2d_mode(&tile_scene));
    let _ = tile_scene.world.insert_one(tm, Active(false));
    assert!(!detect_2d_mode(&tile_scene));
}

#[test]
fn committed_showcase_assets_load_compile_and_simulate_m3() {
    let assets_root = showcase_assets_dir();
    assert!(
        assets_root.is_dir(),
        "expected showcase assets at {}",
        assets_root.display()
    );

    // 1. Validate standalone Blueprint asset.
    let bp_path = assets_root.join("blueprints/spin_and_bob.bp.ron");
    let bp_graph = BlueprintGraph::load_ron(&bp_path).expect("load spin_and_bob.bp.ron");
    let _program = compile_blueprint(&bp_graph).expect("compile spin_and_bob.bp.ron");

    // 2. Validate every Rhai script under assets/scripts/.
    let mut rhai = RhaiScriptRuntime::new();
    let scripts_dir = assets_root.join("scripts");
    let mut rhai_count = 0usize;
    for entry in fs::read_dir(&scripts_dir).expect("read scripts dir") {
        let entry = entry.expect("script dir entry");
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("rhai") {
            let key = rhai.load_file(&path).expect("compile rhai script");
            assert!(rhai.has_script(&key));
            rhai_count += 1;
        }
    }
    assert!(rhai_count >= 2, "expected orbit_light.rhai and beacon_2d.rhai");

    // 3. Validate all 3 M2 material graphs load and compile cleanly to WGSL.
    for rel in [
        "materials/plasma_energy.matgraph.ron",
        "materials/iridescent_metal.matgraph.ron",
        "materials/procedural_checker.matgraph.ron",
    ] {
        let graph = MaterialGraph::load_ron(assets_root.join(rel))
            .unwrap_or_else(|e| panic!("load {rel}: {e}"));
        let compiled = compile_material_graph(&graph)
            .unwrap_or_else(|e| panic!("compile {rel}: {e:?}"));
        assert!(compiled.wgsl_eval_block.contains("fn eval_material_graph("));
    }

    // 4. Validate animation state machine & cinematic sequence assets.
    let anim = AnimStateMachine::load_ron(assets_root.join("animations/biped_animator.anim.ron"))
        .expect("load biped_animator.anim.ron");
    assert!(anim.states.iter().any(|s| s.name == "Wave"));

    let seq = SequenceAsset::load_ron(assets_root.join("sequences/showcase_cinematic.seq.ron"))
        .expect("load showcase_cinematic.seq.ron");
    assert!(seq.duration > 0.0 && seq.tracks.len() >= 5);

    // 5. Validate all 3 M3 particle system assets load cleanly.
    for (rel, expected_name) in [
        ("fx/plasma_sparks.fx.ron", "Plasma Sparks"),
        ("fx/ember_fountain.fx.ron", "Ember Fountain"),
        ("fx/magic_aura.fx.ron", "Magic Aura"),
    ] {
        let fx = FxSystemAsset::load_ron(assets_root.join(rel))
            .unwrap_or_else(|e| panic!("load {rel}: {e}"));
        assert_eq!(fx.name, expected_name);
        assert!(fx.max_particles > 0 && !fx.modules.is_empty());
    }

    // 5. Validate physics crate prefab & gold crate prefab variant.
    let prefab_path = assets_root.join("prefabs/physics_crate.prefab.ron");
    let prefab = load_prefab_ron(&prefab_path).expect("load physics_crate.prefab.ron");
    let variant_path = assets_root.join("prefabs/gold_crate_variant.prefab.ron");
    let gold_variant = load_prefab_ron(&variant_path).expect("load gold_crate_variant.prefab.ron");
    assert_eq!(
        gold_variant.base_prefab.as_deref(),
        Some("prefabs/physics_crate.prefab.ron")
    );
    assert_eq!(gold_variant.variant_overrides.len(), 3);

    let mut scratch = Scene::new("prefab_check");
    let mut overrides = HashMap::new();
    overrides.insert(
        "transform.position".to_string(),
        FieldValue::Vec3(Vec3::new(1.0, 2.0, 3.0)),
    );
    let spawned =
        instantiate_prefab(&mut scratch, &prefab, &overrides).expect("instantiate prefab");
    let spawned_tf = *scratch.world.get::<&Transform>(spawned).unwrap();
    assert!((spawned_tf.position - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-4);

    // 6. Run 3D showcase scene for 30 fixed frames (0.5s at 60 Hz).
    let scene_3d_path = assets_root.join("scenes/demo_3d.aether.ron");
    let cfg_3d = RunnerConfig {
        scene_path: Some(scene_3d_path),
        assets_root: Some(assets_root.clone()),
        ..Default::default()
    };
    let mut runner_3d = GameRunner::from_config_headless(&cfg_3d).expect("create 3D runner");
    assert!(!runner_3d.is_2d_mode(), "demo_3d must run in 3D mode");

    // Verify GoldCrateVariant exhibits live prefab diff against gold_crate_variant.prefab.ron.
    let gold_inst = runner_3d
        .scene
        .find_by_name("GoldCrateVariant")
        .expect("GoldCrateVariant entity");
    let diffs = compute_prefab_diff(&runner_3d.scene, gold_inst, &gold_variant);
    assert!(
        diffs.iter().any(|d| d.key == "material.roughness"),
        "expected roughness override diff on GoldCrateVariant, got {diffs:?}"
    );

    let crystal = runner_3d
        .scene
        .find_by_name("CrystalMonolith")
        .expect("CrystalMonolith entity");
    let crystal_shard = runner_3d
        .scene
        .find_by_name("CrystalShard")
        .expect("CrystalShard entity");
    let backdrop_torus = runner_3d
        .scene
        .find_by_name("BackdropTorus")
        .expect("BackdropTorus entity");
    let orbit_light = runner_3d
        .scene
        .find_by_name("OrbitWarmLight")
        .expect("OrbitWarmLight entity");
    let crate_ramp = runner_3d
        .scene
        .find_by_name("Crate_RampAmber")
        .expect("Crate_RampAmber entity");
    let crate_stack = runner_3d
        .scene
        .find_by_name("Crate_StackGold")
        .expect("Crate_StackGold entity");
    let hero_biped = runner_3d
        .scene
        .find_by_name("HeroBiped")
        .expect("HeroBiped entity");
    let cinematic = runner_3d
        .scene
        .find_by_name("ShowcaseCinematic")
        .expect("ShowcaseCinematic entity");

    assert_eq!(
        runner_3d
            .scene
            .world
            .get::<&MeshRenderer>(crystal_shard)
            .unwrap()
            .material
            .shader_graph
            .as_deref(),
        Some("materials/plasma_energy.matgraph.ron")
    );
    assert_eq!(
        runner_3d
            .scene
            .world
            .get::<&MeshRenderer>(backdrop_torus)
            .unwrap()
            .material
            .shader_graph
            .as_deref(),
        Some("materials/iridescent_metal.matgraph.ron")
    );

    // Verify M3 meshlet flags on all expected curved showcase meshes.
    for meshlet_name in [
        "BackdropTorus",
        "Sphere_MirrorChrome",
        "Sphere_BrushedGold",
        "Sphere_SatinCobalt",
        "Sphere_MatteTerracotta",
        "AccentCapsule",
    ] {
        let ent = runner_3d
            .scene
            .find_by_name(meshlet_name)
            .unwrap_or_else(|| panic!("missing meshlet entity {meshlet_name}"));
        assert!(
            runner_3d
                .scene
                .world
                .get::<&MeshRenderer>(ent)
                .unwrap()
                .use_meshlets,
            "{meshlet_name} must have use_meshlets = true"
        );
    }

    let crystal_start_tf = *runner_3d.scene.world.get::<&Transform>(crystal).unwrap();
    let light_start_tf = *runner_3d.scene.world.get::<&Transform>(orbit_light).unwrap();
    let light_start_comp = *runner_3d
        .scene
        .world
        .get::<&LightComponent>(orbit_light)
        .unwrap();
    let ramp_crate_start = *runner_3d.scene.world.get::<&Transform>(crate_ramp).unwrap();
    let stack_crate_start = *runner_3d
        .scene
        .world
        .get::<&Transform>(crate_stack)
        .unwrap();

    runner_3d.start();
    assert_eq!(runner_3d.loaded_blueprint_count(), 1);
    assert_eq!(runner_3d.blueprint_instance_count(), 1);
    assert_eq!(runner_3d.rhai_binding_count(), 1);
    assert_eq!(runner_3d.loaded_material_graph_count(), 2);
    assert_eq!(runner_3d.loaded_fx_system_count(), 2);
    assert_eq!(runner_3d.loaded_sequence_count(), 1);
    assert_eq!(runner_3d.active_anim_machine_count(), 1);

    // MainHeroVCam (priority 10) must be active initially.
    let main_vcam_ent = runner_3d
        .scene
        .find_by_name("MainHeroVCam")
        .expect("MainHeroVCam entity");
    let main_vcam_guid = runner_3d.scene.guid_of(main_vcam_ent).unwrap();
    assert_eq!(runner_3d.active_virtual_camera_guid(), Some(main_vcam_guid));
    assert!(
        (runner_3d.active_camera().position - Vec3::new(0.0, 4.9, 12.6)).length() < 1e-3,
        "expected MainHeroVCam framing at (0.0, 4.9, 12.6), got {:?}",
        runner_3d.active_camera().position
    );

    for _ in 0..30 {
        runner_3d.step_fixed(1.0 / 60.0);
    }

    let errors: Vec<_> = runner_3d
        .logs
        .entries()
        .into_iter()
        .filter(|e| e.level == LogLevel::Error || e.level == LogLevel::Warn)
        .collect();
    assert!(errors.is_empty(), "unexpected 3D errors/warnings: {errors:?}");

    let crystal_end_tf = *runner_3d.scene.world.get::<&Transform>(crystal).unwrap();
    let light_end_tf = *runner_3d.scene.world.get::<&Transform>(orbit_light).unwrap();
    let light_end_comp = *runner_3d
        .scene
        .world
        .get::<&LightComponent>(orbit_light)
        .unwrap();
    let ramp_crate_end = *runner_3d.scene.world.get::<&Transform>(crate_ramp).unwrap();
    let stack_crate_end = *runner_3d
        .scene
        .world
        .get::<&Transform>(crate_stack)
        .unwrap();

    assert!(
        (crystal_end_tf.position.y - crystal_start_tf.position.y).abs() > 0.1,
        "crystal monolith should bob vertically: start={} end={}",
        crystal_start_tf.position.y,
        crystal_end_tf.position.y
    );
    assert!(
        crystal_end_tf
            .rotation
            .angle_between(crystal_start_tf.rotation)
            > 0.25,
        "crystal monolith should rotate via Blueprint"
    );
    assert!(
        light_end_tf.position.distance(light_start_tf.position) > 1.0,
        "warm point light should orbit via Rhai: start={:?} end={:?}",
        light_start_tf.position,
        light_end_tf.position
    );
    assert!(
        (light_end_comp.intensity - light_start_comp.intensity).abs() > 0.5,
        "sequence should animate OrbitWarmLight intensity: start={} end={}",
        light_start_comp.intensity,
        light_end_comp.intensity
    );
    assert!(
        ramp_crate_end.position.y < ramp_crate_start.position.y - 0.15,
        "ramp crate should drop under gravity: start={:?} end={:?}",
        ramp_crate_start.position,
        ramp_crate_end.position
    );
    assert!(
        stack_crate_end.position.y <= stack_crate_start.position.y,
        "stacked crate should settle downward: start={:?} end={:?}",
        stack_crate_start.position,
        stack_crate_end.position
    );

    // Verify HeroBiped bone matrices were populated & animated by Wave clip.
    let biped_bones = runner_3d
        .scene
        .world
        .get::<&SkinnedMesh>(hero_biped)
        .unwrap()
        .bone_matrices
        .clone();
    assert_eq!(biped_bones.len(), 9, "demo biped has 9 joints");
    assert!(
        biped_bones
            .iter()
            .any(|m| (*m - Mat4::IDENTITY).abs().to_cols_array().iter().any(|&v| v > 0.05)),
        "expected animated Wave skin matrices to diverge from identity"
    );

    // Verify ShowcaseCinematic progressed to ~0.5s.
    let seq_time = runner_3d
        .scene
        .world
        .get::<&SequencePlayerRef>(cinematic)
        .unwrap()
        .time;
    assert!(
        (seq_time - 0.5).abs() < 0.05,
        "expected sequence time near 0.5s after 30 frames, got {seq_time}"
    );

    let post = runner_3d.resolved_post_process();
    assert!((post.exposure - 1.05).abs() < 1e-4);
    assert!((post.bloom_intensity - 0.42).abs() < 1e-4);
    assert!((post.bloom_threshold - 0.95).abs() < 1e-4);
    assert!((post.ssgi_intensity - 0.48).abs() < 1e-4);
    assert!(post.fog_enabled);
    assert!((post.fog_density - 0.0085).abs() < 1e-5);
    assert!((post.saturation - 1.06).abs() < 1e-4);
    assert!((post.contrast - 1.04).abs() < 1e-4);
    assert!((post.temperature - 0.02).abs() < 1e-4);

    let render_opts = runner_3d.render_options();
    assert!(
        render_opts.enable_csm
            && render_opts.enable_ibl
            && render_opts.enable_ssao
            && render_opts.enable_bloom
            && render_opts.enable_gi
            && render_opts.enable_volumetric_fog
            && render_opts.enable_particles
            && render_opts.enable_gpu_culling
    );
    assert!((render_opts.gi_intensity - 0.48).abs() < 1e-4);
    assert_eq!(render_opts.post_process, post);
    assert!((render_opts.elapsed_time - 0.5).abs() < 0.05);
    assert!(render_opts.delta_time > 0.0);

    // Deactivating MainHeroVCam should smoothly transition to BipedCloseUpVCam (priority 5).
    let biped_vcam_ent = runner_3d
        .scene
        .find_by_name("BipedCloseUpVCam")
        .expect("BipedCloseUpVCam entity");
    let biped_vcam_guid = runner_3d.scene.guid_of(biped_vcam_ent).unwrap();
    let biped_guid = runner_3d.scene.guid_of(hero_biped).unwrap();
    assert_eq!(
        runner_3d
            .scene
            .world
            .get::<&VirtualCamera>(biped_vcam_ent)
            .unwrap()
            .look_at_target,
        Some(biped_guid)
    );
    runner_3d
        .scene
        .world
        .get::<&mut VirtualCamera>(main_vcam_ent)
        .unwrap()
        .active = false;
    runner_3d.step_fixed(1.0 / 60.0);
    assert_eq!(runner_3d.active_virtual_camera_guid(), Some(biped_vcam_guid));

    // Deactivating all VirtualCameras must fall back cleanly to MainCamera.
    runner_3d
        .scene
        .world
        .get::<&mut VirtualCamera>(biped_vcam_ent)
        .unwrap()
        .active = false;
    runner_3d.step_fixed(1.0 / 60.0);
    assert_eq!(runner_3d.active_virtual_camera_guid(), None);
    assert!(
        (runner_3d.active_camera().position - Vec3::new(0.0, 4.9, 12.6)).length() < 1e-3,
        "fallback camera must match MainCamera"
    );

    // 7. Run 2D showcase scene for 15 fixed frames.
    let scene_2d_path = assets_root.join("scenes/demo_2d.aether.ron");
    let cfg_2d = RunnerConfig {
        scene_path: Some(scene_2d_path),
        assets_root: Some(assets_root),
        ..Default::default()
    };
    let mut runner_2d = GameRunner::from_config_headless(&cfg_2d).expect("create 2D runner");
    assert!(runner_2d.is_2d_mode(), "demo_2d must auto-detect 2D mode");

    let tilemap_entity = runner_2d
        .scene
        .find_by_name("CavernTilemap")
        .expect("CavernTilemap entity");
    {
        let tm = runner_2d.scene.world.get::<&Tilemap2D>(tilemap_entity).unwrap();
        assert_eq!(tm.width, 24);
        assert_eq!(tm.height, 12);
        assert!(tm.tiles.iter().any(|&id| id > 0));
        assert!(tm.auto_tile_masks.iter().any(|&m| m > 0));
    }
    let lights_2d: Vec<Light2DKind> = runner_2d
        .scene
        .world
        .query::<&Light2D>()
        .iter()
        .map(|l| l.kind)
        .collect();
    assert_eq!(lights_2d.len(), 4, "expected 4 Light2D lights in demo_2d");
    assert!(lights_2d.iter().any(|k| matches!(k, Light2DKind::Ambient)));
    assert!(lights_2d.iter().filter(|k| matches!(k, Light2DKind::Point)).count() == 2);
    assert!(lights_2d.iter().any(|k| matches!(k, Light2DKind::Spot { .. })));

    let hero = runner_2d
        .scene
        .find_by_name("HeroSprite")
        .expect("HeroSprite entity");
    let amber_box = runner_2d
        .scene
        .find_by_name("BounceBox_Amber")
        .expect("BounceBox_Amber entity");
    let beacon = runner_2d
        .scene
        .find_by_name("OrbitBeacon2D")
        .expect("OrbitBeacon2D entity");

    let hero_start = *runner_2d.scene.world.get::<&Transform>(hero).unwrap();
    let box_start = *runner_2d.scene.world.get::<&Transform>(amber_box).unwrap();
    let beacon_start = *runner_2d.scene.world.get::<&Transform>(beacon).unwrap();

    runner_2d.start();
    assert_eq!(runner_2d.rhai_binding_count(), 1);
    for _ in 0..15 {
        runner_2d.step_fixed(1.0 / 60.0);
    }

    let errors_2d: Vec<_> = runner_2d
        .logs
        .entries()
        .into_iter()
        .filter(|e| e.level == LogLevel::Error)
        .collect();
    assert!(errors_2d.is_empty(), "unexpected 2D script errors: {errors_2d:?}");

    let hero_end = *runner_2d.scene.world.get::<&Transform>(hero).unwrap();
    let box_end = *runner_2d.scene.world.get::<&Transform>(amber_box).unwrap();
    let beacon_end = *runner_2d.scene.world.get::<&Transform>(beacon).unwrap();

    assert!(
        hero_end.position.y < hero_start.position.y - 0.15,
        "2D hero should fall onto stone tilemap floor: start={:?} end={:?}",
        hero_start.position,
        hero_end.position
    );
    assert!(
        box_end.position.y < box_start.position.y - 0.15,
        "2D bouncing box should drop onto left cyan tilemap ledge: start={:?} end={:?}",
        box_start.position,
        box_end.position
    );
    assert!(
        beacon_end.position.distance(beacon_start.position) > 0.2,
        "2D beacon should orbit via Rhai: start={:?} end={:?}",
        beacon_start.position,
        beacon_end.position
    );
    assert!(
        beacon_end.rotation.angle_between(beacon_start.rotation) > 0.15,
        "2D beacon should spin around Z"
    );
}

#[test]
fn write_showcase_assets_is_byte_deterministic() {
    let tmp = TempDir::new("aether_showcase_export");
    let first = write_showcase_assets(&tmp.0).expect("first export");
    let first_bytes = [
        fs::read(&first.scene_3d).unwrap(),
        fs::read(&first.scene_2d).unwrap(),
        fs::read(&first.blueprint_spin_bob).unwrap(),
        fs::read(&first.script_orbit_light).unwrap(),
        fs::read(&first.script_beacon_2d).unwrap(),
        fs::read(&first.script_orbital_beacon_wat).unwrap(),
        fs::read(&first.prefab_crate).unwrap(),
        fs::read(&first.prefab_gold_crate_variant).unwrap(),
        fs::read(&first.matgraph_plasma_energy).unwrap(),
        fs::read(&first.matgraph_iridescent_metal).unwrap(),
        fs::read(&first.matgraph_procedural_checker).unwrap(),
        fs::read(&first.anim_biped).unwrap(),
        fs::read(&first.seq_showcase).unwrap(),
        fs::read(&first.fx_plasma_sparks).unwrap(),
        fs::read(&first.fx_ember_fountain).unwrap(),
        fs::read(&first.fx_magic_aura).unwrap(),
        fs::read(&first.scene_world).unwrap(),
        fs::read(&first.terrain_highland_valley).unwrap(),
        fs::read(&first.navmesh_highland_valley).unwrap(),
        fs::read(&first.bt_patrol_guard).unwrap(),
        fs::read(&first.fsm_npc_guardian).unwrap(),
        fs::read(&first.ui_world_hud).unwrap(),
        fs::read(&first.input_gameplay).unwrap(),
        fs::read(&first.export_showcase_linux).unwrap(),
        fs::read(&first.net_multiplayer_session).unwrap(),
    ];

    let second = write_showcase_assets(&tmp.0).expect("second export");
    let second_bytes = [
        fs::read(&second.scene_3d).unwrap(),
        fs::read(&second.scene_2d).unwrap(),
        fs::read(&second.blueprint_spin_bob).unwrap(),
        fs::read(&second.script_orbit_light).unwrap(),
        fs::read(&second.script_beacon_2d).unwrap(),
        fs::read(&second.script_orbital_beacon_wat).unwrap(),
        fs::read(&second.prefab_crate).unwrap(),
        fs::read(&second.prefab_gold_crate_variant).unwrap(),
        fs::read(&second.matgraph_plasma_energy).unwrap(),
        fs::read(&second.matgraph_iridescent_metal).unwrap(),
        fs::read(&second.matgraph_procedural_checker).unwrap(),
        fs::read(&second.anim_biped).unwrap(),
        fs::read(&second.seq_showcase).unwrap(),
        fs::read(&second.fx_plasma_sparks).unwrap(),
        fs::read(&second.fx_ember_fountain).unwrap(),
        fs::read(&second.fx_magic_aura).unwrap(),
        fs::read(&second.scene_world).unwrap(),
        fs::read(&second.terrain_highland_valley).unwrap(),
        fs::read(&second.navmesh_highland_valley).unwrap(),
        fs::read(&second.bt_patrol_guard).unwrap(),
        fs::read(&second.fsm_npc_guardian).unwrap(),
        fs::read(&second.ui_world_hud).unwrap(),
        fs::read(&second.input_gameplay).unwrap(),
        fs::read(&second.export_showcase_linux).unwrap(),
        fs::read(&second.net_multiplayer_session).unwrap(),
    ];
    assert_eq!(first_bytes.len(), 25);
    for (idx, (a, b)) in first_bytes.iter().zip(second_bytes.iter()).enumerate() {
        assert_eq!(a, b, "exported showcase asset #{idx} was not byte-deterministic");
    }

    let reloaded_3d = load_scene_ron(&second.scene_3d).expect("reload 3D scene");
    let reloaded_2d = load_scene_ron(&second.scene_2d).expect("reload 2D scene");
    let reloaded_world = load_scene_ron(&second.scene_world).expect("reload world scene");
    assert!(reloaded_3d.entity_count() >= 27);
    assert!(reloaded_2d.entity_count() >= 20);
    assert!(reloaded_world.entity_count() >= 12);
}

#[test]
fn sequence_player_applies_all_tracks_and_emits_signals() {
    let tmp = TempDir::new("aether_seq_test");
    let seq_dir = tmp.0.join("sequences");
    fs::create_dir_all(&seq_dir).unwrap();

    let mut scene = Scene::new("seq_scene");
    let actor = scene.spawn_entity("Actor");
    let actor_guid = scene.guid_of(actor).unwrap();
    let _ = scene.world.insert_one(
        actor,
        MeshRenderer {
            mesh: MeshSource::Primitive(PrimitiveKind::Cube),
            material: MaterialData::default(),
            cast_shadows: true,
            visible: true,
            use_meshlets: false,
        },
    );
    let _ = scene.world.insert_one(actor, LightComponent::default());
    let _ = scene.world.insert_one(actor, CameraComponent::default());

    let mut seq = SequenceAsset::new("AllProps", 1.0, 60.0, false);
    let add_pair = |seq: &mut SequenceAsset, prop, v0: KeyframeValue, v1: KeyframeValue| {
        let tid = seq.add_track(actor_guid, "Actor", prop);
        seq.upsert_keyframe(tid, Keyframe { time: 0.0, value: v0, interp: InterpMode::Linear });
        seq.upsert_keyframe(tid, Keyframe { time: 1.0, value: v1, interp: InterpMode::Linear });
    };
    add_pair(&mut seq, TrackProperty::Position, KeyframeValue::Vec3(Vec3::ZERO), KeyframeValue::Vec3(Vec3::new(2.0, 4.0, 0.0)));
    add_pair(&mut seq, TrackProperty::RotationEuler, KeyframeValue::Vec3(Vec3::ZERO), KeyframeValue::Vec3(Vec3::new(0.0, 90.0, 0.0)));
    add_pair(&mut seq, TrackProperty::Scale, KeyframeValue::Vec3(Vec3::ONE), KeyframeValue::Vec3(Vec3::splat(3.0)));
    add_pair(&mut seq, TrackProperty::BaseColor, KeyframeValue::Color([0.0, 0.0, 0.0, 1.0]), KeyframeValue::Color([1.0, 0.5, 0.25, 1.0]));
    add_pair(&mut seq, TrackProperty::EmissiveStrength, KeyframeValue::Float(0.0), KeyframeValue::Float(4.0));
    add_pair(&mut seq, TrackProperty::LightIntensity, KeyframeValue::Float(1.0), KeyframeValue::Float(9.0));
    add_pair(&mut seq, TrackProperty::LightColor, KeyframeValue::Color([0.0, 0.0, 0.0, 1.0]), KeyframeValue::Color([0.2, 0.6, 1.0, 1.0]));
    add_pair(&mut seq, TrackProperty::CameraFov, KeyframeValue::Float(40.0), KeyframeValue::Float(80.0));
    let ev_track = seq.add_track(actor_guid, "Actor", TrackProperty::EventSignal);
    seq.upsert_keyframe(
        ev_track,
        Keyframe {
            time: 0.25,
            value: KeyframeValue::Event("cue_fired".to_string()),
            interp: InterpMode::Step,
        },
    );
    seq.save_ron(seq_dir.join("all_props.seq.ron")).unwrap();

    let player_ent = scene.spawn_entity("SeqPlayer");
    let _ = scene.world.insert_one(
        player_ent,
        SequencePlayerRef {
            path: "sequences/all_props.seq.ron".to_string(),
            playing: true,
            looping: false,
            time: 0.0,
        },
    );

    let mut runner = GameRunner::from_scene_with_audio(
        scene,
        tmp.0.clone(),
        false,
        1.0 / 60.0,
        aether_audio::AudioEngine::new_headless(),
    );
    for _ in 0..30 {
        runner.step_fixed(1.0 / 60.0);
        if runner.signals.peek().iter().any(|s| s.name == "cue_fired") {
            break;
        }
    }
    let fired = runner
        .signals
        .peek()
        .iter()
        .any(|s| s.name == "cue_fired" && s.sender == Some(actor_guid));
    let seq_dbg = (*runner
        .scene
        .world
        .get::<&SequencePlayerRef>(player_ent)
        .unwrap())
    .clone();
    assert!(
        fired,
        "expected cue_fired signal from sequence; seq_ref={seq_dbg:?} logs={:?} signals={:?} seq_count={}",
        runner.logs.entries(),
        runner.signals.peek(),
        runner.loaded_sequence_count()
    );

    // Advance to the end (1.0s).
    for _ in 0..60 {
        runner.step_fixed(1.0 / 60.0);
    }
    let tf = *runner.scene.world.get::<&Transform>(actor).unwrap();
    let mr = runner.scene.world.get::<&MeshRenderer>(actor).unwrap().clone();
    let lc = *runner.scene.world.get::<&LightComponent>(actor).unwrap();
    let cam = runner.scene.world.get::<&CameraComponent>(actor).unwrap().clone();
    let seq_ref = runner.scene.world.get::<&SequencePlayerRef>(player_ent).unwrap().clone();

    assert!(!seq_ref.playing, "non-looping sequence should stop at end");
    assert!((tf.position - Vec3::new(2.0, 4.0, 0.0)).length() < 1e-3);
    assert!((tf.scale - Vec3::splat(3.0)).length() < 1e-3);
    assert!((mr.material.emissive_strength - 4.0).abs() < 1e-3);
    assert!((mr.material.base_color[0] - 1.0).abs() < 1e-3);
    assert!((lc.intensity - 9.0).abs() < 1e-3);
    assert!((lc.color[2] - 1.0).abs() < 1e-3);
    assert!(matches!(cam.projection, CameraProjection::Perspective { fov_y_deg } if (fov_y_deg - 80.0).abs() < 1e-3));
}

#[test]
fn blueprint_on_collision_event_fires_from_physics_signals() {
    let tmp = TempDir::new("aether_collision_bp");
    let bp_dir = tmp.0.join("blueprints");
    let scenes_dir = tmp.0.join("scenes");
    fs::create_dir_all(&bp_dir).unwrap();
    fs::create_dir_all(&scenes_dir).unwrap();

    // Blueprint: EventOnCollision -> PrintLog("HIT!") + TranslateEntity((0, 0, 5))
    let mut graph = BlueprintGraph::new("collision_marker");
    let on_col = graph.add_node(BpNodeKind::EventOnCollision, [0.0, 0.0]);
    let msg = graph.add_node(BpNodeKind::ConstString("HIT!".to_string()), [0.0, 120.0]);
    let log = graph.add_node(BpNodeKind::PrintLog, [220.0, 0.0]);
    let p_out = |g: &BlueprintGraph, n, name: &str| {
        g.find_node(n).unwrap().output_pin_id(name).unwrap()
    };
    let p_in = |g: &BlueprintGraph, n, name: &str| {
        g.find_node(n).unwrap().input_pin_id(name).unwrap()
    };
    graph.connect(p_out(&graph, on_col, "Exec"), p_in(&graph, log, "Exec")).unwrap();
    graph.connect(p_out(&graph, msg, "Value"), p_in(&graph, log, "Message")).unwrap();
    graph.save_ron(bp_dir.join("collision_marker.bp.ron")).unwrap();

    let mut scene = Scene::new("collision_test");
    let floor = scene.spawn_entity("Floor");
    let _ = scene.world.insert_one(
        floor,
        Transform::from_pos_rot_scale(Vec3::new(0.0, -0.5, 0.0), Quat::IDENTITY, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        floor,
        RigidBody3DDesc {
            body_type: BodyType::Fixed,
            ..Default::default()
        },
    );
    let _ = scene.world.insert_one(
        floor,
        Collider3DDesc {
            shape: Collider3DShape::Cuboid(Vec3::new(5.0, 0.5, 5.0)),
            ..Default::default()
        },
    );

    let ball = scene.spawn_entity("Ball");
    let _ = scene.world.insert_one(
        ball,
        Transform::from_pos_rot_scale(Vec3::new(0.0, 1.2, 0.0), Quat::IDENTITY, Vec3::ONE),
    );
    let _ = scene.world.insert_one(ball, RigidBody3DDesc::default());
    let _ = scene.world.insert_one(
        ball,
        Collider3DDesc {
            shape: Collider3DShape::Ball(0.5),
            ..Default::default()
        },
    );
    let _ = scene.world.insert_one(
        ball,
        BlueprintRef {
            path: "blueprints/collision_marker.bp.ron".to_string(),
            enabled: true,
        },
    );
    let scene_path = scenes_dir.join("col.aether.ron");
    save_scene_ron(&scene, &scene_path).unwrap();

    let cfg = RunnerConfig {
        scene_path: Some(scene_path),
        assets_root: Some(tmp.0.clone()),
        ..Default::default()
    };
    let mut runner = GameRunner::from_config_headless(&cfg).expect("collision runner");
    for _ in 0..45 {
        runner.step_fixed(1.0 / 60.0);
    }

    let hit_logged = runner
        .logs
        .entries()
        .iter()
        .any(|e| e.message.contains("HIT!"));
    assert!(hit_logged, "expected EventOnCollision to fire and log HIT!");
}

#[test]
fn headless_m3_deferred_forward_and_meshlets_render() {
    let assets_root = showcase_assets_dir();
    let scene_3d_path = assets_root.join("scenes/demo_3d.aether.ron");
    let cfg = RunnerConfig {
        scene_path: Some(scene_3d_path),
        assets_root: Some(assets_root),
        width: 320,
        height: 180,
        render_path: RenderPath::ForwardPlus,
        shading_mode: ShadingMode::Lit,
        ..Default::default()
    };
    let mut runner = GameRunner::from_config_headless(&cfg).expect("create M3 headless runner");
    runner.start();
    for _ in 0..8 {
        runner.step_fixed(1.0 / 60.0);
    }

    let ctx = GpuContext::new_headless().expect("headless gpu context");
    let mut renderer =
        ViewportRenderer::new_headless(&ctx, cfg.width, cfg.height).expect("headless renderer");

    // 1. Forward+ Lit render (also registers .matgraph.ron and .fx.ron assets into renderer).
    runner.render_path = RenderPath::ForwardPlus;
    runner.shading_mode = ShadingMode::Lit;
    let forward_stats = runner.render_into(&mut renderer);
    assert_eq!(runner.loaded_fx_system_count(), 2);
    assert!(forward_stats.draw_calls > 0 && forward_stats.triangles > 0);
    assert!(
        forward_stats.meshlets_total > 0 && forward_stats.meshlets_visible > 0,
        "expected visible meshlets in Forward+ render: {forward_stats:?}"
    );
    assert!(
        forward_stats.active_particles > 0,
        "expected active particles from CrystalSparksFX/EmberFountainFX: {forward_stats:?}"
    );
    assert!(
        forward_stats.active_light_clusters > 0,
        "expected active light clusters: {forward_stats:?}"
    );
    assert!(
        forward_stats.logical_transient_resources > 0
            && forward_stats.aliased_transient_slots > 0
            && forward_stats.aliased_transient_slots <= forward_stats.logical_transient_resources,
        "expected valid transient aliasing telemetry: {forward_stats:?}"
    );
    let forward_rgba = renderer.readback_rgba().expect("forward rgba readback");
    assert_eq!(forward_rgba.len(), (cfg.width * cfg.height * 4) as usize);

    // 2. Deferred Lit render.
    runner.render_path = RenderPath::Deferred;
    runner.shading_mode = ShadingMode::Lit;
    let deferred_stats = runner.render_into(&mut renderer);
    assert!(deferred_stats.meshlets_total > 0 && deferred_stats.meshlets_visible > 0);
    assert!(deferred_stats.active_particles > 0);
    let deferred_rgba = renderer.readback_rgba().expect("deferred rgba readback");
    assert_eq!(deferred_rgba.len(), (cfg.width * cfg.height * 4) as usize);

    // 3. Meshlets cluster visualization mode.
    runner.render_path = RenderPath::ForwardPlus;
    runner.shading_mode = ShadingMode::Meshlets;
    let meshlet_stats = runner.render_into(&mut renderer);
    assert!(meshlet_stats.meshlets_total > 0 && meshlet_stats.meshlets_visible > 0);
    let meshlet_rgba = renderer.readback_rgba().expect("meshlets rgba readback");
    assert_ne!(
        forward_rgba, meshlet_rgba,
        "Meshlets shading mode should differ visually from Lit"
    );

    // 4. Global Illumination visualization mode.
    runner.shading_mode = ShadingMode::GlobalIllumination;
    let _gi_stats = runner.render_into(&mut renderer);
    let gi_rgba = renderer.readback_rgba().expect("gi rgba readback");
    assert_ne!(
        forward_rgba, gi_rgba,
        "GI shading mode should differ visually from Lit"
    );

    // Ensure zero runtime errors or warnings from FX/material loading.
    let warnings_or_errors: Vec<_> = runner
        .logs
        .entries()
        .into_iter()
        .filter(|e| e.level == LogLevel::Error || e.level == LogLevel::Warn)
        .collect();
    assert!(
        warnings_or_errors.is_empty(),
        "unexpected runtime warnings/errors: {warnings_or_errors:?}"
    );
}

#[test]
fn committed_world_showcase_streams_ai_input_and_renders_m4() {
    use std::time::{Duration, Instant};

    use aether_ai::{BehaviorTreeAsset, FsmAsset, NavMesh};
    use aether_assets::{AssetKind, AssetServer};
    use aether_core::{InputMap, KeyCode};
    use aether_terrain::TerrainAsset;
    use aether_ui::UiDocument;

    let assets_root = showcase_assets_dir();

    // 1. Validate standalone M4 assets and .meta sidecar indexing via AssetServer.
    let terrain = TerrainAsset::load_ron(assets_root.join("terrain/highland_valley.terrain.ron"))
        .expect("load highland_valley.terrain.ron");
    assert_eq!(terrain.width, 65);
    assert_eq!(terrain.depth, 65);

    let nav = NavMesh::load_ron(assets_root.join("navmesh/highland_valley.navmesh.ron"))
        .expect("load highland_valley.navmesh.ron");
    assert!(nav.polygons.len() >= 10, "expected rich valley navmesh, got {} polys", nav.polygons.len());

    let bt = BehaviorTreeAsset::load_ron(assets_root.join("ai/patrol_guard.bt.ron"))
        .expect("load patrol_guard.bt.ron");
    assert!(bt.validate().is_ok());

    let fsm = FsmAsset::load_ron(assets_root.join("ai/npc_guardian.fsm.ron"))
        .expect("load npc_guardian.fsm.ron");
    assert_eq!(fsm.states.len(), 4);

    let ui_doc = UiDocument::load_ron(assets_root.join("ui/world_hud.ui.ron"))
        .expect("load world_hud.ui.ron");
    assert!(ui_doc.find_by_name("PartitionStatus").is_some());
    assert!(ui_doc.find_by_name("AiStatus").is_some());
    assert!(ui_doc.find_by_name("NavStatus").is_some());

    let input_map = InputMap::load_ron(assets_root.join("input/gameplay.input.ron"))
        .expect("load gameplay.input.ron");
    assert!(input_map.get_action("Move").is_some());
    assert!(input_map.get_action("Jump").is_some());

    for rel in [
        "terrain/highland_valley.terrain.ron.meta",
        "navmesh/highland_valley.navmesh.ron.meta",
        "ai/patrol_guard.bt.ron.meta",
        "ai/npc_guardian.fsm.ron.meta",
        "ui/world_hud.ui.ron.meta",
        "input/gameplay.input.ron.meta",
        "scenes/demo_world.aether.ron.meta",
    ] {
        assert!(
            assets_root.join(rel).is_file(),
            "missing committed meta sidecar: {rel}"
        );
    }

    let mut server = AssetServer::new(&assets_root);
    server.scan().expect("scan showcase assets");
    assert_eq!(server.entries_of_kind(AssetKind::Terrain).len(), 1);
    assert_eq!(server.entries_of_kind(AssetKind::NavMesh).len(), 1);
    assert_eq!(server.entries_of_kind(AssetKind::BehaviorTree).len(), 1);
    assert_eq!(server.entries_of_kind(AssetKind::Fsm).len(), 1);
    assert_eq!(server.entries_of_kind(AssetKind::UiDocument).len(), 1);
    assert_eq!(server.entries_of_kind(AssetKind::InputMap).len(), 1);

    // 2. Load demo_world.aether.ron, verify 3D mode, world streaming, AI movement & InputMap.
    let scene_world_path = assets_root.join("scenes/demo_world.aether.ron");
    let cfg = RunnerConfig {
        scene_path: Some(scene_world_path),
        assets_root: Some(assets_root),
        width: 320,
        height: 180,
        show_navmesh: false,
        show_ui_overlay: true,
        render_path: RenderPath::ForwardPlus,
        shading_mode: ShadingMode::Lit,
        ..Default::default()
    };
    let mut runner = GameRunner::from_config_headless(&cfg).expect("create world runner");
    assert!(!runner.is_2d_mode(), "demo_world must run in 3D mode");
    assert!(!detect_2d_mode(&runner.scene));

    runner.start();
    assert!(runner.has_terrain());
    assert!(runner.foliage_instance_count() > 50, "expected rich foliage scatter");
    assert_eq!(runner.navmesh_poly_count(), nav.polygons.len());
    assert_eq!(runner.ai_agent_count(), 3);
    assert_eq!(runner.loaded_ui_document_name(), Some("HUD Showcase"));

    // Verify camera starts cleanly above terrain height.
    let cam_pos = runner.active_camera().position;
    let cam_ground = runner.terrain_sample_height(cam_pos.x, cam_pos.z).unwrap();
    assert!(
        cam_pos.y > cam_ground + 3.0,
        "camera should float cleanly above terrain: cam_y={} ground_y={cam_ground}",
        cam_pos.y
    );

    let start_guards = runner.ai_agent_states();
    assert_eq!(start_guards.len(), 3);

    // Step simulation while giving rayon threads time to finish async World Partition cell loads.
    let deadline = Instant::now() + Duration::from_secs(5);
    for step in 0..90 {
        runner.step_fixed(1.0 / 60.0);
        if step >= 45 {
            let st = runner.world_partition_stats();
            if st.loaded_cells > 0 && st.loading_cells == 0 {
                break;
            }
            if Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
    while Instant::now() < deadline {
        let st = runner.world_partition_stats();
        if st.loaded_cells > 0 && st.loading_cells == 0 {
            break;
        }
        runner.step_fixed(1.0 / 60.0);
        std::thread::sleep(Duration::from_millis(10));
    }

    let wp = runner.world_partition_stats();
    assert!(
        wp.loaded_cells > 0 && wp.loading_cells == 0,
        "expected async World Partition cells loaded: {wp:?}"
    );

    let end_guards = runner.ai_agent_states();
    assert_eq!(end_guards.len(), 3);
    let mut moved_count = 0usize;
    for ((name0, p0, _), (name1, p1, state1)) in start_guards.iter().zip(end_guards.iter()) {
        assert_eq!(name0, name1);
        assert_eq!(state1, "PATROL", "guard {name1} should transition into PATROL");
        let h = runner.terrain_sample_height(p1.x, p1.z).unwrap();
        assert!(
            (p1.y - h).abs() < 0.05,
            "guard {name1} should stay grounded on terrain: y={} vs ground={h}",
            p1.y
        );
        if p0.distance(*p1) > 0.25 {
            moved_count += 1;
        }
    }
    assert!(
        moved_count >= 2,
        "expected guards to move along valley road via Crowd + BT: start={start_guards:?} end={end_guards:?}"
    );

    // Verify HeroBiped guards populate animated skin matrices.
    for gname in ["Guard_Alpha", "Guard_Beta", "Guard_Gamma"] {
        let ent = runner.scene.find_by_name(gname).expect(gname);
        let bones = &runner.scene.world.get::<&SkinnedMesh>(ent).unwrap().bone_matrices;
        assert_eq!(bones.len(), 9, "{gname} should have 9 skinning joints");
    }

    // 3. Evaluate InputMap actions against runner.input.
    runner.input.begin_frame();
    runner.input.set_key(KeyCode::W, true);
    runner.input.set_key(KeyCode::D, true);
    runner.input.set_key(KeyCode::Space, true);
    let move_axis = runner.action_axis_2d("Move");
    assert!(move_axis.y > 0.5 && move_axis.x > 0.5, "expected diagonal Move axis, got {move_axis:?}");
    assert!(move_axis.length() <= 1.001, "Move axis must be unit-clamped");
    assert!(runner.action_pressed("Jump"));
    assert!(runner.action_just_pressed("Jump"));
    assert!(!runner.action_pressed("Sprint"));

    // 4. Headless render: normal (with HUD), --show-navmesh, and --no-ui modes.
    let ctx = GpuContext::new_headless().expect("headless gpu context");
    let mut renderer =
        ViewportRenderer::new_headless(&ctx, cfg.width, cfg.height).expect("headless renderer");

    runner.show_navmesh = false;
    runner.show_ui_overlay = false;
    let bare_stats = runner.render_into(&mut renderer);
    assert_eq!(bare_stats.dynamic_meshes, 3, "expected terrain, voxel_cave, spline_road");
    assert_eq!(
        bare_stats.foliage_instances as usize,
        runner.foliage_instance_count()
    );
    assert_eq!(bare_stats.ui_quads, 0);
    let bare_rgba = renderer.readback_rgba().expect("bare readback");

    runner.show_navmesh = false;
    runner.show_ui_overlay = true;
    let hud_stats = runner.render_into(&mut renderer);
    assert!(hud_stats.ui_quads > 0, "expected UI HUD quads when overlay enabled");
    let hud_rgba = renderer.readback_rgba().expect("hud readback");
    assert_ne!(bare_rgba, hud_rgba, "UI HUD overlay must visibly alter rendered frame");

    runner.show_navmesh = true;
    runner.show_ui_overlay = true;
    let nav_stats = runner.render_into(&mut renderer);
    assert!(nav_stats.draw_calls > hud_stats.draw_calls);
    assert!(nav_stats.ui_quads > 0);
    let nav_rgba = renderer.readback_rgba().expect("navmesh readback");
    assert_ne!(hud_rgba, nav_rgba, "--show-navmesh must visibly alter rendered frame");

    let warnings_or_errors: Vec<_> = runner
        .logs
        .entries()
        .into_iter()
        .filter(|e| e.level == LogLevel::Error || e.level == LogLevel::Warn)
        .collect();
    assert!(
        warnings_or_errors.is_empty(),
        "unexpected demo_world warnings/errors: {warnings_or_errors:?}"
    );
}
