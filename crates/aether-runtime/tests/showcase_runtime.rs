use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use aether_core::{FieldValue, LogLevel};
use aether_runtime::{
    detect_2d_mode, infer_assets_root, write_showcase_assets, GameRunner, RunnerConfig,
};
use aether_scene::{
    instantiate_prefab, load_prefab_ron, load_scene_ron, save_scene_ron, Active, BlueprintRef,
    BodyType, Collider3DDesc, Collider3DShape, RigidBody3DDesc, Scene, Sprite2D, Transform,
};
use aether_scripting::{compile_blueprint, BlueprintGraph, BpNodeKind, RhaiScriptRuntime};
use glam::{Quat, Vec2, Vec3};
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
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/showcase/assets")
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
fn detect_2d_mode_handles_sprites_without_camera() {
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
}

#[test]
fn committed_showcase_assets_load_compile_and_simulate_30_frames() {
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

    // 3. Validate physics crate prefab instantiation with overrides.
    let prefab_path = assets_root.join("prefabs/physics_crate.prefab.ron");
    let prefab = load_prefab_ron(&prefab_path).expect("load physics_crate.prefab.ron");
    let mut scratch = Scene::new("prefab_check");
    let mut overrides = HashMap::new();
    overrides.insert(
        "transform.position".to_string(),
        FieldValue::Vec3(Vec3::new(1.0, 2.0, 3.0)),
    );
    let spawned = instantiate_prefab(&mut scratch, &prefab, &overrides).expect("instantiate prefab");
    let spawned_tf = *scratch.world.get::<&Transform>(spawned).unwrap();
    assert!((spawned_tf.position - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-4);

    // 4. Run 3D showcase scene for 30 fixed frames (0.5s at 60 Hz).
    let scene_3d_path = assets_root.join("scenes/demo_3d.aether.ron");
    let cfg_3d = RunnerConfig {
        scene_path: Some(scene_3d_path),
        assets_root: Some(assets_root.clone()),
        ..Default::default()
    };
    let mut runner_3d = GameRunner::from_config_headless(&cfg_3d).expect("create 3D runner");
    assert!(!runner_3d.is_2d_mode(), "demo_3d must run in 3D mode");

    let crystal = runner_3d
        .scene
        .find_by_name("CrystalMonolith")
        .expect("CrystalMonolith entity");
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

    let crystal_start_tf = *runner_3d.scene.world.get::<&Transform>(crystal).unwrap();
    let light_start_tf = *runner_3d.scene.world.get::<&Transform>(orbit_light).unwrap();
    let ramp_crate_start = *runner_3d.scene.world.get::<&Transform>(crate_ramp).unwrap();
    let stack_crate_start = *runner_3d.scene.world.get::<&Transform>(crate_stack).unwrap();

    runner_3d.start();
    assert_eq!(runner_3d.loaded_blueprint_count(), 1);
    assert_eq!(runner_3d.blueprint_instance_count(), 1);
    assert_eq!(runner_3d.rhai_binding_count(), 1);

    for _ in 0..30 {
        runner_3d.step_fixed(1.0 / 60.0);
    }

    let errors: Vec<_> = runner_3d
        .logs
        .entries()
        .into_iter()
        .filter(|e| e.level == LogLevel::Error)
        .collect();
    assert!(errors.is_empty(), "unexpected 3D script errors: {errors:?}");

    let crystal_end_tf = *runner_3d.scene.world.get::<&Transform>(crystal).unwrap();
    let light_end_tf = *runner_3d.scene.world.get::<&Transform>(orbit_light).unwrap();
    let ramp_crate_end = *runner_3d.scene.world.get::<&Transform>(crate_ramp).unwrap();
    let stack_crate_end = *runner_3d.scene.world.get::<&Transform>(crate_stack).unwrap();

    assert!(
        (crystal_end_tf.position.y - crystal_start_tf.position.y).abs() > 0.1,
        "crystal monolith should bob vertically: start={} end={}",
        crystal_start_tf.position.y,
        crystal_end_tf.position.y
    );
    assert!(
        crystal_end_tf.rotation.angle_between(crystal_start_tf.rotation) > 0.25,
        "crystal monolith should rotate via Blueprint"
    );
    assert!(
        light_end_tf.position.distance(light_start_tf.position) > 1.0,
        "warm point light should orbit via Rhai: start={:?} end={:?}",
        light_start_tf.position,
        light_end_tf.position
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

    // 5. Run 2D showcase scene for 30 fixed frames.
    let scene_2d_path = assets_root.join("scenes/demo_2d.aether.ron");
    let cfg_2d = RunnerConfig {
        scene_path: Some(scene_2d_path),
        assets_root: Some(assets_root),
        ..Default::default()
    };
    let mut runner_2d = GameRunner::from_config_headless(&cfg_2d).expect("create 2D runner");
    assert!(runner_2d.is_2d_mode(), "demo_2d must auto-detect 2D mode");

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
    for _ in 0..30 {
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
        hero_end.position.y < hero_start.position.y - 0.5,
        "2D hero should fall onto ground platform: start={:?} end={:?}",
        hero_start.position,
        hero_end.position
    );
    assert!(
        box_end.position.y < box_start.position.y - 0.5,
        "2D bouncing box should drop onto left platform: start={:?} end={:?}",
        box_start.position,
        box_end.position
    );
    assert!(
        beacon_end.position.distance(beacon_start.position) > 0.5,
        "2D beacon should orbit via Rhai: start={:?} end={:?}",
        beacon_start.position,
        beacon_end.position
    );
    assert!(
        beacon_end.rotation.angle_between(beacon_start.rotation) > 0.3,
        "2D beacon should spin around Z"
    );
}

#[test]
fn write_showcase_assets_is_byte_deterministic() {
    let tmp = TempDir::new("aether_showcase_export");
    let first = write_showcase_assets(&tmp.0).expect("first export");
    let bytes_3d_a = fs::read(&first.scene_3d).unwrap();
    let bytes_2d_a = fs::read(&first.scene_2d).unwrap();
    let bytes_bp_a = fs::read(&first.blueprint_spin_bob).unwrap();
    let bytes_prefab_a = fs::read(&first.prefab_crate).unwrap();

    let second = write_showcase_assets(&tmp.0).expect("second export");
    assert_eq!(bytes_3d_a, fs::read(&second.scene_3d).unwrap());
    assert_eq!(bytes_2d_a, fs::read(&second.scene_2d).unwrap());
    assert_eq!(bytes_bp_a, fs::read(&second.blueprint_spin_bob).unwrap());
    assert_eq!(bytes_prefab_a, fs::read(&second.prefab_crate).unwrap());

    // Round-trip reload from disk preserves entity counts.
    let reloaded_3d = load_scene_ron(&second.scene_3d).expect("reload 3D scene");
    let reloaded_2d = load_scene_ron(&second.scene_2d).expect("reload 2D scene");
    assert!(reloaded_3d.entity_count() >= 18);
    assert!(reloaded_2d.entity_count() >= 18);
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
