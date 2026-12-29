//! Aether Engine standalone zero-editor game runtime library.

pub mod host_bridge;
pub mod runner;
pub mod showcase;
pub mod window;

pub use host_bridge::{script_value_to_payload, SceneScriptHost};
pub use runner::{
    default_assets_root, default_scene_path, detect_2d_mode, infer_assets_root, GameRunner,
    RunnerConfig,
};
pub use showcase::{
    build_carved_highland_valley, build_demo_2d_scene, build_demo_3d_scene, build_demo_world_scene,
    build_gold_crate_variant_prefab, build_physics_crate_prefab, demo_beacon_2d_rhai,
    demo_orbit_light_rhai, write_showcase_assets, ShowcaseAssetPaths,
};
pub use window::run_windowed;

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use aether_audio::AudioEngine;
    use aether_pak::{CompressionMethod, PakBuilder};
    use aether_scene::{Scene, Transform, WasmScriptRef};
    use aether_wasm::demo_orbital_beacon_wat;
    use glam::Vec3;
    use uuid::Uuid;

    use super::*;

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

    #[test]
    fn wasm_script_component_executes_in_game_runner() {
        let tmp = TempDir::new("aether_runtime_wasm_test");
        let scripts_dir = tmp.0.join("scripts");
        fs::create_dir_all(&scripts_dir).expect("create scripts dir");
        fs::write(
            scripts_dir.join("orbital_beacon.wat"),
            demo_orbital_beacon_wat(),
        )
        .expect("write orbital_beacon.wat");

        let mut scene = Scene::new("wasm_test");
        let beacon = scene.spawn_entity("OrbitalBeacon");
        let start_pos = Vec3::new(6.0, 5.5, -4.0);
        let _ = scene.world.insert_one(beacon, Transform::from_position(start_pos));
        let _ = scene.world.insert_one(
            beacon,
            WasmScriptRef {
                path: "scripts/orbital_beacon.wat".to_string(),
                enabled: true,
                fuel_budget: 500_000,
            },
        );

        let mut runner = GameRunner::from_scene_with_audio(
            scene,
            tmp.0.clone(),
            false,
            1.0 / 60.0,
            AudioEngine::new_headless(),
        );
        runner.start();
        assert_eq!(runner.wasm_module_count(), 1);

        let mut saw_wasm_pulse = false;
        for _ in 0..30 {
            runner.step_fixed(1.0 / 60.0);
            if runner.signals.peek().iter().any(|s| s.name == "wasm_pulse") {
                saw_wasm_pulse = true;
            }
        }

        let end_pos = runner.scene.world.get::<&Transform>(beacon).unwrap().position;
        assert!(
            end_pos.distance(start_pos) > 0.5,
            "expected WASM script to move entity: start={start_pos:?} end={end_pos:?}"
        );
        assert!(saw_wasm_pulse, "expected WASM script to emit 'wasm_pulse' signal");
    }

    #[test]
    fn headless_runtime_boots_and_renders_directly_from_compressed_aetherpak() {
        let tmp = TempDir::new("aether_runtime_pak_boot");
        let staged_assets = tmp.0.join("staged_assets");
        write_showcase_assets(&staged_assets).expect("write showcase assets");

        let pak_path = tmp.0.join("game.aetherpak");
        let mut builder = PakBuilder::new();
        builder
            .add_directory(&staged_assets, CompressionMethod::Lz4)
            .expect("pack showcase assets");
        let pak_stats = builder.write_to_file(&pak_path).expect("write game.aetherpak");
        assert!(pak_stats.entry_count > 0);

        let nonexistent_assets = tmp.0.join("does_not_exist_loose_assets");
        let screenshot_path = tmp.0.join("pak_boot.png");
        let cfg = RunnerConfig {
            scene_path: Some(PathBuf::from("scenes/demo_world.aether.ron")),
            assets_root: Some(nonexistent_assets),
            pak_path: Some(pak_path),
            width: 320,
            height: 180,
            ..Default::default()
        };

        let mut runner = GameRunner::from_config_headless(&cfg).expect("boot runner from pak");
        assert!(runner.pak_entry_count() > 0);
        let beacon = runner
            .scene
            .find_by_name("WasmOrbitalBeacon")
            .expect("WasmOrbitalBeacon entity in demo_world");
        let start_pos = runner.scene.world.get::<&Transform>(beacon).unwrap().position;

        let stats = runner
            .run_headless(6, cfg.width, cfg.height, Some(&screenshot_path))
            .expect("run headless from pak");
        assert!(runner.wasm_module_count() >= 1);

        let end_pos = runner.scene.world.get::<&Transform>(beacon).unwrap().position;
        assert!(
            end_pos.distance(start_pos) > 0.1,
            "expected WasmOrbitalBeacon to move during pak-only run: start={start_pos:?} end={end_pos:?}"
        );
        assert!(
            !runner.last_gpu_timings().is_empty(),
            "expected non-empty GPU pass timings after flush"
        );
        assert!(
            runner.last_render_stats().gpu_passes_timed > 0,
            "expected last_render_stats().gpu_passes_timed > 0, got {:?}",
            runner.last_render_stats()
        );
        assert!(stats.draw_calls > 0 && stats.gpu_passes_timed > 0);

        let img = image::open(&screenshot_path)
            .expect("open screenshot PNG")
            .to_rgba8();
        assert_eq!(img.dimensions(), (cfg.width, cfg.height));
        let non_black = img
            .pixels()
            .any(|p| p.0[0] > 8 || p.0[1] > 8 || p.0[2] > 8);
        assert!(non_black, "expected non-blank rendered PNG from pak boot");
    }
}
