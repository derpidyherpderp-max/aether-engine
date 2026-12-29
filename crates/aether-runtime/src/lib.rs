//! Aether Engine standalone zero-editor game runtime library.

pub mod host_bridge;
pub mod runner;
pub mod showcase;
pub mod visual_regression;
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
pub use visual_regression::{
    compute_image_metrics, run_visual_regression, VisualCaseMetrics, VisualRegressionReport,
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

    #[test]
    fn headless_multi_pie_loopback_replicates_and_reconciles() {
        use aether_scene::{NetworkAuthority, NetworkIdentity, NetworkSyncState};

        let world_scene = build_demo_world_scene();
        let net_entities: Vec<(String, NetworkIdentity, NetworkSyncState)> = world_scene
            .world
            .query::<(&aether_scene::Name, &NetworkIdentity, &NetworkSyncState)>()
            .iter()
            .map(|(n, id, sync)| (n.0.clone(), id.clone(), sync.clone()))
            .collect();
        assert_eq!(
            net_entities.len(),
            4,
            "demo_world should contain exactly 4 NetworkIdentity entities, got {net_entities:?}"
        );
        for (name, expected_id, expected_auth, expected_rate) in [
            ("Guard_Alpha", 101u64, NetworkAuthority::Server, 20u32),
            ("Guard_Beta", 102u64, NetworkAuthority::Server, 20u32),
            ("Guard_Gamma", 103u64, NetworkAuthority::Server, 20u32),
            ("WasmOrbitalBeacon", 201u64, NetworkAuthority::SharedCoDev, 30u32),
        ] {
            let found = net_entities
                .iter()
                .find(|(n, _, _)| n == name)
                .unwrap_or_else(|| panic!("missing NetworkIdentity on {name}"));
            assert_eq!(found.1.net_id, expected_id);
            assert_eq!(found.1.authority, expected_auth);
            assert!(found.1.replicate_transform);
            assert_eq!(found.2.send_rate_hz, expected_rate);
        }

        let tmp = TempDir::new("aether_runtime_multipie_test");
        let staged_assets = tmp.0.join("assets");
        let paths = write_showcase_assets(&staged_assets).expect("write showcase assets");
        assert!(paths.net_multiplayer_session.is_file());

        let cfg = RunnerConfig {
            scene_path: Some(paths.scene_world),
            assets_root: Some(staged_assets),
            net_multi_pie_clients: Some(3),
            width: 320,
            height: 180,
            ..Default::default()
        };
        let mut runner = GameRunner::from_config_headless(&cfg).expect("boot Multi-PIE runner");
        assert!(runner.is_net_active());
        assert_eq!(runner.net_peer_count(), 3);

        let _stats = runner
            .run_headless(20, cfg.width, cfg.height, None)
            .expect("run 20 headless Multi-PIE frames");

        assert_eq!(runner.net_peer_count(), 3);
        let (tx, rx) = runner.net_packet_totals();
        assert!(tx > 0 && rx > 0, "expected non-zero UDP packets: tx={tx} rx={rx}");
        assert!(
            runner.net_lag_comp_shots() >= 1,
            "expected automated lag-compensated shot to fire during Multi-PIE run"
        );
        let hit = runner
            .net_last_hit()
            .expect("expected a valid lag-compensation shot result");
        assert!(
            hit.rewound_ms >= 0.0,
            "expected valid non-negative rewind duration in shot result: {hit:?}"
        );
        assert!(
            runner.net_rtt_ms() > 0.0,
            "expected positive RTT telemetry under broadband emulation, got {}",
            runner.net_rtt_ms()
        );
    }

    #[test]
    fn net_server_and_client_replicate_demo_world_entities_over_udp() {
        let tmp = TempDir::new("aether_runtime_server_client_test");
        let staged_assets = tmp.0.join("assets");
        let paths = write_showcase_assets(&staged_assets).expect("write showcase assets");

        let server_cfg = RunnerConfig {
            scene_path: Some(paths.scene_world.clone()),
            assets_root: Some(staged_assets.clone()),
            net_server_bind: Some("127.0.0.1:0".to_string()),
            ..Default::default()
        };
        let mut server = GameRunner::from_config_headless(&server_cfg).expect("start net server");
        let server_addr = server
            .net_server_local_addr()
            .expect("bound server addr")
            .to_string();

        let client_cfg = RunnerConfig {
            scene_path: Some(paths.scene_world),
            assets_root: Some(staged_assets),
            net_client_connect: Some(server_addr),
            ..Default::default()
        };
        let mut client = GameRunner::from_config_headless(&client_cfg).expect("start net client");

        // Move Guard_Alpha on the authoritative server (disable its AI steering so the test
        // isolates network replication cleanly) and step both endpoints.
        let alpha_server = server.scene.find_by_name("Guard_Alpha").expect("server Guard_Alpha");
        let alpha_client = client.scene.find_by_name("Guard_Alpha").expect("client Guard_Alpha");
        if let Ok(mut nav) = server
            .scene
            .world
            .get::<&mut aether_scene::NavAgentComponent>(alpha_server)
        {
            nav.active = false;
        }
        if let Ok(mut nav) = client
            .scene
            .world
            .get::<&mut aether_scene::NavAgentComponent>(alpha_client)
        {
            nav.active = false;
        }
        let target_pos = Vec3::new(12.5, 4.25, -7.75);
        server
            .scene
            .world
            .get::<&mut Transform>(alpha_server)
            .unwrap()
            .position = target_pos;
        server.scene.propagate_transforms();

        for _ in 0..16 {
            server.step_fixed(1.0 / 60.0);
            client.step_fixed(1.0 / 60.0);
        }

        assert_eq!(server.net_peer_count(), 1);
        assert_eq!(client.net_peer_count(), 1);
        let client_pos = client
            .scene
            .world
            .get::<&Transform>(alpha_client)
            .unwrap()
            .position;
        assert!(
            client_pos.distance(target_pos) < 1e-3,
            "expected client Guard_Alpha replicated to {target_pos:?}, got {client_pos:?}"
        );
    }

    #[test]
    fn compute_image_metrics_detects_blank_and_identical_images() {
        let w = 16u32;
        let h = 16u32;
        let blank = vec![0u8; (w * h * 4) as usize];
        let blank_m = compute_image_metrics(&blank, w, h, None, "blank");
        assert!(!blank_m.passed, "blank image must fail metrics: {blank_m:?}");
        assert!(blank_m.luma_stddev < 5.0);
        assert_eq!(blank_m.unique_color_buckets, 1);
        assert!((blank_m.dark_ratio - 1.0).abs() < 1e-6);

        // Build a rich multi-color gradient covering >= 16 quantized color buckets.
        let mut rich = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let r = (x * 17) as u8;
                let g = (y * 17) as u8;
                let b = (((x + y) * 8) & 0xFF) as u8;
                rich.extend_from_slice(&[r, g, b, 255]);
            }
        }

        let same_m = compute_image_metrics(&rich, w, h, Some(&rich), "identical");
        assert!(same_m.passed, "identical rich image must pass: {same_m:?}");
        assert!(same_m.luma_stddev >= 5.0);
        assert!(same_m.unique_color_buckets >= 16);
        assert_eq!(same_m.rmse_vs_ref, Some(0.0));
        assert_eq!(same_m.psnr_db, Some(100.0));

        // Drastically inverted reference must fail the RMSE > 28.0 threshold.
        let inverted: Vec<u8> = rich
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|px| [255 - px[0], 255 - px[1], 255 - px[2], 255])
            .collect();
        let diff_m = compute_image_metrics(&rich, w, h, Some(&inverted), "diverged");
        assert!(!diff_m.passed, "inverted reference must fail RMSE: {diff_m:?}");
        assert!(diff_m.rmse_vs_ref.unwrap() > 28.0);
        assert!(diff_m.psnr_db.unwrap() < 25.0);

        // Short/mismatched buffer must fail cleanly without panicking.
        let bad_len = compute_image_metrics(&[1, 2, 3], w, h, None, "bad_len");
        assert!(!bad_len.passed);
    }

    #[test]
    fn visual_regression_suite_passes_for_all_four_starter_kits() {
        use aether_templates::StarterTemplate;

        let tmp = TempDir::new("aether_runtime_starter_visual_qa");
        let width = 640u32;
        let height = 360u32;

        for template in StarterTemplate::ALL {
            let mut runner = GameRunner::from_starter_template(template, 1.0 / 60.0, true);
            assert!(runner.input_map().find_conflicts().is_empty());
            assert!(runner.loaded_ui_document_name().is_some());
            assert!(runner.rhai.has_script("scripts/gameplay.rhai"));
            assert_eq!(runner.is_2d_mode(), template.is_2d());

            let out_png = tmp.0.join(format!("starter_{}.png", template.id()));
            let stats = runner
                .run_headless(4, width, height, Some(&out_png))
                .unwrap_or_else(|e| panic!("headless run failed for {}: {e}", template.id()));
            assert!(
                stats.draw_calls > 0,
                "expected draw_calls > 0 for {}, got {stats:?}",
                template.id()
            );
            assert!(
                stats.ui_quads > 0,
                "expected ui_quads > 0 for {}, got {stats:?}",
                template.id()
            );

            let img = image::open(&out_png)
                .unwrap_or_else(|e| panic!("decode PNG for {}: {e}", template.id()))
                .to_rgba8();
            assert_eq!(img.dimensions(), (width, height));

            let metrics = compute_image_metrics(
                img.as_raw(),
                width,
                height,
                None,
                template.id(),
            );
            assert!(
                metrics.passed,
                "starter kit '{}' failed visual quality gate: {metrics:?}",
                template.id()
            );
        }
    }
}
