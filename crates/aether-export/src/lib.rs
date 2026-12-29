//! Multi-platform export pipeline for Aether Engine.

mod config;
mod error;
mod pipeline;
mod templates;
mod toolchain;

pub use config::{
    ExportConfig, ExportProfile, ExportReport, ExportTarget, LaunchManifest, PakCompressionPreset,
};
pub use error::ExportError;
pub use pipeline::ExportPipeline;
pub use toolchain::{probe_target_toolchain, ToolchainReadiness};

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use aether_pak::{CompressionMethod, PakArchive, PAK_HEADER_SIZE, PAK_MAGIC};

    use super::*;

    static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "aether_export_test_{}_{}_{}",
                std::process::id(),
                label,
                id
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn create_sample_assets(root: &Path) {
        fs::create_dir_all(root.join("scenes")).expect("mkdir scenes");
        fs::create_dir_all(root.join("scripts")).expect("mkdir scripts");
        fs::write(
            root.join("scenes/showcase.aether.ron"),
            "(entities: [(\"Hero\"), (\"Camera\")])\n".repeat(40),
        )
        .expect("write scene");
        fs::write(
            root.join("scripts/orbit.rhai"),
            "fn on_update(dt) { /* spin */ }\n".repeat(20),
        )
        .expect("write script");
    }

    fn base_config(assets_dir: PathBuf, output_dir: PathBuf, target: ExportTarget) -> ExportConfig {
        ExportConfig {
            app_name: "Starlight Demo".to_string(),
            app_id: "com.aether.starlight".to_string(),
            version: "1.2.3".to_string(),
            entry_scene: "scenes/showcase.aether.ron".to_string(),
            assets_dir,
            output_dir,
            target,
            profile: ExportProfile::Release,
            compression: PakCompressionPreset::FastLz4,
            window_width: 1280,
            window_height: 720,
            fullscreen: false,
            compile_binary: false,
            include_debug_symbols: false,
        }
    }

    #[cfg(unix)]
    fn is_executable_mode(path: &Path) -> bool {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(path).expect("metadata").permissions().mode();
        mode & 0o111 == 0o111
    }

    #[test]
    fn export_config_ron_round_trip_and_presets() {
        let tmp = TempDir::new("ron_roundtrip");
        let cfg_path = tmp.path().join("nested/game.export.ron");

        let mut cfg = ExportConfig::preset_showcase_linux();
        assert_eq!(cfg.target, ExportTarget::LinuxX64);
        assert_eq!(cfg.app_slug(), "aether-showcase");
        cfg.app_name = "My Cool Game: Edition #2!".to_string();
        cfg.fullscreen = true;
        cfg.save_ron(&cfg_path).expect("save ron");

        let loaded = ExportConfig::load_ron(&cfg_path).expect("load ron");
        assert_eq!(loaded, cfg);
        assert_eq!(loaded.app_slug(), "my-cool-game-edition-2");

        let web_cfg = ExportConfig::preset_showcase_webgpu();
        assert_eq!(web_cfg.target, ExportTarget::WebAssemblyWebGpu);
        assert_eq!(web_cfg.compression, PakCompressionPreset::CompactDeflate);
    }

    #[test]
    fn app_slug_falls_back_when_name_has_no_alnum() {
        let mut cfg = ExportConfig::preset_showcase_linux();
        cfg.app_name = "___ --- !!!".to_string();
        assert_eq!(cfg.app_slug(), "aether-app");
    }

    #[test]
    fn target_metadata_and_compression_preset_mappings() {
        assert_eq!(ExportTarget::ALL.len(), 5);
        for target in ExportTarget::ALL {
            assert!(!target.display_name().is_empty());
            assert!(!target.triple().is_empty());
            assert!(!target.short_id().is_empty());
            assert!(!target.executable_name("demo").is_empty());
        }
        assert_eq!(ExportTarget::LinuxX64.executable_name("demo"), "demo");
        assert_eq!(ExportTarget::WindowsX64.executable_name("demo"), "demo.exe");
        assert_eq!(ExportTarget::MacOsArm64.executable_name("demo"), "demo");
        assert_eq!(ExportTarget::MacOsX64.executable_name("demo"), "demo");
        assert_eq!(
            ExportTarget::WebAssemblyWebGpu.executable_name("demo"),
            "demo.wasm"
        );
        assert!(ExportTarget::ALL.contains(&ExportTarget::host_native()));

        assert_eq!(ExportProfile::ALL.len(), 2);
        assert_eq!(ExportProfile::Debug.label(), "Debug");
        assert_eq!(ExportProfile::Release.label(), "Release");

        assert_eq!(PakCompressionPreset::ALL.len(), 3);
        assert_eq!(
            PakCompressionPreset::FastLz4.to_method(),
            CompressionMethod::Lz4
        );
        assert_eq!(
            PakCompressionPreset::CompactDeflate.to_method(),
            CompressionMethod::Deflate
        );
        assert_eq!(
            PakCompressionPreset::Uncompressed.to_method(),
            CompressionMethod::Store
        );
    }

    #[test]
    fn validation_rejects_empty_app_name_and_empty_scene() {
        let tmp = TempDir::new("val_empty");
        let assets = tmp.path().join("assets");
        create_sample_assets(&assets);

        let mut cfg = base_config(assets.clone(), tmp.path().join("out"), ExportTarget::LinuxX64);
        cfg.app_name = "   ".to_string();
        assert!(matches!(
            ExportPipeline::export(&cfg),
            Err(ExportError::Validation(_))
        ));

        let mut cfg2 = base_config(assets, tmp.path().join("out2"), ExportTarget::LinuxX64);
        cfg2.entry_scene = "".to_string();
        assert!(matches!(
            ExportPipeline::export(&cfg2),
            Err(ExportError::Validation(_))
        ));
    }

    #[test]
    fn validation_rejects_zero_window_dimensions_and_traversal() {
        let tmp = TempDir::new("val_dims");
        let assets = tmp.path().join("assets");
        create_sample_assets(&assets);

        let mut cfg = base_config(assets.clone(), tmp.path().join("out"), ExportTarget::LinuxX64);
        cfg.window_width = 0;
        assert!(matches!(
            ExportPipeline::export(&cfg),
            Err(ExportError::Validation(_))
        ));

        let mut cfg2 = base_config(assets.clone(), tmp.path().join("out2"), ExportTarget::LinuxX64);
        cfg2.window_height = 0;
        assert!(matches!(
            ExportPipeline::export(&cfg2),
            Err(ExportError::Validation(_))
        ));

        let mut cfg3 = base_config(assets, tmp.path().join("out3"), ExportTarget::LinuxX64);
        cfg3.entry_scene = "../outside.aether.ron".to_string();
        assert!(matches!(
            ExportPipeline::export(&cfg3),
            Err(ExportError::Validation(_))
        ));
    }

    #[test]
    fn validation_reports_missing_assets_dir_and_missing_entry_scene() {
        let tmp = TempDir::new("val_missing");
        let missing_assets = tmp.path().join("does_not_exist");
        let cfg = base_config(
            missing_assets,
            tmp.path().join("out"),
            ExportTarget::LinuxX64,
        );
        assert!(matches!(
            ExportPipeline::export(&cfg),
            Err(ExportError::MissingAssetsDir(_))
        ));

        let assets = tmp.path().join("assets");
        create_sample_assets(&assets);
        let mut cfg2 = base_config(assets, tmp.path().join("out2"), ExportTarget::LinuxX64);
        cfg2.entry_scene = "scenes/missing.aether.ron".to_string();
        assert!(matches!(
            ExportPipeline::export(&cfg2),
            Err(ExportError::MissingEntryScene(_))
        ));
    }

    #[test]
    fn non_scene_entry_path_emits_asset_kind_warning() {
        let tmp = TempDir::new("warn_non_scene");
        let assets = tmp.path().join("assets");
        create_sample_assets(&assets);

        let mut cfg = base_config(assets, tmp.path().join("out"), ExportTarget::LinuxX64);
        cfg.entry_scene = "scripts/orbit.rhai".to_string();

        let report = ExportPipeline::export(&cfg).expect("export succeeds with warning");
        assert!(report.verify_report.ok);
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("AssetKind::Scene") && w.contains("Script")),
            "expected AssetKind warning, got: {:?}",
            report.warnings
        );
    }

    #[test]
    fn export_linux_x64_stages_verified_pak_and_launchers() {
        let tmp = TempDir::new("linux");
        let assets = tmp.path().join("assets");
        create_sample_assets(&assets);
        let out = tmp.path().join("export_linux");

        let cfg = base_config(assets, out.clone(), ExportTarget::LinuxX64);
        let report = ExportPipeline::export(&cfg).expect("linux export");
        assert_eq!(report.target, ExportTarget::LinuxX64);
        assert!(report.verify_report.ok);
        assert_eq!(report.pak_stats.entry_count, 2);
        assert!(!report.binary_bundled);
        assert_eq!(report.pak_path, out.join("game.aetherpak"));

        let archive = PakArchive::open(&report.pak_path).expect("open pak");
        assert!(archive.contains("scenes/showcase.aether.ron"));
        assert!(archive.verify_all().expect("verify").ok);

        let launch_text = fs::read_to_string(out.join("aether_launch.ron")).expect("read manifest");
        let launch: LaunchManifest = ron::from_str(&launch_text).expect("parse manifest");
        assert_eq!(launch.app_name, "Starlight Demo");
        assert_eq!(launch.target_triple, "x86_64-unknown-linux-gnu");
        assert_eq!(launch.pak_entry_count, 2);
        assert_eq!(launch.pak_size_bytes, report.pak_stats.archive_size_bytes);

        let run_sh = out.join("run.sh");
        let run_sh_text = fs::read_to_string(&run_sh).expect("read run.sh");
        assert!(run_sh_text.contains("--pak \"$PAK_PATH\""));
        assert!(run_sh_text.contains("--scene 'scenes/showcase.aether.ron'"));
        assert!(run_sh_text.contains("starlight-demo"));
        #[cfg(unix)]
        assert!(is_executable_mode(&run_sh));

        let desktop = fs::read_to_string(out.join("starlight-demo.desktop")).expect("desktop");
        assert!(desktop.contains("[Desktop Entry]"));
        assert!(desktop.contains("Name=Starlight Demo"));
        assert!(desktop.contains("Exec=./run.sh"));
    }

    #[test]
    fn export_windows_x64_stages_bat_dpi_manifest_and_ps1() {
        let tmp = TempDir::new("windows");
        let assets = tmp.path().join("assets");
        create_sample_assets(&assets);
        let out = tmp.path().join("export_win");

        let mut cfg = base_config(assets, out.clone(), ExportTarget::WindowsX64);
        cfg.compression = PakCompressionPreset::Uncompressed;
        let report = ExportPipeline::export(&cfg).expect("windows export");
        assert!(report.verify_report.ok);
        assert_eq!(report.pak_stats.stored_count, 2);

        let bat = fs::read_to_string(out.join("launch.bat")).expect("launch.bat");
        assert!(bat.contains("game.aetherpak"));
        assert!(bat.contains("scenes/showcase.aether.ron"));
        assert!(bat.contains("starlight-demo.exe"));

        let manifest_xml =
            fs::read_to_string(out.join("starlight-demo.exe.manifest")).expect("exe manifest");
        assert!(manifest_xml.contains("PerMonitorV2"));
        assert!(manifest_xml.contains("com.aether.starlight"));
        assert!(manifest_xml.contains("version=\"1.2.3.0\""));

        let ps1 = fs::read_to_string(out.join("build-windows.ps1")).expect("ps1");
        assert!(ps1.contains("x86_64-pc-windows-msvc"));
        assert!(ps1.contains("--release"));
        assert!(ps1.contains("starlight-demo.exe"));
    }

    #[test]
    fn export_macos_arm64_and_x64_stage_app_bundle_layout() {
        for (target, expected_arch, expected_triple) in [
            (ExportTarget::MacOsArm64, "arm64", "aarch64-apple-darwin"),
            (ExportTarget::MacOsX64, "x86_64", "x86_64-apple-darwin"),
        ] {
            let tmp = TempDir::new(target.short_id());
            let assets = tmp.path().join("assets");
            create_sample_assets(&assets);
            let out = tmp.path().join("export_mac");

            let cfg = base_config(assets, out.clone(), target);
            let report = ExportPipeline::export(&cfg).expect("mac export");
            assert!(report.verify_report.ok);

            let contents = out.join("Starlight Demo.app/Contents");
            let expected_pak = contents.join("Resources/game.aetherpak");
            assert_eq!(report.pak_path, expected_pak);
            assert!(contents.join("Resources/aether_launch.ron").is_file());

            let plist = fs::read_to_string(contents.join("Info.plist")).expect("Info.plist");
            assert!(plist.contains("<key>CFBundleIdentifier</key>"));
            assert!(plist.contains("<string>com.aether.starlight</string>"));
            assert!(plist.contains(&format!("<string>{expected_arch}</string>")));
            assert!(plist.contains(&format!("<string>{expected_triple}</string>")));
            assert!(plist.contains("<string>launch.command</string>"));

            let launch_cmd = contents.join("MacOS/launch.command");
            let launch_text = fs::read_to_string(&launch_cmd).expect("launch.command");
            assert!(launch_text.contains("$RESOURCES_DIR/game.aetherpak"));
            assert!(launch_text.contains("--scene 'scenes/showcase.aether.ron'"));
            #[cfg(unix)]
            assert!(is_executable_mode(&launch_cmd));
        }
    }

    #[test]
    fn export_webgpu_stages_html_loader_js_manifest_and_scripts() {
        let tmp = TempDir::new("webgpu");
        let assets = tmp.path().join("assets");
        create_sample_assets(&assets);
        let out = tmp.path().join("export_web");

        let mut cfg = base_config(assets, out.clone(), ExportTarget::WebAssemblyWebGpu);
        cfg.compression = PakCompressionPreset::CompactDeflate;
        cfg.app_name = "Starlight & Shadow".to_string();
        let report = ExportPipeline::export(&cfg).expect("webgpu export");
        assert!(report.verify_report.ok);
        assert!(report.pak_stats.deflate_count >= 1);

        let pak_bytes = fs::read(&report.pak_path).expect("read pak bytes");
        assert!(pak_bytes.len() >= PAK_HEADER_SIZE);
        assert_eq!(&pak_bytes[0..8], &PAK_MAGIC);

        let html = fs::read_to_string(out.join("index.html")).expect("index.html");
        assert!(html.contains("Starlight &amp; Shadow"));
        assert!(html.contains("aether-canvas"));
        assert!(html.contains("fps-hud"));
        assert!(html.contains("aether_webgpu_loader.js"));
        assert!(html.contains("manifest.webmanifest"));
        assert!(!html.contains("https://"));

        let js = fs::read_to_string(out.join("aether_webgpu_loader.js")).expect("loader js");
        assert!(js.contains("AETHPAK\\0"));
        assert!(js.contains("PAK_HEADER_SIZE = 40"));
        assert!(js.contains("getBigUint64(16, true)"));
        assert!(js.contains("getBigUint64(24, true)"));
        assert!(js.contains("navigator.gpu"));
        assert!(js.contains("bootstrapWasmRuntime"));

        let webmanifest =
            fs::read_to_string(out.join("manifest.webmanifest")).expect("webmanifest");
        assert!(webmanifest.contains("\"name\": \"Starlight & Shadow\""));
        assert!(webmanifest.contains("\"display\": \"standalone\""));

        let build_sh = out.join("build-wasm.sh");
        let build_text = fs::read_to_string(&build_sh).expect("build-wasm.sh");
        assert!(build_text.contains("wasm32-unknown-unknown"));
        assert!(build_text.contains("wasm-bindgen"));
        #[cfg(unix)]
        assert!(is_executable_mode(&build_sh));

        let serve_sh = out.join("serve.sh");
        let serve_text = fs::read_to_string(&serve_sh).expect("serve.sh");
        assert!(serve_text.contains("Cross-Origin-Opener-Policy"));
        assert!(serve_text.contains("application/wasm"));
        #[cfg(unix)]
        assert!(is_executable_mode(&serve_sh));
    }

    #[test]
    fn probe_target_toolchain_never_panics_for_any_target() {
        for target in ExportTarget::ALL {
            let status = probe_target_toolchain(target);
            match status {
                ToolchainReadiness::Ready { detail } => assert!(!detail.is_empty()),
                ToolchainReadiness::MissingRustupTarget {
                    target_triple,
                    install_cmd,
                } => {
                    assert_eq!(target_triple, target.triple());
                    assert!(install_cmd.contains(target.triple()));
                }
                ToolchainReadiness::CrossLinkerNeeded {
                    target_triple,
                    notes,
                } => {
                    assert_eq!(target_triple, target.triple());
                    assert!(!notes.is_empty());
                }
            }
        }
    }
}
