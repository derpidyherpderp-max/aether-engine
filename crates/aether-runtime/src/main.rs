//! Aether Engine standalone game runtime CLI entrypoint.

use std::path::PathBuf;

use aether_export::{ExportConfig, ExportPipeline, ExportTarget, PakCompressionPreset};
use aether_render::{RenderPath, ShadingMode};
use aether_runtime::{
    run_visual_regression, run_windowed, write_showcase_assets, GameRunner, RunnerConfig,
};
use aether_templates::StarterTemplate;
use anyhow::{bail, Context, Result};

struct CliArgs {
    config: RunnerConfig,
    template: Option<StarterTemplate>,
    render_path_explicit: bool,
    headless_frames: Option<u32>,
    screenshot: Option<PathBuf>,
    visual_regression: Option<PathBuf>,
    visual_ref: Option<PathBuf>,
    export_showcase: Option<PathBuf>,
    export_target: Option<ExportTarget>,
    export_out: Option<PathBuf>,
    export_compression: PakCompressionPreset,
}

fn parse_template(val: &str) -> Result<StarterTemplate> {
    StarterTemplate::from_cli_id(val).ok_or_else(|| {
        anyhow::anyhow!(
            "invalid --template value '{val}' (expected: fps | third-person | platformer-2d | top-down-rpg)"
        )
    })
}

fn parse_render_path(val: &str) -> Result<RenderPath> {
    match val.to_ascii_lowercase().as_str() {
        "forward" | "forward+" | "forward_plus" | "forwardplus" => Ok(RenderPath::ForwardPlus),
        "deferred" => Ok(RenderPath::Deferred),
        _ => bail!("invalid --render-path value '{val}' (expected: forward | deferred)"),
    }
}

fn parse_shading_mode(val: &str) -> Result<ShadingMode> {
    match val.to_ascii_lowercase().as_str() {
        "lit" => Ok(ShadingMode::Lit),
        "wireframe" => Ok(ShadingMode::Wireframe),
        "unlit" => Ok(ShadingMode::Unlit),
        "normals" => Ok(ShadingMode::Normals),
        "meshlets" => Ok(ShadingMode::Meshlets),
        "gi" | "global_illumination" | "global-illumination" => {
            Ok(ShadingMode::GlobalIllumination)
        }
        _ => bail!(
            "invalid --shading-mode value '{val}' (expected: lit | wireframe | unlit | normals | meshlets | gi)"
        ),
    }
}

fn parse_export_target(val: &str) -> Result<ExportTarget> {
    match val.to_ascii_lowercase().as_str() {
        "linux" | "linux-x64" => Ok(ExportTarget::LinuxX64),
        "windows" | "windows-x64" | "win64" => Ok(ExportTarget::WindowsX64),
        "macos-arm64" | "darwin-arm64" => Ok(ExportTarget::MacOsArm64),
        "macos-x64" | "darwin-x64" => Ok(ExportTarget::MacOsX64),
        "webgpu" | "wasm" | "wasm32" | "wasm32-webgpu" => Ok(ExportTarget::WebAssemblyWebGpu),
        _ => bail!(
            "invalid --export value '{val}' (expected: linux | windows | macos-arm64 | macos-x64 | webgpu)"
        ),
    }
}

fn parse_export_compression(val: &str) -> Result<PakCompressionPreset> {
    match val.to_ascii_lowercase().as_str() {
        "lz4" | "fast" | "fast-lz4" => Ok(PakCompressionPreset::FastLz4),
        "deflate" | "compact" | "compact-deflate" => Ok(PakCompressionPreset::CompactDeflate),
        "store" | "none" | "uncompressed" => Ok(PakCompressionPreset::Uncompressed),
        _ => bail!("invalid --export-compression value '{val}' (expected: lz4 | deflate | store)"),
    }
}

fn normalize_export_entry_scene(scene_path: &std::path::Path, assets_dir: &std::path::Path) -> String {
    if let Ok(stripped) = scene_path.strip_prefix(assets_dir) {
        return stripped.to_string_lossy().replace('\\', "/");
    }
    scene_path.to_string_lossy().replace('\\', "/")
}

fn parse_args() -> Result<CliArgs> {
    let mut config = RunnerConfig::default();
    let mut template = None;
    let mut render_path_explicit = false;
    let mut headless_frames = None;
    let mut screenshot = None;
    let mut visual_regression = None;
    let mut visual_ref = None;
    let mut export_showcase = None;
    let mut export_target = None;
    let mut export_out = None;
    let mut export_compression = PakCompressionPreset::FastLz4;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--scene" => {
                let val = args.next().ok_or_else(|| anyhow::anyhow!("--scene requires a path"))?;
                config.scene_path = Some(PathBuf::from(val));
            }
            "--template" => {
                let val = args.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "--template requires fps|third-person|platformer-2d|top-down-rpg"
                    )
                })?;
                template = Some(parse_template(&val)?);
            }
            "--visual-regression" => {
                let val = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--visual-regression requires an output dir"))?;
                visual_regression = Some(PathBuf::from(val));
            }
            "--visual-ref" => {
                let val = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--visual-ref requires a reference PNG dir"))?;
                visual_ref = Some(PathBuf::from(val));
            }
            "--assets-root" => {
                let val = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--assets-root requires a path"))?;
                config.assets_root = Some(PathBuf::from(val));
            }
            "--pak" => {
                let val = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--pak requires an .aetherpak archive path"))?;
                config.pak_path = Some(PathBuf::from(val));
            }
            "--plugin" => {
                let val = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--plugin requires a shared library path"))?;
                config.plugin_paths.push(PathBuf::from(val));
            }
            "--net-server" => {
                let val = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--net-server requires a bind address (e.g. 127.0.0.1:7777)"))?;
                config.net_server_bind = Some(val);
            }
            "--net-client" => {
                let val = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--net-client requires a server address (e.g. 127.0.0.1:7777)"))?;
                config.net_client_connect = Some(val);
            }
            "--net-multi-pie" => {
                let val = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--net-multi-pie requires a client count (2..=4)"))?;
                let count: usize = val
                    .parse()
                    .map_err(|_| anyhow::anyhow!("invalid --net-multi-pie value: {val}"))?;
                config.net_multi_pie_clients = Some(count.clamp(2, 4));
            }
            "--export" => {
                let val = args.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "--export requires linux|windows|macos-arm64|macos-x64|webgpu"
                    )
                })?;
                export_target = Some(parse_export_target(&val)?);
            }
            "--export-out" => {
                let val = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--export-out requires a directory path"))?;
                export_out = Some(PathBuf::from(val));
            }
            "--export-compression" => {
                let val = args.next().ok_or_else(|| {
                    anyhow::anyhow!("--export-compression requires lz4|deflate|store")
                })?;
                export_compression = parse_export_compression(&val)?;
            }
            "--headless-frames" => {
                let val = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--headless-frames requires an integer"))?;
                let frames: u32 = val
                    .parse()
                    .map_err(|_| anyhow::anyhow!("invalid --headless-frames value: {val}"))?;
                headless_frames = Some(frames);
            }
            "--screenshot" => {
                let val = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--screenshot requires an output PNG path"))?;
                screenshot = Some(PathBuf::from(val));
            }
            "--width" => {
                let val = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--width requires a positive integer"))?;
                let w: u32 = val
                    .parse()
                    .map_err(|_| anyhow::anyhow!("invalid --width value: {val}"))?;
                if w == 0 {
                    bail!("--width must be > 0");
                }
                config.width = w;
            }
            "--height" => {
                let val = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--height requires a positive integer"))?;
                let h: u32 = val
                    .parse()
                    .map_err(|_| anyhow::anyhow!("invalid --height value: {val}"))?;
                if h == 0 {
                    bail!("--height must be > 0");
                }
                config.height = h;
            }
            "--render-path" => {
                let val = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--render-path requires forward or deferred"))?;
                config.render_path = parse_render_path(&val)?;
                render_path_explicit = true;
            }
            "--shading-mode" => {
                let val = args.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "--shading-mode requires lit|wireframe|unlit|normals|meshlets|gi"
                    )
                })?;
                config.shading_mode = parse_shading_mode(&val)?;
            }
            "--show-grid" => {
                config.show_grid = true;
            }
            "--show-navmesh" => {
                config.show_navmesh = true;
            }
            "--no-ui" => {
                config.show_ui_overlay = false;
            }
            "--export-showcase" => {
                let val = args
                    .next()
                    .unwrap_or_else(|| "examples/showcase/assets".to_string());
                export_showcase = Some(PathBuf::from(val));
            }
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            other => {
                bail!("unknown argument: {other}\nRun with --help for usage.");
            }
        }
    }

    Ok(CliArgs {
        config,
        template,
        render_path_explicit,
        headless_frames,
        screenshot,
        visual_regression,
        visual_ref,
        export_showcase,
        export_target,
        export_out,
        export_compression,
    })
}

fn print_usage() {
    println!(
        "\
Aether Runtime — standalone zero-editor game runner

USAGE:
    aether-runtime [OPTIONS]

OPTIONS:
    --scene <path.aether.ron>    Scene file to load (defaults to examples/showcase/assets/scenes/demo_3d.aether.ron)
    --template <id>              Boot a built-in genre starter kit: fps | third-person | platformer-2d | top-down-rpg
    --visual-regression <dir>    Run 8-case headless visual regression CI suite and write PNGs + report RON to <dir>
    --visual-ref <dir>           Optional reference PNG directory for RMSE/PSNR diffing during --visual-regression
    --assets-root <path>         Asset root directory (auto-inferred when scene is inside assets/scenes/)
    --pak <archive.aetherpak>    Mount a compressed .aetherpak virtual asset bundle before loading scene
    --plugin <path.so>           Load a native hot-reloadable gameplay plugin library (repeatable)
    --net-server <bind_addr>     Start authoritative UDP replication server (e.g. 127.0.0.1:7777)
    --net-client <server_addr>   Connect runtime UDP replication client to server address
    --net-multi-pie <N>          Run embedded loopback Multi-PIE session (2..=4 clients, broadband emulation)
    --export <target>            Export bundle: linux | windows | macos-arm64 | macos-x64 | webgpu
    --export-out <dir>           Output directory for --export (default: target/export/<target>)
    --export-compression <mode>  Compression for --export: lz4 | deflate | store (default: lz4)
    --headless-frames <N>        Run N fixed 60 Hz steps headlessly and exit
    --screenshot <out.png>       Save rendered PNG at the end of a headless run
    --width <W>                  Viewport width in pixels (default: 1280)
    --height <H>                 Viewport height in pixels (default: 720)
    --render-path <path>         Render pipeline path: forward | deferred (default: forward)
    --shading-mode <mode>        Shading mode: lit | wireframe | unlit | normals | meshlets | gi (default: lit)
    --show-grid                  Display infinite 3D ground grid
    --show-navmesh               Display alpha-blended NavMesh debug overlay
    --no-ui                      Disable the Retained UI HUD overlay pass
    --export-showcase [dir]      Write canonical showcase assets (default: examples/showcase/assets)
    -h, --help                   Show this help message"
    );
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .init();

    let cli = parse_args()?;

    if let Some(out_dir) = cli.visual_regression {
        let report = run_visual_regression(
            &out_dir,
            cli.visual_ref.as_deref(),
            cli.config.width,
            cli.config.height,
        )?;
        let report_path = out_dir.join("visual_regression_report.ron");
        tracing::info!(
            "Visual regression suite finished: {}/{} passed, {} failed (report: {})",
            report.passed,
            report.total,
            report.failed,
            report_path.display()
        );
        if report.failed > 0 {
            bail!(
                "visual regression suite failed: {}/{} cases failed (see {})",
                report.failed,
                report.total,
                report_path.display()
            );
        }
        return Ok(());
    }

    if let Some(ref dir) = cli.export_showcase {
        let paths = write_showcase_assets(dir)?;
        tracing::info!(
            "Exported M6 showcase assets under {}: 3D={}, 2D={}, world={}, bp={}, orbit={}, beacon={}, wasm_beacon={}, prefab={}, variant={}, plasma={}, iridescent={}, checker={}, anim={}, seq={}, fx_sparks={}, fx_embers={}, fx_aura={}, terrain={}, navmesh={}, bt={}, fsm={}, ui={}, input={}, export_preset={}, net_config={}",
            dir.display(),
            paths.scene_3d.display(),
            paths.scene_2d.display(),
            paths.scene_world.display(),
            paths.blueprint_spin_bob.display(),
            paths.script_orbit_light.display(),
            paths.script_beacon_2d.display(),
            paths.script_orbital_beacon_wat.display(),
            paths.prefab_crate.display(),
            paths.prefab_gold_crate_variant.display(),
            paths.matgraph_plasma_energy.display(),
            paths.matgraph_iridescent_metal.display(),
            paths.matgraph_procedural_checker.display(),
            paths.anim_biped.display(),
            paths.seq_showcase.display(),
            paths.fx_plasma_sparks.display(),
            paths.fx_ember_fountain.display(),
            paths.fx_magic_aura.display(),
            paths.terrain_highland_valley.display(),
            paths.navmesh_highland_valley.display(),
            paths.bt_patrol_guard.display(),
            paths.fsm_npc_guardian.display(),
            paths.ui_world_hud.display(),
            paths.input_gameplay.display(),
            paths.export_showcase_linux.display(),
            paths.net_multiplayer_session.display(),
        );
        if cli.headless_frames.is_none()
            && cli.config.scene_path.is_none()
            && cli.template.is_none()
            && cli.export_target.is_none()
        {
            return Ok(());
        }
    }

    if let Some(target) = cli.export_target {
        let mut export_cfg = match target {
            ExportTarget::WebAssemblyWebGpu => ExportConfig::preset_showcase_webgpu(),
            _ => ExportConfig::preset_showcase_linux(),
        };
        export_cfg.target = target;
        export_cfg.compression = cli.export_compression;
        export_cfg.assets_dir = cli
            .config
            .assets_root
            .clone()
            .unwrap_or_else(|| PathBuf::from("examples/showcase/assets"));
        export_cfg.entry_scene = cli
            .config
            .scene_path
            .as_deref()
            .map(|p| normalize_export_entry_scene(p, &export_cfg.assets_dir))
            .unwrap_or_else(|| "scenes/demo_world.aether.ron".to_string());
        export_cfg.output_dir = cli
            .export_out
            .clone()
            .unwrap_or_else(|| PathBuf::from(format!("target/export/{}", target.short_id())));
        export_cfg.window_width = cli.config.width;
        export_cfg.window_height = cli.config.height;

        let report = ExportPipeline::export(&export_cfg)
            .with_context(|| format!("export failed for target {}", target.short_id()))?;
        tracing::info!(
            "Export complete: target={} pak={} entries={} raw={}B compressed={}B savings={:.1}% verified={} files={:?} warnings={:?} duration_ms={:.1}",
            report.target.short_id(),
            report.pak_path.display(),
            report.pak_stats.entry_count,
            report.pak_stats.total_uncompressed_bytes,
            report.pak_stats.total_compressed_bytes,
            report.pak_stats.savings_percent(),
            report.verify_report.ok,
            report.generated_files,
            report.warnings,
            report.duration_ms,
        );
        if cli.headless_frames.is_none() {
            return Ok(());
        }
    }

    if let Some(frames) = cli.headless_frames {
        let mut runner = build_runner(&cli, true)?;
        let stats = runner.run_headless(
            frames,
            cli.config.width,
            cli.config.height,
            cli.screenshot.as_deref(),
        )?;
        let wp = runner.world_partition_stats();
        tracing::info!(
            "Headless run complete: scene='{}' mode_2d={} path={:?} shading={:?} frames={} draws={} tris={} sprites={} tiles={} lights={} lights2d={} skinned={} matgraphs={} meshlets={}/{} culled={} particles={} clusters={} transient={}/{} foliage={} dyn_meshes={} ui_quads={} wp_loaded={}/{} nav_polys={} ai_agents={} gpu_ms={:.3} hw_ts={} wasm={} plugins={} pak_entries={} net_peers={} net_rtt_ms={:.1} net_reconciles={} net_lagcomp_hits={}",
            runner.scene.name,
            runner.is_2d_mode(),
            runner.render_path,
            runner.shading_mode,
            frames,
            stats.draw_calls,
            stats.triangles,
            stats.sprites,
            stats.tilemap_tiles,
            stats.lights,
            stats.lights_2d,
            stats.skinned_meshes,
            stats.custom_material_pipelines,
            stats.meshlets_visible,
            stats.meshlets_total,
            stats.gpu_culled_instances,
            stats.active_particles,
            stats.active_light_clusters,
            stats.aliased_transient_slots,
            stats.logical_transient_resources,
            stats.foliage_instances,
            stats.dynamic_meshes,
            stats.ui_quads,
            wp.loaded_cells,
            wp.loaded_cells + wp.loading_cells + wp.unloaded_cells,
            runner.navmesh_poly_count(),
            runner.ai_agent_count(),
            stats.gpu_frame_us as f32 / 1000.0,
            stats.gpu_hardware_timestamps,
            runner.wasm_module_count(),
            runner.loaded_plugin_count(),
            runner.pak_entry_count(),
            runner.net_peer_count(),
            runner.net_rtt_ms(),
            runner.net_reconciliation_count(),
            runner.net_lag_comp_hits(),
        );
        return Ok(());
    }

    let runner = build_runner(&cli, false)?;
    run_windowed(runner, cli.config.width, cli.config.height)
}

fn build_runner(cli: &CliArgs, headless: bool) -> Result<GameRunner> {
    if let Some(template) = cli.template {
        let mut runner = GameRunner::from_starter_template(template, cli.config.fixed_dt, headless);
        runner.show_grid = cli.config.show_grid;
        runner.show_navmesh = cli.config.show_navmesh;
        runner.show_ui_overlay = cli.config.show_ui_overlay;
        runner.shading_mode = cli.config.shading_mode;
        if cli.render_path_explicit {
            runner.render_path = cli.config.render_path;
        }
        runner.attach_plugins_and_net(&cli.config)?;
        Ok(runner)
    } else if headless {
        GameRunner::from_config_headless(&cli.config)
    } else {
        GameRunner::from_config(&cli.config)
    }
}
