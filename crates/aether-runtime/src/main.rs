//! Aether Engine standalone game runtime CLI entrypoint.

use std::path::PathBuf;

use aether_render::{RenderPath, ShadingMode};
use aether_runtime::{run_windowed, write_showcase_assets, GameRunner, RunnerConfig};
use anyhow::{bail, Result};

struct CliArgs {
    config: RunnerConfig,
    headless_frames: Option<u32>,
    screenshot: Option<PathBuf>,
    export_showcase: Option<PathBuf>,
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

fn parse_args() -> Result<CliArgs> {
    let mut config = RunnerConfig::default();
    let mut headless_frames = None;
    let mut screenshot = None;
    let mut export_showcase = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--scene" => {
                let val = args.next().ok_or_else(|| anyhow::anyhow!("--scene requires a path"))?;
                config.scene_path = Some(PathBuf::from(val));
            }
            "--assets-root" => {
                let val = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--assets-root requires a path"))?;
                config.assets_root = Some(PathBuf::from(val));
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
        headless_frames,
        screenshot,
        export_showcase,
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
    --assets-root <path>         Asset root directory (auto-inferred when scene is inside assets/scenes/)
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

    if let Some(dir) = cli.export_showcase {
        let paths = write_showcase_assets(&dir)?;
        tracing::info!(
            "Exported M4 showcase assets under {}: 3D={}, 2D={}, world={}, bp={}, orbit={}, beacon={}, prefab={}, variant={}, plasma={}, iridescent={}, checker={}, anim={}, seq={}, fx_sparks={}, fx_embers={}, fx_aura={}, terrain={}, navmesh={}, bt={}, fsm={}, ui={}, input={}",
            dir.display(),
            paths.scene_3d.display(),
            paths.scene_2d.display(),
            paths.scene_world.display(),
            paths.blueprint_spin_bob.display(),
            paths.script_orbit_light.display(),
            paths.script_beacon_2d.display(),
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
        );
        if cli.headless_frames.is_none() && cli.config.scene_path.is_none() {
            return Ok(());
        }
    }

    if let Some(frames) = cli.headless_frames {
        let mut runner = GameRunner::from_config_headless(&cli.config)?;
        let stats = runner.run_headless(
            frames,
            cli.config.width,
            cli.config.height,
            cli.screenshot.as_deref(),
        )?;
        let wp = runner.world_partition_stats();
        tracing::info!(
            "Headless run complete: scene='{}' mode_2d={} path={:?} shading={:?} frames={} draws={} tris={} sprites={} tiles={} lights={} lights2d={} skinned={} matgraphs={} meshlets={}/{} culled={} particles={} clusters={} transient={}/{} foliage={} dyn_meshes={} ui_quads={} wp_loaded={}/{} nav_polys={} ai_agents={}",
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
        );
        return Ok(());
    }

    let runner = GameRunner::from_config(&cli.config)?;
    run_windowed(runner, cli.config.width, cli.config.height)
}
