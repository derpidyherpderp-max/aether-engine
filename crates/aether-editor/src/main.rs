//! Aether Engine Studio Editor (`winit 0.30` + `wgpu 30` + `egui 0.38` + `egui_dock 0.23`).

mod ai_panel;
mod app;
mod audio_mixer_panel;
mod blueprint_panel;
mod console_panel;
mod content_panel;
mod default_scene;
mod dock;
mod export_panel;
mod extensions_panel;
mod fx_panel;
mod gizmo;
mod gpu_bridge;
mod guide_window;
mod host_bridge;
mod input_panel;
mod inspector_panel;
mod net_panel;
mod outliner_panel;
mod plugins_panel;
mod profiler_panel;
mod script_panel;
mod sequencer_panel;
mod shader_graph_panel;
mod state;
mod terrain_panel;
mod theme;
mod tilemap_panel;
mod toolbar;
mod ui_panel;
mod viewport_panel;

use std::path::PathBuf;

use aether_render::{RenderPath, ShadingMode};
use anyhow::{bail, Result};
use dock::EditorTab;

struct CliArgs {
    scene: Option<PathBuf>,
    screenshot: Option<(u32, PathBuf)>,
    focus_tab: Option<EditorTab>,
    render_path: Option<RenderPath>,
    shading_mode: Option<ShadingMode>,
    width: u32,
    height: u32,
    show_navmesh: bool,
    show_guide: bool,
    no_ui: bool,
}

fn parse_render_path(s: &str) -> Result<RenderPath> {
    match s.trim().to_ascii_lowercase().as_str() {
        "forward" | "forward+" | "forward-plus" | "fwd+" => Ok(RenderPath::ForwardPlus),
        "deferred" => Ok(RenderPath::Deferred),
        other => bail!("unknown render path '{other}' (expected: forward|deferred)"),
    }
}

fn parse_shading_mode(s: &str) -> Result<ShadingMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "lit" => Ok(ShadingMode::Lit),
        "wireframe" => Ok(ShadingMode::Wireframe),
        "unlit" => Ok(ShadingMode::Unlit),
        "normals" => Ok(ShadingMode::Normals),
        "meshlets" | "meshlet" => Ok(ShadingMode::Meshlets),
        "gi" | "global-illumination" | "ssgi" => Ok(ShadingMode::GlobalIllumination),
        other => bail!(
            "unknown shading mode '{other}' (expected: lit|wireframe|unlit|normals|meshlets|gi)"
        ),
    }
}

fn parse_args_from<I, S>(iter: I) -> Result<CliArgs>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut args = iter.into_iter().map(Into::into);
    let mut scene = None;
    let mut screenshot = None;
    let mut focus_tab = None;
    let mut render_path = None;
    let mut shading_mode = None;
    let mut width = 1600u32;
    let mut height = 900u32;
    let mut show_navmesh = false;
    let mut show_guide = false;
    let mut no_ui = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--scene" => {
                let path = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--scene requires a path"))?;
                scene = Some(PathBuf::from(path));
            }
            "--screenshot-after-frames" => {
                let frames_str = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--screenshot-after-frames requires <N> <out.png>"))?;
                let frames: u32 = frames_str
                    .parse()
                    .map_err(|_| anyhow::anyhow!("invalid frame count '{frames_str}'"))?;
                let out = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--screenshot-after-frames requires <out.png>"))?;
                screenshot = Some((frames, PathBuf::from(out)));
            }
            "--focus-tab" => {
                let name = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--focus-tab requires a tab name"))?;
                let tab = EditorTab::from_cli_name(&name).ok_or_else(|| {
                    anyhow::anyhow!(
                        "unknown tab '{name}' (expected: viewport|shader-graph|fx|terrain|world|ai|bt|navmesh|ui|hud|input|sequencer|tilemap|audio-mixer|blueprint|script|content|console|profiler|export|pak|package|plugins|plugin|wasm|dylib|net|multiplayer|codev|coop|extensions|sdk|templates|kits|outliner|inspector)"
                    )
                })?;
                focus_tab = Some(tab);
            }
            "--render-path" => {
                let name = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--render-path requires forward|deferred"))?;
                render_path = Some(parse_render_path(&name)?);
            }
            "--shading-mode" => {
                let name = args.next().ok_or_else(|| {
                    anyhow::anyhow!(
                        "--shading-mode requires lit|wireframe|unlit|normals|meshlets|gi"
                    )
                })?;
                shading_mode = Some(parse_shading_mode(&name)?);
            }
            "--width" => {
                let v = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--width requires a value"))?;
                width = v
                    .parse()
                    .map_err(|_| anyhow::anyhow!("invalid width '{v}'"))?;
            }
            "--height" => {
                let v = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--height requires a value"))?;
                height = v
                    .parse()
                    .map_err(|_| anyhow::anyhow!("invalid height '{v}'"))?;
            }
            "--show-navmesh" => {
                show_navmesh = true;
            }
            "--show-guide" => {
                show_guide = true;
            }
            "--no-ui" => {
                no_ui = true;
            }
            "--help" | "-h" => {
                println!(
                    "Usage: aether-editor [--scene <path>] [--screenshot-after-frames <N> <out.png>] [--focus-tab <tab>] [--render-path <forward|deferred>] [--shading-mode <lit|wireframe|unlit|normals|meshlets|gi>] [--width <W>] [--height <H>] [--show-navmesh] [--show-guide] [--no-ui]"
                );
                std::process::exit(0);
            }
            other => bail!("unknown argument '{other}' (try --help)"),
        }
    }

    Ok(CliArgs {
        scene,
        screenshot,
        focus_tab,
        render_path,
        shading_mode,
        width,
        height,
        show_navmesh,
        show_guide,
        no_ui,
    })
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .init();

    let cli = parse_args_from(std::env::args().skip(1))?;
    let opts = gpu_bridge::LaunchOptions {
        scene_path: cli.scene,
        width: cli.width,
        height: cli.height,
        focus_tab: cli.focus_tab,
        render_path: cli.render_path,
        shading_mode: cli.shading_mode,
        show_navmesh: cli.show_navmesh,
        show_guide: cli.show_guide,
        no_ui: cli.no_ui,
    };
    if let Some((frames, out_path)) = cli.screenshot {
        gpu_bridge::run_screenshot_mode(opts, frames, &out_path)?;
    } else {
        gpu_bridge::run_windowed_mode(opts)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_focus_tab_cli_flag() {
        let cli = parse_args_from(["--focus-tab", "shader-graph", "--width", "1440", "--height", "900"])
            .expect("parse valid args");
        assert_eq!(cli.focus_tab, Some(EditorTab::ShaderGraph));
        assert_eq!((cli.width, cli.height), (1440, 900));

        let cli2 = parse_args_from(["--focus-tab", "sequencer"]).unwrap();
        assert_eq!(cli2.focus_tab, Some(EditorTab::Sequencer));

        let cli3 = parse_args_from(["--focus-tab", "fx"]).unwrap();
        assert_eq!(cli3.focus_tab, Some(EditorTab::AetherFx));
        let cli4 = parse_args_from(["--focus-tab", "aether-fx"]).unwrap();
        assert_eq!(cli4.focus_tab, Some(EditorTab::AetherFx));
        let cli5 = parse_args_from(["--focus-tab", "particles"]).unwrap();
        assert_eq!(cli5.focus_tab, Some(EditorTab::AetherFx));

        assert_eq!(parse_args_from(["--focus-tab", "terrain"]).unwrap().focus_tab, Some(EditorTab::Terrain));
        assert_eq!(parse_args_from(["--focus-tab", "world"]).unwrap().focus_tab, Some(EditorTab::Terrain));
        assert_eq!(parse_args_from(["--focus-tab", "ai"]).unwrap().focus_tab, Some(EditorTab::BehaviorTree));
        assert_eq!(parse_args_from(["--focus-tab", "navmesh"]).unwrap().focus_tab, Some(EditorTab::BehaviorTree));
        assert_eq!(parse_args_from(["--focus-tab", "ui-designer"]).unwrap().focus_tab, Some(EditorTab::UiDesigner));
        assert_eq!(parse_args_from(["--focus-tab", "hud"]).unwrap().focus_tab, Some(EditorTab::UiDesigner));
        assert_eq!(parse_args_from(["--focus-tab", "input-map"]).unwrap().focus_tab, Some(EditorTab::InputMap));
        assert_eq!(parse_args_from(["--focus-tab", "export"]).unwrap().focus_tab, Some(EditorTab::Export));
        assert_eq!(parse_args_from(["--focus-tab", "pak"]).unwrap().focus_tab, Some(EditorTab::Export));
        assert_eq!(parse_args_from(["--focus-tab", "package"]).unwrap().focus_tab, Some(EditorTab::Export));
        assert_eq!(parse_args_from(["--focus-tab", "plugins"]).unwrap().focus_tab, Some(EditorTab::Plugins));
        assert_eq!(parse_args_from(["--focus-tab", "plugin"]).unwrap().focus_tab, Some(EditorTab::Plugins));
        assert_eq!(parse_args_from(["--focus-tab", "wasm"]).unwrap().focus_tab, Some(EditorTab::Plugins));
        assert_eq!(parse_args_from(["--focus-tab", "dylib"]).unwrap().focus_tab, Some(EditorTab::Plugins));
        assert_eq!(parse_args_from(["--focus-tab", "net"]).unwrap().focus_tab, Some(EditorTab::Multiplayer));
        assert_eq!(parse_args_from(["--focus-tab", "multiplayer"]).unwrap().focus_tab, Some(EditorTab::Multiplayer));
        assert_eq!(parse_args_from(["--focus-tab", "codev"]).unwrap().focus_tab, Some(EditorTab::Multiplayer));
        assert_eq!(parse_args_from(["--focus-tab", "coop"]).unwrap().focus_tab, Some(EditorTab::Multiplayer));
        assert_eq!(parse_args_from(["--focus-tab", "extensions"]).unwrap().focus_tab, Some(EditorTab::Extensions));
        assert_eq!(parse_args_from(["--focus-tab", "sdk"]).unwrap().focus_tab, Some(EditorTab::Extensions));
        assert_eq!(parse_args_from(["--focus-tab", "templates"]).unwrap().focus_tab, Some(EditorTab::Extensions));
        assert_eq!(parse_args_from(["--focus-tab", "kits"]).unwrap().focus_tab, Some(EditorTab::Extensions));

        assert!(parse_args_from(["--focus-tab", "does-not-exist"]).is_err());
        assert!(parse_args_from(["--focus-tab"]).is_err());
    }

    #[test]
    fn parse_m4_navmesh_and_no_ui_cli_flags() {
        let cli = parse_args_from(["--show-navmesh", "--show-guide", "--no-ui", "--focus-tab", "world"]).unwrap();
        assert!(cli.show_navmesh);
        assert!(cli.show_guide);
        assert!(cli.no_ui);
        assert_eq!(cli.focus_tab, Some(EditorTab::Terrain));

        let defaults = parse_args_from(std::iter::empty::<&str>()).unwrap();
        assert!(!defaults.show_navmesh);
        assert!(!defaults.show_guide);
        assert!(!defaults.no_ui);
    }

    #[test]
    fn parse_render_path_and_shading_mode_cli_flags() {
        let cli = parse_args_from([
            "--render-path",
            "deferred",
            "--shading-mode",
            "meshlets",
        ])
        .expect("parse m3 render flags");
        assert_eq!(cli.render_path, Some(RenderPath::Deferred));
        assert_eq!(cli.shading_mode, Some(ShadingMode::Meshlets));

        let cli_fwd = parse_args_from([
            "--render-path",
            "forward",
            "--shading-mode",
            "gi",
        ])
        .expect("parse forward+gi flags");
        assert_eq!(cli_fwd.render_path, Some(RenderPath::ForwardPlus));
        assert_eq!(cli_fwd.shading_mode, Some(ShadingMode::GlobalIllumination));

        assert!(parse_args_from(["--render-path", "raytrace"]).is_err());
        assert!(parse_args_from(["--render-path"]).is_err());
        assert!(parse_args_from(["--shading-mode", "toon"]).is_err());
        assert!(parse_args_from(["--shading-mode"]).is_err());
    }
}
