//! Aether Engine Studio Editor (`winit 0.30` + `wgpu 30` + `egui 0.38` + `egui_dock 0.23`).

mod app;
mod audio_mixer_panel;
mod blueprint_panel;
mod console_panel;
mod content_panel;
mod default_scene;
mod dock;
mod gizmo;
mod gpu_bridge;
mod host_bridge;
mod inspector_panel;
mod outliner_panel;
mod profiler_panel;
mod script_panel;
mod sequencer_panel;
mod shader_graph_panel;
mod state;
mod theme;
mod tilemap_panel;
mod toolbar;
mod viewport_panel;

use std::path::PathBuf;

use anyhow::{bail, Result};
use dock::EditorTab;

struct CliArgs {
    scene: Option<PathBuf>,
    screenshot: Option<(u32, PathBuf)>,
    focus_tab: Option<EditorTab>,
    width: u32,
    height: u32,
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
    let mut width = 1600u32;
    let mut height = 900u32;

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
                        "unknown tab '{name}' (expected: viewport|shader-graph|sequencer|tilemap|audio-mixer|blueprint|script|content|console|profiler|outliner|inspector)"
                    )
                })?;
                focus_tab = Some(tab);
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
            "--help" | "-h" => {
                println!(
                    "Usage: aether-editor [--scene <path>] [--screenshot-after-frames <N> <out.png>] [--focus-tab <tab>] [--width <W>] [--height <H>]"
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
        width,
        height,
    })
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .init();

    let cli = parse_args_from(std::env::args().skip(1))?;
    if let Some((frames, out_path)) = cli.screenshot {
        gpu_bridge::run_screenshot_mode(
            cli.scene,
            frames,
            &out_path,
            cli.width,
            cli.height,
            cli.focus_tab,
        )?;
    } else {
        gpu_bridge::run_windowed_mode(cli.scene, cli.width, cli.height, cli.focus_tab)?;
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

        assert!(parse_args_from(["--focus-tab", "does-not-exist"]).is_err());
        assert!(parse_args_from(["--focus-tab"]).is_err());
    }
}
