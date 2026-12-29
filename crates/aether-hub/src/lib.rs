//! Aether Hub — standalone Project Launcher & Engine Version Manager.

pub mod gpu_bridge;
pub mod registry;
pub mod ui;

use std::path::PathBuf;

use anyhow::{bail, Result};

pub use gpu_bridge::{run_screenshot_mode, run_windowed_mode, HubLaunchOptions};
pub use registry::{
    exe_name, spawn_engine_binary, EngineInstall, HubError, HubRegistry, ProjectEntry,
};
pub use ui::{apply_theme, draw_hub_ui, HubApp, HubSection};

/// Parsed command-line options for the `aether-hub` binary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliArgs {
    pub section: HubSection,
    pub width: u32,
    pub height: u32,
    pub screenshot: Option<(u32, PathBuf)>,
    pub registry_path: Option<PathBuf>,
    pub show_help: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            section: HubSection::Projects,
            width: 1280,
            height: 800,
            screenshot: None,
            registry_path: None,
            show_help: false,
        }
    }
}

/// Parses `aether-hub` CLI arguments from an iterator (excluding `argv[0]`).
pub fn parse_args_from<I, S>(iter: I) -> Result<CliArgs>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut args = iter.into_iter().map(Into::into);
    let mut out = CliArgs::default();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--section" => {
                let raw = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--section requires <projects|templates|installs>"))?;
                out.section = HubSection::from_cli_name(&raw).ok_or_else(|| {
                    anyhow::anyhow!(
                        "unknown section '{raw}' (expected: projects|templates|installs)"
                    )
                })?;
            }
            "--width" => {
                let raw = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--width requires a positive integer"))?;
                let w: u32 = raw
                    .parse()
                    .map_err(|_| anyhow::anyhow!("invalid width '{raw}'"))?;
                if w == 0 {
                    bail!("--width must be greater than zero");
                }
                out.width = w;
            }
            "--height" => {
                let raw = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--height requires a positive integer"))?;
                let h: u32 = raw
                    .parse()
                    .map_err(|_| anyhow::anyhow!("invalid height '{raw}'"))?;
                if h == 0 {
                    bail!("--height must be greater than zero");
                }
                out.height = h;
            }
            "--screenshot-after-frames" => {
                let frames_str = args.next().ok_or_else(|| {
                    anyhow::anyhow!("--screenshot-after-frames requires <N> <out.png>")
                })?;
                let frames: u32 = frames_str
                    .parse()
                    .map_err(|_| anyhow::anyhow!("invalid frame count '{frames_str}'"))?;
                let path = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--screenshot-after-frames requires <out.png>"))?;
                out.screenshot = Some((frames, PathBuf::from(path)));
            }
            "--registry" => {
                let path = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--registry requires a .ron path"))?;
                out.registry_path = Some(PathBuf::from(path));
            }
            "-h" | "--help" => {
                out.show_help = true;
            }
            other => bail!("unknown argument '{other}' (run with --help for usage)"),
        }
    }

    Ok(out)
}

/// Usage message printed for `-h` / `--help`.
pub const HELP_TEXT: &str = "\
Aether Hub — Project Launcher & Engine Version Manager

USAGE:
    aether-hub [OPTIONS]

OPTIONS:
    --section <projects|templates|installs>   Initial sidebar section (default: projects)
    --width <W>                               Window / render width in pixels (default: 1280)
    --height <H>                              Window / render height in pixels (default: 800)
    --screenshot-after-frames <N> <out.png>   Render offscreen for N frames and save PNG
    --registry <path.ron>                     Override hub registry file path
    -h, --help                                Print this help message and exit
";
