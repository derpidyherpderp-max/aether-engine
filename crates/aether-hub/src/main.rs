//! Aether Hub standalone executable entrypoint.

use aether_hub::{
    parse_args_from, run_screenshot_mode, run_windowed_mode, HubLaunchOptions, HubRegistry,
    HELP_TEXT,
};
use anyhow::Result;

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .init();

    let args = parse_args_from(std::env::args().skip(1))?;
    if args.show_help {
        print!("{HELP_TEXT}");
        return Ok(());
    }

    let registry_path = args
        .registry_path
        .unwrap_or_else(HubRegistry::default_registry_path);
    let opts = HubLaunchOptions {
        section: args.section,
        width: args.width,
        height: args.height,
        registry_path,
    };

    if let Some((frames, out_path)) = args.screenshot {
        run_screenshot_mode(opts, frames, &out_path)
    } else {
        run_windowed_mode(opts)
    }
}
