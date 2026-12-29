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
