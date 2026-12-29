//! Aether Engine genre starter kits and project manifest scaffolder.

mod input;
mod scenes;
mod scripts;
mod ui;

use std::fs;
use std::path::{Path, PathBuf};

use aether_ai::{BehaviorTreeAsset, FsmAsset};
use aether_assets::AssetServer;
use aether_fx::FxSystemAsset;
use aether_net::NetSessionConfig;
use aether_scene::save_scene_ron;
use ron::ser::PrettyConfig;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use crate::input::build_template_input_map;
pub use crate::scenes::build_template_scene;
pub use crate::scripts::template_script_source;
pub use crate::ui::build_template_ui_document;

/// Current Aether Engine version stamped into newly scaffolded project manifests.
pub const ENGINE_VERSION: &str = "1.0.0";

/// Errors produced when validating, serializing, or scaffolding starter projects.
#[derive(Debug, Error)]
pub enum TemplateError {
    /// Project name was empty, whitespace-only, or contained control characters.
    #[error("Invalid project name: {0}")]
    InvalidProjectName(String),
    /// Filesystem I/O failure while writing or reading project files.
    #[error("Template I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// RON serialization or deserialization failure across manifest, scene, UI, input, or config assets.
    #[error("Template serialization error: {0}")]
    Serialization(String),
    /// Failure while indexing scaffolded assets and generating `.meta` sidecars.
    #[error("Template asset indexing error: {0}")]
    Asset(String),
}

/// Built-in genre starter kits shipped with Aether Engine.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StarterTemplate {
    /// Tactical sci-fi first-person arena shooter with cover geometry, jump pads, drones, and HUD.
    FpsArena,
    /// Sunlit courtyard third-person action kit with rigged hero, virtual camera boom, relic aura, and AI sentinel.
    ThirdPersonAction,
    /// Bright orthographic 2D side-scrolling platformer with auto-tiled tilemap, physics, lights, coins, and patrol foe.
    Platformer2D,
    /// Isometric-angled twilight ruin clearing RPG with campfire embers, adventurer, AI guardians, and treasure chest.
    TopDownRpg,
}

impl StarterTemplate {
    /// All built-in starter templates in canonical display order.
    pub const ALL: [Self; 4] = [
        Self::FpsArena,
        Self::ThirdPersonAction,
        Self::Platformer2D,
        Self::TopDownRpg,
    ];

    /// Stable CLI identifier for this starter template.
    pub const fn id(self) -> &'static str {
        match self {
            Self::FpsArena => "fps",
            Self::ThirdPersonAction => "third-person",
            Self::Platformer2D => "platformer-2d",
            Self::TopDownRpg => "top-down-rpg",
        }
    }

    /// Parses a CLI identifier into a [`StarterTemplate`] (case-insensitive, trimmed).
    pub fn from_cli_id(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fps" => Some(Self::FpsArena),
            "third-person" => Some(Self::ThirdPersonAction),
            "platformer-2d" => Some(Self::Platformer2D),
            "top-down-rpg" => Some(Self::TopDownRpg),
            _ => None,
        }
    }

    /// Human-readable title displayed in project browsers and launch cards.
    pub const fn title(self) -> &'static str {
        match self {
            Self::FpsArena => "FPS Arena",
            Self::ThirdPersonAction => "Third-Person Action",
            Self::Platformer2D => "2D Platformer",
            Self::TopDownRpg => "Top-Down RPG",
        }
    }

    /// Concise one-line pitch for template cards.
    pub const fn tagline(self) -> &'static str {
        match self {
            Self::FpsArena => "Tactical sci-fi arena with targets & co-dev replication",
            Self::ThirdPersonAction => "Sunlit courtyard with follow boom, aura FX & AI sentinel",
            Self::Platformer2D => "Bright auto-tiled 2D side-scroller with physics & coins",
            Self::TopDownRpg => "Twilight ruins clearing with campfire, NPCs & quest HUD",
        }
    }

    /// Full multi-clause description stamped into `aether_project.ron`.
    pub const fn description(self) -> &'static str {
        match self {
            Self::FpsArena => {
                "Symmetrical dark-slate tactical arena featuring an elevated catwalk, glowing cyan jump pads, hovering target drones, ACES bloom post-processing, and an FPS HUD and input map."
            }
            Self::ThirdPersonAction => {
                "Sunlit sandstone courtyard with a stepped relic altar, golden magic aura particles, rigged biped hero and patrolling AI sentinel, third-person follow virtual camera, and action combat HUD."
            }
            Self::Platformer2D => {
                "Orthographic 2D side-scroller built from a beveled auto-tiled tilemap with baked 2D colliders, dynamic hero and crates, warm torch Light2D sconces, collectible coins, and patrolling enemy."
            }
            Self::TopDownRpg => {
                "Isometric-angled twilight forest ruin clearing with six stone pillars, crackling campfire embers, rigged adventurer and AI guardians with FSM/BT brains, treasure chest, and RPG HUD."
            }
        }
    }

    /// Returns `true` for orthographic 2D starter kits.
    pub const fn is_2d(self) -> bool {
        matches!(self, Self::Platformer2D)
    }

    /// Default filesystem-friendly project name pre-filled in project wizards.
    pub const fn default_project_name(self) -> &'static str {
        match self {
            Self::FpsArena => "my-fps-arena",
            Self::ThirdPersonAction => "my-action-courtyard",
            Self::Platformer2D => "my-2d-platformer",
            Self::TopDownRpg => "my-top-down-rpg",
        }
    }

    /// Key feature bullets surfaced in launcher UIs.
    pub const fn highlights(self) -> &'static [&'static str] {
        match self {
            Self::FpsArena => &[
                "28x28 tactical arena with catwalk & jump pads",
                "3 networked target drones driven by Rhai",
                "Bloom/ACES post-process volume & FPS crosshair HUD",
                "Conflict-free FPS InputMap (WASD, Fire, Aim, Reload)",
            ],
            Self::ThirdPersonAction => &[
                "Rigged biped hero with VirtualCamera follow boom",
                "Patrolling sentinel using BehaviorTree + NavAgent",
                "Stepped altar with magic_aura GPU particle FX",
                "HP, Stamina & Combo action HUD",
            ],
            Self::Platformer2D => &[
                "Beveled auto-tiled Tilemap2D with baked colliders",
                "Orthographic daylight camera & zero 3D meshes",
                "Dynamic physics hero, crates, coins & Light2D torches",
                "Classic A/D, Space, Shift & E platformer controls",
            ],
            Self::TopDownRpg => &[
                "Isometric twilight clearing with 6 ruin pillars",
                "Campfire point light & ember_fountain particle FX",
                "Rigged adventurer & 2 FSM/BT guardian NPCs",
                "LVL, HP/MP bars & Ruins quest HUD",
            ],
        }
    }

    fn tags(self) -> Vec<String> {
        let raw: &[&str] = match self {
            Self::FpsArena => &["3d", "fps", "arena", "multiplayer", "starter"],
            Self::ThirdPersonAction => &["3d", "action", "third-person", "ai", "starter"],
            Self::Platformer2D => &["2d", "platformer", "tilemap", "physics", "starter"],
            Self::TopDownRpg => &["3d", "rpg", "top-down", "ai", "starter"],
        };
        raw.iter().map(|s| (*s).to_string()).collect()
    }
}

/// Top-level project manifest serialized to `aether_project.ron`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectManifest {
    pub name: String,
    pub version: String,
    pub engine_version: String,
    pub template: StarterTemplate,
    pub entry_scene: String,
    pub description: String,
    pub tags: Vec<String>,
}

impl ProjectManifest {
    /// Builds a default manifest for `template` and validated `project_name`.
    pub fn for_template(template: StarterTemplate, project_name: impl Into<String>) -> Self {
        Self {
            name: project_name.into(),
            version: "0.1.0".to_string(),
            engine_version: ENGINE_VERSION.to_string(),
            template,
            entry_scene: "assets/scenes/main.aether.ron".to_string(),
            description: template.description().to_string(),
            tags: template.tags(),
        }
    }

    /// Writes this manifest as pretty-printed RON to `path`, creating parent directories as needed.
    pub fn save_ron(&self, path: &Path) -> Result<(), TemplateError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let cfg = PrettyConfig::new()
            .depth_limit(6)
            .compact_arrays(true)
            .enumerate_arrays(false);
        let text = ron::ser::to_string_pretty(self, cfg)
            .map_err(|e| TemplateError::Serialization(e.to_string()))?;
        fs::write(path, text)?;
        Ok(())
    }

    /// Loads a [`ProjectManifest`] from a RON file on disk.
    pub fn load_ron(path: &Path) -> Result<Self, TemplateError> {
        let text = fs::read_to_string(path)?;
        ron::from_str(&text).map_err(|e| TemplateError::Serialization(e.to_string()))
    }
}

/// Summary returned by [`scaffold_project`] with created paths and indexed asset count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaffoldedProject {
    pub project_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub entry_scene_path: PathBuf,
    pub assets_dir: PathBuf,
    /// Authored project files created before asset scanning (manifest + asset payloads).
    pub files_created: Vec<PathBuf>,
    /// Number of assets indexed by `AssetServer::scan()` (each receiving a `.meta` sidecar).
    pub indexed_assets: usize,
}

fn validate_project_name(project_name: &str) -> Result<String, TemplateError> {
    let trimmed = project_name.trim();
    if trimmed.is_empty() {
        return Err(TemplateError::InvalidProjectName(
            "project name cannot be empty".to_string(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(TemplateError::InvalidProjectName(
            "project name cannot contain control characters".to_string(),
        ));
    }
    Ok(trimmed.to_string())
}

/// Scaffolds a runnable Aether Engine project from `template` into `target_dir`.
///
/// Writes `aether_project.ron`, the main scene, HUD UI document, conflict-free input map,
/// gameplay Rhai script, multiplayer session config, and any template-referenced AI or FX assets,
/// then runs [`AssetServer::scan`] so every asset receives a persistent `.meta` GUID sidecar.
pub fn scaffold_project(
    template: StarterTemplate,
    project_name: &str,
    target_dir: &Path,
) -> Result<ScaffoldedProject, TemplateError> {
    let name = validate_project_name(project_name)?;
    let project_dir = target_dir.to_path_buf();
    let assets_dir = project_dir.join("assets");

    fs::create_dir_all(&project_dir)?;
    fs::create_dir_all(assets_dir.join("scenes"))?;
    fs::create_dir_all(assets_dir.join("ui"))?;
    fs::create_dir_all(assets_dir.join("input"))?;
    fs::create_dir_all(assets_dir.join("scripts"))?;
    fs::create_dir_all(assets_dir.join("net"))?;

    let mut files_created = Vec::new();

    // 1. Project manifest.
    let manifest = ProjectManifest::for_template(template, &name);
    let manifest_path = project_dir.join("aether_project.ron");
    manifest.save_ron(&manifest_path)?;
    files_created.push(manifest_path.clone());

    // 2. Entry scene.
    let scene = build_template_scene(template);
    let entry_scene_path = project_dir.join(&manifest.entry_scene);
    save_scene_ron(&scene, &entry_scene_path)
        .map_err(|e| TemplateError::Serialization(e.to_string()))?;
    files_created.push(entry_scene_path.clone());

    // 3. Tailored HUD document.
    let hud = build_template_ui_document(template);
    let hud_path = assets_dir.join("ui/hud.ui.ron");
    hud.save_ron(&hud_path)
        .map_err(|e| TemplateError::Serialization(e.to_string()))?;
    files_created.push(hud_path);

    // 4. Tailored conflict-free InputMap.
    let input_map = build_template_input_map(template);
    let input_path = assets_dir.join("input/controls.input.ron");
    input_map
        .save_ron(&input_path)
        .map_err(|e| TemplateError::Serialization(e.to_string()))?;
    files_created.push(input_path);

    // 5. Gameplay Rhai script.
    let script_path = assets_dir.join("scripts/gameplay.rhai");
    fs::write(&script_path, template_script_source(template))?;
    files_created.push(script_path);

    // 6. Multiplayer session config.
    let net_config = NetSessionConfig::preset_default_multiplayer();
    let net_path = assets_dir.join("net/session.net.ron");
    net_config
        .save_ron(&net_path)
        .map_err(|e| TemplateError::Serialization(e.to_string()))?;
    files_created.push(net_path);

    // 7. Template-specific FX & AI assets referenced by the scene.
    match template {
        StarterTemplate::FpsArena | StarterTemplate::Platformer2D => {}
        StarterTemplate::ThirdPersonAction => {
            fs::create_dir_all(assets_dir.join("fx"))?;
            fs::create_dir_all(assets_dir.join("ai"))?;

            let fx_path = assets_dir.join("fx/magic_aura.fx.ron");
            FxSystemAsset::preset_magic_aura()
                .save_ron(&fx_path)
                .map_err(|e| TemplateError::Serialization(e.to_string()))?;
            files_created.push(fx_path);

            let bt_path = assets_dir.join("ai/patrol_guard.bt.ron");
            BehaviorTreeAsset::preset_patrol_guard()
                .save_ron(&bt_path)
                .map_err(|e| TemplateError::Serialization(e.to_string()))?;
            files_created.push(bt_path);
        }
        StarterTemplate::TopDownRpg => {
            fs::create_dir_all(assets_dir.join("fx"))?;
            fs::create_dir_all(assets_dir.join("ai"))?;

            let fx_path = assets_dir.join("fx/ember_fountain.fx.ron");
            FxSystemAsset::preset_ember_fountain()
                .save_ron(&fx_path)
                .map_err(|e| TemplateError::Serialization(e.to_string()))?;
            files_created.push(fx_path);

            let bt_path = assets_dir.join("ai/patrol_guard.bt.ron");
            BehaviorTreeAsset::preset_patrol_guard()
                .save_ron(&bt_path)
                .map_err(|e| TemplateError::Serialization(e.to_string()))?;
            files_created.push(bt_path);

            let fsm_path = assets_dir.join("ai/npc_guardian.fsm.ron");
            FsmAsset::preset_npc_guardian()
                .save_ron(&fsm_path)
                .map_err(|e| TemplateError::Serialization(e.to_string()))?;
            files_created.push(fsm_path);
        }
    }

    // 8. Index every asset so persistent `.meta` GUID sidecars exist immediately.
    let mut server = AssetServer::new(&assets_dir);
    let indexed_assets = server
        .scan()
        .map_err(|e| TemplateError::Asset(e.to_string()))?;

    tracing::info!(
        template = template.id(),
        project = %name,
        files = files_created.len(),
        indexed_assets,
        "scaffolded starter project"
    );

    Ok(ScaffoldedProject {
        project_dir,
        manifest_path,
        entry_scene_path,
        assets_dir,
        files_created,
        indexed_assets,
    })
}
