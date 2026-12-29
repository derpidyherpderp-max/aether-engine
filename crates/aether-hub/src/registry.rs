//! Persistent project & engine installation registry for Aether Hub.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};

use aether_templates::{scaffold_project, StarterTemplate, TemplateError, ENGINE_VERSION};
use ron::ser::PrettyConfig;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors raised by Aether Hub registry management, scaffolding, and launching.
#[derive(Debug, Error)]
pub enum HubError {
    /// Filesystem I/O or process spawn failure.
    #[error("Hub I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// RON serialization or deserialization error.
    #[error("Hub serialization error: {0}")]
    Serialization(String),
    /// Underlying starter template scaffolding error.
    #[error("Template error: {0}")]
    Template(#[from] TemplateError),
    /// Invalid user input such as an empty project name or install version.
    #[error("Invalid input: {0}")]
    InvalidInput(String),
    /// Referenced project, install, or binary could not be found.
    #[error("Not found: {0}")]
    NotFound(String),
}

/// A project registered in Aether Hub.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectEntry {
    pub name: String,
    pub path: PathBuf,
    pub entry_scene: String,
    pub template: StarterTemplate,
    pub engine_version: String,
    pub pinned: bool,
    pub last_opened_label: String,
}

impl ProjectEntry {
    /// Resolves the absolute path to the project's entry scene file.
    pub fn entry_scene_abs(&self) -> PathBuf {
        let scene = Path::new(&self.entry_scene);
        let joined = if scene.is_absolute() {
            scene.to_path_buf()
        } else {
            self.path.join(scene)
        };
        if joined.is_absolute() {
            joined
        } else if let Ok(cwd) = std::env::current_dir() {
            cwd.join(joined)
        } else {
            joined
        }
    }
}

/// A locally registered Aether Engine binary installation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineInstall {
    pub version: String,
    pub label: String,
    pub root_dir: PathBuf,
    pub editor_bin: PathBuf,
    pub runtime_bin: PathBuf,
    pub is_default: bool,
}

impl EngineInstall {
    /// Constructs an [`EngineInstall`] resolving `aether-editor` and `aether-runtime` under `root_dir`.
    ///
    /// Probes `root_dir`, `root_dir/bin`, `root_dir/target/release`, and `root_dir/target/debug`
    /// in order so both direct binary directories and workspace roots work seamlessly.
    pub fn from_root(
        version: impl Into<String>,
        label: impl Into<String>,
        root_dir: PathBuf,
        is_default: bool,
    ) -> Self {
        let editor_name = exe_name("aether-editor");
        let runtime_name = exe_name("aether-runtime");
        let candidates = [
            root_dir.clone(),
            root_dir.join("bin"),
            root_dir.join("target").join("release"),
            root_dir.join("target").join("debug"),
        ];
        let bin_dir = candidates
            .iter()
            .find(|dir| dir.join(&editor_name).is_file() || dir.join(&runtime_name).is_file())
            .cloned()
            .unwrap_or_else(|| root_dir.clone());

        Self {
            version: version.into(),
            label: label.into(),
            editor_bin: bin_dir.join(editor_name),
            runtime_bin: bin_dir.join(runtime_name),
            root_dir,
            is_default,
        }
    }

    /// Returns `(editor_exists, runtime_exists)` for this installation's binaries.
    pub fn binaries_present(&self) -> (bool, bool) {
        (self.editor_bin.is_file(), self.runtime_bin.is_file())
    }
}

/// Persistent hub registry storing known projects, engine installs, and default project directory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubRegistry {
    pub projects: Vec<ProjectEntry>,
    pub installs: Vec<EngineInstall>,
    pub default_projects_dir: PathBuf,
}

impl HubRegistry {
    /// Returns the default user-level registry file path (`~/.aether/hub_registry.ron`).
    pub fn default_registry_path() -> PathBuf {
        user_home_dir()
            .map(|h| h.join(".aether").join("hub_registry.ron"))
            .unwrap_or_else(|| PathBuf::from(".aether/hub_registry.ron"))
    }

    /// Loads the registry from `path`, falling back to [`Self::discover_workspace_defaults`] when
    /// the file does not exist or cannot be parsed.
    pub fn load_or_default(path: &Path) -> Self {
        if path.is_file() {
            match fs::read_to_string(path) {
                Ok(text) => match ron::from_str::<Self>(&text) {
                    Ok(registry) => return registry,
                    Err(err) => {
                        tracing::warn!(
                            path = %path.display(),
                            error = %err,
                            "Failed to parse hub registry RON; falling back to workspace defaults"
                        );
                    }
                },
                Err(err) => {
                    tracing::warn!(
                        path = %path.display(),
                        error = %err,
                        "Failed to read hub registry; falling back to workspace defaults"
                    );
                }
            }
        }
        let root = detect_workspace_root();
        Self::discover_workspace_defaults(&root)
    }

    /// Writes this registry as pretty-printed RON to `path`, creating parent directories as needed.
    pub fn save(&self, path: &Path) -> Result<(), HubError> {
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
            .map_err(|e| HubError::Serialization(e.to_string()))?;
        fs::write(path, text)?;
        Ok(())
    }

    /// Discovers showcase projects from `examples/showcase` and any local `target/release` or
    /// `target/debug` engine installation under `workspace_root`.
    pub fn discover_workspace_defaults(workspace_root: &Path) -> Self {
        let mut projects = Vec::new();
        let showcase_dir = workspace_root.join("examples").join("showcase");

        let highland_rel = "assets/scenes/demo_world.aether.ron";
        if showcase_dir.join(highland_rel).is_file() {
            projects.push(ProjectEntry {
                name: "Highland World Showcase".to_string(),
                path: showcase_dir.clone(),
                entry_scene: highland_rel.to_string(),
                template: StarterTemplate::TopDownRpg,
                engine_version: ENGINE_VERSION.to_string(),
                pinned: true,
                last_opened_label: "Workspace Showcase".to_string(),
            });
        }

        let pbr_rel = "assets/scenes/demo_3d.aether.ron";
        if showcase_dir.join(pbr_rel).is_file() {
            projects.push(ProjectEntry {
                name: "3D PBR Showcase".to_string(),
                path: showcase_dir,
                entry_scene: pbr_rel.to_string(),
                template: StarterTemplate::ThirdPersonAction,
                engine_version: ENGINE_VERSION.to_string(),
                pinned: false,
                last_opened_label: "Workspace Showcase".to_string(),
            });
        }

        let mut installs = Vec::new();
        let bin_dir = workspace_root.join("bin");
        let release_dir = workspace_root.join("target").join("release");
        let debug_dir = workspace_root.join("target").join("debug");
        let editor_name = exe_name("aether-editor");
        let runtime_name = exe_name("aether-runtime");

        let has_bins = |dir: &Path| {
            dir.join(&editor_name).is_file() || dir.join(&runtime_name).is_file()
        };
        let root_has_bins = has_bins(workspace_root);
        let bin_has_bins = has_bins(&bin_dir);
        let release_has_bins = has_bins(&release_dir);
        let debug_has_bins = has_bins(&debug_dir);

        let selected = if root_has_bins {
            Some((workspace_root.to_path_buf(), "Bundled Release"))
        } else if bin_has_bins {
            Some((bin_dir, "Bundled Release"))
        } else if release_has_bins {
            Some((release_dir, "Local Release Build"))
        } else if debug_has_bins {
            Some((debug_dir, "Local Debug Build"))
        } else if release_dir.is_dir() {
            Some((release_dir, "Local Release Build"))
        } else if debug_dir.is_dir() {
            Some((debug_dir, "Local Debug Build"))
        } else {
            None
        };

        if let Some((root_dir, label)) = selected {
            installs.push(EngineInstall {
                version: ENGINE_VERSION.to_string(),
                label: label.to_string(),
                editor_bin: root_dir.join(&editor_name),
                runtime_bin: root_dir.join(&runtime_name),
                root_dir,
                is_default: true,
            });
        }

        Self {
            projects,
            installs,
            default_projects_dir: workspace_root.join("projects"),
        }
    }

    /// Adds a project entry to the front of the registry, replacing any duplicate `(path, entry_scene)`.
    pub fn add_project(&mut self, entry: ProjectEntry) {
        self.projects
            .retain(|p| !(p.path == entry.path && p.entry_scene == entry.entry_scene));
        self.projects.insert(0, entry);
    }

    /// Removes the project at `index`, returning the removed entry.
    pub fn remove_project(&mut self, index: usize) -> Result<ProjectEntry, HubError> {
        if index >= self.projects.len() {
            return Err(HubError::NotFound(format!(
                "project index {index} out of range ({} registered)",
                self.projects.len()
            )));
        }
        Ok(self.projects.remove(index))
    }

    /// Toggles the pinned status of the project at `index` and returns the new pinned value.
    pub fn toggle_pin(&mut self, index: usize) -> Result<bool, HubError> {
        let len = self.projects.len();
        let entry = self.projects.get_mut(index).ok_or_else(|| {
            HubError::NotFound(format!(
                "project index {index} out of range ({len} registered)"
            ))
        })?;
        entry.pinned = !entry.pinned;
        Ok(entry.pinned)
    }

    /// Returns projects matching `query` (case-insensitive) as `(original_index, &ProjectEntry)`
    /// ordered with pinned projects first while preserving relative order inside each group.
    pub fn filtered_projects(&self, query: &str) -> Vec<(usize, &ProjectEntry)> {
        let needle = query.trim().to_ascii_lowercase();
        let mut matches: Vec<(usize, &ProjectEntry)> = self
            .projects
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                if needle.is_empty() {
                    return true;
                }
                p.name.to_ascii_lowercase().contains(&needle)
                    || p.path.to_string_lossy().to_ascii_lowercase().contains(&needle)
                    || p.entry_scene.to_ascii_lowercase().contains(&needle)
                    || p.template.title().to_ascii_lowercase().contains(&needle)
                    || p.template.id().to_ascii_lowercase().contains(&needle)
                    || p.engine_version.to_ascii_lowercase().contains(&needle)
            })
            .collect();
        matches.sort_by_key(|(idx, p)| (!p.pinned, *idx));
        matches
    }

    /// Validates and registers a local [`EngineInstall`].
    ///
    /// Automatically marks the install as default if it is the first install, or clears previous
    /// default flags when `install.is_default` is `true`.
    pub fn add_install(&mut self, mut install: EngineInstall) -> Result<(), HubError> {
        let version = install.version.trim();
        if version.is_empty() {
            return Err(HubError::InvalidInput(
                "engine version cannot be empty".to_string(),
            ));
        }
        let label = install.label.trim();
        if label.is_empty() {
            return Err(HubError::InvalidInput(
                "engine install label cannot be empty".to_string(),
            ));
        }
        install.version = version.to_string();
        install.label = label.to_string();

        if self.installs.is_empty() {
            install.is_default = true;
        } else if install.is_default {
            for existing in &mut self.installs {
                existing.is_default = false;
            }
        }

        if let Some(pos) = self
            .installs
            .iter()
            .position(|e| e.version == install.version && e.root_dir == install.root_dir)
        {
            self.installs[pos] = install;
        } else {
            self.installs.push(install);
        }
        Ok(())
    }

    /// Sets the engine installation at `index` as the default.
    pub fn set_default_install(&mut self, index: usize) -> Result<(), HubError> {
        if index >= self.installs.len() {
            return Err(HubError::NotFound(format!(
                "engine install index {index} out of range ({} registered)",
                self.installs.len()
            )));
        }
        for (i, install) in self.installs.iter_mut().enumerate() {
            install.is_default = i == index;
        }
        Ok(())
    }

    /// Returns the default engine installation, falling back to the first entry if none is marked.
    pub fn default_install(&self) -> Option<&EngineInstall> {
        self.installs
            .iter()
            .find(|i| i.is_default)
            .or_else(|| self.installs.first())
    }

    /// Scaffolds a new project from `template` inside `parent_dir/<name>` via `aether-templates`
    /// and prepends the resulting [`ProjectEntry`] to [`Self::projects`].
    pub fn create_project_from_template(
        &mut self,
        template: StarterTemplate,
        name: &str,
        parent_dir: &Path,
    ) -> Result<ProjectEntry, HubError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(HubError::InvalidInput(
                "project name cannot be empty".to_string(),
            ));
        }
        if trimmed == "."
            || trimmed == ".."
            || trimmed
                .chars()
                .any(|c| c.is_control() || matches!(c, '/' | '\\'))
        {
            return Err(HubError::InvalidInput(format!(
                "project name '{trimmed}' cannot contain path separators or control characters"
            )));
        }

        let target_dir = parent_dir.join(trimmed);
        let scaffolded = scaffold_project(template, trimmed, &target_dir)?;

        let entry = ProjectEntry {
            name: trimmed.to_string(),
            path: scaffolded.project_dir,
            entry_scene: "assets/scenes/main.aether.ron".to_string(),
            template,
            engine_version: ENGINE_VERSION.to_string(),
            pinned: false,
            last_opened_label: "Just created".to_string(),
        };
        self.add_project(entry.clone());
        Ok(entry)
    }
}

/// Spawns an Aether Engine binary (`aether-editor` or `aether-runtime`) with `--scene <scene_abs>`.
pub fn spawn_engine_binary(bin: &Path, scene_abs: &Path) -> Result<Child, HubError> {
    if !bin.is_file() {
        return Err(HubError::NotFound(format!(
            "Engine binary not found at '{}' — build it or register a valid install in Installs.",
            bin.display()
        )));
    }
    if !scene_abs.is_file() {
        return Err(HubError::NotFound(format!(
            "Entry scene not found at '{}'.",
            scene_abs.display()
        )));
    }
    let child = Command::new(bin).arg("--scene").arg(scene_abs).spawn()?;
    Ok(child)
}

/// Returns the platform executable filename (appends `.exe` on Windows).
pub fn exe_name(stem: &str) -> String {
    if std::env::consts::EXE_EXTENSION.is_empty() {
        stem.to_string()
    } else {
        format!("{stem}.{}", std::env::consts::EXE_EXTENSION)
    }
}

fn user_home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

fn detect_workspace_root() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    for ancestor in cwd.ancestors() {
        if ancestor.join("examples").join("showcase").is_dir() {
            return ancestor.to_path_buf();
        }
    }
    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            let editor_name = exe_name("aether-editor");
            let runtime_name = exe_name("aether-runtime");
            for ancestor in exe_dir.ancestors() {
                if ancestor.join("examples").join("showcase").is_dir()
                    || ancestor.join(&editor_name).is_file()
                    || ancestor.join(&runtime_name).is_file()
                {
                    return ancestor.to_path_buf();
                }
            }
        }
    }
    cwd
}
