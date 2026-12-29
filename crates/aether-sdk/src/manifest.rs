//! Extension package manifests (`.aetherext.ron`), discovery, semver compatibility,
//! and built-in community catalog entries.

use std::fs;
use std::path::Path;

use ron::ser::PrettyConfig;
use serde::{Deserialize, Serialize};

use crate::error::SdkError;
use crate::registry::ExtensionKind;

/// Serializable package metadata for a shareable Aether Editor extension (`.aetherext.ron`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtensionManifest {
    pub id: String,
    pub name: String,
    pub version: String,
    pub author: String,
    pub kind: ExtensionKind,
    pub min_engine_version: String,
    pub description: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub repository_url: String,
}

impl ExtensionManifest {
    /// Writes this manifest as pretty-printed RON to `path`.
    pub fn save_ron(&self, path: impl AsRef<Path>) -> Result<(), SdkError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| SdkError::ImportFailed(format!("failed to create dir: {e}")))?;
            }
        }
        let encoded = ron::ser::to_string_pretty(self, PrettyConfig::default())
            .map_err(|e| SdkError::ImportFailed(format!("manifest serialize error: {e}")))?;
        fs::write(path, encoded)
            .map_err(|e| SdkError::ImportFailed(format!("manifest write error: {e}")))?;
        Ok(())
    }

    /// Reads an [`ExtensionManifest`] from a `.aetherext.ron` file on disk.
    pub fn load_ron(path: impl AsRef<Path>) -> Result<Self, SdkError> {
        let raw = fs::read_to_string(path)
            .map_err(|e| SdkError::ImportFailed(format!("manifest read error: {e}")))?;
        ron::from_str(&raw)
            .map_err(|e| SdkError::ImportFailed(format!("manifest parse error: {e}")))
    }

    /// Returns `true` if `engine_ver` satisfies `self.min_engine_version` using major.minor semver comparison.
    pub fn is_compatible_with_engine(&self, engine_ver: &str) -> bool {
        let Some((min_maj, min_min)) = parse_major_minor(&self.min_engine_version) else {
            return false;
        };
        let Some((eng_maj, eng_min)) = parse_major_minor(engine_ver) else {
            return false;
        };
        eng_maj > min_maj || (eng_maj == min_maj && eng_min >= min_min)
    }

    /// Returns a curated offline catalog describing the built-in SDK packages and example extensions.
    pub fn sample_catalog() -> Vec<Self> {
        vec![
            Self {
                id: "aether.scene_stats".to_string(),
                name: "Scene Health & Stats".to_string(),
                version: "1.0.1".to_string(),
                author: "Aether Core Team".to_string(),
                kind: ExtensionKind::Tab,
                min_engine_version: "1.0.0".to_string(),
                description: "Audits missing cameras/lights, zero-scale transforms, and duplicate names with clickable jump-to-entity diagnostics.".to_string(),
                tags: vec!["diagnostics".to_string(), "qa".to_string(), "builtin".to_string()],
                repository_url: "https://github.com/derpidyherpderp-max/aether-engine".to_string(),
            },
            Self {
                id: "aether.bounds_and_lights".to_string(),
                name: "Bounds & Light Rings".to_string(),
                version: "1.0.1".to_string(),
                author: "Aether Core Team".to_string(),
                kind: ExtensionKind::Gizmo,
                min_engine_version: "1.0.0".to_string(),
                description: "Projects selection bounding spheres, light attenuation rings, and nav-agent headings into the 3D viewport.".to_string(),
                tags: vec!["viewport".to_string(), "gizmo".to_string(), "builtin".to_string()],
                repository_url: "https://github.com/derpidyherpderp-max/aether-engine".to_string(),
            },
            Self {
                id: "aether.ascii_heightmap".to_string(),
                name: "ASCII Heightmap Importer".to_string(),
                version: "1.0.1".to_string(),
                author: "Aether Core Team".to_string(),
                kind: ExtensionKind::Importer,
                min_engine_version: "1.0.0".to_string(),
                description: "Converts whitespace-delimited .hmap and .asc grids into normalized TerrainAsset RON files.".to_string(),
                tags: vec!["terrain".to_string(), "importer".to_string(), "builtin".to_string()],
                repository_url: "https://github.com/derpidyherpderp-max/aether-engine".to_string(),
            },
            Self {
                id: "aether.csv_waypoints".to_string(),
                name: "CSV Waypoint Importer".to_string(),
                version: "1.0.1".to_string(),
                author: "Aether Core Team".to_string(),
                kind: ExtensionKind::Importer,
                min_engine_version: "1.0.0".to_string(),
                description: "Imports patrol routes and spawn markers from .waypoints and .csv spreadsheets as undoable scene entities.".to_string(),
                tags: vec!["ai".to_string(), "waypoints".to_string(), "builtin".to_string()],
                repository_url: "https://github.com/derpidyherpderp-max/aether-engine".to_string(),
            },
        ]
    }
}

/// Scans `dir` for `*.aetherext.ron` manifest files and returns parsed manifests sorted by `id`.
pub fn discover_manifests(dir: &Path) -> Vec<ExtensionManifest> {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut manifests = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_manifest = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.to_ascii_lowercase().ends_with(".aetherext.ron"));
        if !is_manifest {
            continue;
        }
        if let Ok(manifest) = ExtensionManifest::load_ron(&path) {
            manifests.push(manifest);
        }
    }
    manifests.sort_by(|a, b| a.id.cmp(&b.id));
    manifests
}

fn parse_major_minor(version: &str) -> Option<(u32, u32)> {
    let trimmed = version.trim().trim_start_matches('v');
    let mut parts = trimmed.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u32>().ok()?;
    Some((major, minor))
}
