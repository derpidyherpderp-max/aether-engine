//! Registry managing editor tab, viewport gizmo, and asset importer extensions.

use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::builtins::{
    AsciiHeightmapImporter, BoundsAndLightGizmoExtension, CsvWaypointImporter, SceneStatsExtension,
};
use crate::error::SdkError;
use crate::gizmo_ext::{GizmoDrawContext, GizmoDrawList, ViewportGizmoExtension};
use crate::importer_ext::{AssetImporterExtension, ImportedAssetOutput};
use crate::tab_ext::{EditorTabExtension, ExtensionUiContext};

/// Category of an extension registered inside [`EditorExtensionRegistry`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExtensionKind {
    Tab,
    Gizmo,
    Importer,
}

/// Serializable metadata snapshot describing a registered extension.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtensionMeta {
    pub id: String,
    pub name: String,
    pub kind: ExtensionKind,
    pub description: String,
    pub enabled: bool,
    pub detail: String,
}

struct TabEntry {
    ext: Box<dyn EditorTabExtension>,
    enabled: bool,
}

struct GizmoEntry {
    ext: Box<dyn ViewportGizmoExtension>,
    enabled: bool,
}

struct ImporterEntry {
    ext: Box<dyn AssetImporterExtension>,
    enabled: bool,
}

/// Central container dispatching registered editor tabs, gizmo overlays, and asset importers.
pub struct EditorExtensionRegistry {
    tabs: Vec<TabEntry>,
    gizmos: Vec<GizmoEntry>,
    importers: Vec<ImporterEntry>,
    index: HashMap<String, (ExtensionKind, usize)>,
    order: Vec<String>,
}

impl Default for EditorExtensionRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl EditorExtensionRegistry {
    /// Creates an empty extension registry with no extensions loaded.
    pub fn new() -> Self {
        Self {
            tabs: Vec::new(),
            gizmos: Vec::new(),
            importers: Vec::new(),
            index: HashMap::new(),
            order: Vec::new(),
        }
    }

    /// Creates a registry pre-populated with all four built-in reference extensions.
    pub fn with_builtins() -> Self {
        let mut registry = Self::new();
        let _ = registry.register_tab(Box::new(SceneStatsExtension::new()));
        let _ = registry.register_gizmo(Box::new(BoundsAndLightGizmoExtension::new()));
        let _ = registry.register_importer(Box::new(AsciiHeightmapImporter::new()));
        let _ = registry.register_importer(Box::new(CsvWaypointImporter::new()));
        registry
    }

    /// Registers a custom dockable editor tab extension (enabled by default).
    pub fn register_tab(&mut self, ext: Box<dyn EditorTabExtension>) -> Result<(), SdkError> {
        let id = ext.id().to_string();
        if self.index.contains_key(&id) {
            tracing::warn!(extension_id = %id, "Rejected duplicate tab extension");
            return Err(SdkError::DuplicateExtension(id));
        }
        let slot = self.tabs.len();
        self.tabs.push(TabEntry { ext, enabled: true });
        self.index.insert(id.clone(), (ExtensionKind::Tab, slot));
        self.order.push(id.clone());
        tracing::debug!(extension_id = %id, kind = "tab", "Registered editor extension");
        Ok(())
    }

    /// Registers a custom viewport gizmo overlay extension using `enabled_by_default()`.
    pub fn register_gizmo(&mut self, ext: Box<dyn ViewportGizmoExtension>) -> Result<(), SdkError> {
        let id = ext.id().to_string();
        if self.index.contains_key(&id) {
            tracing::warn!(extension_id = %id, "Rejected duplicate gizmo extension");
            return Err(SdkError::DuplicateExtension(id));
        }
        let enabled = ext.enabled_by_default();
        let slot = self.gizmos.len();
        self.gizmos.push(GizmoEntry { ext, enabled });
        self.index.insert(id.clone(), (ExtensionKind::Gizmo, slot));
        self.order.push(id.clone());
        tracing::debug!(extension_id = %id, kind = "gizmo", enabled, "Registered editor extension");
        Ok(())
    }

    /// Registers a custom asset importer extension (enabled by default).
    pub fn register_importer(
        &mut self,
        ext: Box<dyn AssetImporterExtension>,
    ) -> Result<(), SdkError> {
        let id = ext.id().to_string();
        if self.index.contains_key(&id) {
            tracing::warn!(extension_id = %id, "Rejected duplicate importer extension");
            return Err(SdkError::DuplicateExtension(id));
        }
        let slot = self.importers.len();
        self.importers.push(ImporterEntry { ext, enabled: true });
        self.index
            .insert(id.clone(), (ExtensionKind::Importer, slot));
        self.order.push(id.clone());
        tracing::debug!(extension_id = %id, kind = "importer", "Registered editor extension");
        Ok(())
    }

    /// Enables or disables the extension with `id`. Returns `false` if no such extension exists.
    pub fn set_enabled(&mut self, id: &str, enabled: bool) -> bool {
        let Some(&(kind, slot)) = self.index.get(id) else {
            return false;
        };
        match kind {
            ExtensionKind::Tab => self.tabs[slot].enabled = enabled,
            ExtensionKind::Gizmo => self.gizmos[slot].enabled = enabled,
            ExtensionKind::Importer => self.importers[slot].enabled = enabled,
        }
        tracing::debug!(extension_id = %id, enabled, "Updated extension enabled state");
        true
    }

    /// Returns whether the extension with `id` is currently registered and enabled.
    pub fn is_enabled(&self, id: &str) -> bool {
        let Some(&(kind, slot)) = self.index.get(id) else {
            return false;
        };
        match kind {
            ExtensionKind::Tab => self.tabs[slot].enabled,
            ExtensionKind::Gizmo => self.gizmos[slot].enabled,
            ExtensionKind::Importer => self.importers[slot].enabled,
        }
    }

    /// Returns metadata snapshots for all registered extensions in registration order.
    pub fn list_extensions(&self) -> Vec<ExtensionMeta> {
        self.order
            .iter()
            .filter_map(|id| {
                let &(kind, slot) = self.index.get(id)?;
                Some(match kind {
                    ExtensionKind::Tab => {
                        let entry = &self.tabs[slot];
                        ExtensionMeta {
                            id: entry.ext.id().to_string(),
                            name: entry.ext.title().to_string(),
                            kind: ExtensionKind::Tab,
                            description: entry.ext.description().to_string(),
                            enabled: entry.enabled,
                            detail: entry.ext.category().to_string(),
                        }
                    }
                    ExtensionKind::Gizmo => {
                        let entry = &self.gizmos[slot];
                        ExtensionMeta {
                            id: entry.ext.id().to_string(),
                            name: entry.ext.name().to_string(),
                            kind: ExtensionKind::Gizmo,
                            description: entry.ext.description().to_string(),
                            enabled: entry.enabled,
                            detail: "Viewport Overlay".to_string(),
                        }
                    }
                    ExtensionKind::Importer => {
                        let entry = &self.importers[slot];
                        let detail = entry
                            .ext
                            .extensions()
                            .iter()
                            .map(|ext| format!(".{}", ext.trim_start_matches('.').to_ascii_lowercase()))
                            .collect::<Vec<_>>()
                            .join(", ");
                        ExtensionMeta {
                            id: entry.ext.id().to_string(),
                            name: entry.ext.name().to_string(),
                            kind: ExtensionKind::Importer,
                            description: entry.ext.description().to_string(),
                            enabled: entry.enabled,
                            detail,
                        }
                    }
                })
            })
            .collect()
    }

    /// Returns all registered editor tab IDs in registration order.
    pub fn tab_ids(&self) -> Vec<String> {
        self.tabs
            .iter()
            .map(|entry| entry.ext.id().to_string())
            .collect()
    }

    /// Renders the tab extension matching `id` if it is registered and enabled.
    ///
    /// Returns `true` if the tab was rendered, or `false` if missing or disabled.
    pub fn render_tab(
        &mut self,
        id: &str,
        ctx: &mut ExtensionUiContext<'_>,
        ui: &mut egui::Ui,
    ) -> bool {
        let Some(&(ExtensionKind::Tab, slot)) = self.index.get(id) else {
            return false;
        };
        let entry = &mut self.tabs[slot];
        if !entry.enabled {
            return false;
        }
        entry.ext.render_ui(ctx, ui);
        true
    }

    /// Collects viewport overlay primitives from all enabled gizmo extensions.
    pub fn collect_gizmo_overlays(&self, ctx: &GizmoDrawContext<'_>) -> GizmoDrawList {
        let mut out = GizmoDrawList::new();
        for entry in &self.gizmos {
            if entry.enabled {
                entry.ext.draw_overlay(ctx, &mut out);
            }
        }
        out
    }

    /// Dispatches an in-memory import to the first enabled importer matching `source_name`'s extension.
    ///
    /// Returns `(importer_id, output)` on success.
    pub fn import_bytes(
        &self,
        source_name: &str,
        bytes: &[u8],
    ) -> Result<(String, ImportedAssetOutput), SdkError> {
        let ext = Path::new(source_name)
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| SdkError::UnsupportedFormat(source_name.to_string()))?;

        for entry in &self.importers {
            if !entry.enabled {
                continue;
            }
            let matches = entry
                .ext
                .extensions()
                .iter()
                .any(|cand| cand.trim_start_matches('.').eq_ignore_ascii_case(&ext));
            if matches {
                let importer_id = entry.ext.id().to_string();
                let output = entry.ext.import(source_name, bytes)?;
                return Ok((importer_id, output));
            }
        }

        Err(SdkError::UnsupportedFormat(ext))
    }

    /// Returns a sorted, deduplicated list of lowercase file extensions accepted by enabled importers.
    pub fn supported_import_extensions(&self) -> Vec<String> {
        let mut exts = Vec::new();
        for entry in &self.importers {
            if !entry.enabled {
                continue;
            }
            for raw in entry.ext.extensions() {
                let normalized = raw.trim_start_matches('.').to_ascii_lowercase();
                if !normalized.is_empty() {
                    exts.push(normalized);
                }
            }
        }
        exts.sort();
        exts.dedup();
        exts
    }

    /// Returns `(tab_count, gizmo_count, importer_count)`.
    pub fn counts(&self) -> (usize, usize, usize) {
        (self.tabs.len(), self.gizmos.len(), self.importers.len())
    }
}
