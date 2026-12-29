//! Aether Engine Editor Extension SDK: custom tabs, viewport gizmos, and asset importers.

pub mod builtins;
pub mod error;
pub mod gizmo_ext;
pub mod importer_ext;
pub mod manifest;
pub mod registry;
pub mod tab_ext;

pub use builtins::{
    audit_scene_health, AsciiHeightmapImporter, BoundsAndLightGizmoExtension, CsvWaypointImporter,
    SceneComponentStats, SceneHealthIssue, SceneHealthSeverity, SceneStatsExtension,
};
pub use error::SdkError;
pub use gizmo_ext::{GizmoDrawCommand, GizmoDrawContext, GizmoDrawList, ViewportGizmoExtension};
pub use importer_ext::{AssetImporterExtension, ImportedAssetOutput};
pub use manifest::{discover_manifests, ExtensionManifest};
pub use registry::{EditorExtensionRegistry, ExtensionKind, ExtensionMeta};
pub use tab_ext::{EditorTabExtension, ExtensionCommand, ExtensionUiContext};
