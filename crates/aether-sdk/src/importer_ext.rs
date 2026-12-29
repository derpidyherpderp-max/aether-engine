//! Asset importer extension trait and imported payload types.

use aether_assets::{MeshData, TextureData};
use glam::Vec3;

use crate::error::SdkError;

/// Typed payload produced by an [`AssetImporterExtension`].
#[derive(Clone, Debug)]
pub enum ImportedAssetOutput {
    /// Indexed triangle mesh ready for GPU upload or asset caching.
    Mesh { name: String, mesh: MeshData },
    /// Decoded RGBA8 texture buffer.
    Texture { name: String, texture: TextureData },
    /// Structured RON document ready to be written into the project asset root.
    RonDocument {
        suggested_rel_path: String,
        kind_tag: String,
        ron_text: String,
    },
    /// Lightweight batch of named world-space points to spawn into the active scene.
    SceneFragment {
        summary: String,
        spawned_names: Vec<String>,
        positions: Vec<Vec3>,
    },
}

/// Extension trait for custom in-memory asset format importers.
pub trait AssetImporterExtension: Send {
    /// Stable unique identifier (e.g. `"aether.ascii_heightmap"`).
    fn id(&self) -> &str;
    /// Human-readable display name.
    fn name(&self) -> &str;
    /// Short description shown in the extension manager UI.
    fn description(&self) -> &str;
    /// Supported lowercase file extensions without leading dots (e.g. `&["hmap", "asc"]`).
    fn extensions(&self) -> &[&str];
    /// Parses `bytes` originating from `source_name` into an [`ImportedAssetOutput`].
    fn import(&self, source_name: &str, bytes: &[u8]) -> Result<ImportedAssetOutput, SdkError>;
}
