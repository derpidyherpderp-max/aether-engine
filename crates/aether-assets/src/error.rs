use std::path::PathBuf;

use thiserror::Error;

/// Errors produced by asset scanning, loading, serialization, and hot-reload watching.
#[derive(Debug, Error)]
pub enum AssetError {
    #[error("I/O error for '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to load OBJ '{path}': {message}")]
    Obj { path: PathBuf, message: String },
    #[error("failed to load glTF '{path}': {message}")]
    Gltf { path: PathBuf, message: String },
    #[error("failed to load image '{path}': {message}")]
    Image { path: PathBuf, message: String },
    #[error("RON error for '{path}': {message}")]
    Ron { path: PathBuf, message: String },
    #[error("file watcher error: {0}")]
    Notify(String),
    #[error("asset not found: '{0}'")]
    NotFound(PathBuf),
    #[error("invalid asset data: {0}")]
    InvalidData(String),
    #[error("pak archive error: {0}")]
    Pak(String),
}
