use std::path::{Path, PathBuf};

use ron::ser::PrettyConfig;
use serde::de::DeserializeOwned;
use serde::Serialize;
use thiserror::Error;

/// Errors produced by AI asset serialization, validation, and navmesh operations.
#[derive(Debug, Error)]
pub enum AiError {
    #[error("I/O error for '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("RON error for '{path}': {message}")]
    Ron { path: PathBuf, message: String },
    #[error("invalid behavior tree: {0}")]
    InvalidBehaviorTree(String),
    #[error("invalid FSM: {0}")]
    InvalidFsm(String),
    #[error("invalid navmesh: {0}")]
    InvalidNavMesh(String),
}

pub(crate) fn save_ron_file<T: Serialize>(value: &T, path: &Path) -> Result<(), AiError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|source| AiError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        }
    }
    let cfg = PrettyConfig::new().depth_limit(8).enumerate_arrays(false);
    let serialized = ron::ser::to_string_pretty(value, cfg).map_err(|err| AiError::Ron {
        path: path.to_path_buf(),
        message: err.to_string(),
    })?;
    std::fs::write(path, serialized).map_err(|source| AiError::Io {
        path: path.to_path_buf(),
        source,
    })
}

pub(crate) fn load_ron_file<T: DeserializeOwned>(path: &Path) -> Result<T, AiError> {
    let contents = std::fs::read_to_string(path).map_err(|source| AiError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    ron::from_str(&contents).map_err(|err| AiError::Ron {
        path: path.to_path_buf(),
        message: err.to_string(),
    })
}
