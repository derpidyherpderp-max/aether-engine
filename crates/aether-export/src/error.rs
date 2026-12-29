use std::io;
use std::path::PathBuf;

use thiserror::Error;

/// Errors produced while validating, bundling, verifying, or packaging multi-platform exports.
#[derive(Debug, Error)]
pub enum ExportError {
    #[error("invalid export configuration: {0}")]
    Validation(String),

    #[error("assets directory does not exist or is not a directory: {0}")]
    MissingAssetsDir(PathBuf),

    #[error("entry scene does not exist or is not a file: {0}")]
    MissingEntryScene(PathBuf),

    #[error("archive error: {0}")]
    Pak(#[from] aether_pak::PakError),

    #[error("I/O error: {0}")]
    Io(#[from] io::Error),

    #[error("serialization error: {0}")]
    Serialization(String),

    #[error("command failed: {0}")]
    CommandFailed(String),
}
