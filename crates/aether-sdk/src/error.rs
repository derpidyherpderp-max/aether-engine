//! Error types returned by the Aether Engine Editor Extension SDK.

use thiserror::Error;

/// Errors produced by extension registration, lookup, and asset import dispatch.
#[derive(Debug, Error)]
pub enum SdkError {
    /// Attempted to register an extension whose ID is already present in the registry.
    #[error("Extension '{0}' is already registered")]
    DuplicateExtension(String),
    /// Referenced an extension ID that is not registered.
    #[error("Extension '{0}' was not found")]
    ExtensionNotFound(String),
    /// No enabled importer supports the requested asset format or file extension.
    #[error("Unsupported asset format: '{0}'")]
    UnsupportedFormat(String),
    /// An asset importer encountered invalid or malformed input data.
    #[error("Asset import failed: {0}")]
    ImportFailed(String),
    /// Underlying filesystem or byte-stream I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Serialization or deserialization failure for extension metadata or documents.
    #[error("Serialization error: {0}")]
    Serialization(String),
}
