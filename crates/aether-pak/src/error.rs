use std::io;

use thiserror::Error;

/// Errors produced while building, opening, reading, or verifying `.aetherpak` archives.
#[derive(Debug, Error)]
pub enum PakError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),

    #[error("invalid archive magic bytes (expected AETHPAK\\0)")]
    BadMagic,

    #[error("unsupported archive version {0}")]
    UnsupportedVersion(u32),

    #[error("corrupt archive header: {0}")]
    CorruptHeader(String),

    #[error("corrupt archive table of contents: {0}")]
    CorruptToc(String),

    #[error("archive entry not found: {0}")]
    EntryNotFound(String),

    #[error("compression failed: {0}")]
    Compression(String),

    #[error("decompression failed: {0}")]
    Decompression(String),

    #[error("CRC32 mismatch for '{path}': expected 0x{expected:08x}, got 0x{actual:08x}")]
    CrcMismatch {
        path: String,
        expected: u32,
        actual: u32,
    },

    #[error("invalid archive entry path: {0}")]
    InvalidPath(String),

    #[error("serialization error: {0}")]
    Serialization(String),
}
