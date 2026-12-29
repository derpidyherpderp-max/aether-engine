//! Error types for the Aether networking crate.

use crate::protocol::PeerId;
use thiserror::Error;

/// Errors returned by packet framing, transport, replication, RPC routing, and co-dev sessions.
#[derive(Debug, Error)]
pub enum NetError {
    #[error("network I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid packet: {0}")]
    InvalidPacket(String),
    #[error("packet CRC mismatch: expected 0x{expected:08x}, got 0x{actual:08x}")]
    CrcMismatch { expected: u32, actual: u32 },
    #[error("protocol version mismatch: expected {expected}, got {actual}")]
    ProtocolVersionMismatch { expected: u16, actual: u16 },
    #[error("serialization error: {0}")]
    Serialization(String),
    #[error("compression error: {0}")]
    Compression(String),
    #[error("unauthorized RPC '{method}': {reason}")]
    UnauthorizedRpc { method: String, reason: String },
    #[error("unknown RPC method '{0}'")]
    UnknownRpc(String),
    #[error("peer not found: {0}")]
    PeerNotFound(PeerId),
    #[error("network session is not active")]
    SessionNotActive,
    #[error("invalid network configuration: {0}")]
    InvalidConfig(String),
}
