//! Error types emitted by the `aether-render` crate.

use thiserror::Error;

/// Errors returned during GPU initialization, shader validation, render graph evaluation, or readback.
#[derive(Debug, Error)]
pub enum RenderError {
    #[error("No compatible GPU adapter found: {0}")]
    NoAdapter(String),
    #[error("Failed to request GPU device: {0}")]
    RequestDevice(#[from] wgpu::RequestDeviceError),
    #[error("Failed to map GPU readback buffer: {0}")]
    BufferMap(String),
    #[error("GPU device poll failed: {0}")]
    DevicePoll(String),
    #[error("Invalid render graph: {0}")]
    InvalidGraph(String),
    #[error("WGSL shader parse error in {name}: {message}")]
    ShaderParse { name: String, message: String },
    #[error("WGSL shader validation error in {name}: {message}")]
    ShaderValidation { name: String, message: String },
    #[error("Invalid render target dimensions: {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },
    #[error("Image encoding error: {0}")]
    Image(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
