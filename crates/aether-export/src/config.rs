use std::fs;
use std::path::{Path, PathBuf};

use aether_pak::{CompressionMethod, PakStats, PakVerifyReport};
use serde::{Deserialize, Serialize};

use crate::error::ExportError;

/// Supported export targets for Aether Engine builds.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExportTarget {
    #[default]
    LinuxX64,
    WindowsX64,
    MacOsArm64,
    MacOsX64,
    WebAssemblyWebGpu,
}

impl ExportTarget {
    /// Ordered list of every supported export target.
    pub const ALL: [Self; 5] = [
        Self::LinuxX64,
        Self::WindowsX64,
        Self::MacOsArm64,
        Self::MacOsX64,
        Self::WebAssemblyWebGpu,
    ];

    /// Human-readable target name for UI labels and reports.
    pub fn display_name(self) -> &'static str {
        match self {
            Self::LinuxX64 => "Linux (x86_64)",
            Self::WindowsX64 => "Windows (x86_64)",
            Self::MacOsArm64 => "macOS (Apple Silicon / arm64)",
            Self::MacOsX64 => "macOS (Intel / x86_64)",
            Self::WebAssemblyWebGpu => "WebAssembly (WebGPU)",
        }
    }

    /// Rust/LLVM target triple associated with this export target.
    pub fn triple(self) -> &'static str {
        match self {
            Self::LinuxX64 => "x86_64-unknown-linux-gnu",
            Self::WindowsX64 => "x86_64-pc-windows-msvc",
            Self::MacOsArm64 => "aarch64-apple-darwin",
            Self::MacOsX64 => "x86_64-apple-darwin",
            Self::WebAssemblyWebGpu => "wasm32-unknown-unknown",
        }
    }

    /// Compact identifier suitable for directory names, CLI flags, and manifests.
    pub fn short_id(self) -> &'static str {
        match self {
            Self::LinuxX64 => "linux-x64",
            Self::WindowsX64 => "windows-x64",
            Self::MacOsArm64 => "macos-arm64",
            Self::MacOsX64 => "macos-x64",
            Self::WebAssemblyWebGpu => "wasm32-webgpu",
        }
    }

    /// Platform executable filename derived from a sanitized application slug.
    pub fn executable_name(self, slug: &str) -> String {
        match self {
            Self::LinuxX64 | Self::MacOsArm64 | Self::MacOsX64 => slug.to_string(),
            Self::WindowsX64 => format!("{slug}.exe"),
            Self::WebAssemblyWebGpu => format!("{slug}.wasm"),
        }
    }

    /// Returns the export target corresponding to the current host platform.
    pub fn host_native() -> Self {
        if cfg!(target_os = "windows") {
            Self::WindowsX64
        } else if cfg!(target_os = "macos") {
            if cfg!(target_arch = "aarch64") {
                Self::MacOsArm64
            } else {
                Self::MacOsX64
            }
        } else if cfg!(target_arch = "wasm32") {
            Self::WebAssemblyWebGpu
        } else {
            Self::LinuxX64
        }
    }
}

/// Cargo compilation profile used when selecting or building a runtime binary.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExportProfile {
    Debug,
    #[default]
    Release,
}

impl ExportProfile {
    /// Ordered list of supported build profiles.
    pub const ALL: [Self; 2] = [Self::Debug, Self::Release];

    /// Display label for the profile.
    pub fn label(self) -> &'static str {
        match self {
            Self::Debug => "Debug",
            Self::Release => "Release",
        }
    }

    pub(crate) fn target_subdir(self) -> &'static str {
        match self {
            Self::Debug => "debug",
            Self::Release => "release",
        }
    }
}

/// Preset controlling how assets are compressed inside `game.aetherpak`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PakCompressionPreset {
    #[default]
    FastLz4,
    CompactDeflate,
    Uncompressed,
}

impl PakCompressionPreset {
    /// Ordered list of supported compression presets.
    pub const ALL: [Self; 3] = [Self::FastLz4, Self::CompactDeflate, Self::Uncompressed];

    /// Human-readable label for the compression preset.
    pub fn label(self) -> &'static str {
        match self {
            Self::FastLz4 => "Fast (LZ4)",
            Self::CompactDeflate => "Compact (Deflate)",
            Self::Uncompressed => "Uncompressed (Store)",
        }
    }

    /// Maps this preset to the underlying [`aether_pak::CompressionMethod`].
    pub fn to_method(self) -> CompressionMethod {
        match self {
            Self::FastLz4 => CompressionMethod::Lz4,
            Self::CompactDeflate => CompressionMethod::Deflate,
            Self::Uncompressed => CompressionMethod::Store,
        }
    }
}

/// Full configuration describing an exported game bundle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportConfig {
    pub app_name: String,
    pub app_id: String,
    pub version: String,
    pub entry_scene: String,
    pub assets_dir: PathBuf,
    pub output_dir: PathBuf,
    pub target: ExportTarget,
    pub profile: ExportProfile,
    pub compression: PakCompressionPreset,
    pub window_width: u32,
    pub window_height: u32,
    pub fullscreen: bool,
    pub compile_binary: bool,
    pub include_debug_symbols: bool,
}

impl Default for ExportConfig {
    fn default() -> Self {
        Self::preset_showcase_linux()
    }
}

impl ExportConfig {
    /// Default Linux x86_64 showcase export preset.
    pub fn preset_showcase_linux() -> Self {
        Self {
            app_name: "Aether Showcase".to_string(),
            app_id: "com.aether.showcase".to_string(),
            version: "0.1.0".to_string(),
            entry_scene: "scenes/showcase.aether.ron".to_string(),
            assets_dir: PathBuf::from("assets"),
            output_dir: PathBuf::from("exports/linux-x64"),
            target: ExportTarget::LinuxX64,
            profile: ExportProfile::Release,
            compression: PakCompressionPreset::FastLz4,
            window_width: 1280,
            window_height: 720,
            fullscreen: false,
            compile_binary: true,
            include_debug_symbols: false,
        }
    }

    /// Default WebAssembly / WebGPU showcase export preset.
    pub fn preset_showcase_webgpu() -> Self {
        Self {
            app_name: "Aether Showcase".to_string(),
            app_id: "com.aether.showcase".to_string(),
            version: "0.1.0".to_string(),
            entry_scene: "scenes/showcase.aether.ron".to_string(),
            assets_dir: PathBuf::from("assets"),
            output_dir: PathBuf::from("exports/wasm32-webgpu"),
            target: ExportTarget::WebAssemblyWebGpu,
            profile: ExportProfile::Release,
            compression: PakCompressionPreset::CompactDeflate,
            window_width: 1280,
            window_height: 720,
            fullscreen: false,
            compile_binary: false,
            include_debug_symbols: false,
        }
    }

    /// Serializes this configuration to a pretty-formatted `.export.ron` file.
    pub fn save_ron(&self, path: &Path) -> Result<(), ExportError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let text = ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| ExportError::Serialization(format!("failed to serialize ExportConfig: {e}")))?;
        fs::write(path, text)?;
        Ok(())
    }

    /// Loads an [`ExportConfig`] from a `.export.ron` file on disk.
    pub fn load_ron(path: &Path) -> Result<Self, ExportError> {
        let text = fs::read_to_string(path)?;
        ron::from_str(&text)
            .map_err(|e| ExportError::Serialization(format!("failed to parse ExportConfig RON: {e}")))
    }

    /// Returns a sanitized lowercase ASCII slug derived from [`Self::app_name`].
    pub fn app_slug(&self) -> String {
        let mut slug = String::with_capacity(self.app_name.len());
        let mut pending_dash = false;

        for ch in self.app_name.chars() {
            if ch.is_ascii_alphanumeric() {
                if pending_dash && !slug.is_empty() {
                    slug.push('-');
                }
                slug.push(ch.to_ascii_lowercase());
                pending_dash = false;
            } else if !slug.is_empty() {
                pending_dash = true;
            }
        }

        if slug.is_empty() {
            "aether-app".to_string()
        } else {
            slug
        }
    }
}

/// Launch metadata written as `aether_launch.ron` inside every exported bundle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchManifest {
    pub app_name: String,
    pub app_id: String,
    pub version: String,
    pub target_triple: String,
    pub entry_scene: String,
    pub pak_filename: String,
    pub pak_entry_count: usize,
    pub pak_size_bytes: u64,
    pub window_width: u32,
    pub window_height: u32,
    pub fullscreen: bool,
}

/// Summary report returned after a successful export.
#[derive(Clone, Debug)]
pub struct ExportReport {
    pub target: ExportTarget,
    pub output_dir: PathBuf,
    pub pak_path: PathBuf,
    pub pak_stats: PakStats,
    pub verify_report: PakVerifyReport,
    pub generated_files: Vec<String>,
    pub binary_bundled: bool,
    pub warnings: Vec<String>,
    pub duration_ms: f32,
}
