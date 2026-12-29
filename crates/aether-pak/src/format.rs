use std::fmt;
use std::io::Read;
use std::path::Path;

use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use flate2::Compression;
use serde::de::{self, EnumAccess, VariantAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use uuid::Uuid;

use crate::error::PakError;

/// Fixed 8-byte magic header identifying `.aetherpak` archives.
pub const PAK_MAGIC: [u8; 8] = *b"AETHPAK\0";

/// Current `.aetherpak` binary format version.
pub const PAK_VERSION: u32 = 1;

/// Fixed size of the little-endian archive header in bytes.
pub const PAK_HEADER_SIZE: usize = 40;

/// Default header flags value (reserved for future extensions).
pub const PAK_DEFAULT_FLAGS: u32 = 0;

/// Compression algorithm applied to an individual archive entry payload.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CompressionMethod {
    #[default]
    Store = 0,
    Lz4 = 1,
    Deflate = 2,
}

/// Fixed 40-byte little-endian header at the start of every `.aetherpak` archive.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PakHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub toc_offset: u64,
    pub toc_len: u64,
    pub entry_count: u32,
    pub toc_crc32: u32,
}

impl PakHeader {
    /// Creates a new v1 header with default flags.
    pub fn new(toc_offset: u64, toc_len: u64, entry_count: u32, toc_crc32: u32) -> Self {
        Self {
            magic: PAK_MAGIC,
            version: PAK_VERSION,
            flags: PAK_DEFAULT_FLAGS,
            toc_offset,
            toc_len,
            entry_count,
            toc_crc32,
        }
    }

    /// Encodes the header into its fixed 40-byte little-endian wire layout.
    pub fn encode(&self) -> [u8; PAK_HEADER_SIZE] {
        let mut buf = [0u8; PAK_HEADER_SIZE];
        buf[0..8].copy_from_slice(&self.magic);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.flags.to_le_bytes());
        buf[16..24].copy_from_slice(&self.toc_offset.to_le_bytes());
        buf[24..32].copy_from_slice(&self.toc_len.to_le_bytes());
        buf[32..36].copy_from_slice(&self.entry_count.to_le_bytes());
        buf[36..40].copy_from_slice(&self.toc_crc32.to_le_bytes());
        buf
    }

    /// Decodes and validates a header from the first 40 bytes of an archive.
    pub fn decode(bytes: &[u8]) -> Result<Self, PakError> {
        if bytes.len() < PAK_HEADER_SIZE {
            return Err(PakError::CorruptHeader(format!(
                "expected at least {PAK_HEADER_SIZE} bytes, found {}",
                bytes.len()
            )));
        }

        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[0..8]);
        if magic != PAK_MAGIC {
            return Err(PakError::BadMagic);
        }

        let version = read_u32_le(bytes, 8)?;
        if version != PAK_VERSION {
            return Err(PakError::UnsupportedVersion(version));
        }

        let flags = read_u32_le(bytes, 12)?;
        let toc_offset = read_u64_le(bytes, 16)?;
        let toc_len = read_u64_le(bytes, 24)?;
        let entry_count = read_u32_le(bytes, 32)?;
        let toc_crc32 = read_u32_le(bytes, 36)?;

        if toc_offset < PAK_HEADER_SIZE as u64 {
            return Err(PakError::CorruptHeader(format!(
                "toc_offset {toc_offset} overlaps header ({PAK_HEADER_SIZE} bytes)"
            )));
        }

        Ok(Self {
            magic,
            version,
            flags,
            toc_offset,
            toc_len,
            entry_count,
            toc_crc32,
        })
    }

    /// Validates that the TOC byte range fits cleanly inside an archive of `total_size` bytes.
    pub fn validate_toc_bounds(&self, total_size: u64) -> Result<(), PakError> {
        let toc_end = self.toc_offset.checked_add(self.toc_len).ok_or_else(|| {
            PakError::CorruptHeader("toc_offset + toc_len overflows u64".to_string())
        })?;
        if toc_end > total_size {
            return Err(PakError::CorruptHeader(format!(
                "TOC range [{}, {}) exceeds archive size {total_size}",
                self.toc_offset, toc_end
            )));
        }
        Ok(())
    }
}

/// Table-of-contents metadata record describing one bundled asset entry.
///
/// `crc32` covers the uncompressed payload bytes; header `toc_crc32` covers the serialized TOC bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PakEntryMeta {
    pub rel_path: String,
    pub guid: Option<Uuid>,
    pub kind_tag: String,
    pub compression: CompressionMethod,
    pub offset: u64,
    pub compressed_size: u64,
    pub uncompressed_size: u64,
    pub crc32: u32,
}

/// Aggregate size and compression statistics for an archive.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PakStats {
    pub entry_count: usize,
    pub total_uncompressed_bytes: u64,
    pub total_compressed_bytes: u64,
    pub archive_size_bytes: u64,
    pub stored_count: usize,
    pub lz4_count: usize,
    pub deflate_count: usize,
}

impl PakStats {
    /// Computes aggregate statistics from finalized TOC entries and total archive size.
    pub(crate) fn from_entries(entries: &[PakEntryMeta], archive_size_bytes: u64) -> Self {
        let mut stats = Self {
            entry_count: entries.len(),
            archive_size_bytes,
            ..Self::default()
        };
        for entry in entries {
            stats.total_uncompressed_bytes = stats
                .total_uncompressed_bytes
                .saturating_add(entry.uncompressed_size);
            stats.total_compressed_bytes = stats
                .total_compressed_bytes
                .saturating_add(entry.compressed_size);
            match entry.compression {
                CompressionMethod::Store => stats.stored_count += 1,
                CompressionMethod::Lz4 => stats.lz4_count += 1,
                CompressionMethod::Deflate => stats.deflate_count += 1,
            }
        }
        stats
    }

    /// Returns `compressed / uncompressed` (`1.0` when uncompressed total is zero).
    pub fn compression_ratio(&self) -> f32 {
        if self.total_uncompressed_bytes == 0 {
            1.0
        } else {
            self.total_compressed_bytes as f32 / self.total_uncompressed_bytes as f32
        }
    }

    /// Returns percentage of payload bytes saved relative to uncompressed size (`0.0` when empty).
    pub fn savings_percent(&self) -> f32 {
        if self.total_uncompressed_bytes == 0 {
            0.0
        } else {
            (1.0 - self.compression_ratio()) * 100.0
        }
    }
}

/// Summary produced by verifying every entry's decompression and CRC32 checksum.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PakVerifyReport {
    pub verified_entries: usize,
    pub total_bytes: u64,
    pub ok: bool,
    pub errors: Vec<String>,
}

/// Normalizes a relative archive path to forward slashes, stripping leading `./` prefixes
/// and rejecting absolute paths, drive prefixes, NUL bytes, empty paths, and `..` traversal.
pub(crate) fn normalize_rel_path(raw: &str) -> Result<String, PakError> {
    if raw.contains('\0') {
        return Err(PakError::InvalidPath("path contains NUL byte".to_string()));
    }

    let replaced = raw.replace('\\', "/");
    let mut trimmed = replaced.as_str();
    while let Some(rest) = trimmed.strip_prefix("./") {
        trimmed = rest;
    }

    if trimmed.starts_with('/') {
        return Err(PakError::InvalidPath(format!(
            "absolute path is not allowed: '{raw}'"
        )));
    }

    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(PakError::InvalidPath(format!(
            "drive-prefixed path is not allowed: '{raw}'"
        )));
    }

    let mut parts = Vec::new();
    for segment in trimmed.split('/') {
        match segment {
            "" | "." => continue,
            ".." => {
                return Err(PakError::InvalidPath(format!(
                    "parent traversal ('..') is not allowed: '{raw}'"
                )));
            }
            seg => parts.push(seg),
        }
    }

    if parts.is_empty() {
        return Err(PakError::InvalidPath(format!(
            "path resolves to empty string: '{raw}'"
        )));
    }

    Ok(parts.join("/"))
}

/// Compresses `raw` using `requested`, automatically falling back to [`CompressionMethod::Store`]
/// when compression does not strictly reduce payload size.
pub(crate) fn compress_payload(
    raw: &[u8],
    requested: CompressionMethod,
) -> Result<(Vec<u8>, CompressionMethod), PakError> {
    match requested {
        CompressionMethod::Store => Ok((raw.to_vec(), CompressionMethod::Store)),
        CompressionMethod::Lz4 => {
            let compressed = lz4_flex::block::compress_prepend_size(raw);
            if compressed.len() >= raw.len() {
                Ok((raw.to_vec(), CompressionMethod::Store))
            } else {
                Ok((compressed, CompressionMethod::Lz4))
            }
        }
        CompressionMethod::Deflate => {
            use std::io::Write;
            let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
            encoder
                .write_all(raw)
                .map_err(|e| PakError::Compression(format!("deflate write failed: {e}")))?;
            let compressed = encoder
                .finish()
                .map_err(|e| PakError::Compression(format!("deflate finish failed: {e}")))?;
            if compressed.len() >= raw.len() {
                Ok((raw.to_vec(), CompressionMethod::Store))
            } else {
                Ok((compressed, CompressionMethod::Deflate))
            }
        }
    }
}

/// Decompresses an entry payload and validates both exact output length and CRC32.
pub(crate) fn decompress_and_verify(
    meta: &PakEntryMeta,
    payload: &[u8],
) -> Result<Vec<u8>, PakError> {
    let decompressed = match meta.compression {
        CompressionMethod::Store => {
            if payload.len() as u64 != meta.uncompressed_size {
                return Err(PakError::Decompression(format!(
                    "'{}': stored size mismatch (expected {}, got {})",
                    meta.rel_path,
                    meta.uncompressed_size,
                    payload.len()
                )));
            }
            payload.to_vec()
        }
        CompressionMethod::Lz4 => {
            if payload.len() < 4 {
                return Err(PakError::Decompression(format!(
                    "'{}': LZ4 payload truncated ({} bytes)",
                    meta.rel_path,
                    payload.len()
                )));
            }
            let encoded_len = read_u32_le(payload, 0)? as u64;
            if encoded_len != meta.uncompressed_size {
                return Err(PakError::Decompression(format!(
                    "'{}': LZ4 size prefix mismatch (expected {}, got {encoded_len})",
                    meta.rel_path, meta.uncompressed_size
                )));
            }
            lz4_flex::block::decompress_size_prepended(payload).map_err(|e| {
                PakError::Decompression(format!("'{}': LZ4 decode failed: {e}", meta.rel_path))
            })?
        }
        CompressionMethod::Deflate => {
            let max_bytes = meta.uncompressed_size.saturating_add(1);
            let mut decoder = DeflateDecoder::new(payload).take(max_bytes);
            let mut out = Vec::with_capacity(
                usize::try_from(meta.uncompressed_size)
                    .unwrap_or(0)
                    .min(16 * 1024 * 1024),
            );
            decoder.read_to_end(&mut out).map_err(|e| {
                PakError::Decompression(format!("'{}': deflate decode failed: {e}", meta.rel_path))
            })?;
            if out.len() as u64 != meta.uncompressed_size {
                return Err(PakError::Decompression(format!(
                    "'{}': deflate size mismatch (expected {}, got {})",
                    meta.rel_path,
                    meta.uncompressed_size,
                    out.len()
                )));
            }
            out
        }
    };

    let actual_crc = crc32fast::hash(&decompressed);
    if actual_crc != meta.crc32 {
        return Err(PakError::CrcMismatch {
            path: meta.rel_path.clone(),
            expected: meta.crc32,
            actual: actual_crc,
        });
    }

    Ok(decompressed)
}

/// Best-effort reader for sibling `<asset>.meta` RON sidecar files.
/// Extracts `id` (UUID) and `kind` (enum variant identifier or quoted string) if present.
pub(crate) fn read_sidecar_meta(asset_path: &Path) -> (Option<Uuid>, String) {
    let mut meta_os = asset_path.as_os_str().to_os_string();
    meta_os.push(".meta");
    let meta_path = Path::new(&meta_os);

    let Ok(text) = std::fs::read_to_string(meta_path) else {
        return (None, String::new());
    };

    parse_sidecar_meta_ron(&text)
}

/// Parses `.meta` RON text best-effort to extract `id` UUID and `kind` tag string.
pub(crate) fn parse_sidecar_meta_ron(text: &str) -> (Option<Uuid>, String) {
    let options =
        ron::Options::default().with_default_extension(ron::extensions::Extensions::IMPLICIT_SOME);
    if let Ok(parsed) = options.from_str::<SidecarEnumMeta>(text) {
        return (parsed.id, parsed.kind.0);
    }
    if let Ok(parsed) = options.from_str::<SidecarStringMeta>(text) {
        return (parsed.id, parsed.kind);
    }
    if let Ok(parsed) = options.from_str::<SidecarIdOnlyMeta>(text) {
        return (parsed.id, String::new());
    }
    (None, String::new())
}

#[derive(Deserialize)]
struct SidecarEnumMeta {
    #[serde(default)]
    id: Option<Uuid>,
    #[serde(default)]
    kind: SidecarKindVariant,
}

#[derive(Default)]
struct SidecarKindVariant(String);

impl<'de> Deserialize<'de> for SidecarKindVariant {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct VariantNameVisitor;

        impl<'de> Visitor<'de> for VariantNameVisitor {
            type Value = String;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an enum variant identifier")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(v.to_owned())
            }
        }

        struct KindEnumVisitor;

        impl<'de> Visitor<'de> for KindEnumVisitor {
            type Value = SidecarKindVariant;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a unit enum variant")
            }

            fn visit_enum<A>(self, data: A) -> Result<Self::Value, A::Error>
            where
                A: EnumAccess<'de>,
            {
                let (name, variant) = data.variant_seed(VariantNameSeed)?;
                variant.unit_variant()?;
                Ok(SidecarKindVariant(name))
            }
        }

        struct VariantNameSeed;

        impl<'de> de::DeserializeSeed<'de> for VariantNameSeed {
            type Value = String;

            fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
            where
                D: Deserializer<'de>,
            {
                deserializer.deserialize_identifier(VariantNameVisitor)
            }
        }

        deserializer.deserialize_enum("AssetKind", &[], KindEnumVisitor)
    }
}

#[derive(Deserialize)]
struct SidecarStringMeta {
    #[serde(default)]
    id: Option<Uuid>,
    #[serde(default)]
    kind: String,
}

#[derive(Deserialize)]
struct SidecarIdOnlyMeta {
    #[serde(default)]
    id: Option<Uuid>,
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, PakError> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| PakError::CorruptHeader(format!("truncated u32 at offset {offset}")))?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| PakError::CorruptHeader(format!("invalid u32 width at offset {offset}")))?;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Result<u64, PakError> {
    let slice = bytes
        .get(offset..offset + 8)
        .ok_or_else(|| PakError::CorruptHeader(format!("truncated u64 at offset {offset}")))?;
    let arr: [u8; 8] = slice
        .try_into()
        .map_err(|_| PakError::CorruptHeader(format!("invalid u64 width at offset {offset}")))?;
    Ok(u64::from_le_bytes(arr))
}
