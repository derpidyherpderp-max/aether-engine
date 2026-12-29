use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use uuid::Uuid;

use crate::error::PakError;
use crate::format::{
    compress_payload, normalize_rel_path, read_sidecar_meta, CompressionMethod, PakEntryMeta,
    PakHeader, PakStats, PAK_HEADER_SIZE,
};

struct PendingEntry {
    guid: Option<Uuid>,
    kind_tag: String,
    method: CompressionMethod,
    bytes: Vec<u8>,
}

/// Deterministic builder for compressed `.aetherpak` virtual asset bundles.
#[derive(Default)]
pub struct PakBuilder {
    entries: BTreeMap<String, PendingEntry>,
}

impl PakBuilder {
    /// Creates an empty archive builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of queued entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no entries have been added.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Queues raw bytes under `rel_path` (forward-slash normalized).
    /// Replacing an existing normalized path overwrites the earlier entry.
    pub fn add_bytes(
        &mut self,
        rel_path: &str,
        bytes: impl AsRef<[u8]>,
        guid: Option<Uuid>,
        kind_tag: impl Into<String>,
        method: CompressionMethod,
    ) -> Result<&mut Self, PakError> {
        let normalized = normalize_rel_path(rel_path)?;
        self.entries.insert(
            normalized,
            PendingEntry {
                guid,
                kind_tag: kind_tag.into(),
                method,
                bytes: bytes.as_ref().to_vec(),
            },
        );
        Ok(self)
    }

    /// Reads `abs_path` from disk and queues it under `rel_path`, reading a sibling
    /// `<abs_path>.meta` RON file best-effort to extract `id` UUID and `kind` tag.
    pub fn add_file(
        &mut self,
        rel_path: &str,
        abs_path: &Path,
        method: CompressionMethod,
    ) -> Result<&mut Self, PakError> {
        let bytes = fs::read(abs_path)?;
        let (guid, kind_tag) = read_sidecar_meta(abs_path);
        self.add_bytes(rel_path, bytes, guid, kind_tag, method)
    }

    /// Recursively walks `root`, adding all non-`.meta` files outside hidden directories.
    ///
    /// Paths are normalized with forward slashes relative to `root`, sibling `<file>.meta`
    /// RON files are read best-effort for `id`/`kind`, and entries are sorted deterministically.
    pub fn add_directory(
        &mut self,
        root: &Path,
        method: CompressionMethod,
    ) -> Result<usize, PakError> {
        let mut files = Vec::new();
        collect_files(root, &mut files)?;
        files.sort();

        let mut added = 0usize;
        for abs_path in files {
            let rel = abs_path
                .strip_prefix(root)
                .map_err(|e| PakError::InvalidPath(format!("strip_prefix failed: {e}")))?;
            let rel_str = rel
                .to_str()
                .ok_or_else(|| PakError::InvalidPath(format!("non-UTF8 path: {}", rel.display())))?
                .replace('\\', "/");
            self.add_file(&rel_str, &abs_path, method)?;
            added += 1;
        }
        Ok(added)
    }

    /// Serializes all queued entries into an in-memory `.aetherpak` byte buffer.
    ///
    /// Output is byte-for-byte deterministic because entries are sorted by normalized path.
    pub fn finish_to_vec(&self) -> Result<(Vec<u8>, PakStats), PakError> {
        let entry_count = u32::try_from(self.entries.len()).map_err(|_| {
            PakError::CorruptHeader(format!("entry count {} exceeds u32::MAX", self.entries.len()))
        })?;

        let mut out = Vec::with_capacity(PAK_HEADER_SIZE);
        out.extend_from_slice(&[0u8; PAK_HEADER_SIZE]);

        let mut toc_entries = Vec::with_capacity(self.entries.len());
        for (rel_path, pending) in &self.entries {
            let crc32 = crc32fast::hash(&pending.bytes);
            let uncompressed_size = pending.bytes.len() as u64;
            let (payload, compression) = compress_payload(&pending.bytes, pending.method)?;
            let offset = out.len() as u64;
            let compressed_size = payload.len() as u64;

            out.extend_from_slice(&payload);
            toc_entries.push(PakEntryMeta {
                rel_path: rel_path.clone(),
                guid: pending.guid,
                kind_tag: pending.kind_tag.clone(),
                compression,
                offset,
                compressed_size,
                uncompressed_size,
                crc32,
            });
        }

        let toc_offset = out.len() as u64;
        let toc_string = ron::ser::to_string(&toc_entries)
            .map_err(|e| PakError::Serialization(format!("failed to serialize TOC: {e}")))?;
        let toc_bytes = toc_string.as_bytes();
        let toc_len = toc_bytes.len() as u64;
        let toc_crc32 = crc32fast::hash(toc_bytes);

        out.extend_from_slice(toc_bytes);

        let header = PakHeader::new(toc_offset, toc_len, entry_count, toc_crc32);
        out[0..PAK_HEADER_SIZE].copy_from_slice(&header.encode());

        let stats = PakStats::from_entries(&toc_entries, out.len() as u64);
        Ok((out, stats))
    }

    /// Serializes the archive and writes it to `path`, creating parent directories as needed.
    pub fn write_to_file(&self, path: &Path) -> Result<PakStats, PakError> {
        let (bytes, stats) = self.finish_to_vec()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, bytes)?;
        Ok(stats)
    }
}

fn collect_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) -> Result<(), PakError> {
    let mut entries: Vec<_> = fs::read_dir(dir)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let path = entry.path();
        let file_type = entry.file_type()?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();

        if file_type.is_dir() {
            if name_str.starts_with('.') {
                continue;
            }
            collect_files(&path, out)?;
        } else if file_type.is_file() {
            if name_str.ends_with(".meta") {
                continue;
            }
            out.push(path);
        }
    }

    Ok(())
}
