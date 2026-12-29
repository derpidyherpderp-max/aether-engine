use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::error::PakError;
use crate::format::{
    decompress_and_verify, normalize_rel_path, PakEntryMeta, PakHeader, PakStats, PakVerifyReport,
    PAK_HEADER_SIZE,
};

enum ArchiveSource {
    File(PathBuf),
    Memory(Vec<u8>),
}

/// Reader for compressed `.aetherpak` virtual asset bundles backed by disk or memory.
pub struct PakArchive {
    source: ArchiveSource,
    header: PakHeader,
    entries: Vec<PakEntryMeta>,
    index: HashMap<String, usize>,
    archive_size_bytes: u64,
}

impl PakArchive {
    /// Opens an `.aetherpak` archive on disk, validating its header and TOC checksum
    /// without loading entry payloads into memory.
    pub fn open(path: &Path) -> Result<Self, PakError> {
        let mut file = File::open(path)?;
        let archive_size_bytes = file.metadata()?.len();

        let mut header_buf = [0u8; PAK_HEADER_SIZE];
        if archive_size_bytes < PAK_HEADER_SIZE as u64 {
            return Err(PakError::CorruptHeader(format!(
                "expected at least {PAK_HEADER_SIZE} bytes, found {archive_size_bytes}"
            )));
        }
        file.read_exact(&mut header_buf)?;
        let header = PakHeader::decode(&header_buf)?;
        header.validate_toc_bounds(archive_size_bytes)?;

        let toc_len = usize::try_from(header.toc_len)
            .map_err(|_| PakError::CorruptHeader("toc_len exceeds addressable usize".to_string()))?;
        let mut toc_bytes = vec![0u8; toc_len];
        file.seek(SeekFrom::Start(header.toc_offset))?;
        file.read_exact(&mut toc_bytes)?;

        let (entries, index) = parse_and_validate_toc(&header, &toc_bytes)?;
        Ok(Self {
            source: ArchiveSource::File(path.to_path_buf()),
            header,
            entries,
            index,
            archive_size_bytes,
        })
    }

    /// Parses an `.aetherpak` archive directly from an in-memory byte buffer.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, PakError> {
        let archive_size_bytes = bytes.len() as u64;
        let header = PakHeader::decode(&bytes)?;
        header.validate_toc_bounds(archive_size_bytes)?;

        let toc_start = usize::try_from(header.toc_offset).map_err(|_| {
            PakError::CorruptHeader("toc_offset exceeds addressable usize".to_string())
        })?;
        let toc_len = usize::try_from(header.toc_len)
            .map_err(|_| PakError::CorruptHeader("toc_len exceeds addressable usize".to_string()))?;
        let toc_end = toc_start.checked_add(toc_len).ok_or_else(|| {
            PakError::CorruptHeader("TOC byte range overflows usize".to_string())
        })?;
        let toc_bytes = bytes.get(toc_start..toc_end).ok_or_else(|| {
            PakError::CorruptHeader("TOC byte range exceeds buffer length".to_string())
        })?;

        let (entries, index) = parse_and_validate_toc(&header, toc_bytes)?;
        Ok(Self {
            source: ArchiveSource::Memory(bytes),
            header,
            entries,
            index,
            archive_size_bytes,
        })
    }

    /// Returns the filesystem path when opened via [`Self::open`], or `None` for memory archives.
    pub fn source_path(&self) -> Option<&Path> {
        match &self.source {
            ArchiveSource::File(path) => Some(path.as_path()),
            ArchiveSource::Memory(_) => None,
        }
    }

    /// Returns the decoded 40-byte archive header.
    pub fn header(&self) -> &PakHeader {
        &self.header
    }

    /// Returns metadata for all entries in deterministic TOC order.
    pub fn entries(&self) -> &[PakEntryMeta] {
        &self.entries
    }

    /// Computes aggregate size and compression statistics for this archive.
    pub fn stats(&self) -> PakStats {
        PakStats::from_entries(&self.entries, self.archive_size_bytes)
    }

    /// Returns `true` if the normalized relative path exists in the archive.
    pub fn contains(&self, rel_path: &str) -> bool {
        self.entry(rel_path).is_some()
    }

    /// Looks up an entry's metadata by relative path (normalizing leading `./` and `\`).
    pub fn entry(&self, rel_path: &str) -> Option<&PakEntryMeta> {
        let normalized = normalize_rel_path(rel_path).ok()?;
        let &idx = self.index.get(&normalized)?;
        self.entries.get(idx)
    }

    /// Reads, decompresses, and CRC32-verifies the payload for `rel_path`.
    pub fn read_bytes(&self, rel_path: &str) -> Result<Vec<u8>, PakError> {
        let normalized = normalize_rel_path(rel_path)?;
        let &idx = self
            .index
            .get(&normalized)
            .ok_or_else(|| PakError::EntryNotFound(normalized.clone()))?;
        let meta = &self.entries[idx];
        let mut file = self.open_backing_file()?;
        let payload = self.read_payload(meta, file.as_mut())?;
        decompress_and_verify(meta, &payload)
    }

    /// Reads, decompresses, CRC32-verifies, and UTF-8 decodes the payload for `rel_path`.
    pub fn read_string(&self, rel_path: &str) -> Result<String, PakError> {
        let bytes = self.read_bytes(rel_path)?;
        String::from_utf8(bytes)
            .map_err(|e| PakError::Decompression(format!("'{rel_path}': invalid UTF-8: {e}")))
    }

    /// Decompresses and verifies CRC32 for every entry in the archive.
    /// Per-entry failures are accumulated into [`PakVerifyReport::errors`].
    pub fn verify_all(&self) -> Result<PakVerifyReport, PakError> {
        let mut file = self.open_backing_file()?;
        let mut report = PakVerifyReport {
            verified_entries: 0,
            total_bytes: 0,
            ok: true,
            errors: Vec::new(),
        };

        for meta in &self.entries {
            match self
                .read_payload(meta, file.as_mut())
                .and_then(|payload| decompress_and_verify(meta, &payload))
            {
                Ok(data) => {
                    report.verified_entries += 1;
                    report.total_bytes = report.total_bytes.saturating_add(data.len() as u64);
                }
                Err(err) => {
                    report.ok = false;
                    report.errors.push(format!("{}: {err}", meta.rel_path));
                }
            }
        }

        Ok(report)
    }

    /// Extracts all verified entries beneath `dest`, creating parent directories as needed.
    /// Returns the number of extracted files.
    pub fn unpack_to(&self, dest: &Path) -> Result<usize, PakError> {
        let mut file = self.open_backing_file()?;
        fs::create_dir_all(dest)?;

        let mut unpacked = 0usize;
        for meta in &self.entries {
            let safe_rel = normalize_rel_path(&meta.rel_path)?;
            let payload = self.read_payload(meta, file.as_mut())?;
            let bytes = decompress_and_verify(meta, &payload)?;

            let target = dest.join(safe_rel);
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&target, bytes)?;
            unpacked += 1;
        }

        Ok(unpacked)
    }

    fn open_backing_file(&self) -> Result<Option<File>, PakError> {
        match &self.source {
            ArchiveSource::File(path) => Ok(Some(File::open(path)?)),
            ArchiveSource::Memory(_) => Ok(None),
        }
    }

    fn read_payload(
        &self,
        meta: &PakEntryMeta,
        file: Option<&mut File>,
    ) -> Result<Vec<u8>, PakError> {
        match &self.source {
            ArchiveSource::File(_) => {
                let handle = file.ok_or_else(|| {
                    PakError::CorruptHeader("missing backing file handle".to_string())
                })?;
                let len = usize::try_from(meta.compressed_size).map_err(|_| {
                    PakError::CorruptToc(format!(
                        "'{}': compressed_size exceeds addressable usize",
                        meta.rel_path
                    ))
                })?;
                let mut buf = vec![0u8; len];
                handle.seek(SeekFrom::Start(meta.offset))?;
                handle.read_exact(&mut buf)?;
                Ok(buf)
            }
            ArchiveSource::Memory(bytes) => {
                let start = usize::try_from(meta.offset).map_err(|_| {
                    PakError::CorruptToc(format!(
                        "'{}': offset exceeds addressable usize",
                        meta.rel_path
                    ))
                })?;
                let len = usize::try_from(meta.compressed_size).map_err(|_| {
                    PakError::CorruptToc(format!(
                        "'{}': compressed_size exceeds addressable usize",
                        meta.rel_path
                    ))
                })?;
                let end = start.checked_add(len).ok_or_else(|| {
                    PakError::CorruptToc(format!(
                        "'{}': payload range overflows usize",
                        meta.rel_path
                    ))
                })?;
                let slice = bytes.get(start..end).ok_or_else(|| {
                    PakError::CorruptToc(format!(
                        "'{}': payload range [{start}, {end}) exceeds buffer length",
                        meta.rel_path
                    ))
                })?;
                Ok(slice.to_vec())
            }
        }
    }
}

fn parse_and_validate_toc(
    header: &PakHeader,
    toc_bytes: &[u8],
) -> Result<(Vec<PakEntryMeta>, HashMap<String, usize>), PakError> {
    let actual_crc = crc32fast::hash(toc_bytes);
    if actual_crc != header.toc_crc32 {
        return Err(PakError::CorruptToc(format!(
            "TOC CRC32 mismatch: expected 0x{:08x}, got 0x{actual_crc:08x}",
            header.toc_crc32
        )));
    }

    let toc_text = std::str::from_utf8(toc_bytes)
        .map_err(|e| PakError::CorruptToc(format!("TOC is not valid UTF-8: {e}")))?;
    let entries: Vec<PakEntryMeta> = ron::from_str(toc_text)
        .map_err(|e| PakError::CorruptToc(format!("failed to parse TOC RON: {e}")))?;

    if entries.len() as u64 != header.entry_count as u64 {
        return Err(PakError::CorruptToc(format!(
            "entry count mismatch: header claims {}, TOC has {}",
            header.entry_count,
            entries.len()
        )));
    }

    let mut index = HashMap::with_capacity(entries.len());
    for (idx, meta) in entries.iter().enumerate() {
        let normalized = normalize_rel_path(&meta.rel_path)
            .map_err(|e| PakError::CorruptToc(format!("invalid TOC path '{}': {e}", meta.rel_path)))?;
        if normalized != meta.rel_path {
            return Err(PakError::CorruptToc(format!(
                "non-normalized TOC path '{}' (expected '{normalized}')",
                meta.rel_path
            )));
        }
        if meta.offset < PAK_HEADER_SIZE as u64 {
            return Err(PakError::CorruptToc(format!(
                "'{}': payload offset {} overlaps header",
                meta.rel_path, meta.offset
            )));
        }
        let payload_end = meta.offset.checked_add(meta.compressed_size).ok_or_else(|| {
            PakError::CorruptToc(format!(
                "'{}': payload range overflows u64",
                meta.rel_path
            ))
        })?;
        if payload_end > header.toc_offset {
            return Err(PakError::CorruptToc(format!(
                "'{}': payload end {payload_end} overlaps TOC at {}",
                meta.rel_path, header.toc_offset
            )));
        }
        if index.insert(meta.rel_path.clone(), idx).is_some() {
            return Err(PakError::CorruptToc(format!(
                "duplicate entry path '{}'",
                meta.rel_path
            )));
        }
    }

    Ok((entries, index))
}
