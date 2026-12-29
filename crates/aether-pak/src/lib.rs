//! Compressed `.aetherpak` virtual asset bundles.

mod archive;
mod builder;
mod error;
mod format;

pub use archive::PakArchive;
pub use builder::PakBuilder;
pub use error::PakError;
pub use format::{
    CompressionMethod, PakEntryMeta, PakHeader, PakStats, PakVerifyReport, PAK_DEFAULT_FLAGS,
    PAK_HEADER_SIZE, PAK_MAGIC, PAK_VERSION,
};

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use uuid::Uuid;

    use super::*;

    static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "aether_pak_test_{}_{}_{}",
                std::process::id(),
                label,
                id
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create temp test dir");
            Self(dir)
        }

        fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn pseudo_random_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            // xorshift64*
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let val = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            out.push((val >> 56) as u8);
        }
        out
    }

    #[test]
    fn header_layout_is_40_bytes_little_endian() {
        let header = PakHeader::new(1234, 567, 9, 0xDEAD_BEEF);
        let encoded = header.encode();
        assert_eq!(encoded.len(), PAK_HEADER_SIZE);
        assert_eq!(&encoded[0..8], &PAK_MAGIC);
        assert_eq!(&encoded[8..12], &1u32.to_le_bytes());
        assert_eq!(&encoded[12..16], &0u32.to_le_bytes());
        assert_eq!(&encoded[16..24], &1234u64.to_le_bytes());
        assert_eq!(&encoded[24..32], &567u64.to_le_bytes());
        assert_eq!(&encoded[32..36], &9u32.to_le_bytes());
        assert_eq!(&encoded[36..40], &0xDEAD_BEEFu32.to_le_bytes());

        let decoded = PakHeader::decode(&encoded).expect("decode valid header");
        assert_eq!(decoded, header);
    }

    #[test]
    fn roundtrip_store_lz4_deflate_and_path_normalization() {
        let payload = "Aether Engine virtual asset bundle payload! ".repeat(200);
        let raw_bytes = payload.as_bytes();
        let guid_store = Uuid::new_v4();
        let guid_lz4 = Uuid::new_v4();
        let guid_deflate = Uuid::new_v4();

        let mut builder = PakBuilder::new();
        builder
            .add_bytes(
                "text/store.txt",
                raw_bytes,
                Some(guid_store),
                "Text",
                CompressionMethod::Store,
            )
            .unwrap()
            .add_bytes(
                "./text\\lz4.txt",
                raw_bytes,
                Some(guid_lz4),
                "Text",
                CompressionMethod::Lz4,
            )
            .unwrap()
            .add_bytes(
                "text/deflate.txt",
                raw_bytes,
                Some(guid_deflate),
                "Text",
                CompressionMethod::Deflate,
            )
            .unwrap();

        let (bytes, build_stats) = builder.finish_to_vec().unwrap();
        let archive = PakArchive::from_bytes(bytes).unwrap();
        assert!(archive.source_path().is_none());
        assert_eq!(archive.entries().len(), 3);
        assert_eq!(archive.stats(), build_stats);

        let e_store = archive.entry("text/store.txt").unwrap();
        assert_eq!(e_store.compression, CompressionMethod::Store);
        assert_eq!(e_store.guid, Some(guid_store));
        assert_eq!(e_store.kind_tag, "Text");

        let e_lz4 = archive.entry("./text\\lz4.txt").unwrap();
        assert_eq!(e_lz4.compression, CompressionMethod::Lz4);
        assert!(e_lz4.compressed_size < e_lz4.uncompressed_size);
        assert_eq!(e_lz4.guid, Some(guid_lz4));

        let e_deflate = archive.entry("text/deflate.txt").unwrap();
        assert_eq!(e_deflate.compression, CompressionMethod::Deflate);
        assert!(e_deflate.compressed_size < e_deflate.uncompressed_size);
        assert_eq!(e_deflate.guid, Some(guid_deflate));

        assert!(archive.contains("text/lz4.txt"));
        assert!(archive.contains("./text\\deflate.txt"));
        assert!(!archive.contains("text/missing.txt"));
        assert_eq!(archive.read_string("text/store.txt").unwrap(), payload);
        assert_eq!(archive.read_string("./text\\lz4.txt").unwrap(), payload);
        assert_eq!(archive.read_string("text/deflate.txt").unwrap(), payload);

        let report = archive.verify_all().unwrap();
        assert!(report.ok);
        assert_eq!(report.verified_entries, 3);
        assert_eq!(report.total_bytes, (raw_bytes.len() * 3) as u64);
        assert!(report.errors.is_empty());
    }

    #[test]
    fn auto_store_fallback_on_incompressible_random_bytes() {
        let random = pseudo_random_bytes(8192, 0x9E37_79B9_7F4A_7C15);

        let mut builder = PakBuilder::new();
        builder
            .add_bytes("rand_lz4.bin", &random, None, "Binary", CompressionMethod::Lz4)
            .unwrap()
            .add_bytes(
                "rand_deflate.bin",
                &random,
                None,
                "Binary",
                CompressionMethod::Deflate,
            )
            .unwrap()
            .add_bytes("empty.bin", b"", None, "Empty", CompressionMethod::Lz4)
            .unwrap();

        let (bytes, stats) = builder.finish_to_vec().unwrap();
        let archive = PakArchive::from_bytes(bytes).unwrap();

        for path in ["rand_lz4.bin", "rand_deflate.bin", "empty.bin"] {
            let entry = archive.entry(path).unwrap();
            assert_eq!(entry.compression, CompressionMethod::Store);
            assert_eq!(entry.compressed_size, entry.uncompressed_size);
        }
        assert_eq!(stats.stored_count, 3);
        assert_eq!(stats.lz4_count, 0);
        assert_eq!(stats.deflate_count, 0);
        assert_eq!(archive.read_bytes("rand_lz4.bin").unwrap(), random);
        assert_eq!(archive.read_bytes("rand_deflate.bin").unwrap(), random);
        assert!(archive.read_bytes("empty.bin").unwrap().is_empty());
    }

    #[test]
    fn add_directory_extracts_meta_and_skips_hidden_dirs_and_meta_files() {
        let tmp = TempDir::new("add_dir");
        let root = tmp.path().join("assets");
        fs::create_dir_all(root.join("scenes")).unwrap();
        fs::create_dir_all(root.join("navmesh")).unwrap();
        fs::create_dir_all(root.join(".hidden")).unwrap();

        let scene_guid = Uuid::parse_str("ae74e400-0000-0000-0000-000000000101").unwrap();
        let nav_guid = Uuid::parse_str("ae74e400-0000-0000-0000-000000000102").unwrap();

        fs::write(root.join("scenes/demo.aether.ron"), "(entities: [])").unwrap();
        fs::write(
            root.join("scenes/demo.aether.ron.meta"),
            format!("(\n    id: \"{scene_guid}\",\n    kind: Scene,\n)\n"),
        )
        .unwrap();

        fs::write(root.join("navmesh/level.navmesh.ron"), "(polys: [])").unwrap();
        fs::write(
            root.join("navmesh/level.navmesh.ron.meta"),
            format!("(\n    id: \"{nav_guid}\",\n    kind: \"NavMesh\",\n)\n"),
        )
        .unwrap();

        fs::write(root.join("raw.txt"), "hello world").unwrap();
        fs::write(root.join(".hidden/secret.txt"), "should be skipped").unwrap();

        let mut builder = PakBuilder::new();
        let added = builder.add_directory(&root, CompressionMethod::Lz4).unwrap();
        assert_eq!(added, 3);

        let pak_path = tmp.path().join("out/bundle.aetherpak");
        let stats = builder.write_to_file(&pak_path).unwrap();
        assert_eq!(stats.entry_count, 3);

        let archive = PakArchive::open(&pak_path).unwrap();
        assert_eq!(archive.source_path(), Some(pak_path.as_path()));

        let paths: Vec<&str> = archive.entries().iter().map(|e| e.rel_path.as_str()).collect();
        assert_eq!(
            paths,
            vec!["navmesh/level.navmesh.ron", "raw.txt", "scenes/demo.aether.ron"]
        );

        let scene = archive.entry("scenes/demo.aether.ron").unwrap();
        assert_eq!(scene.guid, Some(scene_guid));
        assert_eq!(scene.kind_tag, "Scene");

        let nav = archive.entry("navmesh/level.navmesh.ron").unwrap();
        assert_eq!(nav.guid, Some(nav_guid));
        assert_eq!(nav.kind_tag, "NavMesh");

        let raw = archive.entry("raw.txt").unwrap();
        assert_eq!(raw.guid, None);
        assert_eq!(raw.kind_tag, "");
    }

    #[test]
    fn payload_bit_flip_triggers_crc_mismatch() {
        let mut builder = PakBuilder::new();
        builder
            .add_bytes(
                "data.bin",
                b"0123456789abcdef".repeat(32),
                None,
                "Binary",
                CompressionMethod::Store,
            )
            .unwrap();
        let (mut bytes, _) = builder.finish_to_vec().unwrap();

        // Flip one bit inside the stored payload right after the 40-byte header.
        bytes[PAK_HEADER_SIZE + 5] ^= 0x04;

        let archive = PakArchive::from_bytes(bytes).unwrap();
        let err = archive.read_bytes("data.bin").unwrap_err();
        assert!(matches!(err, PakError::CrcMismatch { .. }));

        let report = archive.verify_all().unwrap();
        assert!(!report.ok);
        assert_eq!(report.verified_entries, 0);
        assert_eq!(report.errors.len(), 1);
    }

    #[test]
    fn toc_corruption_rejected_on_open_and_from_bytes() {
        let mut builder = PakBuilder::new();
        builder
            .add_bytes("hello.txt", b"hello", None, "Text", CompressionMethod::Store)
            .unwrap();
        let (mut bytes, _) = builder.finish_to_vec().unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;

        assert!(matches!(
            PakArchive::from_bytes(bytes.clone()),
            Err(PakError::CorruptToc(_))
        ));

        let tmp = TempDir::new("corrupt_toc");
        let path = tmp.path().join("bad_toc.aetherpak");
        fs::write(&path, &bytes).unwrap();
        assert!(matches!(PakArchive::open(&path), Err(PakError::CorruptToc(_))));
    }

    #[test]
    fn bad_magic_and_unsupported_version_are_rejected() {
        let mut builder = PakBuilder::new();
        builder
            .add_bytes("a.txt", b"abc", None, "Text", CompressionMethod::Store)
            .unwrap();
        let (bytes, _) = builder.finish_to_vec().unwrap();

        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(matches!(PakArchive::from_bytes(bad_magic), Err(PakError::BadMagic)));

        let mut bad_ver = bytes.clone();
        bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
        assert!(matches!(
            PakArchive::from_bytes(bad_ver),
            Err(PakError::UnsupportedVersion(99))
        ));

        let short = vec![0u8; 12];
        assert!(matches!(
            PakArchive::from_bytes(short),
            Err(PakError::CorruptHeader(_))
        ));
    }

    #[test]
    fn unpack_to_restores_directory_tree_and_bytes() {
        let tmp = TempDir::new("unpack");
        let mut builder = PakBuilder::new();
        builder
            .add_bytes("a/b/one.txt", b"one one one one one one", None, "Text", CompressionMethod::Deflate)
            .unwrap()
            .add_bytes("c/two.bin", vec![42u8; 1024], None, "Binary", CompressionMethod::Lz4)
            .unwrap();

        let pak_path = tmp.path().join("test.aetherpak");
        builder.write_to_file(&pak_path).unwrap();

        let archive = PakArchive::open(&pak_path).unwrap();
        let dest = tmp.path().join("extracted");
        let count = archive.unpack_to(&dest).unwrap();
        assert_eq!(count, 2);
        assert_eq!(
            fs::read(dest.join("a/b/one.txt")).unwrap(),
            b"one one one one one one"
        );
        assert_eq!(fs::read(dest.join("c/two.bin")).unwrap(), vec![42u8; 1024]);
    }

    #[test]
    fn builder_produces_deterministic_bytes_regardless_of_insert_order() {
        let mut b1 = PakBuilder::new();
        b1.add_bytes("z/last.txt", "zzzz".repeat(50), None, "Text", CompressionMethod::Lz4)
            .unwrap()
            .add_bytes("a/first.txt", "aaaa".repeat(50), None, "Text", CompressionMethod::Deflate)
            .unwrap()
            .add_bytes("m/mid.bin", b"mid", None, "Binary", CompressionMethod::Store)
            .unwrap();

        let mut b2 = PakBuilder::new();
        b2.add_bytes("m/mid.bin", b"mid", None, "Binary", CompressionMethod::Store)
            .unwrap()
            .add_bytes("z/last.txt", "zzzz".repeat(50), None, "Text", CompressionMethod::Lz4)
            .unwrap()
            .add_bytes("a/first.txt", "aaaa".repeat(50), None, "Text", CompressionMethod::Deflate)
            .unwrap();

        let (bytes1, stats1) = b1.finish_to_vec().unwrap();
        let (bytes2, stats2) = b2.finish_to_vec().unwrap();
        assert_eq!(bytes1, bytes2);
        assert_eq!(stats1, stats2);
    }

    #[test]
    fn stats_compression_ratio_and_savings_percent() {
        let empty = PakStats::default();
        assert_eq!(empty.compression_ratio(), 1.0);
        assert_eq!(empty.savings_percent(), 0.0);

        let repetitive = "compressible-block-".repeat(500);
        let mut builder = PakBuilder::new();
        builder
            .add_bytes(
                "rep_lz4.txt",
                &repetitive,
                None,
                "Text",
                CompressionMethod::Lz4,
            )
            .unwrap()
            .add_bytes(
                "rep_deflate.txt",
                &repetitive,
                None,
                "Text",
                CompressionMethod::Deflate,
            )
            .unwrap();
        let (bytes, stats) = builder.finish_to_vec().unwrap();
        assert_eq!(stats.archive_size_bytes, bytes.len() as u64);
        assert_eq!(stats.entry_count, 2);
        assert_eq!(stats.lz4_count, 1);
        assert_eq!(stats.deflate_count, 1);
        assert_eq!(stats.stored_count, 0);
        assert!(stats.compression_ratio() > 0.0 && stats.compression_ratio() < 0.2);
        assert!(stats.savings_percent() > 80.0 && stats.savings_percent() < 100.0);
    }

    #[test]
    fn invalid_paths_and_missing_entries_error_cleanly() {
        let mut builder = PakBuilder::new();
        assert!(matches!(
            builder.add_bytes("../escape.txt", b"x", None, "Text", CompressionMethod::Store),
            Err(PakError::InvalidPath(_))
        ));
        assert!(matches!(
            builder.add_bytes("/abs.txt", b"x", None, "Text", CompressionMethod::Store),
            Err(PakError::InvalidPath(_))
        ));
        assert!(matches!(
            builder.add_bytes("", b"x", None, "Text", CompressionMethod::Store),
            Err(PakError::InvalidPath(_))
        ));
        assert!(matches!(
            builder.add_bytes("C:/win.txt", b"x", None, "Text", CompressionMethod::Store),
            Err(PakError::InvalidPath(_))
        ));

        let (bytes, _) = builder.finish_to_vec().unwrap();
        let archive = PakArchive::from_bytes(bytes).unwrap();
        assert!(matches!(
            archive.read_bytes("nope.txt"),
            Err(PakError::EntryNotFound(_))
        ));
        assert!(matches!(
            archive.read_bytes("../escape.txt"),
            Err(PakError::InvalidPath(_))
        ));
        assert!(!archive.contains("../escape.txt"));
    }

    #[test]
    fn malformed_sidecar_meta_falls_back_gracefully() {
        let tmp = TempDir::new("bad_meta");
        let asset = tmp.path().join("sprite.png");
        fs::write(&asset, b"not-a-real-png").unwrap();
        fs::write(tmp.path().join("sprite.png.meta"), "{{not valid ron").unwrap();

        let mut builder = PakBuilder::new();
        builder
            .add_file("textures/sprite.png", &asset, CompressionMethod::Store)
            .unwrap();
        let (bytes, _) = builder.finish_to_vec().unwrap();
        let archive = PakArchive::from_bytes(bytes).unwrap();
        let meta = archive.entry("textures/sprite.png").unwrap();
        assert_eq!(meta.guid, None);
        assert_eq!(meta.kind_tag, "");
    }
}
