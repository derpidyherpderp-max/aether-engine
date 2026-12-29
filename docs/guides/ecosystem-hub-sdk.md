# Ecosystem: Editor SDK, Aether Hub, Starter Kits, `.aetherpak`, Export & CI

[← Back to Documentation Portal](../index.html)

This guide covers Aether Engine v1.0's ecosystem and shipping pipeline: extending Aether Studio via `crates/aether-sdk`, managing projects via **Aether Hub** (`crates/aether-hub`), scaffolding games with the **4 Genre Starter Kits** (`crates/aether-templates`), packing verified **`.aetherpak`** virtual asset bundles (`crates/aether-pak`), exporting to **5 platforms** (`crates/aether-export`), and automating **Visual Regression CI** (`scripts/visual_regression.sh` + `docs/ci/github-actions-ci.yml`).

---

## 1. Editor Extension SDK (`crates/aether-sdk`)

Build custom Studio tooling directly in Rust without forking `aether-editor`:

| Extension Trait | Purpose |
| :--- | :--- |
| **`EditorTabExtension`** | Register custom dockable `egui` panels directly inside Aether Studio's `egui_dock` workspace (bringing Studio from 20 core tabs to **21 Studio tabs** with the Extensions panel) |
| **`ViewportGizmoExtension`** | Draw custom interactive overlays, handles, and diagnostic geometry inside the 3D/2D Viewport |
| **`AssetImporterExtension`** | Hook custom file extensions and domain-specific importers into the GUID `.meta` Asset Database (`aether-assets`) |

> Check `crates/aether-sdk/src/lib.rs` in your checkout for the exact trait method signatures as your SDK version evolves.

---

## 2. Aether Hub (`crates/aether-hub`)

**Aether Hub** is the standalone GUI project launcher and engine version manager built with `egui` + `wgpu 30`:

- **Engine Install Manager:** Track local Aether Engine builds and select which version opens each project.
- **Project Library:** Browse recent projects, verify scene paths, and launch straight into Aether Studio.
- **Template Scaffolding:** Create new ready-to-run projects from any of the **4 Genre Starter Kits** (`aether-templates`).

```bash
# Run Aether Hub from source
cargo run --release -p aether-hub
```

> Run `cargo run --release -p aether-hub -- --help` to see any launcher flags supported by your build.

---

## 3. Four Genre Starter Kits (`crates/aether-templates`)

Each starter kit scaffolds a clean project manifest and runnable assets wired to Aether Engine's core crates (`aether-core`, `aether-scene`, `aether-assets`, `aether-ui`, `aether-net`, `aether-fx`, `aether-ai`):

| Starter Kit | Key Included Foundations |
| :--- | :--- |
| **FPS (First-Person Shooter)** | Action `InputMap`, FPS camera rig, combat/hitscan scaffold, HUD layout, multiplayer-ready defaults |
| **Third-Person Action** | Third-person orbiting `VirtualCamera`, rigged character setup, animation/FX hooks, open-arena environment |
| **2D Platformer** | 2D rendering mode, `Tilemap2D` + `Light2D` lighting, Rapier 2D physics template, sprite baseline |
| **Top-Down RPG** | Top-down camera framing, `NavMesh` + crowd movement scaffolding, AI patrol/FSM setup, RPG UI HUD |

---

## 4. `.aetherpak` Virtual Asset Bundles (`crates/aether-pak`)

Ship all scenes, textures, meshes, scripts, shaders, NavMeshes, UI docs, and `.meta` GUIDs inside a single deterministic, CRC32-verified virtual archive:

### Binary Format (`src/format.rs`)

- **Magic:** `PAK_MAGIC = *b"AETHPAK\0"` (8 bytes)
- **Version:** `PAK_VERSION = 1` (`u32`)
- **Header:** `PAK_HEADER_SIZE = 40` bytes, little-endian (`magic`, `version`, `flags`, `toc_offset`, `toc_len`, `entry_count`, `toc_crc32`).
- **Compression (`CompressionMethod`):** `Store`, `Lz4` (`lz4_flex`), `Deflate` (`flate2`) — with **automatic Store fallback** on empty or incompressible payloads so archives never bloat.
- **Integrity:** Both the Table of Contents (TOC) and every entry payload are protected by `crc32fast` verification (`PakArchive::verify_all() -> PakVerifyReport`).
- **Determinism:** `PakBuilder` normalizes paths, preserves sidecar `.meta` GUIDs and kind tags, rejects path-traversal inputs (`../`, absolute paths), and produces **byte-identical archives** regardless of insertion order.

### Mounting in `AssetServer` & `aether-runtime`

`AssetServer::mount_pak` mounts `.aetherpak` archives into the VFS with **loose-file override** precedence (great for modding and patch layers). Boot directly from a packed bundle with zero loose files:

```bash
cargo run --release -p aether-runtime -- \
  --pak exports/linux-x64/game.aetherpak \
  --scene scenes/demo_world.aether.ron
```

---

## 5. Multi-Platform Export Pipeline (`crates/aether-export`)

One-click bundling from Studio (`--focus-tab export` or **Build & Profile** layout) or via the `aether-runtime` CLI:

### Supported Targets (`ExportTarget`)

| CLI `--export` Value | Target Variant | Generated Bundle Highlights |
| :--- | :--- | :--- |
| `linux` (`linux-x64`) | `LinuxX64` | `game.aetherpak`, `aether_launch.ron`, `run.sh`, `.desktop` entry, optional native binary copy |
| `windows` (`windows-x64`, `win64`) | `WindowsX64` | `game.aetherpak`, `aether_launch.ron`, `launch.bat`, PerMonitorV2 DPI `.exe.manifest`, `build-windows.ps1` |
| `macos-arm64` (`darwin-arm64`) | `MacOsArm64` | `<AppName>.app` bundle (`Info.plist`, `Contents/MacOS/launch.command`, `Contents/Resources/game.aetherpak`) |
| `macos-x64` (`darwin-x64`) | `MacOsX64` | Intel macOS `.app` bundle with verified Resources archive |
| `webgpu` (`wasm`, `wasm32`) | `WebAssemblyWebGpu` | `index.html`, `aether_webgpu_loader.js` (with `AETHPAK\0` 40-byte JS header parser), `manifest.webmanifest`, `build-wasm.sh`, `serve.sh` |

### Export CLI Examples

```bash
# Linux x64 bundle with default fast LZ4 compression
cargo run -p aether-runtime -- \
  --export linux \
  --export-out exports/linux-x64

# WebAssembly / WebGPU bundle with compact Deflate compression
cargo run -p aether-runtime -- \
  --export webgpu \
  --export-compression deflate \
  --export-out exports/webgpu

# Export with uncompressed Store mode (fastest mount, zero decompression overhead)
cargo run -p aether-runtime -- \
  --export windows \
  --export-compression store \
  --export-out exports/windows-x64
```

`probe_target_toolchain(target)` inspects installed `rustup` targets safely and reports `Ready`, `MissingRustupTarget`, or `CrossLinkerNeeded` without failing if `rustup` is absent. Export presets serialize as `.export.ron` (`AssetKind::ExportPreset`).

---

## 6. Automated Visual Regression & CI

### Local CI Script (`scripts/visual_regression.sh`)

Run the full check + headless rendering verification pipeline locally:

```bash
# Full CI: clippy (-D warnings), workspace tests, build aether-runtime,
# run headless visual regression, verify visual_regression_report.ron + PNGs
./scripts/visual_regression.sh

# Skip clippy/tests when iterating on shaders or rendering output
./scripts/visual_regression.sh --skip-checks --out-dir target/visual-regression

# Compare generated PNG screenshots against a saved baseline directory
./scripts/visual_regression.sh --skip-checks \
  --ref-dir baselines/v1 \
  --out-dir target/visual-regression
```

Supported flags:

- `--out-dir <dir>` — Output directory (default: `${CARGO_TARGET_DIR:-target}/visual-regression`).
- `--ref-dir <dir>` — Optional reference PNG baseline directory for byte-level comparison.
- `--skip-checks` — Skip `cargo clippy` and `cargo test`.
- `-h` / `--help` — Print usage summary.

The script executes `target/debug/aether-runtime --visual-regression "${OUT_DIR}"`, verifies that `visual_regression_report.ron` and at least one `.png` screenshot exist and are non-empty, and prints a concise pass/fail summary.

### Ready-to-Enable GitHub Actions Workflow (`docs/ci/github-actions-ci.yml`)

Copy `docs/ci/github-actions-ci.yml` to `.github/workflows/ci.yml` to enable automated CI across GitHub runners:

1. **`lint-and-test` (Linux, macOS, Windows):** Runs `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `node --check docs/assets/docs.js`, and `bash -n scripts/visual_regression.sh`.
2. **`visual-regression` (Ubuntu + Mesa Lavapipe):** Installs software Vulkan (`mesa-vulkan-drivers`, `xvfb`), executes `./scripts/visual_regression.sh --skip-checks --out-dir target/visual-regression`, and uploads `visual_regression_report.ron` + `*.png` as downloadable CI artifacts.
3. **`build-release` (Tag / Manual Dispatch):** Compiles release builds of `aether-hub`, `aether-editor`, `aether-runtime`, and `aether-demo-plugin` for Linux x64, macOS ARM64, and Windows x64.
