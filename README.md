# Aether Engine

**Aether Engine** is a high-performance, modular, pure-Rust **unified 3D + 2D game engine and AAA studio** combining the strongest architectural pillars of **Godot**, **Unity**, and **Unreal Engine**.

## Architecture

- **Godot-inspired**: Hierarchical Scene Tree backed by ECS entities, dynamic + typed `SignalBus`, clean git-diffable `.aether.ron` scenes, dedicated 2D + 3D pipelines, Godot-style anchor/flex **Retained UI Framework**, and hot-reloadable **Rhai** scripting.
- **Unity-inspired**: Data-oriented archetype ECS (`hecs`) with parallel DAG system scheduling (`petgraph` + `rayon`), Action-based **Input Mapping** (keyboard/mouse/gamepad rebinding), Prefabs & overrides, reflection-driven Inspector, `.meta` GUID Asset Database, and deterministic `FixedUpdate` / `Update` / `LateUpdate` stages.
- **Unreal-inspired**: **Aether Blueprints** visual node graph editor + bytecode compiler + sandboxed VM, node-based **PBR Material / Shader Graph** (`naga`-validated WGSL), **Sequencer / Timeline** keyframe editor, **Aether FX** Niagara-inspired GPU compute particle system, Heightmap (**hydraulic & thermal erosion + 32-step Undo/Redo**) & **Surface Nets Voxel Terrain** + **Catmull-Rom Splines** + GPU-instanced wind-sway foliage + async **World Partition** streaming, **2-bone analytic & FABRIK IK + humanoid retargeting**, Recast-style **NavMesh** baker & crowd steering + visual **Behavior Tree / FSM** editor, `wgpu 30` **Clustered Forward+ & Deferred PBR Frame Render Graph** (22 `naga`-validated WGSL shaders verified across **SPIR-V, HLSL & MSL 2.1**, `GpuCapabilities`, transient resource aliasing, `16×9×24` clustered lights up to 64 sources, `meshopt` virtualized meshlets with GPU frustum/cone/Hi-Z culling & `draw_indexed_indirect`, 3-cascade CSM, procedural IBL cubemaps, half-res SSAO, SSGI + SDFGI, Rayleigh/Mie/ozone sky atmosphere & 24-step CSM volumetric fog, multi-pass HDR Bloom, `PostProcessVolume` color grading & ACES Filmic tonemapping, `VirtualCameraBrain`, GPU skeletal skinning, `R32Uint` entity picking, beveled auto-tiled `Tilemap2D` + 16-light `Light2D`, hardware `TIMESTAMP_QUERY` GPU pass profiling), compressed **`.aetherpak`** virtual asset bundles, one-click multi-platform exporter (Linux, Windows, macOS, WebAssembly/WebGPU), stateful **hot-reloadable Rust `dylib` plugins**, **`wasmtime` WASM script sandbox**, built-in **multiplayer & concurrent co-development** (`aether-net` delta replication, RPCs, snapshot interpolation, client-side prediction & reconciliation, lag compensation, Multi-Client PIE, live Lamport LWW co-editing, **pure-Rust ChaCha20+HMAC-SHA256 WAN security, `AuthToken`, `ReplayWindow`, RFC 5389 STUN/NAT hole-punching & UDP relay**), **Editor Extension SDK** (`aether-sdk` + `.aetherext.ron` manifests), **4 Genre Starter Kits** (`aether-templates`), **Aether Hub** launcher (`aether-hub`), automated **Visual Regression CI**, offline **Documentation Portal** (`docs/`), and an `egui_dock` dark-slate AAA Studio with **21 tabs**, **11 workspace layouts**, interactive **CPU+GPU Flamegraph Profiler**, **`F1` Quick Start Guide**, interactive 3D gizmos, DAW Audio Mixer with **real-time Bus DSP Rack**, and Play-in-Editor (PIE) snapshots.

## Workspace Crates

| Crate | Purpose |
| :--- | :--- |
| `crates/aether-core` | `hecs` ECS integration, parallel DAG `Schedule`, `SignalBus`, `Reflect`, `EngineTime`, `InputState` (keyboard/mouse/gamepad), Action-based `InputMap` (`.input.ron`, conflicts, rebinding), `FrameProfiler` (CPU `FlameSpan` hierarchy + `GpuPassTiming` + 120-frame flamegraph ring), `ConsoleLogBuffer` |
| `crates/aether-scene` | Hierarchical `Scene` tree, 3D/2D/`Tilemap2D`/`Light2D`/`SkinnedMesh`/`SequencePlayerRef`/`PostProcessVolume`/`VirtualCamera`/`ParticleEmitterComponent`/`TerrainComponent`/`VoxelTerrainComponent`/`SplineComponent`/`WorldPartitionComponent`/`NavAgentComponent`/`BehaviorTreeRef`/`FsmRef`/`UiCanvasComponent`/`WasmScriptRef`/`NativePluginRef`/`NetworkIdentity`/`NetworkSyncState`, `VirtualCameraBrain`, `.aether.ron` & `.prefab.ron`, Prefab Variant diff/apply/revert, Undo/Redo, PIE `SceneSnapshot` |
| `crates/aether-assets` | GUID `.meta` `AssetServer` with `.aetherpak` VFS mounting (loose-file override + byte-slice OBJ/glTF/rigged/FBX/PNG loaders), procedural meshes & stylized rigged biped, **built-in `builtin://soft_*` procedural 2D textures**, glTF 2.0/GLB rigged & unskinned + **ASCII FBX 7.x** + OBJ importers, textures, M1–M7 asset kind classification (`.fbx`, `.wasm`, `.wat`, `.so`/`.dylib`/`.dll`, `.aetherpak`, `.export.ron`, `.net.ron`), `notify` hot-reload |
| `crates/aether-audio` | `kira` spatial 3D/2D audio with bus mixing (dB faders, mute/solo, VU meters, test tones), **real-time Bus DSP Rack** (3-band EQ, Low-Pass filter, Reverb, 4 presets across Master/SFX/Music/UI), and graceful headless fallback |
| `crates/aether-material` | Node-based **PBR Material / Shader Graph** AST (34 node kinds, 3 presets) compiling to `naga`-validated WGSL |
| `crates/aether-animation` | Skeletal rigs (`Skeleton`, `JointPose`), keyframe `AnimationClip`, 1D/2D blend trees & `AnimStateMachine`, **2-bone analytic IK, multi-bone FABRIK IK, humanoid clip retargeting**, and `SequenceAsset` / `SequencePlayer` timeline |
| `crates/aether-meshlet` | Virtualized meshlet cluster DAG builder (`meshopt`), multi-LOD simplification, WebGPU `[0, 1]` Gribb-Hartmann frustum & normal-cone culling, and Nanite pastel `cluster_debug_color` |
| `crates/aether-fx` | **Aether FX** GPU particle system definitions (`GpuParticle`, `GpuEmitterParams`, 5 emitter shapes, 12 modules, 3 presets), `.fx.ron` serialization, and CPU reference simulator |
| `crates/aether-terrain` | Heightmap & 4-layer splatmap sculpting (`.terrain.ron`) with **hydraulic & thermal erosion + 32-step `TerrainHistory` Undo/Redo**, **Surface Nets** voxel cave volume & CSG brushes, **Catmull-Rom** spline road carving, procedural **GPU foliage** instancing (`64B` `GpuFoliageInstance`, 5 species), and async `rayon` + `crossbeam` **World Partition** grid |
| `crates/aether-ai` | Recast-style **NavMesh** baker (`.navmesh.ron`, A* + funnel pathfinding, cyan debug overlay), pairwise-avoidance `CrowdManager`, visual **Behavior Tree** (`.bt.ron`, Blackboard, composites/decorators/leaves), and **FSM** (`.fsm.ron`) |
| `crates/aether-ui` | Pure-Rust **Retained UI Framework** (`.ui.ron`): Godot anchors + nested flex layout, pointer events, embedded `8×8` ASCII bitmap font atlas, and `80B` `GpuUiQuad` draw lists |
| `crates/aether-pak` | Compressed **`.aetherpak`** virtual asset bundle packer/reader (`AETHPAK\0` 40-byte header, Store/LZ4/Deflate with auto-store fallback, TOC + payload CRC32 integrity verification, `.meta` GUID preservation, deterministic ordering) |
| `crates/aether-plugin` | Stable `#[repr(C)]` FFI ABI, safe `AetherGameplayPlugin` SDK + `export_aether_plugin!` panic-safe macro, and copy-on-load **`PluginHost`** with stateful hot-reload (`libloading`) and mtime/size watching |
| `crates/aether-wasm` | Multi-language **WASM** script sandbox (`wasmtime 52`) supporting `.wasm`/`.wat`, fuel-budget infinite-loop protection, memory/table/instance caps, 16 `"aether"` host imports, safe bounds-checked memory reader, and live hot-reload telemetry |
| `crates/aether-export` | One-click multi-platform target exporter (`LinuxX64`, `WindowsX64`, `MacOsArm64`, `MacOsX64`, `WebAssemblyWebGpu`), `.export.ron` presets, toolchain readiness probe, verified `game.aetherpak` packing, macOS `.app` bundle & WebGPU launcher templates |
| `crates/aether-net` | Pure-Rust multiplayer & concurrent co-development stack (`ANET` v1 framing, LZ4 + CRC32, 32-bit ACK bitmask + Karn RTT + RTO, deterministic WAN emulation): delta `ReplicationServer` + spatial interest culling, `SnapshotBuffer` (`lerp`/`slerp`), authority-validated `RpcRouter`, `PredictedEntityController` + reconciliation replay, `LagCompensator` (120-frame rewind), chunked UDP `CoDevSession` (Lamport LWW, soft locks, pings, chat), loopback `MultiPieSession`, **WAN security** (SHA-256, HMAC-SHA256, ChaCha20, expiring `AuthToken`, `ReplayWindow`, `SessionCrypto`), and **RFC 5389 STUN + NAT hole-punching + `UdpRelayServer`** |
| `crates/aether-sdk` | **Editor Extension SDK**: `EditorExtensionRegistry` for custom dock tabs (`EditorTabExtension`), viewport gizmo overlays (`ViewportGizmoExtension`), and asset importers (`AssetImporterExtension`); **`.aetherext.ron` extension manifests**, semver checks & sample catalog; ships 4 built-in extensions (`SceneStatsExtension` + `audit_scene_health`, `BoundsAndLightGizmoExtension`, `AsciiHeightmapImporter`, `CsvWaypointImporter`) |
| `crates/aether-templates` | **Genre Starter Kits** (`FpsArena`, `ThirdPersonAction`, `Platformer2D`, `TopDownRpg`): deterministic `.aether.ron` scene builders, conflict-free `InputMap`, non-overlapping Retained UI HUD, Rhai scripts, `ProjectManifest` (`aether_project.ron`), and `scaffold_project` with `.meta` GUID sidecars |
| `crates/aether-hub` | **Aether Hub** standalone project launcher & engine version manager (`wgpu 30` + `egui 0.38`): `Projects` library, 2×2 `Starter Kits` scaffolding grid, `Installs` registry, pinning/search, offline docs link, and headless `--screenshot-after-frames` capture |
| `crates/aether-scripting` | **Aether Blueprints** (typed graph AST, compiler, bytecode VM with loop guard), **Rhai** hot-reload runtime, `NativeScript` trait |
| `crates/aether-physics` | Unified `rapier3d` + `rapier2d` fixed-step physics, bidirectional transform sync, collision signals, raycasting |
| `crates/aether-render` | `wgpu 30` Clustered Forward+ & Deferred PBR Frame Render Graph (22 `naga`-validated WGSL shaders **cross-compiled to SPIR-V, HLSL & MSL 2.1**, `GpuCapabilities`, transient resource aliasing, 64 clustered lights, GPU frustum/cone/Hi-Z culling, meshlets, instanced wind-sway foliage, dynamic terrain/voxel meshes, NavMesh debug overlay, post-tonemap Retained UI HUD, CSM, IBL, SSAO, SSGI/SDFGI, sky atmosphere, volumetric fog, GPU particles, HDR Bloom, `PostProcessVolume` grading, ACES Tonemap, 2D Sprites/Tilemaps/Light2D with `ClampToEdge` builtin textures & smooth edge falloff, Picking, hardware `TIMESTAMP_QUERY` `GpuTimestampProfiler`, Headless PNG capture) |
| `crates/aether-editor` | Dockable AAA Studio (`winit` + `egui 0.38` + `egui_dock 0.23`, **21 tabs**, **11 rebalanced layouts** including `MultiplayerLab` & `BuildAndProfile`): Viewport (`Fwd+`/`Deferred`, `Meshlets`/`GI`, `NavMesh`/`HUD`, Co-Dev 3D pins, live SDK gizmo overlays), Gizmos, Outliner (collaborator dots/locks), Inspector (with Prefab Diffs & M3–M6 cards), Shader Graph, Blueprints, Script Editor, **Aether FX**, **Terrain & World** (**erosion & Undo/Redo**), **AI & NavMesh**, **UI Designer**, **Input Map**, Sequencer, Tilemap Painter, **Audio Mixer & DSP Rack**, Content Browser, Console, **CPU+GPU Flamegraph Profiler**, **Export & Pak**, **Plugins & WASM**, **Net & Co-Dev** (**ChaCha20+HMAC & STUN/Relay status**), **Extensions & Kits** (`4 CATALOG`, `File → New from Starter Kit`), and **`F1` Quick Start Guide** |
| `crates/aether-runtime` | Standalone zero-editor game runner with `--template` (`fps`/`third-person`/`platformer-2d`/`top-down-rpg`), `--visual-regression` / `--visual-ref` 8-case automated visual regression suite, `--net-server`, `--net-client`, `--net-multi-pie`, loose assets or compressed `.aetherpak` bundles (`--pak`), WASM scripts + hot-reloadable native `dylib` plugins (`--plugin`), CLI exporter (`--export`), open-world terrain/voxel/foliage/World Partition, NavMesh/Crowd/BT/FSM, `InputMap`, Retained UI HUD (2D & 3D), Deferred/Forward+ paths, meshlets, Aether FX, `VirtualCameraBrain`, `PostProcessVolume`, Shader Graph, skeletal animation, Sequencer, hardware GPU timestamps, and `--headless-frames` / `--screenshot` support |
| `examples/gameplay-plugin` | Sample hot-reloadable native Rust `cdylib` gameplay plugin (`aether-demo-plugin`) with binary state preservation across reloads |

## Quick Start

```bash
# Launch Aether Hub (Projects, 4 Starter Kits, Engine Installs & offline docs)
cargo run --release -p aether-hub

# Run the AAA Aether Studio Editor (21 tabs, 11 workspace layouts; press F1 for Quick Start Guide)
cargo run --release -p aether-editor

# Open straight into Extensions & Kits, Net & Co-Dev Lab, or with the Quick Start Guide open
cargo run --release -p aether-editor -- --scene examples/showcase/assets/scenes/demo_world.aether.ron --focus-tab extensions
cargo run --release -p aether-editor -- --scene examples/showcase/assets/scenes/demo_world.aether.ron --focus-tab net
cargo run --release -p aether-editor -- --scene examples/showcase/assets/scenes/demo_world.aether.ron --show-guide

# Launch any of the 4 Genre Starter Kits directly in the standalone runtime
cargo run --release -p aether-runtime -- --template fps
cargo run --release -p aether-runtime -- --template third-person
cargo run --release -p aether-runtime -- --template platformer-2d
cargo run --release -p aether-runtime -- --template top-down-rpg

# Open the Highland Valley showcase directly into Profiler, Export & Pak, or Plugins & WASM
cargo run --release -p aether-editor -- --scene examples/showcase/assets/scenes/demo_world.aether.ron --focus-tab profiler
cargo run --release -p aether-editor -- --scene examples/showcase/assets/scenes/demo_world.aether.ron --focus-tab export
cargo run --release -p aether-editor -- --scene examples/showcase/assets/scenes/demo_world.aether.ron --focus-tab plugins

# Standalone runtime: loopback Multi-Client PIE soak or dedicated server / client replication
cargo run --release -p aether-runtime -- --scene examples/showcase/assets/scenes/demo_world.aether.ron --render-path deferred --net-multi-pie 2
cargo run --release -p aether-runtime -- --scene examples/showcase/assets/scenes/demo_world.aether.ron --net-server 127.0.0.1:7777
cargo run --release -p aether-runtime -- --scene examples/showcase/assets/scenes/demo_world.aether.ron --net-client 127.0.0.1:7777

# Build the sample hot-reloadable native Rust gameplay plugin
cargo build -p aether-demo-plugin

# Export verified multi-platform bundles with compressed game.aetherpak
cargo run -p aether-runtime -- --export linux --export-out exports/linux-x64
cargo run -p aether-runtime -- --export webgpu --export-out exports/webgpu

# Boot and render directly from a compressed .aetherpak bundle (zero loose files)
cargo run --release -p aether-runtime -- --pak exports/linux-x64/game.aetherpak --scene scenes/demo_world.aether.ron

# Standalone runtime: Open-World Highland Valley, 3D PBR, or 2D Tilemap + Light2D showcase
cargo run --release -p aether-runtime -- --scene examples/showcase/assets/scenes/demo_world.aether.ron --render-path deferred
cargo run --release -p aether-runtime -- --scene examples/showcase/assets/scenes/demo_3d.aether.ron --render-path deferred
cargo run --release -p aether-runtime -- --scene examples/showcase/assets/scenes/demo_2d.aether.ron

# Headless render capture & 8-case automated visual regression CI (works on Mesa Lavapipe)
cargo run -p aether-runtime -- --scene examples/showcase/assets/scenes/demo_world.aether.ron --render-path deferred --headless-frames 30 --screenshot demo_world.png
cargo run -p aether-runtime -- --visual-regression target/visual-regression
./scripts/visual_regression.sh

# Full workspace verification (25 crates)
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

Open [`docs/index.html`](docs/index.html) in any browser for the full offline documentation portal (6 guides covering getting started, rendering & FX, world/AI/UI, scripting/plugins/WASM, multiplayer & co-dev, and Hub/SDK/Starter Kits), and see [docs/ci/github-actions-ci.yml](docs/ci/github-actions-ci.yml) for the ready-to-enable GitHub Actions CI workflow.

See [ROADMAP.md](ROADMAP.md) for Milestones 1 through 7 (**all complete**).

## Coordinate System

Standardized right-handed Y-up (`+X` right, `+Y` up, `-Z` forward), matching `glam`, Godot, and glTF 2.0.
