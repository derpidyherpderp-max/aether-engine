# Aether Engine

**Aether Engine** is a high-performance, modular, pure-Rust **unified 3D + 2D game engine and AAA studio** combining the strongest architectural pillars of **Godot**, **Unity**, and **Unreal Engine**.

## Architecture

- **Godot-inspired**: Hierarchical Scene Tree backed by ECS entities, dynamic + typed `SignalBus`, clean git-diffable `.aether.ron` scenes, dedicated 2D + 3D pipelines, and hot-reloadable **Rhai** scripting.
- **Unity-inspired**: Data-oriented archetype ECS (`hecs`) with parallel DAG system scheduling (`petgraph` + `rayon`), Prefabs & overrides, reflection-driven Inspector, `.meta` GUID Asset Database, and deterministic `FixedUpdate` / `Update` / `LateUpdate` stages.
- **Unreal-inspired**: **Aether Blueprints** visual node graph editor + bytecode compiler + sandboxed VM, node-based **PBR Material / Shader Graph** (`naga`-validated WGSL), **Sequencer / Timeline** keyframe editor, `wgpu 30` **Frame Render Graph** (3-cascade CSM, procedural IBL cubemaps, half-res SSAO, multi-pass HDR Bloom, ACES Filmic tonemapping, GPU skeletal skinning, `R32Uint` entity picking, beveled auto-tiled `Tilemap2D` + 16-light `Light2D`), and an `egui_dock` dark-slate AAA Studio with 12 tabs, 6 workspace layouts, interactive 3D gizmos, DAW Audio Mixer, and Play-in-Editor (PIE) snapshots.

## Workspace Crates

| Crate | Purpose |
| :--- | :--- |
| `crates/aether-core` | `hecs` ECS integration, parallel DAG `Schedule`, `SignalBus`, `Reflect`, `EngineTime`, `InputState`, `FrameProfiler`, `ConsoleLogBuffer` |
| `crates/aether-scene` | Hierarchical `Scene` tree, 3D/2D/`Tilemap2D`/`Light2D`/`SkinnedMesh`/`SequencePlayerRef` components, `.aether.ron` & `.prefab.ron` serialization, Prefab Variant diff/apply/revert, Undo/Redo, PIE `SceneSnapshot` |
| `crates/aether-assets` | GUID `.meta` `AssetServer`, procedural meshes & stylized rigged biped, glTF 2.0/GLB rigged & unskinned + OBJ importers, textures, `notify` hot-reload |
| `crates/aether-audio` | `kira` spatial 3D/2D audio with bus mixing (dB faders, mute/solo, VU meters, test tones) and graceful headless fallback |
| `crates/aether-material` | Node-based **PBR Material / Shader Graph** AST (34 node kinds, 3 presets) compiling to `naga`-validated WGSL |
| `crates/aether-animation` | Skeletal rigs (`Skeleton`, `JointPose`), keyframe `AnimationClip`, 1D/2D blend trees & `AnimStateMachine`, and `SequenceAsset` / `SequencePlayer` timeline |
| `crates/aether-scripting` | **Aether Blueprints** (typed graph AST, compiler, bytecode VM with loop guard), **Rhai** hot-reload runtime, `NativeScript` trait |
| `crates/aether-physics` | Unified `rapier3d` + `rapier2d` fixed-step physics, bidirectional transform sync, collision signals, raycasting |
| `crates/aether-render` | `wgpu 30` Frame Render Graph (CSM, Sky, IBL, GGX PBR, Dynamic Shader Graphs, GPU Skinning, SSAO, Infinite Grid, 2D Sprites/Tilemaps/Light2D, HDR Bloom, ACES Tonemap, Picking, Headless PNG capture) |
| `crates/aether-editor` | Dockable AAA Studio (`winit` + `egui 0.38` + `egui_dock 0.23`, 12 tabs, 6 layouts): Viewport, Gizmos, Outliner, Inspector (with Prefab Diffs), Shader Graph, Blueprints, Script Editor, Sequencer, Tilemap Painter, Audio Mixer, Content Browser, Console, Profiler |
| `crates/aether-runtime` | Standalone zero-editor game runner with Shader Graph, skeletal animation, Sequencer evaluation, and `--headless-frames` / `--screenshot` support |

## Quick Start

```bash
# Run the AAA Aether Studio Editor with the 3D PBR showcase
cargo run --release -p aether-editor

# Run standalone runtime on the 3D PBR or 2D showcase
cargo run --release -p aether-runtime -- --scene examples/showcase/assets/scenes/demo_3d.aether.ron
cargo run --release -p aether-runtime -- --scene examples/showcase/assets/scenes/demo_2d.aether.ron

# Headless render capture (works on CI/servers with Mesa Lavapipe)
cargo run -p aether-runtime -- --scene examples/showcase/assets/scenes/demo_3d.aether.ron --headless-frames 30 --screenshot demo_3d.png

# Full workspace verification
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

See [ROADMAP.md](ROADMAP.md) for Milestones 1 through 7.

## Coordinate System

Standardized right-handed Y-up (`+X` right, `+Y` up, `-Z` forward), matching `glam`, Godot, and glTF 2.0.
