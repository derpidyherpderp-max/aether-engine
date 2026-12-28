# Aether Engine

**Aether Engine** is a high-performance, modular, pure-Rust **unified 3D + 2D game engine and AAA studio** combining the strongest architectural pillars of **Godot**, **Unity**, and **Unreal Engine**.

## Architecture

- **Godot-inspired**: Hierarchical Scene Tree backed by ECS entities, dynamic + typed `SignalBus`, clean git-diffable `.aether.ron` scenes, dedicated 2D + 3D pipelines, and hot-reloadable **Rhai** scripting.
- **Unity-inspired**: Data-oriented archetype ECS (`hecs`) with parallel DAG system scheduling (`petgraph` + `rayon`), Prefabs & overrides, reflection-driven Inspector, `.meta` GUID Asset Database, and deterministic `FixedUpdate` / `Update` / `LateUpdate` stages.
- **Unreal-inspired**: **Aether Blueprints** visual node graph editor + bytecode compiler + sandboxed VM, `wgpu` **Frame Render Graph** (Cook-Torrance GGX PBR, 2048² PCF Shadows, procedural atmospheric sky, HDR + ACES Filmic tonemapping, GPU `R32Uint` entity picking, batched 2D sprites), and an `egui_dock` dark-slate AAA Studio with interactive 3D gizmos and Play-in-Editor (PIE) snapshots.

## Workspace Crates

| Crate | Purpose |
| :--- | :--- |
| `crates/aether-core` | `hecs` ECS integration, parallel DAG `Schedule`, `SignalBus`, `Reflect`, `EngineTime`, `InputState`, `FrameProfiler`, `ConsoleLogBuffer` |
| `crates/aether-scene` | Hierarchical `Scene` tree, 3D/2D components, `.aether.ron` & `.prefab.ron` serialization, Undo/Redo, PIE `SceneSnapshot` |
| `crates/aether-assets` | GUID `.meta` `AssetServer`, procedural meshes, glTF 2.0/GLB & OBJ importers, textures, `notify` hot-reload |
| `crates/aether-audio` | `kira` spatial 3D/2D audio with bus mixing and graceful headless fallback |
| `crates/aether-scripting` | **Aether Blueprints** (typed graph AST, compiler, bytecode VM with loop guard), **Rhai** hot-reload runtime, `NativeScript` trait |
| `crates/aether-physics` | Unified `rapier3d` + `rapier2d` fixed-step physics, bidirectional transform sync, collision signals, raycasting |
| `crates/aether-render` | `wgpu 30` Frame Render Graph (Shadow, Sky, GGX PBR, Infinite Grid, 2D Sprites, ACES Tonemap, Picking, Headless PNG capture) |
| `crates/aether-editor` | Dockable AAA Studio (`winit` + `egui 0.38` + `egui_dock 0.23`), Viewport, Gizmos, Outliner, Inspector, Blueprint Canvas, Script Editor, Content Browser, Console, Profiler |
| `crates/aether-runtime` | Standalone zero-editor game runner with `--headless-frames` / `--screenshot` support |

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
