# Aether Engine

**Aether Engine** is a high-performance, modular, pure-Rust **unified 3D + 2D game engine and AAA studio** combining the strongest architectural pillars of **Godot**, **Unity**, and **Unreal Engine**.

## Architecture

- **Godot-inspired**: Hierarchical Scene Tree backed by ECS entities, dynamic + typed `SignalBus`, clean git-diffable `.aether.ron` scenes, dedicated 2D + 3D pipelines, Godot-style anchor/flex **Retained UI Framework**, and hot-reloadable **Rhai** scripting.
- **Unity-inspired**: Data-oriented archetype ECS (`hecs`) with parallel DAG system scheduling (`petgraph` + `rayon`), Action-based **Input Mapping** (keyboard/mouse/gamepad rebinding), Prefabs & overrides, reflection-driven Inspector, `.meta` GUID Asset Database, and deterministic `FixedUpdate` / `Update` / `LateUpdate` stages.
- **Unreal-inspired**: **Aether Blueprints** visual node graph editor + bytecode compiler + sandboxed VM, node-based **PBR Material / Shader Graph** (`naga`-validated WGSL), **Sequencer / Timeline** keyframe editor, **Aether FX** Niagara-inspired GPU compute particle system, Heightmap & **Surface Nets Voxel Terrain** + **Catmull-Rom Splines** + GPU-instanced wind-sway foliage + async **World Partition** streaming, Recast-style **NavMesh** baker & crowd steering + visual **Behavior Tree / FSM** editor, `wgpu 30` **Clustered Forward+ & Deferred PBR Frame Render Graph** (22 `naga`-validated WGSL shaders, transient resource aliasing, `16×9×24` clustered lights up to 64 sources, `meshopt` virtualized meshlets with GPU frustum/cone/Hi-Z culling & `draw_indexed_indirect`, 3-cascade CSM, procedural IBL cubemaps, half-res SSAO, SSGI + SDFGI, Rayleigh/Mie/ozone sky atmosphere & 24-step CSM volumetric fog, multi-pass HDR Bloom, `PostProcessVolume` color grading & ACES Filmic tonemapping, `VirtualCameraBrain`, GPU skeletal skinning, `R32Uint` entity picking, beveled auto-tiled `Tilemap2D` + 16-light `Light2D`), and an `egui_dock` dark-slate AAA Studio with **17 tabs**, **9 workspace layouts**, interactive 3D gizmos, DAW Audio Mixer, and Play-in-Editor (PIE) snapshots.

## Workspace Crates

| Crate | Purpose |
| :--- | :--- |
| `crates/aether-core` | `hecs` ECS integration, parallel DAG `Schedule`, `SignalBus`, `Reflect`, `EngineTime`, `InputState` (keyboard/mouse/gamepad), Action-based `InputMap` (`.input.ron`, conflicts, rebinding), `FrameProfiler`, `ConsoleLogBuffer` |
| `crates/aether-scene` | Hierarchical `Scene` tree, 3D/2D/`Tilemap2D`/`Light2D`/`SkinnedMesh`/`SequencePlayerRef`/`PostProcessVolume`/`VirtualCamera`/`ParticleEmitterComponent`/`TerrainComponent`/`VoxelTerrainComponent`/`SplineComponent`/`WorldPartitionComponent`/`NavAgentComponent`/`BehaviorTreeRef`/`FsmRef`/`UiCanvasComponent`, `VirtualCameraBrain`, `.aether.ron` & `.prefab.ron`, Prefab Variant diff/apply/revert, Undo/Redo, PIE `SceneSnapshot` |
| `crates/aether-assets` | GUID `.meta` `AssetServer`, procedural meshes & stylized rigged biped, glTF 2.0/GLB rigged & unskinned + OBJ importers, textures, `.fx.ron`/`.terrain.ron`/`.navmesh.ron`/`.bt.ron`/`.fsm.ron`/`.ui.ron`/`.input.ron` classification, `notify` hot-reload |
| `crates/aether-audio` | `kira` spatial 3D/2D audio with bus mixing (dB faders, mute/solo, VU meters, test tones) and graceful headless fallback |
| `crates/aether-material` | Node-based **PBR Material / Shader Graph** AST (34 node kinds, 3 presets) compiling to `naga`-validated WGSL |
| `crates/aether-animation` | Skeletal rigs (`Skeleton`, `JointPose`), keyframe `AnimationClip`, 1D/2D blend trees & `AnimStateMachine`, and `SequenceAsset` / `SequencePlayer` timeline |
| `crates/aether-meshlet` | Virtualized meshlet cluster DAG builder (`meshopt`), multi-LOD simplification, WebGPU `[0, 1]` Gribb-Hartmann frustum & normal-cone culling, and Nanite pastel `cluster_debug_color` |
| `crates/aether-fx` | **Aether FX** GPU particle system definitions (`GpuParticle`, `GpuEmitterParams`, 5 emitter shapes, 12 modules, 3 presets), `.fx.ron` serialization, and CPU reference simulator |
| `crates/aether-terrain` | Heightmap & 4-layer splatmap sculpting (`.terrain.ron`), **Surface Nets** voxel cave volume & CSG brushes, **Catmull-Rom** spline road carving, procedural **GPU foliage** instancing (`64B` `GpuFoliageInstance`, 5 species), and async `rayon` + `crossbeam` **World Partition** grid |
| `crates/aether-ai` | Recast-style **NavMesh** baker (`.navmesh.ron`, A* + funnel pathfinding, cyan debug overlay), pairwise-avoidance `CrowdManager`, visual **Behavior Tree** (`.bt.ron`, Blackboard, composites/decorators/leaves), and **FSM** (`.fsm.ron`) |
| `crates/aether-ui` | Pure-Rust **Retained UI Framework** (`.ui.ron`): Godot anchors + nested flex layout, pointer events, embedded `8×8` ASCII bitmap font atlas, and `80B` `GpuUiQuad` draw lists |
| `crates/aether-scripting` | **Aether Blueprints** (typed graph AST, compiler, bytecode VM with loop guard), **Rhai** hot-reload runtime, `NativeScript` trait |
| `crates/aether-physics` | Unified `rapier3d` + `rapier2d` fixed-step physics, bidirectional transform sync, collision signals, raycasting |
| `crates/aether-render` | `wgpu 30` Clustered Forward+ & Deferred PBR Frame Render Graph (22 `naga`-validated WGSL shaders, transient resource aliasing, 64 clustered lights, GPU frustum/cone/Hi-Z culling, meshlets, instanced wind-sway foliage, dynamic terrain/voxel meshes, NavMesh debug overlay, post-tonemap Retained UI HUD, CSM, IBL, SSAO, SSGI/SDFGI, sky atmosphere, volumetric fog, GPU particles, HDR Bloom, `PostProcessVolume` grading, ACES Tonemap, 2D Sprites/Tilemaps/Light2D, Picking, Headless PNG capture) |
| `crates/aether-editor` | Dockable AAA Studio (`winit` + `egui 0.38` + `egui_dock 0.23`, **17 tabs**, **9 layouts**): Viewport (`Fwd+`/`Deferred`, `Meshlets`/`GI`, `NavMesh`/`HUD`), Gizmos, Outliner, Inspector (with Prefab Diffs & M3/M4 cards), Shader Graph, Blueprints, Script Editor, **Aether FX**, **Terrain & World**, **AI & NavMesh**, **UI Designer**, **Input Map**, Sequencer, Tilemap Painter, Audio Mixer, Content Browser, Console, Profiler |
| `crates/aether-runtime` | Standalone zero-editor game runner with open-world terrain/voxel/foliage/World Partition, NavMesh/Crowd/BT/FSM, `InputMap`, Retained UI HUD, Deferred/Forward+ paths, meshlets, Aether FX, `VirtualCameraBrain`, `PostProcessVolume`, Shader Graph, skeletal animation, Sequencer, and `--headless-frames` / `--screenshot` support |

## Quick Start

```bash
# Run the AAA Aether Studio Editor (Deferred PBR default, 17 tabs, 9 workspace layouts)
cargo run --release -p aether-editor

# Open the Highland Valley open-world showcase directly into Terrain, AI, UI, or Input tabs
cargo run --release -p aether-editor -- --scene examples/showcase/assets/scenes/demo_world.aether.ron --focus-tab terrain
cargo run --release -p aether-editor -- --scene examples/showcase/assets/scenes/demo_world.aether.ron --focus-tab ai --show-navmesh
cargo run --release -p aether-editor -- --scene examples/showcase/assets/scenes/demo_world.aether.ron --focus-tab ui
cargo run --release -p aether-editor -- --scene examples/showcase/assets/scenes/demo_world.aether.ron --focus-tab input

# Standalone runtime: Open-World Highland Valley, 3D PBR, or 2D Tilemap + Light2D showcase
cargo run --release -p aether-runtime -- --scene examples/showcase/assets/scenes/demo_world.aether.ron --render-path deferred
cargo run --release -p aether-runtime -- --scene examples/showcase/assets/scenes/demo_world.aether.ron --render-path deferred --show-navmesh
cargo run --release -p aether-runtime -- --scene examples/showcase/assets/scenes/demo_3d.aether.ron --render-path deferred
cargo run --release -p aether-runtime -- --scene examples/showcase/assets/scenes/demo_2d.aether.ron

# Headless render capture (works on CI/servers with Mesa Lavapipe)
cargo run -p aether-runtime -- --scene examples/showcase/assets/scenes/demo_world.aether.ron --render-path deferred --headless-frames 30 --screenshot demo_world.png
cargo run -p aether-runtime -- --scene examples/showcase/assets/scenes/demo_3d.aether.ron --render-path deferred --shading-mode meshlets --headless-frames 10 --screenshot demo_3d_meshlets.png

# Full workspace verification
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

See [ROADMAP.md](ROADMAP.md) for Milestones 1 through 7.

## Coordinate System

Standardized right-handed Y-up (`+X` right, `+Y` up, `-Z` forward), matching `glam`, Godot, and glTF 2.0.
