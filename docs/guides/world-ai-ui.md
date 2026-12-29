# World Building, AI, Retained UI & Input Mapping

[← Back to Documentation Portal](../index.html)

Milestone 4 introduced large-world authoring, autonomous AI, a Godot/Unity-inspired Retained UI Framework, and rebindable action-based input across `crates/aether-terrain`, `crates/aether-ai`, `crates/aether-ui`, and `crates/aether-core`.

Open the **Terrain & World** or **AI & NavMesh** studios directly:

```bash
cargo run --release -p aether-editor -- \
  --scene examples/showcase/assets/scenes/demo_world.aether.ron \
  --focus-tab terrain

cargo run --release -p aether-editor -- \
  --scene examples/showcase/assets/scenes/demo_world.aether.ron \
  --focus-tab ai \
  --show-navmesh
```

---

## 1. Heightmap & Splatmap Terrain (`crates/aether-terrain/src/heightmap.rs`)

- **Asset Format:** `.terrain.ron` (`TerrainAsset`, with showcase preset `TerrainAsset::preset_highland_valley()`).
- **4-Layer Splatmaps:** `TerrainLayer` blends ground materials across slope and altitude weights.
- **Interactive Sculpting:** `SculptBrush` supports `SculptBrushKind` operations and `BrushFalloff` curves directly inside the Studio **Terrain & World** tab.
- **Mesh Generation:** `build_terrain_mesh` builds full meshes; `build_terrain_chunk_mesh` generates tileable chunk meshes for streaming.
- **ECS Component:** `TerrainComponent` (`crates/aether-scene`).

---

## 2. Surface Nets Voxel Caves (`crates/aether-terrain/src/voxel.rs`)

- **Volume:** `VoxelVolume` stores signed-distance density fields supporting overhangs, arches, and subterranean caves that heightmaps cannot represent.
- **CSG Brushes:** `VoxelBrushOp` carves or adds volumetric geometry live.
- **Isosurface Extraction:** `extract_surface_nets_mesh(volume, iso)` produces smooth manifold `MeshData` uploaded via `ViewportRenderer::register_dynamic_mesh`.
- **Built-In Preset:** `VoxelVolume::preset_stone_arch_cave()`.
- **ECS Component:** `VoxelTerrainComponent`.

---

## 3. Catmull-Rom Splines (`crates/aether-terrain/src/spline.rs`)

- `Spline3D` with `SplineKind` and `SplineControlPoint` arrays generates smooth roads, rivers, fences, or camera tracks.
- `Spline3D::preset_valley_road(&terrain)` conforms road geometry onto the Highland Valley heightmap.
- **ECS Component:** `SplineComponent`.

---

## 4. GPU-Instanced Foliage (`crates/aether-terrain/src/foliage.rs`)

`foliage.wgsl` renders wind-sway foliage using hardware instancing backed by compact **64-byte `GpuFoliageInstance`** structs:

- **5 Built-In Species (`FoliageKind::ALL`):** `PineTree`, `OakTree`, `Shrub`, `GrassTuft`, `Boulder`.
- **Scattering & Meshes:** `default_foliage_palette()`, `scatter_foliage(...)`, `scatter_foliage_in_bounds(...)`, and `build_foliage_species_mesh(kind)`.
- Submitted to `ViewportRenderer::set_foliage_batches(&[(FoliageKind, Vec<GpuFoliageInstance>)])`, rendering in Forward+, Deferred G-Buffer, and CSM shadow passes.

---

## 5. Async World Partition Streaming (`crates/aether-terrain/src/world_partition.rs`)

`WorldPartitionGrid` partitions large worlds into spatial cells (`CellCoord`) streamed asynchronously off the main thread via **`rayon` + `crossbeam-channel`**:

- **Cell Lifecycle (`CellState`):** unloaded → loading → loaded (tracked via `WorldPartitionStats`).
- **Payloads:** `LoadedCellPayload` streams chunk terrain/foliage meshes around the active camera position according to `WorldPartitionConfig`.
- **ECS Component:** `WorldPartitionComponent`.
- Headless runtime logs `wp_loaded=<loaded>/<total>` on completion.

---

## 6. Recast-Style NavMesh & Crowd Steering (`crates/aether-ai`)

### NavMesh Baker (`src/navmesh.rs`)

- **Asset Format:** `.navmesh.ron` (`examples/showcase/assets/navmesh/highland_valley.navmesh.ron`).
- **Baking:** `bake_navmesh(triangles, &NavBuildConfig)` builds convex `NavPoly` navigation polygons with adjacency links for A* + funnel path smoothing.
- **Debug Overlay:** Toggle the cyan alpha-blended NavMesh overlay in Studio or pass `--show-navmesh` to `aether-editor` or `aether-runtime` (rendered by `foliage.wgsl` via `ViewportRenderer::set_navmesh_overlay`).

### Crowd Manager (`src/crowd.rs`)

- `CrowdManager` updates `CrowdAgent` entities (`CrowdAgentId`, `CrowdAgentState`) with pairwise collision avoidance and smooth velocity steering along NavMesh paths.
- **ECS Component:** `NavAgentComponent`.

---

## 7. Behavior Trees & Finite State Machines (`crates/aether-ai`)

### Behavior Trees (`src/behavior_tree.rs`)

- **Asset Format:** `.bt.ron` (`examples/showcase/assets/ai/patrol_guard.bt.ron`, `BehaviorTreeAsset::preset_patrol_guard()`).
- **Components:** `Blackboard` (`BbValue`, `BlackboardCmp`), `BtNode` (`BtNodeId`, `BtNodeKind` covering composites, decorators, and leaves), `BtStatus`, `BtCommand`, and per-entity `BtInstance`.
- **Tick Function:** `tick_behavior_tree(...)` drives NPC patrol/chase/idle logic deterministically.
- **ECS Component:** `BehaviorTreeRef`.

### Finite State Machines (`src/fsm.rs`)

- **Asset Format:** `.fsm.ron` (`examples/showcase/assets/ai/npc_guardian.fsm.ron`, `FsmAsset::preset_npc_guardian()`).
- **Components:** `FsmStateId`, `FsmState`, `FsmTransition`, `FsmInstance`, and `tick_fsm(...)`.
- **ECS Component:** `FsmRef`.

---

## 8. Retained UI Framework (`crates/aether-ui`)

A pure-Rust hybrid of **Godot `Control` anchors** and **Unity `Canvas` flex layout**, rendered post-tonemap in screen space via `ui.wgsl` (disable in runtime via `--no-ui`):

- **Asset Format:** `.ui.ron` (`UiDocument`, showcase preset `UiDocument::preset_hud_showcase()` at `examples/showcase/assets/ui/world_hud.ui.ron`).
- **Layout Model:** `AnchorPreset`, `FlexDirection`, `JustifyContent`, `AlignItems`, `UiScaleMode`, `UiStyle`, `UiNode` (`UiNodeId`), and `UiWidget`.
- **Layout Solver:** `compute_layout(&doc, viewport_w, viewport_h) -> UiLayoutTree` producing resolved `UiRect` bounds.
- **Pointer Events:** `process_pointer_events(...)` tracks hover/press/click state in `UiInteractionState` and emits `UiEvent` values.
- **Embedded Bitmap Font:** `generate_bitmap_font_atlas()` builds a zero-dependency **8×8 ASCII bitmap font atlas** (`FONT_ATLAS_COLS = 16`, `FONT_ATLAS_ROWS = 6`, `FONT_GLYPH_SIZE = 8`, printable chars `32..=126`), with `glyph_uv_rect` and `measure_text_width`.
- **GPU Draw List:** `build_ui_draw_list(...)` emits packed **80-byte `GpuUiQuad`** entries inside a `UiDrawList`, submitted via `ViewportRenderer::set_ui_draw_list`.
- **ECS Component:** `UiCanvasComponent`.

---

## 9. Action-Based Input Mapping (`crates/aether-core/src/input_map.rs`)

Decouples gameplay logic from raw device codes with conflict detection and runtime rebinding:

- **Asset Format:** `.input.ron` (`examples/showcase/assets/input/gameplay.input.ron`, preset `InputMap::preset_default_gameplay()`).
- **Device Support:** `InputBinding` covers keyboard, mouse, and gamepad inputs with `AxisDir` polarity.
- **Actions & Conflicts:** `InputActionDef` (`ActionKind` for digital buttons or analog axes) plus `InputConflict` reporting for duplicate bindings and `binding_display_label()` for UI key prompts.
- Edit live in Aether Studio using `--focus-tab input` (or the **AI & UI Lab** layout preset).
