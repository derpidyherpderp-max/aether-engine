# Rendering, Post-Processing, FX & GPU Profiling

[← Back to Documentation Portal](../index.html)

`crates/aether-render` implements a pure-Rust `wgpu 30` **Clustered Forward+ and Deferred PBR Frame Render Graph** backed by **22 `naga`-validated WGSL shaders** (strict WebGPU core capabilities with zero extensions required), transient resource aliasing, GPU-driven culling, virtualized meshlets, Niagara-inspired GPU particles, 2D dynamic lighting, and hardware `TIMESTAMP_QUERY` profiling.

---

## 1. Frame Render Graph & Dual Render Paths

Switch between render paths at runtime in Aether Studio (`Fwd+` / `Deferred`) or via CLI (`--render-path forward|deferred`).

### Forward+ Graph (`RenderGraph::default_frame_graph()`)

`ShadowCsm` → `Sky` → `Pbr3d` → `Ssao` → `EditorGrid` → `Sprite2d` → `Bloom` → `PostProcess` → `Picking`

### Deferred PBR Graph (`RenderGraph::deferred_frame_graph()`)

`ShadowCsm` → `HiZBuild` → `GpuCull` → `ClusterLights` → `GBuffer` → `Sky` → `DeferredLighting` → `Ssao` → `SsgiSdfgi` → `VolumetricFog` → `ParticleSim` → `ParticleRender` → `EditorGrid` → `Sprite2d` → `Bloom` → `PostProcess` → `Picking`

### Transient Resource Aliasing

`RenderGraph::compile_aliasing_plan` analyzes pass read/write lifetimes and aliases non-overlapping transient targets (`shadow_csm`, `hiz_pyramid`, `gbuf_albedo_metal`, `gbuf_normal_rough`, `gbuf_emissive_flags`, `hdr_color`, `depth`, `ssao_ao`, `ssgi_tex`, `fog_tex`, `bloom_a`/`bloom_b`, `output_color`, `picking_id`, `picking_depth`) into shared physical `AliasedSlot`s to cut VRAM pressure. The MRT G-Buffer uses `Rgba8Unorm` + `Rgba16Float` + `Rgba16Float` (**20 B/sample** total).

### Shading Modes (`--shading-mode`)

| CLI Flag | `ShadingMode` | Purpose |
| :--- | :--- | :--- |
| `lit` | `ShadingMode::Lit` | Full PBR shaded output (default) |
| `wireframe` | `ShadingMode::Wireframe` | Triangle wireframe inspection |
| `unlit` | `ShadingMode::Unlit` | Albedo-only view without lighting |
| `normals` | `ShadingMode::Normals` | World-space surface normal visualization |
| `meshlets` | `ShadingMode::Meshlets` | Nanite-style pastel `cluster_debug_color` per meshlet |
| `gi` | `ShadingMode::GlobalIllumination` | Indirect SSGI + SDFGI bounce lighting visualization |

---

## 2. Clustered Lighting & GPU-Driven Culling

- **Clustered Lights (`clustered_lights.wgsl`):** Assigns up to **64 dynamic lights** into a `16 × 9 × 24` view-frustum cluster grid (up to 16 lights per cluster).
- **Hi-Z Occlusion Pyramid (`hiz_build.wgsl`):** Compute shader generating a 5-mip `R32Float` max-depth pyramid (`HiZPyramid`).
- **GPU Frustum, Normal-Cone & Hi-Z Culling (`gpu_cull.wgsl`):** Emits `DrawIndexedIndirectArgs` buffers for zero-CPU-readback `draw_indexed_indirect` submission.

---

## 3. Virtualized Meshlets (`crates/aether-meshlet`)

Powered by `meshopt 0.7`, `aether-meshlet` builds multi-LOD cluster DAGs:

- **Cluster Limits:** `MAX_MESHLET_VERTICES = 64`, `MAX_MESHLET_TRIANGLES = 124` (`GpuMeshlet`, `GpuMeshletBounds`).
- **Pipeline:** `build_meshlet_mesh` constructs `MeshletMesh` containing `MeshletLodLevel` arrays; `select_lod_level` picks distance/error-aware LODs; `select_visible_meshlets` runs WebGPU `[0, 1]` Gribb-Hartmann frustum (`extract_frustum_planes`) and normal-cone backface culling.
- **Debug View:** `--shading-mode meshlets` colors every cluster using deterministic pastel hues from `cluster_debug_color(cluster_id)`.

```bash
cargo run -p aether-runtime -- \
  --scene examples/showcase/assets/scenes/demo_3d.aether.ron \
  --render-path deferred \
  --shading-mode meshlets \
  --headless-frames 10 \
  --screenshot demo_3d_meshlets.png
```

---

## 4. Shadows, Atmosphere, Global Illumination & Post-Processing

| Feature | Shader / Implementation | Details |
| :--- | :--- | :--- |
| **3-Cascade CSM** | `shadow.wgsl` | `SHADOW_CASCADES = 3`, `SHADOW_MAP_SIZE = 1024`, `Depth32Float`, GPU skeletal skinning support |
| **Procedural IBL** | `crates/aether-render/src/ibl.rs` | Sky-driven cubemap irradiance & prefiltered specular maps |
| **Half-Res SSAO** | `ssao.wgsl` | Depth-based 12-tap hemisphere ambient occlusion (`R8Unorm`) |
| **SSGI + SDFGI** | `ssgi_sdfgi.wgsl` | Half-resolution screen-space GI combined with analytical SDF proxy (`GpuSdfProxy` / `SdfProxyBuffer`) bounce lighting |
| **Sky Atmosphere** | `sky.wgsl` | Physically-based Rayleigh, Ozone, and Mie scattering |
| **Volumetric Fog** | `volumetric_fog.wgsl` | Half-res 24-step CSM volumetric raymarch with god-rays and local light scattering |
| **HDR Bloom** | `bloom_extract.wgsl`, `bloom_blur.wgsl` | Half-res bright-pass extraction + separable 9-tap Gaussian ping-pong blur |
| **Color Grading & ACES** | `tonemap.wgsl` | Combines SSAO, SSGI/SDFGI, volumetric fog, bloom, volume color grading, and ACES Filmic tonemapping |

### `PostProcessVolume` & `VirtualCameraBrain`

- **`PostProcessVolume` (`crates/aether-scene`):** Blends exposure, bloom, SSAO/GI weights, fog, vignette, and color grading into a `ResolvedPostProcess` struct passed straight into `RenderOptions::post_process`.
- **`VirtualCameraBrain` (`crates/aether-scene/src/virtual_camera.rs`):** Evaluates active `VirtualCamera` components by priority and blends smoothly into a `ResolvedCameraPose` for gameplay transitions and Sequencer cinematics.

---

## 5. PBR Material / Shader Graph (`crates/aether-material`)

The node-based **Shader Graph** defines a typed AST (`MaterialGraph`, `MatNode`, `MatPin`, `MatEdge`, **34 `MatNodeKind` variants**) that compiles via `compile_material_graph` into strict `naga`-validated WGSL.

Compiled evaluation blocks are spliced directly into `pbr.wgsl` between the markers:

```wgsl
// @@AETHER_MATERIAL_GRAPH_BEGIN@@
// ... generated MaterialGraph evaluation code ...
// @@AETHER_MATERIAL_GRAPH_END@@
```

Spliced shaders automatically inherit **3-cascade CSM shadows**, **IBL cubemaps**, **GPU skeletal skinning**, **64-light clustered GGX BRDF**, and all editor shading modes.

### Built-In Presets (`.matgraph.ron`)

- `MaterialGraph::preset_plasma_energy()` (`examples/showcase/assets/materials/plasma_energy.matgraph.ron`)
- `MaterialGraph::preset_iridescent_metal()` (`examples/showcase/assets/materials/iridescent_metal.matgraph.ron`)
- `MaterialGraph::preset_procedural_checker()` (`examples/showcase/assets/materials/procedural_checker.matgraph.ron`)

---

## 6. Aether FX GPU Compute Particles (`crates/aether-fx`)

Niagara-inspired GPU compute simulation (`particles_sim.wgsl`) + camera-facing soft radial HDR billboard rendering (`particles_render.wgsl`):

- **Capacity:** Up to `MAX_PARTICLES_PER_EMITTER = 4096` particles per emitter.
- **5 Emitter Shapes (`EmitterShape`):** `Point`, `Sphere`, `Cone`, `Box`, `Ring`.
- **Blend Modes (`FxBlendMode`):** `Additive`, `AlphaBlend`.
- **12 Simulation Modules (`FxModule`):** `SpawnRate`, `SpawnBurst`, `InitialVelocity`, `InitialSpeed`, `InitialSize`, `InitialLifetime`, `Gravity`, `Drag`, `VortexForce`, `CurlTurbulence`, `ColorOverLife`, `SizeOverLife`.
- **CPU Reference Simulator:** `init_particles_cpu` and `step_particles_cpu` guarantee deterministic headless verification.
- **3 Presets (`.fx.ron`):** `preset_plasma_sparks()`, `preset_ember_fountain()`, `preset_magic_aura()`.

---

## 7. Dedicated 2D Pipeline (`Tilemap2D` & `Light2D`)

`sprite2d.wgsl` drives instanced alpha-blended `Sprite2D` quads and beveled auto-tiled **`Tilemap2D`** grids (with `recompute_auto_tiles()` and `flood_fill()` helpers in `crates/aether-scene`), illuminated by up to **16 dynamic `Light2D` lights** (`Light2DKind`). Combine with `rapier2d` rigidbodies and the Studio's **Tilemap Painter** tab (`--focus-tab tilemap`) and **2D Mode** layout preset.

---

## 8. GPU Flamegraph Profiler (`TIMESTAMP_QUERY`)

`GpuTimestampProfiler` (`crates/aether-render/src/gpu_profiler.rs`) wraps every render and compute pass with hardware timestamp writes when the adapter exposes `wgpu::Features::TIMESTAMP_QUERY`:

- `begin_frame()`, `render_pass_writes(name)`, `compute_pass_writes(name)`
- `resolve_into(&mut encoder)` + `after_submit(...)` async readback without stalling the frame loop
- Feeds `GpuPassTiming` into `aether_core::FrameProfiler` alongside CPU `FlameSpan` hierarchies in a **120-frame flamegraph ring**
- Open directly in Studio with `--focus-tab profiler` or the **Build & Profile** layout preset.

Headless runs report GPU timing and hardware timestamp support automatically:

```text
gpu_ms=... hw_ts=true|false clusters=... transient=<aliased>/<logical> meshlets=<vis>/<total> culled=...
```

---

## 9. Complete 22 WGSL Shader Roster

All 22 files in `crates/aether-render/src/shaders/` are validated via `validate_wgsl()` using `naga::valid::Capabilities::empty()`:

`shadow.wgsl` · `sky.wgsl` · `pbr.wgsl` · `grid.wgsl` · `sprite2d.wgsl` · `ssao.wgsl` · `bloom_extract.wgsl` · `bloom_blur.wgsl` · `tonemap.wgsl` · `picking.wgsl` · `clustered_lights.wgsl` · `gbuffer.wgsl` · `deferred_lighting.wgsl` · `hiz_build.wgsl` · `gpu_cull.wgsl` · `meshlet.wgsl` · `ssgi_sdfgi.wgsl` · `volumetric_fog.wgsl` · `particles_sim.wgsl` · `particles_render.wgsl` · `foliage.wgsl` · `ui.wgsl`
