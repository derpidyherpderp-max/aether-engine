# Getting Started with Aether Engine v1.0

[← Back to Documentation Portal](../index.html)

**Aether Engine v1.0** is a unified 3D + 2D pure-Rust game engine and AAA studio combining the strongest architectural pillars of **Godot** (scene tree, signals, hot-reload scripting), **Unity** (ECS, prefabs, reflection inspector, `.meta` GUIDs), and **Unreal Engine** (Blueprints, Shader Graph, Sequencer, Aether FX, World Partition, meshlets, Deferred PBR, and multiplayer co-dev).

> **Coordinate System:** Standardized right-handed **Y-up** (`+X` right, `+Y` up, `-Z` forward), matching `glam`, Godot, and glTF 2.0.

---

## 1. Prerequisites & Installation

### Option A — Windows 11 Prebuilt Zip (Zero Toolchain Required)

For designers, artists, and quick evaluations on Windows 11:

1. Download and extract the release archive (e.g., `aether-engine-windows-x64.zip`) into a writable folder such as `C:\AetherEngine\`.
2. Double-click `aether-hub.exe` to open the **Aether Hub** launcher, create a project from one of the 4 genre starter kits, or open the built-in showcase scenes.
3. Alternatively, launch **Aether Studio** directly via `aether-editor.exe` or run a standalone scene via `aether-runtime.exe`.
4. Ensure your GPU driver supports **DirectX 12** or **Vulkan** (`wgpu 30` selects the optimal native backend automatically).

### Option B — Build & Run from Source (Linux, macOS, Windows)

Install the Rust stable toolchain (`rustup`), then install platform system libraries:

- **Ubuntu / Debian Linux:**
  ```bash
  sudo apt-get update
  sudo apt-get install -y \
    libx11-dev libxkbcommon-dev libxkbcommon-x11-dev \
    libwayland-dev libasound2-dev libudev-dev \
    libvulkan-dev mesa-vulkan-drivers pkg-config
  ```
- **macOS (Apple Silicon / Intel):** Xcode Command Line Tools (`xcode-select --install`). `wgpu 30` selects **Metal** automatically.
- **Windows 11:** Visual Studio Build Tools with the *Desktop development with C++* workload.

Build and verify the workspace:

```bash
# Run full workspace tests & strict clippy checks
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

---

## 2. Launching Aether Hub

**Aether Hub** (`crates/aether-hub`) is the central project launcher and engine version manager. It manages local engine installs, recent projects, and starter-kit scaffolding backed by `crates/aether-templates`.

```bash
# Launch the Aether Hub desktop app
cargo run --release -p aether-hub
```

> Run `cargo run --release -p aether-hub -- --help` to inspect any build-specific launcher options provided by your installed version.

From Aether Hub you can:

- Register or switch between local Aether Engine installations.
- Create a new project from any of the **4 Genre Starter Kits** (FPS, Third-Person Action, 2D Platformer, Top-Down RPG).
- Launch **Aether Studio** directly into an existing `.aether.ron` project scene.

---

## 3. Running Aether Studio & the Three Built-In Demos

Start the dockable AAA Studio (`winit 0.30` + `wgpu 30` + `egui 0.38` + `egui_dock 0.23`):

```bash
# Launch Aether Studio
cargo run --release -p aether-editor

# Open Highland Valley showcase straight into the Quick Start Guide
cargo run --release -p aether-editor -- \
  --scene examples/showcase/assets/scenes/demo_world.aether.ron \
  --show-guide

# Open directly into a specific subsystem tab
cargo run --release -p aether-editor -- \
  --scene examples/showcase/assets/scenes/demo_world.aether.ron \
  --focus-tab net
```

### Validated `--focus-tab` Names

`aether-editor` parses these exact tab names and aliases from `crates/aether-editor/src/dock.rs`:

| Tab | Accepted `--focus-tab` Values |
| :--- | :--- |
| Viewport | `viewport` |
| Outliner | `outliner` |
| Inspector | `inspector` |
| Shader Graph | `shader-graph`, `shadergraph`, `shader` |
| Aether FX | `fx`, `aether-fx`, `aetherfx`, `particles` |
| Terrain & World | `terrain`, `world` |
| AI & NavMesh | `ai`, `behavior-tree`, `bt`, `navmesh` |
| UI Designer | `ui`, `ui-designer`, `hud` |
| Input Map | `input`, `input-map` |
| Blueprint | `blueprint` |
| Script | `script` |
| Sequencer | `sequencer`, `timeline` |
| Tilemap | `tilemap` |
| Audio Mixer | `audio-mixer`, `audiomixer`, `audio` |
| Content Browser | `content`, `content-browser`, `contentbrowser` |
| Console | `console` |
| Profiler | `profiler` |
| Export & Pak | `export`, `pak`, `package` |
| Plugins & WASM | `plugins`, `plugin`, `wasm`, `dylib` |
| Net & Co-Dev | `net`, `multiplayer`, `codev`, `coop` |

### Three Built-In Showcase Scenes

| Scene File | Focus |
| :--- | :--- |
| `examples/showcase/assets/scenes/demo_world.aether.ron` | Open-world **Highland Valley** with heightmap terrain, Surface Nets cave arch, spline road, foliage, World Partition, NavMesh + Crowd AI, Retained UI HUD, WASM orbital beacon, and `NetworkIdentity` multiplayer setup |
| `examples/showcase/assets/scenes/demo_3d.aether.ron` | AAA 3D PBR showcase with Deferred/Forward+ paths, CSM shadows, IBL, SSAO, SSGI/SDFGI, volumetric fog, meshlets, Shader Graph materials, rigged biped animation, Sequencer, and Aether FX particles |
| `examples/showcase/assets/scenes/demo_2d.aether.ron` | Dedicated 2D pipeline showcase featuring beveled auto-tiled `Tilemap2D`, dynamic `Light2D` lighting, `Sprite2D`, Rapier 2D physics, and Rhai 2D beacon scripting |

---

## 4. Studio Viewport Controls & Shortcuts

Press **`F1`** anytime inside Aether Studio (or open `Help → Quick Start Guide`) to toggle the floating interactive guide window.

| Input | Action |
| :--- | :--- |
| `RMB + WASD` | Fly camera (`Shift` to sprint at `2.4×`, `Q`/`E` to move down/up) |
| `Alt + LMB` | Orbit camera around the scene pivot |
| `MMB` | Pan camera laterally |
| `Scroll` | Zoom camera in / out |
| `LMB` | Select entity in Viewport (`R32Uint` GPU ID picking) |
| `F` | Focus camera on the selected entity |
| `Q` / `W` / `E` / `R` | Select / Move / Rotate / Scale gizmo tools (when RMB is not held) |
| `Delete` | Delete selected entity |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo scene and transform edits |
| `Ctrl+D` | Duplicate selected entity |
| `Ctrl+S` | Save active `.aether.ron` scene |
| `F5` | Toggle Play-in-Editor (Start / Stop & restore snapshot) |
| `F1` | Toggle the Quick Start Guide |

### Studio Workspace Layouts (11 Presets)

Switch layouts from the Studio toolbar (`crates/aether-editor/src/dock.rs`):

`Default Studio` · `2D Mode` · `Shader Studio` · `VFX Lab` · `World Builder` · `AI & UI Lab` · `Build & Profile` · `Multiplayer & Co-Dev` · `Cinematics` · `Blueprint Workspace` · `Wide Viewport`

---

## 5. Play-in-Editor (PIE)

PIE creates an instant `SceneSnapshot` before entering play mode so every physics body, script state, particle burst, and AI agent resets cleanly on stop:

- **Play / Resume (`F5`):** Starts simulation with `FixedUpdate` / `Update` / `LateUpdate` stages, Rapier 3D/2D physics, Rhai/WASM/Blueprint/native plugin execution, and audio.
- **Pause:** Freezes simulation time while letting you inspect live ECS transforms and components.
- **Step:** Advances simulation by one deterministic fixed step for frame-accurate debugging.
- **Stop (`F5`):** Restores the pre-PIE `SceneSnapshot` so edits are never lost.

---

## 6. Standalone Runtime Quickstart (`aether-runtime`)

Run any scene without the editor UI:

```bash
# Open-World Highland Valley (Deferred PBR)
cargo run --release -p aether-runtime -- \
  --scene examples/showcase/assets/scenes/demo_world.aether.ron \
  --render-path deferred

# 3D PBR Showcase (Forward+ or Deferred)
cargo run --release -p aether-runtime -- \
  --scene examples/showcase/assets/scenes/demo_3d.aether.ron \
  --render-path deferred \
  --shading-mode lit

# 2D Tilemap + Light2D Showcase
cargo run --release -p aether-runtime -- \
  --scene examples/showcase/assets/scenes/demo_2d.aether.ron

# Headless PNG capture (works on CI servers with Mesa Lavapipe)
cargo run -p aether-runtime -- \
  --scene examples/showcase/assets/scenes/demo_3d.aether.ron \
  --render-path deferred \
  --shading-mode meshlets \
  --headless-frames 10 \
  --screenshot demo_3d_meshlets.png
```

---

## 7. Genre Starter Kits

Aether Engine v1.0 ships **4 Genre Starter Kits** managed via `crates/aether-templates` and Aether Hub:

1. **First-Person Shooter (FPS)** — Action `InputMap`, camera rig, projectile/hitscan setup, HUD scaffold, and networking-ready scene layout.
2. **Third-Person Action** — Orbiting `VirtualCamera`, rigged character foundation, animation state-machine hooks, and open-arena terrain.
3. **2D Platformer** — Dedicated 2D mode, `Tilemap2D`, `Light2D`, Rapier 2D rigidbody/collider template, and sprite animation baseline.
4. **Top-Down RPG** — Isometric/top-down camera, `NavMesh` crowd movement foundation, UI Designer HUD template, and AI patrol scaffolding.

See [Ecosystem, Hub & SDK](ecosystem-hub-sdk.md) for project manifest details and `.aetherpak` export workflows.

---

## Next Steps

- [Rendering & Aether FX →](rendering-and-fx.md)
- [World Building, AI & Retained UI →](world-ai-ui.md)
- [Scripting, Native Plugins & WASM →](scripting-plugins-wasm.md)
- [Multiplayer & Co-Dev →](multiplayer-codev.md)
- [Ecosystem, Hub & SDK →](ecosystem-hub-sdk.md)
