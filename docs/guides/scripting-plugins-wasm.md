# Scripting, Native Rust Plugins & WASM Sandbox

[← Back to Documentation Portal](../index.html)

Aether Engine gives gameplay teams **four execution tiers** sharing a common `ScriptHost` abstraction (`crates/aether-scripting/src/host.rs`) so you can prototype visually, hot-reload fast scripts, run untrusted mods safely, or ship zero-overhead native Rust:

| Tier | Crate | Format | Hot-Reload | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **Aether Blueprints** | `aether-scripting` | `.bp.ron` | Live recompile | Designers, visual event/logic graphs |
| **Rhai Scripts** | `aether-scripting` | `.rhai` | Live reload via `notify` | Rapid gameplay iteration & prototyping |
| **Native Rust `dylib`** | `aether-plugin` | `.so` / `.dylib` / `.dll` | Copy-on-load stateful reload | Zero-overhead AAA gameplay systems |
| **WASM Sandbox** | `aether-wasm` | `.wasm` / `.wat` | Live reload + telemetry | Multi-language code & untrusted mods |

Open Studio directly into **Plugins & WASM** (`--focus-tab plugins`), **Blueprint** (`--focus-tab blueprint`), or **Script** (`--focus-tab script`).

---

## 1. Aether Blueprints (`crates/aether-scripting/src/blueprint/`)

Unreal-inspired visual node graph editor backed by a typed AST, bytecode compiler, and step-limited VM:

- **Graph Model (`graph.rs`):** `BlueprintGraph`, `BpNode` (`BpNodeKind::catalog()`), `BpPin` (`PinType`, `PinDirection`), `BpEdge`, and `is_connection_type_compatible()`.
- **Compiler (`compiler.rs`):** `compile_blueprint(&graph) -> Result<BlueprintProgram, Vec<CompileDiagnostic>>` emits flat `BpOp` bytecode indexed by `BpEvent` entry points.
- **Sandboxed VM (`vm.rs`):** `BlueprintVm::new(max_steps)` runs `execute_event(...)` against a per-entity `BlueprintInstance` with deterministic loop-guard protection.
- **Serialization & Demo:** `.bp.ron` (`BlueprintGraph::save_ron` / `load_ron`); built-in preset `BlueprintGraph::demo_spin_and_bob()` at `examples/showcase/assets/blueprints/spin_and_bob.bp.ron`.
- **ECS Component:** `BlueprintRef`.

---

## 2. Rhai Hot-Reload Scripting (`crates/aether-scripting/src/rhai_runtime.rs`)

Embedded `rhai 1.28` (`sync` + `serde`) scripts bound directly to `ScriptHost`:

- Supports `on_start` and `on_update` hooks (`call_on_start`, `call_on_update`) with structured `ScriptDiagnostic` reporting.
- Watches project directories via `HotReloadWatcher` (`notify 9`) to recompile `.rhai` edits live without restarting PIE.
- **Showcase Scripts:** `examples/showcase/assets/scripts/orbit_light.rhai` and `beacon_2d.rhai`.
- **ECS Component:** `RhaiScriptRef`.
- For compiled-in Rust gameplay traits without dynamic loading, implement `NativeScript` (`crates/aether-scripting/src/native.rs`).

---

## 3. Native Rust `dylib` Hot-Reload ABI (`crates/aether-plugin`)

Ship full-speed native Rust gameplay modules as `cdylib` libraries that **hot-reload while preserving runtime state**:

### Stable C ABI (`src/abi.rs`)

- **Version & Entry:** `AETHER_PLUGIN_ABI_VERSION`, `AETHER_PLUGIN_ENTRY_SYMBOL`.
- **FFI Value Types (`#[repr(C)]`):** `AetherStringView`, `AetherVec3`, `PluginStateBuffer`, `PluginHostCallbacks`, `AetherPluginDescriptor`.
- **Safe Rust Trait (`AetherGameplayPlugin: Send + 'static`):**
  - Metadata: `name()`, `version()`, `author()`.
  - Lifecycle: `on_start(&mut self, ctx: &mut PluginContext<'_>)`, `on_update(&mut self, ctx: &mut PluginContext<'_>, dt: f32)`.
  - Stateful Reload: `serialize_state(&self) -> Vec<u8>` and `deserialize_state(&mut self, bytes: &[u8])`.
- **`PluginContext` Safe Methods:** `log_info`, `log_warn`, `log_error`, `get_position`, `set_position`, `translate`, `rotate_euler_deg`, `set_scale`, `emit_signal_f32`, `is_key_down`, `elapsed_time`.
- **Panic-Safe Export Macro:** `export_aether_plugin!(MyPlugin)` wraps FFI entry points with panic catching (`format_panic_payload`) so a plugin panic never unwinds across the C ABI boundary.

### Minimal Plugin Example (`examples/gameplay-plugin/src/lib.rs`)

```rust
use aether_plugin::{export_aether_plugin, AetherGameplayPlugin, AetherVec3, PluginContext};

#[derive(Default)]
pub struct MyPlugin {
    pub tick_count: u64,
    pub phase: f32,
}

impl AetherGameplayPlugin for MyPlugin {
    fn name(&self) -> &str { "My Gameplay Plugin" }
    fn version(&self) -> &str { env!("CARGO_PKG_VERSION") }
    fn author(&self) -> &str { "Studio Team" }

    fn on_update(&mut self, ctx: &mut PluginContext<'_>, dt: f32) {
        self.tick_count = self.tick_count.saturating_add(1);
        self.phase += dt * 1.5;
        ctx.set_position(AetherVec3::new(self.phase.cos() * 2.5, 1.5, self.phase.sin() * 2.5).into());
    }

    fn serialize_state(&self) -> Vec<u8> { /* encode fields with magic header */ Vec::new() }
    fn deserialize_state(&mut self, _bytes: &[u8]) { /* validate header & finite floats */ }
}

export_aether_plugin!(MyPlugin);
```

### Copy-on-Load `PluginHost` (`src/host.rs`)

- Uses `libloading 0.8` to copy each `.so` / `.dylib` / `.dll` before loading so Cargo can overwrite the original file during live rebuilds without file-locking crashes on Windows or symbol collisions on Linux/macOS.
- Watches mtime/size changes, emits `PluginReloadEvent`, tracks `PluginId` / `PluginInfo` / `PluginStatus`, and exposes `rebuild_plugin_crate(workspace_root, package_name)`.
- Attach in scenes via `NativePluginRef`, or pass `--plugin <path>` (repeatable) to `aether-runtime`:

```bash
# Build the sample orbital plugin
cargo build -p aether-demo-plugin

# Run standalone runtime with the plugin loaded
cargo run --release -p aether-runtime -- \
  --scene examples/showcase/assets/scenes/demo_world.aether.ron \
  --plugin target/debug/libaether_demo_plugin.so
```

---

## 4. `wasmtime 52` WASM Script Sandbox (`crates/aether-wasm`)

Execute scripts compiled from **Rust, C/C++, Zig, AssemblyScript, or raw WAT text** inside a hardened `wasmtime 52.0.1` sandbox (Cranelift backend):

### Security & Resource Limits (`WasmSandboxConfig`)

| Limit Field | Default | Protection |
| :--- | :--- | :--- |
| `fuel_per_call` | `500_000` | Traps infinite loops with `WasmError::FuelExhausted` |
| `max_memory_bytes` | `16 MiB` (`16 * 1024 * 1024`) | Traps runaway allocation with `WasmError::MemoryLimitExceeded` |
| `max_table_elements` | `10_000` | Caps indirect call table growth |
| `max_instances` | `64` | Caps cached guest module instances |

Additional hardening:

- Supports both binary `.wasm` (`\0asm` magic) and `.wat` text modules (`WasmModuleFormat::BinaryWasm` / `WatText`).
- String reads use `read_guest_str` with checked arithmetic, negative-pointer rejection, UTF-8 validation, and `MAX_GUEST_STRING_LEN = 4096`.
- Live telemetry recorded per module via `WasmModuleTelemetry` (`revision`, `memory_bytes`, `last_fuel_used`, `fuel_budget`, `total_calls`, `total_traps`, `last_error`).
- Attach to entities via `WasmScriptRef` (`examples/showcase/assets/scripts/orbital_beacon.wat`).

### Exact 16 `"aether"` Host Imports

Registered in `crates/aether-wasm/src/lib.rs`:

| # | Import Name | Signature | Behavior |
| :---: | :--- | :--- | :--- |
| 1 | `delta_time` | `() -> f32` | Current frame/step delta time (seconds) |
| 2 | `elapsed_time` | `() -> f32` | Total elapsed simulation time (seconds) |
| 3 | `get_pos_x` | `() -> f32` | Entity local/world X position |
| 4 | `get_pos_y` | `() -> f32` | Entity local/world Y position |
| 5 | `get_pos_z` | `() -> f32` | Entity local/world Z position |
| 6 | `set_position` | `(x: f32, y: f32, z: f32)` | Queue `SceneCmd::SetPosition` |
| 7 | `translate` | `(dx: f32, dy: f32, dz: f32)` | Queue `SceneCmd::Translate` |
| 8 | `rotate_euler` | `(dx: f32, dy: f32, dz: f32)` | Queue `SceneCmd::RotateEuler` (degrees) |
| 9 | `set_scale` | `(x: f32, y: f32, z: f32)` | Queue `SceneCmd::SetScale` |
| 10 | `apply_impulse_3d` | `(x: f32, y: f32, z: f32)` | Queue 3D physics impulse |
| 11 | `apply_impulse_2d` | `(x: f32, y: f32)` | Queue 2D physics impulse |
| 12 | `is_key_down` | `(ptr: i32, len: i32) -> i32` | Query keyboard snapshot (`1` if held, `0` otherwise) |
| 13 | `emit_signal_f32` | `(ptr: i32, len: i32, value: f32)` | Emit named float signal on `SignalBus` |
| 14 | `log_info` | `(ptr: i32, len: i32)` | Append info message to engine console |
| 15 | `log_warn` | `(ptr: i32, len: i32)` | Append warning message to engine console |
| 16 | `log_error` | `(ptr: i32, len: i32)` | Append error message to engine console |

> **Demo Modules:** `demo_orbital_beacon_wat()` demonstrates live orbital motion via host imports, while `demo_infinite_loop_wat()` lets you test fuel-guard trapping safely inside Studio.
