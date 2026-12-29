//! Multi-language WASM script sandbox powered by wasmtime.

mod demo;

pub use demo::{demo_infinite_loop_wat, demo_orbital_beacon_wat};

use aether_scripting::{SceneCmd, ScriptHost, ScriptValue};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use thiserror::Error;
use uuid::Uuid;
use wasmtime::{
    Caller, Config, Engine, Instance, Linker, Memory, Module, ResourceLimiter, Store, StoreLimits,
    StoreLimitsBuilder, Trap,
};

const MAX_GUEST_STRING_LEN: usize = 4096;
const WASM_BINARY_MAGIC: &[u8; 4] = b"\0asm";

const SNAPSHOT_KEYS: &[&str] = &[
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s",
    "t", "u", "v", "w", "x", "y", "z", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "space",
    "enter", "return", "escape", "esc", "tab", "backspace", "delete", "lshift", "rshift", "shift",
    "lctrl", "rctrl", "ctrl", "lalt", "ralt", "alt", "up", "down", "left", "right", "arrowup",
    "arrowdown", "arrowleft", "arrowright", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9",
    "f10", "f11", "f12",
];

/// Resource and execution limits applied to every sandboxed WASM script instance.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmSandboxConfig {
    pub fuel_per_call: u64,
    pub max_memory_bytes: usize,
    pub max_table_elements: u32,
    pub max_instances: usize,
}

impl Default for WasmSandboxConfig {
    fn default() -> Self {
        Self {
            fuel_per_call: 500_000,
            max_memory_bytes: 16 * 1024 * 1024,
            max_table_elements: 10_000,
            max_instances: 64,
        }
    }
}

/// Errors produced by compiling, instantiating, or executing sandboxed WASM scripts.
#[derive(Debug, Error)]
pub enum WasmError {
    #[error("WASM compile error: {0}")]
    Compile(String),
    #[error("WASM instantiate error: {0}")]
    Instantiate(String),
    #[error("WASM runtime error: {0}")]
    Runtime(String),
    #[error("WASM module '{key}' exhausted fuel budget ({budget})")]
    FuelExhausted { key: String, budget: u64 },
    #[error("WASM module '{key}' exceeded memory limit ({limit_bytes} bytes)")]
    MemoryLimitExceeded { key: String, limit_bytes: usize },
    #[error("WASM module '{0}' not found")]
    ModuleNotFound(String),
    #[error("WASM I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Detected source encoding of a loaded WASM module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WasmModuleFormat {
    BinaryWasm,
    WatText,
}

/// Per-module execution and resource telemetry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmModuleTelemetry {
    pub key: String,
    pub format: WasmModuleFormat,
    pub revision: u32,
    pub memory_bytes: usize,
    pub last_fuel_used: u64,
    pub fuel_budget: u64,
    pub total_calls: u64,
    pub total_traps: u64,
    pub last_error: Option<String>,
}

struct SandboxLimits {
    inner: StoreLimits,
    max_memory_bytes: usize,
    memory_limit_hit: bool,
}

impl SandboxLimits {
    fn new(config: &WasmSandboxConfig) -> Self {
        let inner = StoreLimitsBuilder::new()
            .memory_size(config.max_memory_bytes)
            .table_elements(config.max_table_elements as usize)
            // Keep at least 1 so Wasmtime can instantiate inside a per-entity Store;
            // the runtime-level cache enforces config.max_instances across entities.
            .instances(config.max_instances.max(1))
            .trap_on_grow_failure(true)
            .build();
        Self {
            inner,
            max_memory_bytes: config.max_memory_bytes,
            memory_limit_hit: false,
        }
    }
}

impl ResourceLimiter for SandboxLimits {
    fn memory_growing(
        &mut self,
        current: usize,
        desired: usize,
        maximum: Option<usize>,
    ) -> wasmtime::Result<bool> {
        if desired > self.max_memory_bytes {
            self.memory_limit_hit = true;
        }
        self.inner.memory_growing(current, desired, maximum)
    }

    fn memory_grow_failed(&mut self, error: wasmtime::Error) -> wasmtime::Result<()> {
        self.inner.memory_grow_failed(error)
    }

    fn table_growing(
        &mut self,
        current: usize,
        desired: usize,
        maximum: Option<usize>,
    ) -> wasmtime::Result<bool> {
        self.inner.table_growing(current, desired, maximum)
    }

    fn table_grow_failed(&mut self, error: wasmtime::Error) -> wasmtime::Result<()> {
        self.inner.table_grow_failed(error)
    }

    fn instances(&self) -> usize {
        self.inner.instances()
    }

    fn tables(&self) -> usize {
        self.inner.tables()
    }

    fn memories(&self) -> usize {
        self.inner.memories()
    }
}

struct HostState {
    limits: SandboxLimits,
    dt: f32,
    elapsed: f32,
    pos: Vec3,
    keys_down: HashSet<String>,
    cmds: Vec<SceneCmd>,
}

impl HostState {
    fn new(config: &WasmSandboxConfig) -> Self {
        Self {
            limits: SandboxLimits::new(config),
            dt: 0.0,
            elapsed: 0.0,
            pos: Vec3::ZERO,
            keys_down: HashSet::new(),
            cmds: Vec::new(),
        }
    }

    fn prepare_call(&mut self, host: &dyn ScriptHost, dt_override: Option<f32>) {
        self.limits.memory_limit_hit = false;
        self.dt = dt_override.unwrap_or_else(|| host.delta_time());
        self.elapsed = host.elapsed_time();
        self.pos = host.get_position();
        self.keys_down.clear();
        for &key in SNAPSHOT_KEYS {
            if host.is_key_down(key) || host.is_key_down(&key.to_ascii_uppercase()) {
                self.keys_down.insert(key.to_string());
            }
        }
        self.cmds.clear();
    }

    fn apply_cmds(&mut self, host: &mut dyn ScriptHost) {
        for cmd in self.cmds.drain(..) {
            match cmd {
                SceneCmd::SetPosition(p) => host.set_position(p),
                SceneCmd::Translate(d) => host.translate(d),
                SceneCmd::RotateY(deg) => host.rotate_euler_deg(Vec3::new(0.0, deg, 0.0)),
                SceneCmd::RotateEuler(deg) => host.rotate_euler_deg(deg),
                SceneCmd::SetScale(s) => host.set_scale(s),
                SceneCmd::ApplyImpulse3D(imp) => host.apply_impulse_3d(imp),
                SceneCmd::ApplyImpulse2D(imp) => host.apply_impulse_2d(imp),
                SceneCmd::EmitSignal { name, value } => host.emit_signal(&name, value),
                SceneCmd::LogInfo(msg) => host.log_info(&msg),
                SceneCmd::LogWarn(msg) => host.log_warn(&msg),
                SceneCmd::LogError(msg) => host.log_error(&msg),
            }
        }
    }
}

fn read_guest_str(caller: &mut Caller<'_, HostState>, ptr: i32, len: i32) -> Option<String> {
    if ptr < 0 || len < 0 {
        tracing::warn!(
            target: "aether_wasm",
            ptr,
            len,
            "rejected negative guest string pointer or length"
        );
        return None;
    }
    let start = usize::try_from(ptr).ok()?;
    let length = usize::try_from(len).ok()?;
    if length > MAX_GUEST_STRING_LEN {
        tracing::warn!(
            target: "aether_wasm",
            length,
            max = MAX_GUEST_STRING_LEN,
            "rejected oversized guest string"
        );
        return None;
    }
    let end = start.checked_add(length)?;
    let memory = caller
        .get_export("memory")
        .and_then(|ext| ext.into_memory())?;
    let data = memory.data(&caller);
    let bytes = data.get(start..end)?;
    std::str::from_utf8(bytes).ok().map(str::to_owned)
}

fn register_host_imports(linker: &mut Linker<HostState>) -> Result<(), WasmError> {
    let map_err = |err: wasmtime::Error| WasmError::Runtime(err.to_string());

    linker
        .func_wrap("aether", "delta_time", |caller: Caller<'_, HostState>| {
            caller.data().dt
        })
        .map_err(map_err)?;

    linker
        .func_wrap("aether", "elapsed_time", |caller: Caller<'_, HostState>| {
            caller.data().elapsed
        })
        .map_err(map_err)?;

    linker
        .func_wrap("aether", "get_pos_x", |caller: Caller<'_, HostState>| {
            caller.data().pos.x
        })
        .map_err(map_err)?;

    linker
        .func_wrap("aether", "get_pos_y", |caller: Caller<'_, HostState>| {
            caller.data().pos.y
        })
        .map_err(map_err)?;

    linker
        .func_wrap("aether", "get_pos_z", |caller: Caller<'_, HostState>| {
            caller.data().pos.z
        })
        .map_err(map_err)?;

    linker
        .func_wrap(
            "aether",
            "set_position",
            |mut caller: Caller<'_, HostState>, x: f32, y: f32, z: f32| {
                let pos = Vec3::new(x, y, z);
                let state = caller.data_mut();
                state.pos = pos;
                state.cmds.push(SceneCmd::SetPosition(pos));
            },
        )
        .map_err(map_err)?;

    linker
        .func_wrap(
            "aether",
            "translate",
            |mut caller: Caller<'_, HostState>, dx: f32, dy: f32, dz: f32| {
                let delta = Vec3::new(dx, dy, dz);
                let state = caller.data_mut();
                state.pos += delta;
                state.cmds.push(SceneCmd::Translate(delta));
            },
        )
        .map_err(map_err)?;

    linker
        .func_wrap(
            "aether",
            "rotate_euler",
            |mut caller: Caller<'_, HostState>, dx: f32, dy: f32, dz: f32| {
                caller
                    .data_mut()
                    .cmds
                    .push(SceneCmd::RotateEuler(Vec3::new(dx, dy, dz)));
            },
        )
        .map_err(map_err)?;

    linker
        .func_wrap(
            "aether",
            "set_scale",
            |mut caller: Caller<'_, HostState>, x: f32, y: f32, z: f32| {
                caller
                    .data_mut()
                    .cmds
                    .push(SceneCmd::SetScale(Vec3::new(x, y, z)));
            },
        )
        .map_err(map_err)?;

    linker
        .func_wrap(
            "aether",
            "apply_impulse_3d",
            |mut caller: Caller<'_, HostState>, x: f32, y: f32, z: f32| {
                caller
                    .data_mut()
                    .cmds
                    .push(SceneCmd::ApplyImpulse3D(Vec3::new(x, y, z)));
            },
        )
        .map_err(map_err)?;

    linker
        .func_wrap(
            "aether",
            "apply_impulse_2d",
            |mut caller: Caller<'_, HostState>, x: f32, y: f32| {
                caller
                    .data_mut()
                    .cmds
                    .push(SceneCmd::ApplyImpulse2D(Vec2::new(x, y)));
            },
        )
        .map_err(map_err)?;

    linker
        .func_wrap(
            "aether",
            "is_key_down",
            |mut caller: Caller<'_, HostState>, ptr: i32, len: i32| -> i32 {
                let Some(key) = read_guest_str(&mut caller, ptr, len) else {
                    return 0;
                };
                let lower = key.to_ascii_lowercase();
                i32::from(caller.data().keys_down.contains(&lower))
            },
        )
        .map_err(map_err)?;

    linker
        .func_wrap(
            "aether",
            "emit_signal_f32",
            |mut caller: Caller<'_, HostState>, ptr: i32, len: i32, value: f32| {
                let Some(name) = read_guest_str(&mut caller, ptr, len) else {
                    return;
                };
                caller.data_mut().cmds.push(SceneCmd::EmitSignal {
                    name,
                    value: ScriptValue::Float(value),
                });
            },
        )
        .map_err(map_err)?;

    linker
        .func_wrap(
            "aether",
            "log_info",
            |mut caller: Caller<'_, HostState>, ptr: i32, len: i32| {
                let Some(msg) = read_guest_str(&mut caller, ptr, len) else {
                    return;
                };
                caller.data_mut().cmds.push(SceneCmd::LogInfo(msg));
            },
        )
        .map_err(map_err)?;

    linker
        .func_wrap(
            "aether",
            "log_warn",
            |mut caller: Caller<'_, HostState>, ptr: i32, len: i32| {
                let Some(msg) = read_guest_str(&mut caller, ptr, len) else {
                    return;
                };
                caller.data_mut().cmds.push(SceneCmd::LogWarn(msg));
            },
        )
        .map_err(map_err)?;

    linker
        .func_wrap(
            "aether",
            "log_error",
            |mut caller: Caller<'_, HostState>, ptr: i32, len: i32| {
                let Some(msg) = read_guest_str(&mut caller, ptr, len) else {
                    return;
                };
                caller.data_mut().cmds.push(SceneCmd::LogError(msg));
            },
        )
        .map_err(map_err)?;

    Ok(())
}

struct LoadedModule {
    module: Module,
    telemetry: WasmModuleTelemetry,
}

struct EntityInstance {
    store: Store<HostState>,
    instance: Instance,
    memory: Option<Memory>,
}

impl EntityInstance {
    fn memory_bytes(&self) -> usize {
        self.memory
            .as_ref()
            .map(|mem| mem.data_size(&self.store))
            .unwrap_or(0)
    }
}

/// Sandboxed, hot-reloadable WebAssembly script runtime powered by Wasmtime.
pub struct WasmScriptRuntime {
    config: WasmSandboxConfig,
    engine: Engine,
    linker: Linker<HostState>,
    modules: BTreeMap<String, LoadedModule>,
    instances: HashMap<(Uuid, String), EntityInstance>,
}

impl Default for WasmScriptRuntime {
    fn default() -> Self {
        Self::new(WasmSandboxConfig::default()).expect("failed to initialize WASM script runtime")
    }
}

impl WasmScriptRuntime {
    pub fn new(config: WasmSandboxConfig) -> Result<Self, WasmError> {
        let mut engine_cfg = Config::new();
        engine_cfg.consume_fuel(true);
        let engine = Engine::new(&engine_cfg).map_err(|err| WasmError::Compile(err.to_string()))?;
        let mut linker = Linker::new(&engine);
        register_host_imports(&mut linker)?;

        Ok(Self {
            config,
            engine,
            linker,
            modules: BTreeMap::new(),
            instances: HashMap::new(),
        })
    }

    pub fn load_bytes(&mut self, key: impl Into<String>, bytes: &[u8]) -> Result<(), WasmError> {
        let key = key.into();
        let format = if bytes.starts_with(WASM_BINARY_MAGIC) {
            WasmModuleFormat::BinaryWasm
        } else {
            WasmModuleFormat::WatText
        };

        let module = match Module::new(&self.engine, bytes) {
            Ok(module) => module,
            Err(err) => {
                let message = err.to_string();
                if let Some(existing) = self.modules.get_mut(&key) {
                    existing.telemetry.last_error = Some(message.clone());
                }
                return Err(WasmError::Compile(message));
            }
        };

        self.instances.retain(|(_, k), _| k != &key);

        if let Some(existing) = self.modules.get_mut(&key) {
            existing.module = module;
            existing.telemetry.format = format;
            existing.telemetry.revision = existing.telemetry.revision.saturating_add(1);
            existing.telemetry.memory_bytes = 0;
            existing.telemetry.last_fuel_used = 0;
            existing.telemetry.fuel_budget = self.config.fuel_per_call;
            existing.telemetry.last_error = None;
        } else {
            self.modules.insert(
                key.clone(),
                LoadedModule {
                    module,
                    telemetry: WasmModuleTelemetry {
                        key,
                        format,
                        revision: 1,
                        memory_bytes: 0,
                        last_fuel_used: 0,
                        fuel_budget: self.config.fuel_per_call,
                        total_calls: 0,
                        total_traps: 0,
                        last_error: None,
                    },
                },
            );
        }

        Ok(())
    }

    pub fn load_file(&mut self, key: impl Into<String>, path: &Path) -> Result<(), WasmError> {
        let bytes = fs::read(path)?;
        self.load_bytes(key, &bytes)
    }

    pub fn has_module(&self, key: &str) -> bool {
        self.modules.contains_key(key)
    }

    pub fn remove_module(&mut self, key: &str) {
        self.modules.remove(key);
        self.instances.retain(|(_, k), _| k != key);
    }

    pub fn run_on_start(
        &mut self,
        entity_key: Uuid,
        script_key: &str,
        host: &mut dyn ScriptHost,
    ) -> Result<u64, WasmError> {
        let fuel_budget = self.config.fuel_per_call;
        self.ensure_instance(entity_key, script_key, fuel_budget)?;

        let instance_key = (entity_key, script_key.to_string());
        let entity = self
            .instances
            .get_mut(&instance_key)
            .expect("instance was just ensured");

        let Ok(func) = entity
            .instance
            .get_typed_func::<(), ()>(&mut entity.store, "on_start")
        else {
            if entity
                .instance
                .get_export(&mut entity.store, "on_start")
                .is_none()
            {
                let mem_bytes = entity.memory_bytes();
                if let Some(loaded) = self.modules.get_mut(script_key) {
                    loaded.telemetry.memory_bytes = mem_bytes;
                }
                return Ok(0);
            }
            let err = WasmError::Runtime(format!(
                "module '{script_key}' export 'on_start' must have signature () -> ()"
            ));
            let mem_bytes = entity.memory_bytes();
            self.record_trap(script_key, mem_bytes, 0, &err);
            return Err(err);
        };

        entity.store.data_mut().prepare_call(host, None);
        if let Err(err) = entity.store.set_fuel(fuel_budget) {
            let wasm_err = WasmError::Runtime(err.to_string());
            let mem_bytes = entity.memory_bytes();
            self.record_trap(script_key, mem_bytes, 0, &wasm_err);
            return Err(wasm_err);
        }

        let result = func.call(&mut entity.store, ());
        let fuel_used = fuel_budget.saturating_sub(entity.store.get_fuel().unwrap_or(0));
        let memory_hit = entity.store.data().limits.memory_limit_hit;
        let mem_bytes = entity.memory_bytes();

        match result {
            Ok(()) => {
                entity.store.data_mut().apply_cmds(host);
                self.record_success(script_key, mem_bytes, fuel_used);
                Ok(fuel_used)
            }
            Err(err) => {
                entity.store.data_mut().cmds.clear();
                let wasm_err = classify_exec_error(
                    err,
                    script_key,
                    fuel_budget,
                    self.config.max_memory_bytes,
                    memory_hit,
                    false,
                );
                self.record_trap(script_key, mem_bytes, fuel_used, &wasm_err);
                Err(wasm_err)
            }
        }
    }

    pub fn run_on_update(
        &mut self,
        entity_key: Uuid,
        script_key: &str,
        dt: f32,
        host: &mut dyn ScriptHost,
    ) -> Result<u64, WasmError> {
        self.run_on_update_with_fuel(entity_key, script_key, dt, self.config.fuel_per_call, host)
    }

    pub fn run_on_update_with_fuel(
        &mut self,
        entity_key: Uuid,
        script_key: &str,
        dt: f32,
        fuel_budget: u64,
        host: &mut dyn ScriptHost,
    ) -> Result<u64, WasmError> {
        self.ensure_instance(entity_key, script_key, fuel_budget)?;

        let instance_key = (entity_key, script_key.to_string());
        let entity = self
            .instances
            .get_mut(&instance_key)
            .expect("instance was just ensured");

        let func_f32 = entity
            .instance
            .get_typed_func::<f32, ()>(&mut entity.store, "on_update")
            .ok();
        let func_unit = if func_f32.is_none() {
            entity
                .instance
                .get_typed_func::<(), ()>(&mut entity.store, "on_update")
                .ok()
        } else {
            None
        };

        if func_f32.is_none() && func_unit.is_none() {
            if entity
                .instance
                .get_export(&mut entity.store, "on_update")
                .is_none()
            {
                let mem_bytes = entity.memory_bytes();
                if let Some(loaded) = self.modules.get_mut(script_key) {
                    loaded.telemetry.memory_bytes = mem_bytes;
                }
                return Ok(0);
            }
            let err = WasmError::Runtime(format!(
                "module '{script_key}' export 'on_update' must have signature (f32) -> () or () -> ()"
            ));
            let mem_bytes = entity.memory_bytes();
            self.record_trap(script_key, mem_bytes, 0, &err);
            return Err(err);
        }

        entity.store.data_mut().prepare_call(host, Some(dt));
        if let Err(err) = entity.store.set_fuel(fuel_budget) {
            let wasm_err = WasmError::Runtime(err.to_string());
            let mem_bytes = entity.memory_bytes();
            self.record_trap(script_key, mem_bytes, 0, &wasm_err);
            return Err(wasm_err);
        }

        let result = if let Some(func) = func_f32 {
            func.call(&mut entity.store, dt)
        } else {
            func_unit
                .expect("checked above")
                .call(&mut entity.store, ())
        };

        let fuel_used = fuel_budget.saturating_sub(entity.store.get_fuel().unwrap_or(0));
        let memory_hit = entity.store.data().limits.memory_limit_hit;
        let mem_bytes = entity.memory_bytes();

        match result {
            Ok(()) => {
                entity.store.data_mut().apply_cmds(host);
                self.record_success(script_key, mem_bytes, fuel_used);
                Ok(fuel_used)
            }
            Err(err) => {
                entity.store.data_mut().cmds.clear();
                let wasm_err = classify_exec_error(
                    err,
                    script_key,
                    fuel_budget,
                    self.config.max_memory_bytes,
                    memory_hit,
                    false,
                );
                self.record_trap(script_key, mem_bytes, fuel_used, &wasm_err);
                Err(wasm_err)
            }
        }
    }

    pub fn set_fuel_budget(&mut self, fuel: u64) {
        self.config.fuel_per_call = fuel;
        for loaded in self.modules.values_mut() {
            loaded.telemetry.fuel_budget = fuel;
        }
    }

    pub fn fuel_budget(&self) -> u64 {
        self.config.fuel_per_call
    }

    pub fn telemetry(&self) -> Vec<WasmModuleTelemetry> {
        self.modules
            .values()
            .map(|loaded| loaded.telemetry.clone())
            .collect()
    }

    pub fn module_telemetry(&self, key: &str) -> Option<&WasmModuleTelemetry> {
        self.modules.get(key).map(|loaded| &loaded.telemetry)
    }

    pub fn module_count(&self) -> usize {
        self.modules.len()
    }

    pub fn clear_instances(&mut self) {
        self.instances.clear();
    }

    fn ensure_instance(
        &mut self,
        entity_key: Uuid,
        script_key: &str,
        fuel_budget: u64,
    ) -> Result<(), WasmError> {
        let instance_key = (entity_key, script_key.to_string());
        if self.instances.contains_key(&instance_key) {
            return Ok(());
        }

        let module = self
            .modules
            .get(script_key)
            .map(|loaded| loaded.module.clone())
            .ok_or_else(|| WasmError::ModuleNotFound(script_key.to_string()))?;

        if self.instances.len() >= self.config.max_instances {
            let err = WasmError::Instantiate(format!(
                "maximum WASM instance limit ({}) reached",
                self.config.max_instances
            ));
            self.record_trap(script_key, 0, 0, &err);
            return Err(err);
        }

        let mut store = Store::new(&self.engine, HostState::new(&self.config));
        store.limiter(|state| &mut state.limits);
        store
            .set_fuel(fuel_budget)
            .map_err(|err| WasmError::Instantiate(err.to_string()))?;

        let instance = match self.linker.instantiate(&mut store, &module) {
            Ok(instance) => instance,
            Err(err) => {
                let fuel_used = fuel_budget.saturating_sub(store.get_fuel().unwrap_or(0));
                let memory_hit = store.data().limits.memory_limit_hit;
                let wasm_err = classify_exec_error(
                    err,
                    script_key,
                    fuel_budget,
                    self.config.max_memory_bytes,
                    memory_hit,
                    true,
                );
                self.record_trap(script_key, 0, fuel_used, &wasm_err);
                return Err(wasm_err);
            }
        };

        let memory = instance.get_memory(&mut store, "memory");
        let entity = EntityInstance {
            store,
            instance,
            memory,
        };
        let mem_bytes = entity.memory_bytes();
        if let Some(loaded) = self.modules.get_mut(script_key) {
            loaded.telemetry.memory_bytes = mem_bytes;
        }
        self.instances.insert(instance_key, entity);
        Ok(())
    }

    fn record_success(&mut self, script_key: &str, memory_bytes: usize, fuel_used: u64) {
        if let Some(loaded) = self.modules.get_mut(script_key) {
            loaded.telemetry.memory_bytes = memory_bytes;
            loaded.telemetry.last_fuel_used = fuel_used;
            loaded.telemetry.total_calls = loaded.telemetry.total_calls.saturating_add(1);
            loaded.telemetry.last_error = None;
        }
    }

    fn record_trap(
        &mut self,
        script_key: &str,
        memory_bytes: usize,
        fuel_used: u64,
        err: &WasmError,
    ) {
        let msg = err.to_string();
        tracing::warn!(target: "aether_wasm", module = %script_key, "{msg}");
        if let Some(loaded) = self.modules.get_mut(script_key) {
            loaded.telemetry.memory_bytes = memory_bytes;
            loaded.telemetry.last_fuel_used = fuel_used;
            loaded.telemetry.total_calls = loaded.telemetry.total_calls.saturating_add(1);
            loaded.telemetry.total_traps = loaded.telemetry.total_traps.saturating_add(1);
            loaded.telemetry.last_error = Some(msg);
        }
    }
}

fn classify_exec_error(
    err: wasmtime::Error,
    script_key: &str,
    fuel_budget: u64,
    max_memory_bytes: usize,
    memory_limit_hit: bool,
    is_instantiate: bool,
) -> WasmError {
    if err.downcast_ref::<Trap>() == Some(&Trap::OutOfFuel) {
        return WasmError::FuelExhausted {
            key: script_key.to_string(),
            budget: fuel_budget,
        };
    }

    if memory_limit_hit {
        return WasmError::MemoryLimitExceeded {
            key: script_key.to_string(),
            limit_bytes: max_memory_bytes,
        };
    }

    let message = err.to_string();
    if is_instantiate {
        let lower = message.to_ascii_lowercase();
        if lower.contains("memory") && (lower.contains("limit") || lower.contains("exceed")) {
            return WasmError::MemoryLimitExceeded {
                key: script_key.to_string(),
                limit_bytes: max_memory_bytes,
            };
        }
        WasmError::Instantiate(message)
    } else {
        WasmError::Runtime(message)
    }
}
