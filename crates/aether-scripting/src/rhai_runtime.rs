use crate::host::{ScriptHost, ScriptValue};
use glam::{Vec2, Vec3};
use parking_lot::Mutex;
use rhai::{Dynamic, Engine, Scope, AST};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use uuid::Uuid;

/// Compile or runtime error produced by [`RhaiScriptRuntime`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptDiagnostic {
    pub key: String,
    pub message: String,
}

/// Deferred command recorded by a Rhai script and applied to `&mut dyn ScriptHost`.
#[derive(Clone, Debug, PartialEq)]
pub enum SceneCmd {
    SetPosition(Vec3),
    Translate(Vec3),
    RotateY(f32),
    RotateEuler(Vec3),
    SetScale(Vec3),
    ApplyImpulse3D(Vec3),
    ApplyImpulse2D(Vec2),
    EmitSignal { name: String, value: ScriptValue },
    LogInfo(String),
    LogWarn(String),
    LogError(String),
}

#[derive(Debug)]
struct ScriptCtxState {
    entity_id: Uuid,
    pos: Vec3,
    rot_deg: Vec3,
    scale: Vec3,
    elapsed: f32,
    dt: f32,
    keys_down: HashSet<String>,
    cmds: Vec<SceneCmd>,
}

/// Snapshot + command-recording context passed to Rhai `on_start(ctx)` and `on_update(ctx, dt)`.
#[derive(Clone, Debug)]
pub struct ScriptCtx {
    state: Arc<Mutex<ScriptCtxState>>,
}

const SNAPSHOT_KEYS: &[&str] = &[
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s",
    "t", "u", "v", "w", "x", "y", "z", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "space",
    "enter", "return", "escape", "esc", "tab", "backspace", "delete", "lshift", "rshift", "shift",
    "lctrl", "rctrl", "ctrl", "lalt", "ralt", "alt", "up", "down", "left", "right", "arrowup",
    "arrowdown", "arrowleft", "arrowright", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9",
    "f10", "f11", "f12",
];

impl ScriptCtx {
    pub fn from_host(host: &dyn ScriptHost) -> Self {
        let mut keys_down = HashSet::new();
        for &key in SNAPSHOT_KEYS {
            if host.is_key_down(key) || host.is_key_down(&key.to_ascii_uppercase()) {
                keys_down.insert(key.to_string());
            }
        }
        Self {
            state: Arc::new(Mutex::new(ScriptCtxState {
                entity_id: host.entity_id(),
                pos: host.get_position(),
                rot_deg: host.get_rotation_euler_deg(),
                scale: host.get_scale(),
                elapsed: host.elapsed_time(),
                dt: host.delta_time(),
                keys_down,
                cmds: Vec::new(),
            })),
        }
    }

    pub fn take_cmds(&self) -> Vec<SceneCmd> {
        let mut state = self.state.lock();
        std::mem::take(&mut state.cmds)
    }

    pub fn apply_to(&self, host: &mut dyn ScriptHost) {
        for cmd in self.take_cmds() {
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

fn dyn_to_f32(v: Dynamic) -> f32 {
    if let Ok(f) = v.as_float() {
        f as f32
    } else if let Ok(i) = v.as_int() {
        i as f32
    } else {
        0.0
    }
}

fn dyn_to_f64(v: Dynamic) -> f64 {
    if let Ok(f) = v.as_float() {
        f
    } else if let Ok(i) = v.as_int() {
        i as f64
    } else {
        0.0
    }
}

fn dyn_to_script_value(v: Dynamic) -> ScriptValue {
    if v.is_unit() {
        ScriptValue::None
    } else if let Ok(b) = v.as_bool() {
        ScriptValue::Bool(b)
    } else if let Ok(i) = v.as_int() {
        ScriptValue::Int(i)
    } else if let Ok(f) = v.as_float() {
        ScriptValue::Float(f as f32)
    } else if let Some(v2) = v.clone().try_cast::<Vec2>() {
        ScriptValue::Vec2(v2)
    } else if let Some(v3) = v.clone().try_cast::<Vec3>() {
        ScriptValue::Vec3(v3)
    } else if let Ok(s) = v.into_immutable_string() {
        ScriptValue::String(s.to_string())
    } else {
        ScriptValue::None
    }
}

fn dyn_to_msg(v: Dynamic) -> String {
    if let Ok(s) = v.clone().into_immutable_string() {
        s.to_string()
    } else if let Some(v3) = v.clone().try_cast::<Vec3>() {
        format!("({}, {}, {})", v3.x, v3.y, v3.z)
    } else if let Some(v2) = v.clone().try_cast::<Vec2>() {
        format!("({}, {})", v2.x, v2.y)
    } else {
        v.to_string()
    }
}

/// Sandboxed, hot-reloadable Rhai scripting runtime with cached compiled ASTs.
pub struct RhaiScriptRuntime {
    engine: Engine,
    scripts: HashMap<String, AST>,
    diagnostics: Vec<ScriptDiagnostic>,
}

impl Default for RhaiScriptRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl RhaiScriptRuntime {
    pub fn new() -> Self {
        let mut engine = Engine::new();

        // Sandboxing limits so runaway scripts cannot hang the editor or game loop.
        engine.set_max_operations(50_000);
        engine.set_max_expr_depths(64, 32);
        engine.set_max_call_levels(32);
        engine.set_max_string_size(64 * 1024);
        engine.set_max_array_size(4096);
        engine.set_max_map_size(1024);

        // Register Vec2
        engine
            .register_type_with_name::<Vec2>("Vec2")
            .register_fn("vec2", |x: Dynamic, y: Dynamic| {
                Vec2::new(dyn_to_f32(x), dyn_to_f32(y))
            })
            .register_get_set(
                "x",
                |v: &mut Vec2| v.x as f64,
                |v: &mut Vec2, val: f64| v.x = val as f32,
            )
            .register_get_set(
                "y",
                |v: &mut Vec2| v.y as f64,
                |v: &mut Vec2, val: f64| v.y = val as f32,
            )
            .register_fn("len", |v: Vec2| v.length() as f64)
            .register_fn("normalize", |v: Vec2| v.normalize_or_zero())
            .register_fn("+", |a: Vec2, b: Vec2| a + b)
            .register_fn("-", |a: Vec2, b: Vec2| a - b)
            .register_fn("*", |a: Vec2, s: Dynamic| a * dyn_to_f32(s));

        // Register Vec3
        engine
            .register_type_with_name::<Vec3>("Vec3")
            .register_fn("vec3", |x: Dynamic, y: Dynamic, z: Dynamic| {
                Vec3::new(dyn_to_f32(x), dyn_to_f32(y), dyn_to_f32(z))
            })
            .register_get_set(
                "x",
                |v: &mut Vec3| v.x as f64,
                |v: &mut Vec3, val: f64| v.x = val as f32,
            )
            .register_get_set(
                "y",
                |v: &mut Vec3| v.y as f64,
                |v: &mut Vec3, val: f64| v.y = val as f32,
            )
            .register_get_set(
                "z",
                |v: &mut Vec3| v.z as f64,
                |v: &mut Vec3, val: f64| v.z = val as f32,
            )
            .register_fn("len", |v: Vec3| v.length() as f64)
            .register_fn("normalize", |v: Vec3| v.normalize_or_zero())
            .register_fn("add_v3", |a: Vec3, b: Vec3| a + b)
            .register_fn("sub_v3", |a: Vec3, b: Vec3| a - b)
            .register_fn("scale_v3", |a: Vec3, s: Dynamic| a * dyn_to_f32(s))
            .register_fn("+", |a: Vec3, b: Vec3| a + b)
            .register_fn("-", |a: Vec3, b: Vec3| a - b)
            .register_fn("*", |a: Vec3, s: Dynamic| a * dyn_to_f32(s));

        // Scalar trig helpers (accept int or float cleanly)
        engine
            .register_fn("sin", |x: Dynamic| dyn_to_f64(x).sin())
            .register_fn("cos", |x: Dynamic| dyn_to_f64(x).cos());

        // Register ScriptCtx
        engine
            .register_type_with_name::<ScriptCtx>("ScriptCtx")
            .register_fn("entity_id", |ctx: &mut ScriptCtx| {
                ctx.state.lock().entity_id.to_string()
            })
            .register_fn("pos", |ctx: &mut ScriptCtx| ctx.state.lock().pos)
            .register_fn("rot_deg", |ctx: &mut ScriptCtx| ctx.state.lock().rot_deg)
            .register_fn("scale", |ctx: &mut ScriptCtx| ctx.state.lock().scale)
            .register_fn("elapsed", |ctx: &mut ScriptCtx| {
                ctx.state.lock().elapsed as f64
            })
            .register_fn("dt", |ctx: &mut ScriptCtx| ctx.state.lock().dt as f64)
            .register_fn("is_key_down", |ctx: &mut ScriptCtx, key: &str| {
                let lower = key.to_ascii_lowercase();
                ctx.state.lock().keys_down.contains(&lower)
            })
            .register_fn("set_pos", |ctx: &mut ScriptCtx, pos: Vec3| {
                let mut state = ctx.state.lock();
                state.pos = pos;
                state.cmds.push(SceneCmd::SetPosition(pos));
            })
            .register_fn("translate", |ctx: &mut ScriptCtx, delta: Vec3| {
                let mut state = ctx.state.lock();
                state.pos += delta;
                state.cmds.push(SceneCmd::Translate(delta));
            })
            .register_fn("rotate_y", |ctx: &mut ScriptCtx, deg: Dynamic| {
                let d = dyn_to_f32(deg);
                let mut state = ctx.state.lock();
                state.rot_deg.y += d;
                state.cmds.push(SceneCmd::RotateY(d));
            })
            .register_fn("rotate_euler", |ctx: &mut ScriptCtx, deg: Vec3| {
                let mut state = ctx.state.lock();
                state.rot_deg += deg;
                state.cmds.push(SceneCmd::RotateEuler(deg));
            })
            .register_fn("set_scale", |ctx: &mut ScriptCtx, scale: Vec3| {
                let mut state = ctx.state.lock();
                state.scale = scale;
                state.cmds.push(SceneCmd::SetScale(scale));
            })
            .register_fn("apply_impulse", |ctx: &mut ScriptCtx, imp: Vec3| {
                ctx.state.lock().cmds.push(SceneCmd::ApplyImpulse3D(imp));
            })
            .register_fn("apply_impulse_2d", |ctx: &mut ScriptCtx, imp: Vec2| {
                ctx.state.lock().cmds.push(SceneCmd::ApplyImpulse2D(imp));
            })
            .register_fn(
                "emit_signal",
                |ctx: &mut ScriptCtx, name: &str, value: Dynamic| {
                    ctx.state.lock().cmds.push(SceneCmd::EmitSignal {
                        name: name.to_string(),
                        value: dyn_to_script_value(value),
                    });
                },
            )
            .register_fn("log", |ctx: &mut ScriptCtx, msg: Dynamic| {
                ctx.state.lock().cmds.push(SceneCmd::LogInfo(dyn_to_msg(msg)));
            })
            .register_fn("log_warn", |ctx: &mut ScriptCtx, msg: Dynamic| {
                ctx.state.lock().cmds.push(SceneCmd::LogWarn(dyn_to_msg(msg)));
            })
            .register_fn("log_error", |ctx: &mut ScriptCtx, msg: Dynamic| {
                ctx.state
                    .lock()
                    .cmds
                    .push(SceneCmd::LogError(dyn_to_msg(msg)));
            });

        Self {
            engine,
            scripts: HashMap::new(),
            diagnostics: Vec::new(),
        }
    }

    fn set_diagnostic(&mut self, key: String, message: String) -> ScriptDiagnostic {
        tracing::warn!(target: "aether_scripting::rhai", script = %key, "{message}");
        self.diagnostics.retain(|d| d.key != key);
        let diag = ScriptDiagnostic { key, message };
        self.diagnostics.push(diag.clone());
        diag
    }

    fn clear_diagnostic_for(&mut self, key: &str) {
        self.diagnostics.retain(|d| d.key != key);
    }

    pub fn compile_source(
        &mut self,
        key: impl Into<String>,
        code: &str,
    ) -> Result<(), ScriptDiagnostic> {
        let key = key.into();
        match self.engine.compile(code) {
            Ok(ast) => {
                self.scripts.insert(key.clone(), ast);
                self.clear_diagnostic_for(&key);
                Ok(())
            }
            Err(err) => Err(self.set_diagnostic(key, err.to_string())),
        }
    }

    pub fn load_file(&mut self, path: impl AsRef<Path>) -> Result<String, ScriptDiagnostic> {
        let path = path.as_ref();
        let key = path.to_string_lossy().into_owned();
        let code = fs::read_to_string(path)
            .map_err(|err| self.set_diagnostic(key.clone(), format!("I/O error: {err}")))?;
        self.compile_source(key.clone(), &code)?;
        Ok(key)
    }

    /// Re-reads and recompiles a script file. Keeps any previously valid AST on failure.
    pub fn reload_file(&mut self, path: impl AsRef<Path>) -> Result<String, ScriptDiagnostic> {
        self.load_file(path)
    }

    pub fn has_script(&self, key: &str) -> bool {
        self.scripts.contains_key(key)
    }

    pub fn call_on_start(
        &mut self,
        key: &str,
        host: &mut dyn ScriptHost,
    ) -> Result<(), ScriptDiagnostic> {
        let Some(ast) = self.scripts.get(key) else {
            return Err(self.set_diagnostic(key.to_string(), "script not loaded".to_string()));
        };
        if !ast
            .iter_functions()
            .any(|f| f.name == "on_start" && f.params.len() == 1)
        {
            return Ok(());
        }

        let ctx = ScriptCtx::from_host(host);
        let mut scope = Scope::new();
        let result = self
            .engine
            .call_fn::<Dynamic>(&mut scope, ast, "on_start", (ctx.clone(),));

        match result {
            Ok(_) => {
                ctx.apply_to(host);
                self.clear_diagnostic_for(key);
                Ok(())
            }
            Err(err) => Err(self.set_diagnostic(key.to_string(), err.to_string())),
        }
    }

    pub fn call_on_update(
        &mut self,
        key: &str,
        host: &mut dyn ScriptHost,
    ) -> Result<(), ScriptDiagnostic> {
        let Some(ast) = self.scripts.get(key) else {
            return Err(self.set_diagnostic(key.to_string(), "script not loaded".to_string()));
        };
        if !ast
            .iter_functions()
            .any(|f| f.name == "on_update" && f.params.len() == 2)
        {
            return Ok(());
        }

        let ctx = ScriptCtx::from_host(host);
        let dt = host.delta_time() as f64;
        let mut scope = Scope::new();
        let result = self
            .engine
            .call_fn::<Dynamic>(&mut scope, ast, "on_update", (ctx.clone(), dt));

        match result {
            Ok(_) => {
                ctx.apply_to(host);
                self.clear_diagnostic_for(key);
                Ok(())
            }
            Err(err) => Err(self.set_diagnostic(key.to_string(), err.to_string())),
        }
    }

    pub fn diagnostics(&self) -> &[ScriptDiagnostic] {
        &self.diagnostics
    }

    pub fn clear_diagnostics(&mut self) {
        self.diagnostics.clear();
    }

    /// Demo Rhai script that smoothly orbits a light around the origin.
    pub fn demo_orbit_light_source() -> &'static str {
        r#"fn on_start(ctx) {
    ctx.log("Rhai orbit light ready!");
}

fn on_update(ctx, dt) {
    let t = ctx.elapsed();
    let radius = 4.5;
    let x = cos(t * 0.8) * radius;
    let z = sin(t * 0.8) * radius;
    let y = 3.2 + sin(t * 1.5) * 0.6;
    ctx.set_pos(vec3(x, y, z));
    ctx.rotate_y(dt * 30.0);
}
"#
    }
}
