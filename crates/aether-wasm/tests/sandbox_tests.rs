use aether_scripting::{MockScriptHost, ScriptValue};
use aether_wasm::{
    demo_infinite_loop_wat, demo_orbital_beacon_wat, WasmError, WasmModuleFormat,
    WasmSandboxConfig, WasmScriptRuntime,
};
use glam::{Vec2, Vec3};
use uuid::Uuid;

/// Encodes a minimal valid binary `.wasm` module:
/// ```wat
/// (module
///   (import "aether" "translate" (func (param f32 f32 f32)))
///   (func (export "on_update") (param f32)
///     (call 0 (local.get 0) (f32.const 0.0) (f32.const 0.0))
///   )
/// )
/// ```
fn minimal_translate_wasm_binary() -> Vec<u8> {
    let mut out = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];

    let push_section = |buf: &mut Vec<u8>, id: u8, payload: &[u8]| {
        buf.push(id);
        buf.push(payload.len() as u8);
        buf.extend_from_slice(payload);
    };

    // Type section (id=1): 2 types
    //   type 0: (f32, f32, f32) -> ()
    //   type 1: (f32) -> ()
    push_section(
        &mut out,
        1,
        &[
            0x02, // count
            0x60, 0x03, 0x7d, 0x7d, 0x7d, 0x00, // func(f32,f32,f32)->()
            0x60, 0x01, 0x7d, 0x00, // func(f32)->()
        ],
    );

    // Import section (id=2): aether.translate : type 0
    let mut imports = vec![0x01]; // 1 import
    imports.push(6);
    imports.extend_from_slice(b"aether");
    imports.push(9);
    imports.extend_from_slice(b"translate");
    imports.push(0x00); // func import
    imports.push(0x00); // type index 0
    push_section(&mut out, 2, &imports);

    // Function section (id=3): 1 function using type 1
    push_section(&mut out, 3, &[0x01, 0x01]);

    // Export section (id=7): "on_update" -> func index 1
    let mut exports = vec![0x01];
    exports.push(9);
    exports.extend_from_slice(b"on_update");
    exports.push(0x00); // func export
    exports.push(0x01); // func index 1
    push_section(&mut out, 7, &exports);

    // Code section (id=10): call 0 (local.get 0, f32.const 0.0, f32.const 0.0)
    let body = [
        0x00, // 0 local decl groups
        0x20, 0x00, // local.get 0
        0x43, 0x00, 0x00, 0x00, 0x00, // f32.const 0.0
        0x43, 0x00, 0x00, 0x00, 0x00, // f32.const 0.0
        0x10, 0x00, // call 0
        0x0b, // end
    ];
    let mut code = vec![0x01, body.len() as u8];
    code.extend_from_slice(&body);
    push_section(&mut out, 10, &code);

    out
}

#[test]
fn wat_compile_and_run() {
    let mut runtime = WasmScriptRuntime::default();
    let wat = r#"(module
      (import "aether" "translate" (func $translate (param f32 f32 f32)))
      (func (export "on_update") (param $dt f32)
        (call $translate (local.get $dt) (f32.const 2.0) (f32.const -1.0))
      )
    )"#;
    runtime
        .load_bytes("mover", wat.as_bytes())
        .expect("compile wat");
    assert!(runtime.has_module("mover"));
    assert_eq!(runtime.module_count(), 1);

    let entity = Uuid::new_v4();
    let mut host = MockScriptHost::new(entity);
    let fuel = runtime
        .run_on_update(entity, "mover", 0.5, &mut host)
        .expect("run on_update");

    assert!(fuel > 0);
    assert_eq!(host.position, Vec3::new(0.5, 2.0, -1.0));
    let tel = runtime.module_telemetry("mover").expect("telemetry");
    assert_eq!(tel.format, WasmModuleFormat::WatText);
    assert_eq!(tel.revision, 1);
    assert_eq!(tel.total_calls, 1);
    assert_eq!(tel.total_traps, 0);
    assert_eq!(tel.last_fuel_used, fuel);
    assert!(tel.last_error.is_none());
}

#[test]
fn binary_wasm_compile_and_run() {
    let mut runtime = WasmScriptRuntime::default();
    let wasm = minimal_translate_wasm_binary();
    runtime.load_bytes("bin_mover", &wasm).expect("compile wasm");

    let entity = Uuid::new_v4();
    let mut host = MockScriptHost::new(entity);
    let fuel = runtime
        .run_on_update(entity, "bin_mover", 1.25, &mut host)
        .expect("run binary wasm");

    assert!(fuel > 0);
    assert!((host.position.x - 1.25).abs() < 1e-6);
    let tel = runtime.module_telemetry("bin_mover").expect("telemetry");
    assert_eq!(tel.format, WasmModuleFormat::BinaryWasm);
    assert_eq!(tel.revision, 1);
    assert_eq!(tel.total_calls, 1);
}

#[test]
fn zero_arg_on_update_is_supported() {
    let mut runtime = WasmScriptRuntime::default();
    let wat = r#"(module
      (import "aether" "delta_time" (func $dt (result f32)))
      (import "aether" "translate" (func $translate (param f32 f32 f32)))
      (func (export "on_update")
        (call $translate (call $dt) (f32.const 0.0) (f32.const 0.0))
      )
    )"#;
    runtime
        .load_bytes("zero_arg", wat.as_bytes())
        .expect("compile");

    let entity = Uuid::new_v4();
    let mut host = MockScriptHost::new(entity);
    runtime
        .run_on_update(entity, "zero_arg", 0.25, &mut host)
        .expect("run");

    assert!((host.position.x - 0.25).abs() < 1e-6);
}

#[test]
fn persistent_wasm_global_across_ticks() {
    let mut runtime = WasmScriptRuntime::default();
    let wat = r#"(module
      (import "aether" "emit_signal_f32" (func $emit (param i32 i32 f32)))
      (memory (export "memory") 1)
      (data (i32.const 0) "tick")
      (global $counter (mut f32) (f32.const 0.0))
      (func (export "on_update") (param f32)
        (global.set $counter (f32.add (global.get $counter) (f32.const 1.0)))
        (call $emit (i32.const 0) (i32.const 4) (global.get $counter))
      )
    )"#;
    runtime
        .load_bytes("counter", wat.as_bytes())
        .expect("compile");

    let entity_a = Uuid::new_v4();
    let entity_b = Uuid::new_v4();
    let mut host_a = MockScriptHost::new(entity_a);
    let mut host_b = MockScriptHost::new(entity_b);

    for _ in 0..3 {
        runtime
            .run_on_update(entity_a, "counter", 0.016, &mut host_a)
            .expect("tick a");
    }
    runtime
        .run_on_update(entity_b, "counter", 0.016, &mut host_b)
        .expect("tick b");

    assert_eq!(
        host_a.emitted_signals,
        vec![
            ("tick".to_string(), ScriptValue::Float(1.0)),
            ("tick".to_string(), ScriptValue::Float(2.0)),
            ("tick".to_string(), ScriptValue::Float(3.0)),
        ]
    );
    assert_eq!(
        host_b.emitted_signals,
        vec![("tick".to_string(), ScriptValue::Float(1.0))]
    );
}

#[test]
fn all_host_imports_work_end_to_end() {
    let mut runtime = WasmScriptRuntime::default();
    let wat = r#"(module
      (import "aether" "delta_time" (func $delta_time (result f32)))
      (import "aether" "elapsed_time" (func $elapsed_time (result f32)))
      (import "aether" "get_pos_x" (func $get_pos_x (result f32)))
      (import "aether" "get_pos_y" (func $get_pos_y (result f32)))
      (import "aether" "get_pos_z" (func $get_pos_z (result f32)))
      (import "aether" "set_position" (func $set_position (param f32 f32 f32)))
      (import "aether" "translate" (func $translate (param f32 f32 f32)))
      (import "aether" "rotate_euler" (func $rotate_euler (param f32 f32 f32)))
      (import "aether" "set_scale" (func $set_scale (param f32 f32 f32)))
      (import "aether" "apply_impulse_3d" (func $apply_impulse_3d (param f32 f32 f32)))
      (import "aether" "apply_impulse_2d" (func $apply_impulse_2d (param f32 f32)))
      (import "aether" "is_key_down" (func $is_key_down (param i32 i32) (result i32)))
      (import "aether" "emit_signal_f32" (func $emit_signal_f32 (param i32 i32 f32)))
      (import "aether" "log_info" (func $log_info (param i32 i32)))
      (import "aether" "log_warn" (func $log_warn (param i32 i32)))
      (import "aether" "log_error" (func $log_error (param i32 i32)))

      (memory (export "memory") 1)
      (data (i32.const 0) "space")
      (data (i32.const 16) "pos_sum")
      (data (i32.const 32) "info_msg")
      (data (i32.const 48) "warn_msg")
      (data (i32.const 64) "err_msg")
      (data (i32.const 80) "time_sum")

      (func (export "on_start")
        (call $log_info (i32.const 32) (i32.const 8))
        (call $log_warn (i32.const 48) (i32.const 8))
        (call $log_error (i32.const 64) (i32.const 7))
      )

      (func (export "on_update") (param f32)
        (local $sum f32)
        (local.set $sum
          (f32.add
            (call $get_pos_x)
            (f32.add (call $get_pos_y) (call $get_pos_z))
          )
        )
        (call $emit_signal_f32 (i32.const 16) (i32.const 7) (local.get $sum))
        (call $emit_signal_f32
          (i32.const 80)
          (i32.const 8)
          (f32.add (call $delta_time) (call $elapsed_time))
        )
        (call $set_position (f32.const 1.0) (f32.const 2.0) (f32.const 3.0))
        (call $translate (f32.const 0.5) (f32.const -0.5) (f32.const 1.0))
        (call $rotate_euler (f32.const 10.0) (f32.const 20.0) (f32.const 30.0))
        (call $set_scale (f32.const 2.0) (f32.const 3.0) (f32.const 4.0))
        (if (call $is_key_down (i32.const 0) (i32.const 5))
          (then
            (call $apply_impulse_3d (f32.const 1.0) (f32.const 5.0) (f32.const -2.0))
            (call $apply_impulse_2d (f32.const 3.0) (f32.const 4.0))
          )
        )
      )
    )"#;

    runtime
        .load_bytes("all_imports", wat.as_bytes())
        .expect("compile");

    let entity = Uuid::new_v4();
    let mut host = MockScriptHost::new(entity);
    host.position = Vec3::new(10.0, 20.0, 30.0);
    host.elapsed_time = 2.5;
    host.set_key_down("SPACE", true);

    runtime
        .run_on_start(entity, "all_imports", &mut host)
        .expect("on_start");
    runtime
        .run_on_update(entity, "all_imports", 0.25, &mut host)
        .expect("on_update");

    assert_eq!(host.logs_info, vec!["info_msg"]);
    assert_eq!(host.logs_warn, vec!["warn_msg"]);
    assert_eq!(host.logs_error, vec!["err_msg"]);
    assert_eq!(host.position, Vec3::new(1.5, 1.5, 4.0));
    assert_eq!(host.rotation_euler_deg, Vec3::new(10.0, 20.0, 30.0));
    assert_eq!(host.scale, Vec3::new(2.0, 3.0, 4.0));
    assert_eq!(host.impulses_3d, vec![Vec3::new(1.0, 5.0, -2.0)]);
    assert_eq!(host.impulses_2d, vec![Vec2::new(3.0, 4.0)]);
    assert_eq!(
        host.emitted_signals,
        vec![
            ("pos_sum".to_string(), ScriptValue::Float(60.0)),
            ("time_sum".to_string(), ScriptValue::Float(2.75)),
        ]
    );
}

#[test]
fn fuel_exhaustion_traps_infinite_loop_and_discards_commands() {
    let mut runtime = WasmScriptRuntime::new(WasmSandboxConfig {
        fuel_per_call: 10_000,
        ..WasmSandboxConfig::default()
    })
    .expect("runtime");
    runtime
        .load_bytes("spin", demo_infinite_loop_wat().as_bytes())
        .expect("compile");

    let entity = Uuid::new_v4();
    let mut host = MockScriptHost::new(entity);
    let err = runtime
        .run_on_update(entity, "spin", 0.016, &mut host)
        .expect_err("infinite loop must exhaust fuel");

    assert!(matches!(
        err,
        WasmError::FuelExhausted { ref key, budget: 10_000 } if key == "spin"
    ));

    let tel = runtime.module_telemetry("spin").expect("telemetry");
    assert_eq!(tel.total_calls, 1);
    assert_eq!(tel.total_traps, 1);
    assert!(tel.last_error.is_some());

    // Also verify partial commands before a trap are NOT applied to the host.
    let partial_wat = r#"(module
      (import "aether" "set_position" (func $set_pos (param f32 f32 f32)))
      (func (export "on_update") (param f32)
        (call $set_pos (f32.const 99.0) (f32.const 99.0) (f32.const 99.0))
        (loop $spin (br $spin))
      )
    )"#;
    runtime
        .load_bytes("partial", partial_wat.as_bytes())
        .expect("compile partial");
    let err = runtime
        .run_on_update_with_fuel(entity, "partial", 0.016, 1_000, &mut host)
        .expect_err("must exhaust fuel");
    assert!(matches!(err, WasmError::FuelExhausted { budget: 1_000, .. }));
    assert_eq!(host.position, Vec3::ZERO);
}

#[test]
fn memory_limit_rejects_excessive_grow_and_initial_memory() {
    let limit_bytes = 2 * 65_536; // 128 KiB (2 pages)
    let mut runtime = WasmScriptRuntime::new(WasmSandboxConfig {
        max_memory_bytes: limit_bytes,
        ..WasmSandboxConfig::default()
    })
    .expect("runtime");

    let grow_wat = r#"(module
      (memory (export "memory") 1)
      (func (export "on_update") (param f32)
        (drop (memory.grow (i32.const 4)))
      )
    )"#;
    runtime
        .load_bytes("grower", grow_wat.as_bytes())
        .expect("compile");

    let entity = Uuid::new_v4();
    let mut host = MockScriptHost::new(entity);
    let err = runtime
        .run_on_update(entity, "grower", 0.016, &mut host)
        .expect_err("excessive memory.grow must fail");

    assert!(matches!(
        err,
        WasmError::MemoryLimitExceeded { ref key, limit_bytes: l } if key == "grower" && l == limit_bytes
    ));
    let tel = runtime.module_telemetry("grower").expect("telemetry");
    assert_eq!(tel.memory_bytes, 65_536);
    assert_eq!(tel.total_traps, 1);

    let initial_too_large = r#"(module (memory (export "memory") 4))"#;
    runtime
        .load_bytes("huge_init", initial_too_large.as_bytes())
        .expect("compile");
    let err = runtime
        .run_on_update(entity, "huge_init", 0.016, &mut host)
        .expect_err("oversized initial memory must fail");
    assert!(matches!(
        err,
        WasmError::MemoryLimitExceeded { ref key, limit_bytes: l } if key == "huge_init" && l == limit_bytes
    ));
}

#[test]
fn out_of_bounds_and_invalid_guest_pointers_do_not_panic() {
    let mut runtime = WasmScriptRuntime::default();
    let wat = r#"(module
      (import "aether" "is_key_down" (func $is_key_down (param i32 i32) (result i32)))
      (import "aether" "emit_signal_f32" (func $emit (param i32 i32 f32)))
      (import "aether" "log_info" (func $log_info (param i32 i32)))
      (import "aether" "log_warn" (func $log_warn (param i32 i32)))
      (import "aether" "log_error" (func $log_error (param i32 i32)))

      (memory (export "memory") 1)
      ;; Invalid UTF-8 byte sequence at offset 0.
      (data (i32.const 0) "\ff\fe")

      (func (export "on_update") (param f32)
        ;; Negative ptr / len
        (call $log_info (i32.const -1) (i32.const 4))
        (call $log_warn (i32.const 0) (i32.const -5))
        ;; Exceeds 4096-byte string limit
        (call $log_error (i32.const 0) (i32.const 5000))
        ;; Out-of-bounds and integer overflow
        (call $emit (i32.const 65530) (i32.const 16) (f32.const 1.0))
        (call $emit (i32.const 2147483640) (i32.const 32) (f32.const 2.0))
        ;; Invalid UTF-8
        (call $log_info (i32.const 0) (i32.const 2))
        ;; Invalid key lookup returns 0 safely
        (if (i32.ne (call $is_key_down (i32.const 70000) (i32.const 4)) (i32.const 0))
          (then (unreachable))
        )
      )
    )"#;

    runtime
        .load_bytes("bad_ptrs", wat.as_bytes())
        .expect("compile");
    let entity = Uuid::new_v4();
    let mut host = MockScriptHost::new(entity);
    runtime
        .run_on_update(entity, "bad_ptrs", 0.016, &mut host)
        .expect("bad pointers must be safely ignored");

    assert!(host.logs_info.is_empty());
    assert!(host.logs_warn.is_empty());
    assert!(host.logs_error.is_empty());
    assert!(host.emitted_signals.is_empty());
}

#[test]
fn hot_reload_bumps_revision_and_replaces_instance() {
    let mut runtime = WasmScriptRuntime::default();
    let v1 = r#"(module
      (import "aether" "emit_signal_f32" (func $emit (param i32 i32 f32)))
      (memory (export "memory") 1)
      (data (i32.const 0) "ver")
      (global $n (mut f32) (f32.const 1.0))
      (func (export "on_update") (param f32)
        (call $emit (i32.const 0) (i32.const 3) (global.get $n))
        (global.set $n (f32.add (global.get $n) (f32.const 1.0)))
      )
    )"#;
    let v2 = r#"(module
      (import "aether" "emit_signal_f32" (func $emit (param i32 i32 f32)))
      (memory (export "memory") 1)
      (data (i32.const 0) "ver")
      (global $n (mut f32) (f32.const 100.0))
      (func (export "on_update") (param f32)
        (call $emit (i32.const 0) (i32.const 3) (global.get $n))
      )
    )"#;

    let entity = Uuid::new_v4();
    let mut host = MockScriptHost::new(entity);

    runtime.load_bytes("script", v1.as_bytes()).expect("load v1");
    runtime
        .run_on_update(entity, "script", 0.016, &mut host)
        .expect("run v1 tick 1");
    runtime
        .run_on_update(entity, "script", 0.016, &mut host)
        .expect("run v1 tick 2");
    assert_eq!(runtime.module_telemetry("script").unwrap().revision, 1);

    // Invalid reload leaves v1 active and records the error.
    assert!(matches!(
        runtime.load_bytes("script", b"(module (broken"),
        Err(WasmError::Compile(_))
    ));
    assert_eq!(runtime.module_telemetry("script").unwrap().revision, 1);
    assert!(runtime
        .module_telemetry("script")
        .unwrap()
        .last_error
        .is_some());

    // Valid hot-reload bumps revision and replaces cached instance state.
    runtime.load_bytes("script", v2.as_bytes()).expect("load v2");
    let tel = runtime.module_telemetry("script").unwrap();
    assert_eq!(tel.revision, 2);
    assert!(tel.last_error.is_none());

    runtime
        .run_on_update(entity, "script", 0.016, &mut host)
        .expect("run v2");
    assert_eq!(
        host.emitted_signals,
        vec![
            ("ver".to_string(), ScriptValue::Float(1.0)),
            ("ver".to_string(), ScriptValue::Float(2.0)),
            ("ver".to_string(), ScriptValue::Float(100.0)),
        ]
    );
}

#[test]
fn demo_orbital_beacon_simulates_60_ticks() {
    let mut runtime = WasmScriptRuntime::default();
    runtime
        .load_bytes("beacon", demo_orbital_beacon_wat().as_bytes())
        .expect("compile demo orbital beacon");

    let entity = Uuid::new_v4();
    let mut host = MockScriptHost::new(entity);
    let dt = 1.0 / 60.0;

    let start_fuel = runtime
        .run_on_start(entity, "beacon", &mut host)
        .expect("on_start");
    assert!(start_fuel > 0);
    assert_eq!(host.logs_info, vec!["WASM orbital beacon started"]);

    let center = Vec3::new(6.0, 5.5, -4.0);
    let mut first_pos = None;
    for _ in 0..60 {
        runtime
            .run_on_update(entity, "beacon", dt, &mut host)
            .expect("on_update");
        host.elapsed_time += dt;
        if first_pos.is_none() {
            first_pos = Some(host.position);
        }
        // Horizontal radius around (6.0, *, -4.0) should stay close to 2.5.
        let horiz = Vec2::new(host.position.x - center.x, host.position.z - center.z).length();
        assert!((horiz - 2.5).abs() < 0.05, "unexpected radius: {horiz}");
        assert!((host.position.y - center.y).abs() <= 0.8);
    }

    assert!(host.position.distance(first_pos.unwrap()) > 1.0);
    assert!(
        (host.rotation_euler_deg.y - 45.0).abs() < 0.1,
        "expected ~45 deg rotation, got {}",
        host.rotation_euler_deg.y
    );
    assert!(
        host.emitted_signals.len() >= 3,
        "expected periodic wasm_pulse signals, got {:?}",
        host.emitted_signals
    );
    assert!(host
        .emitted_signals
        .iter()
        .all(|(name, value)| name == "wasm_pulse" && matches!(value, ScriptValue::Float(_))));
}

#[test]
fn missing_module_and_fuel_budget_controls() {
    let mut runtime = WasmScriptRuntime::default();
    assert_eq!(runtime.fuel_budget(), 500_000);
    runtime.set_fuel_budget(123_456);
    assert_eq!(runtime.fuel_budget(), 123_456);

    let entity = Uuid::new_v4();
    let mut host = MockScriptHost::new(entity);
    let err = runtime
        .run_on_start(entity, "nonexistent", &mut host)
        .expect_err("missing module should error");
    assert!(matches!(err, WasmError::ModuleNotFound(ref k) if k == "nonexistent"));

    let err = runtime
        .run_on_update(entity, "nonexistent", 0.016, &mut host)
        .expect_err("missing module should error");
    assert!(matches!(err, WasmError::ModuleNotFound(ref k) if k == "nonexistent"));

    runtime
        .load_bytes("temp", demo_infinite_loop_wat().as_bytes())
        .expect("load temp");
    assert_eq!(runtime.telemetry().len(), 1);
    assert_eq!(runtime.telemetry()[0].fuel_budget, 123_456);
    runtime.clear_instances();
    runtime.remove_module("temp");
    assert!(!runtime.has_module("temp"));
    assert_eq!(runtime.module_count(), 0);
}

#[test]
fn max_instances_limit_enforced() {
    let mut runtime = WasmScriptRuntime::new(WasmSandboxConfig {
        max_instances: 2,
        ..WasmSandboxConfig::default()
    })
    .expect("runtime");
    runtime
        .load_bytes("noop", b"(module (func (export \"on_update\") (param f32)))")
        .expect("compile");

    let e1 = Uuid::new_v4();
    let e2 = Uuid::new_v4();
    let e3 = Uuid::new_v4();
    let mut h1 = MockScriptHost::new(e1);
    let mut h2 = MockScriptHost::new(e2);
    let mut h3 = MockScriptHost::new(e3);

    runtime.run_on_update(e1, "noop", 0.016, &mut h1).expect("e1");
    runtime.run_on_update(e2, "noop", 0.016, &mut h2).expect("e2");
    let err = runtime
        .run_on_update(e3, "noop", 0.016, &mut h3)
        .expect_err("third instance must be rejected");
    assert!(matches!(err, WasmError::Instantiate(_)));

    runtime.clear_instances();
    runtime
        .run_on_update(e3, "noop", 0.016, &mut h3)
        .expect("e3 after clear_instances");
}

#[test]
fn load_file_reads_module_from_disk() {
    let path = std::env::temp_dir().join(format!("aether_wasm_test_{}.wat", Uuid::new_v4()));
    std::fs::write(&path, demo_infinite_loop_wat()).expect("write temp wat");

    let mut runtime = WasmScriptRuntime::default();
    runtime.load_file("from_disk", &path).expect("load_file");
    let _ = std::fs::remove_file(&path);

    assert!(runtime.has_module("from_disk"));
    assert_eq!(
        runtime.module_telemetry("from_disk").unwrap().format,
        WasmModuleFormat::WatText
    );
}
