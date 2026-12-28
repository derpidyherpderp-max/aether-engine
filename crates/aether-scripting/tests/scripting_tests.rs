use aether_scripting::{
    compile_blueprint, BlueprintError, BlueprintGraph, BlueprintInstance, BlueprintVm, BpEdge,
    BpEvent, BpNodeKind, EdgeId, MockScriptHost, NativeScript, PinDirection, PinId, PinType,
    RhaiScriptRuntime, RuntimeError, ScriptHost, ScriptValue,
};
use glam::{Vec2, Vec3};
use std::f32::consts::FRAC_PI_4;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

fn out_pin(g: &BlueprintGraph, node: aether_scripting::NodeId, name: &str) -> PinId {
    g.find_node(node)
        .unwrap()
        .output_pin_id(name)
        .unwrap_or_else(|| panic!("missing output pin {name}"))
}

fn in_pin(g: &BlueprintGraph, node: aether_scripting::NodeId, name: &str) -> PinId {
    g.find_node(node)
        .unwrap()
        .input_pin_id(name)
        .unwrap_or_else(|| panic!("missing input pin {name}"))
}

fn unique_temp_path(filename: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "aether_scripting_test_{}_{}_{}",
        std::process::id(),
        nanos,
        filename
    ))
}

#[test]
fn blueprint_pin_mismatch_and_validation_errors() {
    let mut g = BlueprintGraph::new("mismatch");
    let on_start = g.add_node(BpNodeKind::EventOnStart, [0.0, 0.0]);
    let c_str = g.add_node(BpNodeKind::ConstString("hi".into()), [0.0, 100.0]);
    let c_float = g.add_node(BpNodeKind::ConstFloat(1.0), [0.0, 200.0]);
    let add = g.add_node(BpNodeKind::Add, [200.0, 100.0]);
    let branch = g.add_node(BpNodeKind::Branch, [200.0, 0.0]);

    // Exec -> Float rejected
    let err = g
        .connect(out_pin(&g, on_start, "Exec"), in_pin(&g, add, "A"))
        .unwrap_err();
    assert!(matches!(
        err,
        BlueprintError::TypeMismatch {
            from: PinType::Exec,
            to: PinType::Float
        }
    ));

    // String -> Float rejected
    let err = g
        .connect(out_pin(&g, c_str, "Value"), in_pin(&g, add, "A"))
        .unwrap_err();
    assert!(matches!(
        err,
        BlueprintError::TypeMismatch {
            from: PinType::String,
            to: PinType::Float
        }
    ));

    // Float -> Bool rejected
    let err = g
        .connect(out_pin(&g, c_float, "Value"), in_pin(&g, branch, "Cond"))
        .unwrap_err();
    assert!(matches!(
        err,
        BlueprintError::TypeMismatch {
            from: PinType::Float,
            to: PinType::Bool
        }
    ));

    // Wrong direction (Input -> Output) rejected
    let err = g
        .connect(in_pin(&g, add, "A"), out_pin(&g, c_float, "Value"))
        .unwrap_err();
    assert!(matches!(
        err,
        BlueprintError::InvalidDirection {
            from: PinDirection::Input,
            to: PinDirection::Output
        }
    ));

    // Self connection rejected
    let err = g
        .connect(out_pin(&g, add, "Result"), in_pin(&g, add, "A"))
        .unwrap_err();
    assert!(matches!(err, BlueprintError::SelfConnection(_)));

    // Compiler also rejects manually injected incompatible & dangling edges
    g.edges.push(BpEdge {
        id: EdgeId(9001),
        from_node: c_str,
        from_pin: out_pin(&g, c_str, "Value"),
        to_node: add,
        to_pin: in_pin(&g, add, "B"),
    });
    g.edges.push(BpEdge {
        id: EdgeId(9002),
        from_node: aether_scripting::NodeId(99999),
        from_pin: PinId(99998),
        to_node: add,
        to_pin: in_pin(&g, add, "A"),
    });

    let diags = compile_blueprint(&g).unwrap_err();
    assert!(
        diags.iter().any(|d| d.message.contains("type mismatch")),
        "expected type mismatch diagnostic, got: {diags:?}"
    );
    assert!(
        diags.iter().any(|d| d.message.contains("missing source node")),
        "expected dangling node diagnostic, got: {diags:?}"
    );
}

#[test]
fn blueprint_rejects_pure_data_cycles() {
    let mut g = BlueprintGraph::new("cycle");
    let add = g.add_node(BpNodeKind::Add, [0.0, 0.0]);
    let mul = g.add_node(BpNodeKind::Mul, [200.0, 0.0]);

    g.connect(out_pin(&g, add, "Result"), in_pin(&g, mul, "A"))
        .unwrap();
    g.connect(out_pin(&g, mul, "Result"), in_pin(&g, add, "A"))
        .unwrap();

    let diags = compile_blueprint(&g).unwrap_err();
    assert!(
        diags.iter().any(|d| d.message.to_lowercase().contains("cycle")),
        "expected cycle diagnostic, got: {diags:?}"
    );
}

#[test]
fn blueprint_demo_spin_and_bob_compile_and_run() {
    let graph = BlueprintGraph::demo_spin_and_bob();
    let program = compile_blueprint(&graph).expect("demo_spin_and_bob must compile");
    let vm = BlueprintVm::default();
    let mut instance = BlueprintInstance::new();
    let mut host = MockScriptHost {
        position: Vec3::new(3.0, 0.0, -4.0),
        delta_time: 0.5,
        elapsed_time: 0.0,
        ..MockScriptHost::default()
    };

    let start_steps = vm
        .execute_event(&program, &mut instance, &BpEvent::OnStart, &mut host)
        .unwrap();
    assert!(start_steps > 0);
    assert!(instance.started);
    assert_eq!(host.logs_info, vec!["Blueprint Crystal online!"]);

    // At elapsed = 0.0 -> y = 2.0 + sin(0) * 0.35 = 2.0; rot.y += 0.5 * 45.0 = 22.5
    let update_steps = vm
        .execute_event(&program, &mut instance, &BpEvent::OnUpdate, &mut host)
        .unwrap();
    assert!(update_steps > 0);
    assert!((host.rotation_euler_deg.y - 22.5).abs() < 1e-4);
    assert!((host.position.x - 3.0).abs() < 1e-4);
    assert!((host.position.y - 2.0).abs() < 1e-4);
    assert!((host.position.z - (-4.0)).abs() < 1e-4);

    // At elapsed = PI/4 -> elapsed * 2 = PI/2 -> sin = 1.0 -> y = 2.35; rot.y += 45.0
    host.elapsed_time = FRAC_PI_4;
    host.delta_time = 1.0;
    vm.execute_event(&program, &mut instance, &BpEvent::OnUpdate, &mut host)
        .unwrap();
    assert!((host.rotation_euler_deg.y - 67.5).abs() < 1e-4);
    assert!((host.position.x - 3.0).abs() < 1e-4);
    assert!((host.position.y - 2.35).abs() < 1e-4);
    assert!((host.position.z - (-4.0)).abs() < 1e-4);
}

#[test]
fn blueprint_loop_and_step_budget_guard() {
    // 1. Finite ForLoop accumulating 0 + 1 + 2 + 3 + 4 = 10
    let mut g = BlueprintGraph::new("sum_loop");
    let on_start = g.add_node(BpNodeKind::EventOnStart, [0.0, 0.0]);
    let start_c = g.add_node(BpNodeKind::ConstInt(0), [0.0, 80.0]);
    let end_c = g.add_node(BpNodeKind::ConstInt(5), [0.0, 140.0]);
    let for_loop = g.add_node(BpNodeKind::ForLoop, [200.0, 0.0]);
    let get_sum = g.add_node(BpNodeKind::GetVar("sum".into()), [200.0, 160.0]);
    let add = g.add_node(BpNodeKind::Add, [380.0, 120.0]);
    let set_sum = g.add_node(BpNodeKind::SetVar("sum".into()), [560.0, 0.0]);
    let done_msg = g.add_node(BpNodeKind::ConstString("loop done".into()), [380.0, 240.0]);
    let log = g.add_node(BpNodeKind::PrintLog, [560.0, 220.0]);

    g.connect(out_pin(&g, on_start, "Exec"), in_pin(&g, for_loop, "Exec"))
        .unwrap();
    g.connect(out_pin(&g, start_c, "Value"), in_pin(&g, for_loop, "Start"))
        .unwrap();
    g.connect(out_pin(&g, end_c, "Value"), in_pin(&g, for_loop, "End"))
        .unwrap();
    g.connect(
        out_pin(&g, for_loop, "Loop Body"),
        in_pin(&g, set_sum, "Exec"),
    )
    .unwrap();
    g.connect(out_pin(&g, get_sum, "Value"), in_pin(&g, add, "A"))
        .unwrap();
    g.connect(out_pin(&g, for_loop, "Index"), in_pin(&g, add, "B"))
        .unwrap();
    g.connect(out_pin(&g, add, "Result"), in_pin(&g, set_sum, "Value"))
        .unwrap();
    g.connect(
        out_pin(&g, for_loop, "Completed"),
        in_pin(&g, log, "Exec"),
    )
    .unwrap();
    g.connect(out_pin(&g, done_msg, "Value"), in_pin(&g, log, "Message"))
        .unwrap();

    let prog = compile_blueprint(&g).unwrap();
    let vm = BlueprintVm::default();
    let mut inst = BlueprintInstance::new();
    let mut host = MockScriptHost::default();
    vm.execute_event(&prog, &mut inst, &BpEvent::OnStart, &mut host)
        .unwrap();
    assert_eq!(inst.vars.get("sum").unwrap().as_float(), Some(10.0));
    assert_eq!(host.logs_info, vec!["loop done"]);

    // 2. Runaway ForLoop hits step budget guard
    let mut big = BlueprintGraph::new("big_loop");
    let s = big.add_node(BpNodeKind::EventOnStart, [0.0, 0.0]);
    let zero = big.add_node(BpNodeKind::ConstInt(0), [0.0, 80.0]);
    let huge = big.add_node(BpNodeKind::ConstInt(50_000), [0.0, 140.0]);
    let fl = big.add_node(BpNodeKind::ForLoop, [200.0, 0.0]);
    big.connect(out_pin(&big, s, "Exec"), in_pin(&big, fl, "Exec"))
        .unwrap();
    big.connect(out_pin(&big, zero, "Value"), in_pin(&big, fl, "Start"))
        .unwrap();
    big.connect(out_pin(&big, huge, "Value"), in_pin(&big, fl, "End"))
        .unwrap();

    let big_prog = compile_blueprint(&big).unwrap();
    let err = vm
        .execute_event(&big_prog, &mut BlueprintInstance::new(), &BpEvent::OnStart, &mut host)
        .unwrap_err();
    assert_eq!(err, RuntimeError::StepLimitExceeded { limit: 10_000 });

    // 3. Infinite Exec wire cycle also hits step budget guard
    let mut exec_loop = BlueprintGraph::new("exec_cycle");
    let ev = exec_loop.add_node(BpNodeKind::EventOnUpdate, [0.0, 0.0]);
    let a = exec_loop.add_node(BpNodeKind::TranslateEntity, [200.0, 0.0]);
    let b = exec_loop.add_node(BpNodeKind::RotateEntity, [400.0, 0.0]);
    exec_loop
        .connect(out_pin(&exec_loop, ev, "Exec"), in_pin(&exec_loop, a, "Exec"))
        .unwrap();
    exec_loop
        .connect(out_pin(&exec_loop, a, "Exec"), in_pin(&exec_loop, b, "Exec"))
        .unwrap();
    exec_loop
        .connect(out_pin(&exec_loop, b, "Exec"), in_pin(&exec_loop, a, "Exec"))
        .unwrap();

    let exec_prog = compile_blueprint(&exec_loop).unwrap();
    let small_vm = BlueprintVm::new(128);
    let err = small_vm
        .execute_event(
            &exec_prog,
            &mut BlueprintInstance::new(),
            &BpEvent::OnUpdate,
            &mut host,
        )
        .unwrap_err();
    assert_eq!(err, RuntimeError::StepLimitExceeded { limit: 128 });
}

#[test]
fn blueprint_branch_sequence_math_and_actions() {
    let mut g = BlueprintGraph::new("kitchen_sink");
    let ev = g.add_node(BpNodeKind::EventOnUpdate, [0.0, 0.0]);
    let seq = g.add_node(BpNodeKind::Sequence, [180.0, 0.0]);

    // Then 0: check key "Space" -> Branch -> true emits signal "jump" with clamp(lerp(0,10,0.5), 0, 4) = 4.0
    let key = g.add_node(BpNodeKind::ConstString("Space".into()), [0.0, 120.0]);
    let get_key = g.add_node(BpNodeKind::GetInputKey, [180.0, 120.0]);
    let branch = g.add_node(BpNodeKind::Branch, [360.0, 0.0]);
    let c0 = g.add_node(BpNodeKind::ConstFloat(0.0), [0.0, 220.0]);
    let c10 = g.add_node(BpNodeKind::ConstFloat(10.0), [0.0, 270.0]);
    let half = g.add_node(BpNodeKind::ConstFloat(0.5), [0.0, 320.0]);
    let lerp = g.add_node(BpNodeKind::Lerp, [180.0, 240.0]);
    let c4 = g.add_node(BpNodeKind::ConstFloat(4.0), [180.0, 330.0]);
    let clamp = g.add_node(BpNodeKind::Clamp, [360.0, 240.0]);
    let sig_name = g.add_node(BpNodeKind::ConstString("jump".into()), [360.0, 340.0]);
    let emit = g.add_node(BpNodeKind::EmitSignal, [560.0, 0.0]);
    let imp_val = g.add_node(BpNodeKind::ConstVec3(Vec3::new(0.0, 9.0, 0.0)), [560.0, 140.0]);
    let impulse = g.add_node(BpNodeKind::ApplyImpulse, [760.0, 0.0]);

    // Then 1: SetScale to vec3_scale(vec3_add((1,1,1), (1,0,1)), 2.0) = (4, 2, 4)
    let v1 = g.add_node(BpNodeKind::ConstVec3(Vec3::ONE), [0.0, 420.0]);
    let v2 = g.add_node(BpNodeKind::ConstVec3(Vec3::new(1.0, 0.0, 1.0)), [0.0, 480.0]);
    let vadd = g.add_node(BpNodeKind::Vec3Add, [180.0, 440.0]);
    let s2 = g.add_node(BpNodeKind::ConstFloat(2.0), [180.0, 520.0]);
    let vscale = g.add_node(BpNodeKind::Vec3Scale, [360.0, 440.0]);
    let set_scale = g.add_node(BpNodeKind::SetScale, [560.0, 440.0]);

    // Then 2: div by zero safe -> translate X by 0.0 and verify CompareGt
    let div = g.add_node(BpNodeKind::Div, [180.0, 620.0]);
    let gt = g.add_node(BpNodeKind::CompareGt, [360.0, 620.0]);
    let set_flag = g.add_node(BpNodeKind::SetVar("gt_flag".into()), [560.0, 620.0]);
    let mk_t = g.add_node(BpNodeKind::Vec3Make, [360.0, 720.0]);
    let translate = g.add_node(BpNodeKind::TranslateEntity, [760.0, 620.0]);

    g.connect(out_pin(&g, ev, "Exec"), in_pin(&g, seq, "Exec"))
        .unwrap();
    g.connect(out_pin(&g, seq, "Then 0"), in_pin(&g, branch, "Exec"))
        .unwrap();
    g.connect(out_pin(&g, key, "Value"), in_pin(&g, get_key, "Key"))
        .unwrap();
    g.connect(out_pin(&g, get_key, "Down"), in_pin(&g, branch, "Cond"))
        .unwrap();
    g.connect(out_pin(&g, branch, "True"), in_pin(&g, emit, "Exec"))
        .unwrap();
    g.connect(out_pin(&g, c0, "Value"), in_pin(&g, lerp, "A"))
        .unwrap();
    g.connect(out_pin(&g, c10, "Value"), in_pin(&g, lerp, "B"))
        .unwrap();
    g.connect(out_pin(&g, half, "Value"), in_pin(&g, lerp, "T"))
        .unwrap();
    g.connect(out_pin(&g, lerp, "Result"), in_pin(&g, clamp, "Value"))
        .unwrap();
    g.connect(out_pin(&g, c0, "Value"), in_pin(&g, clamp, "Min"))
        .unwrap();
    g.connect(out_pin(&g, c4, "Value"), in_pin(&g, clamp, "Max"))
        .unwrap();
    g.connect(out_pin(&g, sig_name, "Value"), in_pin(&g, emit, "Name"))
        .unwrap();
    g.connect(out_pin(&g, clamp, "Result"), in_pin(&g, emit, "Value"))
        .unwrap();
    g.connect(out_pin(&g, emit, "Exec"), in_pin(&g, impulse, "Exec"))
        .unwrap();
    g.connect(
        out_pin(&g, imp_val, "Value"),
        in_pin(&g, impulse, "Impulse"),
    )
    .unwrap();

    g.connect(out_pin(&g, seq, "Then 1"), in_pin(&g, set_scale, "Exec"))
        .unwrap();
    g.connect(out_pin(&g, v1, "Value"), in_pin(&g, vadd, "A"))
        .unwrap();
    g.connect(out_pin(&g, v2, "Value"), in_pin(&g, vadd, "B"))
        .unwrap();
    g.connect(out_pin(&g, vadd, "Result"), in_pin(&g, vscale, "Vec"))
        .unwrap();
    g.connect(out_pin(&g, s2, "Value"), in_pin(&g, vscale, "Scale"))
        .unwrap();
    g.connect(out_pin(&g, vscale, "Result"), in_pin(&g, set_scale, "Scale"))
        .unwrap();

    g.connect(out_pin(&g, seq, "Then 2"), in_pin(&g, set_flag, "Exec"))
        .unwrap();
    g.connect(out_pin(&g, c10, "Value"), in_pin(&g, div, "A"))
        .unwrap();
    g.connect(out_pin(&g, c0, "Value"), in_pin(&g, div, "B"))
        .unwrap();
    g.connect(out_pin(&g, c10, "Value"), in_pin(&g, gt, "A"))
        .unwrap();
    g.connect(out_pin(&g, c4, "Value"), in_pin(&g, gt, "B"))
        .unwrap();
    g.connect(out_pin(&g, gt, "Result"), in_pin(&g, set_flag, "Value"))
        .unwrap();
    g.connect(out_pin(&g, set_flag, "Exec"), in_pin(&g, translate, "Exec"))
        .unwrap();
    g.connect(out_pin(&g, div, "Result"), in_pin(&g, mk_t, "X"))
        .unwrap();
    g.connect(out_pin(&g, mk_t, "Vec"), in_pin(&g, translate, "Delta"))
        .unwrap();

    let prog = compile_blueprint(&g).unwrap();
    let vm = BlueprintVm::default();
    let mut inst = BlueprintInstance::new();
    let mut host = MockScriptHost::default();
    host.set_key_down("Space", true);

    vm.execute_event(&prog, &mut inst, &BpEvent::OnUpdate, &mut host)
        .unwrap();

    assert_eq!(
        host.emitted_signals,
        vec![("jump".to_string(), ScriptValue::Float(4.0))]
    );
    assert_eq!(host.impulses_3d, vec![Vec3::new(0.0, 9.0, 0.0)]);
    assert_eq!(host.scale, Vec3::new(4.0, 2.0, 4.0));
    assert_eq!(inst.vars.get("gt_flag"), Some(&ScriptValue::Bool(true)));
    assert_eq!(host.position, Vec3::ZERO);

    // Check catalog metadata is complete
    let catalog = BpNodeKind::catalog();
    assert!(catalog.len() >= 38);
    assert!(catalog.iter().any(|k| k.is_event()));
    for k in &catalog {
        assert!(!k.title().is_empty());
        assert!(!k.category().is_empty());
        assert!(!k.pin_specs().is_empty());
    }
}

#[test]
fn blueprint_ron_round_trip() {
    let original = BlueprintGraph::demo_spin_and_bob();
    let ron_text = original.to_ron_string().unwrap();
    let restored = BlueprintGraph::from_ron_string(&ron_text).unwrap();
    assert_eq!(original, restored);

    let path = unique_temp_path("demo.bp.ron");
    original.save_ron(&path).unwrap();
    let mut loaded = BlueprintGraph::load_ron(&path).unwrap();
    let _ = fs::remove_file(&path);
    assert_eq!(original, loaded);

    // Adding a new node after reload must not collide with existing IDs
    let new_node = loaded.add_node(BpNodeKind::ConstBool(true), [0.0, 0.0]);
    assert!(loaded.nodes.iter().filter(|n| n.id == new_node).count() == 1);

    let prog = compile_blueprint(&loaded).unwrap();
    let mut host = MockScriptHost::default();
    BlueprintVm::default()
        .execute_event(&prog, &mut BlueprintInstance::new(), &BpEvent::OnStart, &mut host)
        .unwrap();
    assert_eq!(host.logs_info, vec!["Blueprint Crystal online!"]);
}

#[test]
fn rhai_demo_math_and_ctx() {
    let mut rt = RhaiScriptRuntime::new();
    rt.compile_source("orbit", RhaiScriptRuntime::demo_orbit_light_source())
        .expect("demo orbit script must compile");
    assert!(rt.has_script("orbit"));

    let mut host = MockScriptHost {
        delta_time: 0.5,
        elapsed_time: 0.0,
        ..MockScriptHost::default()
    };

    rt.call_on_start("orbit", &mut host).unwrap();
    assert_eq!(host.logs_info, vec!["Rhai orbit light ready!"]);

    rt.call_on_update("orbit", &mut host).unwrap();
    assert!((host.position.x - 4.5).abs() < 1e-4);
    assert!((host.position.y - 3.2).abs() < 1e-4);
    assert!(host.position.z.abs() < 1e-4);
    assert!((host.rotation_euler_deg.y - 15.0).abs() < 1e-4);

    // Exercise Vec2/Vec3 helpers, input, signals, impulses, scale, logs
    rt.compile_source(
        "full_api",
        r#"
fn on_update(ctx, dt) {
    let a = vec3(1, 2.0, 3);
    let b = vec3(3.0, 2.0, 1);
    let c = add_v3(a, b);
    let d = sub_v3(c, vec3(1, 1, 1));
    let s = scale_v3(d, 0.5);
    let u = normalize(vec3(3, 4, 0));
    let p2 = vec2(3, 4);
    if ctx.is_key_down("W") && (len(p2) > 4.9) && (u.x > 0.59) {
        ctx.translate(s * dt);
        ctx.rotate_euler(vec3(0, 10, 0));
        ctx.set_scale(vec3(2, 2, 2));
        ctx.apply_impulse(vec3(0, 5, 0));
        ctx.apply_impulse_2d(vec2(1, 2));
        ctx.emit_signal("boost", 42.5);
        ctx.log_warn("boost active");
    }
}
"#,
    )
    .unwrap();

    let mut host2 = MockScriptHost {
        delta_time: 1.0,
        ..MockScriptHost::default()
    };
    host2.set_key_down("W", true);
    rt.call_on_update("full_api", &mut host2).unwrap();
    assert_eq!(host2.position, Vec3::new(1.5, 1.5, 1.5));
    assert_eq!(host2.rotation_euler_deg, Vec3::new(0.0, 10.0, 0.0));
    assert_eq!(host2.scale, Vec3::new(2.0, 2.0, 2.0));
    assert_eq!(host2.impulses_3d, vec![Vec3::new(0.0, 5.0, 0.0)]);
    assert_eq!(host2.impulses_2d, vec![Vec2::new(1.0, 2.0)]);
    assert_eq!(
        host2.emitted_signals,
        vec![("boost".to_string(), ScriptValue::Float(42.5))]
    );
    assert_eq!(host2.logs_warn, vec!["boost active"]);

    // Sandbox terminates runaway loops
    rt.compile_source("infinite", "fn on_update(ctx, dt) { loop { let x = 1; } }")
        .unwrap();
    let err = rt.call_on_update("infinite", &mut host2).unwrap_err();
    assert!(
        err.message.to_lowercase().contains("operation"),
        "expected sandbox limit error, got: {}",
        err.message
    );
}

#[test]
fn rhai_live_reload_and_diagnostics() {
    let path = unique_temp_path("reload_test.rhai");
    fs::write(
        &path,
        "fn on_update(ctx, dt) { ctx.set_pos(vec3(1.0, 0.0, 0.0)); }",
    )
    .unwrap();

    let mut rt = RhaiScriptRuntime::new();
    let key = rt.load_file(&path).unwrap();
    let mut host = MockScriptHost::default();

    rt.call_on_update(&key, &mut host).unwrap();
    assert_eq!(host.position, Vec3::new(1.0, 0.0, 0.0));
    assert!(rt.diagnostics().is_empty());

    // Invalid edit records diagnostic and keeps previous valid AST working
    fs::write(&path, "fn on_update(ctx, dt) { let broken = ; }").unwrap();
    assert!(rt.reload_file(&path).is_err());
    assert_eq!(rt.diagnostics().len(), 1);
    rt.call_on_update(&key, &mut host).unwrap();
    assert_eq!(host.position, Vec3::new(1.0, 0.0, 0.0));

    // Fixed edit reloads cleanly and clears diagnostics
    fs::write(
        &path,
        "fn on_update(ctx, dt) { ctx.set_pos(vec3(9.0, 2.0, -3.0)); }",
    )
    .unwrap();
    rt.reload_file(&path).unwrap();
    assert!(rt.diagnostics().is_empty());
    rt.call_on_update(&key, &mut host).unwrap();
    assert_eq!(host.position, Vec3::new(9.0, 2.0, -3.0));

    let _ = fs::remove_file(&path);
}

struct SpinNative {
    speed: f32,
}

impl NativeScript for SpinNative {
    fn on_start(&mut self, host: &mut dyn ScriptHost) {
        host.log_info("native start");
    }

    fn on_update(&mut self, host: &mut dyn ScriptHost) {
        let dy = host.delta_time() * self.speed;
        host.rotate_euler_deg(Vec3::new(0.0, dy, 0.0));
    }
}

#[test]
fn native_script_trait_works() {
    let mut script = SpinNative { speed: 90.0 };
    let mut host = MockScriptHost::new(Uuid::new_v4());
    host.delta_time = 0.5;
    script.on_start(&mut host);
    script.on_update(&mut host);
    script.on_fixed_update(&mut host);
    assert_eq!(host.logs_info, vec!["native start"]);
    assert!((host.rotation_euler_deg.y - 45.0).abs() < 1e-4);
}
