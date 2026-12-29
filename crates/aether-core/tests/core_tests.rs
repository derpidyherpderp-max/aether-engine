use aether_core::{
    binding_display_label, ActionKind, AxisDir, ConsoleLogBuffer, EngineTime, EntityGuid,
    FieldMeta, FieldValue, FieldWidget, FrameProfiler, GamepadAxis, GamepadButton, InputActionDef,
    InputBinding, InputMap, InputState, KeyCode, LogLevel, MouseButton, Reflect, Schedule,
    SignalBus, SignalEvent, SignalPayload, Stage, SystemAccess, SystemContext, TypeRegistry,
};
use glam::{Vec2, Vec3};
use hecs::{Entity, World};
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

#[derive(Default)]
struct DummyComponent {
    speed: f32,
    label: String,
    tint: [f32; 4],
}

const DUMMY_FIELDS: &[FieldMeta] = &[
    FieldMeta::new("speed", FieldWidget::DragSpeed(0.1), false),
    FieldMeta::new("label", FieldWidget::Default, false),
    FieldMeta::new("tint", FieldWidget::ColorRgba, false),
];

impl Reflect for DummyComponent {
    fn type_name(&self) -> &'static str {
        "DummyComponent"
    }

    fn fields(&self) -> &'static [FieldMeta] {
        DUMMY_FIELDS
    }

    fn get_field(&self, name: &str) -> Option<FieldValue> {
        match name {
            "speed" => Some(FieldValue::Float(self.speed)),
            "label" => Some(FieldValue::String(self.label.clone())),
            "tint" => Some(FieldValue::Color(self.tint)),
            _ => None,
        }
    }

    fn set_field(&mut self, name: &str, value: FieldValue) -> bool {
        match (name, value) {
            ("speed", FieldValue::Float(v)) => {
                self.speed = v;
                true
            }
            ("label", FieldValue::String(s)) => {
                self.label = s;
                true
            }
            ("tint", FieldValue::Color(c)) => {
                self.tint = c;
                true
            }
            _ => false,
        }
    }
}

#[derive(Debug, PartialEq)]
struct CompA(f32);
#[derive(Debug, PartialEq)]
struct CompB(f32);
#[derive(Debug, PartialEq)]
struct CompC(i32);

#[test]
fn entity_guid_traits_and_uniqueness() {
    let a = EntityGuid::new();
    let b = EntityGuid::new();
    assert_ne!(a, b);
    assert_eq!(EntityGuid::default(), EntityGuid::nil());
    assert_eq!(a.to_string(), a.as_uuid().to_string());

    let mut set = HashSet::new();
    set.insert(a);
    set.insert(b);
    assert_eq!(set.len(), 2);
}

#[test]
fn engine_time_clamping_fixed_steps_and_fps() {
    let mut time = EngineTime::new();
    assert!((time.fixed_dt - (1.0 / 60.0)).abs() < 1e-6);

    // Raw delta above 0.25s must be clamped.
    time.tick(1.5);
    assert!((time.delta_secs - 0.25).abs() < 1e-6);
    assert!((time.elapsed_secs - 0.25).abs() < 1e-6);
    assert_eq!(time.frame_count, 1);

    // NaN / negative should clamp to 0.
    time.tick(f32::NAN);
    assert_eq!(time.delta_secs, 0.0);
    time.tick(-0.5);
    assert_eq!(time.delta_secs, 0.0);
    assert_eq!(time.frame_count, 3);

    // 0.25s at 60Hz yields 15 fixed steps (with epsilon handling for float rounding).
    let mut steps = 0;
    while time.consume_fixed_step() {
        steps += 1;
    }
    assert!((14..=15).contains(&steps));

    let mut steady = EngineTime::new();
    for _ in 0..100 {
        steady.tick(1.0 / 120.0);
    }
    assert!((steady.fps() - 120.0).abs() < 1.0);
}

#[test]
fn signal_bus_named_callbacks_and_typed_queues() {
    let bus = SignalBus::new();
    let sender = EntityGuid::new();
    let seen = Arc::new(AtomicUsize::new(0));
    let seen_cb = Arc::clone(&seen);

    bus.subscribe("player_hit", move |ev: &SignalEvent| {
        assert_eq!(ev.name, "player_hit");
        seen_cb.fetch_add(1, Ordering::SeqCst);
    });

    // Re-entrant emit inside subscriber must not deadlock.
    let bus_arc = Arc::new(bus);
    let bus_reentrant = Arc::clone(&bus_arc);
    bus_arc.subscribe("trigger", move |_| {
        bus_reentrant.emit("follow_up", None, SignalPayload::Bool(true));
    });

    bus_arc.emit("player_hit", Some(sender), SignalPayload::Float(12.5));
    bus_arc.emit("trigger", None, SignalPayload::Vec3(Vec3::new(1.0, 2.0, 3.0)));
    bus_arc.emit("pos2d", None, SignalPayload::Vec2(Vec2::new(4.0, 5.0)));

    assert_eq!(seen.load(Ordering::SeqCst), 1);
    assert_eq!(bus_arc.peek().len(), 4);

    let drained = bus_arc.drain();
    assert_eq!(drained.len(), 4);
    assert!(bus_arc.is_empty());
    assert_eq!(drained[0].sender, Some(sender));
    assert_eq!(drained[0].payload, SignalPayload::Float(12.5));
    assert_eq!(drained[2].name, "follow_up");

    // Typed queues
    bus_arc.emit_typed(42i32);
    bus_arc.emit_typed(99i32);
    bus_arc.emit_typed("hello".to_string());
    assert_eq!(bus_arc.typed_len::<i32>(), 2);
    assert_eq!(bus_arc.drain_typed::<i32>(), vec![42, 99]);
    assert!(bus_arc.drain_typed::<i32>().is_empty());
    assert_eq!(bus_arc.drain_typed::<String>(), vec!["hello".to_string()]);
}

#[test]
fn reflect_and_type_registry() {
    let mut registry = TypeRegistry::new();
    registry.register::<DummyComponent>();

    assert_eq!(registry.len(), 1);
    assert_eq!(registry.type_names(), vec!["DummyComponent"]);

    let reg = registry.get("DummyComponent").unwrap();
    assert_eq!(reg.fields.len(), 3);

    let mut obj = registry.instantiate("DummyComponent").unwrap();
    assert!(obj.set_field("speed", FieldValue::Float(9.5)));
    assert!(obj.set_field("label", FieldValue::String("hero".into())));
    assert!(obj.set_field("tint", FieldValue::Color([1.0, 0.5, 0.25, 1.0])));
    assert!(!obj.set_field("speed", FieldValue::Bool(true)));
    assert!(!obj.set_field("missing", FieldValue::Int(1)));

    assert_eq!(obj.get_field("speed"), Some(FieldValue::Float(9.5)));
    assert_eq!(obj.get_field("label"), Some(FieldValue::String("hero".into())));
    assert_eq!(
        obj.get_field("tint"),
        Some(FieldValue::Color([1.0, 0.5, 0.25, 1.0]))
    );
}

#[test]
fn schedule_dag_conflict_batching_and_parallel_execution() {
    let mut schedule = Schedule::new();

    // A writes CompA, B writes CompB (parallel batch 0)
    // C reads CompA, D reads CompA (parallel batch 1)
    // E writes CompA (batch 2)
    // F is exclusive (batch 3, isolated)
    // G writes CompB (batch 4, after exclusive barrier)
    schedule.add_system(
        Stage::Update,
        "write_a",
        SystemAccess::new().write::<CompA>(),
        |world, _| {
            for (_, a) in world.query::<(Entity, &mut CompA)>().iter() {
                a.0 += 1.0;
            }
        },
    );
    schedule.add_system(
        Stage::Update,
        "write_b",
        SystemAccess::new().write::<CompB>(),
        |world, _| {
            for (_, b) in world.query::<(Entity, &mut CompB)>().iter() {
                b.0 += 10.0;
            }
        },
    );
    schedule.add_system(
        Stage::Update,
        "read_a_1",
        SystemAccess::new().read::<CompA>(),
        |world, ctx| {
            let sum: f32 = world.query::<&CompA>().iter().map(|a| a.0).sum();
            ctx.signals.emit_typed(sum);
        },
    );
    schedule.add_system(
        Stage::Update,
        "read_a_2",
        SystemAccess::new().read::<CompA>(),
        |world, ctx| {
            let count = world.query::<&CompA>().iter().count();
            ctx.signals.emit_typed(count);
        },
    );
    schedule.add_system(
        Stage::Update,
        "write_a_2",
        SystemAccess::new().write::<CompA>(),
        |world, _| {
            for (_, a) in world.query::<(Entity, &mut CompA)>().iter() {
                a.0 *= 2.0;
            }
        },
    );
    schedule.add_exclusive_system(Stage::Update, "exclusive_spawn", |world: &mut World, _| {
        world.spawn((CompC(7),));
    });
    schedule.add_system(
        Stage::Update,
        "write_b_2",
        SystemAccess::new().write::<CompB>(),
        |world, _| {
            for (_, b) in world.query::<(Entity, &mut CompB)>().iter() {
                b.0 += 5.0;
            }
        },
    );

    let batches = schedule.plan_batches(Stage::Update);
    assert_eq!(batches.len(), 5, "unexpected batches: {batches:?}");
    assert_eq!(batches[0], vec!["write_a", "write_b"]);
    assert_eq!(batches[1], vec!["read_a_1", "read_a_2"]);
    assert_eq!(batches[2], vec!["write_a_2"]);
    assert_eq!(batches[3], vec!["exclusive_spawn"]);
    assert_eq!(batches[4], vec!["write_b_2"]);

    let mut world = World::new();
    let e1 = world.spawn((CompA(1.0), CompB(2.0)));
    let e2 = world.spawn((CompA(3.0), CompB(4.0)));
    let time = EngineTime::new();
    let input = InputState::new();
    let signals = SignalBus::new();
    let ctx = SystemContext {
        time: &time,
        input: &input,
        signals: &signals,
    };

    let mut profiler = FrameProfiler::new();
    schedule.run_stage_profiled(Stage::Update, &mut world, &ctx, &mut profiler);

    assert_eq!(world.get::<&CompA>(e1).unwrap().0, 4.0);
    assert_eq!(world.get::<&CompA>(e2).unwrap().0, 8.0);
    assert_eq!(world.get::<&CompB>(e1).unwrap().0, 17.0);
    assert_eq!(world.get::<&CompB>(e2).unwrap().0, 19.0);
    assert_eq!(signals.drain_typed::<f32>(), vec![6.0]);
    assert_eq!(signals.drain_typed::<usize>(), vec![2]);
    assert_eq!(world.query::<&CompC>().iter().count(), 1);
    assert!(profiler.last_scope_ms("stage::Update") >= 0.0);
}

#[test]
fn profiler_and_console_log_buffer() {
    let mut profiler = FrameProfiler::new();
    for i in 1..=260 {
        profiler.record_frame_ms(i as f32);
    }
    let history = profiler.frame_history_ms();
    assert_eq!(history.len(), 240);
    assert_eq!(history.first().copied(), Some(21.0));
    assert_eq!(history.last().copied(), Some(260.0));
    assert_eq!(profiler.last_frame_ms(), 260.0);
    assert!(profiler.avg_fps() > 0.0);

    {
        let _guard = profiler.scope_guard("physics");
        thread::sleep(Duration::from_millis(1));
    }
    assert!(profiler.last_scope_ms("physics") > 0.0);
    profiler.record_scope("render", 4.5);
    assert_eq!(
        profiler
            .all_scopes()
            .into_iter()
            .map(|(k, _)| k)
            .collect::<Vec<_>>(),
        vec!["physics".to_string(), "render".to_string()]
    );

    let log = ConsoleLogBuffer::new();
    let handles: Vec<_> = (0..4)
        .map(|t| {
            let log_clone = log.clone();
            thread::spawn(move || {
                for i in 0..600 {
                    log_clone.info(format!("t{t}"), format!("msg {i}"));
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    // Bounded to 2000 entries even after 2400 pushes.
    assert_eq!(log.len(), 2000);
    log.warn("editor", "watch out");
    log.error("render", "oops");
    let entries = log.entries();
    assert_eq!(entries.len(), 2000);
    assert_eq!(entries[entries.len() - 2].level, LogLevel::Warn);
    assert_eq!(entries[entries.len() - 1].level, LogLevel::Error);
    log.clear();
    assert!(log.is_empty());
}

#[test]
fn input_state_edge_tracking_and_string_lookup() {
    let mut input = InputState::new();
    input.set_key(KeyCode::W, true);
    input.set_key(KeyCode::LShift, true);
    input.set_mouse_button(MouseButton::Left, true);
    input.mouse_pos = Vec2::new(100.0, 200.0);
    input.mouse_delta = Vec2::new(5.0, -3.0);
    input.scroll_delta = Vec2::new(0.0, 1.0);

    assert!(input.key_down(KeyCode::W));
    assert!(input.key_just_pressed(KeyCode::W));
    assert!(input.is_key_down_str("w"));
    assert!(input.is_key_down_str("shift"));
    assert!(input.mouse_button_just_pressed(MouseButton::Left));

    // Repeating pressed=true must not re-fire just_pressed after begin_frame.
    input.begin_frame();
    input.set_key(KeyCode::W, true);
    assert!(input.key_down(KeyCode::W));
    assert!(!input.key_just_pressed(KeyCode::W));
    assert_eq!(input.mouse_delta, Vec2::ZERO);
    assert_eq!(input.scroll_delta, Vec2::ZERO);

    input.set_key(KeyCode::W, false);
    assert!(!input.key_down(KeyCode::W));
    assert!(input.key_just_released(KeyCode::W));
    input.set_mouse_button(MouseButton::Left, false);
    assert!(input.mouse_button_just_released(MouseButton::Left));
}

#[test]
fn gamepad_state_buttons_axes_and_frame_edges() {
    let mut input = InputState::new();
    input.set_gamepad_button(0, GamepadButton::South, true);
    input.set_gamepad_button(1, GamepadButton::Start, true);
    input.set_gamepad_axis(0, GamepadAxis::LeftX, 1.5);
    input.set_gamepad_axis(0, GamepadAxis::LeftY, f32::NAN);

    assert!(input.gamepad_button_down(0, GamepadButton::South));
    assert!(input.gamepad_button_just_pressed(0, GamepadButton::South));
    assert!(!input.gamepad_button_down(1, GamepadButton::South));
    assert!(input.gamepad_button_just_pressed(1, GamepadButton::Start));
    assert_eq!(input.gamepad_axis(0, GamepadAxis::LeftX), 1.0);
    assert_eq!(input.gamepad_axis(0, GamepadAxis::LeftY), 0.0);
    assert_eq!(input.gamepad_axis(1, GamepadAxis::LeftX), 0.0);

    // Repeating pressed=true after begin_frame must not re-fire just_pressed.
    input.begin_frame();
    input.set_gamepad_button(0, GamepadButton::South, true);
    assert!(input.gamepad_button_down(0, GamepadButton::South));
    assert!(!input.gamepad_button_just_pressed(0, GamepadButton::South));

    input.set_gamepad_button(0, GamepadButton::South, false);
    assert!(!input.gamepad_button_down(0, GamepadButton::South));
    assert!(input.gamepad_button_just_released(0, GamepadButton::South));

    input.begin_frame();
    assert!(!input.gamepad_button_just_released(0, GamepadButton::South));
}

#[test]
fn input_map_preset_keyboard_mouse_gamepad_deadzone_and_composites() {
    let map = InputMap::preset_default_gameplay();
    assert!(map.find_conflicts().is_empty());
    for expected in ["Move", "Look", "Jump", "Sprint", "Interact", "Fire", "Pause"] {
        assert!(map.get_action(expected).is_some(), "missing preset action {expected}");
    }

    // Keyboard 2D movement + diagonal normalization.
    let mut input = InputState::new();
    input.set_key(KeyCode::W, true);
    input.set_key(KeyCode::D, true);
    let diag = map.action_axis_2d("Move", &input);
    assert!((diag.length() - 1.0).abs() < 1e-4);
    assert!(diag.x > 0.7 && diag.y > 0.7);
    assert!(map.action_pressed("Move", &input));
    assert!(map.action_just_pressed("Move", &input));

    // Opposite keys cancel out.
    input.set_key(KeyCode::S, true);
    input.set_key(KeyCode::A, true);
    assert_eq!(map.action_axis_2d("Move", &input), Vec2::ZERO);

    // Release WASD and drive movement with Arrow keys.
    input.begin_frame();
    input.set_key(KeyCode::W, false);
    input.set_key(KeyCode::S, false);
    input.set_key(KeyCode::A, false);
    input.set_key(KeyCode::D, false);
    assert!(map.action_just_released("Move", &input));
    input.set_key(KeyCode::Left, true);
    assert_eq!(map.action_axis_2d("Move", &input), Vec2::new(-1.0, 0.0));
    input.set_key(KeyCode::Left, false);

    // Gamepad stick deadzone filtering and rescaling.
    input.begin_frame();
    input.set_gamepad_axis(0, GamepadAxis::LeftX, 0.12);
    assert_eq!(map.action_axis_2d("Move", &input), Vec2::ZERO);
    input.set_gamepad_axis(0, GamepadAxis::LeftX, 0.575);
    let scaled_x = map.action_axis_2d("Move", &input).x;
    assert!((scaled_x - 0.5).abs() < 1e-4, "got {scaled_x}");
    input.set_gamepad_axis(0, GamepadAxis::RightY, -1.0);
    assert_eq!(map.action_axis_2d("Look", &input), Vec2::new(0.0, -1.0));

    // Digital actions via keyboard, mouse, gamepad button, and trigger axis.
    input.begin_frame();
    input.set_key(KeyCode::Space, true);
    input.set_mouse_button(MouseButton::Left, true);
    input.set_gamepad_button(0, GamepadButton::West, true);
    input.set_gamepad_button(0, GamepadButton::Start, true);
    input.set_gamepad_button(0, GamepadButton::LeftThumb, true);
    assert!(map.action_just_pressed("Jump", &input));
    assert!(map.action_just_pressed("Fire", &input));
    assert!(map.action_just_pressed("Interact", &input));
    assert!(map.action_just_pressed("Pause", &input));
    assert!(map.action_just_pressed("Sprint", &input));

    input.begin_frame();
    input.set_mouse_button(MouseButton::Left, false);
    assert!(!map.action_pressed("Fire", &input));
    input.set_gamepad_axis(0, GamepadAxis::RightTrigger, 0.2);
    assert!(!map.action_pressed("Fire", &input));
    assert!(!map.action_just_pressed("Fire", &input));
    input.set_gamepad_axis(0, GamepadAxis::RightTrigger, 0.8);
    assert!(map.action_pressed("Fire", &input));
    assert!(map.action_just_pressed("Fire", &input));

    input.begin_frame();
    assert!(!map.action_just_pressed("Fire", &input));
    input.set_gamepad_axis(0, GamepadAxis::RightTrigger, 0.1);
    assert!(!map.action_pressed("Fire", &input));
    assert!(map.action_just_released("Fire", &input));
    assert_eq!(map.action_axis_1d("Missing", &input), 0.0);
    assert_eq!(map.action_axis_2d("Missing", &input), Vec2::ZERO);
    assert!(!map.action_pressed("Missing", &input));
}

#[test]
fn input_map_composite_1d_rebind_conflicts_labels_and_ron_round_trip() {
    let mut map = InputMap::preset_default_gameplay();
    map.add_action(InputActionDef {
        name: "Throttle".to_string(),
        kind: ActionKind::Axis1D,
        bindings: vec![InputBinding::Composite1D {
            negative: Box::new(InputBinding::Key(KeyCode::Q)),
            positive: Box::new(InputBinding::Key(KeyCode::R)),
        }],
    });
    assert!(map.get_action("Throttle").is_some());

    let mut input = InputState::new();
    input.set_key(KeyCode::R, true);
    assert_eq!(map.action_axis_1d("Throttle", &input), 1.0);
    input.set_key(KeyCode::Q, true);
    assert_eq!(map.action_axis_1d("Throttle", &input), 0.0);
    input.set_key(KeyCode::R, false);
    assert_eq!(map.action_axis_1d("Throttle", &input), -1.0);

    // Direct negative GamepadAxis in Axis1D returns negative value.
    assert!(map.add_binding(
        "Throttle",
        InputBinding::GamepadAxis {
            gamepad: 0,
            axis: GamepadAxis::LeftTrigger,
            direction: AxisDir::Negative,
            deadzone: 0.1,
        },
    ));
    input.set_key(KeyCode::Q, false);
    input.set_gamepad_axis(0, GamepadAxis::LeftTrigger, -0.55);
    assert!((map.action_axis_1d("Throttle", &input) + 0.5).abs() < 1e-4);

    // Rebinding creates a detectable conflict (including against composite leaves).
    assert!(!map.rebind_primary("NoSuchAction", InputBinding::Key(KeyCode::F)));
    assert!(map.rebind_primary("Interact", InputBinding::Key(KeyCode::W)));
    let conflicts = map.find_conflicts();
    assert_eq!(conflicts.len(), 1);
    assert_eq!(conflicts[0].binding_label, "W");
    assert_eq!(
        conflicts[0].actions,
        vec!["Interact".to_string(), "Move".to_string()]
    );

    // Clear and rebind empty action.
    assert!(map.clear_bindings("Interact"));
    assert!(map.find_conflicts().is_empty());
    assert!(map.rebind_primary("Interact", InputBinding::Key(KeyCode::F)));
    assert_eq!(map.get_action("Interact").unwrap().bindings.len(), 1);
    assert!(map.remove_action("Throttle"));
    assert!(!map.remove_action("Throttle"));

    // Display labels.
    assert_eq!(InputMap::binding_display_label(&InputBinding::Key(KeyCode::Space)), "Space");
    assert_eq!(
        InputMap::binding_display_label(&InputBinding::Mouse(MouseButton::Right)),
        "Mouse Right"
    );
    assert_eq!(
        InputMap::binding_display_label(&InputBinding::GamepadButton {
            gamepad: 0,
            button: GamepadButton::South,
        }),
        "Pad0 South"
    );
    assert_eq!(
        binding_display_label(&InputBinding::GamepadAxis {
            gamepad: 1,
            axis: GamepadAxis::LeftX,
            direction: AxisDir::Negative,
            deadzone: 0.2,
        }),
        "Pad1 LeftX-"
    );

    // RON disk round-trip.
    let path = std::env::temp_dir().join(format!(
        "aether_input_map_{}.input.ron",
        uuid::Uuid::new_v4()
    ));
    map.save_ron(&path).expect("save input map");
    let loaded = InputMap::load_ron(&path).expect("load input map");
    let _ = std::fs::remove_file(&path);
    assert_eq!(loaded, map);
}
