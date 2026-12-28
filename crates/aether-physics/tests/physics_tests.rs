use aether_core::{SignalBus, SignalPayload};
use aether_physics::{PhysicsWorld2D, PhysicsWorld3D};
use aether_scene::{
    Active, BodyType, Collider2DDesc, Collider2DShape, Collider3DDesc, Collider3DShape,
    RigidBody2DDesc, RigidBody3DDesc, Scene, Transform,
};
use glam::{Quat, Vec2, Vec3};

#[test]
fn test_3d_gravity_free_fall_with_and_without_collider() {
    let mut scene = Scene::new("free_fall_3d");
    let mut signals = SignalBus::new();
    let mut physics = PhysicsWorld3D::new();

    let body_only = scene.spawn_entity("BodyOnly");
    scene
        .world
        .insert(
            body_only,
            (
                Transform::from_position(Vec3::new(0.0, 10.0, 0.0)),
                RigidBody3DDesc::default(),
            ),
        )
        .unwrap();

    let with_collider = scene.spawn_entity("WithCollider");
    scene
        .world
        .insert(
            with_collider,
            (
                Transform::from_position(Vec3::new(3.0, 10.0, 0.0)),
                RigidBody3DDesc::default(),
                Collider3DDesc {
                    shape: Collider3DShape::Ball(0.5),
                    ..Default::default()
                },
            ),
        )
        .unwrap();

    let dt = 1.0 / 60.0;
    for _ in 0..60 {
        physics.step(dt, &mut scene, &mut signals);
    }

    assert_eq!(physics.body_count(), 2);
    assert_eq!(physics.collider_count(), 1);

    let y_body_only = scene.world.get::<&Transform>(body_only).unwrap().position.y;
    let y_with_col = scene
        .world
        .get::<&Transform>(with_collider)
        .unwrap()
        .position
        .y;

    // Symplectic Euler over 1s under g = -9.81 falls roughly 4.9 - 5.0m.
    assert!(y_body_only < 5.5 && y_body_only > 4.5, "got {y_body_only}");
    assert!(y_with_col < 5.5 && y_with_col > 4.5, "got {y_with_col}");
    assert!((y_body_only - y_with_col).abs() < 1e-2);
}

#[test]
fn test_3d_box_collides_with_static_floor_and_emits_signals() {
    let mut scene = Scene::new("collision_3d");
    let mut signals = SignalBus::new();
    let mut physics = PhysicsWorld3D::new();

    // Static collider-only floor (no RigidBody3DDesc) must be treated as fixed.
    let floor = scene.spawn_entity("Floor");
    let floor_guid = scene.guid_of(floor).unwrap();
    scene
        .world
        .insert(
            floor,
            (
                Transform::from_position(Vec3::new(0.0, -0.5, 0.0)),
                Collider3DDesc {
                    shape: Collider3DShape::Cuboid(Vec3::new(10.0, 0.5, 10.0)),
                    restitution: 0.0,
                    friction: 0.6,
                    is_sensor: false,
                },
            ),
        )
        .unwrap();

    let box_entity = scene.spawn_entity("FallingBox");
    let box_guid = scene.guid_of(box_entity).unwrap();
    scene
        .world
        .insert(
            box_entity,
            (
                Transform::from_position(Vec3::new(0.0, 2.0, 0.0)),
                RigidBody3DDesc {
                    body_type: BodyType::Dynamic,
                    mass: 2.0,
                    ..Default::default()
                },
                Collider3DDesc {
                    shape: Collider3DShape::Cuboid(Vec3::splat(0.5)),
                    restitution: 0.0,
                    friction: 0.6,
                    is_sensor: false,
                },
            ),
        )
        .unwrap();

    let mut saw_box_enter = false;
    let mut saw_floor_enter = false;
    for _ in 0..120 {
        physics.step(1.0 / 60.0, &mut scene, &mut signals);
        for ev in signals.drain() {
            if ev.name == "physics.collision_enter" {
                if ev.sender == Some(box_guid) && ev.payload == SignalPayload::Entity(floor_guid) {
                    saw_box_enter = true;
                }
                if ev.sender == Some(floor_guid) && ev.payload == SignalPayload::Entity(box_guid) {
                    saw_floor_enter = true;
                }
            }
        }
    }

    assert!(saw_box_enter, "expected collision_enter from box");
    assert!(saw_floor_enter, "expected collision_enter from floor");

    let box_y = scene.world.get::<&Transform>(box_entity).unwrap().position.y;
    let floor_y = scene.world.get::<&Transform>(floor).unwrap().position.y;
    assert!(
        (box_y - 0.5).abs() < 0.05,
        "box should rest on floor top at y=0.5, got {box_y}"
    );
    assert!((floor_y - (-0.5)).abs() < 1e-6, "floor must not move");

    // Disable the floor and verify collision_exit fires with preserved GUID.
    *scene.world.get::<&mut Active>(floor).unwrap() = Active(false);
    physics.step(1.0 / 60.0, &mut scene, &mut signals);
    let exit_events = signals.drain();
    assert!(
        exit_events
            .iter()
            .any(|ev| ev.name == "physics.collision_exit"),
        "expected collision_exit when floor is deactivated"
    );
}

#[test]
fn test_3d_impulse_and_linear_velocity() {
    let mut scene = Scene::new("impulse_3d");
    let mut signals = SignalBus::new();
    let mut physics = PhysicsWorld3D::with_gravity(Vec3::ZERO);

    let dyn_ent = scene.spawn_entity("Dynamic");
    scene
        .world
        .insert(
            dyn_ent,
            (
                Transform::default(),
                RigidBody3DDesc {
                    body_type: BodyType::Dynamic,
                    mass: 2.0,
                    linear_damping: 0.0,
                    gravity_scale: 0.0,
                    ..Default::default()
                },
                Collider3DDesc {
                    shape: Collider3DShape::Ball(0.5),
                    ..Default::default()
                },
            ),
        )
        .unwrap();

    let fixed_ent = scene.spawn_entity("Fixed");
    scene
        .world
        .insert(
            fixed_ent,
            (
                Transform::from_position(Vec3::new(0.0, -5.0, 0.0)),
                RigidBody3DDesc {
                    body_type: BodyType::Fixed,
                    ..Default::default()
                },
            ),
        )
        .unwrap();

    physics.sync_from_scene(&scene);
    assert!(!physics.apply_impulse(fixed_ent, Vec3::X));
    assert!(!physics.set_linear_velocity(fixed_ent, Vec3::X));
    assert!(physics.apply_impulse(dyn_ent, Vec3::new(10.0, 0.0, 0.0)));

    // J = 10, m = 2 => v = 5 m/s along +X => after 0.5s x ~= 2.5m.
    for _ in 0..30 {
        physics.step(1.0 / 60.0, &mut scene, &mut signals);
    }
    let pos_after_impulse = scene.world.get::<&Transform>(dyn_ent).unwrap().position;
    assert!(
        (pos_after_impulse.x - 2.5).abs() < 0.05,
        "expected x ~= 2.5, got {}",
        pos_after_impulse.x
    );

    assert!(physics.set_linear_velocity(dyn_ent, Vec3::new(0.0, 4.0, 0.0)));
    for _ in 0..30 {
        physics.step(1.0 / 60.0, &mut scene, &mut signals);
    }
    let pos_after_vel = scene.world.get::<&Transform>(dyn_ent).unwrap().position;
    assert!(
        (pos_after_vel.y - 2.0).abs() < 0.05,
        "expected y ~= 2.0, got {}",
        pos_after_vel.y
    );
}

#[test]
fn test_3d_raycast_scales_and_shapes() {
    let mut scene = Scene::new("raycast_3d");
    let mut physics = PhysicsWorld3D::new();

    // Non-uniformly scaled cuboid: half-extents (0.5, 0.5, 0.5) * scale (4, 2, 1) => (2, 1, 0.5).
    let wall = scene.spawn_entity("Wall");
    let wall_guid = scene.guid_of(wall).unwrap();
    scene
        .world
        .insert(
            wall,
            (
                Transform::from_pos_rot_scale(
                    Vec3::new(0.0, 0.0, -5.0),
                    Quat::IDENTITY,
                    Vec3::new(4.0, 2.0, 1.0),
                ),
                Collider3DDesc {
                    shape: Collider3DShape::Cuboid(Vec3::splat(0.5)),
                    ..Default::default()
                },
            ),
        )
        .unwrap();

    // Zero scale must be clamped gracefully instead of panicking or producing NaN.
    let tiny = scene.spawn_entity("Tiny");
    scene
        .world
        .insert(
            tiny,
            (
                Transform::from_pos_rot_scale(Vec3::new(10.0, 0.0, 0.0), Quat::IDENTITY, Vec3::ZERO),
                Collider3DDesc {
                    shape: Collider3DShape::CapsuleY {
                        half_height: 1.0,
                        radius: 0.5,
                    },
                    ..Default::default()
                },
            ),
        )
        .unwrap();

    // Raycast immediately after sync_from_scene (without stepping).
    physics.sync_from_scene(&scene);

    let hit = physics
        .raycast(Vec3::ZERO, Vec3::new(0.0, 0.0, -3.0), 20.0)
        .expect("expected ray hit on wall");
    assert_eq!(hit.entity, wall);
    assert_eq!(hit.guid, Some(wall_guid));
    assert!((hit.toi - 4.5).abs() < 1e-3, "got toi={}", hit.toi);
    assert!((hit.point - Vec3::new(0.0, 0.0, -4.5)).length() < 1e-3);
    assert!((hit.normal - Vec3::Z).length() < 1e-3);

    // Offset inside scaled width (+1.8 < 2.0) must still hit.
    assert!(physics
        .raycast(Vec3::new(1.8, 0.0, 0.0), Vec3::NEG_Z, 20.0)
        .is_some());
    // Short max_dist misses.
    assert!(physics.raycast(Vec3::ZERO, Vec3::NEG_Z, 4.0).is_none());
    // Opposite direction misses.
    assert!(physics.raycast(Vec3::ZERO, Vec3::Z, 20.0).is_none());
    // Zero-length direction returns None safely.
    assert!(physics.raycast(Vec3::ZERO, Vec3::ZERO, 20.0).is_none());
}

#[test]
fn test_3d_kinematic_active_swap_and_reset() {
    let mut scene = Scene::new("kinematic_reset_3d");
    let mut signals = SignalBus::new();
    let mut physics = PhysicsWorld3D::with_gravity(Vec3::new(0.0, -5.0, 0.0));

    let plat = scene.spawn_entity("Platform");
    scene
        .world
        .insert(
            plat,
            (
                Transform::from_position(Vec3::new(0.0, 0.0, 0.0)),
                RigidBody3DDesc {
                    body_type: BodyType::KinematicPosition,
                    ..Default::default()
                },
                Collider3DDesc {
                    shape: Collider3DShape::Cuboid(Vec3::new(2.0, 0.25, 2.0)),
                    ..Default::default()
                },
            ),
        )
        .unwrap();

    physics.sync_from_scene(&scene);
    scene.world.get::<&mut Transform>(plat).unwrap().position = Vec3::new(5.0, 0.0, 0.0);
    physics.step(1.0 / 60.0, &mut scene, &mut signals);

    // Transform stays owned by scene for kinematic body, and Rapier moved to the target.
    assert_eq!(
        scene.world.get::<&Transform>(plat).unwrap().position,
        Vec3::new(5.0, 0.0, 0.0)
    );
    let hit = physics
        .raycast(Vec3::new(5.0, 5.0, 0.0), Vec3::NEG_Y, 10.0)
        .expect("kinematic platform should move in Rapier");
    assert_eq!(hit.entity, plat);

    // Despawn old entity and spawn replacement in the same sync cycle (tests handle index reuse).
    scene.despawn_recursive(plat);
    let replacement = scene.spawn_entity("Replacement");
    scene
        .world
        .insert(
            replacement,
            (
                Transform::from_position(Vec3::new(-3.0, 0.0, 0.0)),
                Collider3DDesc {
                    shape: Collider3DShape::Ball(1.0),
                    ..Default::default()
                },
            ),
        )
        .unwrap();
    physics.sync_from_scene(&scene);
    let hit_repl = physics
        .raycast(Vec3::new(-3.0, 5.0, 0.0), Vec3::NEG_Y, 10.0)
        .expect("replacement collider should be immediately queryable");
    assert_eq!(hit_repl.entity, replacement);

    physics.reset();
    assert_eq!(physics.body_count(), 0);
    assert_eq!(physics.collider_count(), 0);
    assert_eq!(physics.gravity(), Vec3::new(0.0, -5.0, 0.0));
    assert!(physics
        .raycast(Vec3::new(-3.0, 5.0, 0.0), Vec3::NEG_Y, 10.0)
        .is_none());
}

#[test]
fn test_2d_gravity_collision_raycast_point_query_and_reset() {
    let mut scene = Scene::new("world_2d");
    let mut signals = SignalBus::new();
    let mut physics = PhysicsWorld2D::new();

    let floor = scene.spawn_entity("Floor2D");
    let floor_guid = scene.guid_of(floor).unwrap();
    scene
        .world
        .insert(
            floor,
            (
                Transform::from_position(Vec3::new(0.0, -0.5, -2.5)),
                Collider2DDesc {
                    shape: Collider2DShape::Cuboid(Vec2::new(10.0, 0.5)),
                    restitution: 0.0,
                    friction: 0.5,
                    is_sensor: false,
                },
            ),
        )
        .unwrap();

    let ball = scene.spawn_entity("Ball2D");
    let ball_guid = scene.guid_of(ball).unwrap();
    scene
        .world
        .insert(
            ball,
            (
                Transform::from_pos_rot_scale(
                    Vec3::new(0.0, 3.0, 4.25),
                    Quat::from_rotation_z(0.5),
                    Vec3::ONE,
                ),
                RigidBody2DDesc {
                    body_type: BodyType::Dynamic,
                    mass: 1.0,
                    ..Default::default()
                },
                Collider2DDesc {
                    shape: Collider2DShape::Ball(0.5),
                    restitution: 0.0,
                    friction: 0.5,
                    is_sensor: false,
                },
            ),
        )
        .unwrap();

    let mut saw_enter = false;
    for _ in 0..120 {
        physics.step(1.0 / 60.0, &mut scene, &mut signals);
        for ev in signals.drain() {
            if ev.name == "physics.collision_enter"
                && ev.sender == Some(ball_guid)
                && ev.payload == SignalPayload::Entity(floor_guid)
            {
                saw_enter = true;
            }
        }
    }

    assert!(saw_enter, "expected 2D collision_enter signal");
    let ball_tf = *scene.world.get::<&Transform>(ball).unwrap();
    assert!(
        (ball_tf.position.y - 0.5).abs() < 0.05,
        "ball should rest at y=0.5, got {}",
        ball_tf.position.y
    );
    // Z coordinate must remain untouched for sprite layering.
    assert!((ball_tf.position.z - 4.25).abs() < 1e-6);

    let hit = physics
        .raycast_2d(Vec2::new(0.0, 5.0), Vec2::new(0.0, -1.0), 10.0)
        .expect("expected 2D raycast hit on ball");
    assert_eq!(hit.entity, ball);
    assert_eq!(hit.guid, Some(ball_guid));
    assert!((hit.point.y - 1.0).abs() < 0.06, "got hit.point={:?}", hit.point);
    assert!((hit.normal - Vec2::Y).length() < 0.1);

    let inside_ball = physics.point_query_2d(Vec2::new(ball_tf.position.x, ball_tf.position.y));
    assert_eq!(inside_ball, vec![ball]);
    let inside_floor = physics.point_query_2d(Vec2::new(0.0, -0.5));
    assert_eq!(inside_floor, vec![floor]);
    assert!(physics.point_query_2d(Vec2::new(50.0, 50.0)).is_empty());

    // Impulse & velocity in 2D.
    physics.set_gravity(Vec2::ZERO);
    assert!(physics.set_linear_velocity(ball, Vec2::ZERO));
    assert!(physics.apply_impulse(ball, Vec2::new(4.0, 0.0)));
    for _ in 0..30 {
        physics.step(1.0 / 60.0, &mut scene, &mut signals);
    }
    let moved_x = scene.world.get::<&Transform>(ball).unwrap().position.x;
    assert!(moved_x > 1.5, "expected ball to move right, got {moved_x}");

    physics.reset();
    assert_eq!(physics.body_count(), 0);
    assert_eq!(physics.collider_count(), 0);
    assert_eq!(physics.gravity(), Vec2::ZERO);
    assert!(physics.point_query_2d(Vec2::new(0.0, -0.5)).is_empty());
}
