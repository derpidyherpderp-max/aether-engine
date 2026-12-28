use aether_core::{FieldValue, Reflect};
use aether_scene::{
    from_ron_string, instantiate_prefab, load_prefab_ron, load_scene_ron, save_prefab_ron,
    save_scene_ron, to_ron_string, Active, AudioListenerTag, AudioSourceDesc, BlueprintRef,
    BodyType, CameraComponent, CameraProjection, Collider2DDesc, Collider2DShape, Collider3DDesc,
    Collider3DShape, CommandHistory, EditorCommand, GlobalTransform, LayerMask, LightComponent,
    LightKind, MaterialData, MeshRenderer, MeshSource, Name, PrefabData, PrefabInstance,
    PrimitiveKind, RhaiScriptRef, RigidBody2DDesc, RigidBody3DDesc, Scene, SceneError,
    SceneSnapshot, Sprite2D, Tag, Transform,
};
use glam::{Quat, Vec2, Vec3};
use std::collections::HashMap;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_path(name: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("aether_scene_test_{nanos}_{name}"))
}

#[test]
fn transform_basis_and_euler_round_trip() {
    let mut t = Transform::default();
    assert_eq!(t.forward(), Vec3::NEG_Z);
    assert_eq!(t.right(), Vec3::X);
    assert_eq!(t.up(), Vec3::Y);

    let desired = Vec3::new(15.0, -45.0, 10.0);
    t.set_euler_degrees(desired);
    let actual = t.euler_degrees();
    assert!((actual - desired).length() < 1e-3, "got {actual:?}");

    // Turning +90 degrees yaw around +Y turns -Z forward toward -X in right-handed Y-up space.
    t.set_euler_degrees(Vec3::new(0.0, 90.0, 0.0));
    assert!((t.forward() - Vec3::NEG_X).length() < 1e-4);
}

#[test]
fn component_reflection_coverage() {
    let mut t = Transform::default();
    assert!(t.set_field("position", FieldValue::Vec3(Vec3::new(1.0, 2.0, 3.0))));
    assert!(t.set_field("scale", FieldValue::Vec3(Vec3::splat(2.0))));
    assert_eq!(t.get_field("position"), Some(FieldValue::Vec3(Vec3::new(1.0, 2.0, 3.0))));

    let mut m = MaterialData::default();
    assert!(m.set_field("metallic", FieldValue::Float(1.8)));
    assert_eq!(m.get_field("metallic"), Some(FieldValue::Float(1.0)));
    assert!(m.set_field("albedo_texture", FieldValue::String("tex/brick.png".into())));
    assert_eq!(m.albedo_texture.as_deref(), Some("tex/brick.png"));
    assert!(m.set_field("emissive", FieldValue::Vec3(Vec3::new(0.2, 0.3, 0.4))));
    assert_eq!(m.emissive, [0.2, 0.3, 0.4]);

    let mut l = LightComponent {
        kind: LightKind::Spot {
            range: 10.0,
            inner_deg: 15.0,
            outer_deg: 30.0,
        },
        ..Default::default()
    };
    assert!(l.set_field("range", FieldValue::Float(25.0)));
    assert_eq!(l.get_field("range"), Some(FieldValue::Float(25.0)));
    assert!(l.set_field("outer_deg", FieldValue::Float(45.0)));
    assert_eq!(l.get_field("outer_deg"), Some(FieldValue::Float(45.0)));

    let mut c = CameraComponent::default();
    assert!(c.set_field("fov_y_deg", FieldValue::Float(75.0)));
    assert_eq!(c.get_field("fov_y_deg"), Some(FieldValue::Float(75.0)));
    assert_eq!(c.get_field("ortho_size"), None);

    let mut s = Sprite2D::default();
    assert!(s.set_field("z_order", FieldValue::Int(12)));
    assert!(s.set_field("flip_x", FieldValue::Bool(true)));
    assert_eq!(s.get_field("z_order"), Some(FieldValue::Int(12)));
    assert_eq!(s.get_field("flip_x"), Some(FieldValue::Bool(true)));
}

#[test]
fn hierarchy_cycle_prevention_and_despawn_recursive() {
    let mut scene = Scene::new("CycleTest");
    let a = scene.spawn_entity("A");
    let b = scene.spawn_entity("B");
    let c = scene.spawn_entity("C");

    assert!(matches!(scene.set_parent(a, Some(a)), Err(SceneError::SelfParent(_))));
    scene.set_parent(b, Some(a)).unwrap();
    scene.set_parent(c, Some(b)).unwrap();

    // Direct and indirect ancestor cycles must be rejected.
    assert!(matches!(
        scene.set_parent(a, Some(b)),
        Err(SceneError::CycleDetected { .. })
    ));
    assert!(matches!(
        scene.set_parent(a, Some(c)),
        Err(SceneError::CycleDetected { .. })
    ));

    assert_eq!(scene.roots(), &[a]);
    assert_eq!(scene.children_of(a), vec![b]);
    assert_eq!(scene.children_of(b), vec![c]);
    assert_eq!(scene.parent_of(c), Some(b));

    let dup = scene.duplicate_subtree(a).unwrap();
    assert_eq!(scene.entity_count(), 6);
    assert_eq!(scene.children_of(dup).len(), 1);
    assert_eq!(scene.world.get::<&Name>(dup).unwrap().0, "A (Copy)");

    scene.despawn_recursive(a);
    assert_eq!(scene.entity_count(), 3);
    assert!(!scene.is_alive(a));
    assert!(!scene.is_alive(b));
    assert!(!scene.is_alive(c));
    assert_eq!(scene.roots(), &[dup]);
}

#[test]
fn bfs_global_transform_propagation() {
    let mut scene = Scene::new("Transforms");
    let root = scene.spawn_entity("Root");
    let child = scene.spawn_entity("Child");
    let grandchild = scene.spawn_entity("Grandchild");

    scene.set_parent(child, Some(root)).unwrap();
    scene.set_parent(grandchild, Some(child)).unwrap();

    scene
        .world
        .insert_one(
            root,
            Transform::from_pos_rot_scale(
                Vec3::new(10.0, 0.0, 0.0),
                Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
                Vec3::splat(2.0),
            ),
        )
        .unwrap();
    scene
        .world
        .insert_one(child, Transform::from_position(Vec3::new(0.0, 0.0, -5.0)))
        .unwrap();
    scene
        .world
        .insert_one(grandchild, Transform::from_position(Vec3::new(0.0, 3.0, 0.0)))
        .unwrap();

    scene.propagate_transforms();

    // Child local (0,0,-5) scaled by 2 => (0,0,-10), rotated +90° around Y => (-10,0,0), translated by (10,0,0) => (0,0,0).
    let child_world = scene
        .world
        .get::<&GlobalTransform>(child)
        .unwrap()
        .0
        .transform_point3(Vec3::ZERO);
    assert!((child_world - Vec3::ZERO).length() < 1e-4, "got {child_world:?}");

    // Grandchild adds local +3Y scaled by 2 => (0, 6, 0).
    let grandchild_world = scene
        .world
        .get::<&GlobalTransform>(grandchild)
        .unwrap()
        .0
        .transform_point3(Vec3::ZERO);
    assert!(
        (grandchild_world - Vec3::new(0.0, 6.0, 0.0)).length() < 1e-4,
        "got {grandchild_world:?}"
    );
}

#[test]
fn ron_round_trip_preserves_every_component_and_hierarchy() {
    let mut scene = Scene::new("FullRoundTrip");
    let root = scene.spawn_entity("Hero");
    let cam = scene.spawn_entity("MainCamera");
    scene.set_parent(cam, Some(root)).unwrap();

    let mesh = MeshRenderer {
        mesh: MeshSource::Primitive(PrimitiveKind::Torus),
        material: MaterialData {
            base_color: [0.2, 0.6, 0.9, 1.0],
            metallic: 0.85,
            roughness: 0.2,
            emissive: [0.1, 0.0, 0.2],
            emissive_strength: 2.5,
            albedo_texture: Some("textures/albedo.png".into()),
        },
        cast_shadows: true,
        visible: true,
    };
    let rb3d = RigidBody3DDesc {
        body_type: BodyType::Dynamic,
        mass: 3.5,
        linear_damping: 0.1,
        angular_damping: 0.2,
        gravity_scale: 1.0,
        lock_rotations: true,
    };
    let col3d = Collider3DDesc {
        shape: Collider3DShape::CapsuleY {
            half_height: 0.75,
            radius: 0.3,
        },
        restitution: 0.4,
        friction: 0.6,
        is_sensor: false,
    };
    let rb2d = RigidBody2DDesc {
        body_type: BodyType::KinematicPosition,
        mass: 2.0,
        linear_damping: 0.05,
        angular_damping: 0.1,
        gravity_scale: 0.5,
        lock_rotation: false,
    };
    let col2d = Collider2DDesc {
        shape: Collider2DShape::Ball(1.25),
        restitution: 0.3,
        friction: 0.7,
        is_sensor: true,
    };
    let light = LightComponent {
        kind: LightKind::Point { range: 18.0 },
        color: [1.0, 0.9, 0.7],
        intensity: 4.0,
        cast_shadows: false,
    };
    let sprite = Sprite2D {
        texture: Some("sprites/hero.png".into()),
        color: [1.0, 0.9, 0.8, 0.7],
        size: Vec2::new(2.0, 3.0),
        pivot: Vec2::new(0.5, 0.0),
        z_order: 5,
        flip_x: true,
        flip_y: false,
        uv_rect: [0.0, 0.0, 0.5, 0.5],
    };
    let bp = BlueprintRef {
        path: "blueprints/hero.bp.ron".into(),
        enabled: true,
    };
    let rhai = RhaiScriptRef {
        path: "scripts/hero.rhai".into(),
        enabled: false,
    };
    let audio = AudioSourceDesc {
        clip: "audio/theme.wav".into(),
        volume: 0.8,
        looping: true,
        spatial: true,
        play_on_start: true,
    };
    let mut overrides = HashMap::new();
    overrides.insert("transform.scale".into(), FieldValue::Vec3(Vec3::splat(1.5)));
    let prefab_inst = PrefabInstance {
        source: "prefabs/hero.prefab.ron".into(),
        overrides,
    };

    scene
        .world
        .insert(
            root,
            (
                Tag("Player".into()),
                Active(true),
                LayerMask(0b101),
                Transform::from_position(Vec3::new(1.0, 2.0, 3.0)),
                mesh.clone(),
                light,
                sprite.clone(),
                rb3d,
                col3d,
            ),
        )
        .unwrap();
    scene
        .world
        .insert(
            root,
            (
                rb2d,
                col2d,
                bp.clone(),
                rhai.clone(),
                audio.clone(),
                AudioListenerTag,
                prefab_inst.clone(),
            ),
        )
        .unwrap();

    let cam_comp = CameraComponent {
        projection: CameraProjection::Perspective { fov_y_deg: 65.0 },
        near: 0.05,
        far: 500.0,
        is_primary: true,
        clear_color: [0.02, 0.03, 0.05, 1.0],
    };
    scene
        .world
        .insert(cam, (Transform::from_position(Vec3::new(0.0, 2.0, 8.0)), cam_comp))
        .unwrap();
    scene.propagate_transforms();

    let ron_str = to_ron_string(&scene).unwrap();
    let from_str = from_ron_string(&ron_str).unwrap();
    assert_eq!(from_str.name, "FullRoundTrip");
    assert_eq!(from_str.entity_count(), 2);

    let file_path = temp_path("scene.aether.ron");
    save_scene_ron(&scene, &file_path).unwrap();
    let loaded = load_scene_ron(&file_path).unwrap();
    let _ = fs::remove_file(&file_path);

    let loaded_root = loaded.find_by_name("Hero").unwrap();
    let loaded_cam = loaded.find_by_name("MainCamera").unwrap();
    assert_eq!(loaded.parent_of(loaded_cam), Some(loaded_root));
    assert_eq!(loaded.guid_of(loaded_root), scene.guid_of(root));
    assert_eq!(*loaded.world.get::<&Tag>(loaded_root).unwrap(), Tag("Player".into()));
    assert_eq!(*loaded.world.get::<&LayerMask>(loaded_root).unwrap(), LayerMask(0b101));
    assert_eq!(*loaded.world.get::<&MeshRenderer>(loaded_root).unwrap(), mesh);
    assert_eq!(*loaded.world.get::<&LightComponent>(loaded_root).unwrap(), light);
    assert_eq!(*loaded.world.get::<&Sprite2D>(loaded_root).unwrap(), sprite);
    assert_eq!(*loaded.world.get::<&RigidBody3DDesc>(loaded_root).unwrap(), rb3d);
    assert_eq!(*loaded.world.get::<&Collider3DDesc>(loaded_root).unwrap(), col3d);
    assert_eq!(*loaded.world.get::<&RigidBody2DDesc>(loaded_root).unwrap(), rb2d);
    assert_eq!(*loaded.world.get::<&Collider2DDesc>(loaded_root).unwrap(), col2d);
    assert_eq!(*loaded.world.get::<&BlueprintRef>(loaded_root).unwrap(), bp);
    assert_eq!(*loaded.world.get::<&RhaiScriptRef>(loaded_root).unwrap(), rhai);
    assert_eq!(*loaded.world.get::<&AudioSourceDesc>(loaded_root).unwrap(), audio);
    assert!(loaded.world.get::<&AudioListenerTag>(loaded_root).is_ok());
    assert_eq!(*loaded.world.get::<&PrefabInstance>(loaded_root).unwrap(), prefab_inst);

    let (prim_e, _, prim_cam) = loaded.primary_camera().unwrap();
    assert_eq!(prim_e, loaded_cam);
    assert_eq!(prim_cam, cam_comp);
}

#[test]
fn prefab_save_load_and_instantiate_with_overrides() {
    let mut source_scene = Scene::new("Authoring");
    let turret = source_scene.spawn_entity("Turret");
    let barrel = source_scene.spawn_entity("Barrel");
    source_scene.set_parent(barrel, Some(turret)).unwrap();
    source_scene
        .world
        .insert_one(turret, MeshRenderer::default())
        .unwrap();
    source_scene
        .world
        .insert_one(barrel, Transform::from_position(Vec3::new(0.0, 1.0, -1.0)))
        .unwrap();

    let mut prefab = PrefabData::from_subtree(&source_scene, turret, "Turret").unwrap();
    prefab.source_path = Some("prefabs/turret.prefab.ron".into());
    let path = temp_path("turret.prefab.ron");
    save_prefab_ron(&prefab, &path).unwrap();
    let loaded_prefab = load_prefab_ron(&path).unwrap();
    let _ = fs::remove_file(&path);

    let mut game_scene = Scene::new("Game");
    let mut overrides_a = HashMap::new();
    overrides_a.insert("name".into(), FieldValue::String("Turret_A".into()));
    overrides_a.insert(
        "transform.position".into(),
        FieldValue::Vec3(Vec3::new(5.0, 0.0, 0.0)),
    );
    overrides_a.insert(
        "material.base_color".into(),
        FieldValue::Color([1.0, 0.0, 0.0, 1.0]),
    );
    overrides_a.insert("metallic".into(), FieldValue::Float(0.9));

    let inst_a = instantiate_prefab(&mut game_scene, &loaded_prefab, &overrides_a).unwrap();
    let inst_b = instantiate_prefab(&mut game_scene, &loaded_prefab, &HashMap::new()).unwrap();

    assert_ne!(game_scene.guid_of(inst_a), game_scene.guid_of(inst_b));
    assert_eq!(game_scene.entity_count(), 4);
    assert_eq!(game_scene.world.get::<&Name>(inst_a).unwrap().0, "Turret_A");
    assert_eq!(
        game_scene.world.get::<&Transform>(inst_a).unwrap().position,
        Vec3::new(5.0, 0.0, 0.0)
    );
    let mat = &game_scene.world.get::<&MeshRenderer>(inst_a).unwrap().material;
    assert_eq!(mat.base_color, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(mat.metallic, 0.9);

    let barrel_a = game_scene.children_of(inst_a)[0];
    let barrel_world = game_scene
        .world
        .get::<&GlobalTransform>(barrel_a)
        .unwrap()
        .0
        .transform_point3(Vec3::ZERO);
    assert!((barrel_world - Vec3::new(5.0, 1.0, -1.0)).length() < 1e-4);
}

#[test]
fn undo_redo_commands_and_pie_snapshot() {
    let mut scene = Scene::new("Editor");
    let a = scene.spawn_entity("Alpha");
    let b = scene.spawn_entity("Beta");
    let guid_a = scene.guid_of(a).unwrap();
    let guid_b = scene.guid_of(b).unwrap();

    let mut history = CommandHistory::new(2);

    // 1. SetTransform
    let t0 = Transform::default();
    let t1 = Transform::from_position(Vec3::new(4.0, 5.0, 6.0));
    scene.world.insert_one(a, t1).unwrap();
    scene.propagate_transforms();
    history.push(EditorCommand::SetTransform {
        entity: guid_a,
        before: t0,
        after: t1,
    });

    // 2. RenameEntity
    scene.world.insert_one(a, Name("AlphaRenamed".into())).unwrap();
    history.push(EditorCommand::RenameEntity {
        entity: guid_a,
        before: "Alpha".into(),
        after: "AlphaRenamed".into(),
    });

    // 3. ReparentEntity (pushes out SetTransform due to max_len = 2)
    scene.set_parent(b, Some(a)).unwrap();
    history.push(EditorCommand::ReparentEntity {
        entity: guid_b,
        before: None,
        after: Some(guid_a),
    });

    assert_eq!(history.undo_len(), 2);
    assert_eq!(history.undo(&mut scene).as_deref(), Some("Reparent Entity"));
    assert_eq!(scene.parent_of(b), None);

    assert_eq!(history.undo(&mut scene).as_deref(), Some("Rename Entity"));
    assert_eq!(scene.world.get::<&Name>(a).unwrap().0, "Alpha");
    assert!(!history.can_undo());
    assert!(history.can_redo());

    assert_eq!(history.redo(&mut scene).as_deref(), Some("Rename Entity"));
    assert_eq!(scene.world.get::<&Name>(a).unwrap().0, "AlphaRenamed");

    // PIE Snapshot capture -> play mutations -> restore
    let pie_snap = SceneSnapshot::capture(&scene);
    scene.despawn_recursive(b);
    scene.world.insert_one(a, Transform::from_position(Vec3::splat(99.0))).unwrap();
    assert_eq!(scene.entity_count(), 1);

    let restored = pie_snap.restore();
    assert_eq!(restored.entity_count(), 2);
    let restored_a = restored.entity_by_guid(guid_a).unwrap();
    assert_eq!(
        restored.world.get::<&Transform>(restored_a).unwrap().position,
        Vec3::new(4.0, 5.0, 6.0)
    );
    assert!(restored.entity_by_guid(guid_b).is_some());

    // Snapshot command undo/redo
    let snap_before = SceneSnapshot::capture(&restored);
    let mut live = snap_before.restore();
    live.spawn_entity("TempSpawned");
    let snap_after = SceneSnapshot::capture(&live);
    history.push(EditorCommand::Snapshot {
        label: "Spawn Temp".into(),
        before: snap_before,
        after: snap_after,
    });
    assert!(!history.can_redo());
    assert_eq!(history.undo(&mut live).as_deref(), Some("Spawn Temp"));
    assert_eq!(live.entity_count(), 2);
    assert_eq!(history.redo(&mut live).as_deref(), Some("Spawn Temp"));
    assert_eq!(live.entity_count(), 3);
}
