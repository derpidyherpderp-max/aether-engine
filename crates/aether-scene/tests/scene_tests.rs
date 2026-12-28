use aether_core::{FieldValue, Reflect};
use aether_scene::{
    apply_all_overrides_to_prefab, apply_override_to_prefab, compute_prefab_diff,
    create_prefab_variant, from_ron_string, instantiate_prefab, load_prefab_ron, load_scene_ron,
    revert_all_prefab_overrides, revert_prefab_field, save_prefab_ron, save_scene_ron,
    to_ron_string, Active, AudioListenerTag, AudioSourceDesc, BlueprintRef, BodyType,
    CameraComponent, CameraProjection, Collider2DDesc, Collider2DShape, Collider3DDesc,
    Collider3DShape, CommandHistory, EditorCommand, GlobalTransform, LayerMask, Light2D,
    Light2DKind, LightComponent, LightKind, MaterialData, MeshRenderer, MeshSource, Name,
    PrefabData, PrefabInstance, PrimitiveKind, RhaiScriptRef, RigidBody2DDesc, RigidBody3DDesc,
    Scene, SceneError, SceneSnapshot, SequencePlayerRef, SkinnedMesh, Sprite2D, Tag, Tilemap2D,
    Transform,
};
use glam::{Mat4, Quat, Vec2, Vec3};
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
            shader_graph: Some("materials/glow.matgraph.ron".into()),
            normal_texture: Some("textures/normal.png".into()),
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

#[test]
fn m1_assets_backward_compat_load() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let demo_3d_path = manifest_dir.join("../../examples/showcase/assets/scenes/demo_3d.aether.ron");
    let demo_2d_path = manifest_dir.join("../../examples/showcase/assets/scenes/demo_2d.aether.ron");
    let crate_prefab_path =
        manifest_dir.join("../../examples/showcase/assets/prefabs/physics_crate.prefab.ron");

    let demo_3d = load_scene_ron(&demo_3d_path).expect("M1 demo_3d scene must load seamlessly");
    assert!(demo_3d.entity_count() > 5);
    assert!(demo_3d.primary_camera().is_some());

    let demo_2d = load_scene_ron(&demo_2d_path).expect("M1 demo_2d scene must load seamlessly");
    assert!(demo_2d.entity_count() > 0);

    let crate_prefab =
        load_prefab_ron(&crate_prefab_path).expect("M1 physics_crate prefab must load seamlessly");
    assert_eq!(crate_prefab.base_prefab, None);
    assert!(crate_prefab.variant_overrides.is_empty());
    assert!(!crate_prefab.entities.is_empty());
    let mat = &crate_prefab.entities[0]
        .mesh_renderer
        .as_ref()
        .unwrap()
        .material;
    assert_eq!(mat.shader_graph, None);
    assert_eq!(mat.normal_texture, None);
}

#[test]
fn m2_material_reflect_and_components_round_trip_and_duplicate() {
    let mut mat = MaterialData::default();
    assert!(mat.set_field(
        "shader_graph",
        FieldValue::String("materials/neon.matgraph.ron".into())
    ));
    assert!(mat.set_field(
        "normal_texture",
        FieldValue::String("textures/stone_n.png".into())
    ));
    assert_eq!(
        mat.get_field("shader_graph"),
        Some(FieldValue::String("materials/neon.matgraph.ron".into()))
    );
    assert_eq!(
        mat.get_field("normal_texture"),
        Some(FieldValue::String("textures/stone_n.png".into()))
    );
    assert!(mat.set_field("shader_graph", FieldValue::String(String::new())));
    assert_eq!(mat.shader_graph, None);

    let mut light2d = Light2D {
        kind: Light2DKind::Spot {
            direction_deg: 30.0,
            cone_deg: 45.0,
        },
        color: [0.3, 0.8, 1.0],
        intensity: 2.5,
        radius: 9.0,
        falloff: 1.2,
        cast_shadows: true,
    };
    assert!(light2d.set_field("direction_deg", FieldValue::Float(-60.0)));
    assert!(light2d.set_field("cone_deg", FieldValue::Float(70.0)));
    assert!(light2d.set_field("radius", FieldValue::Float(12.0)));
    assert_eq!(light2d.get_field("direction_deg"), Some(FieldValue::Float(-60.0)));
    assert_eq!(light2d.get_field("cone_deg"), Some(FieldValue::Float(70.0)));
    assert_eq!(light2d.get_field("radius"), Some(FieldValue::Float(12.0)));

    let mut tilemap = Tilemap2D::new(6, 4, 2.0);
    tilemap.z_order = -3;
    tilemap.set_tile(1, 1, 1);
    tilemap.set_tile(2, 1, 1);

    let skinned = SkinnedMesh {
        skeleton_asset: "meshes/hero.skel.ron".into(),
        animator_asset: Some("anim/hero.animctrl.ron".into()),
        active_clip: Some("Run".into()),
        speed: 1.25,
        playing: true,
        blend_param: 0.65,
        bone_matrices: vec![Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0))],
    };

    let seq = SequencePlayerRef {
        path: "sequences/intro.seq.ron".into(),
        playing: true,
        looping: false,
        time: 1.75,
    };

    let mut scene = Scene::new("M2Components");
    let e = scene.spawn_entity("Actor2D3D");
    scene
        .world
        .insert(e, (tilemap.clone(), light2d, skinned.clone(), seq.clone()))
        .unwrap();

    // Duplicate preserves every component including skipped runtime bone_matrices.
    let dup = scene.duplicate_subtree(e).unwrap();
    assert_eq!(*scene.world.get::<&Tilemap2D>(dup).unwrap(), tilemap);
    assert_eq!(*scene.world.get::<&Light2D>(dup).unwrap(), light2d);
    assert_eq!(
        scene.world.get::<&SkinnedMesh>(dup).unwrap().bone_matrices.len(),
        1
    );
    assert_eq!(*scene.world.get::<&SequencePlayerRef>(dup).unwrap(), seq);

    // RON round-trip persists all serialized fields and skips bone_matrices.
    let ron_str = to_ron_string(&scene).unwrap();
    let loaded = from_ron_string(&ron_str).unwrap();
    let le = loaded.find_by_name("Actor2D3D").unwrap();
    assert_eq!(*loaded.world.get::<&Tilemap2D>(le).unwrap(), tilemap);
    assert_eq!(*loaded.world.get::<&Light2D>(le).unwrap(), light2d);
    let loaded_skinned = loaded.world.get::<&SkinnedMesh>(le).unwrap();
    assert_eq!(loaded_skinned.skeleton_asset, skinned.skeleton_asset);
    assert_eq!(loaded_skinned.animator_asset, skinned.animator_asset);
    assert_eq!(loaded_skinned.active_clip, skinned.active_clip);
    assert_eq!(loaded_skinned.speed, skinned.speed);
    assert_eq!(loaded_skinned.playing, skinned.playing);
    assert_eq!(loaded_skinned.blend_param, skinned.blend_param);
    assert!(loaded_skinned.bone_matrices.is_empty());
    assert_eq!(*loaded.world.get::<&SequencePlayerRef>(le).unwrap(), seq);
}

#[test]
fn tilemap_auto_tile_flood_fill_coords_and_greedy_colliders() {
    let palette = Tilemap2D::default_palette();
    assert_eq!(palette.len(), 5);
    assert_eq!(palette[0].name, "Slate Stone");
    assert_eq!(palette[1].name, "Neon Cyan Trim");
    assert_eq!(palette[2].name, "Amber Brick");
    assert_eq!(palette[3].name, "Moss Platform");
    assert_eq!(palette[4].name, "Hazard Gold");
    for def in &palette {
        assert!(def.solid);
        assert!(def.auto_tile_group.is_some());
    }

    let mut tm = Tilemap2D::new(8, 6, 2.0);
    // Cross centered at (3, 3): Y-up means N=(3,4), E=(4,3), S=(3,2), W=(2,3).
    tm.set_tile(3, 3, 1);
    tm.set_tile(3, 4, 1);
    tm.set_tile(4, 3, 1);
    tm.set_tile(3, 2, 1);
    tm.set_tile(2, 3, 1);
    // Different group adjacent to N must not connect to id 1.
    tm.set_tile(4, 4, 2);

    let w = tm.width;
    let idx = |x: u32, y: u32| (y * w + x) as usize;
    assert_eq!(tm.auto_tile_masks[idx(3, 3)], 1 | 2 | 4 | 8);
    assert_eq!(tm.auto_tile_masks[idx(3, 4)], 4); // only S connects to (3,3)
    assert_eq!(tm.auto_tile_masks[idx(4, 3)], 8); // only W connects to (3,3)
    assert_eq!(tm.auto_tile_masks[idx(3, 2)], 1); // only N connects to (3,3)
    assert_eq!(tm.auto_tile_masks[idx(2, 3)], 2); // only E connects to (3,3)
    assert_eq!(tm.auto_tile_masks[idx(4, 4)], 0);

    // Clearing North neighbor updates center mask to E|S|W.
    tm.set_tile(3, 4, 0);
    assert_eq!(tm.auto_tile_masks[idx(3, 3)], 2 | 4 | 8);
    assert_eq!(tm.auto_tile_masks[idx(3, 4)], 0);

    // Coordinate conversion centered around local origin (0, 0).
    let c00 = tm.tile_to_local_center(0, 0);
    assert!((c00 - Vec2::new(-7.0, -5.0)).length() < 1e-4);
    assert_eq!(tm.world_to_tile(c00), Some((0, 0)));
    assert_eq!(tm.world_to_tile(tm.tile_to_local_center(7, 5)), Some((7, 5)));
    assert_eq!(tm.world_to_tile(Vec2::new(-100.0, 0.0)), None);
    assert_eq!(tm.world_to_tile(Vec2::new(8.01, 0.0)), None);

    // Flood fill on an enclosed 3x2 box.
    let mut fill_tm = Tilemap2D::new(6, 5, 1.0);
    for x in 0..6 {
        fill_tm.set_tile(x, 0, 3);
        fill_tm.set_tile(x, 3, 3);
    }
    fill_tm.set_tile(0, 1, 3);
    fill_tm.set_tile(0, 2, 3);
    fill_tm.set_tile(4, 1, 3);
    fill_tm.set_tile(4, 2, 3);
    // Interior is x in 1..=3, y in 1..=2 => 6 cells.
    assert_eq!(fill_tm.flood_fill(2, 1, 4), 6);
    assert_eq!(fill_tm.flood_fill(2, 1, 4), 0);
    assert_eq!(fill_tm.get_tile(5, 1), 0); // outside wall untouched
    assert_eq!(fill_tm.auto_tile_masks[6 + 2], 1 | 2 | 8); // N, E, W inside 3x2

    // Greedy collider rect baking: 4x2 solid block merges into a single rect.
    let mut col_tm = Tilemap2D::new(6, 4, 2.0);
    for y in 0..2 {
        for x in 1..5 {
            col_tm.set_tile(x, y, 1);
        }
    }
    let rects = col_tm.bake_collider_rects();
    assert_eq!(rects.len(), 1);
    let (center, half) = rects[0];
    // Map origin = (-6, -4); x in [1,5) => center_x = -6 + 3*2 = 0, half_x = 4
    // y in [0,2) => center_y = -4 + 1*2 = -2, half_y = 2
    assert!((center - Vec2::new(0.0, -2.0)).length() < 1e-4, "center={center:?}");
    assert!((half - Vec2::new(4.0, 2.0)).length() < 1e-4, "half={half:?}");

    // Deserializing Tilemap2D without auto_tile_masks heals on set_tile.
    let legacy_ron = "(width:2,height:1,tile_size:1.0,z_order:0,palette:[(name:\"A\",color:(1.0,1.0,1.0,1.0),solid:true,auto_tile_group:Some(1))],tiles:[1,0])";
    let mut legacy: Tilemap2D = ron::from_str(legacy_ron).expect("legacy tilemap RON");
    assert!(legacy.auto_tile_masks.is_empty());
    legacy.set_tile(1, 0, 1);
    assert_eq!(legacy.auto_tile_masks, vec![2, 8]);
}

#[test]
fn prefab_diff_revert_apply_and_variant() {
    let mut author = Scene::new("Author");
    let src = author.spawn_entity("Lamp");
    author
        .world
        .insert(
            src,
            (
                Tag("prop".into()),
                Active(true),
                Transform::from_position(Vec3::new(1.0, 2.0, 3.0)),
                MeshRenderer::default(),
                LightComponent::default(),
                CameraComponent::default(),
                Sprite2D::default(),
                Light2D::default(),
            ),
        )
        .unwrap();
    let mut base = PrefabData::from_subtree(&author, src, "Lamp").unwrap();
    base.source_path = Some("prefabs/lamp.prefab.ron".into());

    let mut live = Scene::new("Level");
    let inst = instantiate_prefab(&mut live, &base, &HashMap::new()).unwrap();

    // Sub-epsilon noise produces zero diffs.
    live.world.get::<&mut Transform>(inst).unwrap().position.x += 5e-5;
    assert!(compute_prefab_diff(&live, inst, &base).is_empty());

    // Mutate multiple components.
    live.world.insert_one(inst, Name("BossLamp".into())).unwrap();
    live.world.insert_one(inst, Tag("boss".into())).unwrap();
    live.world.insert_one(inst, Active(false)).unwrap();
    live.world.get::<&mut Transform>(inst).unwrap().position = Vec3::new(9.0, 2.0, 3.0);
    live.world
        .get::<&mut MeshRenderer>(inst)
        .unwrap()
        .material
        .metallic = 0.75;
    live.world.get::<&mut LightComponent>(inst).unwrap().intensity = 8.0;
    live.world.get::<&mut CameraComponent>(inst).unwrap().near = 0.5;
    live.world.get::<&mut Sprite2D>(inst).unwrap().z_order = 7;
    live.world.get::<&mut Light2D>(inst).unwrap().radius = 15.0;

    let diffs = compute_prefab_diff(&live, inst, &base);
    let keys: Vec<&str> = diffs.iter().map(|d| d.key.as_str()).collect();
    for expected in [
        "name",
        "tag",
        "active",
        "transform.position",
        "material.metallic",
        "light.intensity",
        "camera.near",
        "sprite.z_order",
        "light2d.radius",
    ] {
        assert!(keys.contains(&expected), "missing diff key {expected} in {keys:?}");
    }

    // Revert a single field.
    assert!(revert_prefab_field(&mut live, inst, &base, "material.metallic"));
    assert!(!revert_prefab_field(&mut live, inst, &base, "material.metallic"));
    assert_eq!(
        live.world
            .get::<&MeshRenderer>(inst)
            .unwrap()
            .material
            .metallic,
        0.0
    );

    // Apply a single override back to base prefab.
    assert!(apply_override_to_prefab(&live, inst, &mut base, "light.intensity"));
    assert_eq!(base.entities[0].light.unwrap().intensity, 8.0);
    assert!(
        !compute_prefab_diff(&live, inst, &base)
            .iter()
            .any(|d| d.key == "light.intensity")
    );

    // Revert all remaining overrides.
    let reverted = revert_all_prefab_overrides(&mut live, inst, &base);
    assert!(reverted >= 7);
    assert!(compute_prefab_diff(&live, inst, &base).is_empty());

    // Apply all overrides.
    live.world.get::<&mut Light2D>(inst).unwrap().intensity = 4.5;
    live.world.get::<&mut Sprite2D>(inst).unwrap().flip_x = true;
    assert_eq!(apply_all_overrides_to_prefab(&live, inst, &mut base), 2);
    assert_eq!(base.entities[0].light_2d.unwrap().intensity, 4.5);
    assert!(base.entities[0].sprite_2d.as_ref().unwrap().flip_x);

    // Prefab variant creation pre-applies overrides and stores metadata.
    let mut var_overrides = HashMap::new();
    var_overrides.insert("name".into(), FieldValue::String("CrimsonLamp".into()));
    var_overrides.insert(
        "material.base_color".into(),
        FieldValue::Color([1.0, 0.1, 0.1, 1.0]),
    );
    var_overrides.insert("light2d.radius".into(), FieldValue::Float(11.0));
    let variant = create_prefab_variant(
        "CrimsonLamp",
        "prefabs/lamp.prefab.ron",
        &base,
        var_overrides.clone(),
    );
    assert_eq!(variant.base_prefab.as_deref(), Some("prefabs/lamp.prefab.ron"));
    assert_eq!(variant.variant_overrides, var_overrides);

    let vpath = temp_path("crimson_lamp.prefab.ron");
    save_prefab_ron(&variant, &vpath).unwrap();
    let loaded_variant = load_prefab_ron(&vpath).unwrap();
    let _ = fs::remove_file(&vpath);
    assert_eq!(loaded_variant.base_prefab, variant.base_prefab);
    assert_eq!(loaded_variant.variant_overrides.len(), 3);

    let vinst = instantiate_prefab(&mut live, &loaded_variant, &HashMap::new()).unwrap();
    assert_eq!(live.world.get::<&Name>(vinst).unwrap().0, "CrimsonLamp");
    assert_eq!(
        live.world
            .get::<&MeshRenderer>(vinst)
            .unwrap()
            .material
            .base_color,
        [1.0, 0.1, 0.1, 1.0]
    );
    assert_eq!(live.world.get::<&Light2D>(vinst).unwrap().radius, 11.0);
}
