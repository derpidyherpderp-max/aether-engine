use aether_core::{FieldValue, Reflect};
use aether_scene::{
    apply_all_overrides_to_prefab, apply_override_to_prefab, compute_prefab_diff,
    create_prefab_variant, from_ron_string, instantiate_prefab, load_prefab_ron, load_scene_ron,
    resolve_post_process, revert_all_prefab_overrides, revert_prefab_field, save_prefab_ron,
    save_scene_ron, to_ron_string, Active, AudioListenerTag, AudioSourceDesc, BehaviorTreeRef,
    BlueprintRef, BodyType, CameraComponent, CameraProjection, Collider2DDesc, Collider2DShape,
    Collider3DDesc, Collider3DShape, CommandHistory, EditorCommand, FsmRef, GlobalTransform,
    LayerMask, Light2D, Light2DKind, LightComponent, LightKind, MaterialData, MeshRenderer,
    MeshSource, Name, NativePluginRef, NavAgentComponent, NetworkAuthority, NetworkIdentity,
    NetworkSyncState, ParticleEmitterComponent, PostProcessVolume, PrefabData, PrefabInstance,
    PrimitiveKind, ResolvedPostProcess, RhaiScriptRef, RigidBody2DDesc, RigidBody3DDesc, Scene,
    SceneError, SceneSnapshot, SequencePlayerRef, SkinnedMesh, SplineComponent, Sprite2D, Tag,
    TerrainComponent, Tilemap2D, Transform, UiCanvasComponent, VirtualCamera, VirtualCameraBrain,
    VoxelTerrainComponent, WasmScriptRef, WorldPartitionComponent,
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
        use_meshlets: true,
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

#[test]
fn m3_components_round_trip_duplicate_and_meshlets_default() {
    // Legacy MeshRenderer RON omitting use_meshlets must deserialize with false.
    let legacy_mr_ron = "(mesh:Primitive(Cube),material:(base_color:(1.0,1.0,1.0,1.0),metallic:0.0,roughness:0.5,emissive:(0.0,0.0,0.0),emissive_strength:1.0,albedo_texture:None),cast_shadows:true,visible:true)";
    let legacy_mr: MeshRenderer = ron::from_str(legacy_mr_ron).expect("legacy MeshRenderer");
    assert!(!legacy_mr.use_meshlets);

    // Partial RON for new M3 components falls back to Default.
    assert_eq!(
        ron::from_str::<PostProcessVolume>("()").unwrap(),
        PostProcessVolume::default()
    );
    assert_eq!(
        ron::from_str::<VirtualCamera>("()").unwrap(),
        VirtualCamera::default()
    );
    assert_eq!(
        ron::from_str::<ParticleEmitterComponent>("()").unwrap(),
        ParticleEmitterComponent::default()
    );

    let follow_guid = aether_core::EntityGuid::new();
    let look_guid = aether_core::EntityGuid::new();
    let ppv = PostProcessVolume {
        is_global: false,
        bounds_half_extents: Vec3::new(3.0, 4.0, 5.0),
        priority: 7,
        blend_distance: 1.5,
        exposure: 1.35,
        bloom_intensity: 0.72,
        bloom_threshold: 0.9,
        ssao_strength: 0.8,
        ssgi_intensity: 0.6,
        fog_enabled: false,
        fog_density: 0.02,
        fog_color: [0.2, 0.3, 0.4],
        fog_height_falloff: 0.25,
        fog_scattering: 0.4,
        vignette_intensity: 0.3,
        chromatic_aberration: 0.004,
        saturation: 1.2,
        contrast: 1.1,
        temperature: -0.2,
        tint: 0.15,
    };
    let vcam = VirtualCamera {
        priority: 12,
        active: true,
        fov_y_deg: 55.0,
        near: 0.2,
        far: 600.0,
        follow_target: Some(follow_guid),
        follow_offset: Vec3::new(1.0, 3.0, 8.0),
        look_at_target: Some(look_guid),
        damping: 4.5,
        blend_time: 1.25,
        shake_amplitude: 0.15,
        shake_frequency: 11.0,
    };
    let emitter = ParticleEmitterComponent {
        asset_path: "fx/sparks.fx.ron".into(),
        playing: false,
        seed: 42,
        intensity_scale: 1.75,
        preset_fallback: Some("fire".into()),
    };
    let mr = MeshRenderer {
        use_meshlets: true,
        ..Default::default()
    };

    let mut scene = Scene::new("M3RoundTrip");
    let e = scene.spawn_entity("M3Actor");
    scene.world.insert(e, (mr.clone(), ppv, vcam, emitter.clone())).unwrap();

    let dup = scene.duplicate_subtree(e).unwrap();
    assert!(scene.world.get::<&MeshRenderer>(dup).unwrap().use_meshlets);
    assert_eq!(*scene.world.get::<&PostProcessVolume>(dup).unwrap(), ppv);
    assert_eq!(*scene.world.get::<&VirtualCamera>(dup).unwrap(), vcam);
    assert_eq!(
        *scene.world.get::<&ParticleEmitterComponent>(dup).unwrap(),
        emitter
    );

    let ron_str = to_ron_string(&scene).unwrap();
    let loaded = from_ron_string(&ron_str).unwrap();
    let le = loaded.find_by_name("M3Actor").unwrap();
    assert_eq!(*loaded.world.get::<&MeshRenderer>(le).unwrap(), mr);
    assert_eq!(*loaded.world.get::<&PostProcessVolume>(le).unwrap(), ppv);
    assert_eq!(*loaded.world.get::<&VirtualCamera>(le).unwrap(), vcam);
    assert_eq!(
        *loaded.world.get::<&ParticleEmitterComponent>(le).unwrap(),
        emitter
    );
}

#[test]
fn m3_reflection_coverage_for_post_process_and_virtual_camera() {
    let mut ppv = PostProcessVolume::default();
    assert_eq!(ppv.type_name(), "PostProcessVolume");
    for meta in ppv.fields() {
        assert!(
            ppv.get_field(meta.name).is_some(),
            "missing get_field for PostProcessVolume.{}",
            meta.name
        );
    }
    assert!(ppv.set_field("exposure", FieldValue::Float(-5.0)));
    assert_eq!(ppv.exposure, 0.01);
    assert!(ppv.set_field("fog_color", FieldValue::Vec3(Vec3::new(0.1, 0.2, 0.3))));
    assert_eq!(ppv.fog_color, [0.1, 0.2, 0.3]);
    assert!(ppv.set_field("temperature", FieldValue::Float(2.0)));
    assert_eq!(ppv.temperature, 1.0);
    assert!(ppv.set_field("tint", FieldValue::Float(-3.0)));
    assert_eq!(ppv.tint, -1.0);
    assert!(ppv.set_field("bounds_half_extents", FieldValue::Vec3(Vec3::new(-1.0, 2.0, 3.0))));
    assert_eq!(ppv.bounds_half_extents, Vec3::new(0.0, 2.0, 3.0));
    assert!(ppv.set_field("priority", FieldValue::Int(-4)));
    assert_eq!(ppv.priority, -4);
    assert!(ppv.set_field("fog_enabled", FieldValue::Bool(false)));
    assert!(!ppv.fog_enabled);

    let mut vcam = VirtualCamera::default();
    assert_eq!(vcam.type_name(), "VirtualCamera");
    for meta in vcam.fields() {
        assert!(
            vcam.get_field(meta.name).is_some(),
            "missing get_field for VirtualCamera.{}",
            meta.name
        );
    }
    let target_guid = aether_core::EntityGuid::new();
    assert!(vcam.set_field("follow_target", FieldValue::String(target_guid.to_string())));
    assert_eq!(vcam.follow_target, Some(target_guid));
    assert!(!vcam.set_field("follow_target", FieldValue::String("not-a-guid".into())));
    assert!(vcam.set_field("follow_target", FieldValue::String(String::new())));
    assert_eq!(vcam.follow_target, None);
    assert!(vcam.set_field("look_at_target", FieldValue::String(target_guid.to_string())));
    assert_eq!(vcam.look_at_target, Some(target_guid));
    assert!(vcam.set_field("fov_y_deg", FieldValue::Float(200.0)));
    assert_eq!(vcam.fov_y_deg, 170.0);
    assert!(vcam.set_field("near", FieldValue::Float(5.0)));
    assert!(vcam.set_field("far", FieldValue::Float(1.0)));
    assert!(vcam.far > vcam.near);
    assert!(vcam.set_field("damping", FieldValue::Float(-2.0)));
    assert_eq!(vcam.damping, 0.0);
}

#[test]
fn resolve_post_process_respects_active_priority_and_box_blend_distance() {
    let mut scene = Scene::new("PostProcess");
    assert_eq!(
        resolve_post_process(&scene, Vec3::ZERO),
        ResolvedPostProcess::default()
    );

    // Lower-priority global volume.
    let g_low = scene.spawn_entity("GlobalLow");
    scene
        .world
        .insert_one(
            g_low,
            PostProcessVolume {
                is_global: true,
                priority: 1,
                exposure: 0.5,
                bloom_intensity: 0.2,
                fog_color: [0.2, 0.2, 0.2],
                ..Default::default()
            },
        )
        .unwrap();

    // Higher-priority global volume overrides GlobalLow.
    let g_high = scene.spawn_entity("GlobalHigh");
    scene
        .world
        .insert_one(
            g_high,
            PostProcessVolume {
                is_global: true,
                priority: 5,
                exposure: 1.0,
                bloom_intensity: 0.4,
                fog_enabled: true,
                fog_color: [0.4, 0.5, 0.6],
                ..Default::default()
            },
        )
        .unwrap();

    // Inactive global volume with even higher priority must be ignored.
    let g_off = scene.spawn_entity("GlobalOff");
    scene
        .world
        .insert(
            g_off,
            (
                Active(false),
                PostProcessVolume {
                    is_global: true,
                    priority: 99,
                    exposure: 9.0,
                    ..Default::default()
                },
            ),
        )
        .unwrap();

    let base = resolve_post_process(&scene, Vec3::new(100.0, 0.0, 0.0));
    assert!((base.exposure - 1.0).abs() < 1e-5);
    assert!((base.bloom_intensity - 0.4).abs() < 1e-5);

    // Bounded box volume centered at (10, 0, 0), half-extents (2, 2, 2), blend_distance 4.
    let local = scene.spawn_entity("CaveVolume");
    scene
        .world
        .insert(
            local,
            (
                Transform::from_position(Vec3::new(10.0, 0.0, 0.0)),
                PostProcessVolume {
                    is_global: false,
                    bounds_half_extents: Vec3::splat(2.0),
                    priority: 10,
                    blend_distance: 4.0,
                    exposure: 3.0,
                    fog_enabled: false,
                    fog_color: [0.0, 0.1, 0.2],
                    ..Default::default()
                },
            ),
        )
        .unwrap();

    // Hard-cutoff local volume at (30, 0, 0).
    let hard = scene.spawn_entity("HardVolume");
    scene
        .world
        .insert(
            hard,
            (
                Transform::from_position(Vec3::new(30.0, 0.0, 0.0)),
                PostProcessVolume {
                    is_global: false,
                    bounds_half_extents: Vec3::splat(2.0),
                    priority: 20,
                    blend_distance: 0.0,
                    exposure: 5.0,
                    ..Default::default()
                },
            ),
        )
        .unwrap();

    // Rotated + scaled box volume at (-10, 0, 0), 90 deg around Y, scale (2, 1, 1).
    // Local half-extents (1, 1, 4) scaled => (2, 1, 4), rotated 90 deg around Y => world X half=4, Z half=2.
    let rot_box = scene.spawn_entity("RotatedVolume");
    scene
        .world
        .insert(
            rot_box,
            (
                Transform::from_pos_rot_scale(
                    Vec3::new(-10.0, 0.0, 0.0),
                    Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
                    Vec3::new(2.0, 1.0, 1.0),
                ),
                PostProcessVolume {
                    is_global: false,
                    bounds_half_extents: Vec3::new(1.0, 1.0, 4.0),
                    priority: 15,
                    blend_distance: 2.0,
                    exposure: 2.0,
                    ..Default::default()
                },
            ),
        )
        .unwrap();

    scene.propagate_transforms();

    // Inside CaveVolume => weight 1.0.
    let inside = resolve_post_process(&scene, Vec3::new(10.0, 0.0, 0.0));
    assert!((inside.exposure - 3.0).abs() < 1e-5);
    assert!(!inside.fog_enabled);

    // Midpoint of blend zone (x = 12 + 2 = 14) => smoothstep(0.5) = 0.5 exactly.
    let mid = resolve_post_process(&scene, Vec3::new(14.0, 0.0, 0.0));
    assert!((mid.exposure - 2.0).abs() < 1e-5, "got {}", mid.exposure);
    assert!(!mid.fog_enabled);

    // Far side (x = 16.5 => dist 4.5 >= 4.0) => weight 0.0.
    let outside = resolve_post_process(&scene, Vec3::new(16.5, 0.0, 0.0));
    assert!((outside.exposure - 1.0).abs() < 1e-5);
    assert!(outside.fog_enabled);

    // Hard cutoff box: just outside (x = 27.99) = base, inside (x = 28.1) = 5.0.
    assert!((resolve_post_process(&scene, Vec3::new(27.99, 0.0, 0.0)).exposure - 1.0).abs() < 1e-5);
    assert!((resolve_post_process(&scene, Vec3::new(28.1, 0.0, 0.0)).exposure - 5.0).abs() < 1e-5);

    // Rotated box extends to x = -10 + 4 = -6; x = -6.2 is inside, x = -5.0 is midpoint of blend_distance=2.0.
    assert!((resolve_post_process(&scene, Vec3::new(-6.2, 0.0, 0.0)).exposure - 2.0).abs() < 1e-5);
    assert!((resolve_post_process(&scene, Vec3::new(-5.0, 0.0, 0.0)).exposure - 1.5).abs() < 1e-5);
}

#[test]
fn virtual_camera_brain_priority_tiebreak_follow_look_at_damping_blend_and_shake() {
    let mut scene = Scene::new("VCamTest");
    let mut brain = VirtualCameraBrain::new();
    assert!(brain.evaluate(&scene, 0.016).is_none());
    assert_eq!(brain.active_camera_guid(), None);
    assert_eq!(brain.blend_progress(), None);

    // Deterministic tie-break: spawn higher GUID first, lower GUID second; lower GUID wins.
    let low_guid = aether_core::EntityGuid::from_uuid(aether_core::uuid::Uuid::from_u128(1));
    let high_guid = aether_core::EntityGuid::from_uuid(aether_core::uuid::Uuid::from_u128(2));
    let cam_high = scene.spawn_with_guid(high_guid, "CamHighGuid");
    let cam_low = scene.spawn_with_guid(low_guid, "CamLowGuid");
    scene
        .world
        .insert(
            cam_high,
            (
                Transform::from_position(Vec3::new(10.0, 0.0, 0.0)),
                VirtualCamera {
                    priority: 5,
                    damping: 0.0,
                    blend_time: 1.0,
                    fov_y_deg: 60.0,
                    ..Default::default()
                },
            ),
        )
        .unwrap();
    scene
        .world
        .insert(
            cam_low,
            (
                Transform::from_position(Vec3::new(0.0, 0.0, 10.0)),
                VirtualCamera {
                    priority: 5,
                    damping: 0.0,
                    blend_time: 1.0,
                    fov_y_deg: 40.0,
                    ..Default::default()
                },
            ),
        )
        .unwrap();
    scene.propagate_transforms();

    let p0 = brain.evaluate(&scene, 0.016).unwrap();
    assert_eq!(p0.active_camera, Some(low_guid));
    assert_eq!(brain.active_camera_guid(), Some(low_guid));
    assert_eq!(brain.blend_progress(), None);
    assert!((p0.position - Vec3::new(0.0, 0.0, 10.0)).length() < 1e-4);

    // Deactivating CamLow switches and cross-blends smoothly to CamHigh.
    scene.world.get::<&mut VirtualCamera>(cam_low).unwrap().active = false;
    let p_mid = brain.evaluate(&scene, 0.5).unwrap();
    assert_eq!(p_mid.active_camera, Some(high_guid));
    let prog = brain.blend_progress().expect("must be mid-blend");
    assert!((prog - 0.5).abs() < 1e-5);
    assert!((p_mid.position - Vec3::new(5.0, 0.0, 5.0)).length() < 1e-4);
    assert!((p_mid.fov_y_deg - 50.0).abs() < 1e-4);

    // Finishing the blend reaches CamHigh and clears blend_progress.
    let p_end = brain.evaluate(&scene, 0.6).unwrap();
    assert_eq!(brain.blend_progress(), None);
    assert!((p_end.position - Vec3::new(10.0, 0.0, 0.0)).length() < 1e-4);
    assert!((p_end.fov_y_deg - 60.0).abs() < 1e-4);

    // Active(false) camera is ignored.
    scene.world.insert_one(cam_high, Active(false)).unwrap();
    assert!(brain.evaluate(&scene, 0.016).is_none());

    // Follow + look-at + damping + Transform fallback (remove GlobalTransform on target).
    let parent = scene.spawn_entity("Parent");
    let target = scene.spawn_entity("Target");
    let target_guid = scene.guid_of(target).unwrap();
    scene.set_parent(target, Some(parent)).unwrap();
    scene
        .world
        .insert_one(parent, Transform::from_position(Vec3::new(4.0, 0.0, 0.0)))
        .unwrap();
    scene
        .world
        .insert_one(target, Transform::from_position(Vec3::new(0.0, 2.0, 0.0)))
        .unwrap();
    scene.propagate_transforms();

    let follow_cam = scene.spawn_entity("FollowCam");
    let follow_cam_guid = scene.guid_of(follow_cam).unwrap();
    scene
        .world
        .insert_one(
            follow_cam,
            VirtualCamera {
                priority: 20,
                active: true,
                follow_target: Some(target_guid),
                follow_offset: Vec3::new(0.0, 0.0, 5.0),
                look_at_target: Some(target_guid),
                damping: 5.0,
                blend_time: 0.0,
                shake_amplitude: 0.0,
                shake_frequency: 8.0,
                ..Default::default()
            },
        )
        .unwrap();

    // First frame snaps to follow target world position (4, 2, 0) + offset (0, 0, 5) = (4, 2, 5).
    let pf0 = brain.evaluate(&scene, 0.016).unwrap();
    assert_eq!(pf0.active_camera, Some(follow_cam_guid));
    assert!((pf0.position - Vec3::new(4.0, 2.0, 5.0)).length() < 1e-4);
    assert!((pf0.rotation * Vec3::NEG_Z - Vec3::NEG_Z).length() < 1e-4);

    // Move target to (14, 2, 0); damping moves partway toward (14, 2, 5).
    scene
        .world
        .insert_one(parent, Transform::from_position(Vec3::new(14.0, 0.0, 0.0)))
        .unwrap();
    scene.propagate_transforms();
    let pf1 = brain.evaluate(&scene, 0.1).unwrap();
    assert!(pf1.position.x > 4.0 && pf1.position.x < 14.0, "got {}", pf1.position.x);
    let mut pf_conv = pf1;
    for _ in 0..40 {
        pf_conv = brain.evaluate(&scene, 0.1).unwrap();
    }
    assert!((pf_conv.position - Vec3::new(14.0, 2.0, 5.0)).length() < 1e-3);

    // Fallback to Transform when GlobalTransform is absent.
    let _ = scene.world.remove_one::<GlobalTransform>(target);
    scene
        .world
        .insert_one(target, Transform::from_position(Vec3::new(-3.0, 1.0, 2.0)))
        .unwrap();
    brain.reset();
    let p_fallback = brain.evaluate(&scene, 0.016).unwrap();
    assert!((p_fallback.position - Vec3::new(-3.0, 1.0, 7.0)).length() < 1e-4);

    // Deterministic smooth sine shake: two fresh brains produce identical poses.
    scene.world.get::<&mut VirtualCamera>(follow_cam).unwrap().shake_amplitude = 0.25;
    let mut b1 = VirtualCameraBrain::new();
    let mut b2 = VirtualCameraBrain::new();
    let base_no_shake = Vec3::new(-3.0, 1.0, 7.0);
    let s1 = b1.evaluate(&scene, 0.125).unwrap();
    let s2 = b2.evaluate(&scene, 0.125).unwrap();
    assert_eq!(s1, s2);
    let delta = (s1.position - base_no_shake).length();
    assert!(delta > 1e-4 && delta < 0.4, "unexpected shake offset {delta}");

    b1.reset();
    assert_eq!(b1.active_camera_guid(), None);
    assert_eq!(b1.blend_progress(), None);
}

#[test]
fn m4_components_round_trip_duplicate_and_backward_compat() {
    // Partial / empty RON for all 8 M4 components falls back to Default.
    assert_eq!(
        ron::from_str::<TerrainComponent>("()").unwrap(),
        TerrainComponent::default()
    );
    assert_eq!(
        ron::from_str::<VoxelTerrainComponent>("()").unwrap(),
        VoxelTerrainComponent::default()
    );
    assert_eq!(
        ron::from_str::<SplineComponent>("()").unwrap(),
        SplineComponent::default()
    );
    assert_eq!(
        ron::from_str::<WorldPartitionComponent>("()").unwrap(),
        WorldPartitionComponent::default()
    );
    assert_eq!(
        ron::from_str::<NavAgentComponent>("()").unwrap(),
        NavAgentComponent::default()
    );
    assert_eq!(
        ron::from_str::<BehaviorTreeRef>("()").unwrap(),
        BehaviorTreeRef::default()
    );
    assert_eq!(
        ron::from_str::<FsmRef>("()").unwrap(),
        FsmRef::default()
    );
    assert_eq!(
        ron::from_str::<UiCanvasComponent>("()").unwrap(),
        UiCanvasComponent::default()
    );

    // Partial field override keeps sensible defaults for omitted fields.
    let partial_terrain: TerrainComponent =
        ron::from_str("(asset_path:\"worlds/hills.terrain.ron\")").unwrap();
    assert_eq!(partial_terrain.asset_path, "worlds/hills.terrain.ron");
    assert!(partial_terrain.cast_shadows);
    assert!(partial_terrain.enable_foliage);
    assert_eq!(partial_terrain.foliage_density, 1.0);

    // Verify real M1/M2/M3 showcase scenes and prefabs still load cleanly.
    let workspace_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    for rel in [
        "examples/showcase/assets/scenes/demo_3d.aether.ron",
        "examples/showcase/assets/scenes/demo_2d.aether.ron",
    ] {
        let p = workspace_root.join(rel);
        if p.exists() {
            let scene = load_scene_ron(&p).unwrap_or_else(|e| panic!("failed to load {rel}: {e}"));
            assert!(scene.entity_count() > 0);
        }
    }
    for rel in [
        "examples/showcase/assets/prefabs/physics_crate.prefab.ron",
        "examples/showcase/assets/prefabs/gold_crate_variant.prefab.ron",
    ] {
        let p = workspace_root.join(rel);
        if p.exists() {
            let prefab =
                load_prefab_ron(&p).unwrap_or_else(|e| panic!("failed to load {rel}: {e}"));
            assert!(!prefab.entities.is_empty());
        }
    }

    // Legacy minimal SerializedScene without any M4 fields loads cleanly.
    let legacy_scene_ron = r#"(
        version: 1,
        name: "LegacyM1",
        entities: [
            (
                guid: ("00000000-0000-0000-0000-000000000001"),
                name: "OldNode",
                transform: Some((position: (1.0, 2.0, 3.0), rotation: (0.0, 0.0, 0.0, 1.0), scale: (1.0, 1.0, 1.0))),
            ),
        ],
    )"#;
    let legacy_scene = from_ron_string(legacy_scene_ron).expect("legacy scene loads");
    let old = legacy_scene.find_by_name("OldNode").unwrap();
    assert!(legacy_scene.world.get::<&TerrainComponent>(old).is_err());
    assert!(legacy_scene.world.get::<&UiCanvasComponent>(old).is_err());

    // Round-trip and duplicate all 8 M4 components.
    let terrain = TerrainComponent {
        asset_path: "worlds/main.terrain.ron".into(),
        cast_shadows: false,
        enable_foliage: true,
        foliage_seed: 999,
        foliage_density: 1.8,
        show_splines: false,
    };
    let voxel = VoxelTerrainComponent {
        visible: true,
        preset: "canyon".into(),
        voxel_size: 0.75,
        seed: 77,
    };
    let spline = SplineComponent {
        name: "Highway".into(),
        closed: true,
        width: 6.5,
        kind: "road".into(),
        points: vec![[0.0, 0.0, 0.0], [10.0, 1.0, 5.0], [20.0, 0.5, -2.0]],
        conform_to_terrain: false,
    };
    let partition = WorldPartitionComponent {
        cell_size: 128.0,
        load_radius: 256.0,
        unload_radius: 384.0,
        enabled: true,
    };
    let nav_agent = NavAgentComponent {
        radius: 0.55,
        height: 2.0,
        max_speed: 6.0,
        acceleration: 15.0,
        target: Some([12.0, 0.0, -8.0]),
        active: true,
    };
    let bt = BehaviorTreeRef {
        path: "ai/guard.bt.ron".into(),
        enabled: true,
    };
    let fsm = FsmRef {
        path: "ai/guard.fsm.ron".into(),
        enabled: false,
    };
    let ui = UiCanvasComponent {
        asset_path: "ui/hud.ui.ron".into(),
        enabled: true,
        sort_order: 10,
    };

    let mut scene = Scene::new("M4RoundTrip");
    let e = scene.spawn_entity("M4Actor");
    scene
        .world
        .insert(
            e,
            (
                terrain.clone(),
                voxel.clone(),
                spline.clone(),
                partition,
                nav_agent,
                bt.clone(),
                fsm.clone(),
                ui.clone(),
            ),
        )
        .unwrap();

    let dup = scene.duplicate_subtree(e).unwrap();
    assert_eq!(*scene.world.get::<&TerrainComponent>(dup).unwrap(), terrain);
    assert_eq!(
        *scene.world.get::<&VoxelTerrainComponent>(dup).unwrap(),
        voxel
    );
    assert_eq!(*scene.world.get::<&SplineComponent>(dup).unwrap(), spline);
    assert_eq!(
        *scene.world.get::<&WorldPartitionComponent>(dup).unwrap(),
        partition
    );
    assert_eq!(
        *scene.world.get::<&NavAgentComponent>(dup).unwrap(),
        nav_agent
    );
    assert_eq!(*scene.world.get::<&BehaviorTreeRef>(dup).unwrap(), bt);
    assert_eq!(*scene.world.get::<&FsmRef>(dup).unwrap(), fsm);
    assert_eq!(*scene.world.get::<&UiCanvasComponent>(dup).unwrap(), ui);

    let ron_str = to_ron_string(&scene).unwrap();
    let loaded = from_ron_string(&ron_str).unwrap();
    let le = loaded.find_by_name("M4Actor").unwrap();
    assert_eq!(*loaded.world.get::<&TerrainComponent>(le).unwrap(), terrain);
    assert_eq!(
        *loaded.world.get::<&VoxelTerrainComponent>(le).unwrap(),
        voxel
    );
    assert_eq!(*loaded.world.get::<&SplineComponent>(le).unwrap(), spline);
    assert_eq!(
        *loaded.world.get::<&WorldPartitionComponent>(le).unwrap(),
        partition
    );
    assert_eq!(
        *loaded.world.get::<&NavAgentComponent>(le).unwrap(),
        nav_agent
    );
    assert_eq!(*loaded.world.get::<&BehaviorTreeRef>(le).unwrap(), bt);
    assert_eq!(*loaded.world.get::<&FsmRef>(le).unwrap(), fsm);
    assert_eq!(*loaded.world.get::<&UiCanvasComponent>(le).unwrap(), ui);
}

#[test]
fn m4_reflection_coverage_for_all_new_components() {
    fn assert_reflect_round_trip(comp: &mut dyn Reflect, expected_name: &str) {
        assert_eq!(comp.type_name(), expected_name);
        for meta in comp.fields() {
            let val = comp
                .get_field(meta.name)
                .unwrap_or_else(|| panic!("missing get_field for {expected_name}.{}", meta.name));
            if !meta.read_only {
                assert!(
                    comp.set_field(meta.name, val),
                    "failed round-trip set_field for {expected_name}.{}",
                    meta.name
                );
            }
        }
    }

    let mut terrain = TerrainComponent::default();
    assert_reflect_round_trip(&mut terrain, "TerrainComponent");
    assert!(terrain.set_field("foliage_seed", FieldValue::Int(-5)));
    assert_eq!(terrain.foliage_seed, 0);
    assert!(terrain.set_field("foliage_density", FieldValue::Float(-2.0)));
    assert_eq!(terrain.foliage_density, 0.0);

    let mut voxel = VoxelTerrainComponent::default();
    assert_reflect_round_trip(&mut voxel, "VoxelTerrainComponent");
    assert!(voxel.set_field("voxel_size", FieldValue::Float(0.0)));
    assert_eq!(voxel.voxel_size, 0.05);

    let mut spline = SplineComponent::default();
    assert_reflect_round_trip(&mut spline, "SplineComponent");
    assert!(!spline.set_field("point_count", FieldValue::Int(4)));
    spline.points.push([1.0, 2.0, 3.0]);
    assert_eq!(spline.get_field("point_count"), Some(FieldValue::Int(1)));

    let mut partition = WorldPartitionComponent::default();
    assert_reflect_round_trip(&mut partition, "WorldPartitionComponent");
    assert!(partition.set_field("load_radius", FieldValue::Float(500.0)));
    assert!(partition.unload_radius >= partition.load_radius);
    assert!(partition.set_field("unload_radius", FieldValue::Float(100.0)));
    assert_eq!(partition.unload_radius, partition.load_radius);

    let mut nav = NavAgentComponent::default();
    assert_reflect_round_trip(&mut nav, "NavAgentComponent");
    assert!(nav.set_field("target", FieldValue::Vec3(Vec3::new(1.0, 2.0, 3.0))));
    assert_eq!(nav.target, Some([1.0, 2.0, 3.0]));
    assert!(nav.set_field("target", FieldValue::String("4.0, 5.0, 6.0".into())));
    assert_eq!(nav.target, Some([4.0, 5.0, 6.0]));
    assert!(!nav.set_field("target", FieldValue::String("bad".into())));
    assert!(nav.set_field("target", FieldValue::String(String::new())));
    assert_eq!(nav.target, None);

    let mut bt = BehaviorTreeRef::default();
    assert_reflect_round_trip(&mut bt, "BehaviorTreeRef");

    let mut fsm = FsmRef::default();
    assert_reflect_round_trip(&mut fsm, "FsmRef");

    let mut ui = UiCanvasComponent::default();
    assert_reflect_round_trip(&mut ui, "UiCanvasComponent");
    assert!(ui.set_field("sort_order", FieldValue::Int(-3)));
    assert_eq!(ui.sort_order, -3);
}

#[test]
fn m5_components_round_trip_duplicate_and_backward_compat() {
    // Empty RON falls back to Default values.
    let default_wasm = ron::from_str::<WasmScriptRef>("()").unwrap();
    assert_eq!(default_wasm, WasmScriptRef::default());
    assert_eq!(default_wasm.path, "");
    assert!(default_wasm.enabled);
    assert_eq!(default_wasm.fuel_budget, 500_000);

    let default_plugin = ron::from_str::<NativePluginRef>("()").unwrap();
    assert_eq!(default_plugin, NativePluginRef::default());
    assert_eq!(default_plugin.library_path, "");
    assert!(default_plugin.enabled);

    // Partial RON keeps default_wasm_fuel() and enabled=true.
    let partial_wasm: WasmScriptRef =
        ron::from_str(r#"(path: "scripts/orbit.wasm", enabled: false)"#).unwrap();
    assert_eq!(partial_wasm.path, "scripts/orbit.wasm");
    assert!(!partial_wasm.enabled);
    assert_eq!(partial_wasm.fuel_budget, 500_000);

    let partial_plugin: NativePluginRef =
        ron::from_str(r#"(library_path: "plugins/libdemo.so")"#).unwrap();
    assert_eq!(partial_plugin.library_path, "plugins/libdemo.so");
    assert!(partial_plugin.enabled);

    // Legacy .aether.ron lacking M5 fields deserializes cleanly.
    let legacy_scene_ron = r#"(
        version: 1,
        name: "LegacyPreM5",
        entities: [
            (
                guid: ("00000000-0000-0000-0000-000000000042"),
                name: "OldEntity",
                transform: Some((position: (0.0, 1.0, 2.0), rotation: (0.0, 0.0, 0.0, 1.0), scale: (1.0, 1.0, 1.0))),
                rhai_script_ref: Some((path: "scripts/old.rhai", enabled: true)),
            ),
        ],
    )"#;
    let legacy = from_ron_string(legacy_scene_ron).expect("legacy scene loads without M5 fields");
    let old = legacy.find_by_name("OldEntity").unwrap();
    assert!(legacy.world.get::<&RhaiScriptRef>(old).is_ok());
    assert!(legacy.world.get::<&WasmScriptRef>(old).is_err());
    assert!(legacy.world.get::<&NativePluginRef>(old).is_err());

    // Round-trip & duplicate both M5 components and confirm skip_serializing_if omits None.
    let wasm = WasmScriptRef {
        path: "scripts/spinner.wasm".into(),
        enabled: true,
        fuel_budget: 750_000,
    };
    let plugin = NativePluginRef {
        library_path: "target/debug/libaether_demo_plugin.so".into(),
        enabled: false,
    };

    let mut scene = Scene::new("M5RoundTrip");
    let actor = scene.spawn_entity("M5Actor");
    let plain = scene.spawn_entity("Plain");
    scene
        .world
        .insert(actor, (wasm.clone(), plugin.clone()))
        .unwrap();

    let dup = scene.duplicate_subtree(actor).unwrap();
    assert_eq!(*scene.world.get::<&WasmScriptRef>(dup).unwrap(), wasm);
    assert_eq!(*scene.world.get::<&NativePluginRef>(dup).unwrap(), plugin);

    let ron_str = to_ron_string(&scene).unwrap();
    assert!(ron_str.contains("wasm_script_ref"));
    assert!(ron_str.contains("native_plugin_ref"));

    let loaded = from_ron_string(&ron_str).unwrap();
    let loaded_actor = loaded.find_by_name("M5Actor").unwrap();
    let loaded_plain = loaded.find_by_name("Plain").unwrap();
    assert_eq!(
        *loaded.world.get::<&WasmScriptRef>(loaded_actor).unwrap(),
        wasm
    );
    assert_eq!(
        *loaded.world.get::<&NativePluginRef>(loaded_actor).unwrap(),
        plugin
    );
    assert!(loaded.world.get::<&WasmScriptRef>(loaded_plain).is_err());
    assert!(loaded.world.get::<&NativePluginRef>(loaded_plain).is_err());
    assert_eq!(plain, scene.find_by_name("Plain").unwrap());
}

#[test]
fn m5_reflection_get_set_and_bounds() {
    let mut wasm = WasmScriptRef::default();
    assert_eq!(wasm.type_name(), "WasmScriptRef");
    assert_eq!(wasm.fields().len(), 3);
    assert_eq!(wasm.get_field("path"), Some(FieldValue::String(String::new())));
    assert_eq!(wasm.get_field("enabled"), Some(FieldValue::Bool(true)));
    assert_eq!(wasm.get_field("fuel_budget"), Some(FieldValue::Int(500_000)));
    assert_eq!(wasm.get_field("nonexistent"), None);

    assert!(wasm.set_field("path", FieldValue::String("scripts/ai.wasm".into())));
    assert!(wasm.set_field("enabled", FieldValue::Bool(false)));
    assert!(wasm.set_field("fuel_budget", FieldValue::Int(1_250_000)));
    assert_eq!(wasm.path, "scripts/ai.wasm");
    assert!(!wasm.enabled);
    assert_eq!(wasm.fuel_budget, 1_250_000);

    // Negative fuel_budget clamps cleanly to 0; > i64::MAX saturates on get_field.
    assert!(wasm.set_field("fuel_budget", FieldValue::Int(-10)));
    assert_eq!(wasm.fuel_budget, 0);
    wasm.fuel_budget = u64::MAX;
    assert_eq!(wasm.get_field("fuel_budget"), Some(FieldValue::Int(i64::MAX)));

    // Wrong types and unknown names return false.
    assert!(!wasm.set_field("path", FieldValue::Bool(true)));
    assert!(!wasm.set_field("enabled", FieldValue::Int(1)));
    assert!(!wasm.set_field("fuel_budget", FieldValue::Float(100.0)));
    assert!(!wasm.set_field("unknown", FieldValue::Bool(true)));

    let mut plugin = NativePluginRef::default();
    assert_eq!(plugin.type_name(), "NativePluginRef");
    assert_eq!(plugin.fields().len(), 2);
    assert_eq!(
        plugin.get_field("library_path"),
        Some(FieldValue::String(String::new()))
    );
    assert_eq!(plugin.get_field("enabled"), Some(FieldValue::Bool(true)));
    assert_eq!(plugin.get_field("nonexistent"), None);

    assert!(plugin.set_field(
        "library_path",
        FieldValue::String("plugins/demo.dylib".into())
    ));
    assert!(plugin.set_field("enabled", FieldValue::Bool(false)));
    assert_eq!(plugin.library_path, "plugins/demo.dylib");
    assert!(!plugin.enabled);

    assert!(!plugin.set_field("library_path", FieldValue::Int(0)));
    assert!(!plugin.set_field("enabled", FieldValue::String("false".into())));
    assert!(!plugin.set_field("unknown", FieldValue::Bool(false)));
}

#[test]
fn m6_components_round_trip_duplicate_and_backward_compat() {
    // Empty RON falls back to Default values.
    let default_id = ron::from_str::<NetworkIdentity>("()").unwrap();
    assert_eq!(default_id, NetworkIdentity::default());
    assert_eq!(default_id.net_id, 0);
    assert_eq!(default_id.owner_peer, 0);
    assert_eq!(default_id.authority, NetworkAuthority::Server);
    assert!(default_id.replicate_transform);
    assert_eq!(default_id.relevance_radius, 120.0);

    let default_sync = ron::from_str::<NetworkSyncState>("()").unwrap();
    assert_eq!(default_sync, NetworkSyncState::default());
    assert!(default_sync.interpolate);
    assert!(!default_sync.predict_local);
    assert_eq!(default_sync.send_rate_hz, 20);

    // Partial RON keeps defaults for omitted fields.
    let partial_id: NetworkIdentity =
        ron::from_str(r#"(net_id: 42, authority: SharedCoDev)"#).unwrap();
    assert_eq!(partial_id.net_id, 42);
    assert_eq!(partial_id.owner_peer, 0);
    assert_eq!(partial_id.authority, NetworkAuthority::SharedCoDev);
    assert!(partial_id.replicate_transform);
    assert_eq!(partial_id.relevance_radius, 120.0);

    let partial_sync: NetworkSyncState = ron::from_str(r#"(send_rate_hz: 60)"#).unwrap();
    assert!(partial_sync.interpolate);
    assert!(!partial_sync.predict_local);
    assert_eq!(partial_sync.send_rate_hz, 60);

    // Legacy .aether.ron lacking M6 fields deserializes cleanly.
    let legacy_scene_ron = r#"(
        version: 1,
        name: "LegacyPreM6",
        entities: [
            (
                guid: ("00000000-0000-0000-0000-000000000060"),
                name: "OldEntity",
                transform: Some((position: (0.0, 1.0, 2.0), rotation: (0.0, 0.0, 0.0, 1.0), scale: (1.0, 1.0, 1.0))),
                wasm_script_ref: Some((path: "scripts/old.wasm", enabled: true)),
            ),
        ],
    )"#;
    let legacy = from_ron_string(legacy_scene_ron).expect("legacy scene loads without M6 fields");
    let old = legacy.find_by_name("OldEntity").unwrap();
    assert!(legacy.world.get::<&WasmScriptRef>(old).is_ok());
    assert!(legacy.world.get::<&NetworkIdentity>(old).is_err());
    assert!(legacy.world.get::<&NetworkSyncState>(old).is_err());

    // Round-trip & duplicate both M6 components and confirm skip_serializing_if omits None.
    let net_id = NetworkIdentity {
        net_id: 9001,
        owner_peer: 7,
        authority: NetworkAuthority::ClientOwned,
        replicate_transform: false,
        relevance_radius: 250.5,
    };
    let sync = NetworkSyncState {
        interpolate: false,
        predict_local: true,
        send_rate_hz: 30,
    };

    let mut scene = Scene::new("M6RoundTrip");
    let actor = scene.spawn_entity("M6Actor");
    let plain = scene.spawn_entity("Plain");
    scene.world.insert(actor, (net_id.clone(), sync.clone())).unwrap();

    let dup = scene.duplicate_subtree(actor).unwrap();
    assert_eq!(*scene.world.get::<&NetworkIdentity>(dup).unwrap(), net_id);
    assert_eq!(*scene.world.get::<&NetworkSyncState>(dup).unwrap(), sync);

    let ron_str = to_ron_string(&scene).unwrap();
    assert_eq!(ron_str.matches("network_identity:").count(), 2);
    assert_eq!(ron_str.matches("network_sync_state:").count(), 2);

    let loaded = from_ron_string(&ron_str).unwrap();
    let loaded_actor = loaded.find_by_name("M6Actor").unwrap();
    let loaded_plain = loaded.find_by_name("Plain").unwrap();
    assert_eq!(
        *loaded.world.get::<&NetworkIdentity>(loaded_actor).unwrap(),
        net_id
    );
    assert_eq!(
        *loaded.world.get::<&NetworkSyncState>(loaded_actor).unwrap(),
        sync
    );
    assert!(loaded.world.get::<&NetworkIdentity>(loaded_plain).is_err());
    assert!(loaded.world.get::<&NetworkSyncState>(loaded_plain).is_err());
    assert_eq!(plain, scene.find_by_name("Plain").unwrap());
}

#[test]
fn m6_reflection_get_set_and_bounds() {
    let mut id = NetworkIdentity::default();
    assert_eq!(id.type_name(), "NetworkIdentity");
    assert_eq!(id.fields().len(), 4);
    assert_eq!(id.get_field("net_id"), Some(FieldValue::Int(0)));
    assert_eq!(id.get_field("owner_peer"), Some(FieldValue::Int(0)));
    assert_eq!(id.get_field("replicate_transform"), Some(FieldValue::Bool(true)));
    assert_eq!(id.get_field("relevance_radius"), Some(FieldValue::Float(120.0)));
    assert_eq!(id.get_field("nonexistent"), None);

    assert!(id.set_field("net_id", FieldValue::Int(1234)));
    assert!(id.set_field("owner_peer", FieldValue::Int(9)));
    assert!(id.set_field("replicate_transform", FieldValue::Bool(false)));
    assert!(id.set_field("relevance_radius", FieldValue::Float(75.0)));
    assert_eq!(id.net_id, 1234);
    assert_eq!(id.owner_peer, 9);
    assert!(!id.replicate_transform);
    assert_eq!(id.relevance_radius, 75.0);

    // Negative values clamp to 0; > i64::MAX saturates on get_field.
    assert!(id.set_field("net_id", FieldValue::Int(-10)));
    assert_eq!(id.net_id, 0);
    assert!(id.set_field("owner_peer", FieldValue::Int(-3)));
    assert_eq!(id.owner_peer, 0);
    id.net_id = u64::MAX;
    id.owner_peer = u64::MAX;
    assert_eq!(id.get_field("net_id"), Some(FieldValue::Int(i64::MAX)));
    assert_eq!(id.get_field("owner_peer"), Some(FieldValue::Int(i64::MAX)));

    // relevance_radius clamps finite negatives to 0.0 and rejects non-finite floats.
    assert!(id.set_field("relevance_radius", FieldValue::Float(-40.0)));
    assert_eq!(id.relevance_radius, 0.0);
    assert!(id.set_field("relevance_radius", FieldValue::Float(50.0)));
    assert!(!id.set_field("relevance_radius", FieldValue::Float(f32::NAN)));
    assert!(!id.set_field("relevance_radius", FieldValue::Float(f32::INFINITY)));
    assert!(!id.set_field("relevance_radius", FieldValue::Float(f32::NEG_INFINITY)));
    assert_eq!(id.relevance_radius, 50.0);

    // Wrong types and unknown names return false.
    assert!(!id.set_field("net_id", FieldValue::Float(1.0)));
    assert!(!id.set_field("owner_peer", FieldValue::String("9".into())));
    assert!(!id.set_field("replicate_transform", FieldValue::Int(1)));
    assert!(!id.set_field("relevance_radius", FieldValue::Int(50)));
    assert!(!id.set_field("unknown", FieldValue::Bool(true)));

    let mut sync = NetworkSyncState::default();
    assert_eq!(sync.type_name(), "NetworkSyncState");
    assert_eq!(sync.fields().len(), 3);
    assert_eq!(sync.get_field("interpolate"), Some(FieldValue::Bool(true)));
    assert_eq!(sync.get_field("predict_local"), Some(FieldValue::Bool(false)));
    assert_eq!(sync.get_field("send_rate_hz"), Some(FieldValue::Int(20)));
    assert_eq!(sync.get_field("nonexistent"), None);

    assert!(sync.set_field("interpolate", FieldValue::Bool(false)));
    assert!(sync.set_field("predict_local", FieldValue::Bool(true)));
    assert!(sync.set_field("send_rate_hz", FieldValue::Int(60)));
    assert!(!sync.interpolate);
    assert!(sync.predict_local);
    assert_eq!(sync.send_rate_hz, 60);

    // send_rate_hz clamps to 1..=120.
    assert!(sync.set_field("send_rate_hz", FieldValue::Int(0)));
    assert_eq!(sync.send_rate_hz, 1);
    assert!(sync.set_field("send_rate_hz", FieldValue::Int(-15)));
    assert_eq!(sync.send_rate_hz, 1);
    assert!(sync.set_field("send_rate_hz", FieldValue::Int(240)));
    assert_eq!(sync.send_rate_hz, 120);

    // Wrong types and unknown names return false.
    assert!(!sync.set_field("interpolate", FieldValue::Int(0)));
    assert!(!sync.set_field("predict_local", FieldValue::String("true".into())));
    assert!(!sync.set_field("send_rate_hz", FieldValue::Float(60.0)));
    assert!(!sync.set_field("unknown", FieldValue::Bool(false)));
}



