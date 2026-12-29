//! Deterministic canonical showcase scenes, Blueprint, Rhai scripts, and prefab generator.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use aether_ai::{bake_navmesh, BehaviorTreeAsset, FsmAsset, NavBuildConfig, NavMesh};
use aether_animation::{AnimStateMachine, SequenceAsset};
use aether_assets::{AssetId, AssetKind, AssetMeta, MeshData, BUILTIN_RIGGED_BIPED};
use aether_core::{EntityGuid, FieldValue, InputMap};
use aether_export::ExportConfig;
use aether_fx::FxSystemAsset;
use aether_material::MaterialGraph;
use aether_net::NetSessionConfig;
use aether_render::ViewportCamera;
use aether_scene::serialization::pretty_config;
use aether_scene::{
    create_prefab_variant, instantiate_prefab, save_prefab_ron, AudioListenerTag, BehaviorTreeRef,
    BlueprintRef, BodyType, CameraComponent, CameraProjection, Collider2DDesc, Collider2DShape,
    Collider3DDesc, Collider3DShape, FsmRef, Light2D, Light2DKind, LightComponent, LightKind,
    MaterialData, MeshRenderer, MeshSource, Name, NavAgentComponent, NetworkAuthority,
    NetworkIdentity, NetworkSyncState, ParticleEmitterComponent, PostProcessVolume, PrefabData,
    PrimitiveKind, RhaiScriptRef, RigidBody2DDesc, RigidBody3DDesc, Scene, SequencePlayerRef,
    SerializedScene, SkinnedMesh, SplineComponent, Sprite2D, Tag, TerrainComponent, Tilemap2D,
    Transform, UiCanvasComponent, VirtualCamera, VoxelTerrainComponent, WasmScriptRef,
    WorldPartitionComponent,
};
use aether_scripting::BlueprintGraph;
use aether_terrain::{build_terrain_mesh, Spline3D, TerrainAsset};
use aether_ui::UiDocument;
use aether_wasm::demo_orbital_beacon_wat;
use anyhow::{Context, Result};
use glam::{Quat, Vec2, Vec3};
use uuid::Uuid;

const DEMO_3D_CRYSTAL_MONOLITH_SEED: u128 = 0x1030;
const DEMO_3D_HERO_BIPED_SEED: u128 = 0x1068;
const DEMO_3D_ORBIT_LIGHT_SEED: u128 = 0x1081;

/// Paths written by [`write_showcase_assets`].
#[derive(Clone, Debug)]
pub struct ShowcaseAssetPaths {
    pub scene_3d: PathBuf,
    pub scene_2d: PathBuf,
    pub scene_world: PathBuf,
    pub blueprint_spin_bob: PathBuf,
    pub script_orbit_light: PathBuf,
    pub script_beacon_2d: PathBuf,
    pub script_orbital_beacon_wat: PathBuf,
    pub prefab_crate: PathBuf,
    pub prefab_gold_crate_variant: PathBuf,
    pub matgraph_plasma_energy: PathBuf,
    pub matgraph_iridescent_metal: PathBuf,
    pub matgraph_procedural_checker: PathBuf,
    pub anim_biped: PathBuf,
    pub seq_showcase: PathBuf,
    pub fx_plasma_sparks: PathBuf,
    pub fx_ember_fountain: PathBuf,
    pub fx_magic_aura: PathBuf,
    pub terrain_highland_valley: PathBuf,
    pub navmesh_highland_valley: PathBuf,
    pub bt_patrol_guard: PathBuf,
    pub fsm_npc_guardian: PathBuf,
    pub ui_world_hud: PathBuf,
    pub input_gameplay: PathBuf,
    pub export_showcase_linux: PathBuf,
    pub net_multiplayer_session: PathBuf,
}

/// Deterministic UUID generator so exported showcase assets stay byte-stable across runs.
fn stable_guid(seed: u128) -> EntityGuid {
    EntityGuid(Uuid::from_u128(0xAE74_E200_0000_0000_0000_0000_0000_0000u128 | seed))
}

fn spawn_named(
    scene: &mut Scene,
    seed: u128,
    name: &str,
    transform: Transform,
) -> aether_core::hecs::Entity {
    let e = scene.spawn_with_guid(stable_guid(seed), name);
    if let Ok(mut tf) = scene.world.get::<&mut Transform>(e) {
        *tf = transform;
    }
    e
}

/// Rhai script orbiting a warm point light around `(0.0, 3.2, 0.0)` at radius `4.8`.
pub fn demo_orbit_light_rhai() -> &'static str {
    r#"fn on_start(ctx) {
    ctx.log("Rhai orbit light ready!");
}

fn on_update(ctx, dt) {
    let t = ctx.elapsed();
    let radius = 4.8;
    let x = cos(t * 0.85) * radius;
    let z = sin(t * 0.85) * radius;
    let y = 3.2 + sin(t * 1.5) * 0.55;
    ctx.set_pos(vec3(x, y, z));
    ctx.rotate_y(dt * 35.0);
}
"#
}

/// Rhai script smoothly orbiting and spinning the vibrant 2D beacon sprite in XY.
pub fn demo_beacon_2d_rhai() -> &'static str {
    r#"fn on_start(ctx) {
    ctx.log("2D beacon script ready!");
}

fn on_update(ctx, dt) {
    let t = ctx.elapsed();
    let x = cos(t * 1.35) * 2.1;
    let y = 1.9 + sin(t * 2.7) * 0.55;
    ctx.set_pos(vec3(x, y, 0.0));
    ctx.rotate_euler(vec3(0.0, 0.0, dt * 80.0));
}
"#
}

/// Builds the reusable dynamic PBR physics crate prefab (`assets/prefabs/physics_crate.prefab.ron`).
///
/// The cube primitive spans `[-0.5, +0.5]` on each axis, so `Collider3DShape::Cuboid(Vec3::splat(0.5))`
/// automatically matches any uniform or non-uniform `Transform::scale`.
pub fn build_physics_crate_prefab() -> PrefabData {
    let mut scene = Scene::new("PhysicsCratePrefab");
    let crate_entity = spawn_named(
        &mut scene,
        0x9001,
        "PhysicsCrate",
        Transform::from_pos_rot_scale(Vec3::ZERO, Quat::IDENTITY, Vec3::splat(0.76)),
    );
    let _ = scene.world.insert_one(crate_entity, Tag("crate".to_string()));
    let _ = scene.world.insert_one(
        crate_entity,
        MeshRenderer {
            mesh: MeshSource::Primitive(PrimitiveKind::Cube),
            material: MaterialData {
                base_color: [0.85, 0.34, 0.03, 1.0],
                metallic: 0.14,
                roughness: 0.34,
                emissive: [0.0, 0.0, 0.0],
                emissive_strength: 0.0,
                albedo_texture: None,
                ..Default::default()
            },
            cast_shadows: true,
            visible: true,
            use_meshlets: false,
        },
    );
    let _ = scene.world.insert_one(
        crate_entity,
        RigidBody3DDesc {
            body_type: BodyType::Dynamic,
            mass: 2.0,
            linear_damping: 0.05,
            angular_damping: 0.12,
            gravity_scale: 1.0,
            lock_rotations: false,
        },
    );
    let _ = scene.world.insert_one(
        crate_entity,
        Collider3DDesc {
            shape: Collider3DShape::Cuboid(Vec3::splat(0.5)),
            restitution: 0.22,
            friction: 0.42,
            is_sensor: false,
        },
    );

    let mut prefab =
        PrefabData::from_subtree(&scene, crate_entity, "PhysicsCrate").expect("valid crate prefab");
    prefab.source_path = Some("prefabs/physics_crate.prefab.ron".to_string());
    prefab
}

/// Builds the brushed-gold physics crate prefab variant derived from `physics_crate.prefab.ron`.
pub fn build_gold_crate_variant_prefab() -> PrefabData {
    let base = build_physics_crate_prefab();
    let mut overrides = HashMap::new();
    overrides.insert(
        "material.base_color".to_string(),
        FieldValue::Color([0.96, 0.72, 0.18, 1.0]),
    );
    overrides.insert("material.metallic".to_string(), FieldValue::Float(0.95));
    overrides.insert("material.roughness".to_string(), FieldValue::Float(0.20));

    let mut variant = create_prefab_variant(
        "Gold Crate Variant",
        "prefabs/physics_crate.prefab.ron",
        &base,
        overrides,
    );
    variant.source_path = Some("prefabs/gold_crate_variant.prefab.ron".to_string());
    variant
}

/// Builds the canonical 3D PBR showcase scene (`assets/scenes/demo_3d.aether.ron`).
///
/// Colors are authored in linear RGB space to match the Cook-Torrance GGX PBR + ACES pipeline.
pub fn build_demo_3d_scene() -> Scene {
    let mut scene = Scene::new("Aether 3D PBR Showcase");

    // Primary perspective camera matching the hero VirtualCamera framing for balanced 1280x720 composition.
    let hero_cam_pos = Vec3::new(0.0, 4.9, 12.6);
    let hero_cam_target = Vec3::new(0.0, 1.5, 0.0);
    let cam_pose = ViewportCamera::from_look_at(hero_cam_pos, hero_cam_target, Vec3::Y, 46.0);
    let main_cam = spawn_named(
        &mut scene,
        0x1001,
        "MainCamera",
        Transform::from_pos_rot_scale(cam_pose.position, cam_pose.rotation, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        main_cam,
        CameraComponent {
            projection: CameraProjection::Perspective { fov_y_deg: 46.0 },
            near: 0.1,
            far: 250.0,
            is_primary: true,
            clear_color: [0.04, 0.05, 0.08, 1.0],
        },
    );
    let _ = scene.world.insert_one(main_cam, AudioListenerTag);

    // Primary hero virtual camera (highest priority, active at startup).
    let main_vcam = spawn_named(
        &mut scene,
        0x1002,
        "MainHeroVCam",
        Transform::from_pos_rot_scale(cam_pose.position, cam_pose.rotation, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        main_vcam,
        VirtualCamera {
            priority: 10,
            active: true,
            fov_y_deg: 46.0,
            near: 0.1,
            far: 250.0,
            follow_target: None,
            follow_offset: Vec3::ZERO,
            look_at_target: None,
            damping: 0.0,
            blend_time: 0.75,
            shake_amplitude: 0.0,
            shake_frequency: 8.0,
        },
    );

    // Secondary close-up virtual camera targeting HeroBiped for smooth priority cut/blend demos.
    let biped_pos = Vec3::new(-3.2, 0.0, 0.4);
    let biped_vcam_pos = Vec3::new(-1.95, 1.15, 4.75);
    let biped_vcam_pose = ViewportCamera::from_look_at(biped_vcam_pos, biped_pos, Vec3::Y, 54.0);
    let biped_vcam = spawn_named(
        &mut scene,
        0x1003,
        "BipedCloseUpVCam",
        Transform::from_pos_rot_scale(biped_vcam_pose.position, biped_vcam_pose.rotation, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        biped_vcam,
        VirtualCamera {
            priority: 5,
            active: true,
            fov_y_deg: 54.0,
            near: 0.1,
            far: 250.0,
            follow_target: None,
            follow_offset: Vec3::ZERO,
            look_at_target: Some(stable_guid(DEMO_3D_HERO_BIPED_SEED)),
            damping: 6.0,
            blend_time: 0.75,
            shake_amplitude: 0.0,
            shake_frequency: 8.0,
        },
    );

    // Wide dark-slate visual floor sweeping cleanly to the horizon (y = 0.0).
    let floor = spawn_named(
        &mut scene,
        0x1010,
        "GroundFloor",
        Transform::from_pos_rot_scale(Vec3::ZERO, Quat::IDENTITY, Vec3::new(140.0, 1.0, 140.0)),
    );
    let _ = scene.world.insert_one(
        floor,
        MeshRenderer {
            mesh: MeshSource::Primitive(PrimitiveKind::Plane),
            material: MaterialData {
                base_color: [0.032, 0.038, 0.055, 1.0],
                metallic: 0.18,
                roughness: 0.42,
                emissive: [0.0, 0.0, 0.0],
                emissive_strength: 0.0,
                albedo_texture: None,
                ..Default::default()
            },
            cast_shadows: false,
            visible: true,
            use_meshlets: false,
        },
    );

    // Matching static ground collider whose top surface sits flush at y = 0.0 (-0.1 + 0.1).
    let floor_col = spawn_named(
        &mut scene,
        0x1011,
        "GroundCollider",
        Transform::from_pos_rot_scale(
            Vec3::new(0.0, -0.1, 0.0),
            Quat::IDENTITY,
            Vec3::new(60.0, 1.0, 60.0),
        ),
    );
    let _ = scene.world.insert_one(
        floor_col,
        RigidBody3DDesc {
            body_type: BodyType::Fixed,
            ..Default::default()
        },
    );
    let _ = scene.world.insert_one(
        floor_col,
        Collider3DDesc {
            shape: Collider3DShape::Cuboid(Vec3::new(0.5, 0.1, 0.5)),
            restitution: 0.18,
            friction: 0.65,
            is_sensor: false,
        },
    );

    // Central two-tier anodized metallic pedestal (base y in [0, 0.26], upper y in [0.26, 0.70]).
    let ped_base = spawn_named(
        &mut scene,
        0x1020,
        "PedestalBase",
        Transform::from_pos_rot_scale(
            Vec3::new(0.0, 0.13, 0.0),
            Quat::IDENTITY,
            Vec3::new(3.4, 0.26, 3.4),
        ),
    );
    let _ = scene.world.insert_one(
        ped_base,
        MeshRenderer {
            mesh: MeshSource::Primitive(PrimitiveKind::Cylinder),
            material: MaterialData {
                base_color: [0.025, 0.030, 0.042, 1.0],
                metallic: 0.78,
                roughness: 0.26,
                ..Default::default()
            },
            cast_shadows: true,
            visible: true,
            use_meshlets: false,
        },
    );

    let ped_top = spawn_named(
        &mut scene,
        0x1021,
        "PedestalTier",
        Transform::from_pos_rot_scale(
            Vec3::new(0.0, 0.48, 0.0),
            Quat::IDENTITY,
            Vec3::new(2.2, 0.44, 2.2),
        ),
    );
    let _ = scene.world.insert_one(
        ped_top,
        MeshRenderer {
            mesh: MeshSource::Primitive(PrimitiveKind::Cylinder),
            material: MaterialData {
                base_color: [0.035, 0.042, 0.060, 1.0],
                metallic: 0.82,
                roughness: 0.22,
                ..Default::default()
            },
            cast_shadows: true,
            visible: true,
            use_meshlets: false,
        },
    );

    // Sleek recessed glowing cyan collar hugging the upper pedestal lip.
    let ped_collar = spawn_named(
        &mut scene,
        0x1022,
        "PedestalGlowCollar",
        Transform::from_pos_rot_scale(
            Vec3::new(0.0, 0.68, 0.0),
            Quat::IDENTITY,
            Vec3::new(2.32, 0.075, 2.32),
        ),
    );
    let _ = scene.world.insert_one(
        ped_collar,
        MeshRenderer {
            mesh: MeshSource::Primitive(PrimitiveKind::Cylinder),
            material: MaterialData {
                base_color: [0.02, 0.55, 0.78, 1.0],
                metallic: 0.45,
                roughness: 0.18,
                emissive: [0.04, 0.84, 1.0],
                emissive_strength: 1.85,
                albedo_texture: None,
                ..Default::default()
            },
            cast_shadows: false,
            visible: true,
            use_meshlets: false,
        },
    );

    // Uniform-scale Blueprint root driving the floating glowing cyan monolith + orbital shards.
    let crystal_root = spawn_named(
        &mut scene,
        DEMO_3D_CRYSTAL_MONOLITH_SEED,
        "CrystalMonolith",
        Transform::from_pos_rot_scale(Vec3::new(0.0, 2.0, 0.0), Quat::IDENTITY, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        crystal_root,
        BlueprintRef {
            path: "blueprints/spin_and_bob.bp.ron".to_string(),
            enabled: true,
        },
    );

    let crystal_shard = spawn_named(
        &mut scene,
        0x1031,
        "CrystalShard",
        Transform::from_pos_rot_scale(
            Vec3::ZERO,
            Quat::from_rotation_y(45.0_f32.to_radians()),
            Vec3::new(0.84, 1.62, 0.84),
        ),
    );
    let _ = scene.world.insert_one(
        crystal_shard,
        MeshRenderer {
            mesh: MeshSource::Primitive(PrimitiveKind::Cube),
            material: MaterialData {
                base_color: [0.02, 0.44, 0.68, 1.0],
                metallic: 0.70,
                roughness: 0.14,
                emissive: [0.05, 0.82, 1.0],
                emissive_strength: 1.55,
                albedo_texture: None,
                shader_graph: Some("materials/plasma_energy.matgraph.ron".to_string()),
                ..Default::default()
            },
            cast_shadows: true,
            visible: true,
            use_meshlets: false,
        },
    );
    let _ = scene.set_parent(crystal_shard, Some(crystal_root));

    // Twin gold orbital diamond satellites rotating cleanly around the monolith with zero shear.
    for (seed, name, local_pos) in [
        (0x1032, "CrystalSatellite_A", Vec3::new(1.22, 0.18, 0.0)),
        (0x1033, "CrystalSatellite_B", Vec3::new(-1.22, -0.18, 0.0)),
    ] {
        let sat = spawn_named(
            &mut scene,
            seed,
            name,
            Transform::from_pos_rot_scale(
                local_pos,
                Quat::from_euler(
                    glam::EulerRot::YXZ,
                    45.0_f32.to_radians(),
                    35.26_f32.to_radians(),
                    0.0,
                ),
                Vec3::splat(0.28),
            ),
        );
        let _ = scene.world.insert_one(
            sat,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Cube),
                material: MaterialData {
                    base_color: [0.95, 0.62, 0.14, 1.0],
                    metallic: 0.96,
                    roughness: 0.16,
                    emissive: [1.0, 0.62, 0.16],
                    emissive_strength: 0.9,
                    albedo_texture: None,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );
        let _ = scene.set_parent(sat, Some(crystal_root));
    }

    // Left foreground arc of 4 PBR calibration spheres (diameter = 1.3 -> radius = 0.65, flush on y=0).
    struct SphereSpec {
        seed: u128,
        name: &'static str,
        pos: Vec3,
        base_color: [f32; 4],
        metallic: f32,
        roughness: f32,
    }
    let sphere_specs = [
        SphereSpec {
            seed: 0x1040,
            name: "Sphere_MirrorChrome",
            pos: Vec3::new(-5.0, 0.65, 1.2),
            base_color: [0.84, 0.87, 0.92, 1.0],
            metallic: 1.0,
            roughness: 0.08,
        },
        SphereSpec {
            seed: 0x1041,
            name: "Sphere_BrushedGold",
            pos: Vec3::new(-3.65, 0.65, 2.35),
            base_color: [0.95, 0.60, 0.14, 1.0],
            metallic: 1.0,
            roughness: 0.24,
        },
        SphereSpec {
            seed: 0x1042,
            name: "Sphere_SatinCobalt",
            pos: Vec3::new(-2.15, 0.65, 2.95),
            base_color: [0.03, 0.14, 0.72, 1.0],
            metallic: 0.30,
            roughness: 0.32,
        },
        SphereSpec {
            seed: 0x1043,
            name: "Sphere_MatteTerracotta",
            pos: Vec3::new(-0.55, 0.65, 3.25),
            base_color: [0.58, 0.11, 0.05, 1.0],
            metallic: 0.0,
            roughness: 0.84,
        },
    ];
    for spec in sphere_specs {
        let s = spawn_named(
            &mut scene,
            spec.seed,
            spec.name,
            Transform::from_pos_rot_scale(spec.pos, Quat::IDENTITY, Vec3::splat(1.3)),
        );
        let _ = scene.world.insert_one(
            s,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Sphere),
                material: MaterialData {
                    base_color: spec.base_color,
                    metallic: spec.metallic,
                    roughness: spec.roughness,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: true,
            },
        );
        let _ = scene.world.insert_one(
            s,
            RigidBody3DDesc {
                body_type: BodyType::Fixed,
                ..Default::default()
            },
        );
        let _ = scene.world.insert_one(
            s,
            Collider3DDesc {
                shape: Collider3DShape::Ball(0.5),
                restitution: 0.3,
                friction: 0.5,
                is_sensor: false,
            },
        );
    }

    // Right side tilted ramp (+18 deg around Z lifts +X end to y=1.50m and seats -X end on floor).
    let ramp = spawn_named(
        &mut scene,
        0x1050,
        "PhysicsRamp",
        Transform::from_pos_rot_scale(
            Vec3::new(3.9, 0.72, 0.8),
            Quat::from_rotation_z(18.0_f32.to_radians()),
            Vec3::new(4.2, 0.28, 2.4),
        ),
    );
    let _ = scene.world.insert_one(
        ramp,
        MeshRenderer {
            mesh: MeshSource::Primitive(PrimitiveKind::Cube),
            material: MaterialData {
                base_color: [0.055, 0.065, 0.088, 1.0],
                metallic: 0.60,
                roughness: 0.34,
                ..Default::default()
            },
            cast_shadows: true,
            visible: true,
            use_meshlets: false,
        },
    );
    let _ = scene.world.insert_one(
        ramp,
        RigidBody3DDesc {
            body_type: BodyType::Fixed,
            ..Default::default()
        },
    );
    let _ = scene.world.insert_one(
        ramp,
        Collider3DDesc {
            shape: Collider3DShape::Cuboid(Vec3::splat(0.5)),
            restitution: 0.15,
            friction: 0.32,
            is_sensor: false,
        },
    );

    // Structural support column beneath the raised end of the ramp.
    let ramp_support = spawn_named(
        &mut scene,
        0x1051,
        "RampSupport",
        Transform::from_pos_rot_scale(
            Vec3::new(5.65, 0.58, 0.8),
            Quat::IDENTITY,
            Vec3::new(0.42, 1.16, 2.1),
        ),
    );
    let _ = scene.world.insert_one(
        ramp_support,
        MeshRenderer {
            mesh: MeshSource::Primitive(PrimitiveKind::Cube),
            material: MaterialData {
                base_color: [0.032, 0.038, 0.052, 1.0],
                metallic: 0.68,
                roughness: 0.32,
                ..Default::default()
            },
            cast_shadows: true,
            visible: true,
            use_meshlets: false,
        },
    );

    // Dynamic physics crates instantiated from the reusable prefab.
    // Empty overrides map guarantees byte-deterministic RON serialization across Rust HashMap seeds.
    let crate_prefab = build_physics_crate_prefab();
    let empty_overrides = HashMap::new();
    let crate_specs: &[(u128, &str, Vec3, Vec3, [f32; 4])] = &[
        (
            0x1060,
            "Crate_RampAmber",
            Vec3::new(4.75, 2.10, 0.55),
            Vec3::new(0.0, 12.0, -8.0),
            [0.86, 0.34, 0.03, 1.0],
        ),
        (
            0x1061,
            "Crate_RampCoral",
            Vec3::new(3.85, 2.55, 1.05),
            Vec3::new(8.0, -18.0, 10.0),
            [0.74, 0.09, 0.04, 1.0],
        ),
        (
            0x1062,
            "Crate_StackTeal",
            Vec3::new(2.90, 0.42, 2.55),
            Vec3::new(0.0, 18.0, 0.0),
            [0.02, 0.42, 0.38, 1.0],
        ),
        (
            0x1063,
            "Crate_StackGold",
            Vec3::new(3.12, 1.24, 2.55),
            Vec3::new(0.0, -24.0, 0.0),
            [0.92, 0.56, 0.04, 1.0],
        ),
    ];
    for &(seed, name, pos, rot_deg, color) in crate_specs {
        let entity = instantiate_prefab(&mut scene, &crate_prefab, &empty_overrides)
            .expect("instantiate crate");
        let _ = scene.world.insert_one(entity, stable_guid(seed));
        let _ = scene.world.insert_one(entity, Name(name.to_string()));
        if let Ok(mut tf) = scene.world.get::<&mut Transform>(entity) {
            tf.position = pos;
            tf.set_euler_degrees(rot_deg);
        }
        if let Ok(mut mr) = scene.world.get::<&mut MeshRenderer>(entity) {
            mr.material.base_color = color;
        }
    }

    // Prefab variant instance with an extra local override so Inspector shows live Prefab Diffs.
    let gold_variant = build_gold_crate_variant_prefab();
    let mut gold_local_overrides = HashMap::new();
    gold_local_overrides.insert("material.roughness".to_string(), FieldValue::Float(0.28));
    let gold_crate = instantiate_prefab(&mut scene, &gold_variant, &gold_local_overrides)
        .expect("instantiate gold crate variant");
    let _ = scene.world.insert_one(gold_crate, stable_guid(0x1064));
    let _ = scene
        .world
        .insert_one(gold_crate, Name("GoldCrateVariant".to_string()));
    if let Ok(mut tf) = scene.world.get::<&mut Transform>(gold_crate) {
        tf.position = Vec3::new(1.85, 0.38, 2.75);
        tf.set_euler_degrees(Vec3::new(0.0, 22.0, 0.0));
    }

    // Stylized metallic-robot biped standing cleanly on y = 0.0 facing slightly toward the camera.
    let hero_biped = spawn_named(
        &mut scene,
        DEMO_3D_HERO_BIPED_SEED,
        "HeroBiped",
        Transform::from_pos_rot_scale(
            Vec3::new(-3.2, 0.0, 0.4),
            Quat::from_rotation_y(196.0_f32.to_radians()),
            Vec3::ONE,
        ),
    );
    let _ = scene.world.insert_one(
        hero_biped,
        MeshRenderer {
            mesh: MeshSource::Asset(BUILTIN_RIGGED_BIPED.to_string()),
            material: MaterialData {
                base_color: [0.92, 0.94, 0.98, 1.0],
                metallic: 0.72,
                roughness: 0.24,
                ..Default::default()
            },
            cast_shadows: true,
            visible: true,
            use_meshlets: false,
        },
    );
    let _ = scene.world.insert_one(
        hero_biped,
        SkinnedMesh {
            skeleton_asset: BUILTIN_RIGGED_BIPED.to_string(),
            animator_asset: Some("animations/biped_animator.anim.ron".to_string()),
            active_clip: Some("Wave".to_string()),
            speed: 1.0,
            playing: true,
            blend_param: 0.0,
            bone_matrices: Vec::new(),
        },
    );

    // Background architectural monument arch (flanking pillars + lintel) with generous clearance.
    let arch_mat = MaterialData {
        base_color: [0.22, 0.20, 0.19, 1.0],
        metallic: 0.08,
        roughness: 0.72,
        ..Default::default()
    };
    for (seed, name, x) in [(0x1070, "ArchPillar_Left", -4.45), (0x1071, "ArchPillar_Right", 4.45)] {
        let p = spawn_named(
            &mut scene,
            seed,
            name,
            Transform::from_pos_rot_scale(
                Vec3::new(x, 2.38, -3.7),
                Quat::IDENTITY,
                Vec3::new(0.74, 4.76, 0.74),
            ),
        );
        let _ = scene.world.insert_one(
            p,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Cylinder),
                material: arch_mat.clone(),
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );
    }
    let lintel = spawn_named(
        &mut scene,
        0x1072,
        "ArchLintel",
        Transform::from_pos_rot_scale(
            Vec3::new(0.0, 4.98, -3.7),
            Quat::IDENTITY,
            Vec3::new(10.3, 0.44, 0.92),
        ),
    );
    let _ = scene.world.insert_one(
        lintel,
        MeshRenderer {
            mesh: MeshSource::Primitive(PrimitiveKind::Cube),
            material: arch_mat,
            cast_shadows: true,
            visible: true,
            use_meshlets: false,
        },
    );

    // Standing iridescent-metal torus framing the crystal monolith cleanly inside the arch.
    let backdrop_torus = spawn_named(
        &mut scene,
        0x1073,
        "BackdropTorus",
        Transform::from_pos_rot_scale(
            Vec3::new(0.0, 2.22, -2.65),
            Quat::from_rotation_x(90.0_f32.to_radians()),
            Vec3::new(3.25, 1.75, 3.25),
        ),
    );
    let _ = scene.world.insert_one(
        backdrop_torus,
        MeshRenderer {
            mesh: MeshSource::Primitive(PrimitiveKind::Torus),
            material: MaterialData {
                base_color: [0.72, 0.46, 0.16, 1.0],
                metallic: 0.94,
                roughness: 0.24,
                shader_graph: Some("materials/iridescent_metal.matgraph.ron".to_string()),
                ..Default::default()
            },
            cast_shadows: true,
            visible: true,
            use_meshlets: true,
        },
    );

    // Left accent capsule (total height = 2.0 at unit scale -> y = 1.15 sits flush on y = 0.0).
    let accent_capsule = spawn_named(
        &mut scene,
        0x1074,
        "AccentCapsule",
        Transform::from_pos_rot_scale(
            Vec3::new(-5.8, 1.15, -1.6),
            Quat::IDENTITY,
            Vec3::new(0.9, 1.15, 0.9),
        ),
    );
    let _ = scene.world.insert_one(
        accent_capsule,
        MeshRenderer {
            mesh: MeshSource::Primitive(PrimitiveKind::Capsule),
            material: MaterialData {
                base_color: [0.62, 0.04, 0.12, 1.0],
                metallic: 0.12,
                roughness: 0.22,
                ..Default::default()
            },
            cast_shadows: true,
            visible: true,
            use_meshlets: true,
        },
    );

    // Primary directional sun light angled down-forward-left with shadow casting enabled.
    let sun_pose = ViewportCamera::from_look_at(
        Vec3::new(-9.0, 10.5, 6.5),
        Vec3::ZERO,
        Vec3::Y,
        60.0,
    );
    let sun = spawn_named(
        &mut scene,
        0x1080,
        "SunDirectionalLight",
        Transform::from_pos_rot_scale(sun_pose.position, sun_pose.rotation, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        sun,
        LightComponent {
            kind: LightKind::Directional,
            color: [1.0, 0.96, 0.88],
            intensity: 3.2,
            cast_shadows: true,
        },
    );

    // Orbiting warm point light driven by Rhai, paired with an emissive marker orb child.
    let orbit_light = spawn_named(
        &mut scene,
        DEMO_3D_ORBIT_LIGHT_SEED,
        "OrbitWarmLight",
        Transform::from_pos_rot_scale(Vec3::new(4.8, 3.2, 0.0), Quat::IDENTITY, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        orbit_light,
        LightComponent {
            kind: LightKind::Point { range: 16.0 },
            color: [1.0, 0.55, 0.2],
            intensity: 14.0,
            cast_shadows: false,
        },
    );
    let _ = scene.world.insert_one(
        orbit_light,
        RhaiScriptRef {
            path: "scripts/orbit_light.rhai".to_string(),
            enabled: true,
        },
    );

    let orbit_orb = spawn_named(
        &mut scene,
        0x1082,
        "OrbitLightOrb",
        Transform::from_pos_rot_scale(Vec3::ZERO, Quat::IDENTITY, Vec3::splat(0.36)),
    );
    let _ = scene.world.insert_one(
        orbit_orb,
        MeshRenderer {
            mesh: MeshSource::Primitive(PrimitiveKind::Sphere),
            material: MaterialData {
                base_color: [1.0, 0.84, 0.50, 1.0],
                metallic: 0.0,
                roughness: 0.2,
                emissive: [1.0, 0.58, 0.20],
                emissive_strength: 3.2,
                albedo_texture: None,
                ..Default::default()
            },
            cast_shadows: false,
            visible: true,
            use_meshlets: false,
        },
    );
    let _ = scene.set_parent(orbit_orb, Some(orbit_light));

    // Cool sky fill point light on the opposite side for crisp rim contrast.
    let cool_fill = spawn_named(
        &mut scene,
        0x1083,
        "CoolFillLight",
        Transform::from_pos_rot_scale(Vec3::new(-6.2, 4.4, -2.5), Quat::IDENTITY, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        cool_fill,
        LightComponent {
            kind: LightKind::Point { range: 18.0 },
            color: [0.35, 0.65, 1.0],
            intensity: 7.0,
            cast_shadows: false,
        },
    );

    // Looping timeline sequence animating the orbiting key light and monolith events.
    let cinematic = spawn_named(&mut scene, 0x1090, "ShowcaseCinematic", Transform::default());
    let _ = scene.world.insert_one(
        cinematic,
        SequencePlayerRef {
            path: "sequences/showcase_cinematic.seq.ron".to_string(),
            playing: true,
            looping: true,
            time: 0.0,
        },
    );

    // Global post-processing volume tuning exposure, bloom, SSGI, volumetric fog, and color grading.
    let post_process = spawn_named(&mut scene, 0x1091, "GlobalPostProcess", Transform::default());
    let _ = scene.world.insert_one(
        post_process,
        PostProcessVolume {
            is_global: true,
            exposure: 1.05,
            bloom_intensity: 0.42,
            bloom_threshold: 0.95,
            ssao_strength: 0.55,
            ssgi_intensity: 0.48,
            fog_enabled: true,
            fog_density: 0.0085,
            fog_color: [0.52, 0.65, 0.86],
            fog_height_falloff: 0.20,
            fog_scattering: 0.55,
            vignette_intensity: 0.14,
            chromatic_aberration: 0.0008,
            saturation: 1.06,
            contrast: 1.04,
            temperature: 0.02,
            tint: 0.0,
            ..Default::default()
        },
    );

    // Plasma sparks swirling around the central crystal monolith.
    let crystal_sparks = spawn_named(
        &mut scene,
        0x1095,
        "CrystalSparksFX",
        Transform::from_position(Vec3::new(0.0, 1.35, 0.0)),
    );
    let _ = scene.world.insert_one(
        crystal_sparks,
        ParticleEmitterComponent {
            asset_path: "fx/plasma_sparks.fx.ron".to_string(),
            playing: true,
            seed: 42,
            intensity_scale: 1.0,
            preset_fallback: Some("plasma_sparks".to_string()),
        },
    );

    // Rising ember fountain beside the physics ramp.
    let ember_fountain = spawn_named(
        &mut scene,
        0x1096,
        "EmberFountainFX",
        Transform::from_position(Vec3::new(3.6, 0.35, -1.6)),
    );
    let _ = scene.world.insert_one(
        ember_fountain,
        ParticleEmitterComponent {
            asset_path: "fx/ember_fountain.fx.ron".to_string(),
            playing: true,
            seed: 77,
            intensity_scale: 1.0,
            preset_fallback: Some("ember_fountain".to_string()),
        },
    );

    rebuild_scene_with_fresh_guids(scene)
}

/// Ensures `Scene`'s internal `guid_to_entity` map matches live `EntityGuid` components.
fn rebuild_scene_with_fresh_guids(scene: Scene) -> Scene {
    let serialized = aether_scene::SerializedScene::from_scene(&scene);
    serialized.into_scene().expect("rebuild scene guid index")
}

/// Builds the vibrant canonical 2D sprite + physics showcase (`assets/scenes/demo_2d.aether.ron`).
pub fn build_demo_2d_scene() -> Scene {
    let mut scene = Scene::new("Aether 2D Sprite Showcase");

    // Orthographic camera covering y in [-5, +5] and x in [-8.89, +8.89] at 16:9.
    let cam = spawn_named(
        &mut scene,
        0x2001,
        "Camera2D",
        Transform::from_pos_rot_scale(Vec3::new(0.0, 0.0, 10.0), Quat::IDENTITY, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        cam,
        CameraComponent {
            projection: CameraProjection::Orthographic { size: 10.0 },
            near: 0.1,
            far: 100.0,
            is_primary: true,
            clear_color: [0.08, 0.10, 0.16, 1.0],
        },
    );
    let _ = scene.world.insert_one(cam, AudioListenerTag);

    // Layered backdrop shapes (z_order -10 to -2), tuned so foreground actors pop with high contrast.
    struct BackdropSpec {
        seed: u128,
        name: &'static str,
        pos: Vec3,
        rot: Quat,
        size: Vec2,
        color: [f32; 4],
        z_order: i32,
    }
    let backdrop_specs = [
        BackdropSpec {
            seed: 0x2010,
            name: "Backdrop_UpperBand",
            pos: Vec3::new(0.0, 3.1, 0.0),
            rot: Quat::IDENTITY,
            size: Vec2::new(19.0, 4.2),
            color: [0.03, 0.04, 0.08, 1.0],
            z_order: -10,
        },
        BackdropSpec {
            seed: 0x2011,
            name: "Backdrop_SkyGlow",
            pos: Vec3::new(-5.4, 2.5, 0.0),
            rot: Quat::from_rotation_z(45.0_f32.to_radians()),
            size: Vec2::new(1.8, 1.8),
            color: [0.14, 0.28, 0.52, 0.72],
            z_order: -8,
        },
        BackdropSpec {
            seed: 0x2012,
            name: "Backdrop_Tower1",
            pos: Vec3::new(-6.6, -1.3, 0.0),
            rot: Quat::IDENTITY,
            size: Vec2::new(2.2, 5.2),
            color: [0.035, 0.048, 0.095, 1.0],
            z_order: -6,
        },
        BackdropSpec {
            seed: 0x2013,
            name: "Backdrop_Tower2",
            pos: Vec3::new(-3.2, -1.7, 0.0),
            rot: Quat::IDENTITY,
            size: Vec2::new(1.9, 4.2),
            color: [0.055, 0.075, 0.135, 1.0],
            z_order: -5,
        },
        BackdropSpec {
            seed: 0x2014,
            name: "Backdrop_Tower3",
            pos: Vec3::new(0.3, -1.2, 0.0),
            rot: Quat::IDENTITY,
            size: Vec2::new(2.6, 5.4),
            color: [0.048, 0.068, 0.125, 1.0],
            z_order: -6,
        },
        BackdropSpec {
            seed: 0x2015,
            name: "Backdrop_Tower4",
            pos: Vec3::new(3.9, -1.6, 0.0),
            rot: Quat::IDENTITY,
            size: Vec2::new(2.0, 4.5),
            color: [0.062, 0.085, 0.155, 1.0],
            z_order: -5,
        },
        BackdropSpec {
            seed: 0x2016,
            name: "Backdrop_Tower5",
            pos: Vec3::new(6.8, -1.0, 0.0),
            rot: Quat::IDENTITY,
            size: Vec2::new(2.3, 5.8),
            color: [0.038, 0.052, 0.105, 1.0],
            z_order: -6,
        },
        BackdropSpec {
            seed: 0x2017,
            name: "Backdrop_HorizonStrip",
            pos: Vec3::new(0.0, -2.95, 0.0),
            rot: Quat::IDENTITY,
            size: Vec2::new(18.0, 0.9),
            color: [0.05, 0.18, 0.26, 0.50],
            z_order: -2,
        },
    ];
    for spec in backdrop_specs {
        let e = spawn_named(
            &mut scene,
            spec.seed,
            spec.name,
            Transform::from_pos_rot_scale(spec.pos, spec.rot, Vec3::ONE),
        );
        let _ = scene.world.insert_one(
            e,
            Sprite2D {
                texture: None,
                color: spec.color,
                size: spec.size,
                pivot: Vec2::splat(0.5),
                z_order: spec.z_order,
                flip_x: false,
                flip_y: false,
                uv_rect: [0.0, 0.0, 1.0, 1.0],
            },
        );
    }

    // Sculpted 24x12 auto-tiled cavern tilemap (world x in [-9, +9], y in [-5, +4], z_order -1).
    let tilemap_pos = Vec3::new(0.0, -0.5, -0.5);
    let mut tilemap = Tilemap2D::new(24, 12, 0.75);
    tilemap.z_order = -1;

    // 1 = Slate Stone, 2 = Neon Cyan Trim, 3 = Amber Brick, 4 = Moss Platform, 5 = Hazard Gold.
    for x in 0..24 {
        tilemap.set_tile(x, 0, 1);
    }
    for y in 1..9 {
        for x in 0..2 {
            tilemap.set_tile(x, y, if y == 5 || y == 6 { 3 } else { 1 });
        }
        for x in 22..24 {
            tilemap.set_tile(x, y, if y == 5 || y == 6 { 3 } else { 1 });
        }
    }
    // Corner hazard trim markers.
    tilemap.set_tile(2, 1, 5);
    tilemap.set_tile(21, 1, 5);
    // Amber brick arch caps and high central overhang clearing the orbiting beacon.
    for x in 1..4 {
        tilemap.set_tile(x, 9, 3);
    }
    for x in 20..23 {
        tilemap.set_tile(x, 9, 3);
    }
    for x in 9..15 {
        tilemap.set_tile(x, 11, 3);
    }
    // Left lower moss step & stepped neon-cyan ledge (world y_top = -1.25, x in [-6.75, -2.25]).
    for x in 2..5 {
        tilemap.set_tile(x, 2, 4);
    }
    for x in 3..9 {
        tilemap.set_tile(x, 4, 2);
    }
    // Right moss platform ledge (world y_top = -0.50, x in [2.25, 6.75]).
    for x in 15..21 {
        tilemap.set_tile(x, 5, 4);
    }
    tilemap.recompute_auto_tiles();

    let collider_rects = tilemap.bake_collider_rects();
    let tilemap_entity = spawn_named(
        &mut scene,
        0x2020,
        "CavernTilemap",
        Transform::from_pos_rot_scale(tilemap_pos, Quat::IDENTITY, Vec3::ONE),
    );
    let _ = scene.world.insert_one(tilemap_entity, tilemap);

    // Baked static 2D colliders placed at world coordinates (PhysicsWorld2D syncs local Transform).
    for (idx, (center_local, half_extents)) in collider_rects.into_iter().enumerate() {
        let world_pos = Vec3::new(center_local.x, center_local.y + tilemap_pos.y, 0.0);
        let col_entity = spawn_named(
            &mut scene,
            0x2100 + idx as u128,
            &format!("TilemapCollider_{idx}"),
            Transform::from_pos_rot_scale(world_pos, Quat::IDENTITY, Vec3::ONE),
        );
        let _ = scene.world.insert_one(
            col_entity,
            RigidBody2DDesc {
                body_type: BodyType::Fixed,
                ..Default::default()
            },
        );
        let _ = scene.world.insert_one(
            col_entity,
            Collider2DDesc {
                shape: Collider2DShape::Cuboid(half_extents),
                restitution: 0.28,
                friction: 0.55,
                is_sensor: false,
            },
        );
    }

    // Vibrant hero character sprite dropping gently onto the main stone floor (y_top = -4.25).
    let hero = spawn_named(
        &mut scene,
        0x2030,
        "HeroSprite",
        Transform::from_pos_rot_scale(Vec3::new(0.0, -1.2, 0.0), Quat::IDENTITY, Vec3::ONE),
    );
    let hero_size = Vec2::new(1.15, 1.45);
    let _ = scene.world.insert_one(hero, Tag("player".to_string()));
    let _ = scene.world.insert_one(
        hero,
        Sprite2D {
            texture: None,
            color: [0.06, 0.80, 0.96, 1.0],
            size: hero_size,
            pivot: Vec2::splat(0.5),
            z_order: 4,
            ..Default::default()
        },
    );
    let _ = scene.world.insert_one(
        hero,
        RigidBody2DDesc {
            body_type: BodyType::Dynamic,
            mass: 2.0,
            linear_damping: 0.04,
            angular_damping: 0.1,
            gravity_scale: 1.0,
            lock_rotation: true,
        },
    );
    let _ = scene.world.insert_one(
        hero,
        Collider2DDesc {
            shape: Collider2DShape::Cuboid(hero_size * 0.5),
            restitution: 0.35,
            friction: 0.5,
            is_sensor: false,
        },
    );

    let visor = spawn_named(
        &mut scene,
        0x2031,
        "HeroVisor",
        Transform::from_pos_rot_scale(Vec3::new(0.16, 0.30, 0.0), Quat::IDENTITY, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        visor,
        Sprite2D {
            texture: None,
            color: [1.0, 0.94, 0.72, 1.0],
            size: Vec2::new(0.62, 0.24),
            pivot: Vec2::splat(0.5),
            z_order: 5,
            ..Default::default()
        },
    );
    let _ = scene.set_parent(visor, Some(hero));

    // Dynamic bouncing 2D physics boxes landing cleanly on the auto-tiled ledges.
    struct BoxSpec {
        seed: u128,
        name: &'static str,
        pos: Vec3,
        size: Vec2,
        color: [f32; 4],
        restitution: f32,
    }
    let boxes = [
        BoxSpec {
            seed: 0x2040,
            name: "BounceBox_Amber",
            pos: Vec3::new(-4.5, 1.4, 0.0),
            size: Vec2::new(0.95, 0.95),
            color: [0.98, 0.52, 0.06, 1.0],
            restitution: 0.48,
        },
        BoxSpec {
            seed: 0x2041,
            name: "BounceBox_Coral",
            pos: Vec3::new(-3.6, 2.8, 0.0),
            size: Vec2::new(0.78, 0.78),
            color: [0.92, 0.16, 0.18, 1.0],
            restitution: 0.52,
        },
        BoxSpec {
            seed: 0x2042,
            name: "BounceBox_Mint",
            pos: Vec3::new(3.8, 1.8, 0.0),
            size: Vec2::new(0.88, 0.88),
            color: [0.10, 0.88, 0.42, 1.0],
            restitution: 0.50,
        },
        BoxSpec {
            seed: 0x2043,
            name: "BounceBox_Violet",
            pos: Vec3::new(4.7, 3.0, 0.0),
            size: Vec2::new(0.72, 0.72),
            color: [0.64, 0.18, 0.94, 1.0],
            restitution: 0.54,
        },
    ];
    for spec in boxes {
        let b = spawn_named(
            &mut scene,
            spec.seed,
            spec.name,
            Transform::from_pos_rot_scale(spec.pos, Quat::IDENTITY, Vec3::ONE),
        );
        let _ = scene.world.insert_one(
            b,
            Sprite2D {
                texture: None,
                color: spec.color,
                size: spec.size,
                pivot: Vec2::splat(0.5),
                z_order: 3,
                ..Default::default()
            },
        );
        let _ = scene.world.insert_one(
            b,
            RigidBody2DDesc {
                body_type: BodyType::Dynamic,
                mass: 1.0,
                linear_damping: 0.02,
                angular_damping: 0.06,
                gravity_scale: 1.0,
                lock_rotation: false,
            },
        );
        let _ = scene.world.insert_one(
            b,
            Collider2DDesc {
                shape: Collider2DShape::Cuboid(spec.size * 0.5),
                restitution: spec.restitution,
                friction: 0.4,
                is_sensor: false,
            },
        );
    }

    // Glowing orbiting/spinning 2D beacon driven by `scripts/beacon_2d.rhai`.
    let beacon = spawn_named(
        &mut scene,
        0x2050,
        "OrbitBeacon2D",
        Transform::from_pos_rot_scale(Vec3::new(2.1, 1.9, 0.0), Quat::IDENTITY, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        beacon,
        Sprite2D {
            texture: None,
            color: [1.0, 0.88, 0.22, 1.0],
            size: Vec2::new(0.76, 0.76),
            pivot: Vec2::splat(0.5),
            z_order: 6,
            ..Default::default()
        },
    );
    let _ = scene.world.insert_one(
        beacon,
        RhaiScriptRef {
            path: "scripts/beacon_2d.rhai".to_string(),
            enabled: true,
        },
    );

    let beacon_halo = spawn_named(
        &mut scene,
        0x2051,
        "OrbitBeaconHalo",
        Transform::from_pos_rot_scale(
            Vec3::ZERO,
            Quat::from_rotation_z(45.0_f32.to_radians()),
            Vec3::ONE,
        ),
    );
    let _ = scene.world.insert_one(
        beacon_halo,
        Sprite2D {
            texture: None,
            color: [1.0, 0.46, 0.12, 0.62],
            size: Vec2::new(1.05, 1.05),
            pivot: Vec2::splat(0.5),
            z_order: 5,
            ..Default::default()
        },
    );
    let _ = scene.set_parent(beacon_halo, Some(beacon));

    // Four dynamic Light2D sources illuminating the beveled auto-tiles and sprites.
    let light_ambient = spawn_named(&mut scene, 0x2060, "Light2D_Ambient", Transform::default());
    let _ = scene.world.insert_one(
        light_ambient,
        Light2D {
            kind: Light2DKind::Ambient,
            color: [0.42, 0.48, 0.78],
            intensity: 0.42,
            radius: 50.0,
            falloff: 1.0,
            cast_shadows: false,
        },
    );

    let light_torch = spawn_named(
        &mut scene,
        0x2061,
        "Light2D_WarmTorch",
        Transform::from_position(Vec3::new(-5.2, 0.3, 0.0)),
    );
    let _ = scene.world.insert_one(
        light_torch,
        Light2D {
            kind: Light2DKind::Point,
            color: [1.0, 0.62, 0.22],
            intensity: 1.85,
            radius: 7.5,
            falloff: 1.35,
            cast_shadows: true,
        },
    );

    let light_hero = spawn_named(
        &mut scene,
        0x2062,
        "Light2D_HeroCyan",
        Transform::from_position(Vec3::new(0.0, -2.0, 0.0)),
    );
    let _ = scene.world.insert_one(
        light_hero,
        Light2D {
            kind: Light2DKind::Point,
            color: [0.18, 0.88, 1.0],
            intensity: 1.45,
            radius: 7.0,
            falloff: 1.4,
            cast_shadows: true,
        },
    );

    let light_spot = spawn_named(
        &mut scene,
        0x2063,
        "Light2D_MagentaSpot",
        Transform::from_position(Vec3::new(2.4, 2.9, 0.0)),
    );
    let _ = scene.world.insert_one(
        light_spot,
        Light2D {
            kind: Light2DKind::Spot {
                direction_deg: -75.0,
                cone_deg: 80.0,
            },
            color: [1.0, 0.24, 0.78],
            intensity: 1.9,
            radius: 10.5,
            falloff: 1.1,
            cast_shadows: true,
        },
    );

    scene.propagate_transforms();
    scene
}

/// Extracts triangle tuples from an indexed [`MeshData`] in index order.
pub(crate) fn mesh_triangles(mesh: &MeshData) -> Vec<(Vec3, Vec3, Vec3)> {
    mesh.indices
        .as_chunks::<3>()
        .0
        .iter()
        .filter_map(|tri| {
            let v0 = mesh.vertices.get(tri[0] as usize)?;
            let v1 = mesh.vertices.get(tri[1] as usize)?;
            let v2 = mesh.vertices.get(tri[2] as usize)?;
            Some((
                Vec3::from(v0.position),
                Vec3::from(v1.position),
                Vec3::from(v2.position),
            ))
        })
        .collect()
}

/// Returns the canonical Highland Valley terrain with the winding valley road carved cleanly into it.
pub fn build_carved_highland_valley() -> (TerrainAsset, Spline3D) {
    let mut terrain = TerrainAsset::preset_highland_valley();
    let mut road = Spline3D::preset_valley_road(&terrain);
    road.conform_to_terrain(&terrain, 0.0);
    road.carve_into_terrain(&mut terrain, 2.8, 1);
    road.conform_to_terrain(&terrain, 0.02);
    (terrain, road)
}

/// Builds a deterministic NavMesh baked from the carved Highland Valley terrain mesh.
pub(crate) fn build_highland_valley_navmesh(terrain: &TerrainAsset) -> NavMesh {
    let mesh = build_terrain_mesh(terrain);
    let tris = mesh_triangles(&mesh);
    bake_navmesh(&tris, &NavBuildConfig::default())
}

/// Builds the canonical M4 open-world showcase scene (`assets/scenes/demo_world.aether.ron`).
///
/// Features the carved Highland Valley heightfield, sculpted Surface Nets `StoneCaveArch`,
/// `ValleyRoad` spline, procedural foliage scatter, async `WorldStreamer`, 3 patrolling
/// `HeroBiped` guards driven by NavMesh + Crowd + BehaviorTree + FSM, golden-hour lighting,
/// campfire embers, atmospheric fog, and Retained UI HUD canvas.
pub fn build_demo_world_scene() -> Scene {
    let (terrain, road) = build_carved_highland_valley();
    let mut scene = Scene::new("Aether Highland World Showcase");

    // Scenic elevated vista overlooking the valley road, cave arch, forest, and patrolling guards.
    let cam_x = 10.5_f32;
    let cam_z = 22.0_f32;
    let cam_y = terrain.sample_height(cam_x, cam_z).max(7.0) + 3.2;
    let cam_target_y = terrain.sample_height(-2.4, -3.5) + 3.1;
    let cam_pose = ViewportCamera::from_look_at(
        Vec3::new(cam_x, cam_y, cam_z),
        Vec3::new(-2.4, cam_target_y, -3.5),
        Vec3::Y,
        48.0,
    );
    let main_cam = spawn_named(
        &mut scene,
        0x3001,
        "MainCamera",
        Transform::from_pos_rot_scale(cam_pose.position, cam_pose.rotation, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        main_cam,
        CameraComponent {
            projection: CameraProjection::Perspective { fov_y_deg: 48.0 },
            near: 0.15,
            far: 250.0,
            is_primary: true,
            clear_color: [0.18, 0.24, 0.34, 1.0],
        },
    );
    let _ = scene.world.insert_one(main_cam, AudioListenerTag);

    // Multi-biome heightfield terrain (white material tint lets Vertex3D splat colors shine).
    let highland = spawn_named(&mut scene, 0x3010, "HighlandTerrain", Transform::default());
    let _ = scene.world.insert_one(
        highland,
        TerrainComponent {
            asset_path: "terrain/highland_valley.terrain.ron".to_string(),
            cast_shadows: true,
            enable_foliage: true,
            foliage_seed: 42,
            foliage_density: 1.0,
            show_splines: true,
        },
    );
    let _ = scene.world.insert_one(
        highland,
        MeshRenderer {
            mesh: MeshSource::Asset("dynamic://terrain".to_string()),
            material: MaterialData {
                base_color: [1.0, 1.0, 1.0, 1.0],
                metallic: 0.0,
                roughness: 0.88,
                ..Default::default()
            },
            cast_shadows: true,
            visible: true,
            use_meshlets: false,
        },
    );

    // Sculpted Surface Nets stone arch cave grounded solidly on the western valley clearing.
    let arch_x = -8.5_f32;
    let arch_z = -4.2_f32;
    let arch_y = terrain.sample_height(arch_x, arch_z) - 0.70;
    let cave_arch = spawn_named(
        &mut scene,
        0x3011,
        "StoneCaveArch",
        Transform::from_pos_rot_scale(
            Vec3::new(arch_x, arch_y, arch_z),
            Quat::from_rotation_y(28.0_f32.to_radians()),
            Vec3::ONE,
        ),
    );
    let _ = scene.world.insert_one(
        cave_arch,
        VoxelTerrainComponent {
            visible: true,
            preset: "stone_arch_cave".to_string(),
            voxel_size: 0.45,
            seed: 7,
        },
    );
    let _ = scene.world.insert_one(
        cave_arch,
        MeshRenderer {
            mesh: MeshSource::Asset("dynamic://voxel_cave".to_string()),
            material: MaterialData {
                base_color: [1.0, 1.0, 1.0, 1.0],
                metallic: 0.02,
                roughness: 0.84,
                ..Default::default()
            },
            cast_shadows: true,
            visible: true,
            use_meshlets: false,
        },
    );

    // Winding valley road conformed to the carved heightfield.
    let valley_road = spawn_named(&mut scene, 0x3012, "ValleyRoad", Transform::default());
    let _ = scene.world.insert_one(
        valley_road,
        SplineComponent {
            name: road.name.clone(),
            closed: road.closed,
            width: 3.4,
            kind: "road".to_string(),
            points: road.points.iter().map(|p| p.position.to_array()).collect(),
            conform_to_terrain: true,
        },
    );
    let _ = scene.world.insert_one(
        valley_road,
        MeshRenderer {
            mesh: MeshSource::Asset("dynamic://spline_road".to_string()),
            material: MaterialData {
                base_color: [0.86, 0.74, 0.58, 1.0],
                metallic: 0.0,
                roughness: 0.90,
                ..Default::default()
            },
            cast_shadows: false,
            visible: true,
            use_meshlets: false,
        },
    );

    // Asynchronous World Partition streaming configuration.
    let world_streamer = spawn_named(&mut scene, 0x3013, "WorldStreamer", Transform::default());
    let _ = scene.world.insert_one(
        world_streamer,
        WorldPartitionComponent {
            cell_size: 16.0,
            load_radius: 42.0,
            unload_radius: 56.0,
            enabled: true,
        },
    );

    // Three patrolling rigged biped guards spaced along the winding valley road.
    struct GuardSpec {
        seed: u128,
        net_id: u64,
        name: &'static str,
        road_t: f32,
        color: [f32; 4],
        metallic: f32,
        roughness: f32,
    }
    let guard_specs = [
        GuardSpec {
            seed: 0x3020,
            net_id: 101,
            name: "Guard_Alpha",
            road_t: 0.34,
            color: [0.68, 0.80, 0.96, 1.0],
            metallic: 0.68,
            roughness: 0.28,
        },
        GuardSpec {
            seed: 0x3021,
            net_id: 102,
            name: "Guard_Beta",
            road_t: 0.50,
            color: [0.92, 0.76, 0.42, 1.0],
            metallic: 0.78,
            roughness: 0.26,
        },
        GuardSpec {
            seed: 0x3022,
            net_id: 103,
            name: "Guard_Gamma",
            road_t: 0.62,
            color: [0.42, 0.84, 0.62, 1.0],
            metallic: 0.60,
            roughness: 0.30,
        },
    ];
    for spec in guard_specs {
        let GuardSpec {
            seed,
            net_id,
            name,
            road_t,
            color,
            metallic,
            roughness,
        } = spec;
        let (pt, _) = road.evaluate(road_t);
        let fwd = road.tangent(road_t);
        let yaw = (-fwd.x).atan2(-fwd.z);
        let ground_y = terrain.sample_height(pt.x, pt.z);
        let guard = spawn_named(
            &mut scene,
            seed,
            name,
            Transform::from_pos_rot_scale(
                Vec3::new(pt.x, ground_y, pt.z),
                Quat::from_rotation_y(yaw),
                Vec3::splat(1.15),
            ),
        );
        let _ = scene.world.insert_one(
            guard,
            MeshRenderer {
                mesh: MeshSource::Asset(BUILTIN_RIGGED_BIPED.to_string()),
                material: MaterialData {
                    base_color: color,
                    metallic,
                    roughness,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );
        let _ = scene.world.insert_one(
            guard,
            SkinnedMesh {
                skeleton_asset: BUILTIN_RIGGED_BIPED.to_string(),
                animator_asset: None,
                active_clip: Some("Walk".to_string()),
                speed: 1.0,
                playing: true,
                blend_param: 1.0,
                bone_matrices: Vec::new(),
            },
        );
        let _ = scene.world.insert_one(
            guard,
            NavAgentComponent {
                radius: 0.55,
                height: 1.8,
                max_speed: 2.6,
                acceleration: 8.0,
                target: None,
                active: true,
            },
        );
        let _ = scene.world.insert_one(
            guard,
            BehaviorTreeRef {
                path: "ai/patrol_guard.bt.ron".to_string(),
                enabled: true,
            },
        );
        let _ = scene.world.insert_one(
            guard,
            FsmRef {
                path: "ai/npc_guardian.fsm.ron".to_string(),
                enabled: true,
            },
        );
        let _ = scene.world.insert_one(
            guard,
            NetworkIdentity {
                net_id,
                owner_peer: 0,
                authority: NetworkAuthority::Server,
                replicate_transform: true,
                relevance_radius: 120.0,
            },
        );
        let _ = scene.world.insert_one(
            guard,
            NetworkSyncState {
                interpolate: true,
                predict_local: false,
                send_rate_hz: 20,
            },
        );
    }

    // Golden-hour directional sunlight carving long shadows across ridges, trees, and cave arch.
    let sun_pose = ViewportCamera::from_look_at(
        Vec3::new(22.0, 13.5, 10.0),
        Vec3::new(-4.0, 2.0, -4.0),
        Vec3::Y,
        60.0,
    );
    let sun = spawn_named(
        &mut scene,
        0x3030,
        "SunLight",
        Transform::from_pos_rot_scale(sun_pose.position, sun_pose.rotation, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        sun,
        LightComponent {
            kind: LightKind::Directional,
            color: [1.0, 0.88, 0.68],
            intensity: 3.4,
            cast_shadows: true,
        },
    );

    // Subtle warm golden atmospheric fog, balanced exposure, and mild bloom.
    let post_process = spawn_named(&mut scene, 0x3031, "GlobalPostProcess", Transform::default());
    let _ = scene.world.insert_one(
        post_process,
        PostProcessVolume {
            is_global: true,
            exposure: 1.05,
            bloom_intensity: 0.25,
            bloom_threshold: 1.05,
            ssao_strength: 0.50,
            ssgi_intensity: 0.42,
            fog_enabled: true,
            fog_density: 0.008,
            fog_color: [0.88, 0.72, 0.54],
            fog_height_falloff: 0.16,
            fog_scattering: 0.62,
            vignette_intensity: 0.12,
            chromatic_aberration: 0.0,
            saturation: 1.08,
            contrast: 1.05,
            temperature: 0.08,
            tint: 0.0,
            ..Default::default()
        },
    );

    // Campfire embers and subtle warm fill light right at the stone cave arch clearing.
    let fire_x = -5.2_f32;
    let fire_z = 0.8_f32;
    let fire_y = terrain.sample_height(fire_x, fire_z) + 0.12;
    let campfire = spawn_named(
        &mut scene,
        0x3032,
        "CampfireEmbers",
        Transform::from_position(Vec3::new(fire_x, fire_y, fire_z)),
    );
    let _ = scene.world.insert_one(
        campfire,
        ParticleEmitterComponent {
            asset_path: "fx/ember_fountain.fx.ron".to_string(),
            playing: true,
            seed: 91,
            intensity_scale: 1.0,
            preset_fallback: Some("ember_fountain".to_string()),
        },
    );

    let campfire_light = spawn_named(
        &mut scene,
        0x3033,
        "CampfireLight",
        Transform::from_position(Vec3::new(fire_x, fire_y + 0.85, fire_z)),
    );
    let _ = scene.world.insert_one(
        campfire_light,
        LightComponent {
            kind: LightKind::Point { range: 14.0 },
            color: [1.0, 0.56, 0.18],
            intensity: 12.0,
            cast_shadows: false,
        },
    );

    // Retained UI HUD canvas displaying live World Partition, AI guard, and NavMesh status.
    let hud_canvas = spawn_named(&mut scene, 0x3040, "WorldHudCanvas", Transform::default());
    let _ = scene.world.insert_one(
        hud_canvas,
        UiCanvasComponent {
            asset_path: "ui/world_hud.ui.ron".to_string(),
            enabled: true,
            sort_order: 0,
        },
    );

    // Sandboxed WASM orbital beacon hovering gracefully above the eastern ridge clearing.
    let wasm_beacon = spawn_named(
        &mut scene,
        0x3041,
        "WasmOrbitalBeacon",
        Transform::from_pos_rot_scale(
            Vec3::new(6.0, 5.5, -4.0),
            Quat::IDENTITY,
            Vec3::splat(0.65),
        ),
    );
    let _ = scene.world.insert_one(
        wasm_beacon,
        MeshRenderer {
            mesh: MeshSource::Primitive(PrimitiveKind::Sphere),
            material: MaterialData {
                base_color: [0.18, 0.85, 1.0, 1.0],
                metallic: 0.35,
                roughness: 0.16,
                emissive: [0.35, 0.65, 1.0],
                emissive_strength: 2.2,
                ..Default::default()
            },
            cast_shadows: false,
            visible: true,
            use_meshlets: false,
        },
    );
    let _ = scene.world.insert_one(
        wasm_beacon,
        WasmScriptRef {
            path: "scripts/orbital_beacon.wat".to_string(),
            enabled: true,
            fuel_budget: 500_000,
        },
    );
    let _ = scene.world.insert_one(
        wasm_beacon,
        NetworkIdentity {
            net_id: 201,
            owner_peer: 0,
            authority: NetworkAuthority::SharedCoDev,
            replicate_transform: true,
            relevance_radius: 120.0,
        },
    );
    let _ = scene.world.insert_one(
        wasm_beacon,
        NetworkSyncState {
            interpolate: true,
            predict_local: false,
            send_rate_hz: 30,
        },
    );

    rebuild_scene_with_fresh_guids(scene)
}

fn write_asset_meta(asset_path: &Path, seed: u128, kind: AssetKind) -> Result<()> {
    let mut name = asset_path.as_os_str().to_os_string();
    name.push(".meta");
    let meta_path = PathBuf::from(name);
    let meta = AssetMeta {
        id: AssetId(Uuid::from_u128(
            0xAE74_E400_0000_0000_0000_0000_0000_0000u128 | seed,
        )),
        kind,
    };
    let text = ron::ser::to_string_pretty(&meta, ron::ser::PrettyConfig::default())
        .with_context(|| format!("serialize meta {}", meta_path.display()))?;
    write_text_file(&meta_path, &text)
}

/// Deterministically sorts entries inside named RON map blocks (e.g. `variant_overrides: { ... }`)
/// so files serialized from `HashMap` stay byte-identical across runs and processes.
fn sort_ron_map_blocks(input: &str, field_names: &[&str]) -> String {
    let mut out = String::with_capacity(input.len());
    let mut pos = 0usize;
    let bytes = input.as_bytes();

    while pos < bytes.len() {
        let mut matched_open = None;
        for &name in field_names {
            let pattern = format!("{name}: {{");
            if input[pos..].starts_with(&pattern) {
                matched_open = Some(pos + pattern.len());
                break;
            }
        }

        let Some(body_start) = matched_open else {
            let ch = input[pos..].chars().next().unwrap();
            out.push(ch);
            pos += ch.len_utf8();
            continue;
        };

        out.push_str(&input[pos..body_start]);

        // Find matching closing brace tracking string escapes and nested braces.
        let mut depth = 1usize;
        let mut in_string = false;
        let mut escape = false;
        let mut idx = body_start;
        while idx < bytes.len() && depth > 0 {
            let ch = input[idx..].chars().next().unwrap();
            if in_string {
                if escape {
                    escape = false;
                } else if ch == '\\' {
                    escape = true;
                } else if ch == '"' {
                    in_string = false;
                }
            } else {
                match ch {
                    '"' => in_string = true,
                    '{' => depth += 1,
                    '}' => depth -= 1,
                    _ => {}
                }
            }
            if depth > 0 {
                idx += ch.len_utf8();
            }
        }

        if depth != 0 {
            out.push_str(&input[body_start..]);
            break;
        }

        let body = &input[body_start..idx];
        let trimmed = body.trim();
        if trimmed.is_empty() {
            out.push_str(body);
        } else {
            let mut entries = split_top_level_ron_entries(body);
            entries.sort_by(|a, b| a.trim().cmp(b.trim()));
            let trailing_indent = body
                .rsplit('\n')
                .next()
                .filter(|s| s.chars().all(|c| c == ' ' || c == '\t'))
                .unwrap_or("");
            out.push('\n');
            for entry in entries {
                out.push_str(entry.trim_matches(|c| c == '\n' || c == '\r'));
                if !entry.trim_end().ends_with(',') {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str(trailing_indent);
        }
        out.push('}');
        pos = idx + 1;
    }

    out
}

fn split_top_level_ron_entries(body: &str) -> Vec<String> {
    let mut entries = Vec::new();
    let mut start = 0usize;
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut brace = 0usize;
    let mut in_string = false;
    let mut escape = false;

    for (idx, ch) in body.char_indices() {
        if in_string {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '(' => paren += 1,
            ')' => paren = paren.saturating_sub(1),
            '[' => bracket += 1,
            ']' => bracket = bracket.saturating_sub(1),
            '{' => brace += 1,
            '}' => brace = brace.saturating_sub(1),
            ',' if paren == 0 && bracket == 0 && brace == 0 => {
                let piece = &body[start..idx];
                if !piece.trim().is_empty() {
                    entries.push(piece.to_string());
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = &body[start..];
    if !tail.trim().is_empty() {
        entries.push(tail.to_string());
    }
    entries
}

fn write_text_file(path: &Path, contents: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, contents).with_context(|| format!("write {}", path.display()))
}

fn save_scene_deterministic(scene: &Scene, path: &Path) -> Result<()> {
    let serialized = SerializedScene::from_scene(scene);
    let raw = ron::ser::to_string_pretty(&serialized, pretty_config())
        .with_context(|| format!("serialize scene {}", path.display()))?;
    let sorted = sort_ron_map_blocks(&raw, &["overrides", "variant_overrides"]);
    write_text_file(path, &sorted)
}

fn save_prefab_deterministic(prefab: &PrefabData, path: &Path) -> Result<()> {
    let raw = ron::ser::to_string_pretty(prefab, pretty_config())
        .with_context(|| format!("serialize prefab {}", path.display()))?;
    let sorted = sort_ron_map_blocks(&raw, &["variant_overrides", "overrides"]);
    write_text_file(path, &sorted)
}

/// Writes all canonical M1–M6 showcase scenes, Blueprint, Rhai/WASM scripts, material graphs,
/// animation state machine, cinematic sequence, FX particle systems, prefabs, terrain, navmesh,
/// AI assets, UI HUD document, input map, export preset, and multiplayer net config under `assets_root`.
pub fn write_showcase_assets(assets_root: &Path) -> Result<ShowcaseAssetPaths> {
    let scene_3d = assets_root.join("scenes/demo_3d.aether.ron");
    let scene_2d = assets_root.join("scenes/demo_2d.aether.ron");
    let scene_world = assets_root.join("scenes/demo_world.aether.ron");
    let blueprint_spin_bob = assets_root.join("blueprints/spin_and_bob.bp.ron");
    let script_orbit_light = assets_root.join("scripts/orbit_light.rhai");
    let script_beacon_2d = assets_root.join("scripts/beacon_2d.rhai");
    let script_orbital_beacon_wat = assets_root.join("scripts/orbital_beacon.wat");
    let prefab_crate = assets_root.join("prefabs/physics_crate.prefab.ron");
    let prefab_gold_crate_variant = assets_root.join("prefabs/gold_crate_variant.prefab.ron");
    let matgraph_plasma_energy = assets_root.join("materials/plasma_energy.matgraph.ron");
    let matgraph_iridescent_metal = assets_root.join("materials/iridescent_metal.matgraph.ron");
    let matgraph_procedural_checker = assets_root.join("materials/procedural_checker.matgraph.ron");
    let anim_biped = assets_root.join("animations/biped_animator.anim.ron");
    let seq_showcase = assets_root.join("sequences/showcase_cinematic.seq.ron");
    let fx_plasma_sparks = assets_root.join("fx/plasma_sparks.fx.ron");
    let fx_ember_fountain = assets_root.join("fx/ember_fountain.fx.ron");
    let fx_magic_aura = assets_root.join("fx/magic_aura.fx.ron");
    let terrain_highland_valley = assets_root.join("terrain/highland_valley.terrain.ron");
    let navmesh_highland_valley = assets_root.join("navmesh/highland_valley.navmesh.ron");
    let bt_patrol_guard = assets_root.join("ai/patrol_guard.bt.ron");
    let fsm_npc_guardian = assets_root.join("ai/npc_guardian.fsm.ron");
    let ui_world_hud = assets_root.join("ui/world_hud.ui.ron");
    let input_gameplay = assets_root.join("input/gameplay.input.ron");
    let export_showcase_linux = assets_root.join("export/showcase_linux.export.ron");
    let net_multiplayer_session = assets_root.join("net/multiplayer_session.net.ron");

    let bp = BlueprintGraph::demo_spin_and_bob();
    bp.save_ron(&blueprint_spin_bob)
        .with_context(|| format!("write {}", blueprint_spin_bob.display()))?;

    write_text_file(&script_orbit_light, demo_orbit_light_rhai())?;
    write_text_file(&script_beacon_2d, demo_beacon_2d_rhai())?;

    let prefab = build_physics_crate_prefab();
    save_prefab_ron(&prefab, &prefab_crate)
        .with_context(|| format!("write {}", prefab_crate.display()))?;

    let gold_variant = build_gold_crate_variant_prefab();
    save_prefab_deterministic(&gold_variant, &prefab_gold_crate_variant)?;

    for (path, graph) in [
        (&matgraph_plasma_energy, MaterialGraph::preset_plasma_energy()),
        (
            &matgraph_iridescent_metal,
            MaterialGraph::preset_iridescent_metal(),
        ),
        (
            &matgraph_procedural_checker,
            MaterialGraph::preset_procedural_checker(),
        ),
    ] {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        graph
            .save_ron(path)
            .with_context(|| format!("write {}", path.display()))?;
    }

    let biped_anim = AnimStateMachine::demo_biped_state_machine();
    let biped_ron = biped_anim
        .to_ron_string()
        .with_context(|| format!("serialize {}", anim_biped.display()))?;
    let biped_sorted = sort_ron_map_blocks(&biped_ron, &["float_params", "bool_params"]);
    write_text_file(&anim_biped, &biped_sorted)?;

    let showcase_seq = SequenceAsset::demo_showcase_sequence(
        stable_guid(DEMO_3D_ORBIT_LIGHT_SEED),
        stable_guid(DEMO_3D_CRYSTAL_MONOLITH_SEED),
    );
    showcase_seq
        .save_ron(&seq_showcase)
        .with_context(|| format!("write {}", seq_showcase.display()))?;

    for (path, fx) in [
        (&fx_plasma_sparks, FxSystemAsset::preset_plasma_sparks()),
        (&fx_ember_fountain, FxSystemAsset::preset_ember_fountain()),
        (&fx_magic_aura, FxSystemAsset::preset_magic_aura()),
    ] {
        fx.save_ron(path)
            .with_context(|| format!("write {}", path.display()))?;
    }

    let s3d = build_demo_3d_scene();
    save_scene_deterministic(&s3d, &scene_3d)?;

    let s2d = build_demo_2d_scene();
    save_scene_deterministic(&s2d, &scene_2d)?;

    // M4 open-world showcase assets and deterministic .meta sidecars.
    let (carved_terrain, _) = build_carved_highland_valley();
    carved_terrain
        .save_ron(&terrain_highland_valley)
        .with_context(|| format!("write {}", terrain_highland_valley.display()))?;
    write_asset_meta(&terrain_highland_valley, 0x0101, AssetKind::Terrain)?;

    let navmesh = build_highland_valley_navmesh(&carved_terrain);
    navmesh
        .save_ron(&navmesh_highland_valley)
        .with_context(|| format!("write {}", navmesh_highland_valley.display()))?;
    write_asset_meta(&navmesh_highland_valley, 0x0102, AssetKind::NavMesh)?;

    let bt = BehaviorTreeAsset::preset_patrol_guard();
    bt.save_ron(&bt_patrol_guard)
        .with_context(|| format!("write {}", bt_patrol_guard.display()))?;
    write_asset_meta(&bt_patrol_guard, 0x0103, AssetKind::BehaviorTree)?;

    let fsm = FsmAsset::preset_npc_guardian();
    fsm.save_ron(&fsm_npc_guardian)
        .with_context(|| format!("write {}", fsm_npc_guardian.display()))?;
    write_asset_meta(&fsm_npc_guardian, 0x0104, AssetKind::Fsm)?;

    let hud_doc = UiDocument::preset_hud_showcase();
    hud_doc
        .save_ron(&ui_world_hud)
        .with_context(|| format!("write {}", ui_world_hud.display()))?;
    write_asset_meta(&ui_world_hud, 0x0105, AssetKind::UiDocument)?;

    let input_map = InputMap::preset_default_gameplay();
    input_map
        .save_ron(&input_gameplay)
        .with_context(|| format!("write {}", input_gameplay.display()))?;
    write_asset_meta(&input_gameplay, 0x0106, AssetKind::InputMap)?;

    let sworld = build_demo_world_scene();
    save_scene_deterministic(&sworld, &scene_world)?;
    write_asset_meta(&scene_world, 0x0107, AssetKind::Scene)?;

    // M5 WASM script and multi-platform export preset assets.
    write_text_file(&script_orbital_beacon_wat, demo_orbital_beacon_wat())?;
    write_asset_meta(&script_orbital_beacon_wat, 0x0108, AssetKind::WasmScript)?;

    let linux_export = ExportConfig::preset_showcase_linux();
    let linux_export_ron = ron::ser::to_string_pretty(&linux_export, ron::ser::PrettyConfig::default())
        .with_context(|| format!("serialize export preset {}", export_showcase_linux.display()))?;
    write_text_file(&export_showcase_linux, &linux_export_ron)?;
    write_asset_meta(&export_showcase_linux, 0x0109, AssetKind::ExportPreset)?;

    // M6 multiplayer networking session configuration asset.
    let net_session = NetSessionConfig::preset_default_multiplayer();
    let net_session_ron = ron::ser::to_string_pretty(&net_session, ron::ser::PrettyConfig::default())
        .with_context(|| format!("serialize net config {}", net_multiplayer_session.display()))?;
    write_text_file(&net_multiplayer_session, &net_session_ron)?;
    write_asset_meta(&net_multiplayer_session, 0x010A, AssetKind::NetConfig)?;

    Ok(ShowcaseAssetPaths {
        scene_3d,
        scene_2d,
        scene_world,
        blueprint_spin_bob,
        script_orbit_light,
        script_beacon_2d,
        script_orbital_beacon_wat,
        prefab_crate,
        prefab_gold_crate_variant,
        matgraph_plasma_energy,
        matgraph_iridescent_metal,
        matgraph_procedural_checker,
        anim_biped,
        seq_showcase,
        fx_plasma_sparks,
        fx_ember_fountain,
        fx_magic_aura,
        terrain_highland_valley,
        navmesh_highland_valley,
        bt_patrol_guard,
        fsm_npc_guardian,
        ui_world_hud,
        input_gameplay,
        export_showcase_linux,
        net_multiplayer_session,
    })
}
