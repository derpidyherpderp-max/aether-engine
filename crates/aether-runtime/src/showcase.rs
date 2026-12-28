//! Deterministic canonical showcase scenes, Blueprint, Rhai scripts, and prefab generator.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use aether_core::EntityGuid;
use aether_render::ViewportCamera;
use aether_scene::{
    instantiate_prefab, save_prefab_ron, save_scene_ron, AudioListenerTag, BlueprintRef, BodyType,
    CameraComponent, CameraProjection, Collider2DDesc, Collider2DShape, Collider3DDesc,
    Collider3DShape, LightComponent, LightKind, MaterialData, MeshRenderer, MeshSource, Name,
    PrefabData, PrimitiveKind, RhaiScriptRef, RigidBody2DDesc, RigidBody3DDesc, Scene, Sprite2D,
    Tag, Transform,
};
use aether_scripting::BlueprintGraph;
use anyhow::{Context, Result};
use glam::{Quat, Vec2, Vec3};
use uuid::Uuid;

/// Paths written by [`write_showcase_assets`].
#[derive(Clone, Debug)]
pub struct ShowcaseAssetPaths {
    pub scene_3d: PathBuf,
    pub scene_2d: PathBuf,
    pub blueprint_spin_bob: PathBuf,
    pub script_orbit_light: PathBuf,
    pub script_beacon_2d: PathBuf,
    pub prefab_crate: PathBuf,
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
            },
            cast_shadows: true,
            visible: true,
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

/// Builds the canonical 3D PBR showcase scene (`assets/scenes/demo_3d.aether.ron`).
///
/// Colors are authored in linear RGB space to match the Cook-Torrance GGX PBR + ACES pipeline.
pub fn build_demo_3d_scene() -> Scene {
    let mut scene = Scene::new("Aether 3D PBR Showcase");

    // Primary perspective camera angled slightly lower so the Rayleigh/Mie sky horizon crowns the arch.
    let cam_pose = ViewportCamera::from_look_at(
        Vec3::new(0.0, 3.85, 11.4),
        Vec3::new(0.0, 1.85, 0.0),
        Vec3::Y,
        46.0,
    );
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
            },
            cast_shadows: false,
            visible: true,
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
            },
            cast_shadows: false,
            visible: true,
        },
    );

    // Uniform-scale Blueprint root driving the floating glowing cyan monolith + orbital shards.
    let crystal_root = spawn_named(
        &mut scene,
        0x1030,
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
            },
            cast_shadows: true,
            visible: true,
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
                },
                cast_shadows: true,
                visible: true,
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
        },
    );

    // Standing brushed-bronze torus framing the crystal monolith cleanly inside the arch.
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
                ..Default::default()
            },
            cast_shadows: true,
            visible: true,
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
        0x1081,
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
            },
            cast_shadows: false,
            visible: true,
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

    // Wide static ground platform + 2 floating platforms with crisp top trim strips.
    struct PlatformSpec {
        seed: u128,
        trim_seed: u128,
        name: &'static str,
        pos: Vec3,
        size: Vec2,
        body_color: [f32; 4],
        trim_color: [f32; 4],
    }
    let platforms = [
        PlatformSpec {
            seed: 0x2020,
            trim_seed: 0x2021,
            name: "GroundPlatform",
            pos: Vec3::new(0.0, -3.9, 0.0),
            size: Vec2::new(16.4, 0.9),
            body_color: [0.10, 0.14, 0.22, 1.0],
            trim_color: [0.08, 0.85, 0.72, 1.0],
        },
        PlatformSpec {
            seed: 0x2022,
            trim_seed: 0x2023,
            name: "LeftPlatform",
            pos: Vec3::new(-4.2, -0.9, 0.0),
            size: Vec2::new(4.2, 0.45),
            body_color: [0.14, 0.19, 0.30, 1.0],
            trim_color: [0.10, 0.65, 1.0, 1.0],
        },
        PlatformSpec {
            seed: 0x2024,
            trim_seed: 0x2025,
            name: "RightPlatform",
            pos: Vec3::new(4.0, 0.3, 0.0),
            size: Vec2::new(4.2, 0.45),
            body_color: [0.14, 0.19, 0.30, 1.0],
            trim_color: [1.0, 0.56, 0.12, 1.0],
        },
    ];
    for spec in platforms {
        let p = spawn_named(
            &mut scene,
            spec.seed,
            spec.name,
            Transform::from_pos_rot_scale(spec.pos, Quat::IDENTITY, Vec3::ONE),
        );
        let _ = scene.world.insert_one(
            p,
            Sprite2D {
                texture: None,
                color: spec.body_color,
                size: spec.size,
                pivot: Vec2::splat(0.5),
                z_order: 0,
                ..Default::default()
            },
        );
        let _ = scene.world.insert_one(
            p,
            RigidBody2DDesc {
                body_type: BodyType::Fixed,
                ..Default::default()
            },
        );
        let _ = scene.world.insert_one(
            p,
            Collider2DDesc {
                shape: Collider2DShape::Cuboid(spec.size * 0.5),
                restitution: 0.3,
                friction: 0.55,
                is_sensor: false,
            },
        );

        let trim = spawn_named(
            &mut scene,
            spec.trim_seed,
            &format!("{}_Trim", spec.name),
            Transform::from_pos_rot_scale(
                Vec3::new(0.0, spec.size.y * 0.5 - 0.06, 0.0),
                Quat::IDENTITY,
                Vec3::ONE,
            ),
        );
        let _ = scene.world.insert_one(
            trim,
            Sprite2D {
                texture: None,
                color: spec.trim_color,
                size: Vec2::new(spec.size.x, 0.12),
                pivot: Vec2::splat(0.5),
                z_order: 1,
                ..Default::default()
            },
        );
        let _ = scene.set_parent(trim, Some(p));
    }

    // Vibrant hero character sprite dropping gently onto the main ground platform.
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

    // Dynamic bouncing 2D physics boxes landing across the floating platforms.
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
            pos: Vec3::new(-4.3, 1.6, 0.0),
            size: Vec2::new(0.95, 0.95),
            color: [0.98, 0.52, 0.06, 1.0],
            restitution: 0.48,
        },
        BoxSpec {
            seed: 0x2041,
            name: "BounceBox_Coral",
            pos: Vec3::new(-3.6, 3.0, 0.0),
            size: Vec2::new(0.78, 0.78),
            color: [0.92, 0.16, 0.18, 1.0],
            restitution: 0.52,
        },
        BoxSpec {
            seed: 0x2042,
            name: "BounceBox_Mint",
            pos: Vec3::new(3.7, 2.5, 0.0),
            size: Vec2::new(0.88, 0.88),
            color: [0.10, 0.88, 0.42, 1.0],
            restitution: 0.50,
        },
        BoxSpec {
            seed: 0x2043,
            name: "BounceBox_Violet",
            pos: Vec3::new(4.5, 3.8, 0.0),
            size: Vec2::new(0.72, 0.72),
            color: [0.64, 0.18, 0.94, 1.0],
            restitution: 0.54,
        },
    ];
    for spec in boxes {
        let seed = spec.seed;
        let name = spec.name;
        let pos = spec.pos;
        let size = spec.size;
        let color = spec.color;
        let restitution = spec.restitution;
        let b = spawn_named(
            &mut scene,
            seed,
            name,
            Transform::from_pos_rot_scale(pos, Quat::IDENTITY, Vec3::ONE),
        );
        let _ = scene.world.insert_one(
            b,
            Sprite2D {
                texture: None,
                color,
                size,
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
                shape: Collider2DShape::Cuboid(size * 0.5),
                restitution,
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

    scene.propagate_transforms();
    scene
}

/// Writes all canonical showcase scenes, Blueprint, Rhai scripts, and prefab under `assets_root`.
pub fn write_showcase_assets(assets_root: &Path) -> Result<ShowcaseAssetPaths> {
    let scene_3d = assets_root.join("scenes/demo_3d.aether.ron");
    let scene_2d = assets_root.join("scenes/demo_2d.aether.ron");
    let blueprint_spin_bob = assets_root.join("blueprints/spin_and_bob.bp.ron");
    let script_orbit_light = assets_root.join("scripts/orbit_light.rhai");
    let script_beacon_2d = assets_root.join("scripts/beacon_2d.rhai");
    let prefab_crate = assets_root.join("prefabs/physics_crate.prefab.ron");

    let bp = BlueprintGraph::demo_spin_and_bob();
    bp.save_ron(&blueprint_spin_bob)
        .with_context(|| format!("write {}", blueprint_spin_bob.display()))?;

    if let Some(parent) = script_orbit_light.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&script_orbit_light, demo_orbit_light_rhai())
        .with_context(|| format!("write {}", script_orbit_light.display()))?;
    fs::write(&script_beacon_2d, demo_beacon_2d_rhai())
        .with_context(|| format!("write {}", script_beacon_2d.display()))?;

    let prefab = build_physics_crate_prefab();
    save_prefab_ron(&prefab, &prefab_crate)
        .with_context(|| format!("write {}", prefab_crate.display()))?;

    let s3d = build_demo_3d_scene();
    save_scene_ron(&s3d, &scene_3d)
        .with_context(|| format!("write {}", scene_3d.display()))?;

    let s2d = build_demo_2d_scene();
    save_scene_ron(&s2d, &scene_2d)
        .with_context(|| format!("write {}", scene_2d.display()))?;

    Ok(ShowcaseAssetPaths {
        scene_3d,
        scene_2d,
        blueprint_spin_bob,
        script_orbit_light,
        script_beacon_2d,
        prefab_crate,
    })
}
