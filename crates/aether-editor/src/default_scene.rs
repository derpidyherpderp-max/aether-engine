//! Programmatic fallback 3D PBR and 2D sprite showcase scenes.

use aether_render::ViewportCamera;
use aether_scene::{
    BlueprintRef, BodyType, CameraComponent, CameraProjection, Collider2DDesc, Collider2DShape,
    Collider3DDesc, Collider3DShape, LightComponent, LightKind, MaterialData, MeshRenderer,
    MeshSource, PrimitiveKind, RhaiScriptRef, RigidBody2DDesc, RigidBody3DDesc, Scene, Sprite2D,
    Tag, Transform,
};
use glam::{Quat, Vec2, Vec3};
use hecs::Entity;

fn set_transform(scene: &mut Scene, e: Entity, pos: Vec3, rot: Quat, scale: Vec3) {
    if let Ok(mut tf) = scene.world.get::<&mut Transform>(e) {
        *tf = Transform::from_pos_rot_scale(pos, rot, scale);
    }
}

fn spawn_mesh(
    scene: &mut Scene,
    name: &str,
    primitive: PrimitiveKind,
    pos: Vec3,
    rot: Quat,
    scale: Vec3,
    material: MaterialData,
) -> Entity {
    let e = scene.spawn_entity(name);
    set_transform(scene, e, pos, rot, scale);
    let _ = scene.world.insert_one(
        e,
        MeshRenderer {
            mesh: MeshSource::Primitive(primitive),
            material,
            cast_shadows: true,
            visible: true,
            use_meshlets: false,
        },
    );
    e
}

/// Builds the rich programmatic 3D PBR showcase scene.
/// Returns `(scene, initial_selected_entity)` targeting the central glowing crystal monolith.
pub fn build_default_3d_scene() -> (Scene, Option<Entity>) {
    let mut scene = Scene::new("Aether 3D Showcase");

    // Ground plane (primitive Plane is 1x1 at y=0).
    let ground = spawn_mesh(
        &mut scene,
        "GroundFloor",
        PrimitiveKind::Plane,
        Vec3::ZERO,
        Quat::IDENTITY,
        Vec3::new(28.0, 1.0, 28.0),
        MaterialData {
            base_color: [0.18, 0.21, 0.27, 1.0],
            metallic: 0.15,
            roughness: 0.45,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 0.0,
            albedo_texture: None,
            ..Default::default()
        },
    );
    let _ = scene.world.insert_one(
        ground,
        RigidBody3DDesc {
            body_type: BodyType::Fixed,
            ..Default::default()
        },
    );
    let _ = scene.world.insert_one(
        ground,
        Collider3DDesc {
            shape: Collider3DShape::Cuboid(Vec3::new(14.0, 0.1, 14.0)),
            friction: 0.7,
            restitution: 0.15,
            is_sensor: false,
        },
    );
    let _ = scene.world.insert_one(ground, Tag("environment".to_string()));

    // Hero pedestal (cylinder height 1.0, radius 0.5 -> scaled to radius 1.45, height 0.55).
    let pedestal = spawn_mesh(
        &mut scene,
        "HeroPedestal",
        PrimitiveKind::Cylinder,
        Vec3::new(0.0, 0.275, 0.0),
        Quat::IDENTITY,
        Vec3::new(2.9, 0.55, 2.9),
        MaterialData {
            base_color: [0.14, 0.17, 0.23, 1.0],
            metallic: 0.85,
            roughness: 0.28,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 0.0,
            albedo_texture: None,
            ..Default::default()
        },
    );
    let _ = scene.world.insert_one(
        pedestal,
        RigidBody3DDesc {
            body_type: BodyType::Fixed,
            ..Default::default()
        },
    );
    let _ = scene.world.insert_one(
        pedestal,
        Collider3DDesc {
            shape: Collider3DShape::Cuboid(Vec3::new(1.45, 0.275, 1.45)),
            ..Default::default()
        },
    );

    // Subtle emissive rim ring around pedestal base.
    let _ring = spawn_mesh(
        &mut scene,
        "PedestalGlowRing",
        PrimitiveKind::Torus,
        Vec3::new(0.0, 0.57, 0.0),
        Quat::IDENTITY,
        Vec3::new(2.15, 0.55, 2.15),
        MaterialData {
            base_color: [0.15, 0.72, 0.96, 1.0],
            metallic: 0.5,
            roughness: 0.2,
            emissive: [0.08, 0.78, 1.0],
            emissive_strength: 1.8,
            albedo_texture: None,
            ..Default::default()
        },
    );

    // Central hero crystal monolith (selected by default so the 3D gizmo is prominently framed).
    let crystal = spawn_mesh(
        &mut scene,
        "CrystalMonolith",
        PrimitiveKind::Cube,
        Vec3::new(0.0, 2.0, 0.0),
        Quat::from_euler(glam::EulerRot::YXZ, 0.65, 0.12, 0.08),
        Vec3::new(0.95, 2.1, 0.95),
        MaterialData {
            base_color: [0.16, 0.86, 1.0, 1.0],
            metallic: 0.72,
            roughness: 0.14,
            emissive: [0.10, 0.85, 1.0],
            emissive_strength: 2.2,
            albedo_texture: None,
            ..Default::default()
        },
    );
    let _ = scene.world.insert_one(crystal, Tag("hero".to_string()));
    let _ = scene.world.insert_one(
        crystal,
        BlueprintRef {
            path: "blueprints/spin_and_bob.bp.ron".to_string(),
            enabled: true,
        },
    );

    // Left foreground arc of 4 PBR calibration spheres (radius 0.5 * 1.1 = 0.55).
    let sphere_specs = [
        (
            "SphereChrome",
            Vec3::new(-4.6, 0.55, 2.2),
            [0.92, 0.94, 0.97, 1.0],
            1.0,
            0.08,
        ),
        (
            "SphereGold",
            Vec3::new(-3.2, 0.55, 3.0),
            [1.0, 0.76, 0.33, 1.0],
            1.0,
            0.24,
        ),
        (
            "SphereCobalt",
            Vec3::new(-1.8, 0.55, 3.5),
            [0.16, 0.42, 0.92, 1.0],
            0.35,
            0.34,
        ),
        (
            "SphereTerracotta",
            Vec3::new(-4.0, 0.55, 0.5),
            [0.82, 0.34, 0.22, 1.0],
            0.0,
            0.82,
        ),
    ];
    for (name, pos, color, metallic, roughness) in sphere_specs {
        let s = spawn_mesh(
            &mut scene,
            name,
            PrimitiveKind::Sphere,
            pos,
            Quat::IDENTITY,
            Vec3::splat(1.1),
            MaterialData {
                base_color: color,
                metallic,
                roughness,
                emissive: [0.0, 0.0, 0.0],
                emissive_strength: 0.0,
                albedo_texture: None,
                ..Default::default()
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
                shape: Collider3DShape::Ball(0.55),
                ..Default::default()
            },
        );
    }

    // Right-side tilted ramp + dynamic crate stack.
    let ramp = spawn_mesh(
        &mut scene,
        "Ramp",
        PrimitiveKind::Cube,
        Vec3::new(3.8, 0.32, 0.8),
        Quat::from_rotation_z(-0.22),
        Vec3::new(3.2, 0.24, 2.2),
        MaterialData {
            base_color: [0.24, 0.28, 0.36, 1.0],
            metallic: 0.25,
            roughness: 0.62,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 0.0,
            albedo_texture: None,
            ..Default::default()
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
            shape: Collider3DShape::Cuboid(Vec3::new(1.6, 0.12, 1.1)),
            friction: 0.45,
            restitution: 0.15,
            is_sensor: false,
        },
    );

    let crate_specs = [
        ("CrateAmber_0", Vec3::new(3.1, 1.25, 0.8), [0.95, 0.56, 0.14, 1.0]),
        ("CrateTeal_1", Vec3::new(3.9, 1.95, 1.15), [0.12, 0.72, 0.68, 1.0]),
        ("CrateCoral_2", Vec3::new(3.35, 2.75, 0.6), [0.92, 0.30, 0.28, 1.0]),
        ("CrateGold_3", Vec3::new(4.85, 0.45, 2.2), [0.96, 0.76, 0.22, 1.0]),
    ];
    for (name, pos, color) in crate_specs {
        let c = spawn_mesh(
            &mut scene,
            name,
            PrimitiveKind::Cube,
            pos,
            Quat::from_rotation_y(0.18),
            Vec3::splat(0.82),
            MaterialData {
                base_color: color,
                metallic: 0.12,
                roughness: 0.42,
                emissive: [0.0, 0.0, 0.0],
                emissive_strength: 0.0,
                albedo_texture: None,
                ..Default::default()
            },
        );
        let _ = scene.world.insert_one(c, Tag("physics_prop".to_string()));
        let _ = scene.world.insert_one(c, RigidBody3DDesc::default());
        let _ = scene.world.insert_one(
            c,
            Collider3DDesc {
                shape: Collider3DShape::Cuboid(Vec3::splat(0.41)),
                restitution: 0.22,
                friction: 0.55,
                is_sensor: false,
            },
        );
    }

    // Background architectural torus arch and capsule columns catching rim light.
    let _arch = spawn_mesh(
        &mut scene,
        "BackdropTorus",
        PrimitiveKind::Torus,
        Vec3::new(0.0, 3.0, -5.2),
        Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
        Vec3::new(5.8, 1.8, 5.8),
        MaterialData {
            base_color: [0.22, 0.26, 0.35, 1.0],
            metallic: 0.8,
            roughness: 0.3,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 0.0,
            albedo_texture: None,
            ..Default::default()
        },
    );
    for (name, x) in [("PillarLeft", -4.4), ("PillarRight", 4.4)] {
        let _ = spawn_mesh(
            &mut scene,
            name,
            PrimitiveKind::Capsule,
            Vec3::new(x, 1.85, -4.6),
            Quat::IDENTITY,
            Vec3::new(0.9, 2.4, 0.9),
            MaterialData {
                base_color: [0.27, 0.31, 0.40, 1.0],
                metallic: 0.4,
                roughness: 0.45,
                emissive: [0.0, 0.0, 0.0],
                emissive_strength: 0.0,
                albedo_texture: None,
                ..Default::default()
            },
        );
    }

    // Warm directional sun light casting shadows.
    let sun = scene.spawn_entity("DirectionalSun");
    let sun_cam = ViewportCamera::from_look_at(
        Vec3::new(-7.0, 11.0, 8.0),
        Vec3::ZERO,
        Vec3::Y,
        60.0,
    );
    set_transform(&mut scene, sun, sun_cam.position, sun_cam.rotation, Vec3::ONE);
    let _ = scene.world.insert_one(
        sun,
        LightComponent {
            kind: LightKind::Directional,
            color: [1.0, 0.96, 0.88],
            intensity: 3.1,
            cast_shadows: true,
        },
    );

    // Orbiting warm point light driven by Rhai script + glowing orb child.
    let orbit_light = scene.spawn_entity("OrbitWarmLight");
    set_transform(
        &mut scene,
        orbit_light,
        Vec3::new(4.5, 3.2, 0.0),
        Quat::IDENTITY,
        Vec3::ONE,
    );
    let _ = scene.world.insert_one(
        orbit_light,
        LightComponent {
            kind: LightKind::Point { range: 16.0 },
            color: [1.0, 0.56, 0.22],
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
    let orb = spawn_mesh(
        &mut scene,
        "OrbitLightOrb",
        PrimitiveKind::Sphere,
        Vec3::ZERO,
        Quat::IDENTITY,
        Vec3::splat(0.32),
        MaterialData {
            base_color: [1.0, 0.72, 0.35, 1.0],
            metallic: 0.0,
            roughness: 0.2,
            emissive: [1.0, 0.58, 0.18],
            emissive_strength: 3.5,
            albedo_texture: None,
            ..Default::default()
        },
    );
    let _ = scene.set_parent(orb, Some(orbit_light));

    // Cool sky fill point light on the opposite side.
    let fill_light = scene.spawn_entity("CoolFillLight");
    set_transform(
        &mut scene,
        fill_light,
        Vec3::new(-5.5, 4.0, -1.5),
        Quat::IDENTITY,
        Vec3::ONE,
    );
    let _ = scene.world.insert_one(
        fill_light,
        LightComponent {
            kind: LightKind::Point { range: 18.0 },
            color: [0.35, 0.68, 1.0],
            intensity: 8.5,
            cast_shadows: false,
        },
    );

    // Primary perspective camera.
    let cam = scene.spawn_entity("MainCamera");
    let vp_cam = ViewportCamera::from_look_at(
        Vec3::new(0.0, 5.2, 12.0),
        Vec3::new(0.0, 1.5, 0.0),
        Vec3::Y,
        46.0,
    );
    set_transform(&mut scene, cam, vp_cam.position, vp_cam.rotation, Vec3::ONE);
    let _ = scene.world.insert_one(
        cam,
        CameraComponent {
            projection: CameraProjection::Perspective { fov_y_deg: 46.0 },
            near: 0.1,
            far: 200.0,
            is_primary: true,
            clear_color: [0.06, 0.08, 0.13, 1.0],
        },
    );

    scene.propagate_transforms();
    (scene, Some(crystal))
}

fn spawn_sprite(
    scene: &mut Scene,
    name: &str,
    pos: Vec2,
    size: Vec2,
    color: [f32; 4],
    z_order: i32,
) -> Entity {
    let e = scene.spawn_entity(name);
    set_transform(
        scene,
        e,
        Vec3::new(pos.x, pos.y, 0.0),
        Quat::IDENTITY,
        Vec3::ONE,
    );
    let _ = scene.world.insert_one(
        e,
        Sprite2D {
            texture: None,
            color,
            size,
            pivot: Vec2::splat(0.5),
            z_order,
            flip_x: false,
            flip_y: false,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
        },
    );
    e
}

/// Builds a vibrant programmatic 2D sprite & physics showcase scene.
pub fn build_default_2d_scene() -> (Scene, Option<Entity>) {
    let mut scene = Scene::new("Aether 2D Showcase");

    // Backdrop layers
    spawn_sprite(
        &mut scene,
        "BackdropSkyBand",
        Vec2::new(0.0, 2.5),
        Vec2::new(30.0, 12.0),
        [0.09, 0.13, 0.23, 1.0],
        -10,
    );
    spawn_sprite(
        &mut scene,
        "BackdropHorizon",
        Vec2::new(0.0, -2.5),
        Vec2::new(30.0, 8.0),
        [0.12, 0.16, 0.26, 1.0],
        -8,
    );
    spawn_sprite(
        &mut scene,
        "DistantMoon",
        Vec2::new(-5.2, 3.0),
        Vec2::splat(2.6),
        [0.24, 0.72, 0.96, 0.35],
        -6,
    );

    // Ground + two floating platforms (static 2D bodies)
    let platforms = [
        ("GroundPlatform", Vec2::new(0.0, -3.8), Vec2::new(16.0, 1.0), [0.22, 0.28, 0.38, 1.0]),
        ("LeftPlatform", Vec2::new(-4.5, -1.1), Vec2::new(4.2, 0.55), [0.20, 0.52, 0.68, 1.0]),
        ("RightPlatform", Vec2::new(4.4, 0.1), Vec2::new(4.2, 0.55), [0.28, 0.44, 0.72, 1.0]),
    ];
    for (name, pos, size, color) in platforms {
        let p = spawn_sprite(&mut scene, name, pos, size, color, 0);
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
                shape: Collider2DShape::Cuboid(size * 0.5),
                restitution: 0.25,
                friction: 0.6,
                is_sensor: false,
            },
        );
    }

    // Hero sprite (selected initially)
    let hero = spawn_sprite(
        &mut scene,
        "HeroBeacon",
        Vec2::new(0.0, -1.4),
        Vec2::new(1.4, 1.4),
        [0.22, 0.86, 0.98, 1.0],
        4,
    );
    let _ = scene.world.insert_one(
        hero,
        BlueprintRef {
            path: "blueprints/spin_and_bob.bp.ron".to_string(),
            enabled: true,
        },
    );

    // Dynamic 2D physics boxes
    let boxes = [
        ("BoxAmber", Vec2::new(-4.6, 2.2), Vec2::splat(0.9), [0.96, 0.62, 0.14, 1.0]),
        ("BoxCoral", Vec2::new(-3.8, 3.6), Vec2::splat(0.85), [0.94, 0.30, 0.30, 1.0]),
        ("BoxMint", Vec2::new(4.1, 2.6), Vec2::splat(0.95), [0.18, 0.82, 0.52, 1.0]),
        ("BoxViolet", Vec2::new(4.8, 4.0), Vec2::splat(0.8), [0.68, 0.52, 0.98, 1.0]),
    ];
    for (name, pos, size, color) in boxes {
        let b = spawn_sprite(&mut scene, name, pos, size, color, 2);
        let _ = scene.world.insert_one(b, RigidBody2DDesc::default());
        let _ = scene.world.insert_one(
            b,
            Collider2DDesc {
                shape: Collider2DShape::Cuboid(size * 0.5),
                restitution: 0.45,
                friction: 0.45,
                is_sensor: false,
            },
        );
    }

    // Orthographic 2D primary camera
    let cam = scene.spawn_entity("Camera2D");
    set_transform(&mut scene, cam, Vec3::new(0.0, 0.0, 10.0), Quat::IDENTITY, Vec3::ONE);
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

    scene.propagate_transforms();
    (scene, Some(hero))
}
