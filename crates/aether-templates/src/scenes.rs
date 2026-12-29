//! Deterministic, well-lit genre starter scene builders.

use aether_assets::{
    BUILTIN_RIGGED_BIPED, BUILTIN_TEX_SOFT_CIRCLE, BUILTIN_TEX_SOFT_CLOUD, BUILTIN_TEX_SOFT_GLOW,
    BUILTIN_TEX_SOFT_HILL,
};
use aether_core::EntityGuid;
use aether_scene::{
    AudioListenerTag, BehaviorTreeRef, BodyType, CameraComponent, CameraProjection,
    Collider2DDesc, Collider2DShape, Collider3DDesc, Collider3DShape, FsmRef, Light2D, Light2DKind,
    LightComponent, LightKind, MaterialData, MeshRenderer, MeshSource, NavAgentComponent,
    NetworkAuthority, NetworkIdentity, NetworkSyncState, ParticleEmitterComponent,
    PostProcessVolume, PrimitiveKind, RhaiScriptRef, RigidBody2DDesc, RigidBody3DDesc, Scene,
    SerializedScene, SkinnedMesh, Sprite2D, Tag, TileDef, Tilemap2D, Transform, UiCanvasComponent,
    VirtualCamera,
};
use glam::{Mat3, Quat, Vec2, Vec3};
use aether_core::hecs::Entity;
use uuid::Uuid;

use crate::StarterTemplate;

/// Deterministic UUID generator so starter scenes produce identical GUIDs on every run.
fn stable_guid(template_ns: u128, seed: u128) -> EntityGuid {
    EntityGuid(Uuid::from_u128(
        0xAE74_7E00_0000_0000_0000_0000_0000_0000u128 | (template_ns << 16) | seed,
    ))
}

fn look_at_rotation(eye: Vec3, target: Vec3, up: Vec3) -> Quat {
    let forward = (target - eye).normalize_or(Vec3::NEG_Z);
    let up_norm = up.normalize_or(Vec3::Y);
    let safe_up = if forward.dot(up_norm).abs() > 0.999 {
        Vec3::Z
    } else {
        up_norm
    };
    let right = forward.cross(safe_up).normalize_or(Vec3::X);
    let true_up = right.cross(forward).normalize_or(Vec3::Y);
    // Entity/camera local -Z points along `forward`, +X along `right`, +Y along `true_up`.
    Quat::from_mat3(&Mat3::from_cols(right, true_up, -forward)).normalize()
}

fn spawn_named(
    scene: &mut Scene,
    ns: u128,
    seed: u128,
    name: &str,
    transform: Transform,
) -> Entity {
    let entity = scene.spawn_with_guid(stable_guid(ns, seed), name);
    if let Ok(mut tf) = scene.world.get::<&mut Transform>(entity) {
        *tf = transform;
    }
    entity
}

fn mat(base_color: [f32; 4], metallic: f32, roughness: f32) -> MaterialData {
    MaterialData {
        base_color,
        metallic,
        roughness,
        emissive: [0.0, 0.0, 0.0],
        emissive_strength: 0.0,
        ..Default::default()
    }
}

fn mat_emissive(
    base_color: [f32; 4],
    metallic: f32,
    roughness: f32,
    emissive: [f32; 3],
    emissive_strength: f32,
) -> MaterialData {
    MaterialData {
        base_color,
        metallic,
        roughness,
        emissive,
        emissive_strength,
        ..Default::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_mesh(
    scene: &mut Scene,
    ns: u128,
    seed: u128,
    name: &str,
    pos: Vec3,
    rot: Quat,
    scale: Vec3,
    primitive: PrimitiveKind,
    material: MaterialData,
    cast_shadows: bool,
) -> Entity {
    let e = spawn_named(
        scene,
        ns,
        seed,
        name,
        Transform::from_pos_rot_scale(pos, rot, scale),
    );
    let _ = scene.world.insert_one(
        e,
        MeshRenderer {
            mesh: MeshSource::Primitive(primitive),
            material,
            cast_shadows,
            visible: true,
            use_meshlets: false,
        },
    );
    e
}

fn spawn_static_box(
    scene: &mut Scene,
    ns: u128,
    seed: u128,
    name: &str,
    pos: Vec3,
    scale: Vec3,
    material: MaterialData,
) -> Entity {
    let e = spawn_mesh(
        scene,
        ns,
        seed,
        name,
        pos,
        Quat::IDENTITY,
        scale,
        PrimitiveKind::Cube,
        material,
        true,
    );
    let _ = scene.world.insert_one(
        e,
        RigidBody3DDesc {
            body_type: BodyType::Fixed,
            ..Default::default()
        },
    );
    let _ = scene.world.insert_one(
        e,
        Collider3DDesc {
            shape: Collider3DShape::Cuboid(Vec3::splat(0.5)),
            restitution: 0.05,
            friction: 0.7,
            is_sensor: false,
        },
    );
    e
}

fn spawn_hud_canvas(scene: &mut Scene, ns: u128, seed: u128) {
    let hud = spawn_named(scene, ns, seed, "HudCanvas", Transform::default());
    let _ = scene.world.insert_one(
        hud,
        UiCanvasComponent {
            asset_path: "ui/hud.ui.ron".to_string(),
            enabled: true,
            sort_order: 0,
        },
    );
}

fn finalize_scene(scene: Scene) -> Scene {
    SerializedScene::from_scene(&scene)
        .into_scene()
        .expect("template scene round-trips cleanly")
}

/// Builds the deterministic starter [`Scene`] for `template`.
pub fn build_template_scene(template: StarterTemplate) -> Scene {
    match template {
        StarterTemplate::FpsArena => build_fps_arena_scene(),
        StarterTemplate::ThirdPersonAction => build_third_person_action_scene(),
        StarterTemplate::Platformer2D => build_platformer_2d_scene(),
        StarterTemplate::TopDownRpg => build_top_down_rpg_scene(),
    }
}

fn build_fps_arena_scene() -> Scene {
    const NS: u128 = 1;
    let mut scene = Scene::new("FPS Arena");

    // First-person perspective camera overlooking the tactical arena toward the back catwalk.
    let cam_pos = Vec3::new(0.0, 2.5, 12.0);
    let cam_rot = look_at_rotation(cam_pos, Vec3::new(0.0, 2.0, -4.0), Vec3::Y);
    let cam = spawn_named(
        &mut scene,
        NS,
        0x0001,
        "MainCamera",
        Transform::from_pos_rot_scale(cam_pos, cam_rot, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        cam,
        CameraComponent {
            projection: CameraProjection::Perspective { fov_y_deg: 68.0 },
            near: 0.1,
            far: 200.0,
            is_primary: true,
            clear_color: [0.05, 0.07, 0.11, 1.0],
        },
    );
    let _ = scene.world.insert_one(cam, AudioListenerTag);
    let _ = scene.world.insert_one(cam, Tag("player_camera".to_string()));

    // Global crisp bloom + ACES post-process volume.
    let pp = spawn_named(&mut scene, NS, 0x0002, "ArenaPostProcess", Transform::default());
    let _ = scene.world.insert_one(
        pp,
        PostProcessVolume {
            is_global: true,
            exposure: 1.08,
            bloom_intensity: 0.48,
            bloom_threshold: 0.85,
            ssao_strength: 0.60,
            ssgi_intensity: 0.40,
            fog_enabled: true,
            fog_density: 0.010,
            fog_color: [0.08, 0.12, 0.20],
            vignette_intensity: 0.18,
            saturation: 1.12,
            contrast: 1.08,
            ..Default::default()
        },
    );

    // Warm key directional sun + cyan/magenta rim point lights for strong sci-fi figure-ground separation.
    let sun_rot = look_at_rotation(Vec3::new(10.0, 18.0, 12.0), Vec3::ZERO, Vec3::Y);
    let sun = spawn_named(
        &mut scene,
        NS,
        0x0010,
        "KeySunLight",
        Transform::from_pos_rot_scale(Vec3::new(10.0, 18.0, 12.0), sun_rot, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        sun,
        LightComponent {
            kind: LightKind::Directional,
            color: [1.0, 0.90, 0.78],
            intensity: 2.3,
            cast_shadows: true,
        },
    );

    let cyan_rim = spawn_named(
        &mut scene,
        NS,
        0x0011,
        "CyanRimLight",
        Transform::from_position(Vec3::new(-10.5, 5.0, -5.0)),
    );
    let _ = scene.world.insert_one(
        cyan_rim,
        LightComponent {
            kind: LightKind::Point { range: 26.0 },
            color: [0.16, 0.88, 1.0],
            intensity: 14.0,
            cast_shadows: false,
        },
    );

    let magenta_rim = spawn_named(
        &mut scene,
        NS,
        0x0012,
        "MagentaRimLight",
        Transform::from_position(Vec3::new(10.5, 5.0, -5.0)),
    );
    let _ = scene.world.insert_one(
        magenta_rim,
        LightComponent {
            kind: LightKind::Point { range: 26.0 },
            color: [1.0, 0.22, 0.68],
            intensity: 13.0,
            cast_shadows: false,
        },
    );

    // Dark-slate 28x28 tiled floor slab + alternating inlay strips for tactical grid depth.
    spawn_static_box(
        &mut scene,
        NS,
        0x0020,
        "ArenaFloor",
        Vec3::new(0.0, -0.25, 0.0),
        Vec3::new(28.0, 0.5, 28.0),
        mat([0.13, 0.16, 0.22, 1.0], 0.25, 0.58),
    );
    let tile_strip_mat = mat([0.19, 0.24, 0.32, 1.0], 0.35, 0.42);
    for idx in 0..5 {
        let offset = -10.0 + idx as f32 * 5.0;
        spawn_mesh(
            &mut scene,
            NS,
            0x0030 + idx as u128,
            &format!("FloorStripZ_{idx}"),
            Vec3::new(offset, 0.008, 0.0),
            Quat::IDENTITY,
            Vec3::new(0.22, 0.016, 26.0),
            PrimitiveKind::Cube,
            tile_strip_mat.clone(),
            false,
        );
        spawn_mesh(
            &mut scene,
            NS,
            0x0040 + idx as u128,
            &format!("FloorStripX_{idx}"),
            Vec3::new(0.0, 0.008, offset),
            Quat::IDENTITY,
            Vec3::new(26.0, 0.016, 0.22),
            PrimitiveKind::Cube,
            tile_strip_mat.clone(),
            false,
        );
    }

    // Outer perimeter walls (low-profile sci-fi bulkheads on left/right/back, open behind player).
    let wall_mat = mat([0.17, 0.20, 0.27, 1.0], 0.32, 0.50);
    let trim_cyan = mat_emissive([0.12, 0.85, 1.0, 1.0], 0.4, 0.2, [0.10, 0.85, 1.0], 2.2);
    let trim_magenta = mat_emissive([1.0, 0.22, 0.62, 1.0], 0.4, 0.2, [1.0, 0.20, 0.60], 2.0);

    spawn_static_box(
        &mut scene,
        NS,
        0x0050,
        "WallLeft",
        Vec3::new(-14.0, 2.5, 0.0),
        Vec3::new(0.8, 5.0, 28.0),
        wall_mat.clone(),
    );
    spawn_static_box(
        &mut scene,
        NS,
        0x0051,
        "WallRight",
        Vec3::new(14.0, 2.5, 0.0),
        Vec3::new(0.8, 5.0, 28.0),
        wall_mat.clone(),
    );
    spawn_static_box(
        &mut scene,
        NS,
        0x0052,
        "WallBack",
        Vec3::new(0.0, 3.0, -14.0),
        Vec3::new(28.8, 6.0, 0.8),
        wall_mat.clone(),
    );
    spawn_mesh(
        &mut scene,
        NS,
        0x0053,
        "TrimStripLeft",
        Vec3::new(-13.52, 0.22, 0.0),
        Quat::IDENTITY,
        Vec3::new(0.14, 0.16, 26.8),
        PrimitiveKind::Cube,
        trim_cyan.clone(),
        false,
    );
    spawn_mesh(
        &mut scene,
        NS,
        0x0054,
        "TrimStripRight",
        Vec3::new(13.52, 0.22, 0.0),
        Quat::IDENTITY,
        Vec3::new(0.14, 0.16, 26.8),
        PrimitiveKind::Cube,
        trim_magenta.clone(),
        false,
    );

    // Elevated back balcony / catwalk with guard rail and support columns.
    spawn_static_box(
        &mut scene,
        NS,
        0x0060,
        "BackCatwalk",
        Vec3::new(0.0, 3.5, -10.8),
        Vec3::new(20.0, 0.45, 4.4),
        mat([0.22, 0.26, 0.34, 1.0], 0.48, 0.38),
    );
    spawn_static_box(
        &mut scene,
        NS,
        0x0061,
        "CatwalkRail",
        Vec3::new(0.0, 4.2, -8.75),
        Vec3::new(20.0, 0.9, 0.22),
        mat([0.28, 0.33, 0.42, 1.0], 0.55, 0.32),
    );
    for (idx, x) in [-8.0_f32, -3.5, 3.5, 8.0].into_iter().enumerate() {
        spawn_static_box(
            &mut scene,
            NS,
            0x0065 + idx as u128,
            &format!("CatwalkColumn_{idx}"),
            Vec3::new(x, 1.75, -9.2),
            Vec3::new(0.85, 3.5, 0.85),
            mat([0.20, 0.24, 0.31, 1.0], 0.40, 0.44),
        );
    }

    // Symmetrical cover pillars and low tactical barriers.
    let pillar_mat = mat([0.24, 0.29, 0.38, 1.0], 0.36, 0.42);
    let barrier_mat = mat([0.30, 0.36, 0.46, 1.0], 0.28, 0.48);
    let pillar_coords = [
        (-6.2_f32, -2.0_f32),
        (6.2, -2.0),
        (-6.2, 5.2),
        (6.2, 5.2),
    ];
    for (idx, (x, z)) in pillar_coords.into_iter().enumerate() {
        spawn_static_box(
            &mut scene,
            NS,
            0x0070 + idx as u128,
            &format!("CoverPillar_{idx}"),
            Vec3::new(x, 2.1, z),
            Vec3::new(1.5, 4.2, 1.5),
            pillar_mat.clone(),
        );
    }

    let barriers = [
        ("BarrierCenter", Vec3::new(0.0, 0.65, 2.2), Vec3::new(3.8, 1.3, 0.7)),
        ("BarrierLeft", Vec3::new(-9.6, 0.65, 1.6), Vec3::new(2.8, 1.3, 0.7)),
        ("BarrierRight", Vec3::new(9.6, 0.65, 1.6), Vec3::new(2.8, 1.3, 0.7)),
    ];
    for (idx, (name, pos, scale)) in barriers.into_iter().enumerate() {
        spawn_static_box(&mut scene, NS, 0x0080 + idx as u128, name, pos, scale, barrier_mat.clone());
    }

    // Glowing cyan jump pads on both flanks.
    for (idx, x) in [-9.2_f32, 9.2].into_iter().enumerate() {
        let pad = spawn_mesh(
            &mut scene,
            NS,
            0x0090 + idx as u128,
            &format!("JumpPad_{idx}"),
            Vec3::new(x, 0.12, -5.8),
            Quat::IDENTITY,
            Vec3::new(2.2, 0.22, 2.2),
            PrimitiveKind::Cylinder,
            trim_cyan.clone(),
            false,
        );
        let _ = scene.world.insert_one(pad, Tag("jump_pad".to_string()));
    }

    // 3 floating bright crimson target drones with Rhai scripts & SharedCoDev networking.
    let drone_positions = [
        ("TargetDrone_Alpha", Vec3::new(-5.2, 3.2, -5.2), 101u64),
        ("TargetDrone_Bravo", Vec3::new(0.0, 4.2, -6.4), 102u64),
        ("TargetDrone_Charlie", Vec3::new(5.2, 3.2, -5.2), 103u64),
    ];
    let drone_mat = mat_emissive(
        [0.95, 0.14, 0.22, 1.0],
        0.55,
        0.24,
        [1.0, 0.12, 0.22],
        2.6,
    );
    for (idx, (name, pos, net_id)) in drone_positions.into_iter().enumerate() {
        let drone = spawn_mesh(
            &mut scene,
            NS,
            0x0100 + idx as u128,
            name,
            pos,
            Quat::IDENTITY,
            Vec3::splat(0.95),
            PrimitiveKind::Sphere,
            drone_mat.clone(),
            true,
        );
        let _ = scene.world.insert_one(drone, Tag("target_drone".to_string()));
        let _ = scene.world.insert_one(
            drone,
            RhaiScriptRef {
                path: "scripts/gameplay.rhai".to_string(),
                enabled: true,
            },
        );
        let _ = scene.world.insert_one(
            drone,
            NetworkIdentity {
                net_id,
                owner_peer: 0,
                authority: NetworkAuthority::SharedCoDev,
                replicate_transform: true,
                relevance_radius: 120.0,
            },
        );
        let _ = scene.world.insert_one(
            drone,
            NetworkSyncState {
                interpolate: true,
                predict_local: false,
                send_rate_hz: 30,
            },
        );
    }

    spawn_hud_canvas(&mut scene, NS, 0x01F0);
    finalize_scene(scene)
}

fn build_third_person_action_scene() -> Scene {
    const NS: u128 = 2;
    let mut scene = Scene::new("Third-Person Action");

    // Primary camera placed behind hero looking toward the altar & sentinel.
    let cam_pos = Vec3::new(0.0, 4.2, 11.8);
    let cam_rot = look_at_rotation(cam_pos, Vec3::new(0.0, 1.8, -1.0), Vec3::Y);
    let cam = spawn_named(
        &mut scene,
        NS,
        0x0001,
        "MainCamera",
        Transform::from_pos_rot_scale(cam_pos, cam_rot, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        cam,
        CameraComponent {
            projection: CameraProjection::Perspective { fov_y_deg: 50.0 },
            near: 0.1,
            far: 240.0,
            is_primary: true,
            clear_color: [0.46, 0.62, 0.84, 1.0],
        },
    );
    let _ = scene.world.insert_one(cam, AudioListenerTag);

    let pp = spawn_named(
        &mut scene,
        NS,
        0x0002,
        "CourtyardPostProcess",
        Transform::default(),
    );
    let _ = scene.world.insert_one(
        pp,
        PostProcessVolume {
            is_global: true,
            exposure: 1.04,
            bloom_intensity: 0.42,
            bloom_threshold: 0.95,
            ssao_strength: 0.58,
            ssgi_intensity: 0.48,
            fog_enabled: true,
            fog_density: 0.006,
            fog_color: [0.76, 0.78, 0.82],
            vignette_intensity: 0.12,
            saturation: 1.08,
            contrast: 1.05,
            temperature: 0.08,
            ..Default::default()
        },
    );

    // Warm golden directional sunlight + subtle altar glow + cool sky fill light.
    let sun_rot = look_at_rotation(Vec3::new(14.0, 20.0, 10.0), Vec3::ZERO, Vec3::Y);
    let sun = spawn_named(
        &mut scene,
        NS,
        0x0010,
        "SunLight",
        Transform::from_pos_rot_scale(Vec3::new(14.0, 20.0, 10.0), sun_rot, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        sun,
        LightComponent {
            kind: LightKind::Directional,
            color: [1.0, 0.88, 0.68],
            intensity: 2.6,
            cast_shadows: true,
        },
    );

    let altar_light = spawn_named(
        &mut scene,
        NS,
        0x0011,
        "RelicPointLight",
        Transform::from_position(Vec3::new(0.0, 2.8, 0.0)),
    );
    let _ = scene.world.insert_one(
        altar_light,
        LightComponent {
            kind: LightKind::Point { range: 16.0 },
            color: [1.0, 0.78, 0.24],
            intensity: 11.0,
            cast_shadows: false,
        },
    );

    // Sunlit sandstone courtyard floor & outer parapet walls.
    let sandstone = mat([0.78, 0.68, 0.52, 1.0], 0.05, 0.78);
    let stone_dark = mat([0.56, 0.48, 0.36, 1.0], 0.08, 0.82);
    spawn_static_box(
        &mut scene,
        NS,
        0x0020,
        "CourtyardFloor",
        Vec3::new(0.0, -0.25, 0.0),
        Vec3::new(26.0, 0.5, 26.0),
        sandstone.clone(),
    );

    let parapets = [
        ("ParapetNorth", Vec3::new(0.0, 1.1, -12.6), Vec3::new(26.0, 2.2, 0.9)),
        ("ParapetWest", Vec3::new(-12.6, 1.1, 0.0), Vec3::new(0.9, 2.2, 26.0)),
        ("ParapetEast", Vec3::new(12.6, 1.1, 0.0), Vec3::new(0.9, 2.2, 26.0)),
    ];
    for (idx, (name, pos, scale)) in parapets.into_iter().enumerate() {
        spawn_static_box(&mut scene, NS, 0x0030 + idx as u128, name, pos, scale, stone_dark.clone());
    }

    // Four decorative courtyard corner pillars.
    let corners = [
        (-10.5_f32, -10.5_f32),
        (10.5, -10.5),
        (-10.5, 10.5),
        (10.5, 10.5),
    ];
    for (idx, (x, z)) in corners.into_iter().enumerate() {
        spawn_static_box(
            &mut scene,
            NS,
            0x0040 + idx as u128,
            &format!("CourtyardPillar_{idx}"),
            Vec3::new(x, 2.6, z),
            Vec3::new(1.6, 5.2, 1.6),
            stone_dark.clone(),
        );
    }

    // Central stepped altar with glowing gold relic orb + magic aura particle emitter.
    spawn_static_box(
        &mut scene,
        NS,
        0x0050,
        "AltarStepBase",
        Vec3::new(0.0, 0.25, 0.0),
        Vec3::new(5.6, 0.5, 5.6),
        stone_dark.clone(),
    );
    spawn_static_box(
        &mut scene,
        NS,
        0x0051,
        "AltarStepMid",
        Vec3::new(0.0, 0.72, 0.0),
        Vec3::new(3.8, 0.45, 3.8),
        sandstone,
    );
    spawn_static_box(
        &mut scene,
        NS,
        0x0052,
        "AltarPedestal",
        Vec3::new(0.0, 1.32, 0.0),
        Vec3::new(1.4, 0.75, 1.4),
        stone_dark,
    );

    let relic_seed = 0x0055;
    let relic = spawn_mesh(
        &mut scene,
        NS,
        relic_seed,
        "GoldenRelicOrb",
        Vec3::new(0.0, 2.45, 0.0),
        Quat::IDENTITY,
        Vec3::splat(0.72),
        PrimitiveKind::Sphere,
        mat_emissive([1.0, 0.84, 0.28, 1.0], 0.92, 0.16, [1.0, 0.78, 0.18], 3.0),
        true,
    );
    let _ = scene.world.insert_one(
        relic,
        ParticleEmitterComponent {
            asset_path: "fx/magic_aura.fx.ron".to_string(),
            playing: true,
            seed: 42,
            intensity_scale: 1.0,
            preset_fallback: Some("magic_aura".to_string()),
        },
    );
    let _ = scene.world.insert_one(
        relic,
        RhaiScriptRef {
            path: "scripts/gameplay.rhai".to_string(),
            enabled: true,
        },
    );

    // Foreground rigged hero facing -Z toward the altar and sentinel.
    let hero_seed = 0x0060;
    let hero = spawn_named(
        &mut scene,
        NS,
        hero_seed,
        "HeroAdventurer",
        Transform::from_pos_rot_scale(Vec3::new(0.0, 0.0, 6.2), Quat::IDENTITY, Vec3::ONE),
    );
    let _ = scene.world.insert_one(hero, Tag("player".to_string()));
    let _ = scene.world.insert_one(
        hero,
        MeshRenderer {
            mesh: MeshSource::Asset(BUILTIN_RIGGED_BIPED.to_string()),
            material: mat([0.18, 0.56, 0.88, 1.0], 0.25, 0.42),
            cast_shadows: true,
            visible: true,
            use_meshlets: false,
        },
    );
    let _ = scene.world.insert_one(
        hero,
        SkinnedMesh {
            skeleton_asset: BUILTIN_RIGGED_BIPED.to_string(),
            animator_asset: None,
            active_clip: Some("Idle".to_string()),
            speed: 1.0,
            playing: true,
            blend_param: 0.0,
            bone_matrices: Vec::new(),
        },
    );

    // Third-person follow boom VirtualCamera tracking the hero and framing the altar.
    let vcam_pos = Vec3::new(0.0, 3.6, 12.2);
    let vcam = spawn_named(
        &mut scene,
        NS,
        0x0061,
        "ThirdPersonFollowCam",
        Transform::from_pos_rot_scale(
            vcam_pos,
            look_at_rotation(vcam_pos, Vec3::new(0.0, 1.6, 0.0), Vec3::Y),
            Vec3::ONE,
        ),
    );
    let _ = scene.world.insert_one(
        vcam,
        VirtualCamera {
            priority: 10,
            active: true,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 240.0,
            follow_target: Some(stable_guid(NS, hero_seed)),
            follow_offset: Vec3::new(0.0, 3.4, 6.0),
            look_at_target: Some(stable_guid(NS, relic_seed)),
            damping: 7.0,
            blend_time: 0.5,
            shake_amplitude: 0.0,
            shake_frequency: 8.0,
        },
    );

    // Patrolling enemy sentinel beyond the altar.
    let sentinel = spawn_named(
        &mut scene,
        NS,
        0x0070,
        "EnemySentinel",
        Transform::from_pos_rot_scale(
            Vec3::new(0.0, 0.0, -5.6),
            Quat::from_rotation_y(std::f32::consts::PI),
            Vec3::ONE,
        ),
    );
    let _ = scene.world.insert_one(sentinel, Tag("enemy".to_string()));
    let _ = scene.world.insert_one(
        sentinel,
        MeshRenderer {
            mesh: MeshSource::Asset(BUILTIN_RIGGED_BIPED.to_string()),
            material: mat([0.78, 0.18, 0.18, 1.0], 0.35, 0.38),
            cast_shadows: true,
            visible: true,
            use_meshlets: false,
        },
    );
    let _ = scene.world.insert_one(
        sentinel,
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
        sentinel,
        BehaviorTreeRef {
            path: "ai/patrol_guard.bt.ron".to_string(),
            enabled: true,
        },
    );
    let _ = scene.world.insert_one(
        sentinel,
        NavAgentComponent {
            radius: 0.5,
            height: 2.0,
            max_speed: 3.0,
            acceleration: 9.0,
            target: Some([3.2, 0.0, -5.6]),
            active: true,
        },
    );
    let _ = scene.world.insert_one(
        sentinel,
        NetworkIdentity {
            net_id: 201,
            owner_peer: 0,
            authority: NetworkAuthority::Server,
            replicate_transform: true,
            relevance_radius: 120.0,
        },
    );
    let _ = scene.world.insert_one(
        sentinel,
        NetworkSyncState {
            interpolate: true,
            predict_local: false,
            send_rate_hz: 20,
        },
    );

    spawn_hud_canvas(&mut scene, NS, 0x01F0);
    finalize_scene(scene)
}

fn platformer_palette() -> Vec<TileDef> {
    vec![
        TileDef {
            name: "Meadow Grass".to_string(),
            color: [0.22, 0.72, 0.34, 1.0],
            solid: true,
            auto_tile_group: Some(1),
        },
        TileDef {
            name: "Warm Earth".to_string(),
            color: [0.56, 0.36, 0.22, 1.0],
            solid: true,
            auto_tile_group: Some(1),
        },
        TileDef {
            name: "Sky Stone".to_string(),
            color: [0.34, 0.44, 0.56, 1.0],
            solid: true,
            auto_tile_group: Some(2),
        },
        TileDef {
            name: "Amber Brick".to_string(),
            color: [0.84, 0.52, 0.20, 1.0],
            solid: true,
            auto_tile_group: Some(3),
        },
        TileDef {
            name: "Goal Gold".to_string(),
            color: [0.96, 0.78, 0.16, 1.0],
            solid: true,
            auto_tile_group: Some(4),
        },
    ]
}

#[allow(clippy::too_many_arguments)]
fn spawn_sprite(
    scene: &mut Scene,
    ns: u128,
    seed: u128,
    name: &str,
    pos: Vec3,
    size: Vec2,
    color: [f32; 4],
    z_order: i32,
) -> Entity {
    spawn_textured_sprite(scene, ns, seed, name, pos, size, color, z_order, None)
}

#[allow(clippy::too_many_arguments)]
fn spawn_textured_sprite(
    scene: &mut Scene,
    ns: u128,
    seed: u128,
    name: &str,
    pos: Vec3,
    size: Vec2,
    color: [f32; 4],
    z_order: i32,
    texture: Option<&str>,
) -> Entity {
    let e = spawn_named(scene, ns, seed, name, Transform::from_position(pos));
    let _ = scene.world.insert_one(
        e,
        Sprite2D {
            texture: texture.map(str::to_string),
            color,
            size,
            pivot: Vec2::splat(0.5),
            z_order,
            ..Default::default()
        },
    );
    e
}

fn build_platformer_2d_scene() -> Scene {
    const NS: u128 = 3;
    let mut scene = Scene::new("2D Platformer");

    // Bright daylight orthographic 2D camera (zero 3D MeshRenderer entities).
    let cam = spawn_named(
        &mut scene,
        NS,
        0x0001,
        "Camera2D",
        Transform::from_position(Vec3::new(0.0, 0.5, 10.0)),
    );
    let _ = scene.world.insert_one(
        cam,
        CameraComponent {
            projection: CameraProjection::Orthographic { size: 13.0 },
            near: 0.1,
            far: 100.0,
            is_primary: true,
            clear_color: [0.42, 0.70, 0.96, 1.0],
        },
    );
    let _ = scene.world.insert_one(cam, AudioListenerTag);

    // Soft daylight ambient 2D light so tilemap bevels and sprites read brightly.
    let ambient = spawn_named(
        &mut scene,
        NS,
        0x0002,
        "DaylightAmbient2D",
        Transform::from_position(Vec3::new(0.0, 2.0, 0.0)),
    );
    let _ = scene.world.insert_one(
        ambient,
        Light2D {
            kind: Light2DKind::Ambient,
            color: [0.95, 0.98, 1.0],
            intensity: 0.85,
            radius: 40.0,
            falloff: 1.0,
            cast_shadows: false,
        },
    );

    // Background sky clouds and distant curved rolling hills using built-in procedural textures.
    let backdrop = [
        (
            "Cloud_Left",
            Vec3::new(-7.4, 4.4, 0.0),
            Vec2::new(3.8, 1.45),
            [0.95, 0.98, 1.0, 0.92],
            -6,
            BUILTIN_TEX_SOFT_CLOUD,
        ),
        (
            "Cloud_Center",
            Vec3::new(0.8, 5.1, 0.0),
            Vec2::new(4.6, 1.65),
            [0.96, 0.99, 1.0, 0.88],
            -6,
            BUILTIN_TEX_SOFT_CLOUD,
        ),
        (
            "Cloud_Right",
            Vec3::new(7.6, 4.0, 0.0),
            Vec2::new(3.4, 1.38),
            [0.95, 0.98, 1.0, 0.90],
            -6,
            BUILTIN_TEX_SOFT_CLOUD,
        ),
        (
            "DistantHill_Left",
            Vec3::new(-5.8, -2.2, 0.0),
            Vec2::new(9.5, 4.8),
            [0.30, 0.58, 0.68, 0.72],
            -4,
            BUILTIN_TEX_SOFT_HILL,
        ),
        (
            "DistantHill_Right",
            Vec3::new(5.4, -1.9, 0.0),
            Vec2::new(10.2, 5.4),
            [0.24, 0.50, 0.62, 0.68],
            -4,
            BUILTIN_TEX_SOFT_HILL,
        ),
    ];
    for (idx, (name, pos, size, color, z_order, tex)) in backdrop.into_iter().enumerate() {
        spawn_textured_sprite(
            &mut scene,
            NS,
            0x0010 + idx as u128,
            name,
            pos,
            size,
            color,
            z_order,
            Some(tex),
        );
    }

    // Multi-tier beveled auto-tiled Tilemap2D (28x14, tile_size 0.75 => 21.0 x 10.5 world units).
    let mut tilemap = Tilemap2D::new(28, 14, 0.75);
    tilemap.palette = platformer_palette();
    tilemap.z_order = -1;

    // Left ground floor (0..10, pit gap at 10..14).
    for x in 0..10 {
        tilemap.set_tile(x, 0, 2);
        tilemap.set_tile(x, 1, 1);
    }
    // Middle ground island (14..22, gap at 22..24).
    for x in 14..22 {
        tilemap.set_tile(x, 0, 2);
        tilemap.set_tile(x, 1, 1);
    }
    // Stepped goal terrace (24..28).
    for x in 24..28 {
        tilemap.set_tile(x, 0, 2);
        tilemap.set_tile(x, 1, 2);
        tilemap.set_tile(x, 2, if x >= 26 { 5 } else { 1 });
    }
    // Multi-tier floating platforms.
    for x in 6..11 {
        tilemap.set_tile(x, 5, 4);
    }
    for x in 12..17 {
        tilemap.set_tile(x, 7, 3);
    }
    for x in 18..22 {
        tilemap.set_tile(x, 5, 4);
    }
    tilemap.recompute_auto_tiles();

    let tilemap_pos = Vec3::new(0.0, 0.25, 0.0);
    let collider_rects = tilemap.bake_collider_rects();
    let map_w = tilemap.width as f32;
    let map_h = tilemap.height as f32;
    let tile_sz = tilemap.tile_size;
    let tile_top_y = |row: u32| -> f32 {
        tilemap_pos.y - map_h * tile_sz * 0.5 + (row as f32 + 1.0) * tile_sz
    };
    let tile_center_x = |col: u32| -> f32 {
        tilemap_pos.x - map_w * tile_sz * 0.5 + (col as f32 + 0.5) * tile_sz
    };

    let tilemap_entity = spawn_named(
        &mut scene,
        NS,
        0x0020,
        "LevelTilemap",
        Transform::from_position(tilemap_pos),
    );
    let _ = scene.world.insert_one(tilemap_entity, tilemap);

    // Baked static 2D colliders matching every merged solid tile run.
    for (idx, (center_local, half_extents)) in collider_rects.into_iter().enumerate() {
        let col = spawn_named(
            &mut scene,
            NS,
            0x0100 + idx as u128,
            &format!("TileCollider_{idx}"),
            Transform::from_position(Vec3::new(
                tilemap_pos.x + center_local.x,
                tilemap_pos.y + center_local.y,
                0.0,
            )),
        );
        let _ = scene.world.insert_one(
            col,
            RigidBody2DDesc {
                body_type: BodyType::Fixed,
                ..Default::default()
            },
        );
        let _ = scene.world.insert_one(
            col,
            Collider2DDesc {
                shape: Collider2DShape::Cuboid(half_extents),
                restitution: 0.0,
                friction: 0.65,
                is_sensor: false,
            },
        );
    }

    // Vivid cyan dynamic physics hero sprite.
    let hero_size = Vec2::new(0.68, 0.92);
    let hero = spawn_sprite(
        &mut scene,
        NS,
        0x0030,
        "HeroSprite",
        Vec3::new(tile_center_x(2), tile_top_y(1) + hero_size.y * 0.5, 0.0),
        hero_size,
        [0.06, 0.88, 1.0, 1.0],
        4,
    );
    let _ = scene.world.insert_one(hero, Tag("player".to_string()));
    let _ = scene.world.insert_one(
        hero,
        RigidBody2DDesc {
            body_type: BodyType::Dynamic,
            mass: 1.2,
            linear_damping: 0.08,
            angular_damping: 0.0,
            gravity_scale: 1.8,
            lock_rotation: true,
        },
    );
    let _ = scene.world.insert_one(
        hero,
        Collider2DDesc {
            shape: Collider2DShape::Cuboid(hero_size * 0.5),
            restitution: 0.05,
            friction: 0.45,
            is_sensor: false,
        },
    );

    // Dynamic wooden crates.
    let crate_size = Vec2::splat(0.66);
    for (idx, col) in [4u32, 5u32].into_iter().enumerate() {
        let crate_e = spawn_sprite(
            &mut scene,
            NS,
            0x0034 + idx as u128,
            &format!("WoodenCrate_{idx}"),
            Vec3::new(tile_center_x(col), tile_top_y(1) + crate_size.y * 0.5, 0.0),
            crate_size,
            [0.74, 0.46, 0.20, 1.0],
            3,
        );
        let _ = scene.world.insert_one(
            crate_e,
            RigidBody2DDesc {
                body_type: BodyType::Dynamic,
                mass: 0.9,
                linear_damping: 0.05,
                angular_damping: 0.08,
                gravity_scale: 1.2,
                lock_rotation: false,
            },
        );
        let _ = scene.world.insert_one(
            crate_e,
            Collider2DDesc {
                shape: Collider2DShape::Cuboid(crate_size * 0.5),
                restitution: 0.12,
                friction: 0.55,
                is_sensor: false,
            },
        );
    }

    // Golden round coin pickups placed cleanly along the jump arc and platforms.
    let coin_coords = [
        (7u32, tile_top_y(5) + 0.55),
        (9u32, tile_top_y(5) + 0.55),
        (14u32, tile_top_y(7) + 0.55),
        (16u32, tile_top_y(7) + 0.55),
        (20u32, tile_top_y(5) + 0.55),
    ];
    for (idx, (col, y)) in coin_coords.into_iter().enumerate() {
        let coin = spawn_textured_sprite(
            &mut scene,
            NS,
            0x0040 + idx as u128,
            &format!("Coin_{idx}"),
            Vec3::new(tile_center_x(col), y, 0.0),
            Vec2::splat(0.46),
            [1.0, 0.84, 0.14, 1.0],
            5,
            Some(BUILTIN_TEX_SOFT_CIRCLE),
        );
        let _ = scene.world.insert_one(coin, Tag("coin".to_string()));
        let _ = scene.world.insert_one(
            coin,
            Collider2DDesc {
                shape: Collider2DShape::Ball(0.22),
                restitution: 0.0,
                friction: 0.0,
                is_sensor: true,
            },
        );
    }

    // Warm glowing Light2D torch sconces with soft radial glow halos.
    let torch_coords = [
        (1u32, tile_top_y(1) + 0.9),
        (15u32, tile_top_y(1) + 0.9),
        (25u32, tile_top_y(2) + 0.9),
    ];
    for (idx, (col, y)) in torch_coords.into_iter().enumerate() {
        let pos = Vec3::new(tile_center_x(col), y, 0.0);
        spawn_textured_sprite(
            &mut scene,
            NS,
            0x0054 + idx as u128,
            &format!("TorchGlow_{idx}"),
            pos,
            Vec2::splat(1.4),
            [1.0, 0.72, 0.24, 0.55],
            1,
            Some(BUILTIN_TEX_SOFT_GLOW),
        );
        spawn_sprite(
            &mut scene,
            NS,
            0x0050 + idx as u128,
            &format!("TorchFlame_{idx}"),
            pos,
            Vec2::new(0.26, 0.42),
            [1.0, 0.72, 0.22, 1.0],
            2,
        );
        let light = spawn_named(
            &mut scene,
            NS,
            0x0058 + idx as u128,
            &format!("TorchLight2D_{idx}"),
            Transform::from_position(pos),
        );
        let _ = scene.world.insert_one(
            light,
            Light2D {
                kind: Light2DKind::Point,
                color: [1.0, 0.68, 0.26],
                intensity: 1.5,
                radius: 4.5,
                falloff: 1.8,
                cast_shadows: true,
            },
        );
    }

    // Patrolling crimson enemy sprite on the middle island.
    let enemy_size = Vec2::new(0.66, 0.66);
    let enemy = spawn_sprite(
        &mut scene,
        NS,
        0x0060,
        "PatrolEnemy2D",
        Vec3::new(tile_center_x(18), tile_top_y(1) + enemy_size.y * 0.5, 0.0),
        enemy_size,
        [0.94, 0.20, 0.26, 1.0],
        4,
    );
    let _ = scene.world.insert_one(enemy, Tag("enemy".to_string()));
    let _ = scene.world.insert_one(
        enemy,
        RhaiScriptRef {
            path: "scripts/gameplay.rhai".to_string(),
            enabled: true,
        },
    );

    // Goal flag on the stepped gold terrace.
    spawn_sprite(
        &mut scene,
        NS,
        0x0070,
        "GoalFlagPole",
        Vec3::new(tile_center_x(26), tile_top_y(2) + 0.9, 0.0),
        Vec2::new(0.14, 1.8),
        [0.90, 0.94, 0.98, 1.0],
        2,
    );
    spawn_sprite(
        &mut scene,
        NS,
        0x0071,
        "GoalFlagBanner",
        Vec3::new(tile_center_x(26) + 0.42, tile_top_y(2) + 1.5, 0.0),
        Vec2::new(0.76, 0.46),
        [1.0, 0.80, 0.14, 1.0],
        3,
    );

    spawn_hud_canvas(&mut scene, NS, 0x01F0);
    finalize_scene(scene)
}

fn build_top_down_rpg_scene() -> Scene {
    const NS: u128 = 4;
    let mut scene = Scene::new("Top-Down RPG");

    // Isometric-angled twilight camera framing the mossy ruin clearing and campfire.
    let cam_pos = Vec3::new(0.0, 14.5, 13.0);
    let cam_rot = look_at_rotation(cam_pos, Vec3::new(0.0, 0.5, 0.0), Vec3::Y);
    let cam = spawn_named(
        &mut scene,
        NS,
        0x0001,
        "MainCamera",
        Transform::from_pos_rot_scale(cam_pos, cam_rot, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        cam,
        CameraComponent {
            projection: CameraProjection::Perspective { fov_y_deg: 44.0 },
            near: 0.2,
            far: 240.0,
            is_primary: true,
            clear_color: [0.07, 0.10, 0.18, 1.0],
        },
    );
    let _ = scene.world.insert_one(cam, AudioListenerTag);

    let pp = spawn_named(&mut scene, NS, 0x0002, "TwilightPostProcess", Transform::default());
    let _ = scene.world.insert_one(
        pp,
        PostProcessVolume {
            is_global: true,
            exposure: 1.06,
            bloom_intensity: 0.50,
            bloom_threshold: 0.82,
            ssao_strength: 0.58,
            ssgi_intensity: 0.45,
            fog_enabled: true,
            fog_density: 0.012,
            fog_color: [0.10, 0.14, 0.24],
            vignette_intensity: 0.20,
            saturation: 1.10,
            contrast: 1.06,
            temperature: -0.06,
            ..Default::default()
        },
    );

    // Cool moonlight key directional light + warm campfire point light + soft chest sparkle light.
    let moon_rot = look_at_rotation(Vec3::new(-12.0, 22.0, 9.0), Vec3::ZERO, Vec3::Y);
    let moon = spawn_named(
        &mut scene,
        NS,
        0x0010,
        "MoonLight",
        Transform::from_pos_rot_scale(Vec3::new(-12.0, 22.0, 9.0), moon_rot, Vec3::ONE),
    );
    let _ = scene.world.insert_one(
        moon,
        LightComponent {
            kind: LightKind::Directional,
            color: [0.62, 0.74, 0.98],
            intensity: 1.45,
            cast_shadows: true,
        },
    );

    // Mossy meadow floor + subtle stone clearing disc.
    spawn_static_box(
        &mut scene,
        NS,
        0x0020,
        "MossyMeadowFloor",
        Vec3::new(0.0, -0.25, 0.0),
        Vec3::new(30.0, 0.5, 30.0),
        mat([0.19, 0.34, 0.20, 1.0], 0.02, 0.90),
    );
    spawn_mesh(
        &mut scene,
        NS,
        0x0021,
        "RuinClearingStone",
        Vec3::new(0.0, 0.02, 0.0),
        Quat::IDENTITY,
        Vec3::new(11.5, 0.04, 11.5),
        PrimitiveKind::Cylinder,
        mat([0.34, 0.36, 0.34, 1.0], 0.05, 0.85),
        false,
    );

    // 6 ancient stone ruin pillars arranged in a ring around the clearing.
    let pillar_mat = mat([0.48, 0.50, 0.48, 1.0], 0.05, 0.86);
    let moss_cap_mat = mat([0.28, 0.46, 0.26, 1.0], 0.02, 0.92);
    let pillar_heights = [3.8_f32, 2.9, 4.3, 3.2, 3.6, 2.6];
    for (idx, height) in pillar_heights.into_iter().enumerate() {
        let angle = idx as f32 * (std::f32::consts::TAU / 6.0) + 0.35;
        let radius = 6.8;
        let x = angle.cos() * radius;
        let z = angle.sin() * radius;
        spawn_static_box(
            &mut scene,
            NS,
            0x0030 + idx as u128,
            &format!("RuinPillar_{idx}"),
            Vec3::new(x, height * 0.5, z),
            Vec3::new(1.15, height, 1.15),
            pillar_mat.clone(),
        );
        spawn_mesh(
            &mut scene,
            NS,
            0x0040 + idx as u128,
            &format!("RuinPillarMoss_{idx}"),
            Vec3::new(x, height + 0.12, z),
            Quat::IDENTITY,
            Vec3::new(1.32, 0.24, 1.32),
            PrimitiveKind::Cube,
            moss_cap_mat.clone(),
            false,
        );
    }

    // Perimeter forest trees framing the clearing.
    let trunk_mat = mat([0.34, 0.22, 0.14, 1.0], 0.02, 0.92);
    let foliage_mat = mat([0.12, 0.28, 0.16, 1.0], 0.0, 0.90);
    let tree_coords = [
        (-10.8_f32, -8.5_f32),
        (-8.2, -10.8),
        (8.4, -10.4),
        (11.2, -7.2),
        (-11.4, 5.4),
        (11.0, 5.8),
    ];
    for (idx, (x, z)) in tree_coords.into_iter().enumerate() {
        spawn_mesh(
            &mut scene,
            NS,
            0x0050 + idx as u128,
            &format!("TreeTrunk_{idx}"),
            Vec3::new(x, 1.3, z),
            Quat::IDENTITY,
            Vec3::new(0.65, 2.6, 0.65),
            PrimitiveKind::Cylinder,
            trunk_mat.clone(),
            true,
        );
        spawn_mesh(
            &mut scene,
            NS,
            0x0060 + idx as u128,
            &format!("TreeCanopy_{idx}"),
            Vec3::new(x, 3.6, z),
            Quat::IDENTITY,
            Vec3::new(2.8, 2.8, 2.8),
            PrimitiveKind::Sphere,
            foliage_mat.clone(),
            true,
        );
    }

    // Warm campfire at the center with ember fountain particles + flickering orange point light.
    let fire_pos = Vec3::new(0.0, 0.14, 0.6);
    let campfire = spawn_named(
        &mut scene,
        NS,
        0x0070,
        "CampfireEmbers",
        Transform::from_position(fire_pos),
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
        NS,
        0x0071,
        "CampfireLight",
        Transform::from_position(Vec3::new(0.0, 1.1, 0.6)),
    );
    let _ = scene.world.insert_one(
        campfire_light,
        LightComponent {
            kind: LightKind::Point { range: 16.0 },
            color: [1.0, 0.56, 0.18],
            intensity: 14.0,
            cast_shadows: false,
        },
    );
    spawn_mesh(
        &mut scene,
        NS,
        0x0072,
        "CampfireLogA",
        Vec3::new(0.0, 0.14, 0.6),
        Quat::from_rotation_y(0.55),
        Vec3::new(1.15, 0.22, 0.26),
        PrimitiveKind::Cube,
        trunk_mat.clone(),
        true,
    );
    spawn_mesh(
        &mut scene,
        NS,
        0x0073,
        "CampfireLogB",
        Vec3::new(0.0, 0.14, 0.6),
        Quat::from_rotation_y(-0.85),
        Vec3::new(1.15, 0.22, 0.26),
        PrimitiveKind::Cube,
        trunk_mat,
        true,
    );

    // Gleaming golden treasure chest at the north edge of the clearing.
    let chest = spawn_static_box(
        &mut scene,
        NS,
        0x0080,
        "TreasureChest",
        Vec3::new(0.0, 0.42, -4.1),
        Vec3::new(1.45, 0.84, 0.92),
        mat_emissive([0.96, 0.76, 0.18, 1.0], 0.88, 0.22, [1.0, 0.74, 0.16], 1.1),
    );
    let _ = scene.world.insert_one(chest, Tag("treasure".to_string()));
    let _ = scene.world.insert_one(
        chest,
        RhaiScriptRef {
            path: "scripts/gameplay.rhai".to_string(),
            enabled: true,
        },
    );
    let chest_light = spawn_named(
        &mut scene,
        NS,
        0x0081,
        "TreasureGlowLight",
        Transform::from_position(Vec3::new(0.0, 1.4, -3.9)),
    );
    let _ = scene.world.insert_one(
        chest_light,
        LightComponent {
            kind: LightKind::Point { range: 6.5 },
            color: [1.0, 0.82, 0.28],
            intensity: 4.8,
            cast_shadows: false,
        },
    );

    // Rigged adventurer near campfire.
    let hero = spawn_named(
        &mut scene,
        NS,
        0x0090,
        "RangerAdventurer",
        Transform::from_pos_rot_scale(
            Vec3::new(-2.0, 0.0, 2.2),
            look_at_rotation(Vec3::new(-2.0, 0.0, 2.2), Vec3::new(0.0, 0.0, 0.6), Vec3::Y),
            Vec3::ONE,
        ),
    );
    let _ = scene.world.insert_one(hero, Tag("player".to_string()));
    let _ = scene.world.insert_one(
        hero,
        MeshRenderer {
            mesh: MeshSource::Asset(BUILTIN_RIGGED_BIPED.to_string()),
            material: mat([0.22, 0.68, 0.44, 1.0], 0.18, 0.50),
            cast_shadows: true,
            visible: true,
            use_meshlets: false,
        },
    );
    let _ = scene.world.insert_one(
        hero,
        SkinnedMesh {
            skeleton_asset: BUILTIN_RIGGED_BIPED.to_string(),
            animator_asset: None,
            active_clip: Some("Idle".to_string()),
            speed: 1.0,
            playing: true,
            blend_param: 0.0,
            bone_matrices: Vec::new(),
        },
    );

    // Two rigged ruin guardians / NPCs driven by FSM + BehaviorTree + Server replication.
    let npcs = [
        ("RuinGuardian_West", Vec3::new(-3.8, 0.0, -2.2), 301u64),
        ("RuinGuardian_East", Vec3::new(3.8, 0.0, -2.0), 302u64),
    ];
    for (idx, (name, pos, net_id)) in npcs.into_iter().enumerate() {
        let npc = spawn_named(
            &mut scene,
            NS,
            0x00A0 + idx as u128,
            name,
            Transform::from_pos_rot_scale(
                pos,
                look_at_rotation(pos, Vec3::new(0.0, 0.0, 0.6), Vec3::Y),
                Vec3::ONE,
            ),
        );
        let _ = scene.world.insert_one(npc, Tag("npc".to_string()));
        let _ = scene.world.insert_one(
            npc,
            MeshRenderer {
                mesh: MeshSource::Asset(BUILTIN_RIGGED_BIPED.to_string()),
                material: mat([0.48, 0.54, 0.86, 1.0], 0.35, 0.38),
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );
        let _ = scene.world.insert_one(
            npc,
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
            npc,
            FsmRef {
                path: "ai/npc_guardian.fsm.ron".to_string(),
                enabled: true,
            },
        );
        let _ = scene.world.insert_one(
            npc,
            BehaviorTreeRef {
                path: "ai/patrol_guard.bt.ron".to_string(),
                enabled: true,
            },
        );
        let _ = scene.world.insert_one(
            npc,
            NavAgentComponent {
                radius: 0.5,
                height: 1.9,
                max_speed: 2.5,
                acceleration: 7.5,
                target: None,
                active: true,
            },
        );
        let _ = scene.world.insert_one(
            npc,
            NetworkIdentity {
                net_id,
                owner_peer: 0,
                authority: NetworkAuthority::Server,
                replicate_transform: true,
                relevance_radius: 120.0,
            },
        );
        let _ = scene.world.insert_one(
            npc,
            NetworkSyncState {
                interpolate: true,
                predict_local: false,
                send_rate_hz: 20,
            },
        );
    }

    spawn_hud_canvas(&mut scene, NS, 0x01F0);
    finalize_scene(scene)
}
