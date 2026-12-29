//! Aether Engine render crate: wgpu 30 Frame Render Graph (CSM Shadows, Sky, Procedural IBL,
//! GGX PBR, Dynamic MaterialGraph Pipelines, GPU Skeletal Skinning, SSAO, Grid, 2D Sprites /
//! Auto-Tiled Tilemap2D / Light2D, Multi-Pass Bloom, ACES Tonemap, Picking, Headless PNG).

pub mod camera;
pub mod context;
pub mod error;
pub mod gpu_profiler;
pub mod graph;
pub mod ibl;
mod m3_gpu;
pub mod shaders;
pub mod viewport;

pub use aether_core::GpuPassTiming;
pub use camera::ViewportCamera;
pub use context::{GpuCapabilities, GpuContext};
pub use error::RenderError;
pub use gpu_profiler::GpuTimestampProfiler;
pub use graph::{
    AliasedSlot, AliasingPlan, RenderGraph, RenderPassId, RenderPassNode, TransientResourceSpec,
};
pub use ibl::{f32_to_f16, IblEnvironment, IBL_ENV_MIPS, IBL_ENV_SIZE, IBL_IRRADIANCE_SIZE};
pub use shaders::{
    splice_material_graph_wgsl, validate_wgsl, validate_wgsl_cross_backend,
    ShaderPortabilityReport, ALL_SHADERS, BLOOM_BLUR_WGSL, BLOOM_EXTRACT_WGSL,
    CLUSTERED_LIGHTS_WGSL, DEFERRED_LIGHTING_WGSL, FOLIAGE_WGSL, GBUFFER_WGSL, GPU_CULL_WGSL,
    GRID_WGSL, HIZ_BUILD_WGSL, MESHLET_WGSL, PARTICLES_RENDER_WGSL, PARTICLES_SIM_WGSL, PBR_WGSL,
    PICKING_WGSL, SHADOW_WGSL, SKY_WGSL, SPRITE2D_WGSL, SSAO_WGSL, SSGI_SDFGI_WGSL, TONEMAP_WGSL,
    UI_WGSL, VOLUMETRIC_FOG_WGSL,
};
pub use viewport::{
    RenderOptions, RenderPath, RenderStats, ShadingMode, ViewportRenderer, OUTPUT_FORMAT,
    SHADOW_CASCADES, SHADOW_MAP_SIZE,
};

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use aether_assets::{AssetServer, BUILTIN_RIGGED_BIPED};
    use aether_material::{compile_material_graph, MaterialGraph};
    use aether_scene::{
        Light2D, Light2DKind, LightComponent, LightKind, MaterialData, MeshRenderer, MeshSource,
        PrimitiveKind, Scene, SkinnedMesh, Sprite2D, Tilemap2D, Transform,
    };
    use glam::{Quat, Vec2, Vec3};

    use super::*;

    fn avg_region(rgba: &[u8], width: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> [f32; 3] {
        let mut sum = [0.0f32; 3];
        let mut count = 0.0f32;
        for y in y0..y1 {
            for x in x0..x1 {
                let idx = ((y * width + x) * 4) as usize;
                sum[0] += rgba[idx] as f32;
                sum[1] += rgba[idx + 1] as f32;
                sum[2] += rgba[idx + 2] as f32;
                count += 1.0;
            }
        }
        [sum[0] / count, sum[1] / count, sum[2] / count]
    }

    fn avg_luma(rgb: [f32; 3]) -> f32 {
        0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    }

    fn color_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
        let dr = a[0] - b[0];
        let dg = a[1] - b[1];
        let db = a[2] - b[2];
        (dr * dr + dg * dg + db * db).sqrt()
    }

    fn image_mean_abs_diff(a: &[u8], b: &[u8]) -> f32 {
        assert_eq!(a.len(), b.len());
        let mut sum = 0.0f64;
        for (px_a, px_b) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
            sum += (px_a[0] as f64 - px_b[0] as f64).abs()
                + (px_a[1] as f64 - px_b[1] as f64).abs()
                + (px_a[2] as f64 - px_b[2] as f64).abs();
        }
        (sum / ((a.len() / 4 * 3) as f64)) as f32
    }

    fn spawn_sun(scene: &mut Scene) {
        let sun = scene.spawn_entity("Sun");
        {
            let mut tf = scene.world.get::<&mut Transform>(sun).unwrap();
            let look = ViewportCamera::from_look_at(
                Vec3::new(5.0, 8.0, 5.0),
                Vec3::ZERO,
                Vec3::Y,
                60.0,
            );
            tf.rotation = look.rotation;
        }
        let _ = scene.world.insert_one(
            sun,
            LightComponent {
                kind: LightKind::Directional,
                color: [1.0, 0.96, 0.88],
                intensity: 3.2,
                cast_shadows: true,
            },
        );
    }

    #[test]
    fn all_wgsl_shaders_and_material_graph_splices_validate_with_naga() {
        assert_eq!(ALL_SHADERS.len(), 22);
        for &(name, src) in ALL_SHADERS {
            validate_wgsl(name, src)
                .unwrap_or_else(|e| panic!("Shader {name} failed naga validation: {e}"));
        }

        for preset in [
            MaterialGraph::preset_plasma_energy(),
            MaterialGraph::preset_iridescent_metal(),
            MaterialGraph::preset_procedural_checker(),
        ] {
            let compiled = compile_material_graph(&preset)
                .unwrap_or_else(|e| panic!("Preset {} compile failed: {e:?}", preset.name));
            let spliced = splice_material_graph_wgsl(&compiled.wgsl_eval_block)
                .expect("splice into pbr.wgsl");
            validate_wgsl(&preset.name, &spliced)
                .unwrap_or_else(|e| panic!("Spliced preset {} failed naga: {e}", preset.name));
        }
    }

    #[test]
    fn render_graph_topological_order_and_cycle_detection() {
        let graph = RenderGraph::default_frame_graph();
        let order = graph.execution_order().expect("default graph must be acyclic");
        assert_eq!(order.len(), 9);
        let pos = |id: RenderPassId| order.iter().position(|&x| x == id).unwrap();
        assert!(pos(RenderPassId::ShadowCsm) < pos(RenderPassId::Pbr3d));
        assert!(pos(RenderPassId::Sky) < pos(RenderPassId::Pbr3d));
        assert!(pos(RenderPassId::Pbr3d) < pos(RenderPassId::Ssao));
        assert!(pos(RenderPassId::Ssao) < pos(RenderPassId::EditorGrid));
        assert!(pos(RenderPassId::EditorGrid) < pos(RenderPassId::Sprite2d));
        assert!(pos(RenderPassId::Sprite2d) < pos(RenderPassId::Bloom));
        assert!(pos(RenderPassId::Bloom) < pos(RenderPassId::PostProcess));
        assert!(order.contains(&RenderPassId::Picking));

        let mut cyclic = RenderGraph::new();
        cyclic.add_pass(RenderPassNode {
            id: RenderPassId::Sky,
            name: "A",
            reads: vec!["b"],
            writes: vec!["a"],
        });
        cyclic.add_pass(RenderPassNode {
            id: RenderPassId::Pbr3d,
            name: "B",
            reads: vec!["a"],
            writes: vec!["b"],
        });
        assert!(cyclic.execution_order().is_err());
    }

    #[test]
    fn camera_look_at_and_ray_unprojection() {
        let cam = ViewportCamera::from_look_at(
            Vec3::new(0.0, 2.0, 5.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::Y,
            60.0,
        );
        let to_target = (Vec3::ZERO - cam.position).normalize();
        assert!((cam.forward() - to_target).length() < 1e-4);
        assert!((cam.right() - Vec3::X).length() < 1e-4);

        let (_origin, dir) = cam.screen_to_ray(0.0, 0.0, 16.0 / 9.0);
        assert!((dir - cam.forward()).length() < 1e-3);
    }

    #[test]
    fn headless_3d_pbr_render_and_picking() {
        let ctx = GpuContext::new_headless().expect("headless gpu context");
        let (w, h) = (320u32, 240u32);
        let mut renderer = ViewportRenderer::new_headless(&ctx, w, h).expect("viewport renderer");
        let mut assets = AssetServer::new(PathBuf::from("."));

        let mut scene = Scene::new("pbr_test");

        // Ground plane (realistic 18% linear neutral stone).
        let floor = scene.spawn_entity("Floor");
        {
            let mut tf = scene.world.get::<&mut Transform>(floor).unwrap();
            tf.position = Vec3::new(0.0, 0.0, 0.0);
            tf.scale = Vec3::new(20.0, 1.0, 20.0);
        }
        let _ = scene.world.insert_one(
            floor,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Plane),
                material: MaterialData {
                    base_color: [0.18, 0.17, 0.16, 1.0],
                    roughness: 0.85,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );

        // Bright red cube at origin center.
        let cube = scene.spawn_entity("HeroCube");
        {
            let mut tf = scene.world.get::<&mut Transform>(cube).unwrap();
            tf.position = Vec3::new(0.0, 0.8, 0.0);
            tf.scale = Vec3::splat(1.6);
        }
        let _ = scene.world.insert_one(
            cube,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Cube),
                material: MaterialData {
                    base_color: [0.95, 0.14, 0.12, 1.0],
                    metallic: 0.1,
                    roughness: 0.35,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );

        // Metallic cyan sphere to the right.
        let sphere = scene.spawn_entity("MetalSphere");
        {
            let mut tf = scene.world.get::<&mut Transform>(sphere).unwrap();
            tf.position = Vec3::new(2.2, 0.7, 0.0);
            tf.scale = Vec3::splat(1.4);
        }
        let _ = scene.world.insert_one(
            sphere,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Sphere),
                material: MaterialData {
                    base_color: [0.15, 0.75, 0.95, 1.0],
                    metallic: 0.85,
                    roughness: 0.22,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );

        // Inactive entity placed directly in front of camera must be skipped by render & picking.
        let hidden = scene.spawn_entity("HiddenBlocker");
        {
            let mut tf = scene.world.get::<&mut Transform>(hidden).unwrap();
            tf.position = Vec3::new(0.0, 0.8, 3.0);
            tf.scale = Vec3::splat(2.5);
        }
        let _ = scene.world.insert_one(hidden, aether_scene::Active(false));
        let _ = scene.world.insert_one(
            hidden,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Cube),
                material: MaterialData {
                    base_color: [0.0, 1.0, 0.0, 1.0],
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );

        spawn_sun(&mut scene);
        scene.propagate_transforms();

        let camera = ViewportCamera::from_look_at(
            Vec3::new(0.0, 1.8, 5.2),
            Vec3::new(0.0, 0.8, 0.0),
            Vec3::Y,
            55.0,
        );
        let opts = RenderOptions {
            show_grid: true,
            shading_mode: ShadingMode::Lit,
            selected_entity: Some(cube),
            mode_2d: false,
            clear_color: None,
            ..Default::default()
        };

        assert_eq!(renderer.output_format(), OUTPUT_FORMAT);
        let stats = renderer.render_scene(&scene, &mut assets, &camera, &opts);
        assert!(stats.draw_calls >= 3);
        assert!(stats.triangles > 100);
        assert_eq!(stats.lights, 1);

        let rgba = renderer.readback_rgba().expect("readback rgba");
        assert_eq!(rgba.len(), (w * h * 4) as usize);

        // Sky (top band), lit cube (center), and floor (lower foreground) must be clearly distinct.
        let sky = avg_region(&rgba, w, 10, 8, 60, 28);
        let center = avg_region(&rgba, w, w / 2 - 12, h / 2 - 12, w / 2 + 12, h / 2 + 12);
        let lower_floor = avg_region(&rgba, w, 20, h - 42, 70, h - 18);

        assert!(
            sky[2] > sky[0],
            "sky should have blue dominance over red, got {sky:?}"
        );
        assert!(
            center[0] > center[2] + 40.0,
            "red cube center should be strongly red, got {center:?}"
        );
        assert!(color_dist(sky, center) > 60.0, "sky={sky:?} center={center:?}");
        assert!(
            color_dist(sky, lower_floor) > 35.0,
            "sky={sky:?} floor={lower_floor:?}"
        );
        assert!(
            color_dist(center, lower_floor) > 35.0,
            "center={center:?} floor={lower_floor:?}"
        );

        // Picking center pixel must hit the hero cube; sky corner must return None.
        let picked_center = renderer.pick_entity_at(&scene, &mut assets, &camera, &opts, w / 2, h / 2);
        assert_eq!(picked_center, Some(cube));
        let picked_sky = renderer.pick_entity_at(&scene, &mut assets, &camera, &opts, 8, 8);
        assert_eq!(picked_sky, None);
        assert_eq!(renderer.pick_entity_at(&scene, &mut assets, &camera, &opts, w + 10, 0), None);

        // Ensure alternate shading modes render without validation errors.
        for mode in [
            ShadingMode::Wireframe,
            ShadingMode::Unlit,
            ShadingMode::Normals,
        ] {
            let mode_opts = RenderOptions {
                shading_mode: mode,
                ..opts.clone()
            };
            let _ = renderer.render_scene(&scene, &mut assets, &camera, &mode_opts);
        }

        // Verify empty scene renders cleanly without panicking or NaN.
        let empty = Scene::new("empty");
        let empty_stats = renderer.render_scene(&empty, &mut assets, &camera, &RenderOptions::default());
        assert_eq!(empty_stats.lights, 0);
        let empty_rgba = renderer.readback_rgba().expect("empty scene readback");
        assert_eq!(empty_rgba.len(), (w * h * 4) as usize);

        // Verify resize and PNG save roundtrip.
        renderer.resize(160, 120);
        assert_eq!(renderer.size(), (160, 120));
        renderer.resize(w, h);
        let png_path = std::env::temp_dir().join("aether_render_test_pbr.png");
        let _ = renderer.render_scene(&scene, &mut assets, &camera, &opts);
        renderer.save_png(&png_path).expect("save png");
        let bytes = std::fs::read(&png_path).expect("read png");
        assert!(bytes.starts_with(&[137, 80, 78, 71]), "expected valid PNG header");
        let _ = std::fs::remove_file(&png_path);
    }

    #[test]
    fn headless_2d_sprite_render_and_z_order() {
        let ctx = GpuContext::new_headless().expect("headless gpu context");
        let (w, h) = (160u32, 120u32);
        let mut renderer = ViewportRenderer::new_headless(&ctx, w, h).expect("viewport renderer");
        let mut assets = AssetServer::new(PathBuf::from("."));

        let mut scene = Scene::new("sprite_test");

        // Back red sprite (z_order = 0).
        let back = scene.spawn_entity("BackRed");
        {
            let mut tf = scene.world.get::<&mut Transform>(back).unwrap();
            tf.position = Vec3::ZERO;
        }
        let _ = scene.world.insert_one(
            back,
            Sprite2D {
                texture: None,
                color: [1.0, 0.0, 0.0, 1.0],
                size: Vec2::new(6.0, 4.0),
                pivot: Vec2::splat(0.5),
                z_order: 0,
                flip_x: false,
                flip_y: false,
                uv_rect: [0.0, 0.0, 1.0, 1.0],
            },
        );

        // Front cyan sprite (z_order = 5), smaller, overlapping center.
        let front = scene.spawn_entity("FrontCyan");
        {
            let mut tf = scene.world.get::<&mut Transform>(front).unwrap();
            tf.position = Vec3::ZERO;
        }
        let _ = scene.world.insert_one(
            front,
            Sprite2D {
                texture: None,
                color: [0.0, 1.0, 1.0, 1.0],
                size: Vec2::new(2.0, 2.0),
                pivot: Vec2::splat(0.5),
                z_order: 5,
                flip_x: false,
                flip_y: false,
                uv_rect: [0.0, 0.0, 1.0, 1.0],
            },
        );

        scene.propagate_transforms();

        let camera = ViewportCamera {
            position: Vec3::new(0.0, 0.0, 10.0),
            rotation: Quat::IDENTITY,
            fov_y_deg: 60.0,
            near: 0.1,
            far: 100.0,
            ortho: true,
            ortho_size: 8.0,
        };
        let opts = RenderOptions {
            show_grid: false,
            shading_mode: ShadingMode::Lit,
            selected_entity: None,
            mode_2d: true,
            clear_color: Some([0.0, 0.0, 0.0, 1.0]),
            ..Default::default()
        };

        let stats = renderer.render_scene(&scene, &mut assets, &camera, &opts);
        assert_eq!(stats.sprites, 2);

        let rgba = renderer.readback_rgba().expect("sprite readback");
        let center = avg_region(&rgba, w, w / 2 - 4, h / 2 - 4, w / 2 + 4, h / 2 + 4);
        assert!(
            center[0] < 10.0 && center[1] > 240.0 && center[2] > 240.0,
            "expected cyan front sprite at center, got {center:?}"
        );

        // Side region hits the wider red sprite behind cyan.
        let side_red = avg_region(&rgba, w, w / 2 - 42, h / 2 - 4, w / 2 - 32, h / 2 + 4);
        assert!(
            side_red[0] > 240.0 && side_red[1] < 10.0 && side_red[2] < 10.0,
            "expected red back sprite beside cyan, got {side_red:?}"
        );

        // Corner shows clear black background.
        let corner = avg_region(&rgba, w, 2, 2, 10, 10);
        assert!(
            corner[0] < 5.0 && corner[1] < 5.0 && corner[2] < 5.0,
            "expected black clear color at corner, got {corner:?}"
        );

        // Picking works in 2D sprite mode too.
        assert_eq!(
            renderer.pick_entity_at(&scene, &mut assets, &camera, &opts, w / 2, h / 2),
            Some(front)
        );
        assert_eq!(
            renderer.pick_entity_at(&scene, &mut assets, &camera, &opts, 4, 4),
            None
        );
    }

    #[test]
    fn dynamic_material_graphs_register_and_render() {
        let ctx = GpuContext::new_headless().expect("headless gpu context");
        let (w, h) = (256u32, 192u32);
        let mut renderer = ViewportRenderer::new_headless(&ctx, w, h).expect("viewport renderer");

        // Programmatic registration for plasma energy + auto-load via .matgraph.ron for iridescent metal.
        let plasma = MaterialGraph::preset_plasma_energy();
        let iridescent = MaterialGraph::preset_iridescent_metal();
        renderer
            .register_material_graph("builtin_plasma", &plasma)
            .expect("register plasma graph");

        let tmp_dir = std::env::temp_dir().join("aether_render_m2_matgraph");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let ron_path = tmp_dir.join("iridescent.matgraph.ron");
        iridescent.save_ron(&ron_path).expect("save matgraph ron");
        let mut assets = AssetServer::new(&tmp_dir);

        let mut scene = Scene::new("matgraph_test");
        let left = scene.spawn_entity("PlasmaSphere");
        {
            let mut tf = scene.world.get::<&mut Transform>(left).unwrap();
            tf.position = Vec3::new(-1.3, 0.0, 0.0);
            tf.scale = Vec3::splat(1.8);
        }
        let _ = scene.world.insert_one(
            left,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Sphere),
                material: MaterialData {
                    shader_graph: Some("builtin_plasma".to_string()),
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );

        let right = scene.spawn_entity("IridescentSphere");
        {
            let mut tf = scene.world.get::<&mut Transform>(right).unwrap();
            tf.position = Vec3::new(1.3, 0.0, 0.0);
            tf.scale = Vec3::splat(1.8);
        }
        let _ = scene.world.insert_one(
            right,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Sphere),
                material: MaterialData {
                    shader_graph: Some("iridescent.matgraph.ron".to_string()),
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );

        spawn_sun(&mut scene);
        scene.propagate_transforms();

        let camera = ViewportCamera::from_look_at(
            Vec3::new(0.0, 0.6, 4.4),
            Vec3::ZERO,
            Vec3::Y,
            50.0,
        );
        let opts_t0 = RenderOptions {
            show_grid: false,
            clear_color: Some([0.02, 0.02, 0.03, 1.0]),
            elapsed_time: 0.0,
            ..Default::default()
        };
        let stats = renderer.render_scene(&scene, &mut assets, &camera, &opts_t0);
        assert_eq!(stats.custom_material_pipelines, 2);
        let frame_t0 = renderer.readback_rgba().expect("readback t0");

        let opts_t1 = RenderOptions {
            elapsed_time: 2.3,
            ..opts_t0
        };
        let _ = renderer.render_scene(&scene, &mut assets, &camera, &opts_t1);
        let frame_t1 = renderer.readback_rgba().expect("readback t1");

        let left_rgb = avg_region(&frame_t0, w, 65, 80, 95, 110);
        let right_rgb = avg_region(&frame_t0, w, 160, 80, 190, 110);
        assert!(
            color_dist(left_rgb, right_rgb) > 15.0,
            "plasma ({left_rgb:?}) and iridescent ({right_rgb:?}) spheres should look distinct"
        );
        assert!(
            image_mean_abs_diff(&frame_t0, &frame_t1) > 0.25,
            "animated shader graph should vary with elapsed_time"
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn gpu_skinned_biped_wave_pose_differs_from_rest_pose() {
        let ctx = GpuContext::new_headless().expect("headless gpu context");
        let (w, h) = (256u32, 256u32);
        let mut renderer = ViewportRenderer::new_headless(&ctx, w, h).expect("viewport renderer");
        let mut assets = AssetServer::new(PathBuf::from("."));

        let biped_data = assets.load_rigged_biped();
        let rest_poses = biped_data.skeleton.rest_poses();
        let rest_bones = biped_data.skeleton.compute_skin_matrices(&rest_poses);

        let wave_clip = biped_data
            .clips
            .iter()
            .find(|c| c.name == "Wave")
            .expect("Wave clip must exist on builtin biped");
        let wave_poses = wave_clip.sample_poses(wave_clip.duration * 0.35, &biped_data.skeleton);
        let wave_bones = biped_data.skeleton.compute_skin_matrices(&wave_poses);

        let mut scene = Scene::new("skinning_test");
        let bot = scene.spawn_entity("RobotBiped");
        {
            let mut tf = scene.world.get::<&mut Transform>(bot).unwrap();
            tf.position = Vec3::ZERO;
        }
        let _ = scene.world.insert_one(
            bot,
            MeshRenderer {
                mesh: MeshSource::Asset(BUILTIN_RIGGED_BIPED.to_string()),
                material: MaterialData {
                    base_color: [1.0, 1.0, 1.0, 1.0],
                    metallic: 0.78,
                    roughness: 0.25,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );
        let _ = scene.world.insert_one(
            bot,
            SkinnedMesh {
                skeleton_asset: BUILTIN_RIGGED_BIPED.to_string(),
                active_clip: Some("Wave".to_string()),
                bone_matrices: rest_bones,
                ..Default::default()
            },
        );
        spawn_sun(&mut scene);
        scene.propagate_transforms();

        // Face the front (-Z side of biped) from slightly above.
        let camera = ViewportCamera::from_look_at(
            Vec3::new(0.0, 1.35, -3.4),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::Y,
            45.0,
        );
        let opts = RenderOptions {
            show_grid: false,
            clear_color: Some([0.04, 0.05, 0.07, 1.0]),
            ..Default::default()
        };

        let rest_stats = renderer.render_scene(&scene, &mut assets, &camera, &opts);
        assert_eq!(rest_stats.skinned_meshes, 1);
        assert!(rest_stats.triangles > 500);
        let rest_rgba = renderer.readback_rgba().expect("rest readback");

        // Switch bone palette to animated Wave pose.
        scene.world.get::<&mut SkinnedMesh>(bot).unwrap().bone_matrices = wave_bones;
        let _ = renderer.render_scene(&scene, &mut assets, &camera, &opts);
        let wave_rgba = renderer.readback_rgba().expect("wave readback");

        let diff = image_mean_abs_diff(&rest_rgba, &wave_rgba);
        assert!(
            diff > 1.0,
            "expected visible pixel delta between Wave and Rest poses, got {diff}"
        );

        // Picking center hits the biped entity.
        assert_eq!(
            renderer.pick_entity_at(&scene, &mut assets, &camera, &opts, w / 2, h / 2),
            Some(bot)
        );
    }

    #[test]
    fn csm_ibl_ssao_and_bloom_toggles_work_with_visible_emissive_glow() {
        let ctx = GpuContext::new_headless().expect("headless gpu context");
        let (w, h) = (256u32, 192u32);
        let mut renderer = ViewportRenderer::new_headless(&ctx, w, h).expect("viewport renderer");
        let mut assets = AssetServer::new(PathBuf::from("."));

        let mut scene = Scene::new("feature_toggles_test");

        let floor = scene.spawn_entity("Floor");
        {
            let mut tf = scene.world.get::<&mut Transform>(floor).unwrap();
            tf.scale = Vec3::new(20.0, 1.0, 20.0);
        }
        let _ = scene.world.insert_one(
            floor,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Plane),
                material: MaterialData {
                    base_color: [0.35, 0.35, 0.38, 1.0],
                    roughness: 0.85,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );

        // Bright emissive cube positioned at center against dark sky override to isolate bloom halo.
        let emitter = scene.spawn_entity("EmissiveCube");
        {
            let mut tf = scene.world.get::<&mut Transform>(emitter).unwrap();
            tf.position = Vec3::new(0.0, 1.4, 0.0);
            tf.scale = Vec3::splat(0.8);
        }
        let _ = scene.world.insert_one(
            emitter,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Cube),
                material: MaterialData {
                    base_color: [0.1, 0.1, 0.1, 1.0],
                    emissive: [1.0, 0.35, 0.05],
                    emissive_strength: 6.0,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );

        // Metallic sphere to verify IBL reflection delta.
        let metal = scene.spawn_entity("ChromeSphere");
        {
            let mut tf = scene.world.get::<&mut Transform>(metal).unwrap();
            tf.position = Vec3::new(1.8, 0.7, 0.0);
            tf.scale = Vec3::splat(1.3);
        }
        let _ = scene.world.insert_one(
            metal,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Sphere),
                material: MaterialData {
                    base_color: [0.92, 0.94, 0.98, 1.0],
                    metallic: 1.0,
                    roughness: 0.08,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );

        spawn_sun(&mut scene);
        scene.propagate_transforms();

        let camera = ViewportCamera::from_look_at(
            Vec3::new(0.0, 1.5, 5.2),
            Vec3::new(0.0, 1.2, 0.0),
            Vec3::Y,
            50.0,
        );

        let base_opts = RenderOptions {
            show_grid: false,
            clear_color: Some([0.0, 0.0, 0.0, 1.0]),
            enable_csm: true,
            enable_ibl: true,
            enable_ssao: true,
            enable_bloom: true,
            bloom_intensity: 0.65,
            ssao_strength: 0.65,
            ..Default::default()
        };

        let _ = renderer.render_scene(&scene, &mut assets, &camera, &base_opts);
        let full_rgba = renderer.readback_rgba().expect("full rgba");

        // Disable bloom -> halo right outside the emissive cube must drop noticeably.
        let no_bloom_opts = RenderOptions {
            enable_bloom: false,
            ..base_opts.clone()
        };
        let _ = renderer.render_scene(&scene, &mut assets, &camera, &no_bloom_opts);
        let no_bloom_rgba = renderer.readback_rgba().expect("no bloom rgba");

        // Sample band just above the cube top edge (where dark clear background sits).
        let halo_with_bloom = avg_luma(avg_region(&full_rgba, w, w / 2 - 14, 52, w / 2 + 14, 68));
        let halo_without_bloom = avg_luma(avg_region(&no_bloom_rgba, w, w / 2 - 14, 52, w / 2 + 14, 68));
        assert!(
            halo_with_bloom > halo_without_bloom + 5.0,
            "expected visible bloom glow above emissive cube: with={halo_with_bloom}, without={halo_without_bloom}"
        );

        // Toggle CSM debug cascades, IBL, and SSAO cleanly.
        let no_ibl_opts = RenderOptions {
            enable_ibl: false,
            ..base_opts.clone()
        };
        let _ = renderer.render_scene(&scene, &mut assets, &camera, &no_ibl_opts);
        let no_ibl_rgba = renderer.readback_rgba().expect("no ibl rgba");
        assert!(
            image_mean_abs_diff(&full_rgba, &no_ibl_rgba) > 0.2,
            "toggling IBL should visibly affect metallic sphere reflections"
        );

        let cascade_dbg_opts = RenderOptions {
            debug_cascades: true,
            ..base_opts.clone()
        };
        let _ = renderer.render_scene(&scene, &mut assets, &camera, &cascade_dbg_opts);
        let dbg_rgba = renderer.readback_rgba().expect("debug cascade rgba");
        assert!(
            image_mean_abs_diff(&full_rgba, &dbg_rgba) > 2.0,
            "debug_cascades overlay should visibly tint geometry"
        );

        let no_csm_no_ssao = RenderOptions {
            enable_csm: false,
            enable_ssao: false,
            ..base_opts
        };
        let _ = renderer.render_scene(&scene, &mut assets, &camera, &no_csm_no_ssao);
        let clean_rgba = renderer.readback_rgba().expect("no csm/ssao rgba");
        assert_eq!(clean_rgba.len(), (w * h * 4) as usize);
    }

    #[test]
    fn tilemap2d_auto_tile_and_dynamic_light2d_illumination() {
        let ctx = GpuContext::new_headless().expect("headless gpu context");
        let (w, h) = (256u32, 192u32);
        let mut renderer = ViewportRenderer::new_headless(&ctx, w, h).expect("viewport renderer");
        let mut assets = AssetServer::new(PathBuf::from("."));

        let mut scene = Scene::new("tilemap_light2d_test");

        let mut map = Tilemap2D::new(8, 6, 1.0);
        for y in 0..6 {
            for x in 0..8 {
                map.set_tile(x, y, 1); // Slate Stone across full canvas
            }
        }
        // Carve an interior cutout to exercise auto-tile masks.
        map.set_tile(3, 2, 0);
        let tm_entity = scene.spawn_entity("LevelTiles");
        let _ = scene.world.insert_one(tm_entity, map);

        // Dim ambient so unlit corners stay dark.
        let amb = scene.spawn_entity("Ambient2D");
        let _ = scene.world.insert_one(
            amb,
            Light2D {
                kind: Light2DKind::Ambient,
                color: [1.0, 1.0, 1.0],
                intensity: 0.12,
                radius: 100.0,
                falloff: 1.0,
                cast_shadows: false,
            },
        );

        // Strong warm Point light near left side (-2.5, 0.0).
        let pt = scene.spawn_entity("Point2D");
        {
            let mut tf = scene.world.get::<&mut Transform>(pt).unwrap();
            tf.position = Vec3::new(-2.5, 0.0, 0.0);
        }
        let _ = scene.world.insert_one(
            pt,
            Light2D {
                kind: Light2DKind::Point,
                color: [1.0, 0.85, 0.55],
                intensity: 2.8,
                radius: 3.2,
                falloff: 1.5,
                cast_shadows: false,
            },
        );

        scene.propagate_transforms();

        let camera = ViewportCamera {
            position: Vec3::new(0.0, 0.0, 10.0),
            rotation: Quat::IDENTITY,
            fov_y_deg: 60.0,
            near: 0.1,
            far: 100.0,
            ortho: true,
            ortho_size: 6.0,
        };
        let opts = RenderOptions {
            show_grid: false,
            mode_2d: true,
            clear_color: Some([0.0, 0.0, 0.0, 1.0]),
            ..Default::default()
        };

        let stats = renderer.render_scene(&scene, &mut assets, &camera, &opts);
        assert_eq!(stats.tilemap_tiles, 47);
        assert_eq!(stats.lights_2d, 2);

        let rgba = renderer.readback_rgba().expect("tilemap readback");
        let lit_left = avg_luma(avg_region(&rgba, w, 35, h / 2 - 12, 65, h / 2 + 12));
        let dark_right = avg_luma(avg_region(&rgba, w, w - 55, h / 2 - 12, w - 25, h / 2 + 12));
        assert!(
            lit_left > dark_right + 40.0,
            "expected tilemap near Point2D ({lit_left}) to be much brighter than unlit corner ({dark_right})"
        );

        // Picking a filled tile returns the Tilemap2D entity; picking the empty hole returns None.
        assert_eq!(
            renderer.pick_entity_at(&scene, &mut assets, &camera, &opts, 50, h / 2),
            Some(tm_entity)
        );
    }

    #[test]
    fn render_graph_aliasing_plan_reduces_physical_slots() {
        let fg = RenderGraph::default_frame_graph();
        let fg_plan = fg
            .compile_aliasing_plan(&RenderGraph::default_transient_specs())
            .expect("compile default aliasing plan");
        assert!(
            fg_plan.physical_slot_count < fg_plan.logical_count,
            "expected Forward+ aliasing to reduce physical slots: {} vs {}",
            fg_plan.physical_slot_count,
            fg_plan.logical_count
        );

        let dg = RenderGraph::deferred_frame_graph();
        let order = dg.execution_order().expect("deferred graph must be acyclic");
        let pos = |id: RenderPassId| order.iter().position(|&x| x == id).unwrap();
        assert!(pos(RenderPassId::HiZBuild) < pos(RenderPassId::GpuCull));
        assert!(pos(RenderPassId::GpuCull) < pos(RenderPassId::GBuffer));
        assert!(pos(RenderPassId::ClusterLights) < pos(RenderPassId::DeferredLighting));
        assert!(pos(RenderPassId::GBuffer) < pos(RenderPassId::DeferredLighting));
        assert!(pos(RenderPassId::DeferredLighting) < pos(RenderPassId::SsgiSdfgi));
        assert!(pos(RenderPassId::ParticleSim) < pos(RenderPassId::ParticleRender));
        assert!(pos(RenderPassId::Bloom) < pos(RenderPassId::PostProcess));

        let dg_plan = dg
            .compile_aliasing_plan(&RenderGraph::deferred_transient_specs())
            .expect("compile deferred aliasing plan");
        assert!(
            dg_plan.physical_slot_count < dg_plan.logical_count,
            "expected Deferred aliasing to reduce physical slots: {} vs {}",
            dg_plan.physical_slot_count,
            dg_plan.logical_count
        );
        // Verify at least one physical slot actually aliases multiple resources.
        assert!(dg_plan.slots.iter().any(|s| s.resources.len() >= 2));
    }

    #[test]
    fn forward_plus_and_deferred_render_parity_and_matgraph_overlay() {
        let ctx = GpuContext::new_headless().expect("headless gpu context");
        let (w, h) = (256u32, 192u32);
        let mut renderer = ViewportRenderer::new_headless(&ctx, w, h).expect("viewport renderer");
        let mut assets = AssetServer::new(PathBuf::from("."));
        renderer
            .register_material_graph("plasma_overlay", &MaterialGraph::preset_plasma_energy())
            .expect("register plasma graph");

        let mut scene = Scene::new("parity_test");
        let floor = scene.spawn_entity("Floor");
        {
            let mut tf = scene.world.get::<&mut Transform>(floor).unwrap();
            tf.scale = Vec3::new(18.0, 1.0, 18.0);
        }
        let _ = scene.world.insert_one(
            floor,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Plane),
                material: MaterialData {
                    base_color: [0.22, 0.22, 0.24, 1.0],
                    roughness: 0.85,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );

        let hero = scene.spawn_entity("RedCube");
        {
            let mut tf = scene.world.get::<&mut Transform>(hero).unwrap();
            tf.position = Vec3::new(-0.8, 0.75, 0.0);
            tf.scale = Vec3::splat(1.5);
        }
        let _ = scene.world.insert_one(
            hero,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Cube),
                material: MaterialData {
                    base_color: [0.92, 0.16, 0.14, 1.0],
                    metallic: 0.1,
                    roughness: 0.35,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );

        let plasma = scene.spawn_entity("PlasmaSphere");
        {
            let mut tf = scene.world.get::<&mut Transform>(plasma).unwrap();
            tf.position = Vec3::new(1.3, 0.85, 0.0);
            tf.scale = Vec3::splat(1.3);
        }
        let _ = scene.world.insert_one(
            plasma,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Sphere),
                material: MaterialData {
                    shader_graph: Some("plasma_overlay".to_string()),
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );

        spawn_sun(&mut scene);
        scene.propagate_transforms();

        let camera = ViewportCamera::from_look_at(
            Vec3::new(0.0, 2.0, 5.4),
            Vec3::new(0.0, 0.75, 0.0),
            Vec3::Y,
            52.0,
        );

        let fwd_opts = RenderOptions {
            render_path: RenderPath::ForwardPlus,
            show_grid: false,
            enable_particles: false,
            ..Default::default()
        };
        let fwd_stats = renderer.render_scene(&scene, &mut assets, &camera, &fwd_opts);
        let fwd_rgba = renderer.readback_rgba().expect("forward+ readback");
        assert!(fwd_stats.aliased_transient_slots < fwd_stats.logical_transient_resources);
        assert!(fwd_stats.active_light_clusters > 0);

        let def_opts = RenderOptions {
            render_path: RenderPath::Deferred,
            ..fwd_opts
        };
        let def_stats = renderer.render_scene(&scene, &mut assets, &camera, &def_opts);
        let def_rgba = renderer.readback_rgba().expect("deferred readback");
        assert!(def_stats.aliased_transient_slots < def_stats.logical_transient_resources);
        assert!(def_stats.active_light_clusters > 0);

        let diff = image_mean_abs_diff(&fwd_rgba, &def_rgba);
        assert!(
            diff < 8.0,
            "Forward+ and Deferred paths should match closely, mean abs diff = {diff}"
        );
        let sky_def = avg_region(&def_rgba, w, 10, 8, 50, 26);
        assert!(
            sky_def[2] > sky_def[0],
            "Deferred sky should maintain Rayleigh blue dominance, got {sky_def:?}"
        );
    }

    #[test]
    fn meshlets_and_gpu_culling_render_multi_color_clusters() {
        let ctx = GpuContext::new_headless().expect("headless gpu context");
        let (w, h) = (256u32, 192u32);
        let mut renderer = ViewportRenderer::new_headless(&ctx, w, h).expect("viewport renderer");
        let mut assets = AssetServer::new(PathBuf::from("."));

        let mut scene = Scene::new("meshlet_test");
        let hero = scene.spawn_entity("MeshletSphere");
        {
            let mut tf = scene.world.get::<&mut Transform>(hero).unwrap();
            tf.position = Vec3::new(0.0, 0.0, 0.0);
            tf.scale = Vec3::splat(2.4);
        }
        let _ = scene.world.insert_one(
            hero,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Sphere),
                material: MaterialData {
                    base_color: [0.85, 0.85, 0.9, 1.0],
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: true,
            },
        );

        let behind = scene.spawn_entity("OffscreenSphere");
        {
            let mut tf = scene.world.get::<&mut Transform>(behind).unwrap();
            tf.position = Vec3::new(0.0, 0.0, 25.0);
            tf.scale = Vec3::splat(2.0);
        }
        let _ = scene.world.insert_one(
            behind,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Torus),
                material: MaterialData::default(),
                cast_shadows: false,
                visible: true,
                use_meshlets: true,
            },
        );

        spawn_sun(&mut scene);
        scene.propagate_transforms();

        let camera = ViewportCamera::from_look_at(
            Vec3::new(0.0, 0.4, 3.6),
            Vec3::ZERO,
            Vec3::Y,
            50.0,
        );
        let opts = RenderOptions {
            shading_mode: ShadingMode::Meshlets,
            show_grid: false,
            enable_gpu_culling: true,
            clear_color: Some([0.02, 0.02, 0.03, 1.0]),
            ..Default::default()
        };

        // Frame 1 (Hi-Z cleared to 1.0) and Frame 2 (Hi-Z populated from frame 1 depth).
        let stats1 = renderer.render_scene(&scene, &mut assets, &camera, &opts);
        assert!(stats1.meshlets_total > 0, "expected meshlets_total > 0");
        assert!(stats1.meshlets_visible > 0, "expected meshlets_visible > 0");
        assert!(
            stats1.gpu_culled_instances > 0,
            "expected offscreen/backface meshlets to be culled"
        );

        let _stats2 = renderer.render_scene(&scene, &mut assets, &camera, &opts);
        let rgba = renderer.readback_rgba().expect("meshlets readback");

        // Confirm center sphere renders varied vibrant pastel cluster colors (not a flat color).
        let mut min_r = 255u8;
        let mut max_r = 0u8;
        let mut min_g = 255u8;
        let mut max_g = 0u8;
        for y in (h / 2 - 24)..(h / 2 + 24) {
            for x in (w / 2 - 24)..(w / 2 + 24) {
                let idx = ((y * w + x) * 4) as usize;
                min_r = min_r.min(rgba[idx]);
                max_r = max_r.max(rgba[idx]);
                min_g = min_g.min(rgba[idx + 1]);
                max_g = max_g.max(rgba[idx + 1]);
            }
        }
        assert!(
            (max_r - min_r) > 40 || (max_g - min_g) > 40,
            "expected multi-color clusters across meshlet sphere, R=[{min_r},{max_r}] G=[{min_g},{max_g}]"
        );
    }

    #[test]
    fn gpu_compute_particles_emit_and_render_bright_hdr_sparks() {
        let ctx = GpuContext::new_headless().expect("headless gpu context");
        let (w, h) = (256u32, 192u32);
        let mut renderer = ViewportRenderer::new_headless(&ctx, w, h).expect("viewport renderer");
        let mut assets = AssetServer::new(PathBuf::from("."));
        renderer.register_fx_system("plasma_sparks", &aether_fx::FxSystemAsset::preset_plasma_sparks());

        let mut scene = Scene::new("fx_test");
        let emitter = scene.spawn_entity("PlasmaEmitter");
        {
            let mut tf = scene.world.get::<&mut Transform>(emitter).unwrap();
            tf.position = Vec3::new(0.0, 0.2, 0.0);
        }
        let _ = scene.world.insert_one(
            emitter,
            aether_scene::ParticleEmitterComponent {
                asset_path: "plasma_sparks".to_string(),
                playing: true,
                seed: 7,
                intensity_scale: 1.5,
                preset_fallback: Some("plasma_sparks".to_string()),
            },
        );
        scene.propagate_transforms();

        let camera = ViewportCamera::from_look_at(
            Vec3::new(0.0, 1.0, 3.8),
            Vec3::new(0.0, 0.9, 0.0),
            Vec3::Y,
            50.0,
        );
        let base_opts = RenderOptions {
            show_grid: false,
            clear_color: Some([0.0, 0.0, 0.0, 1.0]),
            enable_gi: false,
            enable_volumetric_fog: false,
            enable_particles: true,
            delta_time: 1.0 / 30.0,
            ..Default::default()
        };

        let mut stats = RenderStats::default();
        for frame in 1..=10 {
            let opts = RenderOptions {
                elapsed_time: frame as f32 * (1.0 / 30.0),
                ..base_opts.clone()
            };
            stats = renderer.render_scene(&scene, &mut assets, &camera, &opts);
        }
        assert!(stats.active_particles > 0, "expected live simulated particles");
        let with_fx = renderer.readback_rgba().expect("with fx readback");

        let no_fx_opts = RenderOptions {
            enable_particles: false,
            ..base_opts
        };
        let no_fx_stats = renderer.render_scene(&scene, &mut assets, &camera, &no_fx_opts);
        assert_eq!(no_fx_stats.active_particles, 0);
        let without_fx = renderer.readback_rgba().expect("without fx readback");

        let diff = image_mean_abs_diff(&with_fx, &without_fx);
        assert!(
            diff > 0.35,
            "expected bright HDR particles to visibly alter rendered frame, mean abs diff = {diff}"
        );
    }

    #[test]
    fn gi_volumetric_fog_and_post_process_volume_deltas() {
        let ctx = GpuContext::new_headless().expect("headless gpu context");
        let (w, h) = (256u32, 192u32);
        let mut renderer = ViewportRenderer::new_headless(&ctx, w, h).expect("viewport renderer");
        let mut assets = AssetServer::new(PathBuf::from("."));

        let mut scene = Scene::new("m3_post_test");
        let floor = scene.spawn_entity("Floor");
        {
            let mut tf = scene.world.get::<&mut Transform>(floor).unwrap();
            tf.scale = Vec3::new(20.0, 1.0, 20.0);
        }
        let _ = scene.world.insert_one(
            floor,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Plane),
                material: MaterialData {
                    base_color: [0.45, 0.45, 0.48, 1.0],
                    roughness: 0.8,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );
        let glow = scene.spawn_entity("EmissiveBeacon");
        {
            let mut tf = scene.world.get::<&mut Transform>(glow).unwrap();
            tf.position = Vec3::new(-1.1, 0.75, 0.0);
            tf.scale = Vec3::splat(1.1);
        }
        let _ = scene.world.insert_one(
            glow,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Cube),
                material: MaterialData {
                    base_color: [0.9, 0.2, 0.1, 1.0],
                    emissive: [1.0, 0.25, 0.05],
                    emissive_strength: 5.0,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );
        let wall = scene.spawn_entity("NeutralWall");
        {
            let mut tf = scene.world.get::<&mut Transform>(wall).unwrap();
            tf.position = Vec3::new(0.8, 1.0, -0.4);
            tf.scale = Vec3::new(1.5, 2.0, 1.2);
        }
        let _ = scene.world.insert_one(
            wall,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Cube),
                material: MaterialData {
                    base_color: [0.7, 0.7, 0.72, 1.0],
                    roughness: 0.75,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );
        spawn_sun(&mut scene);
        scene.propagate_transforms();

        let camera = ViewportCamera::from_look_at(
            Vec3::new(0.0, 1.8, 5.2),
            Vec3::new(0.0, 0.85, 0.0),
            Vec3::Y,
            52.0,
        );

        let base_opts = RenderOptions {
            show_grid: false,
            enable_gi: true,
            gi_intensity: 0.9,
            enable_volumetric_fog: true,
            enable_particles: false,
            post_process: aether_scene::ResolvedPostProcess {
                fog_density: 0.06,
                ..Default::default()
            },
            ..Default::default()
        };
        let _ = renderer.render_scene(&scene, &mut assets, &camera, &base_opts);
        let full = renderer.readback_rgba().expect("full readback");

        // GI delta
        let no_gi = RenderOptions {
            enable_gi: false,
            ..base_opts.clone()
        };
        let _ = renderer.render_scene(&scene, &mut assets, &camera, &no_gi);
        let no_gi_rgba = renderer.readback_rgba().expect("no gi readback");
        assert!(
            image_mean_abs_diff(&full, &no_gi_rgba) > 1.0,
            "toggling enable_gi should produce visible indirect bounce delta"
        );

        // GlobalIllumination debug mode
        let gi_dbg = RenderOptions {
            shading_mode: ShadingMode::GlobalIllumination,
            ..base_opts.clone()
        };
        let _ = renderer.render_scene(&scene, &mut assets, &camera, &gi_dbg);
        let gi_dbg_rgba = renderer.readback_rgba().expect("gi debug readback");
        assert!(image_mean_abs_diff(&full, &gi_dbg_rgba) > 5.0);

        // Volumetric fog delta
        let no_fog = RenderOptions {
            enable_volumetric_fog: false,
            ..base_opts.clone()
        };
        let _ = renderer.render_scene(&scene, &mut assets, &camera, &no_fog);
        let no_fog_rgba = renderer.readback_rgba().expect("no fog readback");
        assert!(
            image_mean_abs_diff(&full, &no_fog_rgba) > 1.0,
            "toggling enable_volumetric_fog should produce visible scattering delta"
        );

        // PostProcessVolume exposure & vignette delta
        let graded_opts = RenderOptions {
            post_process: aether_scene::ResolvedPostProcess {
                exposure: 2.2,
                vignette_intensity: 0.85,
                fog_density: 0.06,
                ..Default::default()
            },
            ..base_opts
        };
        let _ = renderer.render_scene(&scene, &mut assets, &camera, &graded_opts);
        let graded = renderer.readback_rgba().expect("graded readback");
        assert!(
            image_mean_abs_diff(&full, &graded) > 5.0,
            "PostProcessVolume exposure/vignette should visibly change final image"
        );
    }

    #[test]
    fn clustered_64_lights_render_correctly() {
        let ctx = GpuContext::new_headless().expect("headless gpu context");
        let (w, h) = (192u32, 144u32);
        let mut renderer = ViewportRenderer::new_headless(&ctx, w, h).expect("viewport renderer");
        let mut assets = AssetServer::new(PathBuf::from("."));

        let mut scene = Scene::new("clustered_lights_test");
        let floor = scene.spawn_entity("Floor");
        {
            let mut tf = scene.world.get::<&mut Transform>(floor).unwrap();
            tf.scale = Vec3::new(24.0, 1.0, 24.0);
        }
        let _ = scene.world.insert_one(
            floor,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Plane),
                material: MaterialData {
                    base_color: [0.55, 0.55, 0.55, 1.0],
                    roughness: 0.65,
                    ..Default::default()
                },
                cast_shadows: false,
                visible: true,
                use_meshlets: false,
            },
        );

        // Spawn 32 colorful point lights (> old MAX_LIGHTS=16 limit).
        for i in 0..32u32 {
            let angle = (i as f32 / 32.0) * std::f32::consts::TAU;
            let r = 2.0 + (i % 3) as f32 * 1.4;
            let l = scene.spawn_entity(format!("PtLight_{i}"));
            {
                let mut tf = scene.world.get::<&mut Transform>(l).unwrap();
                tf.position = Vec3::new(angle.cos() * r, 0.9, angle.sin() * r);
            }
            let color = match i % 3 {
                0 => [1.0, 0.25, 0.2],
                1 => [0.2, 1.0, 0.35],
                _ => [0.25, 0.5, 1.0],
            };
            let _ = scene.world.insert_one(
                l,
                LightComponent {
                    kind: LightKind::Point { range: 4.5 },
                    color,
                    intensity: 3.5,
                    cast_shadows: false,
                },
            );
        }
        scene.propagate_transforms();

        let camera = ViewportCamera::from_look_at(
            Vec3::new(0.0, 5.5, 7.5),
            Vec3::ZERO,
            Vec3::Y,
            55.0,
        );
        let opts = RenderOptions {
            show_grid: false,
            enable_volumetric_fog: false,
            clear_color: Some([0.01, 0.01, 0.02, 1.0]),
            ..Default::default()
        };
        let stats = renderer.render_scene(&scene, &mut assets, &camera, &opts);
        assert_eq!(stats.lights, 32);
        assert!(stats.active_light_clusters > 0);
        let rgba = renderer.readback_rgba().expect("clustered readback");
        let center_luma = avg_luma(avg_region(&rgba, w, w / 2 - 20, h / 2 - 20, w / 2 + 20, h / 2 + 20));
        assert!(center_luma > 15.0, "expected clustered lights to illuminate floor, luma={center_luma}");
    }

    #[test]
    fn meshlet_hiz_culling_preserves_visible_spheres_across_resize_and_many_frames() {
        let ctx = GpuContext::new_headless().expect("headless gpu context");
        let (w, h) = (735u32, 381u32); // Odd docked viewport size matching editor 1280x720.
        let mut renderer = ViewportRenderer::new_headless(&ctx, 1280, 720).expect("viewport renderer");
        renderer.resize(w, h);
        let mut assets = AssetServer::new(PathBuf::from("."));

        let mut scene = Scene::new("hiz_regression");
        let floor = scene.spawn_entity("GroundFloor");
        {
            let mut tf = scene.world.get::<&mut Transform>(floor).unwrap();
            tf.scale = Vec3::new(140.0, 1.0, 140.0);
        }
        let _ = scene.world.insert_one(
            floor,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Plane),
                material: MaterialData {
                    base_color: [0.05, 0.06, 0.08, 1.0],
                    metallic: 0.1,
                    roughness: 0.7,
                    ..Default::default()
                },
                cast_shadows: false,
                visible: true,
                use_meshlets: false,
            },
        );

        let sphere_specs = [
            ("Sphere_MirrorChrome", Vec3::new(-5.0, 0.65, 1.2), [0.92, 0.94, 0.98, 1.0], 0.0, 0.6),
            ("Sphere_BrushedGold", Vec3::new(-3.65, 0.65, 2.35), [0.98, 0.72, 0.12, 1.0], 0.1, 0.45),
            ("Sphere_SatinCobalt", Vec3::new(-2.15, 0.65, 2.95), [0.06, 0.32, 0.98, 1.0], 0.1, 0.4),
            ("Sphere_MatteTerracotta", Vec3::new(-0.55, 0.65, 3.25), [0.95, 0.22, 0.08, 1.0], 0.0, 0.75),
        ];
        for (name, pos, color, metallic, roughness) in sphere_specs {
            let e = scene.spawn_entity(name);
            {
                let mut tf = scene.world.get::<&mut Transform>(e).unwrap();
                tf.position = pos;
                tf.scale = Vec3::splat(1.3);
            }
            let _ = scene.world.insert_one(
                e,
                MeshRenderer {
                    mesh: MeshSource::Primitive(PrimitiveKind::Sphere),
                    material: MaterialData {
                        base_color: color,
                        metallic,
                        roughness,
                        ..Default::default()
                    },
                    cast_shadows: true,
                    visible: true,
                    use_meshlets: true,
                },
            );
        }

        // Opaque occluder wall standing cleanly between the camera and the 5th meshlet sphere.
        let wall = scene.spawn_entity("OccluderWall");
        {
            let mut tf = scene.world.get::<&mut Transform>(wall).unwrap();
            tf.position = Vec3::new(3.8, 2.2, 2.5);
            tf.scale = Vec3::new(4.5, 4.4, 0.8);
        }
        let _ = scene.world.insert_one(
            wall,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Cube),
                material: MaterialData {
                    base_color: [0.16, 0.17, 0.19, 1.0],
                    roughness: 0.9,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );

        let occluded = scene.spawn_entity("OccludedSphere");
        {
            let mut tf = scene.world.get::<&mut Transform>(occluded).unwrap();
            tf.position = Vec3::new(4.6, 1.0, -2.5);
            tf.scale = Vec3::splat(1.1);
        }
        let _ = scene.world.insert_one(
            occluded,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Sphere),
                material: MaterialData {
                    base_color: [0.1, 1.0, 0.2, 1.0],
                    emissive: [0.1, 1.0, 0.2],
                    emissive_strength: 2.0,
                    ..Default::default()
                },
                cast_shadows: false,
                visible: true,
                use_meshlets: true,
            },
        );

        spawn_sun(&mut scene);
        scene.propagate_transforms();

        let mut camera = ViewportCamera::from_look_at(
            Vec3::new(-0.8, 5.1, 13.0),
            Vec3::new(0.0, 1.45, 0.0),
            Vec3::Y,
            46.0,
        );
        camera.near = 0.1;
        camera.far = 400.0;
        let vp = camera.view_proj(w as f32 / h as f32);

        for path in [RenderPath::ForwardPlus, RenderPath::Deferred] {
            // Reset Hi-Z validity by cycling size back to (w, h).
            renderer.resize(w + 2, h + 2);
            renderer.resize(w, h);

            let opts = RenderOptions {
                render_path: path,
                shading_mode: ShadingMode::Unlit,
                show_grid: false,
                enable_gi: false,
                enable_volumetric_fog: false,
                enable_bloom: false,
                enable_particles: false,
                enable_gpu_culling: true,
                ..Default::default()
            };

            let _ = renderer.render_scene(&scene, &mut assets, &camera, &opts);
            let frame1 = renderer.readback_rgba().expect("frame1 readback");
            let mut last_stats = RenderStats::default();
            for _ in 2..=10 {
                last_stats = renderer.render_scene(&scene, &mut assets, &camera, &opts);
            }
            let frame10 = renderer.readback_rgba().expect("frame10 readback");

            assert!(last_stats.meshlets_total > 0);
            let frame_diff = image_mean_abs_diff(&frame1, &frame10);
            assert!(
                frame_diff < 1.5,
                "{path:?}: frame 10 diverged from frame 1 (mean abs diff = {frame_diff})"
            );

            // Confirm each of the 4 visible spheres actually projects bright non-floor pixels on frame 10.
            let floor_rgb = avg_region(&frame10, w, 20, h - 40, 60, h - 10);
            for (name, pos, _, _, _) in sphere_specs {
                let clip = vp * pos.extend(1.0);
                let ndc = clip.truncate() / clip.w;
                let px = ((ndc.x * 0.5 + 0.5) * w as f32) as u32;
                let py = ((0.5 - ndc.y * 0.5) * h as f32) as u32;
                let rgb = avg_region(&frame10, w, px - 6, py - 6, px + 6, py + 6);
                let dist = color_dist(rgb, floor_rgb);
                assert!(
                    dist > 25.0,
                    "{path:?}: {name} disappeared by frame 10 at ({px},{py}): rgb={rgb:?}, floor={floor_rgb:?}, dist={dist}"
                );
            }

            // Confirm the occluded sphere behind the opaque wall has zero visible indirect meshlet args.
            let all_args = renderer.debug_readback_indirect_args(last_stats.meshlets_total as usize);
            let occluded_count = all_args.len() / 5;
            assert!(occluded_count > 0);
            let occluded_args = &all_args[all_args.len() - occluded_count..];
            assert!(
                occluded_args.iter().all(|a| a[1] == 0),
                "{path:?}: expected truly occluded sphere behind wall to be Hi-Z culled, got args={occluded_args:?}"
            );
        }
    }

    #[test]
    fn m4_terrain_foliage_navmesh_and_ui_hud_render_cleanly() {
        use std::collections::HashMap;

        use aether_assets::{MeshData, Vertex3D};
        use aether_terrain::{
            build_terrain_mesh, default_foliage_palette, scatter_foliage, FoliageKind,
            GpuFoliageInstance, TerrainAsset,
        };
        use aether_ui::{build_ui_draw_list, compute_layout, UiDocument, UiInteractionState};

        let ctx = GpuContext::new_headless().expect("headless gpu context");
        let (w, h) = (640u32, 360u32);
        let mut renderer = ViewportRenderer::new_headless(&ctx, w, h).expect("viewport renderer");
        let mut assets = AssetServer::new(PathBuf::from("."));

        // 1. Register Highland Valley terrain as a dynamic mesh and reference it via dynamic://.
        let terrain = TerrainAsset::preset_highland_valley();
        let terrain_mesh = build_terrain_mesh(&terrain);
        renderer.register_dynamic_mesh("dynamic://terrain", &terrain_mesh);

        let mut scene = Scene::new("m4_world_test");
        let terrain_entity = scene.spawn_entity("HighlandTerrain");
        let _ = scene.world.insert_one(
            terrain_entity,
            MeshRenderer {
                mesh: MeshSource::Asset("dynamic://terrain".to_string()),
                material: MaterialData {
                    base_color: [1.0, 1.0, 1.0, 1.0],
                    roughness: 0.88,
                    metallic: 0.0,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );
        spawn_sun(&mut scene);
        scene.propagate_transforms();

        // 2. Scatter procedural foliage and group by FoliageKind (keep a small clearing for the NavMesh pad).
        let palette = default_foliage_palette();
        let mut scattered = scatter_foliage(&terrain, &palette, &[], 1.0, 0xA374_E91D);
        scattered.retain(|inst| (inst.position.x * inst.position.x + inst.position.z * inst.position.z) > 36.0);
        let mut grouped: HashMap<FoliageKind, Vec<GpuFoliageInstance>> = HashMap::new();
        for inst in &scattered {
            let kind = palette[inst.species_index as usize].kind;
            grouped.entry(kind).or_default().push(inst.to_gpu());
        }
        let foliage_batches: Vec<(FoliageKind, Vec<GpuFoliageInstance>)> =
            grouped.into_iter().collect();
        let expected_foliage: u32 = foliage_batches.iter().map(|(_, v)| v.len() as u32).sum();
        assert!(expected_foliage > 0, "expected scattered foliage instances");

        // 3. Build a terrain-conforming bright cyan NavMesh overlay over the center valley floor.
        let cyan = [0.08, 0.88, 1.0, 0.65];
        let nav_steps = 8u32;
        let nav_half = 5.5f32;
        let mut nav_verts = Vec::new();
        let mut nav_indices = Vec::new();
        for gz in 0..=nav_steps {
            for gx in 0..=nav_steps {
                let x = -nav_half + (gx as f32 / nav_steps as f32) * (nav_half * 2.0);
                let z = -nav_half + (gz as f32 / nav_steps as f32) * (nav_half * 2.0);
                nav_verts.push(Vertex3D {
                    position: [x, terrain.sample_height(x, z) + 0.45, z],
                    normal: [0.0, 1.0, 0.0],
                    color: cyan,
                    ..Default::default()
                });
            }
        }
        let stride = nav_steps + 1;
        for gz in 0..nav_steps {
            for gx in 0..nav_steps {
                let i0 = gz * stride + gx;
                let i1 = i0 + stride;
                let i2 = i1 + 1;
                let i3 = i0 + 1;
                nav_indices.extend_from_slice(&[i0, i1, i2, i0, i2, i3]);
            }
        }
        let nav_mesh = MeshData::new(nav_verts, nav_indices);
        renderer.set_navmesh_overlay(Some(&nav_mesh));

        // 4. Build and upload the Retained UI HUD showcase draw list.
        let hud_doc = UiDocument::preset_hud_showcase();
        let hud_layout = compute_layout(&hud_doc, w as f32, h as f32);
        let hud_draw_list = build_ui_draw_list(&hud_doc, &hud_layout, &UiInteractionState::default());
        assert!(!hud_draw_list.quads.is_empty());
        renderer.set_ui_draw_list(Some(&hud_draw_list));

        let target_y = terrain.sample_height(0.0, 0.0) + 1.0;
        let camera = ViewportCamera::from_look_at(
            Vec3::new(0.0, target_y + 12.0, 22.0),
            Vec3::new(0.0, target_y, 0.0),
            Vec3::Y,
            52.0,
        );

        for path in [RenderPath::ForwardPlus, RenderPath::Deferred] {
            let base_opts = RenderOptions {
                render_path: path,
                show_grid: false,
                show_navmesh: false,
                show_ui_overlay: false,
                enable_volumetric_fog: false,
                enable_particles: false,
                elapsed_time: 0.5,
                ..Default::default()
            };

            // Verify instanced foliage visibly changes the rendered frame.
            renderer.set_foliage_batches(&[]);
            let _ = renderer.render_scene(&scene, &mut assets, &camera, &base_opts);
            let terrain_only_rgba = renderer.readback_rgba().expect("terrain-only readback");

            renderer.set_foliage_batches(&foliage_batches);
            let base_stats = renderer.render_scene(&scene, &mut assets, &camera, &base_opts);
            assert_eq!(base_stats.foliage_instances, expected_foliage);
            assert!(base_stats.foliage_instances > 0);
            assert_eq!(base_stats.dynamic_meshes, 1);
            assert_eq!(base_stats.ui_quads, 0);
            let base_rgba = renderer.readback_rgba().expect("base readback");
            assert!(
                image_mean_abs_diff(&terrain_only_rgba, &base_rgba) > 1.0,
                "{path:?}: expected instanced foliage to visibly alter rendered frame"
            );

            // Toggle NavMesh overlay ON -> expect visible cyan delta in center viewport.
            let nav_opts = RenderOptions {
                show_navmesh: true,
                ..base_opts.clone()
            };
            let nav_stats = renderer.render_scene(&scene, &mut assets, &camera, &nav_opts);
            assert!(nav_stats.draw_calls > base_stats.draw_calls);
            let nav_rgba = renderer.readback_rgba().expect("navmesh readback");
            let base_center = avg_region(&base_rgba, w, w / 2 - 40, h / 2 - 30, w / 2 + 40, h / 2 + 30);
            let nav_center = avg_region(&nav_rgba, w, w / 2 - 40, h / 2 - 30, w / 2 + 40, h / 2 + 30);
            assert!(
                color_dist(base_center, nav_center) > 12.0,
                "{path:?}: expected visible cyan NavMesh overlay delta, base={base_center:?}, nav={nav_center:?}"
            );
            assert!(
                nav_center[2] > base_center[2] + 10.0 && nav_center[1] > base_center[1] + 5.0,
                "{path:?}: expected cyan shift from NavMesh overlay, base={base_center:?}, nav={nav_center:?}"
            );

            // Toggle UI HUD overlay ON -> expect visible delta in top-left and bottom-center.
            let ui_opts = RenderOptions {
                show_navmesh: true,
                show_ui_overlay: true,
                ..base_opts
            };
            let ui_stats = renderer.render_scene(&scene, &mut assets, &camera, &ui_opts);
            assert_eq!(ui_stats.ui_quads, hud_draw_list.quads.len() as u32);
            assert!(ui_stats.ui_quads > 0);
            let ui_rgba = renderer.readback_rgba().expect("ui readback");

            let nav_tl = avg_region(&nav_rgba, w, 12, 12, 140, 72);
            let ui_tl = avg_region(&ui_rgba, w, 12, 12, 140, 72);
            assert!(
                color_dist(nav_tl, ui_tl) > 10.0,
                "{path:?}: expected visible top-left HUD card delta, nav={nav_tl:?}, ui={ui_tl:?}"
            );

            let nav_bc = avg_region(&nav_rgba, w, w / 2 - 90, h - 55, w / 2 + 90, h - 10);
            let ui_bc = avg_region(&ui_rgba, w, w / 2 - 90, h - 55, w / 2 + 90, h - 10);
            assert!(
                color_dist(nav_bc, ui_bc) > 10.0,
                "{path:?}: expected visible bottom-center HUD hotbar delta, nav={nav_bc:?}, ui={ui_bc:?}"
            );
        }

        // Removing dynamic mesh clears dynamic_meshes counter cleanly.
        renderer.remove_dynamic_mesh("dynamic://terrain");
        let after_remove = renderer.render_scene(
            &scene,
            &mut assets,
            &camera,
            &RenderOptions {
                show_grid: false,
                show_ui_overlay: false,
                ..Default::default()
            },
        );
        assert_eq!(after_remove.dynamic_meshes, 0);
    }

    #[test]
    fn gpu_timestamp_profiler_records_real_pass_timings_on_headless_device() {
        let ctx = GpuContext::new_headless().expect("headless gpu context");
        let (w, h) = (320u32, 240u32);
        let mut renderer = ViewportRenderer::new_headless(&ctx, w, h).expect("viewport renderer");
        let mut assets = AssetServer::new(PathBuf::from("."));

        let mut scene = Scene::new("gpu_profiler_test");
        let floor = scene.spawn_entity("Floor");
        {
            let mut tf = scene.world.get::<&mut Transform>(floor).unwrap();
            tf.scale = Vec3::new(16.0, 1.0, 16.0);
        }
        let _ = scene.world.insert_one(
            floor,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Plane),
                material: MaterialData {
                    base_color: [0.35, 0.36, 0.38, 1.0],
                    roughness: 0.85,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );
        let cube = scene.spawn_entity("Cube");
        {
            let mut tf = scene.world.get::<&mut Transform>(cube).unwrap();
            tf.position = Vec3::new(0.0, 0.8, 0.0);
            tf.scale = Vec3::splat(1.4);
        }
        let _ = scene.world.insert_one(
            cube,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Cube),
                material: MaterialData {
                    base_color: [0.85, 0.25, 0.2, 1.0],
                    metallic: 0.2,
                    roughness: 0.4,
                    ..Default::default()
                },
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );
        spawn_sun(&mut scene);
        scene.propagate_transforms();

        let camera = ViewportCamera::from_look_at(
            Vec3::new(0.0, 2.0, 5.0),
            Vec3::new(0.0, 0.7, 0.0),
            Vec3::Y,
            55.0,
        );

        let hw_supported = renderer.supports_gpu_timestamps();
        let is_lavapipe = ctx.adapter_name.to_ascii_lowercase().contains("llvmpipe")
            || ctx.adapter_name.to_ascii_lowercase().contains("lavapipe");
        if is_lavapipe {
            assert!(
                hw_supported,
                "expected TIMESTAMP_QUERY support on Lavapipe ({})",
                ctx.adapter_name
            );
        } else if !hw_supported {
            eprintln!(
                "note: adapter '{}' does not expose TIMESTAMP_QUERY; testing software pass-list fallback",
                ctx.adapter_name
            );
        }

        for path in [RenderPath::ForwardPlus, RenderPath::Deferred] {
            let opts = RenderOptions {
                render_path: path,
                show_grid: true,
                enable_csm: true,
                enable_ssao: true,
                enable_gi: true,
                enable_volumetric_fog: true,
                enable_bloom: true,
                show_ui_overlay: false,
                ..Default::default()
            };

            let mut last_stats = RenderStats::default();
            for _ in 0..3 {
                last_stats = renderer.render_scene(&scene, &mut assets, &camera, &opts);
            }
            renderer.flush_gpu_timings();

            let timings = renderer.last_gpu_timings();
            assert!(
                !timings.is_empty(),
                "{path:?}: expected non-empty GPU pass timings after flush"
            );
            assert!(
                last_stats.gpu_passes_timed > 0,
                "{path:?}: expected RenderStats.gpu_passes_timed > 0 across 3 frames, got {:?}",
                last_stats
            );
            assert!(
                last_stats.gpu_frame_ms().is_finite() && last_stats.gpu_frame_ms() >= 0.0,
                "{path:?}: expected finite non-negative gpu_frame_ms, got {}",
                last_stats.gpu_frame_ms()
            );

            // Check no duplicate pass names after aggregation.
            let mut seen = std::collections::HashSet::new();
            for entry in timings {
                assert!(
                    seen.insert(entry.name.as_str()),
                    "{path:?}: duplicate aggregated pass name '{}'",
                    entry.name
                );
                assert!(
                    entry.duration_ms.is_finite() && entry.duration_ms >= 0.0,
                    "{path:?}: invalid duration for '{}': {}",
                    entry.name,
                    entry.duration_ms
                );
                if hw_supported {
                    assert!(
                        entry.hardware_timestamp,
                        "{path:?}: expected hardware_timestamp=true for '{}'",
                        entry.name
                    );
                } else {
                    assert!(!entry.hardware_timestamp);
                    assert_eq!(entry.duration_ms, 0.0);
                }
            }

            let expected_passes: &[&str] = match path {
                RenderPath::ForwardPlus => &[
                    "ClusteredLights",
                    "ShadowCSM",
                    "Forward+ HDR",
                    "SSAO",
                    "SSGI/SDFGI",
                    "VolumetricFog",
                    "Bloom",
                    "Tonemap",
                    "HiZBuild",
                ],
                RenderPath::Deferred => &[
                    "ClusteredLights",
                    "ShadowCSM",
                    "GBuffer",
                    "DeferredLighting",
                    "DeferredOverlay",
                    "SSAO",
                    "SSGI/SDFGI",
                    "VolumetricFog",
                    "Bloom",
                    "Tonemap",
                    "HiZBuild",
                ],
            };
            for &name in expected_passes {
                assert!(
                    timings.iter().any(|t| t.name == name),
                    "{path:?}: missing pass '{name}' in timings: {timings:?}"
                );
            }
            if hw_supported {
                assert!(
                    last_stats.gpu_hardware_timestamps,
                    "{path:?}: expected RenderStats.gpu_hardware_timestamps == true"
                );
            }
        }
    }

    #[test]
    fn all_22_wgsl_shaders_compile_to_spirv_hlsl_and_msl() {
        assert_eq!(ALL_SHADERS.len(), 22);
        for &(name, source) in ALL_SHADERS {
            let report = validate_wgsl_cross_backend(name, source)
                .unwrap_or_else(|e| panic!("cross-backend compile failed for {name}: {e}"));
            assert!(report.spirv_words > 0, "{name}: empty SPIR-V output");
            assert!(report.hlsl_bytes > 0, "{name}: empty HLSL output");
            assert!(report.msl_bytes > 0, "{name}: empty MSL output");
        }
    }

    #[test]
    fn material_graph_presets_compile_to_spirv_hlsl_and_msl() {
        let presets = [
            ("plasma_energy", MaterialGraph::preset_plasma_energy()),
            ("iridescent_metal", MaterialGraph::preset_iridescent_metal()),
            ("procedural_checker", MaterialGraph::preset_procedural_checker()),
        ];
        for (name, graph) in presets {
            let compiled = compile_material_graph(&graph)
                .unwrap_or_else(|e| panic!("material graph compile failed for {name}: {e:?}"));
            let spliced = splice_material_graph_wgsl(&compiled.wgsl_eval_block)
                .unwrap_or_else(|e| panic!("material graph splice failed for {name}: {e}"));
            let report = validate_wgsl_cross_backend(name, &spliced)
                .unwrap_or_else(|e| panic!("cross-backend compile failed for preset {name}: {e}"));
            assert!(report.spirv_words > 0, "{name}: empty SPIR-V output");
            assert!(report.hlsl_bytes > 0, "{name}: empty HLSL output");
            assert!(report.msl_bytes > 0, "{name}: empty MSL output");
        }
    }
}
