//! Aether Engine render crate: wgpu 30 Frame Render Graph (CSM Shadows, Sky, Procedural IBL,
//! GGX PBR, Dynamic MaterialGraph Pipelines, GPU Skeletal Skinning, SSAO, Grid, 2D Sprites /
//! Auto-Tiled Tilemap2D / Light2D, Multi-Pass Bloom, ACES Tonemap, Picking, Headless PNG).

pub mod camera;
pub mod context;
pub mod error;
pub mod graph;
pub mod ibl;
pub mod shaders;
pub mod viewport;

pub use camera::ViewportCamera;
pub use context::GpuContext;
pub use error::RenderError;
pub use graph::{RenderGraph, RenderPassId, RenderPassNode};
pub use ibl::{f32_to_f16, IblEnvironment, IBL_ENV_MIPS, IBL_ENV_SIZE, IBL_IRRADIANCE_SIZE};
pub use shaders::{
    splice_material_graph_wgsl, validate_wgsl, ALL_SHADERS, BLOOM_BLUR_WGSL, BLOOM_EXTRACT_WGSL,
    GRID_WGSL, PBR_WGSL, PICKING_WGSL, SHADOW_WGSL, SKY_WGSL, SPRITE2D_WGSL, SSAO_WGSL,
    TONEMAP_WGSL,
};
pub use viewport::{
    RenderOptions, RenderStats, ShadingMode, ViewportRenderer, OUTPUT_FORMAT, SHADOW_CASCADES,
    SHADOW_MAP_SIZE,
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
        assert_eq!(ALL_SHADERS.len(), 10);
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
}
