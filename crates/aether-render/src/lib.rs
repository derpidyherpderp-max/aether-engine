//! Aether Engine render crate: wgpu 30 Frame Render Graph (Shadow, Sky, GGX PBR, Grid, 2D Sprites, ACES, Picking, Headless PNG).

pub mod camera;
pub mod context;
pub mod error;
pub mod graph;
pub mod shaders;
pub mod viewport;

pub use camera::ViewportCamera;
pub use context::GpuContext;
pub use error::RenderError;
pub use graph::{RenderGraph, RenderPassId, RenderPassNode};
pub use shaders::{
    validate_wgsl, ALL_SHADERS, GRID_WGSL, PBR_WGSL, PICKING_WGSL, SHADOW_WGSL, SKY_WGSL,
    SPRITE2D_WGSL, TONEMAP_WGSL,
};
pub use viewport::{RenderOptions, RenderStats, ShadingMode, ViewportRenderer, OUTPUT_FORMAT, SHADOW_MAP_SIZE};

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use aether_assets::AssetServer;
    use aether_scene::{
        LightComponent, LightKind, MaterialData, MeshRenderer, MeshSource, PrimitiveKind, Scene,
        Sprite2D, Transform,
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

    fn color_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
        let dr = a[0] - b[0];
        let dg = a[1] - b[1];
        let db = a[2] - b[2];
        (dr * dr + dg * dg + db * db).sqrt()
    }

    #[test]
    fn all_wgsl_shaders_validate_with_naga() {
        assert_eq!(ALL_SHADERS.len(), 7);
        for &(name, src) in ALL_SHADERS {
            validate_wgsl(name, src)
                .unwrap_or_else(|e| panic!("Shader {name} failed naga validation: {e}"));
        }
    }

    #[test]
    fn render_graph_topological_order_and_cycle_detection() {
        let graph = RenderGraph::default_frame_graph();
        let order = graph.execution_order().expect("default graph must be acyclic");
        assert_eq!(order.len(), 7);
        let pos = |id: RenderPassId| order.iter().position(|&x| x == id).unwrap();
        assert!(pos(RenderPassId::Shadow) < pos(RenderPassId::Pbr3d));
        assert!(pos(RenderPassId::Sky) < pos(RenderPassId::Pbr3d));
        assert!(pos(RenderPassId::Pbr3d) < pos(RenderPassId::EditorGrid));
        assert!(pos(RenderPassId::EditorGrid) < pos(RenderPassId::Sprite2d));
        assert!(pos(RenderPassId::Sprite2d) < pos(RenderPassId::PostProcess));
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

        // Primary directional sun light.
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
}
