//! Aether Engine assets crate: GUID `.meta` asset database, procedural meshes, glTF/OBJ loaders, textures, hot-reload.

pub mod database;
pub mod error;
pub mod mesh;
pub mod texture;

pub use database::{
    AssetChangeEvent, AssetEntry, AssetId, AssetKind, AssetMeta, AssetServer, HotReloadWatcher,
};
pub use error::AssetError;
pub use mesh::{
    create_capsule, create_cube, create_cylinder, create_plane, create_quad, create_torus,
    create_uv_sphere, load_gltf, load_obj, Aabb, MeshData, Vertex3D,
};
pub use texture::{checkerboard, flat_normal_1x1, load_texture, uv_grid, white_1x1, TextureData};

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::thread;
    use std::time::{Duration, Instant};

    use glam::Vec3;

    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let path = std::env::temp_dir().join(format!("{prefix}_{}", uuid::Uuid::new_v4()));
            fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn assert_valid_mesh(mesh: &MeshData, check_outward_from_origin: bool) {
        assert!(!mesh.vertices.is_empty(), "mesh must have vertices");
        assert!(!mesh.indices.is_empty(), "mesh must have indices");
        assert_eq!(mesh.indices.len() % 3, 0, "indices must form triangles");

        let vlen = mesh.vertices.len() as u32;
        for &idx in &mesh.indices {
            assert!(idx < vlen, "index {idx} out of bounds ({vlen})");
        }

        for v in &mesh.vertices {
            let n = Vec3::from(v.normal);
            assert!(
                (n.length() - 1.0).abs() < 1e-3,
                "normal not unit length: {n:?}"
            );
            let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
            assert!(
                (t.length() - 1.0).abs() < 1e-3,
                "tangent not unit length: {t:?}"
            );
            assert!(
                n.dot(t).abs() < 1e-2,
                "tangent {t:?} not orthogonal to normal {n:?}"
            );
            assert!(v.tangent[3] == 1.0 || v.tangent[3] == -1.0);
            assert_eq!(v.color, [1.0, 1.0, 1.0, 1.0]);
        }

        // Verify CCW triangle winding agrees with vertex normals.
        for tri in mesh.indices.as_chunks::<3>().0 {
            let v0 = &mesh.vertices[tri[0] as usize];
            let v1 = &mesh.vertices[tri[1] as usize];
            let v2 = &mesh.vertices[tri[2] as usize];
            let p0 = Vec3::from(v0.position);
            let p1 = Vec3::from(v1.position);
            let p2 = Vec3::from(v2.position);
            let face_n = (p1 - p0).cross(p2 - p0);
            if face_n.length_squared() < 1e-10 {
                continue;
            }
            let avg_n = (Vec3::from(v0.normal) + Vec3::from(v1.normal) + Vec3::from(v2.normal))
                .normalize_or_zero();
            assert!(
                face_n.dot(avg_n) > 0.0,
                "triangle winding inverted: face_n={face_n:?}, avg_n={avg_n:?}"
            );
            if check_outward_from_origin {
                let centroid = (p0 + p1 + p2) / 3.0;
                assert!(
                    face_n.dot(centroid) > 0.0,
                    "triangle does not face outward from origin: centroid={centroid:?}, face_n={face_n:?}"
                );
            }
        }
    }

    #[test]
    fn procedural_meshes_have_valid_winding_normals_tangents_and_aabbs() {
        let cube = create_cube(2.0);
        assert_valid_mesh(&cube, true);
        assert!((cube.aabb.min - Vec3::splat(-1.0)).length() < 1e-4);
        assert!((cube.aabb.max - Vec3::splat(1.0)).length() < 1e-4);
        assert!(cube.aabb.center().length() < 1e-4);
        assert!((cube.aabb.extents() - Vec3::splat(2.0)).length() < 1e-4);

        let sphere = create_uv_sphere(1.5, 12, 24);
        assert_valid_mesh(&sphere, true);
        assert!((sphere.aabb.max.y - 1.5).abs() < 1e-4);
        assert!((sphere.aabb.min.y + 1.5).abs() < 1e-4);

        let plane = create_plane(4.0, 6.0, 4);
        assert_valid_mesh(&plane, false);
        assert!((plane.aabb.extents() - Vec3::new(4.0, 0.0, 6.0)).length() < 1e-4);
        for v in &plane.vertices {
            assert!((Vec3::from(v.normal) - Vec3::Y).length() < 1e-4);
        }

        let quad = create_quad(3.0, 5.0);
        assert_valid_mesh(&quad, false);
        assert!((quad.aabb.extents() - Vec3::new(3.0, 5.0, 0.0)).length() < 1e-4);
        for v in &quad.vertices {
            assert!((Vec3::from(v.normal) - Vec3::Z).length() < 1e-4);
        }

        let cyl = create_cylinder(0.5, 3.0, 16);
        assert_valid_mesh(&cyl, true);
        assert!((cyl.aabb.max.y - 1.5).abs() < 1e-4);
        assert!((cyl.aabb.min.y + 1.5).abs() < 1e-4);

        let cap = create_capsule(0.5, 1.0, 16);
        assert_valid_mesh(&cap, true);
        assert!((cap.aabb.max.y - 1.5).abs() < 1e-4);
        assert!((cap.aabb.min.y + 1.5).abs() < 1e-4);

        let torus = create_torus(2.0, 0.5, 24, 12);
        assert_valid_mesh(&torus, false);
        assert!((torus.aabb.max.y - 0.5).abs() < 1e-3);
        assert!((torus.aabb.max.x - 2.5).abs() < 1e-3);
    }

    #[test]
    fn obj_loading_generates_missing_normals_and_tangents() {
        let tmp = TempDir::new("aether_obj");
        let obj_path = tmp.0.join("tri.obj");
        let obj = "\
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 0.0 1.0 0.0
vt 0.0 0.0
vt 1.0 0.0
vt 0.0 1.0
f 1/1 2/2 3/3
";
        fs::write(&obj_path, obj).expect("write obj");
        let mesh = load_obj(&obj_path).expect("load obj");
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.indices.len(), 3);
        assert_valid_mesh(&mesh, false);
        assert!((Vec3::from(mesh.vertices[0].normal) - Vec3::Z).length() < 1e-4);
    }

    #[test]
    fn procedural_textures_have_expected_dimensions_and_pixels() {
        let white = white_1x1();
        assert_eq!((white.width, white.height, white.srgb), (1, 1, true));
        assert_eq!(white.rgba, vec![255, 255, 255, 255]);

        let norm = flat_normal_1x1();
        assert_eq!((norm.width, norm.height, norm.srgb), (1, 1, false));
        assert_eq!(norm.rgba, vec![128, 128, 255, 255]);

        let c1 = [10, 20, 30, 255];
        let c2 = [200, 210, 220, 255];
        let chk = checkerboard(8, 2, c1, c2);
        assert_eq!(chk.rgba.len(), 8 * 8 * 4);
        assert_eq!(&chk.rgba[0..4], &c1);
        assert_eq!(&chk.rgba[2 * 4..3 * 4], &c2);
        assert_eq!(&chk.rgba[(2 * 8 + 2) * 4..(2 * 8 + 3) * 4], &c1);

        let grid = uv_grid(32);
        assert_eq!((grid.width, grid.height, grid.srgb), (32, 32, true));
        assert_eq!(grid.rgba.len(), 32 * 32 * 4);
    }

    #[test]
    fn asset_server_persists_meta_guids_and_caches_assets() {
        let tmp = TempDir::new("aether_db");
        fs::create_dir_all(tmp.0.join("scenes")).expect("mkdir");
        fs::write(tmp.0.join("scenes/main.aether.ron"), "()").expect("write scene");
        fs::write(tmp.0.join("player.prefab.ron"), "()").expect("write prefab");
        fs::write(tmp.0.join("spin.bp.ron"), "()").expect("write bp");
        fs::write(tmp.0.join("orbit.rhai"), "fn on_start(ctx) {}").expect("write rhai");
        fs::write(tmp.0.join("hit.wav"), b"fake").expect("write wav");
        fs::write(
            tmp.0.join("tri.obj"),
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        )
        .expect("write obj");

        let mut server = AssetServer::new(&tmp.0);
        let count = server.scan().expect("first scan");
        assert_eq!(count, 6);
        assert_eq!(server.entries_of_kind(AssetKind::Scene).len(), 1);
        assert_eq!(server.entries_of_kind(AssetKind::Prefab).len(), 1);
        assert_eq!(server.entries_of_kind(AssetKind::Blueprint).len(), 1);
        assert_eq!(server.entries_of_kind(AssetKind::Script).len(), 1);
        assert_eq!(server.entries_of_kind(AssetKind::Audio).len(), 1);
        assert_eq!(server.entries_of_kind(AssetKind::Mesh).len(), 1);

        let scene_id_1 = server
            .find_by_rel_path("scenes/main.aether.ron")
            .expect("find scene")
            .id;
        assert!(tmp.0.join("scenes/main.aether.ron.meta").exists());

        // Re-scan with a fresh server instance to verify GUID persistence on disk.
        let mut server2 = AssetServer::new(&tmp.0);
        assert_eq!(server2.scan().expect("second scan"), 6);
        let scene_id_2 = server2
            .find_by_rel_path("scenes/main.aether.ron")
            .expect("find scene 2")
            .id;
        assert_eq!(scene_id_1, scene_id_2);

        // Cache hit and invalidation.
        let m1 = server2.load_mesh("tri.obj").expect("load mesh 1");
        let m2 = server2.load_mesh("tri.obj").expect("load mesh 2");
        assert!(std::sync::Arc::ptr_eq(&m1, &m2));
        server2.invalidate(&tmp.0.join("tri.obj"));
        let m3 = server2.load_mesh("tri.obj").expect("load mesh 3");
        assert!(!std::sync::Arc::ptr_eq(&m1, &m3));
    }

    #[test]
    fn hot_reload_watcher_detects_file_changes() {
        let tmp = TempDir::new("aether_watch");
        let watcher = HotReloadWatcher::new(&tmp.0).expect("start watcher");
        let file = tmp.0.join("test.rhai");
        fs::write(&file, "let x = 1;").expect("create file");

        let deadline = Instant::now() + Duration::from_secs(3);
        let mut saw_event = false;
        while Instant::now() < deadline {
            let events = watcher.poll_events();
            if events.iter().any(|ev| match ev {
                AssetChangeEvent::Created(p) | AssetChangeEvent::Modified(p) => {
                    p.file_name() == file.file_name()
                }
                AssetChangeEvent::Removed(_) => false,
            }) {
                saw_event = true;
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        assert!(saw_event, "expected create/modify event for test.rhai");
    }
}
