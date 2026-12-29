//! Aether Engine assets crate: GUID `.meta` asset database, procedural meshes, glTF/OBJ loaders, textures, hot-reload.

pub mod database;
pub mod error;
pub mod fbx;
pub mod mesh;
pub mod skinning;
pub mod texture;

pub use database::{
    AssetChangeEvent, AssetEntry, AssetId, AssetKind, AssetMeta, AssetServer, HotReloadWatcher,
};
pub use error::AssetError;
pub use fbx::{load_fbx, load_fbx_from_bytes};
pub use mesh::{
    create_capsule, create_cube, create_cylinder, create_plane, create_quad, create_torus,
    create_uv_sphere, load_gltf, load_gltf_from_bytes, load_obj, load_obj_from_bytes, Aabb,
    MeshData, SkinVertexData, Vertex3D,
};
pub use skinning::{
    create_rigged_biped, load_gltf_rigged, load_gltf_rigged_from_bytes, RiggedModelData,
    BUILTIN_RIGGED_BIPED,
};
pub use texture::{
    builtin_texture, checkerboard, flat_normal_1x1, load_texture, load_texture_from_bytes,
    soft_circle_texture, soft_cloud_texture, soft_glow_texture, soft_hill_texture, uv_grid,
    white_1x1, TextureData, BUILTIN_TEX_SOFT_CIRCLE, BUILTIN_TEX_SOFT_CLOUD,
    BUILTIN_TEX_SOFT_GLOW, BUILTIN_TEX_SOFT_HILL,
};

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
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

    #[test]
    fn m2_asset_kinds_classify_compound_ron_suffixes() {
        let cases = [
            ("shaders/metal.matgraph.ron", AssetKind::MaterialGraph),
            ("shaders/BASIC.MATGRAPH.RON", AssetKind::MaterialGraph),
            ("materials/steel.mat.ron", AssetKind::Material),
            ("anims/run.anim.ron", AssetKind::Animation),
            ("cutscenes/intro.seq.ron", AssetKind::Sequence),
            ("levels/overworld.tilemap.ron", AssetKind::Tilemap),
            ("scenes/demo.aether.ron", AssetKind::Scene),
            ("prefabs/bot.prefab.ron", AssetKind::Prefab),
            ("blueprints/door.bp.ron", AssetKind::Blueprint),
            ("misc/custom.ron", AssetKind::Unknown),
        ];
        for (path, expected) in cases {
            assert_eq!(
                AssetKind::from_path(std::path::Path::new(path)),
                expected,
                "unexpected kind for {path}"
            );
        }

        let tmp = TempDir::new("aether_m2_kinds");
        fs::write(tmp.0.join("pbr.matgraph.ron"), "()").expect("write matgraph");
        fs::write(tmp.0.join("idle.anim.ron"), "()").expect("write anim");
        fs::write(tmp.0.join("intro.seq.ron"), "()").expect("write seq");
        fs::write(tmp.0.join("map.tilemap.ron"), "()").expect("write tilemap");

        let mut server = AssetServer::new(&tmp.0);
        assert_eq!(server.scan().expect("scan"), 4);
        assert_eq!(server.entries_of_kind(AssetKind::MaterialGraph).len(), 1);
        assert_eq!(server.entries_of_kind(AssetKind::Animation).len(), 1);
        assert_eq!(server.entries_of_kind(AssetKind::Sequence).len(), 1);
        assert_eq!(server.entries_of_kind(AssetKind::Tilemap).len(), 1);
    }

    #[test]
    fn m3_asset_kind_classifies_particle_fx_suffix() {
        assert_eq!(
            AssetKind::from_path(std::path::Path::new("fx/sparks.fx.ron")),
            AssetKind::ParticleFx
        );
        assert_eq!(
            AssetKind::from_path(std::path::Path::new("fx/FIRE.FX.RON")),
            AssetKind::ParticleFx
        );
        assert_eq!(
            AssetKind::from_path(std::path::Path::new("fx/plain.ron")),
            AssetKind::Unknown
        );

        let tmp = TempDir::new("aether_m3_fx");
        fs::write(tmp.0.join("sparks.fx.ron"), "()").expect("write fx");

        let mut server = AssetServer::new(&tmp.0);
        assert_eq!(server.scan().expect("scan"), 1);
        assert_eq!(server.entries_of_kind(AssetKind::ParticleFx).len(), 1);
        assert_eq!(
            server
                .find_by_rel_path("sparks.fx.ron")
                .expect("find fx")
                .kind,
            AssetKind::ParticleFx
        );
    }

    #[test]
    fn m4_asset_kinds_classify_compound_ron_suffixes() {
        let cases = [
            ("worlds/valley.terrain.ron", AssetKind::Terrain),
            ("worlds/PEAKS.TERRAIN.RON", AssetKind::Terrain),
            ("nav/level1.navmesh.ron", AssetKind::NavMesh),
            ("nav/CITY.NAVMESH.RON", AssetKind::NavMesh),
            ("ai/guard.bt.ron", AssetKind::BehaviorTree),
            ("ai/BOSS.BT.RON", AssetKind::BehaviorTree),
            ("ai/door.fsm.ron", AssetKind::Fsm),
            ("ai/PLAYER.FSM.RON", AssetKind::Fsm),
            ("ui/hud.ui.ron", AssetKind::UiDocument),
            ("ui/MENU.UI.RON", AssetKind::UiDocument),
            ("input/gameplay.input.ron", AssetKind::InputMap),
            ("input/DEFAULT.INPUT.RON", AssetKind::InputMap),
            ("misc/custom.ron", AssetKind::Unknown),
        ];
        for (path, expected) in cases {
            assert_eq!(
                AssetKind::from_path(std::path::Path::new(path)),
                expected,
                "unexpected kind for {path}"
            );
        }

        let tmp = TempDir::new("aether_m4_kinds");
        fs::write(tmp.0.join("valley.terrain.ron"), "()").expect("write terrain");
        fs::write(tmp.0.join("level.navmesh.ron"), "()").expect("write navmesh");
        fs::write(tmp.0.join("guard.bt.ron"), "()").expect("write bt");
        fs::write(tmp.0.join("door.fsm.ron"), "()").expect("write fsm");
        fs::write(tmp.0.join("hud.ui.ron"), "()").expect("write ui");
        fs::write(tmp.0.join("gameplay.input.ron"), "()").expect("write input");

        let mut server = AssetServer::new(&tmp.0);
        assert_eq!(server.scan().expect("scan"), 6);
        assert_eq!(server.entries_of_kind(AssetKind::Terrain).len(), 1);
        assert_eq!(server.entries_of_kind(AssetKind::NavMesh).len(), 1);
        assert_eq!(server.entries_of_kind(AssetKind::BehaviorTree).len(), 1);
        assert_eq!(server.entries_of_kind(AssetKind::Fsm).len(), 1);
        assert_eq!(server.entries_of_kind(AssetKind::UiDocument).len(), 1);
        assert_eq!(server.entries_of_kind(AssetKind::InputMap).len(), 1);
    }

    #[test]
    fn skin_vertex_data_layout_and_normalization() {
        assert_eq!(std::mem::size_of::<SkinVertexData>(), 32);
        assert_eq!(std::mem::align_of::<SkinVertexData>(), 4);

        let def = SkinVertexData::default();
        assert_eq!(def.joint_indices, [0; 4]);
        assert_eq!(def.joint_weights, [1.0, 0.0, 0.0, 0.0]);
        let bytes = bytemuck::bytes_of(&def);
        assert_eq!(bytes.len(), 32);
        assert_eq!(*bytemuck::from_bytes::<SkinVertexData>(bytes), def);

        let norm = SkinVertexData::normalized([1, 2, 3, 4], [2.0, 2.0, -1.0, f32::NAN]);
        assert_eq!(norm.joint_weights, [0.5, 0.5, 0.0, 0.0]);
        assert_eq!(
            SkinVertexData::normalized([3, 4, 5, 6], [0.0, -2.0, f32::INFINITY, 0.0]),
            def
        );
    }

    #[test]
    fn mesh_merge_preserves_and_pads_skin_data() {
        let mut a = create_quad(1.0, 1.0);
        let mut b = create_quad(2.0, 2.0);
        assert!(a.skin.is_none() && b.skin.is_none());

        // None + None -> None
        let mut nn = a.clone();
        nn.merge(&b);
        assert!(nn.skin.is_none());

        let custom_a = vec![SkinVertexData::rigid(3); a.vertices.len()];
        let custom_b = vec![
            SkinVertexData::normalized([1, 2, 0, 0], [0.25, 0.75, 0.0, 0.0]);
            b.vertices.len()
        ];

        // Some + None -> padded default tail
        a.skin = Some(custom_a.clone());
        let mut sn = a.clone();
        sn.merge(&b);
        let sn_skin = sn.skin.as_ref().expect("skin present");
        assert_eq!(sn_skin.len(), sn.vertices.len());
        assert_eq!(&sn_skin[..4], custom_a.as_slice());
        assert!(sn_skin[4..].iter().all(|s| *s == SkinVertexData::default()));

        // None + Some -> padded default head
        b.skin = Some(custom_b.clone());
        let mut ns = create_quad(1.0, 1.0);
        ns.merge(&b);
        let ns_skin = ns.skin.as_ref().expect("skin present");
        assert_eq!(ns_skin.len(), ns.vertices.len());
        assert!(ns_skin[..4].iter().all(|s| *s == SkinVertexData::default()));
        assert_eq!(&ns_skin[4..], custom_b.as_slice());

        // Some + Some -> concatenated cleanly
        let mut ss = a.clone();
        ss.merge(&b);
        let ss_skin = ss.skin.as_ref().expect("skin present");
        assert_eq!(ss_skin.len(), ss.vertices.len());
        assert_eq!(&ss_skin[..4], custom_a.as_slice());
        assert_eq!(&ss_skin[4..], custom_b.as_slice());
    }

    fn assert_valid_skinned_mesh(mesh: &MeshData, joint_count: usize) {
        assert!(!mesh.vertices.is_empty());
        assert!(!mesh.indices.is_empty());
        assert_eq!(mesh.indices.len() % 3, 0);

        let skin = mesh.skin.as_ref().expect("skinned mesh must have skin data");
        assert_eq!(skin.len(), mesh.vertices.len());
        for (i, s) in skin.iter().enumerate() {
            let mut sum = 0.0_f32;
            for (&idx, &w) in s.joint_indices.iter().zip(&s.joint_weights) {
                assert!(
                    (idx as usize) < joint_count,
                    "vertex {i} joint index {idx} out of range ({joint_count})"
                );
                assert!(w.is_finite() && w >= 0.0, "invalid weight {w} at vertex {i}");
                sum += w;
            }
            assert!(
                (sum - 1.0).abs() < 1e-4,
                "vertex {i} weights sum to {sum}, expected 1.0"
            );
        }

        for v in &mesh.vertices {
            let n = Vec3::from(v.normal);
            assert!(n.is_finite() && (n.length() - 1.0).abs() < 1e-3);
            let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
            assert!(t.is_finite() && (t.length() - 1.0).abs() < 1e-3);
            assert!(n.dot(t).abs() < 1e-2);
            assert!(v.tangent[3] == 1.0 || v.tangent[3] == -1.0);
        }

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
                "skinned mesh winding inverted: face_n={face_n:?}, avg_n={avg_n:?}"
            );
        }
    }

    #[test]
    fn create_rigged_biped_geometry_weights_and_clips_are_valid() {
        let model = create_rigged_biped();
        assert_eq!(model.skeleton.joints.len(), 9);
        assert_eq!(model.meshes.len(), 2);
        assert_eq!(model.meshes[0].0, "Body");
        assert_eq!(model.meshes[1].0, "Visor");

        let mut used_joints = [false; 9];
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for (_, mesh) in &model.meshes {
            assert_valid_skinned_mesh(mesh, model.skeleton.joints.len());
            min_y = min_y.min(mesh.aabb.min.y);
            max_y = max_y.max(mesh.aabb.max.y);
            for s in mesh.skin.as_ref().unwrap() {
                for (&idx, &w) in s.joint_indices.iter().zip(&s.joint_weights) {
                    if w > 0.0 {
                        used_joints[idx as usize] = true;
                    }
                }
            }
        }
        assert!(
            used_joints.iter().all(|&u| u),
            "expected all 9 joints to influence vertices: {used_joints:?}"
        );
        assert!(min_y.abs() < 1e-5, "feet must rest at y = 0.0, got {min_y}");
        assert!(
            (max_y - 2.0).abs() < 0.02,
            "biped height must be ~2.0, got {max_y}"
        );

        // Visor faces -Z forward.
        let visor = &model.meshes[1].1;
        assert!(visor.aabb.center().z < -0.1, "visor must sit on -Z front");

        // Rest-pose skin matrices are identity.
        let rest = model.skeleton.rest_poses();
        for (i, mat) in model.skeleton.compute_skin_matrices(&rest).iter().enumerate() {
            let diff = mat
                .to_cols_array()
                .iter()
                .zip(glam::Mat4::IDENTITY.to_cols_array())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(diff < 1e-5, "joint {i} rest skin matrix not identity (diff {diff})");
        }

        let clip_names: Vec<&str> = model.clips.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(clip_names, vec!["Idle", "Walk", "Wave"]);
    }

    fn build_glb(json_str: &str, bin_data: &[u8]) -> Vec<u8> {
        let mut json_bytes = json_str.as_bytes().to_vec();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        let mut bin_bytes = bin_data.to_vec();
        while !bin_bytes.len().is_multiple_of(4) {
            bin_bytes.push(0);
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + bin_bytes.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());

        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&json_bytes);

        glb.extend_from_slice(&(bin_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"BIN\0");
        glb.extend_from_slice(&bin_bytes);
        glb
    }

    fn push_f32s(buf: &mut Vec<u8>, vals: &[f32]) -> (usize, usize) {
        let offset = buf.len();
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        (offset, buf.len() - offset)
    }

    #[test]
    fn load_gltf_rigged_parses_skin_normalizes_weights_and_extracts_clips() {
        let tmp = TempDir::new("aether_gltf_rigged");
        let glb_path = tmp.0.join("rigged.glb");

        let mut bin = Vec::new();
        let (pos_off, pos_len) = push_f32s(
            &mut bin,
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        );
        let joints_off = bin.len();
        // 3 vertices x 4 u8 joint indices (including an out-of-range index 9 clamped to 1).
        bin.extend_from_slice(&[0, 1, 0, 0, 1, 9, 0, 0, 0, 1, 0, 0]);
        let joints_len = bin.len() - joints_off;
        let (weights_off, weights_len) = push_f32s(
            &mut bin,
            &[
                2.0, 2.0, 0.0, 0.0, // unnormalized -> [0.5, 0.5, 0, 0]
                0.0, 0.0, 0.0, 0.0, // zero sum -> default [1, 0, 0, 0]
                1.0, 3.0, 0.0, 0.0, // unnormalized -> [0.25, 0.75, 0, 0]
            ],
        );
        let ibm0 = glam::Mat4::IDENTITY.to_cols_array();
        let ibm1 = glam::Mat4::from_translation(Vec3::new(0.0, -2.0, 0.0)).to_cols_array();
        let mut ibms = Vec::with_capacity(32);
        ibms.extend_from_slice(&ibm0);
        ibms.extend_from_slice(&ibm1);
        let (ibm_off, ibm_len) = push_f32s(&mut bin, &ibms);
        let (t_in_off, t_in_len) = push_f32s(&mut bin, &[0.0, 1.0]);
        let (t_out_off, t_out_len) = push_f32s(&mut bin, &[0.0, 2.0, 0.0, 0.0, 3.0, 0.0]);
        let (r_in_off, r_in_len) = push_f32s(&mut bin, &[0.0, 0.5, 1.0]);
        let q0 = glam::Quat::IDENTITY.to_array();
        let q1 = glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array();
        let q2 = glam::Quat::IDENTITY.to_array();
        let mut rots = Vec::with_capacity(12);
        rots.extend_from_slice(&q0);
        rots.extend_from_slice(&q1);
        rots.extend_from_slice(&q2);
        let (r_out_off, r_out_len) = push_f32s(&mut bin, &rots);

        let json = format!(
            r#"{{
  "asset": {{ "version": "2.0" }},
  "buffers": [{{ "byteLength": {} }}],
  "bufferViews": [
    {{ "buffer": 0, "byteOffset": {pos_off}, "byteLength": {pos_len} }},
    {{ "buffer": 0, "byteOffset": {joints_off}, "byteLength": {joints_len} }},
    {{ "buffer": 0, "byteOffset": {weights_off}, "byteLength": {weights_len} }},
    {{ "buffer": 0, "byteOffset": {ibm_off}, "byteLength": {ibm_len} }},
    {{ "buffer": 0, "byteOffset": {t_in_off}, "byteLength": {t_in_len} }},
    {{ "buffer": 0, "byteOffset": {t_out_off}, "byteLength": {t_out_len} }},
    {{ "buffer": 0, "byteOffset": {r_in_off}, "byteLength": {r_in_len} }},
    {{ "buffer": 0, "byteOffset": {r_out_off}, "byteLength": {r_out_len} }}
  ],
  "accessors": [
    {{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0] }},
    {{ "bufferView": 1, "componentType": 5121, "count": 3, "type": "VEC4" }},
    {{ "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4" }},
    {{ "bufferView": 3, "componentType": 5126, "count": 2, "type": "MAT4" }},
    {{ "bufferView": 4, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0], "max": [1] }},
    {{ "bufferView": 5, "componentType": 5126, "count": 2, "type": "VEC3" }},
    {{ "bufferView": 6, "componentType": 5126, "count": 3, "type": "SCALAR", "min": [0], "max": [1] }},
    {{ "bufferView": 7, "componentType": 5126, "count": 3, "type": "VEC4" }}
  ],
  "meshes": [{{
    "name": "Tri",
    "primitives": [{{
      "attributes": {{ "POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2 }}
    }}]
  }}],
  "nodes": [
    {{ "name": "RootJoint", "children": [1] }},
    {{ "name": "ChildJoint", "translation": [0.0, 2.0, 0.0] }},
    {{ "name": "MeshNode", "mesh": 0, "skin": 0 }}
  ],
  "skins": [{{
    "name": "TestRig",
    "inverseBindMatrices": 3,
    "joints": [0, 1]
  }}],
  "animations": [{{
    "name": "Lift",
    "samplers": [
      {{ "input": 4, "output": 5, "interpolation": "LINEAR" }},
      {{ "input": 6, "output": 7, "interpolation": "LINEAR" }}
    ],
    "channels": [
      {{ "sampler": 0, "target": {{ "node": 1, "path": "translation" }} }},
      {{ "sampler": 1, "target": {{ "node": 1, "path": "rotation" }} }}
    ]
  }}],
  "scenes": [{{ "nodes": [0, 2] }}],
  "scene": 0
}}"#,
            bin.len()
        );
        fs::write(&glb_path, build_glb(&json, &bin)).expect("write glb");

        let rigged = load_gltf_rigged(&glb_path).expect("load rigged glb");
        assert_eq!(rigged.skeleton.name, "TestRig");
        assert_eq!(rigged.skeleton.joints.len(), 2);
        assert_eq!(rigged.skeleton.joints[0].parent, None);
        assert_eq!(rigged.skeleton.joints[1].parent, Some(0));

        let rest = rigged.skeleton.rest_poses();
        let rest_skins = rigged.skeleton.compute_skin_matrices(&rest);
        for m in rest_skins {
            assert!((m.w_axis.truncate()).length() < 1e-5);
        }

        assert_eq!(rigged.meshes.len(), 1);
        let skin = rigged.meshes[0].1.skin.as_ref().expect("skin");
        assert_eq!(skin[0].joint_indices, [0, 1, 0, 0]);
        assert_eq!(skin[0].joint_weights, [0.5, 0.5, 0.0, 0.0]);
        assert_eq!(skin[1], SkinVertexData::default());
        assert_eq!(skin[2].joint_indices, [0, 1, 0, 0]);
        assert_eq!(skin[2].joint_weights, [0.25, 0.75, 0.0, 0.0]);

        assert_eq!(rigged.clips.len(), 1);
        let clip = &rigged.clips[0];
        assert_eq!(clip.name, "Lift");
        assert!((clip.duration - 1.0).abs() < 1e-5);
        let poses_mid = clip.sample_poses(0.5, &rigged.skeleton);
        assert!((poses_mid[1].translation - Vec3::new(0.0, 2.5, 0.0)).length() < 1e-4);
        assert!(poses_mid[1].rotation.dot(glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2)).abs() > 0.999);
        assert!((poses_mid[1].scale - Vec3::ONE).length() < 1e-5);

        // AssetServer caches both built-in biped and GLB rigged models.
        let mut server = AssetServer::new(&tmp.0);
        let b1 = server.load_rigged_biped();
        let b2 = server
            .load_rigged_model(BUILTIN_RIGGED_BIPED)
            .expect("load builtin biped");
        assert!(std::sync::Arc::ptr_eq(&b1, &b2));

        let g1 = server.load_rigged_model("rigged.glb").expect("load glb 1");
        let g2 = server.load_rigged_model("rigged.glb").expect("load glb 2");
        assert!(std::sync::Arc::ptr_eq(&g1, &g2));
        server.invalidate(&glb_path);
        let g3 = server.load_rigged_model("rigged.glb").expect("load glb 3");
        assert!(!std::sync::Arc::ptr_eq(&g1, &g3));
        assert!(server.load_rigged_model("nope.obj").is_err());
    }

    #[test]
    fn load_gltf_rigged_unskinned_falls_back_to_single_root_joint() {
        let tmp = TempDir::new("aether_gltf_unskinned");
        let glb_path = tmp.0.join("static.glb");

        let mut bin = Vec::new();
        let (pos_off, pos_len) = push_f32s(
            &mut bin,
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        );
        let json = format!(
            r#"{{
  "asset": {{ "version": "2.0" }},
  "buffers": [{{ "byteLength": {} }}],
  "bufferViews": [
    {{ "buffer": 0, "byteOffset": {pos_off}, "byteLength": {pos_len} }}
  ],
  "accessors": [
    {{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0] }}
  ],
  "meshes": [{{ "name": "StaticTri", "primitives": [{{ "attributes": {{ "POSITION": 0 }} }}] }}],
  "nodes": [{{ "mesh": 0 }}],
  "scenes": [{{ "nodes": [0] }}],
  "scene": 0
}}"#,
            bin.len()
        );
        fs::write(&glb_path, build_glb(&json, &bin)).expect("write glb");

        let rigged = load_gltf_rigged(&glb_path).expect("load unskinned glb");
        assert_eq!(rigged.skeleton.joints.len(), 1);
        assert_eq!(rigged.skeleton.joints[0].name, "Root");
        assert!(rigged.clips.is_empty());
        let skin = rigged.meshes[0].1.skin.as_ref().expect("fallback skin");
        assert_eq!(skin.len(), 3);
        assert!(skin.iter().all(|s| *s == SkinVertexData::default()));
    }

    #[test]
    fn m5_asset_kinds_classify_extensions_and_export_ron_suffix() {
        let cases = [
            ("scripts/ai.wasm", AssetKind::WasmScript),
            ("scripts/ORBIT.WASM", AssetKind::WasmScript),
            ("scripts/beacon.wat", AssetKind::WasmScript),
            ("scripts/BEACON.WAT", AssetKind::WasmScript),
            ("plugins/libgame.so", AssetKind::NativePlugin),
            ("plugins/LIBGAME.SO", AssetKind::NativePlugin),
            ("plugins/libgame.dylib", AssetKind::NativePlugin),
            ("plugins/LIBGAME.DYLIB", AssetKind::NativePlugin),
            ("plugins/game.dll", AssetKind::NativePlugin),
            ("plugins/GAME.DLL", AssetKind::NativePlugin),
            ("bundles/game.aetherpak", AssetKind::PakArchive),
            ("bundles/PATCH.AETHERPAK", AssetKind::PakArchive),
            ("exports/linux.export.ron", AssetKind::ExportPreset),
            ("exports/WEBGPU.EXPORT.RON", AssetKind::ExportPreset),
            ("exports/plain.ron", AssetKind::Unknown),
        ];
        for (path, expected) in cases {
            assert_eq!(
                AssetKind::from_path(std::path::Path::new(path)),
                expected,
                "unexpected kind for {path}"
            );
        }

        let tmp = TempDir::new("aether_m5_kinds");
        fs::write(tmp.0.join("beacon.wasm"), b"\0asm").expect("write wasm");
        fs::write(tmp.0.join("beacon.wat"), "(module)").expect("write wat");
        fs::write(tmp.0.join("libdemo.so"), b"elf").expect("write so");
        fs::write(tmp.0.join("libdemo.dylib"), b"macho").expect("write dylib");
        fs::write(tmp.0.join("demo.dll"), b"pe").expect("write dll");
        fs::write(tmp.0.join("game.aetherpak"), b"AETHPAK\0").expect("write pak");
        fs::write(tmp.0.join("linux.export.ron"), "()").expect("write export preset");

        let mut server = AssetServer::new(&tmp.0);
        assert_eq!(server.scan().expect("scan"), 7);
        assert_eq!(server.entries_of_kind(AssetKind::WasmScript).len(), 2);
        assert_eq!(server.entries_of_kind(AssetKind::NativePlugin).len(), 3);
        assert_eq!(server.entries_of_kind(AssetKind::PakArchive).len(), 1);
        assert_eq!(server.entries_of_kind(AssetKind::ExportPreset).len(), 1);
    }

    #[test]
    fn m6_asset_kind_classifies_net_ron_suffix() {
        assert_eq!(
            AssetKind::from_path(std::path::Path::new("net/server.net.ron")),
            AssetKind::NetConfig
        );
        assert_eq!(
            AssetKind::from_path(std::path::Path::new("net/CLIENT.NET.RON")),
            AssetKind::NetConfig
        );
        assert_eq!(
            AssetKind::from_path(std::path::Path::new("net/plain.ron")),
            AssetKind::Unknown
        );

        let tmp = TempDir::new("aether_m6_net");
        fs::write(tmp.0.join("server.net.ron"), "()").expect("write net config");
        fs::write(tmp.0.join("CLIENT.NET.RON"), "()").expect("write upper net config");
        fs::write(tmp.0.join("plain.ron"), "()").expect("write plain ron");

        let mut server = AssetServer::new(&tmp.0);
        assert_eq!(server.scan().expect("scan"), 3);
        assert_eq!(server.entries_of_kind(AssetKind::NetConfig).len(), 2);
        assert_eq!(
            server
                .find_by_rel_path("server.net.ron")
                .expect("find server net config")
                .kind,
            AssetKind::NetConfig
        );
        assert_eq!(
            server
                .find_by_rel_path("CLIENT.NET.RON")
                .expect("find upper net config")
                .kind,
            AssetKind::NetConfig
        );
        assert_eq!(
            server
                .find_by_rel_path("plain.ron")
                .expect("find plain ron")
                .kind,
            AssetKind::Unknown
        );
    }

    #[test]
    fn vfs_mount_read_has_asset_and_unmount() {
        let tmp = TempDir::new("aether_vfs_mount");
        let pak_path = tmp.0.join("base.aetherpak");

        let mut builder = aether_pak::PakBuilder::new();
        builder
            .add_bytes(
                "config/hello.txt",
                b"hello from pak",
                None,
                "Unknown",
                aether_pak::CompressionMethod::Lz4,
            )
            .expect("add hello");
        builder
            .add_bytes(
                "bin/raw.bin",
                [0xFFu8, 0xFE, 0x00, 0x80],
                None,
                "Unknown",
                aether_pak::CompressionMethod::Store,
            )
            .expect("add raw");
        builder.write_to_file(&pak_path).expect("write pak");

        let missing_root = tmp.0.join("does_not_exist");
        let mut server = AssetServer::new(&missing_root);
        assert_eq!(server.mounted_paks().len(), 0);
        assert_eq!(server.pak_entry_count(), 0);
        assert!(!server.has_asset("config/hello.txt"));

        let stats = server.mount_pak(&pak_path).expect("mount pak");
        assert_eq!(stats.entry_count, 2);
        assert_eq!(server.mounted_paks().len(), 1);
        assert_eq!(server.pak_entry_count(), 2);

        // Verify normalized lookup variants including ./, leading /, \, and self.root prefix.
        let root_prefixed = format!("{}/config/hello.txt", missing_root.display());
        let root_prefixed_backslash = format!("{}\\config\\hello.txt", missing_root.display());
        for query in [
            "config/hello.txt",
            "./config/hello.txt",
            "/config/hello.txt",
            "config\\hello.txt",
            root_prefixed.as_str(),
            root_prefixed_backslash.as_str(),
        ] {
            assert!(server.has_asset(query), "expected has_asset({query})");
            assert_eq!(
                server.read_to_string(query).expect("read string"),
                "hello from pak",
                "unexpected contents for {query}"
            );
        }

        // Prefix collision safety: root2/config/hello.txt must not strip root.
        let sibling_root_path = format!("{}2/config/hello.txt", missing_root.display());
        assert!(!server.has_asset(&sibling_root_path));
        assert!(matches!(
            server.read_bytes(&sibling_root_path),
            Err(AssetError::NotFound(_))
        ));

        assert_eq!(
            server.read_bytes("bin/raw.bin").expect("read raw"),
            vec![0xFF, 0xFE, 0x00, 0x80]
        );
        assert!(matches!(
            server.read_to_string("bin/raw.bin"),
            Err(AssetError::InvalidData(_))
        ));
        assert!(!server.has_asset("config/missing.txt"));
        assert!(matches!(
            server.read_bytes("config/missing.txt"),
            Err(AssetError::NotFound(_))
        ));

        server.unmount_all_paks();
        assert_eq!(server.mounted_paks().len(), 0);
        assert_eq!(server.pak_entry_count(), 0);
        assert!(!server.has_asset("config/hello.txt"));
    }

    #[test]
    fn vfs_precedence_loose_overrides_pak_and_last_pak_wins() {
        let tmp = TempDir::new("aether_vfs_override");
        let assets_dir = tmp.0.join("assets");
        fs::create_dir_all(assets_dir.join("data")).expect("mkdir");
        fs::write(assets_dir.join("data/loose.txt"), b"from disk").expect("write loose");

        let mut base_builder = aether_pak::PakBuilder::new();
        base_builder
            .add_bytes(
                "data/loose.txt",
                b"from base pak",
                None,
                "Unknown",
                aether_pak::CompressionMethod::Store,
            )
            .expect("add base loose");
        base_builder
            .add_bytes(
                "data/shared.txt",
                b"from base pak",
                None,
                "Unknown",
                aether_pak::CompressionMethod::Store,
            )
            .expect("add base shared");
        base_builder
            .add_bytes(
                "data/only_base.txt",
                b"only base",
                None,
                "Unknown",
                aether_pak::CompressionMethod::Store,
            )
            .expect("add only_base");
        let (base_bytes, _) = base_builder.finish_to_vec().expect("finish base pak");

        let mut patch_builder = aether_pak::PakBuilder::new();
        patch_builder
            .add_bytes(
                "data/shared.txt",
                b"from patch pak",
                None,
                "Unknown",
                aether_pak::CompressionMethod::Deflate,
            )
            .expect("add patch shared");
        let (patch_bytes, _) = patch_builder.finish_to_vec().expect("finish patch pak");

        let mut server = AssetServer::new(&assets_dir);
        server.mount_pak_archive(aether_pak::PakArchive::from_bytes(base_bytes).expect("open base"));
        assert_eq!(
            server.read_to_string("data/shared.txt").expect("base shared"),
            "from base pak"
        );

        server
            .mount_pak_archive(aether_pak::PakArchive::from_bytes(patch_bytes).expect("open patch"));
        assert_eq!(server.pak_entry_count(), 4);
        assert_eq!(
            server.read_to_string("data/loose.txt").expect("loose wins"),
            "from disk"
        );
        assert_eq!(
            server
                .read_to_string("data/shared.txt")
                .expect("last pak wins"),
            "from patch pak"
        );
        assert_eq!(
            server
                .read_to_string("data/only_base.txt")
                .expect("fallback to base"),
            "only base"
        );
    }

    #[test]
    fn vfs_loads_obj_glb_and_png_directly_from_pak_without_disk_root() {
        let tmp = TempDir::new("aether_vfs_media");
        let nonexistent_root = tmp.0.join("no_such_assets_dir");
        assert!(!nonexistent_root.exists());

        let obj_bytes_v1 = b"\
mtllib missing.mtl
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 0.0 1.0 0.0
vt 0.0 0.0
vt 1.0 0.0
vt 0.0 1.0
f 1/1 2/2 3/3
";
        let obj_bytes_v2 = b"\
v 0.0 0.0 0.0
v 2.0 0.0 0.0
v 0.0 2.0 0.0
f 1 2 3
";

        // Encode a 2x2 RGBA PNG in memory.
        let mut img = image::RgbaImage::new(2, 2);
        img.put_pixel(0, 0, image::Rgba([255, 0, 0, 255]));
        img.put_pixel(1, 0, image::Rgba([0, 255, 0, 255]));
        img.put_pixel(0, 1, image::Rgba([0, 0, 255, 255]));
        img.put_pixel(1, 1, image::Rgba([255, 255, 255, 255]));
        let mut png_bytes = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .expect("encode png");

        // Build a minimal self-contained GLB triangle in memory.
        let mut bin = Vec::new();
        let (pos_off, pos_len) = push_f32s(
            &mut bin,
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        );
        let glb_json = format!(
            r#"{{
  "asset": {{ "version": "2.0" }},
  "buffers": [{{ "byteLength": {} }}],
  "bufferViews": [{{ "buffer": 0, "byteOffset": {pos_off}, "byteLength": {pos_len} }}],
  "accessors": [{{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0] }}],
  "meshes": [{{ "name": "PakTri", "primitives": [{{ "attributes": {{ "POSITION": 0 }} }}] }}],
  "nodes": [{{ "mesh": 0 }}],
  "scenes": [{{ "nodes": [0] }}],
  "scene": 0
}}"#,
            bin.len()
        );
        let glb_bytes = build_glb(&glb_json, &bin);

        let pak_path = tmp.0.join("bundle.aetherpak");
        let mut builder = aether_pak::PakBuilder::new();
        builder
            .add_bytes(
                "models/tri.obj",
                obj_bytes_v1,
                None,
                "Mesh",
                aether_pak::CompressionMethod::Lz4,
            )
            .expect("add obj");
        builder
            .add_bytes(
                "models/tri.glb",
                &glb_bytes,
                None,
                "Mesh",
                aether_pak::CompressionMethod::Lz4,
            )
            .expect("add glb");
        builder
            .add_bytes(
                "textures/quad.png",
                &png_bytes,
                None,
                "Texture",
                aether_pak::CompressionMethod::Store,
            )
            .expect("add png");
        builder.write_to_file(&pak_path).expect("write pak");

        let mut server = AssetServer::new(&nonexistent_root);
        server.mount_pak(&pak_path).expect("mount bundle");

        let mesh = server.load_mesh("models/tri.obj").expect("load obj from pak");
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.indices.len(), 3);
        assert_valid_mesh(&mesh, false);
        assert!((mesh.aabb.max.x - 1.0).abs() < 1e-4);

        // Cache hit on repeated load.
        let mesh_cached = server.load_mesh("models/tri.obj").expect("cached obj");
        assert!(std::sync::Arc::ptr_eq(&mesh, &mesh_cached));

        let glb_mesh = server.load_mesh("models/tri.glb").expect("load glb from pak");
        assert_eq!(glb_mesh.vertices.len(), 3);
        assert_eq!(glb_mesh.indices.len(), 3);

        let rigged = server
            .load_rigged_model("models/tri.glb")
            .expect("load rigged glb from pak");
        assert_eq!(rigged.skeleton.joints.len(), 1);
        assert_eq!(rigged.meshes.len(), 1);

        let tex = server
            .load_texture("textures/quad.png", true)
            .expect("load png from pak");
        assert_eq!((tex.width, tex.height, tex.srgb), (2, 2, true));
        assert_eq!(&tex.rgba[0..4], &[255, 0, 0, 255]);
        assert_eq!(&tex.rgba[4..8], &[0, 255, 0, 255]);
        assert_eq!(&tex.rgba[8..12], &[0, 0, 255, 255]);
        assert_eq!(&tex.rgba[12..16], &[255, 255, 255, 255]);

        // Mounting a patch pak invalidates cached mesh entries overridden by the new pak.
        let mut patch_builder = aether_pak::PakBuilder::new();
        patch_builder
            .add_bytes(
                "models/tri.obj",
                obj_bytes_v2,
                None,
                "Mesh",
                aether_pak::CompressionMethod::Store,
            )
            .expect("add patch obj");
        let (patch_bytes, _) = patch_builder.finish_to_vec().expect("finish patch");
        server.mount_pak_archive(aether_pak::PakArchive::from_bytes(patch_bytes).expect("open patch"));

        let patched = server.load_mesh("models/tri.obj").expect("load patched obj");
        assert!(!std::sync::Arc::ptr_eq(&mesh, &patched));
        assert!((patched.aabb.max.x - 2.0).abs() < 1e-4);

        // Unmounting clears pak-backed cache entries so loads fail cleanly.
        server.unmount_all_paks();
        assert!(matches!(
            server.load_mesh("models/tri.obj"),
            Err(AssetError::NotFound(_))
        ));
    }

    #[test]
    fn builtin_procedural_2d_textures_have_valid_silhouettes_and_cache() {
        let hill = soft_hill_texture(64, 32);
        assert_eq!((hill.width, hill.height), (64, 32));
        // Top-center corner is transparent sky; bottom-center is solid grounded hill.
        assert_eq!(hill.rgba[3], 0);
        let bottom_mid = ((31 * 64 + 32) * 4 + 3) as usize;
        assert!(hill.rgba[bottom_mid] > 200);

        let cloud = soft_cloud_texture(64, 32);
        assert_eq!(cloud.rgba[3], 0);
        let cloud_mid = ((15 * 64 + 30) * 4 + 3) as usize;
        assert!(cloud.rgba[cloud_mid] > 200);

        let circle = soft_circle_texture(32);
        assert_eq!(circle.rgba[3], 0);
        let circle_mid = ((16 * 32 + 16) * 4 + 3) as usize;
        assert!(circle.rgba[circle_mid] > 220);

        let glow = soft_glow_texture(32);
        assert_eq!(glow.rgba[3], 0);
        let glow_mid = ((16 * 32 + 16) * 4 + 3) as usize;
        assert!(glow.rgba[glow_mid] > 220);

        let tmp = TempDir::new("aether_builtin_tex");
        let mut server = AssetServer::new(&tmp.0);
        assert!(server.has_asset(BUILTIN_TEX_SOFT_HILL));
        assert!(server.has_asset(BUILTIN_TEX_SOFT_CLOUD));
        assert!(server.has_asset(BUILTIN_TEX_SOFT_CIRCLE));
        assert!(server.has_asset(BUILTIN_TEX_SOFT_GLOW));
        let t1 = server
            .load_texture(BUILTIN_TEX_SOFT_HILL, true)
            .expect("load builtin hill");
        let t2 = server
            .load_texture(BUILTIN_TEX_SOFT_HILL, true)
            .expect("load cached builtin hill");
        assert!(std::sync::Arc::ptr_eq(&t1, &t2));
    }

    #[test]
    fn ascii_fbx_loader_parses_quads_uvs_normals_and_rejects_binary() {
        let fbx_ascii = r#"
; FBX 7.4.0 project file
Objects:  {
    Geometry: 12345, "Geometry::QuadMesh", "Mesh" {
        Vertices: *12 {
            a: -1.0,0.0,-1.0, 1.0,0.0,-1.0, 1.0,0.0,1.0, -1.0,0.0,1.0
        }
        PolygonVertexIndex: *4 {
            a: 0,1,2,-4
        }
        LayerElementNormal: 0 {
            MappingInformationType: "ByPolygonVertex"
            Normals: *12 {
                a: 0.0,1.0,0.0, 0.0,1.0,0.0, 0.0,1.0,0.0, 0.0,1.0,0.0
            }
        }
        LayerElementUV: 0 {
            MappingInformationType: "ByPolygonVertex"
            UV: *8 {
                a: 0.0,0.0, 1.0,0.0, 1.0,1.0, 0.0,1.0
            }
        }
    }
}
"#;
        let mesh = load_fbx_from_bytes(fbx_ascii.as_bytes(), Path::new("quad.fbx"))
            .expect("parse ascii fbx");
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(mesh.indices, vec![0, 1, 2, 0, 2, 3]);
        assert!((Vec3::from(mesh.vertices[0].normal) - Vec3::Y).length() < 1e-4);
        assert_eq!(mesh.vertices[2].uv, [1.0, 1.0]);
        assert_eq!(AssetKind::from_path(Path::new("prop.fbx")), AssetKind::Mesh);

        // Load from mounted .aetherpak archive.
        let tmp = TempDir::new("aether_fbx_pak");
        let mut server = AssetServer::new(&tmp.0);
        let mut builder = aether_pak::PakBuilder::new();
        builder
            .add_bytes(
                "models/quad.fbx",
                fbx_ascii.as_bytes(),
                None,
                "Mesh",
                aether_pak::CompressionMethod::Store,
            )
            .expect("add fbx");
        let (bytes, _) = builder.finish_to_vec().expect("pack fbx");
        server.mount_pak_archive(aether_pak::PakArchive::from_bytes(bytes).expect("open pak"));
        let pak_mesh = server.load_mesh("models/quad.fbx").expect("load fbx from pak");
        assert_eq!(pak_mesh.indices.len(), 6);

        // Binary FBX emits a helpful diagnostic error.
        let bin_err = load_fbx_from_bytes(b"Kaydara FBX Binary  \0\x1a\0", Path::new("bin.fbx"))
            .expect_err("binary fbx rejected");
        assert!(bin_err.to_string().contains("binary FBX is not supported"));
    }
}
