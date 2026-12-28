//! Aether Engine meshlet / virtualized geometry cluster DAG and LOD selection crate.

pub mod builder;
pub mod lod;
pub mod types;

pub use builder::{build_meshlet_mesh, MeshletBuildConfig, MeshletError};
pub use lod::{
    cluster_debug_color, extract_frustum_planes, select_lod_level, select_visible_meshlets,
};
pub use types::{
    GpuMeshlet, GpuMeshletBounds, MeshletLodLevel, MeshletMesh, MAX_MESHLET_TRIANGLES,
    MAX_MESHLET_VERTICES,
};

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use aether_assets::{create_cube, create_plane, create_torus, create_uv_sphere, MeshData};
    use glam::{Mat4, Vec3};

    use super::*;

    fn perspective_vp(eye: Vec3, target: Vec3, fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
        let view = glam::camera::rh::view::look_to_mat4(eye, (target - eye).normalize(), Vec3::Y);
        let proj = glam::camera::rh::proj::directx::perspective(fov_y_rad, aspect, near, far);
        proj * view
    }

    fn assert_meshlet_invariants(mesh: &MeshletMesh, config: &MeshletBuildConfig) {
        assert!(!mesh.vertices.is_empty());
        assert!(!mesh.meshlets.is_empty());
        assert_eq!(mesh.meshlets.len(), mesh.bounds.len());
        assert!(!mesh.lod_levels.is_empty());
        assert!(mesh.lod_levels.len() <= config.max_lod_levels as usize);

        let vlen = mesh.vertices.len() as u32;
        let ilen = mesh.meshlet_indices.len();

        let mut prev_err = -1.0_f32;
        let mut prev_tris = u32::MAX;
        let mut expected_meshlet_start = 0_usize;
        let mut expected_index_start = 0_usize;

        for (i, lod) in mesh.lod_levels.iter().enumerate() {
            assert_eq!(lod.level, i as u32);
            assert_eq!(lod.meshlet_range.start, expected_meshlet_start);
            assert_eq!(lod.index_range.start, expected_index_start);
            assert!(lod.meshlet_range.start < lod.meshlet_range.end);
            assert!(lod.meshlet_range.end <= mesh.meshlets.len());
            assert!(lod.index_range.end <= ilen);
            assert!(lod.geometric_error.is_finite() && lod.geometric_error >= 0.0);

            if i == 0 {
                assert_eq!(lod.geometric_error, 0.0);
            } else {
                assert!(
                    lod.geometric_error > prev_err,
                    "LOD {} error ({}) must exceed LOD {} error ({})",
                    lod.level,
                    lod.geometric_error,
                    i - 1,
                    prev_err
                );
                assert!(
                    lod.triangle_count < prev_tris,
                    "LOD {} triangles ({}) must be fewer than LOD {} triangles ({})",
                    lod.level,
                    lod.triangle_count,
                    i - 1,
                    prev_tris
                );
            }
            prev_err = lod.geometric_error;
            prev_tris = lod.triangle_count;

            let mut summed_tris = 0_u32;
            let mut summed_indices = 0_usize;
            for meshlet_idx in lod.meshlet_range.clone() {
                let m = &mesh.meshlets[meshlet_idx];
                let b = &mesh.bounds[meshlet_idx];

                assert_eq!(m.cluster_id, meshlet_idx as u32);
                assert_eq!(m.lod_level, lod.level);
                assert_eq!(m.vertex_offset, m.triangle_offset);
                assert_eq!(m._pad, [0, 0]);
                assert!(m.vertex_count as usize <= config.max_vertices);
                assert!(m.triangle_count > 0);
                assert!(m.triangle_count as usize <= config.max_triangles);

                let first = m.triangle_offset as usize;
                let count = m.triangle_count as usize * 3;
                assert!(first >= lod.index_range.start);
                assert!(first + count <= lod.index_range.end);

                for &vert_idx in &mesh.meshlet_indices[first..first + count] {
                    assert!(
                        vert_idx < vlen,
                        "meshlet index {vert_idx} out of bounds for {vlen} vertices"
                    );
                }

                // Bounding sphere and error metrics sanity.
                assert!(b.center_radius.iter().all(|v| v.is_finite()));
                assert!(b.center_radius[3] >= 0.0);
                assert!(b.cone_axis_cutoff.iter().all(|v| v.is_finite()));
                assert!(b.error_metrics.iter().all(|v| v.is_finite()));
                assert_eq!(b.error_metrics[0], lod.geometric_error);
                assert!(b.error_metrics[1] > b.error_metrics[0]);
                assert!(b.error_metrics[3] >= b.error_metrics[2]);

                summed_tris += m.triangle_count;
                summed_indices += count;
            }

            assert_eq!(summed_tris, lod.triangle_count);
            assert_eq!(summed_indices, lod.index_range.len());
            expected_meshlet_start = lod.meshlet_range.end;
            expected_index_start = lod.index_range.end;
        }

        assert_eq!(expected_meshlet_start, mesh.meshlets.len());
        assert_eq!(expected_index_start, ilen);
    }

    #[test]
    fn gpu_struct_sizes_and_bytemuck_roundtrip() {
        assert_eq!(std::mem::size_of::<GpuMeshlet>(), 32);
        assert_eq!(std::mem::size_of::<GpuMeshletBounds>(), 48);

        let meshlet = GpuMeshlet {
            vertex_offset: 12,
            triangle_offset: 12,
            vertex_count: 24,
            triangle_count: 16,
            lod_level: 2,
            cluster_id: 7,
            _pad: [0, 0],
        };
        let bytes = bytemuck::bytes_of(&meshlet);
        assert_eq!(bytes.len(), 32);
        assert_eq!(*bytemuck::from_bytes::<GpuMeshlet>(bytes), meshlet);

        let bounds = GpuMeshletBounds {
            center_radius: [1.0, 2.0, 3.0, 4.0],
            cone_axis_cutoff: [0.0, 1.0, 0.0, 0.5],
            error_metrics: [0.0, 0.25, 0.0, 100.0],
        };
        let bbytes = bytemuck::bytes_of(&bounds);
        assert_eq!(bbytes.len(), 48);
        assert_eq!(*bytemuck::from_bytes::<GpuMeshletBounds>(bbytes), bounds);
    }

    #[test]
    fn cube_builds_single_lod_single_meshlet() {
        let cube = create_cube(2.0);
        let config = MeshletBuildConfig::default();
        let meshlet_mesh = build_meshlet_mesh(&cube, &config).expect("build cube meshlets");

        assert_meshlet_invariants(&meshlet_mesh, &config);
        assert_eq!(meshlet_mesh.lod_count(), 1);
        assert_eq!(meshlet_mesh.meshlets.len(), 1);
        assert_eq!(meshlet_mesh.total_triangles(0), 12);
        assert_eq!(meshlet_mesh.meshlets[0].triangle_offset, 0);
        assert_eq!(meshlet_mesh.meshlets_for_lod(0).len(), 1);
        assert!(meshlet_mesh.meshlets_for_lod(1).is_empty());
        assert_eq!(meshlet_mesh.total_triangles(99), 0);
        assert_eq!(meshlet_mesh.aabb, cube.aabb);
    }

    #[test]
    fn uv_sphere_and_torus_build_multi_lod_hierarchies() {
        let config = MeshletBuildConfig::default();

        let sphere = create_uv_sphere(1.5, 24, 32);
        let sphere_m = build_meshlet_mesh(&sphere, &config).expect("build sphere meshlets");
        assert_meshlet_invariants(&sphere_m, &config);
        assert!(
            sphere_m.lod_count() >= 3,
            "expected multi-LOD sphere, got {} levels",
            sphere_m.lod_count()
        );
        assert_eq!(sphere_m.total_triangles(0) as usize, sphere.indices.len() / 3);
        assert!(sphere_m.meshlets.len() > sphere_m.meshlets_for_lod(0).len());

        let torus = create_torus(2.0, 0.6, 32, 20);
        let torus_m = build_meshlet_mesh(&torus, &config).expect("build torus meshlets");
        assert_meshlet_invariants(&torus_m, &config);
        assert!(
            torus_m.lod_count() >= 3,
            "expected multi-LOD torus, got {} levels",
            torus_m.lod_count()
        );
        assert_eq!(torus_m.total_triangles(0) as usize, torus.indices.len() / 3);
    }

    #[test]
    fn invalid_inputs_return_errors() {
        let config = MeshletBuildConfig::default();

        let empty = MeshData::new(Vec::new(), Vec::new());
        assert!(matches!(
            build_meshlet_mesh(&empty, &config),
            Err(MeshletError::EmptyMesh)
        ));

        let mut cube = create_cube(1.0);
        cube.indices.pop();
        assert!(matches!(
            build_meshlet_mesh(&cube, &config),
            Err(MeshletError::InvalidIndexCount { .. })
        ));

        let mut bad_idx = create_cube(1.0);
        bad_idx.indices[0] = 9999;
        assert!(matches!(
            build_meshlet_mesh(&bad_idx, &config),
            Err(MeshletError::IndexOutOfBounds { index: 9999, .. })
        ));

        let cube_ok = create_cube(1.0);
        assert!(matches!(
            build_meshlet_mesh(
                &cube_ok,
                &MeshletBuildConfig {
                    max_triangles: 123,
                    ..config
                }
            ),
            Err(MeshletError::InvalidConfig(_))
        ));
        assert!(matches!(
            build_meshlet_mesh(
                &cube_ok,
                &MeshletBuildConfig {
                    max_lod_levels: 0,
                    ..config
                }
            ),
            Err(MeshletError::InvalidConfig(_))
        ));
        assert!(matches!(
            build_meshlet_mesh(
                &cube_ok,
                &MeshletBuildConfig {
                    cone_weight: f32::NAN,
                    ..config
                }
            ),
            Err(MeshletError::InvalidConfig(_))
        ));
    }

    #[test]
    fn lod_selection_progresses_monotonically_with_distance() {
        let sphere = create_uv_sphere(1.0, 28, 36);
        let mesh = build_meshlet_mesh(&sphere, &MeshletBuildConfig::default())
            .expect("build sphere meshlets");
        let max_lod = (mesh.lod_count() - 1) as u32;
        assert!(max_lod >= 2);

        let fov = 60.0_f32.to_radians();
        let height = 720.0_f32;
        let max_px_err = 1.5_f32;

        let distances = [0.25_f32, 1.0, 3.0, 8.0, 20.0, 80.0, 400.0, 2000.0];
        let mut prev_lod = 0_u32;
        for d in distances {
            let lod = select_lod_level(&mesh, 1.0, d, fov, height, max_px_err);
            assert!(
                lod >= prev_lod,
                "LOD must be non-decreasing with distance: d={d}, lod={lod}, prev={prev_lod}"
            );
            prev_lod = lod;
        }

        // Very close -> LOD 0; very far -> coarsest LOD.
        assert_eq!(select_lod_level(&mesh, 1.0, 0.05, fov, height, max_px_err), 0);
        assert_eq!(
            select_lod_level(&mesh, 1.0, 10_000.0, fov, height, max_px_err),
            max_lod
        );

        // Scaling up the model increases world-space error, selecting an equal or finer LOD.
        let small_scale_lod = select_lod_level(&mesh, 1.0, 25.0, fov, height, max_px_err);
        let large_scale_lod = select_lod_level(&mesh, 20.0, 25.0, fov, height, max_px_err);
        assert!(large_scale_lod <= small_scale_lod);
    }

    #[test]
    fn frustum_planes_match_webgpu_depth_clip_space() {
        let vp = perspective_vp(
            Vec3::new(0.0, 0.0, 10.0),
            Vec3::ZERO,
            60.0_f32.to_radians(),
            16.0 / 9.0,
            1.0,
            50.0,
        );
        let planes = extract_frustum_planes(vp);

        let inside = |p: Vec3| planes.iter().all(|pl| pl.truncate().dot(p) + pl.w >= 0.0);

        for p in &planes {
            assert!((p.truncate().length() - 1.0).abs() < 1e-4);
        }

        assert!(inside(Vec3::ZERO));
        assert!(inside(Vec3::new(0.0, 0.0, 8.5))); // past near (z=9.0)
        assert!(inside(Vec3::new(0.0, 0.0, -39.0))); // before far (z=-40.0)
        assert!(!inside(Vec3::new(0.0, 0.0, 9.5))); // closer than near plane
        assert!(!inside(Vec3::new(0.0, 0.0, 15.0))); // behind camera
        assert!(!inside(Vec3::new(0.0, 0.0, -45.0))); // beyond far plane
        assert!(!inside(Vec3::new(30.0, 0.0, 0.0))); // outside right
        assert!(!inside(Vec3::new(-30.0, 0.0, 0.0))); // outside left
        assert!(!inside(Vec3::new(0.0, 20.0, 0.0))); // outside top
        assert!(!inside(Vec3::new(0.0, -20.0, 0.0))); // outside bottom
    }

    #[test]
    fn frustum_and_cone_backface_culling_filters_clusters() {
        let sphere = create_uv_sphere(1.5, 32, 48);
        let mesh = build_meshlet_mesh(&sphere, &MeshletBuildConfig::default())
            .expect("build sphere meshlets");
        let total_lod0 = mesh.meshlets_for_lod(0).len();
        assert!(total_lod0 >= 8);

        let cam_pos = Vec3::new(0.0, 0.0, 6.0);
        let vp = perspective_vp(
            cam_pos,
            Vec3::ZERO,
            60.0_f32.to_radians(),
            16.0 / 9.0,
            0.1,
            100.0,
        );
        let planes = extract_frustum_planes(vp);

        let visible = select_visible_meshlets(&mesh, 0, &planes, Mat4::IDENTITY, cam_pos);
        assert!(!visible.is_empty(), "front-facing sphere clusters must survive");
        assert!(
            visible.len() < total_lod0,
            "expected backface cone culling to drop some clusters: visible={}, total={total_lod0}",
            visible.len()
        );

        // Moving the sphere well behind the camera culls all clusters via frustum test.
        let behind_model = Mat4::from_translation(Vec3::new(0.0, 0.0, 25.0));
        assert!(select_visible_meshlets(&mesh, 0, &planes, behind_model, cam_pos).is_empty());

        // Plane facing +Y viewed from above vs from below tests explicit cone directionality.
        let plane_mesh = create_plane(2.0, 2.0, 12);
        let plane_m = build_meshlet_mesh(&plane_mesh, &MeshletBuildConfig::default())
            .expect("build plane meshlets");

        let above_cam = Vec3::new(0.0, 5.0, 0.01);
        let above_vp = perspective_vp(
            above_cam,
            Vec3::ZERO,
            60.0_f32.to_radians(),
            1.0,
            0.1,
            100.0,
        );
        let above_planes = extract_frustum_planes(above_vp);
        let vis_above = select_visible_meshlets(&plane_m, 0, &above_planes, Mat4::IDENTITY, above_cam);
        assert_eq!(vis_above.len(), plane_m.meshlets_for_lod(0).len());

        let below_cam = Vec3::new(0.0, -5.0, 0.01);
        let below_vp = perspective_vp(
            below_cam,
            Vec3::ZERO,
            60.0_f32.to_radians(),
            1.0,
            0.1,
            100.0,
        );
        let below_planes = extract_frustum_planes(below_vp);
        let vis_below = select_visible_meshlets(&plane_m, 0, &below_planes, Mat4::IDENTITY, below_cam);
        assert!(
            vis_below.is_empty(),
            "plane facing +Y viewed from below should be backface-culled"
        );
    }

    #[test]
    fn cluster_debug_color_is_deterministic_vibrant_and_varied() {
        let mut unique = HashSet::new();
        for id in 0..64_u32 {
            let c1 = cluster_debug_color(id);
            let c2 = cluster_debug_color(id);
            assert_eq!(c1, c2);
            for ch in c1 {
                assert!(ch.is_finite() && (0.0..=1.0).contains(&ch));
            }
            let max_c = c1[0].max(c1[1]).max(c1[2]);
            let min_c = c1[0].min(c1[1]).min(c1[2]);
            assert!(max_c >= 0.75, "color should stay bright: {c1:?}");
            assert!(max_c - min_c >= 0.35, "color should stay vibrant: {c1:?}");
            unique.insert(c1.map(|ch| (ch * 255.0).round() as u8));
        }
        assert!(
            unique.len() >= 60,
            "expected varied debug colors, got {} unique out of 64",
            unique.len()
        );
    }
}
