//! Aether Engine terrain, voxel sculpting, splines, procedural foliage, and World Partition crate.

pub mod foliage;
pub mod heightmap;
pub mod spline;
pub mod voxel;
pub mod world_partition;

pub use foliage::{
    build_foliage_species_mesh, default_foliage_palette, scatter_foliage,
    scatter_foliage_in_bounds, FoliageInstance, FoliageKind, FoliageSpecies, GpuFoliageInstance,
};
pub use heightmap::{
    build_terrain_chunk_mesh, build_terrain_mesh, BrushFalloff, SculptBrush, SculptBrushKind,
    TerrainAsset, TerrainError, TerrainHistory, TerrainLayer, TerrainSnapshot,
};
pub use spline::{Spline3D, SplineControlPoint, SplineKind};
pub use voxel::{extract_surface_nets_mesh, VoxelBrushOp, VoxelVolume};
pub use world_partition::{
    CellCoord, CellState, LoadedCellPayload, WorldPartitionConfig, WorldPartitionGrid,
    WorldPartitionStats,
};

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    use aether_assets::MeshData;
    use bytemuck::{bytes_of, from_bytes};
    use glam::{Quat, Vec2, Vec3};

    use super::*;

    fn assert_valid_mesh(mesh: &MeshData, label: &str) {
        assert!(!mesh.vertices.is_empty(), "{label}: expected vertices");
        assert!(!mesh.indices.is_empty(), "{label}: expected indices");
        assert_eq!(mesh.indices.len() % 3, 0, "{label}: indices divisible by 3");

        for (i, v) in mesh.vertices.iter().enumerate() {
            assert!(
                v.position.iter().all(|c| c.is_finite())
                    && v.normal.iter().all(|c| c.is_finite())
                    && v.tangent.iter().all(|c| c.is_finite())
                    && v.uv.iter().all(|c| c.is_finite())
                    && v.color.iter().all(|c| c.is_finite()),
                "{label}: non-finite vertex attribute at {i}"
            );
            let n_len = Vec3::from(v.normal).length();
            assert!(
                (n_len - 1.0).abs() < 1e-3,
                "{label}: expected unit normal at {i}, got {n_len}"
            );
        }
        for &idx in &mesh.indices {
            assert!(
                (idx as usize) < mesh.vertices.len(),
                "{label}: out-of-bounds index {idx}"
            );
        }
        assert!(mesh.aabb.min.is_finite() && mesh.aabb.max.is_finite());
        assert!(
            mesh.aabb.min.x <= mesh.aabb.max.x
                && mesh.aabb.min.y <= mesh.aabb.max.y
                && mesh.aabb.min.z <= mesh.aabb.max.z,
            "{label}: invalid AABB"
        );
    }

    fn temp_ron_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        std::env::temp_dir().join(format!("aether_terrain_{tag}_{nanos}.ron"))
    }

    #[test]
    fn highland_valley_preset_bounds_and_multi_biome_splats() {
        let terrain = TerrainAsset::preset_highland_valley();
        assert_eq!(terrain.width, 65);
        assert_eq!(terrain.depth, 65);
        assert_eq!(terrain.cell_size, 1.0);
        assert_eq!(terrain.max_height, 16.0);
        assert_eq!(terrain.heights.len(), 65 * 65);
        assert_eq!(terrain.splat_weights.len(), 65 * 65);

        let (min_b, max_b) = terrain.world_bounds();
        assert_eq!(min_b, Vec2::new(-32.0, -32.0));
        assert_eq!(max_b, Vec2::new(32.0, 32.0));

        // Verify normalized splats and all 4 biomes actually appear in the valley.
        let mut max_layer = [0.0_f32; 4];
        let mut h_min = f32::INFINITY;
        let mut h_max = f32::NEG_INFINITY;
        for (&h, w) in terrain.heights.iter().zip(&terrain.splat_weights) {
            h_min = h_min.min(h);
            h_max = h_max.max(h);
            let sum: f32 = w.iter().sum();
            assert!((sum - 1.0).abs() < 1e-4, "splat sum {sum} != 1.0");
            for c in 0..4 {
                max_layer[c] = max_layer[c].max(w[c]);
            }
        }
        assert!(h_min < 4.5 && h_max > 11.5, "height range {h_min}..{h_max}");
        for (c, &peak) in max_layer.iter().enumerate() {
            assert!(peak > 0.25, "expected biome layer {c} to appear, peak={peak}");
        }

        // Determinism check.
        let terrain2 = TerrainAsset::preset_highland_valley();
        assert_eq!(terrain.heights, terrain2.heights);
        assert_eq!(terrain.splat_weights, terrain2.splat_weights);
    }

    #[test]
    fn terrain_ron_round_trip() {
        let terrain = TerrainAsset::preset_highland_valley();
        let path = temp_ron_path("roundtrip");
        terrain.save_ron(&path).expect("save terrain ron");
        let loaded = TerrainAsset::load_ron(&path).expect("load terrain ron");
        let _ = std::fs::remove_file(&path);

        assert_eq!(terrain.name, loaded.name);
        assert_eq!(terrain.width, loaded.width);
        assert_eq!(terrain.depth, loaded.depth);
        assert_eq!(terrain.heights.len(), loaded.heights.len());
        assert_eq!(terrain.layers, loaded.layers);
        for (a, b) in terrain.heights.iter().zip(&loaded.heights) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn terrain_sampling_interpolation_and_normals() {
        let mut terrain = TerrainAsset::preset_highland_valley();
        // Construct a known linear ramp rising along +X: y = 4.0 + 0.1 * x.
        for iz in 0..terrain.depth as usize {
            for ix in 0..terrain.width as usize {
                let p = terrain.vertex_xz(ix, iz);
                let idx = terrain.grid_index(ix, iz);
                terrain.heights[idx] = 4.0 + 0.1 * p.x;
            }
        }
        let h_mid = terrain.sample_height(2.5, -1.3);
        assert!((h_mid - 4.25).abs() < 1e-4, "expected 4.25, got {h_mid}");

        let n = terrain.sample_normal(0.0, 0.0);
        let expected = Vec3::new(-0.1, 1.0, 0.0).normalize();
        assert!(
            n.dot(expected) > 0.999,
            "expected normal {expected:?}, got {n:?}"
        );
    }

    #[test]
    fn sculpt_brushes_modify_heights_and_splats() {
        let mut terrain = TerrainAsset::preset_highland_valley();
        let center = Vec2::new(0.0, 0.0);
        let h0 = terrain.sample_height(center.x, center.y);

        assert!(terrain.apply_brush(
            center,
            SculptBrush {
                kind: SculptBrushKind::Raise,
                radius: 5.0,
                strength: 4.0,
                falloff: BrushFalloff::Smoothstep,
            },
            0.5,
        ));
        let h_raised = terrain.sample_height(center.x, center.y);
        assert!(h_raised > h0 + 1.0, "Raise: {h0} -> {h_raised}");

        assert!(terrain.apply_brush(
            center,
            SculptBrush {
                kind: SculptBrushKind::Lower,
                radius: 5.0,
                strength: 2.0,
                falloff: BrushFalloff::Linear,
            },
            0.5,
        ));
        let h_lowered = terrain.sample_height(center.x, center.y);
        assert!(h_lowered < h_raised, "Lower: {h_raised} -> {h_lowered}");

        assert!(terrain.apply_brush(
            center,
            SculptBrush {
                kind: SculptBrushKind::Flatten(6.5),
                radius: 6.0,
                strength: 10.0,
                falloff: BrushFalloff::Constant,
            },
            1.0,
        ));
        assert!((terrain.sample_height(center.x, center.y) - 6.5).abs() < 1e-3);

        assert!(terrain.apply_brush(
            center,
            SculptBrush {
                kind: SculptBrushKind::Noise,
                radius: 5.0,
                strength: 3.0,
                falloff: BrushFalloff::Linear,
            },
            0.5,
        ));
        assert!(terrain.apply_brush(
            center,
            SculptBrush {
                kind: SculptBrushKind::Smooth,
                radius: 6.0,
                strength: 5.0,
                falloff: BrushFalloff::Smoothstep,
            },
            0.2,
        ));

        assert!(terrain.apply_brush(
            center,
            SculptBrush {
                kind: SculptBrushKind::PaintSplat(3),
                radius: 4.0,
                strength: 10.0,
                falloff: BrushFalloff::Constant,
            },
            1.0,
        ));
        let splat = terrain.sample_splat(center.x, center.y);
        assert!(splat[3] > 0.99, "expected painted snow layer, got {splat:?}");
        assert!((splat.iter().sum::<f32>() - 1.0).abs() < 1e-4);

        // Zero-radius or zero-dt calls return false cleanly.
        assert!(!terrain.apply_brush(
            center,
            SculptBrush {
                kind: SculptBrushKind::Raise,
                radius: 0.0,
                strength: 1.0,
                falloff: BrushFalloff::Linear,
            },
            0.1,
        ));
    }

    #[test]
    fn terrain_mesh_and_chunks_have_outward_ccw_winding_and_matching_seams() {
        let terrain = TerrainAsset::preset_highland_valley();
        let full = build_terrain_mesh(&terrain);
        assert_valid_mesh(&full, "terrain_full");
        assert_eq!(full.vertices.len(), 65 * 65);
        assert_eq!(full.indices.len(), 64 * 64 * 6);

        // Every triangle face normal must point toward +Y.
        for tri in full.indices.as_chunks::<3>().0 {
            let p0 = Vec3::from(full.vertices[tri[0] as usize].position);
            let p1 = Vec3::from(full.vertices[tri[1] as usize].position);
            let p2 = Vec3::from(full.vertices[tri[2] as usize].position);
            let face_n = (p1 - p0).cross(p2 - p0);
            assert!(face_n.y > 0.0, "expected +Y CCW winding, got {face_n:?}");
        }

        // Adjacent 16-cell chunks must share identical positions and normals on their seam.
        let c0 = build_terrain_chunk_mesh(&terrain, 0, 0, 16);
        let c1 = build_terrain_chunk_mesh(&terrain, 1, 0, 16);
        assert_valid_mesh(&c0, "terrain_chunk_0_0");
        assert_valid_mesh(&c1, "terrain_chunk_1_0");
        assert_eq!(c0.vertices.len(), 17 * 17);
        assert_eq!(c1.vertices.len(), 17 * 17);

        for r in 0..17 {
            let v_left = c0.vertices[r * 17 + 16];
            let v_right = c1.vertices[r * 17];
            assert_eq!(v_left.position, v_right.position);
            assert_eq!(v_left.normal, v_right.normal);
        }
    }

    #[test]
    fn voxel_stone_arch_surface_nets_is_closed_manifold_with_arch_opening() {
        let vol = VoxelVolume::preset_stone_arch_cave();
        assert_eq!((vol.nx, vol.ny, vol.nz), (28, 20, 24));
        // Arch opening along Z at (0, 2.85, z) must be clear air (< 0).
        for z in [-3.5_f32, -1.5, 0.0, 1.5, 3.5] {
            let d = vol.sample_density(Vec3::new(0.0, 2.85, z));
            assert!(d < 0.0, "expected open arch at z={z}, density={d}");
        }
        // Crest overhead and flanking pillars must be solid (> 0).
        assert!(vol.sample_density(Vec3::new(0.0, 5.2, 0.0)) > 0.0);
        assert!(vol.sample_density(Vec3::new(-3.4, 2.5, 0.0)) > 0.0);
        assert!(vol.sample_density(Vec3::new(3.4, 2.5, 0.0)) > 0.0);

        let mesh = extract_surface_nets_mesh(&vol, 0.0);
        assert_valid_mesh(&mesh, "stone_arch_surface_nets");
        assert!(
            mesh.indices.len() / 3 > 200,
            "expected substantial stone arch mesh, got {} tris",
            mesh.indices.len() / 3
        );

        // Verify 2-manifold edge pairing and consistent opposite half-edge directions.
        let mut directed: HashMap<(u32, u32), u32> = HashMap::new();
        let mut undirected: HashMap<(u32, u32), u32> = HashMap::new();
        for tri in mesh.indices.as_chunks::<3>().0 {
            let edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
            for (a, b) in edges {
                *directed.entry((a, b)).or_insert(0) += 1;
                let key = if a < b { (a, b) } else { (b, a) };
                *undirected.entry(key).or_insert(0) += 1;
            }
        }
        let mut non_manifold_hist: HashMap<u32, usize> = HashMap::new();
        for &c in undirected.values() {
            if c != 2 {
                *non_manifold_hist.entry(c).or_insert(0) += 1;
            }
        }
        assert!(
            non_manifold_hist.is_empty(),
            "expected closed 2-manifold mesh, got non-manifold edge degrees: {non_manifold_hist:?}"
        );
        for ((a, b), count) in &directed {
            assert_eq!(*count, 1, "duplicate directed half-edge ({a}, {b})");
            assert_eq!(
                directed.get(&(*b, *a)).copied().unwrap_or(0),
                1,
                "inconsistent winding on edge ({a}, {b})"
            );
        }

        // Most triangle face normals should align with outward vertex normals.
        let mut aligned = 0_usize;
        let total = mesh.indices.len() / 3;
        for tri in mesh.indices.as_chunks::<3>().0 {
            let v0 = mesh.vertices[tri[0] as usize];
            let v1 = mesh.vertices[tri[1] as usize];
            let v2 = mesh.vertices[tri[2] as usize];
            let fn_vec = (Vec3::from(v1.position) - Vec3::from(v0.position))
                .cross(Vec3::from(v2.position) - Vec3::from(v0.position));
            let vn_avg = Vec3::from(v0.normal) + Vec3::from(v1.normal) + Vec3::from(v2.normal);
            if fn_vec.dot(vn_avg) > 0.0 {
                aligned += 1;
            }
        }
        assert!(
            aligned * 100 / total >= 95,
            "expected >=95% outward-aligned tris, got {aligned}/{total}"
        );
    }

    #[test]
    fn voxel_brushes_add_subtract_smooth_and_carve_tunnel() {
        let mut vol = VoxelVolume::new_empty(20, 16, 24, 0.5, Vec3::new(-4.75, 0.0, -5.75));
        let center = Vec3::new(0.0, 3.5, 0.0);

        assert!(vol.apply_voxel_brush(VoxelBrushOp::AddSphere, center, 2.5, 3.0));
        assert!(vol.sample_density(center) > 0.0);
        let mesh_solid = extract_surface_nets_mesh(&vol, 0.0);
        assert_valid_mesh(&mesh_solid, "voxel_add_sphere");

        assert!(vol.apply_voxel_brush(VoxelBrushOp::CarveTunnel, center, 1.0, 4.0));
        // Tunnel should cut straight through along Z.
        assert!(vol.sample_density(Vec3::new(0.0, 3.5, -1.5)) < 0.0);
        assert!(vol.sample_density(Vec3::new(0.0, 3.5, 0.0)) < 0.0);
        assert!(vol.sample_density(Vec3::new(0.0, 3.5, 1.5)) < 0.0);

        assert!(vol.apply_voxel_brush(VoxelBrushOp::Smooth, center, 2.5, 0.5));
        assert!(vol.apply_voxel_brush(
            VoxelBrushOp::SubtractSphere,
            Vec3::new(1.5, 3.5, 0.0),
            1.2,
            3.5
        ));
        assert!(vol.sample_density(Vec3::new(1.5, 3.5, 0.0)) < 0.0);
    }

    #[test]
    fn spline_catmull_rom_uniform_sampling_and_ribbon_mesh() {
        let terrain = TerrainAsset::preset_highland_valley();
        let mut road = Spline3D::preset_valley_road(&terrain);
        road.conform_to_terrain(&terrain, 0.05);

        let (p0, w0) = road.evaluate(0.0);
        let (p1, w1) = road.evaluate(1.0);
        assert!(p0.distance(road.points[0].position) < 1e-4);
        assert!(p1.distance(road.points.last().unwrap().position) < 1e-4);
        assert!(w0 > 1.0 && w1 > 1.0);

        let t_mid = road.tangent(0.5);
        assert!((t_mid.length() - 1.0).abs() < 1e-4);

        let samples = road.sample_uniform(2.0);
        assert!(samples.len() > 15);
        for pair in samples.windows(2).take(samples.len() - 2) {
            let d = pair[0].0.distance(pair[1].0);
            assert!(
                (d - 2.0).abs() < 0.35,
                "expected ~uniform 2.0m step, got {d}"
            );
        }

        assert!(road.distance_to_xz(Vec2::new(p0.x, p0.z)) < 0.05);

        let ribbon = road.build_spline_ribbon_mesh(8, 0.08, [0.45, 0.38, 0.30, 1.0]);
        assert_valid_mesh(&ribbon, "valley_road_ribbon");
        for tri in ribbon.indices.as_chunks::<3>().0 {
            let a = Vec3::from(ribbon.vertices[tri[0] as usize].position);
            let b = Vec3::from(ribbon.vertices[tri[1] as usize].position);
            let c = Vec3::from(ribbon.vertices[tri[2] as usize].position);
            let n = (b - a).cross(c - a);
            assert!(n.y > 0.0, "ribbon tri should face +Y, got {n:?}");
        }
    }

    #[test]
    fn spline_carve_flattens_bed_and_paints_splat_layer() {
        let mut terrain = TerrainAsset::preset_highland_valley();
        // Force a ridge across x = 0 so carving clearly lowers the roadbed.
        for iz in 0..terrain.depth as usize {
            for ix in 0..terrain.width as usize {
                let p = terrain.vertex_xz(ix, iz);
                let idx = terrain.grid_index(ix, iz);
                terrain.heights[idx] = 8.0 + (p.x * 0.25).cos() * 2.0;
                terrain.splat_weights[idx] = [1.0, 0.0, 0.0, 0.0];
            }
        }
        let initial_far_h = terrain.sample_height(15.0, 0.0);
        let road = Spline3D {
            name: "Flat Road".to_string(),
            kind: SplineKind::Road,
            closed: false,
            points: vec![
                SplineControlPoint {
                    position: Vec3::new(0.0, 4.0, 18.0),
                    width: 4.0,
                    roll: 0.0,
                },
                SplineControlPoint {
                    position: Vec3::new(0.0, 4.0, 0.0),
                    width: 4.0,
                    roll: 0.0,
                },
                SplineControlPoint {
                    position: Vec3::new(0.0, 4.0, -18.0),
                    width: 4.0,
                    roll: 0.0,
                },
            ],
        };
        road.carve_into_terrain(&mut terrain, 3.0, 1);

        let road_h = terrain.sample_height(0.0, 0.0);
        let far_h = terrain.sample_height(15.0, 0.0);
        assert!(
            (road_h - 4.0).abs() < 0.15,
            "expected carved bed ~4.0, got {road_h}"
        );
        assert!(
            (far_h - initial_far_h).abs() < 1e-5,
            "expected untouched hillside ({initial_far_h}), got {far_h}"
        );

        let road_splat = terrain.sample_splat(0.0, 0.0);
        assert!(
            road_splat[1] > 0.95,
            "expected dirt layer 1 on roadbed, got {road_splat:?}"
        );
    }

    #[test]
    fn foliage_gpu_layout_is_exact_64_bytes() {
        assert_eq!(std::mem::size_of::<GpuFoliageInstance>(), 64);
        let inst = FoliageInstance {
            position: Vec3::new(3.0, 4.5, -7.25),
            rotation: Quat::from_rotation_y(0.75),
            scale: Vec3::new(1.1, 1.4, 0.9),
            species_index: 2,
            color_tint: [0.8, 0.9, 0.7, 1.0],
            wind_phase: 2.3,
        };
        let gpu = inst.to_gpu();
        let bytes = bytes_of(&gpu);
        assert_eq!(bytes.len(), 64);
        let decoded: &GpuFoliageInstance = from_bytes(bytes);
        assert_eq!(decoded.pos_scale, [3.0, 4.5, -7.25, 1.4]);
        assert!((decoded.params[0] - 2.3).abs() < 1e-6);
        assert_eq!([decoded.params[1], decoded.params[2], decoded.params[3]], [1.1, 1.4, 0.9]);
    }

    #[test]
    fn foliage_scatter_grounds_instances_and_respects_road_clearance() {
        let terrain = TerrainAsset::preset_highland_valley();
        let mut road = Spline3D::preset_valley_road(&terrain);
        road.conform_to_terrain(&terrain, 0.05);
        let palette = default_foliage_palette();

        let a = scatter_foliage(&terrain, &palette, &[road.clone()], 1.0, 42);
        let b = scatter_foliage(&terrain, &palette, &[road.clone()], 1.0, 42);
        assert_eq!(a.len(), b.len());
        assert!(!a.is_empty(), "expected foliage instances");

        for (ia, ib) in a.iter().zip(&b) {
            assert_eq!(ia.position, ib.position);
            assert_eq!(ia.species_index, ib.species_index);
        }

        let (min_b, max_b) = terrain.world_bounds();
        for inst in &a {
            let sp = &palette[inst.species_index as usize];
            assert!(inst.position.x >= min_b.x && inst.position.x <= max_b.x);
            assert!(inst.position.z >= min_b.y && inst.position.z <= max_b.y);
            let h = terrain.sample_height(inst.position.x, inst.position.z);
            assert!(
                (inst.position.y - h).abs() < 1e-4,
                "instance not grounded: {} vs {h}",
                inst.position.y
            );
            assert!(inst.position.y >= sp.min_height && inst.position.y <= sp.max_height);
            let n = terrain.sample_normal(inst.position.x, inst.position.z);
            let slope_deg = n.y.clamp(-1.0, 1.0).acos().to_degrees();
            assert!(slope_deg <= sp.max_slope_deg + 1e-3);
            let dist = road.distance_to_xz(Vec2::new(inst.position.x, inst.position.z));
            assert!(
                dist >= sp.road_clearance - 1e-4,
                "instance violated road clearance: {dist} < {}",
                sp.road_clearance
            );
        }
    }

    #[test]
    fn all_foliage_species_meshes_are_valid_and_grounded() {
        assert_eq!(FoliageKind::ALL.len(), 5);
        for kind in FoliageKind::ALL {
            let mesh = build_foliage_species_mesh(kind);
            assert_valid_mesh(&mesh, &format!("foliage_{kind:?}"));
            assert!(
                mesh.aabb.min.y >= -0.05 && mesh.aabb.min.y <= 0.15,
                "{kind:?}: expected base near y=0, got {}",
                mesh.aabb.min.y
            );
            assert!(mesh.aabb.max.y > 0.5, "{kind:?}: expected positive height");
        }
    }

    #[test]
    fn world_partition_streams_loads_and_unloads_cells_async() {
        let terrain = TerrainAsset::preset_highland_valley();
        let mut road = Spline3D::preset_valley_road(&terrain);
        road.conform_to_terrain(&terrain, 0.05);
        let palette = default_foliage_palette();

        let mut grid = WorldPartitionGrid::new(WorldPartitionConfig {
            cell_size: 16.0,
            load_radius: 18.0,
            unload_radius: 26.0,
            max_concurrent_loads: 2,
        });

        let mut received = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            let batch = grid.update_streaming(&[Vec3::ZERO], &terrain, &palette, &[road.clone()], 7);
            received.extend(batch);
            let st = grid.stats();
            if st.loaded_cells == 4 && st.loading_cells == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }

        let stats = grid.stats();
        assert_eq!(stats.loaded_cells, 4, "expected 4 central cells loaded: {stats:?}");
        assert_eq!(stats.loading_cells, 0);
        assert!(stats.unloaded_cells >= 12);
        assert_eq!(stats.total_loads_completed, 4);
        assert_eq!(received.len(), 4);
        for payload in &received {
            let tm = payload.terrain_mesh.as_ref().expect("terrain mesh present");
            assert_valid_mesh(tm, "partition_cell_terrain");
            assert_eq!(
                payload.entity_count,
                payload.foliage.len() as u32 + 1
            );
            assert!(payload.build_ms >= 0.0);
        }

        // Move streaming source far away to trigger unload.
        let _ = grid.update_streaming(
            &[Vec3::new(500.0, 0.0, 500.0)],
            &terrain,
            &palette,
            &[road],
            7,
        );
        let unloaded = grid.unloaded_since_last();
        assert_eq!(unloaded.len(), 4);
        assert_eq!(grid.stats().loaded_cells, 0);
        assert!(grid.unloaded_since_last().is_empty());
        assert!(!grid.cell_states().is_empty());
    }

    #[test]
    fn hydraulic_and_thermal_erosion_and_brushes_behave_deterministically() {
        let mut t1 = TerrainAsset::preset_highland_valley();
        let mut t2 = t1.clone();
        let orig = t1.heights.clone();

        assert!(t1.erode_hydraulic(600, 42, 1.2));
        assert!(t2.erode_hydraulic(600, 42, 1.2));
        assert_eq!(t1.heights, t2.heights, "hydraulic erosion must be deterministic");
        assert_ne!(t1.heights, orig);
        assert!(t1.heights.iter().all(|h| h.is_finite() && *h >= 0.0 && *h <= t1.max_height));

        // Build a sharp spike to verify thermal talus relaxation reduces peak height.
        let mut spike = TerrainAsset::preset_highland_valley();
        let center_idx = (spike.depth as usize / 2) * spike.width as usize + (spike.width as usize / 2);
        spike.heights.fill(2.0);
        spike.heights[center_idx] = 14.0;
        assert!(spike.erode_thermal(10, 0.35, 0.4));
        assert!(spike.heights[center_idx] < 14.0, "thermal erosion should lower steep spike");
        assert!(spike.heights.iter().all(|h| h.is_finite() && *h >= 0.0 && *h <= spike.max_height));

        // Brush-level erosion works cleanly.
        let mut brushed = TerrainAsset::preset_highland_valley();
        assert!(brushed.apply_brush(
            Vec2::new(6.0, -4.0),
            SculptBrush {
                kind: SculptBrushKind::HydraulicErode,
                radius: 8.0,
                strength: 4.0,
                falloff: BrushFalloff::Smoothstep,
            },
            0.25,
        ));
        assert!(brushed.apply_brush(
            Vec2::new(-8.0, 2.0),
            SculptBrush {
                kind: SculptBrushKind::ThermalErode,
                radius: 8.0,
                strength: 4.0,
                falloff: BrushFalloff::Smoothstep,
            },
            0.25,
        ));
    }

    #[test]
    fn terrain_history_undo_redo_restores_exact_state_and_caps_stack() {
        let mut terrain = TerrainAsset::preset_highland_valley();
        let mut history = TerrainHistory::new();
        let snap0 = TerrainSnapshot::capture(&terrain);

        history.push(snap0.clone());
        terrain.apply_brush(
            Vec2::ZERO,
            SculptBrush {
                kind: SculptBrushKind::Raise,
                radius: 6.0,
                strength: 6.0,
                falloff: BrushFalloff::Smoothstep,
            },
            0.5,
        );
        let snap1 = TerrainSnapshot::capture(&terrain);
        assert_ne!(snap0.heights, snap1.heights);

        assert!(history.undo(&mut terrain));
        assert_eq!(terrain.heights, snap0.heights);
        assert_eq!(terrain.splat_weights, snap0.splat_weights);
        assert!(history.can_redo());

        assert!(history.redo(&mut terrain));
        assert_eq!(terrain.heights, snap1.heights);
        assert!(!history.can_redo());

        for i in 0..40 {
            let mut s = snap0.clone();
            s.heights[0] = i as f32 * 0.1;
            history.push(s);
        }
        assert_eq!(history.undo_len(), 32);
    }
}
