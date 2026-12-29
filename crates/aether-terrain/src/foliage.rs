//! Procedural foliage scattering, 64-byte GPU instance packing, and stylized low-poly species meshes.

use std::f32::consts::{PI, TAU};

use aether_assets::{MeshData, Vertex3D};
use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::heightmap::TerrainAsset;
use crate::spline::Spline3D;

/// Archetype of procedural foliage or ground scatter prop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FoliageKind {
    PineTree,
    OakTree,
    Shrub,
    GrassTuft,
    Boulder,
}

impl FoliageKind {
    /// All built-in foliage archetypes in canonical palette order.
    pub const ALL: [FoliageKind; 5] = [
        Self::PineTree,
        Self::OakTree,
        Self::Shrub,
        Self::GrassTuft,
        Self::Boulder,
    ];
}

/// Biome placement rules and visual tint parameters for one scatter species.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FoliageSpecies {
    pub name: String,
    pub kind: FoliageKind,
    pub min_height: f32,
    pub max_height: f32,
    pub max_slope_deg: f32,
    pub min_scale: f32,
    pub max_scale: f32,
    pub density: f32,
    pub tint_a: [f32; 4],
    pub tint_b: [f32; 4],
    pub road_clearance: f32,
}

/// CPU-side placed foliage instance with full transform and animation phase.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FoliageInstance {
    pub position: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
    pub species_index: u32,
    pub color_tint: [f32; 4],
    pub wind_phase: f32,
}

/// Tightly packed 64-byte GPU instance record matching WGSL instanced foliage shaders.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuFoliageInstance {
    pub pos_scale: [f32; 4],
    pub rot_quat: [f32; 4],
    pub color_tint: [f32; 4],
    pub params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuFoliageInstance>() == 64);

impl FoliageInstance {
    /// Packs this CPU instance into the 64-byte [`GpuFoliageInstance`] layout.
    pub fn to_gpu(&self) -> GpuFoliageInstance {
        let max_scale = self.scale.x.max(self.scale.y).max(self.scale.z);
        let q = self.rotation.normalize();
        GpuFoliageInstance {
            pos_scale: [self.position.x, self.position.y, self.position.z, max_scale],
            rot_quat: [q.x, q.y, q.z, q.w],
            color_tint: self.color_tint,
            params: [self.wind_phase, self.scale.x, self.scale.y, self.scale.z],
        }
    }
}

/// Returns the default 5-species Highland Valley foliage palette.
pub fn default_foliage_palette() -> Vec<FoliageSpecies> {
    vec![
        FoliageSpecies {
            name: "Alpine Pine".to_string(),
            kind: FoliageKind::PineTree,
            min_height: 2.2,
            max_height: 11.8,
            max_slope_deg: 36.0,
            min_scale: 0.78,
            max_scale: 1.38,
            density: 0.045,
            tint_a: [0.82, 0.94, 0.80, 1.0],
            tint_b: [1.02, 1.08, 0.96, 1.0],
            road_clearance: 3.1,
        },
        FoliageSpecies {
            name: "Valley Oak".to_string(),
            kind: FoliageKind::OakTree,
            min_height: 1.2,
            max_height: 6.4,
            max_slope_deg: 24.0,
            min_scale: 0.82,
            max_scale: 1.26,
            density: 0.022,
            tint_a: [0.88, 0.96, 0.78, 1.0],
            tint_b: [1.06, 1.04, 0.82, 1.0],
            road_clearance: 3.6,
        },
        FoliageSpecies {
            name: "Meadow Shrub".to_string(),
            kind: FoliageKind::Shrub,
            min_height: 1.0,
            max_height: 8.8,
            max_slope_deg: 34.0,
            min_scale: 0.65,
            max_scale: 1.25,
            density: 0.075,
            tint_a: [0.76, 0.92, 0.72, 1.0],
            tint_b: [1.02, 1.06, 0.84, 1.0],
            road_clearance: 2.3,
        },
        FoliageSpecies {
            name: "Grass Tuft".to_string(),
            kind: FoliageKind::GrassTuft,
            min_height: 0.5,
            max_height: 8.2,
            max_slope_deg: 38.0,
            min_scale: 0.65,
            max_scale: 1.35,
            density: 0.24,
            tint_a: [0.78, 0.95, 0.68, 1.0],
            tint_b: [1.08, 1.06, 0.76, 1.0],
            road_clearance: 1.85,
        },
        FoliageSpecies {
            name: "Highland Boulder".to_string(),
            kind: FoliageKind::Boulder,
            min_height: 1.5,
            max_height: 15.2,
            max_slope_deg: 58.0,
            min_scale: 0.55,
            max_scale: 1.55,
            density: 0.018,
            tint_a: [0.80, 0.80, 0.82, 1.0],
            tint_b: [1.05, 1.01, 0.95, 1.0],
            road_clearance: 2.6,
        },
    ]
}

/// Deterministically scatters foliage instances across the entire `terrain` surface.
pub fn scatter_foliage(
    terrain: &TerrainAsset,
    species: &[FoliageSpecies],
    road_exclusions: &[Spline3D],
    density_scale: f32,
    seed: u64,
) -> Vec<FoliageInstance> {
    let (bounds_min, bounds_max) = terrain.world_bounds();
    scatter_foliage_in_bounds(
        terrain,
        species,
        road_exclusions,
        bounds_min,
        bounds_max,
        density_scale,
        seed,
    )
}

/// Deterministically scatters foliage instances within `[bounds_min, bounds_max]` using
/// global integer grid hashing so adjacent World Partition cells match seamlessly.
pub fn scatter_foliage_in_bounds(
    terrain: &TerrainAsset,
    species: &[FoliageSpecies],
    road_exclusions: &[Spline3D],
    bounds_min: Vec2,
    bounds_max: Vec2,
    density_scale: f32,
    seed: u64,
) -> Vec<FoliageInstance> {
    if species.is_empty() || !density_scale.is_finite() || density_scale <= 0.0 {
        return Vec::new();
    }
    let (t_min, t_max) = terrain.world_bounds();
    let min_x = bounds_min.x.max(t_min.x);
    let min_z = bounds_min.y.max(t_min.y);
    let max_x = bounds_max.x.min(t_max.x);
    let max_z = bounds_max.y.min(t_max.y);
    if min_x >= max_x || min_z >= max_z {
        return Vec::new();
    }

    let cell_size = 2.0_f32;
    let cell_area = cell_size * cell_size;
    let cx0 = (min_x / cell_size).floor() as i32;
    let cz0 = (min_z / cell_size).floor() as i32;
    let cx1 = (max_x / cell_size).ceil() as i32;
    let cz1 = (max_z / cell_size).ceil() as i32;

    let mut instances = Vec::new();
    for (sp_idx, sp) in species.iter().enumerate() {
        let effective_density = (sp.density * density_scale).max(0.0);
        if effective_density <= 0.0 {
            continue;
        }
        let expected_per_cell = effective_density * cell_area;
        let base_slots = expected_per_cell.floor() as u32;
        let frac_prob = expected_per_cell - base_slots as f32;

        for cz in cz0..cz1 {
            for cx in cx0..cx1 {
                let mut h = hash_cell(seed, sp_idx as u32, cx, cz);
                let extra = if next_unit(&mut h) < frac_prob { 1 } else { 0 };
                let slots = base_slots + extra;

                for slot in 0..slots {
                    let mut sh = mix64(h ^ (slot as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let jx = next_unit(&mut sh);
                    let jz = next_unit(&mut sh);
                    let x = (cx as f32 + jx) * cell_size;
                    let z = (cz as f32 + jz) * cell_size;

                    // Half-open ownership avoids duplicate instances along shared cell borders.
                    if x < min_x || x >= max_x || z < min_z || z >= max_z {
                        continue;
                    }

                    let y = terrain.sample_height(x, z);
                    if y < sp.min_height || y > sp.max_height {
                        continue;
                    }

                    let normal = terrain.sample_normal(x, z);
                    let slope_deg = normal.y.clamp(-1.0, 1.0).acos().to_degrees();
                    if slope_deg > sp.max_slope_deg {
                        continue;
                    }

                    // Splat-aware natural filtering.
                    let splat = terrain.sample_splat(x, z);
                    let splat_keep = match sp.kind {
                        FoliageKind::PineTree | FoliageKind::OakTree => {
                            if splat[3] > 0.65 || splat[2] > 0.72 {
                                0.0
                            } else {
                                (splat[0] * 1.15 + splat[1] * 0.45).clamp(0.15, 1.0)
                            }
                        }
                        FoliageKind::Shrub | FoliageKind::GrassTuft => {
                            if splat[3] > 0.55 || splat[2] > 0.68 {
                                0.0
                            } else {
                                (splat[0] * 1.2 + splat[1] * 0.35).clamp(0.1, 1.0)
                            }
                        }
                        FoliageKind::Boulder => {
                            (0.25 + splat[2] * 0.95 + splat[1] * 0.25).clamp(0.25, 1.0)
                        }
                    };
                    if next_unit(&mut sh) > splat_keep {
                        continue;
                    }

                    let xz = Vec2::new(x, z);
                    if sp.road_clearance > 0.0
                        && road_exclusions
                            .iter()
                            .any(|road| road.distance_to_xz(xz) < sp.road_clearance)
                    {
                        continue;
                    }

                    let yaw = next_unit(&mut sh) * TAU;
                    let tilt_strength = match sp.kind {
                        FoliageKind::PineTree | FoliageKind::OakTree => 0.12,
                        FoliageKind::Shrub | FoliageKind::GrassTuft => 0.45,
                        FoliageKind::Boulder => 0.65,
                    };
                    let align_q = Quat::from_rotation_arc(Vec3::Y, normal);
                    let rotation = (Quat::IDENTITY.slerp(align_q, tilt_strength)
                        * Quat::from_rotation_y(yaw))
                    .normalize();

                    let lo = sp.min_scale.min(sp.max_scale).max(0.05);
                    let hi = sp.min_scale.max(sp.max_scale).max(lo);
                    let base_s = lo + (hi - lo) * next_unit(&mut sh);
                    let sx = base_s * (0.90 + 0.20 * next_unit(&mut sh));
                    let sy = base_s * (0.88 + 0.24 * next_unit(&mut sh));
                    let sz = base_s * (0.90 + 0.20 * next_unit(&mut sh));

                    let tint_t = next_unit(&mut sh);
                    let color_tint = [
                        sp.tint_a[0] + (sp.tint_b[0] - sp.tint_a[0]) * tint_t,
                        sp.tint_a[1] + (sp.tint_b[1] - sp.tint_a[1]) * tint_t,
                        sp.tint_a[2] + (sp.tint_b[2] - sp.tint_a[2]) * tint_t,
                        sp.tint_a[3] + (sp.tint_b[3] - sp.tint_a[3]) * tint_t,
                    ];
                    let wind_phase = next_unit(&mut sh) * TAU;

                    instances.push(FoliageInstance {
                        position: Vec3::new(x, y, z),
                        rotation,
                        scale: Vec3::new(sx, sy, sz),
                        species_index: sp_idx as u32,
                        color_tint,
                        wind_phase,
                    });
                }
            }
        }
    }

    instances
}

/// Builds a stylized low-poly procedural mesh grounded at `y = 0.0` with linear vertex colors.
pub fn build_foliage_species_mesh(kind: FoliageKind) -> MeshData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    match kind {
        FoliageKind::PineTree => {
            // Tapered bark trunk.
            push_frustum(
                &mut vertices,
                &mut indices,
                Vec3::new(0.0, 0.0, 0.0),
                0.24,
                0.10,
                2.0,
                7,
                [0.18, 0.11, 0.06, 1.0],
                [0.24, 0.15, 0.08, 1.0],
                true,
            );
            // 4 stacked pine needle cone tiers.
            let tiers = [
                (1.15, 1.48, 0.04, 1.45, [0.05, 0.19, 0.08, 1.0], [0.09, 0.28, 0.12, 1.0]),
                (2.05, 1.24, 0.03, 1.35, [0.06, 0.21, 0.09, 1.0], [0.11, 0.32, 0.14, 1.0]),
                (2.90, 0.96, 0.02, 1.25, [0.07, 0.24, 0.10, 1.0], [0.13, 0.36, 0.16, 1.0]),
                (3.70, 0.68, 0.00, 1.35, [0.09, 0.27, 0.12, 1.0], [0.16, 0.42, 0.19, 1.0]),
            ];
            for (base_y, r_bot, r_top, h, c_bot, c_top) in tiers {
                push_frustum(
                    &mut vertices,
                    &mut indices,
                    Vec3::new(0.0, base_y, 0.0),
                    r_bot,
                    r_top,
                    h,
                    8,
                    c_bot,
                    c_top,
                    true,
                );
            }
        }
        FoliageKind::OakTree => {
            // Flared trunk base + upper column.
            push_frustum(
                &mut vertices,
                &mut indices,
                Vec3::new(0.0, 0.0, 0.0),
                0.36,
                0.22,
                1.0,
                8,
                [0.19, 0.13, 0.07, 1.0],
                [0.26, 0.17, 0.09, 1.0],
                true,
            );
            push_frustum(
                &mut vertices,
                &mut indices,
                Vec3::new(0.0, 0.95, 0.0),
                0.22,
                0.15,
                1.45,
                7,
                [0.25, 0.16, 0.09, 1.0],
                [0.29, 0.20, 0.11, 1.0],
                false,
            );
            // Multi-lobe canopy.
            let lobes = [
                (Vec3::new(0.0, 3.25, 0.0), 1.38, 1.15),
                (Vec3::new(0.95, 2.75, 0.35), 0.95, 0.80),
                (Vec3::new(-0.92, 2.82, 0.28), 0.92, 0.78),
                (Vec3::new(0.15, 2.88, -0.88), 0.94, 0.80),
                (Vec3::new(-0.22, 2.95, 0.85), 0.88, 0.74),
            ];
            for (center, rxz, ry) in lobes {
                push_faceted_lobe(
                    &mut vertices,
                    &mut indices,
                    center,
                    Vec3::new(rxz, ry, rxz),
                    [0.09, 0.24, 0.06, 1.0],
                    [0.24, 0.48, 0.12, 1.0],
                    0.12,
                    11,
                );
            }
        }
        FoliageKind::Shrub => {
            let lobes = [
                (Vec3::new(0.0, 0.42, 0.0), Vec3::new(0.62, 0.46, 0.58)),
                (Vec3::new(0.40, 0.30, 0.22), Vec3::new(0.42, 0.33, 0.40)),
                (Vec3::new(-0.36, 0.32, -0.18), Vec3::new(0.44, 0.35, 0.42)),
                (Vec3::new(0.05, 0.28, -0.34), Vec3::new(0.38, 0.30, 0.36)),
            ];
            for (i, (center, radii)) in lobes.into_iter().enumerate() {
                push_faceted_lobe(
                    &mut vertices,
                    &mut indices,
                    center,
                    radii,
                    [0.07, 0.20, 0.06, 1.0],
                    [0.20, 0.44, 0.11, 1.0],
                    0.14,
                    29 + i as u32 * 7,
                );
            }
        }
        FoliageKind::GrassTuft => {
            let blade_count = 7_usize;
            for i in 0..blade_count {
                let angle = i as f32 / blade_count as f32 * TAU + (i % 2) as f32 * 0.21;
                let dir = Vec3::new(angle.cos(), 0.0, angle.sin());
                let side = Vec3::new(-angle.sin(), 0.0, angle.cos());
                let base_r = 0.05 + (i % 3) as f32 * 0.04;
                let h = 0.52 + (i % 3) as f32 * 0.14;
                let lean = 0.18 + (i % 2) as f32 * 0.10;
                let half_w = 0.048;

                let p0 = dir * base_r - side * half_w;
                let p1 = dir * base_r + side * half_w;
                let p2 = dir * (base_r + lean * 0.52) + Vec3::Y * (h * 0.58) + side * (half_w * 0.6);
                let p3 = dir * (base_r + lean * 0.52) + Vec3::Y * (h * 0.58) - side * (half_w * 0.6);
                let tip = dir * (base_r + lean) + Vec3::Y * h;

                let base_col = [0.08, 0.22, 0.05, 1.0];
                let mid_col = [0.18, 0.40, 0.09, 1.0];
                let tip_col = [0.34, 0.56, 0.14, 1.0];

                // Front and back faces so thin blades remain visible from every angle.
                push_double_sided_tri(&mut vertices, &mut indices, p0, p1, p2, base_col, base_col, mid_col);
                push_double_sided_tri(&mut vertices, &mut indices, p0, p2, p3, base_col, mid_col, mid_col);
                push_double_sided_tri(&mut vertices, &mut indices, p3, p2, tip, mid_col, mid_col, tip_col);
            }
        }
        FoliageKind::Boulder => {
            push_faceted_lobe(
                &mut vertices,
                &mut indices,
                Vec3::new(0.0, 0.42, 0.0),
                Vec3::new(0.68, 0.50, 0.56),
                [0.20, 0.20, 0.21, 1.0],
                [0.44, 0.42, 0.39, 1.0],
                0.24,
                73,
            );
            push_faceted_lobe(
                &mut vertices,
                &mut indices,
                Vec3::new(0.32, 0.22, 0.24),
                Vec3::new(0.34, 0.26, 0.30),
                [0.18, 0.18, 0.19, 1.0],
                [0.36, 0.34, 0.31, 1.0],
                0.22,
                91,
            );
        }
    }

    let mut mesh = MeshData::new(vertices, indices);
    mesh.compute_tangents();
    mesh.compute_aabb();
    mesh
}

#[allow(clippy::too_many_arguments)]
fn push_frustum(
    vertices: &mut Vec<Vertex3D>,
    indices: &mut Vec<u32>,
    base_center: Vec3,
    r_bot: f32,
    r_top: f32,
    height: f32,
    segments: u32,
    color_bot: [f32; 4],
    color_top: [f32; 4],
    cap_bottom: bool,
) {
    let segs = segments.max(3);
    let top_center = base_center + Vec3::Y * height;

    for i in 0..segs {
        let a0 = i as f32 / segs as f32 * TAU;
        let a1 = (i + 1) as f32 / segs as f32 * TAU;
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();

        let b0 = base_center + Vec3::new(c0 * r_bot, 0.0, s0 * r_bot);
        let b1 = base_center + Vec3::new(c1 * r_bot, 0.0, s1 * r_bot);
        let t0 = top_center + Vec3::new(c0 * r_top, 0.0, s0 * r_top);
        let t1 = top_center + Vec3::new(c1 * r_top, 0.0, s1 * r_top);

        let mid_dir = Vec3::new((c0 + c1) * 0.5, 0.0, (s0 + s1) * 0.5).normalize_or(Vec3::X);
        if r_top > 1e-4 {
            push_outward_tri(vertices, indices, b0, t0, t1, mid_dir, color_bot, color_top, color_top);
            push_outward_tri(vertices, indices, b0, t1, b1, mid_dir, color_bot, color_top, color_bot);
        } else {
            push_outward_tri(vertices, indices, b0, top_center, b1, mid_dir, color_bot, color_top, color_bot);
        }

        if cap_bottom {
            push_outward_tri(
                vertices,
                indices,
                base_center,
                b0,
                b1,
                Vec3::NEG_Y,
                color_bot,
                color_bot,
                color_bot,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_faceted_lobe(
    vertices: &mut Vec<Vertex3D>,
    indices: &mut Vec<u32>,
    center: Vec3,
    radii: Vec3,
    color_bot: [f32; 4],
    color_top: [f32; 4],
    jitter: f32,
    seed: u32,
) {
    let rings = 4_usize;
    let slices = 7_usize;
    let mut grid = Vec::with_capacity((rings + 1) * slices);

    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let phi = v * PI;
        let sin_p = phi.sin();
        let cos_p = phi.cos();
        for s in 0..slices {
            let u = s as f32 / slices as f32;
            let theta = u * TAU;
            let dir = Vec3::new(sin_p * theta.cos(), cos_p, sin_p * theta.sin());
            let disp = if r == 0 || r == rings {
                1.0
            } else {
                let n = hash_unit(seed, r as u32 * 31 + s as u32) * 2.0 - 1.0;
                1.0 + n * jitter
            };
            let p = center + Vec3::new(dir.x * radii.x, dir.y * radii.y, dir.z * radii.z) * disp;
            // Gently flatten the underside below y = 0 so boulders/shrubs sit cleanly.
            let grounded_p = Vec3::new(p.x, p.y.max(0.0), p.z);
            grid.push(grounded_p);
        }
    }

    let lerp_col = |y: f32| -> [f32; 4] {
        let t = ((y - (center.y - radii.y)) / (2.0 * radii.y).max(1e-4)).clamp(0.0, 1.0);
        [
            color_bot[0] + (color_top[0] - color_bot[0]) * t,
            color_bot[1] + (color_top[1] - color_bot[1]) * t,
            color_bot[2] + (color_top[2] - color_bot[2]) * t,
            1.0,
        ]
    };

    for r in 0..rings {
        for s in 0..slices {
            let sn = (s + 1) % slices;
            let a = grid[r * slices + s];
            let b = grid[r * slices + sn];
            let c = grid[(r + 1) * slices + s];
            let d = grid[(r + 1) * slices + sn];

            if r != 0 {
                let out = ((a + b + d) / 3.0 - center).normalize_or(Vec3::Y);
                push_outward_tri(vertices, indices, a, b, d, out, lerp_col(a.y), lerp_col(b.y), lerp_col(d.y));
            }
            if r != rings - 1 {
                let out = ((a + d + c) / 3.0 - center).normalize_or(Vec3::Y);
                push_outward_tri(vertices, indices, a, d, c, out, lerp_col(a.y), lerp_col(d.y), lerp_col(c.y));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_outward_tri(
    vertices: &mut Vec<Vertex3D>,
    indices: &mut Vec<u32>,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    expected_outward: Vec3,
    c0: [f32; 4],
    c1: [f32; 4],
    c2: [f32; 4],
) {
    let raw_n = (p1 - p0).cross(p2 - p0);
    if raw_n.length_squared() <= 1e-10 {
        return;
    }
    let (v0, v1, v2, col0, col1, col2, n) = if raw_n.dot(expected_outward) >= 0.0 {
        (p0, p1, p2, c0, c1, c2, raw_n.normalize())
    } else {
        (p0, p2, p1, c0, c2, c1, (-raw_n).normalize())
    };
    let base = vertices.len() as u32;
    vertices.push(Vertex3D {
        position: v0.to_array(),
        normal: n.to_array(),
        tangent: [1.0, 0.0, 0.0, 1.0],
        uv: [0.0, 0.0],
        color: col0,
    });
    vertices.push(Vertex3D {
        position: v1.to_array(),
        normal: n.to_array(),
        tangent: [1.0, 0.0, 0.0, 1.0],
        uv: [1.0, 0.0],
        color: col1,
    });
    vertices.push(Vertex3D {
        position: v2.to_array(),
        normal: n.to_array(),
        tangent: [1.0, 0.0, 0.0, 1.0],
        uv: [0.5, 1.0],
        color: col2,
    });
    indices.extend_from_slice(&[base, base + 1, base + 2]);
}

#[allow(clippy::too_many_arguments)]
fn push_double_sided_tri(
    vertices: &mut Vec<Vertex3D>,
    indices: &mut Vec<u32>,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    c0: [f32; 4],
    c1: [f32; 4],
    c2: [f32; 4],
) {
    let n = (p1 - p0).cross(p2 - p0).normalize_or(Vec3::Z);
    push_outward_tri(vertices, indices, p0, p1, p2, n, c0, c1, c2);
    push_outward_tri(vertices, indices, p0, p2, p1, -n, c0, c2, c1);
}

fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn hash_cell(seed: u64, species_idx: u32, cx: i32, cz: i32) -> u64 {
    let a = (cx as u32 as u64) << 32 | (cz as u32 as u64);
    mix64(seed ^ a ^ (species_idx as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93))
}

fn next_unit(state: &mut u64) -> f32 {
    *state = mix64(*state);
    ((*state >> 40) as u32 as f32) / ((1_u32 << 24) as f32)
}

fn hash_unit(seed: u32, id: u32) -> f32 {
    let mut s = mix64((seed as u64) << 32 | id as u64);
    next_unit(&mut s)
}
