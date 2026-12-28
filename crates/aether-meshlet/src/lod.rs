//! Frustum extraction, screen-space LOD selection, CPU reference culling, and debug cluster colors.

use glam::{Mat3, Mat4, Vec3, Vec4};

use crate::types::MeshletMesh;

/// Extracts six normalized inward-pointing frustum planes `[left, right, bottom, top, near, far]`
/// using the Gribb-Hartmann method for WebGPU `[0, 1]` NDC depth clip space.
///
/// For any world-space point `p`, `plane.truncate().dot(p) + plane.w >= 0.0` indicates the point
/// lies inside or on that half-space.
pub fn extract_frustum_planes(view_proj: Mat4) -> [Vec4; 6] {
    let r0 = view_proj.row(0);
    let r1 = view_proj.row(1);
    let r2 = view_proj.row(2);
    let r3 = view_proj.row(3);

    let raw = [
        r3 + r0, // left:   x >= -w
        r3 - r0, // right:  x <=  w
        r3 + r1, // bottom: y >= -w
        r3 - r1, // top:    y <=  w
        r2,      // near:   z >=  0  (WebGPU [0, 1] depth)
        r3 - r2, // far:    z <=  w
    ];

    raw.map(|plane| {
        let len = plane.truncate().length();
        if len > 1e-8 && len.is_finite() {
            plane / len
        } else {
            plane
        }
    })
}

/// Selects the coarsest LOD level whose projected screen-space geometric error does not exceed
/// `max_pixel_error`.
pub fn select_lod_level(
    mesh: &MeshletMesh,
    model_scale: f32,
    distance: f32,
    fov_y_rad: f32,
    viewport_height_px: f32,
    max_pixel_error: f32,
) -> u32 {
    if mesh.lod_levels.is_empty() {
        return 0;
    }
    if mesh.lod_levels.len() == 1 || !distance.is_finite() || distance <= 1e-4 {
        return mesh.lod_levels[0].level;
    }

    let scale = if model_scale.is_finite() {
        model_scale.abs()
    } else {
        1.0
    };
    let half_tan = (fov_y_rad.clamp(0.01, std::f32::consts::PI - 0.01) * 0.5).tan();
    let proj_scale = viewport_height_px.max(1.0) / (2.0 * half_tan);
    let budget = max_pixel_error.max(0.0);

    for lod in mesh.lod_levels.iter().rev() {
        let world_error = lod.geometric_error * scale;
        let pixel_error = (world_error / distance) * proj_scale;
        if pixel_error <= budget {
            return lod.level;
        }
    }

    mesh.lod_levels[0].level
}

/// CPU reference frustum and normal-cone backface culler matching `gpu_cull.wgsl`.
///
/// Returns global indices into [`MeshletMesh::meshlets`] (and [`MeshletMesh::bounds`]) for all
/// surviving meshlets at `lod_level` (clamped to the coarsest available level if `lod_level`
/// exceeds the mesh's LOD count).
pub fn select_visible_meshlets(
    mesh: &MeshletMesh,
    lod_level: u32,
    frustum_planes: &[Vec4; 6],
    model: Mat4,
    camera_pos: Vec3,
) -> Vec<usize> {
    let Some(lod) = mesh
        .lod_levels
        .iter()
        .find(|l| l.level == lod_level)
        .or_else(|| mesh.lod_levels.last())
    else {
        return Vec::new();
    };

    let upper = Mat3::from_mat4(model);
    let det = upper.determinant();
    let normal_mat = if det.is_finite() && det > 1e-8 {
        Some(upper.inverse().transpose())
    } else {
        None
    };

    let max_scale = model
        .x_axis
        .truncate()
        .length()
        .max(model.y_axis.truncate().length())
        .max(model.z_axis.truncate().length());

    let mut visible = Vec::with_capacity(lod.meshlet_range.len());
    for meshlet_idx in lod.meshlet_range.clone() {
        let b = &mesh.bounds[meshlet_idx];
        let local_center = Vec3::new(b.center_radius[0], b.center_radius[1], b.center_radius[2]);
        let world_center = model.transform_point3(local_center);
        let world_radius = (b.center_radius[3] * max_scale).max(0.0);

        // Frustum sphere rejection against all 6 normalized inward planes.
        let mut inside_frustum = true;
        for plane in frustum_planes {
            if plane.truncate().dot(world_center) + plane.w < -world_radius {
                inside_frustum = false;
                break;
            }
        }
        if !inside_frustum {
            continue;
        }

        // Perspective normal-cone backface rejection (meshoptimizer bounding-sphere formula).
        let cone_cutoff = b.cone_axis_cutoff[3];
        if let Some(nmat) = normal_mat {
            if cone_cutoff.is_finite() && cone_cutoff < 1.0 {
                let local_axis = Vec3::new(
                    b.cone_axis_cutoff[0],
                    b.cone_axis_cutoff[1],
                    b.cone_axis_cutoff[2],
                );
                let world_axis = (nmat * local_axis).normalize_or_zero();
                if world_axis.length_squared() > 1e-8 {
                    let to_center = world_center - camera_pos;
                    let dist = to_center.length();
                    if dist > world_radius && world_axis.dot(to_center) >= cone_cutoff * dist + world_radius {
                        continue;
                    }
                }
            }
        }

        visible.push(meshlet_idx);
    }

    visible
}

/// Deterministic vibrant Nanite-style pastel RGB color hash (`[0.0, 1.0]`) for a cluster ID.
pub fn cluster_debug_color(cluster_id: u32) -> [f32; 3] {
    let h0 = hash_u32(cluster_id.wrapping_mul(0x9E37_79B1) ^ 0xA3C5_9AC3);
    let h1 = hash_u32(h0 ^ 0x517C_C1B7);
    let h2 = hash_u32(h1 ^ 0x85EB_CA6B);

    let hue = (h0 as f32) / (u32::MAX as f32);
    let sat = 0.52 + 0.20 * ((h1 as f32) / (u32::MAX as f32));
    let val = 0.78 + 0.18 * ((h2 as f32) / (u32::MAX as f32));
    hsv_to_rgb(hue, sat, val)
}

fn hash_u32(mut x: u32) -> u32 {
    x = x.wrapping_add(0x7ED5_5D16);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h6 = h.rem_euclid(1.0) * 6.0;
    let sector = h6.floor() as u32;
    let f = h6 - sector as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match sector {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}
