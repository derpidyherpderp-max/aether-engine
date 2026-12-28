//! Meshlet clustering and iterative multi-LOD simplification builder powered by `meshopt`.

use aether_assets::{MeshData, Vertex3D};
use glam::Vec3;
use meshopt::{SimplifyOptions, VertexDataAdapter};
use thiserror::Error;

use crate::types::{
    GpuMeshlet, GpuMeshletBounds, MeshletLodLevel, MeshletMesh, MAX_MESHLET_TRIANGLES,
    MAX_MESHLET_VERTICES,
};

/// Minimum triangle count required before attempting another LOD simplification step.
const MIN_SIMPLIFY_TRIANGLES: usize = 24;

/// Minimum triangle floor requested from the simplifier when reducing a mesh.
const MIN_TARGET_TRIANGLES: usize = 12;

/// Permissive relative error cap passed to `meshopt::simplify` so target ratios drive LOD steps.
const SIMPLIFY_TARGET_ERROR: f32 = 0.5;

/// Reference vertical FOV (radians) used to populate informational `min_dist`/`max_dist` bounds.
const REF_FOV_Y_RAD: f32 = std::f32::consts::FRAC_PI_3;

/// Reference viewport height (px) used to populate informational `min_dist`/`max_dist` bounds.
const REF_VIEWPORT_HEIGHT_PX: f32 = 720.0;

/// Reference screen-space error budget (px) used to populate informational `min_dist`/`max_dist`.
const REF_MAX_PIXEL_ERROR: f32 = 1.5;

/// Errors returned by [`build_meshlet_mesh`].
#[derive(Debug, Error)]
pub enum MeshletError {
    #[error("mesh contains no vertices or triangle indices")]
    EmptyMesh,
    #[error("mesh index count ({count}) is not a multiple of 3")]
    InvalidIndexCount { count: usize },
    #[error("mesh index {index} is out of bounds for {vertex_count} vertices")]
    IndexOutOfBounds { index: u32, vertex_count: usize },
    #[error("invalid meshlet build configuration: {0}")]
    InvalidConfig(String),
    #[error("failed to create meshopt vertex adapter: {0}")]
    VertexAdapter(String),
    #[error("meshlet builder produced no meshlets for non-empty mesh")]
    NoMeshletsGenerated,
}

/// Configuration parameters for [`build_meshlet_mesh`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MeshletBuildConfig {
    /// Maximum unique vertices per meshlet (`3..=256`).
    pub max_vertices: usize,
    /// Maximum triangles per meshlet (`4..=512`, divisible by 4).
    pub max_triangles: usize,
    /// Balance between cluster compactness (`0.0`) and normal-cone culling efficiency (`1.0`).
    pub cone_weight: f32,
    /// Maximum number of LOD levels to generate including LOD 0 (`>= 1`).
    pub max_lod_levels: u32,
}

impl Default for MeshletBuildConfig {
    fn default() -> Self {
        Self {
            max_vertices: MAX_MESHLET_VERTICES,
            max_triangles: MAX_MESHLET_TRIANGLES,
            cone_weight: 0.25,
            max_lod_levels: 4,
        }
    }
}

impl MeshletBuildConfig {
    fn validate(&self) -> Result<(), MeshletError> {
        if !(3..=256).contains(&self.max_vertices) {
            return Err(MeshletError::InvalidConfig(format!(
                "max_vertices ({}) must be in 3..=256",
                self.max_vertices
            )));
        }
        if !(4..=512).contains(&self.max_triangles) || !self.max_triangles.is_multiple_of(4) {
            return Err(MeshletError::InvalidConfig(format!(
                "max_triangles ({}) must be in 4..=512 and divisible by 4",
                self.max_triangles
            )));
        }
        if !self.cone_weight.is_finite() || !(0.0..=1.0).contains(&self.cone_weight) {
            return Err(MeshletError::InvalidConfig(format!(
                "cone_weight ({}) must be finite and in 0.0..=1.0",
                self.cone_weight
            )));
        }
        if self.max_lod_levels == 0 {
            return Err(MeshletError::InvalidConfig(
                "max_lod_levels must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// Builds a multi-LOD [`MeshletMesh`] from an indexed [`MeshData`].
///
/// LOD 0 preserves the input triangles clustered via `meshopt::build_meshlets`. Subsequent levels
/// iteratively simplify toward 50%, 25%, 12.5%, … of the base triangle count while at least
/// `24` triangles remain and simplification achieves a meaningful reduction (>= 10%).
pub fn build_meshlet_mesh(
    mesh: &MeshData,
    config: &MeshletBuildConfig,
) -> Result<MeshletMesh, MeshletError> {
    config.validate()?;

    if mesh.vertices.is_empty() || mesh.indices.is_empty() {
        return Err(MeshletError::EmptyMesh);
    }
    if !mesh.indices.len().is_multiple_of(3) {
        return Err(MeshletError::InvalidIndexCount {
            count: mesh.indices.len(),
        });
    }
    let vertex_count = mesh.vertices.len();
    if let Some(&bad_idx) = mesh.indices.iter().find(|&&i| i as usize >= vertex_count) {
        return Err(MeshletError::IndexOutOfBounds {
            index: bad_idx,
            vertex_count,
        });
    }

    let vertex_bytes: &[u8] = bytemuck::cast_slice(&mesh.vertices);
    let adapter = VertexDataAdapter::new(
        vertex_bytes,
        std::mem::size_of::<Vertex3D>(),
        std::mem::offset_of!(Vertex3D, position),
    )
    .map_err(|e| MeshletError::VertexAdapter(e.to_string()))?;

    let simplify_scale = meshopt::simplify_scale(&adapter).max(1e-6);
    let base_triangles = mesh.indices.len() / 3;

    let mut meshlets = Vec::new();
    let mut bounds = Vec::new();
    let mut meshlet_indices = Vec::new();
    let mut lod_levels = Vec::new();

    let mut current_indices = mesh.indices.clone();
    let mut cumulative_error = 0.0_f32;

    for lod in 0..config.max_lod_levels {
        if lod > 0 {
            let current_triangles = current_indices.len() / 3;
            if current_triangles < MIN_SIMPLIFY_TRIANGLES {
                break;
            }

            let ratio = 0.5_f32.powi(lod as i32);
            let target_triangles = ((base_triangles as f32 * ratio).round() as usize)
                .clamp(MIN_TARGET_TRIANGLES, current_triangles.saturating_sub(1));
            let target_index_count = target_triangles * 3;

            let mut step_rel_error = 0.0_f32;
            let simplified = meshopt::simplify(
                &current_indices,
                &adapter,
                target_index_count,
                SIMPLIFY_TARGET_ERROR,
                SimplifyOptions::None,
                Some(&mut step_rel_error),
            );

            let new_triangles = simplified.len() / 3;
            // Require at least ~10% triangle reduction so redundant LOD levels are omitted.
            if new_triangles == 0
                || !simplified.len().is_multiple_of(3)
                || new_triangles * 10 > current_triangles * 9
            {
                break;
            }

            let step_abs_error = if step_rel_error.is_finite() {
                step_rel_error.max(0.0) * simplify_scale
            } else {
                0.0
            };
            // Guarantee strictly increasing geometric error across emitted LOD levels.
            let min_step_delta = 1e-6_f32 * simplify_scale;
            cumulative_error += step_abs_error.max(min_step_delta);
            current_indices = simplified;
        }

        let built = meshopt::build_meshlets(
            &current_indices,
            &adapter,
            config.max_vertices,
            config.max_triangles,
            config.cone_weight,
        );
        if built.is_empty() {
            if lod == 0 {
                return Err(MeshletError::NoMeshletsGenerated);
            }
            break;
        }

        let meshlet_start = meshlets.len();
        let index_start = meshlet_indices.len();
        let mut level_triangles = 0_u32;

        for m in built.iter() {
            let tri_count = (m.triangles.len() / 3) as u32;
            if tri_count == 0 {
                continue;
            }

            let raw_bounds = meshopt::compute_meshlet_bounds(m, &adapter);
            let center = raw_bounds.center;
            let radius = if raw_bounds.radius.is_finite() && raw_bounds.radius >= 0.0 {
                raw_bounds.radius
            } else {
                0.0
            };

            let cone_axis_cutoff = if raw_bounds.cone_cutoff.is_finite()
                && raw_bounds.cone_cutoff < 1.0
            {
                let axis = Vec3::from(raw_bounds.cone_axis);
                if axis.is_finite() && axis.length_squared() > 1e-8 {
                    let norm_axis = axis.normalize();
                    [
                        norm_axis.x,
                        norm_axis.y,
                        norm_axis.z,
                        raw_bounds.cone_cutoff.clamp(-1.0, 1.0),
                    ]
                } else {
                    [0.0, 0.0, 0.0, 1.0]
                }
            } else {
                [0.0, 0.0, 0.0, 1.0]
            };

            let first_index = meshlet_indices.len() as u32;
            meshlet_indices.reserve(m.triangles.len());
            for &local_idx in m.triangles {
                meshlet_indices.push(m.vertices[local_idx as usize]);
            }

            let cluster_id = meshlets.len() as u32;
            meshlets.push(GpuMeshlet {
                vertex_offset: first_index,
                triangle_offset: first_index,
                vertex_count: m.vertices.len() as u32,
                triangle_count: tri_count,
                lod_level: lod,
                cluster_id,
                _pad: [0, 0],
            });
            bounds.push(GpuMeshletBounds {
                center_radius: [center[0], center[1], center[2], radius],
                cone_axis_cutoff,
                error_metrics: [cumulative_error, f32::MAX, 0.0, f32::MAX],
            });
            level_triangles += tri_count;
        }

        let meshlet_end = meshlets.len();
        let index_end = meshlet_indices.len();
        if meshlet_end == meshlet_start {
            if lod == 0 {
                return Err(MeshletError::NoMeshletsGenerated);
            }
            break;
        }

        lod_levels.push(MeshletLodLevel {
            level: lod,
            meshlet_range: meshlet_start..meshlet_end,
            index_range: index_start..index_end,
            geometric_error: cumulative_error,
            triangle_count: level_triangles,
        });
    }

    // Back-fill parent errors and informational switching distances for every meshlet.
    let ref_dist_scale =
        REF_VIEWPORT_HEIGHT_PX / (2.0 * (REF_FOV_Y_RAD * 0.5).tan() * REF_MAX_PIXEL_ERROR);
    for (idx, level) in lod_levels.iter().enumerate() {
        let lod_error = level.geometric_error;
        let next_error = lod_levels.get(idx + 1).map(|next| next.geometric_error);
        let parent_error = next_error.unwrap_or(f32::MAX);
        let min_dist = lod_error * ref_dist_scale;
        let max_dist = next_error.map_or(f32::MAX, |err| err * ref_dist_scale);
        for b in &mut bounds[level.meshlet_range.clone()] {
            b.error_metrics = [lod_error, parent_error, min_dist, max_dist];
        }
    }

    Ok(MeshletMesh {
        vertices: mesh.vertices.clone(),
        meshlets,
        bounds,
        meshlet_indices,
        lod_levels,
        aabb: mesh.aabb,
    })
}
