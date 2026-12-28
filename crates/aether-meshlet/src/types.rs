//! Core GPU-aligned meshlet data structures and LOD metadata.

use std::ops::Range;

use aether_assets::{Aabb, Vertex3D};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// Default maximum unique vertices per meshlet cluster.
pub const MAX_MESHLET_VERTICES: usize = 64;

/// Default maximum triangles per meshlet cluster (divisible by 4 as required by `meshopt`).
pub const MAX_MESHLET_TRIANGLES: usize = 124;

/// GPU-ready meshlet descriptor (32 bytes, 16-byte friendly layout).
///
/// Because [`MeshletMesh::meshlet_indices`] stores flattened global triangle indices directly
/// referencing [`MeshletMesh::vertices`], indirect draws can pass:
/// - `index_count = triangle_count * 3`
/// - `first_index = triangle_offset`
/// - `base_vertex = 0`
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuMeshlet {
    /// Offset into [`MeshletMesh::meshlet_indices`] (matches `triangle_offset`).
    pub vertex_offset: u32,
    /// First index in [`MeshletMesh::meshlet_indices`] for this meshlet's triangles.
    pub triangle_offset: u32,
    /// Number of unique vertices referenced by this meshlet.
    pub vertex_count: u32,
    /// Number of triangles in this meshlet (`index_count = triangle_count * 3`).
    pub triangle_count: u32,
    /// LOD level index (`0` is full detail).
    pub lod_level: u32,
    /// Deterministic global cluster identifier within the [`MeshletMesh`].
    pub cluster_id: u32,
    /// Padding to preserve 32-byte alignment.
    pub _pad: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<GpuMeshlet>() == 32);

/// GPU-ready bounding sphere, normal cone, and LOD error metrics for a meshlet (48 bytes).
///
/// Matches WGSL storage buffer layout:
/// - `center_radius`: `[center.x, center.y, center.z, radius]` in object space.
/// - `cone_axis_cutoff`: `[cone_axis.x, cone_axis.y, cone_axis.z, cone_cutoff]` in object space
///   (where `cone_cutoff >= 1.0` disables backface cone culling).
/// - `error_metrics`: `[lod_error, parent_error, min_dist, max_dist]`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuMeshletBounds {
    pub center_radius: [f32; 4],
    pub cone_axis_cutoff: [f32; 4],
    pub error_metrics: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuMeshletBounds>() == 48);

/// Slice metadata for one level of detail within a [`MeshletMesh`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshletLodLevel {
    /// LOD index (`0` is highest detail).
    pub level: u32,
    /// Range into [`MeshletMesh::meshlets`] and [`MeshletMesh::bounds`].
    pub meshlet_range: Range<usize>,
    /// Range into [`MeshletMesh::meshlet_indices`].
    pub index_range: Range<usize>,
    /// Cumulative object-space geometric simplification error relative to LOD 0.
    pub geometric_error: f32,
    /// Total triangle count represented by this LOD level.
    pub triangle_count: u32,
}

/// Multi-LOD clustered mesh ready for GPU frustum/cone culling and indirect drawing.
#[derive(Clone, Debug)]
pub struct MeshletMesh {
    /// Shared vertex buffer referenced by [`Self::meshlet_indices`].
    pub vertices: Vec<Vertex3D>,
    /// Flat array of meshlet descriptors spanning all LOD levels.
    pub meshlets: Vec<GpuMeshlet>,
    /// Bounding spheres, normal cones, and error metrics aligned 1:1 with [`Self::meshlets`].
    pub bounds: Vec<GpuMeshletBounds>,
    /// Flattened global triangle indices referencing `vertices`, grouped contiguously per meshlet.
    pub meshlet_indices: Vec<u32>,
    /// Metadata describing each built LOD level (`0..lod_levels.len()`).
    pub lod_levels: Vec<MeshletLodLevel>,
    /// Object-space axis-aligned bounding box of the source mesh.
    pub aabb: Aabb,
}

impl MeshletMesh {
    /// Returns the number of LOD levels stored in this mesh.
    pub fn lod_count(&self) -> usize {
        self.lod_levels.len()
    }

    /// Returns the meshlet descriptors for the requested LOD level, or an empty slice if absent.
    pub fn meshlets_for_lod(&self, lod_level: u32) -> &[GpuMeshlet] {
        let Some(lod) = self.lod_levels.iter().find(|l| l.level == lod_level) else {
            return &[];
        };
        &self.meshlets[lod.meshlet_range.clone()]
    }

    /// Returns the total triangle count for the requested LOD level, or `0` if absent.
    pub fn total_triangles(&self, lod_level: u32) -> u32 {
        self.lod_levels
            .iter()
            .find(|l| l.level == lod_level)
            .map_or(0, |l| l.triangle_count)
    }
}
