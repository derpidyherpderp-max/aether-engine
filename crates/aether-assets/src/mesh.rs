use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::path::Path;

use glam::{Vec2, Vec3};

use crate::error::AssetError;

/// Standard interleaved 3D vertex format for rendering and geometry import.
///
/// Uses right-handed Y-up coordinates (`+X` right, `+Y` up, `-Z` forward).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex3D {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub tangent: [f32; 4],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

impl Default for Vertex3D {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
            color: [1.0, 1.0, 1.0, 1.0],
        }
    }
}

/// GPU-ready per-vertex skeletal skinning weights for up to 4 influencing joints (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SkinVertexData {
    pub joint_indices: [u32; 4],
    pub joint_weights: [f32; 4],
}

impl Default for SkinVertexData {
    fn default() -> Self {
        Self {
            joint_indices: [0; 4],
            joint_weights: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

impl SkinVertexData {
    /// Creates a skin weight record with sanitized, normalized weights summing to `1.0`.
    ///
    /// Negative or non-finite weights are clamped to `0.0`. If the total weight is near zero,
    /// falls back to [`SkinVertexData::default`] (`joint 0`, weight `1.0`).
    pub fn normalized(joint_indices: [u32; 4], joint_weights: [f32; 4]) -> Self {
        let mut weights = joint_weights.map(|w| if w.is_finite() && w > 0.0 { w } else { 0.0 });
        let sum: f32 = weights.iter().sum();
        if sum <= 1e-8 || !sum.is_finite() {
            return Self::default();
        }
        let inv = 1.0 / sum;
        for w in &mut weights {
            *w *= inv;
        }
        Self {
            joint_indices,
            joint_weights: weights,
        }
    }

    /// Creates a rigid skin weight bound 100% to a single joint index.
    pub fn rigid(joint: u32) -> Self {
        Self {
            joint_indices: [joint, 0, 0, 0],
            joint_weights: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Axis-aligned bounding box in local or world space.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Default for Aabb {
    fn default() -> Self {
        Self {
            min: Vec3::ZERO,
            max: Vec3::ZERO,
        }
    }
}

impl Aabb {
    /// Computes the tightest AABB enclosing `points`, or a zero box at the origin if empty.
    pub fn from_points(points: impl IntoIterator<Item = Vec3>) -> Self {
        let mut iter = points.into_iter();
        let Some(first) = iter.next() else {
            return Self::default();
        };
        let mut min = first;
        let mut max = first;
        for p in iter {
            min = min.min(p);
            max = max.max(p);
        }
        Self { min, max }
    }

    /// Returns the center point of the box.
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    /// Returns the full dimensions (`max - min`) of the box.
    pub fn extents(&self) -> Vec3 {
        self.max - self.min
    }

    /// Returns the half-extents (`(max - min) * 0.5`) of the box.
    pub fn half_extents(&self) -> Vec3 {
        (self.max - self.min) * 0.5
    }
}

/// CPU-side indexed triangle mesh ready for GPU upload.
///
/// Right-handed Y-up convention with counter-clockwise front-face winding.
#[derive(Clone, Debug)]
pub struct MeshData {
    pub vertices: Vec<Vertex3D>,
    pub indices: Vec<u32>,
    pub aabb: Aabb,
    pub skin: Option<Vec<SkinVertexData>>,
}

impl MeshData {
    /// Constructs a `MeshData` and computes its bounding box.
    pub fn new(vertices: Vec<Vertex3D>, indices: Vec<u32>) -> Self {
        let mut mesh = Self {
            vertices,
            indices,
            aabb: Aabb::default(),
            skin: None,
        };
        mesh.compute_aabb();
        mesh
    }

    /// Recomputes `self.aabb` from the current vertex positions.
    pub fn compute_aabb(&mut self) {
        self.aabb = Aabb::from_points(self.vertices.iter().map(|v| Vec3::from(v.position)));
    }

    /// Computes area-weighted vertex normals if any vertex normal is missing (near-zero length).
    pub fn compute_normals_if_missing(&mut self) {
        if self.vertices.is_empty() {
            return;
        }
        let has_missing = self
            .vertices
            .iter()
            .any(|v| Vec3::from(v.normal).length_squared() < 1e-6);
        if !has_missing {
            return;
        }

        let mut accum = vec![Vec3::ZERO; self.vertices.len()];
        for tri in self.indices.as_chunks::<3>().0 {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= self.vertices.len() || i1 >= self.vertices.len() || i2 >= self.vertices.len() {
                continue;
            }
            let p0 = Vec3::from(self.vertices[i0].position);
            let p1 = Vec3::from(self.vertices[i1].position);
            let p2 = Vec3::from(self.vertices[i2].position);
            let face_n = (p1 - p0).cross(p2 - p0);
            accum[i0] += face_n;
            accum[i1] += face_n;
            accum[i2] += face_n;
        }

        for (v, n_acc) in self.vertices.iter_mut().zip(accum) {
            if Vec3::from(v.normal).length_squared() < 1e-6 {
                let n = n_acc.normalize_or(Vec3::Y);
                v.normal = n.to_array();
            }
        }
    }

    /// Computes orthogonalized tangent vectors with handedness stored in `tangent[3]`.
    pub fn compute_tangents(&mut self) {
        let count = self.vertices.len();
        if count == 0 {
            return;
        }

        let mut tan1 = vec![Vec3::ZERO; count];
        let mut tan2 = vec![Vec3::ZERO; count];

        for tri in self.indices.as_chunks::<3>().0 {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= count || i1 >= count || i2 >= count {
                continue;
            }
            let p0 = Vec3::from(self.vertices[i0].position);
            let p1 = Vec3::from(self.vertices[i1].position);
            let p2 = Vec3::from(self.vertices[i2].position);
            let uv0 = Vec2::from(self.vertices[i0].uv);
            let uv1 = Vec2::from(self.vertices[i1].uv);
            let uv2 = Vec2::from(self.vertices[i2].uv);

            let e1 = p1 - p0;
            let e2 = p2 - p0;
            let duv1 = uv1 - uv0;
            let duv2 = uv2 - uv0;
            let det = duv1.x * duv2.y - duv1.y * duv2.x;
            if det.abs() <= 1e-8 {
                continue;
            }
            let inv = 1.0 / det;
            let sdir = (e1 * duv2.y - e2 * duv1.y) * inv;
            let tdir = (e2 * duv1.x - e1 * duv2.x) * inv;

            tan1[i0] += sdir;
            tan1[i1] += sdir;
            tan1[i2] += sdir;
            tan2[i0] += tdir;
            tan2[i1] += tdir;
            tan2[i2] += tdir;
        }

        for i in 0..count {
            let n = Vec3::from(self.vertices[i].normal).normalize_or(Vec3::Y);
            let t = tan1[i];
            let ortho = t - n * n.dot(t);
            let (tangent, w) = if ortho.length_squared() > 1e-10 {
                let tn = ortho.normalize();
                let handedness = if tan2[i].length_squared() > 1e-10
                    && n.cross(tn).dot(tan2[i]) < 0.0
                {
                    -1.0
                } else {
                    1.0
                };
                (tn, handedness)
            } else {
                let ref_axis = if n.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
                (ref_axis.cross(n).normalize(), 1.0)
            };
            self.vertices[i].tangent = [tangent.x, tangent.y, tangent.z, w];
        }
    }

    fn finalize(mut self) -> Self {
        self.compute_normals_if_missing();
        self.compute_tangents();
        self.compute_aabb();
        self
    }

    /// Merges another mesh into `self`, offsetting the appended indices.
    ///
    /// If either operand has skinning data, the merged mesh preserves `skin` with
    /// [`SkinVertexData::default`] (`joint 0`, weight `1.0`) filling any unskinned vertices
    /// so `skin.len()` always matches `vertices.len()`.
    pub fn merge(&mut self, other: &MeshData) {
        let base_len = self.vertices.len();
        let other_len = other.vertices.len();
        let base = base_len as u32;
        self.vertices.extend_from_slice(&other.vertices);
        self.indices.extend(other.indices.iter().map(|i| i + base));

        if self.skin.is_some() || other.skin.is_some() {
            let mut merged_skin = self
                .skin
                .take()
                .unwrap_or_else(|| vec![SkinVertexData::default(); base_len]);
            merged_skin.resize(base_len, SkinVertexData::default());
            match &other.skin {
                Some(other_skin) => {
                    let take_len = other_skin.len().min(other_len);
                    merged_skin.extend_from_slice(&other_skin[..take_len]);
                    if take_len < other_len {
                        merged_skin.resize(base_len + other_len, SkinVertexData::default());
                    }
                }
                None => merged_skin.resize(base_len + other_len, SkinVertexData::default()),
            }
            self.skin = Some(merged_skin);
        }

        self.compute_aabb();
    }
}

fn make_vertex(pos: Vec3, normal: Vec3, uv: [f32; 2]) -> Vertex3D {
    Vertex3D {
        position: pos.to_array(),
        normal: normal.normalize_or(Vec3::Y).to_array(),
        tangent: [1.0, 0.0, 0.0, 1.0],
        uv,
        color: [1.0, 1.0, 1.0, 1.0],
    }
}

/// Generates a centered axis-aligned cube of edge length `size`.
pub fn create_cube(size: f32) -> MeshData {
    let h = size * 0.5;
    let faces: [([Vec3; 4], Vec3); 6] = [
        // +Z front
        (
            [
                Vec3::new(-h, -h, h),
                Vec3::new(h, -h, h),
                Vec3::new(h, h, h),
                Vec3::new(-h, h, h),
            ],
            Vec3::Z,
        ),
        // -Z back
        (
            [
                Vec3::new(h, -h, -h),
                Vec3::new(-h, -h, -h),
                Vec3::new(-h, h, -h),
                Vec3::new(h, h, -h),
            ],
            Vec3::NEG_Z,
        ),
        // +X right
        (
            [
                Vec3::new(h, -h, h),
                Vec3::new(h, -h, -h),
                Vec3::new(h, h, -h),
                Vec3::new(h, h, h),
            ],
            Vec3::X,
        ),
        // -X left
        (
            [
                Vec3::new(-h, -h, -h),
                Vec3::new(-h, -h, h),
                Vec3::new(-h, h, h),
                Vec3::new(-h, h, -h),
            ],
            Vec3::NEG_X,
        ),
        // +Y top
        (
            [
                Vec3::new(-h, h, h),
                Vec3::new(h, h, h),
                Vec3::new(h, h, -h),
                Vec3::new(-h, h, -h),
            ],
            Vec3::Y,
        ),
        // -Y bottom
        (
            [
                Vec3::new(-h, -h, -h),
                Vec3::new(h, -h, -h),
                Vec3::new(h, -h, h),
                Vec3::new(-h, -h, h),
            ],
            Vec3::NEG_Y,
        ),
    ];

    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);

    for (corners, normal) in faces {
        let base = vertices.len() as u32;
        for (pos, uv) in corners.into_iter().zip(uvs) {
            vertices.push(make_vertex(pos, normal, uv));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    MeshData::new(vertices, indices).finalize()
}

/// Generates a UV sphere centered at the origin with outward CCW triangles.
pub fn create_uv_sphere(radius: f32, stacks: u32, slices: u32) -> MeshData {
    let stacks = stacks.max(2);
    let slices = slices.max(3);
    let stride = slices + 1;

    let mut vertices = Vec::with_capacity(((stacks + 1) * stride) as usize);
    let mut indices = Vec::with_capacity((stacks * slices * 6) as usize);

    for i in 0..=stacks {
        let v = i as f32 / stacks as f32;
        let phi = v * PI;
        let sin_phi = phi.sin();
        let cos_phi = phi.cos();
        for j in 0..=slices {
            let u = j as f32 / slices as f32;
            let theta = u * TAU;
            let normal = Vec3::new(sin_phi * theta.cos(), cos_phi, sin_phi * theta.sin());
            vertices.push(make_vertex(normal * radius, normal, [u, v]));
        }
    }

    for i in 0..stacks {
        for j in 0..slices {
            let a = i * stride + j;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            if i != 0 {
                indices.extend_from_slice(&[a, b, d]);
            }
            if i != stacks - 1 {
                indices.extend_from_slice(&[a, d, c]);
            }
        }
    }

    MeshData::new(vertices, indices).finalize()
}

/// Generates a subdivided horizontal plane in the XZ plane facing `+Y`.
pub fn create_plane(width: f32, depth: f32, subdivs: u32) -> MeshData {
    let n = subdivs.max(1);
    let stride = n + 1;
    let mut vertices = Vec::with_capacity((stride * stride) as usize);
    let mut indices = Vec::with_capacity((n * n * 6) as usize);

    for row in 0..=n {
        let v = row as f32 / n as f32;
        let z = (v - 0.5) * depth;
        for col in 0..=n {
            let u = col as f32 / n as f32;
            let x = (u - 0.5) * width;
            vertices.push(make_vertex(Vec3::new(x, 0.0, z), Vec3::Y, [u, v]));
        }
    }

    for row in 0..n {
        for col in 0..n {
            let a = row * stride + col;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, d, a, d, b]);
        }
    }

    MeshData::new(vertices, indices).finalize()
}

/// Generates a vertical quad in the XY plane facing `+Z`.
pub fn create_quad(width: f32, height: f32) -> MeshData {
    let hw = width * 0.5;
    let hh = height * 0.5;
    let vertices = vec![
        make_vertex(Vec3::new(-hw, -hh, 0.0), Vec3::Z, [0.0, 1.0]),
        make_vertex(Vec3::new(hw, -hh, 0.0), Vec3::Z, [1.0, 1.0]),
        make_vertex(Vec3::new(hw, hh, 0.0), Vec3::Z, [1.0, 0.0]),
        make_vertex(Vec3::new(-hw, hh, 0.0), Vec3::Z, [0.0, 0.0]),
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    MeshData::new(vertices, indices).finalize()
}

/// Generates a closed Y-aligned cylinder centered at the origin.
pub fn create_cylinder(radius: f32, height: f32, segments: u32) -> MeshData {
    let segs = segments.max(3);
    let hh = height * 0.5;
    let stride = segs + 1;

    let mut vertices = Vec::with_capacity((stride * 4 + 2) as usize);
    let mut indices = Vec::with_capacity((segs * 12) as usize);

    // Side wall (bottom ring then top ring per column for clean UVs).
    for j in 0..=segs {
        let u = j as f32 / segs as f32;
        let theta = u * TAU;
        let (s, c) = theta.sin_cos();
        let n = Vec3::new(c, 0.0, s);
        vertices.push(make_vertex(Vec3::new(c * radius, -hh, s * radius), n, [u, 1.0]));
        vertices.push(make_vertex(Vec3::new(c * radius, hh, s * radius), n, [u, 0.0]));
    }
    for j in 0..segs {
        let a = j * 2;
        let c = a + 1;
        let b = a + 2;
        let d = a + 3;
        indices.extend_from_slice(&[a, c, d, a, d, b]);
    }

    // Top cap (+Y).
    let top_center = vertices.len() as u32;
    vertices.push(make_vertex(Vec3::new(0.0, hh, 0.0), Vec3::Y, [0.5, 0.5]));
    let top_ring = vertices.len() as u32;
    for j in 0..=segs {
        let u = j as f32 / segs as f32;
        let (s, c) = (u * TAU).sin_cos();
        vertices.push(make_vertex(
            Vec3::new(c * radius, hh, s * radius),
            Vec3::Y,
            [0.5 + 0.5 * c, 0.5 + 0.5 * s],
        ));
    }
    for j in 0..segs {
        indices.extend_from_slice(&[top_center, top_ring + j + 1, top_ring + j]);
    }

    // Bottom cap (-Y).
    let bot_center = vertices.len() as u32;
    vertices.push(make_vertex(
        Vec3::new(0.0, -hh, 0.0),
        Vec3::NEG_Y,
        [0.5, 0.5],
    ));
    let bot_ring = vertices.len() as u32;
    for j in 0..=segs {
        let u = j as f32 / segs as f32;
        let (s, c) = (u * TAU).sin_cos();
        vertices.push(make_vertex(
            Vec3::new(c * radius, -hh, s * radius),
            Vec3::NEG_Y,
            [0.5 + 0.5 * c, 0.5 - 0.5 * s],
        ));
    }
    for j in 0..segs {
        indices.extend_from_slice(&[bot_center, bot_ring + j, bot_ring + j + 1]);
    }

    MeshData::new(vertices, indices).finalize()
}

/// Generates a Y-aligned capsule centered at the origin with total height `2 * (half_height + radius)`.
pub fn create_capsule(radius: f32, half_height: f32, segments: u32) -> MeshData {
    let slices = segments.max(6);
    let hemi_stacks = (slices / 2).max(3);
    let stride = slices + 1;

    // Build profile rings from north pole (+Y) to south pole (-Y).
    let mut rings: Vec<(f32, f32, f32)> = Vec::with_capacity((hemi_stacks * 2 + 2) as usize);
    let total_arc = (PI * radius + 2.0 * half_height).max(1e-6);
    let mut arc = 0.0_f32;
    for i in 0..=hemi_stacks {
        let frac = i as f32 / hemi_stacks as f32;
        let phi = frac * FRAC_PI_2;
        if i > 0 {
            arc += (FRAC_PI_2 / hemi_stacks as f32) * radius;
        }
        rings.push((phi, half_height, arc / total_arc));
    }
    arc += 2.0 * half_height;
    for i in 0..=hemi_stacks {
        let frac = i as f32 / hemi_stacks as f32;
        let phi = FRAC_PI_2 + frac * FRAC_PI_2;
        if i > 0 {
            arc += (FRAC_PI_2 / hemi_stacks as f32) * radius;
        }
        rings.push((phi, -half_height, arc / total_arc));
    }

    let ring_count = rings.len() as u32;
    let mut vertices = Vec::with_capacity((ring_count * stride) as usize);
    let mut indices = Vec::with_capacity(((ring_count - 1) * slices * 6) as usize);

    for (phi, y_center, v) in rings {
        let sin_phi = phi.sin();
        let cos_phi = phi.cos();
        for j in 0..=slices {
            let u = j as f32 / slices as f32;
            let (s, c) = (u * TAU).sin_cos();
            let normal = Vec3::new(sin_phi * c, cos_phi, sin_phi * s);
            let pos = normal * radius + Vec3::new(0.0, y_center, 0.0);
            vertices.push(make_vertex(pos, normal, [u, v]));
        }
    }

    for i in 0..(ring_count - 1) {
        for j in 0..slices {
            let a = i * stride + j;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            if i != 0 {
                indices.extend_from_slice(&[a, b, d]);
            }
            if i != ring_count - 2 {
                indices.extend_from_slice(&[a, d, c]);
            }
        }
    }

    MeshData::new(vertices, indices).finalize()
}

/// Generates a torus lying in the XZ plane (symmetric around `+Y`).
pub fn create_torus(major_r: f32, minor_r: f32, major_segs: u32, minor_segs: u32) -> MeshData {
    let maj = major_segs.max(3);
    let min = minor_segs.max(3);
    let stride = min + 1;

    let mut vertices = Vec::with_capacity(((maj + 1) * stride) as usize);
    let mut indices = Vec::with_capacity((maj * min * 6) as usize);

    for i in 0..=maj {
        let u = i as f32 / maj as f32;
        let (st, ct) = (u * TAU).sin_cos();
        let dir = Vec3::new(ct, 0.0, st);
        for j in 0..=min {
            let v = j as f32 / min as f32;
            let (sp, cp) = (v * TAU).sin_cos();
            let normal = dir * cp + Vec3::Y * sp;
            let pos = dir * major_r + normal * minor_r;
            vertices.push(make_vertex(pos, normal, [u, v]));
        }
    }

    for i in 0..maj {
        for j in 0..min {
            let a = i * stride + j;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }

    MeshData::new(vertices, indices).finalize()
}

/// Loads and merges all meshes in a Wavefront `.obj` file using `tobj`.
pub fn load_obj(path: &Path) -> Result<MeshData, AssetError> {
    let (models, _materials) =
        tobj::load_obj(path, &tobj::GPU_LOAD_OPTIONS).map_err(|e| AssetError::Obj {
            path: path.to_path_buf(),
            message: e.to_string(),
        })?;
    models_to_mesh_data(models, path)
}

/// Loads and merges all meshes from an in-memory Wavefront `.obj` byte slice.
///
/// External `mtllib` references are ignored so OBJ geometry loads cleanly from `.aetherpak`
/// archives without touching the filesystem.
pub fn load_obj_from_bytes(bytes: &[u8], label: &Path) -> Result<MeshData, AssetError> {
    let mut reader = std::io::BufReader::new(bytes);
    let (models, _materials) =
        tobj::load_obj_buf(&mut reader, &tobj::GPU_LOAD_OPTIONS, |_| {
            Ok((Vec::new(), Default::default()))
        })
        .map_err(|e| AssetError::Obj {
            path: label.to_path_buf(),
            message: e.to_string(),
        })?;
    models_to_mesh_data(models, label)
}

fn models_to_mesh_data(models: Vec<tobj::Model>, path: &Path) -> Result<MeshData, AssetError> {
    if models.is_empty() {
        return Err(AssetError::Obj {
            path: path.to_path_buf(),
            message: "OBJ file contains no mesh models".to_string(),
        });
    }

    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for model in models {
        let m = model.mesh;
        let vert_count = m.positions.len() / 3;
        let base = vertices.len() as u32;
        let has_normals = m.normals.len() >= vert_count * 3;
        let has_uvs = m.texcoords.len() >= vert_count * 2;
        let has_colors = m.vertex_color.len() >= vert_count * 3;

        for i in 0..vert_count {
            let position = [
                m.positions[i * 3],
                m.positions[i * 3 + 1],
                m.positions[i * 3 + 2],
            ];
            let normal = if has_normals {
                [m.normals[i * 3], m.normals[i * 3 + 1], m.normals[i * 3 + 2]]
            } else {
                [0.0, 0.0, 0.0]
            };
            let uv = if has_uvs {
                [m.texcoords[i * 2], m.texcoords[i * 2 + 1]]
            } else {
                [0.0, 0.0]
            };
            let color = if has_colors {
                [
                    m.vertex_color[i * 3],
                    m.vertex_color[i * 3 + 1],
                    m.vertex_color[i * 3 + 2],
                    1.0,
                ]
            } else {
                [1.0, 1.0, 1.0, 1.0]
            };
            vertices.push(Vertex3D {
                position,
                normal,
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv,
                color,
            });
        }

        indices.extend(m.indices.into_iter().map(|idx| idx + base));
    }

    let mut mesh = MeshData::new(vertices, indices);
    mesh.compute_normals_if_missing();
    mesh.compute_tangents();
    mesh.compute_aabb();
    Ok(mesh)
}

/// Loads all triangle mesh primitives from a `.gltf` or `.glb` file.
pub fn load_gltf(path: &Path) -> Result<Vec<(String, MeshData)>, AssetError> {
    let (document, buffers, _images) = gltf::import(path).map_err(|e| AssetError::Gltf {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    Ok(extract_gltf_meshes(&document, &buffers))
}

/// Loads all triangle mesh primitives from an in-memory `.glb` or self-contained `.gltf` slice.
pub fn load_gltf_from_bytes(
    bytes: &[u8],
    label: &Path,
) -> Result<Vec<(String, MeshData)>, AssetError> {
    let (document, buffers, _images) =
        gltf::import_slice(bytes).map_err(|e| AssetError::Gltf {
            path: label.to_path_buf(),
            message: e.to_string(),
        })?;
    Ok(extract_gltf_meshes(&document, &buffers))
}

fn extract_gltf_meshes(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
) -> Vec<(String, MeshData)> {
    let mut result = Vec::new();
    for mesh in document.meshes() {
        let base_name = mesh
            .name()
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("mesh_{}", mesh.index()));
        let prim_count = mesh.primitives().len();

        for (prim_idx, primitive) in mesh.primitives().enumerate() {
            if primitive.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
            let Some(positions_iter) = reader.read_positions() else {
                continue;
            };
            let positions: Vec<[f32; 3]> = positions_iter.collect();
            let vert_count = positions.len();
            if vert_count == 0 {
                continue;
            }

            let normals: Option<Vec<[f32; 3]>> = reader.read_normals().map(Iterator::collect);
            let uvs: Option<Vec<[f32; 2]>> = reader
                .read_tex_coords(0)
                .map(|c| c.into_f32().collect());
            let tangents: Option<Vec<[f32; 4]>> = reader.read_tangents().map(Iterator::collect);
            let colors: Option<Vec<[f32; 4]>> = reader
                .read_colors(0)
                .map(|c| c.into_rgba_f32().collect());

            let has_tangents = tangents.is_some();
            let mut vertices = Vec::with_capacity(vert_count);
            for (i, &position) in positions.iter().enumerate().take(vert_count) {
                vertices.push(Vertex3D {
                    position,
                    normal: normals
                        .as_ref()
                        .and_then(|n| n.get(i).copied())
                        .unwrap_or([0.0, 0.0, 0.0]),
                    tangent: tangents
                        .as_ref()
                        .and_then(|t| t.get(i).copied())
                        .unwrap_or([1.0, 0.0, 0.0, 1.0]),
                    uv: uvs
                        .as_ref()
                        .and_then(|u| u.get(i).copied())
                        .unwrap_or([0.0, 0.0]),
                    color: colors
                        .as_ref()
                        .and_then(|c| c.get(i).copied())
                        .unwrap_or([1.0, 1.0, 1.0, 1.0]),
                });
            }

            let indices: Vec<u32> = match reader.read_indices() {
                Some(idx) => idx.into_u32().collect(),
                None => (0..vert_count as u32).collect(),
            };

            let mut data = MeshData::new(vertices, indices);
            data.compute_normals_if_missing();
            if !has_tangents {
                data.compute_tangents();
            }
            data.compute_aabb();

            let name = if prim_count <= 1 {
                base_name.clone()
            } else {
                format!("{base_name}_{prim_idx}")
            };
            result.push((name, data));
        }
    }

    result
}
