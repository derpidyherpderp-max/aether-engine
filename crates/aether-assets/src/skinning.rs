//! Rigged skeletal mesh loading (glTF/GLB) and built-in stylized metallic-robot biped generator.

use std::collections::HashMap;
use std::f32::consts::TAU;
use std::path::Path;

use aether_animation::{AnimationClip, Joint, JointPose, JointTrack, Skeleton};
use glam::{Mat4, Quat, Vec3};
use gltf::animation::util::ReadOutputs;
use gltf::animation::Interpolation;

use crate::error::AssetError;
pub use crate::mesh::SkinVertexData;
use crate::mesh::{MeshData, Vertex3D};

/// Built-in asset URI recognized by [`crate::AssetServer::load_rigged_model`].
pub const BUILTIN_RIGGED_BIPED: &str = "builtin://rigged_biped";

/// CPU-side rigged model bundling named mesh primitives, their shared skeleton, and animation clips.
#[derive(Clone, Debug)]
pub struct RiggedModelData {
    pub meshes: Vec<(String, MeshData)>,
    pub skeleton: Skeleton,
    pub clips: Vec<AnimationClip>,
}

/// Loads a rigged model (meshes + skin weights + skeleton + animation clips) from `.gltf` or `.glb`.
///
/// Unskinned glTF files fall back cleanly to a single `"Root"` joint with default rigid skin weights.
/// Missing or partial `inverse_bind_matrices` are recomputed from the skeleton's rest pose.
pub fn load_gltf_rigged(path: &Path) -> Result<RiggedModelData, AssetError> {
    let (document, buffers, _images) = gltf::import(path).map_err(|e| AssetError::Gltf {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    Ok(build_rigged_model(&document, &buffers))
}

/// Loads a rigged model from an in-memory `.glb` or self-contained `.gltf` byte slice.
pub fn load_gltf_rigged_from_bytes(
    bytes: &[u8],
    label: &Path,
) -> Result<RiggedModelData, AssetError> {
    let (document, buffers, _images) =
        gltf::import_slice(bytes).map_err(|e| AssetError::Gltf {
            path: label.to_path_buf(),
            message: e.to_string(),
        })?;
    Ok(build_rigged_model(&document, &buffers))
}

fn build_rigged_model(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
) -> RiggedModelData {

    // Map child node index -> parent node index for hierarchy reconstruction.
    let mut parent_node_map: HashMap<usize, usize> = HashMap::new();
    for node in document.nodes() {
        for child in node.children() {
            parent_node_map.insert(child.index(), node.index());
        }
    }

    let nodes_by_index: HashMap<usize, gltf::Node<'_>> =
        document.nodes().map(|n| (n.index(), n)).collect();

    let (skeleton, node_to_joint) = if let Some(skin) = document.skins().next() {
        let joint_nodes: Vec<gltf::Node<'_>> = skin.joints().collect();
        let node_to_joint: HashMap<usize, usize> = joint_nodes
            .iter()
            .enumerate()
            .map(|(j_idx, node)| (node.index(), j_idx))
            .collect();

        let reader = skin.reader(|buffer| Some(&buffers[buffer.index()]));
        let raw_ibms: Option<Vec<Mat4>> = reader
            .read_inverse_bind_matrices()
            .map(|iter| iter.map(|m| Mat4::from_cols_array_2d(&m)).collect());

        let mut joints = Vec::with_capacity(joint_nodes.len());
        for (j_idx, node) in joint_nodes.iter().enumerate() {
            let (parent, chain_matrix) =
                find_joint_parent_and_local_matrix(node, &parent_node_map, &nodes_by_index, &node_to_joint);
            let rest_pose = if let Some(local_mat) = chain_matrix {
                decompose_mat4_safe(local_mat)
            } else {
                decompose_node_transform(node)
            };
            let ibm = raw_ibms
                .as_ref()
                .and_then(|v| v.get(j_idx).copied())
                .filter(|m| m.is_finite())
                .unwrap_or(Mat4::IDENTITY);
            let name = node
                .name()
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| format!("Joint_{j_idx}"));

            joints.push(Joint {
                name,
                parent,
                inverse_bind_matrix: ibm,
                rest_pose,
            });
        }

        let skel_name = skin
            .name()
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| "GltfSkeleton".to_string());
        let mut skeleton = Skeleton {
            name: skel_name,
            joints,
        };

        // Recompute IBMs if absent, incomplete, or containing non-finite entries.
        let expected = skeleton.joints.len();
        let need_recompute = match &raw_ibms {
            None => true,
            Some(ibms) => ibms.len() < expected || ibms.iter().any(|m| !m.is_finite()),
        };
        if need_recompute {
            let rest = skeleton.rest_poses();
            let worlds = skeleton.compute_world_matrices(&rest);
            for (j_idx, (joint, world)) in skeleton.joints.iter_mut().zip(worlds).enumerate() {
                let missing = raw_ibms
                    .as_ref()
                    .and_then(|v| v.get(j_idx))
                    .is_none_or(|m| !m.is_finite());
                if missing {
                    joint.inverse_bind_matrix = if world.determinant().abs() > 1e-8 {
                        world.inverse()
                    } else {
                        Mat4::IDENTITY
                    };
                }
            }
        }

        (skeleton, node_to_joint)
    } else {
        let skeleton = Skeleton {
            name: "Root".to_string(),
            joints: vec![Joint {
                name: "Root".to_string(),
                parent: None,
                inverse_bind_matrix: Mat4::IDENTITY,
                rest_pose: JointPose::default(),
            }],
        };
        (skeleton, HashMap::new())
    };

    let joint_count = skeleton.joints.len().max(1);
    let max_joint_index = (joint_count - 1) as u32;

    let mut meshes = Vec::new();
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
            let joints_attr: Option<Vec<[u16; 4]>> = reader
                .read_joints(0)
                .map(|j| j.into_u16().collect());
            let weights_attr: Option<Vec<[f32; 4]>> = reader
                .read_weights(0)
                .map(|w| w.into_f32().collect());

            let has_tangents = tangents.is_some();
            let mut vertices = Vec::with_capacity(vert_count);
            let mut skin_data = Vec::with_capacity(vert_count);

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

                let skin_vert = match (
                    joints_attr.as_ref().and_then(|j| j.get(i)),
                    weights_attr.as_ref().and_then(|w| w.get(i)),
                ) {
                    (Some(&j), Some(&w)) => {
                        let clamped = [
                            (j[0] as u32).min(max_joint_index),
                            (j[1] as u32).min(max_joint_index),
                            (j[2] as u32).min(max_joint_index),
                            (j[3] as u32).min(max_joint_index),
                        ];
                        SkinVertexData::normalized(clamped, w)
                    }
                    _ => SkinVertexData::default(),
                };
                skin_data.push(skin_vert);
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
            data.skin = Some(skin_data);

            let name = if prim_count <= 1 {
                base_name.clone()
            } else {
                format!("{base_name}_{prim_idx}")
            };
            meshes.push((name, data));
        }
    }

    let clips = extract_gltf_animations(document, buffers, &skeleton, &node_to_joint);

    RiggedModelData {
        meshes,
        skeleton,
        clips,
    }
}

fn safe_normalize_quat(q: Quat) -> Quat {
    let len_sq = q.length_squared();
    if len_sq.is_finite() && len_sq > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

fn decompose_node_transform(node: &gltf::Node<'_>) -> JointPose {
    let (t, r, s) = node.transform().decomposed();
    JointPose {
        translation: Vec3::from(t),
        rotation: safe_normalize_quat(Quat::from_xyzw(r[0], r[1], r[2], r[3])),
        scale: Vec3::from(s),
    }
}

fn decompose_mat4_safe(mat: Mat4) -> JointPose {
    let (scale, rotation, translation) = mat.to_scale_rotation_translation();
    if scale.is_finite() && rotation.is_finite() && translation.is_finite() {
        JointPose {
            translation,
            rotation: safe_normalize_quat(rotation),
            scale,
        }
    } else {
        JointPose::default()
    }
}

/// Walks up the glTF node tree to find the nearest ancestor that belongs to the skin.
///
/// When intermediate non-joint nodes sit between this joint and its joint ancestor (or root),
/// returns the composed local matrix so rest-pose world transforms stay aligned with glTF IBMs.
fn find_joint_parent_and_local_matrix(
    node: &gltf::Node<'_>,
    parent_node_map: &HashMap<usize, usize>,
    nodes_by_index: &HashMap<usize, gltf::Node<'_>>,
    node_to_joint: &HashMap<usize, usize>,
) -> (Option<usize>, Option<Mat4>) {
    let Some(&immediate_parent_idx) = parent_node_map.get(&node.index()) else {
        return (None, None);
    };
    if let Some(&joint_parent) = node_to_joint.get(&immediate_parent_idx) {
        return (Some(joint_parent), None);
    }

    // Collect intermediate non-joint ancestors up to either a joint ancestor or the scene root.
    let mut accumulated = Mat4::from_cols_array_2d(&node.transform().matrix());
    let mut curr_idx = immediate_parent_idx;
    let mut joint_parent = None;
    let mut steps = 0usize;
    while steps < nodes_by_index.len() {
        steps += 1;
        if let Some(&jp) = node_to_joint.get(&curr_idx) {
            joint_parent = Some(jp);
            break;
        }
        if let Some(ancestor) = nodes_by_index.get(&curr_idx) {
            let ancestor_mat = Mat4::from_cols_array_2d(&ancestor.transform().matrix());
            accumulated = ancestor_mat * accumulated;
        }
        match parent_node_map.get(&curr_idx) {
            Some(&next) => curr_idx = next,
            None => break,
        }
    }

    (joint_parent, Some(accumulated))
}

struct Vec3Channel {
    times: Vec<f32>,
    values: Vec<Vec3>,
    interpolation: Interpolation,
}

impl Vec3Channel {
    fn sample(&self, time: f32, fallback: Vec3) -> Vec3 {
        let n = self.times.len().min(self.values.len());
        if n == 0 {
            return fallback;
        }
        if n == 1 || time <= self.times[0] {
            return self.values[0];
        }
        if time >= self.times[n - 1] {
            return self.values[n - 1];
        }
        let upper = self.times[..n].partition_point(|&t| t <= time);
        let i0 = upper.saturating_sub(1).min(n - 2);
        if self.interpolation == Interpolation::Step {
            return self.values[i0];
        }
        let i1 = i0 + 1;
        let dt = self.times[i1] - self.times[i0];
        let alpha = if dt.abs() > 1e-6 {
            ((time - self.times[i0]) / dt).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.values[i0].lerp(self.values[i1], alpha)
    }
}

struct QuatChannel {
    times: Vec<f32>,
    values: Vec<Quat>,
    interpolation: Interpolation,
}

impl QuatChannel {
    fn sample(&self, time: f32, fallback: Quat) -> Quat {
        let n = self.times.len().min(self.values.len());
        if n == 0 {
            return safe_normalize_quat(fallback);
        }
        if n == 1 || time <= self.times[0] {
            return safe_normalize_quat(self.values[0]);
        }
        if time >= self.times[n - 1] {
            return safe_normalize_quat(self.values[n - 1]);
        }
        let upper = self.times[..n].partition_point(|&t| t <= time);
        let i0 = upper.saturating_sub(1).min(n - 2);
        if self.interpolation == Interpolation::Step {
            return safe_normalize_quat(self.values[i0]);
        }
        let i1 = i0 + 1;
        let dt = self.times[i1] - self.times[i0];
        let alpha = if dt.abs() > 1e-6 {
            ((time - self.times[i0]) / dt).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let a = safe_normalize_quat(self.values[i0]);
        let b = safe_normalize_quat(self.values[i1]);
        safe_normalize_quat(a.slerp(b, alpha))
    }
}

#[derive(Default)]
struct JointChannels {
    translation: Option<Vec3Channel>,
    rotation: Option<QuatChannel>,
    scale: Option<Vec3Channel>,
}

fn pick_spline_values<T: Copy>(
    raw: impl Iterator<Item = T>,
    key_count: usize,
    interpolation: Interpolation,
) -> Vec<T> {
    let items: Vec<T> = raw.collect();
    if interpolation == Interpolation::CubicSpline && items.len() >= key_count * 3 {
        // glTF CubicSpline packs [in_tangent, value, out_tangent] per keyframe.
        (0..key_count).map(|k| items[k * 3 + 1]).collect()
    } else {
        items
    }
}

fn extract_gltf_animations(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    skeleton: &Skeleton,
    node_to_joint: &HashMap<usize, usize>,
) -> Vec<AnimationClip> {
    let mut clips = Vec::new();

    for anim in document.animations() {
        let mut by_joint: HashMap<usize, JointChannels> = HashMap::new();

        for channel in anim.channels() {
            let target_node_idx = channel.target().node().index();
            let Some(&joint_index) = node_to_joint.get(&target_node_idx) else {
                continue;
            };
            let reader = channel.reader(|buffer| Some(&buffers[buffer.index()]));
            let Some(inputs_iter) = reader.read_inputs() else {
                continue;
            };
            let times: Vec<f32> = inputs_iter.collect();
            if times.is_empty() {
                continue;
            }
            let Some(outputs) = reader.read_outputs() else {
                continue;
            };
            let interpolation = channel.sampler().interpolation();
            let entry = by_joint.entry(joint_index).or_default();

            match outputs {
                ReadOutputs::Translations(iter) => {
                    let values = pick_spline_values(
                        iter.map(Vec3::from),
                        times.len(),
                        interpolation,
                    );
                    entry.translation = Some(Vec3Channel {
                        times,
                        values,
                        interpolation,
                    });
                }
                ReadOutputs::Rotations(rot_iter) => {
                    let values = pick_spline_values(
                        rot_iter
                            .into_f32()
                            .map(|r| safe_normalize_quat(Quat::from_xyzw(r[0], r[1], r[2], r[3]))),
                        times.len(),
                        interpolation,
                    );
                    entry.rotation = Some(QuatChannel {
                        times,
                        values,
                        interpolation,
                    });
                }
                ReadOutputs::Scales(iter) => {
                    let values = pick_spline_values(
                        iter.map(Vec3::from),
                        times.len(),
                        interpolation,
                    );
                    entry.scale = Some(Vec3Channel {
                        times,
                        values,
                        interpolation,
                    });
                }
                ReadOutputs::MorphTargetWeights(_) => {}
            }
        }

        let mut joint_indices: Vec<usize> = by_joint.keys().copied().collect();
        joint_indices.sort_unstable();

        let mut tracks = Vec::with_capacity(joint_indices.len());
        let mut duration = 0.0_f32;

        for joint_index in joint_indices {
            let channels = &by_joint[&joint_index];
            let rest = skeleton
                .joints
                .get(joint_index)
                .map(|j| j.rest_pose)
                .unwrap_or_default();

            let mut times = Vec::new();
            if let Some(ch) = &channels.translation {
                times.extend_from_slice(&ch.times);
            }
            if let Some(ch) = &channels.rotation {
                times.extend_from_slice(&ch.times);
            }
            if let Some(ch) = &channels.scale {
                times.extend_from_slice(&ch.times);
            }
            times.retain(|t| t.is_finite());
            times.sort_by(|a, b| a.total_cmp(b));
            times.dedup_by(|a, b| (*b - *a).abs() <= 1e-5);

            if times.is_empty() {
                continue;
            }
            if let Some(&last) = times.last() {
                duration = duration.max(last);
            }

            // Populate all TRS arrays (falling back to rest pose for missing channels) so
            // JointTrack::sample preserves rest transforms for unanimated components.
            let mut translations = Vec::with_capacity(times.len());
            let mut rotations = Vec::with_capacity(times.len());
            let mut scales = Vec::with_capacity(times.len());
            for &t in &times {
                translations.push(
                    channels
                        .translation
                        .as_ref()
                        .map_or(rest.translation, |ch| ch.sample(t, rest.translation)),
                );
                rotations.push(
                    channels
                        .rotation
                        .as_ref()
                        .map_or(rest.rotation, |ch| ch.sample(t, rest.rotation)),
                );
                scales.push(
                    channels
                        .scale
                        .as_ref()
                        .map_or(rest.scale, |ch| ch.sample(t, rest.scale)),
                );
            }

            tracks.push(JointTrack {
                joint_index,
                times,
                translations,
                rotations,
                scales,
            });
        }

        let name = anim
            .name()
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("Animation_{}", anim.index()));
        clips.push(AnimationClip {
            name,
            duration,
            looping: true,
            tracks,
        });
    }

    clips
}

struct SkinnedMeshBuilder {
    vertices: Vec<Vertex3D>,
    indices: Vec<u32>,
    skin: Vec<SkinVertexData>,
}

impl SkinnedMeshBuilder {
    fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            skin: Vec::new(),
        }
    }

    fn push_vertex(&mut self, pos: Vec3, normal: Vec3, uv: [f32; 2], color: [f32; 4], skin: SkinVertexData) -> u32 {
        let idx = self.vertices.len() as u32;
        self.vertices.push(Vertex3D {
            position: pos.to_array(),
            normal: normal.normalize_or(Vec3::Y).to_array(),
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv,
            color,
        });
        self.skin.push(skin);
        idx
    }

    fn add_rounded_box(
        &mut self,
        center: Vec3,
        half: Vec3,
        radius: f32,
        subdivs: u32,
        color: [f32; 4],
        skin: SkinVertexData,
    ) {
        let r = radius.clamp(0.0, half.x.min(half.y).min(half.z));
        let inner = (half - Vec3::splat(r)).max(Vec3::ZERO);
        let n = subdivs.max(1);
        let stride = n + 1;

        // Faces oriented so u_axis.cross(v_axis) == face_normal (right-handed outward CCW).
        let faces: [(Vec3, Vec3, Vec3, Vec3); 6] = [
            // -Z front (facing biped forward)
            (Vec3::new(half.x, -half.y, -half.z), Vec3::NEG_X, Vec3::Y, Vec3::NEG_Z),
            // +Z back
            (Vec3::new(-half.x, -half.y, half.z), Vec3::X, Vec3::Y, Vec3::Z),
            // +X right
            (Vec3::new(half.x, -half.y, half.z), Vec3::NEG_Z, Vec3::Y, Vec3::X),
            // -X left
            (Vec3::new(-half.x, -half.y, -half.z), Vec3::Z, Vec3::Y, Vec3::NEG_X),
            // +Y top
            (Vec3::new(-half.x, half.y, half.z), Vec3::X, Vec3::NEG_Z, Vec3::Y),
            // -Y bottom
            (Vec3::new(-half.x, -half.y, -half.z), Vec3::X, Vec3::Z, Vec3::NEG_Y),
        ];

        for (origin, u_dir, v_dir, face_n) in faces {
            let size_u = (u_dir * (half * 2.0)).length();
            let size_v = (v_dir * (half * 2.0)).length();
            let base = self.vertices.len() as u32;

            for row in 0..=n {
                let v = row as f32 / n as f32;
                for col in 0..=n {
                    let u = col as f32 / n as f32;
                    let local_box = origin + u_dir * (u * size_u) + v_dir * (v * size_v);
                    let clamped = local_box.clamp(-inner, inner);
                    let delta = local_box - clamped;
                    let (local_pos, normal) = if delta.length_squared() > 1e-10 {
                        let dn = delta.normalize();
                        (clamped + dn * r, dn)
                    } else {
                        (local_box, face_n)
                    };
                    self.push_vertex(center + local_pos, normal, [u, v], color, skin);
                }
            }

            for row in 0..n {
                for col in 0..n {
                    let a = base + row * stride + col;
                    let b = a + 1;
                    let c = a + stride;
                    let d = c + 1;
                    self.indices.extend_from_slice(&[a, b, d, a, d, c]);
                }
            }
        }
    }

    fn add_tapered_cylinder_segment(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        radii: (f32, f32),
        segments: u32,
        color: [f32; 4],
        skin_fn: impl Fn(f32) -> SkinVertexData,
    ) {
        let (r0, r1) = radii;
        let axis = p1 - p0;
        let len = axis.length();
        if len < 1e-5 {
            return;
        }
        let up = axis / len;
        let ref_axis = if up.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
        let right = ref_axis.cross(up).normalize();
        let forward = right.cross(up).normalize();
        let segs = segments.max(6);

        // Side wall (t = 0 at p0, t = 1 at p1).
        let side_base = self.vertices.len() as u32;
        for j in 0..=segs {
            let u = j as f32 / segs as f32;
            let (s, c) = (u * TAU).sin_cos();
            let radial = right * c + forward * s;
            let normal = (radial * len + up * (r0 - r1)).normalize_or(radial);
            self.push_vertex(p0 + radial * r0, normal, [u, 1.0], color, skin_fn(0.0));
            self.push_vertex(p1 + radial * r1, normal, [u, 0.0], color, skin_fn(1.0));
        }
        for j in 0..segs {
            let a = side_base + j * 2;
            let c = a + 1;
            let b = a + 2;
            let d = a + 3;
            self.indices.extend_from_slice(&[a, c, d, a, d, b]);
        }

        // Top cap (+up at p1).
        let top_skin = skin_fn(1.0);
        let top_center = self.push_vertex(p1, up, [0.5, 0.5], color, top_skin);
        let top_ring = self.vertices.len() as u32;
        for j in 0..=segs {
            let u = j as f32 / segs as f32;
            let (s, c) = (u * TAU).sin_cos();
            let radial = right * c + forward * s;
            self.push_vertex(
                p1 + radial * r1,
                up,
                [0.5 + 0.5 * c, 0.5 + 0.5 * s],
                color,
                top_skin,
            );
        }
        for j in 0..segs {
            self.indices
                .extend_from_slice(&[top_center, top_ring + j + 1, top_ring + j]);
        }

        // Bottom cap (-up at p0).
        let bot_skin = skin_fn(0.0);
        let bot_center = self.push_vertex(p0, -up, [0.5, 0.5], color, bot_skin);
        let bot_ring = self.vertices.len() as u32;
        for j in 0..=segs {
            let u = j as f32 / segs as f32;
            let (s, c) = (u * TAU).sin_cos();
            let radial = right * c + forward * s;
            self.push_vertex(
                p0 + radial * r0,
                -up,
                [0.5 + 0.5 * c, 0.5 - 0.5 * s],
                color,
                bot_skin,
            );
        }
        for j in 0..segs {
            self.indices
                .extend_from_slice(&[bot_center, bot_ring + j, bot_ring + j + 1]);
        }
    }

    fn add_sphere(
        &mut self,
        center: Vec3,
        radius: f32,
        stacks: u32,
        slices: u32,
        color: [f32; 4],
        skin: SkinVertexData,
    ) {
        let stacks = stacks.max(4);
        let slices = slices.max(6);
        let stride = slices + 1;
        let base = self.vertices.len() as u32;

        for i in 0..=stacks {
            let v = i as f32 / stacks as f32;
            let phi = v * std::f32::consts::PI;
            let (sin_phi, cos_phi) = phi.sin_cos();
            for j in 0..=slices {
                let u = j as f32 / slices as f32;
                let (sin_theta, cos_theta) = (u * TAU).sin_cos();
                let normal = Vec3::new(sin_phi * cos_theta, cos_phi, sin_phi * sin_theta);
                self.push_vertex(center + normal * radius, normal, [u, v], color, skin);
            }
        }

        for i in 0..stacks {
            for j in 0..slices {
                let a = base + i * stride + j;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                if i != 0 {
                    self.indices.extend_from_slice(&[a, b, d]);
                }
                if i != stacks - 1 {
                    self.indices.extend_from_slice(&[a, d, c]);
                }
            }
        }
    }

    fn finish(self) -> MeshData {
        let mut mesh = MeshData::new(self.vertices, self.indices);
        mesh.compute_tangents();
        mesh.compute_aabb();
        mesh.skin = Some(self.skin);
        mesh
    }
}

/// Constructs the built-in stylized metallic-robot biped bound to [`Skeleton::demo_biped`].
///
/// Faces `-Z` in right-handed Y-up coordinates, stands cleanly with feet at `y = 0.0`,
/// measures `2.0` units tall, and bundles `Idle`, `Walk`, and `Wave` animation clips.
pub fn create_rigged_biped() -> RiggedModelData {
    let skeleton = Skeleton::demo_biped();
    let clips = vec![
        AnimationClip::demo_biped_idle(),
        AnimationClip::demo_biped_walk(),
        AnimationClip::demo_biped_wave(),
    ];

    // Stylized sci-fi metallic robot palette.
    let armor = [0.68, 0.74, 0.82, 1.0];
    let armor_light = [0.83, 0.87, 0.92, 1.0];
    let frame_dark = [0.19, 0.23, 0.29, 1.0];
    let accent_blue = [0.18, 0.46, 0.80, 1.0];
    let visor_cyan = [0.15, 0.92, 1.0, 1.0];

    let mut body = SkinnedMeshBuilder::new();
    let mut visor = SkinnedMeshBuilder::new();

    let j_pelvis = SkinVertexData::rigid(0);
    let j_torso = SkinVertexData::rigid(1);
    let j_head = SkinVertexData::rigid(2);

    // 0: Pelvis & waist assembly (center world y = 0.85).
    body.add_rounded_box(
        Vec3::new(0.0, 0.86, 0.0),
        Vec3::new(0.195, 0.095, 0.13),
        0.028,
        3,
        armor,
        j_pelvis,
    );
    // Belt accent plate wrapping around the pelvis.
    body.add_rounded_box(
        Vec3::new(0.0, 0.91, -0.005),
        Vec3::new(0.205, 0.028, 0.138),
        0.01,
        2,
        accent_blue,
        j_pelvis,
    );
    // Waist actuator column softly blended between pelvis (0) and torso (1).
    body.add_tapered_cylinder_segment(
        Vec3::new(0.0, 0.94, 0.0),
        Vec3::new(0.0, 1.12, 0.0),
        (0.132, 0.145),
        14,
        frame_dark,
        |t| {
            let w_torso = t * 0.7;
            SkinVertexData::normalized([0, 1, 0, 0], [1.0 - w_torso, w_torso, 0.0, 0.0])
        },
    );

    // 1: Torso, chestplate, collar, and back reactor pack (world y = 1.20).
    body.add_rounded_box(
        Vec3::new(0.0, 1.17, 0.0),
        Vec3::new(0.168, 0.11, 0.118),
        0.026,
        3,
        frame_dark,
        j_torso,
    );
    // Armored upper chestplate (slightly proud toward -Z front).
    body.add_rounded_box(
        Vec3::new(0.0, 1.39, -0.01),
        Vec3::new(0.24, 0.175, 0.148),
        0.042,
        4,
        armor,
        j_torso,
    );
    // Front sternum highlight plate facing -Z.
    body.add_rounded_box(
        Vec3::new(0.0, 1.40, -0.148),
        Vec3::new(0.115, 0.085, 0.02),
        0.01,
        2,
        armor_light,
        j_torso,
    );
    // Shoulder yoke trim across upper chest.
    body.add_rounded_box(
        Vec3::new(0.0, 1.525, -0.005),
        Vec3::new(0.215, 0.036, 0.125),
        0.014,
        2,
        accent_blue,
        j_torso,
    );
    // Back reactor pack (+Z back).
    body.add_rounded_box(
        Vec3::new(0.0, 1.38, 0.155),
        Vec3::new(0.145, 0.135, 0.055),
        0.018,
        3,
        frame_dark,
        j_torso,
    );
    body.add_rounded_box(
        Vec3::new(0.0, 1.38, 0.198),
        Vec3::new(0.085, 0.09, 0.018),
        0.008,
        2,
        accent_blue,
        j_torso,
    );
    // Collar ring.
    body.add_tapered_cylinder_segment(
        Vec3::new(0.0, 1.54, 0.0),
        Vec3::new(0.0, 1.635, 0.0),
        (0.098, 0.084),
        14,
        frame_dark,
        |_| j_torso,
    );
    // Glowing cyan chest core emblem in the separate Visor mesh (bound to Torso joint 1).
    visor.add_rounded_box(
        Vec3::new(0.0, 1.40, -0.168),
        Vec3::new(0.042, 0.032, 0.01),
        0.006,
        2,
        visor_cyan,
        j_torso,
    );

    // 2: Head, neck stalk, helmet crest, ear pods, and glowing visor (world y = 1.85, top = 2.00).
    body.add_tapered_cylinder_segment(
        Vec3::new(0.0, 1.625, 0.0),
        Vec3::new(0.0, 1.745, 0.0),
        (0.062, 0.056),
        12,
        frame_dark,
        |t| {
            let w_head = t;
            SkinVertexData::normalized([1, 2, 0, 0], [1.0 - w_head, w_head, 0.0, 0.0])
        },
    );
    // Rounded robotic helmet shell (bottom y = 1.72, top y = 1.98).
    body.add_rounded_box(
        Vec3::new(0.0, 1.85, 0.0),
        Vec3::new(0.128, 0.13, 0.136),
        0.044,
        4,
        armor_light,
        j_head,
    );
    // Lower chin/jaw plate in darker titanium facing -Z.
    body.add_rounded_box(
        Vec3::new(0.0, 1.762, -0.028),
        Vec3::new(0.092, 0.038, 0.112),
        0.016,
        2,
        frame_dark,
        j_head,
    );
    // Helmet dorsal crest reaching exact height y = 2.00.
    body.add_rounded_box(
        Vec3::new(0.0, 1.97, 0.012),
        Vec3::new(0.028, 0.03, 0.112),
        0.012,
        2,
        accent_blue,
        j_head,
    );
    // Ear sensor pods on left/right sides.
    for side in [-1.0_f32, 1.0_f32] {
        body.add_tapered_cylinder_segment(
            Vec3::new(side * 0.118, 1.848, 0.0),
            Vec3::new(side * 0.152, 1.848, 0.0),
            (0.044, 0.038),
            12,
            accent_blue,
            |_| j_head,
        );
    }
    // Glowing wraparound visor band facing -Z (separate "Visor" mesh, sits proud of helmet).
    visor.add_rounded_box(
        Vec3::new(0.0, 1.852, -0.132),
        Vec3::new(0.106, 0.036, 0.022),
        0.01,
        3,
        visor_cyan,
        j_head,
    );

    // 3/4 (Left) and 5/6 (Right) Arms.
    for (side, shoulder_idx, arm_idx) in [(-1.0_f32, 3_u32, 4_u32), (1.0_f32, 5_u32, 6_u32)] {
        let j_shoulder = SkinVertexData::rigid(shoulder_idx);
        let j_arm = SkinVertexData::rigid(arm_idx);
        let j_elbow_blend =
            SkinVertexData::normalized([shoulder_idx, arm_idx, 0, 0], [0.5, 0.5, 0.0, 0.0]);

        let p_shoulder = Vec3::new(side * 0.28, 1.45, 0.0);
        let p_elbow = Vec3::new(side * 0.36, 1.13, 0.0);
        let p_wrist = Vec3::new(side * 0.36, 0.855, 0.0);

        // Shoulder joint socket sphere.
        body.add_sphere(p_shoulder, 0.072, 10, 14, frame_dark, j_shoulder);
        // Sculpted shoulder pauldron cap.
        body.add_rounded_box(
            p_shoulder + Vec3::new(side * 0.042, 0.032, 0.0),
            Vec3::new(0.088, 0.082, 0.102),
            0.028,
            3,
            armor,
            j_shoulder,
        );
        body.add_rounded_box(
            p_shoulder + Vec3::new(side * 0.078, 0.056, 0.0),
            Vec3::new(0.052, 0.024, 0.086),
            0.008,
            2,
            accent_blue,
            j_shoulder,
        );
        // Upper arm connecting shoulder pivot to elbow pivot.
        body.add_tapered_cylinder_segment(
            p_shoulder,
            p_elbow,
            (0.068, 0.058),
            12,
            armor_light,
            |t| {
                let w_elbow = if t > 0.7 { (t - 0.7) / 0.3 * 0.25 } else { 0.0 };
                SkinVertexData::normalized(
                    [shoulder_idx, arm_idx, 0, 0],
                    [1.0 - w_elbow, w_elbow, 0.0, 0.0],
                )
            },
        );
        // Elbow ball joint (blended 50/50 between shoulder and forearm).
        body.add_sphere(p_elbow, 0.058, 8, 12, frame_dark, j_elbow_blend);
        // Forearm gauntlet.
        body.add_tapered_cylinder_segment(
            p_elbow,
            p_wrist,
            (0.056, 0.066),
            12,
            armor,
            |_| j_arm,
        );
        // Wrist cuff accent ring.
        body.add_tapered_cylinder_segment(
            Vec3::new(side * 0.36, 0.895, 0.0),
            Vec3::new(side * 0.36, 0.848, 0.0),
            (0.070, 0.064),
            12,
            accent_blue,
            |_| j_arm,
        );
        // Stylized robot hand/fist.
        body.add_rounded_box(
            Vec3::new(side * 0.36, 0.798, -0.005),
            Vec3::new(0.048, 0.055, 0.058),
            0.018,
            2,
            frame_dark,
            j_arm,
        );
        // Knuckle guard plate facing outward.
        body.add_rounded_box(
            Vec3::new(side * 0.402, 0.80, -0.01),
            Vec3::new(0.014, 0.038, 0.046),
            0.005,
            2,
            armor_light,
            j_arm,
        );
    }

    // 7 (Left) and 8 (Right) Legs with boots seated flat at y = 0.0 facing -Z.
    for (side, leg_idx) in [(-1.0_f32, 7_u32), (1.0_f32, 8_u32)] {
        let j_leg = SkinVertexData::rigid(leg_idx);
        let x = side * 0.14;

        // Hip joint socket.
        body.add_sphere(Vec3::new(x, 0.80, 0.0), 0.08, 10, 14, frame_dark, j_leg);
        // Thigh armor.
        body.add_tapered_cylinder_segment(
            Vec3::new(x, 0.785, 0.0),
            Vec3::new(x, 0.445, 0.0),
            (0.092, 0.076),
            14,
            armor,
            |_| j_leg,
        );
        // Outer thigh cobalt trim panel.
        body.add_rounded_box(
            Vec3::new(x + side * 0.076, 0.625, 0.0),
            Vec3::new(0.018, 0.10, 0.052),
            0.006,
            2,
            accent_blue,
            j_leg,
        );
        // Knee joint ball and forward knee pad (-Z).
        body.add_sphere(Vec3::new(x, 0.43, 0.0), 0.068, 8, 12, frame_dark, j_leg);
        body.add_rounded_box(
            Vec3::new(x, 0.435, -0.068),
            Vec3::new(0.056, 0.066, 0.028),
            0.012,
            2,
            armor_light,
            j_leg,
        );
        // Lower leg / greave armor.
        body.add_tapered_cylinder_segment(
            Vec3::new(x, 0.415, 0.0),
            Vec3::new(x, 0.105, 0.0),
            (0.074, 0.084),
            14,
            armor,
            |_| j_leg,
        );
        // Ankle collar.
        body.add_tapered_cylinder_segment(
            Vec3::new(x, 0.13, 0.0),
            Vec3::new(x, 0.085, 0.0),
            (0.088, 0.078),
            12,
            frame_dark,
            |_| j_leg,
        );
        // Flat-soled armored boot: bottom center - half_y == 0.048 - 0.048 == 0.0.
        body.add_rounded_box(
            Vec3::new(x, 0.048, -0.045),
            Vec3::new(0.072, 0.048, 0.135),
            0.016,
            3,
            frame_dark,
            j_leg,
        );
        // Armored upper foot shell extending forward toward -Z toe.
        body.add_rounded_box(
            Vec3::new(x, 0.068, -0.062),
            Vec3::new(0.064, 0.036, 0.112),
            0.014,
            2,
            armor_light,
            j_leg,
        );
        // Cobalt toe accent bar.
        body.add_rounded_box(
            Vec3::new(x, 0.042, -0.172),
            Vec3::new(0.058, 0.024, 0.022),
            0.008,
            2,
            accent_blue,
            j_leg,
        );
    }

    RiggedModelData {
        meshes: vec![
            ("Body".to_string(), body.finish()),
            ("Visor".to_string(), visor.finish()),
        ],
        skeleton,
        clips,
    }
}
