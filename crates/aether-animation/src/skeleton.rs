//! Hierarchical skeletons, joint poses, and skinning matrix evaluation.
//!
//! Coordinate convention: right-handed Y-up (`+X` right, `+Y` up, `-Z` forward).

use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Maximum number of joints supported by fixed-size GPU skinning palettes.
pub const MAX_JOINTS: usize = 64;

/// Local TRS transform of a single skeleton joint.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointPose {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for JointPose {
    fn default() -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl JointPose {
    /// Creates a pose from translation, rotation, and scale.
    pub fn new(translation: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            translation,
            rotation,
            scale,
        }
    }

    /// Creates a pose from a local translation with identity rotation and unit scale.
    pub fn from_translation(translation: Vec3) -> Self {
        Self {
            translation,
            ..Self::default()
        }
    }

    /// Converts this local TRS pose into a 4x4 transformation matrix.
    pub fn local_matrix(&self) -> Mat4 {
        let rot = safe_normalize(self.rotation);
        Mat4::from_scale_rotation_translation(self.scale, rot, self.translation)
    }

    /// Linearly interpolates translation/scale and spherically interpolates rotation.
    pub fn lerp(a: JointPose, b: JointPose, t: f32) -> JointPose {
        let t = t.clamp(0.0, 1.0);
        let ra = safe_normalize(a.rotation);
        let rb = safe_normalize(b.rotation);
        JointPose {
            translation: a.translation.lerp(b.translation, t),
            rotation: safe_normalize(ra.slerp(rb, t)),
            scale: a.scale.lerp(b.scale, t),
        }
    }
}

/// Normalizes a quaternion, falling back to identity when near-zero or non-finite.
#[inline]
pub(crate) fn safe_normalize(q: Quat) -> Quat {
    let len_sq = q.length_squared();
    if len_sq.is_finite() && len_sq > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

/// Blends two joint pose slices element-wise with factor `t` in `[0, 1]`.
pub(crate) fn blend_pose_slices(a: &[JointPose], b: &[JointPose], t: f32) -> Vec<JointPose> {
    let count = a.len().max(b.len());
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let pa = a.get(i).copied().unwrap_or_default();
        let pb = b.get(i).copied().unwrap_or_default();
        out.push(JointPose::lerp(pa, pb, t));
    }
    out
}

/// Blends multiple weighted pose slices using hemisphere-aligned quaternion accumulation.
pub(crate) fn blend_weighted_poses(
    weighted: &[(f32, Vec<JointPose>)],
    fallback: &[JointPose],
) -> Vec<JointPose> {
    let Some((_, first)) = weighted.first() else {
        return fallback.to_vec();
    };
    let count = fallback.len().max(first.len());
    let mut out = Vec::with_capacity(count);

    for i in 0..count {
        let ref_rot = safe_normalize(first.get(i).copied().unwrap_or_default().rotation);
        let mut translation = Vec3::ZERO;
        let mut scale = Vec3::ZERO;
        let mut rot_sum = Vec4Accum::ZERO;
        let mut weight_sum = 0.0f32;

        for (w, poses) in weighted {
            if *w <= 0.0 {
                continue;
            }
            let pose = poses
                .get(i)
                .copied()
                .unwrap_or_else(|| fallback.get(i).copied().unwrap_or_default());
            translation += pose.translation * *w;
            scale += pose.scale * *w;
            let mut q = safe_normalize(pose.rotation);
            if q.dot(ref_rot) < 0.0 {
                q = -q;
            }
            rot_sum.add_scaled(q, *w);
            weight_sum += *w;
        }

        if weight_sum <= 1e-8 {
            out.push(fallback.get(i).copied().unwrap_or_default());
        } else {
            let inv = 1.0 / weight_sum;
            out.push(JointPose {
                translation: translation * inv,
                rotation: rot_sum.to_normalized_quat(),
                scale: scale * inv,
            });
        }
    }
    out
}

#[derive(Copy, Clone)]
struct Vec4Accum {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

impl Vec4Accum {
    const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 0.0,
    };

    #[inline]
    fn add_scaled(&mut self, q: Quat, weight: f32) {
        self.x += q.x * weight;
        self.y += q.y * weight;
        self.z += q.z * weight;
        self.w += q.w * weight;
    }

    #[inline]
    fn to_normalized_quat(self) -> Quat {
        safe_normalize(Quat::from_xyzw(self.x, self.y, self.z, self.w))
    }
}

/// A single joint definition in a [`Skeleton`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Joint {
    pub name: String,
    pub parent: Option<usize>,
    pub inverse_bind_matrix: Mat4,
    pub rest_pose: JointPose,
}

/// Hierarchical skeleton asset holding joints, rest poses, and inverse bind matrices.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Skeleton {
    pub name: String,
    pub joints: Vec<Joint>,
}

impl Skeleton {
    /// Returns the rest-pose local transforms for all joints.
    pub fn rest_poses(&self) -> Vec<JointPose> {
        self.joints.iter().map(|j| j.rest_pose).collect()
    }

    /// Evaluates model-space world matrices for each joint, handling arbitrary parent ordering
    /// and defending against cyclic or out-of-bounds parent indices.
    pub fn compute_world_matrices(&self, local_poses: &[JointPose]) -> Vec<Mat4> {
        let count = self.joints.len();
        let mut world = vec![Mat4::IDENTITY; count];
        // 0 = unvisited, 1 = visiting (cycle guard), 2 = computed
        let mut state = vec![0u8; count];

        for i in 0..count {
            self.eval_joint_world(i, local_poses, &mut world, &mut state);
        }
        world
    }

    fn eval_joint_world(
        &self,
        index: usize,
        local_poses: &[JointPose],
        world: &mut [Mat4],
        state: &mut [u8],
    ) -> Mat4 {
        match state[index] {
            2 => return world[index],
            1 => {
                // Cycle detected: fall back to this joint's local transform so evaluation terminates.
                let local = local_poses
                    .get(index)
                    .copied()
                    .unwrap_or(self.joints[index].rest_pose)
                    .local_matrix();
                world[index] = local;
                return local;
            }
            _ => {}
        }

        state[index] = 1;
        let local = local_poses
            .get(index)
            .copied()
            .unwrap_or(self.joints[index].rest_pose)
            .local_matrix();

        let mat = match self.joints[index].parent {
            Some(parent_idx) if parent_idx < self.joints.len() && parent_idx != index => {
                let parent_world = self.eval_joint_world(parent_idx, local_poses, world, state);
                parent_world * local
            }
            _ => local,
        };

        world[index] = mat;
        state[index] = 2;
        mat
    }

    /// Computes skinning matrices (`world * inverse_bind_matrix`) for each joint.
    pub fn compute_skin_matrices(&self, local_poses: &[JointPose]) -> Vec<Mat4> {
        let worlds = self.compute_world_matrices(local_poses);
        self.joints
            .iter()
            .zip(worlds)
            .map(|(joint, world)| world * joint.inverse_bind_matrix)
            .collect()
    }

    /// Finds a joint index by exact name.
    pub fn find_joint(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.name == name)
    }

    /// Recomputes every joint's `inverse_bind_matrix` from its current `rest_pose`.
    pub fn recompute_inverse_bind_matrices(&mut self) {
        let rest = self.rest_poses();
        let worlds = self.compute_world_matrices(&rest);
        for (joint, world) in self.joints.iter_mut().zip(worlds) {
            joint.inverse_bind_matrix = world.inverse();
        }
    }

    /// Built-in 9-joint demo biped facing `-Z` (right-handed Y-up).
    ///
    /// Joint indices:
    /// - `0: Pelvis` (world `y = 0.85`)
    /// - `1: Torso` (world `y = 1.20`)
    /// - `2: Head` (world `y = 1.85`)
    /// - `3: LeftShoulder` (world `(-0.28, 1.45, 0.0)`)
    /// - `4: LeftArm` (world `(-0.36, 1.13, 0.0)`)
    /// - `5: RightShoulder` (world `(0.28, 1.45, 0.0)`)
    /// - `6: RightArm` (world `(0.36, 1.13, 0.0)`)
    /// - `7: LeftLeg` (hip pivot at `(-0.14, 0.80, 0.0)`, leg geometry extends to feet at `y = 0.0`)
    /// - `8: RightLeg` (hip pivot at `(0.14, 0.80, 0.0)`, leg geometry extends to feet at `y = 0.0`)
    pub fn demo_biped() -> Self {
        let joint = |name: &str, parent: Option<usize>, translation: Vec3| Joint {
            name: name.to_string(),
            parent,
            inverse_bind_matrix: Mat4::IDENTITY,
            rest_pose: JointPose::from_translation(translation),
        };

        let mut skeleton = Self {
            name: "DemoBiped".to_string(),
            joints: vec![
                joint("Pelvis", None, Vec3::new(0.0, 0.85, 0.0)),
                joint("Torso", Some(0), Vec3::new(0.0, 0.35, 0.0)),
                joint("Head", Some(1), Vec3::new(0.0, 0.65, 0.0)),
                joint("LeftShoulder", Some(1), Vec3::new(-0.28, 0.25, 0.0)),
                joint("LeftArm", Some(3), Vec3::new(-0.08, -0.32, 0.0)),
                joint("RightShoulder", Some(1), Vec3::new(0.28, 0.25, 0.0)),
                joint("RightArm", Some(5), Vec3::new(0.08, -0.32, 0.0)),
                joint("LeftLeg", Some(0), Vec3::new(-0.14, -0.05, 0.0)),
                joint("RightLeg", Some(0), Vec3::new(0.14, -0.05, 0.0)),
            ],
        };
        skeleton.recompute_inverse_bind_matrices();
        skeleton
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_mat4_approx_eq(a: Mat4, b: Mat4, eps: f32) {
        let aa = a.to_cols_array();
        let ba = b.to_cols_array();
        for i in 0..16 {
            assert!(
                (aa[i] - ba[i]).abs() <= eps,
                "matrix mismatch at index {i}: {} vs {} (diff {})",
                aa[i],
                ba[i],
                (aa[i] - ba[i]).abs()
            );
        }
    }

    #[test]
    fn demo_biped_rest_pose_produces_identity_skin_matrices() {
        let skel = Skeleton::demo_biped();
        assert_eq!(skel.joints.len(), 9);
        assert!(skel.joints.len() <= MAX_JOINTS);

        assert_eq!(skel.find_joint("Pelvis"), Some(0));
        assert_eq!(skel.find_joint("Torso"), Some(1));
        assert_eq!(skel.find_joint("Head"), Some(2));
        assert_eq!(skel.find_joint("LeftShoulder"), Some(3));
        assert_eq!(skel.find_joint("LeftArm"), Some(4));
        assert_eq!(skel.find_joint("RightShoulder"), Some(5));
        assert_eq!(skel.find_joint("RightArm"), Some(6));
        assert_eq!(skel.find_joint("LeftLeg"), Some(7));
        assert_eq!(skel.find_joint("RightLeg"), Some(8));
        assert_eq!(skel.find_joint("Missing"), None);

        let rest = skel.rest_poses();
        let worlds = skel.compute_world_matrices(&rest);
        assert!((worlds[0].w_axis.y - 0.85).abs() < 1e-5);
        assert!((worlds[2].w_axis.y - 1.85).abs() < 1e-5);

        let skins = skel.compute_skin_matrices(&rest);
        for (i, m) in skins.iter().enumerate() {
            assert_mat4_approx_eq(*m, Mat4::IDENTITY, 1e-5);
            assert!(m.is_finite(), "skin matrix {i} must be finite");
        }
    }

    #[test]
    fn out_of_order_parents_evaluate_correctly() {
        let skel = Skeleton {
            name: "Reordered".into(),
            joints: vec![
                Joint {
                    name: "Child".into(),
                    parent: Some(1),
                    inverse_bind_matrix: Mat4::IDENTITY,
                    rest_pose: JointPose::from_translation(Vec3::new(0.0, 2.0, 0.0)),
                },
                Joint {
                    name: "Root".into(),
                    parent: None,
                    inverse_bind_matrix: Mat4::IDENTITY,
                    rest_pose: JointPose::from_translation(Vec3::new(1.0, 3.0, 0.0)),
                },
            ],
        };
        let worlds = skel.compute_world_matrices(&skel.rest_poses());
        assert_eq!(worlds[0].w_axis.truncate(), Vec3::new(1.0, 5.0, 0.0));
        assert_eq!(worlds[1].w_axis.truncate(), Vec3::new(1.0, 3.0, 0.0));
    }

    #[test]
    fn cyclic_parents_do_not_overflow_stack() {
        let skel = Skeleton {
            name: "Cyclic".into(),
            joints: vec![
                Joint {
                    name: "A".into(),
                    parent: Some(1),
                    inverse_bind_matrix: Mat4::IDENTITY,
                    rest_pose: JointPose::from_translation(Vec3::X),
                },
                Joint {
                    name: "B".into(),
                    parent: Some(0),
                    inverse_bind_matrix: Mat4::IDENTITY,
                    rest_pose: JointPose::from_translation(Vec3::Y),
                },
            ],
        };
        let worlds = skel.compute_world_matrices(&skel.rest_poses());
        assert!(worlds[0].is_finite() && worlds[1].is_finite());
    }

    #[test]
    fn joint_pose_lerp_slerps_rotation() {
        let a = JointPose::new(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE);
        let b = JointPose::new(
            Vec3::new(2.0, 4.0, 6.0),
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            Vec3::splat(3.0),
        );
        let mid = JointPose::lerp(a, b, 0.5);
        assert!((mid.translation - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-5);
        assert!((mid.scale - Vec3::splat(2.0)).length() < 1e-5);
        let expected_rot = Quat::from_rotation_y(std::f32::consts::FRAC_PI_4);
        assert!(mid.rotation.dot(expected_rot).abs() > 0.9999);
    }
}
