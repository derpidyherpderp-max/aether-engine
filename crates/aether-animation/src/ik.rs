//! Analytic 2-bone IK, multi-bone FABRIK IK, and humanoid skeleton clip retargeting.

use std::collections::HashMap;

use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::clip::{AnimationClip, JointTrack};
use crate::skeleton::{safe_normalize, JointPose, Skeleton};

/// Result returned by [`solve_two_bone_ik`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TwoBoneIkResult {
    pub reached: bool,
    pub end_error: f32,
}

/// Result returned by [`solve_fabrik_ik`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FabrikIkResult {
    pub iterations: u32,
    pub end_error: f32,
    pub reached: bool,
}

/// Joint index mapping and root height scale factor for [`retarget_clip`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RetargetMap {
    /// `(source_joint_index, target_joint_index)` pairs.
    pub pairs: Vec<(usize, usize)>,
    /// Scale multiplier applied to root/joint translation deltas (`target_rest_h / source_rest_h`).
    pub root_scale: f32,
}

impl RetargetMap {
    /// Automatically matches joints between two skeletons using normalized humanoid bone aliases
    /// (case-insensitive, stripping common rigging prefixes like `mixamorig:`, `bip01_`, `def_`, `jnt_`).
    pub fn auto_match_humanoid(source: &Skeleton, target: &Skeleton) -> Self {
        let mut target_by_canon: HashMap<String, usize> = HashMap::new();
        for (idx, joint) in target.joints.iter().enumerate() {
            let canon = canonical_bone_name(&joint.name);
            target_by_canon.entry(canon).or_insert(idx);
        }

        let mut pairs = Vec::new();
        let mut used_targets = vec![false; target.joints.len()];
        for (src_idx, joint) in source.joints.iter().enumerate() {
            let canon = canonical_bone_name(&joint.name);
            if let Some(&tgt_idx) = target_by_canon.get(&canon) {
                if !used_targets[tgt_idx] {
                    used_targets[tgt_idx] = true;
                    pairs.push((src_idx, tgt_idx));
                }
            }
        }

        let src_rest = source.rest_poses();
        let tgt_rest = target.rest_poses();
        let src_worlds = source.compute_world_matrices(&src_rest);
        let tgt_worlds = target.compute_world_matrices(&tgt_rest);
        let src_hip_y = find_hips_height(source, &src_worlds);
        let tgt_hip_y = find_hips_height(target, &tgt_worlds);
        let root_scale = if src_hip_y > 1e-4 && tgt_hip_y > 1e-4 {
            (tgt_hip_y / src_hip_y).clamp(0.1, 10.0)
        } else {
            1.0
        };

        Self { pairs, root_scale }
    }
}

fn find_hips_height(skeleton: &Skeleton, worlds: &[glam::Mat4]) -> f32 {
    for (idx, joint) in skeleton.joints.iter().enumerate() {
        let c = canonical_bone_name(&joint.name);
        if c == "hips" || joint.parent.is_none() {
            let y = worlds.get(idx).map(|m| m.w_axis.y.abs()).unwrap_or(0.0);
            if y > 1e-3 {
                return y;
            }
        }
    }
    0.0
}

/// Normalizes a bone name into a canonical humanoid identifier.
pub fn canonical_bone_name(raw: &str) -> String {
    let mut s = raw.trim().to_ascii_lowercase();
    for prefix in ["mixamorig:", "mixamorig_", "bip01_", "bip001_", "def_", "jnt_", "bone_"] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.to_string();
        }
    }
    let s = s.replace(['-', ' ', '.'], "_");
    let parts: Vec<&str> = s.split('_').filter(|p| !p.is_empty()).collect();
    let joined = parts.join("_");

    // Normalize common left/right prefix/suffix conventions.
    let (side, core) = if let Some(rest) = joined.strip_prefix("left_") {
        ("left_", rest)
    } else if let Some(rest) = joined.strip_prefix("l_") {
        ("left_", rest)
    } else if let Some(rest) = joined.strip_prefix("right_") {
        ("right_", rest)
    } else if let Some(rest) = joined.strip_prefix("r_") {
        ("right_", rest)
    } else if let Some(rest) = joined.strip_suffix("_l") {
        ("left_", rest)
    } else if let Some(rest) = joined.strip_suffix("_left") {
        ("left_", rest)
    } else if let Some(rest) = joined.strip_suffix("_r") {
        ("right_", rest)
    } else if let Some(rest) = joined.strip_suffix("_right") {
        ("right_", rest)
    } else {
        ("", joined.as_str())
    };

    let core_canon = match core {
        "pelvis" | "hip" | "hips" | "root_hips" => "hips",
        "upperarm" | "upper_arm" | "arm" => "upper_arm",
        "forearm" | "lowerarm" | "lower_arm" => "forearm",
        "thigh" | "upperleg" | "upper_leg" | "leg" => "thigh",
        "shin" | "calf" | "lowerleg" | "lower_leg" => "shin",
        "leftarm" => return "left_upper_arm".to_string(),
        "rightarm" => return "right_upper_arm".to_string(),
        "leftforearm" => return "left_forearm".to_string(),
        "rightforearm" => return "right_forearm".to_string(),
        "leftupleg" => return "left_thigh".to_string(),
        "rightupleg" => return "right_thigh".to_string(),
        "leftleg" => return "left_shin".to_string(),
        "rightleg" => return "right_shin".to_string(),
        "lefthand" => return "left_hand".to_string(),
        "righthand" => return "right_hand".to_string(),
        "leftfoot" => return "left_foot".to_string(),
        "rightfoot" => return "right_foot".to_string(),
        other => other,
    };

    if side.is_empty() {
        core_canon.to_string()
    } else {
        format!("{side}{core_canon}")
    }
}

/// Solves analytic 2-bone inverse kinematics using the Law of Cosines with a pole vector
/// controlling the elbow/knee bend plane.
#[allow(clippy::too_many_arguments)]
pub fn solve_two_bone_ik(
    skeleton: &Skeleton,
    poses: &mut [JointPose],
    root_idx: usize,
    mid_idx: usize,
    end_idx: usize,
    target_world: Vec3,
    pole_world: Vec3,
    weight: f32,
) -> TwoBoneIkResult {
    let n = skeleton.joints.len();
    if root_idx >= n
        || mid_idx >= n
        || end_idx >= n
        || root_idx >= poses.len()
        || mid_idx >= poses.len()
        || end_idx >= poses.len()
        || !weight.is_finite()
        || !target_world.is_finite()
        || !pole_world.is_finite()
    {
        return TwoBoneIkResult {
            reached: false,
            end_error: f32::INFINITY,
        };
    }

    let w = weight.clamp(0.0, 1.0);
    let worlds = skeleton.compute_world_matrices(poses);
    let p_root = worlds[root_idx].w_axis.truncate();
    let p_mid = worlds[mid_idx].w_axis.truncate();
    let p_end = worlds[end_idx].w_axis.truncate();

    if w <= 1e-6 {
        let err = (p_end - target_world).length();
        return TwoBoneIkResult {
            reached: err < 1e-2,
            end_error: err,
        };
    }

    let len_a = (p_mid - p_root).length();
    let len_b = (p_end - p_mid).length();
    if len_a < 1e-5 || len_b < 1e-5 {
        let err = (p_end - target_world).length();
        return TwoBoneIkResult {
            reached: err < 1e-2,
            end_error: err,
        };
    }

    let min_reach = (len_a - len_b).abs() + 1e-4;
    let max_reach = (len_a + len_b - 1e-4).max(min_reach);
    let to_target = target_world - p_root;
    let raw_dist = to_target.length();
    let dir = if raw_dist > 1e-5 {
        to_target / raw_dist
    } else {
        (p_end - p_root).normalize_or(Vec3::NEG_Z)
    };
    let dist = raw_dist.clamp(min_reach, max_reach);
    let target_clamped = p_root + dir * dist;

    // Build orthonormal bend plane spanned by `dir` and projected pole vector.
    let to_pole = pole_world - p_root;
    let pole_proj = to_pole - dir * to_pole.dot(dir);
    let bend_normal = if pole_proj.length_squared() > 1e-6 {
        pole_proj.normalize()
    } else {
        let fallback_up = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        dir.cross(fallback_up).cross(dir).normalize_or(Vec3::X)
    };

    let cos_alpha = ((len_a * len_a + dist * dist - len_b * len_b) / (2.0 * len_a * dist))
        .clamp(-1.0, 1.0);
    let sin_alpha = (1.0 - cos_alpha * cos_alpha).max(0.0).sqrt();
    let mid_target = p_root + (dir * cos_alpha + bend_normal * sin_alpha) * len_a;

    // Swing root joint so (p_mid - p_root) aligns with (mid_target - p_root).
    let orig_root_rot = poses[root_idx].rotation;
    let orig_mid_rot = poses[mid_idx].rotation;

    let root_cur_dir = (p_mid - p_root).normalize_or(dir);
    let root_dst_dir = (mid_target - p_root).normalize_or(dir);
    let root_delta = Quat::from_rotation_arc(root_cur_dir, root_dst_dir);
    let root_world_q = world_rotation(&worlds[root_idx]);
    let root_parent_q = parent_world_rotation(skeleton, &worlds, root_idx);
    let root_new_local = safe_normalize(root_parent_q.inverse() * (root_delta * root_world_q));
    poses[root_idx].rotation = safe_normalize(orig_root_rot.slerp(root_new_local, w));

    // Re-evaluate mid & end world positions after rotating root, then swing mid joint.
    let worlds_after_root = skeleton.compute_world_matrices(poses);
    let p_mid_after = worlds_after_root[mid_idx].w_axis.truncate();
    let p_end_after = worlds_after_root[end_idx].w_axis.truncate();
    let mid_cur_dir = (p_end_after - p_mid_after).normalize_or(dir);
    let mid_dst_dir = (target_clamped - p_mid_after).normalize_or(dir);
    let mid_delta = Quat::from_rotation_arc(mid_cur_dir, mid_dst_dir);
    let mid_world_q = world_rotation(&worlds_after_root[mid_idx]);
    let mid_parent_q = parent_world_rotation(skeleton, &worlds_after_root, mid_idx);
    let mid_new_local = safe_normalize(mid_parent_q.inverse() * (mid_delta * mid_world_q));
    poses[mid_idx].rotation = safe_normalize(orig_mid_rot.slerp(mid_new_local, w));

    let final_worlds = skeleton.compute_world_matrices(poses);
    let end_error = (final_worlds[end_idx].w_axis.truncate() - target_world).length();
    TwoBoneIkResult {
        reached: end_error < 1e-2,
        end_error,
    }
}

/// Solves multi-bone inverse kinematics using iterative FABRIK (Forward And Backward Reaching IK).
pub fn solve_fabrik_ik(
    skeleton: &Skeleton,
    poses: &mut [JointPose],
    chain: &[usize],
    target_world: Vec3,
    max_iterations: u32,
    tolerance: f32,
    weight: f32,
) -> FabrikIkResult {
    let n = skeleton.joints.len();
    if chain.len() < 2
        || chain.iter().any(|&i| i >= n || i >= poses.len())
        || !weight.is_finite()
        || !target_world.is_finite()
    {
        return FabrikIkResult {
            iterations: 0,
            end_error: f32::INFINITY,
            reached: false,
        };
    }

    let w = weight.clamp(0.0, 1.0);
    let tol = tolerance.max(1e-5);
    let orig_worlds = skeleton.compute_world_matrices(poses);
    if w <= 1e-6 {
        let err = (orig_worlds[*chain.last().unwrap()].w_axis.truncate() - target_world).length();
        return FabrikIkResult {
            iterations: 0,
            end_error: err,
            reached: err <= tol,
        };
    }

    let k = chain.len();
    let mut positions: Vec<Vec3> = chain.iter().map(|&i| orig_worlds[i].w_axis.truncate()).collect();
    let mut lengths = Vec::with_capacity(k - 1);
    for i in 0..(k - 1) {
        lengths.push((positions[i + 1] - positions[i]).length().max(1e-5));
    }
    let root_anchor = positions[0];
    let total_len: f32 = lengths.iter().sum();

    let mut iterations = 0u32;
    if (target_world - root_anchor).length() >= total_len {
        let dir = (target_world - root_anchor).normalize_or(Vec3::Y);
        for i in 0..(k - 1) {
            positions[i + 1] = positions[i] + dir * lengths[i];
        }
        iterations = 1;
    } else {
        for iter in 0..max_iterations.max(1) {
            iterations = iter + 1;
            if (positions[k - 1] - target_world).length() <= tol {
                break;
            }
            // Forward reaching: pin effector to target and pull chain backward.
            positions[k - 1] = target_world;
            for i in (0..(k - 1)).rev() {
                let dir = (positions[i] - positions[i + 1]).normalize_or(Vec3::Y);
                positions[i] = positions[i + 1] + dir * lengths[i];
            }
            // Backward reaching: pin root anchor and push chain forward.
            positions[0] = root_anchor;
            for i in 0..(k - 1) {
                let dir = (positions[i + 1] - positions[i]).normalize_or(Vec3::Y);
                positions[i + 1] = positions[i] + dir * lengths[i];
            }
        }
    }

    // Reconstruct local joint rotations from root to tip.
    let orig_local_rots: Vec<Quat> = chain.iter().map(|&i| poses[i].rotation).collect();
    for i in 0..(k - 1) {
        let joint_idx = chain[i];
        let child_idx = chain[i + 1];
        let worlds = skeleton.compute_world_matrices(poses);
        let p_joint = worlds[joint_idx].w_axis.truncate();
        let p_child = worlds[child_idx].w_axis.truncate();
        let cur_dir = (p_child - p_joint).normalize_or(Vec3::Y);
        let dst_dir = (positions[i + 1] - p_joint).normalize_or(cur_dir);
        let delta = Quat::from_rotation_arc(cur_dir, dst_dir);
        let cur_world_q = world_rotation(&worlds[joint_idx]);
        let parent_q = parent_world_rotation(skeleton, &worlds, joint_idx);
        let new_local = safe_normalize(parent_q.inverse() * (delta * cur_world_q));
        poses[joint_idx].rotation = safe_normalize(orig_local_rots[i].slerp(new_local, w));
    }

    let final_worlds = skeleton.compute_world_matrices(poses);
    let end_error = (final_worlds[chain[k - 1]].w_axis.truncate() - target_world).length();
    FabrikIkResult {
        iterations,
        end_error,
        reached: end_error <= tol.max(1e-2),
    }
}

/// Retargets an [`AnimationClip`] from `source` skeleton onto `target` skeleton using `map`.
pub fn retarget_clip(
    clip: &AnimationClip,
    source: &Skeleton,
    target: &Skeleton,
    map: &RetargetMap,
) -> AnimationClip {
    let mut src_to_tgt: HashMap<usize, usize> = HashMap::new();
    for &(src_idx, tgt_idx) in &map.pairs {
        if src_idx < source.joints.len() && tgt_idx < target.joints.len() {
            src_to_tgt.insert(src_idx, tgt_idx);
        }
    }
    let scale = if map.root_scale.is_finite() && map.root_scale > 0.0 {
        map.root_scale
    } else {
        1.0
    };

    let mut tracks = Vec::with_capacity(clip.tracks.len());
    for src_track in &clip.tracks {
        let Some(&tgt_idx) = src_to_tgt.get(&src_track.joint_index) else {
            continue;
        };
        let src_rest = source.joints[src_track.joint_index].rest_pose;
        let tgt_rest = target.joints[tgt_idx].rest_pose;
        let src_rest_r_inv = safe_normalize(src_rest.rotation).inverse();
        let tgt_rest_r = safe_normalize(tgt_rest.rotation);

        let translations = src_track
            .translations
            .iter()
            .map(|&t| tgt_rest.translation + (t - src_rest.translation) * scale)
            .collect();
        let rotations = src_track
            .rotations
            .iter()
            .map(|&r| safe_normalize(tgt_rest_r * (src_rest_r_inv * safe_normalize(r))))
            .collect();
        let scales = src_track.scales.clone();

        tracks.push(JointTrack {
            joint_index: tgt_idx,
            times: src_track.times.clone(),
            translations,
            rotations,
            scales,
        });
    }

    AnimationClip {
        name: format!("{} (Retargeted)", clip.name),
        duration: clip.duration,
        looping: clip.looping,
        tracks,
    }
}

fn world_rotation(mat: &glam::Mat4) -> Quat {
    let (_, rot, _) = mat.to_scale_rotation_translation();
    safe_normalize(rot)
}

fn parent_world_rotation(skeleton: &Skeleton, worlds: &[glam::Mat4], idx: usize) -> Quat {
    skeleton.joints[idx]
        .parent
        .filter(|&p| p < worlds.len())
        .map(|p| world_rotation(&worlds[p]))
        .unwrap_or(Quat::IDENTITY)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skeleton::Joint;
    use glam::Mat4;

    fn make_chain_skeleton(names: &[&str], bone_len: f32) -> Skeleton {
        let mut joints = Vec::with_capacity(names.len());
        for (i, &name) in names.iter().enumerate() {
            let parent = i.checked_sub(1);
            let rest_pose = JointPose::from_translation(if i == 0 {
                Vec3::ZERO
            } else {
                Vec3::new(0.0, bone_len, 0.0)
            });
            joints.push(Joint {
                name: name.to_string(),
                parent,
                inverse_bind_matrix: Mat4::IDENTITY,
                rest_pose,
            });
        }
        Skeleton {
            name: "Chain".to_string(),
            joints,
        }
    }

    #[test]
    fn two_bone_ik_reaches_target_respects_pole_and_clamps_unreachable() {
        let skel = make_chain_skeleton(&["UpperArm", "Forearm", "Hand"], 1.0);
        let mut poses = skel.rest_poses();

        let target = Vec3::new(1.0, 1.0, 0.0);
        let pole_pos = Vec3::new(0.0, 1.0, 2.0);
        let res = solve_two_bone_ik(&skel, &mut poses, 0, 1, 2, target, pole_pos, 1.0);
        assert!(res.reached, "expected reached, error={}", res.end_error);
        assert!(res.end_error < 1e-3, "end_error={}", res.end_error);
        let mid_z_pos = skel.compute_world_matrices(&poses)[1].w_axis.z;
        assert!(mid_z_pos > 0.1, "expected +Z bend toward pole, got {mid_z_pos}");

        // Flip pole vector to -Z and ensure knee/elbow flips sides.
        let mut poses_neg = skel.rest_poses();
        let pole_neg = Vec3::new(0.0, 1.0, -2.0);
        let res_neg = solve_two_bone_ik(&skel, &mut poses_neg, 0, 1, 2, target, pole_neg, 1.0);
        assert!(res_neg.reached);
        let mid_z_neg = skel.compute_world_matrices(&poses_neg)[1].w_axis.z;
        assert!(mid_z_neg < -0.1, "expected -Z bend toward flipped pole, got {mid_z_neg}");

        // Unreachable target clamps cleanly without NaNs.
        let mut poses_far = skel.rest_poses();
        let res_far = solve_two_bone_ik(&skel, &mut poses_far, 0, 1, 2, Vec3::new(5.0, 0.0, 0.0), pole_pos, 1.0);
        assert!(!res_far.reached);
        let far_end = skel.compute_world_matrices(&poses_far)[2].w_axis.truncate();
        assert!(far_end.is_finite());
        assert!((far_end.length() - 2.0).abs() < 0.05);
    }

    #[test]
    fn fabrik_multi_bone_chain_converges_and_respects_zero_weight() {
        let skel = make_chain_skeleton(&["J0", "J1", "J2", "J3", "Tip"], 0.75);
        let orig = skel.rest_poses();
        let mut poses_zero = orig.clone();
        let target = Vec3::new(1.2, 1.6, 0.5);
        let res0 = solve_fabrik_ik(&skel, &mut poses_zero, &[0, 1, 2, 3, 4], target, 16, 1e-3, 0.0);
        assert_eq!(res0.iterations, 0);
        assert_eq!(poses_zero, orig);

        let mut poses = orig;
        let res = solve_fabrik_ik(&skel, &mut poses, &[0, 1, 2, 3, 4], target, 24, 1e-3, 1.0);
        assert!(res.reached, "FABRIK did not converge: {res:?}");
        assert!(res.end_error < 1e-2, "end_error={}", res.end_error);
    }

    #[test]
    fn retarget_clip_matches_aliases_and_scales_root_motion() {
        let src = Skeleton {
            name: "Source".to_string(),
            joints: vec![
                Joint {
                    name: "mixamorig:Hips".to_string(),
                    parent: None,
                    inverse_bind_matrix: Mat4::IDENTITY,
                    rest_pose: JointPose::from_translation(Vec3::new(0.0, 1.0, 0.0)),
                },
                Joint {
                    name: "mixamorig:LeftArm".to_string(),
                    parent: Some(0),
                    inverse_bind_matrix: Mat4::IDENTITY,
                    rest_pose: JointPose::from_translation(Vec3::new(-0.2, 0.4, 0.0)),
                },
            ],
        };
        let tgt = Skeleton {
            name: "Target".to_string(),
            joints: vec![
                Joint {
                    name: "DEF_Left_Upper_Arm".to_string(),
                    parent: Some(1),
                    inverse_bind_matrix: Mat4::IDENTITY,
                    rest_pose: JointPose::from_translation(Vec3::new(-0.3, 0.6, 0.0)),
                },
                Joint {
                    name: "pelvis".to_string(),
                    parent: None,
                    inverse_bind_matrix: Mat4::IDENTITY,
                    rest_pose: JointPose::from_translation(Vec3::new(0.0, 1.5, 0.0)),
                },
            ],
        };

        let map = RetargetMap::auto_match_humanoid(&src, &tgt);
        assert_eq!(map.pairs.len(), 2);
        assert!((map.root_scale - 1.5).abs() < 1e-4);

        let clip = AnimationClip {
            name: "Wave".to_string(),
            duration: 1.0,
            looping: true,
            tracks: vec![
                JointTrack {
                    joint_index: 0,
                    times: vec![0.0, 1.0],
                    translations: vec![Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 1.2, 0.0)],
                    rotations: vec![Quat::IDENTITY, Quat::IDENTITY],
                    scales: vec![Vec3::ONE, Vec3::ONE],
                },
                JointTrack {
                    joint_index: 1,
                    times: vec![0.0, 1.0],
                    translations: vec![Vec3::new(-0.2, 0.4, 0.0), Vec3::new(-0.2, 0.4, 0.0)],
                    rotations: vec![Quat::IDENTITY, Quat::from_rotation_z(0.8)],
                    scales: vec![Vec3::ONE, Vec3::ONE],
                },
            ],
        };

        let retargeted = retarget_clip(&clip, &src, &tgt, &map);
        assert_eq!(retargeted.tracks.len(), 2);
        let pelvis_track = retargeted.tracks.iter().find(|t| t.joint_index == 1).unwrap();
        assert!((pelvis_track.translations[1].y - 1.8).abs() < 1e-4);
        let arm_track = retargeted.tracks.iter().find(|t| t.joint_index == 0).unwrap();
        assert!(arm_track.rotations[1].angle_between(Quat::from_rotation_z(0.8)) < 1e-4);
    }
}
