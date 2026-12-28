//! Keyframed skeletal animation tracks, clips, and built-in demo biped animations.

use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::skeleton::{safe_normalize, JointPose, Skeleton};

/// Keyframed local TRS track targeting one joint index in a [`Skeleton`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointTrack {
    pub joint_index: usize,
    pub times: Vec<f32>,
    pub translations: Vec<Vec3>,
    pub rotations: Vec<Quat>,
    pub scales: Vec<Vec3>,
}

impl JointTrack {
    /// Samples the track at `time` using binary search, linear translation/scale interpolation,
    /// and spherical rotation interpolation. Safely handles empty or single-key tracks.
    pub fn sample(&self, time: f32) -> JointPose {
        if self.times.is_empty() {
            return JointPose {
                translation: self.translations.first().copied().unwrap_or(Vec3::ZERO),
                rotation: self
                    .rotations
                    .first()
                    .copied()
                    .map(safe_normalize)
                    .unwrap_or(Quat::IDENTITY),
                scale: self.scales.first().copied().unwrap_or(Vec3::ONE),
            };
        }

        let n = self.times.len();
        if n == 1 || time <= self.times[0] {
            return self.sample_key(0);
        }
        if time >= self.times[n - 1] {
            return self.sample_key(n - 1);
        }

        let upper = self.times.partition_point(|&t| t <= time);
        let i0 = upper.saturating_sub(1).min(n - 2);
        let i1 = i0 + 1;
        let dt = self.times[i1] - self.times[i0];
        let alpha = if dt.abs() > 1e-6 {
            ((time - self.times[i0]) / dt).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let a = self.sample_key(i0);
        let b = self.sample_key(i1);
        JointPose::lerp(a, b, alpha)
    }

    fn sample_key(&self, index: usize) -> JointPose {
        let translation = sample_slice(&self.translations, index, Vec3::ZERO);
        let rotation = safe_normalize(sample_slice(&self.rotations, index, Quat::IDENTITY));
        let scale = sample_slice(&self.scales, index, Vec3::ONE);
        JointPose {
            translation,
            rotation,
            scale,
        }
    }
}

#[inline]
fn sample_slice<T: Copy>(values: &[T], index: usize, default: T) -> T {
    if values.is_empty() {
        default
    } else {
        values[index.min(values.len() - 1)]
    }
}

/// Skeletal animation clip consisting of per-joint TRS tracks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnimationClip {
    pub name: String,
    pub duration: f32,
    pub looping: bool,
    pub tracks: Vec<JointTrack>,
}

impl AnimationClip {
    /// Wraps or clamps `time` into `[0, duration]` according to `self.looping`.
    pub fn normalize_time(&self, time: f32) -> f32 {
        if self.duration <= 0.0 || !time.is_finite() {
            0.0
        } else if self.looping {
            time.rem_euclid(self.duration)
        } else {
            time.clamp(0.0, self.duration)
        }
    }

    /// Writes sampled joint poses into `out_poses` for all tracked joints within bounds.
    /// Untracked joints in `out_poses` are left unchanged.
    pub fn sample_into(&self, time: f32, out_poses: &mut [JointPose]) {
        let t = self.normalize_time(time);
        for track in &self.tracks {
            if let Some(slot) = out_poses.get_mut(track.joint_index) {
                *slot = track.sample(t);
            }
        }
    }

    /// Samples this clip onto a fresh copy of `skeleton.rest_poses()`.
    pub fn sample_poses(&self, time: f32, skeleton: &Skeleton) -> Vec<JointPose> {
        let mut poses = skeleton.rest_poses();
        self.sample_into(time, &mut poses);
        poses
    }

    /// Gentle breathing idle loop (`2.4s`) for [`Skeleton::demo_biped`].
    pub fn demo_biped_idle() -> Self {
        let rest = Skeleton::demo_biped().rest_poses();
        let times = vec![0.0, 0.6, 1.2, 1.8, 2.4];

        let pelvis = JointTrack {
            joint_index: 0,
            times: times.clone(),
            translations: vec![
                rest[0].translation,
                rest[0].translation + Vec3::new(0.0, 0.012, 0.0),
                rest[0].translation + Vec3::new(0.0, 0.004, 0.0),
                rest[0].translation + Vec3::new(0.0, -0.008, 0.0),
                rest[0].translation,
            ],
            rotations: vec![
                Quat::IDENTITY,
                Quat::from_rotation_y(0.02),
                Quat::IDENTITY,
                Quat::from_rotation_y(-0.02),
                Quat::IDENTITY,
            ],
            scales: vec![Vec3::ONE; times.len()],
        };

        let torso = JointTrack {
            joint_index: 1,
            times: times.clone(),
            translations: vec![
                rest[1].translation,
                rest[1].translation + Vec3::new(0.0, 0.018, 0.0),
                rest[1].translation + Vec3::new(0.0, 0.008, 0.0),
                rest[1].translation + Vec3::new(0.0, -0.008, 0.0),
                rest[1].translation,
            ],
            rotations: vec![
                Quat::IDENTITY,
                Quat::from_rotation_x(-0.035),
                Quat::from_rotation_x(-0.01),
                Quat::from_rotation_x(0.025),
                Quat::IDENTITY,
            ],
            scales: vec![Vec3::ONE; times.len()],
        };

        let head = JointTrack {
            joint_index: 2,
            times: times.clone(),
            translations: vec![
                rest[2].translation,
                rest[2].translation + Vec3::new(0.0, 0.008, 0.0),
                rest[2].translation,
                rest[2].translation + Vec3::new(0.0, -0.006, 0.0),
                rest[2].translation,
            ],
            rotations: vec![
                Quat::IDENTITY,
                Quat::from_euler(glam::EulerRot::YXZ, 0.05, 0.03, 0.0),
                Quat::IDENTITY,
                Quat::from_euler(glam::EulerRot::YXZ, -0.05, -0.02, 0.0),
                Quat::IDENTITY,
            ],
            scales: vec![Vec3::ONE; times.len()],
        };

        let left_shoulder = rot_track(
            3,
            rest[3].translation,
            times.clone(),
            vec![
                Quat::from_rotation_z(-0.05),
                Quat::from_rotation_z(-0.09),
                Quat::from_rotation_z(-0.05),
                Quat::from_rotation_z(-0.02),
                Quat::from_rotation_z(-0.05),
            ],
        );

        let left_arm = rot_track(
            4,
            rest[4].translation,
            times.clone(),
            vec![
                Quat::from_rotation_x(0.08),
                Quat::from_rotation_x(0.12),
                Quat::from_rotation_x(0.08),
                Quat::from_rotation_x(0.05),
                Quat::from_rotation_x(0.08),
            ],
        );

        let right_shoulder = rot_track(
            5,
            rest[5].translation,
            times.clone(),
            vec![
                Quat::from_rotation_z(0.05),
                Quat::from_rotation_z(0.09),
                Quat::from_rotation_z(0.05),
                Quat::from_rotation_z(0.02),
                Quat::from_rotation_z(0.05),
            ],
        );

        let right_arm = rot_track(
            6,
            rest[6].translation,
            times,
            vec![
                Quat::from_rotation_x(0.08),
                Quat::from_rotation_x(0.12),
                Quat::from_rotation_x(0.08),
                Quat::from_rotation_x(0.05),
                Quat::from_rotation_x(0.08),
            ],
        );

        Self {
            name: "Idle".to_string(),
            duration: 2.4,
            looping: true,
            tracks: vec![
                pelvis,
                torso,
                head,
                left_shoulder,
                left_arm,
                right_shoulder,
                right_arm,
            ],
        }
    }

    /// Energetic walk cycle (`1.0s` loop) with opposite arm/leg stride and pelvis bounce.
    pub fn demo_biped_walk() -> Self {
        let rest = Skeleton::demo_biped().rest_poses();
        let times = vec![0.0, 0.25, 0.5, 0.75, 1.0];

        let pelvis = JointTrack {
            joint_index: 0,
            times: times.clone(),
            translations: vec![
                rest[0].translation,
                rest[0].translation + Vec3::new(0.0, 0.045, 0.0),
                rest[0].translation,
                rest[0].translation + Vec3::new(0.0, 0.045, 0.0),
                rest[0].translation,
            ],
            rotations: vec![
                Quat::from_rotation_y(0.10),
                Quat::from_rotation_z(-0.04),
                Quat::from_rotation_y(-0.10),
                Quat::from_rotation_z(0.04),
                Quat::from_rotation_y(0.10),
            ],
            scales: vec![Vec3::ONE; times.len()],
        };

        let torso = rot_track(
            1,
            rest[1].translation,
            times.clone(),
            vec![
                Quat::from_euler(glam::EulerRot::YXZ, -0.12, -0.06, 0.0),
                Quat::from_rotation_x(-0.08),
                Quat::from_euler(glam::EulerRot::YXZ, 0.12, -0.06, 0.0),
                Quat::from_rotation_x(-0.08),
                Quat::from_euler(glam::EulerRot::YXZ, -0.12, -0.06, 0.0),
            ],
        );

        let head = rot_track(
            2,
            rest[2].translation,
            times.clone(),
            vec![
                Quat::from_euler(glam::EulerRot::YXZ, 0.06, 0.03, 0.0),
                Quat::from_rotation_x(0.05),
                Quat::from_euler(glam::EulerRot::YXZ, -0.06, 0.03, 0.0),
                Quat::from_rotation_x(0.05),
                Quat::from_euler(glam::EulerRot::YXZ, 0.06, 0.03, 0.0),
            ],
        );

        // In right-handed Y-up (-Z forward), +X rotation swings a hanging limb forward toward -Z.
        let left_shoulder = rot_track(
            3,
            rest[3].translation,
            times.clone(),
            vec![
                Quat::from_rotation_x(-0.45),
                Quat::from_rotation_z(-0.05),
                Quat::from_rotation_x(0.45),
                Quat::from_rotation_z(-0.05),
                Quat::from_rotation_x(-0.45),
            ],
        );

        let left_arm = rot_track(
            4,
            rest[4].translation,
            times.clone(),
            vec![
                Quat::from_rotation_x(0.18),
                Quat::from_rotation_x(0.32),
                Quat::from_rotation_x(0.48),
                Quat::from_rotation_x(0.32),
                Quat::from_rotation_x(0.18),
            ],
        );

        let right_shoulder = rot_track(
            5,
            rest[5].translation,
            times.clone(),
            vec![
                Quat::from_rotation_x(0.45),
                Quat::from_rotation_z(0.05),
                Quat::from_rotation_x(-0.45),
                Quat::from_rotation_z(0.05),
                Quat::from_rotation_x(0.45),
            ],
        );

        let right_arm = rot_track(
            6,
            rest[6].translation,
            times.clone(),
            vec![
                Quat::from_rotation_x(0.48),
                Quat::from_rotation_x(0.32),
                Quat::from_rotation_x(0.18),
                Quat::from_rotation_x(0.32),
                Quat::from_rotation_x(0.48),
            ],
        );

        let left_leg = rot_track(
            7,
            rest[7].translation,
            times.clone(),
            vec![
                Quat::from_rotation_x(0.55),
                Quat::IDENTITY,
                Quat::from_rotation_x(-0.55),
                Quat::IDENTITY,
                Quat::from_rotation_x(0.55),
            ],
        );

        let right_leg = rot_track(
            8,
            rest[8].translation,
            times,
            vec![
                Quat::from_rotation_x(-0.55),
                Quat::IDENTITY,
                Quat::from_rotation_x(0.55),
                Quat::IDENTITY,
                Quat::from_rotation_x(-0.55),
            ],
        );

        Self {
            name: "Walk".to_string(),
            duration: 1.0,
            looping: true,
            tracks: vec![
                pelvis,
                torso,
                head,
                left_shoulder,
                left_arm,
                right_shoulder,
                right_arm,
                left_leg,
                right_leg,
            ],
        }
    }

    /// Lively greeting loop (`1.6s`) raising the right shoulder/arm to wave hello.
    pub fn demo_biped_wave() -> Self {
        let rest = Skeleton::demo_biped().rest_poses();
        let times = vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6];

        let pelvis = JointTrack {
            joint_index: 0,
            times: times.clone(),
            translations: vec![
                rest[0].translation,
                rest[0].translation + Vec3::new(-0.015, 0.015, 0.0),
                rest[0].translation + Vec3::new(-0.02, 0.025, 0.0),
                rest[0].translation + Vec3::new(-0.015, 0.015, 0.0),
                rest[0].translation,
                rest[0].translation + Vec3::new(-0.015, 0.015, 0.0),
                rest[0].translation + Vec3::new(-0.02, 0.025, 0.0),
                rest[0].translation + Vec3::new(-0.015, 0.015, 0.0),
                rest[0].translation,
            ],
            rotations: vec![Quat::IDENTITY; times.len()],
            scales: vec![Vec3::ONE; times.len()],
        };

        let torso = rot_track(
            1,
            rest[1].translation,
            times.clone(),
            vec![
                Quat::from_euler(glam::EulerRot::YXZ, 0.06, 0.0, 0.05),
                Quat::from_euler(glam::EulerRot::YXZ, 0.08, 0.0, 0.08),
                Quat::from_euler(glam::EulerRot::YXZ, 0.06, 0.0, 0.06),
                Quat::from_euler(glam::EulerRot::YXZ, 0.08, 0.0, 0.08),
                Quat::from_euler(glam::EulerRot::YXZ, 0.06, 0.0, 0.05),
                Quat::from_euler(glam::EulerRot::YXZ, 0.08, 0.0, 0.08),
                Quat::from_euler(glam::EulerRot::YXZ, 0.06, 0.0, 0.06),
                Quat::from_euler(glam::EulerRot::YXZ, 0.08, 0.0, 0.08),
                Quat::from_euler(glam::EulerRot::YXZ, 0.06, 0.0, 0.05),
            ],
        );

        let head = rot_track(
            2,
            rest[2].translation,
            times.clone(),
            vec![
                Quat::from_euler(glam::EulerRot::YXZ, -0.04, 0.02, -0.08),
                Quat::from_euler(glam::EulerRot::YXZ, -0.06, 0.05, -0.11),
                Quat::from_euler(glam::EulerRot::YXZ, -0.04, 0.02, -0.08),
                Quat::from_euler(glam::EulerRot::YXZ, -0.02, 0.04, -0.10),
                Quat::from_euler(glam::EulerRot::YXZ, -0.04, 0.02, -0.08),
                Quat::from_euler(glam::EulerRot::YXZ, -0.06, 0.05, -0.11),
                Quat::from_euler(glam::EulerRot::YXZ, -0.04, 0.02, -0.08),
                Quat::from_euler(glam::EulerRot::YXZ, -0.02, 0.04, -0.10),
                Quat::from_euler(glam::EulerRot::YXZ, -0.04, 0.02, -0.08),
            ],
        );

        let left_shoulder = rot_track(
            3,
            rest[3].translation,
            times.clone(),
            vec![
                Quat::from_rotation_z(-0.12),
                Quat::from_rotation_z(-0.16),
                Quat::from_rotation_z(-0.12),
                Quat::from_rotation_z(-0.15),
                Quat::from_rotation_z(-0.12),
                Quat::from_rotation_z(-0.16),
                Quat::from_rotation_z(-0.12),
                Quat::from_rotation_z(-0.15),
                Quat::from_rotation_z(-0.12),
            ],
        );

        let left_arm = rot_track(
            4,
            rest[4].translation,
            times.clone(),
            vec![Quat::from_rotation_x(0.14); times.len()],
        );

        // +Z rotation raises the hanging right arm outward (+X) and up (+Y).
        let right_shoulder = rot_track(
            5,
            rest[5].translation,
            times.clone(),
            vec![
                Quat::from_euler(glam::EulerRot::YXZ, 0.0, 0.18, 2.25),
                Quat::from_euler(glam::EulerRot::YXZ, 0.0, 0.22, 2.42),
                Quat::from_euler(glam::EulerRot::YXZ, 0.0, 0.18, 2.25),
                Quat::from_euler(glam::EulerRot::YXZ, 0.0, 0.22, 2.42),
                Quat::from_euler(glam::EulerRot::YXZ, 0.0, 0.18, 2.25),
                Quat::from_euler(glam::EulerRot::YXZ, 0.0, 0.22, 2.42),
                Quat::from_euler(glam::EulerRot::YXZ, 0.0, 0.18, 2.25),
                Quat::from_euler(glam::EulerRot::YXZ, 0.0, 0.22, 2.42),
                Quat::from_euler(glam::EulerRot::YXZ, 0.0, 0.18, 2.25),
            ],
        );

        let right_arm = rot_track(
            6,
            rest[6].translation,
            times,
            vec![
                Quat::from_rotation_z(-0.45),
                Quat::from_rotation_z(0.50),
                Quat::from_rotation_z(-0.45),
                Quat::from_rotation_z(0.50),
                Quat::from_rotation_z(-0.45),
                Quat::from_rotation_z(0.50),
                Quat::from_rotation_z(-0.45),
                Quat::from_rotation_z(0.50),
                Quat::from_rotation_z(-0.45),
            ],
        );

        Self {
            name: "Wave".to_string(),
            duration: 1.6,
            looping: true,
            tracks: vec![
                pelvis,
                torso,
                head,
                left_shoulder,
                left_arm,
                right_shoulder,
                right_arm,
            ],
        }
    }
}

fn rot_track(
    joint_index: usize,
    rest_translation: Vec3,
    times: Vec<f32>,
    rotations: Vec<Quat>,
) -> JointTrack {
    let count = times.len();
    JointTrack {
        joint_index,
        times,
        translations: vec![rest_translation; count],
        rotations,
        scales: vec![Vec3::ONE; count],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_single_key_tracks_sample_safely() {
        let empty = JointTrack {
            joint_index: 0,
            times: vec![],
            translations: vec![],
            rotations: vec![],
            scales: vec![],
        };
        assert_eq!(empty.sample(0.5), JointPose::default());

        let single = JointTrack {
            joint_index: 0,
            times: vec![1.0],
            translations: vec![Vec3::new(1.0, 2.0, 3.0)],
            rotations: vec![Quat::from_rotation_y(0.5)],
            scales: vec![Vec3::splat(2.0)],
        };
        assert_eq!(single.sample(0.0), single.sample(5.0));
        assert_eq!(single.sample(0.0).translation, Vec3::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn demo_clips_loop_cleanly_and_animate_expected_joints() {
        let skel = Skeleton::demo_biped();
        let idle = AnimationClip::demo_biped_idle();
        let walk = AnimationClip::demo_biped_walk();
        let wave = AnimationClip::demo_biped_wave();

        assert!((idle.duration - 2.4).abs() < 1e-6);
        assert!((walk.duration - 1.0).abs() < 1e-6);
        assert!((wave.duration - 1.6).abs() < 1e-6);

        // Endpoints match for seamless loops.
        assert_eq!(
            idle.sample_poses(0.0, &skel),
            idle.sample_poses(idle.duration, &skel)
        );
        assert_eq!(
            walk.sample_poses(0.0, &skel),
            walk.sample_poses(walk.duration, &skel)
        );
        assert_eq!(
            wave.sample_poses(0.0, &skel),
            wave.sample_poses(wave.duration, &skel)
        );

        // Walk moves legs in opposite directions.
        let walk_t0 = walk.sample_poses(0.0, &skel);
        assert!(walk_t0[7].rotation.x * walk_t0[8].rotation.x < 0.0);

        // Wave raises the right shoulder/arm above the torso height.
        let wave_t = wave.sample_poses(0.2, &skel);
        let wave_worlds = skel.compute_world_matrices(&wave_t);
        assert!(wave_worlds[6].w_axis.y > wave_worlds[5].w_axis.y);
    }

    #[test]
    fn non_looping_clip_clamps_time() {
        let clip = AnimationClip {
            name: "OneShot".into(),
            duration: 2.0,
            looping: false,
            tracks: vec![JointTrack {
                joint_index: 0,
                times: vec![0.0, 2.0],
                translations: vec![Vec3::ZERO, Vec3::new(0.0, 4.0, 0.0)],
                rotations: vec![Quat::IDENTITY, Quat::IDENTITY],
                scales: vec![Vec3::ONE, Vec3::ONE],
            }],
        };
        let skel = Skeleton::demo_biped();
        assert_eq!(clip.sample_poses(-1.0, &skel)[0].translation, Vec3::ZERO);
        assert_eq!(
            clip.sample_poses(1.0, &skel)[0].translation,
            Vec3::new(0.0, 2.0, 0.0)
        );
        assert_eq!(
            clip.sample_poses(9.0, &skel)[0].translation,
            Vec3::new(0.0, 4.0, 0.0)
        );
    }
}
