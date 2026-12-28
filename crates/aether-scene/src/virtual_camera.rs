//! Virtual camera priority selection, target following, damping, cross-blending, and shake.

use crate::components::{Active, GlobalTransform, Transform, VirtualCamera};
use crate::scene::Scene;
use aether_core::EntityGuid;
use glam::{Mat3, Mat4, Quat, Vec3};
use hecs::Entity;

/// Final resolved camera pose produced by [`VirtualCameraBrain::evaluate`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ResolvedCameraPose {
    pub position: Vec3,
    pub rotation: Quat,
    pub fov_y_deg: f32,
    pub near: f32,
    pub far: f32,
    pub active_camera: Option<EntityGuid>,
}

#[derive(Copy, Clone, Debug)]
struct BlendState {
    from: ResolvedCameraPose,
    elapsed: f32,
    duration: f32,
}

/// Evaluates active [`VirtualCamera`] entities into a smooth, blended [`ResolvedCameraPose`].
#[derive(Clone, Debug, Default)]
pub struct VirtualCameraBrain {
    active_guid: Option<EntityGuid>,
    damped_pose: Option<ResolvedCameraPose>,
    blend: Option<BlendState>,
    time: f32,
}

impl VirtualCameraBrain {
    /// Creates an empty virtual camera brain with no active camera state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears the active camera, damping state, active blend, and accumulated shake clock.
    pub fn reset(&mut self) {
        self.active_guid = None;
        self.damped_pose = None;
        self.blend = None;
        self.time = 0.0;
    }

    /// Returns the GUID of the currently active virtual camera, if any.
    pub fn active_camera_guid(&self) -> Option<EntityGuid> {
        self.active_guid
    }

    /// Returns normalized linear blend progress in `[0.0, 1.0]` while cross-blending cameras.
    pub fn blend_progress(&self) -> Option<f32> {
        self.blend
            .map(|b| (b.elapsed / b.duration).clamp(0.0, 1.0))
    }

    /// Selects the highest-priority active [`VirtualCamera`] and computes the smoothed pose.
    ///
    /// Equal-priority cameras tie-break deterministically by ascending [`EntityGuid`].
    pub fn evaluate(&mut self, scene: &Scene, dt: f32) -> Option<ResolvedCameraPose> {
        let dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        self.time += dt;

        let Some((winner_guid, winner_vcam, winner_world)) = select_active_camera(scene) else {
            self.active_guid = None;
            self.damped_pose = None;
            self.blend = None;
            return None;
        };

        let target_pose = compute_target_pose(scene, winner_guid, winner_vcam, winner_world);

        let Some(prev_damped) = self.damped_pose else {
            self.active_guid = Some(winner_guid);
            self.damped_pose = Some(target_pose);
            self.blend = None;
            return Some(apply_shake(target_pose, winner_vcam, self.time));
        };

        if self.active_guid != Some(winner_guid) {
            let from = self.current_unshaken_pose().unwrap_or(prev_damped);
            self.active_guid = Some(winner_guid);
            self.damped_pose = Some(target_pose);
            if winner_vcam.blend_time > 0.0 {
                self.blend = Some(BlendState {
                    from,
                    elapsed: 0.0,
                    duration: winner_vcam.blend_time,
                });
            } else {
                self.blend = None;
            }
        } else {
            let damped = if winner_vcam.damping <= 0.0 {
                target_pose
            } else if dt > 0.0 {
                let alpha = 1.0 - (-winner_vcam.damping * dt).exp();
                lerp_pose(prev_damped, target_pose, alpha, winner_guid)
            } else {
                prev_damped
            };
            self.damped_pose = Some(damped);
        }

        let base_pose = self.damped_pose.unwrap_or(target_pose);
        let pose = if let Some(blend) = self.blend.as_mut() {
            blend.elapsed += dt;
            if blend.elapsed >= blend.duration {
                self.blend = None;
                base_pose
            } else {
                let t = (blend.elapsed / blend.duration).clamp(0.0, 1.0);
                let s = t * t * (3.0 - 2.0 * t);
                lerp_pose(blend.from, base_pose, s, winner_guid)
            }
        } else {
            base_pose
        };

        Some(apply_shake(pose, winner_vcam, self.time))
    }

    fn current_unshaken_pose(&self) -> Option<ResolvedCameraPose> {
        let base = self.damped_pose?;
        if let Some(blend) = self.blend {
            let t = (blend.elapsed / blend.duration).clamp(0.0, 1.0);
            let s = t * t * (3.0 - 2.0 * t);
            Some(lerp_pose(blend.from, base, s, base.active_camera?))
        } else {
            Some(base)
        }
    }
}

fn select_active_camera(scene: &Scene) -> Option<(EntityGuid, VirtualCamera, Mat4)> {
    let mut best: Option<(EntityGuid, VirtualCamera, Mat4)> = None;
    for (guid, vcam, gt, tf, active) in scene
        .world
        .query::<(
            &EntityGuid,
            &VirtualCamera,
            Option<&GlobalTransform>,
            Option<&Transform>,
            Option<&Active>,
        )>()
        .iter()
    {
        if !vcam.active || active.is_some_and(|a| !a.0) {
            continue;
        }
        let world = resolve_world_matrix(gt, tf);
        let is_better = match best {
            None => true,
            Some((best_guid, best_vcam, _)) => {
                vcam.priority > best_vcam.priority
                    || (vcam.priority == best_vcam.priority
                        && guid.as_uuid().as_bytes() < best_guid.as_uuid().as_bytes())
            }
        };
        if is_better {
            best = Some((*guid, *vcam, world));
        }
    }
    best
}

fn resolve_world_matrix(gt: Option<&GlobalTransform>, tf: Option<&Transform>) -> Mat4 {
    if let Some(gt) = gt {
        gt.0
    } else if let Some(tf) = tf {
        tf.local_matrix()
    } else {
        Mat4::IDENTITY
    }
}

fn entity_world_position(scene: &Scene, entity: Entity) -> Vec3 {
    if let Ok(gt) = scene.world.get::<&GlobalTransform>(entity) {
        gt.0.w_axis.truncate()
    } else if let Ok(tf) = scene.world.get::<&Transform>(entity) {
        tf.position
    } else {
        Vec3::ZERO
    }
}

fn compute_target_pose(
    scene: &Scene,
    guid: EntityGuid,
    vcam: VirtualCamera,
    cam_world: Mat4,
) -> ResolvedCameraPose {
    let (_, raw_rot, cam_pos) = cam_world.to_scale_rotation_translation();
    let cam_rot = if raw_rot.length_squared() > 1e-8 {
        raw_rot.normalize()
    } else {
        Quat::IDENTITY
    };

    let position = vcam
        .follow_target
        .and_then(|target_guid| scene.entity_by_guid(target_guid))
        .map(|target| entity_world_position(scene, target) + vcam.follow_offset)
        .unwrap_or(cam_pos);

    let rotation = vcam
        .look_at_target
        .and_then(|target_guid| scene.entity_by_guid(target_guid))
        .map(|target| look_rotation(position, entity_world_position(scene, target), cam_rot))
        .unwrap_or(cam_rot);

    let near = vcam.near.max(0.001);
    let far = vcam.far.max(near + 0.001);
    let fov_y_deg = vcam.fov_y_deg.clamp(1.0, 170.0);

    ResolvedCameraPose {
        position,
        rotation,
        fov_y_deg,
        near,
        far,
        active_camera: Some(guid),
    }
}

fn look_rotation(eye: Vec3, target: Vec3, fallback: Quat) -> Quat {
    let dir = target - eye;
    if dir.length_squared() < 1e-8 {
        return fallback;
    }
    let forward = dir.normalize();
    let up_hint = if forward.dot(Vec3::Y).abs() > 0.999 {
        Vec3::NEG_Z
    } else {
        Vec3::Y
    };
    let right = forward.cross(up_hint).normalize_or_zero();
    if right.length_squared() < 1e-8 {
        return fallback;
    }
    let up = right.cross(forward).normalize_or_zero();
    let basis = Mat3::from_cols(right, up, -forward);
    Quat::from_mat3(&basis).normalize()
}

fn lerp_pose(
    from: ResolvedCameraPose,
    to: ResolvedCameraPose,
    t: f32,
    active_camera: EntityGuid,
) -> ResolvedCameraPose {
    let t = t.clamp(0.0, 1.0);
    ResolvedCameraPose {
        position: from.position.lerp(to.position, t),
        rotation: from.rotation.slerp(to.rotation, t).normalize(),
        fov_y_deg: from.fov_y_deg + (to.fov_y_deg - from.fov_y_deg) * t,
        near: from.near + (to.near - from.near) * t,
        far: from.far + (to.far - from.far) * t,
        active_camera: Some(active_camera),
    }
}

fn apply_shake(
    mut pose: ResolvedCameraPose,
    vcam: VirtualCamera,
    time: f32,
) -> ResolvedCameraPose {
    if vcam.shake_amplitude <= 0.0 {
        return pose;
    }
    let t = time * vcam.shake_frequency.max(0.0) * std::f32::consts::TAU;
    let amp = vcam.shake_amplitude;
    let local_offset = Vec3::new(
        t.sin() * amp,
        (t * 1.37 + 1.1).sin() * amp * 0.75,
        (t * 0.73 + 2.3).sin() * amp * 0.35,
    );
    let roll = (t * 0.91 + 0.5).sin() * amp * 0.025;
    pose.position += pose.rotation * local_offset;
    pose.rotation = (pose.rotation * Quat::from_rotation_z(roll)).normalize();
    pose
}
