//! Perspective and orthographic camera math aligned with right-handed Y-up coordinates
//! (`+X` right, `+Y` up, `-Z` forward) and WebGPU `[0, 1]` NDC depth.

use aether_scene::{CameraComponent, CameraProjection, GlobalTransform};
use glam::{Mat4, Quat, Vec3, Vec4};

/// Camera parameters consumed by [`crate::ViewportRenderer`].
///
/// When `ortho` is `true`, `ortho_size` represents the full vertical world-unit height visible
/// in the viewport (matching Godot's `Camera3D::size` convention).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ViewportCamera {
    pub position: Vec3,
    pub rotation: Quat,
    pub fov_y_deg: f32,
    pub near: f32,
    pub far: f32,
    pub ortho: bool,
    pub ortho_size: f32,
}

impl Default for ViewportCamera {
    fn default() -> Self {
        Self::from_look_at(
            Vec3::new(6.0, 4.0, 6.0),
            Vec3::ZERO,
            Vec3::Y,
            60.0,
        )
    }
}

impl ViewportCamera {
    /// Creates a perspective camera positioned at `eye` looking toward `target`.
    pub fn from_look_at(eye: Vec3, target: Vec3, up: Vec3, fov_y_deg: f32) -> Self {
        let forward = (target - eye).normalize_or(Vec3::NEG_Z);
        let up_norm = up.normalize_or(Vec3::Y);
        let safe_up = if forward.dot(up_norm).abs() > 0.999 {
            Vec3::Z
        } else {
            up_norm
        };
        let view = glam::camera::rh::view::look_to_mat4(eye, forward, safe_up);
        let rotation = Quat::from_mat4(&view.inverse()).normalize();
        Self {
            position: eye,
            rotation,
            fov_y_deg: fov_y_deg.clamp(1.0, 170.0),
            near: 0.1,
            far: 1000.0,
            ortho: false,
            ortho_size: 10.0,
        }
    }

    /// Builds a camera from a scene entity's [`GlobalTransform`] and [`CameraComponent`].
    pub fn from_transform_and_component(gt: &GlobalTransform, cam: &CameraComponent) -> Self {
        let (_scale, rotation, translation) = gt.0.to_scale_rotation_translation();
        let (ortho, fov_y_deg, ortho_size) = match cam.projection {
            CameraProjection::Perspective { fov_y_deg } => (false, fov_y_deg, 10.0),
            CameraProjection::Orthographic { size } => (true, 60.0, size),
        };
        Self {
            position: translation,
            rotation: if rotation.length_squared() > 1e-8 {
                rotation.normalize()
            } else {
                Quat::IDENTITY
            },
            fov_y_deg: fov_y_deg.clamp(1.0, 170.0),
            near: cam.near.max(0.001),
            far: cam.far.max(cam.near.max(0.001) + 0.01),
            ortho,
            ortho_size: ortho_size.max(0.01),
        }
    }

    /// Computes the right-handed view matrix mapping world space into camera space.
    pub fn view_matrix(&self) -> Mat4 {
        let rot = if self.rotation.length_squared() > 1e-8 {
            self.rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        Mat4::from_rotation_translation(rot, self.position).inverse()
    }

    /// Computes the projection matrix for `aspect = width / height` with WebGPU `[0, 1]` depth.
    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        let aspect = aspect.max(1e-4);
        let near = self.near.max(0.001);
        let far = self.far.max(near + 0.01);
        if self.ortho {
            let half_h = self.ortho_size.max(0.01) * 0.5;
            let half_w = half_h * aspect;
            glam::camera::rh::proj::directx::orthographic(-half_w, half_w, -half_h, half_h, near, far)
        } else {
            glam::camera::rh::proj::directx::perspective(
                self.fov_y_deg.clamp(1.0, 170.0).to_radians(),
                aspect,
                near,
                far,
            )
        }
    }

    /// Computes the combined view-projection matrix.
    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj_matrix(aspect) * self.view_matrix()
    }

    /// Unit forward vector (`-Z` in camera local space).
    pub fn forward(&self) -> Vec3 {
        (self.rotation * Vec3::NEG_Z).normalize_or(Vec3::NEG_Z)
    }

    /// Unit right vector (`+X` in camera local space).
    pub fn right(&self) -> Vec3 {
        (self.rotation * Vec3::X).normalize_or(Vec3::X)
    }

    /// Unit up vector (`+Y` in camera local space).
    pub fn up(&self) -> Vec3 {
        (self.rotation * Vec3::Y).normalize_or(Vec3::Y)
    }

    /// Converts normalized device coordinates (`ndc_x`, `ndc_y` in `[-1, 1]`) into a world-space
    /// ray `(origin, direction)`.
    pub fn screen_to_ray(&self, ndc_x: f32, ndc_y: f32, aspect: f32) -> (Vec3, Vec3) {
        let inv_vp = self.view_proj(aspect).inverse();
        let near_clip = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_clip = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);

        let near_pt = if near_clip.w.abs() > 1e-6 {
            near_clip.truncate() / near_clip.w
        } else {
            self.position
        };
        let far_pt = if far_clip.w.abs() > 1e-6 {
            far_clip.truncate() / far_clip.w
        } else {
            near_pt + self.forward()
        };

        let dir = (far_pt - near_pt).normalize_or(self.forward());
        (near_pt, dir)
    }
}
