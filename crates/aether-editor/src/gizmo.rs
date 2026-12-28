//! Screen-space projected interactive 3D Transform Gizmos (`Select`, `Move`, `Rotate`, `Scale`).

use aether_core::EntityGuid;
use aether_render::ViewportCamera;
use aether_scene::{EditorCommand, Transform};
use egui::{Color32, CornerRadius, FontId, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, Vec2 as EguiVec2};
use glam::{Quat, Vec3, Vec4};

use crate::theme;

/// Active viewport manipulation tool.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GizmoTool {
    Select,
    #[default]
    Move,
    Rotate,
    Scale,
}

impl GizmoTool {
    pub fn label(self) -> &'static str {
        match self {
            Self::Select => "Select",
            Self::Move => "Move",
            Self::Rotate => "Rotate",
            Self::Scale => "Scale",
        }
    }

    pub fn shortcut(self) -> &'static str {
        match self {
            Self::Select => "Q",
            Self::Move => "W",
            Self::Rotate => "E",
            Self::Scale => "R",
        }
    }
}

/// Transform gizmo orientation frame.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GizmoSpace {
    #[default]
    World,
    Local,
}

impl GizmoSpace {
    pub fn label(self) -> &'static str {
        match self {
            Self::World => "World",
            Self::Local => "Local",
        }
    }

    pub fn toggle(&mut self) {
        *self = match *self {
            Self::World => Self::Local,
            Self::Local => Self::World,
        };
    }
}

/// Interactive handle axis on a transform gizmo.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GizmoAxis {
    X,
    Y,
    Z,
    Free,
}

impl GizmoAxis {
    pub fn color(self) -> Color32 {
        match self {
            Self::X => theme::AXIS_X,
            Self::Y => theme::AXIS_Y,
            Self::Z => theme::AXIS_Z,
            Self::Free => Color32::from_rgb(0xF8, 0xFA, 0xFC),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
            Self::Free => "ALL",
        }
    }
}

/// Active gizmo drag session; emits an `EditorCommand::SetTransform` on release.
#[derive(Clone, Debug)]
pub struct GizmoDragState {
    pub entity_guid: EntityGuid,
    pub tool: GizmoTool,
    pub axis: GizmoAxis,
    pub start_transform: Transform,
    pub start_world_pos: Vec3,
    pub start_axis_dir: Vec3,
    pub plane_normal: Vec3,
    pub start_hit_point: Vec3,
    pub start_angle_rad: f32,
    pub last_transform: Transform,
    pub delta_angle_rad: f32,
}

impl GizmoDragState {
    /// Finalizes the drag into an undoable command if the transform actually changed.
    pub fn into_command(self) -> Option<EditorCommand> {
        let pos_diff = (self.last_transform.position - self.start_transform.position).length_squared();
        let rot_diff = 1.0 - self.last_transform.rotation.dot(self.start_transform.rotation).abs();
        let scale_diff = (self.last_transform.scale - self.start_transform.scale).length_squared();
        if pos_diff > 1e-8 || rot_diff > 1e-7 || scale_diff > 1e-8 {
            Some(EditorCommand::SetTransform {
                entity: self.entity_guid,
                before: self.start_transform,
                after: self.last_transform,
            })
        } else {
            None
        }
    }
}

/// Projects a world-space point into viewport screen coordinates inside `rect`.
/// Returns `Some((pos, ndc_depth))` when in front of the camera (`ndc_z` in `[0, 1]`).
pub fn project_point(
    camera: &ViewportCamera,
    rect: Rect,
    world_pos: Vec3,
) -> Option<(Pos2, f32)> {
    let w = rect.width().max(1.0);
    let h = rect.height().max(1.0);
    let vp = camera.view_proj(w / h);
    let clip: Vec4 = vp * world_pos.extend(1.0);
    if clip.w <= 1e-5 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    if ndc.z < 0.0 || ndc.z > 1.05 {
        return None;
    }
    let sx = rect.left() + (ndc.x * 0.5 + 0.5) * w;
    let sy = rect.top() + (0.5 - ndc.y * 0.5) * h;
    Some((Pos2::new(sx, sy), ndc.z))
}

/// Computes a screen-constant world-space radius so gizmos stay ergonomic at any distance.
pub fn gizmo_world_scale(camera: &ViewportCamera, origin: Vec3, viewport_height: f32) -> f32 {
    let vh = viewport_height.max(1.0);
    if camera.ortho {
        (camera.ortho_size * 0.16).clamp(0.15, 50.0)
    } else {
        let dist = (origin - camera.position).length().max(0.25);
        let half_fov = camera.fov_y_deg.to_radians() * 0.5;
        let world_h = 2.0 * dist * half_fov.tan();
        (world_h * (115.0 / vh)).clamp(0.18, 80.0)
    }
}

/// Returns the orthonormal `[X, Y, Z]` axis directions for `space`.
pub fn gizmo_axes(space: GizmoSpace, entity_world_rot: Quat) -> [Vec3; 3] {
    match space {
        GizmoSpace::World => [Vec3::X, Vec3::Y, Vec3::Z],
        GizmoSpace::Local => {
            let r = if entity_world_rot.length_squared() > 1e-8 {
                entity_world_rot.normalize()
            } else {
                Quat::IDENTITY
            };
            [r * Vec3::X, r * Vec3::Y, r * Vec3::Z]
        }
    }
}

/// Shortest distance from point `p` to line segment `[a, b]` in 2D screen space.
pub fn dist_point_to_segment(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq < 1e-6 {
        return (p - a).length();
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let closest = a + ab * t;
    (p - closest).length()
}

/// Converts a screen-space pointer inside `rect` into a world-space ray `(origin, dir)`.
pub fn screen_pos_to_ray(camera: &ViewportCamera, rect: Rect, pos: Pos2) -> (Vec3, Vec3) {
    let w = rect.width().max(1.0);
    let h = rect.height().max(1.0);
    let ndc_x = ((pos.x - rect.left()) / w) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((pos.y - rect.top()) / h) * 2.0;
    camera.screen_to_ray(ndc_x, ndc_y, w / h)
}

/// Intersects ray `(ray_origin, ray_dir)` with plane `(plane_origin, plane_normal)`.
pub fn ray_plane_intersection(
    ray_origin: Vec3,
    ray_dir: Vec3,
    plane_origin: Vec3,
    plane_normal: Vec3,
) -> Option<Vec3> {
    let denom = ray_dir.dot(plane_normal);
    if denom.abs() < 1e-5 {
        return None;
    }
    let t = (plane_origin - ray_origin).dot(plane_normal) / denom;
    if t < 0.0 {
        return None;
    }
    Some(ray_origin + ray_dir * t)
}

/// Chooses the most camera-facing plane containing `axis_dir` for stable single-axis dragging.
pub fn axis_drag_plane_normal(camera: &ViewportCamera, axis_dir: Vec3) -> Vec3 {
    let view = camera.forward();
    let ortho = view - axis_dir * view.dot(axis_dir);
    if ortho.length_squared() > 1e-4 {
        ortho.normalize()
    } else {
        // Fallback if camera looks straight down the axis.
        let fallback = if axis_dir.dot(Vec3::Y).abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::X
        };
        (fallback - axis_dir * fallback.dot(axis_dir)).normalize()
    }
}

/// Computes the signed scalar coordinate along `axis_dir` corresponding to the closest approach
/// of `world_point` projected onto the line `(origin, axis_dir)`.
pub fn project_onto_axis(origin: Vec3, axis_dir: Vec3, world_point: Vec3) -> f32 {
    (world_point - origin).dot(axis_dir)
}

fn ring_basis(axis: Vec3) -> (Vec3, Vec3) {
    let up = if axis.dot(Vec3::Y).abs() < 0.92 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let u = axis.cross(up).normalize_or(Vec3::X);
    let v = axis.cross(u).normalize_or(Vec3::Z);
    (u, v)
}

/// Returns the hovered gizmo axis at `pointer`, if any handle is within hit tolerance.
pub fn hit_test_gizmo(
    camera: &ViewportCamera,
    rect: Rect,
    pointer: Pos2,
    tool: GizmoTool,
    space: GizmoSpace,
    origin: Vec3,
    world_rot: Quat,
) -> Option<GizmoAxis> {
    if tool == GizmoTool::Select || !rect.contains(pointer) {
        return None;
    }
    let scale = gizmo_world_scale(camera, origin, rect.height());
    let origin_2d = project_point(camera, rect, origin)?.0;

    if matches!(tool, GizmoTool::Move | GizmoTool::Scale)
        && (pointer - origin_2d).length() <= 13.0
    {
        return Some(GizmoAxis::Free);
    }

    let axes = gizmo_axes(space, world_rot);
    let variants = [GizmoAxis::X, GizmoAxis::Y, GizmoAxis::Z];
    let mut best: Option<(GizmoAxis, f32)> = None;

    match tool {
        GizmoTool::Select => None,
        GizmoTool::Move | GizmoTool::Scale => {
            for (axis_dir, axis_id) in axes.iter().zip(variants) {
                if let Some((tip_2d, _)) = project_point(camera, rect, origin + *axis_dir * scale) {
                    let d = dist_point_to_segment(pointer, origin_2d, tip_2d);
                    if d <= 12.0 && best.is_none_or(|(_, bd)| d < bd) {
                        best = Some((axis_id, d));
                    }
                }
            }
            best.map(|(a, _)| a)
        }
        GizmoTool::Rotate => {
            let radius = scale * 0.88;
            let segments = 48usize;
            for (axis_dir, axis_id) in axes.iter().zip(variants) {
                let (u, v) = ring_basis(*axis_dir);
                let mut prev: Option<Pos2> = None;
                for i in 0..=segments {
                    let angle = (i as f32 / segments as f32) * std::f32::consts::TAU;
                    let pt = origin + (u * angle.cos() + v * angle.sin()) * radius;
                    let cur = project_point(camera, rect, pt).map(|(p, _)| p);
                    if let (Some(a), Some(b)) = (prev, cur) {
                        let d = dist_point_to_segment(pointer, a, b);
                        if d <= 10.0 && best.is_none_or(|(_, bd)| d < bd) {
                            best = Some((axis_id, d));
                        }
                    }
                    prev = cur;
                }
            }
            best.map(|(a, _)| a)
        }
    }
}

/// Initializes a `GizmoDragState` when the user presses LMB on a hovered gizmo axis.
#[allow(clippy::too_many_arguments)]
pub fn begin_drag(
    entity_guid: EntityGuid,
    tool: GizmoTool,
    axis: GizmoAxis,
    space: GizmoSpace,
    transform: Transform,
    world_pos: Vec3,
    world_rot: Quat,
    camera: &ViewportCamera,
    rect: Rect,
    pointer: Pos2,
) -> Option<GizmoDragState> {
    let axes = gizmo_axes(space, world_rot);
    let axis_dir = match axis {
        GizmoAxis::X => axes[0],
        GizmoAxis::Y => axes[1],
        GizmoAxis::Z => axes[2],
        GizmoAxis::Free => camera.forward(),
    };

    let plane_normal = match (tool, axis) {
        (GizmoTool::Rotate, _) => axis_dir,
        (_, GizmoAxis::Free) => -camera.forward(),
        _ => axis_drag_plane_normal(camera, axis_dir),
    };

    let (ray_o, ray_d) = screen_pos_to_ray(camera, rect, pointer);
    let hit = ray_plane_intersection(ray_o, ray_d, world_pos, plane_normal)?;

    let start_angle_rad = if tool == GizmoTool::Rotate {
        let (u, v) = ring_basis(axis_dir);
        let rel = hit - world_pos;
        rel.dot(v).atan2(rel.dot(u))
    } else {
        0.0
    };

    Some(GizmoDragState {
        entity_guid,
        tool,
        axis,
        start_transform: transform,
        start_world_pos: world_pos,
        start_axis_dir: axis_dir,
        plane_normal,
        start_hit_point: hit,
        start_angle_rad,
        last_transform: transform,
        delta_angle_rad: 0.0,
    })
}

/// Computes the updated local `Transform` for the current drag pointer position.
pub fn compute_drag_transform(
    drag: &mut GizmoDragState,
    camera: &ViewportCamera,
    rect: Rect,
    pointer: Pos2,
) -> Transform {
    let (ray_o, ray_d) = screen_pos_to_ray(camera, rect, pointer);
    let Some(hit) = ray_plane_intersection(ray_o, ray_d, drag.start_world_pos, drag.plane_normal)
    else {
        return drag.last_transform;
    };

    let mut next = drag.start_transform;
    match drag.tool {
        GizmoTool::Select => {}
        GizmoTool::Move => {
            if drag.axis == GizmoAxis::Free {
                next.position = drag.start_transform.position + (hit - drag.start_hit_point);
            } else {
                let delta = project_onto_axis(
                    drag.start_world_pos,
                    drag.start_axis_dir,
                    hit,
                ) - project_onto_axis(
                    drag.start_world_pos,
                    drag.start_axis_dir,
                    drag.start_hit_point,
                );
                next.position = drag.start_transform.position + drag.start_axis_dir * delta;
            }
        }
        GizmoTool::Rotate => {
            let (u, v) = ring_basis(drag.start_axis_dir);
            let rel = hit - drag.start_world_pos;
            let angle = rel.dot(v).atan2(rel.dot(u));
            let delta = angle - drag.start_angle_rad;
            drag.delta_angle_rad = delta;
            let q_delta = Quat::from_axis_angle(drag.start_axis_dir, delta);
            next.rotation = (q_delta * drag.start_transform.rotation).normalize();
        }
        GizmoTool::Scale => {
            let scale_world = gizmo_world_scale(camera, drag.start_world_pos, rect.height()).max(0.1);
            if drag.axis == GizmoAxis::Free {
                let delta = (hit - drag.start_hit_point).dot(camera.right() + camera.up()) * 0.6;
                let factor = (1.0 + delta / scale_world).clamp(0.05, 20.0);
                next.scale = drag.start_transform.scale * factor;
            } else {
                let delta = project_onto_axis(
                    drag.start_world_pos,
                    drag.start_axis_dir,
                    hit,
                ) - project_onto_axis(
                    drag.start_world_pos,
                    drag.start_axis_dir,
                    drag.start_hit_point,
                );
                let factor = (1.0 + delta / scale_world).clamp(0.05, 20.0);
                match drag.axis {
                    GizmoAxis::X => next.scale.x = drag.start_transform.scale.x * factor,
                    GizmoAxis::Y => next.scale.y = drag.start_transform.scale.y * factor,
                    GizmoAxis::Z => next.scale.z = drag.start_transform.scale.z * factor,
                    GizmoAxis::Free => {}
                }
            }
        }
    }

    drag.last_transform = next;
    next
}

/// Paints the 3D transform gizmo overlay onto the viewport `Painter`.
#[allow(clippy::too_many_arguments)]
pub fn draw_gizmo(
    painter: &Painter,
    camera: &ViewportCamera,
    rect: Rect,
    tool: GizmoTool,
    space: GizmoSpace,
    origin: Vec3,
    world_rot: Quat,
    hovered_axis: Option<GizmoAxis>,
    active_drag: Option<&GizmoDragState>,
) {
    if tool == GizmoTool::Select {
        return;
    }
    let Some((origin_2d, _)) = project_point(camera, rect, origin) else {
        return;
    };
    let clipped = painter.with_clip_rect(rect);
    let scale = gizmo_world_scale(camera, origin, rect.height());
    let axes = gizmo_axes(space, world_rot);
    let variants = [GizmoAxis::X, GizmoAxis::Y, GizmoAxis::Z];
    let active_axis = active_drag.map(|d| d.axis);
    let highlight = Color32::from_rgb(0xFE, 0xF0, 0x8A);

    let axis_visual = |axis: GizmoAxis| -> (Color32, f32) {
        if active_axis == Some(axis) {
            (highlight, 4.0)
        } else if hovered_axis == Some(axis) {
            (Color32::WHITE, 3.6)
        } else if active_axis.is_some() {
            let c = axis.color();
            (Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 0x70), 2.2)
        } else {
            (axis.color(), 2.8)
        }
    };

    match tool {
        GizmoTool::Select => {}
        GizmoTool::Move => {
            for (axis_dir, axis_id) in axes.iter().zip(variants) {
                let tip_w = origin + *axis_dir * scale;
                let Some((tip_2d, _)) = project_point(camera, rect, tip_w) else {
                    continue;
                };
                let (color, width) = axis_visual(axis_id);
                let dir_2d = tip_2d - origin_2d;
                let len = dir_2d.length();
                if len < 4.0 {
                    continue;
                }
                let unit = dir_2d / len;
                let perp = EguiVec2::new(-unit.y, unit.x);
                let shaft_end = tip_2d - unit * 13.0;

                // Subtle dark outline improves legibility over bright emissive meshes.
                clipped.line_segment(
                    [origin_2d, shaft_end],
                    Stroke::new(width + 2.2, Color32::from_black_alpha(150)),
                );
                clipped.line_segment([origin_2d, shaft_end], Stroke::new(width, color));

                // Filled triangular cone arrowhead.
                let wing = 6.2;
                let tri = vec![
                    tip_2d + unit * 3.0,
                    shaft_end + perp * wing,
                    shaft_end - perp * wing,
                ];
                clipped.add(Shape::convex_polygon(
                    tri,
                    color,
                    Stroke::new(1.0, Color32::from_black_alpha(160)),
                ));

                // Crisp axis label pill near the tip.
                let label_pos = tip_2d + unit * 14.0;
                clipped.circle_filled(
                    label_pos,
                    7.5,
                    Color32::from_rgba_unmultiplied(0x0D, 0x11, 0x17, 0xD0),
                );
                clipped.text(
                    label_pos,
                    egui::Align2::CENTER_CENTER,
                    axis_id.label(),
                    FontId::proportional(10.5),
                    color,
                );
            }

            // Center free-move handle.
            let (cc, _) = axis_visual(GizmoAxis::Free);
            clipped.circle_filled(origin_2d, 5.5, Color32::from_rgb(0x11, 0x14, 0x1B));
            clipped.circle_stroke(origin_2d, 5.5, Stroke::new(2.0, cc));
        }
        GizmoTool::Rotate => {
            let radius = scale * 0.88;
            let segments = 56usize;
            for (axis_dir, axis_id) in axes.iter().zip(variants) {
                let (u, v) = ring_basis(*axis_dir);
                let (base_col, width) = axis_visual(axis_id);
                let back_col = Color32::from_rgba_unmultiplied(
                    base_col.r(),
                    base_col.g(),
                    base_col.b(),
                    0x55,
                );
                let mut prev: Option<(Pos2, Vec3)> = None;
                for i in 0..=segments {
                    let angle = (i as f32 / segments as f32) * std::f32::consts::TAU;
                    let wpt = origin + (u * angle.cos() + v * angle.sin()) * radius;
                    let cur = project_point(camera, rect, wpt).map(|(p, _)| (p, wpt));
                    if let (Some((a, wa)), Some((b, wb))) = (prev, cur) {
                        let mid = (wa + wb) * 0.5;
                        let to_cam = (camera.position - mid).normalize_or_zero();
                        let outward = (mid - origin).normalize_or_zero();
                        let front = camera.ortho || outward.dot(to_cam) >= -0.08;
                        let col = if front { base_col } else { back_col };
                        clipped.line_segment([a, b], Stroke::new(width, col));
                    }
                    prev = cur;
                }
            }
            clipped.circle_filled(origin_2d, 3.5, Color32::from_white_alpha(200));

            if let Some(drag) = active_drag {
                let deg = drag.delta_angle_rad.to_degrees();
                clipped.text(
                    origin_2d + EguiVec2::new(0.0, -24.0),
                    egui::Align2::CENTER_CENTER,
                    format!("{:.1}°", deg),
                    FontId::monospace(12.0),
                    highlight,
                );
            }
        }
        GizmoTool::Scale => {
            for (axis_dir, axis_id) in axes.iter().zip(variants) {
                let tip_w = origin + *axis_dir * scale;
                let Some((tip_2d, _)) = project_point(camera, rect, tip_w) else {
                    continue;
                };
                let (color, width) = axis_visual(axis_id);
                clipped.line_segment(
                    [origin_2d, tip_2d],
                    Stroke::new(width + 2.0, Color32::from_black_alpha(150)),
                );
                clipped.line_segment([origin_2d, tip_2d], Stroke::new(width, color));
                let cap = Rect::from_center_size(tip_2d, EguiVec2::splat(9.0));
                clipped.rect_filled(cap, CornerRadius::same(1), color);
                clipped.rect_stroke(
                    cap,
                    CornerRadius::same(1),
                    Stroke::new(1.0, Color32::from_black_alpha(170)),
                    StrokeKind::Outside,
                );
            }
            let (cc, _) = axis_visual(GizmoAxis::Free);
            let center = Rect::from_center_size(origin_2d, EguiVec2::splat(9.5));
            clipped.rect_filled(center, CornerRadius::same(1), theme::BG_BASE);
            clipped.rect_stroke(center, CornerRadius::same(1), Stroke::new(2.0, cc), StrokeKind::Outside);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_camera() -> ViewportCamera {
        ViewportCamera::from_look_at(Vec3::new(0.0, 2.0, 8.0), Vec3::ZERO, Vec3::Y, 50.0)
    }

    fn test_rect() -> Rect {
        Rect::from_min_size(Pos2::ZERO, EguiVec2::new(800.0, 600.0))
    }

    #[test]
    fn projection_maps_origin_near_center() {
        let cam = test_camera();
        let rect = test_rect();
        let (p, depth) = project_point(&cam, rect, Vec3::ZERO).expect("origin visible");
        assert!((p.x - 400.0).abs() < 2.0);
        assert!((p.y - 300.0).abs() < 2.0);
        assert!(depth > 0.0 && depth < 1.0);
        assert!(project_point(&cam, rect, Vec3::new(0.0, 2.0, 20.0)).is_none());
    }

    #[test]
    fn ray_plane_intersection_hits_and_rejects_parallel() {
        let hit = ray_plane_intersection(
            Vec3::new(0.0, 5.0, 0.0),
            Vec3::NEG_Y,
            Vec3::ZERO,
            Vec3::Y,
        )
        .expect("should hit XZ plane");
        assert!(hit.length() < 1e-5);

        let parallel = ray_plane_intersection(
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::X,
            Vec3::ZERO,
            Vec3::Y,
        );
        assert!(parallel.is_none());

        let behind = ray_plane_intersection(
            Vec3::new(0.0, 5.0, 0.0),
            Vec3::Y,
            Vec3::ZERO,
            Vec3::Y,
        );
        assert!(behind.is_none());
    }

    #[test]
    fn segment_distance_and_hit_testing_work() {
        let d = dist_point_to_segment(
            Pos2::new(5.0, 3.0),
            Pos2::new(0.0, 0.0),
            Pos2::new(10.0, 0.0),
        );
        assert!((d - 3.0).abs() < 1e-4);

        let cam = test_camera();
        let rect = test_rect();
        let scale = gizmo_world_scale(&cam, Vec3::ZERO, rect.height());
        let (x_mid, _) = project_point(&cam, rect, Vec3::new(scale * 0.6, 0.0, 0.0)).unwrap();
        let hit = hit_test_gizmo(
            &cam,
            rect,
            x_mid,
            GizmoTool::Move,
            GizmoSpace::World,
            Vec3::ZERO,
            Quat::IDENTITY,
        );
        assert_eq!(hit, Some(GizmoAxis::X));
        assert_eq!(
            hit_test_gizmo(
                &cam,
                rect,
                Pos2::new(10.0, 10.0),
                GizmoTool::Move,
                GizmoSpace::World,
                Vec3::ZERO,
                Quat::IDENTITY,
            ),
            None
        );
    }

    #[test]
    fn move_drag_updates_single_axis_and_produces_undo_command() {
        let cam = test_camera();
        let rect = test_rect();
        let scale = gizmo_world_scale(&cam, Vec3::ZERO, rect.height());
        let (p0, _) = project_point(&cam, rect, Vec3::new(scale * 0.5, 0.0, 0.0)).unwrap();
        let (p1, _) = project_point(&cam, rect, Vec3::new(scale * 0.5 + 1.5, 0.0, 0.0)).unwrap();
        let guid = EntityGuid::new();
        let tf = Transform::default();

        let mut drag = begin_drag(
            guid,
            GizmoTool::Move,
            GizmoAxis::X,
            GizmoSpace::World,
            tf,
            Vec3::ZERO,
            Quat::IDENTITY,
            &cam,
            rect,
            p0,
        )
        .expect("drag started");
        let after = compute_drag_transform(&mut drag, &cam, rect, p1);
        assert!((after.position.x - 1.5).abs() < 0.05);
        assert!(after.position.y.abs() < 1e-4);
        assert!(after.position.z.abs() < 1e-4);
        assert!(drag.into_command().is_some());
    }
}
