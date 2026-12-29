//! Live embedded 3D/2D GPU viewport with camera controls, entity picking, gizmos, and telemetry HUD.

use aether_render::{RenderPath, ViewportCamera};
use aether_scene::Transform;
use aether_sdk::{GizmoDrawCommand, GizmoDrawContext};
use egui::{
    load::SizedTexture, Align2, Color32, CornerRadius, FontId, Image, Pos2, Rect, Sense, Stroke,
    StrokeKind,
};
use glam::{Vec2, Vec3};

use crate::gizmo;
use crate::state::{EditorApp, PlayState};
use crate::theme;

/// Renders the interactive viewport dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    let avail = ui.available_size().max(egui::vec2(64.0, 64.0));
    let (rect, response) = ui.allocate_exact_size(avail, Sense::click_and_drag());
    let ppp = ui.ctx().pixels_per_point().max(1.0);

    let desired_w = ((rect.width() * ppp).round() as u32).clamp(64, 4096);
    let desired_h = ((rect.height() * ppp).round() as u32).clamp(64, 4096);
    app.viewport_desired_size = (desired_w, desired_h);
    app.viewport_rect_px = Some(rect);

    // Paint the live GPU viewport texture (or subtle placeholder before first frame).
    if let Some(tex_id) = app.viewport_texture_id {
        let img = Image::new(SizedTexture::new(tex_id, rect.size())).fit_to_exact_size(rect.size());
        img.paint_at(ui, rect);
    } else {
        ui.painter().rect_filled(rect, CornerRadius::ZERO, theme::BG_BASE);
        ui.painter().text(
            rect.center(),
            Align2::CENTER_CENTER,
            "Initializing Aether GPU Viewport...",
            FontId::proportional(14.0),
            theme::TEXT_MUTED,
        );
    }

    let vp_cam = app.active_viewport_camera();
    let pointer_pos = response.hover_pos().or_else(|| ui.input(|i| i.pointer.interact_pos()));

    // Handle active gizmo drag or hover detection before camera/picking interactions.
    let mut consumed_by_gizmo = false;
    if let Some(mut drag) = app.gizmo_drag.take() {
        if let Some(pos) = pointer_pos {
            let new_tf = gizmo::compute_drag_transform(&mut drag, &vp_cam, rect, pos);
            if let Some(e) = app.scene.entity_by_guid(drag.entity_guid) {
                if let Ok(mut tf) = app.scene.world.get::<&mut Transform>(e) {
                    *tf = new_tf;
                }
                app.scene.propagate_transforms();
            }
        }
        if ui.input(|i| i.pointer.primary_down()) {
            app.gizmo_drag = Some(drag);
        } else if let Some(cmd) = drag.into_command() {
            if let aether_scene::EditorCommand::SetTransform {
                entity: guid,
                after,
                ..
            } = &cmd
            {
                app.broadcast_codev_op(aether_net::CoDevOp::SetTransform {
                    guid: *guid,
                    position: after.position,
                    rotation: after.rotation,
                    scale: after.scale,
                });
            }
            app.history.push(cmd);
        }
        consumed_by_gizmo = true;
    } else if let Some((guid, tf, wpos, wrot)) = app.selected_world_pose() {
        app.gizmo_hovered_axis = pointer_pos.and_then(|pos| {
            gizmo::hit_test_gizmo(&vp_cam, rect, pos, app.gizmo_tool, app.gizmo_space, wpos, wrot)
        });

        if response.drag_started_by(egui::PointerButton::Primary)
            || (ui.input(|i| i.pointer.primary_pressed()) && response.hovered())
        {
            if let (Some(axis), Some(pos)) = (app.gizmo_hovered_axis, pointer_pos) {
                if let Some(drag) = gizmo::begin_drag(
                    guid,
                    app.gizmo_tool,
                    axis,
                    app.gizmo_space,
                    tf,
                    wpos,
                    wrot,
                    &vp_cam,
                    rect,
                    pos,
                ) {
                    app.gizmo_drag = Some(drag);
                    consumed_by_gizmo = true;
                }
            }
        }
    } else {
        app.gizmo_hovered_axis = None;
    }

    // Camera navigation (RMB+WASD fly, Alt+LMB orbit, MMB pan, scroll zoom).
    if !consumed_by_gizmo {
        let drag_delta = response.drag_delta();
        let (alt, rmb, mmb, lmb, scroll_y) = ui.input(|i| {
            (
                i.modifiers.alt,
                i.pointer.secondary_down(),
                i.pointer.middle_down(),
                i.pointer.primary_down(),
                i.smooth_scroll_delta.y,
            )
        });

        if response.hovered() && scroll_y.abs() > 0.01 {
            app.camera.zoom(scroll_y * 0.04);
        }

        if response.dragged() {
            let d = Vec2::new(drag_delta.x, drag_delta.y);
            if mmb || (alt && mmb) {
                app.camera.pan(d, rect.height());
            } else if rmb || (alt && lmb) {
                if app.mode_2d {
                    app.camera.pan(d, rect.height());
                } else {
                    app.camera.orbit(d);
                }
            }
        }

        if rmb && (response.hovered() || response.dragged()) {
            let dt = ui.input(|i| i.stable_dt).clamp(0.001, 0.05);
            let (fwd, right, up, sprint) = ui.input(|i| {
                let fwd = (i.key_down(egui::Key::W) as i32 - i.key_down(egui::Key::S) as i32) as f32;
                let right = (i.key_down(egui::Key::D) as i32 - i.key_down(egui::Key::A) as i32) as f32;
                let up = (i.key_down(egui::Key::E) as i32 - i.key_down(egui::Key::Q) as i32) as f32;
                let sprint = if i.modifiers.shift { 2.4 } else { 1.0 };
                (fwd, right, up, sprint)
            });
            if fwd != 0.0 || right != 0.0 || up != 0.0 {
                app.camera.fly(fwd, right, up, 6.5 * sprint * dt);
            }
        }

        // LMB click entity picking via GPU R32Uint ID pass.
        if response.clicked_by(egui::PointerButton::Primary) && !alt {
            if let Some(pos) = response.interact_pointer_pos() {
                if rect.contains(pos) {
                    let px = (((pos.x - rect.left()) * ppp).round() as i32)
                        .clamp(0, desired_w as i32 - 1) as u32;
                    let py = (((pos.y - rect.top()) * ppp).round() as i32)
                        .clamp(0, desired_h as i32 - 1) as u32;
                    app.pending_pick_px = Some((px, py));
                }
            }
        }
    }

    // Draw interactive 3D gizmo overlay for the currently selected entity.
    if let Some((_, _, wpos, wrot)) = app.selected_world_pose() {
        gizmo::draw_gizmo(
            ui.painter(),
            &vp_cam,
            rect,
            app.gizmo_tool,
            app.gizmo_space,
            wpos,
            wrot,
            app.gizmo_hovered_axis,
            app.gizmo_drag.as_ref(),
        );
    }

    // Draw custom SDK viewport gizmo overlays clipped to the viewport rect.
    let sdk_overlays = app.extensions.collect_gizmo_overlays(&GizmoDrawContext {
        scene: &app.scene,
        selected_entity: app.selected_entity,
        camera_pos: vp_cam.position,
    });
    if !sdk_overlays.is_empty() {
        let sdk_painter = ui.painter().with_clip_rect(rect);
        draw_sdk_gizmo_overlays(&sdk_painter, &vp_cam, rect, sdk_overlays.commands());
    }

    // Subtle border — bright green while Playing, amber while Paused.
    let (border_col, border_w) = match app.play_state {
        PlayState::Playing => (theme::ACCENT_GREEN, 2.5),
        PlayState::Paused => (theme::ACCENT_AMBER, 2.0),
        PlayState::Editing => (theme::BORDER_SUBTLE, 1.0),
    };
    ui.painter()
        .rect_stroke(rect, CornerRadius::ZERO, Stroke::new(border_w, border_col), StrokeKind::Inside);

    // Top-left crisp telemetry HUD chip (drawn directly to avoid Area fade-in lag).
    let fps = if app.profiler.avg_fps() > 0.1 {
        app.profiler.avg_fps()
    } else {
        60.0
    };
    let stats = app.last_render_stats;
    let cam_pos = vp_cam.position;
    let vp_painter = ui.painter().with_clip_rect(rect);

    let hud_bg = Color32::from_rgba_unmultiplied(0x0D, 0x11, 0x17, 0xD8);
    let hud_border = Color32::from_rgba_unmultiplied(0x3B, 0x46, 0x5E, 0xD8);
    let hud_text = if rect.width() > 540.0 {
        format!(
            "{:.0} FPS  ·  {} tris  ·  {} dc  ·  {} ent  ·  cam ({:.1}, {:.1}, {:.1})",
            fps, stats.triangles, stats.draw_calls, app.scene.entity_count(), cam_pos.x, cam_pos.y, cam_pos.z
        )
    } else {
        format!("{:.0} FPS  ·  {} tris  ·  {} dc", fps, stats.triangles, stats.draw_calls)
    };
    let hud_galley = vp_painter.layout_no_wrap(hud_text, FontId::monospace(11.0), theme::TEXT_PRIMARY);
    let hud_pad = egui::vec2(10.0, 5.0);
    let hud_size = hud_galley.size() + egui::vec2(hud_pad.x * 2.0 + 8.0, hud_pad.y * 2.0);
    let hud_origin = if app.show_ui_overlay && !app.mode_2d {
        Pos2::new(
            rect.center().x - hud_size.x * 0.5,
            rect.top() + 8.0,
        )
    } else {
        rect.left_top() + egui::vec2(10.0, 10.0)
    };
    let hud_rect = Rect::from_min_size(hud_origin, hud_size);
    vp_painter.rect_filled(hud_rect, CornerRadius::same(5), hud_bg);
    vp_painter.rect_stroke(hud_rect, CornerRadius::same(5), Stroke::new(1.0, hud_border), StrokeKind::Inside);
    vp_painter.circle_filled(
        Pos2::new(hud_rect.left() + 8.0, hud_rect.center().y),
        3.0,
        theme::ACCENT_GREEN,
    );
    vp_painter.galley(hud_rect.min + egui::vec2(16.0, hud_pad.y), hud_galley, theme::TEXT_PRIMARY);

    // Subtle M3/M4 FX pills just beneath the telemetry chip (3D mode only).
    if !app.mode_2d && rect.height() > 160.0 {
        let fx_y = hud_rect.bottom() + 5.0;
        let path_pill = match app.render_path {
            RenderPath::ForwardPlus => ("Fwd+", true, theme::ACCENT_CYAN),
            RenderPath::Deferred => ("DEFERRED", true, theme::ACCENT_VIOLET),
        };
        let vcam_active = app.active_vcam_pose.is_some()
            && (app.play_state == PlayState::Playing || app.preview_virtual_camera);
        let fog_active = app.enable_volumetric_fog
            && app.resolved_post_process().fog_enabled;
        let world_active = app.has_world_scene_content() || app.terrain_editor.force_preview_in_viewport;
        let fx_items: [(&str, bool, Color32); 12] = [
            path_pill,
            ("CSM", app.enable_csm, theme::ACCENT_CYAN),
            ("IBL", app.enable_ibl, theme::ACCENT_TEAL),
            ("GI", app.enable_gi, theme::ACCENT_GREEN),
            ("FOG", fog_active, Color32::from_rgb(0x7D, 0xD3, 0xFC)),
            ("FX", app.enable_particles, Color32::from_rgb(0x38, 0xF2, 0xE6)),
            ("BLOOM", app.enable_bloom, theme::ACCENT_MAGENTA),
            ("CSM DBG", app.debug_cascades, theme::ACCENT_AMBER),
            ("VCAM", vcam_active, theme::ACCENT_GOLD),
            ("WORLD", world_active, theme::ACCENT_GREEN),
            ("NAVMESH", app.show_navmesh, Color32::from_rgb(0x14, 0xE0, 0xFF)),
            ("HUD", app.show_ui_overlay, theme::ACCENT_TEAL),
        ];
        let mut rendered_pills = Vec::new();
        let mut total_pills_w = 0.0f32;
        let pad = egui::vec2(5.5, 2.0);
        for (label, enabled, col) in fx_items {
            if !enabled {
                continue;
            }
            let g = vp_painter.layout_no_wrap(label.to_string(), FontId::monospace(9.5), col);
            let sz = g.size() + pad * 2.0;
            if total_pills_w > 0.0 {
                total_pills_w += 4.0;
            }
            total_pills_w += sz.x;
            rendered_pills.push((g, sz, col));
        }
        let mut fx_x = if app.show_ui_overlay {
            (rect.center().x - total_pills_w * 0.5).max(rect.left() + 10.0)
        } else {
            hud_rect.left()
        };
        for (g, sz, col) in rendered_pills {
            let r = Rect::from_min_size(Pos2::new(fx_x, fx_y), sz);
            if r.right() > rect.right() - 10.0 {
                break;
            }
            vp_painter.rect_filled(
                r,
                CornerRadius::same(3),
                Color32::from_rgba_unmultiplied(0x0D, 0x11, 0x17, 0xD0),
            );
            vp_painter.rect_stroke(
                r,
                CornerRadius::same(3),
                Stroke::new(0.9, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 0xB8)),
                StrokeKind::Inside,
            );
            vp_painter.galley(r.min + pad, g, col);
            fx_x = r.right() + 4.0;
        }
    }

    // Top-right mode / active gizmo chip (hidden when Retained UI occupies top-right).
    if !app.show_ui_overlay || app.mode_2d {
        let vcam_preview = !app.mode_2d
            && app.play_state == PlayState::Editing
            && app.preview_virtual_camera
            && app.active_vcam_pose.is_some();
        let badge_label = match app.play_state {
            PlayState::Playing => "● PIE ACTIVE".to_string(),
            PlayState::Paused => "❚❚ PIE PAUSED".to_string(),
            PlayState::Editing if vcam_preview => "● VCAM PREVIEW".to_string(),
            PlayState::Editing => {
                let dim = if app.mode_2d { "2D" } else { "3D" };
                format!("{dim}  ·  {} ({})", app.gizmo_tool.label(), app.gizmo_space.label())
            }
        };
        let badge_col = match app.play_state {
            PlayState::Playing => theme::ACCENT_GREEN,
            PlayState::Paused => theme::ACCENT_AMBER,
            PlayState::Editing if vcam_preview => theme::ACCENT_GOLD,
            PlayState::Editing => theme::ACCENT_CYAN,
        };
        let badge_galley = vp_painter.layout_no_wrap(badge_label, FontId::proportional(11.0), badge_col);
        let badge_pad = egui::vec2(9.0, 4.5);
        let badge_size = badge_galley.size() + badge_pad * 2.0;
        let badge_rect = Rect::from_min_size(
            Pos2::new(rect.right() - badge_size.x - 10.0, rect.top() + 10.0),
            badge_size,
        );
        vp_painter.rect_filled(badge_rect, CornerRadius::same(5), hud_bg);
        vp_painter.rect_stroke(badge_rect, CornerRadius::same(5), Stroke::new(1.2, badge_col), StrokeKind::Inside);
        vp_painter.galley(badge_rect.min + badge_pad, badge_galley, badge_col);
    }

    // Subtle bottom-left control hint chip (hidden when Retained UI hotbar is visible).
    if app.play_state == PlayState::Editing && !app.show_ui_overlay && rect.height() > 180.0 {
        let hint_text = "LMB Select · RMB+WASD Fly · Alt+LMB Orbit · MMB Pan · Scroll Zoom · F Focus";
        let hint_galley = vp_painter.layout_no_wrap(
            hint_text.to_string(),
            FontId::proportional(10.5),
            Color32::from_rgba_unmultiplied(0xE8, 0xEE, 0xF7, 0xD0),
        );
        let hint_pad = egui::vec2(8.0, 3.5);
        let hint_rect = Rect::from_min_size(
            rect.left_bottom() + egui::vec2(10.0, -hint_galley.size().y - hint_pad.y * 2.0 - 8.0),
            hint_galley.size() + hint_pad * 2.0,
        );
        vp_painter.rect_filled(
            hint_rect,
            CornerRadius::same(4),
            Color32::from_rgba_unmultiplied(0x0D, 0x11, 0x17, 0xB8),
        );
        vp_painter.galley(hint_rect.min + hint_pad, hint_galley, theme::TEXT_PRIMARY);
    }

    // Co-Dev 3D world callout pings & remote collaborator camera target pins.
    if !app.mode_2d {
        let local_peer = app.net_editor.codev.local_peer_id();
        for peer in app.net_editor.codev.peers() {
            if peer.peer_id == local_peer {
                continue;
            }
            if let Some((pos, _)) = gizmo::project_point(&vp_cam, rect, peer.camera_target) {
                if !rect.contains(pos) {
                    continue;
                }
                let col = Color32::from_rgba_unmultiplied(
                    (peer.color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (peer.color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (peer.color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                    235,
                );
                // Small diamond reticle + floating collaborator tag
                let r = 5.0;
                let diamond = vec![
                    Pos2::new(pos.x, pos.y - r),
                    Pos2::new(pos.x + r, pos.y),
                    Pos2::new(pos.x, pos.y + r),
                    Pos2::new(pos.x - r, pos.y),
                ];
                vp_painter.add(egui::Shape::closed_line(diamond, Stroke::new(1.4, col)));
                let g = vp_painter.layout_no_wrap(peer.name.clone(), FontId::proportional(9.5), col);
                let pad = egui::vec2(5.0, 2.0);
                let tag_rect = Rect::from_min_size(pos + egui::vec2(8.0, -g.size().y * 0.5 - pad.y), g.size() + pad * 2.0);
                vp_painter.rect_filled(tag_rect, CornerRadius::same(3), Color32::from_rgba_unmultiplied(0x0D, 0x11, 0x17, 0xD0));
                vp_painter.rect_stroke(tag_rect, CornerRadius::same(3), Stroke::new(1.0, col), StrokeKind::Inside);
                vp_painter.galley(tag_rect.min + pad, g, col);
            }
        }

        for ping in app.net_editor.codev.pings() {
            if let Some((pos, _)) = gizmo::project_point(&vp_cam, rect, ping.position) {
                if !rect.contains(pos) {
                    continue;
                }
                let fade = (ping.ttl_secs / 1.5).clamp(0.25, 1.0);
                let alpha = (fade * 255.0).round() as u8;
                let col = Color32::from_rgba_unmultiplied(
                    (ping.color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (ping.color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (ping.color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                    alpha,
                );
                vp_painter.circle_stroke(pos, 10.0, Stroke::new(1.6, col));
                vp_painter.circle_filled(pos, 3.2, col);
                let text = format!("● {}: {}", ping.sender_name, ping.label);
                let g = vp_painter.layout_no_wrap(text, FontId::proportional(10.0), Color32::from_rgba_unmultiplied(0xF8, 0xFA, 0xFC, alpha));
                let pad = egui::vec2(6.0, 2.5);
                let pill_rect = Rect::from_min_size(
                    Pos2::new(pos.x - (g.size().x + pad.x * 2.0) * 0.5, pos.y - 28.0),
                    g.size() + pad * 2.0,
                );
                vp_painter.rect_filled(
                    pill_rect,
                    CornerRadius::same(4),
                    Color32::from_rgba_unmultiplied(0x11, 0x14, 0x1B, (fade * 225.0).round() as u8),
                );
                vp_painter.rect_stroke(pill_rect, CornerRadius::same(4), Stroke::new(1.1, col), StrokeKind::Inside);
                vp_painter.galley(pill_rect.min + pad, g, Color32::WHITE);
            }
        }
    }
}

fn sdk_color_to_egui(c: [f32; 4]) -> Color32 {
    Color32::from_rgba_unmultiplied(
        (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[3].clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}

fn draw_sdk_gizmo_overlays(
    painter: &egui::Painter,
    vp_cam: &ViewportCamera,
    rect: Rect,
    commands: &[GizmoDrawCommand],
) {
    const BOX_EDGES: [(usize, usize); 12] = [
        (0, 1),
        (1, 3),
        (3, 2),
        (2, 0),
        (4, 5),
        (5, 7),
        (7, 6),
        (6, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];

    for cmd in commands {
        match cmd {
            GizmoDrawCommand::Line {
                start,
                end,
                color,
                width,
            } => {
                if let (Some((a, _)), Some((b, _))) = (
                    gizmo::project_point(vp_cam, rect, *start),
                    gizmo::project_point(vp_cam, rect, *end),
                ) {
                    painter.line_segment([a, b], Stroke::new(width.max(0.5), sdk_color_to_egui(*color)));
                }
            }
            GizmoDrawCommand::WireBox {
                center,
                half_extents,
                rotation,
                color,
                width,
            } => {
                let mut corners = [None; 8];
                for (idx, slot) in corners.iter_mut().enumerate() {
                    let sx = if idx & 1 != 0 { 1.0 } else { -1.0 };
                    let sy = if idx & 2 != 0 { 1.0 } else { -1.0 };
                    let sz = if idx & 4 != 0 { 1.0 } else { -1.0 };
                    let local = Vec3::new(
                        half_extents.x * sx,
                        half_extents.y * sy,
                        half_extents.z * sz,
                    );
                    let world = *center + (*rotation * local);
                    *slot = gizmo::project_point(vp_cam, rect, world).map(|(p, _)| p);
                }
                let stroke = Stroke::new(width.max(0.5), sdk_color_to_egui(*color));
                for (i, j) in BOX_EDGES {
                    if let (Some(a), Some(b)) = (corners[i], corners[j]) {
                        painter.line_segment([a, b], stroke);
                    }
                }
            }
            GizmoDrawCommand::WireCircle {
                center,
                normal,
                radius,
                segments,
                color,
                width,
            } => {
                if !radius.is_finite() || *radius <= 0.0 {
                    continue;
                }
                let n = normal.normalize_or(Vec3::Y);
                let ref_axis = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
                let tangent = n.cross(ref_axis).normalize_or(Vec3::X);
                let bitangent = n.cross(tangent).normalize_or(Vec3::Z);
                let segs = (*segments).clamp(6, 128);
                let stroke = Stroke::new(width.max(0.5), sdk_color_to_egui(*color));
                let step = std::f32::consts::TAU / segs as f32;
                let mut prev = gizmo::project_point(vp_cam, rect, *center + tangent * *radius)
                    .map(|(p, _)| p);
                for i in 1..=segs {
                    let angle = i as f32 * step;
                    let pt = *center + (tangent * angle.cos() + bitangent * angle.sin()) * *radius;
                    let curr = gizmo::project_point(vp_cam, rect, pt).map(|(p, _)| p);
                    if let (Some(a), Some(b)) = (prev, curr) {
                        painter.line_segment([a, b], stroke);
                    }
                    prev = curr;
                }
            }
            GizmoDrawCommand::Label {
                world_pos,
                text,
                color,
            } => {
                if let Some((pos, _)) = gizmo::project_point(vp_cam, rect, *world_pos) {
                    if !rect.contains(pos) {
                        continue;
                    }
                    let col = sdk_color_to_egui(*color);
                    let galley = painter.layout_no_wrap(text.clone(), FontId::proportional(10.0), col);
                    let pad = egui::vec2(5.0, 2.0);
                    let tag_rect = Rect::from_min_size(
                        Pos2::new(pos.x - (galley.size().x + pad.x * 2.0) * 0.5, pos.y - galley.size().y - pad.y * 2.0),
                        galley.size() + pad * 2.0,
                    );
                    painter.rect_filled(
                        tag_rect,
                        CornerRadius::same(3),
                        Color32::from_rgba_unmultiplied(0x0D, 0x11, 0x17, 0xCC),
                    );
                    painter.rect_stroke(
                        tag_rect,
                        CornerRadius::same(3),
                        Stroke::new(0.9, col),
                        StrokeKind::Inside,
                    );
                    painter.galley(tag_rect.min + pad, galley, col);
                }
            }
        }
    }
}
