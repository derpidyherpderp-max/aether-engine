//! Unreal-style interactive visual Blueprint node editor canvas.

use std::collections::BTreeMap;

use aether_scripting::{BlueprintGraph, BpNode, BpNodeKind, EdgeId, NodeId, PinId, PinType};
use egui::{
    epaint::CubicBezierShape, Align2, Button, Color32, CornerRadius, DragValue, FontId, Pos2, Rect,
    RichText, ScrollArea, Sense, Shape, Stroke, StrokeKind, TextEdit,
};

use crate::state::EditorApp;
use crate::theme;

const NODE_WIDTH: f32 = 205.0;
const HEADER_HEIGHT: f32 = 24.0;
const PIN_ROW_HEIGHT: f32 = 20.0;
const NODE_PAD_BOTTOM: f32 = 8.0;

fn pin_color(pin_type: PinType) -> Color32 {
    match pin_type {
        PinType::Exec => Color32::from_rgb(0xF8, 0xFA, 0xFC),
        PinType::Float => Color32::from_rgb(0x4A, 0xDE, 0x80),
        PinType::Vec2 | PinType::Vec3 => theme::ACCENT_GOLD,
        PinType::Bool => Color32::from_rgb(0xF8, 0x71, 0x71),
        PinType::String => theme::ACCENT_MAGENTA,
        PinType::Int => theme::ACCENT_TEAL,
        PinType::Entity => theme::ACCENT_CYAN,
    }
}

fn category_color(category: &str) -> Color32 {
    match category {
        "Events" => Color32::from_rgb(0xB9, 0x1C, 0x1C),
        "Flow" => Color32::from_rgb(0x47, 0x55, 0x69),
        "Constants & Variables" => Color32::from_rgb(0x15, 0x80, 0x3D),
        "Math" => Color32::from_rgb(0x0F, 0x76, 0x6E),
        "Actions" => Color32::from_rgb(0x03, 0x69, 0xA1),
        _ => theme::BG_CARD_HOVER,
    }
}

fn node_height(node: &BpNode) -> f32 {
    let rows = node.inputs.len().max(node.outputs.len()).max(1);
    let extra = if has_inline_editor(&node.kind) { 26.0 } else { 0.0 };
    HEADER_HEIGHT + 6.0 + rows as f32 * PIN_ROW_HEIGHT + extra + NODE_PAD_BOTTOM
}

fn has_inline_editor(kind: &BpNodeKind) -> bool {
    matches!(
        kind,
        BpNodeKind::ConstFloat(_)
            | BpNodeKind::ConstInt(_)
            | BpNodeKind::ConstBool(_)
            | BpNodeKind::ConstString(_)
            | BpNodeKind::ConstVec3(_)
            | BpNodeKind::GetVar(_)
            | BpNodeKind::SetVar(_)
            | BpNodeKind::EventOnSignal { .. }
    )
}

fn node_rect(node: &BpNode, canvas_origin: Pos2, pan: egui::Vec2, zoom: f32) -> Rect {
    let min = canvas_origin + (egui::vec2(node.position[0], node.position[1]) + pan) * zoom;
    let size = egui::vec2(NODE_WIDTH * zoom, node_height(node) * zoom);
    Rect::from_min_size(min, size)
}

fn pin_pos(node: &BpNode, is_output: bool, idx: usize, canvas_origin: Pos2, pan: egui::Vec2, zoom: f32) -> Pos2 {
    let rect = node_rect(node, canvas_origin, pan, zoom);
    let x = if is_output { rect.right() } else { rect.left() };
    let y = rect.top() + (HEADER_HEIGHT + 6.0 + (idx as f32 + 0.5) * PIN_ROW_HEIGHT) * zoom;
    Pos2::new(x, y)
}

fn find_pin_screen_pos(
    graph: &BlueprintGraph,
    pin_id: PinId,
    canvas_origin: Pos2,
    pan: egui::Vec2,
    zoom: f32,
) -> Option<(Pos2, PinType, NodeId, bool)> {
    for node in &graph.nodes {
        if let Some((idx, pin)) = node.inputs.iter().enumerate().find(|(_, p)| p.id == pin_id) {
            return Some((
                pin_pos(node, false, idx, canvas_origin, pan, zoom),
                pin.pin_type,
                node.id,
                false,
            ));
        }
        if let Some((idx, pin)) = node.outputs.iter().enumerate().find(|(_, p)| p.id == pin_id) {
            return Some((
                pin_pos(node, true, idx, canvas_origin, pan, zoom),
                pin.pin_type,
                node.id,
                true,
            ));
        }
    }
    None
}

fn bezier_points(a: Pos2, b: Pos2) -> [Pos2; 4] {
    let dx = (b.x - a.x).abs().max(48.0) * 0.52;
    [a, Pos2::new(a.x + dx, a.y), Pos2::new(b.x - dx, b.y), b]
}

fn dist_to_bezier(p: Pos2, pts: [Pos2; 4]) -> f32 {
    let mut best = f32::MAX;
    let steps = 20;
    let sample = |t: f32| -> Pos2 {
        let u = 1.0 - t;
        let b0 = u * u * u;
        let b1 = 3.0 * u * u * t;
        let b2 = 3.0 * u * t * t;
        let b3 = t * t * t;
        Pos2::new(
            pts[0].x * b0 + pts[1].x * b1 + pts[2].x * b2 + pts[3].x * b3,
            pts[0].y * b0 + pts[1].y * b1 + pts[2].y * b2 + pts[3].y * b3,
        )
    };
    let mut prev = sample(0.0);
    for i in 1..=steps {
        let cur = sample(i as f32 / steps as f32);
        let ab = cur - prev;
        let len_sq = ab.length_sq();
        let t = if len_sq < 1e-6 {
            0.0
        } else {
            ((p - prev).dot(ab) / len_sq).clamp(0.0, 1.0)
        };
        let d = (p - (prev + ab * t)).length();
        best = best.min(d);
        prev = cur;
    }
    best
}

/// Renders the visual Blueprint Editor dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    // Top toolbar
    let mut do_compile = false;
    let mut do_save = false;
    let mut do_reset_demo = false;
    let mut do_fit = false;
    let mut add_node_kind: Option<BpNodeKind> = None;

    theme::header_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(format!("◆ {}", app.blueprint_editor.graph.name))
                    .strong()
                    .color(theme::TEXT_PRIMARY)
                    .size(12.0),
            );
            if app.blueprint_editor.dirty {
                ui.label(RichText::new("●").color(theme::ACCENT_AMBER));
            }
            ui.separator();

            // "+ Add Node" catalog menu
            ui.menu_button(RichText::new("+ Add Node").color(theme::ACCENT_CYAN).strong(), |ui| {
                ui.add(
                    TextEdit::singleline(&mut app.blueprint_editor.search_add)
                        .hint_text("Filter nodes...")
                        .desired_width(180.0),
                );
                let filter = app.blueprint_editor.search_add.trim().to_ascii_lowercase();
                let mut grouped: BTreeMap<&'static str, Vec<BpNodeKind>> = BTreeMap::new();
                for kind in BpNodeKind::catalog() {
                    if filter.is_empty() || kind.title().to_ascii_lowercase().contains(&filter) {
                        grouped.entry(kind.category()).or_default().push(kind);
                    }
                }
                ScrollArea::vertical().max_height(300.0).show(ui, |ui| {
                    for (cat, kinds) in grouped {
                        ui.label(RichText::new(cat).color(category_color(cat)).strong().size(10.5));
                        for kind in kinds {
                            if ui.button(kind.title()).clicked() {
                                add_node_kind = Some(kind);
                                ui.close();
                            }
                        }
                        ui.separator();
                    }
                });
            });

            if ui
                .add(
                    Button::new(RichText::new("⚙ Compile").color(theme::ACCENT_GREEN).strong())
                        .fill(theme::ACCENT_GREEN_DIM)
                        .stroke(Stroke::new(1.0, theme::ACCENT_GREEN)),
                )
                .clicked()
            {
                do_compile = true;
            }
            if ui.button("Save .bp.ron").clicked() {
                do_save = true;
            }
            if ui.button("Load Demo").clicked() {
                do_reset_demo = true;
            }
            if ui.button("Fit View").clicked() {
                do_fit = true;
            }

            // Compile status pill
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let (col, text) = match app.blueprint_editor.compiled_ok {
                    Some(true) => (theme::ACCENT_GREEN, app.blueprint_editor.status_msg.clone()),
                    Some(false) => (theme::ACCENT_RED, app.blueprint_editor.status_msg.clone()),
                    None => (theme::TEXT_MUTED, "Uncompiled".to_string()),
                };
                theme::badge(ui, &text, col);
            });
        });
    });

    if do_compile {
        app.sync_blueprint_program_from_editor();
    }
    if do_save {
        app.save_blueprint();
    }
    if do_reset_demo {
        app.blueprint_editor.graph = BlueprintGraph::demo_spin_and_bob();
        app.blueprint_editor.dirty = false;
        app.sync_blueprint_program_from_editor();
        do_fit = true;
    }

    // Reserve optional diagnostics bar at bottom
    let diag_h = if app.blueprint_editor.diagnostics.is_empty() {
        0.0
    } else {
        48.0
    };
    let canvas_size = egui::vec2(
        ui.available_width().max(100.0),
        (ui.available_height() - diag_h).max(100.0),
    );
    let (canvas_rect, canvas_resp) = ui.allocate_exact_size(canvas_size, Sense::click_and_drag());

    if do_fit {
        app.blueprint_editor.pan = egui::vec2(30.0, 24.0);
        app.blueprint_editor.zoom = 0.78;
    }
    if let Some(kind) = add_node_kind {
        let center_world = (canvas_rect.center() - canvas_rect.left_top()) / app.blueprint_editor.zoom
            - app.blueprint_editor.pan;
        let id = app
            .blueprint_editor
            .graph
            .add_node(kind, [center_world.x - NODE_WIDTH * 0.5, center_world.y - 30.0]);
        app.blueprint_editor.selected_node = Some(id);
        app.blueprint_editor.dirty = true;
    }

    let origin = canvas_rect.left_top();
    let zoom = app.blueprint_editor.zoom;
    let pan = app.blueprint_editor.pan;

    // Canvas zoom & pan interactions
    if canvas_resp.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll.abs() > 0.01 {
            let factor = (1.0 + scroll * 0.002).clamp(0.85, 1.18);
            app.blueprint_editor.zoom = (app.blueprint_editor.zoom * factor).clamp(0.35, 1.8);
        }
    }
    if canvas_resp.dragged_by(egui::PointerButton::Middle)
        || (canvas_resp.dragged_by(egui::PointerButton::Primary)
            && app.blueprint_editor.dragging_wire_from.is_none())
    {
        app.blueprint_editor.pan += canvas_resp.drag_delta() / app.blueprint_editor.zoom;
    }

    let painter = ui.painter().with_clip_rect(canvas_rect);

    // Dark-slate background + subtle grid
    painter.rect_filled(canvas_rect, CornerRadius::ZERO, Color32::from_rgb(0x0E, 0x12, 0x18));
    let minor_step = 24.0 * zoom;
    let major_step = 120.0 * zoom;
    if minor_step >= 8.0 {
        let ox = (pan.x * zoom).rem_euclid(minor_step);
        let oy = (pan.y * zoom).rem_euclid(minor_step);
        let mut x = canvas_rect.left() + ox;
        while x < canvas_rect.right() {
            painter.line_segment(
                [Pos2::new(x, canvas_rect.top()), Pos2::new(x, canvas_rect.bottom())],
                Stroke::new(1.0, Color32::from_rgb(0x16, 0x1B, 0x24)),
            );
            x += minor_step;
        }
        let mut y = canvas_rect.top() + oy;
        while y < canvas_rect.bottom() {
            painter.line_segment(
                [Pos2::new(canvas_rect.left(), y), Pos2::new(canvas_rect.right(), y)],
                Stroke::new(1.0, Color32::from_rgb(0x16, 0x1B, 0x24)),
            );
            y += minor_step;
        }
    }
    if major_step >= 20.0 {
        let ox = (pan.x * zoom).rem_euclid(major_step);
        let oy = (pan.y * zoom).rem_euclid(major_step);
        let mut x = canvas_rect.left() + ox;
        while x < canvas_rect.right() {
            painter.line_segment(
                [Pos2::new(x, canvas_rect.top()), Pos2::new(x, canvas_rect.bottom())],
                Stroke::new(1.0, Color32::from_rgb(0x21, 0x28, 0x36)),
            );
            x += major_step;
        }
        let mut y = canvas_rect.top() + oy;
        while y < canvas_rect.bottom() {
            painter.line_segment(
                [Pos2::new(canvas_rect.left(), y), Pos2::new(canvas_rect.right(), y)],
                Stroke::new(1.0, Color32::from_rgb(0x21, 0x28, 0x36)),
            );
            y += major_step;
        }
    }

    // Draw existing cubic Bézier wires & support right-click disconnect
    let mut disconnect_edge: Option<EdgeId> = None;
    let pointer_pos = ui.input(|i| i.pointer.hover_pos());
    let right_clicked = ui.input(|i| i.pointer.secondary_clicked());

    for edge in &app.blueprint_editor.graph.edges {
        if let (Some((a, ptype, _, _)), Some((b, _, _, _))) = (
            find_pin_screen_pos(&app.blueprint_editor.graph, edge.from_pin, origin, pan, zoom),
            find_pin_screen_pos(&app.blueprint_editor.graph, edge.to_pin, origin, pan, zoom),
        ) {
            let pts = bezier_points(a, b);
            let hovered = pointer_pos
                .is_some_and(|p| canvas_rect.contains(p) && dist_to_bezier(p, pts) < 7.0);
            if hovered && right_clicked {
                disconnect_edge = Some(edge.id);
            }
            let base = pin_color(ptype);
            let col = if hovered { theme::ACCENT_RED } else { base };
            let width = if ptype == PinType::Exec { 3.0 } else { 2.2 };
            painter.add(Shape::CubicBezier(CubicBezierShape::from_points_stroke(
                pts,
                false,
                Color32::TRANSPARENT,
                Stroke::new(width * zoom.clamp(0.7, 1.3), col),
            )));
        }
    }
    if let Some(eid) = disconnect_edge {
        app.blueprint_editor.graph.disconnect(eid);
        app.blueprint_editor.dirty = true;
    }

    // Draw nodes & interactive pins
    let mut remove_node: Option<NodeId> = None;
    let mut wire_start: Option<(NodeId, PinId)> = None;
    let mut wire_drop: Option<(NodeId, PinId)> = None;

    let pointer_released = ui.input(|i| i.pointer.primary_released());
    let nodes_snapshot: Vec<BpNode> = app.blueprint_editor.graph.nodes.clone();

    for node in &nodes_snapshot {
        let nr = node_rect(node, origin, pan, zoom);
        if !canvas_rect.intersects(nr.expand(30.0)) {
            continue;
        }
        let is_selected = app.blueprint_editor.selected_node == Some(node.id);
        let head_rect = Rect::from_min_size(nr.left_top(), egui::vec2(nr.width(), HEADER_HEIGHT * zoom));
        let header_col = category_color(node.kind.category());

        // Subtle drop shadow
        painter.rect_filled(
            nr.translate(egui::vec2(2.0, 3.0)),
            CornerRadius::same(7),
            Color32::from_black_alpha(95),
        );
        // Body
        painter.rect_filled(
            nr,
            CornerRadius::same(6),
            Color32::from_rgba_unmultiplied(0x18, 0x1E, 0x29, 0xF0),
        );
        // Header strip
        painter.rect_filled(
            head_rect,
            CornerRadius {
                nw: 6,
                ne: 6,
                sw: 0,
                se: 0,
            },
            header_col,
        );
        // Node outline
        painter.rect_stroke(
            nr,
            CornerRadius::same(6),
            Stroke::new(
                if is_selected { 2.0 } else { 1.0 },
                if is_selected {
                    theme::ACCENT_CYAN
                } else {
                    theme::BORDER_STRONG
                },
            ),
            StrokeKind::Inside,
        );
        // Header title
        painter.text(
            Pos2::new(head_rect.left() + 8.0 * zoom, head_rect.center().y),
            Align2::LEFT_CENTER,
            node.kind.title(),
            FontId::proportional((11.5 * zoom).clamp(7.5, 16.0)),
            Color32::WHITE,
        );

        // Header drag & context menu
        let head_resp = ui.interact(head_rect, ui.scope_id().with(("bp_node_head", node.id.0)), Sense::click_and_drag());
        if head_resp.clicked() || head_resp.drag_started() {
            app.blueprint_editor.selected_node = Some(node.id);
        }
        if head_resp.dragged_by(egui::PointerButton::Primary) {
            let delta = head_resp.drag_delta() / zoom;
            if let Some(n) = app.blueprint_editor.graph.find_node_mut(node.id) {
                n.position[0] += delta.x;
                n.position[1] += delta.y;
                app.blueprint_editor.dirty = true;
            }
        }
        head_resp.context_menu(|ui| {
            if ui.button(RichText::new("Delete Node").color(theme::ACCENT_RED)).clicked() {
                remove_node = Some(node.id);
                ui.close();
            }
        });

        // Input & output pins
        let pin_r = (5.0 * zoom).clamp(3.0, 8.0);
        let font_sz = (10.0 * zoom).clamp(7.0, 14.0);

        for (idx, pin) in node.inputs.iter().enumerate() {
            let p = pin_pos(node, false, idx, origin, pan, zoom);
            let col = pin_color(pin.pin_type);
            let hit = Rect::from_center_size(p, egui::vec2(16.0 * zoom, 16.0 * zoom));
            let resp = ui.interact(hit, ui.scope_id().with(("bp_pin_in", pin.id.0)), Sense::click_and_drag());
            draw_pin_socket(&painter, p, pin_r, pin.pin_type, col, resp.hovered());
            painter.text(
                Pos2::new(p.x + 9.0 * zoom, p.y),
                Align2::LEFT_CENTER,
                &pin.name,
                FontId::proportional(font_sz),
                theme::TEXT_PRIMARY,
            );
            if resp.drag_started_by(egui::PointerButton::Primary) {
                wire_start = Some((node.id, pin.id));
            }
            if pointer_released && resp.hovered() && app.blueprint_editor.dragging_wire_from.is_some() {
                wire_drop = Some((node.id, pin.id));
            }
        }

        for (idx, pin) in node.outputs.iter().enumerate() {
            let p = pin_pos(node, true, idx, origin, pan, zoom);
            let col = pin_color(pin.pin_type);
            let hit = Rect::from_center_size(p, egui::vec2(16.0 * zoom, 16.0 * zoom));
            let resp = ui.interact(hit, ui.scope_id().with(("bp_pin_out", pin.id.0)), Sense::click_and_drag());
            draw_pin_socket(&painter, p, pin_r, pin.pin_type, col, resp.hovered());
            painter.text(
                Pos2::new(p.x - 9.0 * zoom, p.y),
                Align2::RIGHT_CENTER,
                &pin.name,
                FontId::proportional(font_sz),
                theme::TEXT_PRIMARY,
            );
            if resp.drag_started_by(egui::PointerButton::Primary) {
                wire_start = Some((node.id, pin.id));
            }
            if pointer_released && resp.hovered() && app.blueprint_editor.dragging_wire_from.is_some() {
                wire_drop = Some((node.id, pin.id));
            }
        }

        // Inline constant/variable editor inside node body
        if has_inline_editor(&node.kind) && zoom >= 0.55 {
            let rows = node.inputs.len().max(node.outputs.len()).max(1);
            let top = nr.top() + (HEADER_HEIGHT + 6.0 + rows as f32 * PIN_ROW_HEIGHT) * zoom;
            let ed_rect = Rect::from_min_size(
                Pos2::new(nr.left() + 8.0 * zoom, top),
                egui::vec2(nr.width() - 16.0 * zoom, 20.0 * zoom),
            );
            ui.scope_builder(egui::UiBuilder::new().max_rect(ed_rect), |ui| {
                if let Some(n) = app.blueprint_editor.graph.find_node_mut(node.id) {
                    let changed = match &mut n.kind {
                        BpNodeKind::ConstFloat(v) => ui.add(DragValue::new(v).speed(0.05)).changed(),
                        BpNodeKind::ConstInt(v) => ui.add(DragValue::new(v)).changed(),
                        BpNodeKind::ConstBool(v) => ui.checkbox(v, "").changed(),
                        BpNodeKind::ConstString(s) => ui.add(TextEdit::singleline(s)).changed(),
                        BpNodeKind::GetVar(s) | BpNodeKind::SetVar(s) => {
                            ui.add(TextEdit::singleline(s).hint_text("var")).changed()
                        }
                        BpNodeKind::EventOnSignal { signal_name } => {
                            ui.add(TextEdit::singleline(signal_name).hint_text("signal")).changed()
                        }
                        BpNodeKind::ConstVec3(v) => {
                            let mut c = false;
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 2.0;
                                c |= ui.add(DragValue::new(&mut v.x).speed(0.1)).changed();
                                c |= ui.add(DragValue::new(&mut v.y).speed(0.1)).changed();
                                c |= ui.add(DragValue::new(&mut v.z).speed(0.1)).changed();
                            });
                            c
                        }
                        _ => false,
                    };
                    if changed {
                        app.blueprint_editor.dirty = true;
                    }
                }
            });
        }
    }

    if let Some(nid) = remove_node {
        app.blueprint_editor.graph.remove_node(nid);
        if app.blueprint_editor.selected_node == Some(nid) {
            app.blueprint_editor.selected_node = None;
        }
        app.blueprint_editor.dirty = true;
    }

    if let Some(start) = wire_start {
        app.blueprint_editor.dragging_wire_from = Some(start);
    }

    // Active drag wire preview & commit
    if let Some((from_node, from_pin)) = app.blueprint_editor.dragging_wire_from {
        if let Some((start_pos, ptype, _, from_is_out)) =
            find_pin_screen_pos(&app.blueprint_editor.graph, from_pin, origin, pan, zoom)
        {
            if let Some(p) = pointer_pos {
                let pts = if from_is_out {
                    bezier_points(start_pos, p)
                } else {
                    bezier_points(p, start_pos)
                };
                painter.add(Shape::CubicBezier(CubicBezierShape::from_points_stroke(
                    pts,
                    false,
                    Color32::TRANSPARENT,
                    Stroke::new(2.4, pin_color(ptype)),
                )));
            }
            if let Some((to_node, to_pin)) = wire_drop {
                if to_node != from_node {
                    let res = if from_is_out {
                        app.blueprint_editor.graph.connect(from_pin, to_pin)
                    } else {
                        app.blueprint_editor.graph.connect(to_pin, from_pin)
                    };
                    match res {
                        Ok(_) => app.blueprint_editor.dirty = true,
                        Err(e) => app.console.warn("blueprint", format!("Wire rejected: {e}")),
                    }
                }
                app.blueprint_editor.dragging_wire_from = None;
            } else if pointer_released {
                app.blueprint_editor.dragging_wire_from = None;
            }
        } else {
            app.blueprint_editor.dragging_wire_from = None;
        }
    }

    // Diagnostics footer when errors exist
    if !app.blueprint_editor.diagnostics.is_empty() {
        egui::Frame::NONE
            .fill(Color32::from_rgb(0x2D, 0x12, 0x16))
            .stroke(Stroke::new(1.0, theme::ACCENT_RED))
            .inner_margin(egui::Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ScrollArea::vertical().max_height(40.0).show(ui, |ui| {
                    for d in &app.blueprint_editor.diagnostics {
                        ui.label(
                            RichText::new(format!("✖ {d}"))
                                .color(Color32::from_rgb(0xFC, 0xA5, 0xA5))
                                .size(11.0),
                        );
                    }
                });
            });
    }
}

fn draw_pin_socket(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    pin_type: PinType,
    color: Color32,
    hovered: bool,
) {
    let col = if hovered { Color32::WHITE } else { color };
    if pin_type == PinType::Exec {
        let pts = vec![
            Pos2::new(center.x - radius, center.y - radius * 0.9),
            Pos2::new(center.x + radius * 1.1, center.y),
            Pos2::new(center.x - radius, center.y + radius * 0.9),
        ];
        painter.add(Shape::convex_polygon(pts, col, Stroke::new(1.0, Color32::BLACK)));
    } else {
        painter.circle_filled(center, radius, col);
        painter.circle_stroke(center, radius, Stroke::new(1.0, Color32::BLACK));
    }
}
