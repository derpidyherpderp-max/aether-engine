//! Unreal-style interactive PBR Material / Shader Graph editor with live naga WGSL compilation.

use std::collections::{BTreeMap, HashSet};

use aether_assets::AssetKind;
use aether_material::{
    compile_material_graph, MatCompileError, MatEdgeId, MatNode, MatNodeId, MatNodeKind, MatPinId,
    MatPinType, MaterialGraph,
};
use aether_scene::MeshRenderer;
use egui::{
    epaint::CubicBezierShape, Align2, Button, Color32, ComboBox, CornerRadius, DragValue, FontId,
    Pos2, Rect, RichText, ScrollArea, Sense, Shape, Stroke, StrokeKind, TextEdit,
};

use crate::state::EditorApp;
use crate::theme;

const NODE_WIDTH: f32 = 200.0;
const HEADER_HEIGHT: f32 = 23.0;
const PIN_ROW_HEIGHT: f32 = 18.0;
const NODE_PAD_BOTTOM: f32 = 7.0;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ShaderPreset {
    PlasmaEnergy,
    IridescentMetal,
    ProceduralChecker,
}

impl ShaderPreset {
    pub const ALL: [Self; 3] = [
        Self::PlasmaEnergy,
        Self::IridescentMetal,
        Self::ProceduralChecker,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::PlasmaEnergy => "Plasma Energy",
            Self::IridescentMetal => "Iridescent Metal",
            Self::ProceduralChecker => "Procedural Checker",
        }
    }

    pub fn default_path(self) -> &'static str {
        match self {
            Self::PlasmaEnergy => "materials/plasma_energy.matgraph.ron",
            Self::IridescentMetal => "materials/iridescent_metal.matgraph.ron",
            Self::ProceduralChecker => "materials/procedural_checker.matgraph.ron",
        }
    }

    pub fn build(self) -> MaterialGraph {
        match self {
            Self::PlasmaEnergy => MaterialGraph::preset_plasma_energy(),
            Self::IridescentMetal => MaterialGraph::preset_iridescent_metal(),
            Self::ProceduralChecker => MaterialGraph::preset_procedural_checker(),
        }
    }
}

/// Persistent UI and compilation state for the Shader Graph Editor tab.
pub struct ShaderGraphEditorState {
    pub graph: MaterialGraph,
    pub path: String,
    pub preset: ShaderPreset,
    pub pan: egui::Vec2,
    pub zoom: f32,
    pub needs_fit: bool,
    pub selected_node: Option<MatNodeId>,
    pub dragging_wire_from: Option<(MatNodeId, MatPinId)>,
    pub compiled_ok: Option<bool>,
    pub content_hash: Option<u64>,
    pub wgsl_preview: String,
    pub show_wgsl: bool,
    pub diagnostics: Vec<MatCompileError>,
    pub status_msg: String,
    pub search_add: String,
    pub dirty: bool,
}

impl Default for ShaderGraphEditorState {
    fn default() -> Self {
        let preset = ShaderPreset::PlasmaEnergy;
        let graph = preset.build();
        let mut st = Self {
            graph,
            path: preset.default_path().to_string(),
            preset,
            pan: egui::vec2(780.0, 220.0),
            zoom: 0.55,
            needs_fit: true,
            selected_node: None,
            dragging_wire_from: None,
            compiled_ok: None,
            content_hash: None,
            wgsl_preview: String::new(),
            show_wgsl: false,
            diagnostics: Vec::new(),
            status_msg: "Uncompiled".to_string(),
            search_add: String::new(),
            dirty: false,
        };
        st.recompile_local();
        st
    }
}

impl ShaderGraphEditorState {
    /// Compiles `self.graph` with `aether-material` and updates WGSL preview and diagnostics.
    pub fn recompile_local(&mut self) -> bool {
        match compile_material_graph(&self.graph) {
            Ok(compiled) => {
                self.compiled_ok = Some(true);
                self.content_hash = Some(compiled.content_hash);
                self.wgsl_preview = compiled.wgsl_eval_block;
                self.diagnostics.clear();
                self.status_msg = format!("naga OK · {:08X}", (compiled.content_hash >> 32) as u32);
                true
            }
            Err(errs) => {
                self.compiled_ok = Some(false);
                self.content_hash = None;
                self.status_msg = format!("{} error(s)", errs.len());
                self.diagnostics = errs;
                false
            }
        }
    }

    pub fn load_preset(&mut self, preset: ShaderPreset) {
        self.preset = preset;
        self.graph = preset.build();
        self.path = preset.default_path().to_string();
        self.selected_node = None;
        self.dragging_wire_from = None;
        self.dirty = false;
        self.needs_fit = true;
        self.recompile_local();
    }

    fn fit_to_rect(&mut self, rect: Rect) {
        if self.graph.nodes.is_empty() {
            self.pan = egui::vec2(0.0, 0.0);
            self.zoom = 1.0;
            self.needs_fit = false;
            return;
        }
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for n in &self.graph.nodes {
            min_x = min_x.min(n.position[0]);
            min_y = min_y.min(n.position[1]);
            max_x = max_x.max(n.position[0] + NODE_WIDTH);
            max_y = max_y.max(n.position[1] + node_height(n));
        }
        let gw = (max_x - min_x).max(120.0);
        let gh = (max_y - min_y).max(120.0);
        let zx = (rect.width() * 0.90) / gw;
        let zy = (rect.height() * 0.86) / gh;
        self.zoom = zx.min(zy).clamp(0.28, 1.15);
        let center_w = egui::vec2((min_x + max_x) * 0.5, (min_y + max_y) * 0.5);
        let rect_center_local = (rect.center() - rect.left_top()) / self.zoom;
        self.pan = rect_center_local - center_w;
        self.needs_fit = false;
    }
}

fn pin_color(pin_type: MatPinType) -> Color32 {
    match pin_type {
        MatPinType::Float => Color32::from_rgb(0x4A, 0xDE, 0x80),
        MatPinType::Vec2 => theme::ACCENT_CYAN,
        MatPinType::Vec3 => theme::ACCENT_GOLD,
        MatPinType::Vec4 => Color32::from_rgb(0xF4, 0x72, 0xB6),
        MatPinType::Texture2D => theme::ACCENT_VIOLET,
    }
}

fn category_color(category: &str) -> Color32 {
    match category {
        "Output" => Color32::from_rgb(0xBE, 0x12, 0x3C),
        "Input" => Color32::from_rgb(0x03, 0x69, 0xA1),
        "Constant" => Color32::from_rgb(0x15, 0x80, 0x3D),
        "Procedural" => Color32::from_rgb(0x6D, 0x28, 0xD9),
        "UV" => Color32::from_rgb(0xB4, 0x53, 0x09),
        "Math" => Color32::from_rgb(0x0F, 0x76, 0x6E),
        "Vector" => Color32::from_rgb(0x43, 0x38, 0xCA),
        _ => theme::BG_CARD_HOVER,
    }
}

fn has_inline_editor(kind: &MatNodeKind) -> bool {
    matches!(
        kind,
        MatNodeKind::ConstFloat(_)
            | MatNodeKind::ConstVec2(_)
            | MatNodeKind::ConstVec3(_)
            | MatNodeKind::ConstColor(_)
            | MatNodeKind::Fresnel { .. }
            | MatNodeKind::Checkerboard { .. }
            | MatNodeKind::Noise2D { .. }
            | MatNodeKind::Voronoi2D { .. }
            | MatNodeKind::UvTile { .. }
            | MatNodeKind::UvScroll { .. }
    )
}

fn node_height(node: &MatNode) -> f32 {
    let rows = node.inputs.len().max(node.outputs.len()).max(1);
    let extra = if has_inline_editor(&node.kind) { 24.0 } else { 0.0 };
    HEADER_HEIGHT + 5.0 + rows as f32 * PIN_ROW_HEIGHT + extra + NODE_PAD_BOTTOM
}

fn node_rect(node: &MatNode, origin: Pos2, pan: egui::Vec2, zoom: f32) -> Rect {
    let min = origin + (egui::vec2(node.position[0], node.position[1]) + pan) * zoom;
    let size = egui::vec2(NODE_WIDTH * zoom, node_height(node) * zoom);
    Rect::from_min_size(min, size)
}

fn pin_pos(node: &MatNode, is_output: bool, idx: usize, origin: Pos2, pan: egui::Vec2, zoom: f32) -> Pos2 {
    let rect = node_rect(node, origin, pan, zoom);
    let x = if is_output { rect.right() } else { rect.left() };
    let y = rect.top() + (HEADER_HEIGHT + 5.0 + (idx as f32 + 0.5) * PIN_ROW_HEIGHT) * zoom;
    Pos2::new(x, y)
}

fn find_pin_screen_pos(
    graph: &MaterialGraph,
    pin_id: MatPinId,
    origin: Pos2,
    pan: egui::Vec2,
    zoom: f32,
) -> Option<(Pos2, MatPinType, MatNodeId, bool)> {
    for node in &graph.nodes {
        if let Some((idx, pin)) = node.inputs.iter().enumerate().find(|(_, p)| p.id == pin_id) {
            return Some((
                pin_pos(node, false, idx, origin, pan, zoom),
                pin.pin_type,
                node.id,
                false,
            ));
        }
        if let Some((idx, pin)) = node.outputs.iter().enumerate().find(|(_, p)| p.id == pin_id) {
            return Some((
                pin_pos(node, true, idx, origin, pan, zoom),
                pin.pin_type,
                node.id,
                true,
            ));
        }
    }
    None
}

fn bezier_points(a: Pos2, b: Pos2) -> [Pos2; 4] {
    let dx = (b.x - a.x).abs().max(40.0) * 0.52;
    [a, Pos2::new(a.x + dx, a.y), Pos2::new(b.x - dx, b.y), b]
}

fn dist_to_bezier(p: Pos2, pts: [Pos2; 4]) -> f32 {
    let mut best = f32::MAX;
    let steps = 18;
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
        best = best.min((p - (prev + ab * t)).length());
        prev = cur;
    }
    best
}

/// Renders the Shader Graph Editor dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    let mut do_compile = false;
    let mut do_save = false;
    let mut do_fit = false;
    let mut apply_to_selected = false;
    let mut load_rel_path: Option<String> = None;
    let mut switch_preset: Option<ShaderPreset> = None;
    let mut add_node_kind: Option<MatNodeKind> = None;

    let matgraph_assets: Vec<String> = app
        .assets
        .entries_of_kind(AssetKind::MaterialGraph)
        .iter()
        .map(|e| e.rel_path.clone())
        .collect();

    theme::header_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(format!("◈ {}", app.shader_graph_editor.graph.name))
                    .strong()
                    .color(theme::TEXT_PRIMARY)
                    .size(12.0),
            );
            if app.shader_graph_editor.dirty {
                ui.label(RichText::new("●").color(theme::ACCENT_AMBER));
            }
            ui.separator();

            // Preset dropdown
            ComboBox::from_id_salt("shader_preset_combo")
                .width(134.0)
                .selected_text(app.shader_graph_editor.preset.label())
                .show_ui(ui, |ui| {
                    for preset in ShaderPreset::ALL {
                        if ui
                            .selectable_label(app.shader_graph_editor.preset == preset, preset.label())
                            .clicked()
                        {
                            switch_preset = Some(preset);
                        }
                    }
                });

            // Searchable + Add Node palette
            ui.menu_button(
                RichText::new("+ Add Node").color(theme::ACCENT_CYAN).strong(),
                |ui| {
                    ui.add(
                        TextEdit::singleline(&mut app.shader_graph_editor.search_add)
                            .hint_text("Search 34 nodes...")
                            .desired_width(190.0),
                    );
                    let filter = app.shader_graph_editor.search_add.trim().to_ascii_lowercase();
                    let mut grouped: BTreeMap<&'static str, Vec<MatNodeKind>> = BTreeMap::new();
                    for kind in MatNodeKind::catalog() {
                        if filter.is_empty()
                            || kind.title().to_ascii_lowercase().contains(&filter)
                            || kind.category().to_ascii_lowercase().contains(&filter)
                        {
                            grouped.entry(kind.category()).or_default().push(kind);
                        }
                    }
                    ScrollArea::vertical().max_height(300.0).show(ui, |ui| {
                        for (cat, kinds) in grouped {
                            ui.label(
                                RichText::new(cat)
                                    .color(category_color(cat))
                                    .strong()
                                    .size(10.5),
                            );
                            for kind in kinds {
                                if ui.button(kind.title()).clicked() {
                                    add_node_kind = Some(kind);
                                    ui.close();
                                }
                            }
                            ui.separator();
                        }
                    });
                },
            );

            // Compile & Apply
            if ui
                .add(
                    Button::new(
                        RichText::new("⚙ Compile & Apply")
                            .color(theme::ACCENT_GREEN)
                            .strong(),
                    )
                    .fill(theme::ACCENT_GREEN_DIM)
                    .stroke(Stroke::new(1.0, theme::ACCENT_GREEN)),
                )
                .clicked()
            {
                do_compile = true;
            }

            if ui
                .add_enabled(
                    app.selected_entity
                        .is_some_and(|e| app.scene.world.get::<&MeshRenderer>(e).is_ok()),
                    Button::new("Assign Selected"),
                )
                .on_hover_text("Compile and bind this MaterialGraph to the selected MeshRenderer")
                .clicked()
            {
                apply_to_selected = true;
            }

            if ui.button("Save .matgraph.ron").clicked() {
                do_save = true;
            }

            ui.menu_button("Load", |ui| {
                if matgraph_assets.is_empty() {
                    ui.label(RichText::new("No .matgraph.ron files indexed").color(theme::TEXT_DIM));
                }
                for rel in &matgraph_assets {
                    if ui.button(rel).clicked() {
                        load_rel_path = Some(rel.clone());
                        ui.close();
                    }
                }
            });

            if ui.button("Fit View").clicked() {
                do_fit = true;
            }

            let wgsl_btn = Button::new(
                RichText::new("WGSL").color(if app.shader_graph_editor.show_wgsl {
                    theme::ACCENT_CYAN
                } else {
                    theme::TEXT_MUTED
                }),
            )
            .fill(if app.shader_graph_editor.show_wgsl {
                theme::ACCENT_CYAN_DIM
            } else {
                theme::BG_CARD
            });
            if ui.add(wgsl_btn).clicked() {
                app.shader_graph_editor.show_wgsl = !app.shader_graph_editor.show_wgsl;
            }

            // Right-aligned naga validation pill
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let (col, text) = match app.shader_graph_editor.compiled_ok {
                    Some(true) => (theme::ACCENT_GREEN, app.shader_graph_editor.status_msg.clone()),
                    Some(false) => (theme::ACCENT_RED, app.shader_graph_editor.status_msg.clone()),
                    None => (theme::TEXT_MUTED, "Uncompiled".to_string()),
                };
                theme::badge(ui, &text, col);
            });
        });
    });

    if let Some(preset) = switch_preset {
        app.shader_graph_editor.load_preset(preset);
        app.queue_current_material_graph();
    }
    if let Some(rel) = load_rel_path {
        app.open_material_graph(&rel);
    }
    if do_compile {
        app.compile_and_apply_material_graph();
    }
    if apply_to_selected {
        let key = app.shader_graph_editor.path.clone();
        if app.compile_and_apply_material_graph() {
            if let Some(e) = app.selected_entity {
                let assigned = if let Ok(mut mr) = app.scene.world.get::<&mut MeshRenderer>(e) {
                    mr.material.shader_graph = Some(key.clone());
                    true
                } else {
                    false
                };
                if assigned {
                    app.set_toast(format!("Assigned {key}"));
                }
            }
        }
    }
    if do_save {
        app.save_material_graph();
    }

    // Main canvas + optional WGSL preview drawer + optional diagnostics footer
    let diag_h = if app.shader_graph_editor.diagnostics.is_empty() {
        0.0
    } else {
        48.0
    };
    let wgsl_w = if app.shader_graph_editor.show_wgsl {
        (ui.available_width() * 0.34).clamp(240.0, 440.0)
    } else {
        0.0
    };
    let canvas_w = (ui.available_width() - if wgsl_w > 0.0 { wgsl_w + 8.0 } else { 0.0 }).max(120.0);
    let canvas_h = (ui.available_height() - diag_h).max(120.0);

    let mut error_nodes: HashSet<MatNodeId> = HashSet::new();
    for err in &app.shader_graph_editor.diagnostics {
        if let Some(nid) = err.node {
            error_nodes.insert(nid);
        }
    }

    ui.horizontal_top(|ui| {
        let (canvas_rect, canvas_resp) =
            ui.allocate_exact_size(egui::vec2(canvas_w, canvas_h), Sense::click_and_drag());

        if do_fit || app.shader_graph_editor.needs_fit {
            app.shader_graph_editor.fit_to_rect(canvas_rect);
        }

        if let Some(kind) = add_node_kind {
            let center_w = (canvas_rect.center() - canvas_rect.left_top())
                / app.shader_graph_editor.zoom
                - app.shader_graph_editor.pan;
            let nid = app
                .shader_graph_editor
                .graph
                .add_node(kind, [center_w.x - NODE_WIDTH * 0.5, center_w.y - 30.0]);
            app.shader_graph_editor.selected_node = Some(nid);
            app.shader_graph_editor.dirty = true;
        }

        // Pan & zoom controls
        if canvas_resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.01 {
                let factor = (1.0 + scroll * 0.002).clamp(0.84, 1.18);
                let old_zoom = app.shader_graph_editor.zoom;
                let new_zoom = (old_zoom * factor).clamp(0.24, 1.8);
                if let Some(ptr) = ui.input(|i| i.pointer.hover_pos()) {
                    let local = ptr - canvas_rect.left_top();
                    let world_before = local / old_zoom - app.shader_graph_editor.pan;
                    app.shader_graph_editor.pan = local / new_zoom - world_before;
                }
                app.shader_graph_editor.zoom = new_zoom;
            }
        }
        if canvas_resp.dragged_by(egui::PointerButton::Middle)
            || (canvas_resp.dragged_by(egui::PointerButton::Primary)
                && app.shader_graph_editor.dragging_wire_from.is_none())
        {
            app.shader_graph_editor.pan += canvas_resp.drag_delta() / app.shader_graph_editor.zoom;
        }

        let origin = canvas_rect.left_top();
        let zoom = app.shader_graph_editor.zoom;
        let pan = app.shader_graph_editor.pan;
        let painter = ui.painter().with_clip_rect(canvas_rect);

        // Background + grid
        painter.rect_filled(canvas_rect, CornerRadius::ZERO, Color32::from_rgb(0x0C, 0x10, 0x17));
        let minor = 28.0 * zoom;
        let major = 140.0 * zoom;
        if minor >= 7.0 {
            let ox = (pan.x * zoom).rem_euclid(minor);
            let oy = (pan.y * zoom).rem_euclid(minor);
            let mut x = canvas_rect.left() + ox;
            while x < canvas_rect.right() {
                painter.line_segment(
                    [Pos2::new(x, canvas_rect.top()), Pos2::new(x, canvas_rect.bottom())],
                    Stroke::new(1.0, Color32::from_rgb(0x15, 0x1A, 0x24)),
                );
                x += minor;
            }
            let mut y = canvas_rect.top() + oy;
            while y < canvas_rect.bottom() {
                painter.line_segment(
                    [Pos2::new(canvas_rect.left(), y), Pos2::new(canvas_rect.right(), y)],
                    Stroke::new(1.0, Color32::from_rgb(0x15, 0x1A, 0x24)),
                );
                y += minor;
            }
        }
        if major >= 20.0 {
            let ox = (pan.x * zoom).rem_euclid(major);
            let oy = (pan.y * zoom).rem_euclid(major);
            let mut x = canvas_rect.left() + ox;
            while x < canvas_rect.right() {
                painter.line_segment(
                    [Pos2::new(x, canvas_rect.top()), Pos2::new(x, canvas_rect.bottom())],
                    Stroke::new(1.0, Color32::from_rgb(0x21, 0x29, 0x38)),
                );
                x += major;
            }
            let mut y = canvas_rect.top() + oy;
            while y < canvas_rect.bottom() {
                painter.line_segment(
                    [Pos2::new(canvas_rect.left(), y), Pos2::new(canvas_rect.right(), y)],
                    Stroke::new(1.0, Color32::from_rgb(0x21, 0x29, 0x38)),
                );
                y += major;
            }
        }

        // Cubic Bézier wires + right-click disconnect
        let pointer_pos = ui.input(|i| i.pointer.hover_pos());
        let right_clicked = ui.input(|i| i.pointer.secondary_clicked());
        let mut disconnect_edge: Option<MatEdgeId> = None;

        for edge in &app.shader_graph_editor.graph.edges {
            if let (Some((a, ptype, _, _)), Some((b, _, _, _))) = (
                find_pin_screen_pos(&app.shader_graph_editor.graph, edge.from_pin, origin, pan, zoom),
                find_pin_screen_pos(&app.shader_graph_editor.graph, edge.to_pin, origin, pan, zoom),
            ) {
                let pts = bezier_points(a, b);
                let hovered = pointer_pos
                    .is_some_and(|p| canvas_rect.contains(p) && dist_to_bezier(p, pts) < 7.0);
                if hovered && right_clicked {
                    disconnect_edge = Some(edge.id);
                }
                let col = if hovered { theme::ACCENT_RED } else { pin_color(ptype) };
                painter.add(Shape::CubicBezier(CubicBezierShape::from_points_stroke(
                    pts,
                    false,
                    Color32::TRANSPARENT,
                    Stroke::new(2.2 * zoom.clamp(0.7, 1.3), col),
                )));
            }
        }
        if let Some(eid) = disconnect_edge {
            app.shader_graph_editor.graph.disconnect(eid);
            app.shader_graph_editor.dirty = true;
        }

        // Draw nodes
        let mut remove_node: Option<MatNodeId> = None;
        let mut wire_start: Option<(MatNodeId, MatPinId)> = None;
        let mut wire_drop: Option<(MatNodeId, MatPinId)> = None;
        let pointer_released = ui.input(|i| i.pointer.primary_released());
        let nodes_snapshot: Vec<MatNode> = app.shader_graph_editor.graph.nodes.clone();

        for node in &nodes_snapshot {
            let nr = node_rect(node, origin, pan, zoom);
            if !canvas_rect.intersects(nr.expand(30.0)) {
                continue;
            }
            let is_selected = app.shader_graph_editor.selected_node == Some(node.id);
            let has_err = error_nodes.contains(&node.id);
            let head_rect =
                Rect::from_min_size(nr.left_top(), egui::vec2(nr.width(), HEADER_HEIGHT * zoom));
            let header_col = category_color(node.kind.category());

            painter.rect_filled(
                nr.translate(egui::vec2(2.0, 2.5)),
                CornerRadius::same(6),
                Color32::from_black_alpha(95),
            );
            painter.rect_filled(
                nr,
                CornerRadius::same(5),
                Color32::from_rgba_unmultiplied(0x18, 0x1E, 0x2A, 0xF2),
            );
            painter.rect_filled(
                head_rect,
                CornerRadius {
                    nw: 5,
                    ne: 5,
                    sw: 0,
                    se: 0,
                },
                header_col,
            );
            let border_col = if has_err {
                theme::ACCENT_RED
            } else if is_selected {
                theme::ACCENT_CYAN
            } else {
                theme::BORDER_STRONG
            };
            painter.rect_stroke(
                nr,
                CornerRadius::same(5),
                Stroke::new(if is_selected || has_err { 2.0 } else { 1.0 }, border_col),
                StrokeKind::Inside,
            );

            let title_font = (11.0 * zoom).clamp(6.5, 14.0);
            painter.text(
                Pos2::new(head_rect.left() + 7.0 * zoom, head_rect.center().y),
                Align2::LEFT_CENTER,
                node.kind.title(),
                FontId::proportional(title_font),
                Color32::WHITE,
            );

            let head_resp = ui.interact(
                head_rect,
                ui.scope_id().with(("mg_head", node.id.0)),
                Sense::click_and_drag(),
            );
            if head_resp.clicked() || head_resp.drag_started() {
                app.shader_graph_editor.selected_node = Some(node.id);
            }
            if head_resp.dragged_by(egui::PointerButton::Primary) {
                let delta = head_resp.drag_delta() / zoom;
                if let Some(n) = app.shader_graph_editor.graph.find_node_mut(node.id) {
                    n.position[0] += delta.x;
                    n.position[1] += delta.y;
                    app.shader_graph_editor.dirty = true;
                }
            }
            head_resp.context_menu(|ui| {
                let is_out = matches!(node.kind, MatNodeKind::PbrOutput);
                if ui
                    .add_enabled(
                        !is_out,
                        Button::new(RichText::new("Delete Node").color(theme::ACCENT_RED)),
                    )
                    .clicked()
                {
                    remove_node = Some(node.id);
                    ui.close();
                }
            });

            // Pins
            let pin_r = (4.6 * zoom).clamp(2.5, 7.5);
            let font_sz = (9.5 * zoom).clamp(6.0, 13.0);

            for (idx, pin) in node.inputs.iter().enumerate() {
                let p = pin_pos(node, false, idx, origin, pan, zoom);
                let col = pin_color(pin.pin_type);
                let hit = Rect::from_center_size(p, egui::vec2(15.0 * zoom, 15.0 * zoom).max(egui::vec2(8.0, 8.0)));
                let resp = ui.interact(hit, ui.scope_id().with(("mg_in", pin.id.0)), Sense::click_and_drag());
                painter.circle_filled(p, pin_r, if resp.hovered() { Color32::WHITE } else { col });
                painter.circle_stroke(p, pin_r, Stroke::new(0.8, Color32::BLACK));
                if zoom >= 0.35 {
                    painter.text(
                        Pos2::new(p.x + 8.0 * zoom, p.y),
                        Align2::LEFT_CENTER,
                        &pin.name,
                        FontId::proportional(font_sz),
                        theme::TEXT_PRIMARY,
                    );
                }
                if resp.drag_started_by(egui::PointerButton::Primary) {
                    wire_start = Some((node.id, pin.id));
                }
                if pointer_released && resp.hovered() && app.shader_graph_editor.dragging_wire_from.is_some() {
                    wire_drop = Some((node.id, pin.id));
                }
            }

            for (idx, pin) in node.outputs.iter().enumerate() {
                let p = pin_pos(node, true, idx, origin, pan, zoom);
                let col = pin_color(pin.pin_type);
                let hit = Rect::from_center_size(p, egui::vec2(15.0 * zoom, 15.0 * zoom).max(egui::vec2(8.0, 8.0)));
                let resp = ui.interact(hit, ui.scope_id().with(("mg_out", pin.id.0)), Sense::click_and_drag());
                painter.circle_filled(p, pin_r, if resp.hovered() { Color32::WHITE } else { col });
                painter.circle_stroke(p, pin_r, Stroke::new(0.8, Color32::BLACK));
                if zoom >= 0.35 {
                    painter.text(
                        Pos2::new(p.x - 8.0 * zoom, p.y),
                        Align2::RIGHT_CENTER,
                        &pin.name,
                        FontId::proportional(font_sz),
                        theme::TEXT_PRIMARY,
                    );
                }
                if resp.drag_started_by(egui::PointerButton::Primary) {
                    wire_start = Some((node.id, pin.id));
                }
                if pointer_released && resp.hovered() && app.shader_graph_editor.dragging_wire_from.is_some() {
                    wire_drop = Some((node.id, pin.id));
                }
            }

            // Inline editors when zoomed in enough
            if has_inline_editor(&node.kind) && zoom >= 0.48 {
                let rows = node.inputs.len().max(node.outputs.len()).max(1);
                let top = nr.top() + (HEADER_HEIGHT + 5.0 + rows as f32 * PIN_ROW_HEIGHT) * zoom;
                let ed_rect = Rect::from_min_size(
                    Pos2::new(nr.left() + 7.0 * zoom, top),
                    egui::vec2((nr.width() - 14.0 * zoom).max(20.0), (19.0 * zoom).max(12.0)),
                );
                ui.scope_builder(egui::UiBuilder::new().max_rect(ed_rect), |ui| {
                    if let Some(n) = app.shader_graph_editor.graph.find_node_mut(node.id) {
                        let changed = match &mut n.kind {
                            MatNodeKind::ConstFloat(v) => {
                                ui.add(DragValue::new(v).speed(0.02).fixed_decimals(2)).changed()
                            }
                            MatNodeKind::ConstVec2(v) => {
                                let mut c = false;
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 2.0;
                                    c |= ui.add(DragValue::new(&mut v.x).speed(0.05).fixed_decimals(2)).changed();
                                    c |= ui.add(DragValue::new(&mut v.y).speed(0.05).fixed_decimals(2)).changed();
                                });
                                c
                            }
                            MatNodeKind::ConstVec3(v) => {
                                let mut c = false;
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 2.0;
                                    c |= ui.add(DragValue::new(&mut v.x).speed(0.05).fixed_decimals(2)).changed();
                                    c |= ui.add(DragValue::new(&mut v.y).speed(0.05).fixed_decimals(2)).changed();
                                    c |= ui.add(DragValue::new(&mut v.z).speed(0.05).fixed_decimals(2)).changed();
                                });
                                c
                            }
                            MatNodeKind::ConstColor(rgba) => {
                                ui.color_edit_button_rgba_unmultiplied(rgba).changed()
                            }
                            MatNodeKind::Fresnel { power } => ui
                                .add(DragValue::new(power).speed(0.05).range(0.05..=16.0).prefix("pow "))
                                .changed(),
                            MatNodeKind::Checkerboard { scale }
                            | MatNodeKind::Noise2D { scale }
                            | MatNodeKind::Voronoi2D { scale } => ui
                                .add(DragValue::new(scale).speed(0.1).range(0.1..=64.0).prefix("scale "))
                                .changed(),
                            MatNodeKind::UvTile { scale } => {
                                let mut c = false;
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 2.0;
                                    c |= ui.add(DragValue::new(&mut scale.x).speed(0.05).prefix("x ")).changed();
                                    c |= ui.add(DragValue::new(&mut scale.y).speed(0.05).prefix("y ")).changed();
                                });
                                c
                            }
                            MatNodeKind::UvScroll { speed } => {
                                let mut c = false;
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 2.0;
                                    c |= ui.add(DragValue::new(&mut speed.x).speed(0.02).prefix("u ")).changed();
                                    c |= ui.add(DragValue::new(&mut speed.y).speed(0.02).prefix("v ")).changed();
                                });
                                c
                            }
                            _ => false,
                        };
                        if changed {
                            app.shader_graph_editor.dirty = true;
                        }
                    }
                });
            } else if zoom < 0.48 {
                // Compact color swatch preview on ConstColor nodes even when zoomed far out
                if let MatNodeKind::ConstColor(rgba) = node.kind {
                    let sw = Rect::from_min_size(
                        Pos2::new(head_rect.right() - 16.0 * zoom - 4.0, head_rect.center().y - 5.0 * zoom),
                        egui::vec2(12.0 * zoom, 10.0 * zoom).max(egui::vec2(5.0, 5.0)),
                    );
                    painter.rect_filled(
                        sw,
                        CornerRadius::same(2),
                        Color32::from_rgba_unmultiplied(
                            (rgba[0].clamp(0.0, 1.0) * 255.0) as u8,
                            (rgba[1].clamp(0.0, 1.0) * 255.0) as u8,
                            (rgba[2].clamp(0.0, 1.0) * 255.0) as u8,
                            255,
                        ),
                    );
                }
            }
        }

        // Remove node
        if let Some(nid) = remove_node {
            app.shader_graph_editor.graph.remove_node(nid);
            if app.shader_graph_editor.selected_node == Some(nid) {
                app.shader_graph_editor.selected_node = None;
            }
            app.shader_graph_editor.dirty = true;
        }

        // Active drag wire preview & commit
        if let Some(start) = wire_start {
            app.shader_graph_editor.dragging_wire_from = Some(start);
        }
        if let Some((from_node, from_pin)) = app.shader_graph_editor.dragging_wire_from {
            if let Some((start_pos, ptype, _, from_is_out)) =
                find_pin_screen_pos(&app.shader_graph_editor.graph, from_pin, origin, pan, zoom)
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
                            app.shader_graph_editor
                                .graph
                                .connect(from_node, from_pin, to_node, to_pin)
                        } else {
                            app.shader_graph_editor
                                .graph
                                .connect(to_node, to_pin, from_node, from_pin)
                        };
                        match res {
                            Ok(_) => app.shader_graph_editor.dirty = true,
                            Err(e) => app.console.warn("shader_graph", format!("Wire rejected: {e}")),
                        }
                    }
                    app.shader_graph_editor.dragging_wire_from = None;
                } else if pointer_released {
                    app.shader_graph_editor.dragging_wire_from = None;
                }
            } else {
                app.shader_graph_editor.dragging_wire_from = None;
            }
        }

        // Bottom-left pin type legend
        if canvas_rect.width() > 360.0 && canvas_rect.height() > 140.0 {
            let legend = [
                ("Float", MatPinType::Float),
                ("Vec2", MatPinType::Vec2),
                ("Vec3", MatPinType::Vec3),
                ("Vec4", MatPinType::Vec4),
                ("Tex2D", MatPinType::Texture2D),
            ];
            let mut lx = canvas_rect.left() + 10.0;
            let ly = canvas_rect.bottom() - 14.0;
            for (lbl, ptype) in legend {
                let c = pin_color(ptype);
                painter.circle_filled(Pos2::new(lx + 4.0, ly), 3.5, c);
                let g = painter.layout_no_wrap(lbl.to_string(), FontId::proportional(9.5), theme::TEXT_MUTED);
                let w = g.size().x;
                painter.galley(Pos2::new(lx + 11.0, ly - g.size().y * 0.5), g, theme::TEXT_MUTED);
                lx += w + 20.0;
            }
        }

        // Collapsible Generated WGSL Preview drawer
        if wgsl_w > 0.0 {
            egui::Frame::NONE
                .fill(theme::BG_BASE)
                .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
                .inner_margin(egui::Margin::same(6))
                .show(ui, |ui| {
                    ui.set_width(wgsl_w);
                    ui.set_height(canvas_h - 12.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Generated WGSL (eval_material_graph)")
                                .strong()
                                .size(11.0)
                                .color(theme::ACCENT_CYAN),
                        );
                    });
                    ui.separator();
                    ScrollArea::both()
                        .id_salt("matgraph_wgsl_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            let mut text = app.shader_graph_editor.wgsl_preview.as_str();
                            ui.add(
                                TextEdit::multiline(&mut text)
                                    .font(egui::TextStyle::Monospace)
                                    .desired_width(f32::INFINITY)
                                    .interactive(false),
                            );
                        });
                });
        }
    });

    // Diagnostics footer
    if !app.shader_graph_editor.diagnostics.is_empty() {
        egui::Frame::NONE
            .fill(Color32::from_rgb(0x2D, 0x12, 0x16))
            .stroke(Stroke::new(1.0, theme::ACCENT_RED))
            .inner_margin(egui::Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ScrollArea::vertical().max_height(40.0).show(ui, |ui| {
                    for d in &app.shader_graph_editor.diagnostics {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_shader_graph_editor_compiles_plasma_preset_cleanly() {
        let state = ShaderGraphEditorState::default();
        assert_eq!(state.preset, ShaderPreset::PlasmaEnergy);
        assert_eq!(state.compiled_ok, Some(true));
        assert!(state.diagnostics.is_empty());
        assert!(state.wgsl_preview.contains("fn eval_material_graph("));
        assert!(state.content_hash.is_some());
    }

    #[test]
    fn all_shader_presets_compile_cleanly() {
        let mut state = ShaderGraphEditorState::default();
        for preset in ShaderPreset::ALL {
            state.load_preset(preset);
            assert_eq!(state.compiled_ok, Some(true), "preset {:?} failed", preset);
            assert!(state.diagnostics.is_empty());
        }
    }
}
