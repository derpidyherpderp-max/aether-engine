//! Retained UI Canvas Designer panel: widget hierarchy, Godot-style 3x3 anchor preset grid,
//! flex container inspector, widget property editing, and interactive miniature HUD preview.

use std::path::Path;

use aether_ui::{
    build_ui_draw_list, compute_layout, AlignItems, AnchorPreset, FlexDirection, JustifyContent,
    TextAlign, UiDocument, UiDrawList, UiInteractionState, UiNodeId, UiStyle, UiWidget,
};
use egui::{
    Align2, Button, Color32, ComboBox, CornerRadius, DragValue, FontId, Pos2, Rect, RichText,
    ScrollArea, Sense, Slider, Stroke, StrokeKind, TextEdit,
};

use crate::state::EditorApp;
use crate::theme;

/// Widget templates offered by the `+ Add Widget` menu.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum UiAddWidgetKind {
    #[default]
    Panel,
    Label,
    Button,
    ProgressBar,
    Slider,
    CheckBox,
    Image,
    Spacer,
}

impl UiAddWidgetKind {
    const ALL: [Self; 8] = [
        Self::Panel,
        Self::Label,
        Self::Button,
        Self::ProgressBar,
        Self::Slider,
        Self::CheckBox,
        Self::Image,
        Self::Spacer,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Panel => "Panel",
            Self::Label => "Label",
            Self::Button => "Button",
            Self::ProgressBar => "ProgressBar",
            Self::Slider => "Slider",
            Self::CheckBox => "CheckBox",
            Self::Image => "Image",
            Self::Spacer => "Spacer",
        }
    }

    fn default_style_and_widget(self) -> (UiStyle, UiWidget) {
        match self {
            Self::Panel => {
                let mut s = UiStyle {
                    bg_color: [0.08, 0.12, 0.18, 0.85],
                    border_color: [0.22, 0.62, 0.82, 0.55],
                    border_width: 1.0,
                    corner_radius: 6.0,
                    padding: [8.0; 4],
                    gap: 4.0,
                    flex_direction: FlexDirection::Column,
                    ..UiStyle::default()
                };
                s.apply_anchor_preset(AnchorPreset::Center, 180.0, 90.0, [0.0, 0.0]);
                (s, UiWidget::Panel)
            }
            Self::Label => {
                let mut s = UiStyle::default();
                s.apply_anchor_preset(AnchorPreset::TopLeft, 160.0, 20.0, [12.0, 12.0]);
                (
                    s,
                    UiWidget::Label {
                        text: "New Label".to_string(),
                        color: [0.92, 0.96, 1.0, 1.0],
                        font_scale: 1.0,
                        align: TextAlign::Left,
                    },
                )
            }
            Self::Button => {
                let mut s = UiStyle {
                    bg_color: [0.12, 0.22, 0.34, 0.94],
                    border_color: [0.24, 0.72, 0.96, 0.65],
                    border_width: 1.0,
                    corner_radius: 5.0,
                    ..UiStyle::default()
                };
                s.apply_anchor_preset(AnchorPreset::Center, 140.0, 34.0, [0.0, 0.0]);
                (
                    s,
                    UiWidget::Button {
                        text: "Action".to_string(),
                        text_color: [0.94, 0.97, 1.0, 1.0],
                        font_scale: 1.0,
                        signal: "ui_clicked".to_string(),
                        hover_color: [0.18, 0.31, 0.46, 0.98],
                        pressed_color: [0.14, 0.56, 0.78, 0.98],
                    },
                )
            }
            Self::ProgressBar => {
                let mut s = UiStyle {
                    border_color: [0.22, 0.82, 0.56, 0.55],
                    border_width: 1.0,
                    corner_radius: 4.0,
                    ..UiStyle::default()
                };
                s.apply_anchor_preset(AnchorPreset::TopLeft, 180.0, 20.0, [12.0, 40.0]);
                (
                    s,
                    UiWidget::ProgressBar {
                        value: 65.0,
                        min: 0.0,
                        max: 100.0,
                        fill_color: [0.16, 0.80, 0.52, 0.96],
                        track_color: [0.10, 0.16, 0.22, 0.90],
                        label: "65%".to_string(),
                    },
                )
            }
            Self::Slider => {
                let mut s = UiStyle::default();
                s.apply_anchor_preset(AnchorPreset::TopLeft, 180.0, 22.0, [12.0, 68.0]);
                (
                    s,
                    UiWidget::Slider {
                        value: 0.5,
                        min: 0.0,
                        max: 1.0,
                        fill_color: [0.22, 0.74, 0.97, 0.96],
                        handle_color: [0.94, 0.97, 1.0, 1.0],
                        signal: "slider_changed".to_string(),
                    },
                )
            }
            Self::CheckBox => {
                let mut s = UiStyle::default();
                s.apply_anchor_preset(AnchorPreset::TopLeft, 150.0, 22.0, [12.0, 96.0]);
                (
                    s,
                    UiWidget::CheckBox {
                        checked: true,
                        label: "Enabled".to_string(),
                        check_color: [0.22, 0.78, 0.48, 1.0],
                        text_color: [0.92, 0.96, 1.0, 1.0],
                        signal: "checkbox_toggled".to_string(),
                    },
                )
            }
            Self::Image => {
                let mut s = UiStyle {
                    corner_radius: 4.0,
                    ..UiStyle::default()
                };
                s.apply_anchor_preset(AnchorPreset::Center, 64.0, 64.0, [0.0, 0.0]);
                (
                    s,
                    UiWidget::Image {
                        color: [0.32, 0.76, 0.96, 0.90],
                        uv_rect: [0.0, 0.0, 1.0, 1.0],
                    },
                )
            }
            Self::Spacer => (
                UiStyle::default(),
                UiWidget::Spacer { flex_grow: 1.0 },
            ),
        }
    }
}

/// Complete editor state for the Retained UI Canvas Designer.
pub struct UiEditorState {
    pub doc: UiDocument,
    pub path: String,
    pub selected_node: Option<UiNodeId>,
    pub interaction: UiInteractionState,
    pub preview_size: [f32; 2],
    pub add_widget_kind: UiAddWidgetKind,
    pub dirty: bool,
    pub status_msg: String,
}

impl Default for UiEditorState {
    fn default() -> Self {
        let doc = UiDocument::preset_hud_showcase();
        let selected_node = doc
            .find_by_name("VitalsPanel")
            .map(|n| n.id)
            .or(Some(doc.root));
        Self {
            doc,
            path: "ui/hud_showcase.ui.ron".to_string(),
            selected_node,
            interaction: UiInteractionState::default(),
            preview_size: [1280.0, 720.0],
            add_widget_kind: UiAddWidgetKind::Label,
            dirty: false,
            status_msg: "HUD Showcase preset ready".to_string(),
        }
    }
}

/// Live world/AI/nav telemetry injected into HUD showcase labels when building GPU draw lists.
#[derive(Copy, Clone, Debug)]
pub struct LiveHudStats<'a> {
    pub wp_loaded: usize,
    pub wp_loading: usize,
    pub ai_state: &'a str,
    pub bt_status: &'a str,
    pub nav_polys: usize,
}

impl UiEditorState {
    /// Loads a `.ui.ron` document from disk if valid.
    pub fn load_ui_ron(&mut self, abs_path: &Path, rel_path: String) -> bool {
        if let Ok(doc) = UiDocument::load_ron(abs_path) {
            self.selected_node = doc
                .nodes
                .iter()
                .find(|n| n.id != doc.root)
                .map(|n| n.id)
                .or(Some(doc.root));
            self.doc = doc;
            self.path = rel_path;
            self.dirty = false;
            self.status_msg = format!("Loaded {}", self.path);
            true
        } else {
            false
        }
    }

    /// Resets the UI document to the canonical HUD Showcase preset.
    pub fn reset_hud(&mut self) {
        self.doc = UiDocument::preset_hud_showcase();
        self.selected_node = self
            .doc
            .find_by_name("VitalsPanel")
            .map(|n| n.id)
            .or(Some(self.doc.root));
        self.dirty = false;
        self.status_msg = "Reset to HUD Showcase preset".to_string();
    }

    /// Applies an [`AnchorPreset`] to the currently selected node while preserving its dimensions.
    pub fn apply_anchor_to_selected(&mut self, preset: AnchorPreset) -> bool {
        let Some(id) = self.selected_node else {
            return false;
        };
        let Some(node) = self.doc.find_node_mut(id) else {
            return false;
        };
        let w = if node.style.size[0] > 1.0 {
            node.style.size[0]
        } else {
            200.0
        };
        let h = if node.style.size[1] > 1.0 {
            node.style.size[1]
        } else {
            48.0
        };
        let margin = if preset == AnchorPreset::FullRect {
            [12.0, 12.0]
        } else {
            [20.0, 20.0]
        };
        node.style.apply_anchor_preset(preset, w, h, margin);
        self.dirty = true;
        self.status_msg = format!("Anchor -> {}", preset.label());
        true
    }

    /// Adds a child widget under the selected node (or root if selected node is a leaf).
    pub fn add_widget(&mut self, kind: UiAddWidgetKind) -> UiNodeId {
        let parent_id = self
            .selected_node
            .filter(|&id| {
                self.doc
                    .find_node(id)
                    .is_some_and(|n| matches!(n.widget, UiWidget::Panel))
            })
            .unwrap_or(self.doc.root);
        let (style, widget) = kind.default_style_and_widget();
        let name = format!("{}{}", kind.label(), self.doc.nodes.len());
        let id = self.doc.add_node(parent_id, name, style, widget);
        self.selected_node = Some(id);
        self.dirty = true;
        self.status_msg = format!("Added {}", kind.label());
        id
    }

    /// Deletes the currently selected non-root node and its descendants.
    pub fn delete_selected(&mut self) -> bool {
        let Some(id) = self.selected_node else {
            return false;
        };
        if self.doc.remove_node(id) {
            self.selected_node = Some(self.doc.root);
            self.dirty = true;
            self.status_msg = "Deleted UI node".to_string();
            true
        } else {
            false
        }
    }

    /// Builds a live GPU [`UiDrawList`] injecting World Partition, AI Guard, and NavMesh telemetry.
    pub fn build_live_draw_list(
        &self,
        viewport_w: f32,
        viewport_h: f32,
        hud: LiveHudStats<'_>,
    ) -> UiDrawList {
        let mut live_doc = self.doc.clone();
        // Keep strings <= 32 chars so they fit cleanly inside the 272px StatusPanel card.
        let wp_line = format!("CELLS: {} LOADED | {} PEND", hud.wp_loaded, hud.wp_loading);
        let ai_line = format!(
            "AI: {} [{}]",
            truncate_chars(&hud.ai_state.to_ascii_uppercase(), 11),
            truncate_chars(&hud.bt_status.to_ascii_uppercase(), 7)
        );
        let nav_line = format!("NAVMESH: {}P | STREAM: ON", hud.nav_polys);
        let _ = live_doc.set_label_text("PartitionStatus", wp_line);
        let _ = live_doc.set_label_text("AiStatus", ai_line);
        let _ = live_doc.set_label_text("NavStatus", nav_line);
        let layout = compute_layout(&live_doc, viewport_w.max(64.0), viewport_h.max(64.0));
        build_ui_draw_list(&live_doc, &layout, &self.interaction)
    }
}

fn truncate_chars(s: &str, max: usize) -> String {
    s.chars().take(max).collect()
}

fn widget_tag(widget: &UiWidget) -> &'static str {
    match widget {
        UiWidget::Panel => "PANEL",
        UiWidget::Label { .. } => "LBL",
        UiWidget::Button { .. } => "BTN",
        UiWidget::ProgressBar { .. } => "PROG",
        UiWidget::Slider { .. } => "SLD",
        UiWidget::CheckBox { .. } => "CHK",
        UiWidget::Image { .. } => "IMG",
        UiWidget::Spacer { .. } => "SPC",
    }
}

fn to_color32(c: [f32; 4]) -> Color32 {
    Color32::from_rgba_unmultiplied(
        (c[0] * 255.0).clamp(0.0, 255.0) as u8,
        (c[1] * 255.0).clamp(0.0, 255.0) as u8,
        (c[2] * 255.0).clamp(0.0, 255.0) as u8,
        (c[3] * 255.0).clamp(0.0, 255.0) as u8,
    )
}

/// Renders the Retained UI Designer dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    let mut save_requested = false;

    theme::header_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            theme::badge(ui, "UI", theme::ACCENT_TEAL);
            ui.label(
                RichText::new(&app.ui_editor.doc.name)
                    .strong()
                    .color(theme::TEXT_PRIMARY)
                    .size(12.0),
            );
            ComboBox::from_id_salt("ui_add_widget_combo")
                .width(92.0)
                .selected_text(app.ui_editor.add_widget_kind.label())
                .show_ui(ui, |ui| {
                    for k in UiAddWidgetKind::ALL {
                        ui.selectable_value(&mut app.ui_editor.add_widget_kind, k, k.label());
                    }
                });
            if ui.small_button("+ Add Widget").clicked() {
                let k = app.ui_editor.add_widget_kind;
                app.ui_editor.add_widget(k);
            }
            if ui
                .add_enabled(
                    app.ui_editor
                        .selected_node
                        .is_some_and(|id| id != app.ui_editor.doc.root),
                    Button::new(RichText::new("Delete").size(10.5)),
                )
                .clicked()
            {
                app.ui_editor.delete_selected();
            }
            ui.checkbox(&mut app.show_ui_overlay, "Show HUD in Viewport");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Reset HUD").clicked() {
                    app.ui_editor.reset_hud();
                }
                if ui
                    .add(
                        Button::new(RichText::new("Save .ui.ron").size(10.5).color(theme::ACCENT_CYAN))
                            .fill(theme::BG_CARD),
                    )
                    .clicked()
                {
                    save_requested = true;
                }
            });
        });
    });

    if save_requested {
        let rel = app.ui_editor.path.clone();
        let abs = app.assets.resolve_path(&rel);
        match app.ui_editor.doc.save_ron(&abs) {
            Ok(()) => {
                app.ui_editor.dirty = false;
                let _ = app.assets.scan();
                app.console.info("ui", format!("Saved '{rel}'"));
                app.set_toast(format!("Saved {rel}"));
            }
            Err(err) => app.console.error("ui", format!("UI save failed: {err}")),
        }
    }

    ui.add_space(4.0);
    let body_h = ui.available_height().max(180.0);
    let total_w = ui.available_width();
    let tree_w = (total_w * 0.22).clamp(155.0, 210.0);
    let insp_w = (total_w * 0.34).clamp(215.0, 275.0);
    let canvas_w = (total_w - tree_w - insp_w - 14.0).max(160.0);

    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;

        // Left: Widget Hierarchy Tree
        ui.allocate_ui_with_layout(
            egui::vec2(tree_w, body_h),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                theme::card_frame().show(ui, |ui| {
                    ui.set_width((tree_w - 18.0).max(120.0));
                    ui.set_min_height((body_h - 14.0).max(120.0));
                    ui.label(
                        RichText::new("Hierarchy")
                            .strong()
                            .size(11.0)
                            .color(theme::TEXT_PRIMARY),
                    );
                    ui.add_space(3.0);
                    let root = app.ui_editor.doc.root;
                    ScrollArea::vertical()
                        .id_salt("ui_tree_scroll")
                        .max_height((body_h - 46.0).max(80.0))
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            show_tree_node(&mut app.ui_editor, ui, root, 0);
                        });
                });
            },
        );

        // Center: Live Miniature Canvas Preview
        ui.allocate_ui_with_layout(
            egui::vec2(canvas_w, body_h),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                show_mini_canvas(&mut app.ui_editor, ui, canvas_w, body_h);
            },
        );

        // Right: Anchor Grid + Flex + Property Inspector
        ui.allocate_ui_with_layout(
            egui::vec2(insp_w, body_h),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ScrollArea::vertical()
                    .id_salt("ui_inspector_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        show_node_inspector(&mut app.ui_editor, ui);
                    });
            },
        );
    });
}

fn show_tree_node(state: &mut UiEditorState, ui: &mut egui::Ui, id: UiNodeId, depth: usize) {
    let Some(node) = state.doc.find_node(id) else {
        return;
    };
    let name = node.name.clone();
    let tag = widget_tag(&node.widget);
    let visible = node.style.visible;
    let children = node.children.clone();
    let selected = state.selected_node == Some(id);

    ui.vertical(|ui| {
        ui.horizontal(|ui| {
            ui.add_space(depth as f32 * 8.0);
            let eye = if visible { "●" } else { "○" };
            if ui
                .add(
                    Button::new(
                        RichText::new(eye)
                            .size(9.5)
                            .color(if visible { theme::ACCENT_GREEN } else { theme::TEXT_DIM }),
                    )
                    .frame(false),
                )
                .clicked()
            {
                if let Some(n) = state.doc.find_node_mut(id) {
                    n.style.visible = !n.style.visible;
                    state.dirty = true;
                }
            }
            let label = RichText::new(format!("[{tag}] {name}"))
                .size(9.8)
                .color(if selected {
                    Color32::WHITE
                } else {
                    theme::TEXT_MUTED
                });
            if ui.selectable_label(selected, label).clicked() {
                state.selected_node = Some(id);
            }
        });

        for cid in children {
            show_tree_node(state, ui, cid, depth + 1);
        }
    });
}

fn show_mini_canvas(state: &mut UiEditorState, ui: &mut egui::Ui, width: f32, height: f32) {
    let [ref_w, ref_h] = state.preview_size;
    let layout = compute_layout(&state.doc, ref_w, ref_h);
    let draw_list = build_ui_draw_list(&state.doc, &layout, &state.interaction);

    theme::card_frame().show(ui, |ui| {
        ui.set_width((width - 16.0).max(120.0));
        ui.set_min_height((height - 14.0).max(120.0));
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Live Canvas Preview")
                    .strong()
                    .size(11.0)
                    .color(theme::TEXT_PRIMARY),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{} quads · {:.0}×{:.0}", draw_list.quads.len(), ref_w, ref_h))
                        .monospace()
                        .size(9.5)
                        .color(theme::TEXT_DIM),
                );
            });
        });
        ui.add_space(4.0);

        let avail_w = (ui.available_width() - 4.0).max(100.0);
        let avail_h = (ui.available_height() - 10.0).max(90.0);
        let aspect = ref_w / ref_h.max(1.0);
        let (pw, ph) = if avail_w / avail_h > aspect {
            (avail_h * aspect, avail_h)
        } else {
            (avail_w, avail_w / aspect)
        };
        let (rect, response) = ui.allocate_exact_size(egui::vec2(pw, ph), Sense::click());
        let painter = ui.painter().with_clip_rect(rect);

        // Dark viewport preview background
        painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(0x0E, 0x13, 0x1C));
        // Faint rule-of-thirds guides
        for f in [0.333, 0.5, 0.666] {
            let x = rect.left() + rect.width() * f;
            let y = rect.top() + rect.height() * f;
            let guide = Color32::from_rgba_unmultiplied(0x38, 0xBD, 0xF8, 0x18);
            painter.line_segment([Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())], Stroke::new(1.0, guide));
            painter.line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)], Stroke::new(1.0, guide));
        }

        let sx = rect.width() / ref_w.max(1.0);
        let sy = rect.height() / ref_h.max(1.0);

        let mut hit_node: Option<UiNodeId> = None;
        for &id in &layout.draw_order {
            let (Some(node), Some(r)) = (state.doc.find_node(id), layout.rects.get(&id)) else {
                continue;
            };
            let nr = Rect::from_min_size(
                Pos2::new(rect.left() + r.x * sx, rect.top() + r.y * sy),
                egui::vec2((r.w * sx).max(1.0), (r.h * sy).max(1.0)),
            );
            if id != state.doc.root && response.clicked() {
                if let Some(pos) = response.interact_pointer_pos() {
                    if nr.contains(pos) {
                        hit_node = Some(id);
                    }
                }
            }

            let cr = (node.style.corner_radius * sx).clamp(0.0, 12.0) as u8;
            if node.style.bg_color[3] > 0.01 {
                painter.rect_filled(nr, CornerRadius::same(cr), to_color32(node.style.bg_color));
            }
            if node.style.border_width > 0.0 && node.style.border_color[3] > 0.01 {
                painter.rect_stroke(
                    nr,
                    CornerRadius::same(cr),
                    Stroke::new((node.style.border_width * sx).max(0.75), to_color32(node.style.border_color)),
                    StrokeKind::Inside,
                );
            }

            let wclip = painter.with_clip_rect(nr.intersect(rect));
            match &node.widget {
                UiWidget::Label { text, color, font_scale, align } => {
                    let a2 = match align {
                        TextAlign::Left => Align2::LEFT_CENTER,
                        TextAlign::Center => Align2::CENTER_CENTER,
                        TextAlign::Right => Align2::RIGHT_CENTER,
                    };
                    let p = match align {
                        TextAlign::Left => Pos2::new(nr.left() + 2.0, nr.center().y),
                        TextAlign::Center => nr.center(),
                        TextAlign::Right => Pos2::new(nr.right() - 2.0, nr.center().y),
                    };
                    wclip.text(
                        p,
                        a2,
                        text,
                        FontId::proportional((8.5 * font_scale * sx / 0.4).clamp(6.0, 13.0)),
                        to_color32(*color),
                    );
                }
                UiWidget::Button { text, text_color, .. } => {
                    wclip.text(
                        nr.center(),
                        Align2::CENTER_CENTER,
                        text,
                        FontId::proportional((8.0 * sx / 0.4).clamp(6.0, 12.0)),
                        to_color32(*text_color),
                    );
                }
                UiWidget::ProgressBar { value, min, max, fill_color, track_color, label } => {
                    wclip.rect_filled(nr, CornerRadius::same(cr), to_color32(*track_color));
                    let frac = ((*value - *min) / (*max - *min).max(0.001)).clamp(0.0, 1.0);
                    wclip.rect_filled(
                        Rect::from_min_size(nr.min, egui::vec2(nr.width() * frac, nr.height())),
                        CornerRadius::same(cr),
                        to_color32(*fill_color),
                    );
                    if !label.is_empty() {
                        wclip.text(
                            nr.center(),
                            Align2::CENTER_CENTER,
                            label,
                            FontId::monospace(7.5),
                            Color32::WHITE,
                        );
                    }
                }
                UiWidget::Slider { value, min, max, fill_color, handle_color, .. } => {
                    let frac = ((*value - *min) / (*max - *min).max(0.001)).clamp(0.0, 1.0);
                    let cy = nr.center().y;
                    wclip.line_segment(
                        [Pos2::new(nr.left(), cy), Pos2::new(nr.right(), cy)],
                        Stroke::new(3.0, Color32::from_rgb(0x28, 0x35, 0x48)),
                    );
                    let hx = nr.left() + nr.width() * frac;
                    wclip.line_segment(
                        [Pos2::new(nr.left(), cy), Pos2::new(hx, cy)],
                        Stroke::new(3.0, to_color32(*fill_color)),
                    );
                    painter.circle_filled(Pos2::new(hx, cy), 4.0, to_color32(*handle_color));
                }
                UiWidget::CheckBox { checked, label, check_color, text_color, .. } => {
                    let box_s = (nr.height() * 0.72).clamp(6.0, 12.0);
                    let br = Rect::from_min_size(
                        Pos2::new(nr.left() + 2.0, nr.center().y - box_s * 0.5),
                        egui::vec2(box_s, box_s),
                    );
                    wclip.rect_stroke(br, CornerRadius::same(2), Stroke::new(1.0, theme::TEXT_MUTED), StrokeKind::Inside);
                    if *checked {
                        wclip.rect_filled(br.shrink(2.0), CornerRadius::same(1), to_color32(*check_color));
                    }
                    wclip.text(
                        Pos2::new(br.right() + 4.0, nr.center().y),
                        Align2::LEFT_CENTER,
                        label,
                        FontId::proportional(7.5),
                        to_color32(*text_color),
                    );
                }
                UiWidget::Image { color, .. } => {
                    wclip.rect_filled(nr, CornerRadius::same(cr), to_color32(*color));
                }
                UiWidget::Panel | UiWidget::Spacer { .. } => {}
            }

            if state.selected_node == Some(id) && id != state.doc.root {
                painter.rect_stroke(
                    nr.expand(1.5),
                    CornerRadius::same(cr),
                    Stroke::new(1.8, theme::ACCENT_CYAN),
                    StrokeKind::Outside,
                );
            }
        }

        if let Some(hit) = hit_node {
            state.selected_node = Some(hit);
        }

        painter.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0, theme::BORDER_STRONG),
            StrokeKind::Inside,
        );
    });
}

fn show_node_inspector(state: &mut UiEditorState, ui: &mut egui::Ui) {
    let Some(id) = state.selected_node else {
        ui.label(RichText::new("Select a UI node").color(theme::TEXT_DIM));
        return;
    };

    // Anchor Preset card (Godot-style 3x3 + FullRect)
    theme::card_frame().show(ui, |ui| {
        ui.label(
            RichText::new("Anchor Presets")
                .strong()
                .size(11.0)
                .color(theme::ACCENT_CYAN),
        );
        ui.add_space(3.0);
        let rows: [[(AnchorPreset, &str); 3]; 3] = [
            [
                (AnchorPreset::TopLeft, "TL"),
                (AnchorPreset::TopCenter, "TC"),
                (AnchorPreset::TopRight, "TR"),
            ],
            [
                (AnchorPreset::CenterLeft, "CL"),
                (AnchorPreset::Center, "C"),
                (AnchorPreset::CenterRight, "CR"),
            ],
            [
                (AnchorPreset::BottomLeft, "BL"),
                (AnchorPreset::BottomCenter, "BC"),
                (AnchorPreset::BottomRight, "BR"),
            ],
        ];
        for row in rows {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                for (preset, short) in row {
                    if ui
                        .add(
                            Button::new(RichText::new(short).monospace().size(9.5))
                                .min_size(egui::vec2(52.0, 20.0)),
                        )
                        .on_hover_text(preset.label())
                        .clicked()
                    {
                        state.apply_anchor_to_selected(preset);
                    }
                }
            });
        }
        if ui
            .add(
                Button::new(RichText::new("Full Rect").size(10.0).color(theme::ACCENT_CYAN))
                    .min_size(egui::vec2(162.0, 20.0)),
            )
            .clicked()
        {
            state.apply_anchor_to_selected(AnchorPreset::FullRect);
        }
    });

    let Some(node) = state.doc.find_node_mut(id) else {
        return;
    };

    ui.add_space(4.0);

    // Style & Flex container card
    theme::card_frame().show(ui, |ui| {
        ui.label(
            RichText::new("Layout & Style")
                .strong()
                .size(11.0)
                .color(theme::TEXT_PRIMARY),
        );
        ui.add_space(2.0);
        if ui.text_edit_singleline(&mut node.name).changed() {
            state.dirty = true;
        }
        ui.horizontal(|ui| {
            if ui.checkbox(&mut node.style.visible, "Visible").changed() {
                state.dirty = true;
            }
            ui.label(RichText::new("Z").size(10.0).color(theme::TEXT_MUTED));
            if ui.add(DragValue::new(&mut node.style.z_index)).changed() {
                state.dirty = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Size").size(10.0).color(theme::TEXT_MUTED));
            if ui.add(DragValue::new(&mut node.style.size[0]).prefix("W ")).changed() {
                state.dirty = true;
            }
            if ui.add(DragValue::new(&mut node.style.size[1]).prefix("H ")).changed() {
                state.dirty = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Flex").size(10.0).color(theme::TEXT_MUTED));
            ComboBox::from_id_salt("ui_flex_dir")
                .width(74.0)
                .selected_text(format!("{:?}", node.style.flex_direction))
                .show_ui(ui, |ui| {
                    for d in [FlexDirection::None, FlexDirection::Row, FlexDirection::Column] {
                        if ui
                            .selectable_value(&mut node.style.flex_direction, d, format!("{d:?}"))
                            .changed()
                        {
                            state.dirty = true;
                        }
                    }
                });
            ComboBox::from_id_salt("ui_justify")
                .width(90.0)
                .selected_text(format!("{:?}", node.style.justify))
                .show_ui(ui, |ui| {
                    for j in [
                        JustifyContent::Start,
                        JustifyContent::Center,
                        JustifyContent::End,
                        JustifyContent::SpaceBetween,
                    ] {
                        if ui
                            .selectable_value(&mut node.style.justify, j, format!("{j:?}"))
                            .changed()
                        {
                            state.dirty = true;
                        }
                    }
                });
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Align").size(10.0).color(theme::TEXT_MUTED));
            ComboBox::from_id_salt("ui_align")
                .width(74.0)
                .selected_text(format!("{:?}", node.style.align))
                .show_ui(ui, |ui| {
                    for a in [
                        AlignItems::Start,
                        AlignItems::Center,
                        AlignItems::End,
                        AlignItems::Stretch,
                    ] {
                        if ui
                            .selectable_value(&mut node.style.align, a, format!("{a:?}"))
                            .changed()
                        {
                            state.dirty = true;
                        }
                    }
                });
            ui.label(RichText::new("Gap").size(10.0).color(theme::TEXT_MUTED));
            if ui
                .add(DragValue::new(&mut node.style.gap).range(0.0..=64.0).speed(0.5))
                .changed()
            {
                state.dirty = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Pad").size(10.0).color(theme::TEXT_MUTED));
            for p in &mut node.style.padding {
                if ui.add(DragValue::new(p).range(0.0..=64.0).speed(0.5)).changed() {
                    state.dirty = true;
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Bg").size(10.0).color(theme::TEXT_MUTED));
            if ui
                .color_edit_button_rgba_unmultiplied(&mut node.style.bg_color)
                .changed()
            {
                state.dirty = true;
            }
            ui.label(RichText::new("Border").size(10.0).color(theme::TEXT_MUTED));
            if ui
                .color_edit_button_rgba_unmultiplied(&mut node.style.border_color)
                .changed()
            {
                state.dirty = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Radius").size(10.0).color(theme::TEXT_MUTED));
            if ui
                .add(Slider::new(&mut node.style.corner_radius, 0.0..=24.0).fixed_decimals(1))
                .changed()
            {
                state.dirty = true;
            }
        });
    });

    ui.add_space(4.0);

    // Widget-specific properties card
    theme::card_frame().show(ui, |ui| {
        ui.label(
            RichText::new(format!("Widget · {}", widget_tag(&node.widget)))
                .strong()
                .size(11.0)
                .color(theme::ACCENT_TEAL),
        );
        ui.add_space(2.0);
        match &mut node.widget {
            UiWidget::Panel => {
                ui.label(RichText::new("Container / Background panel").size(10.0).color(theme::TEXT_DIM));
            }
            UiWidget::Label { text, color, font_scale, align } => {
                ui.label(RichText::new("Text").size(9.5).color(theme::TEXT_MUTED));
                if ui.add(TextEdit::singleline(text)).changed() {
                    state.dirty = true;
                }
                ui.horizontal(|ui| {
                    if ui.color_edit_button_rgba_unmultiplied(color).changed() {
                        state.dirty = true;
                    }
                    if ui.add(Slider::new(font_scale, 0.5..=3.0).prefix("x")).changed() {
                        state.dirty = true;
                    }
                });
                ComboBox::from_id_salt("ui_text_align")
                    .selected_text(format!("{align:?}"))
                    .show_ui(ui, |ui| {
                        for a in [TextAlign::Left, TextAlign::Center, TextAlign::Right] {
                            if ui.selectable_value(align, a, format!("{a:?}")).changed() {
                                state.dirty = true;
                            }
                        }
                    });
            }
            UiWidget::Button { text, text_color, signal, .. } => {
                ui.label(RichText::new("Text").size(9.5).color(theme::TEXT_MUTED));
                if ui.text_edit_singleline(text).changed() {
                    state.dirty = true;
                }
                ui.label(RichText::new("Signal").size(9.5).color(theme::TEXT_MUTED));
                if ui.text_edit_singleline(signal).changed() {
                    state.dirty = true;
                }
                if ui.color_edit_button_rgba_unmultiplied(text_color).changed() {
                    state.dirty = true;
                }
            }
            UiWidget::ProgressBar { value, min, max, fill_color, label, .. } => {
                let range = *min..=(*max).max(*min + 0.01);
                if ui.add(Slider::new(value, range).text("Value")).changed() {
                    state.dirty = true;
                }
                if ui.text_edit_singleline(label).changed() {
                    state.dirty = true;
                }
                if ui.color_edit_button_rgba_unmultiplied(fill_color).changed() {
                    state.dirty = true;
                }
            }
            UiWidget::Slider { value, min, max, fill_color, signal, .. } => {
                let range = *min..=(*max).max(*min + 0.01);
                if ui.add(Slider::new(value, range).text("Value")).changed() {
                    state.dirty = true;
                }
                if ui.text_edit_singleline(signal).changed() {
                    state.dirty = true;
                }
                if ui.color_edit_button_rgba_unmultiplied(fill_color).changed() {
                    state.dirty = true;
                }
            }
            UiWidget::CheckBox { checked, label, check_color, signal, .. } => {
                if ui.checkbox(checked, "Checked").changed() {
                    state.dirty = true;
                }
                if ui.text_edit_singleline(label).changed() {
                    state.dirty = true;
                }
                if ui.text_edit_singleline(signal).changed() {
                    state.dirty = true;
                }
                if ui.color_edit_button_rgba_unmultiplied(check_color).changed() {
                    state.dirty = true;
                }
            }
            UiWidget::Image { color, uv_rect } => {
                if ui.color_edit_button_rgba_unmultiplied(color).changed() {
                    state.dirty = true;
                }
                ui.horizontal(|ui| {
                    for u in uv_rect {
                        if ui.add(DragValue::new(u).speed(0.02).range(0.0..=1.0)).changed() {
                            state.dirty = true;
                        }
                    }
                });
            }
            UiWidget::Spacer { flex_grow } => {
                if ui.add(Slider::new(flex_grow, 0.0..=4.0).text("Grow")).changed() {
                    state.dirty = true;
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ui_designer_anchor_presets_and_properties_update_layout() {
        let mut ed = UiEditorState::default();
        assert!(ed.apply_anchor_to_selected(AnchorPreset::BottomRight));
        let sel = ed.selected_node.unwrap();
        let node = ed.doc.find_node(sel).unwrap();
        assert_eq!(node.style.anchor_min, [1.0, 1.0]);
        assert_eq!(node.style.anchor_max, [1.0, 1.0]);

        assert!(ed.apply_anchor_to_selected(AnchorPreset::FullRect));
        let node = ed.doc.find_node(sel).unwrap();
        assert_eq!(node.style.anchor_min, [0.0, 0.0]);
        assert_eq!(node.style.anchor_max, [1.0, 1.0]);

        let added = ed.add_widget(UiAddWidgetKind::ProgressBar);
        assert!(ed.doc.find_node(added).is_some());
        ed.selected_node = Some(added);
        assert!(ed.delete_selected());
        assert!(ed.doc.find_node(added).is_none());

        let draw = ed.build_live_draw_list(
            1280.0,
            720.0,
            LiveHudStats {
                wp_loaded: 4,
                wp_loading: 1,
                ai_state: "Patrol",
                bt_status: "Running",
                nav_polys: 18,
            },
        );
        assert!(!draw.quads.is_empty());
    }
}
