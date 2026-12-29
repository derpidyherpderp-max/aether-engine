//! Real-time frame profiler panel with sparkline graph and per-subsystem timing breakdown.

use egui::{Color32, CornerRadius, Pos2, Rect, RichText, Shape, Stroke, StrokeKind};

use crate::state::EditorApp;
use crate::theme;

/// Renders the Profiler dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    let history = app.profiler.frame_history_ms();
    let last_ms = app.profiler.last_frame_ms();
    let avg_ms = app.profiler.avg_frame_ms();
    let fps = app.profiler.avg_fps();
    let stats = app.last_render_stats;

    ui.horizontal_top(|ui| {
        // KPI cards
        for (label, val, col) in [
            ("FPS", format!("{fps:.1}"), theme::ACCENT_GREEN),
            ("Frame", format!("{last_ms:.2} ms"), theme::ACCENT_CYAN),
            ("Avg", format!("{avg_ms:.2} ms"), theme::TEXT_PRIMARY),
            ("Draw Calls", format!("{}", stats.draw_calls), theme::ACCENT_AMBER),
            ("Triangles", format!("{}", stats.triangles), theme::ACCENT_VIOLET),
            ("Entities", format!("{}", app.profiler.entity_count), theme::ACCENT_TEAL),
        ] {
            theme::card_frame().show(ui, |ui| {
                ui.set_min_width(82.0);
                ui.label(RichText::new(label).size(10.0).color(theme::TEXT_MUTED));
                ui.label(RichText::new(val).monospace().size(14.0).strong().color(col));
            });
        }
    });

    ui.add_space(6.0);

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
        let total_w = ui.available_width();
        let wide = total_w >= 640.0;

        // Left: sparkline chart
        let graph_w = if wide {
            (total_w * 0.48).clamp(180.0, 560.0)
        } else {
            total_w.max(180.0)
        };
        let graph_h = ui.available_height().clamp(84.0, 152.0);
        let (rect, _) = ui.allocate_exact_size(egui::vec2(graph_w, graph_h), egui::Sense::hover());
        let painter = ui.painter().with_clip_rect(rect);

        painter.rect_filled(rect, CornerRadius::same(5), theme::BG_INPUT);
        painter.rect_stroke(
            rect,
            CornerRadius::same(5),
            Stroke::new(1.0, theme::BORDER_SUBTLE),
            StrokeKind::Inside,
        );

        let max_ms = history
            .iter()
            .copied()
            .fold(35.0f32, f32::max)
            .clamp(20.0, 120.0);

        // Reference lines (16.6ms = 60fps, 33.3ms = 30fps)
        for (target_ms, col, lbl) in [
            (16.67, Color32::from_rgba_unmultiplied(0x22, 0xC5, 0x5E, 0x60), "16.6ms (60Hz)"),
            (33.33, Color32::from_rgba_unmultiplied(0xF5, 0x9E, 0x0B, 0x60), "33.3ms (30Hz)"),
        ] {
            if target_ms <= max_ms {
                let y = rect.bottom() - (target_ms / max_ms) * (rect.height() - 12.0) - 4.0;
                painter.line_segment(
                    [Pos2::new(rect.left() + 4.0, y), Pos2::new(rect.right() - 4.0, y)],
                    Stroke::new(1.0, col),
                );
                painter.text(
                    Pos2::new(rect.left() + 8.0, y - 2.0),
                    egui::Align2::LEFT_BOTTOM,
                    lbl,
                    egui::FontId::monospace(9.5),
                    col,
                );
            }
        }

        if history.len() >= 2 {
            let mut pts = Vec::with_capacity(history.len());
            let denom = (history.len() - 1).max(1) as f32;
            for (i, &ms) in history.iter().enumerate() {
                let x = rect.left() + 4.0 + (i as f32 / denom) * (rect.width() - 8.0);
                let y = rect.bottom() - (ms / max_ms).clamp(0.0, 1.0) * (rect.height() - 12.0) - 4.0;
                pts.push(Pos2::new(x, y));
            }
            painter.add(Shape::line(pts, Stroke::new(1.8, theme::ACCENT_CYAN)));
        }

        // Middle: per-subsystem timing breakdown
        let sub_w = if wide {
            ((total_w - graph_w - 42.0) * 0.48).max(145.0)
        } else {
            ((total_w - 18.0) * 0.48).max(145.0)
        };
        theme::card_frame().show(ui, |ui| {
            ui.set_width(sub_w);
            ui.label(
                RichText::new("Subsystem Breakdown")
                    .strong()
                    .size(11.0)
                    .color(theme::TEXT_PRIMARY),
            );
            ui.add_space(3.0);
            let scopes = [
                ("Physics", app.profiler.last_scope_ms("Physics"), theme::ACCENT_AMBER),
                ("Scripts", app.profiler.last_scope_ms("Scripts"), theme::ACCENT_GREEN),
                ("Render", app.profiler.last_scope_ms("Render"), theme::ACCENT_CYAN),
                ("UI", app.profiler.last_scope_ms("UI"), theme::ACCENT_VIOLET),
            ];
            let bar_max = 16.6f32;
            for (name, ms, col) in scopes {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("{name:<7}"))
                            .monospace()
                            .size(10.0)
                            .color(theme::TEXT_MUTED),
                    );
                    let bar_w = (ui.available_width() - 48.0).max(24.0);
                    let (br, _) =
                        ui.allocate_exact_size(egui::vec2(bar_w, 9.0), egui::Sense::hover());
                    ui.painter().rect_filled(br, CornerRadius::same(2), theme::BG_INPUT);
                    let frac = (ms / bar_max).clamp(0.03, 1.0);
                    ui.painter().rect_filled(
                        Rect::from_min_size(
                            br.left_top(),
                            egui::vec2(br.width() * frac, br.height()),
                        ),
                        CornerRadius::same(2),
                        col,
                    );
                    ui.label(
                        RichText::new(format!("{ms:4.1}ms"))
                            .monospace()
                            .size(9.5)
                            .color(theme::TEXT_PRIMARY),
                    );
                });
            }
            ui.add_space(2.0);
            ui.label(
                RichText::new(format!("GPU: {} ({})", app.adapter_name, app.backend_name))
                    .size(9.5)
                    .color(theme::TEXT_DIM),
            );
        });

        // Right: AAA Pipeline Stats card
        let aaa_w = if wide {
            (total_w - graph_w - sub_w - 42.0).max(165.0)
        } else {
            ((total_w - 18.0) * 0.48).max(165.0)
        };
        theme::card_frame().show(ui, |ui| {
            ui.set_width(aaa_w);
            ui.label(
                RichText::new("AAA Pipeline Stats")
                    .strong()
                    .size(11.0)
                    .color(theme::ACCENT_CYAN),
            );
            ui.add_space(3.0);
            let rows = [
                (
                    "Transient Aliasing",
                    format!(
                        "{} / {} slots",
                        stats.aliased_transient_slots, stats.logical_transient_resources
                    ),
                    theme::ACCENT_TEAL,
                ),
                (
                    "Meshlets",
                    format!("{} / {}", stats.meshlets_visible, stats.meshlets_total),
                    theme::ACCENT_VIOLET,
                ),
                (
                    "GPU Culled",
                    format!("{}", stats.gpu_culled_instances),
                    theme::ACCENT_AMBER,
                ),
                (
                    "GPU Particles",
                    format!("{}", stats.active_particles),
                    Color32::from_rgb(0x38, 0xF2, 0xE6),
                ),
                (
                    "Light Clusters",
                    format!("{}", stats.active_light_clusters),
                    theme::ACCENT_GOLD,
                ),
                (
                    "Foliage",
                    format!("{}", stats.foliage_instances),
                    theme::ACCENT_GREEN,
                ),
                (
                    "WP Cells",
                    {
                        let wp = app.terrain_editor.wp_grid.stats();
                        format!("{}L / {}P", wp.loaded_cells, wp.loading_cells)
                    },
                    theme::ACCENT_TEAL,
                ),
                (
                    "Nav Polys",
                    format!("{}", app.ai_editor.navmesh.polygons.len()),
                    Color32::from_rgb(0x14, 0xE0, 0xFF),
                ),
                (
                    "UI Quads",
                    format!("{}", stats.ui_quads),
                    theme::ACCENT_VIOLET,
                ),
            ];
            for (label, value, col) in rows {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(label).size(10.0).color(theme::TEXT_MUTED));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(value)
                                .monospace()
                                .size(10.0)
                                .strong()
                                .color(col),
                        );
                    });
                });
            }
        });
    });
}
