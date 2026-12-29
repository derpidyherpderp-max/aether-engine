//! Interactive CPU + GPU Flamegraph Profiler with dual sparkline, GPU pass breakdown, and AAA/M5 stats.

use aether_core::{FlameSpan, GpuPassTiming, SpanCategory};
use egui::{
    Align2, Button, Color32, CornerRadius, FontId, Pos2, Rect, RichText, ScrollArea, Shape,
    Slider, Stroke, StrokeKind,
};

use crate::state::EditorApp;
use crate::theme;

const BUDGET_60HZ_MS: f32 = 16.667;
const FLAMEGRAPH_BG: Color32 = Color32::from_rgb(0x0F, 0x12, 0x18);

/// Persistent interactive camera/selection state for the Profiler flamegraph canvas.
#[derive(Clone, Debug)]
pub struct ProfilerUiState {
    pub zoom: f32,
    pub pan_ms: f32,
    pub selected_frame_offset: usize,
    pub selected_span: Option<String>,
}

impl Default for ProfilerUiState {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            pan_ms: 0.0,
            selected_frame_offset: 0,
            selected_span: None,
        }
    }
}

fn span_category_color(cat: SpanCategory) -> Color32 {
    match cat {
        SpanCategory::Render => Color32::from_rgb(0x38, 0xBD, 0xF8),     // cyan
        SpanCategory::Physics => Color32::from_rgb(0xF5, 0x9E, 0x0B),    // amber
        SpanCategory::Script => Color32::from_rgb(0x22, 0xC5, 0x5E),     // green
        SpanCategory::Wasm => Color32::from_rgb(0xA7, 0x8B, 0xFA),       // violet
        SpanCategory::Plugin => Color32::from_rgb(0x2D, 0xD4, 0xBF),     // teal
        SpanCategory::Simulation => Color32::from_rgb(0x3B, 0x82, 0xF6), // blue
        SpanCategory::Ai => Color32::from_rgb(0x0E, 0xA5, 0xE9),         // sky
        SpanCategory::Ui => Color32::from_rgb(0xF4, 0x72, 0xB6),         // pink
        SpanCategory::Audio => Color32::from_rgb(0xFB, 0x71, 0x85),      // rose
        SpanCategory::Gpu => Color32::from_rgb(0x81, 0x8C, 0xF8),        // indigo
        SpanCategory::Frame => Color32::from_rgb(0x47, 0x55, 0x69),      // slate
    }
}

fn gpu_pass_color(name: &str) -> Color32 {
    match name {
        "ClusteredLights" => Color32::from_rgb(0xFB, 0xBF, 0x24),
        "GpuCull" => Color32::from_rgb(0xFB, 0x92, 0x3C),
        "HiZBuild" => Color32::from_rgb(0xF9, 0x73, 0x16),
        "ParticleSim" => Color32::from_rgb(0x2D, 0xD4, 0xBF),
        "ShadowCSM" => Color32::from_rgb(0xF5, 0x9E, 0x0B),
        "Forward+ HDR" | "GBuffer" => Color32::from_rgb(0x38, 0xBD, 0xF8),
        "DeferredLighting" => Color32::from_rgb(0x0E, 0xA5, 0xE9),
        "SSAO" => Color32::from_rgb(0x81, 0x8C, 0xF8),
        "SSGI/SDFGI" => Color32::from_rgb(0xA7, 0x8B, 0xFA),
        "VolumetricFog" => Color32::from_rgb(0x94, 0xA3, 0xB8),
        "Bloom" => Color32::from_rgb(0xE8, 0x79, 0xF9),
        "Tonemap" => Color32::from_rgb(0x22, 0xC5, 0x5E),
        "UI Overlay" => Color32::from_rgb(0xF4, 0x72, 0xB6),
        other => {
            let hash = other.bytes().fold(0u32, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u32));
            let palette = [
                Color32::from_rgb(0x38, 0xBD, 0xF8),
                Color32::from_rgb(0x2D, 0xD4, 0xBF),
                Color32::from_rgb(0xA7, 0x8B, 0xFA),
                Color32::from_rgb(0xF5, 0x9E, 0x0B),
                Color32::from_rgb(0x22, 0xC5, 0x5E),
                Color32::from_rgb(0xFB, 0x71, 0x85),
            ];
            palette[(hash as usize) % palette.len()]
        }
    }
}

fn contrasting_text(bg: Color32) -> Color32 {
    let luma = (bg.r() as u32 * 299 + bg.g() as u32 * 587 + bg.b() as u32 * 114) / 1000;
    if luma > 150 {
        Color32::from_rgb(0x0B, 0x0E, 0x14)
    } else {
        Color32::from_rgb(0xF1, 0xF5, 0xF9)
    }
}

fn choose_grid_step_ms(visible_ms: f32) -> f32 {
    for step in [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 5.0, 10.0, 20.0, 50.0] {
        if visible_ms / step <= 10.0 {
            return step;
        }
    }
    50.0
}

fn kpi_card(ui: &mut egui::Ui, label: &str, value: String, color: Color32, badge: Option<(&str, Color32)>) {
    egui::Frame::NONE
        .fill(theme::BG_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.set_min_width(82.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                ui.label(RichText::new(label).size(9.5).color(theme::TEXT_MUTED));
                if let Some((btext, bcol)) = badge {
                    let fill = Color32::from_rgba_unmultiplied(bcol.r(), bcol.g(), bcol.b(), 0x2C);
                    let stroke = Stroke::new(
                        0.8,
                        Color32::from_rgba_unmultiplied(bcol.r(), bcol.g(), bcol.b(), 0xC0),
                    );
                    egui::Frame::NONE
                        .fill(fill)
                        .stroke(stroke)
                        .corner_radius(CornerRadius::same(3))
                        .inner_margin(egui::Margin::symmetric(4, 0))
                        .show(ui, |ui| {
                            ui.label(RichText::new(btext).size(8.5).strong().color(bcol));
                        });
                }
            });
            ui.label(RichText::new(value).monospace().size(12.5).strong().color(color));
        });
}

/// Renders the Profiler dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    let cpu_history = app.profiler.frame_history_ms();
    let gpu_history = app.profiler.gpu_history_ms();
    let last_cpu_ms = app.profiler.last_frame_ms();
    let last_gpu_ms = app.profiler.last_gpu_ms();
    let fps = app.profiler.avg_fps();
    let hw_ts = app.profiler.hardware_gpu_timestamps();
    let stats = app.last_render_stats;
    let entity_count = app.profiler.entity_count;

    let wasm_modules = app.wasm.module_count();
    let native_plugins = app.plugins.plugins().len();
    let mounted_paks = app.assets.mounted_paks().len();
    let (net_peers, net_rtt_ms) = app.net_editor.profiler_summary();
    let net_summary = if net_peers > 0 || app.net_editor.codev.role() != aether_net::CoDevRole::Offline {
        format!("{net_peers}p / {net_rtt_ms:.0}ms")
    } else {
        "Offline".to_string()
    };

    // Clone the selected flamegraph snapshot so UI interaction can mutate profiler_ui cleanly.
    let history_len = app.profiler.flamegraph_history().len();
    if history_len == 0 {
        app.profiler_ui.selected_frame_offset = 0;
    } else if app.profiler_ui.selected_frame_offset >= history_len {
        app.profiler_ui.selected_frame_offset = history_len - 1;
    }
    let selected_frame = if history_len > 0 {
        let idx = history_len - 1 - app.profiler_ui.selected_frame_offset;
        app.profiler.flamegraph_history().get(idx).cloned()
    } else {
        None
    };

    let display_hw_ts = selected_frame
        .as_ref()
        .map(|f| {
            if f.gpu_passes.is_empty() {
                hw_ts
            } else {
                f.hardware_gpu_timestamps
            }
        })
        .unwrap_or(hw_ts);

    let gpu_passes: Vec<GpuPassTiming> = selected_frame
        .as_ref()
        .filter(|f| !f.gpu_passes.is_empty())
        .map(|f| f.gpu_passes.clone())
        .unwrap_or_else(|| app.profiler.last_gpu_passes().to_vec());

    let display_gpu_ms = selected_frame
        .as_ref()
        .filter(|f| !f.gpu_passes.is_empty())
        .map(|f| f.total_gpu_ms)
        .unwrap_or(last_gpu_ms);

    // 1. Top KPI cards row
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(5.0, 4.0);
        kpi_card(ui, "FPS", format!("{fps:.1}"), theme::ACCENT_GREEN, None);
        kpi_card(
            ui,
            "CPU Frame",
            format!("{last_cpu_ms:.2} ms"),
            theme::ACCENT_CYAN,
            None,
        );
        kpi_card(
            ui,
            "GPU Frame",
            format!("{display_gpu_ms:.2} ms"),
            theme::ACCENT_AMBER,
            Some(if display_hw_ts {
                ("HW TS", theme::ACCENT_GREEN)
            } else {
                ("SW", theme::ACCENT_AMBER)
            }),
        );
        kpi_card(
            ui,
            "Draw Calls",
            format!("{}", stats.draw_calls),
            theme::ACCENT_AMBER,
            None,
        );
        kpi_card(
            ui,
            "Triangles",
            format!("{}", stats.triangles),
            theme::ACCENT_VIOLET,
            None,
        );
        kpi_card(
            ui,
            "Entities",
            format!("{entity_count}"),
            theme::ACCENT_TEAL,
            None,
        );
    });

    ui.add_space(4.0);

    // 2. Toolbar row: Pause/Live, Zoom, Reset, Frame History Scrubber
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(6.0, 3.0);
        let paused = app.profiler.is_paused();
        let pause_btn = Button::new(
            RichText::new(if paused { "▶ Live" } else { "❚❚ Pause" })
                .size(10.5)
                .strong()
                .color(if paused {
                    theme::ACCENT_AMBER
                } else {
                    theme::TEXT_PRIMARY
                }),
        )
        .fill(if paused {
            Color32::from_rgb(0x42, 0x2F, 0x0A)
        } else {
            theme::BG_CARD
        })
        .stroke(Stroke::new(
            1.0,
            if paused {
                theme::ACCENT_AMBER
            } else {
                theme::BORDER_SUBTLE
            },
        ));
        if ui.add(pause_btn).clicked() {
            app.profiler.set_paused(!paused);
        }

        ui.separator();
        ui.label(RichText::new("Zoom").size(10.0).color(theme::TEXT_MUTED));
        if ui.small_button("−").clicked() {
            app.profiler_ui.zoom = (app.profiler_ui.zoom / 1.25).clamp(1.0, 12.0);
        }
        ui.add(
            Slider::new(&mut app.profiler_ui.zoom, 1.0..=12.0)
                .fixed_decimals(1)
                .suffix("×")
                .show_value(true),
        );
        if ui.small_button("+").clicked() {
            app.profiler_ui.zoom = (app.profiler_ui.zoom * 1.25).clamp(1.0, 12.0);
        }
        if ui.small_button("Reset View").clicked() {
            app.profiler_ui = ProfilerUiState::default();
        }

        if history_len > 1 {
            ui.separator();
            let frame_label = selected_frame
                .as_ref()
                .map(|f| format!("Frame #{}", f.frame_index))
                .unwrap_or_else(|| "Frame -".to_string());
            ui.label(
                RichText::new(frame_label)
                    .monospace()
                    .size(10.0)
                    .color(theme::ACCENT_CYAN),
            );
            let max_off = history_len.saturating_sub(1);
            let mut reverse_idx = max_off.saturating_sub(app.profiler_ui.selected_frame_offset);
            if ui
                .add(Slider::new(&mut reverse_idx, 0..=max_off).show_value(false))
                .changed()
            {
                app.profiler_ui.selected_frame_offset = max_off.saturating_sub(reverse_idx);
            }
        } else if let Some(ref f) = selected_frame {
            ui.separator();
            ui.label(
                RichText::new(format!("Frame #{}", f.frame_index))
                    .monospace()
                    .size(10.0)
                    .color(theme::TEXT_MUTED),
            );
        }
    });

    ui.add_space(4.0);

    // 3. Scrollable main area so compact DefaultStudio bottom docks never clip or overlap.
    ScrollArea::vertical()
        .id_salt("profiler_body_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let total_w = ui.available_width().max(300.0);

            // Flamegraph canvas (CPU spans + dedicated GPU pass track)
            let flame_h = (ui.available_height() * 0.48).clamp(108.0, 196.0);
            draw_flamegraph(
                ui,
                &mut app.profiler_ui,
                selected_frame.as_ref(),
                &gpu_passes,
                display_hw_ts,
                total_w,
                flame_h,
            );

            ui.add_space(6.0);

            // 4. Bottom analytics row: Dual Sparkline | GPU Pass Breakdown | AAA Pipeline Stats
            let bottom_gap = 8.0;
            let wide = total_w >= 720.0;
            if wide {
                let spark_w = (total_w * 0.34).clamp(210.0, 420.0);
                let stats_w = (total_w * 0.28).clamp(200.0, 310.0);
                let breakdown_w = (total_w - spark_w - stats_w - bottom_gap * 2.0).max(200.0);
                let card_h = 148.0;

                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = bottom_gap;
                    ui.allocate_ui_with_layout(
                        egui::vec2(spark_w, card_h),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            draw_sparkline_card(ui, &cpu_history, &gpu_history, spark_w, card_h);
                        },
                    );
                    ui.allocate_ui_with_layout(
                        egui::vec2(breakdown_w, card_h),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            draw_gpu_breakdown_card(
                                ui,
                                &gpu_passes,
                                display_gpu_ms,
                                display_hw_ts,
                                &app.adapter_name,
                                &app.backend_name,
                                breakdown_w,
                                card_h,
                            );
                        },
                    );
                    ui.allocate_ui_with_layout(
                        egui::vec2(stats_w, card_h),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            draw_aaa_stats_card(
                                ui,
                                &stats,
                                app.terrain_editor.wp_grid.stats().loaded_cells,
                                app.terrain_editor.wp_grid.stats().loading_cells,
                                app.ai_editor.navmesh.polygons.len(),
                                wasm_modules,
                                native_plugins,
                                mounted_paks,
                                &net_summary,
                                stats_w,
                                card_h,
                            );
                        },
                    );
                });
            } else {
                draw_sparkline_card(ui, &cpu_history, &gpu_history, total_w, 120.0);
                ui.add_space(6.0);
                draw_gpu_breakdown_card(
                    ui,
                    &gpu_passes,
                    display_gpu_ms,
                    display_hw_ts,
                    &app.adapter_name,
                    &app.backend_name,
                    total_w,
                    124.0,
                );
                ui.add_space(6.0);
                draw_aaa_stats_card(
                    ui,
                    &stats,
                    app.terrain_editor.wp_grid.stats().loaded_cells,
                    app.terrain_editor.wp_grid.stats().loading_cells,
                    app.ai_editor.navmesh.polygons.len(),
                    wasm_modules,
                    native_plugins,
                    mounted_paks,
                    &net_summary,
                    total_w,
                    136.0,
                );
            }
        });
}

fn draw_flamegraph(
    ui: &mut egui::Ui,
    ui_state: &mut ProfilerUiState,
    frame: Option<&aether_core::FlamegraphFrame>,
    gpu_passes: &[GpuPassTiming],
    hw_ts: bool,
    width: f32,
    height: f32,
) {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::click_and_drag());
    let painter = ui.painter().with_clip_rect(rect);

    painter.rect_filled(rect, CornerRadius::same(5), FLAMEGRAPH_BG);
    painter.rect_stroke(
        rect,
        CornerRadius::same(5),
        Stroke::new(1.0, theme::BORDER_SUBTLE),
        StrokeKind::Inside,
    );

    let cpu_total = frame.map(|f| f.total_cpu_ms).unwrap_or(0.0);
    let gpu_total: f32 = gpu_passes.iter().map(|p| p.duration_ms.max(0.0)).sum();
    let base_ms = (cpu_total.max(gpu_total).max(BUDGET_60HZ_MS) * 1.08).max(1.0);
    let zoom = ui_state.zoom.clamp(1.0, 12.0);
    let visible_ms = (base_ms / zoom).max(0.25);
    let max_pan = (base_ms - visible_ms).max(0.0);

    let label_gutter = 38.0;
    let ruler_h = 18.0;
    let plot_rect = Rect::from_min_max(
        Pos2::new(rect.left() + label_gutter, rect.top() + ruler_h),
        Pos2::new(rect.right() - 6.0, rect.bottom() - 4.0),
    );
    let plot_w = plot_rect.width().max(1.0);

    // Handle drag pan & scroll zoom on hover
    if resp.dragged() {
        let dx = resp.drag_delta().x;
        let ms_per_px = visible_ms / plot_w;
        ui_state.pan_ms = (ui_state.pan_ms - dx * ms_per_px).clamp(0.0, max_pan);
    }
    if resp.hovered() {
        let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll_y.abs() > 0.1 {
            let factor = if scroll_y > 0.0 { 1.18 } else { 1.0 / 1.18 };
            let old_zoom = ui_state.zoom;
            let new_zoom = (old_zoom * factor).clamp(1.0, 12.0);
            if let Some(pos) = resp.hover_pos() {
                let cursor_frac = ((pos.x - plot_rect.left()) / plot_w).clamp(0.0, 1.0);
                let cursor_ms = ui_state.pan_ms + cursor_frac * visible_ms;
                let new_visible = (base_ms / new_zoom).max(0.25);
                ui_state.pan_ms =
                    (cursor_ms - cursor_frac * new_visible).clamp(0.0, (base_ms - new_visible).max(0.0));
            }
            ui_state.zoom = new_zoom;
        }
    }

    let visible_ms = (base_ms / ui_state.zoom.clamp(1.0, 12.0)).max(0.25);
    let view_start = ui_state.pan_ms.clamp(0.0, (base_ms - visible_ms).max(0.0));
    ui_state.pan_ms = view_start;
    let view_end = view_start + visible_ms;

    let ms_to_x = |ms: f32| -> f32 { plot_rect.left() + ((ms - view_start) / visible_ms) * plot_w };

    // Time ruler background & gridlines
    painter.rect_filled(
        Rect::from_min_max(rect.min, Pos2::new(rect.right(), plot_rect.top())),
        CornerRadius {
            nw: 5,
            ne: 5,
            sw: 0,
            se: 0,
        },
        Color32::from_rgb(0x14, 0x18, 0x22),
    );
    painter.line_segment(
        [
            Pos2::new(rect.left(), plot_rect.top()),
            Pos2::new(rect.right(), plot_rect.top()),
        ],
        Stroke::new(1.0, theme::BORDER_SUBTLE),
    );

    let step_ms = choose_grid_step_ms(visible_ms);
    let first_tick = (view_start / step_ms).floor() as i32;
    let last_tick = (view_end / step_ms).ceil() as i32;
    for t in first_tick..=last_tick {
        let ms = t as f32 * step_ms;
        if ms < 0.0 || ms > view_end + step_ms * 0.1 {
            continue;
        }
        let x = ms_to_x(ms);
        if x < plot_rect.left() - 1.0 || x > plot_rect.right() + 1.0 {
            continue;
        }
        painter.line_segment(
            [Pos2::new(x, plot_rect.top()), Pos2::new(x, plot_rect.bottom())],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(0x33, 0x41, 0x55, 0x55)),
        );
        let lbl = if step_ms < 1.0 {
            format!("{ms:.1}ms")
        } else {
            format!("{ms:.0}ms")
        };
        painter.text(
            Pos2::new(x + 2.0, rect.top() + ruler_h * 0.5),
            Align2::LEFT_CENTER,
            lbl,
            FontId::monospace(8.5),
            theme::TEXT_DIM,
        );
    }

    // Gutter labels
    let gpu_track_h = 22.0;
    let gpu_track_top = (plot_rect.bottom() - gpu_track_h).max(plot_rect.top() + 26.0);
    let cpu_area = Rect::from_min_max(
        plot_rect.min,
        Pos2::new(plot_rect.right(), gpu_track_top - 4.0),
    );

    painter.text(
        Pos2::new(rect.left() + 6.0, cpu_area.top() + 10.0),
        Align2::LEFT_CENTER,
        "CPU",
        FontId::monospace(9.5),
        theme::ACCENT_CYAN,
    );
    painter.text(
        Pos2::new(rect.left() + 6.0, gpu_track_top + gpu_track_h * 0.5),
        Align2::LEFT_CENTER,
        "GPU",
        FontId::monospace(9.5),
        theme::ACCENT_AMBER,
    );
    painter.line_segment(
        [
            Pos2::new(rect.left() + 4.0, gpu_track_top - 2.0),
            Pos2::new(rect.right() - 4.0, gpu_track_top - 2.0),
        ],
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(0x47, 0x55, 0x69, 0x80)),
    );

    let plot_clip = painter.with_clip_rect(plot_rect);
    let hover_pos = resp.hover_pos();
    let clicked = resp.clicked();
    let mut hovered_tooltip: Option<String> = None;
    let mut zoom_target: Option<(String, f32, f32)> = None;

    // CPU spans
    if let Some(f) = frame {
        let max_depth = f.cpu_spans.iter().map(|s| s.depth).max().unwrap_or(0);
        let rows = (max_depth as usize + 1).clamp(1, 5);
        let row_gap = 2.0;
        let row_h = ((cpu_area.height() - row_gap * (rows.saturating_sub(1) as f32)) / rows as f32)
            .clamp(14.0, 22.0);

        for span in &f.cpu_spans {
            draw_cpu_span(
                &plot_clip,
                span,
                &cpu_area,
                row_h,
                row_gap,
                &ms_to_x,
                ui_state.selected_span.as_deref(),
                hover_pos,
                clicked,
                &mut hovered_tooltip,
                &mut zoom_target,
            );
        }
        if f.cpu_spans.is_empty() {
            plot_clip.text(
                cpu_area.center(),
                Align2::CENTER_CENTER,
                "Waiting for CPU flamegraph spans...",
                FontId::monospace(10.0),
                theme::TEXT_DIM,
            );
        }
    } else {
        plot_clip.text(
            cpu_area.center(),
            Align2::CENTER_CENTER,
            "No flamegraph frame captured yet",
            FontId::monospace(10.0),
            theme::TEXT_DIM,
        );
    }

    // GPU pass track
    let gpu_row_rect = Rect::from_min_size(
        Pos2::new(plot_rect.left(), gpu_track_top),
        egui::vec2(plot_rect.width(), gpu_track_h),
    );
    if !gpu_passes.is_empty() {
        let all_zero = gpu_passes.iter().all(|p| p.duration_ms <= 0.0001);
        let mut cursor_ms = 0.0_f32;
        let count = gpu_passes.len().max(1);
        let equal_w = (plot_rect.width() / count as f32).max(4.0);

        for (i, pass) in gpu_passes.iter().enumerate() {
            let (x0, x1, start_ms, dur_ms) = if all_zero {
                let left = plot_rect.left() + i as f32 * equal_w;
                let right = (left + equal_w - 1.0).min(plot_rect.right());
                (left, right, 0.0, 0.0)
            } else {
                let s = cursor_ms;
                let d = pass.duration_ms.max(0.0);
                cursor_ms += d;
                let left = ms_to_x(s);
                let right = ms_to_x(s + d).max(left + 2.5);
                (left, right, s, d)
            };

            if x1 < plot_rect.left() || x0 > plot_rect.right() {
                continue;
            }
            let r = Rect::from_min_max(
                Pos2::new(x0.max(plot_rect.left()), gpu_row_rect.top() + 2.0),
                Pos2::new(x1.min(plot_rect.right()), gpu_row_rect.bottom() - 2.0),
            );
            if r.width() < 1.0 {
                continue;
            }
            let col = gpu_pass_color(&pass.name);
            let is_selected = ui_state.selected_span.as_deref() == Some(pass.name.as_str());
            plot_clip.rect_filled(r, CornerRadius::same(2), col);
            plot_clip.rect_stroke(
                r,
                CornerRadius::same(2),
                Stroke::new(
                    if is_selected { 1.4 } else { 0.8 },
                    if is_selected {
                        Color32::WHITE
                    } else {
                        Color32::from_rgba_unmultiplied(0x0F, 0x12, 0x18, 0xB0)
                    },
                ),
                StrokeKind::Inside,
            );
            if r.width() > 28.0 {
                let label = if dur_ms > 0.001 && r.width() > 80.0 {
                    format!("{} {:.2}ms", pass.name, dur_ms)
                } else {
                    pass.name.clone()
                };
                let bar_clip = plot_clip.with_clip_rect(r.shrink2(egui::vec2(3.0, 0.0)));
                bar_clip.text(
                    Pos2::new(r.left() + 4.0, r.center().y),
                    Align2::LEFT_CENTER,
                    label,
                    FontId::monospace(8.5),
                    contrasting_text(col),
                );
            }
            if let Some(hp) = hover_pos {
                if r.contains(hp) {
                    let pct = (dur_ms / BUDGET_60HZ_MS) * 100.0;
                    let src = if pass.hardware_timestamp || hw_ts {
                        "HW TS"
                    } else {
                        "SW"
                    };
                    hovered_tooltip = Some(format!(
                        "{}\nCategory: GPU Pass ({src})\nStart: {start_ms:.3} ms  ·  Duration: {dur_ms:.3} ms\nFrame Budget: {pct:.1}% of 16.67 ms",
                        pass.name
                    ));
                    if clicked && !all_zero && dur_ms > 0.01 {
                        zoom_target = Some((pass.name.clone(), start_ms, dur_ms));
                    }
                }
            }
        }
    } else {
        plot_clip.text(
            gpu_row_rect.center(),
            Align2::CENTER_CENTER,
            if hw_ts {
                "Waiting for hardware GPU timestamp readback..."
            } else {
                "No GPU pass timings recorded yet"
            },
            FontId::monospace(9.5),
            theme::TEXT_DIM,
        );
    }

    // 16.67ms (60Hz) budget vertical marker line
    let budget_x = ms_to_x(BUDGET_60HZ_MS);
    if budget_x >= plot_rect.left() && budget_x <= plot_rect.right() {
        let bcol = Color32::from_rgba_unmultiplied(0x22, 0xC5, 0x5E, 0xCC);
        plot_clip.line_segment(
            [
                Pos2::new(budget_x, plot_rect.top()),
                Pos2::new(budget_x, plot_rect.bottom()),
            ],
            Stroke::new(1.2, bcol),
        );
        painter.text(
            Pos2::new((budget_x - 3.0).max(plot_rect.left() + 30.0), rect.top() + ruler_h * 0.5),
            Align2::RIGHT_CENTER,
            "16.6ms",
            FontId::monospace(8.5),
            theme::ACCENT_GREEN,
        );
    }

    // Apply click-to-zoom span
    if let Some((name, start_ms, dur_ms)) = zoom_target {
        let target_vis = (dur_ms * 1.6).max(0.25);
        let new_zoom = (base_ms / target_vis).clamp(1.0, 12.0);
        let actual_vis = (base_ms / new_zoom).max(0.25);
        ui_state.selected_span = Some(name);
        ui_state.zoom = new_zoom;
        ui_state.pan_ms = (start_ms - (actual_vis - dur_ms) * 0.5).clamp(0.0, (base_ms - actual_vis).max(0.0));
    }

    if let Some(tip) = hovered_tooltip {
        resp.on_hover_text(tip);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_cpu_span(
    painter: &egui::Painter,
    span: &FlameSpan,
    area: &Rect,
    row_h: f32,
    row_gap: f32,
    ms_to_x: &dyn Fn(f32) -> f32,
    selected_name: Option<&str>,
    hover_pos: Option<Pos2>,
    clicked: bool,
    hovered_tooltip: &mut Option<String>,
    zoom_target: &mut Option<(String, f32, f32)>,
) {
    let y = area.top() + span.depth as f32 * (row_h + row_gap);
    if y + row_h > area.bottom() + 1.0 {
        return;
    }
    let x0 = ms_to_x(span.start_ms);
    let x1 = ms_to_x(span.start_ms + span.duration_ms).max(x0 + 3.0);
    if x1 < area.left() || x0 > area.right() {
        return;
    }
    let r = Rect::from_min_max(
        Pos2::new(x0.max(area.left()), y),
        Pos2::new(x1.min(area.right()), (y + row_h).min(area.bottom())),
    );
    if r.width() < 1.5 || r.height() < 4.0 {
        return;
    }
    let col = span_category_color(span.category);
    let is_sel = selected_name == Some(span.name.as_str());
    painter.rect_filled(r, CornerRadius::same(2), col);
    painter.rect_stroke(
        r,
        CornerRadius::same(2),
        Stroke::new(
            if is_sel { 1.4 } else { 0.8 },
            if is_sel {
                Color32::WHITE
            } else {
                Color32::from_rgba_unmultiplied(0x0F, 0x12, 0x18, 0xB0)
            },
        ),
        StrokeKind::Inside,
    );

    if r.width() > 30.0 {
        let label = if r.width() > 92.0 {
            format!("{} ({:.2}ms)", span.name, span.duration_ms)
        } else {
            span.name.clone()
        };
        let clip = painter.with_clip_rect(r.shrink2(egui::vec2(3.0, 0.0)));
        clip.text(
            Pos2::new(r.left() + 4.0, r.center().y),
            Align2::LEFT_CENTER,
            label,
            FontId::monospace(8.5),
            contrasting_text(col),
        );
    }

    if let Some(hp) = hover_pos {
        if r.contains(hp) {
            let pct = (span.duration_ms / BUDGET_60HZ_MS) * 100.0;
            *hovered_tooltip = Some(format!(
                "{}\nCategory: {:?} (depth {})\nStart: {:.3} ms  ·  Duration: {:.3} ms\nFrame Budget: {:.1}% of 16.67 ms",
                span.name, span.category, span.depth, span.start_ms, span.duration_ms, pct
            ));
            if clicked {
                *zoom_target = Some((span.name.clone(), span.start_ms, span.duration_ms));
            }
        }
    }
}

fn draw_sparkline_card(
    ui: &mut egui::Ui,
    cpu_history: &[f32],
    gpu_history: &[f32],
    width: f32,
    height: f32,
) {
    theme::card_frame().show(ui, |ui| {
        ui.set_width((width - 16.0).max(160.0));
        ui.set_min_height((height - 12.0).max(96.0));
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Frame History")
                    .strong()
                    .size(10.5)
                    .color(theme::TEXT_PRIMARY),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new("■ GPU").size(9.0).color(theme::ACCENT_AMBER));
                ui.label(RichText::new("■ CPU").size(9.0).color(theme::ACCENT_CYAN));
            });
        });
        ui.add_space(2.0);
        let chart_w = (ui.available_width()).max(120.0);
        let chart_h = (height - 42.0).max(64.0);
        let (rect, _) = ui.allocate_exact_size(egui::vec2(chart_w, chart_h), egui::Sense::hover());
        let painter = ui.painter().with_clip_rect(rect);

        painter.rect_filled(rect, CornerRadius::same(4), FLAMEGRAPH_BG);
        painter.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0, theme::BORDER_SUBTLE),
            StrokeKind::Inside,
        );

        let max_cpu = cpu_history.iter().copied().fold(24.0f32, f32::max);
        let max_gpu = gpu_history.iter().copied().fold(16.0f32, f32::max);
        let max_ms = max_cpu.max(max_gpu).clamp(20.0, 120.0);

        for (target_ms, col, lbl) in [
            (
                BUDGET_60HZ_MS,
                Color32::from_rgba_unmultiplied(0x22, 0xC5, 0x5E, 0x70),
                "16.6ms",
            ),
            (
                33.33,
                Color32::from_rgba_unmultiplied(0xF5, 0x9E, 0x0B, 0x60),
                "33.3ms",
            ),
        ] {
            if target_ms <= max_ms {
                let y = rect.bottom() - (target_ms / max_ms) * (rect.height() - 10.0) - 4.0;
                painter.line_segment(
                    [Pos2::new(rect.left() + 3.0, y), Pos2::new(rect.right() - 3.0, y)],
                    Stroke::new(0.8, col),
                );
                painter.text(
                    Pos2::new(rect.left() + 5.0, y - 1.0),
                    Align2::LEFT_BOTTOM,
                    lbl,
                    FontId::monospace(8.5),
                    col,
                );
            }
        }

        draw_spark_line(&painter, rect, cpu_history, max_ms, theme::ACCENT_CYAN);
        draw_spark_line(&painter, rect, gpu_history, max_ms, theme::ACCENT_AMBER);
    });
}

fn draw_spark_line(
    painter: &egui::Painter,
    rect: Rect,
    data: &[f32],
    max_ms: f32,
    color: Color32,
) {
    if data.len() < 2 {
        return;
    }
    let denom = (data.len() - 1).max(1) as f32;
    let pts: Vec<Pos2> = data
        .iter()
        .enumerate()
        .map(|(i, &ms)| {
            let x = rect.left() + 3.0 + (i as f32 / denom) * (rect.width() - 6.0);
            let y = rect.bottom() - (ms / max_ms).clamp(0.0, 1.0) * (rect.height() - 10.0) - 4.0;
            Pos2::new(x, y)
        })
        .collect();
    painter.add(Shape::line(pts, Stroke::new(1.5, color)));
}

#[allow(clippy::too_many_arguments)]
fn draw_gpu_breakdown_card(
    ui: &mut egui::Ui,
    passes: &[GpuPassTiming],
    total_gpu_ms: f32,
    hw_ts: bool,
    adapter_name: &str,
    backend_name: &str,
    width: f32,
    height: f32,
) {
    theme::card_frame().show(ui, |ui| {
        ui.set_width((width - 16.0).max(170.0));
        ui.set_min_height((height - 12.0).max(96.0));
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("GPU Pass Breakdown")
                    .strong()
                    .size(10.5)
                    .color(theme::TEXT_PRIMARY),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(if hw_ts { "HW TS" } else { "SW" })
                        .monospace()
                        .size(9.0)
                        .strong()
                        .color(if hw_ts {
                            theme::ACCENT_GREEN
                        } else {
                            theme::ACCENT_AMBER
                        }),
                );
            });
        });
        ui.add_space(2.0);

        let mut ranked: Vec<&GpuPassTiming> = passes.iter().collect();
        ranked.sort_by(|a, b| {
            b.duration_ms
                .partial_cmp(&a.duration_ms)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let bar_denom = ranked
            .first()
            .map(|p| p.duration_ms.max(0.001))
            .unwrap_or(1.0);

        if ranked.is_empty() {
            ui.label(
                RichText::new("No GPU passes recorded yet.")
                    .size(9.5)
                    .color(theme::TEXT_DIM),
            );
        } else {
            let max_rows = ((height - 52.0) / 14.0).floor().max(4.0) as usize;
            for pass in ranked.into_iter().take(max_rows) {
                let col = gpu_pass_color(&pass.name);
                let pct = if total_gpu_ms > 0.0001 {
                    (pass.duration_ms / total_gpu_ms) * 100.0
                } else {
                    0.0
                };
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    let (sw, _) = ui.allocate_exact_size(egui::vec2(6.0, 8.0), egui::Sense::hover());
                    ui.painter().rect_filled(sw, CornerRadius::same(1), col);
                    ui.add_sized(
                        egui::vec2(88.0, 12.0),
                        egui::Label::new(
                            RichText::new(&pass.name)
                                .monospace()
                                .size(9.0)
                                .color(theme::TEXT_MUTED),
                        )
                        .truncate(),
                    );
                    let bar_w = (ui.available_width() - 84.0).max(24.0);
                    let (br, _) =
                        ui.allocate_exact_size(egui::vec2(bar_w, 8.0), egui::Sense::hover());
                    ui.painter()
                        .rect_filled(br, CornerRadius::same(2), FLAMEGRAPH_BG);
                    let frac = (pass.duration_ms / bar_denom).clamp(0.03, 1.0);
                    ui.painter().rect_filled(
                        Rect::from_min_size(br.min, egui::vec2(br.width() * frac, br.height())),
                        CornerRadius::same(2),
                        col,
                    );
                    ui.label(
                        RichText::new(format!("{:.2}ms {:2.0}%", pass.duration_ms, pct))
                            .monospace()
                            .size(8.8)
                            .color(theme::TEXT_PRIMARY),
                    );
                });
            }
        }
        ui.add_space(2.0);
        ui.add(
            egui::Label::new(
                RichText::new(format!("{adapter_name} ({backend_name})"))
                    .size(8.8)
                    .color(theme::TEXT_DIM),
            )
            .truncate(),
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_aaa_stats_card(
    ui: &mut egui::Ui,
    stats: &aether_render::RenderStats,
    wp_loaded: usize,
    wp_loading: usize,
    nav_polys: usize,
    wasm_modules: usize,
    native_plugins: usize,
    mounted_paks: usize,
    net_summary: &str,
    width: f32,
    height: f32,
) {
    theme::card_frame().show(ui, |ui| {
        ui.set_width((width - 16.0).max(170.0));
        ui.set_min_height((height - 12.0).max(96.0));
        ui.label(
            RichText::new("AAA Pipeline Stats")
                .strong()
                .size(10.5)
                .color(theme::ACCENT_CYAN),
        );
        ui.add_space(2.0);
        ScrollArea::vertical()
            .id_salt("profiler_aaa_stats_scroll")
            .max_height((height - 34.0).max(74.0))
            .auto_shrink([false, true])
            .show(ui, |ui| {
                let rows = [
                    (
                        "Aliasing",
                        format!(
                            "{}/{}",
                            stats.aliased_transient_slots, stats.logical_transient_resources
                        ),
                        theme::ACCENT_TEAL,
                    ),
                    (
                        "Meshlets",
                        format!("{}/{}", stats.meshlets_visible, stats.meshlets_total),
                        theme::ACCENT_VIOLET,
                    ),
                    (
                        "GPU Culled",
                        format!("{}", stats.gpu_culled_instances),
                        theme::ACCENT_AMBER,
                    ),
                    (
                        "Particles",
                        format!("{}", stats.active_particles),
                        Color32::from_rgb(0x38, 0xF2, 0xE6),
                    ),
                    (
                        "Clusters",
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
                        format!("{wp_loaded}L/{wp_loading}P"),
                        theme::ACCENT_TEAL,
                    ),
                    (
                        "Nav Polys",
                        format!("{nav_polys}"),
                        Color32::from_rgb(0x14, 0xE0, 0xFF),
                    ),
                    ("UI Quads", format!("{}", stats.ui_quads), theme::ACCENT_VIOLET),
                    ("WASM Modules", format!("{wasm_modules}"), theme::ACCENT_VIOLET),
                    ("Native Plugins", format!("{native_plugins}"), theme::ACCENT_TEAL),
                    ("Mounted Paks", format!("{mounted_paks}"), theme::ACCENT_AMBER),
                    (
                        "Net Peers / RTT",
                        net_summary.to_string(),
                        if net_summary == "Offline" {
                            theme::TEXT_DIM
                        } else {
                            theme::ACCENT_CYAN
                        },
                    ),
                ];
                for (label, value, col) in rows {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(label).size(9.5).color(theme::TEXT_MUTED));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                RichText::new(value)
                                    .monospace()
                                    .size(9.5)
                                    .strong()
                                    .color(col),
                            );
                        });
                    });
                }
            });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiler_ui_defaults_and_color_mappings_are_distinct() {
        let state = ProfilerUiState::default();
        assert_eq!(state.zoom, 1.0);
        assert_eq!(state.pan_ms, 0.0);
        assert_eq!(state.selected_frame_offset, 0);
        assert!(state.selected_span.is_none());

        assert_ne!(
            span_category_color(SpanCategory::Render),
            span_category_color(SpanCategory::Wasm)
        );
        assert_ne!(
            span_category_color(SpanCategory::Physics),
            span_category_color(SpanCategory::Plugin)
        );
        assert_ne!(gpu_pass_color("ShadowCSM"), gpu_pass_color("Bloom"));
        assert!(choose_grid_step_ms(16.6) >= 1.0);
        assert!(choose_grid_step_ms(1.5) <= 0.5);
    }
}
