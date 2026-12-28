//! Monospace Rhai script editor with line-number gutter, compile badge, and hot-reload.

use aether_assets::AssetKind;
use aether_scripting::RhaiScriptRuntime;
use egui::{Button, Color32, ComboBox, FontId, Margin, RichText, ScrollArea, Stroke, TextEdit};

use crate::state::EditorApp;
use crate::theme;

/// Renders the Script Editor dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    let mut reload = false;
    let mut load_demo = false;
    let mut open_asset: Option<String> = None;

    let script_files: Vec<String> = app
        .assets
        .entries_of_kind(AssetKind::Script)
        .into_iter()
        .map(|e| e.rel_path.clone())
        .collect();

    theme::header_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ComboBox::from_id_salt("script_selector_combo")
                .width(190.0)
                .selected_text(&app.script_editor.key)
                .show_ui(ui, |ui| {
                    for s in &script_files {
                        if ui.selectable_label(*s == app.script_editor.key, s).clicked() {
                            open_asset = Some(s.clone());
                        }
                    }
                    if script_files.is_empty() {
                        ui.label(RichText::new("No .rhai files in assets/").color(theme::TEXT_DIM));
                    }
                });

            if ui
                .add(
                    Button::new(RichText::new("⟳ Save & Hot-Reload").color(theme::ACCENT_GREEN).strong())
                        .fill(theme::ACCENT_GREEN_DIM)
                        .stroke(Stroke::new(1.0, theme::ACCENT_GREEN)),
                )
                .clicked()
            {
                reload = true;
            }
            if ui.button("Demo Script").clicked() {
                load_demo = true;
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let col = if app.script_editor.last_error.is_some() {
                    theme::ACCENT_RED
                } else {
                    theme::ACCENT_GREEN
                };
                theme::badge(ui, &app.script_editor.status_msg, col);
            });
        });
    });

    if let Some(rel) = open_asset {
        app.open_script(&rel);
    }
    if load_demo {
        app.script_editor.code = RhaiScriptRuntime::demo_orbit_light_source().to_string();
        app.script_editor.dirty = true;
        reload = true;
    }
    if reload {
        app.save_and_reload_script();
    }

    let err_h = if app.script_editor.last_error.is_some() {
        44.0
    } else {
        0.0
    };
    let footer_h = 22.0;
    let body_h = (ui.available_height() - err_h - footer_h).max(80.0);

    egui::Frame::NONE
        .fill(theme::BG_INPUT)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .inner_margin(Margin::same(6))
        .show(ui, |ui| {
            ScrollArea::both()
                .id_salt("rhai_code_scroll")
                .max_height(body_h)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.horizontal_top(|ui| {
                        let line_count = app.script_editor.code.lines().count().max(1);
                        let mut gutter = String::with_capacity(line_count * 5);
                        for i in 1..=line_count {
                            gutter.push_str(&format!("{i:>3}\n"));
                        }
                        ui.add(
                            egui::Label::new(
                                RichText::new(gutter)
                                    .font(FontId::monospace(12.5))
                                    .color(theme::TEXT_DIM),
                            )
                            .selectable(false),
                        );

                        let edit_w = (ui.available_width() - 6.0).max(200.0);
                        let resp = ui.add_sized(
                            egui::vec2(edit_w, body_h.max(line_count as f32 * 16.5)),
                            TextEdit::multiline(&mut app.script_editor.code)
                                .font(FontId::monospace(12.5))
                                .code_editor()
                                .desired_width(edit_w)
                                .lock_focus(true)
                                .frame(egui::Frame::NONE),
                        );
                        if resp.changed() {
                            app.script_editor.dirty = true;
                        }
                    });
                });
        });

    if let Some(ref err) = app.script_editor.last_error {
        egui::Frame::NONE
            .fill(Color32::from_rgb(0x2D, 0x12, 0x16))
            .stroke(Stroke::new(1.0, theme::ACCENT_RED))
            .inner_margin(Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.label(
                    RichText::new(format!("✖ {err}"))
                        .monospace()
                        .size(11.0)
                        .color(Color32::from_rgb(0xFC, 0xA5, 0xA5)),
                );
            });
    }

    ui.label(
        RichText::new("API: ctx.pos() · ctx.set_pos(v) · ctx.translate(d) · ctx.rotate_y(deg) · ctx.apply_impulse(v) · ctx.elapsed() · ctx.is_key_down(k)")
            .monospace()
            .size(10.0)
            .color(theme::TEXT_DIM),
    );
}
