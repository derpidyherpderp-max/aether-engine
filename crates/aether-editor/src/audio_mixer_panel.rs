//! DAW-style vertical Audio Mixer panel with dB faders, live VU meters, Mute/Solo, and audition tones.

use aether_audio::AudioBus;
use egui::{
    Button, Color32, CornerRadius, Margin, Pos2, Rect, RichText, Stroke, StrokeKind,
};

use crate::state::EditorApp;
use crate::theme;

const METER_SEGMENTS: usize = 20;

fn audition_freq_hz(bus: AudioBus) -> f32 {
    match bus {
        AudioBus::Master => 220.0,
        AudioBus::Sfx => 440.0,
        AudioBus::Music => 330.0,
        AudioBus::Ui => 660.0,
    }
}

fn bus_accent(bus: AudioBus) -> Color32 {
    match bus {
        AudioBus::Master => theme::ACCENT_CYAN,
        AudioBus::Sfx => theme::ACCENT_AMBER,
        AudioBus::Music => theme::ACCENT_VIOLET,
        AudioBus::Ui => theme::ACCENT_GREEN,
    }
}

fn draw_vu_meter(ui: &mut egui::Ui, level: f32, width: f32, height: f32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(3), Color32::from_rgb(0x0B, 0x0E, 0x14));
    painter.rect_stroke(
        rect,
        CornerRadius::same(3),
        Stroke::new(1.0, theme::BORDER_SUBTLE),
        StrokeKind::Inside,
    );

    let pad = 3.0;
    let gap = 2.0;
    let inner_h = (rect.height() - pad * 2.0).max(10.0);
    let seg_h = ((inner_h - gap * (METER_SEGMENTS as f32 - 1.0)) / METER_SEGMENTS as f32).max(1.5);
    let inner_w = (rect.width() - pad * 2.0).max(4.0);
    let lit_count = (level.clamp(0.0, 1.0) * METER_SEGMENTS as f32).round() as usize;

    for i in 0..METER_SEGMENTS {
        let y_bottom = rect.bottom() - pad - i as f32 * (seg_h + gap);
        let seg_rect = Rect::from_min_max(
            Pos2::new(rect.left() + pad, y_bottom - seg_h),
            Pos2::new(rect.left() + pad + inner_w, y_bottom),
        );
        let base_col = if i >= METER_SEGMENTS - 3 {
            Color32::from_rgb(0xEF, 0x44, 0x44)
        } else if i >= METER_SEGMENTS - 8 {
            Color32::from_rgb(0xFA, 0xCC, 0x15)
        } else {
            Color32::from_rgb(0x22, 0xC5, 0x5E)
        };
        let fill = if i < lit_count {
            base_col
        } else {
            Color32::from_rgba_unmultiplied(base_col.r(), base_col.g(), base_col.b(), 0x24)
        };
        painter.rect_filled(seg_rect, CornerRadius::same(1), fill);
    }
}

fn draw_fader(
    ui: &mut egui::Ui,
    db: &mut f32,
    accent: Color32,
    width: f32,
    height: f32,
) {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::click_and_drag());
    let min_db = -60.0_f32;
    let max_db = 6.0_f32;
    let knob_h = 12.0;
    let track_top = rect.top() + knob_h * 0.5 + 2.0;
    let track_bottom = rect.bottom() - knob_h * 0.5 - 2.0;
    let track_h = (track_bottom - track_top).max(16.0);

    if resp.double_clicked() {
        *db = 0.0;
    } else if resp.clicked() || resp.dragged() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let norm = ((track_bottom - pos.y) / track_h).clamp(0.0, 1.0);
            *db = min_db + norm * (max_db - min_db);
        }
    }

    let painter = ui.painter();
    let cx = rect.center().x;

    // Subtle dB scale ticks flanking the recessed slot
    for mark in [6.0_f32, 0.0, -12.0, -24.0, -48.0] {
        let t = ((mark - min_db) / (max_db - min_db)).clamp(0.0, 1.0);
        let y = track_bottom - t * track_h;
        let tick_w = if mark == 0.0 { 7.0 } else { 4.5 };
        let tick_col = if mark == 0.0 { accent } else { theme::BORDER_STRONG };
        painter.line_segment(
            [Pos2::new(cx - 10.0 - tick_w, y), Pos2::new(cx - 6.0, y)],
            Stroke::new(1.0, tick_col),
        );
        painter.line_segment(
            [Pos2::new(cx + 6.0, y), Pos2::new(cx + 10.0 + tick_w, y)],
            Stroke::new(1.0, tick_col),
        );
    }

    // Recessed groove slot
    let slot_rect = Rect::from_min_max(
        Pos2::new(cx - 3.0, track_top),
        Pos2::new(cx + 3.0, track_bottom),
    );
    painter.rect_filled(slot_rect, CornerRadius::same(2), Color32::from_rgb(0x0B, 0x0E, 0x14));
    painter.rect_stroke(
        slot_rect,
        CornerRadius::same(2),
        Stroke::new(1.0, theme::BORDER_SUBTLE),
        StrokeKind::Inside,
    );

    // Active fill below cap
    let norm = ((*db - min_db) / (max_db - min_db)).clamp(0.0, 1.0);
    let knob_y = track_bottom - norm * track_h;
    if norm > 0.01 {
        let fill_rect = Rect::from_min_max(
            Pos2::new(cx - 2.0, knob_y),
            Pos2::new(cx + 2.0, track_bottom),
        );
        painter.rect_filled(
            fill_rect,
            CornerRadius::same(1),
            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 0xB8),
        );
    }

    // Tactile metallic fader cap
    let cap_rect = Rect::from_center_size(Pos2::new(cx, knob_y), egui::vec2(26.0, knob_h));
    painter.rect_filled(
        cap_rect.translate(egui::vec2(0.0, 1.5)),
        CornerRadius::same(3),
        Color32::from_black_alpha(110),
    );
    painter.rect_filled(
        cap_rect,
        CornerRadius::same(3),
        if resp.hovered() || resp.dragged() {
            Color32::from_rgb(0x47, 0x55, 0x69)
        } else {
            Color32::from_rgb(0x33, 0x41, 0x55)
        },
    );
    painter.rect_stroke(
        cap_rect,
        CornerRadius::same(3),
        Stroke::new(1.0, if resp.dragged() { accent } else { theme::BORDER_STRONG }),
        StrokeKind::Inside,
    );
    painter.line_segment(
        [Pos2::new(cap_rect.left() + 4.0, knob_y), Pos2::new(cap_rect.right() - 4.0, knob_y)],
        Stroke::new(1.5, accent),
    );
}

/// Renders the Audio Mixer dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    let is_headless = app.audio.is_headless();
    let total_voices = app.audio.active_voice_count();

    theme::header_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("Audio Mixer")
                    .strong()
                    .color(theme::TEXT_PRIMARY)
                    .size(12.0),
            );
            ui.separator();
            if is_headless {
                theme::badge(ui, "Headless Mock", theme::ACCENT_AMBER);
            } else {
                theme::badge(ui, "Hardware", theme::ACCENT_GREEN);
            }
            theme::badge(
                ui,
                &format!(
                    "{total_voices} active voice{}",
                    if total_voices == 1 { "" } else { "s" }
                ),
                if total_voices > 0 {
                    theme::ACCENT_CYAN
                } else {
                    theme::TEXT_MUTED
                },
            );

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let stop_btn = Button::new(
                    RichText::new("■ Stop All")
                        .color(if total_voices > 0 {
                            theme::ACCENT_RED
                        } else {
                            theme::TEXT_MUTED
                        })
                        .size(11.0),
                )
                .fill(theme::BG_CARD)
                .stroke(Stroke::new(
                    1.0,
                    if total_voices > 0 {
                        theme::ACCENT_RED
                    } else {
                        theme::BORDER_SUBTLE
                    },
                ));
                if ui.add(stop_btn).clicked() {
                    app.audio.stop_all();
                    app.set_toast("Stopped all audio voices");
                }
            });
        });
    });

    ui.add_space(5.0);

    let avail_h = (ui.available_height() - 10.0).max(120.0);
    let fader_h = (avail_h - 118.0).clamp(56.0, 220.0);
    // Account for 4 cards * (16px horizontal margin + 2px stroke) + 3 gaps * 8px + 12px outer padding.
    let n = AudioBus::ALL.len() as f32;
    let strip_w = ((ui.available_width() - (n * 18.0 + (n - 1.0) * 8.0 + 16.0)) / n).clamp(96.0, 176.0);

    egui::ScrollArea::horizontal()
        .id_salt("audio_mixer_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.add_space(6.0);
                ui.spacing_mut().item_spacing.x = 8.0;

                for bus in AudioBus::ALL {
                    let accent = bus_accent(bus);
                    let mut db = app.audio.bus_db(bus);
                    let muted = app.audio.is_bus_muted(bus);
                    let soloed = app.audio.is_bus_soloed(bus);
                    let level = app.audio.bus_meter_level(bus);
                    let voices = if bus == AudioBus::Master {
                        total_voices
                    } else {
                        app.audio.active_voices_on_bus(bus)
                    };
                    let freq = audition_freq_hz(bus);

                    egui::Frame::NONE
                        .fill(theme::BG_CARD)
                        .stroke(Stroke::new(
                            1.0,
                            if soloed {
                                theme::ACCENT_GOLD
                            } else if muted {
                                theme::ACCENT_RED
                            } else {
                                theme::BORDER_SUBTLE
                            },
                        ))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::symmetric(8, 8))
                        .show(ui, |ui| {
                            ui.set_width(strip_w);
                            ui.vertical_centered(|ui| {
                                // Channel strip title + accent bar
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("▌").color(accent).strong());
                                    ui.label(
                                        RichText::new(bus.label())
                                            .strong()
                                            .size(12.0)
                                            .color(theme::TEXT_PRIMARY),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            theme::badge(
                                                ui,
                                                &format!("{voices}"),
                                                if voices > 0 { accent } else { theme::TEXT_DIM },
                                            );
                                        },
                                    );
                                });

                                ui.add_space(4.0);

                                // Custom DAW vertical fader + segmented VU peak meter
                                let before_db = db;
                                ui.horizontal(|ui| {
                                    let pad = ((ui.available_width() - 68.0) * 0.5).max(4.0);
                                    ui.add_space(pad);
                                    draw_fader(ui, &mut db, accent, 38.0, fader_h);
                                    ui.add_space(10.0);
                                    draw_vu_meter(ui, level, 18.0, fader_h);
                                });
                                if (db - before_db).abs() > 1e-4 {
                                    app.audio.set_bus_db(bus, db);
                                }

                                ui.add_space(4.0);

                                let db_text = if db <= -59.9 {
                                    "-∞ dB".to_string()
                                } else {
                                    format!("{db:+.1} dB")
                                };
                                ui.label(
                                    RichText::new(db_text)
                                        .monospace()
                                        .size(10.5)
                                        .color(theme::TEXT_MUTED),
                                );

                                ui.add_space(4.0);

                                // Mute / Solo row
                                ui.horizontal(|ui| {
                                    let bw = ((ui.available_width() - 6.0) * 0.5).max(34.0);
                                    let m_btn = Button::new(
                                        RichText::new("M")
                                            .strong()
                                            .size(11.0)
                                            .color(if muted { Color32::WHITE } else { theme::TEXT_MUTED }),
                                    )
                                    .fill(if muted {
                                        Color32::from_rgb(0x99, 0x1B, 0x1B)
                                    } else {
                                        theme::BG_BASE
                                    })
                                    .stroke(Stroke::new(
                                        1.0,
                                        if muted { theme::ACCENT_RED } else { theme::BORDER_SUBTLE },
                                    ))
                                    .min_size(egui::vec2(bw, 22.0));
                                    if ui.add(m_btn).on_hover_text("Mute bus").clicked() {
                                        app.audio.set_bus_mute(bus, !muted);
                                    }

                                    let s_btn = Button::new(
                                        RichText::new("S")
                                            .strong()
                                            .size(11.0)
                                            .color(if soloed { Color32::BLACK } else { theme::TEXT_MUTED }),
                                    )
                                    .fill(if soloed {
                                        theme::ACCENT_GOLD
                                    } else {
                                        theme::BG_BASE
                                    })
                                    .stroke(Stroke::new(
                                        1.0,
                                        if soloed {
                                            theme::ACCENT_GOLD
                                        } else {
                                            theme::BORDER_SUBTLE
                                        },
                                    ))
                                    .min_size(egui::vec2(bw, 22.0));
                                    if ui.add(s_btn).on_hover_text("Solo bus").clicked() {
                                        app.audio.set_bus_solo(bus, !soloed);
                                    }
                                });

                                ui.add_space(4.0);

                                // Test tone audition button
                                let tone_btn = Button::new(
                                    RichText::new(format!("♪ Test {freq:.0} Hz"))
                                        .size(10.5)
                                        .color(accent),
                                )
                                .fill(Color32::from_rgba_unmultiplied(
                                    accent.r(),
                                    accent.g(),
                                    accent.b(),
                                    0x20,
                                ))
                                .stroke(Stroke::new(
                                    1.0,
                                    Color32::from_rgba_unmultiplied(
                                        accent.r(),
                                        accent.g(),
                                        accent.b(),
                                        0x88,
                                    ),
                                ))
                                .min_size(egui::vec2(ui.available_width(), 22.0));
                                if ui.add(tone_btn).clicked() {
                                    match app.audio.play_test_tone(bus, freq, 0.45) {
                                        Ok(_) => {
                                            app.console.info(
                                                "audio",
                                                format!("Audition {} ({freq:.0} Hz)", bus.label()),
                                            );
                                        }
                                        Err(e) => {
                                            app.console.warn("audio", format!("Test tone failed: {e}"));
                                        }
                                    }
                                }
                            });
                        });
                }
            });
        });
}
