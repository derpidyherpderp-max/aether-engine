//! DAW-style vertical Audio Mixer panel with dB faders, live VU meters, Mute/Solo, and audition tones.

use aether_audio::{AudioBus, BusDspSettings};
use egui::{
    Align, Button, Color32, CornerRadius, Layout, Margin, Pos2, Rect, RichText, ScrollArea,
    Slider, Stroke, StrokeKind,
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

/// Renders the Audio Mixer dock tab with DAW channel strips and real-time Bus DSP Rack.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    let is_headless = app.audio.is_headless();
    let total_voices = app.audio.active_voice_count();

    theme::header_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("Audio Mixer & DSP Rack")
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

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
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

    let avail_w = ui.available_width().max(320.0);
    let avail_h = (ui.available_height() - 6.0).max(160.0);
    let fader_h = (avail_h - 134.0).clamp(52.0, 210.0);
    let wide = avail_w >= 760.0;

    if wide {
        let gap = 8.0;
        let rack_w = (avail_w * 0.36).clamp(290.0, 420.0);
        let strips_w = (avail_w - rack_w - gap).max(360.0);
        let col_layout = Layout::top_down(Align::Min);

        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            ui.allocate_ui_with_layout(egui::vec2(strips_w, avail_h), col_layout, |ui| {
                ui.set_max_width(strips_w);
                draw_channel_strips(app, ui, strips_w, fader_h, total_voices);
            });
            ui.allocate_ui_with_layout(egui::vec2(rack_w, avail_h), col_layout, |ui| {
                ui.set_max_width(rack_w);
                ScrollArea::vertical()
                    .id_salt("audio_dsp_rack_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| draw_dsp_rack(app, ui));
            });
        });
    } else {
        ScrollArea::vertical()
            .id_salt("audio_mixer_stacked_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                draw_channel_strips(app, ui, avail_w, fader_h.min(140.0), total_voices);
                ui.add_space(6.0);
                draw_dsp_rack(app, ui);
            });
    }
}

fn draw_channel_strips(
    app: &mut EditorApp,
    ui: &mut egui::Ui,
    container_w: f32,
    fader_h: f32,
    total_voices: usize,
) {
    let n = AudioBus::ALL.len() as f32;
    let strip_w = ((container_w - (n * 18.0 + (n - 1.0) * 8.0 + 10.0)) / n).clamp(96.0, 152.0);

    ScrollArea::horizontal()
        .id_salt("audio_mixer_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;

                for bus in AudioBus::ALL {
                    let accent = bus_accent(bus);
                    let selected = app.selected_audio_bus == bus;
                    let dsp_active = !app.audio.bus_dsp(bus).is_clean();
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
                        .fill(if selected {
                            Color32::from_rgb(0x28, 0x31, 0x45)
                        } else {
                            theme::BG_CARD
                        })
                        .stroke(Stroke::new(
                            if selected { 1.4 } else { 1.0 },
                            if soloed {
                                theme::ACCENT_GOLD
                            } else if muted {
                                theme::ACCENT_RED
                            } else if selected {
                                accent
                            } else {
                                theme::BORDER_SUBTLE
                            },
                        ))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::symmetric(8, 8))
                        .show(ui, |ui| {
                            ui.set_width(strip_w);
                            ui.vertical_centered(|ui| {
                                ui.horizontal(|ui| {
                                    let title_btn = Button::new(
                                        RichText::new(format!("▌ {}", bus.label()))
                                            .strong()
                                            .size(11.5)
                                            .color(if selected { accent } else { theme::TEXT_PRIMARY }),
                                    )
                                    .frame(false);
                                    if ui
                                        .add(title_btn)
                                        .on_hover_text("Select bus for DSP Rack")
                                        .clicked()
                                    {
                                        app.selected_audio_bus = bus;
                                    }
                                    ui.with_layout(
                                        Layout::right_to_left(Align::Center),
                                        |ui| {
                                            theme::badge(
                                                ui,
                                                &format!("{voices}"),
                                                if voices > 0 { accent } else { theme::TEXT_DIM },
                                            );
                                            if dsp_active {
                                                theme::badge(ui, "DSP", theme::ACCENT_TEAL);
                                            }
                                        },
                                    );
                                });

                                ui.add_space(4.0);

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

                                let tone_btn = Button::new(
                                    RichText::new(format!("♪ Test {freq:.0} Hz"))
                                        .size(10.0)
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
                                    app.selected_audio_bus = bus;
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

fn draw_dsp_rack(app: &mut EditorApp, ui: &mut egui::Ui) {
    let active_bus = app.selected_audio_bus;
    let accent = bus_accent(active_bus);
    let mut settings = app.audio.bus_dsp(active_bus);
    let mut dirty = false;

    theme::card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(RichText::new("▌").color(theme::ACCENT_TEAL).strong());
            ui.label(
                RichText::new(format!("Bus DSP Rack · {}", active_bus.label()))
                    .strong()
                    .size(11.5)
                    .color(theme::TEXT_PRIMARY),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let badge_text = if settings.is_clean() { "BYPASS" } else { "ACTIVE" };
                let badge_col = if settings.is_clean() {
                    theme::TEXT_DIM
                } else {
                    theme::ACCENT_TEAL
                };
                theme::badge(ui, badge_text, badge_col);
            });
        });

        ui.add_space(4.0);

        // Bus selector pills
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
            for bus in AudioBus::ALL {
                let b_col = bus_accent(bus);
                let is_sel = bus == active_bus;
                let btn = Button::new(
                    RichText::new(bus.label())
                        .size(10.0)
                        .color(if is_sel { Color32::WHITE } else { theme::TEXT_MUTED }),
                )
                .fill(if is_sel {
                    Color32::from_rgba_unmultiplied(b_col.r(), b_col.g(), b_col.b(), 0x45)
                } else {
                    theme::BG_INPUT
                })
                .stroke(Stroke::new(
                    1.0,
                    if is_sel { b_col } else { theme::BORDER_SUBTLE },
                ));
                if ui.add(btn).clicked() {
                    app.selected_audio_bus = bus;
                }
            }
        });

        ui.add_space(4.0);

        // One-click DSP presets
        ui.label(RichText::new("Presets").size(10.0).color(theme::TEXT_DIM));
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
            for (label, preset) in [
                ("Clean", BusDspSettings::clean()),
                ("Cathedral", BusDspSettings::cathedral_reverb()),
                ("Underwater", BusDspSettings::underwater_muffle()),
                ("Radio", BusDspSettings::radio_comms()),
            ] {
                if ui.small_button(label).clicked() {
                    settings = preset;
                    dirty = true;
                }
            }
        });

        ui.separator();

        // 3-Band Parametric EQ
        ui.label(
            RichText::new("3-Band Parametric EQ")
                .size(10.5)
                .strong()
                .color(accent),
        );
        ui.spacing_mut().slider_width = (ui.available_width() - 108.0).clamp(80.0, 180.0);
        egui::Grid::new("audio_dsp_eq_grid")
            .num_columns(2)
            .spacing([8.0, 3.0])
            .show(ui, |ui| {
                ui.label(RichText::new("Low 120 Hz").size(10.0).color(theme::TEXT_MUTED));
                dirty |= ui
                    .add(Slider::new(&mut settings.eq_low_db, -18.0..=18.0).suffix(" dB").fixed_decimals(1))
                    .changed();
                ui.end_row();
                ui.label(RichText::new("Mid 1 kHz").size(10.0).color(theme::TEXT_MUTED));
                dirty |= ui
                    .add(Slider::new(&mut settings.eq_mid_db, -18.0..=18.0).suffix(" dB").fixed_decimals(1))
                    .changed();
                ui.end_row();
                ui.label(RichText::new("High 6 kHz").size(10.0).color(theme::TEXT_MUTED));
                dirty |= ui
                    .add(Slider::new(&mut settings.eq_high_db, -18.0..=18.0).suffix(" dB").fixed_decimals(1))
                    .changed();
                ui.end_row();
            });

        ui.separator();

        // Low-Pass Filter
        ui.horizontal(|ui| {
            dirty |= ui
                .checkbox(&mut settings.lowpass_enabled, "Low-Pass Filter")
                .changed();
        });
        egui::Grid::new("audio_dsp_lp_grid")
            .num_columns(2)
            .spacing([8.0, 3.0])
            .show(ui, |ui| {
                ui.label(RichText::new("Cutoff").size(10.0).color(theme::TEXT_MUTED));
                dirty |= ui
                    .add_enabled(
                        settings.lowpass_enabled,
                        Slider::new(&mut settings.lowpass_cutoff_hz, 80.0..=20_000.0)
                            .logarithmic(true)
                            .suffix(" Hz")
                            .fixed_decimals(0),
                    )
                    .changed();
                ui.end_row();
                ui.label(RichText::new("Resonance").size(10.0).color(theme::TEXT_MUTED));
                dirty |= ui
                    .add_enabled(
                        settings.lowpass_enabled,
                        Slider::new(&mut settings.lowpass_resonance, 0.0..=0.95).fixed_decimals(2),
                    )
                    .changed();
                ui.end_row();
            });

        ui.separator();

        // Stereo Reverb
        ui.label(
            RichText::new("Stereo Reverb")
                .size(10.5)
                .strong()
                .color(theme::ACCENT_VIOLET),
        );
        egui::Grid::new("audio_dsp_reverb_grid")
            .num_columns(2)
            .spacing([8.0, 3.0])
            .show(ui, |ui| {
                let mut mix_pct = settings.reverb_mix * 100.0;
                ui.label(RichText::new("Mix").size(10.0).color(theme::TEXT_MUTED));
                if ui
                    .add(Slider::new(&mut mix_pct, 0.0..=98.0).suffix(" %").fixed_decimals(0))
                    .changed()
                {
                    settings.reverb_mix = mix_pct / 100.0;
                    dirty = true;
                }
                ui.end_row();

                let mut fb_pct = settings.reverb_feedback * 100.0;
                ui.label(RichText::new("Feedback").size(10.0).color(theme::TEXT_MUTED));
                if ui
                    .add(Slider::new(&mut fb_pct, 0.0..=98.0).suffix(" %").fixed_decimals(0))
                    .changed()
                {
                    settings.reverb_feedback = fb_pct / 100.0;
                    dirty = true;
                }
                ui.end_row();

                let mut damp_pct = settings.reverb_damping * 100.0;
                ui.label(RichText::new("Damping").size(10.0).color(theme::TEXT_MUTED));
                if ui
                    .add(Slider::new(&mut damp_pct, 0.0..=98.0).suffix(" %").fixed_decimals(0))
                    .changed()
                {
                    settings.reverb_damping = damp_pct / 100.0;
                    dirty = true;
                }
                ui.end_row();
            });
    });

    if dirty {
        app.audio.set_bus_dsp(active_bus, settings);
    }
}
