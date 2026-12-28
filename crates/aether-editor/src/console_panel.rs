//! Filterable Console log viewer backed by `ConsoleLogBuffer`.

use aether_core::LogLevel;
use egui::{Color32, RichText, ScrollArea, TextEdit};

use crate::state::EditorApp;
use crate::theme;

/// Renders the Console dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    let entries = app.console.entries();
    let (mut n_info, mut n_warn, mut n_err) = (0usize, 0usize, 0usize);
    for e in &entries {
        match e.level {
            LogLevel::Info => n_info += 1,
            LogLevel::Warn => n_warn += 1,
            LogLevel::Error => n_err += 1,
        }
    }

    ui.horizontal(|ui| {
        if ui.button("Clear").clicked() {
            app.console.clear();
        }
        ui.separator();
        ui.checkbox(&mut app.console_state.show_info, RichText::new(format!("Info ({n_info})")).color(theme::ACCENT_CYAN));
        ui.checkbox(&mut app.console_state.show_warn, RichText::new(format!("Warn ({n_warn})")).color(theme::ACCENT_AMBER));
        ui.checkbox(&mut app.console_state.show_error, RichText::new(format!("Error ({n_err})")).color(theme::ACCENT_RED));
        ui.separator();
        ui.add_sized(
            egui::vec2((ui.available_width() - 95.0).max(80.0), 20.0),
            TextEdit::singleline(&mut app.console_state.search).hint_text("Filter logs..."),
        );
        ui.checkbox(&mut app.console_state.auto_scroll, "Tail");
    });

    ui.separator();

    let search = app.console_state.search.trim().to_ascii_lowercase();
    ScrollArea::vertical()
        .id_salt("console_log_scroll")
        .auto_shrink([false, false])
        .stick_to_bottom(app.console_state.auto_scroll)
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            for entry in entries {
                let show = match entry.level {
                    LogLevel::Info => app.console_state.show_info,
                    LogLevel::Warn => app.console_state.show_warn,
                    LogLevel::Error => app.console_state.show_error,
                };
                if !show {
                    continue;
                }
                if !search.is_empty()
                    && !entry.message.to_ascii_lowercase().contains(&search)
                    && !entry.source.to_ascii_lowercase().contains(&search)
                {
                    continue;
                }

                let (lvl_text, col) = match entry.level {
                    LogLevel::Info => ("INFO", theme::ACCENT_CYAN),
                    LogLevel::Warn => ("WARN", theme::ACCENT_AMBER),
                    LogLevel::Error => ("ERR ", theme::ACCENT_RED),
                };

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("{:6.2}s", entry.timestamp_secs))
                            .monospace()
                            .size(10.5)
                            .color(theme::TEXT_DIM),
                    );
                    ui.label(
                        RichText::new(lvl_text)
                            .monospace()
                            .size(10.5)
                            .strong()
                            .color(col),
                    );
                    ui.label(
                        RichText::new(format!("[{}]", entry.source))
                            .monospace()
                            .size(10.5)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.label(
                        RichText::new(&entry.message)
                            .monospace()
                            .size(11.0)
                            .color(if entry.level == LogLevel::Error {
                                Color32::from_rgb(0xFC, 0xA5, 0xA5)
                            } else {
                                theme::TEXT_PRIMARY
                            }),
                    );
                });
            }
        });
}
