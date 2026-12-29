//! Multi-platform Export Pipeline and `.aetherpak` Virtual Bundle Inspector panel.

use std::path::{Path, PathBuf};

use aether_export::{
    probe_target_toolchain, ExportConfig, ExportPipeline, ExportProfile, ExportReport,
    ExportTarget, PakCompressionPreset, ToolchainReadiness,
};
use aether_pak::{CompressionMethod, PakArchive, PakBuilder, PakEntryMeta, PakStats, PakVerifyReport};
use egui::{
    Button, Color32, ComboBox, CornerRadius, DragValue, Grid, Margin, RichText, ScrollArea,
    Stroke, StrokeKind, TextEdit,
};

use crate::state::EditorApp;
use crate::theme;

/// Persistent UI state for the Export & `.aetherpak` studio panel.
pub struct ExportEditorState {
    pub config: ExportConfig,
    pub last_report: Option<ExportReport>,
    pub last_error: Option<String>,
    pub status_msg: String,
    pub pak_inspect_path: String,
    pub inspected_pak: Option<(PakStats, Vec<PakEntryMeta>, Option<PakVerifyReport>)>,
    pub toolchain_cache: Vec<(ExportTarget, ToolchainReadiness)>,
}

impl Default for ExportEditorState {
    fn default() -> Self {
        Self::new(Path::new("assets"))
    }
}

impl ExportEditorState {
    pub fn new(assets_root: &Path) -> Self {
        let mut config = ExportConfig::preset_showcase_linux();
        if !config.assets_dir.is_dir() && assets_root.is_dir() {
            config.assets_dir = assets_root.to_path_buf();
        }
        let demo_scene = config.assets_dir.join("scenes/demo_3d.aether.ron");
        if !config.assets_dir.join(&config.entry_scene).is_file() && demo_scene.is_file() {
            config.entry_scene = "scenes/demo_3d.aether.ron".to_string();
        }

        let toolchain_cache = ExportTarget::ALL
            .into_iter()
            .map(|t| (t, probe_target_toolchain(t)))
            .collect();

        let pak_inspect_path = config
            .output_dir
            .join("game.aetherpak")
            .to_string_lossy()
            .into_owned();

        Self {
            config,
            last_report: None,
            last_error: None,
            status_msg: "Ready".to_string(),
            pak_inspect_path,
            inspected_pak: None,
            toolchain_cache,
        }
    }

    pub fn readiness(&self, target: ExportTarget) -> Option<&ToolchainReadiness> {
        self.toolchain_cache
            .iter()
            .find(|(t, _)| *t == target)
            .map(|(_, r)| r)
    }

    pub fn inspect_pak_at(&mut self, path: &Path) -> bool {
        match PakArchive::open(path) {
            Ok(archive) => {
                let stats = archive.stats();
                let entries = archive.entries().to_vec();
                self.inspected_pak = Some((stats, entries, None));
                self.last_error = None;
                self.status_msg = format!(
                    "Inspected {} ({} entries)",
                    path.display(),
                    stats.entry_count
                );
                true
            }
            Err(err) => {
                self.last_error = Some(format!("Inspect failed: {err}"));
                self.status_msg = "Inspect failed".to_string();
                false
            }
        }
    }

    pub fn verify_pak_at(&mut self, path: &Path) -> bool {
        match PakArchive::open(path).and_then(|a| {
            let stats = a.stats();
            let entries = a.entries().to_vec();
            let report = a.verify_all()?;
            Ok((stats, entries, report))
        }) {
            Ok((stats, entries, report)) => {
                let ok = report.ok;
                let verified = report.verified_entries;
                self.status_msg = if ok {
                    format!("CRC32 verified {verified}/{} entries", stats.entry_count)
                } else {
                    format!(
                        "CRC32 failed ({} error(s))",
                        report.errors.len()
                    )
                };
                self.last_error = if ok {
                    None
                } else {
                    Some(report.errors.join("; "))
                };
                self.inspected_pak = Some((stats, entries, Some(report)));
                ok
            }
            Err(err) => {
                self.last_error = Some(format!("Verify failed: {err}"));
                self.status_msg = "Verify failed".to_string();
                false
            }
        }
    }

    fn apply_preset(&mut self, mut preset: ExportConfig, assets_root: &Path) {
        if !preset.assets_dir.is_dir() && assets_root.is_dir() {
            preset.assets_dir = assets_root.to_path_buf();
        }
        if !preset.assets_dir.join(&preset.entry_scene).is_file()
            && preset.assets_dir.join("scenes/demo_3d.aether.ron").is_file()
        {
            preset.entry_scene = "scenes/demo_3d.aether.ron".to_string();
        }
        self.pak_inspect_path = preset
            .output_dir
            .join("game.aetherpak")
            .to_string_lossy()
            .into_owned();
        self.config = preset;
        self.last_error = None;
    }
}

fn format_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
    }
}

fn target_short_title(target: ExportTarget) -> &'static str {
    match target {
        ExportTarget::LinuxX64 => "Linux x64",
        ExportTarget::WindowsX64 => "Windows x64",
        ExportTarget::MacOsArm64 => "macOS ARM64",
        ExportTarget::MacOsX64 => "macOS x64",
        ExportTarget::WebAssemblyWebGpu => "WebAssembly / WebGPU",
    }
}

fn target_accent(target: ExportTarget) -> Color32 {
    match target {
        ExportTarget::LinuxX64 => theme::ACCENT_CYAN,
        ExportTarget::WindowsX64 => Color32::from_rgb(0x60, 0xA5, 0xFA),
        ExportTarget::MacOsArm64 => theme::ACCENT_VIOLET,
        ExportTarget::MacOsX64 => theme::ACCENT_MAGENTA,
        ExportTarget::WebAssemblyWebGpu => theme::ACCENT_TEAL,
    }
}

fn readiness_badge(readiness: &ToolchainReadiness) -> (&'static str, Color32, String) {
    match readiness {
        ToolchainReadiness::Ready { detail } => ("READY", theme::ACCENT_GREEN, detail.clone()),
        ToolchainReadiness::MissingRustupTarget {
            install_cmd, ..
        } => (
            "TARGET MISSING",
            theme::ACCENT_AMBER,
            format!("Run: {install_cmd}"),
        ),
        ToolchainReadiness::CrossLinkerNeeded { notes, .. } => {
            ("CROSS-LINKER", theme::ACCENT_VIOLET, notes.clone())
        }
    }
}

fn compression_badge(method: CompressionMethod) -> (&'static str, Color32) {
    match method {
        CompressionMethod::Store => ("STORE", theme::TEXT_MUTED),
        CompressionMethod::Lz4 => ("LZ4", theme::ACCENT_CYAN),
        CompressionMethod::Deflate => ("DEFL", theme::ACCENT_TEAL),
    }
}

/// Renders the Export & `.aetherpak` dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    let assets_root = app.assets_root.clone();
    let mounted_count = app.assets.mounted_paks().len();

    // Top bar
    theme::header_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            theme::badge(ui, "EXPORT", theme::ACCENT_CYAN);
            ui.label(
                RichText::new("Multi-Platform Export & .aetherpak")
                    .strong()
                    .size(12.5)
                    .color(theme::TEXT_PRIMARY),
            );
            ui.separator();
            if ui.small_button("Linux Preset").clicked() {
                app.export_editor
                    .apply_preset(ExportConfig::preset_showcase_linux(), &assets_root);
                app.export_editor.status_msg = "Applied Linux x64 preset".to_string();
            }
            if ui.small_button("WebGPU Preset").clicked() {
                app.export_editor
                    .apply_preset(ExportConfig::preset_showcase_webgpu(), &assets_root);
                app.export_editor.status_msg = "Applied WebGPU preset".to_string();
            }
            if ui.small_button("Save .export.ron").clicked() {
                let slug = app.export_editor.config.app_slug();
                let preset_path = PathBuf::from(format!("exports/{slug}.export.ron"));
                match app.export_editor.config.save_ron(&preset_path) {
                    Ok(()) => {
                        let msg = format!("Saved preset to {}", preset_path.display());
                        app.export_editor.status_msg = msg.clone();
                        app.export_editor.last_error = None;
                        app.console.info("export", msg.clone());
                        app.set_toast(msg);
                    }
                    Err(e) => {
                        let msg = format!("Save preset failed: {e}");
                        app.export_editor.last_error = Some(msg.clone());
                        app.console.error("export", msg);
                    }
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if mounted_count > 0 {
                    theme::badge(
                        ui,
                        &format!("VFS: {mounted_count} PAK"),
                        theme::ACCENT_GREEN,
                    );
                } else {
                    theme::badge(ui, "VFS: LOOSE", theme::TEXT_DIM);
                }
                ui.label(
                    RichText::new(&app.export_editor.status_msg)
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
            });
        });
    });

    ui.add_space(6.0);

    let total_w = ui.available_width();
    let total_h = ui.available_height().max(180.0);
    let stacked = total_w < 760.0;

    if stacked {
        ScrollArea::vertical()
            .id_salt("export_panel_stacked_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                show_targets_column(app, ui, total_w);
                ui.add_space(8.0);
                show_config_column(app, ui, total_w);
                ui.add_space(8.0);
                show_inspector_column(app, ui, total_w, 260.0);
            });
        return;
    }

    let gap = 8.0;
    let left_w = (total_w * 0.24).clamp(195.0, 270.0);
    let right_w = ((total_w - left_w - gap * 2.0) * 0.50).max(260.0);
    let mid_w = (total_w - left_w - right_w - gap * 2.0).max(260.0);

    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = gap;

        ui.allocate_ui_with_layout(
            egui::vec2(left_w, total_h),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ScrollArea::vertical()
                    .id_salt("export_targets_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        show_targets_column(app, ui, left_w - 6.0);
                    });
            },
        );

        ui.allocate_ui_with_layout(
            egui::vec2(mid_w, total_h),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ScrollArea::vertical()
                    .id_salt("export_config_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        show_config_column(app, ui, mid_w - 6.0);
                    });
            },
        );

        ui.allocate_ui_with_layout(
            egui::vec2(right_w, total_h),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                show_inspector_column(app, ui, right_w - 4.0, total_h);
            },
        );
    });
}

fn show_targets_column(app: &mut EditorApp, ui: &mut egui::Ui, width: f32) {
    ui.label(
        RichText::new("Target Platforms")
            .strong()
            .size(11.5)
            .color(theme::TEXT_PRIMARY),
    );
    ui.add_space(4.0);

    let selected = app.export_editor.config.target;
    for target in ExportTarget::ALL {
        let is_selected = target == selected;
        let accent = target_accent(target);
        let fill = if is_selected {
            Color32::from_rgb(0x1D, 0x2A, 0x3C)
        } else {
            theme::BG_CARD
        };
        let stroke = Stroke::new(
            if is_selected { 1.5 } else { 1.0 },
            if is_selected { accent } else { theme::BORDER_SUBTLE },
        );
        let readiness = app.export_editor.readiness(target).cloned();

        let resp = egui::Frame::NONE
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(5))
            .inner_margin(Margin::symmetric(9, 7))
            .show(ui, |ui| {
                ui.set_width((width - 20.0).max(140.0));
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(target_short_title(target))
                            .strong()
                            .size(11.5)
                            .color(if is_selected {
                                Color32::WHITE
                            } else {
                                theme::TEXT_PRIMARY
                            }),
                    );
                    if target == ExportTarget::host_native() {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                RichText::new("HOST")
                                    .size(9.0)
                                    .strong()
                                    .color(theme::ACCENT_CYAN),
                            );
                        });
                    }
                });
                ui.label(
                    RichText::new(target.triple())
                        .monospace()
                        .size(9.5)
                        .color(theme::TEXT_MUTED),
                );
                ui.add_space(3.0);
                if let Some(ref r) = readiness {
                    let (tag, col, detail) = readiness_badge(r);
                    ui.horizontal(|ui| {
                        theme::badge(ui, tag, col);
                    });
                    ui.add(
                        egui::Label::new(
                            RichText::new(&detail)
                                .size(9.5)
                                .color(theme::TEXT_DIM),
                        )
                        .truncate(),
                    )
                    .on_hover_text(detail);
                }
            })
            .response
            .interact(egui::Sense::click());

        if resp.clicked() {
            app.export_editor.config.target = target;
            app.export_editor.config.output_dir =
                PathBuf::from(format!("exports/{}", target.short_id()));
            if target == ExportTarget::WebAssemblyWebGpu {
                app.export_editor.config.compression = PakCompressionPreset::CompactDeflate;
                app.export_editor.config.compile_binary = false;
            }
            app.export_editor.pak_inspect_path = app
                .export_editor
                .config
                .output_dir
                .join("game.aetherpak")
                .to_string_lossy()
                .into_owned();
        }
        ui.add_space(5.0);
    }
}

fn show_config_column(app: &mut EditorApp, ui: &mut egui::Ui, width: f32) {
    ui.label(
        RichText::new("Build & Bundle Configuration")
            .strong()
            .size(11.5)
            .color(theme::TEXT_PRIMARY),
    );
    ui.add_space(4.0);

    let mut run_export = false;
    let mut run_pack = false;

    theme::card_frame().show(ui, |ui| {
        ui.set_width((width - 18.0).max(200.0));
        let mut assets_str = app
            .export_editor
            .config
            .assets_dir
            .to_string_lossy()
            .into_owned();
        let mut out_str = app
            .export_editor
            .config
            .output_dir
            .to_string_lossy()
            .into_owned();

        Grid::new("export_config_form")
            .num_columns(2)
            .spacing([8.0, 5.0])
            .show(ui, |ui| {
                ui.label(RichText::new("App Name").size(10.5).color(theme::TEXT_MUTED));
                ui.add_sized(
                    egui::vec2((width - 122.0).max(110.0), 20.0),
                    TextEdit::singleline(&mut app.export_editor.config.app_name),
                );
                ui.end_row();

                ui.label(RichText::new("App ID").size(10.5).color(theme::TEXT_MUTED));
                ui.add_sized(
                    egui::vec2((width - 122.0).max(110.0), 20.0),
                    TextEdit::singleline(&mut app.export_editor.config.app_id),
                );
                ui.end_row();

                ui.label(RichText::new("Entry Scene").size(10.5).color(theme::TEXT_MUTED));
                ui.add_sized(
                    egui::vec2((width - 122.0).max(110.0), 20.0),
                    TextEdit::singleline(&mut app.export_editor.config.entry_scene),
                );
                ui.end_row();

                ui.label(RichText::new("Assets Dir").size(10.5).color(theme::TEXT_MUTED));
                if ui
                    .add_sized(
                        egui::vec2((width - 122.0).max(110.0), 20.0),
                        TextEdit::singleline(&mut assets_str),
                    )
                    .changed()
                {
                    app.export_editor.config.assets_dir = PathBuf::from(assets_str);
                }
                ui.end_row();

                ui.label(RichText::new("Output Dir").size(10.5).color(theme::TEXT_MUTED));
                if ui
                    .add_sized(
                        egui::vec2((width - 122.0).max(110.0), 20.0),
                        TextEdit::singleline(&mut out_str),
                    )
                    .changed()
                {
                    app.export_editor.config.output_dir = PathBuf::from(out_str);
                }
                ui.end_row();

                ui.label(RichText::new("Profile").size(10.5).color(theme::TEXT_MUTED));
                ComboBox::from_id_salt("export_profile_combo")
                    .width((width - 122.0).max(110.0))
                    .selected_text(app.export_editor.config.profile.label())
                    .show_ui(ui, |ui| {
                        for profile in ExportProfile::ALL {
                            ui.selectable_value(
                                &mut app.export_editor.config.profile,
                                profile,
                                profile.label(),
                            );
                        }
                    });
                ui.end_row();

                ui.label(RichText::new("Compression").size(10.5).color(theme::TEXT_MUTED));
                ComboBox::from_id_salt("export_compression_combo")
                    .width((width - 122.0).max(110.0))
                    .selected_text(app.export_editor.config.compression.label())
                    .show_ui(ui, |ui| {
                        for comp in PakCompressionPreset::ALL {
                            ui.selectable_value(
                                &mut app.export_editor.config.compression,
                                comp,
                                comp.label(),
                            );
                        }
                    });
                ui.end_row();

                ui.label(RichText::new("Window").size(10.5).color(theme::TEXT_MUTED));
                ui.horizontal(|ui| {
                    ui.add(
                        DragValue::new(&mut app.export_editor.config.window_width)
                            .range(320..=7680)
                            .speed(10.0),
                    );
                    ui.label(RichText::new("×").color(theme::TEXT_DIM));
                    ui.add(
                        DragValue::new(&mut app.export_editor.config.window_height)
                            .range(240..=4320)
                            .speed(10.0),
                    );
                });
                ui.end_row();
            });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.checkbox(&mut app.export_editor.config.fullscreen, "Fullscreen");
            ui.checkbox(
                &mut app.export_editor.config.compile_binary,
                "Compile / Bundle Binary",
            );
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            let export_btn = Button::new(
                RichText::new("Export Target Bundle")
                    .strong()
                    .size(11.5)
                    .color(Color32::WHITE),
            )
            .fill(theme::ACCENT_CYAN_DIM)
            .stroke(Stroke::new(1.2, theme::ACCENT_CYAN))
            .min_size(egui::vec2(148.0, 26.0));
            if ui.add(export_btn).clicked() {
                run_export = true;
            }
            let pack_btn = Button::new(
                RichText::new("Pack .aetherpak")
                    .size(11.5)
                    .color(theme::TEXT_PRIMARY),
            )
            .fill(theme::BG_CARD_HOVER)
            .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
            .min_size(egui::vec2(114.0, 26.0));
            if ui.add(pack_btn).clicked() {
                run_pack = true;
            }
        });
    });

    if run_export {
        let cfg = app.export_editor.config.clone();
        match ExportPipeline::export(&cfg) {
            Ok(report) => {
                let pak_str = report.pak_path.to_string_lossy().into_owned();
                let msg = format!(
                    "Exported {} ({}, {:.1}% saved, {:.0}ms)",
                    report.target.short_id(),
                    format_bytes(report.pak_stats.archive_size_bytes),
                    report.pak_stats.savings_percent(),
                    report.duration_ms
                );
                app.export_editor.pak_inspect_path = pak_str;
                app.export_editor.inspect_pak_at(&report.pak_path);
                if let Some((_, _, ref mut v)) = app.export_editor.inspected_pak {
                    *v = Some(report.verify_report.clone());
                }
                app.export_editor.last_report = Some(report);
                app.export_editor.last_error = None;
                app.export_editor.status_msg = msg.clone();
                app.console.info("export", msg.clone());
                app.set_toast(msg);
            }
            Err(err) => {
                let msg = err.to_string();
                app.export_editor.last_error = Some(msg.clone());
                app.export_editor.status_msg = "Export failed".to_string();
                app.console.error("export", msg);
            }
        }
    }

    if run_pack {
        let assets_dir = app.export_editor.config.assets_dir.clone();
        let out_dir = app.export_editor.config.output_dir.clone();
        let pak_path = out_dir.join("game.aetherpak");
        let method = app.export_editor.config.compression.to_method();
        let mut builder = PakBuilder::new();
        let res = builder
            .add_directory(&assets_dir, method)
            .and_then(|_| builder.write_to_file(&pak_path))
            .and_then(|_| {
                let archive = PakArchive::open(&pak_path)?;
                let stats = archive.stats();
                let entries = archive.entries().to_vec();
                let verify = archive.verify_all()?;
                Ok((stats, entries, verify))
            });
        match res {
            Ok((stats, entries, verify)) => {
                let msg = format!(
                    "Packed {} entries -> {} ({:.1}% saved)",
                    stats.entry_count,
                    format_bytes(stats.archive_size_bytes),
                    stats.savings_percent()
                );
                app.export_editor.pak_inspect_path = pak_path.to_string_lossy().into_owned();
                app.export_editor.inspected_pak = Some((stats, entries, Some(verify)));
                app.export_editor.last_error = None;
                app.export_editor.status_msg = msg.clone();
                app.console.info("pak", msg.clone());
                app.set_toast(msg);
            }
            Err(err) => {
                let msg = format!("Pack failed: {err}");
                app.export_editor.last_error = Some(msg.clone());
                app.export_editor.status_msg = "Pack failed".to_string();
                app.console.error("pak", msg);
            }
        }
    }

    if let Some(ref err) = app.export_editor.last_error {
        ui.add_space(6.0);
        egui::Frame::NONE
            .fill(Color32::from_rgb(0x3B, 0x16, 0x1A))
            .stroke(Stroke::new(1.0, theme::ACCENT_RED))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::symmetric(8, 5))
            .show(ui, |ui| {
                ui.set_width((width - 18.0).max(200.0));
                ui.label(RichText::new(err).size(10.5).color(theme::ACCENT_RED));
            });
    }

    if let Some(ref report) = app.export_editor.last_report {
        ui.add_space(6.0);
        theme::card_frame().show(ui, |ui| {
            ui.set_width((width - 18.0).max(200.0));
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Last Export Report")
                        .strong()
                        .size(11.0)
                        .color(theme::TEXT_PRIMARY),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if report.verify_report.ok {
                        theme::badge(ui, "CRC32 Verified", theme::ACCENT_GREEN);
                    } else {
                        theme::badge(ui, "CRC32 Failed", theme::ACCENT_RED);
                    }
                });
            });
            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!(
                        "Size: {}",
                        format_bytes(report.pak_stats.archive_size_bytes)
                    ))
                    .monospace()
                    .size(10.0)
                    .color(theme::ACCENT_CYAN),
                );
                ui.separator();
                ui.label(
                    RichText::new(format!("Saved: {:.1}%", report.pak_stats.savings_percent()))
                        .monospace()
                        .size(10.0)
                        .color(theme::ACCENT_GREEN),
                );
                ui.separator();
                ui.label(
                    RichText::new(format!("Time: {:.0} ms", report.duration_ms))
                        .monospace()
                        .size(10.0)
                        .color(theme::TEXT_MUTED),
                );
            });
            ui.add_space(3.0);
            ui.label(
                RichText::new("Generated Files:")
                    .size(10.0)
                    .color(theme::TEXT_MUTED),
            );
            for file in &report.generated_files {
                ui.label(
                    RichText::new(format!("  • {file}"))
                        .monospace()
                        .size(9.5)
                        .color(theme::TEXT_PRIMARY),
                );
            }
            if !report.warnings.is_empty() {
                ui.add_space(3.0);
                for warn in &report.warnings {
                    ui.label(
                        RichText::new(format!("  ⚠ {warn}"))
                            .size(9.5)
                            .color(theme::ACCENT_AMBER),
                    );
                }
            }
        });
    }
}

fn show_inspector_column(app: &mut EditorApp, ui: &mut egui::Ui, width: f32, height: f32) {
    ui.label(
        RichText::new(".aetherpak Virtual Bundle Inspector")
            .strong()
            .size(11.5)
            .color(theme::TEXT_PRIMARY),
    );
    ui.add_space(4.0);

    let mut do_inspect = false;
    let mut do_verify = false;
    let mut do_mount = false;
    let mut do_unmount = false;

    theme::card_frame().show(ui, |ui| {
        ui.set_width((width - 18.0).max(220.0));
        ui.add_sized(
            egui::vec2((width - 24.0).max(160.0), 20.0),
            TextEdit::singleline(&mut app.export_editor.pak_inspect_path)
                .hint_text("Path to .aetherpak archive..."),
        );
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            if ui.small_button("Inspect").clicked() {
                do_inspect = true;
            }
            if ui.small_button("Verify CRC32").clicked() {
                do_verify = true;
            }
            if ui.small_button("Mount in AssetServer").clicked() {
                do_mount = true;
            }
            if !app.assets.mounted_paks().is_empty() && ui.small_button("Unmount All").clicked() {
                do_unmount = true;
            }
        });
    });

    if do_inspect {
        let p = PathBuf::from(app.export_editor.pak_inspect_path.trim());
        app.export_editor.inspect_pak_at(&p);
    }
    if do_verify {
        let p = PathBuf::from(app.export_editor.pak_inspect_path.trim());
        app.export_editor.verify_pak_at(&p);
    }
    if do_mount {
        let p = PathBuf::from(app.export_editor.pak_inspect_path.trim());
        match app.assets.mount_pak(&p) {
            Ok(stats) => {
                let msg = format!(
                    "Mounted '{}' ({} entries) in VFS",
                    p.display(),
                    stats.entry_count
                );
                app.export_editor.status_msg = msg.clone();
                app.export_editor.last_error = None;
                app.console.info("pak", msg.clone());
                app.set_toast(msg);
                let _ = app.export_editor.inspect_pak_at(&p);
            }
            Err(err) => {
                let msg = format!("Mount failed: {err}");
                app.export_editor.last_error = Some(msg.clone());
                app.console.error("pak", msg);
            }
        }
    }
    if do_unmount {
        app.assets.unmount_all_paks();
        app.export_editor.status_msg = "Unmounted all .aetherpak archives".to_string();
        app.console.info("pak", "Unmounted all VFS archives");
    }

    ui.add_space(6.0);

    if let Some((stats, entries, verify)) = &app.export_editor.inspected_pak {
        theme::card_frame().show(ui, |ui| {
            ui.set_width((width - 18.0).max(220.0));
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!("Entries: {}", stats.entry_count))
                        .monospace()
                        .size(10.0)
                        .color(theme::TEXT_PRIMARY),
                );
                ui.separator();
                ui.label(
                    RichText::new(format!(
                        "Raw: {}",
                        format_bytes(stats.total_uncompressed_bytes)
                    ))
                    .monospace()
                    .size(10.0)
                    .color(theme::TEXT_MUTED),
                );
                ui.separator();
                ui.label(
                    RichText::new(format!("Pak: {}", format_bytes(stats.archive_size_bytes)))
                        .monospace()
                        .size(10.0)
                        .color(theme::ACCENT_CYAN),
                );
                ui.separator();
                ui.label(
                    RichText::new(format!("Saved: {:.1}%", stats.savings_percent()))
                        .monospace()
                        .size(10.0)
                        .color(theme::ACCENT_GREEN),
                );
                if let Some(rep) = verify {
                    if rep.ok {
                        theme::badge(ui, "CRC OK", theme::ACCENT_GREEN);
                    } else {
                        theme::badge(ui, "CRC ERR", theme::ACCENT_RED);
                    }
                }
            });
        });

        ui.add_space(5.0);

        let table_h = (height - 150.0).max(120.0);
        egui::Frame::NONE
            .fill(theme::BG_INPUT)
            .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                ui.set_width((width - 16.0).max(220.0));
                ScrollArea::both()
                    .id_salt("pak_toc_scroll")
                    .max_height(table_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        Grid::new("pak_toc_grid")
                            .striped(true)
                            .spacing([10.0, 3.0])
                            .show(ui, |ui| {
                                for header in ["Path", "Kind", "Comp", "Raw", "Packed", "Ratio"] {
                                    ui.label(
                                        RichText::new(header)
                                            .strong()
                                            .size(10.0)
                                            .color(theme::TEXT_MUTED),
                                    );
                                }
                                ui.end_row();

                                for entry in entries {
                                    let (comp_tag, comp_col) = compression_badge(entry.compression);
                                    let ratio = if entry.uncompressed_size == 0 {
                                        100.0
                                    } else {
                                        (entry.compressed_size as f32
                                            / entry.uncompressed_size as f32)
                                            * 100.0
                                    };
                                    ui.label(
                                        RichText::new(&entry.rel_path)
                                            .monospace()
                                            .size(9.5)
                                            .color(theme::TEXT_PRIMARY),
                                    );
                                    ui.label(
                                        RichText::new(if entry.kind_tag.is_empty() {
                                            "-"
                                        } else {
                                            entry.kind_tag.as_str()
                                        })
                                        .size(9.5)
                                        .color(theme::TEXT_MUTED),
                                    );
                                    ui.label(
                                        RichText::new(comp_tag)
                                            .monospace()
                                            .size(9.5)
                                            .strong()
                                            .color(comp_col),
                                    );
                                    ui.label(
                                        RichText::new(format_bytes(entry.uncompressed_size))
                                            .monospace()
                                            .size(9.5)
                                            .color(theme::TEXT_MUTED),
                                    );
                                    ui.label(
                                        RichText::new(format_bytes(entry.compressed_size))
                                            .monospace()
                                            .size(9.5)
                                            .color(theme::ACCENT_CYAN),
                                    );
                                    ui.label(
                                        RichText::new(format!("{ratio:.0}%"))
                                            .monospace()
                                            .size(9.5)
                                            .color(if ratio < 80.0 {
                                                theme::ACCENT_GREEN
                                            } else {
                                                theme::TEXT_MUTED
                                            }),
                                    );
                                    ui.end_row();
                                }
                            });
                    });
            });
    } else {
        let empty_rect = egui::Frame::NONE
            .fill(theme::BG_INPUT)
            .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::same(16))
            .show(ui, |ui| {
                ui.set_width((width - 36.0).max(200.0));
                ui.vertical_centered(|ui| {
                    ui.add_space(28.0);
                    ui.label(
                        RichText::new("No .aetherpak archive loaded.")
                            .size(11.5)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.label(
                        RichText::new(
                            "Run 'Export Target Bundle' or 'Pack .aetherpak', or enter an archive path and click 'Inspect'.",
                        )
                        .size(10.0)
                        .color(theme::TEXT_DIM),
                    );
                    ui.add_space(28.0);
                });
            })
            .response
            .rect;
        ui.painter().rect_stroke(
            empty_rect,
            CornerRadius::same(4),
            Stroke::new(1.0, theme::BORDER_SUBTLE),
            StrokeKind::Inside,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_editor_state_caches_all_targets_and_inspects_pak() {
        let state = ExportEditorState::new(Path::new("examples/showcase/assets"));
        assert_eq!(state.toolchain_cache.len(), ExportTarget::ALL.len());
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2.0 KiB");
        assert_eq!(format_bytes(2 * 1024 * 1024), "2.00 MiB");

        let tmp_pak = std::env::temp_dir().join(format!(
            "aether_editor_export_test_{}.aetherpak",
            std::process::id()
        ));
        let mut builder = PakBuilder::new();
        builder
            .add_bytes("scenes/test.aether.ron", b"(entities: [])", None, "Scene", CompressionMethod::Lz4)
            .expect("add bytes");
        builder.write_to_file(&tmp_pak).expect("write pak");

        let mut state = state;
        assert!(state.inspect_pak_at(&tmp_pak));
        assert!(state.verify_pak_at(&tmp_pak));
        let (stats, entries, report) = state.inspected_pak.expect("inspected pak populated");
        assert_eq!(stats.entry_count, 1);
        assert_eq!(entries[0].rel_path, "scenes/test.aether.ron");
        assert!(report.expect("verify report").ok);

        let _ = std::fs::remove_file(&tmp_pak);
    }
}
