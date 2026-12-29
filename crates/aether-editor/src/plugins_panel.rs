//! Native Rust hot-reload `dylib` plugins and Wasmtime WASM script sandbox studio panel.

use std::path::PathBuf;

use aether_plugin::{rebuild_plugin_crate, shared_library_filename, PluginId, PluginStatus};
use aether_scripting::{ScriptHost, ScriptValue};
use aether_wasm::{demo_infinite_loop_wat, demo_orbital_beacon_wat, WasmError, WasmModuleFormat};
use egui::{
    Button, Color32, CornerRadius, Grid, Margin, Rect, RichText, ScrollArea, Slider, Stroke,
    TextEdit,
};
use glam::{Vec2, Vec3};
use uuid::Uuid;

use crate::state::EditorApp;
use crate::theme;

const MAX_WASM_MEMORY_BYTES: usize = 16 * 1024 * 1024;
const SANDBOX_TEST_ENTITY_ID: Uuid = Uuid::from_u128(0xAE74_E500_0000_0000_0000_0000_0000_0001);

/// Persistent UI state for the Plugins & WASM dock panel.
pub struct PluginsEditorState {
    pub plugin_path: String,
    pub auto_watch: bool,
    pub wasm_source_key: String,
    pub wasm_code: String,
    pub wasm_fuel_budget: u64,
    pub status_msg: String,
    pub last_error: Option<String>,
    pub last_test_result: Option<String>,
    pub selected_plugin: Option<PluginId>,
}

impl Default for PluginsEditorState {
    fn default() -> Self {
        let filename = shared_library_filename("aether_demo_plugin");
        let packaged = PathBuf::from(&filename);
        let plugins_dir = PathBuf::from("plugins").join(&filename);
        let plugin_path = if packaged.exists() {
            filename
        } else if plugins_dir.exists() {
            format!("plugins/{filename}")
        } else {
            format!("target/debug/{filename}")
        };
        Self {
            plugin_path,
            auto_watch: false,
            wasm_source_key: "scripts/orbital_beacon.wat".to_string(),
            wasm_code: demo_orbital_beacon_wat().to_string(),
            wasm_fuel_budget: 500_000,
            status_msg: "Ready".to_string(),
            last_error: None,
            last_test_result: None,
            selected_plugin: None,
        }
    }
}

/// Lightweight isolated `ScriptHost` used when running sandbox test ticks from the UI.
struct SandboxTestHost {
    pos: Vec3,
    rot_deg: Vec3,
    scale: Vec3,
    dt: f32,
    elapsed: f32,
    signals: Vec<String>,
    logs: Vec<String>,
}

impl SandboxTestHost {
    fn new(dt: f32, elapsed: f32) -> Self {
        Self {
            pos: Vec3::ZERO,
            rot_deg: Vec3::ZERO,
            scale: Vec3::ONE,
            dt,
            elapsed,
            signals: Vec::new(),
            logs: Vec::new(),
        }
    }
}

impl ScriptHost for SandboxTestHost {
    fn entity_id(&self) -> Uuid {
        SANDBOX_TEST_ENTITY_ID
    }
    fn delta_time(&self) -> f32 {
        self.dt
    }
    fn elapsed_time(&self) -> f32 {
        self.elapsed
    }
    fn get_position(&self) -> Vec3 {
        self.pos
    }
    fn set_position(&mut self, pos: Vec3) {
        self.pos = pos;
    }
    fn translate(&mut self, delta: Vec3) {
        self.pos += delta;
    }
    fn get_rotation_euler_deg(&self) -> Vec3 {
        self.rot_deg
    }
    fn set_rotation_euler_deg(&mut self, deg: Vec3) {
        self.rot_deg = deg;
    }
    fn rotate_euler_deg(&mut self, delta_deg: Vec3) {
        self.rot_deg += delta_deg;
    }
    fn get_scale(&self) -> Vec3 {
        self.scale
    }
    fn set_scale(&mut self, scale: Vec3) {
        self.scale = scale;
    }
    fn apply_impulse_3d(&mut self, _impulse: Vec3) {}
    fn apply_impulse_2d(&mut self, _impulse: Vec2) {}
    fn emit_signal(&mut self, name: &str, value: ScriptValue) {
        self.signals.push(format!("{name}={value:?}"));
    }
    fn is_key_down(&self, _key: &str) -> bool {
        false
    }
    fn log_info(&mut self, msg: &str) {
        self.logs.push(msg.to_string());
    }
    fn log_warn(&mut self, msg: &str) {
        self.logs.push(format!("WARN: {msg}"));
    }
    fn log_error(&mut self, msg: &str) {
        self.logs.push(format!("ERR: {msg}"));
    }
}

fn plugin_status_badge(status: PluginStatus) -> (&'static str, Color32) {
    match status {
        PluginStatus::Loaded => ("LOADED", theme::ACCENT_GREEN),
        PluginStatus::Reloaded => ("RELOADED", theme::ACCENT_CYAN),
        PluginStatus::Error => ("ERROR", theme::ACCENT_RED),
        PluginStatus::Unloaded => ("UNLOADED", theme::TEXT_DIM),
    }
}

fn draw_usage_bar(ui: &mut egui::Ui, label: &str, frac: f32, text: &str, color: Color32) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format!("{label:<4}"))
                .monospace()
                .size(9.5)
                .color(theme::TEXT_MUTED),
        );
        let bar_w = (ui.available_width() - 108.0).clamp(40.0, 220.0);
        let (rect, _) = ui.allocate_exact_size(egui::vec2(bar_w, 9.0), egui::Sense::hover());
        ui.painter()
            .rect_filled(rect, CornerRadius::same(2), theme::BG_INPUT);
        let clamped = frac.clamp(0.0, 1.0);
        if clamped > 0.0 {
            ui.painter().rect_filled(
                Rect::from_min_size(rect.min, egui::vec2((rect.width() * clamped).max(2.0), rect.height())),
                CornerRadius::same(2),
                color,
            );
        }
        ui.label(
            RichText::new(text)
                .monospace()
                .size(9.5)
                .color(theme::TEXT_PRIMARY),
        );
    });
}

/// Renders the Plugins & WASM dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    let total_w = ui.available_width();
    let total_h = ui.available_height().max(180.0);
    let stacked = total_w < 780.0;

    if stacked {
        ScrollArea::vertical()
            .id_salt("plugins_panel_stacked")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                show_native_plugins_column(app, ui, total_w - 6.0);
                ui.add_space(10.0);
                show_wasm_sandbox_column(app, ui, total_w - 6.0, 240.0);
            });
        return;
    }

    let gap = 10.0;
    let left_w = ((total_w - gap) * 0.47).max(320.0);
    let right_w = (total_w - gap - left_w).max(320.0);

    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = gap;

        ui.allocate_ui_with_layout(
            egui::vec2(left_w, total_h),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ScrollArea::vertical()
                    .id_salt("native_plugins_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        show_native_plugins_column(app, ui, left_w - 6.0);
                    });
            },
        );

        ui.allocate_ui_with_layout(
            egui::vec2(right_w, total_h),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                show_wasm_sandbox_column(app, ui, right_w - 4.0, total_h);
            },
        );
    });
}

fn show_native_plugins_column(app: &mut EditorApp, ui: &mut egui::Ui, width: f32) {
    ui.horizontal(|ui| {
        theme::badge(ui, "DYLIB", theme::ACCENT_TEAL);
        ui.label(
            RichText::new("Native Rust Hot-Reload Plugins")
                .strong()
                .size(12.0)
                .color(theme::TEXT_PRIMARY),
        );
    });
    ui.add_space(4.0);

    let mut do_build_demo = false;
    let mut do_load = false;
    let mut do_reload = false;
    let mut do_unload = false;

    let plugins = app.plugins.plugins();
    let active_plugin_id = app
        .plugins_editor
        .selected_plugin
        .filter(|id| plugins.iter().any(|p| p.id == *id))
        .or_else(|| plugins.first().map(|p| p.id));

    theme::card_frame().show(ui, |ui| {
        ui.set_width((width - 18.0).max(200.0));
        ui.label(
            RichText::new("Shared Library Path (.so / .dylib / .dll)")
                .size(10.0)
                .color(theme::TEXT_MUTED),
        );
        ui.add_sized(
            egui::vec2((width - 24.0).max(160.0), 20.0),
            TextEdit::singleline(&mut app.plugins_editor.plugin_path),
        );
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            let build_btn = Button::new(
                RichText::new("Build & Load Demo")
                    .strong()
                    .size(10.5)
                    .color(Color32::WHITE),
            )
            .fill(Color32::from_rgb(0x13, 0x4E, 0x4A))
            .stroke(Stroke::new(1.0, theme::ACCENT_TEAL));
            if ui.add(build_btn).clicked() {
                do_build_demo = true;
            }
            if ui.small_button("Load Library").clicked() {
                do_load = true;
            }
            if ui
                .add_enabled(active_plugin_id.is_some(), Button::new("Hot-Reload").small())
                .clicked()
            {
                do_reload = true;
            }
            if ui
                .add_enabled(active_plugin_id.is_some(), Button::new("Unload").small())
                .clicked()
            {
                do_unload = true;
            }
            ui.checkbox(&mut app.plugins_editor.auto_watch, "Auto-Watch");
        });
    });

    if do_build_demo {
        let root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        match rebuild_plugin_crate(&root, "aether-demo-plugin") {
            Ok(dylib) => {
                app.plugins_editor.plugin_path = dylib.to_string_lossy().into_owned();
                match app.plugins.load_plugin(&dylib) {
                    Ok(id) => {
                        app.plugins_editor.selected_plugin = Some(id);
                        let msg = format!("Built & loaded demo plugin ({})", dylib.display());
                        app.plugins_editor.status_msg = msg.clone();
                        app.plugins_editor.last_error = None;
                        app.console.info("plugin", msg.clone());
                        app.set_toast(msg);
                    }
                    Err(err) => {
                        let msg = format!("Demo plugin load error: {err}");
                        app.plugins_editor.last_error = Some(msg.clone());
                        app.console.error("plugin", msg);
                    }
                }
            }
            Err(err) => {
                let msg = format!("Demo plugin build failed: {err}");
                app.plugins_editor.last_error = Some(msg.clone());
                app.console.error("plugin", msg);
            }
        }
    }
    if do_load {
        let path = PathBuf::from(app.plugins_editor.plugin_path.trim());
        match app.plugins.load_plugin(&path) {
            Ok(id) => {
                app.plugins_editor.selected_plugin = Some(id);
                let msg = format!("Loaded plugin {id} from {}", path.display());
                app.plugins_editor.status_msg = msg.clone();
                app.plugins_editor.last_error = None;
                app.console.info("plugin", msg.clone());
                app.set_toast(msg);
            }
            Err(err) => {
                let msg = format!("Load failed: {err}");
                app.plugins_editor.last_error = Some(msg.clone());
                app.console.error("plugin", msg);
            }
        }
    }
    if do_reload {
        if let Some(id) = active_plugin_id {
            match app.plugins.reload_plugin(id) {
                Ok(ev) => {
                    let msg = format!(
                        "Hot-reloaded '{}' rev #{} ({} B state preserved)",
                        ev.name, ev.reload_count, ev.state_bytes_preserved
                    );
                    app.plugins_editor.status_msg = msg.clone();
                    app.plugins_editor.last_error = None;
                    app.console.info("plugin", msg.clone());
                    app.set_toast(msg);
                }
                Err(err) => {
                    let msg = format!("Hot-reload failed: {err}");
                    app.plugins_editor.last_error = Some(msg.clone());
                    app.console.error("plugin", msg);
                }
            }
        }
    }
    if do_unload {
        if let Some(id) = active_plugin_id {
            if app.plugins.unload_plugin(id) {
                app.plugins_editor.selected_plugin = None;
                let msg = format!("Unloaded {id}");
                app.plugins_editor.status_msg = msg.clone();
                app.console.info("plugin", msg);
            }
        }
    }

    ui.add_space(6.0);

    // Loaded plugins table
    let plugins = app.plugins.plugins();
    let mut toggle_enabled: Option<(PluginId, bool)> = None;
    theme::card_frame().show(ui, |ui| {
        ui.set_width((width - 18.0).max(200.0));
        ui.label(
            RichText::new(format!("Loaded Plugins ({})", plugins.len()))
                .strong()
                .size(11.0)
                .color(theme::TEXT_PRIMARY),
        );
        ui.add_space(3.0);
        if plugins.is_empty() {
            ui.label(
                RichText::new(
                    "No native plugins loaded. Click 'Build & Load Demo' or load a compiled cdylib.",
                )
                .size(10.0)
                .color(theme::TEXT_DIM),
            );
        } else {
            ScrollArea::horizontal()
                .id_salt("native_plugins_table_h")
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    Grid::new("loaded_plugins_grid")
                        .striped(true)
                        .spacing([10.0, 4.0])
                        .show(ui, |ui| {
                            for hdr in [
                                "On", "Name", "Version", "ABI", "Rev", "State", "Tick", "Status",
                            ] {
                                ui.label(
                                    RichText::new(hdr)
                                        .strong()
                                        .size(10.0)
                                        .color(theme::TEXT_MUTED),
                                );
                            }
                            ui.end_row();

                            for info in &plugins {
                                let mut enabled = info.enabled;
                                if ui.checkbox(&mut enabled, "").changed() {
                                    toggle_enabled = Some((info.id, enabled));
                                }
                                let is_sel = active_plugin_id == Some(info.id);
                                if ui
                                    .selectable_label(
                                        is_sel,
                                        RichText::new(&info.name).size(10.0),
                                    )
                                    .clicked()
                                {
                                    app.plugins_editor.selected_plugin = Some(info.id);
                                }
                                ui.label(
                                    RichText::new(&info.version)
                                        .monospace()
                                        .size(10.0)
                                        .color(theme::TEXT_MUTED),
                                );
                                ui.label(
                                    RichText::new(format!("v{}", info.abi_version))
                                        .monospace()
                                        .size(10.0)
                                        .color(theme::TEXT_PRIMARY),
                                );
                                ui.label(
                                    RichText::new(format!("Rev #{}", info.reload_count))
                                        .monospace()
                                        .size(10.0)
                                        .color(theme::ACCENT_CYAN),
                                );
                                ui.label(
                                    RichText::new(format!("{} B", info.last_state_bytes))
                                        .monospace()
                                        .size(10.0)
                                        .color(theme::TEXT_MUTED),
                                );
                                ui.label(
                                    RichText::new(format!("{} µs", info.last_tick_us))
                                        .monospace()
                                        .size(10.0)
                                        .color(theme::ACCENT_AMBER),
                                );
                                let (stag, scol) = plugin_status_badge(info.status);
                                theme::badge(ui, stag, scol);
                                ui.end_row();
                            }
                        });
                });
        }
    });

    if let Some((id, en)) = toggle_enabled {
        app.plugins.set_enabled(id, en);
    }

    ui.add_space(6.0);

    // Recent reload events log
    theme::card_frame().show(ui, |ui| {
        ui.set_width((width - 18.0).max(200.0));
        ui.label(
            RichText::new("Recent Reload Events")
                .strong()
                .size(11.0)
                .color(theme::TEXT_PRIMARY),
        );
        ui.add_space(3.0);
        let log = app.plugins.reload_log();
        if log.is_empty() {
            ui.label(
                RichText::new("No hot-reload events recorded yet.")
                    .size(10.0)
                    .color(theme::TEXT_DIM),
            );
        } else {
            for ev in log.iter().rev().take(8) {
                ui.label(
                    RichText::new(format!(
                        "↻ {} v{}  ·  Rev #{}  ·  {} B state preserved",
                        ev.name, ev.new_version, ev.reload_count, ev.state_bytes_preserved
                    ))
                    .monospace()
                    .size(9.5)
                    .color(theme::ACCENT_TEAL),
                );
            }
        }
    });
}

fn show_wasm_sandbox_column(app: &mut EditorApp, ui: &mut egui::Ui, width: f32, height: f32) {
    ui.horizontal(|ui| {
        theme::badge(ui, "WASM", theme::ACCENT_VIOLET);
        ui.label(
            RichText::new("Multi-Language WASM Script Sandbox (wasmtime)")
                .strong()
                .size(12.0)
                .color(theme::TEXT_PRIMARY),
        );
    });
    ui.add_space(4.0);

    let mut do_compile = false;
    let mut do_test_tick = false;
    let mut do_fuel_guard = false;

    theme::card_frame().show(ui, |ui| {
        ui.set_width((width - 18.0).max(220.0));
        ui.horizontal(|ui| {
            ui.label(RichText::new("Module Key").size(10.0).color(theme::TEXT_MUTED));
            ui.add_sized(
                egui::vec2((width - 110.0).max(120.0), 20.0),
                TextEdit::singleline(&mut app.plugins_editor.wasm_source_key),
            );
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Fuel Budget").size(10.0).color(theme::TEXT_MUTED));
            if ui
                .add(
                    Slider::new(&mut app.plugins_editor.wasm_fuel_budget, 1_000..=1_000_000)
                        .logarithmic(true),
                )
                .changed()
            {
                app.wasm.set_fuel_budget(app.plugins_editor.wasm_fuel_budget);
            }
        });
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            let compile_btn = Button::new(
                RichText::new("Compile & Hot-Reload")
                    .strong()
                    .size(10.5)
                    .color(Color32::WHITE),
            )
            .fill(Color32::from_rgb(0x2E, 0x22, 0x4E))
            .stroke(Stroke::new(1.0, theme::ACCENT_VIOLET));
            if ui.add(compile_btn).clicked() {
                do_compile = true;
            }
            if ui.small_button("Run Test Tick").clicked() {
                do_test_tick = true;
            }
            let guard_btn = Button::new(
                RichText::new("Test Fuel Guard")
                    .size(10.5)
                    .color(theme::ACCENT_AMBER),
            )
            .fill(theme::BG_CARD_HOVER)
            .stroke(Stroke::new(1.0, theme::ACCENT_AMBER));
            if ui.add(guard_btn).clicked() {
                do_fuel_guard = true;
            }
        });
    });

    if do_compile {
        let key = app.plugins_editor.wasm_source_key.trim().to_string();
        let src = app.plugins_editor.wasm_code.clone();
        app.wasm.set_fuel_budget(app.plugins_editor.wasm_fuel_budget);
        match app.wasm.load_bytes(key.clone(), src.as_bytes()) {
            Ok(()) => {
                let rev = app
                    .wasm
                    .module_telemetry(&key)
                    .map(|t| t.revision)
                    .unwrap_or(1);
                let msg = format!("Compiled '{key}' (Rev #{rev})");
                app.plugins_editor.status_msg = msg.clone();
                app.plugins_editor.last_error = None;
                app.console.info("wasm", msg.clone());
                app.set_toast(msg);
            }
            Err(err) => {
                let msg = format!("WASM compile error: {err}");
                app.plugins_editor.last_error = Some(msg.clone());
                app.console.error("wasm", msg);
            }
        }
    }

    if do_test_tick {
        let key = app.plugins_editor.wasm_source_key.trim().to_string();
        if !app.wasm.has_module(&key) {
            let _ = app
                .wasm
                .load_bytes(key.clone(), app.plugins_editor.wasm_code.as_bytes());
        }
        let mut host = SandboxTestHost::new(1.0 / 60.0, app.elapsed_time.max(0.25));
        let start_res = app.wasm.run_on_start(SANDBOX_TEST_ENTITY_ID, &key, &mut host);
        let update_res = app.wasm.run_on_update_with_fuel(
            SANDBOX_TEST_ENTITY_ID,
            &key,
            1.0 / 60.0,
            app.plugins_editor.wasm_fuel_budget,
            &mut host,
        );
        match (start_res, update_res) {
            (_, Ok(fuel)) => {
                let msg = format!(
                    "Tick OK · {fuel} fuel · pos=({:.2}, {:.2}, {:.2}) · {} signal(s)",
                    host.pos.x,
                    host.pos.y,
                    host.pos.z,
                    host.signals.len()
                );
                app.plugins_editor.last_test_result = Some(msg.clone());
                app.plugins_editor.last_error = None;
                app.console.info("wasm", msg);
            }
            (_, Err(err)) => {
                let msg = format!("Test tick trapped: {err}");
                app.plugins_editor.last_test_result = Some(msg.clone());
                app.plugins_editor.last_error = Some(msg.clone());
                app.console.warn("wasm", msg);
            }
        }
    }

    if do_fuel_guard {
        let guard_key = "scripts/fuel_guard_test.wat";
        match app
            .wasm
            .load_bytes(guard_key, demo_infinite_loop_wat().as_bytes())
        {
            Ok(()) => {
                let mut host = SandboxTestHost::new(1.0 / 60.0, 0.0);
                match app.wasm.run_on_update_with_fuel(
                    SANDBOX_TEST_ENTITY_ID,
                    guard_key,
                    1.0 / 60.0,
                    2_000,
                    &mut host,
                ) {
                    Err(WasmError::FuelExhausted { budget, .. }) => {
                        let msg = format!(
                            "Fuel Guard PASSED: infinite loop deterministically trapped at {budget} fuel"
                        );
                        app.plugins_editor.last_test_result = Some(msg.clone());
                        app.plugins_editor.last_error = None;
                        app.console.info("wasm", msg.clone());
                        app.set_toast("WASM Fuel Guard trapped infinite loop");
                    }
                    Err(other) => {
                        let msg = format!("Fuel Guard trapped ({other})");
                        app.plugins_editor.last_test_result = Some(msg.clone());
                        app.console.warn("wasm", msg);
                    }
                    Ok(fuel) => {
                        app.plugins_editor.last_error = Some(format!(
                            "Unexpectedly completed infinite loop using {fuel} fuel"
                        ));
                    }
                }
            }
            Err(err) => {
                app.plugins_editor.last_error = Some(format!("Fuel guard compile failed: {err}"));
            }
        }
    }

    if let Some(ref res) = app.plugins_editor.last_test_result {
        ui.add_space(4.0);
        egui::Frame::NONE
            .fill(Color32::from_rgb(0x16, 0x26, 0x33))
            .stroke(Stroke::new(1.0, theme::ACCENT_CYAN))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.set_width((width - 18.0).max(220.0));
                ui.label(
                    RichText::new(res)
                        .monospace()
                        .size(9.5)
                        .color(theme::ACCENT_CYAN),
                );
            });
    }

    if let Some(ref err) = app.plugins_editor.last_error {
        ui.add_space(4.0);
        egui::Frame::NONE
            .fill(Color32::from_rgb(0x3B, 0x16, 0x1A))
            .stroke(Stroke::new(1.0, theme::ACCENT_RED))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.set_width((width - 18.0).max(220.0));
                ui.label(RichText::new(err).size(9.5).color(theme::ACCENT_RED));
            });
    }

    ui.add_space(5.0);

    // Telemetry cards
    let telemetry = app.wasm.telemetry();
    ScrollArea::vertical()
        .id_salt("wasm_telemetry_scroll")
        .max_height((height * 0.36).clamp(90.0, 210.0))
        .auto_shrink([false, true])
        .show(ui, |ui| {
            for mod_tel in &telemetry {
                theme::card_frame().show(ui, |ui| {
                    ui.set_width((width - 22.0).max(220.0));
                    ui.horizontal(|ui| {
                        let (ftag, fcol) = match mod_tel.format {
                            WasmModuleFormat::WatText => ("WAT", theme::ACCENT_VIOLET),
                            WasmModuleFormat::BinaryWasm => ("WASM", theme::ACCENT_CYAN),
                        };
                        theme::badge(ui, ftag, fcol);
                        ui.label(
                            RichText::new(&mod_tel.key)
                                .monospace()
                                .strong()
                                .size(10.0)
                                .color(theme::TEXT_PRIMARY),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let trap_col = if mod_tel.total_traps > 0 {
                                theme::ACCENT_RED
                            } else {
                                theme::ACCENT_GREEN
                            };
                            theme::badge(
                                ui,
                                &format!("{} TRAPS", mod_tel.total_traps),
                                trap_col,
                            );
                            ui.label(
                                RichText::new(format!(
                                    "Rev #{} · {} calls",
                                    mod_tel.revision, mod_tel.total_calls
                                ))
                                .monospace()
                                .size(9.5)
                                .color(theme::TEXT_MUTED),
                            );
                        });
                    });
                    ui.add_space(2.0);
                    let fuel_frac = if mod_tel.fuel_budget > 0 {
                        mod_tel.last_fuel_used as f32 / mod_tel.fuel_budget as f32
                    } else {
                        0.0
                    };
                    draw_usage_bar(
                        ui,
                        "Fuel",
                        fuel_frac,
                        &format!("{} / {}", mod_tel.last_fuel_used, mod_tel.fuel_budget),
                        if fuel_frac > 0.8 {
                            theme::ACCENT_AMBER
                        } else {
                            theme::ACCENT_VIOLET
                        },
                    );
                    let ram_kib = mod_tel.memory_bytes as f32 / 1024.0;
                    let ram_frac = mod_tel.memory_bytes as f32 / MAX_WASM_MEMORY_BYTES as f32;
                    draw_usage_bar(
                        ui,
                        "RAM",
                        ram_frac,
                        &format!("{ram_kib:.0} KiB / 16 MiB"),
                        theme::ACCENT_TEAL,
                    );
                    if let Some(ref e) = mod_tel.last_error {
                        ui.label(
                            RichText::new(e)
                                .monospace()
                                .size(9.0)
                                .color(theme::ACCENT_RED),
                        );
                    }
                });
                ui.add_space(4.0);
            }
        });

    ui.add_space(4.0);
    ui.label(
        RichText::new("WAT Source Editor")
            .size(10.0)
            .color(theme::TEXT_MUTED),
    );
    let editor_h = (ui.available_height() - 6.0).max(110.0);
    egui::Frame::NONE
        .fill(theme::BG_INPUT)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::same(6))
        .show(ui, |ui| {
            ScrollArea::vertical()
                .id_salt("wasm_wat_editor_scroll")
                .max_height(editor_h)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.add(
                        TextEdit::multiline(&mut app.plugins_editor.wasm_code)
                            .code_editor()
                            .desired_width(f32::INFINITY)
                            .desired_rows(12),
                    );
                });
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use aether_wasm::WasmScriptRuntime;

    #[test]
    fn plugins_editor_default_preloads_valid_wat_and_fuel_guard_traps() {
        let state = PluginsEditorState::default();
        assert!(state.plugin_path.contains("aether_demo_plugin"));
        assert_eq!(state.wasm_source_key, "scripts/orbital_beacon.wat");
        assert_eq!(state.wasm_fuel_budget, 500_000);

        let mut rt = WasmScriptRuntime::default();
        rt.load_bytes(&state.wasm_source_key, state.wasm_code.as_bytes())
            .expect("compile demo orbital beacon WAT");
        let mut host = SandboxTestHost::new(1.0 / 60.0, 0.5);
        rt.run_on_start(SANDBOX_TEST_ENTITY_ID, &state.wasm_source_key, &mut host)
            .expect("on_start");
        let fuel = rt
            .run_on_update_with_fuel(
                SANDBOX_TEST_ENTITY_ID,
                &state.wasm_source_key,
                1.0 / 60.0,
                state.wasm_fuel_budget,
                &mut host,
            )
            .expect("on_update");
        assert!(fuel > 0);
        assert!(!host.logs.is_empty());

        rt.load_bytes("guard.wat", demo_infinite_loop_wat().as_bytes())
            .expect("compile infinite loop WAT");
        let err = rt
            .run_on_update_with_fuel(SANDBOX_TEST_ENTITY_ID, "guard.wat", 1.0 / 60.0, 2_000, &mut host)
            .expect_err("expected fuel guard trap");
        assert!(matches!(err, WasmError::FuelExhausted { .. }));
    }
}
