//! Content Browser panel displaying indexed assets from `AssetServer` with color-coded cards.

use std::collections::BTreeSet;
use std::path::PathBuf;

use aether_assets::AssetKind;
use egui::{Button, Color32, CornerRadius, Margin, RichText, ScrollArea, Stroke, TextEdit};

use crate::state::EditorApp;
use crate::theme;

fn kind_badge(kind: AssetKind) -> (&'static str, Color32) {
    match kind {
        AssetKind::Scene => ("SCENE", theme::ACCENT_CYAN),
        AssetKind::Prefab => ("PREFAB", theme::ACCENT_VIOLET),
        AssetKind::Blueprint => ("BP", Color32::from_rgb(0x38, 0xBD, 0xF8)),
        AssetKind::Script => ("RHAI", theme::ACCENT_GREEN),
        AssetKind::Mesh => ("MESH", theme::ACCENT_AMBER),
        AssetKind::Texture => ("TEX", theme::ACCENT_MAGENTA),
        AssetKind::Material => ("MAT", theme::ACCENT_TEAL),
        AssetKind::MaterialGraph => ("SHADER", Color32::from_rgb(0xC0, 0x84, 0xFC)),
        AssetKind::ParticleFx => ("FX", Color32::from_rgb(0x38, 0xF2, 0xE6)),
        AssetKind::Animation => ("ANIM", Color32::from_rgb(0xFB, 0xBF, 0x24)),
        AssetKind::Sequence => ("SEQ", Color32::from_rgb(0xFB, 0x92, 0x3C)),
        AssetKind::Tilemap => ("TMAP", Color32::from_rgb(0x34, 0xD3, 0x99)),
        AssetKind::Audio => ("AUDIO", Color32::from_rgb(0xFB, 0x71, 0x85)),
        AssetKind::Terrain => ("TERRAIN", theme::ACCENT_GREEN),
        AssetKind::NavMesh => ("NAVMESH", Color32::from_rgb(0x14, 0xE0, 0xFF)),
        AssetKind::BehaviorTree => ("BT", theme::ACCENT_VIOLET),
        AssetKind::Fsm => ("FSM", theme::ACCENT_AMBER),
        AssetKind::UiDocument => ("UI", theme::ACCENT_TEAL),
        AssetKind::InputMap => ("INPUT", theme::ACCENT_CYAN),
        AssetKind::WasmScript => ("WASM", theme::ACCENT_VIOLET),
        AssetKind::NativePlugin => ("PLUGIN", theme::ACCENT_TEAL),
        AssetKind::PakArchive => ("PAK", theme::ACCENT_AMBER),
        AssetKind::ExportPreset => ("EXPORT", theme::ACCENT_CYAN),
        AssetKind::NetConfig => ("NET", Color32::from_rgb(0x22, 0xD3, 0xEE)),
        AssetKind::Unknown => ("FILE", theme::TEXT_DIM),
    }
}

/// Renders the Content Browser dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    let mut open_scene: Option<PathBuf> = None;
    let mut open_bp: Option<String> = None;
    let mut open_script: Option<String> = None;
    let mut open_matgraph: Option<String> = None;
    let mut open_fx: Option<String> = None;
    let mut open_seq: Option<String> = None;
    let mut open_tilemap = false;
    let mut open_terrain: Option<String> = None;
    let mut open_navmesh: Option<String> = None;
    let mut open_bt: Option<String> = None;
    let mut open_fsm: Option<String> = None;
    let mut open_ui: Option<String> = None;
    let mut open_input: Option<String> = None;
    let mut open_wasm: Option<String> = None;
    let mut open_plugin: Option<PathBuf> = None;
    let mut inspect_pak: Option<PathBuf> = None;
    let mut open_export_preset: Option<PathBuf> = None;
    let mut open_net_config: Option<PathBuf> = None;
    let mut spawn_prefab: Option<String> = None;
    let mut spawn_mesh: Option<String> = None;
    let mut rescan = false;

    ui.horizontal_wrapped(|ui| {
        ui.add_sized(
            egui::vec2(170.0, 22.0),
            TextEdit::singleline(&mut app.content_state.search).hint_text("Search assets..."),
        );
        if ui.button("↻ Rescan").clicked() {
            rescan = true;
        }
        ui.separator();
        for (filter, label) in [
            (None, "All"),
            (Some(AssetKind::Scene), "Scenes"),
            (Some(AssetKind::Prefab), "Prefabs"),
            (Some(AssetKind::Terrain), "Terrain"),
            (Some(AssetKind::NavMesh), "NavMesh"),
            (Some(AssetKind::BehaviorTree), "BT"),
            (Some(AssetKind::Fsm), "FSM"),
            (Some(AssetKind::UiDocument), "UI"),
            (Some(AssetKind::InputMap), "Input"),
            (Some(AssetKind::MaterialGraph), "Shaders"),
            (Some(AssetKind::ParticleFx), "FX"),
            (Some(AssetKind::Sequence), "Sequences"),
            (Some(AssetKind::Animation), "Anims"),
            (Some(AssetKind::Tilemap), "Tilemaps"),
            (Some(AssetKind::Blueprint), "Blueprints"),
            (Some(AssetKind::Script), "Scripts"),
            (Some(AssetKind::WasmScript), "WASM"),
            (Some(AssetKind::NativePlugin), "Plugins"),
            (Some(AssetKind::PakArchive), "Paks"),
            (Some(AssetKind::ExportPreset), "Exports"),
            (Some(AssetKind::NetConfig), "Net"),
            (Some(AssetKind::Mesh), "Meshes"),
        ] {
            let active = app.content_state.kind_filter == filter;
            if ui.selectable_label(active, label).clicked() {
                app.content_state.kind_filter = filter;
            }
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                RichText::new(app.assets_root.to_string_lossy().as_ref())
                    .monospace()
                    .size(10.0)
                    .color(theme::TEXT_DIM),
            );
        });
    });

    if rescan {
        match app.assets.scan() {
            Ok(n) => {
                app.failed_rigged_assets.clear();
                app.console.info("assets", format!("Rescanned {n} asset(s)"));
            }
            Err(e) => app.console.warn("assets", format!("Scan error: {e}")),
        }
    }

    ui.separator();

    // Collect folder list from indexed entries
    let mut folders: BTreeSet<String> = BTreeSet::new();
    for entry in app.assets.entries() {
        if let Some((folder, _)) = entry.rel_path.rsplit_once('/') {
            folders.insert(folder.to_string());
        }
    }

    let search_lower = app.content_state.search.trim().to_ascii_lowercase();
    let entries: Vec<_> = app
        .assets
        .entries()
        .iter()
        .filter(|e| {
            if let Some(k) = app.content_state.kind_filter {
                if e.kind != k {
                    return false;
                }
            }
            if !app.content_state.selected_folder.is_empty()
                && !e.rel_path.starts_with(&app.content_state.selected_folder)
            {
                return false;
            }
            search_lower.is_empty() || e.rel_path.to_ascii_lowercase().contains(&search_lower)
        })
        .cloned()
        .collect();

    ui.horizontal_top(|ui| {
        // Left folder tree (explicit vertical stack)
        egui::Frame::NONE
            .fill(theme::BG_BASE)
            .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                ui.set_width(136.0);
                ui.set_min_height((ui.available_height() - 8.0).max(80.0));
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    if ui
                        .selectable_label(app.content_state.selected_folder.is_empty(), "▾  assets/")
                        .clicked()
                    {
                        app.content_state.selected_folder.clear();
                    }
                    for folder in &folders {
                        let active = app.content_state.selected_folder == *folder;
                        if ui
                            .selectable_label(active, format!("   ▸ {folder}"))
                            .clicked()
                        {
                            app.content_state.selected_folder = folder.clone();
                        }
                    }
                });
            });

        // Right responsive card grid
        ScrollArea::vertical()
            .id_salt("content_grid_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if entries.is_empty() {
                    ui.add_space(24.0);
                    ui.label(
                        RichText::new("No indexed assets match filter. Built-in demo scenes, Shader Graphs, Blueprints & Rhai scripts remain available.")
                            .color(theme::TEXT_DIM)
                            .size(11.5),
                    );
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        if ui.button("Open Shader Graph").clicked() {
                            open_matgraph = Some("materials/plasma_energy.matgraph.ron".to_string());
                        }
                        if ui.button("Open Blueprint Demo").clicked() {
                            open_bp = Some("blueprints/spin_and_bob.bp.ron".to_string());
                        }
                        if ui.button("Open Rhai Demo").clicked() {
                            open_script = Some("scripts/orbit_light.rhai".to_string());
                        }
                    });
                    return;
                }

                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
                    for entry in &entries {
                        let (tag, col) = kind_badge(entry.kind);
                        let file_name = entry
                            .rel_path
                            .rsplit_once('/')
                            .map(|(_, f)| f)
                            .unwrap_or(&entry.rel_path);

                        let card_resp = egui::Frame::NONE
                            .fill(theme::BG_CARD)
                            .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
                            .corner_radius(CornerRadius::same(5))
                            .inner_margin(Margin::symmetric(8, 7))
                            .show(ui, |ui| {
                                ui.set_width(142.0);
                                ui.set_max_height(78.0);
                                ui.vertical(|ui| {
                                    ui.spacing_mut().item_spacing.y = 5.0;
                                    // Top badge pill painted inline so it never stretches vertically.
                                    let bfill = Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 0x28);
                                    let bstroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 0xB0));
                                    egui::Frame::NONE
                                        .fill(bfill)
                                        .stroke(bstroke)
                                        .corner_radius(CornerRadius::same(3))
                                        .inner_margin(Margin::symmetric(5, 1))
                                        .show(ui, |ui| {
                                            ui.label(RichText::new(tag).color(col).size(10.0).strong());
                                        });

                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(file_name)
                                                .size(11.0)
                                                .color(theme::TEXT_PRIMARY),
                                        )
                                        .truncate(),
                                    );

                                    match entry.kind {
                                        AssetKind::Scene if ui.small_button("Open").clicked() => {
                                            open_scene = Some(entry.abs_path.clone());
                                        }
                                        AssetKind::MaterialGraph if ui.small_button("Edit").clicked() => {
                                            open_matgraph = Some(entry.rel_path.clone());
                                        }
                                        AssetKind::ParticleFx if ui.small_button("Edit").clicked() => {
                                            open_fx = Some(entry.rel_path.clone());
                                        }
                                        AssetKind::Sequence if ui.small_button("Edit").clicked() => {
                                            open_seq = Some(entry.rel_path.clone());
                                        }
                                        AssetKind::Tilemap if ui.small_button("Edit").clicked() => {
                                            open_tilemap = true;
                                        }
                                        AssetKind::Terrain if ui.small_button("Edit").clicked() => {
                                            open_terrain = Some(entry.rel_path.clone());
                                        }
                                        AssetKind::NavMesh if ui.small_button("Edit").clicked() => {
                                            open_navmesh = Some(entry.rel_path.clone());
                                        }
                                        AssetKind::BehaviorTree if ui.small_button("Edit").clicked() => {
                                            open_bt = Some(entry.rel_path.clone());
                                        }
                                        AssetKind::Fsm if ui.small_button("Edit").clicked() => {
                                            open_fsm = Some(entry.rel_path.clone());
                                        }
                                        AssetKind::UiDocument if ui.small_button("Edit").clicked() => {
                                            open_ui = Some(entry.rel_path.clone());
                                        }
                                        AssetKind::InputMap if ui.small_button("Edit").clicked() => {
                                            open_input = Some(entry.rel_path.clone());
                                        }
                                        AssetKind::Blueprint if ui.small_button("Edit").clicked() => {
                                            open_bp = Some(entry.rel_path.clone());
                                        }
                                        AssetKind::Script if ui.small_button("Edit").clicked() => {
                                            open_script = Some(entry.rel_path.clone());
                                        }
                                        AssetKind::WasmScript if ui.small_button("Edit").clicked() => {
                                            open_wasm = Some(entry.rel_path.clone());
                                        }
                                        AssetKind::NativePlugin if ui.small_button("Load").clicked() => {
                                            open_plugin = Some(entry.abs_path.clone());
                                        }
                                        AssetKind::PakArchive if ui.small_button("Inspect").clicked() => {
                                            inspect_pak = Some(entry.abs_path.clone());
                                        }
                                        AssetKind::ExportPreset if ui.small_button("Open").clicked() => {
                                            open_export_preset = Some(entry.abs_path.clone());
                                        }
                                        AssetKind::NetConfig if ui.small_button("Open").clicked() => {
                                            open_net_config = Some(entry.abs_path.clone());
                                        }
                                        AssetKind::Prefab
                                            if ui.add(Button::new(RichText::new("Spawn").size(10.5))).clicked() =>
                                        {
                                            spawn_prefab = Some(entry.rel_path.clone());
                                        }
                                        AssetKind::Mesh
                                            if ui.add(Button::new(RichText::new("Spawn").size(10.5))).clicked() =>
                                        {
                                            spawn_mesh = Some(entry.rel_path.clone());
                                        }
                                        _ => {}
                                    }
                                });
                            })
                            .response;

                        if card_resp.double_clicked() {
                            match entry.kind {
                                AssetKind::Scene => open_scene = Some(entry.abs_path.clone()),
                                AssetKind::MaterialGraph => open_matgraph = Some(entry.rel_path.clone()),
                                AssetKind::ParticleFx => open_fx = Some(entry.rel_path.clone()),
                                AssetKind::Sequence => open_seq = Some(entry.rel_path.clone()),
                                AssetKind::Tilemap => open_tilemap = true,
                                AssetKind::Terrain => open_terrain = Some(entry.rel_path.clone()),
                                AssetKind::NavMesh => open_navmesh = Some(entry.rel_path.clone()),
                                AssetKind::BehaviorTree => open_bt = Some(entry.rel_path.clone()),
                                AssetKind::Fsm => open_fsm = Some(entry.rel_path.clone()),
                                AssetKind::UiDocument => open_ui = Some(entry.rel_path.clone()),
                                AssetKind::InputMap => open_input = Some(entry.rel_path.clone()),
                                AssetKind::Blueprint => open_bp = Some(entry.rel_path.clone()),
                                AssetKind::Script => open_script = Some(entry.rel_path.clone()),
                                AssetKind::WasmScript => open_wasm = Some(entry.rel_path.clone()),
                                AssetKind::NativePlugin => open_plugin = Some(entry.abs_path.clone()),
                                AssetKind::PakArchive => inspect_pak = Some(entry.abs_path.clone()),
                                AssetKind::ExportPreset => open_export_preset = Some(entry.abs_path.clone()),
                                AssetKind::NetConfig => open_net_config = Some(entry.abs_path.clone()),
                                AssetKind::Prefab => spawn_prefab = Some(entry.rel_path.clone()),
                                AssetKind::Mesh => spawn_mesh = Some(entry.rel_path.clone()),
                                _ => {}
                            }
                        }
                    }
                });
            });
    });

    if let Some(p) = open_scene {
        app.load_scene_file(&p);
    }
    if let Some(p) = open_matgraph {
        app.open_material_graph(&p);
    }
    if let Some(p) = open_fx {
        app.open_fx_system(&p);
    }
    if let Some(p) = open_seq {
        app.open_sequence(&p);
    }
    if open_tilemap {
        crate::dock::focus_tab(&mut app.dock_state, crate::dock::EditorTab::Tilemap);
    }
    if let Some(p) = open_terrain {
        app.open_terrain_asset(&p);
    }
    if let Some(p) = open_navmesh {
        app.open_navmesh_asset(&p);
    }
    if let Some(p) = open_bt {
        app.open_bt_asset(&p);
    }
    if let Some(p) = open_fsm {
        app.open_fsm_asset(&p);
    }
    if let Some(p) = open_ui {
        app.open_ui_asset(&p);
    }
    if let Some(p) = open_input {
        app.open_input_asset(&p);
    }
    if let Some(p) = open_bp {
        app.open_blueprint(&p);
    }
    if let Some(p) = open_script {
        app.open_script(&p);
    }
    if let Some(p) = open_wasm {
        app.plugins_editor.wasm_source_key = p.clone();
        if let Ok(bytes) = app.assets.read_bytes(&p) {
            if let Ok(text) = String::from_utf8(bytes.clone()) {
                app.plugins_editor.wasm_code = text;
            }
            match app.wasm.load_bytes(p.clone(), &bytes) {
                Ok(()) => {
                    app.plugins_editor.status_msg = format!("Loaded WASM '{p}'");
                    app.plugins_editor.last_error = None;
                }
                Err(e) => {
                    app.plugins_editor.last_error = Some(e.to_string());
                }
            }
        }
        crate::dock::focus_tab(&mut app.dock_state, crate::dock::EditorTab::Plugins);
    }
    if let Some(p) = open_plugin {
        app.plugins_editor.plugin_path = p.to_string_lossy().into_owned();
        crate::dock::focus_tab(&mut app.dock_state, crate::dock::EditorTab::Plugins);
    }
    if let Some(p) = inspect_pak {
        app.export_editor.pak_inspect_path = p.to_string_lossy().into_owned();
        app.export_editor.inspect_pak_at(&p);
        crate::dock::focus_tab(&mut app.dock_state, crate::dock::EditorTab::Export);
    }
    if let Some(p) = open_export_preset {
        match aether_export::ExportConfig::load_ron(&p) {
            Ok(cfg) => {
                app.export_editor.config = cfg;
                app.export_editor.status_msg = format!("Loaded preset '{}'", p.display());
                app.export_editor.last_error = None;
            }
            Err(e) => {
                app.export_editor.last_error = Some(e.to_string());
            }
        }
        crate::dock::focus_tab(&mut app.dock_state, crate::dock::EditorTab::Export);
    }
    if let Some(p) = open_net_config {
        match aether_net::NetSessionConfig::load_ron(&p) {
            Ok(cfg) => {
                app.net_editor.apply_emulation(cfg.emulation);
                app.net_editor.address = cfg.bind_addr;
                app.net_editor.status_msg = format!("Loaded net config '{}'", p.display());
                app.net_editor.last_error = None;
            }
            Err(e) => {
                app.net_editor.last_error = Some(e.to_string());
            }
        }
        crate::dock::focus_tab(&mut app.dock_state, crate::dock::EditorTab::Multiplayer);
    }
    if let Some(p) = spawn_prefab {
        app.spawn_prefab_asset(&p);
    }
    if let Some(p) = spawn_mesh {
        app.spawn_mesh_asset(&p);
    }
}
