//! Editor Extension SDK registry, custom asset importer tester, and Genre Starter Kits browser.

use std::path::PathBuf;

use aether_scene::{EditorCommand, SceneSnapshot, Transform};
use aether_sdk::{
    ExtensionCommand, ExtensionKind, ExtensionMeta, ExtensionUiContext, ImportedAssetOutput,
};
use aether_templates::{scaffold_project, StarterTemplate};
use egui::{
    Align, Button, Color32, ComboBox, CornerRadius, Layout, Margin, RichText, ScrollArea, Stroke,
    TextEdit,
};

use crate::state::EditorApp;
use crate::theme;

const DEFAULT_CSV_WAYPOINTS: &str = "\
name,x,y,z
SpawnAlpha,-6.0,0.5,-4.0
RelayBravo,0.0,1.0,2.5
TowerCharlie,6.5,1.5,-3.0
ExtractDelta,2.0,0.5,8.0";

const DEFAULT_ASCII_HEIGHTMAP: &str = "\
0.0 0.2 0.5 0.2 0.0
0.2 0.8 1.4 0.9 0.2
0.5 1.5 2.4 1.6 0.4
0.2 0.9 1.3 0.7 0.1
0.0 0.2 0.4 0.2 0.0";

/// Persistent UI state for the `Extensions & Kits` dock panel.
pub struct ExtensionsEditorState {
    pub selected_tab_ext: String,
    pub scaffold_name: String,
    pub scaffold_parent: String,
    pub importer_sample_name: String,
    pub importer_sample_text: String,
    pub last_status: String,
    pub last_error: Option<String>,
    pub last_scaffold_dir: Option<PathBuf>,
}

impl Default for ExtensionsEditorState {
    fn default() -> Self {
        Self {
            selected_tab_ext: "aether.scene_stats".to_string(),
            scaffold_name: "MyAetherGame".to_string(),
            scaffold_parent: "target/starter_projects".to_string(),
            importer_sample_name: "patrol_route.csv".to_string(),
            importer_sample_text: DEFAULT_CSV_WAYPOINTS.to_string(),
            last_status: "Ready · 4 built-in SDK extensions active".to_string(),
            last_error: None,
            last_scaffold_dir: None,
        }
    }
}

/// Renders the three-column `Extensions & Kits` dock panel.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    let avail_w = ui.available_width().max(260.0);
    let avail_h = ui.available_height().max(200.0);

    let (tab_count, gizmo_count, imp_count) = app.extensions.counts();
    let total_ext = tab_count + gizmo_count + imp_count;

    // Compact studio header bar
    egui::Frame::NONE
        .fill(theme::BG_BASE)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .inner_margin(Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("EXTENSIONS & STARTER KITS")
                        .strong()
                        .size(12.0)
                        .color(theme::TEXT_PRIMARY),
                );
                theme::badge(ui, "4 KITS", theme::ACCENT_GREEN);
                theme::badge(ui, &format!("{total_ext} EXT"), theme::ACCENT_CYAN);
                theme::badge(
                    ui,
                    &format!("{tab_count}T · {gizmo_count}G · {imp_count}I"),
                    theme::ACCENT_VIOLET,
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if let Some(ref err) = app.extensions_editor.last_error {
                        ui.label(RichText::new(err).size(10.0).color(theme::ACCENT_RED));
                    } else {
                        ui.label(
                            RichText::new(&app.extensions_editor.last_status)
                                .size(10.0)
                                .color(theme::TEXT_MUTED),
                        );
                    }
                });
            });
        });

    ui.add_space(6.0);

    let wide = avail_w >= 860.0;
    if wide {
        let gap = 8.0;
        let usable_w = (avail_w - gap * 2.0).max(720.0);
        let col1_w = (usable_w * 0.30).max(220.0);
        let col2_w = (usable_w * 0.28).max(210.0);
        let col3_w = (usable_w - col1_w - col2_w).max(290.0);
        let col_h = (avail_h - 46.0).max(200.0);
        let col_layout = Layout::top_down(Align::Min);
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            ui.allocate_ui_with_layout(egui::vec2(col1_w, col_h), col_layout, |ui| {
                ui.set_max_width(col1_w);
                ScrollArea::vertical()
                    .id_salt("ext_col1_kits_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| draw_starter_kits_column(app, ui));
            });
            ui.allocate_ui_with_layout(egui::vec2(col2_w, col_h), col_layout, |ui| {
                ui.set_max_width(col2_w);
                ScrollArea::vertical()
                    .id_salt("ext_col2_registry_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| draw_registry_and_importer_column(app, ui));
            });
            // Column 3 avoids an outer ScrollArea because SceneStatsExtension owns its own ScrollArea.
            ui.allocate_ui_with_layout(egui::vec2(col3_w, col_h), col_layout, |ui| {
                ui.set_max_width(col3_w);
                draw_tab_host_column(app, ui, Some((col_h - 44.0).max(160.0)));
            });
        });
    } else {
        ScrollArea::vertical()
            .id_salt("ext_stacked_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                draw_starter_kits_column(app, ui);
                ui.add_space(6.0);
                draw_registry_and_importer_column(app, ui);
                ui.add_space(6.0);
                draw_tab_host_column(app, ui, Some(360.0));
            });
    }
}

fn template_genre_style(template: StarterTemplate) -> (&'static str, Color32) {
    match template {
        StarterTemplate::FpsArena => ("FPS", theme::ACCENT_AMBER),
        StarterTemplate::ThirdPersonAction => ("ACTION", theme::ACCENT_VIOLET),
        StarterTemplate::Platformer2D => ("2D", theme::ACCENT_TEAL),
        StarterTemplate::TopDownRpg => ("RPG", theme::ACCENT_GOLD),
    }
}

fn extension_kind_style(kind: ExtensionKind) -> (&'static str, Color32) {
    match kind {
        ExtensionKind::Tab => ("Tab", theme::ACCENT_CYAN),
        ExtensionKind::Gizmo => ("Gizmo", theme::ACCENT_AMBER),
        ExtensionKind::Importer => ("Importer", theme::ACCENT_GREEN),
    }
}

fn scaffold_slug(name: &str) -> String {
    let slug: String = name
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = slug.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "starter-project".to_string()
    } else {
        trimmed
    }
}

fn scaffold_starter_kit(app: &mut EditorApp, template: StarterTemplate) {
    let project_name = app.extensions_editor.scaffold_name.clone();
    let parent_raw = app.extensions_editor.scaffold_parent.trim().to_string();
    let parent_dir = if parent_raw.is_empty() {
        PathBuf::from("target/starter_projects")
    } else {
        PathBuf::from(parent_raw)
    };
    let folder = format!("{}-{}", scaffold_slug(&project_name), template.id());
    let target_dir = parent_dir.join(folder);

    match scaffold_project(template, &project_name, &target_dir) {
        Ok(scaffolded) => {
            let msg = format!(
                "Scaffolded '{}' ({} files, {} assets) → {}",
                template.title(),
                scaffolded.files_created.len(),
                scaffolded.indexed_assets,
                scaffolded.project_dir.display()
            );
            app.extensions_editor.last_status = msg.clone();
            app.extensions_editor.last_error = None;
            app.extensions_editor.last_scaffold_dir = Some(scaffolded.project_dir);
            app.console.info("templates", msg);
            app.set_toast(format!("Scaffolded {}", template.title()));
        }
        Err(err) => {
            let msg = format!("Scaffold failed: {err}");
            app.extensions_editor.last_error = Some(msg.clone());
            app.console.error("templates", msg.clone());
            app.set_toast(msg);
        }
    }
}

fn draw_starter_kits_column(app: &mut EditorApp, ui: &mut egui::Ui) {
    section_header(ui, "Genre Starter Kits", theme::ACCENT_GREEN);
    ui.add_space(4.0);

    // Compact scaffold target controls
    theme::card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            RichText::new("Scaffold Target")
                .strong()
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
        ui.add_space(2.0);
        egui::Grid::new("ext_scaffold_target_grid")
            .num_columns(2)
            .spacing([6.0, 4.0])
            .show(ui, |ui| {
                ui.label(RichText::new("Project").size(10.5).color(theme::TEXT_MUTED));
                ui.add(
                    TextEdit::singleline(&mut app.extensions_editor.scaffold_name)
                        .desired_width(f32::INFINITY),
                );
                ui.end_row();
                ui.label(RichText::new("Parent").size(10.5).color(theme::TEXT_MUTED));
                ui.add(
                    TextEdit::singleline(&mut app.extensions_editor.scaffold_parent)
                        .desired_width(f32::INFINITY),
                );
                ui.end_row();
            });
        if let Some(ref last_dir) = app.extensions_editor.last_scaffold_dir {
            ui.add_space(2.0);
            ui.label(
                RichText::new(format!("Last: {}", last_dir.display()))
                    .monospace()
                    .size(9.5)
                    .color(theme::ACCENT_GREEN),
            );
        }
    });

    ui.add_space(6.0);

    for template in StarterTemplate::ALL {
        let (pill_text, accent) = template_genre_style(template);
        theme::card_frame().show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                theme::badge(ui, pill_text, accent);
                ui.label(
                    RichText::new(template.title())
                        .strong()
                        .size(11.5)
                        .color(theme::TEXT_PRIMARY),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let dim = if template.is_2d() { "2D ORTHO" } else { "3D" };
                    ui.label(RichText::new(dim).monospace().size(9.5).color(theme::TEXT_DIM));
                });
            });
            ui.add_space(2.0);
            ui.label(
                RichText::new(template.tagline())
                    .size(10.0)
                    .color(theme::TEXT_MUTED),
            );
            ui.add_space(3.0);
            for bullet in template.highlights() {
                ui.label(
                    RichText::new(format!("• {bullet}"))
                        .size(9.5)
                        .color(theme::TEXT_PRIMARY),
                );
            }
            ui.add_space(5.0);
            ui.horizontal_wrapped(|ui| {
                let load_btn = Button::new(
                    RichText::new("Load in Viewport")
                        .size(10.5)
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(Color32::from_rgba_unmultiplied(
                    accent.r(),
                    accent.g(),
                    accent.b(),
                    0x44,
                ))
                .stroke(Stroke::new(1.0, accent))
                .corner_radius(CornerRadius::same(4));
                if ui.add(load_btn).clicked() {
                    app.load_starter_template(template);
                }
                if ui.button(RichText::new("Scaffold Project").size(10.5)).clicked() {
                    scaffold_starter_kit(app, template);
                }
            });
        });
        ui.add_space(5.0);
    }
}

fn draw_registry_and_importer_column(app: &mut EditorApp, ui: &mut egui::Ui) {
    section_header(ui, "Extension SDK Registry", theme::ACCENT_CYAN);
    ui.add_space(4.0);

    let extensions: Vec<ExtensionMeta> = app.extensions.list_extensions();
    for meta in extensions {
        let (kind_label, kind_col) = extension_kind_style(meta.kind);
        theme::card_frame().show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                let mut enabled = meta.enabled;
                if ui.checkbox(&mut enabled, "").changed() {
                    app.extensions.set_enabled(&meta.id, enabled);
                    let state_word = if enabled { "Enabled" } else { "Disabled" };
                    let msg = format!("{state_word} extension '{}'", meta.name);
                    app.extensions_editor.last_status = msg.clone();
                    app.extensions_editor.last_error = None;
                    app.console.info("sdk", msg);
                }
                ui.label(
                    RichText::new(&meta.name)
                        .strong()
                        .size(11.0)
                        .color(if meta.enabled {
                            theme::TEXT_PRIMARY
                        } else {
                            theme::TEXT_DIM
                        }),
                );
                theme::badge(ui, kind_label, kind_col);
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(&meta.id)
                        .monospace()
                        .size(9.5)
                        .color(theme::TEXT_DIM),
                );
                if !meta.detail.is_empty() {
                    ui.label(RichText::new("·").size(9.5).color(theme::TEXT_DIM));
                    ui.label(
                        RichText::new(&meta.detail)
                            .monospace()
                            .size(9.5)
                            .color(kind_col),
                    );
                }
            });
            ui.label(
                RichText::new(&meta.description)
                    .size(9.5)
                    .color(theme::TEXT_MUTED),
            );
        });
        ui.add_space(4.0);
    }

    ui.add_space(6.0);
    section_header(ui, "Test Custom Importer", theme::ACCENT_AMBER);
    ui.add_space(4.0);

    let supported_exts = app.extensions.supported_import_extensions();
    theme::card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let exts_label = if supported_exts.is_empty() {
            "Active formats: none".to_string()
        } else {
            format!(
                "Active formats: {}",
                supported_exts
                    .iter()
                    .map(|e| format!(".{e}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        ui.label(
            RichText::new(exts_label)
                .monospace()
                .size(9.5)
                .color(theme::TEXT_MUTED),
        );
        ui.add_space(3.0);

        ui.horizontal_wrapped(|ui| {
            if ui.small_button("CSV Waypoints").clicked() {
                app.extensions_editor.importer_sample_name = "patrol_route.csv".to_string();
                app.extensions_editor.importer_sample_text = DEFAULT_CSV_WAYPOINTS.to_string();
                app.extensions_editor.last_error = None;
            }
            if ui.small_button("ASCII Heightmap").clicked() {
                app.extensions_editor.importer_sample_name = "ridge_terrain.hmap".to_string();
                app.extensions_editor.importer_sample_text = DEFAULT_ASCII_HEIGHTMAP.to_string();
                app.extensions_editor.last_error = None;
            }
        });
        ui.add_space(3.0);

        ui.horizontal(|ui| {
            ui.label(RichText::new("File").size(10.5).color(theme::TEXT_MUTED));
            ui.add(
                TextEdit::singleline(&mut app.extensions_editor.importer_sample_name)
                    .desired_width(f32::INFINITY),
            );
        });
        ui.add_space(3.0);
        ui.add(
            TextEdit::multiline(&mut app.extensions_editor.importer_sample_text)
                .code_editor()
                .desired_rows(5)
                .desired_width(f32::INFINITY),
        );
        ui.add_space(4.0);
        let run_btn = Button::new(
            RichText::new("Run Importer")
                .size(10.5)
                .strong()
                .color(Color32::WHITE),
        )
        .fill(Color32::from_rgba_unmultiplied(
            theme::ACCENT_AMBER.r(),
            theme::ACCENT_AMBER.g(),
            theme::ACCENT_AMBER.b(),
            0x44,
        ))
        .stroke(Stroke::new(1.0, theme::ACCENT_AMBER))
        .corner_radius(CornerRadius::same(4));
        if ui.add(run_btn).clicked() {
            let _ = run_sample_importer(app);
        }
    });
}

/// Runs the active importer extension against `app.extensions_editor.importer_sample_*`.
pub fn run_sample_importer(app: &mut EditorApp) -> Result<String, String> {
    let source_name = app.extensions_editor.importer_sample_name.trim().to_string();
    let payload = app.extensions_editor.importer_sample_text.clone();

    match app
        .extensions
        .import_bytes(&source_name, payload.as_bytes())
    {
        Ok((importer_id, output)) => {
            let msg = match output {
                ImportedAssetOutput::SceneFragment {
                    summary,
                    spawned_names,
                    positions,
                } => {
                    let before = SceneSnapshot::capture(&app.scene);
                    let mut first_spawned = None;
                    let mut count = 0usize;
                    for (name, pos) in spawned_names.into_iter().zip(positions) {
                        let e = app.scene.spawn_entity(name);
                        if let Ok(mut tf) = app.scene.world.get::<&mut Transform>(e) {
                            tf.position = pos;
                        }
                        if first_spawned.is_none() {
                            first_spawned = Some(e);
                        }
                        count += 1;
                    }
                    app.scene.propagate_transforms();
                    if count > 0 {
                        let after = SceneSnapshot::capture(&app.scene);
                        app.history.push(EditorCommand::Snapshot {
                            label: format!("Import {source_name}"),
                            before,
                            after,
                        });
                        app.selected_entity = first_spawned;
                    }
                    format!("[{importer_id}] Spawned {count} waypoint(s) ({summary})")
                }
                ImportedAssetOutput::Mesh { name, mesh } => {
                    let verts = mesh.vertices.len();
                    let tris = mesh.indices.len() / 3;
                    format!("[{importer_id}] Imported mesh '{name}': {verts} verts, {tris} tris")
                }
                ImportedAssetOutput::Texture { name, texture } => {
                    format!(
                        "[{importer_id}] Imported texture '{name}': {}x{}",
                        texture.width, texture.height
                    )
                }
                ImportedAssetOutput::RonDocument {
                    suggested_rel_path,
                    kind_tag,
                    ron_text,
                } => {
                    format!(
                        "[{importer_id}] Imported {kind_tag} '{suggested_rel_path}' ({} B)",
                        ron_text.len()
                    )
                }
            };
            app.extensions_editor.last_status = msg.clone();
            app.extensions_editor.last_error = None;
            app.console.info("sdk", msg.clone());
            app.set_toast(msg.clone());
            Ok(msg)
        }
        Err(err) => {
            let msg = format!("Import failed: {err}");
            app.extensions_editor.last_error = Some(msg.clone());
            app.console.warn("sdk", msg.clone());
            app.set_toast(msg.clone());
            Err(msg)
        }
    }
}

fn draw_tab_host_column(app: &mut EditorApp, ui: &mut egui::Ui, body_height: Option<f32>) {
    section_header(ui, "Extension Tab Host", theme::ACCENT_VIOLET);
    ui.add_space(4.0);

    let tab_ids = app.extensions.tab_ids();
    if !tab_ids.is_empty() && !tab_ids.iter().any(|id| id == &app.extensions_editor.selected_tab_ext)
    {
        app.extensions_editor.selected_tab_ext = tab_ids[0].clone();
    }

    let selected_id = app.extensions_editor.selected_tab_ext.clone();
    let meta_list = app.extensions.list_extensions();
    let selected_label = meta_list
        .iter()
        .find(|m| m.id == selected_id)
        .map(|m| m.name.clone())
        .unwrap_or_else(|| selected_id.clone());

    ui.horizontal(|ui| {
        ui.label(RichText::new("Active Tab").size(10.5).color(theme::TEXT_MUTED));
        ComboBox::from_id_salt("ext_tab_host_combo")
            .width((ui.available_width() - 4.0).max(120.0))
            .selected_text(&selected_label)
            .show_ui(ui, |ui| {
                for id in &tab_ids {
                    let label = meta_list
                        .iter()
                        .find(|m| &m.id == id)
                        .map(|m| format!("{} ({})", m.name, m.id))
                        .unwrap_or_else(|| id.clone());
                    ui.selectable_value(&mut app.extensions_editor.selected_tab_ext, id.clone(), label);
                }
            });
    });
    ui.add_space(4.0);

    let active_id = app.extensions_editor.selected_tab_ext.clone();
    let mut emitted_commands = Vec::new();
    let mut was_rendered = false;

    theme::card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        if let Some(h) = body_height {
            ui.set_min_height(h);
            ui.set_max_height(h);
        }
        if active_id.is_empty() {
            ui.label(
                RichText::new("No editor tab extensions registered.")
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
        } else {
            let host_min_w = ui.available_width().max(520.0);
            ScrollArea::horizontal()
                .id_salt("ext_tab_host_hscroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_min_width(host_min_w);
                    let mut ext_ctx = ExtensionUiContext {
                        scene: &app.scene,
                        selected_entity: app.selected_entity,
                        camera_pivot: app.camera.pivot,
                        commands: &mut emitted_commands,
                    };
                    was_rendered = app.extensions.render_tab(&active_id, &mut ext_ctx, ui);
                    if !was_rendered {
                        ui.vertical(|ui| {
                            ui.label(
                                RichText::new(format!("Extension '{active_id}' is disabled."))
                                    .size(10.5)
                                    .color(theme::ACCENT_AMBER),
                            );
                            ui.add_space(4.0);
                            if ui.button("Enable Tab").clicked() {
                                app.extensions.set_enabled(&active_id, true);
                                app.extensions_editor.last_status =
                                    format!("Enabled tab '{active_id}'");
                                app.extensions_editor.last_error = None;
                            }
                        });
                    }
                });
        }
    });

    if was_rendered && !emitted_commands.is_empty() {
        apply_extension_commands(app, emitted_commands);
    }
}

fn apply_extension_commands(app: &mut EditorApp, commands: Vec<ExtensionCommand>) {
    for cmd in commands {
        match cmd {
            ExtensionCommand::SelectEntity(entity) => {
                if app.scene.is_alive(entity) {
                    app.selected_entity = Some(entity);
                    let name = app.entity_name(entity);
                    app.extensions_editor.last_status = format!("Selected '{name}'");
                    app.set_toast(format!("Selected {name}"));
                }
            }
            ExtensionCommand::Toast(msg) => {
                app.extensions_editor.last_status = msg.clone();
                app.set_toast(msg);
            }
            ExtensionCommand::LogInfo(msg) => {
                app.extensions_editor.last_status = msg.clone();
                app.console.info("sdk", msg);
            }
            ExtensionCommand::SpawnEmpty { name, position } => {
                let before = SceneSnapshot::capture(&app.scene);
                let e = app.scene.spawn_entity(name.clone());
                if let Ok(mut tf) = app.scene.world.get::<&mut Transform>(e) {
                    tf.position = position;
                }
                app.scene.propagate_transforms();
                let after = SceneSnapshot::capture(&app.scene);
                app.history.push(EditorCommand::Snapshot {
                    label: format!("SDK Spawn {name}"),
                    before,
                    after,
                });
                app.selected_entity = Some(e);
                let msg = format!("Spawned '{name}' via SDK extension");
                app.extensions_editor.last_status = msg.clone();
                app.console.info("sdk", msg);
            }
        }
    }
}

fn section_header(ui: &mut egui::Ui, title: &str, accent: Color32) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("▌").color(accent).strong().size(12.0));
        ui.label(
            RichText::new(title)
                .strong()
                .size(11.5)
                .color(theme::TEXT_PRIMARY),
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use aether_sdk::{GizmoDrawContext, ImportedAssetOutput};
    use aether_templates::{build_template_input_map, build_template_ui_document};

    #[test]
    fn starter_kits_load_and_sdk_extensions_run() {
        let mut app = EditorApp::new(None, 1280, 720);

        // 1. Load all 4 Genre Starter Kits into EditorApp and verify scene/UI/input/camera sync.
        for template in StarterTemplate::ALL {
            app.load_starter_template(template);
            assert_eq!(app.mode_2d, template.is_2d());
            assert_eq!(app.show_grid, !template.is_2d());
            assert!(app.show_ui_overlay);
            assert!(app.selected_entity.is_none());
            assert!(!app.history.can_undo());
            assert!(app.scene.entity_count() > 0);
            assert_eq!(
                app.ui_editor.doc.name,
                build_template_ui_document(template).name
            );
            assert_eq!(
                app.input_editor.map.actions.len(),
                build_template_input_map(template).actions.len()
            );
            assert!(app.status_toast.is_some());
        }

        // 2. Verify BoundsAndLightGizmoExtension emits draw commands when enabled and stops when disabled.
        let any_entity = app
            .scene
            .roots()
            .first()
            .copied()
            .expect("starter kit should have at least one root entity");
        app.selected_entity = Some(any_entity);
        let cam_pos = app.active_viewport_camera().position;
        let overlay_on = app.extensions.collect_gizmo_overlays(&GizmoDrawContext {
            scene: &app.scene,
            selected_entity: app.selected_entity,
            camera_pos: cam_pos,
        });
        assert!(
            !overlay_on.is_empty(),
            "BoundsAndLightGizmoExtension should emit commands when enabled"
        );
        assert!(app.extensions.set_enabled("aether.bounds_and_lights", false));
        let overlay_off = app.extensions.collect_gizmo_overlays(&GizmoDrawContext {
            scene: &app.scene,
            selected_entity: app.selected_entity,
            camera_pos: cam_pos,
        });
        assert!(overlay_off.is_empty());
        assert!(app.extensions.set_enabled("aether.bounds_and_lights", true));

        // 3. Verify SceneStatsExtension renders cleanly via headless egui context.
        let ctx = egui::Context::default();
        let mut commands = Vec::new();
        let mut rendered = false;
        let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
            let mut ext_ctx = ExtensionUiContext {
                scene: &app.scene,
                selected_entity: app.selected_entity,
                camera_pivot: app.camera.pivot,
                commands: &mut commands,
            };
            rendered = app
                .extensions
                .render_tab("aether.scene_stats", &mut ext_ctx, ui);
        });
        output.textures_delta.clear();
        assert!(rendered, "aether.scene_stats tab extension should render");

        // 4. Verify custom importers dispatch both CSV waypoints and ASCII heightmaps.
        let (csv_id, csv_out) = app
            .extensions
            .import_bytes("patrol_route.csv", DEFAULT_CSV_WAYPOINTS.as_bytes())
            .expect("CSV waypoint import should succeed");
        assert_eq!(csv_id, "aether.csv_waypoints");
        match csv_out {
            ImportedAssetOutput::SceneFragment {
                spawned_names,
                positions,
                ..
            } => {
                assert_eq!(spawned_names.len(), 4);
                assert_eq!(positions.len(), 4);
            }
            other => panic!("expected SceneFragment, got {other:?}"),
        }

        let before_count = app.scene.entity_count();
        app.extensions_editor.importer_sample_name = "patrol_route.csv".to_string();
        app.extensions_editor.importer_sample_text = DEFAULT_CSV_WAYPOINTS.to_string();
        let csv_msg = run_sample_importer(&mut app).expect("sample CSV importer run");
        assert!(csv_msg.contains("Spawned 4"));
        assert_eq!(app.scene.entity_count(), before_count + 4);

        let (hmap_id, hmap_out) = app
            .extensions
            .import_bytes("ridge.hmap", DEFAULT_ASCII_HEIGHTMAP.as_bytes())
            .expect("ASCII heightmap import should succeed");
        assert_eq!(hmap_id, "aether.ascii_heightmap");
        match hmap_out {
            ImportedAssetOutput::Mesh { mesh, .. } => {
                assert_eq!(mesh.vertices.len(), 25);
                assert_eq!(mesh.indices.len() / 3, 32);
            }
            other => panic!("expected Mesh, got {other:?}"),
        }

        app.extensions_editor.importer_sample_name = "ridge.hmap".to_string();
        app.extensions_editor.importer_sample_text = DEFAULT_ASCII_HEIGHTMAP.to_string();
        let hmap_msg = run_sample_importer(&mut app).expect("sample heightmap importer run");
        assert!(hmap_msg.contains("25 verts"));
        assert!(hmap_msg.contains("32 tris"));
    }
}
