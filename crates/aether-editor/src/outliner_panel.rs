//! Hierarchical Scene Outliner panel with search, icons, eye toggles, reparenting, and context menu.

use aether_scene::{
    Active, CameraComponent, EditorCommand, LightComponent, LightKind, MeshRenderer, PrimitiveKind,
    SceneSnapshot, Sprite2D,
};
use egui::{Button, Color32, CornerRadius, RichText, ScrollArea, Stroke, TextEdit};
use hecs::Entity;

use crate::state::EditorApp;
use crate::theme;

enum TreeAction {
    Select(Entity),
    ToggleActive(Entity),
    Duplicate(Entity),
    SavePrefab(Entity),
    Delete(Entity),
    Reparent { child: Entity, parent: Option<Entity> },
    ToggleExpand(Entity),
}

fn entity_icon_and_color(app: &EditorApp, entity: Entity) -> (&'static str, Color32) {
    if app.scene.world.get::<&CameraComponent>(entity).is_ok() {
        return ("◉", theme::ACCENT_VIOLET);
    }
    if let Ok(light) = app.scene.world.get::<&LightComponent>(entity) {
        return match light.kind {
            LightKind::Directional => ("☀", theme::ACCENT_GOLD),
            LightKind::Point { .. } => ("✦", theme::ACCENT_AMBER),
            LightKind::Spot { .. } => ("▽", theme::ACCENT_AMBER),
        };
    }
    if app.scene.world.get::<&Sprite2D>(entity).is_ok() {
        return ("▣", theme::ACCENT_TEAL);
    }
    if app.scene.world.get::<&MeshRenderer>(entity).is_ok() {
        return ("◆", theme::ACCENT_CYAN);
    }
    ("○", theme::TEXT_MUTED)
}

/// Renders the Scene Outliner dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    // Header toolbar: search + "+ Add" button
    ui.horizontal(|ui| {
        ui.add_sized(
            egui::vec2((ui.available_width() - 62.0).max(60.0), 22.0),
            TextEdit::singleline(&mut app.outliner_state.search).hint_text("Search entities..."),
        );

        ui.menu_button(RichText::new("+ Add").color(theme::ACCENT_CYAN).strong(), |ui| {
            ui.label(RichText::new("3D Primitives").size(10.5).color(theme::TEXT_DIM));
            for kind in [
                PrimitiveKind::Cube,
                PrimitiveKind::Sphere,
                PrimitiveKind::Plane,
                PrimitiveKind::Cylinder,
                PrimitiveKind::Capsule,
                PrimitiveKind::Torus,
            ] {
                if ui.button(format!("◆  {kind:?}")).clicked() {
                    app.spawn_primitive(kind);
                    ui.close();
                }
            }
            ui.separator();
            ui.label(RichText::new("Lights & Camera").size(10.5).color(theme::TEXT_DIM));
            if ui.button("✦  Point Light").clicked() {
                app.spawn_light(LightKind::Point { range: 14.0 }, "PointLight");
                ui.close();
            }
            if ui.button("☀  Directional Light").clicked() {
                app.spawn_light(LightKind::Directional, "DirectionalLight");
                ui.close();
            }
            if ui.button("▽  Spot Light").clicked() {
                app.spawn_light(
                    LightKind::Spot {
                        range: 18.0,
                        inner_deg: 20.0,
                        outer_deg: 36.0,
                    },
                    "SpotLight",
                );
                ui.close();
            }
            if ui.button("◉  Camera").clicked() {
                app.spawn_camera();
                ui.close();
            }
            ui.separator();
            if ui.button("▣  2D Sprite").clicked() {
                app.spawn_sprite_entity();
                ui.close();
            }
            if ui.button("○  Empty Node").clicked() {
                app.spawn_empty();
                ui.close();
            }
        });
    });

    ui.add_space(4.0);

    // Subtle scene root bar (also acts as drop target for unparenting)
    let root_resp = egui::Frame::NONE
        .fill(theme::BG_BASE)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(egui::Margin::symmetric(6, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("▸").color(theme::ACCENT_CYAN).size(11.0));
                ui.label(
                    RichText::new(&app.scene.name)
                        .strong()
                        .size(11.5)
                        .color(theme::TEXT_PRIMARY),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!("{}", app.scene.entity_count()))
                            .size(10.5)
                            .color(theme::TEXT_DIM),
                    );
                });
            });
        })
        .response;

    let mut actions = Vec::new();
    if let Some(dragged) = root_resp.dnd_release_payload::<Entity>() {
        actions.push(TreeAction::Reparent {
            child: *dragged,
            parent: None,
        });
    }

    ui.add_space(2.0);

    let search_lower = app.outliner_state.search.trim().to_ascii_lowercase();
    let roots: Vec<Entity> = app.scene.roots().to_vec();

    ScrollArea::vertical()
        .id_salt("outliner_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 1.5;
            for root in roots {
                draw_entity_row(app, ui, root, 0, &search_lower, &mut actions);
            }
        });

    for action in actions {
        match action {
            TreeAction::Select(e) => {
                app.selected_entity = Some(e);
            }
            TreeAction::ToggleExpand(e) => {
                if !app.outliner_state.collapsed.remove(&e) {
                    app.outliner_state.collapsed.insert(e);
                }
            }
            TreeAction::ToggleActive(e) => {
                let current = app
                    .scene
                    .world
                    .get::<&Active>(e)
                    .map(|a| a.0)
                    .unwrap_or(true);
                let _ = app.scene.world.insert_one(e, Active(!current));
            }
            TreeAction::Duplicate(e) => app.duplicate_entity(e),
            TreeAction::SavePrefab(e) => app.save_entity_as_prefab(e),
            TreeAction::Delete(e) => app.delete_entity(e),
            TreeAction::Reparent { child, parent } => {
                if Some(child) != parent {
                    let before_parent = app.scene.parent_of(child).and_then(|p| app.scene.guid_of(p));
                    let child_guid = app.scene.guid_of(child);
                    let after_parent = parent.and_then(|p| app.scene.guid_of(p));
                    let before_snap = SceneSnapshot::capture(self_scene(app));
                    if app.scene.set_parent(child, parent).is_ok() {
                        app.scene.propagate_transforms();
                        if let Some(cg) = child_guid {
                            app.history.push(EditorCommand::ReparentEntity {
                                entity: cg,
                                before: before_parent,
                                after: after_parent,
                            });
                        } else {
                            let after_snap = SceneSnapshot::capture(&app.scene);
                            app.history.push(EditorCommand::Snapshot {
                                label: "Reparent".to_string(),
                                before: before_snap,
                                after: after_snap,
                            });
                        }
                    }
                }
            }
        }
    }
}

fn self_scene(app: &EditorApp) -> &aether_scene::Scene {
    &app.scene
}

fn draw_entity_row(
    app: &EditorApp,
    ui: &mut egui::Ui,
    entity: Entity,
    depth: usize,
    search_lower: &str,
    actions: &mut Vec<TreeAction>,
) {
    let name = app.entity_name(entity);
    let children = app.scene.children_of(entity);
    let matches = search_lower.is_empty() || name.to_ascii_lowercase().contains(search_lower);
    let child_matches = !search_lower.is_empty() && subtree_matches(app, entity, search_lower);

    if !matches && !child_matches {
        return;
    }

    let is_selected = app.selected_entity == Some(entity);
    let is_active = app
        .scene
        .world
        .get::<&Active>(entity)
        .map(|a| a.0)
        .unwrap_or(true);
    let has_children = !children.is_empty();
    let collapsed = app.outliner_state.collapsed.contains(&entity);
    let (icon, icon_col) = entity_icon_and_color(app, entity);

    let row_fill = if is_selected {
        Color32::from_rgba_unmultiplied(0x38, 0xBD, 0xF8, 0x38)
    } else {
        Color32::TRANSPARENT
    };
    let row_stroke = if is_selected {
        Stroke::new(1.0, theme::ACCENT_CYAN)
    } else {
        Stroke::NONE
    };

    let row_resp = egui::Frame::NONE
        .fill(row_fill)
        .stroke(row_stroke)
        .corner_radius(CornerRadius::same(3))
        .inner_margin(egui::Margin::symmetric(4, 2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.add_space(depth as f32 * 13.0);

                // Expand / collapse triangle
                if has_children {
                    let glyph = if collapsed { "▸" } else { "▾" };
                    if ui
                        .add(
                            Button::new(RichText::new(glyph).size(10.0).color(theme::TEXT_MUTED))
                                .frame(false)
                                .min_size(egui::vec2(12.0, 14.0)),
                        )
                        .clicked()
                    {
                        actions.push(TreeAction::ToggleExpand(entity));
                    }
                } else {
                    ui.add_space(12.0);
                }

                // Draggable left-aligned entity row
                let text_col = if is_selected {
                    Color32::WHITE
                } else if is_active {
                    theme::TEXT_PRIMARY
                } else {
                    theme::TEXT_DIM
                };

                let icon_resp = ui.add(
                    egui::Label::new(RichText::new(icon).size(11.5).color(icon_col))
                        .selectable(false)
                        .sense(egui::Sense::click_and_drag()),
                );
                let entity_guid = app.scene.guid_of(entity);
                let lock_info = entity_guid.and_then(|g| app.net_editor.codev.locked_by(g));
                let selecting_peers: Vec<(Color32, &str)> = entity_guid
                    .map(|g| {
                        app.net_editor
                            .codev
                            .peers()
                            .iter()
                            .filter(|p| p.selected_entity == Some(g))
                            .map(|p| {
                                let c = p.color;
                                let col = Color32::from_rgba_unmultiplied(
                                    (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                                    (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                                    (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                                    255,
                                );
                                (col, p.name.as_str())
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let extra_w = (if lock_info.is_some() { 40.0 } else { 0.0 })
                    + (selecting_peers.len() as f32 * 11.0);
                let name_w = (ui.available_width() - 22.0 - extra_w).max(40.0);
                let name_resp = ui
                    .add_sized(
                        egui::vec2(name_w, 17.0),
                        egui::Label::new(RichText::new(&name).size(11.5).color(text_col))
                            .truncate()
                            .halign(egui::Align::Min)
                            .selectable(false)
                            .sense(egui::Sense::click_and_drag()),
                    )
                    .on_hover_text("Click to select · Drag onto another entity to reparent");
                let label_resp = icon_resp.union(name_resp);

                if label_resp.clicked() {
                    actions.push(TreeAction::Select(entity));
                }
                if label_resp.drag_started() {
                    label_resp.dnd_set_drag_payload(entity);
                }
                label_resp.context_menu(|ui| {
                    if ui.button("Select").clicked() {
                        actions.push(TreeAction::Select(entity));
                        ui.close();
                    }
                    if app.scene.parent_of(entity).is_some() && ui.button("Unparent to Root").clicked() {
                        actions.push(TreeAction::Reparent {
                            child: entity,
                            parent: None,
                        });
                        ui.close();
                    }
                    if ui.button("Duplicate").clicked() {
                        actions.push(TreeAction::Duplicate(entity));
                        ui.close();
                    }
                    if ui.button("Save as Prefab").clicked() {
                        actions.push(TreeAction::SavePrefab(entity));
                        ui.close();
                    }
                    ui.separator();
                    if ui.button(RichText::new("Delete").color(theme::ACCENT_RED)).clicked() {
                        actions.push(TreeAction::Delete(entity));
                        ui.close();
                    }
                });

                for (pcol, pname) in selecting_peers {
                    ui.add(egui::Label::new(RichText::new("●").size(8.5).color(pcol)))
                        .on_hover_text(format!("{pname} selected"));
                }
                if let Some((owner_id, owner_name)) = lock_info {
                    let c = aether_net::peer_color(owner_id);
                    let lcol = Color32::from_rgba_unmultiplied(
                        (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                        255,
                    );
                    ui.add(
                        egui::Label::new(
                            RichText::new("[LOCK]")
                                .monospace()
                                .strong()
                                .size(8.5)
                                .color(lcol),
                        ),
                    )
                    .on_hover_text(format!("Soft-locked by {owner_name}"));
                }

                // Right-aligned active eye toggle
                let eye = if is_active { "●" } else { "○" };
                let eye_col = if is_active { theme::ACCENT_CYAN } else { theme::TEXT_DIM };
                if ui
                    .add(
                        Button::new(RichText::new(eye).size(10.0).color(eye_col))
                            .frame(false)
                            .min_size(egui::vec2(16.0, 16.0)),
                    )
                    .on_hover_text(if is_active { "Active (click to disable)" } else { "Inactive (click to enable)" })
                    .clicked()
                {
                    actions.push(TreeAction::ToggleActive(entity));
                }
            });
        })
        .response;

    if let Some(dragged) = row_resp.dnd_release_payload::<Entity>() {
        if *dragged != entity {
            actions.push(TreeAction::Reparent {
                child: *dragged,
                parent: Some(entity),
            });
        }
    }

    if has_children && (!collapsed || !search_lower.is_empty()) {
        for child in children {
            draw_entity_row(app, ui, child, depth + 1, search_lower, actions);
        }
    }
}

fn subtree_matches(app: &EditorApp, entity: Entity, search_lower: &str) -> bool {
    for child in app.scene.children_of(entity) {
        if app.entity_name(child).to_ascii_lowercase().contains(search_lower)
            || subtree_matches(app, child, search_lower)
        {
            return true;
        }
    }
    false
}
