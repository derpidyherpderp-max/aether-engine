//! Interactive 2D Tilemap editor with paint/erase/flood-fill/eyedropper tools and greedy collider baking.

use aether_scene::{
    BodyType, Collider2DDesc, Collider2DShape, EditorCommand, Name, RigidBody2DDesc, SceneSnapshot,
    Tag, Tilemap2D, Transform,
};
use egui::{
    Button, Color32, ComboBox, CornerRadius, Margin, Pos2, Rect, RichText, ScrollArea, Sense,
    Stroke, StrokeKind,
};
use glam::Vec3;
use hecs::Entity;

use crate::state::EditorApp;
use crate::theme;

/// Active brush tool inside the Tilemap Editor panel.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum TileTool {
    #[default]
    Paint,
    Erase,
    FloodFill,
    Eyedropper,
}

impl TileTool {
    pub const ALL: [Self; 4] = [Self::Paint, Self::Erase, Self::FloodFill, Self::Eyedropper];

    pub fn label(self) -> &'static str {
        match self {
            Self::Paint => "Paint",
            Self::Erase => "Erase",
            Self::FloodFill => "Flood Fill",
            Self::Eyedropper => "Eyedropper",
        }
    }
}

/// Persistent UI state for the Tilemap Editor tab.
pub struct TilemapEditorState {
    pub target_entity: Option<Entity>,
    pub selected_tile: u16,
    pub tool: TileTool,
    pub cell_px: f32,
}

impl Default for TilemapEditorState {
    fn default() -> Self {
        Self {
            target_entity: None,
            selected_tile: 1,
            tool: TileTool::Paint,
            cell_px: 24.0,
        }
    }
}

/// Bakes contiguous solid tile regions into static child `RigidBody2DDesc::Fixed` + `Collider2DDesc` entities.
pub fn bake_tilemap_colliders(app: &mut EditorApp, tilemap_entity: Entity) -> usize {
    let Some(rects) = app
        .scene
        .world
        .get::<&Tilemap2D>(tilemap_entity)
        .ok()
        .map(|tm| tm.bake_collider_rects())
    else {
        return 0;
    };

    let before = SceneSnapshot::capture(&app.scene);

    // Replace only previously baked tilemap collider children.
    let existing_children = app.scene.children_of(tilemap_entity);
    for child in existing_children {
        let is_baked = app
            .scene
            .world
            .get::<&Tag>(child)
            .ok()
            .is_some_and(|t| t.0 == "tilemap_collider");
        if is_baked {
            app.scene.despawn_recursive(child);
        }
    }

    let count = rects.len();
    for (idx, (center, half_extents)) in rects.into_iter().enumerate() {
        let child = app.scene.spawn_entity(format!("TileCollider_{idx}"));
        if let Ok(mut tf) = app.scene.world.get::<&mut Transform>(child) {
            tf.position = Vec3::new(center.x, center.y, 0.0);
        }
        let _ = app.scene.world.insert_one(child, Tag("tilemap_collider".to_string()));
        let _ = app.scene.world.insert_one(
            child,
            RigidBody2DDesc {
                body_type: BodyType::Fixed,
                ..Default::default()
            },
        );
        let _ = app.scene.world.insert_one(
            child,
            Collider2DDesc {
                shape: Collider2DShape::Cuboid(half_extents),
                friction: 0.65,
                restitution: 0.05,
                is_sensor: false,
            },
        );
        let _ = app.scene.set_parent(child, Some(tilemap_entity));
    }

    app.scene.propagate_transforms();
    let after = SceneSnapshot::capture(&app.scene);
    app.history.push(EditorCommand::Snapshot {
        label: format!("Bake {count} Tilemap Colliders"),
        before,
        after,
    });
    app.console
        .info("tilemap", format!("Baked {count} static 2D collider rect(s)"));
    app.set_toast(format!("Baked {count} 2D collider(s)"));
    count
}

fn rgba_to_color32(c: [f32; 4]) -> Color32 {
    Color32::from_rgba_unmultiplied(
        (c[0].clamp(0.0, 1.0) * 255.0) as u8,
        (c[1].clamp(0.0, 1.0) * 255.0) as u8,
        (c[2].clamp(0.0, 1.0) * 255.0) as u8,
        (c[3].clamp(0.0, 1.0) * 255.0) as u8,
    )
}

/// Renders the 2D Tilemap Editor dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    // Gather all entities that carry Tilemap2D.
    let tilemap_entities: Vec<(Entity, String)> = app
        .scene
        .world
        .query::<(Entity, &Tilemap2D)>()
        .iter()
        .map(|(e, _)| {
            let name = app
                .scene
                .world
                .get::<&Name>(e)
                .map(|n| n.0.clone())
                .unwrap_or_else(|_| format!("Entity {:?}", e.id()));
            (e, name)
        })
        .collect();

    // Sync active target entity with selection or first available tilemap.
    if let Some(sel) = app.selected_entity {
        if tilemap_entities.iter().any(|(e, _)| *e == sel) {
            app.tilemap_editor.target_entity = Some(sel);
        }
    }
    if app
        .tilemap_editor
        .target_entity
        .is_none_or(|t| !tilemap_entities.iter().any(|(e, _)| *e == t))
    {
        app.tilemap_editor.target_entity = tilemap_entities.first().map(|(e, _)| *e);
    }

    let mut create_tilemap = false;
    let mut bake_target: Option<Entity> = None;
    let mut clear_target: Option<Entity> = None;

    theme::header_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            let current_label = app
                .tilemap_editor
                .target_entity
                .and_then(|t| tilemap_entities.iter().find(|(e, _)| *e == t))
                .map(|(_, n)| n.clone())
                .unwrap_or_else(|| "(none)".to_string());

            ComboBox::from_id_salt("tilemap_entity_combo")
                .width(150.0)
                .selected_text(current_label)
                .show_ui(ui, |ui| {
                    for (e, name) in &tilemap_entities {
                        if ui
                            .selectable_value(&mut app.tilemap_editor.target_entity, Some(*e), name)
                            .clicked()
                        {
                            app.selected_entity = Some(*e);
                        }
                    }
                });

            if ui
                .add(
                    Button::new(RichText::new("+ Create Tilemap").color(theme::ACCENT_GREEN).strong())
                        .fill(theme::ACCENT_GREEN_DIM)
                        .stroke(Stroke::new(1.0, theme::ACCENT_GREEN)),
                )
                .clicked()
            {
                create_tilemap = true;
            }

            ui.separator();

            for tool in TileTool::ALL {
                let active = app.tilemap_editor.tool == tool;
                let btn = Button::new(
                    RichText::new(tool.label())
                        .size(11.0)
                        .color(if active { Color32::WHITE } else { theme::TEXT_MUTED }),
                )
                .fill(if active {
                    theme::ACCENT_CYAN_DIM
                } else {
                    theme::BG_CARD
                })
                .stroke(Stroke::new(
                    1.0,
                    if active {
                        theme::ACCENT_CYAN
                    } else {
                        theme::BORDER_SUBTLE
                    },
                ));
                if ui.add(btn).clicked() {
                    app.tilemap_editor.tool = tool;
                }
            }

            ui.separator();

            let has_target = app.tilemap_editor.target_entity.is_some();
            if ui
                .add_enabled(
                    has_target,
                    Button::new(RichText::new("Bake 2D Colliders").color(theme::ACCENT_AMBER).strong())
                        .fill(Color32::from_rgb(0x3B, 0x26, 0x0A))
                        .stroke(Stroke::new(1.0, theme::ACCENT_AMBER)),
                )
                .clicked()
            {
                bake_target = app.tilemap_editor.target_entity;
            }
            if ui
                .add_enabled(has_target, Button::new("Clear"))
                .clicked()
            {
                clear_target = app.tilemap_editor.target_entity;
            }
        });
    });

    if create_tilemap {
        let e = app.spawn_tilemap_entity();
        app.tilemap_editor.target_entity = Some(e);
    }
    if let Some(e) = bake_target {
        bake_tilemap_colliders(app, e);
    }
    if let Some(e) = clear_target {
        if let Ok(mut tm) = app.scene.world.get::<&mut Tilemap2D>(e) {
            tm.tiles.fill(0);
            tm.recompute_auto_tiles();
        }
    }

    let Some(target) = app.tilemap_editor.target_entity else {
        ui.vertical_centered(|ui| {
            ui.add_space(32.0);
            ui.label(
                RichText::new("No Tilemap2D entity in active scene.")
                    .color(theme::TEXT_MUTED)
                    .size(12.5),
            );
            ui.add_space(6.0);
            ui.label(
                RichText::new("Click '+ Create Tilemap' to spawn a 24×12 auto-tiled grid (tile_size 0.75).")
                    .color(theme::TEXT_DIM)
                    .size(11.0),
            );
        });
        return;
    };

    let Some(snapshot) = app
        .scene
        .world
        .get::<&Tilemap2D>(target)
        .ok()
        .map(|tm| (*tm).clone())
    else {
        return;
    };

    // Palette swatch strip
    ui.add_space(4.0);
    ScrollArea::horizontal()
        .id_salt("tilemap_palette_scroll")
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.add_space(6.0);
                // Tile 0: Empty
                let empty_sel = app.tilemap_editor.selected_tile == 0;
                egui::Frame::NONE
                    .fill(if empty_sel { theme::ACCENT_CYAN_DIM } else { theme::BG_CARD })
                    .stroke(Stroke::new(
                        if empty_sel { 1.5 } else { 1.0 },
                        if empty_sel { theme::ACCENT_CYAN } else { theme::BORDER_SUBTLE },
                    ))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::symmetric(7, 4))
                    .show(ui, |ui| {
                        if ui
                            .selectable_label(empty_sel, "0 · Empty")
                            .clicked()
                        {
                            app.tilemap_editor.selected_tile = 0;
                        }
                    });

                for (idx, def) in snapshot.palette.iter().enumerate() {
                    let tile_id = (idx + 1) as u16;
                    let selected = app.tilemap_editor.selected_tile == tile_id;
                    let col = rgba_to_color32(def.color);
                    let resp = egui::Frame::NONE
                        .fill(if selected {
                            theme::ACCENT_CYAN_DIM
                        } else {
                            theme::BG_CARD
                        })
                        .stroke(Stroke::new(
                            if selected { 1.6 } else { 1.0 },
                            if selected {
                                theme::ACCENT_CYAN
                            } else {
                                theme::BORDER_SUBTLE
                            },
                        ))
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(Margin::symmetric(6, 4))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let (sw, _) = ui.allocate_exact_size(egui::vec2(14.0, 14.0), Sense::hover());
                                ui.painter().rect_filled(sw, CornerRadius::same(2), col);
                                ui.painter().rect_stroke(
                                    sw,
                                    CornerRadius::same(2),
                                    Stroke::new(1.0, Color32::BLACK),
                                    StrokeKind::Inside,
                                );
                                ui.label(
                                    RichText::new(format!("{tile_id} · {}", def.name))
                                        .size(10.5)
                                        .color(theme::TEXT_PRIMARY),
                                );
                                if def.solid {
                                    theme::badge(ui, "SOLID", theme::ACCENT_AMBER);
                                }
                                if let Some(g) = def.auto_tile_group {
                                    theme::badge(ui, &format!("G{g}"), theme::ACCENT_TEAL);
                                }
                            });
                        })
                        .response;
                    if resp.interact(Sense::click()).clicked() {
                        app.tilemap_editor.selected_tile = tile_id;
                    }
                }
            });
        });

    ui.add_space(4.0);

    // Interactive tile grid canvas (Y-up: top row = height - 1, bottom row = 0)
    let mut cell_px = app.tilemap_editor.cell_px;
    ScrollArea::both()
        .id_salt("tilemap_grid_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let avail = ui.available_size();
            if snapshot.width > 0 && snapshot.height > 0 {
                let fit_w = (avail.x - 12.0) / snapshot.width as f32;
                let fit_h = (avail.y - 20.0) / snapshot.height as f32;
                let auto = fit_w.min(fit_h).clamp(9.5, 34.0);
                cell_px = auto;
                app.tilemap_editor.cell_px = cell_px;
            }

            let grid_w = snapshot.width as f32 * cell_px;
            let grid_h = snapshot.height as f32 * cell_px;
            let (rect, resp) = ui.allocate_exact_size(
                egui::vec2(grid_w.max(64.0), grid_h.max(64.0)),
                Sense::click_and_drag(),
            );
            let painter = ui.painter().with_clip_rect(rect);
            painter.rect_filled(rect, CornerRadius::same(3), Color32::from_rgb(0x0C, 0x10, 0x17));

            let hover_pos = resp.hover_pos().or_else(|| ui.input(|i| i.pointer.interact_pos()));
            let mut hovered_cell: Option<(u32, u32)> = None;
            if let Some(p) = hover_pos {
                if rect.contains(p) {
                    let gx = ((p.x - rect.left()) / cell_px).floor() as i32;
                    let row_from_top = ((p.y - rect.top()) / cell_px).floor() as i32;
                    let gy = snapshot.height as i32 - 1 - row_from_top;
                    if gx >= 0 && gx < snapshot.width as i32 && gy >= 0 && gy < snapshot.height as i32
                    {
                        hovered_cell = Some((gx as u32, gy as u32));
                    }
                }
            }

            // Draw cells + auto-tile exposed-edge bevels (N=1, E=2, S=4, W=8)
            for y in 0..snapshot.height {
                let row_from_top = snapshot.height - 1 - y;
                let top = rect.top() + row_from_top as f32 * cell_px;
                for x in 0..snapshot.width {
                    let left = rect.left() + x as f32 * cell_px;
                    let cell_rect =
                        Rect::from_min_size(Pos2::new(left, top), egui::vec2(cell_px, cell_px));
                    let tid = snapshot.get_tile(x, y);
                    if tid > 0 {
                        if let Some(def) = snapshot.palette.get((tid - 1) as usize) {
                            let col = rgba_to_color32(def.color);
                            painter.rect_filled(cell_rect, CornerRadius::ZERO, col);
                            let idx = (y * snapshot.width + x) as usize;
                            let mask = snapshot.auto_tile_masks.get(idx).copied().unwrap_or(0);
                            let light_bevel = Color32::from_white_alpha(110);
                            let dark_bevel = Color32::from_black_alpha(120);
                            if (mask & 1) == 0 {
                                painter.line_segment(
                                    [cell_rect.left_top(), cell_rect.right_top()],
                                    Stroke::new(2.0, light_bevel),
                                );
                            }
                            if (mask & 8) == 0 {
                                painter.line_segment(
                                    [cell_rect.left_top(), cell_rect.left_bottom()],
                                    Stroke::new(2.0, light_bevel),
                                );
                            }
                            if (mask & 4) == 0 {
                                painter.line_segment(
                                    [cell_rect.left_bottom(), cell_rect.right_bottom()],
                                    Stroke::new(2.0, dark_bevel),
                                );
                            }
                            if (mask & 2) == 0 {
                                painter.line_segment(
                                    [cell_rect.right_top(), cell_rect.right_bottom()],
                                    Stroke::new(2.0, dark_bevel),
                                );
                            }
                        }
                    } else if (x + y) % 2 == 0 {
                        painter.rect_filled(
                            cell_rect,
                            CornerRadius::ZERO,
                            Color32::from_rgb(0x10, 0x15, 0x1E),
                        );
                    }
                    painter.rect_stroke(
                        cell_rect,
                        CornerRadius::ZERO,
                        Stroke::new(0.5, Color32::from_rgb(0x1E, 0x26, 0x36)),
                        StrokeKind::Inside,
                    );
                }
            }

            if let Some((hx, hy)) = hovered_cell {
                let row_from_top = snapshot.height - 1 - hy;
                let hr = Rect::from_min_size(
                    Pos2::new(
                        rect.left() + hx as f32 * cell_px,
                        rect.top() + row_from_top as f32 * cell_px,
                    ),
                    egui::vec2(cell_px, cell_px),
                );
                painter.rect_stroke(
                    hr,
                    CornerRadius::ZERO,
                    Stroke::new(1.5, theme::ACCENT_CYAN),
                    StrokeKind::Inside,
                );
            }

            // Paint / Erase / FloodFill / Eyedropper actions
            let lmb_active = resp.clicked_by(egui::PointerButton::Primary)
                || resp.dragged_by(egui::PointerButton::Primary);
            let rmb_active = resp.clicked_by(egui::PointerButton::Secondary)
                || resp.dragged_by(egui::PointerButton::Secondary);

            if let Some((cx, cy)) = hovered_cell {
                if rmb_active {
                    if let Ok(mut tm) = app.scene.world.get::<&mut Tilemap2D>(target) {
                        tm.set_tile(cx, cy, 0);
                    }
                } else if lmb_active {
                    match app.tilemap_editor.tool {
                        TileTool::Paint => {
                            let tid = app.tilemap_editor.selected_tile;
                            if let Ok(mut tm) = app.scene.world.get::<&mut Tilemap2D>(target) {
                                tm.set_tile(cx, cy, tid);
                            }
                        }
                        TileTool::Erase => {
                            if let Ok(mut tm) = app.scene.world.get::<&mut Tilemap2D>(target) {
                                tm.set_tile(cx, cy, 0);
                            }
                        }
                        TileTool::FloodFill => {
                            if resp.clicked_by(egui::PointerButton::Primary) {
                                let tid = app.tilemap_editor.selected_tile;
                                if let Ok(mut tm) = app.scene.world.get::<&mut Tilemap2D>(target) {
                                    tm.flood_fill(cx, cy, tid);
                                }
                            }
                        }
                        TileTool::Eyedropper => {
                            let picked = snapshot.get_tile(cx, cy);
                            app.tilemap_editor.selected_tile = picked;
                            app.tilemap_editor.tool = TileTool::Paint;
                        }
                    }
                }
            }

            ui.horizontal(|ui| {
                let coords = hovered_cell
                    .map(|(x, y)| format!("({x}, {y})"))
                    .unwrap_or_else(|| "(-, -)".to_string());
                ui.label(
                    RichText::new(format!(
                        "{}×{}  ·  tile {:.2}  ·  hover {coords}  ·  LMB {} · RMB Erase",
                        snapshot.width,
                        snapshot.height,
                        snapshot.tile_size,
                        app.tilemap_editor.tool.label()
                    ))
                    .monospace()
                    .size(10.0)
                    .color(theme::TEXT_DIM),
                );
            });
        });
}
