//! Top menu bar and centered PIE transport + viewport tool toolbar.

use aether_render::{RenderPath, ShadingMode};
use egui::{Button, Color32, ComboBox, CornerRadius, MenuBar, RichText, Stroke};

use crate::dock::LayoutPreset;
use crate::gizmo::{GizmoSpace, GizmoTool};
use crate::state::{EditorApp, PlayState};
use crate::theme;

/// Renders the menu bar (File / Edit / Layout / Help).
pub fn show_menu_bar(app: &mut EditorApp, ui: &mut egui::Ui) {
    MenuBar::new().ui(ui, |ui| {
        ui.spacing_mut().item_spacing.x = 8.0;

        // Brand mark
        ui.label(
            RichText::new("◆ AETHER")
                .color(theme::ACCENT_CYAN)
                .strong()
                .size(13.0),
        );
        ui.label(RichText::new("STUDIO").color(theme::TEXT_DIM).size(10.5));
        ui.separator();

        ui.menu_button("File", |ui| {
            if ui.button("New Scene").clicked() {
                app.new_scene();
                ui.close();
            }
            if ui.button("Load 3D Demo").clicked() {
                app.load_demo_3d();
                ui.close();
            }
            if ui.button("Load 2D Demo").clicked() {
                app.load_demo_2d();
                ui.close();
            }
            if ui.button("Load World Demo").clicked() {
                app.load_demo_world();
                ui.close();
            }
            ui.menu_button("New from Starter Kit", |ui| {
                for template in aether_templates::StarterTemplate::ALL {
                    if ui
                        .button(template.title())
                        .on_hover_text(template.tagline())
                        .clicked()
                    {
                        app.load_starter_template(template);
                        ui.close();
                    }
                }
            });
            ui.separator();
            if ui.button("Save Scene   Ctrl+S").clicked() {
                app.save_scene();
                ui.close();
            }
            if ui.button("Export Project...").clicked() {
                crate::dock::focus_tab(&mut app.dock_state, crate::dock::EditorTab::Export);
                ui.close();
            }
            ui.separator();
            if ui.button("Exit").clicked() {
                app.should_exit = true;
                ui.close();
            }
        });

        ui.menu_button("Edit", |ui| {
            let can_undo = app.history.can_undo();
            let can_redo = app.history.can_redo();
            if ui
                .add_enabled(can_undo, Button::new("Undo   Ctrl+Z"))
                .clicked()
            {
                app.undo();
                ui.close();
            }
            if ui
                .add_enabled(can_redo, Button::new("Redo   Ctrl+Y"))
                .clicked()
            {
                app.redo();
                ui.close();
            }
            ui.separator();
            if ui
                .add_enabled(app.selected_entity.is_some(), Button::new("Duplicate   Ctrl+D"))
                .clicked()
            {
                if let Some(e) = app.selected_entity {
                    app.duplicate_entity(e);
                }
                ui.close();
            }
            if ui
                .add_enabled(app.selected_entity.is_some(), Button::new("Delete   Del"))
                .clicked()
            {
                if let Some(e) = app.selected_entity {
                    app.delete_entity(e);
                }
                ui.close();
            }
        });

        ui.menu_button("Layout", |ui| {
            for preset in LayoutPreset::ALL {
                let selected = app.current_preset == preset;
                if ui.selectable_label(selected, preset.label()).clicked() {
                    app.apply_layout_preset(preset);
                    ui.close();
                }
            }
        });

        ui.menu_button("Create", |ui| {
            use aether_scene::{LightKind, PrimitiveKind};
            for kind in [
                PrimitiveKind::Cube,
                PrimitiveKind::Sphere,
                PrimitiveKind::Plane,
                PrimitiveKind::Cylinder,
                PrimitiveKind::Capsule,
                PrimitiveKind::Torus,
            ] {
                if ui.button(format!("{kind:?}")).clicked() {
                    app.spawn_primitive(kind);
                    ui.close();
                }
            }
            ui.separator();
            if ui.button("Point Light").clicked() {
                app.spawn_light(LightKind::Point { range: 14.0 }, "PointLight");
                ui.close();
            }
            if ui.button("Directional Light").clicked() {
                app.spawn_light(LightKind::Directional, "DirectionalLight");
                ui.close();
            }
            if ui.button("Camera").clicked() {
                app.spawn_camera();
                ui.close();
            }
            if ui.button("2D Sprite").clicked() {
                app.spawn_sprite_entity();
                ui.close();
            }
            if ui.button("2D Tilemap").clicked() {
                app.spawn_tilemap_entity();
                ui.close();
            }
            if ui.button("2D Light").clicked() {
                app.spawn_light2d_entity();
                ui.close();
            }
            if ui.button("Rigged Biped").clicked() {
                app.spawn_skinned_biped();
                ui.close();
            }
            ui.separator();
            if ui.button("Post-Process Volume").clicked() {
                app.spawn_post_process_volume();
                ui.close();
            }
            if ui.button("Virtual Camera").clicked() {
                app.spawn_virtual_camera();
                ui.close();
            }
            if ui.button("FX Emitter").clicked() {
                app.spawn_fx_emitter();
                ui.close();
            }
            if ui.button("WASM Orbital Beacon").clicked() {
                app.spawn_wasm_beacon();
                ui.close();
            }
        });

        ui.menu_button("Help", |ui| {
            if ui.button("Quick Start Guide   F1").clicked() {
                app.show_quick_guide = !app.show_quick_guide;
                ui.close();
            }
            if ui.button("Open Net & Co-Dev Lab").clicked() {
                crate::dock::focus_tab(&mut app.dock_state, crate::dock::EditorTab::Multiplayer);
                ui.close();
            }
            if ui.button("Apply Multiplayer Layout").clicked() {
                app.apply_layout_preset(LayoutPreset::MultiplayerLab);
                ui.close();
            }
        });

        // Right-aligned scene name & status toast
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let status_color = match app.play_state {
                PlayState::Editing => theme::TEXT_MUTED,
                PlayState::Playing => theme::ACCENT_GREEN,
                PlayState::Paused => theme::ACCENT_AMBER,
            };
            let mode_text = match app.play_state {
                PlayState::Editing => "EDIT",
                PlayState::Playing => "PLAYING",
                PlayState::Paused => "PAUSED",
            };
            theme::badge(ui, mode_text, status_color);
            ui.label(
                RichText::new(&app.scene.name)
                    .color(theme::TEXT_MUTED)
                    .size(11.5),
            );
            if let Some((ref msg, _)) = app.status_toast {
                ui.separator();
                ui.label(
                    RichText::new(msg)
                        .color(theme::ACCENT_CYAN)
                        .size(11.0),
                );
            }
        });
    });
}

/// Renders the primary transport & viewport tool ribbon.
pub fn show_transport_toolbar(app: &mut EditorApp, ui: &mut egui::Ui) {
    ui.horizontal_centered(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;

        // Left group: Transform tools (Q/W/E/R) + Space toggle
        for tool in [
            GizmoTool::Select,
            GizmoTool::Move,
            GizmoTool::Rotate,
            GizmoTool::Scale,
        ] {
            let active = app.gizmo_tool == tool;
            let text = format!("{} {}", tool.shortcut(), tool.label());
            let btn = Button::new(
                RichText::new(text)
                    .size(11.5)
                    .color(if active { Color32::WHITE } else { theme::TEXT_MUTED }),
            )
            .fill(if active { theme::ACCENT_CYAN_DIM } else { theme::BG_CARD })
            .stroke(Stroke::new(
                1.0,
                if active { theme::ACCENT_CYAN } else { theme::BORDER_SUBTLE },
            ))
            .corner_radius(CornerRadius::same(4));
            if ui.add(btn).clicked() {
                app.gizmo_tool = tool;
            }
        }

        ui.separator();

        // World / Local orientation toggle
        let space_label = match app.gizmo_space {
            GizmoSpace::World => "World",
            GizmoSpace::Local => "Local",
        };
        if ui
            .add(
                Button::new(RichText::new(space_label).size(11.5).color(theme::TEXT_PRIMARY))
                    .fill(theme::BG_CARD)
                    .min_size(egui::vec2(52.0, 22.0)),
            )
            .on_hover_text("Toggle World / Local gizmo frame")
            .clicked()
        {
            app.gizmo_space.toggle();
        }

        ui.separator();

        // 3D / 2D viewport mode switcher
        for (is_2d, label) in [(false, "3D"), (true, "2D")] {
            let active = app.mode_2d == is_2d;
            let btn = Button::new(
                RichText::new(label)
                    .size(11.5)
                    .strong()
                    .color(if active { Color32::WHITE } else { theme::TEXT_MUTED }),
            )
            .fill(if active { theme::ACCENT_CYAN_DIM } else { theme::BG_CARD })
            .stroke(Stroke::new(
                1.0,
                if active { theme::ACCENT_CYAN } else { theme::BORDER_SUBTLE },
            ))
            .min_size(egui::vec2(32.0, 22.0));
            if ui.add(btn).clicked() && app.mode_2d != is_2d {
                app.mode_2d = is_2d;
                app.camera.mode_2d = is_2d;
                app.show_grid = !is_2d;
            }
        }

        // Centered PIE Transport Controls
        let avail = ui.available_width();
        let transport_w = 228.0;
        let pad_left = ((avail - transport_w) * 0.5 - 180.0).max(8.0);
        ui.add_space(pad_left);

        let is_playing = app.play_state == PlayState::Playing;
        let is_paused = app.play_state == PlayState::Paused;
        let is_editing = app.play_state == PlayState::Editing;

        let play_btn = Button::new(
            RichText::new(if is_playing { "▶ Playing" } else { "▶ Play" })
                .size(12.0)
                .strong()
                .color(if is_playing { Color32::WHITE } else { theme::ACCENT_GREEN }),
        )
        .fill(if is_playing {
            theme::ACCENT_GREEN_DIM
        } else {
            theme::BG_CARD
        })
        .stroke(Stroke::new(
            1.2,
            if is_playing {
                theme::ACCENT_GREEN
            } else {
                theme::BORDER_STRONG
            },
        ))
        .min_size(egui::vec2(76.0, 24.0));
        if ui.add(play_btn).on_hover_text("Play / Resume (F5)").clicked() {
            app.pie_play();
        }

        let pause_btn = Button::new(
            RichText::new("❚❚")
                .size(11.5)
                .color(if is_paused { theme::ACCENT_AMBER } else { theme::TEXT_PRIMARY }),
        )
        .fill(if is_paused {
            Color32::from_rgb(0x42, 0x2F, 0x0A)
        } else {
            theme::BG_CARD
        })
        .stroke(Stroke::new(
            1.0,
            if is_paused {
                theme::ACCENT_AMBER
            } else {
                theme::BORDER_SUBTLE
            },
        ))
        .min_size(egui::vec2(32.0, 24.0));
        if ui
            .add_enabled(!is_editing, pause_btn)
            .on_hover_text("Pause PIE")
            .clicked()
        {
            app.pie_pause();
        }

        let step_btn = Button::new(RichText::new("▶|").size(11.0).color(theme::TEXT_PRIMARY))
            .fill(theme::BG_CARD)
            .min_size(egui::vec2(32.0, 24.0));
        if ui.add(step_btn).on_hover_text("Step one fixed frame").clicked() {
            app.pie_step();
        }

        let stop_btn = Button::new(
            RichText::new("■ Stop")
                .size(11.5)
                .color(if !is_editing { theme::ACCENT_RED } else { theme::TEXT_DIM }),
        )
        .fill(theme::BG_CARD)
        .stroke(Stroke::new(
            1.0,
            if !is_editing {
                theme::ACCENT_RED
            } else {
                theme::BORDER_SUBTLE
            },
        ))
        .min_size(egui::vec2(58.0, 24.0));
        if ui
            .add_enabled(!is_editing, stop_btn)
            .on_hover_text("Stop & restore scene snapshot (F5)")
            .clicked()
        {
            app.pie_stop();
        }

        // Right group: FX popover + Render Path toggle + Shading mode + Grid toggle
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let grid_btn = Button::new(
                RichText::new("Grid")
                    .size(11.0)
                    .color(if app.show_grid { theme::ACCENT_CYAN } else { theme::TEXT_MUTED }),
            )
            .fill(if app.show_grid { theme::ACCENT_CYAN_DIM } else { theme::BG_CARD })
            .stroke(Stroke::new(
                1.0,
                if app.show_grid { theme::ACCENT_CYAN } else { theme::BORDER_SUBTLE },
            ));
            if ui.add(grid_btn).clicked() {
                app.show_grid = !app.show_grid;
            }

            let shading_label = match app.shading_mode {
                ShadingMode::Lit => "Lit",
                ShadingMode::Wireframe => "Wireframe",
                ShadingMode::Unlit => "Unlit",
                ShadingMode::Normals => "Normals",
                ShadingMode::Meshlets => "Meshlets",
                ShadingMode::GlobalIllumination => "GI",
            };
            ComboBox::from_id_salt("shading_mode_combo")
                .width(92.0)
                .selected_text(shading_label)
                .show_ui(ui, |ui| {
                    for (mode, label) in [
                        (ShadingMode::Lit, "Lit"),
                        (ShadingMode::Wireframe, "Wireframe"),
                        (ShadingMode::Unlit, "Unlit"),
                        (ShadingMode::Normals, "Normals"),
                        (ShadingMode::Meshlets, "Meshlets"),
                        (ShadingMode::GlobalIllumination, "GI"),
                    ] {
                        ui.selectable_value(&mut app.shading_mode, mode, label);
                    }
                });

            // Segmented Render Path toggle (rendered right-to-left so visual order is Fwd+ | Deferred).
            for (path, label, accent, dim) in [
                (
                    RenderPath::Deferred,
                    "Deferred",
                    theme::ACCENT_VIOLET,
                    Color32::from_rgb(0x2E, 0x22, 0x4E),
                ),
                (
                    RenderPath::ForwardPlus,
                    "Fwd+",
                    theme::ACCENT_CYAN,
                    theme::ACCENT_CYAN_DIM,
                ),
            ] {
                let active = app.render_path == path;
                let btn = Button::new(
                    RichText::new(label)
                        .size(10.5)
                        .strong()
                        .color(if active { Color32::WHITE } else { theme::TEXT_MUTED }),
                )
                .fill(if active { dim } else { theme::BG_CARD })
                .stroke(Stroke::new(
                    1.0,
                    if active { accent } else { theme::BORDER_SUBTLE },
                ))
                .min_size(egui::vec2(if path == RenderPath::Deferred { 58.0 } else { 42.0 }, 21.0));
                if ui
                    .add(btn)
                    .on_hover_text("Switch between Clustered Forward+ and Deferred G-Buffer PBR paths")
                    .clicked()
                {
                    app.render_path = path;
                }
            }

            let any_fx = app.enable_csm
                || app.enable_ibl
                || app.enable_ssao
                || app.enable_bloom
                || app.enable_gi
                || app.enable_volumetric_fog
                || app.enable_particles
                || app.enable_gpu_culling
                || app.show_navmesh
                || app.show_ui_overlay;
            ui.menu_button(
                RichText::new("FX")
                    .size(11.0)
                    .strong()
                    .color(if any_fx { theme::ACCENT_CYAN } else { theme::TEXT_MUTED }),
                |ui| {
                    ui.set_min_width(236.0);
                    ui.label(
                        RichText::new("AAA Rendering Features")
                            .size(11.0)
                            .strong()
                            .color(theme::TEXT_PRIMARY),
                    );
                    ui.separator();
                    ui.checkbox(&mut app.enable_csm, "CSM Shadows (3-Cascade)");
                    ui.checkbox(&mut app.enable_ibl, "IBL Environment");
                    ui.checkbox(&mut app.enable_ssao, "SSAO Ambient Occlusion");
                    ui.checkbox(&mut app.enable_gi, "GI (SSGI + SDFGI)");
                    ui.checkbox(&mut app.enable_volumetric_fog, "Volumetric Fog");
                    ui.checkbox(&mut app.enable_particles, "GPU Particles");
                    ui.checkbox(&mut app.enable_gpu_culling, "GPU Culling (Hi-Z/Cone)");
                    ui.checkbox(&mut app.enable_bloom, "HDR Bloom");
                    ui.checkbox(&mut app.debug_cascades, "Debug Cascades");
                    ui.separator();
                    ui.label(
                        RichText::new("World / AI / UI Overlays")
                            .size(10.5)
                            .strong()
                            .color(theme::ACCENT_TEAL),
                    );
                    ui.checkbox(&mut app.show_navmesh, "NavMesh Overlay");
                    ui.checkbox(&mut app.show_ui_overlay, "HUD Overlay");
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Bloom").size(10.5).color(theme::TEXT_MUTED));
                        ui.add(
                            egui::Slider::new(&mut app.bloom_intensity, 0.0..=1.5)
                                .fixed_decimals(2),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("SSAO").size(10.5).color(theme::TEXT_MUTED));
                        ui.add(
                            egui::Slider::new(&mut app.ssao_strength, 0.0..=1.5)
                                .fixed_decimals(2),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("GI Int.").size(10.5).color(theme::TEXT_MUTED));
                        ui.add(
                            egui::Slider::new(&mut app.gi_intensity, 0.0..=2.0)
                                .fixed_decimals(2),
                        );
                    });
                    let vol_fog_density = app.resolved_post_process().fog_density;
                    let mut fog_val = if app.override_fog_density {
                        app.fog_density
                    } else {
                        vol_fog_density
                    };
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(if app.override_fog_density {
                                "Fog*"
                            } else {
                                "Fog"
                            })
                            .size(10.5)
                            .color(if app.override_fog_density {
                                theme::ACCENT_CYAN
                            } else {
                                theme::TEXT_MUTED
                            }),
                        );
                        if ui
                            .add(
                                egui::Slider::new(&mut fog_val, 0.0..=0.08)
                                    .fixed_decimals(3),
                            )
                            .changed()
                        {
                            app.fog_density = fog_val;
                            app.override_fog_density = true;
                        }
                        if app.override_fog_density
                            && ui
                                .small_button("↺")
                                .on_hover_text("Reset fog density to active PostProcessVolume")
                                .clicked()
                        {
                            app.override_fog_density = false;
                            app.fog_density = vol_fog_density;
                        }
                    });
                },
            );
        });
    });
}
