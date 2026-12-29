//! Friendly floating Quick Start Guide (`F1`) for exploring Aether Engine Studio.

use aether_render::{RenderPath, ShadingMode};
use egui::{Align2, Button, Color32, CornerRadius, Margin, RichText, ScrollArea, Stroke, Window};

use crate::dock::{focus_tab, EditorTab, LayoutPreset};
use crate::state::EditorApp;
use crate::theme;

/// Draws the toggleable floating Quick Start Guide (`F1` / `Help -> Quick Start Guide`).
pub fn show(app: &mut EditorApp, ctx: &egui::Context) {
    if !app.show_quick_guide {
        return;
    }

    let mut open = app.show_quick_guide;
    let screen_center = ctx.content_rect().center();

    Window::new("Aether Studio — Quick Start Guide (F1)")
        .id(egui::Id::unique("aether_quick_start_guide"))
        .open(&mut open)
        .collapsible(true)
        .resizable(true)
        .fade_in(false)
        .default_width(660.0)
        .default_height(560.0)
        .pivot(Align2::CENTER_CENTER)
        .default_pos(screen_center)
        .frame(
            egui::Frame::window(&ctx.global_style())
                .fill(theme::BG_PANEL)
                .stroke(Stroke::new(1.2, theme::ACCENT_CYAN))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::same(12)),
        )
        .show(ctx, |ui| {
            ui.label(
                RichText::new("Welcome to your Aether Engine Studio! Everything below works immediately — click any button to jump straight in.")
                    .size(11.5)
                    .color(theme::TEXT_MUTED),
            );
            ui.add_space(6.0);

            ScrollArea::vertical()
                .id_salt("quick_guide_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 8.0;

                    // 1. Move Around the Viewport
                    section_card(ui, "1. Move Around the Viewport", theme::ACCENT_CYAN, |ui| {
                        egui::Grid::new("guide_controls_grid")
                            .striped(true)
                            .spacing([18.0, 4.0])
                            .show(ui, |ui| {
                                let rows = [
                                    ("RMB + WASD", "Fly camera (hold Shift to sprint, Q/E down & up)"),
                                    ("Alt + LMB", "Orbit camera around the scene pivot"),
                                    ("MMB", "Pan camera laterally"),
                                    ("Scroll", "Zoom camera in / out"),
                                    ("LMB", "Select entity in Viewport (GPU ID picking)"),
                                    ("Q / W / E / R", "Select / Move / Rotate / Scale gizmo tools"),
                                    ("Ctrl+Z / Ctrl+Y", "Undo / Redo scene & transform edits"),
                                    ("Ctrl+S", "Save active .aether.ron scene"),
                                    ("F1", "Toggle this Quick Start Guide anytime"),
                                ];
                                for (keys, desc) in rows {
                                    ui.label(
                                        RichText::new(keys)
                                            .monospace()
                                            .strong()
                                            .size(10.5)
                                            .color(theme::ACCENT_CYAN),
                                    );
                                    ui.label(RichText::new(desc).size(10.5).color(theme::TEXT_PRIMARY));
                                    ui.end_row();
                                }
                            });
                    });

                    // 2. Test the 3 Built-In Demos & 4 Genre Starter Kits
                    section_card(ui, "2. Test the 3 Built-In Demos & 4 Genre Starter Kits", theme::ACCENT_GREEN, |ui| {
                        ui.label(
                            RichText::new("Switch scenes with one click to inspect open-world streaming, AAA PBR rendering, 2D tilemaps, or launch any of the 4 Genre Starter Kits (FPS Arena, Third-Person Action, 2D Platformer, Top-Down RPG):")
                                .size(10.5)
                                .color(theme::TEXT_MUTED),
                        );
                        ui.add_space(3.0);
                        ui.horizontal_wrapped(|ui| {
                            if accent_btn(ui, "Load Highland World", theme::ACCENT_GREEN).clicked() {
                                app.load_demo_world();
                            }
                            if accent_btn(ui, "Load 3D PBR", theme::ACCENT_CYAN).clicked() {
                                app.load_demo_3d();
                            }
                            if accent_btn(ui, "Load 2D Tilemap", theme::ACCENT_TEAL).clicked() {
                                app.load_demo_2d();
                            }
                            if accent_btn(ui, "Extensions & Kits", theme::ACCENT_GOLD).clicked() {
                                focus_tab(&mut app.dock_state, EditorTab::Extensions);
                            }
                        });
                    });

                    // 3. Play-in-Editor (PIE) & Render Modes
                    section_card(ui, "3. Play-in-Editor (PIE) & Render Modes", theme::ACCENT_VIOLET, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("PIE:").size(10.5).strong().color(theme::TEXT_MUTED));
                            if ui.small_button("Play (F5)").clicked() {
                                app.pie_play();
                            }
                            if ui.small_button("Pause").clicked() {
                                app.pie_pause();
                            }
                            if ui.small_button("Step").clicked() {
                                app.pie_step();
                            }
                            if ui.small_button("Stop").clicked() {
                                app.pie_stop();
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Path:").size(10.5).strong().color(theme::TEXT_MUTED));
                            ui.selectable_value(&mut app.render_path, RenderPath::ForwardPlus, "Fwd+");
                            ui.selectable_value(&mut app.render_path, RenderPath::Deferred, "Deferred");
                            ui.separator();
                            ui.label(RichText::new("Mode:").size(10.5).strong().color(theme::TEXT_MUTED));
                            for (mode, label) in [
                                (ShadingMode::Lit, "Lit"),
                                (ShadingMode::Meshlets, "Meshlets"),
                                (ShadingMode::GlobalIllumination, "GI"),
                                (ShadingMode::Wireframe, "Wireframe"),
                            ] {
                                ui.selectable_value(&mut app.shading_mode, mode, label);
                            }
                        });
                    });

                    // 4. Try Co-Dev & Multiplayer in 30 Seconds
                    section_card(
                        ui,
                        "4. Try Co-Dev & Multiplayer in 30 Seconds",
                        theme::ACCENT_AMBER,
                        |ui| {
                            ui.label(
                                RichText::new("• Step A: Switch to the Multiplayer & Co-Dev layout so the Net lab sits right next to the live Viewport.")
                                    .size(10.5)
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.label(
                                RichText::new("• Step B: Click '+ Demo Co-Dev Peer' to spawn a real loopback UDP teammate (Alex) who locks an entity, pings the 3D viewport, and chats.")
                                    .size(10.5)
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.label(
                                RichText::new("• Step C: Click 'Start Multi-Client PIE', adjust WAN latency/loss, and hit 'Fire Lag-Comp Shot' to inspect the rewind ray & ghost hitbox on the radar.")
                                    .size(10.5)
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.add_space(3.0);
                            ui.horizontal_wrapped(|ui| {
                                if accent_btn(ui, "Open Net & Co-Dev", theme::ACCENT_AMBER).clicked() {
                                    focus_tab(&mut app.dock_state, EditorTab::Multiplayer);
                                }
                                if accent_btn(ui, "Switch to Multiplayer Layout", theme::ACCENT_CYAN).clicked() {
                                    app.apply_layout_preset(LayoutPreset::MultiplayerLab);
                                }
                            });
                        },
                    );

                    // 5. World, AI, FX, Export & Hot-Reload
                    section_card(
                        ui,
                        "5. World, AI, FX, Export & Hot-Reload",
                        theme::ACCENT_TEAL,
                        |ui| {
                            ui.label(
                                RichText::new("Jump straight to any Aether Studio subsystem:")
                                    .size(10.5)
                                    .color(theme::TEXT_MUTED),
                            );
                            ui.add_space(3.0);
                            ui.horizontal_wrapped(|ui| {
                                for (label, tab) in [
                                    ("Terrain & World", EditorTab::Terrain),
                                    ("AI & NavMesh", EditorTab::BehaviorTree),
                                    ("Shader Graph", EditorTab::ShaderGraph),
                                    ("Aether FX", EditorTab::AetherFx),
                                    ("Profiler", EditorTab::Profiler),
                                    ("Export & Pak", EditorTab::Export),
                                    ("Plugins & WASM", EditorTab::Plugins),
                                    ("Extensions & Kits", EditorTab::Extensions),
                                ] {
                                    if ui.button(RichText::new(label).size(10.5)).clicked() {
                                        focus_tab(&mut app.dock_state, tab);
                                    }
                                }
                            });
                        },
                    );
                });
        });

    app.show_quick_guide = open;
}

fn section_card(ui: &mut egui::Ui, title: &str, accent: Color32, body: impl FnOnce(&mut egui::Ui)) {
    theme::card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(RichText::new("▌").color(accent).strong());
            ui.label(RichText::new(title).strong().size(12.0).color(theme::TEXT_PRIMARY));
        });
        ui.add_space(3.0);
        body(ui);
    });
}

fn accent_btn(ui: &mut egui::Ui, label: &str, accent: Color32) -> egui::Response {
    ui.add(
        Button::new(RichText::new(label).size(10.5).strong().color(Color32::WHITE))
            .fill(Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 0x38))
            .stroke(Stroke::new(1.0, accent)),
    )
}
