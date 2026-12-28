//! Niagara-inspired GPU particle system editor panel (`EditorTab::AetherFx`).

use aether_fx::{
    EmitterShape, FxBlendMode, FxModule, FxSystemAsset, MAX_PARTICLES_PER_EMITTER,
};
use egui::{
    Button, Color32, ComboBox, CornerRadius, DragValue, Margin, Pos2, RichText, ScrollArea,
    Slider, Stroke, StrokeKind, TextEdit,
};
use glam::Vec3;

use crate::state::EditorApp;
use crate::theme;

const FX_ACCENT: Color32 = Color32::from_rgb(0x38, 0xF2, 0xE6);

/// Built-in particle system presets exposed in the Aether FX preset selector.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum FxPreset {
    #[default]
    PlasmaSparks,
    EmberFountain,
    MagicAura,
}

impl FxPreset {
    pub const ALL: [Self; 3] = [Self::PlasmaSparks, Self::EmberFountain, Self::MagicAura];

    pub fn label(self) -> &'static str {
        match self {
            Self::PlasmaSparks => "Plasma Sparks",
            Self::EmberFountain => "Ember Fountain",
            Self::MagicAura => "Magic Aura",
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::PlasmaSparks => "plasma_sparks",
            Self::EmberFountain => "ember_fountain",
            Self::MagicAura => "magic_aura",
        }
    }

    pub fn default_path(self) -> &'static str {
        match self {
            Self::PlasmaSparks => "fx/plasma_sparks.fx.ron",
            Self::EmberFountain => "fx/ember_fountain.fx.ron",
            Self::MagicAura => "fx/magic_aura.fx.ron",
        }
    }

    pub fn build(self) -> FxSystemAsset {
        match self {
            Self::PlasmaSparks => FxSystemAsset::preset_plasma_sparks(),
            Self::EmberFountain => FxSystemAsset::preset_ember_fountain(),
            Self::MagicAura => FxSystemAsset::preset_magic_aura(),
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        let key = name.trim().to_ascii_lowercase().replace(['-', ' '], "_");
        match key.as_str() {
            "plasma_sparks" => Some(Self::PlasmaSparks),
            "ember_fountain" => Some(Self::EmberFountain),
            "magic_aura" => Some(Self::MagicAura),
            _ => None,
        }
    }
}

/// Interactive authoring state for the Aether FX particle editor panel.
pub struct FxEditorState {
    pub asset: FxSystemAsset,
    pub path: String,
    pub selected_preset: FxPreset,
    pub add_module_idx: usize,
    pub live_sync: bool,
    pub dirty: bool,
    pub status_msg: String,
    pub last_error: Option<String>,
}

impl Default for FxEditorState {
    fn default() -> Self {
        let preset = FxPreset::PlasmaSparks;
        Self {
            asset: preset.build(),
            path: preset.default_path().to_string(),
            selected_preset: preset,
            add_module_idx: 0,
            live_sync: true,
            dirty: false,
            status_msg: "Live · Plasma Sparks".to_string(),
            last_error: None,
        }
    }
}

impl FxEditorState {
    /// Loads a built-in FX preset and updates the active asset path.
    pub fn load_preset(&mut self, preset: FxPreset) {
        self.selected_preset = preset;
        self.asset = preset.build();
        self.path = preset.default_path().to_string();
        self.dirty = false;
        self.last_error = None;
        self.status_msg = format!("Preset · {}", preset.label());
    }

    /// Appends a default module instance from [`FxModule::catalog()`].
    pub fn add_module_from_catalog(&mut self, index: usize) -> bool {
        let catalog = FxModule::catalog();
        let Some(module) = catalog.get(index).cloned() else {
            return false;
        };
        let title = module.title();
        self.asset.modules.push(module);
        self.dirty = true;
        self.status_msg = format!("Added {title}");
        true
    }

    /// Removes the module at `index` from the authoring stack.
    pub fn remove_module(&mut self, index: usize) -> bool {
        if index >= self.asset.modules.len() {
            return false;
        }
        let removed = self.asset.modules.remove(index);
        self.dirty = true;
        self.status_msg = format!("Removed {}", removed.title());
        true
    }

    /// Compiles the current FX asset into a preview [`GpuEmitterParams`] block.
    #[cfg(test)]
    pub fn compile_preview_params(&self) -> aether_fx::GpuEmitterParams {
        self.asset
            .compile_gpu_params(Vec3::ZERO, 1.0 / 60.0, 0.0, 1, 1.0)
    }
}

fn module_accent(module: &FxModule) -> Color32 {
    match module {
        FxModule::SpawnRate { .. } | FxModule::SpawnBurst { .. } => theme::ACCENT_CYAN,
        FxModule::InitialVelocity { .. }
        | FxModule::InitialSpeed { .. }
        | FxModule::InitialSize { .. }
        | FxModule::InitialLifetime { .. } => theme::ACCENT_TEAL,
        FxModule::Gravity { .. }
        | FxModule::Drag { .. }
        | FxModule::VortexForce { .. }
        | FxModule::CurlTurbulence { .. } => theme::ACCENT_AMBER,
        FxModule::ColorOverLife { .. } | FxModule::SizeOverLife { .. } => theme::ACCENT_MAGENTA,
    }
}

fn to_color32(c: [f32; 4]) -> Color32 {
    Color32::from_rgba_unmultiplied(
        (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[3].clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}

fn paint_gradient_bar(ui: &mut egui::Ui, start: [f32; 4], mid: [f32; 4], end: [f32; 4], height: f32) {
    let w = ui.available_width().max(80.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, height), egui::Sense::hover());
    let painter = ui.painter().with_clip_rect(rect);
    let mut mesh = egui::Mesh::default();
    let x0 = rect.left();
    let xm = rect.center().x;
    let x1 = rect.right();
    let y0 = rect.top();
    let y1 = rect.bottom();
    let c0 = to_color32(start);
    let cm = to_color32(mid);
    let c1 = to_color32(end);

    mesh.colored_vertex(Pos2::new(x0, y0), c0);
    mesh.colored_vertex(Pos2::new(x0, y1), c0);
    mesh.colored_vertex(Pos2::new(xm, y0), cm);
    mesh.colored_vertex(Pos2::new(xm, y1), cm);
    mesh.colored_vertex(Pos2::new(x1, y0), c1);
    mesh.colored_vertex(Pos2::new(x1, y1), c1);
    mesh.add_triangle(0, 2, 1);
    mesh.add_triangle(1, 2, 3);
    mesh.add_triangle(2, 4, 3);
    mesh.add_triangle(3, 4, 5);

    painter.rect_filled(rect, CornerRadius::same(3), Color32::from_rgb(0x0B, 0x0E, 0x14));
    painter.add(egui::Shape::mesh(mesh));
    painter.rect_stroke(
        rect,
        CornerRadius::same(3),
        Stroke::new(1.0, theme::BORDER_STRONG),
        StrokeKind::Inside,
    );
}

fn drag_vec3_compact(ui: &mut egui::Ui, label: &str, v: &mut Vec3, speed: f64) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.add_sized(
            egui::vec2(46.0, 18.0),
            egui::Label::new(RichText::new(label).size(10.5).color(theme::TEXT_MUTED)),
        );
        let fw = ((ui.available_width() - 38.0) / 3.0).max(38.0);
        for (axis, col, val) in [
            ("X", theme::AXIS_X, &mut v.x),
            ("Y", theme::AXIS_Y, &mut v.y),
            ("Z", theme::AXIS_Z, &mut v.z),
        ] {
            ui.label(RichText::new(axis).size(10.0).color(col).strong());
            changed |= ui
                .add_sized(
                    egui::vec2(fw, 18.0),
                    DragValue::new(val).speed(speed).fixed_decimals(2),
                )
                .changed();
        }
    });
    changed
}

/// Renders the Aether FX dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    let mut apply_live = false;
    let mut assign_selected = false;
    let mut save_fx = false;
    let mut load_fx = false;
    let mut edited = false;

    let has_selection = app
        .selected_entity
        .is_some_and(|e| app.scene.is_alive(e));
    let active_particles = app.last_render_stats.active_particles;

    // Top authoring toolbar
    egui::Frame::NONE
        .fill(theme::BG_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                ui.label(RichText::new("✦ Aether FX").color(FX_ACCENT).strong().size(12.0));
                ui.separator();

                let mut chosen_preset = app.fx_editor.selected_preset;
                ComboBox::from_id_salt("fx_preset_combo")
                    .width(122.0)
                    .selected_text(chosen_preset.label())
                    .show_ui(ui, |ui| {
                        for preset in FxPreset::ALL {
                            ui.selectable_value(&mut chosen_preset, preset, preset.label());
                        }
                    });
                if chosen_preset != app.fx_editor.selected_preset {
                    app.fx_editor.load_preset(chosen_preset);
                    apply_live = true;
                }

                let apply_btn = Button::new(
                    RichText::new("⚡ Apply Live")
                        .size(11.0)
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(Color32::from_rgb(0x0E, 0x74, 0x90))
                .stroke(Stroke::new(1.0, FX_ACCENT));
                if ui
                    .add(apply_btn)
                    .on_hover_text("Push this FxSystemAsset live into ViewportRenderer")
                    .clicked()
                {
                    apply_live = true;
                }

                if ui
                    .add_enabled(
                        has_selection,
                        Button::new(RichText::new("Assign Selected").size(11.0)),
                    )
                    .on_hover_text("Attach or update ParticleEmitterComponent on selected entity")
                    .clicked()
                {
                    assign_selected = true;
                }

                ui.separator();
                ui.add_sized(
                    egui::vec2(168.0, 20.0),
                    TextEdit::singleline(&mut app.fx_editor.path).hint_text("fx/name.fx.ron"),
                );
                if ui.small_button("Save").clicked() {
                    save_fx = true;
                }
                if ui.small_button("Load").clicked() {
                    load_fx = true;
                }

                ui.checkbox(&mut app.fx_editor.live_sync, "Auto")
                    .on_hover_text("Automatically sync module changes to live GPU preview");

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let badge_col = if active_particles > 0 {
                        theme::ACCENT_GREEN
                    } else {
                        FX_ACCENT
                    };
                    theme::badge(
                        ui,
                        &format!("{active_particles} / {} ptcl", app.fx_editor.asset.max_particles),
                        badge_col,
                    );
                    if app.fx_editor.dirty {
                        theme::badge(ui, "EDITED", theme::ACCENT_AMBER);
                    } else if app.fx_editor.last_error.is_some() {
                        theme::badge(ui, "ERR", theme::ACCENT_RED);
                    }
                });
            });
        });

    ui.add_space(5.0);

    // Body: two columns when wide enough, stacked vertically in narrow panes.
    let avail_w = ui.available_width();
    let two_col = avail_w >= 640.0;
    let body_h = ui.available_height().max(120.0);

    if two_col {
        let left_w = (avail_w * 0.38).clamp(245.0, 320.0);
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(
                egui::vec2(left_w, body_h),
                egui::Layout::top_down(egui::Align::LEFT),
                |ui| {
                    ScrollArea::vertical()
                        .id_salt("fx_general_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            edited |= draw_general_settings(app, ui);
                        });
                },
            );
            ui.allocate_ui_with_layout(
                egui::vec2((ui.available_width() - 2.0).max(160.0), body_h),
                egui::Layout::top_down(egui::Align::LEFT),
                |ui| {
                    ScrollArea::vertical()
                        .id_salt("fx_modules_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            edited |= draw_module_stack(app, ui);
                        });
                },
            );
        });
    } else {
        ScrollArea::vertical()
            .id_salt("fx_stacked_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                edited |= draw_general_settings(app, ui);
                ui.add_space(6.0);
                edited |= draw_module_stack(app, ui);
            });
    }

    if edited {
        app.fx_editor.dirty = true;
        app.fx_editor.last_error = None;
        if app.fx_editor.live_sync {
            apply_live = true;
        }
    }

    if apply_live {
        app.queue_current_fx_system();
        let key = app.fx_editor.path.clone();
        app.fx_editor.status_msg = format!("Applied live · {key}");
    }
    if assign_selected {
        app.assign_fx_to_selected();
    }
    if save_fx {
        app.save_fx_system();
    }
    if load_fx {
        let rel = app.fx_editor.path.clone();
        app.open_fx_system(&rel);
    }
}

fn draw_general_settings(app: &mut EditorApp, ui: &mut egui::Ui) -> bool {
    let mut changed = false;
    let asset = &mut app.fx_editor.asset;

    theme::card_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("▌").color(FX_ACCENT).strong());
            ui.label(RichText::new("Emitter Settings").color(theme::TEXT_PRIMARY).strong().size(12.0));
        });
        ui.add_space(4.0);

        ui.horizontal(|ui| {
            ui.label(RichText::new("Name").size(11.0).color(theme::TEXT_MUTED));
            changed |= ui
                .add(TextEdit::singleline(&mut asset.name).desired_width(f32::INFINITY))
                .changed();
        });

        ui.horizontal(|ui| {
            ui.label(RichText::new("Max Particles").size(11.0).color(theme::TEXT_MUTED));
            let mut max_p = asset.max_particles.clamp(64, MAX_PARTICLES_PER_EMITTER);
            if ui
                .add(Slider::new(&mut max_p, 64..=MAX_PARTICLES_PER_EMITTER))
                .changed()
            {
                asset.max_particles = max_p;
                changed = true;
            }
        });

        ui.horizontal(|ui| {
            changed |= ui.checkbox(&mut asset.looping, "Looping").changed();
            ui.separator();
            ui.label(RichText::new("Blend").size(11.0).color(theme::TEXT_MUTED));
            let blend_label = match asset.blend_mode {
                FxBlendMode::Additive => "Additive",
                FxBlendMode::AlphaBlend => "AlphaBlend",
            };
            ComboBox::from_id_salt("fx_blend_combo")
                .width(96.0)
                .selected_text(blend_label)
                .show_ui(ui, |ui| {
                    changed |= ui
                        .selectable_value(&mut asset.blend_mode, FxBlendMode::Additive, "Additive")
                        .changed();
                    changed |= ui
                        .selectable_value(&mut asset.blend_mode, FxBlendMode::AlphaBlend, "AlphaBlend")
                        .changed();
                });
        });

        ui.horizontal(|ui| {
            ui.label(RichText::new("Emissive Boost").size(11.0).color(theme::TEXT_MUTED));
            changed |= ui
                .add(Slider::new(&mut asset.emissive_boost, 0.0..=8.0).fixed_decimals(2))
                .changed();
        });

        ui.separator();

        // Emitter shape selector + inline shape parameters
        let mut shape_kind = match asset.shape {
            EmitterShape::Point => 0,
            EmitterShape::Sphere { .. } => 1,
            EmitterShape::Cone { .. } => 2,
            EmitterShape::Box { .. } => 3,
            EmitterShape::Ring { .. } => 4,
        };
        let prev_kind = shape_kind;
        ui.horizontal(|ui| {
            ui.label(RichText::new("Shape").size(11.0).color(theme::TEXT_MUTED));
            ComboBox::from_id_salt("fx_shape_combo")
                .width(110.0)
                .selected_text(asset.shape.title())
                .show_ui(ui, |ui| {
                    for (idx, lbl) in ["Point", "Sphere", "Cone", "Box", "Ring"].iter().enumerate() {
                        ui.selectable_value(&mut shape_kind, idx, *lbl);
                    }
                });
        });
        if shape_kind != prev_kind {
            asset.shape = match shape_kind {
                0 => EmitterShape::Point,
                1 => EmitterShape::Sphere {
                    radius: 0.75,
                    shell_only: true,
                },
                2 => EmitterShape::Cone {
                    angle_deg: 24.0,
                    radius: 0.35,
                },
                3 => EmitterShape::Box {
                    half_extents: Vec3::splat(0.5),
                },
                _ => EmitterShape::Ring { radius: 0.85 },
            };
            changed = true;
        }

        match &mut asset.shape {
            EmitterShape::Point => {
                ui.label(
                    RichText::new("Origin point spawn")
                        .size(10.0)
                        .color(theme::TEXT_DIM),
                );
            }
            EmitterShape::Sphere { radius, shell_only } => {
                ui.horizontal(|ui| {
                    changed |= ui
                        .add(
                            DragValue::new(radius)
                                .speed(0.05)
                                .range(0.0..=20.0)
                                .prefix("r "),
                        )
                        .changed();
                    changed |= ui.checkbox(shell_only, "Shell Only").changed();
                });
            }
            EmitterShape::Cone { angle_deg, radius } => {
                ui.horizontal(|ui| {
                    changed |= ui
                        .add(
                            Slider::new(angle_deg, 0.0..=89.0)
                                .suffix("°")
                                .fixed_decimals(1),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            DragValue::new(radius)
                                .speed(0.05)
                                .range(0.0..=20.0)
                                .prefix("r "),
                        )
                        .changed();
                });
            }
            EmitterShape::Box { half_extents } => {
                changed |= drag_vec3_compact(ui, "Half", half_extents, 0.05);
                *half_extents = half_extents.max(Vec3::ZERO);
            }
            EmitterShape::Ring { radius } => {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Radius").size(10.5).color(theme::TEXT_MUTED));
                    changed |= ui
                        .add(Slider::new(radius, 0.0..=10.0).fixed_decimals(2))
                        .changed();
                });
            }
        }

        // Compiled summary + color ramp preview
        ui.separator();
        let params = asset.compile_gpu_params(Vec3::ZERO, 1.0 / 60.0, 0.0, 1, 1.0);
        paint_gradient_bar(ui, params.color_start, params.color_mid, params.color_end, 14.0);
        ui.add_space(3.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(format!(
                    "rate {:.0}/s · burst {:.0} · life {:.1}–{:.1}s · {} mods",
                    params.spawn_emissive_blend[0],
                    params.vortex_extra[1],
                    params.life_range_size_curve[0],
                    params.life_range_size_curve[1],
                    asset.modules.len()
                ))
                .monospace()
                .size(10.0)
                .color(theme::TEXT_MUTED),
            );
        });
        if let Some(ref err) = app.fx_editor.last_error {
            ui.label(RichText::new(err).size(10.0).color(theme::ACCENT_RED));
        } else {
            ui.label(
                RichText::new(&app.fx_editor.status_msg)
                    .size(10.0)
                    .color(theme::TEXT_DIM),
            );
        }
    });

    changed
}

fn draw_module_stack(app: &mut EditorApp, ui: &mut egui::Ui) -> bool {
    let mut changed = false;
    let catalog = FxModule::catalog();

    theme::card_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("▌").color(theme::ACCENT_VIOLET).strong());
            ui.label(RichText::new("Module Stack").color(theme::TEXT_PRIMARY).strong().size(12.0));
            ui.separator();

            let sel_idx = app
                .fx_editor
                .add_module_idx
                .min(catalog.len().saturating_sub(1));
            app.fx_editor.add_module_idx = sel_idx;
            ComboBox::from_id_salt("fx_add_module_combo")
                .width(128.0)
                .selected_text(catalog[sel_idx].title())
                .show_ui(ui, |ui| {
                    for (i, m) in catalog.iter().enumerate() {
                        ui.selectable_value(&mut app.fx_editor.add_module_idx, i, m.title());
                    }
                });
            if ui
                .add(
                    Button::new(RichText::new("+ Add").size(10.5).color(FX_ACCENT))
                        .fill(theme::BG_INPUT),
                )
                .clicked()
                && app.fx_editor.add_module_from_catalog(app.fx_editor.add_module_idx)
            {
                changed = true;
            }
        });
        ui.add_space(4.0);

        let mut remove_idx: Option<usize> = None;
        let mut move_swap: Option<(usize, usize)> = None;
        let module_count = app.fx_editor.asset.modules.len();

        for (idx, module) in app.fx_editor.asset.modules.iter_mut().enumerate() {
            let accent = module_accent(module);
            let title = module.title();
            ui.push_id(("fx_mod", idx), |ui| {
                egui::Frame::NONE
                    .fill(theme::BG_INPUT)
                    .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::symmetric(8, 5))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("▌").color(accent).strong());
                            ui.label(
                                RichText::new(title)
                                    .size(11.0)
                                    .strong()
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui
                                    .add(
                                        Button::new(
                                            RichText::new("×").size(11.5).color(theme::TEXT_MUTED),
                                        )
                                        .frame(false),
                                    )
                                    .on_hover_text("Remove module")
                                    .clicked()
                                {
                                    remove_idx = Some(idx);
                                }
                                if idx + 1 < module_count
                                    && ui
                                        .add(
                                            Button::new(
                                                RichText::new("↓").size(10.0).color(theme::TEXT_DIM),
                                            )
                                            .frame(false),
                                        )
                                        .on_hover_text("Move down")
                                        .clicked()
                                {
                                    move_swap = Some((idx, idx + 1));
                                }
                                if idx > 0
                                    && ui
                                        .add(
                                            Button::new(
                                                RichText::new("↑").size(10.0).color(theme::TEXT_DIM),
                                            )
                                            .frame(false),
                                        )
                                        .on_hover_text("Move up")
                                        .clicked()
                                {
                                    move_swap = Some((idx - 1, idx));
                                }
                            });
                        });

                        match module {
                            FxModule::SpawnRate { rate } => {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Rate/s").size(10.5).color(theme::TEXT_MUTED));
                                    changed |= ui
                                        .add(Slider::new(rate, 0.0..=2000.0).fixed_decimals(0))
                                        .changed();
                                });
                            }
                            FxModule::SpawnBurst { count, interval } => {
                                ui.horizontal(|ui| {
                                    changed |= ui
                                        .add(
                                            DragValue::new(count)
                                                .speed(1.0)
                                                .range(0..=MAX_PARTICLES_PER_EMITTER)
                                                .prefix("count "),
                                        )
                                        .changed();
                                    changed |= ui
                                        .add(
                                            DragValue::new(interval)
                                                .speed(0.05)
                                                .range(0.0..=20.0)
                                                .prefix("every ")
                                                .suffix("s"),
                                        )
                                        .changed();
                                });
                            }
                            FxModule::InitialVelocity { min, max } => {
                                changed |= drag_vec3_compact(ui, "Min", min, 0.05);
                                changed |= drag_vec3_compact(ui, "Max", max, 0.05);
                            }
                            FxModule::InitialSpeed { min, max } => {
                                ui.horizontal(|ui| {
                                    changed |= ui
                                        .add(
                                            DragValue::new(min)
                                                .speed(0.05)
                                                .range(0.0..=30.0)
                                                .prefix("min "),
                                        )
                                        .changed();
                                    changed |= ui
                                        .add(
                                            DragValue::new(max)
                                                .speed(0.05)
                                                .range(0.0..=30.0)
                                                .prefix("max "),
                                        )
                                        .changed();
                                });
                            }
                            FxModule::InitialSize { min, max } => {
                                ui.horizontal(|ui| {
                                    changed |= ui
                                        .add(
                                            DragValue::new(min)
                                                .speed(0.005)
                                                .range(0.005..=2.0)
                                                .fixed_decimals(3)
                                                .prefix("min "),
                                        )
                                        .changed();
                                    changed |= ui
                                        .add(
                                            DragValue::new(max)
                                                .speed(0.005)
                                                .range(0.005..=2.0)
                                                .fixed_decimals(3)
                                                .prefix("max "),
                                        )
                                        .changed();
                                });
                            }
                            FxModule::InitialLifetime { min, max } => {
                                ui.horizontal(|ui| {
                                    changed |= ui
                                        .add(
                                            DragValue::new(min)
                                                .speed(0.05)
                                                .range(0.05..=20.0)
                                                .prefix("min ")
                                                .suffix("s"),
                                        )
                                        .changed();
                                    changed |= ui
                                        .add(
                                            DragValue::new(max)
                                                .speed(0.05)
                                                .range(0.05..=20.0)
                                                .prefix("max ")
                                                .suffix("s"),
                                        )
                                        .changed();
                                });
                            }
                            FxModule::Gravity { accel } => {
                                changed |= drag_vec3_compact(ui, "Accel", accel, 0.1);
                            }
                            FxModule::Drag { coefficient } => {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Coeff").size(10.5).color(theme::TEXT_MUTED));
                                    changed |= ui
                                        .add(Slider::new(coefficient, 0.0..=5.0).fixed_decimals(2))
                                        .changed();
                                });
                            }
                            FxModule::VortexForce {
                                axis,
                                strength,
                                radius,
                            } => {
                                changed |= drag_vec3_compact(ui, "Axis", axis, 0.05);
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Str").size(10.5).color(theme::TEXT_MUTED));
                                    changed |= ui
                                        .add(Slider::new(strength, -20.0..=20.0).fixed_decimals(2))
                                        .changed();
                                    changed |= ui
                                        .add(
                                            DragValue::new(radius)
                                                .speed(0.05)
                                                .range(0.05..=20.0)
                                                .prefix("r "),
                                        )
                                        .changed();
                                });
                            }
                            FxModule::CurlTurbulence {
                                frequency,
                                strength,
                            } => {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Freq").size(10.5).color(theme::TEXT_MUTED));
                                    changed |= ui
                                        .add(Slider::new(frequency, 0.0..=8.0).fixed_decimals(2))
                                        .changed();
                                    ui.label(RichText::new("Str").size(10.5).color(theme::TEXT_MUTED));
                                    changed |= ui
                                        .add(Slider::new(strength, 0.0..=8.0).fixed_decimals(2))
                                        .changed();
                                });
                            }
                            FxModule::ColorOverLife { start, mid, end } => {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Start").size(10.0).color(theme::TEXT_MUTED));
                                    changed |= ui.color_edit_button_rgba_unmultiplied(start).changed();
                                    ui.label(RichText::new("Mid").size(10.0).color(theme::TEXT_MUTED));
                                    changed |= ui.color_edit_button_rgba_unmultiplied(mid).changed();
                                    ui.label(RichText::new("End").size(10.0).color(theme::TEXT_MUTED));
                                    changed |= ui.color_edit_button_rgba_unmultiplied(end).changed();
                                });
                                paint_gradient_bar(ui, *start, *mid, *end, 10.0);
                            }
                            FxModule::SizeOverLife {
                                start_scale,
                                end_scale,
                            } => {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Start").size(10.5).color(theme::TEXT_MUTED));
                                    changed |= ui
                                        .add(Slider::new(start_scale, 0.0..=4.0).fixed_decimals(2))
                                        .changed();
                                    ui.label(RichText::new("End").size(10.5).color(theme::TEXT_MUTED));
                                    changed |= ui
                                        .add(Slider::new(end_scale, 0.0..=4.0).fixed_decimals(2))
                                        .changed();
                                });
                            }
                        }
                    });
                ui.add_space(3.0);
            });
        }

        if let Some((a, b)) = move_swap {
            app.fx_editor.asset.modules.swap(a, b);
            changed = true;
        }
        if let Some(i) = remove_idx {
            changed |= app.fx_editor.remove_module(i);
        }
        if app.fx_editor.asset.modules.is_empty() {
            ui.label(
                RichText::new("No modules — pick one above and click + Add.")
                    .size(10.5)
                    .color(theme::TEXT_DIM),
            );
        }
    });

    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fx_preset_editing_and_gpu_compile() {
        let mut state = FxEditorState::default();
        assert_eq!(state.asset, FxSystemAsset::preset_plasma_sparks());
        assert_eq!(state.selected_preset, FxPreset::PlasmaSparks);

        state.load_preset(FxPreset::EmberFountain);
        assert_eq!(state.asset, FxSystemAsset::preset_ember_fountain());
        assert_eq!(state.path, "fx/ember_fountain.fx.ron");

        let before_len = state.asset.modules.len();
        assert!(state.add_module_from_catalog(0));
        assert_eq!(state.asset.modules.len(), before_len + 1);
        assert!(state.dirty);

        // Compile params must remain valid & finite after edits.
        let p_before = state.compile_preview_params();
        assert!(p_before.spawn_emissive_blend[0] > 220.0);
        assert!(state.remove_module(before_len));
        assert_eq!(state.asset.modules.len(), before_len);
        assert!(!state.remove_module(999));

        state.load_preset(FxPreset::MagicAura);
        let p_aura = state.compile_preview_params();
        assert_eq!(p_aura.time_seed_max_shape[2], 512.0);
        assert_eq!(p_aura.time_seed_max_shape[3], EmitterShape::Ring { radius: 1.1 }.kind_id());
    }
}
