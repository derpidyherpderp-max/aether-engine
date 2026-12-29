//! Card-based ECS component Inspector with PBR material pickers, physics descriptors, and Add Component menu.

use aether_assets::BUILTIN_RIGGED_BIPED;
use aether_core::FieldValue;
use aether_scene::{
    apply_all_overrides_to_prefab, apply_override_to_prefab, compute_prefab_diff,
    create_prefab_variant, revert_all_prefab_overrides, revert_prefab_field, save_prefab_ron,
    Active, AudioListenerTag, AudioSourceDesc, BehaviorTreeRef, BlueprintRef, BodyType,
    CameraComponent, CameraProjection, Collider2DDesc, Collider2DShape, Collider3DDesc,
    Collider3DShape, EditorCommand, FsmRef, Light2D, Light2DKind, LightComponent, LightKind,
    MaterialData, MeshRenderer, MeshSource, Name, NativePluginRef, NavAgentComponent,
    NetworkAuthority, NetworkIdentity, NetworkSyncState, ParticleEmitterComponent,
    PostProcessVolume, PrefabInstance, PrimitiveKind, RhaiScriptRef,
    RigidBody2DDesc, RigidBody3DDesc, SequencePlayerRef, SkinnedMesh, SplineComponent, Sprite2D,
    Tag, TerrainComponent, Tilemap2D, Transform, UiCanvasComponent, VirtualCamera,
    VoxelTerrainComponent, WasmScriptRef, WorldPartitionComponent,
};
use egui::{Button, Color32, ComboBox, CornerRadius, DragValue, RichText, ScrollArea, Slider, Stroke, TextEdit};
use glam::{Vec2, Vec3};

use crate::dock::{focus_tab, EditorTab};
use crate::fx_panel::FxPreset;
use crate::state::{EditorApp, TransformEditSnapshot};
use crate::theme;

fn format_field_value(v: &FieldValue) -> String {
    match v {
        FieldValue::Bool(b) => b.to_string(),
        FieldValue::Int(i) => i.to_string(),
        FieldValue::Float(f) => format!("{f:.2}"),
        FieldValue::Vec2(v) => format!("({:.2}, {:.2})", v.x, v.y),
        FieldValue::Vec3(v) => format!("({:.2}, {:.2}, {:.2})", v.x, v.y, v.z),
        FieldValue::Color(c) => format!("[{:.2}, {:.2}, {:.2}, {:.2}]", c[0], c[1], c[2], c[3]),
        FieldValue::String(s) => {
            if s.is_empty() {
                "\"\"".to_string()
            } else {
                s.clone()
            }
        }
    }
}

fn drag_vec3_row(ui: &mut egui::Ui, label: &str, v: &mut Vec3, speed: f64) -> (bool, bool, bool) {
    let mut changed = false;
    let mut started = false;
    let mut stopped = false;

    ui.horizontal(|ui| {
        ui.add_sized(
            egui::vec2(58.0, 18.0),
            egui::Label::new(RichText::new(label).size(11.0).color(theme::TEXT_MUTED)),
        );
        let field_w = ((ui.available_width() - 36.0) / 3.0).max(40.0);
        for (axis, col, val) in [
            ("X", theme::AXIS_X, &mut v.x),
            ("Y", theme::AXIS_Y, &mut v.y),
            ("Z", theme::AXIS_Z, &mut v.z),
        ] {
            ui.label(RichText::new(axis).size(10.5).color(col).strong());
            let r = ui.add_sized(
                egui::vec2(field_w, 18.0),
                DragValue::new(val).speed(speed).fixed_decimals(2),
            );
            changed |= r.changed();
            started |= r.drag_started();
            stopped |= r.drag_stopped();
        }
    });
    (changed, started, stopped)
}

fn section_header(ui: &mut egui::Ui, title: &str, accent: Color32, removable: bool) -> bool {
    let mut remove = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("▌").color(accent).strong());
        ui.label(RichText::new(title).color(theme::TEXT_PRIMARY).strong().size(12.0));
        if removable {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add(
                        Button::new(RichText::new("×").color(theme::TEXT_MUTED).size(12.0))
                            .frame(false),
                    )
                    .on_hover_text("Remove component")
                    .clicked()
                {
                    remove = true;
                }
            });
        }
    });
    ui.add_space(3.0);
    remove
}

/// Renders the Inspector dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    let Some(entity) = app.selected_entity.filter(|&e| app.scene.is_alive(e)) else {
        ui.vertical_centered(|ui| {
            ui.add_space(48.0);
            ui.label(RichText::new("No Entity Selected").color(theme::TEXT_MUTED).size(13.0));
            ui.add_space(4.0);
            ui.label(
                RichText::new("Click an entity in the Viewport or Outliner.")
                    .color(theme::TEXT_DIM)
                    .size(11.0),
            );
        });
        return;
    };

    let mut pending_open_bp: Option<String> = None;
    let mut pending_open_script: Option<String> = None;
    let mut pending_open_matgraph: Option<String> = None;
    let mut pending_open_fx: Option<String> = None;
    let mut pending_open_seq: Option<String> = None;
    let mut pending_open_tilemap = false;
    let mut pending_open_terrain = false;
    let mut pending_open_ai = false;
    let mut pending_open_ui = false;
    let mut pending_open_plugins = false;
    let mut pending_open_net = false;
    let mut remove_mesh = false;
    let mut remove_light = false;
    let mut remove_cam = false;
    let mut remove_vcam = false;
    let mut remove_ppv = false;
    let mut remove_fx = false;
    let mut remove_sprite = false;
    let mut remove_tilemap = false;
    let mut remove_light2d = false;
    let mut remove_skinned = false;
    let mut remove_seq_player = false;
    let mut remove_rb3d = false;
    let mut remove_col3d = false;
    let mut remove_rb2d = false;
    let mut remove_col2d = false;
    let mut remove_bp = false;
    let mut remove_rhai = false;
    let mut remove_wasm = false;
    let mut remove_plugin = false;
    let mut remove_audio = false;
    let mut remove_listener = false;
    let mut remove_terrain = false;
    let mut remove_voxel = false;
    let mut remove_spline = false;
    let mut remove_wp = false;
    let mut remove_nav_agent = false;
    let mut remove_bt = false;
    let mut remove_fsm = false;
    let mut remove_ui_canvas = false;
    let mut remove_net_id = false;
    let mut remove_net_sync = false;

    ScrollArea::vertical()
        .id_salt("inspector_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 6.0;

            if let Some(guid) = app.scene.guid_of(entity) {
                if app.net_editor.codev.is_locked_by_other(guid) {
                    let owner = app
                        .net_editor
                        .codev
                        .locked_by(guid)
                        .map(|(_, n)| n)
                        .unwrap_or_else(|| "Peer".to_string());
                    egui::Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(0xF5, 0x9E, 0x0B, 0x22))
                        .stroke(Stroke::new(1.0, theme::ACCENT_AMBER))
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(egui::Margin::symmetric(8, 5))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(format!(
                                    "Soft-locked by {owner} (Co-Dev) — edits are guarded until unlocked."
                                ))
                                .size(10.5)
                                .strong()
                                .color(theme::ACCENT_AMBER),
                            );
                        });
                }
            }

            // Identity Card: Name, Tag, Active, GUID
            theme::card_frame().show(ui, |ui| {
                let mut name = app
                    .scene
                    .world
                    .get::<&Name>(entity)
                    .map(|n| n.0.clone())
                    .unwrap_or_default();
                let mut tag = app
                    .scene
                    .world
                    .get::<&Tag>(entity)
                    .map(|t| t.0.clone())
                    .unwrap_or_default();
                let mut active = app
                    .scene
                    .world
                    .get::<&Active>(entity)
                    .map(|a| a.0)
                    .unwrap_or(true);

                ui.horizontal(|ui| {
                    if ui.checkbox(&mut active, "").changed() {
                        let _ = app.scene.world.insert_one(entity, Active(active));
                    }
                    let resp = ui.add_sized(
                        egui::vec2(ui.available_width(), 22.0),
                        TextEdit::singleline(&mut name),
                    );
                    if resp.changed() {
                        let _ = app.scene.world.insert_one(entity, Name(name.clone()));
                        if let Some(guid) = app.scene.guid_of(entity) {
                            app.broadcast_codev_op(aether_net::CoDevOp::SetName { guid, name });
                        }
                    }
                });

                ui.horizontal(|ui| {
                    ui.label(RichText::new("Tag").size(11.0).color(theme::TEXT_MUTED));
                    let resp = ui.add_sized(
                        egui::vec2(ui.available_width(), 20.0),
                        TextEdit::singleline(&mut tag).hint_text("untagged"),
                    );
                    if resp.changed() {
                        let _ = app.scene.world.insert_one(entity, Tag(tag));
                    }
                });

                if let Some(guid) = app.scene.guid_of(entity) {
                    let s = guid.0.to_string();
                    ui.label(
                        RichText::new(format!("GUID  {}…", &s[..13]))
                            .monospace()
                            .size(10.0)
                            .color(theme::TEXT_DIM),
                    );
                }
            });

            // Visual Prefab Overrides Card
            if let Some(inst) = app
                .scene
                .world
                .get::<&PrefabInstance>(entity)
                .ok()
                .map(|p| (*p).clone())
            {
                let mut refresh_base = false;
                let mut revert_key: Option<String> = None;
                let mut apply_key: Option<String> = None;
                let mut revert_all = false;
                let mut apply_all = false;
                let mut save_variant = false;

                let base_opt = app.load_base_prefab_cached(&inst.source);
                theme::card_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("▌").color(theme::ACCENT_VIOLET).strong());
                        ui.label(
                            RichText::new("Prefab Overrides")
                                .color(theme::TEXT_PRIMARY)
                                .strong()
                                .size(12.0),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("↻").on_hover_text("Reload base prefab from disk").clicked() {
                                refresh_base = true;
                            }
                        });
                    });
                    theme::badge(ui, &inst.source, theme::ACCENT_VIOLET);
                    ui.add_space(2.0);

                    if let Some(ref base) = base_opt {
                        let diffs = compute_prefab_diff(&app.scene, entity, base);
                        if diffs.is_empty() {
                            ui.label(
                                RichText::new("Matches base prefab (no overrides)")
                                    .size(10.5)
                                    .color(theme::ACCENT_GREEN),
                            );
                        } else {
                            for diff in &diffs {
                                egui::Frame::NONE
                                    .fill(Color32::from_rgba_unmultiplied(0xF5, 0x9E, 0x0B, 0x1A))
                                    .stroke(Stroke::new(
                                        0.8,
                                        Color32::from_rgba_unmultiplied(0xF5, 0x9E, 0x0B, 0x80),
                                    ))
                                    .corner_radius(CornerRadius::same(3))
                                    .inner_margin(egui::Margin::symmetric(5, 3))
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new(format!(
                                                "{}: {} → {}",
                                                diff.key,
                                                format_field_value(&diff.base_value),
                                                format_field_value(&diff.current_value)
                                            ))
                                            .monospace()
                                            .size(9.5)
                                            .color(theme::ACCENT_AMBER),
                                        );
                                        ui.horizontal(|ui| {
                                            if ui.small_button("Revert").clicked() {
                                                revert_key = Some(diff.key.clone());
                                            }
                                            if ui.small_button("Apply").clicked() {
                                                apply_key = Some(diff.key.clone());
                                            }
                                        });
                                    });
                            }
                            ui.add_space(3.0);
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("Revert All").clicked() {
                                    revert_all = true;
                                }
                                if ui.button("Apply All").clicked() {
                                    apply_all = true;
                                }
                            });
                        }

                        ui.add_space(3.0);
                        ui.horizontal(|ui| {
                            if app.prefab_variant_name.is_empty() {
                                let slug = app.entity_name(entity).to_lowercase().replace(' ', "_");
                                app.prefab_variant_name = format!("{slug}_variant");
                            }
                            ui.add(
                                TextEdit::singleline(&mut app.prefab_variant_name)
                                    .desired_width(110.0)
                                    .hint_text("variant name"),
                            );
                            if ui
                                .add(
                                    Button::new(
                                        RichText::new("Save Variant").color(theme::ACCENT_VIOLET).size(10.5),
                                    )
                                    .fill(theme::BG_BASE),
                                )
                                .clicked()
                            {
                                save_variant = true;
                            }
                        });
                    } else {
                        ui.label(
                            RichText::new("Base .prefab.ron not found on disk.")
                                .size(10.5)
                                .color(theme::ACCENT_RED),
                        );
                    }
                });

                if refresh_base {
                    app.prefab_cache.remove(&inst.source);
                }
                if let Some(ref base) = base_opt {
                    if let Some(key) = revert_key {
                        if revert_prefab_field(&mut app.scene, entity, base, &key) {
                            app.set_toast(format!("Reverted {key}"));
                        }
                    } else if let Some(key) = apply_key {
                        let mut updated = base.clone();
                        if apply_override_to_prefab(&app.scene, entity, &mut updated, &key) {
                            let abs = app.assets.resolve_path(&inst.source);
                            match save_prefab_ron(&updated, &abs) {
                                Ok(()) => {
                                    app.prefab_cache.insert(inst.source.clone(), Some(updated));
                                    let _ = app.assets.scan();
                                    app.set_toast(format!("Applied {key} to prefab"));
                                }
                                Err(e) => app.console.error("prefab", format!("Save failed: {e}")),
                            }
                        }
                    } else if revert_all {
                        let n = revert_all_prefab_overrides(&mut app.scene, entity, base);
                        app.set_toast(format!("Reverted {n} override(s)"));
                    } else if apply_all {
                        let mut updated = base.clone();
                        let n = apply_all_overrides_to_prefab(&app.scene, entity, &mut updated);
                        let abs = app.assets.resolve_path(&inst.source);
                        match save_prefab_ron(&updated, &abs) {
                            Ok(()) => {
                                app.prefab_cache.insert(inst.source.clone(), Some(updated));
                                let _ = app.assets.scan();
                                app.set_toast(format!("Applied {n} override(s)"));
                            }
                            Err(e) => app.console.error("prefab", format!("Save failed: {e}")),
                        }
                    } else if save_variant {
                        let diffs = compute_prefab_diff(&app.scene, entity, base);
                        let ov_map = diffs
                            .into_iter()
                            .map(|d| (d.key, d.current_value))
                            .collect();
                        let vname = app.prefab_variant_name.trim().to_string();
                        let slug = if vname.is_empty() {
                            "variant".to_string()
                        } else {
                            vname.to_lowercase().replace(' ', "_")
                        };
                        let variant = create_prefab_variant(&vname, &inst.source, base, ov_map);
                        let rel = format!("prefabs/{slug}.prefab.ron");
                        let abs = app.assets.resolve_path(&rel);
                        match save_prefab_ron(&variant, &abs) {
                            Ok(()) => {
                                let _ = app.assets.scan();
                                app.console.info("prefab", format!("Saved variant '{rel}'"));
                                app.set_toast(format!("Saved variant {slug}"));
                            }
                            Err(e) => app.console.error("prefab", format!("Variant save failed: {e}")),
                        }
                    }
                }
            }

            // Transform Card
            if let Some(mut tf) = app.scene.world.get::<&Transform>(entity).ok().map(|t| *t) {
                let mut changed = false;
                let mut started = false;
                let mut stopped = false;

                theme::card_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("▌").color(theme::ACCENT_CYAN).strong());
                        ui.label(RichText::new("Transform").color(theme::TEXT_PRIMARY).strong().size(12.0));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Reset").clicked() {
                                if let Some(guid) = app.scene.guid_of(entity) {
                                    app.history.push(EditorCommand::SetTransform {
                                        entity: guid,
                                        before: tf,
                                        after: Transform::default(),
                                    });
                                }
                                tf = Transform::default();
                                changed = true;
                            }
                        });
                    });
                    ui.add_space(3.0);

                    let (c1, s1, e1) = drag_vec3_row(ui, "Position", &mut tf.position, 0.05);
                    let mut euler = tf.euler_degrees();
                    for c in [&mut euler.x, &mut euler.y, &mut euler.z] {
                        if c.abs() < 1e-4 {
                            *c = 0.0;
                        }
                    }
                    let (c2, s2, e2) = drag_vec3_row(ui, "Rotation", &mut euler, 0.5);
                    if c2 {
                        tf.set_euler_degrees(euler);
                    }
                    let (c3, s3, e3) = drag_vec3_row(ui, "Scale", &mut tf.scale, 0.05);
                    changed |= c1 || c2 || c3;
                    started = s1 || s2 || s3;
                    stopped = e1 || e2 || e3;
                });

                if started {
                    if let Some(guid) = app.scene.guid_of(entity) {
                        app.transform_edit_snapshot = Some(TransformEditSnapshot {
                            entity_guid: guid,
                            before: tf,
                        });
                    }
                }
                if changed {
                    let _ = app.scene.world.insert_one(entity, tf);
                    app.scene.propagate_transforms();
                }
                if stopped {
                    if let Some(snap) = app.transform_edit_snapshot.take() {
                        app.broadcast_codev_op(aether_net::CoDevOp::SetTransform {
                            guid: snap.entity_guid,
                            position: tf.position,
                            rotation: tf.rotation,
                            scale: tf.scale,
                        });
                        app.history.push(EditorCommand::SetTransform {
                            entity: snap.entity_guid,
                            before: snap.before,
                            after: tf,
                        });
                    }
                }
            }

            // MeshRenderer Card
            if let Some(mut mr) = app.scene.world.get::<&MeshRenderer>(entity).ok().map(|m| (*m).clone()) {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_mesh = section_header(ui, "Mesh Renderer", theme::ACCENT_CYAN, true);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Mesh").size(11.0).color(theme::TEXT_MUTED));
                        let mesh_label = match &mr.mesh {
                            MeshSource::Primitive(p) => format!("{p:?}"),
                            MeshSource::Asset(s) => s.clone(),
                        };
                        ComboBox::from_id_salt("mesh_kind_combo")
                            .width(140.0)
                            .selected_text(mesh_label)
                            .show_ui(ui, |ui| {
                                for p in [
                                    PrimitiveKind::Cube,
                                    PrimitiveKind::Sphere,
                                    PrimitiveKind::Plane,
                                    PrimitiveKind::Cylinder,
                                    PrimitiveKind::Capsule,
                                    PrimitiveKind::Torus,
                                    PrimitiveKind::Quad,
                                ] {
                                    if ui
                                        .selectable_value(&mut mr.mesh, MeshSource::Primitive(p), format!("{p:?}"))
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                }
                            });
                    });

                    ui.horizontal(|ui| {
                        changed |= ui.checkbox(&mut mr.visible, "Visible").changed();
                        changed |= ui.checkbox(&mut mr.cast_shadows, "Cast Shadows").changed();
                    });
                    changed |= ui
                        .checkbox(&mut mr.use_meshlets, "Use Meshlets")
                        .on_hover_text("Enable clustered meshlet LOD & Hi-Z/cone GPU culling")
                        .changed();

                    ui.separator();
                    ui.label(RichText::new("PBR Material").size(11.0).color(theme::ACCENT_CYAN));
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Base Color").size(11.0).color(theme::TEXT_MUTED));
                        let mut rgba = mr.material.base_color;
                        if ui.color_edit_button_rgba_unmultiplied(&mut rgba).changed() {
                            mr.material.base_color = rgba;
                            changed = true;
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Metallic").size(11.0).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(Slider::new(&mut mr.material.metallic, 0.0..=1.0).fixed_decimals(2))
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Roughness").size(11.0).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(Slider::new(&mut mr.material.roughness, 0.04..=1.0).fixed_decimals(2))
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Emissive").size(11.0).color(theme::TEXT_MUTED));
                        let mut rgb = mr.material.emissive;
                        if ui.color_edit_button_rgb(&mut rgb).changed() {
                            mr.material.emissive = rgb;
                            changed = true;
                        }
                        changed |= ui
                            .add(
                                DragValue::new(&mut mr.material.emissive_strength)
                                    .speed(0.1)
                                    .range(0.0..=20.0)
                                    .prefix("×"),
                            )
                            .changed();
                    });
                    let mut tex = mr.material.albedo_texture.clone().unwrap_or_default();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Albedo Tex").size(11.0).color(theme::TEXT_MUTED));
                        if ui.add(TextEdit::singleline(&mut tex).hint_text("none")).changed() {
                            mr.material.albedo_texture = (!tex.trim().is_empty()).then_some(tex);
                            changed = true;
                        }
                    });
                    let mut ntex = mr.material.normal_texture.clone().unwrap_or_default();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Normal Tex").size(11.0).color(theme::TEXT_MUTED));
                        if ui.add(TextEdit::singleline(&mut ntex).hint_text("none")).changed() {
                            mr.material.normal_texture = (!ntex.trim().is_empty()).then_some(ntex);
                            changed = true;
                        }
                    });
                    let mut sg = mr.material.shader_graph.clone().unwrap_or_default();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Shader").size(11.0).color(theme::TEXT_MUTED));
                        if ui
                            .add(TextEdit::singleline(&mut sg).hint_text("materials/*.matgraph.ron"))
                            .changed()
                        {
                            mr.material.shader_graph = (!sg.trim().is_empty()).then_some(sg.clone());
                            changed = true;
                        }
                    });
                    if ui
                        .add(
                            Button::new(
                                RichText::new("◈ Open in Shader Graph")
                                    .color(Color32::from_rgb(0xC0, 0x84, 0xFC))
                                    .size(10.5),
                            )
                            .fill(Color32::from_rgba_unmultiplied(0xA7, 0x8B, 0xFA, 0x24)),
                        )
                        .clicked()
                    {
                        let target = mr
                            .material
                            .shader_graph
                            .clone()
                            .unwrap_or_else(|| app.shader_graph_editor.path.clone());
                        pending_open_matgraph = Some(target);
                    }
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, mr);
                }
            }

            // LightComponent Card
            if let Some(mut light) = app.scene.world.get::<&LightComponent>(entity).ok().map(|l| *l) {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_light = section_header(ui, "Light", theme::ACCENT_GOLD, true);
                    let mut kind_idx = match light.kind {
                        LightKind::Directional => 0,
                        LightKind::Point { .. } => 1,
                        LightKind::Spot { .. } => 2,
                    };
                    let prev_idx = kind_idx;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Type").size(11.0).color(theme::TEXT_MUTED));
                        ComboBox::from_id_salt("light_kind_combo")
                            .selected_text(["Directional", "Point", "Spot"][kind_idx])
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut kind_idx, 0, "Directional");
                                ui.selectable_value(&mut kind_idx, 1, "Point");
                                ui.selectable_value(&mut kind_idx, 2, "Spot");
                            });
                    });
                    if kind_idx != prev_idx {
                        light.kind = match kind_idx {
                            0 => LightKind::Directional,
                            1 => LightKind::Point { range: 15.0 },
                            _ => LightKind::Spot {
                                range: 18.0,
                                inner_deg: 20.0,
                                outer_deg: 35.0,
                            },
                        };
                        changed = true;
                    }
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Color").size(11.0).color(theme::TEXT_MUTED));
                        changed |= ui.color_edit_button_rgb(&mut light.color).changed();
                        changed |= ui
                            .add(DragValue::new(&mut light.intensity).speed(0.1).range(0.0..=100.0).prefix("int "))
                            .changed();
                    });
                    match &mut light.kind {
                        LightKind::Directional => {}
                        LightKind::Point { range } => {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Range").size(11.0).color(theme::TEXT_MUTED));
                                changed |= ui.add(DragValue::new(range).speed(0.25).range(0.5..=200.0)).changed();
                            });
                        }
                        LightKind::Spot { range, inner_deg, outer_deg } => {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Range").size(11.0).color(theme::TEXT_MUTED));
                                changed |= ui.add(DragValue::new(range).speed(0.25).range(0.5..=200.0)).changed();
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Angles").size(11.0).color(theme::TEXT_MUTED));
                                changed |= ui.add(DragValue::new(inner_deg).range(0.0..=89.0).suffix("°")).changed();
                                changed |= ui.add(DragValue::new(outer_deg).range(1.0..=90.0).suffix("°")).changed();
                            });
                        }
                    }
                    changed |= ui.checkbox(&mut light.cast_shadows, "Cast Shadows").changed();
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, light);
                }
            }

            // CameraComponent Card
            if let Some(mut cam) = app.scene.world.get::<&CameraComponent>(entity).ok().map(|c| *c) {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_cam = section_header(ui, "Camera", theme::ACCENT_VIOLET, true);
                    changed |= ui.checkbox(&mut cam.is_primary, "Primary Camera").changed();
                    match &mut cam.projection {
                        CameraProjection::Perspective { fov_y_deg } => {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("FOV Y").size(11.0).color(theme::TEXT_MUTED));
                                changed |= ui.add(Slider::new(fov_y_deg, 15.0..=120.0).suffix("°")).changed();
                            });
                        }
                        CameraProjection::Orthographic { size } => {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Ortho Size").size(11.0).color(theme::TEXT_MUTED));
                                changed |= ui.add(DragValue::new(size).speed(0.1).range(0.5..=200.0)).changed();
                            });
                        }
                    }
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Clip").size(11.0).color(theme::TEXT_MUTED));
                        changed |= ui.add(DragValue::new(&mut cam.near).speed(0.01).prefix("n ")).changed();
                        changed |= ui.add(DragValue::new(&mut cam.far).speed(1.0).prefix("f ")).changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Clear").size(11.0).color(theme::TEXT_MUTED));
                        changed |= ui.color_edit_button_rgba_unmultiplied(&mut cam.clear_color).changed();
                    });
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, cam);
                }
            }

            // Sprite2D Card
            if let Some(mut sp) = app.scene.world.get::<&Sprite2D>(entity).ok().map(|s| (*s).clone()) {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_sprite = section_header(ui, "Sprite 2D", theme::ACCENT_TEAL, true);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Color").size(11.0).color(theme::TEXT_MUTED));
                        changed |= ui.color_edit_button_rgba_unmultiplied(&mut sp.color).changed();
                        ui.label(RichText::new("Z").size(11.0).color(theme::TEXT_MUTED));
                        changed |= ui.add(DragValue::new(&mut sp.z_order)).changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Size").size(11.0).color(theme::TEXT_MUTED));
                        changed |= ui.add(DragValue::new(&mut sp.size.x).speed(0.05).prefix("W ")).changed();
                        changed |= ui.add(DragValue::new(&mut sp.size.y).speed(0.05).prefix("H ")).changed();
                    });
                    ui.horizontal(|ui| {
                        changed |= ui.checkbox(&mut sp.flip_x, "Flip X").changed();
                        changed |= ui.checkbox(&mut sp.flip_y, "Flip Y").changed();
                    });
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, sp);
                }
            }

            // RigidBody3DDesc Card
            if let Some(mut rb) = app.scene.world.get::<&RigidBody3DDesc>(entity).ok().map(|r| *r) {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_rb3d = section_header(ui, "RigidBody 3D", theme::ACCENT_AMBER, true);
                    changed |= edit_body_type(ui, "rb3d_bt", &mut rb.body_type);
                    ui.horizontal(|ui| {
                        changed |= ui.add(DragValue::new(&mut rb.mass).speed(0.1).range(0.01..=500.0).prefix("mass ")).changed();
                        changed |= ui.add(DragValue::new(&mut rb.gravity_scale).speed(0.05).prefix("grav ")).changed();
                    });
                    ui.horizontal(|ui| {
                        changed |= ui.add(DragValue::new(&mut rb.linear_damping).speed(0.02).prefix("lin ")).changed();
                        changed |= ui.add(DragValue::new(&mut rb.angular_damping).speed(0.02).prefix("ang ")).changed();
                    });
                    changed |= ui.checkbox(&mut rb.lock_rotations, "Lock Rotations").changed();
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, rb);
                }
            }

            // Collider3DDesc Card
            if let Some(mut col) = app.scene.world.get::<&Collider3DDesc>(entity).ok().map(|c| *c) {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_col3d = section_header(ui, "Collider 3D", theme::ACCENT_AMBER, true);
                    match &mut col.shape {
                        Collider3DShape::Cuboid(ext) => {
                            let (c, _, _) = drag_vec3_row(ui, "Half-Ext", ext, 0.05);
                            changed |= c;
                        }
                        Collider3DShape::Ball(r) => {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Radius").size(11.0).color(theme::TEXT_MUTED));
                                changed |= ui.add(DragValue::new(r).speed(0.05).range(0.01..=100.0)).changed();
                            });
                        }
                        Collider3DShape::CapsuleY { half_height, radius } => {
                            ui.horizontal(|ui| {
                                changed |= ui.add(DragValue::new(half_height).speed(0.05).prefix("hh ")).changed();
                                changed |= ui.add(DragValue::new(radius).speed(0.05).prefix("r ")).changed();
                            });
                        }
                    }
                    ui.horizontal(|ui| {
                        changed |= ui.add(DragValue::new(&mut col.friction).speed(0.02).range(0.0..=2.0).prefix("fric ")).changed();
                        changed |= ui.add(DragValue::new(&mut col.restitution).speed(0.02).range(0.0..=1.5).prefix("rest ")).changed();
                        changed |= ui.checkbox(&mut col.is_sensor, "Sensor").changed();
                    });
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, col);
                }
            }

            // RigidBody2DDesc Card
            if let Some(mut rb) = app.scene.world.get::<&RigidBody2DDesc>(entity).ok().map(|r| *r) {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_rb2d = section_header(ui, "RigidBody 2D", theme::ACCENT_TEAL, true);
                    changed |= edit_body_type(ui, "rb2d_bt", &mut rb.body_type);
                    ui.horizontal(|ui| {
                        changed |= ui.add(DragValue::new(&mut rb.mass).speed(0.1).range(0.01..=500.0).prefix("mass ")).changed();
                        changed |= ui.add(DragValue::new(&mut rb.gravity_scale).speed(0.05).prefix("grav ")).changed();
                    });
                    changed |= ui.checkbox(&mut rb.lock_rotation, "Lock Rotation").changed();
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, rb);
                }
            }

            // Collider2DDesc Card
            if let Some(mut col) = app.scene.world.get::<&Collider2DDesc>(entity).ok().map(|c| *c) {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_col2d = section_header(ui, "Collider 2D", theme::ACCENT_TEAL, true);
                    match &mut col.shape {
                        Collider2DShape::Cuboid(ext) => {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Half-Ext").size(11.0).color(theme::TEXT_MUTED));
                                changed |= ui.add(DragValue::new(&mut ext.x).speed(0.05).prefix("x ")).changed();
                                changed |= ui.add(DragValue::new(&mut ext.y).speed(0.05).prefix("y ")).changed();
                            });
                        }
                        Collider2DShape::Ball(r) => {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Radius").size(11.0).color(theme::TEXT_MUTED));
                                changed |= ui.add(DragValue::new(r).speed(0.05).range(0.01..=100.0)).changed();
                            });
                        }
                    }
                    ui.horizontal(|ui| {
                        changed |= ui.add(DragValue::new(&mut col.friction).speed(0.02).prefix("fric ")).changed();
                        changed |= ui.add(DragValue::new(&mut col.restitution).speed(0.02).prefix("rest ")).changed();
                        changed |= ui.checkbox(&mut col.is_sensor, "Sensor").changed();
                    });
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, col);
                }
            }

            // BlueprintRef Card
            if let Some(mut bp) = app.scene.world.get::<&BlueprintRef>(entity).ok().map(|b| (*b).clone()) {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_bp = section_header(ui, "Blueprint Script", theme::ACCENT_CYAN, true);
                    changed |= ui.checkbox(&mut bp.enabled, "Enabled").changed();
                    changed |= ui.add(TextEdit::singleline(&mut bp.path).hint_text("blueprints/...")).changed();
                    if ui
                        .add(
                            Button::new(RichText::new("◆ Open in Blueprint Editor").color(theme::ACCENT_CYAN).size(11.0))
                                .fill(theme::ACCENT_CYAN_DIM),
                        )
                        .clicked()
                    {
                        pending_open_bp = Some(bp.path.clone());
                    }
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, bp);
                }
            }

            // RhaiScriptRef Card
            if let Some(mut sr) = app.scene.world.get::<&RhaiScriptRef>(entity).ok().map(|r| (*r).clone()) {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_rhai = section_header(ui, "Rhai Script", theme::ACCENT_GREEN, true);
                    changed |= ui.checkbox(&mut sr.enabled, "Enabled").changed();
                    changed |= ui.add(TextEdit::singleline(&mut sr.path).hint_text("scripts/...")).changed();
                    if ui
                        .add(
                            Button::new(RichText::new("✎ Edit Script").color(theme::ACCENT_GREEN).size(11.0))
                                .fill(theme::ACCENT_GREEN_DIM),
                        )
                        .clicked()
                    {
                        pending_open_script = Some(sr.path.clone());
                    }
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, sr);
                }
            }

            // AudioSourceDesc Card
            if let Some(mut aud) = app.scene.world.get::<&AudioSourceDesc>(entity).ok().map(|a| (*a).clone()) {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_audio = section_header(ui, "Audio Source", theme::ACCENT_MAGENTA, true);
                    changed |= ui.add(TextEdit::singleline(&mut aud.clip).hint_text("audio/clip.wav")).changed();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Vol").size(11.0).color(theme::TEXT_MUTED));
                        changed |= ui.add(Slider::new(&mut aud.volume, 0.0..=2.0)).changed();
                    });
                    ui.horizontal(|ui| {
                        changed |= ui.checkbox(&mut aud.looping, "Loop").changed();
                        changed |= ui.checkbox(&mut aud.spatial, "Spatial").changed();
                        changed |= ui.checkbox(&mut aud.play_on_start, "Auto").changed();
                    });
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, aud);
                }
            }

            if app.scene.world.get::<&AudioListenerTag>(entity).is_ok() {
                theme::card_frame().show(ui, |ui| {
                    remove_listener = section_header(ui, "Audio Listener", theme::ACCENT_MAGENTA, true);
                    ui.label(RichText::new("Active spatial audio ears.").size(10.5).color(theme::TEXT_MUTED));
                });
            }

            // SkinnedMesh Card
            if let Some(mut sm) = app
                .scene
                .world
                .get::<&SkinnedMesh>(entity)
                .ok()
                .map(|s| (*s).clone())
            {
                let mut changed = false;
                let bone_count = sm.bone_matrices.len();
                let clip_names: Vec<String> = if !sm.skeleton_asset.is_empty() {
                    app.assets
                        .load_rigged_model(&sm.skeleton_asset)
                        .ok()
                        .map(|r| r.clips.iter().map(|c| c.name.clone()).collect())
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                theme::card_frame().show(ui, |ui| {
                    remove_skinned = section_header(ui, "Skinned Mesh", theme::ACCENT_AMBER, true);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Skeleton").size(11.0).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(TextEdit::singleline(&mut sm.skeleton_asset).hint_text(BUILTIN_RIGGED_BIPED))
                            .changed();
                        if ui.small_button("Biped").on_hover_text("Use builtin://rigged_biped").clicked() {
                            sm.skeleton_asset = BUILTIN_RIGGED_BIPED.to_string();
                            sm.active_clip = Some("Wave".to_string());
                            sm.bone_matrices.clear();
                            changed = true;
                        }
                    });
                    let mut anim_path = sm.animator_asset.clone().unwrap_or_default();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Animator").size(11.0).color(theme::TEXT_MUTED));
                        if ui
                            .add(TextEdit::singleline(&mut anim_path).hint_text("optional .anim.ron"))
                            .changed()
                        {
                            sm.animator_asset = (!anim_path.trim().is_empty()).then_some(anim_path);
                            changed = true;
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Clip").size(11.0).color(theme::TEXT_MUTED));
                        let cur_clip = sm.active_clip.clone().unwrap_or_else(|| "(first)".to_string());
                        ComboBox::from_id_salt("skinned_clip_combo")
                            .width(120.0)
                            .selected_text(cur_clip)
                            .show_ui(ui, |ui| {
                                for cname in &clip_names {
                                    if ui
                                        .selectable_value(
                                            &mut sm.active_clip,
                                            Some(cname.clone()),
                                            cname,
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                }
                            });
                        theme::badge(ui, &format!("{bone_count} bones"), theme::ACCENT_AMBER);
                    });
                    ui.horizontal(|ui| {
                        changed |= ui.checkbox(&mut sm.playing, "Playing").changed();
                        ui.label(RichText::new("Speed").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(DragValue::new(&mut sm.speed).speed(0.05).range(0.0..=5.0))
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Blend").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(Slider::new(&mut sm.blend_param, 0.0..=1.0).fixed_decimals(2))
                            .changed();
                    });
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, sm);
                }
            }

            // Tilemap2D Card
            if let Some((w, h, tile_size, z_order, filled)) = app
                .scene
                .world
                .get::<&Tilemap2D>(entity)
                .ok()
                .map(|tm| {
                    let filled = tm.tiles.iter().filter(|&&t| t != 0).count();
                    (tm.width, tm.height, tm.tile_size, tm.z_order, filled)
                })
            {
                theme::card_frame().show(ui, |ui| {
                    remove_tilemap = section_header(ui, "Tilemap 2D", theme::ACCENT_TEAL, true);
                    ui.horizontal(|ui| {
                        theme::badge(ui, &format!("{w}×{h}"), theme::ACCENT_TEAL);
                        ui.label(
                            RichText::new(format!("tile {tile_size:.2} · z {z_order} · {filled} filled"))
                                .size(10.5)
                                .color(theme::TEXT_MUTED),
                        );
                    });
                    if ui
                        .add(
                            Button::new(
                                RichText::new("⊞ Open Tilemap Editor")
                                    .color(theme::ACCENT_TEAL)
                                    .size(10.5),
                            )
                            .fill(Color32::from_rgba_unmultiplied(0x2D, 0xD4, 0xBF, 0x20)),
                        )
                        .clicked()
                    {
                        pending_open_tilemap = true;
                    }
                });
            }

            // Light2D Card
            if let Some(mut l2) = app.scene.world.get::<&Light2D>(entity).ok().map(|l| *l) {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_light2d = section_header(ui, "Light 2D", theme::ACCENT_GOLD, true);
                    let mut kind_idx = match l2.kind {
                        Light2DKind::Point => 0,
                        Light2DKind::Spot { .. } => 1,
                        Light2DKind::Ambient => 2,
                    };
                    let prev_idx = kind_idx;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Kind").size(11.0).color(theme::TEXT_MUTED));
                        ComboBox::from_id_salt("light2d_kind_combo")
                            .selected_text(["Point", "Spot", "Ambient"][kind_idx])
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut kind_idx, 0, "Point");
                                ui.selectable_value(&mut kind_idx, 1, "Spot");
                                ui.selectable_value(&mut kind_idx, 2, "Ambient");
                            });
                    });
                    if kind_idx != prev_idx {
                        l2.kind = match kind_idx {
                            0 => Light2DKind::Point,
                            1 => Light2DKind::Spot {
                                direction_deg: -90.0,
                                cone_deg: 60.0,
                            },
                            _ => Light2DKind::Ambient,
                        };
                        changed = true;
                    }
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Color").size(11.0).color(theme::TEXT_MUTED));
                        changed |= ui.color_edit_button_rgb(&mut l2.color).changed();
                        changed |= ui
                            .add(DragValue::new(&mut l2.intensity).speed(0.05).range(0.0..=20.0).prefix("int "))
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        changed |= ui
                            .add(DragValue::new(&mut l2.radius).speed(0.1).range(0.1..=100.0).prefix("r "))
                            .changed();
                        changed |= ui
                            .add(DragValue::new(&mut l2.falloff).speed(0.05).range(0.0..=10.0).prefix("fall "))
                            .changed();
                    });
                    if let Light2DKind::Spot {
                        direction_deg,
                        cone_deg,
                    } = &mut l2.kind
                    {
                        ui.horizontal(|ui| {
                            changed |= ui
                                .add(Slider::new(direction_deg, -180.0..=180.0).suffix("°"))
                                .changed();
                            changed |= ui
                                .add(DragValue::new(cone_deg).speed(1.0).range(1.0..=180.0).prefix("cone "))
                                .changed();
                        });
                    }
                    changed |= ui.checkbox(&mut l2.cast_shadows, "Cast Shadows").changed();
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, l2);
                }
            }

            // SequencePlayerRef Card
            if let Some(mut sp) = app
                .scene
                .world
                .get::<&SequencePlayerRef>(entity)
                .ok()
                .map(|s| (*s).clone())
            {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_seq_player = section_header(ui, "Sequence Player", Color32::from_rgb(0xFB, 0x92, 0x3C), true);
                    changed |= ui
                        .add(TextEdit::singleline(&mut sp.path).hint_text("sequences/*.seq.ron"))
                        .changed();
                    ui.horizontal(|ui| {
                        changed |= ui.checkbox(&mut sp.playing, "Play").changed();
                        changed |= ui.checkbox(&mut sp.looping, "Loop").changed();
                        changed |= ui
                            .add(DragValue::new(&mut sp.time).speed(0.05).range(0.0..=120.0).suffix("s"))
                            .changed();
                    });
                    if ui
                        .add(
                            Button::new(
                                RichText::new("▶ Open in Sequencer")
                                    .color(Color32::from_rgb(0xFB, 0x92, 0x3C))
                                    .size(10.5),
                            )
                            .fill(Color32::from_rgba_unmultiplied(0xFB, 0x92, 0x3C, 0x20)),
                        )
                        .clicked()
                    {
                        pending_open_seq = Some(sp.path.clone());
                    }
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, sp);
                }
            }

            // PostProcessVolume Card
            if let Some(mut ppv) = app
                .scene
                .world
                .get::<&PostProcessVolume>(entity)
                .ok()
                .map(|p| *p)
            {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_ppv = section_header(
                        ui,
                        "Post-Process Volume",
                        Color32::from_rgb(0xC0, 0x84, 0xFC),
                        true,
                    );
                    ui.horizontal(|ui| {
                        changed |= ui.checkbox(&mut ppv.is_global, "Global").changed();
                        ui.separator();
                        ui.label(RichText::new("Priority").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui.add(DragValue::new(&mut ppv.priority)).changed();
                    });
                    if !ppv.is_global {
                        let (c, _, _) = drag_vec3_row(ui, "Half Ext", &mut ppv.bounds_half_extents, 0.1);
                        if c {
                            ppv.bounds_half_extents = ppv.bounds_half_extents.max(Vec3::ZERO);
                            changed = true;
                        }
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Blend Dist").size(10.5).color(theme::TEXT_MUTED));
                            changed |= ui
                                .add(DragValue::new(&mut ppv.blend_distance).speed(0.1).range(0.0..=100.0))
                                .changed();
                        });
                    }
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Exposure").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(Slider::new(&mut ppv.exposure, 0.1..=4.0).fixed_decimals(2))
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Bloom").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(Slider::new(&mut ppv.bloom_intensity, 0.0..=3.0).fixed_decimals(2))
                            .changed();
                        changed |= ui
                            .add(
                                DragValue::new(&mut ppv.bloom_threshold)
                                    .speed(0.05)
                                    .range(0.0..=5.0)
                                    .prefix("thr "),
                            )
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("SSAO").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(Slider::new(&mut ppv.ssao_strength, 0.0..=2.0).fixed_decimals(2))
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("SSGI").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(Slider::new(&mut ppv.ssgi_intensity, 0.0..=2.0).fixed_decimals(2))
                            .changed();
                    });
                    ui.separator();
                    ui.horizontal(|ui| {
                        changed |= ui.checkbox(&mut ppv.fog_enabled, "Fog").changed();
                        changed |= ui.color_edit_button_rgb(&mut ppv.fog_color).changed();
                        changed |= ui
                            .add(
                                DragValue::new(&mut ppv.fog_density)
                                    .speed(0.001)
                                    .range(0.0..=0.2)
                                    .fixed_decimals(3)
                                    .prefix("d "),
                            )
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        changed |= ui
                            .add(
                                DragValue::new(&mut ppv.fog_height_falloff)
                                    .speed(0.01)
                                    .range(0.0..=2.0)
                                    .fixed_decimals(2)
                                    .prefix("fall "),
                            )
                            .changed();
                        ui.label(RichText::new("Scat").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(Slider::new(&mut ppv.fog_scattering, 0.0..=1.0).fixed_decimals(2))
                            .changed();
                    });
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Vignette").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(Slider::new(&mut ppv.vignette_intensity, 0.0..=1.0).fixed_decimals(2))
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Chrom Ab").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(
                                Slider::new(&mut ppv.chromatic_aberration, 0.0..=0.02)
                                    .fixed_decimals(4),
                            )
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Sat").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(Slider::new(&mut ppv.saturation, 0.0..=2.0).fixed_decimals(2))
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Contrast").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(Slider::new(&mut ppv.contrast, 0.0..=2.0).fixed_decimals(2))
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Temp").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(Slider::new(&mut ppv.temperature, -1.0..=1.0).fixed_decimals(2))
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Tint").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(Slider::new(&mut ppv.tint, -1.0..=1.0).fixed_decimals(2))
                            .changed();
                    });
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, ppv);
                }
            }

            // VirtualCamera Card
            if let Some(mut vcam) = app
                .scene
                .world
                .get::<&VirtualCamera>(entity)
                .ok()
                .map(|c| *c)
            {
                let mut changed = false;
                let this_guid = app.scene.guid_of(entity);
                let is_live = this_guid.is_some()
                    && app.active_vcam_pose.and_then(|p| p.active_camera) == this_guid;
                let candidates: Vec<(aether_core::EntityGuid, String)> = app
                    .scene
                    .all_entities()
                    .into_iter()
                    .filter(|&e| e != entity)
                    .filter_map(|e| Some((app.scene.guid_of(e)?, app.entity_name(e))))
                    .collect();

                theme::card_frame().show(ui, |ui| {
                    remove_vcam = section_header(ui, "Virtual Camera", theme::ACCENT_VIOLET, true);
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut app.preview_virtual_camera, "Preview Virtual Camera")
                            .on_hover_text("Drive editor viewport using VirtualCameraBrain without starting PIE");
                        if is_live {
                            theme::badge(ui, "LIVE", theme::ACCENT_GREEN);
                        }
                    });
                    ui.horizontal(|ui| {
                        changed |= ui.checkbox(&mut vcam.active, "Active").changed();
                        ui.separator();
                        ui.label(RichText::new("Priority").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui.add(DragValue::new(&mut vcam.priority)).changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("FOV Y").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(Slider::new(&mut vcam.fov_y_deg, 15.0..=120.0).suffix("°"))
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Clip").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(DragValue::new(&mut vcam.near).speed(0.01).range(0.01..=50.0).prefix("n "))
                            .changed();
                        changed |= ui
                            .add(DragValue::new(&mut vcam.far).speed(1.0).range(1.0..=5000.0).prefix("f "))
                            .changed();
                    });
                    changed |= edit_optional_guid(ui, "Follow", "vcam_follow", &mut vcam.follow_target, &candidates);
                    let (c, _, _) = drag_vec3_row(ui, "Offset", &mut vcam.follow_offset, 0.1);
                    changed |= c;
                    changed |= edit_optional_guid(ui, "Look At", "vcam_lookat", &mut vcam.look_at_target, &candidates);
                    ui.horizontal(|ui| {
                        changed |= ui
                            .add(DragValue::new(&mut vcam.damping).speed(0.1).range(0.0..=30.0).prefix("damp "))
                            .changed();
                        changed |= ui
                            .add(
                                DragValue::new(&mut vcam.blend_time)
                                    .speed(0.05)
                                    .range(0.0..=10.0)
                                    .prefix("blend ")
                                    .suffix("s"),
                            )
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Shake").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(
                                DragValue::new(&mut vcam.shake_amplitude)
                                    .speed(0.01)
                                    .range(0.0..=2.0)
                                    .prefix("amp "),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                DragValue::new(&mut vcam.shake_frequency)
                                    .speed(0.25)
                                    .range(0.0..=30.0)
                                    .prefix("hz "),
                            )
                            .changed();
                    });
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, vcam);
                }
            }

            // ParticleEmitterComponent Card
            if let Some(mut pe) = app
                .scene
                .world
                .get::<&ParticleEmitterComponent>(entity)
                .ok()
                .map(|c| (*c).clone())
            {
                let mut changed = false;
                let fx_col = Color32::from_rgb(0x38, 0xF2, 0xE6);
                theme::card_frame().show(ui, |ui| {
                    remove_fx = section_header(ui, "Particle Emitter", fx_col, true);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Asset").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(
                                TextEdit::singleline(&mut pe.asset_path)
                                    .hint_text("fx/*.fx.ron")
                                    .desired_width(f32::INFINITY),
                            )
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        changed |= ui.checkbox(&mut pe.playing, "Playing").changed();
                        changed |= ui
                            .add(DragValue::new(&mut pe.seed).speed(1.0).prefix("seed "))
                            .changed();
                        changed |= ui
                            .add(
                                DragValue::new(&mut pe.intensity_scale)
                                    .speed(0.05)
                                    .range(0.0..=5.0)
                                    .prefix("×"),
                            )
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Fallback").size(10.5).color(theme::TEXT_MUTED));
                        let fb_label = pe
                            .preset_fallback
                            .clone()
                            .unwrap_or_else(|| "None".to_string());
                        ComboBox::from_id_salt("fx_fallback_combo")
                            .width(126.0)
                            .selected_text(fb_label)
                            .show_ui(ui, |ui| {
                                if ui
                                    .selectable_value(&mut pe.preset_fallback, None, "None")
                                    .changed()
                                {
                                    changed = true;
                                }
                                for preset in FxPreset::ALL {
                                    if ui
                                        .selectable_value(
                                            &mut pe.preset_fallback,
                                            Some(preset.slug().to_string()),
                                            preset.label(),
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                }
                            });
                    });
                    if ui
                        .add(
                            Button::new(
                                RichText::new("✦ Open in Aether FX")
                                    .color(fx_col)
                                    .size(10.5),
                            )
                            .fill(Color32::from_rgba_unmultiplied(0x38, 0xF2, 0xE6, 0x20)),
                        )
                        .clicked()
                    {
                        let target = if !pe.asset_path.trim().is_empty() {
                            pe.asset_path.clone()
                        } else if let Some(ref slug) = pe.preset_fallback {
                            format!("fx/{slug}.fx.ron")
                        } else {
                            app.fx_editor.path.clone()
                        };
                        pending_open_fx = Some(target);
                    }
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, pe);
                }
            }

            // TerrainComponent Card
            if let Some(mut tc) = app
                .scene
                .world
                .get::<&TerrainComponent>(entity)
                .ok()
                .map(|c| (*c).clone())
            {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_terrain = section_header(ui, "Terrain", theme::ACCENT_GREEN, true);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Asset").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui.text_edit_singleline(&mut tc.asset_path).changed();
                    });
                    changed |= ui.checkbox(&mut tc.cast_shadows, "Cast Shadows").changed();
                    changed |= ui.checkbox(&mut tc.enable_foliage, "Enable Foliage").changed();
                    changed |= ui.checkbox(&mut tc.show_splines, "Show Splines").changed();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Density").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui.add(Slider::new(&mut tc.foliage_density, 0.1..=2.5)).changed();
                    });
                    if ui.small_button("Open Terrain & World").clicked() {
                        pending_open_terrain = true;
                    }
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, tc);
                }
            }

            // VoxelTerrainComponent Card
            if let Some(mut vc) = app
                .scene
                .world
                .get::<&VoxelTerrainComponent>(entity)
                .ok()
                .map(|c| (*c).clone())
            {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_voxel = section_header(ui, "Voxel Terrain", theme::ACCENT_AMBER, true);
                    changed |= ui.checkbox(&mut vc.visible, "Visible").changed();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Preset").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui.text_edit_singleline(&mut vc.preset).changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Voxel Size").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui.add(DragValue::new(&mut vc.voxel_size).range(0.1..=4.0).speed(0.05)).changed();
                    });
                    if ui.small_button("Sculpt in Terrain & World").clicked() {
                        pending_open_terrain = true;
                    }
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, vc);
                }
            }

            // SplineComponent Card
            if let Some(mut sc) = app
                .scene
                .world
                .get::<&SplineComponent>(entity)
                .ok()
                .map(|c| (*c).clone())
            {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_spline = section_header(ui, "Spline", theme::ACCENT_GOLD, true);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Name").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui.text_edit_singleline(&mut sc.name).changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Width").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui.add(DragValue::new(&mut sc.width).range(0.5..=20.0).speed(0.1)).changed();
                        changed |= ui.checkbox(&mut sc.closed, "Closed").changed();
                    });
                    changed |= ui.checkbox(&mut sc.conform_to_terrain, "Conform to Terrain").changed();
                    ui.label(RichText::new(format!("{} control points · kind: {}", sc.points.len(), sc.kind)).size(9.5).color(theme::TEXT_DIM));
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, sc);
                }
            }

            // WorldPartitionComponent Card
            if let Some(mut wp) = app
                .scene
                .world
                .get::<&WorldPartitionComponent>(entity)
                .ok()
                .map(|c| *c)
            {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_wp = section_header(ui, "World Partition", theme::ACCENT_TEAL, true);
                    changed |= ui.checkbox(&mut wp.enabled, "Streaming Enabled").changed();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Cell Size").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui.add(DragValue::new(&mut wp.cell_size).range(8.0..=256.0).speed(1.0)).changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Load / Unload").size(10.0).color(theme::TEXT_MUTED));
                        changed |= ui.add(DragValue::new(&mut wp.load_radius).range(8.0..=512.0).speed(1.0)).changed();
                        changed |= ui.add(DragValue::new(&mut wp.unload_radius).range(8.0..=768.0).speed(1.0)).changed();
                    });
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, wp);
                }
            }

            // NavAgentComponent Card
            if let Some(mut na) = app
                .scene
                .world
                .get::<&NavAgentComponent>(entity)
                .ok()
                .map(|c| *c)
            {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_nav_agent = section_header(ui, "Nav Agent", Color32::from_rgb(0x14, 0xE0, 0xFF), true);
                    changed |= ui.checkbox(&mut na.active, "Active").changed();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Radius / H").size(10.0).color(theme::TEXT_MUTED));
                        changed |= ui.add(DragValue::new(&mut na.radius).range(0.1..=3.0).speed(0.05)).changed();
                        changed |= ui.add(DragValue::new(&mut na.height).range(0.4..=4.0).speed(0.05)).changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Max Speed").size(10.0).color(theme::TEXT_MUTED));
                        changed |= ui.add(DragValue::new(&mut na.max_speed).range(0.5..=25.0).speed(0.1)).changed();
                    });
                    if ui.small_button("Open AI & NavMesh").clicked() {
                        pending_open_ai = true;
                    }
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, na);
                }
            }

            // BehaviorTreeRef Card
            if let Some(mut bt) = app
                .scene
                .world
                .get::<&BehaviorTreeRef>(entity)
                .ok()
                .map(|c| (*c).clone())
            {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_bt = section_header(ui, "Behavior Tree", theme::ACCENT_VIOLET, true);
                    changed |= ui.checkbox(&mut bt.enabled, "Enabled").changed();
                    changed |= ui.text_edit_singleline(&mut bt.path).changed();
                    if ui.small_button("Edit Graph").clicked() {
                        pending_open_ai = true;
                    }
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, bt);
                }
            }

            // FsmRef Card
            if let Some(mut fsm) = app
                .scene
                .world
                .get::<&FsmRef>(entity)
                .ok()
                .map(|c| (*c).clone())
            {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_fsm = section_header(ui, "FSM", theme::ACCENT_AMBER, true);
                    changed |= ui.checkbox(&mut fsm.enabled, "Enabled").changed();
                    changed |= ui.text_edit_singleline(&mut fsm.path).changed();
                    if ui.small_button("Edit FSM").clicked() {
                        pending_open_ai = true;
                    }
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, fsm);
                }
            }

            // UiCanvasComponent Card
            if let Some(mut uc) = app
                .scene
                .world
                .get::<&UiCanvasComponent>(entity)
                .ok()
                .map(|c| (*c).clone())
            {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_ui_canvas = section_header(ui, "UI Canvas", theme::ACCENT_TEAL, true);
                    changed |= ui.checkbox(&mut uc.enabled, "Enabled").changed();
                    changed |= ui.text_edit_singleline(&mut uc.asset_path).changed();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Sort Order").size(10.0).color(theme::TEXT_MUTED));
                        changed |= ui.add(DragValue::new(&mut uc.sort_order)).changed();
                    });
                    if ui.small_button("Open UI Designer").clicked() {
                        pending_open_ui = true;
                    }
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, uc);
                }
            }

            // WasmScriptRef Card
            if let Some(mut ws) = app
                .scene
                .world
                .get::<&WasmScriptRef>(entity)
                .ok()
                .map(|c| (*c).clone())
            {
                let mut changed = false;
                let tel = app.wasm.module_telemetry(&ws.path).cloned();
                theme::card_frame().show(ui, |ui| {
                    remove_wasm = section_header(ui, "WASM Script", theme::ACCENT_VIOLET, true);
                    changed |= ui.checkbox(&mut ws.enabled, "Enabled").changed();
                    changed |= ui.text_edit_singleline(&mut ws.path).changed();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Fuel Budget").size(10.0).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(
                                DragValue::new(&mut ws.fuel_budget)
                                    .range(1_000..=10_000_000)
                                    .speed(1_000.0),
                            )
                            .changed();
                    });
                    if let Some(ref t) = tel {
                        ui.label(
                            RichText::new(format!(
                                "Rev #{} · {} fuel · {} traps",
                                t.revision, t.last_fuel_used, t.total_traps
                            ))
                            .monospace()
                            .size(9.5)
                            .color(if t.total_traps > 0 {
                                theme::ACCENT_RED
                            } else {
                                theme::TEXT_MUTED
                            }),
                        );
                    }
                    if ui.small_button("Open Plugins & WASM").clicked() {
                        pending_open_plugins = true;
                    }
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, ws);
                }
            }

            // NativePluginRef Card
            if let Some(mut np) = app
                .scene
                .world
                .get::<&NativePluginRef>(entity)
                .ok()
                .map(|c| (*c).clone())
            {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_plugin = section_header(ui, "Native Plugin", theme::ACCENT_TEAL, true);
                    changed |= ui.checkbox(&mut np.enabled, "Enabled").changed();
                    changed |= ui.text_edit_singleline(&mut np.library_path).changed();
                    if ui.small_button("Open Plugins & WASM").clicked() {
                        pending_open_plugins = true;
                    }
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, np);
                }
            }

            // NetworkIdentity Card
            if let Some(mut nid) = app
                .scene
                .world
                .get::<&NetworkIdentity>(entity)
                .ok()
                .map(|c| (*c).clone())
            {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_net_id = section_header(ui, "Network Identity", theme::ACCENT_CYAN, true);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Net ID").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(DragValue::new(&mut nid.net_id).range(0..=u64::MAX))
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Owner Peer").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(DragValue::new(&mut nid.owner_peer).range(0..=u64::MAX))
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Authority").size(10.5).color(theme::TEXT_MUTED));
                        ComboBox::from_id_salt("net_authority_combo")
                            .width(120.0)
                            .selected_text(format!("{:?}", nid.authority))
                            .show_ui(ui, |ui| {
                                for auth in [
                                    NetworkAuthority::Server,
                                    NetworkAuthority::ClientOwned,
                                    NetworkAuthority::SharedCoDev,
                                ] {
                                    changed |= ui
                                        .selectable_value(&mut nid.authority, auth, format!("{auth:?}"))
                                        .changed();
                                }
                            });
                    });
                    changed |= ui
                        .checkbox(&mut nid.replicate_transform, "Replicate Transform")
                        .changed();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Relevance").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(
                                DragValue::new(&mut nid.relevance_radius)
                                    .speed(1.0)
                                    .range(0.0..=5000.0)
                                    .suffix(" m"),
                            )
                            .changed();
                    });
                    if ui.small_button("Open Net & Co-Dev").clicked() {
                        pending_open_net = true;
                    }
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, nid);
                }
            }

            // NetworkSyncState Card
            if let Some(mut ns) = app
                .scene
                .world
                .get::<&NetworkSyncState>(entity)
                .ok()
                .map(|c| (*c).clone())
            {
                let mut changed = false;
                theme::card_frame().show(ui, |ui| {
                    remove_net_sync = section_header(ui, "Network Sync State", theme::ACCENT_TEAL, true);
                    changed |= ui.checkbox(&mut ns.interpolate, "Interpolate").changed();
                    changed |= ui.checkbox(&mut ns.predict_local, "Predict Local").changed();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Send Rate").size(10.5).color(theme::TEXT_MUTED));
                        changed |= ui
                            .add(Slider::new(&mut ns.send_rate_hz, 1..=120).suffix(" Hz"))
                            .changed();
                    });
                });
                if changed {
                    let _ = app.scene.world.insert_one(entity, ns);
                }
            }

            ui.add_space(6.0);

            // "+ Add Component" popover
            ui.vertical_centered(|ui| {
                ui.menu_button(
                    RichText::new("+ Add Component")
                        .color(theme::ACCENT_CYAN)
                        .strong(),
                    |ui| {
                        if ui.button("Mesh Renderer").clicked() {
                            let _ = app.scene.world.insert_one(
                                entity,
                                MeshRenderer {
                                    mesh: MeshSource::Primitive(PrimitiveKind::Cube),
                                    material: MaterialData::default(),
                                    cast_shadows: true,
                                    visible: true,
                                    use_meshlets: false,
                                },
                            );
                            ui.close();
                        }
                        if ui.button("Skinned Mesh").clicked() {
                            let _ = app.scene.world.insert_one(
                                entity,
                                SkinnedMesh {
                                    skeleton_asset: BUILTIN_RIGGED_BIPED.to_string(),
                                    active_clip: Some("Wave".to_string()),
                                    playing: true,
                                    ..Default::default()
                                },
                            );
                            ui.close();
                        }
                        if ui.button("Light Component").clicked() {
                            let _ = app.scene.world.insert_one(
                                entity,
                                LightComponent {
                                    kind: LightKind::Point { range: 12.0 },
                                    ..Default::default()
                                },
                            );
                            ui.close();
                        }
                        if ui.button("Camera Component").clicked() {
                            let _ = app.scene.world.insert_one(entity, CameraComponent::default());
                            ui.close();
                        }
                        if ui.button("Virtual Camera").clicked() {
                            let _ = app.scene.world.insert_one(entity, VirtualCamera::default());
                            ui.close();
                        }
                        if ui.button("Post-Process Volume").clicked() {
                            let _ = app
                                .scene
                                .world
                                .insert_one(entity, PostProcessVolume::default());
                            ui.close();
                        }
                        if ui.button("Particle Emitter").clicked() {
                            let _ = app.scene.world.insert_one(
                                entity,
                                ParticleEmitterComponent {
                                    asset_path: app.fx_editor.path.clone(),
                                    playing: true,
                                    seed: 1,
                                    intensity_scale: 1.0,
                                    preset_fallback: Some(
                                        app.fx_editor.selected_preset.slug().to_string(),
                                    ),
                                },
                            );
                            ui.close();
                        }
                        if ui.button("Sprite 2D").clicked() {
                            let _ = app.scene.world.insert_one(entity, Sprite2D::default());
                            ui.close();
                        }
                        if ui.button("Tilemap 2D").clicked() {
                            let _ = app
                                .scene
                                .world
                                .insert_one(entity, Tilemap2D::new(24, 12, 0.75));
                            ui.close();
                        }
                        if ui.button("Light 2D").clicked() {
                            let _ = app.scene.world.insert_one(entity, Light2D::default());
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Terrain").clicked() {
                            let _ = app.scene.world.insert_one(entity, TerrainComponent::default());
                            ui.close();
                        }
                        if ui.button("Voxel Terrain").clicked() {
                            let _ = app.scene.world.insert_one(entity, VoxelTerrainComponent::default());
                            ui.close();
                        }
                        if ui.button("Spline").clicked() {
                            let _ = app.scene.world.insert_one(entity, SplineComponent::default());
                            ui.close();
                        }
                        if ui.button("World Partition").clicked() {
                            let _ = app.scene.world.insert_one(entity, WorldPartitionComponent::default());
                            ui.close();
                        }
                        if ui.button("Nav Agent").clicked() {
                            let _ = app.scene.world.insert_one(entity, NavAgentComponent::default());
                            ui.close();
                        }
                        if ui.button("Behavior Tree").clicked() {
                            let _ = app.scene.world.insert_one(entity, BehaviorTreeRef::default());
                            ui.close();
                        }
                        if ui.button("FSM").clicked() {
                            let _ = app.scene.world.insert_one(entity, FsmRef::default());
                            ui.close();
                        }
                        if ui.button("UI Canvas").clicked() {
                            let _ = app.scene.world.insert_one(entity, UiCanvasComponent::default());
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("RigidBody 3D").clicked() {
                            let _ = app.scene.world.insert_one(entity, RigidBody3DDesc::default());
                            ui.close();
                        }
                        if ui.button("Collider 3D").clicked() {
                            let _ = app.scene.world.insert_one(entity, Collider3DDesc::default());
                            ui.close();
                        }
                        if ui.button("RigidBody 2D").clicked() {
                            let _ = app.scene.world.insert_one(entity, RigidBody2DDesc::default());
                            ui.close();
                        }
                        if ui.button("Collider 2D").clicked() {
                            let _ = app.scene.world.insert_one(
                                entity,
                                Collider2DDesc {
                                    shape: Collider2DShape::Cuboid(Vec2::splat(0.5)),
                                    ..Default::default()
                                },
                            );
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Sequence Player").clicked() {
                            let _ = app.scene.world.insert_one(
                                entity,
                                SequencePlayerRef {
                                    path: "sequences/demo_showcase.seq.ron".to_string(),
                                    playing: false,
                                    looping: true,
                                    time: 0.0,
                                },
                            );
                            ui.close();
                        }
                        if ui.button("Blueprint Script").clicked() {
                            let _ = app.scene.world.insert_one(
                                entity,
                                BlueprintRef {
                                    path: "blueprints/spin_and_bob.bp.ron".to_string(),
                                    enabled: true,
                                },
                            );
                            ui.close();
                        }
                        if ui.button("Rhai Script").clicked() {
                            let _ = app.scene.world.insert_one(
                                entity,
                                RhaiScriptRef {
                                    path: "scripts/orbit_light.rhai".to_string(),
                                    enabled: true,
                                },
                            );
                            ui.close();
                        }
                        if ui.button("WASM Script").clicked() {
                            let _ = app.scene.world.insert_one(
                                entity,
                                WasmScriptRef {
                                    path: "scripts/orbital_beacon.wat".to_string(),
                                    enabled: true,
                                    fuel_budget: 500_000,
                                },
                            );
                            ui.close();
                        }
                        if ui.button("Native Plugin").clicked() {
                            let _ = app.scene.world.insert_one(
                                entity,
                                NativePluginRef {
                                    library_path: app.plugins_editor.plugin_path.clone(),
                                    enabled: true,
                                },
                            );
                            ui.close();
                        }
                        if ui.button("Network Identity").clicked() {
                            let next_id = app.scene.entity_count() as u64 + 1;
                            let _ = app.scene.world.insert_one(
                                entity,
                                NetworkIdentity {
                                    net_id: next_id,
                                    owner_peer: app.net_editor.codev.local_peer_id().0,
                                    ..Default::default()
                                },
                            );
                            ui.close();
                        }
                        if ui.button("Network Sync State").clicked() {
                            let _ = app.scene.world.insert_one(entity, NetworkSyncState::default());
                            ui.close();
                        }
                        if ui.button("Audio Source").clicked() {
                            let _ = app.scene.world.insert_one(entity, AudioSourceDesc::default());
                            ui.close();
                        }
                        if ui.button("Audio Listener").clicked() {
                            let _ = app.scene.world.insert_one(entity, AudioListenerTag);
                            ui.close();
                        }
                    },
                );
            });
        });

    if remove_mesh {
        let _ = app.scene.world.remove_one::<MeshRenderer>(entity);
    }
    if remove_light {
        let _ = app.scene.world.remove_one::<LightComponent>(entity);
    }
    if remove_cam {
        let _ = app.scene.world.remove_one::<CameraComponent>(entity);
    }
    if remove_vcam {
        let _ = app.scene.world.remove_one::<VirtualCamera>(entity);
    }
    if remove_ppv {
        let _ = app.scene.world.remove_one::<PostProcessVolume>(entity);
    }
    if remove_fx {
        let _ = app.scene.world.remove_one::<ParticleEmitterComponent>(entity);
    }
    if remove_sprite {
        let _ = app.scene.world.remove_one::<Sprite2D>(entity);
    }
    if remove_tilemap {
        let _ = app.scene.world.remove_one::<Tilemap2D>(entity);
    }
    if remove_light2d {
        let _ = app.scene.world.remove_one::<Light2D>(entity);
    }
    if remove_skinned {
        let _ = app.scene.world.remove_one::<SkinnedMesh>(entity);
    }
    if remove_seq_player {
        let _ = app.scene.world.remove_one::<SequencePlayerRef>(entity);
    }
    if remove_rb3d {
        let _ = app.scene.world.remove_one::<RigidBody3DDesc>(entity);
    }
    if remove_col3d {
        let _ = app.scene.world.remove_one::<Collider3DDesc>(entity);
    }
    if remove_rb2d {
        let _ = app.scene.world.remove_one::<RigidBody2DDesc>(entity);
    }
    if remove_col2d {
        let _ = app.scene.world.remove_one::<Collider2DDesc>(entity);
    }
    if remove_bp {
        let _ = app.scene.world.remove_one::<BlueprintRef>(entity);
    }
    if remove_rhai {
        let _ = app.scene.world.remove_one::<RhaiScriptRef>(entity);
    }
    if remove_wasm {
        let _ = app.scene.world.remove_one::<WasmScriptRef>(entity);
        app.started_wasm.remove(&entity);
    }
    if remove_plugin {
        let _ = app.scene.world.remove_one::<NativePluginRef>(entity);
    }
    if remove_audio {
        let _ = app.scene.world.remove_one::<AudioSourceDesc>(entity);
    }
    if remove_listener {
        let _ = app.scene.world.remove_one::<AudioListenerTag>(entity);
    }
    if remove_terrain {
        let _ = app.scene.world.remove_one::<TerrainComponent>(entity);
    }
    if remove_voxel {
        let _ = app.scene.world.remove_one::<VoxelTerrainComponent>(entity);
    }
    if remove_spline {
        let _ = app.scene.world.remove_one::<SplineComponent>(entity);
    }
    if remove_wp {
        let _ = app.scene.world.remove_one::<WorldPartitionComponent>(entity);
    }
    if remove_nav_agent {
        let _ = app.scene.world.remove_one::<NavAgentComponent>(entity);
    }
    if remove_bt {
        let _ = app.scene.world.remove_one::<BehaviorTreeRef>(entity);
    }
    if remove_fsm {
        let _ = app.scene.world.remove_one::<FsmRef>(entity);
    }
    if remove_ui_canvas {
        let _ = app.scene.world.remove_one::<UiCanvasComponent>(entity);
    }
    if remove_net_id {
        let _ = app.scene.world.remove_one::<NetworkIdentity>(entity);
    }
    if remove_net_sync {
        let _ = app.scene.world.remove_one::<NetworkSyncState>(entity);
    }
    if let Some(p) = pending_open_bp {
        app.open_blueprint(&p);
    }
    if let Some(p) = pending_open_script {
        app.open_script(&p);
    }
    if let Some(p) = pending_open_matgraph {
        app.open_material_graph(&p);
    }
    if let Some(p) = pending_open_fx {
        app.open_fx_system(&p);
    }
    if let Some(p) = pending_open_seq {
        app.open_sequence(&p);
    }
    if pending_open_tilemap {
        focus_tab(&mut app.dock_state, EditorTab::Tilemap);
    }
    if pending_open_terrain {
        focus_tab(&mut app.dock_state, EditorTab::Terrain);
    }
    if pending_open_ai {
        focus_tab(&mut app.dock_state, EditorTab::BehaviorTree);
    }
    if pending_open_ui {
        focus_tab(&mut app.dock_state, EditorTab::UiDesigner);
    }
    if pending_open_plugins {
        focus_tab(&mut app.dock_state, EditorTab::Plugins);
    }
    if pending_open_net {
        focus_tab(&mut app.dock_state, EditorTab::Multiplayer);
    }
}

fn edit_optional_guid(
    ui: &mut egui::Ui,
    label: &str,
    id: &str,
    target: &mut Option<aether_core::EntityGuid>,
    candidates: &[(aether_core::EntityGuid, String)],
) -> bool {
    let mut changed = false;
    let current_name = target
        .and_then(|g| candidates.iter().find(|(cg, _)| *cg == g).map(|(_, n)| n.as_str()))
        .unwrap_or(if target.is_some() { "(GUID)" } else { "None" });
    ui.horizontal(|ui| {
        ui.add_sized(
            egui::vec2(52.0, 18.0),
            egui::Label::new(RichText::new(label).size(10.5).color(theme::TEXT_MUTED)),
        );
        ComboBox::from_id_salt(id)
            .width(106.0)
            .selected_text(current_name)
            .show_ui(ui, |ui| {
                if ui.selectable_value(target, None, "None").changed() {
                    changed = true;
                }
                for (guid, name) in candidates {
                    if ui
                        .selectable_value(target, Some(*guid), name)
                        .changed()
                    {
                        changed = true;
                    }
                }
            });
        let mut guid_text = target.map_or_else(String::new, |g| g.to_string());
        if ui
            .add(
                TextEdit::singleline(&mut guid_text)
                    .desired_width(68.0)
                    .hint_text("uuid"),
            )
            .changed()
        {
            let trimmed = guid_text.trim();
            if trimmed.is_empty() {
                *target = None;
                changed = true;
            } else if let Ok(uuid) = uuid::Uuid::parse_str(trimmed) {
                *target = Some(aether_core::EntityGuid::from_uuid(uuid));
                changed = true;
            }
        }
        if target.is_some()
            && ui
                .add(Button::new(RichText::new("×").size(10.5)).frame(false))
                .on_hover_text("Clear target")
                .clicked()
        {
            *target = None;
            changed = true;
        }
    });
    changed
}

fn edit_body_type(ui: &mut egui::Ui, id: &str, bt: &mut BodyType) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Body Type").size(11.0).color(theme::TEXT_MUTED));
        ComboBox::from_id_salt(id)
            .selected_text(format!("{bt:?}"))
            .show_ui(ui, |ui| {
                for opt in [BodyType::Dynamic, BodyType::Fixed, BodyType::KinematicPosition] {
                    if ui.selectable_value(bt, opt, format!("{opt:?}")).changed() {
                        changed = true;
                    }
                }
            });
    });
    changed
}
