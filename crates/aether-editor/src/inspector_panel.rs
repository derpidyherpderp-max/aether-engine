//! Card-based ECS component Inspector with PBR material pickers, physics descriptors, and Add Component menu.

use aether_scene::{
    Active, AudioListenerTag, AudioSourceDesc, BlueprintRef, BodyType, CameraComponent,
    CameraProjection, Collider2DDesc, Collider2DShape, Collider3DDesc, Collider3DShape,
    EditorCommand, LightComponent, LightKind, MaterialData, MeshRenderer, MeshSource, Name,
    PrimitiveKind, RhaiScriptRef, RigidBody2DDesc, RigidBody3DDesc, Sprite2D, Tag, Transform,
};
use egui::{Button, Color32, ComboBox, DragValue, RichText, ScrollArea, Slider, TextEdit};
use glam::{Vec2, Vec3};

use crate::state::{EditorApp, TransformEditSnapshot};
use crate::theme;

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
    let mut remove_mesh = false;
    let mut remove_light = false;
    let mut remove_cam = false;
    let mut remove_sprite = false;
    let mut remove_rb3d = false;
    let mut remove_col3d = false;
    let mut remove_rb2d = false;
    let mut remove_col2d = false;
    let mut remove_bp = false;
    let mut remove_rhai = false;
    let mut remove_audio = false;
    let mut remove_listener = false;

    ScrollArea::vertical()
        .id_salt("inspector_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 6.0;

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
                        let _ = app.scene.world.insert_one(entity, Name(name));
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
                        if ui.button("Sprite 2D").clicked() {
                            let _ = app.scene.world.insert_one(entity, Sprite2D::default());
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
    if remove_sprite {
        let _ = app.scene.world.remove_one::<Sprite2D>(entity);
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
    if remove_audio {
        let _ = app.scene.world.remove_one::<AudioSourceDesc>(entity);
    }
    if remove_listener {
        let _ = app.scene.world.remove_one::<AudioListenerTag>(entity);
    }
    if let Some(p) = pending_open_bp {
        app.open_blueprint(&p);
    }
    if let Some(p) = pending_open_script {
        app.open_script(&p);
    }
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
