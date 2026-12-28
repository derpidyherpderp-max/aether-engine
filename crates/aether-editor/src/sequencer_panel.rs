//! Keyframe Timeline / Sequencer panel with transport controls, interactive diamonds, scrubbing, and live Scene evaluation.

use aether_animation::{
    InterpMode, Keyframe, KeyframeValue, SequenceAsset, SequencePlayer, TrackProperty,
};
use aether_assets::AssetKind;
use aether_core::{EntityGuid, SignalBus, SignalPayload};
use aether_scene::{
    CameraComponent, CameraProjection, Light2D, LightComponent, MeshRenderer, Name, Scene,
    Transform,
};
use egui::{
    Align2, Button, Color32, ComboBox, CornerRadius, DragValue, FontId, Pos2, Rect, RichText,
    ScrollArea, Sense, Shape, Stroke, TextEdit,
};
use glam::Vec3;

use crate::state::EditorApp;
use crate::theme;

const TRACK_HEADER_W: f32 = 224.0;
const RULER_H: f32 = 24.0;
const ROW_H: f32 = 26.0;

/// Persistent UI and playback state for the Sequencer tab.
pub struct SequencerEditorState {
    pub asset: SequenceAsset,
    pub player: SequencePlayer,
    pub path: String,
    pub selected_track: Option<u64>,
    pub selected_key: Option<(u64, usize)>,
    pub add_track_property: TrackProperty,
    pub dragging_key: Option<(u64, usize)>,
    pub dirty: bool,
}

impl SequencerEditorState {
    /// Builds a default showcase sequence bound to the active scene's first light & monolith (or fallback GUIDs).
    pub fn for_scene(scene: &Scene) -> Self {
        let light_guid = scene
            .find_by_name("DirectionalSun")
            .or_else(|| scene.world.query::<(hecs::Entity, &LightComponent)>().iter().next().map(|(e, _)| e))
            .and_then(|e| scene.guid_of(e))
            .unwrap_or_default();
        let monolith_guid = scene
            .find_by_name("CrystalMonolith")
            .or_else(|| {
                scene
                    .world
                    .query::<(hecs::Entity, &MeshRenderer)>()
                    .iter()
                    .find(|(e, _)| {
                        scene
                            .world
                            .get::<&Name>(*e)
                            .map(|n| !n.0.to_lowercase().contains("ground"))
                            .unwrap_or(true)
                    })
                    .map(|(e, _)| e)
            })
            .and_then(|e| scene.guid_of(e))
            .unwrap_or_default();
        let asset = SequenceAsset::demo_showcase_sequence(light_guid, monolith_guid);
        let first_track = asset.tracks.first().map(|t| t.id);
        let first_key = first_track.map(|tid| (tid, 0));
        Self {
            asset,
            player: SequencePlayer::new(),
            path: "sequences/demo_showcase.seq.ron".to_string(),
            selected_track: first_track,
            selected_key: first_key,
            add_track_property: TrackProperty::Position,
            dragging_key: None,
            dirty: false,
        }
    }
}

/// Evaluates `seq` at `time` and applies all animated property samples directly onto `scene`.
///
/// Returns the number of properties applied.
pub fn apply_sequence_to_scene(scene: &mut Scene, seq: &SequenceAsset, time: f32) -> usize {
    let samples = seq.evaluate_at(time);
    let mut touched_transform = false;
    let mut applied = 0usize;

    for sample in samples {
        let Some(entity) = scene.entity_by_guid(sample.target_guid) else {
            continue;
        };
        match (sample.property, sample.value) {
            (TrackProperty::Position, KeyframeValue::Vec3(p)) => {
                if let Ok(mut tf) = scene.world.get::<&mut Transform>(entity) {
                    tf.position = p;
                    touched_transform = true;
                    applied += 1;
                }
            }
            (TrackProperty::RotationEuler, KeyframeValue::Vec3(euler)) => {
                if let Ok(mut tf) = scene.world.get::<&mut Transform>(entity) {
                    tf.set_euler_degrees(euler);
                    touched_transform = true;
                    applied += 1;
                }
            }
            (TrackProperty::Scale, KeyframeValue::Vec3(s)) => {
                if let Ok(mut tf) = scene.world.get::<&mut Transform>(entity) {
                    tf.scale = s;
                    touched_transform = true;
                    applied += 1;
                }
            }
            (TrackProperty::BaseColor, KeyframeValue::Color(c)) => {
                if let Ok(mut mr) = scene.world.get::<&mut MeshRenderer>(entity) {
                    mr.material.base_color = c;
                    applied += 1;
                }
            }
            (TrackProperty::EmissiveStrength, KeyframeValue::Float(v)) => {
                if let Ok(mut mr) = scene.world.get::<&mut MeshRenderer>(entity) {
                    mr.material.emissive_strength = v.max(0.0);
                    applied += 1;
                }
            }
            (TrackProperty::LightIntensity, KeyframeValue::Float(v)) => {
                if let Ok(mut l) = scene.world.get::<&mut LightComponent>(entity) {
                    l.intensity = v.max(0.0);
                    applied += 1;
                } else if let Ok(mut l2) = scene.world.get::<&mut Light2D>(entity) {
                    l2.intensity = v.max(0.0);
                    applied += 1;
                }
            }
            (TrackProperty::LightColor, KeyframeValue::Color(c)) => {
                if let Ok(mut l) = scene.world.get::<&mut LightComponent>(entity) {
                    l.color = [c[0], c[1], c[2]];
                    applied += 1;
                } else if let Ok(mut l2) = scene.world.get::<&mut Light2D>(entity) {
                    l2.color = [c[0], c[1], c[2]];
                    applied += 1;
                }
            }
            (TrackProperty::CameraFov, KeyframeValue::Float(fov)) => {
                if let Ok(mut cam) = scene.world.get::<&mut CameraComponent>(entity) {
                    if let CameraProjection::Perspective { fov_y_deg } = &mut cam.projection {
                        *fov_y_deg = fov.clamp(10.0, 160.0);
                        applied += 1;
                    }
                }
            }
            _ => {}
        }
    }

    if touched_transform {
        scene.propagate_transforms();
    }
    applied
}

/// Emits any `EventSignal` keyframes crossed between `prev_t` and `curr_t` onto `signals`.
pub fn emit_sequence_events(
    seq: &SequenceAsset,
    prev_t: f32,
    curr_t: f32,
    signals: &mut SignalBus,
) -> Vec<String> {
    let mut emitted = Vec::new();
    for (guid, event_name) in seq.collect_events(prev_t, curr_t) {
        signals.emit(event_name.clone(), Some(guid), SignalPayload::None);
        emitted.push(event_name);
    }
    emitted
}

fn default_value_for_property(scene: &Scene, guid: EntityGuid, prop: TrackProperty) -> KeyframeValue {
    let entity = scene.entity_by_guid(guid);
    match prop {
        TrackProperty::Position => entity
            .and_then(|e| scene.world.get::<&Transform>(e).ok().map(|t| t.position))
            .map(KeyframeValue::Vec3)
            .unwrap_or(KeyframeValue::Vec3(Vec3::ZERO)),
        TrackProperty::RotationEuler => entity
            .and_then(|e| scene.world.get::<&Transform>(e).ok().map(|t| t.euler_degrees()))
            .map(KeyframeValue::Vec3)
            .unwrap_or(KeyframeValue::Vec3(Vec3::ZERO)),
        TrackProperty::Scale => entity
            .and_then(|e| scene.world.get::<&Transform>(e).ok().map(|t| t.scale))
            .map(KeyframeValue::Vec3)
            .unwrap_or(KeyframeValue::Vec3(Vec3::ONE)),
        TrackProperty::BaseColor => entity
            .and_then(|e| {
                scene
                    .world
                    .get::<&MeshRenderer>(e)
                    .ok()
                    .map(|m| m.material.base_color)
            })
            .map(KeyframeValue::Color)
            .unwrap_or(KeyframeValue::Color([1.0, 1.0, 1.0, 1.0])),
        TrackProperty::EmissiveStrength => entity
            .and_then(|e| {
                scene
                    .world
                    .get::<&MeshRenderer>(e)
                    .ok()
                    .map(|m| m.material.emissive_strength)
            })
            .map(KeyframeValue::Float)
            .unwrap_or(KeyframeValue::Float(1.0)),
        TrackProperty::LightIntensity => entity
            .and_then(|e| {
                scene
                    .world
                    .get::<&LightComponent>(e)
                    .ok()
                    .map(|l| l.intensity)
                    .or_else(|| scene.world.get::<&Light2D>(e).ok().map(|l| l.intensity))
            })
            .map(KeyframeValue::Float)
            .unwrap_or(KeyframeValue::Float(2.0)),
        TrackProperty::LightColor => entity
            .and_then(|e| {
                scene
                    .world
                    .get::<&LightComponent>(e)
                    .ok()
                    .map(|l| [l.color[0], l.color[1], l.color[2], 1.0])
                    .or_else(|| {
                        scene
                            .world
                            .get::<&Light2D>(e)
                            .ok()
                            .map(|l| [l.color[0], l.color[1], l.color[2], 1.0])
                    })
            })
            .map(KeyframeValue::Color)
            .unwrap_or(KeyframeValue::Color([1.0, 1.0, 1.0, 1.0])),
        TrackProperty::CameraFov => entity
            .and_then(|e| {
                scene.world.get::<&CameraComponent>(e).ok().and_then(|c| match c.projection {
                    CameraProjection::Perspective { fov_y_deg } => Some(fov_y_deg),
                    CameraProjection::Orthographic { .. } => None,
                })
            })
            .map(KeyframeValue::Float)
            .unwrap_or(KeyframeValue::Float(50.0)),
        TrackProperty::EventSignal => KeyframeValue::Event("cue_event".to_string()),
    }
}

fn property_color(prop: TrackProperty) -> Color32 {
    match prop {
        TrackProperty::Position | TrackProperty::RotationEuler | TrackProperty::Scale => {
            theme::ACCENT_CYAN
        }
        TrackProperty::BaseColor | TrackProperty::EmissiveStrength => theme::ACCENT_MAGENTA,
        TrackProperty::LightIntensity | TrackProperty::LightColor => theme::ACCENT_GOLD,
        TrackProperty::CameraFov => theme::ACCENT_VIOLET,
        TrackProperty::EventSignal => theme::ACCENT_AMBER,
    }
}

fn interp_label(mode: InterpMode) -> &'static str {
    match mode {
        InterpMode::Step => "Step",
        InterpMode::Linear => "Linear",
        InterpMode::CubicBezier { .. } => "CubicBezier",
    }
}

/// Renders the Sequencer / Timeline dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    let mut scrubbed_time: Option<f32> = None;
    let mut load_seq_rel: Option<String> = None;
    let mut do_save = false;
    let mut add_key_now = false;
    let mut add_track_req: Option<(EntityGuid, String, TrackProperty)> = None;

    let seq_assets: Vec<String> = app
        .assets
        .entries_of_kind(AssetKind::Sequence)
        .iter()
        .map(|e| e.rel_path.clone())
        .collect();

    // Transport bar
    theme::header_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            let playing = app.sequencer_editor.player.playing;
            let play_btn = Button::new(
                RichText::new(if playing { "❚❚ Pause" } else { "▶ Play" })
                    .size(11.0)
                    .strong()
                    .color(if playing { theme::ACCENT_AMBER } else { theme::ACCENT_GREEN }),
            )
            .fill(if playing {
                Color32::from_rgb(0x42, 0x2F, 0x0A)
            } else {
                theme::ACCENT_GREEN_DIM
            })
            .stroke(Stroke::new(
                1.0,
                if playing {
                    theme::ACCENT_AMBER
                } else {
                    theme::ACCENT_GREEN
                },
            ));
            if ui.add(play_btn).clicked() {
                if playing {
                    app.sequencer_editor.player.pause();
                } else {
                    app.sequencer_editor.player.play();
                }
            }
            if ui.button("■ Stop").clicked() {
                app.sequencer_editor.player.stop();
                scrubbed_time = Some(0.0);
            }
            ui.checkbox(&mut app.sequencer_editor.asset.looping, "Loop");

            ui.separator();
            let dur = app.sequencer_editor.asset.duration.max(0.01);
            ui.label(
                RichText::new(format!(
                    "{:.2} / {:.2} s",
                    app.sequencer_editor.player.current_time, dur
                ))
                .monospace()
                .size(11.0)
                .color(theme::ACCENT_CYAN),
            );
            ui.label(RichText::new("Dur").size(10.5).color(theme::TEXT_MUTED));
            if ui
                .add(
                    DragValue::new(&mut app.sequencer_editor.asset.duration)
                        .speed(0.1)
                        .range(0.5..=120.0)
                        .suffix("s"),
                )
                .changed()
            {
                app.sequencer_editor.dirty = true;
            }
            ui.label(RichText::new("FPS").size(10.5).color(theme::TEXT_MUTED));
            if ui
                .add(
                    DragValue::new(&mut app.sequencer_editor.asset.fps)
                        .speed(1.0)
                        .range(1.0..=120.0),
                )
                .changed()
            {
                app.sequencer_editor.dirty = true;
            }

            ui.separator();

            // + Track menu for selected entity
            let selected_info = app
                .selected_entity
                .filter(|&e| app.scene.is_alive(e))
                .and_then(|e| Some((app.scene.guid_of(e)?, app.entity_name(e))));
            ui.menu_button(
                RichText::new("+ Track").color(theme::ACCENT_CYAN).strong(),
                |ui| {
                    if let Some((guid, ref name)) = selected_info {
                        ui.label(
                            RichText::new(format!("Target: {name}"))
                                .strong()
                                .size(11.0)
                                .color(theme::TEXT_PRIMARY),
                        );
                        ui.separator();
                        for prop in TrackProperty::ALL {
                            if ui.button(prop.label()).clicked() {
                                add_track_req = Some((guid, name.clone(), prop));
                                ui.close();
                            }
                        }
                    } else {
                        ui.label(
                            RichText::new("Select an entity first.")
                                .color(theme::TEXT_DIM)
                                .size(11.0),
                        );
                    }
                },
            );

            if ui
                .add_enabled(
                    app.sequencer_editor.selected_track.is_some(),
                    Button::new(RichText::new("+ Key").color(theme::ACCENT_GOLD)),
                )
                .on_hover_text("Insert keyframe at current playhead")
                .clicked()
            {
                add_key_now = true;
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Save .seq.ron").clicked() {
                    do_save = true;
                }
                ui.menu_button("Load", |ui| {
                    if seq_assets.is_empty() {
                        ui.label(RichText::new("No .seq.ron files indexed").color(theme::TEXT_DIM));
                    }
                    for rel in &seq_assets {
                        if ui.button(rel).clicked() {
                            load_seq_rel = Some(rel.clone());
                            ui.close();
                        }
                    }
                });
            });
        });
    });

    if let Some((guid, name, prop)) = add_track_req {
        let tid = app.sequencer_editor.asset.add_track(guid, name, prop);
        app.sequencer_editor.selected_track = Some(tid);
        app.sequencer_editor.add_track_property = prop;
        app.sequencer_editor.dirty = true;
    }
    if add_key_now {
        if let Some(tid) = app.sequencer_editor.selected_track {
            let t = app.sequencer_editor.player.current_time;
            if let Some((guid, prop)) = app
                .sequencer_editor
                .asset
                .tracks
                .iter()
                .find(|tr| tr.id == tid)
                .map(|tr| (tr.target_guid, tr.property))
            {
                let value = default_value_for_property(&app.scene, guid, prop);
                app.sequencer_editor.asset.upsert_keyframe(
                    tid,
                    Keyframe {
                        time: t,
                        value,
                        interp: if prop == TrackProperty::EventSignal {
                            InterpMode::Step
                        } else {
                            InterpMode::Linear
                        },
                    },
                );
                if let Some(kidx) = app
                    .sequencer_editor
                    .asset
                    .tracks
                    .iter()
                    .find(|tr| tr.id == tid)
                    .and_then(|tr| tr.keyframes.iter().position(|k| (k.time - t).abs() < 1e-3))
                {
                    app.sequencer_editor.selected_key = Some((tid, kidx));
                }
                app.sequencer_editor.dirty = true;
            }
        }
    }
    if let Some(rel) = load_seq_rel {
        app.open_sequence(&rel);
    }
    if do_save {
        app.save_sequence();
    }

    // Reserve footer bar if a keyframe is selected
    let footer_h = if app.sequencer_editor.selected_key.is_some() {
        36.0
    } else {
        0.0
    };
    let body_h = (ui.available_height() - footer_h).max(70.0);
    let total_w = ui.available_width().max(260.0);
    let timeline_w = (total_w - TRACK_HEADER_W - 6.0).max(120.0);
    let duration = app.sequencer_editor.asset.duration.max(0.5);

    let mut remove_track_id: Option<u64> = None;

    ScrollArea::vertical()
        .id_salt("sequencer_tracks_scroll")
        .max_height(body_h)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let num_tracks = app.sequencer_editor.asset.tracks.len();
            let canvas_h = RULER_H + (num_tracks as f32 * ROW_H).max(ROW_H);

            ui.horizontal_top(|ui| {
                // Left track header column
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    // Empty corner aligned with ruler
                    let (corner, _) =
                        ui.allocate_exact_size(egui::vec2(TRACK_HEADER_W, RULER_H), Sense::hover());
                    ui.painter()
                        .rect_filled(corner, CornerRadius::ZERO, theme::BG_BASE);
                    ui.painter().text(
                        corner.left_center() + egui::vec2(8.0, 0.0),
                        Align2::LEFT_CENTER,
                        "TRACKS",
                        FontId::proportional(10.0),
                        theme::TEXT_DIM,
                    );
                    ui.painter().line_segment(
                        [corner.left_bottom(), corner.right_bottom()],
                        Stroke::new(1.0, theme::BORDER_SUBTLE),
                    );

                    for (row_i, track) in app.sequencer_editor.asset.tracks.iter_mut().enumerate() {
                        let is_sel = app.sequencer_editor.selected_track == Some(track.id);
                        let (row_rect, row_resp) = ui.allocate_exact_size(
                            egui::vec2(TRACK_HEADER_W, ROW_H),
                            Sense::click(),
                        );
                        if row_resp.clicked() {
                            app.sequencer_editor.selected_track = Some(track.id);
                        }
                        let bg = if is_sel {
                            theme::ACCENT_CYAN_DIM
                        } else if row_i % 2 == 0 {
                            theme::BG_PANEL
                        } else {
                            Color32::from_rgb(0x16, 0x1B, 0x26)
                        };
                        ui.painter().rect_filled(row_rect, CornerRadius::ZERO, bg);
                        ui.painter().line_segment(
                            [row_rect.left_bottom(), row_rect.right_bottom()],
                            Stroke::new(0.6, theme::BORDER_SUBTLE),
                        );
                        let accent = property_color(track.property);
                        ui.painter().rect_filled(
                            Rect::from_min_size(row_rect.left_top(), egui::vec2(3.0, ROW_H)),
                            CornerRadius::ZERO,
                            accent,
                        );

                        let label_rect = Rect::from_min_max(
                            row_rect.left_top() + egui::vec2(8.0, 0.0),
                            Pos2::new(row_rect.right() - 48.0, row_rect.bottom()),
                        );
                        let label_text = format!("{} · {}", track.target_name, track.property.label());
                        ui.scope_builder(egui::UiBuilder::new().max_rect(label_rect), |ui| {
                            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(label_text).size(10.5).color(if track.muted {
                                            theme::TEXT_DIM
                                        } else {
                                            theme::TEXT_PRIMARY
                                        }),
                                    )
                                    .truncate(),
                                );
                            });
                        });

                        let btns_rect = Rect::from_min_max(
                            Pos2::new(row_rect.right() - 46.0, row_rect.top() + 2.0),
                            Pos2::new(row_rect.right() - 4.0, row_rect.bottom() - 2.0),
                        );
                        ui.scope_builder(egui::UiBuilder::new().max_rect(btns_rect), |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 2.0;
                                let m_btn = Button::new(
                                    RichText::new("M").size(9.5).strong().color(if track.muted {
                                        Color32::WHITE
                                    } else {
                                        theme::TEXT_DIM
                                    }),
                                )
                                .fill(if track.muted {
                                    Color32::from_rgb(0x99, 0x1B, 0x1B)
                                } else {
                                    theme::BG_BASE
                                })
                                .min_size(egui::vec2(18.0, 18.0));
                                if ui.add(m_btn).on_hover_text("Mute track").clicked() {
                                    track.muted = !track.muted;
                                }
                                if ui
                                    .add(
                                        Button::new(RichText::new("×").size(10.0).color(theme::TEXT_MUTED))
                                            .frame(false)
                                            .min_size(egui::vec2(16.0, 18.0)),
                                    )
                                    .on_hover_text("Delete track")
                                    .clicked()
                                {
                                    remove_track_id = Some(track.id);
                                }
                            });
                        });
                    }
                });

                // Right timeline canvas
                let (tl_rect, _tl_resp) =
                    ui.allocate_exact_size(egui::vec2(timeline_w, canvas_h), Sense::hover());
                let painter = ui.painter().with_clip_rect(tl_rect);
                painter.rect_filled(tl_rect, CornerRadius::ZERO, Color32::from_rgb(0x0E, 0x12, 0x19));

                let pad_left = 14.0;
                let pad_right = 20.0;
                let usable_w = (tl_rect.width() - pad_left - pad_right).max(40.0);
                let time_to_x = |t: f32| -> f32 { tl_rect.left() + pad_left + (t / duration).clamp(0.0, 1.0) * usable_w };
                let x_to_time = |x: f32| -> f32 { (((x - (tl_rect.left() + pad_left)) / usable_w).clamp(0.0, 1.0)) * duration };

                // Ruler background + ticks
                let ruler_rect = Rect::from_min_size(tl_rect.left_top(), egui::vec2(tl_rect.width(), RULER_H));
                painter.rect_filled(ruler_rect, CornerRadius::ZERO, Color32::from_rgb(0x14, 0x19, 0x24));
                painter.line_segment(
                    [ruler_rect.left_bottom(), ruler_rect.right_bottom()],
                    Stroke::new(1.0, theme::BORDER_SUBTLE),
                );

                let major_step = if duration <= 4.0 {
                    0.5
                } else if duration <= 12.0 {
                    1.0
                } else if duration <= 30.0 {
                    2.0
                } else {
                    5.0
                };
                let mut t = 0.0_f32;
                while t <= duration + 1e-4 {
                    let x = time_to_x(t);
                    painter.line_segment(
                        [Pos2::new(x, ruler_rect.top() + 8.0), Pos2::new(x, ruler_rect.bottom())],
                        Stroke::new(1.0, theme::BORDER_STRONG),
                    );
                    painter.line_segment(
                        [Pos2::new(x, ruler_rect.bottom()), Pos2::new(x, tl_rect.bottom())],
                        Stroke::new(0.6, Color32::from_rgb(0x1E, 0x25, 0x33)),
                    );
                    let near_right = x > tl_rect.right() - 34.0;
                    let (lx, align) = if near_right {
                        (x - 3.0, Align2::RIGHT_TOP)
                    } else {
                        (x + 8.0, Align2::LEFT_TOP)
                    };
                    painter.text(
                        Pos2::new(lx, ruler_rect.top() + 5.0),
                        align,
                        format!("{t:.1}s"),
                        FontId::monospace(9.5),
                        theme::TEXT_MUTED,
                    );
                    t += major_step;
                }

                // Ruler scrub interaction
                let ruler_resp = ui.interact(
                    ruler_rect,
                    ui.scope_id().with("seq_ruler_scrub"),
                    Sense::click_and_drag(),
                );
                if ruler_resp.clicked() || ruler_resp.dragged() {
                    if let Some(pos) = ruler_resp.interact_pointer_pos() {
                        scrubbed_time = Some(x_to_time(pos.x));
                    }
                }

                // Track lane backgrounds + interactive diamond keyframes
                let mut key_clicked: Option<(u64, usize)> = None;
                let mut retime_update: Option<(u64, usize, f32)> = None;
                let pointer_down = ui.input(|i| i.pointer.primary_down());

                for (row_i, track) in app.sequencer_editor.asset.tracks.iter().enumerate() {
                    let top = tl_rect.top() + RULER_H + row_i as f32 * ROW_H;
                    let lane_rect = Rect::from_min_size(
                        Pos2::new(tl_rect.left(), top),
                        egui::vec2(tl_rect.width(), ROW_H),
                    );
                    let row_col = if row_i % 2 == 0 {
                        Color32::from_rgb(0x0E, 0x12, 0x19)
                    } else {
                        Color32::from_rgb(0x12, 0x17, 0x21)
                    };
                    painter.rect_filled(lane_rect, CornerRadius::ZERO, row_col);
                    painter.line_segment(
                        [lane_rect.left_bottom(), lane_rect.right_bottom()],
                        Stroke::new(0.6, Color32::from_rgb(0x1F, 0x27, 0x36)),
                    );

                    let base_col = property_color(track.property);
                    let col = if track.muted {
                        Color32::from_rgba_unmultiplied(base_col.r(), base_col.g(), base_col.b(), 0x55)
                    } else {
                        base_col
                    };

                    // Connecting span bar between first and last keyframe
                    if track.keyframes.len() >= 2 {
                        let x0 = time_to_x(track.keyframes.first().unwrap().time);
                        let x1 = time_to_x(track.keyframes.last().unwrap().time);
                        painter.line_segment(
                            [Pos2::new(x0, lane_rect.center().y), Pos2::new(x1, lane_rect.center().y)],
                            Stroke::new(
                                2.0,
                                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 0x55),
                            ),
                        );
                    }

                    for (kidx, kf) in track.keyframes.iter().enumerate() {
                        let cx = time_to_x(kf.time);
                        let cy = lane_rect.center().y;
                        let selected = app.sequencer_editor.selected_key == Some((track.id, kidx));
                        let r = if selected { 6.5 } else { 5.2 };
                        let diamond = vec![
                            Pos2::new(cx, cy - r),
                            Pos2::new(cx + r, cy),
                            Pos2::new(cx, cy + r),
                            Pos2::new(cx - r, cy),
                        ];
                        let hit = Rect::from_center_size(Pos2::new(cx, cy), egui::vec2(14.0, 14.0));
                        let resp = ui.interact(
                            hit,
                            ui.scope_id().with(("seq_kf", track.id, kidx)),
                            Sense::click_and_drag(),
                        );
                        if resp.clicked() || resp.drag_started() {
                            key_clicked = Some((track.id, kidx));
                            if resp.drag_started() {
                                app.sequencer_editor.dragging_key = Some((track.id, kidx));
                            }
                        }
                        if app.sequencer_editor.dragging_key == Some((track.id, kidx)) && pointer_down {
                            if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                                retime_update = Some((track.id, kidx, x_to_time(pos.x)));
                            }
                        }
                        painter.add(Shape::convex_polygon(
                            diamond,
                            if selected { Color32::WHITE } else { col },
                            Stroke::new(if selected { 1.6 } else { 1.0 }, if selected { theme::ACCENT_CYAN } else { Color32::BLACK }),
                        ));
                    }
                }

                if !pointer_down {
                    app.sequencer_editor.dragging_key = None;
                }
                if let Some((tid, kidx)) = key_clicked {
                    app.sequencer_editor.selected_track = Some(tid);
                    app.sequencer_editor.selected_key = Some((tid, kidx));
                }
                if let Some((tid, kidx, new_time)) = retime_update {
                    if let Some(track) = app.sequencer_editor.asset.tracks.iter_mut().find(|t| t.id == tid) {
                        if let Some(kf) = track.keyframes.get_mut(kidx) {
                            kf.time = new_time;
                            app.sequencer_editor.dirty = true;
                        }
                        let moved_t = track.keyframes.get(kidx).map(|k| k.time);
                        track.keyframes.sort_by(|a, b| a.time.total_cmp(&b.time));
                        if let Some(mt) = moved_t {
                            if let Some(new_i) = track.keyframes.iter().position(|k| (k.time - mt).abs() < 1e-5) {
                                app.sequencer_editor.selected_key = Some((tid, new_i));
                                app.sequencer_editor.dragging_key = Some((tid, new_i));
                            }
                        }
                    }
                }

                // Vertical red playhead needle + top handle
                let px = time_to_x(app.sequencer_editor.player.current_time);
                let red = theme::ACCENT_RED;
                painter.line_segment(
                    [Pos2::new(px, ruler_rect.top()), Pos2::new(px, tl_rect.bottom())],
                    Stroke::new(1.8, red),
                );
                let head = vec![
                    Pos2::new(px - 6.0, ruler_rect.top() + 2.0),
                    Pos2::new(px + 6.0, ruler_rect.top() + 2.0),
                    Pos2::new(px + 6.0, ruler_rect.top() + 10.0),
                    Pos2::new(px, ruler_rect.top() + 17.0),
                    Pos2::new(px - 6.0, ruler_rect.top() + 10.0),
                ];
                painter.add(Shape::convex_polygon(head, red, Stroke::new(1.0, Color32::BLACK)));
            });
        });

    if let Some(tid) = remove_track_id {
        app.sequencer_editor.asset.remove_track(tid);
        if app.sequencer_editor.selected_track == Some(tid) {
            app.sequencer_editor.selected_track = None;
        }
        if app.sequencer_editor.selected_key.is_some_and(|(t, _)| t == tid) {
            app.sequencer_editor.selected_key = None;
        }
        app.sequencer_editor.dirty = true;
    }

    if let Some(t) = scrubbed_time {
        app.sequencer_editor.player.seek(t, &app.sequencer_editor.asset);
        apply_sequence_to_scene(&mut app.scene, &app.sequencer_editor.asset, t);
    }

    // Selected keyframe inspector footer
    if let Some((tid, kidx)) = app.sequencer_editor.selected_key {
        let mut delete_key = false;
        let mut re_eval = false;

        egui::Frame::NONE
            .fill(theme::BG_BASE)
            .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
            .inner_margin(egui::Margin::symmetric(8, 5))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let Some(track) = app
                        .sequencer_editor
                        .asset
                        .tracks
                        .iter_mut()
                        .find(|t| t.id == tid)
                    else {
                        app.sequencer_editor.selected_key = None;
                        return;
                    };
                    let Some(kf) = track.keyframes.get_mut(kidx) else {
                        app.sequencer_editor.selected_key = None;
                        return;
                    };

                    ui.label(
                        RichText::new(format!("◆ {} · {}", track.target_name, track.property.label()))
                            .size(10.5)
                            .strong()
                            .color(property_color(track.property)),
                    );
                    ui.separator();
                    ui.label(RichText::new("t").size(10.5).color(theme::TEXT_MUTED));
                    re_eval |= ui
                        .add(
                            DragValue::new(&mut kf.time)
                                .speed(0.02)
                                .range(0.0..=duration)
                                .suffix("s"),
                        )
                        .changed();

                    ui.separator();
                    match &mut kf.value {
                        KeyframeValue::Float(v) => {
                            re_eval |= ui.add(DragValue::new(v).speed(0.05)).changed();
                        }
                        KeyframeValue::Vec3(v) => {
                            ui.label(RichText::new("X").color(theme::AXIS_X).size(10.0));
                            re_eval |= ui.add(DragValue::new(&mut v.x).speed(0.05)).changed();
                            ui.label(RichText::new("Y").color(theme::AXIS_Y).size(10.0));
                            re_eval |= ui.add(DragValue::new(&mut v.y).speed(0.05)).changed();
                            ui.label(RichText::new("Z").color(theme::AXIS_Z).size(10.0));
                            re_eval |= ui.add(DragValue::new(&mut v.z).speed(0.05)).changed();
                        }
                        KeyframeValue::Color(rgba) => {
                            re_eval |= ui.color_edit_button_rgba_unmultiplied(rgba).changed();
                        }
                        KeyframeValue::Event(ev) => {
                            re_eval |= ui
                                .add(TextEdit::singleline(ev).desired_width(130.0))
                                .changed();
                        }
                    }

                    ui.separator();
                    let cur_mode = interp_label(kf.interp);
                    ComboBox::from_id_salt("seq_interp_combo")
                        .width(96.0)
                        .selected_text(cur_mode)
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_label(matches!(kf.interp, InterpMode::Step), "Step")
                                .clicked()
                            {
                                kf.interp = InterpMode::Step;
                                re_eval = true;
                            }
                            if ui
                                .selectable_label(matches!(kf.interp, InterpMode::Linear), "Linear")
                                .clicked()
                            {
                                kf.interp = InterpMode::Linear;
                                re_eval = true;
                            }
                            if ui
                                .selectable_label(
                                    matches!(kf.interp, InterpMode::CubicBezier { .. }),
                                    "CubicBezier",
                                )
                                .clicked()
                            {
                                kf.interp = InterpMode::CubicBezier {
                                    out_tan: 0.0,
                                    in_tan: 0.0,
                                };
                                re_eval = true;
                            }
                        });

                    if let InterpMode::CubicBezier { out_tan, in_tan } = &mut kf.interp {
                        re_eval |= ui.add(DragValue::new(out_tan).speed(0.05).prefix("out ")).changed();
                        re_eval |= ui.add(DragValue::new(in_tan).speed(0.05).prefix("in ")).changed();
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .button(RichText::new("Delete Key").color(theme::ACCENT_RED).size(10.5))
                            .clicked()
                        {
                            delete_key = true;
                        }
                    });
                });
            });

        if delete_key {
            if let Some(track) = app
                .sequencer_editor
                .asset
                .tracks
                .iter_mut()
                .find(|t| t.id == tid)
            {
                if kidx < track.keyframes.len() {
                    track.keyframes.remove(kidx);
                    app.sequencer_editor.dirty = true;
                }
            }
            app.sequencer_editor.selected_key = None;
        } else if re_eval {
            app.sequencer_editor.dirty = true;
            apply_sequence_to_scene(
                &mut app.scene,
                &app.sequencer_editor.asset,
                app.sequencer_editor.player.current_time,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aether_scene::{LightKind, MaterialData, MeshSource, PrimitiveKind};

    #[test]
    fn apply_sequence_updates_scene_entities_and_emits_events() {
        let mut scene = Scene::new("SeqTest");
        let light = scene.spawn_entity("DirectionalSun");
        let _ = scene.world.insert_one(
            light,
            LightComponent {
                kind: LightKind::Directional,
                color: [1.0, 1.0, 1.0],
                intensity: 1.0,
                cast_shadows: true,
            },
        );
        let monolith = scene.spawn_entity("CrystalMonolith");
        let _ = scene.world.insert_one(
            monolith,
            MeshRenderer {
                mesh: MeshSource::Primitive(PrimitiveKind::Cube),
                material: MaterialData::default(),
                cast_shadows: true,
                visible: true,
                use_meshlets: false,
            },
        );
        scene.propagate_transforms();

        let state = SequencerEditorState::for_scene(&scene);
        let applied = apply_sequence_to_scene(&mut scene, &state.asset, 3.0);
        assert!(applied >= 4, "expected animated light + monolith properties applied");

        let tf = *scene.world.get::<&Transform>(monolith).unwrap();
        assert!((tf.position.y - 1.65).abs() < 0.02, "expected monolith peak y=1.65, got {}", tf.position.y);

        let mr = scene.world.get::<&MeshRenderer>(monolith).unwrap();
        assert!((mr.material.emissive_strength - 2.8).abs() < 0.05);

        let mut bus = SignalBus::new();
        let events = emit_sequence_events(&state.asset, 1.4, 3.1, &mut bus);
        assert_eq!(events, vec!["monolith_pulse", "monolith_peak"]);
        let drained = bus.drain();
        assert_eq!(drained.len(), 2);
    }
}
