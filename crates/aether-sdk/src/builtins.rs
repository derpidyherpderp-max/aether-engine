//! Built-in reference extensions bundled with the Aether Engine Editor Extension SDK.

use std::collections::BTreeMap;
use std::path::Path;

use aether_assets::{MeshData, Vertex3D};
use aether_core::hecs::Entity;
use aether_scene::{
    Active, CameraComponent, GlobalTransform, LightComponent, LightKind, MeshRenderer, Name,
    NavAgentComponent, NetworkIdentity, RigidBody3DDesc, Scene, Sprite2D, Tilemap2D, Transform,
    WasmScriptRef,
};
use egui::{Color32, CornerRadius, Margin, RichText, ScrollArea, Stroke};
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::error::SdkError;
use crate::gizmo_ext::{GizmoDrawContext, GizmoDrawList, ViewportGizmoExtension};
use crate::importer_ext::{AssetImporterExtension, ImportedAssetOutput};
use crate::tab_ext::{EditorTabExtension, ExtensionCommand, ExtensionUiContext};

// Dark-slate UI constants aligned with the Aether Studio palette.
const BG_CARD: Color32 = Color32::from_rgb(0x1E, 0x24, 0x33);
const BG_HEADER: Color32 = Color32::from_rgb(0x14, 0x18, 0x22);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(0x2B, 0x33, 0x46);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xE8, 0xEE, 0xF7);
const TEXT_MUTED: Color32 = Color32::from_rgb(0x94, 0xA3, 0xB8);
const ACCENT_CYAN: Color32 = Color32::from_rgb(0x38, 0xBD, 0xF8);
const ACCENT_GREEN: Color32 = Color32::from_rgb(0x22, 0xC5, 0x5E);
const ACCENT_AMBER: Color32 = Color32::from_rgb(0xF5, 0x9E, 0x0B);
const ACCENT_RED: Color32 = Color32::from_rgb(0xEF, 0x44, 0x44);

// World-space gizmo colors.
const GIZMO_SELECTION_CYAN: [f32; 4] = [0.22, 0.74, 0.97, 0.95];
const GIZMO_LIGHT_AMBER: [f32; 4] = [0.96, 0.62, 0.04, 0.85];
const GIZMO_NAV_CYAN: [f32; 4] = [0.18, 0.83, 0.75, 0.90];

/// Severity level for diagnostics emitted by [`audit_scene_health`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SceneHealthSeverity {
    Info,
    Warn,
    Error,
}

/// Single diagnostic issue discovered while auditing a [`Scene`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SceneHealthIssue {
    pub severity: SceneHealthSeverity,
    pub entity: Option<Entity>,
    pub message: String,
}

/// Component breakdown computed by [`SceneStatsExtension`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SceneComponentStats {
    pub total_entities: usize,
    pub active_entities: usize,
    pub mesh_renderers: usize,
    pub lights: usize,
    pub cameras: usize,
    pub rigid_bodies_3d: usize,
    pub sprites_2d: usize,
    pub tilemaps_2d: usize,
    pub wasm_scripts: usize,
    pub network_identities: usize,
    pub nav_agents: usize,
}

impl SceneComponentStats {
    /// Scans `scene` and tallies live entities and key component types.
    pub fn compute(scene: &Scene) -> Self {
        let active_entities = scene
            .world
            .query::<Option<&Active>>()
            .iter()
            .filter(|a| a.is_none_or(|flag| flag.0))
            .count();

        Self {
            total_entities: scene.entity_count(),
            active_entities,
            mesh_renderers: scene.world.query::<&MeshRenderer>().iter().count(),
            lights: scene.world.query::<&LightComponent>().iter().count(),
            cameras: scene.world.query::<&CameraComponent>().iter().count(),
            rigid_bodies_3d: scene.world.query::<&RigidBody3DDesc>().iter().count(),
            sprites_2d: scene.world.query::<&Sprite2D>().iter().count(),
            tilemaps_2d: scene.world.query::<&Tilemap2D>().iter().count(),
            wasm_scripts: scene.world.query::<&WasmScriptRef>().iter().count(),
            network_identities: scene.world.query::<&NetworkIdentity>().iter().count(),
            nav_agents: scene.world.query::<&NavAgentComponent>().iter().count(),
        }
    }
}

/// Audits `scene` for common authoring defects and returns findings in deterministic order.
///
/// Checks performed:
/// - Missing `CameraComponent` (`Warn`), or no camera marked `is_primary` (`Info`).
/// - Missing `LightComponent` (`Warn`).
/// - Zero or non-finite transform scales (`Error`).
/// - Duplicate non-empty entity names (`Warn`).
pub fn audit_scene_health(scene: &Scene) -> Vec<SceneHealthIssue> {
    let mut issues = Vec::new();

    // Camera checks.
    let mut camera_count = 0usize;
    let mut has_primary_camera = false;
    for cam in scene.world.query::<&CameraComponent>().iter() {
        camera_count += 1;
        if cam.is_primary {
            has_primary_camera = true;
        }
    }
    if camera_count == 0 {
        issues.push(SceneHealthIssue {
            severity: SceneHealthSeverity::Warn,
            entity: None,
            message: "Scene has no CameraComponent; runtime view will fall back to a default camera."
                .to_string(),
        });
    } else if !has_primary_camera {
        issues.push(SceneHealthIssue {
            severity: SceneHealthSeverity::Info,
            entity: None,
            message: "No CameraComponent is marked primary; primary_camera() will return None."
                .to_string(),
        });
    }

    // Light check.
    let light_count = scene.world.query::<&LightComponent>().iter().count();
    if light_count == 0 {
        issues.push(SceneHealthIssue {
            severity: SceneHealthSeverity::Warn,
            entity: None,
            message: "Scene has no LightComponent; lit 3D meshes may render dark.".to_string(),
        });
    }

    // Zero / non-finite scale check sorted deterministically by entity id.
    let mut bad_scales: Vec<(Entity, String, Vec3)> = scene
        .world
        .query::<(Entity, &Transform, Option<&Name>)>()
        .iter()
        .filter(|(_, tf, _)| {
            !tf.scale.is_finite()
                || tf.scale.x.abs() < 1e-5
                || tf.scale.y.abs() < 1e-5
                || tf.scale.z.abs() < 1e-5
        })
        .map(|(e, tf, name)| {
            let label = name
                .map(|n| n.0.clone())
                .unwrap_or_else(|| format!("Entity#{}", e.id()));
            (e, label, tf.scale)
        })
        .collect();
    bad_scales.sort_by_key(|(e, _, _)| e.id());
    for (entity, label, scale) in bad_scales {
        issues.push(SceneHealthIssue {
            severity: SceneHealthSeverity::Error,
            entity: Some(entity),
            message: format!(
                "Entity '{label}' has degenerate or zero scale ({:.3}, {:.3}, {:.3}).",
                scale.x, scale.y, scale.z
            ),
        });
    }

    // Duplicate entity name check sorted deterministically by name.
    let mut name_groups: BTreeMap<String, Vec<Entity>> = BTreeMap::new();
    for (entity, name) in scene.world.query::<(Entity, &Name)>().iter() {
        if !name.0.is_empty() {
            name_groups.entry(name.0.clone()).or_default().push(entity);
        }
    }
    for (name, mut entities) in name_groups {
        if entities.len() > 1 {
            entities.sort_by_key(|e| e.id());
            issues.push(SceneHealthIssue {
                severity: SceneHealthSeverity::Warn,
                entity: Some(entities[1]),
                message: format!(
                    "Duplicate entity name '{name}' ({} entities share this name).",
                    entities.len()
                ),
            });
        }
    }

    issues
}

/// Built-in diagnostic tab extension showing component counts and clickable health findings.
#[derive(Default)]
pub struct SceneStatsExtension;

impl SceneStatsExtension {
    /// Creates a new scene health & statistics tab extension.
    pub fn new() -> Self {
        Self
    }
}

impl EditorTabExtension for SceneStatsExtension {
    fn id(&self) -> &str {
        "aether.scene_stats"
    }

    fn title(&self) -> &str {
        "Scene Health & Stats"
    }

    fn category(&self) -> &str {
        "Diagnostics"
    }

    fn description(&self) -> &str {
        "Summarizes ECS component counts and flags missing cameras, missing lights, zero-scale transforms, and duplicate entity names."
    }

    fn render_ui(&mut self, ctx: &mut ExtensionUiContext<'_>, ui: &mut egui::Ui) {
        let stats = SceneComponentStats::compute(ctx.scene);
        let issues = audit_scene_health(ctx.scene);
        let error_count = issues
            .iter()
            .filter(|i| i.severity == SceneHealthSeverity::Error)
            .count();
        let warn_count = issues
            .iter()
            .filter(|i| i.severity == SceneHealthSeverity::Warn)
            .count();

        let (badge_text, badge_color) = if error_count > 0 {
            (format!("{error_count} ERR / {warn_count} WARN"), ACCENT_RED)
        } else if warn_count > 0 {
            (format!("{warn_count} WARN"), ACCENT_AMBER)
        } else {
            ("HEALTHY".to_string(), ACCENT_GREEN)
        };

        // Compact two-row header banner that fits cleanly inside narrow dock columns.
        egui::Frame::NONE
            .fill(BG_HEADER)
            .stroke(Stroke::new(1.0, BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(Margin::symmetric(10, 7))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!("Scene: {}", ctx.scene.name))
                                .strong()
                                .size(11.0)
                                .color(TEXT_PRIMARY),
                        )
                        .truncate(),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        egui::Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(
                                badge_color.r(),
                                badge_color.g(),
                                badge_color.b(),
                                36,
                            ))
                            .stroke(Stroke::new(1.0, badge_color))
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                ui.label(RichText::new(badge_text).small().strong().color(badge_color));
                            });
                    });
                });
                ui.add_space(3.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "{} entities ({} active)",
                            stats.total_entities, stats.active_entities
                        ))
                        .small()
                        .color(TEXT_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Log Report").clicked() {
                            let summary = format!(
                                "Scene '{}' stats: {} entities, {} meshes, {} lights, {} cameras, {} issues",
                                ctx.scene.name,
                                stats.total_entities,
                                stats.mesh_renderers,
                                stats.lights,
                                stats.cameras,
                                issues.len()
                            );
                            ctx.commands.push(ExtensionCommand::LogInfo(summary));
                            ctx.commands
                                .push(ExtensionCommand::Toast("Scene report logged.".to_string()));
                        }
                    });
                });
            });

        ui.add_space(6.0);

        // Adaptive component breakdown card (4 columns wide, 2 columns narrow).
        let use_four_cols = ui.available_width() >= 340.0;
        egui::Frame::NONE
            .fill(BG_CARD)
            .stroke(Stroke::new(1.0, BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(
                    RichText::new("Component Breakdown")
                        .small()
                        .strong()
                        .color(ACCENT_CYAN),
                );
                ui.add_space(4.0);

                let rows = [
                    ("MeshRenderer", stats.mesh_renderers),
                    ("LightComponent", stats.lights),
                    ("CameraComponent", stats.cameras),
                    ("RigidBody3DDesc", stats.rigid_bodies_3d),
                    ("Sprite2D", stats.sprites_2d),
                    ("Tilemap2D", stats.tilemaps_2d),
                    ("WasmScriptRef", stats.wasm_scripts),
                    ("NetworkIdentity", stats.network_identities),
                    ("NavAgentComponent", stats.nav_agents),
                ];

                if use_four_cols {
                    egui::Grid::new("aether_sdk_scene_stats_grid_4")
                        .num_columns(4)
                        .spacing([14.0, 4.0])
                        .show(ui, |ui| {
                            for chunk in rows.chunks(2) {
                                for (label, count) in chunk {
                                    ui.label(RichText::new(*label).small().color(TEXT_MUTED));
                                    ui.label(
                                        RichText::new(count.to_string())
                                            .small()
                                            .monospace()
                                            .strong()
                                            .color(TEXT_PRIMARY),
                                    );
                                }
                                ui.end_row();
                            }
                        });
                } else {
                    egui::Grid::new("aether_sdk_scene_stats_grid_2")
                        .num_columns(2)
                        .spacing([12.0, 3.0])
                        .show(ui, |ui| {
                            for (label, count) in rows {
                                ui.label(RichText::new(label).small().color(TEXT_MUTED));
                                ui.label(
                                    RichText::new(count.to_string())
                                        .small()
                                        .monospace()
                                        .strong()
                                        .color(TEXT_PRIMARY),
                                );
                                ui.end_row();
                            }
                        });
                }
            });

        ui.add_space(6.0);

        // Health audit findings
        ui.label(
            RichText::new(format!("Health Audit ({})", issues.len()))
                .small()
                .strong()
                .color(TEXT_PRIMARY),
        );
        ui.add_space(4.0);

        ScrollArea::vertical()
            .id_salt("aether_sdk_scene_health_scroll")
            .show(ui, |ui| {
                if issues.is_empty() {
                    egui::Frame::NONE
                        .fill(BG_CARD)
                        .stroke(Stroke::new(1.0, ACCENT_GREEN))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::same(10))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new("All scene health checks passed.")
                                    .color(ACCENT_GREEN),
                            );
                        });
                    return;
                }

                for (idx, issue) in issues.iter().enumerate() {
                    let (sev_label, sev_color) = match issue.severity {
                        SceneHealthSeverity::Error => ("ERROR", ACCENT_RED),
                        SceneHealthSeverity::Warn => ("WARN", ACCENT_AMBER),
                        SceneHealthSeverity::Info => ("INFO", ACCENT_CYAN),
                    };

                    let is_selected = issue.entity.is_some() && issue.entity == ctx.selected_entity;
                    let border = if is_selected {
                        ACCENT_CYAN
                    } else {
                        BORDER_SUBTLE
                    };

                    egui::Frame::NONE
                        .fill(BG_CARD)
                        .stroke(Stroke::new(1.0, border))
                        .corner_radius(CornerRadius::same(5))
                        .inner_margin(Margin::symmetric(8, 6))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(sev_label)
                                        .small()
                                        .monospace()
                                        .strong()
                                        .color(sev_color),
                                );
                                ui.label(RichText::new(&issue.message).small().color(TEXT_PRIMARY));
                                if let Some(entity) = issue.entity {
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui
                                                .push_id(idx, |ui| ui.small_button("Select"))
                                                .inner
                                                .clicked()
                                            {
                                                ctx.commands
                                                    .push(ExtensionCommand::SelectEntity(entity));
                                            }
                                        },
                                    );
                                }
                            });
                        });
                    ui.add_space(4.0);
                }
            });
    }
}

/// Safely extracts `(position, rotation, scale)` from world or local transform components.
///
/// Falls back to `Transform` when `GlobalTransform` is absent or still at identity while a
/// non-default local `Transform` is present, and guards against zero/degenerate scale matrices.
fn resolve_world_trs(
    gt: Option<&GlobalTransform>,
    tf: Option<&Transform>,
) -> (Vec3, Quat, Vec3) {
    let local = tf.copied().unwrap_or_default();
    let Some(global) = gt else {
        return (local.position, local.rotation, local.scale);
    };

    if global.0 == Mat4::IDENTITY && local != Transform::default() {
        return (local.position, local.rotation, local.scale);
    }

    let pos = global.0.w_axis.truncate();
    let scale = Vec3::new(
        global.0.x_axis.truncate().length(),
        global.0.y_axis.truncate().length(),
        global.0.z_axis.truncate().length(),
    );
    let rot = if scale.is_finite()
        && scale.x.abs() > 1e-5
        && scale.y.abs() > 1e-5
        && scale.z.abs() > 1e-5
        && global.0.determinant().is_finite()
        && global.0.determinant().abs() > 1e-10
    {
        let (_, r, _) = global.0.to_scale_rotation_translation();
        if r.is_finite() {
            r.normalize()
        } else {
            local.rotation
        }
    } else {
        local.rotation
    };

    (
        if pos.is_finite() { pos } else { local.position },
        rot,
        if scale.is_finite() { scale } else { local.scale },
    )
}

/// Built-in viewport overlay drawing selection bounds, light range rings, and nav agent markers.
#[derive(Default)]
pub struct BoundsAndLightGizmoExtension;

impl BoundsAndLightGizmoExtension {
    /// Creates a new bounds and light range gizmo overlay extension.
    pub fn new() -> Self {
        Self
    }
}

impl ViewportGizmoExtension for BoundsAndLightGizmoExtension {
    fn id(&self) -> &str {
        "aether.bounds_and_lights"
    }

    fn name(&self) -> &str {
        "Bounds & Light Rings"
    }

    fn description(&self) -> &str {
        "Draws a selection WireBox, amber point/spot light range rings, and cyan NavAgentComponent markers."
    }

    fn enabled_by_default(&self) -> bool {
        true
    }

    fn draw_overlay(&self, ctx: &GizmoDrawContext<'_>, out: &mut GizmoDrawList) {
        // 1. Selected entity oriented wireframe bounds + name label.
        if let Some(selected) = ctx.selected_entity {
            if ctx.scene.is_alive(selected) {
                let gt = ctx.scene.world.get::<&GlobalTransform>(selected).ok();
                let tf = ctx.scene.world.get::<&Transform>(selected).ok();
                let (center, rotation, scale) = resolve_world_trs(gt.as_deref(), tf.as_deref());
                let half_extents = (scale.abs() * 0.5).max(Vec3::splat(0.1));
                out.push_wire_box(center, half_extents, rotation, GIZMO_SELECTION_CYAN, 2.0);
                if let Ok(name) = ctx.scene.world.get::<&Name>(selected) {
                    if !name.0.is_empty() {
                        out.push_label(
                            center + Vec3::Y * (half_extents.y + 0.25),
                            name.0.clone(),
                            GIZMO_SELECTION_CYAN,
                        );
                    }
                }
            }
        }

        // 2. Active point/spot light range rings (amber).
        for (_, light, gt, tf, active) in ctx
            .scene
            .world
            .query::<(
                Entity,
                &LightComponent,
                Option<&GlobalTransform>,
                Option<&Transform>,
                Option<&Active>,
            )>()
            .iter()
        {
            if active.is_some_and(|a| !a.0) {
                continue;
            }
            let range = match light.kind {
                LightKind::Point { range } | LightKind::Spot { range, .. } => range,
                LightKind::Directional => continue,
            };
            if !range.is_finite() || range <= 0.0 {
                continue;
            }
            let (pos, _, _) = resolve_world_trs(gt, tf);
            out.push_wire_circle(pos, Vec3::Y, range, 32, GIZMO_LIGHT_AMBER, 1.5);
        }

        // 3. Active NavAgentComponent markers (cyan) + optional path target vector.
        for (_, agent, gt, tf, active) in ctx
            .scene
            .world
            .query::<(
                Entity,
                &NavAgentComponent,
                Option<&GlobalTransform>,
                Option<&Transform>,
                Option<&Active>,
            )>()
            .iter()
        {
            if active.is_some_and(|a| !a.0) || !agent.active {
                continue;
            }
            let (pos, _, _) = resolve_world_trs(gt, tf);
            let radius = if agent.radius.is_finite() && agent.radius > 0.05 {
                agent.radius
            } else {
                0.4
            };
            out.push_wire_circle(pos, Vec3::Y, radius, 24, GIZMO_NAV_CYAN, 1.75);
            if let Some(target) = agent.target {
                let target_pos = Vec3::from(target);
                if target_pos.is_finite() {
                    out.push_line(pos, target_pos, GIZMO_NAV_CYAN, 1.25);
                }
            }
        }
    }
}

/// Built-in importer converting whitespace-delimited ASCII height grids into CCW terrain meshes.
#[derive(Default)]
pub struct AsciiHeightmapImporter;

impl AsciiHeightmapImporter {
    /// Creates a new ASCII heightmap importer (`.hmap`, `.asc`).
    pub fn new() -> Self {
        Self
    }
}

impl AssetImporterExtension for AsciiHeightmapImporter {
    fn id(&self) -> &str {
        "aether.ascii_heightmap"
    }

    fn name(&self) -> &str {
        "ASCII Heightmap"
    }

    fn description(&self) -> &str {
        "Parses whitespace-delimited rectangular float height grids (>= 2x2) into CCW terrain MeshData."
    }

    fn extensions(&self) -> &[&str] {
        &["hmap", "asc"]
    }

    fn import(&self, source_name: &str, bytes: &[u8]) -> Result<ImportedAssetOutput, SdkError> {
        let text = std::str::from_utf8(bytes)
            .map_err(|e| SdkError::ImportFailed(format!("{source_name}: invalid UTF-8: {e}")))?;

        let mut grid: Vec<Vec<f32>> = Vec::new();
        let mut expected_cols: Option<usize> = None;

        for (line_idx, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let line_no = line_idx + 1;
            let mut row = Vec::new();
            for token in line.split_whitespace() {
                let value: f32 = token.parse().map_err(|e| {
                    SdkError::ImportFailed(format!(
                        "{source_name}:{line_no}: invalid height '{token}': {e}"
                    ))
                })?;
                if !value.is_finite() {
                    return Err(SdkError::ImportFailed(format!(
                        "{source_name}:{line_no}: non-finite height value '{token}'"
                    )));
                }
                row.push(value);
            }

            if let Some(cols) = expected_cols {
                if row.len() != cols {
                    return Err(SdkError::ImportFailed(format!(
                        "{source_name}:{line_no}: non-rectangular grid row (expected {cols} columns, got {})",
                        row.len()
                    )));
                }
            } else {
                expected_cols = Some(row.len());
            }
            grid.push(row);
        }

        let rows = grid.len();
        let cols = expected_cols.unwrap_or(0);
        if rows < 2 || cols < 2 {
            return Err(SdkError::ImportFailed(format!(
                "{source_name}: heightmap must be at least 2x2 (got {rows}x{cols})"
            )));
        }

        let half_w = (cols - 1) as f32 * 0.5;
        let half_d = (rows - 1) as f32 * 0.5;
        let mut vertices = Vec::with_capacity(rows * cols);
        for (r, row) in grid.iter().enumerate() {
            let v = r as f32 / (rows - 1) as f32;
            let z = r as f32 - half_d;
            for (c, &height) in row.iter().enumerate() {
                let u = c as f32 / (cols - 1) as f32;
                let x = c as f32 - half_w;
                vertices.push(Vertex3D {
                    position: [x, height, z],
                    normal: [0.0, 0.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv: [u, v],
                    color: [1.0, 1.0, 1.0, 1.0],
                });
            }
        }

        let mut indices = Vec::with_capacity((rows - 1) * (cols - 1) * 6);
        let stride = cols as u32;
        for r in 0..(rows as u32 - 1) {
            for c in 0..(cols as u32 - 1) {
                let a = r * stride + c;
                let b = a + 1;
                let c_idx = a + stride;
                let d = c_idx + 1;
                // CCW winding facing +Y in right-handed Y-up coordinates (matches create_plane).
                indices.extend_from_slice(&[a, c_idx, d, a, d, b]);
            }
        }

        let mut mesh = MeshData::new(vertices, indices);
        mesh.compute_normals_if_missing();
        mesh.compute_tangents();
        mesh.compute_aabb();

        let name = Path::new(source_name)
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("heightmap")
            .to_string();

        Ok(ImportedAssetOutput::Mesh { name, mesh })
    }
}

/// Built-in importer parsing `name,x,y,z` CSV waypoint files into a [`ImportedAssetOutput::SceneFragment`].
#[derive(Default)]
pub struct CsvWaypointImporter;

impl CsvWaypointImporter {
    /// Creates a new CSV waypoint importer (`.waypoints`, `.csv`).
    pub fn new() -> Self {
        Self
    }
}

impl AssetImporterExtension for CsvWaypointImporter {
    fn id(&self) -> &str {
        "aether.csv_waypoints"
    }

    fn name(&self) -> &str {
        "CSV Waypoints"
    }

    fn description(&self) -> &str {
        "Parses name,x,y,z CSV rows (skipping blank lines, # comments, and optional headers) into a SceneFragment."
    }

    fn extensions(&self) -> &[&str] {
        &["waypoints", "csv"]
    }

    fn import(&self, source_name: &str, bytes: &[u8]) -> Result<ImportedAssetOutput, SdkError> {
        let text = std::str::from_utf8(bytes)
            .map_err(|e| SdkError::ImportFailed(format!("{source_name}: invalid UTF-8: {e}")))?;

        let mut spawned_names = Vec::new();
        let mut positions = Vec::new();
        let mut checked_header = false;

        for (line_idx, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let line_no = line_idx + 1;
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            if fields.len() != 4 {
                return Err(SdkError::ImportFailed(format!(
                    "{source_name}:{line_no}: expected 4 comma-separated fields 'name,x,y,z', got {}",
                    fields.len()
                )));
            }

            if !checked_header {
                checked_header = true;
                if fields[0].eq_ignore_ascii_case("name")
                    && fields[1].eq_ignore_ascii_case("x")
                    && fields[2].eq_ignore_ascii_case("y")
                    && fields[3].eq_ignore_ascii_case("z")
                {
                    continue;
                }
            }

            let name = fields[0];
            if name.is_empty() {
                return Err(SdkError::ImportFailed(format!(
                    "{source_name}:{line_no}: waypoint name cannot be empty"
                )));
            }

            let parse_coord = |axis: &str, raw: &str| -> Result<f32, SdkError> {
                let val: f32 = raw.parse().map_err(|e| {
                    SdkError::ImportFailed(format!(
                        "{source_name}:{line_no}: invalid {axis} coordinate '{raw}': {e}"
                    ))
                })?;
                if !val.is_finite() {
                    return Err(SdkError::ImportFailed(format!(
                        "{source_name}:{line_no}: non-finite {axis} coordinate '{raw}'"
                    )));
                }
                Ok(val)
            };

            let x = parse_coord("x", fields[1])?;
            let y = parse_coord("y", fields[2])?;
            let z = parse_coord("z", fields[3])?;
            spawned_names.push(name.to_string());
            positions.push(Vec3::new(x, y, z));
        }

        if spawned_names.is_empty() {
            return Err(SdkError::ImportFailed(format!(
                "{source_name}: no waypoint rows found"
            )));
        }

        let summary = format!(
            "Imported {} waypoints from {source_name}",
            spawned_names.len()
        );
        Ok(ImportedAssetOutput::SceneFragment {
            summary,
            spawned_names,
            positions,
        })
    }
}
