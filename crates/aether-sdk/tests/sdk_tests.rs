//! Integration tests for the Aether Engine Editor Extension SDK.

use aether_core::hecs::Entity;
use aether_scene::{
    Active, CameraComponent, LightComponent, LightKind, MeshRenderer, NavAgentComponent,
    NetworkIdentity, RigidBody3DDesc, Scene, Sprite2D, Tilemap2D, Transform, WasmScriptRef,
};
use aether_sdk::{
    audit_scene_health, AsciiHeightmapImporter, AssetImporterExtension,
    BoundsAndLightGizmoExtension, CsvWaypointImporter, EditorExtensionRegistry, EditorTabExtension,
    ExtensionCommand, ExtensionKind, ExtensionMeta, ExtensionUiContext, GizmoDrawCommand,
    GizmoDrawContext, GizmoDrawList, ImportedAssetOutput, SceneComponentStats, SceneHealthSeverity,
    SdkError, ViewportGizmoExtension,
};
use glam::{Quat, Vec3};

struct DummyTab {
    id: &'static str,
    title: &'static str,
    renders: usize,
}

impl EditorTabExtension for DummyTab {
    fn id(&self) -> &str {
        self.id
    }

    fn title(&self) -> &str {
        self.title
    }

    fn category(&self) -> &str {
        "Test"
    }

    fn description(&self) -> &str {
        "Test tab extension"
    }

    fn render_ui(&mut self, ctx: &mut ExtensionUiContext<'_>, ui: &mut egui::Ui) {
        self.renders += 1;
        ui.label(format!("Rendered {}", self.renders));
        if let Some(entity) = ctx.selected_entity {
            ctx.commands.push(ExtensionCommand::SelectEntity(entity));
        }
    }
}

struct DummyGizmo {
    id: &'static str,
    enabled_default: bool,
}

impl ViewportGizmoExtension for DummyGizmo {
    fn id(&self) -> &str {
        self.id
    }

    fn name(&self) -> &str {
        "Dummy Gizmo"
    }

    fn description(&self) -> &str {
        "Emits a test line"
    }

    fn enabled_by_default(&self) -> bool {
        self.enabled_default
    }

    fn draw_overlay(&self, _ctx: &GizmoDrawContext<'_>, out: &mut GizmoDrawList) {
        out.push_line(Vec3::ZERO, Vec3::Y, [1.0, 0.0, 0.0, 1.0], 1.0);
    }
}

struct DummyImporter {
    id: &'static str,
    exts: &'static [&'static str],
}

impl AssetImporterExtension for DummyImporter {
    fn id(&self) -> &str {
        self.id
    }

    fn name(&self) -> &str {
        "Dummy Importer"
    }

    fn description(&self) -> &str {
        "Produces a RON document"
    }

    fn extensions(&self) -> &[&str] {
        self.exts
    }

    fn import(&self, source_name: &str, bytes: &[u8]) -> Result<ImportedAssetOutput, SdkError> {
        Ok(ImportedAssetOutput::RonDocument {
            suggested_rel_path: format!("imported/{source_name}.ron"),
            kind_tag: "Dummy".to_string(),
            ron_text: format!("(len: {})", bytes.len()),
        })
    }
}

fn make_healthy_scene() -> (Scene, Entity, Entity) {
    let mut scene = Scene::new("Healthy Demo");
    let cam = scene.spawn_entity("MainCamera");
    scene
        .world
        .insert_one(cam, CameraComponent::default())
        .expect("insert camera");
    let sun = scene.spawn_entity("SunLight");
    scene
        .world
        .insert_one(
            sun,
            LightComponent {
                kind: LightKind::Directional,
                ..Default::default()
            },
        )
        .expect("insert light");
    scene.propagate_transforms();
    (scene, cam, sun)
}

#[test]
fn with_builtins_registers_all_four_reference_extensions() {
    let registry = EditorExtensionRegistry::with_builtins();
    assert_eq!(registry.counts(), (1, 1, 2));
    assert_eq!(registry.tab_ids(), vec!["aether.scene_stats".to_string()]);
    assert_eq!(
        registry.supported_import_extensions(),
        vec!["asc", "csv", "hmap", "waypoints"]
    );

    let list = registry.list_extensions();
    assert_eq!(list.len(), 4);
    assert_eq!(list[0].kind, ExtensionKind::Tab);
    assert_eq!(list[0].id, "aether.scene_stats");
    assert_eq!(list[0].detail, "Diagnostics");
    assert!(list[0].enabled);

    assert_eq!(list[1].kind, ExtensionKind::Gizmo);
    assert_eq!(list[1].id, "aether.bounds_and_lights");
    assert!(list[1].enabled);

    assert_eq!(list[2].kind, ExtensionKind::Importer);
    assert_eq!(list[2].id, "aether.ascii_heightmap");
    assert_eq!(list[2].detail, ".hmap, .asc");

    assert_eq!(list[3].kind, ExtensionKind::Importer);
    assert_eq!(list[3].id, "aether.csv_waypoints");
    assert_eq!(list[3].detail, ".waypoints, .csv");

    // ExtensionMeta must be serializable/deserializable with serde.
    let meta: ExtensionMeta = list[0].clone();
    assert_eq!(meta.kind, ExtensionKind::Tab);
    assert!(!meta.description.is_empty());
}

#[test]
fn register_rejects_duplicate_ids_across_all_kinds() {
    let mut registry = EditorExtensionRegistry::new();
    registry
        .register_tab(Box::new(DummyTab {
            id: "shared.id",
            title: "Tab A",
            renders: 0,
        }))
        .expect("first tab");

    let err = registry
        .register_tab(Box::new(DummyTab {
            id: "shared.id",
            title: "Tab B",
            renders: 0,
        }))
        .expect_err("duplicate tab rejected");
    assert!(matches!(err, SdkError::DuplicateExtension(ref id) if id == "shared.id"));

    let err = registry
        .register_gizmo(Box::new(DummyGizmo {
            id: "shared.id",
            enabled_default: true,
        }))
        .expect_err("duplicate gizmo rejected");
    assert!(matches!(err, SdkError::DuplicateExtension(ref id) if id == "shared.id"));

    let err = registry
        .register_importer(Box::new(DummyImporter {
            id: "shared.id",
            exts: &["dat"],
        }))
        .expect_err("duplicate importer rejected");
    assert!(matches!(err, SdkError::DuplicateExtension(ref id) if id == "shared.id"));

    assert_eq!(registry.counts(), (1, 0, 0));
}

#[test]
fn enable_disable_toggle_controls_tabs_gizmos_and_importers() {
    let mut registry = EditorExtensionRegistry::with_builtins();
    let (scene, cam, _) = make_healthy_scene();

    assert!(!registry.set_enabled("aether.nonexistent", false));
    assert!(!registry.is_enabled("aether.nonexistent"));

    // Disable gizmo overlay -> empty draw list.
    assert!(registry.set_enabled("aether.bounds_and_lights", false));
    assert!(!registry.is_enabled("aether.bounds_and_lights"));
    let gizmo_ctx = GizmoDrawContext {
        scene: &scene,
        selected_entity: Some(cam),
        camera_pos: Vec3::new(0.0, 2.0, 5.0),
    };
    assert!(registry.collect_gizmo_overlays(&gizmo_ctx).is_empty());

    // Disable tab -> render_tab returns false without invoking UI.
    assert!(registry.set_enabled("aether.scene_stats", false));
    let egui_ctx = egui::Context::default();
    let mut rendered = false;
    let mut output = egui_ctx.run_ui(egui::RawInput::default(), |ui| {
        let mut commands = Vec::new();
        let mut tab_ctx = ExtensionUiContext {
            scene: &scene,
            selected_entity: None,
            camera_pivot: Vec3::ZERO,
            commands: &mut commands,
        };
        rendered = registry.render_tab("aether.scene_stats", &mut tab_ctx, ui);
    });
    output.textures_delta.clear();
    assert!(!rendered);

    // Disable importer -> excluded from supported_import_extensions and rejected by import_bytes.
    assert!(registry.set_enabled("aether.csv_waypoints", false));
    assert_eq!(registry.supported_import_extensions(), vec!["asc", "hmap"]);
    let err = registry
        .import_bytes("path.csv", b"A,0,0,0\n")
        .expect_err("disabled importer must reject");
    assert!(matches!(err, SdkError::UnsupportedFormat(ref ext) if ext == "csv"));

    // Re-enable importer -> works again.
    assert!(registry.set_enabled("aether.csv_waypoints", true));
    let (id, _) = registry
        .import_bytes("path.csv", b"A,0,0,0\n")
        .expect("re-enabled importer succeeds");
    assert_eq!(id, "aether.csv_waypoints");
}

#[test]
fn gizmo_draw_list_operations_and_enabled_by_default_false() {
    let mut list = GizmoDrawList::new();
    assert!(list.is_empty());
    assert_eq!(list.len(), 0);

    list.push_line(Vec3::ZERO, Vec3::X, [1.0; 4], 1.5);
    list.push_wire_box(Vec3::ONE, Vec3::splat(0.5), Quat::IDENTITY, [0.5; 4], 2.0);
    list.push_wire_circle(Vec3::ZERO, Vec3::Y, 3.0, 16, [0.2; 4], 1.0);
    list.push_label(Vec3::Y, "Beacon", [1.0, 1.0, 0.0, 1.0]);

    assert!(!list.is_empty());
    assert_eq!(list.len(), 4);
    assert!(matches!(list.commands()[0], GizmoDrawCommand::Line { .. }));
    assert!(matches!(
        list.commands()[1],
        GizmoDrawCommand::WireBox { .. }
    ));
    assert!(matches!(
        list.commands()[2],
        GizmoDrawCommand::WireCircle { .. }
    ));
    assert!(matches!(list.commands()[3], GizmoDrawCommand::Label { .. }));

    list.clear();
    assert!(list.is_empty());

    let mut registry = EditorExtensionRegistry::new();
    registry
        .register_gizmo(Box::new(DummyGizmo {
            id: "opt_in.gizmo",
            enabled_default: false,
        }))
        .expect("register opt-in gizmo");
    assert!(!registry.is_enabled("opt_in.gizmo"));

    let (scene, _, _) = make_healthy_scene();
    let ctx = GizmoDrawContext {
        scene: &scene,
        selected_entity: None,
        camera_pos: Vec3::ZERO,
    };
    assert!(registry.collect_gizmo_overlays(&ctx).is_empty());
    registry.set_enabled("opt_in.gizmo", true);
    assert_eq!(registry.collect_gizmo_overlays(&ctx).len(), 1);
}

#[test]
fn scene_stats_audit_flags_missing_camera_and_light() {
    let mut empty = Scene::new("Empty");
    let issues = audit_scene_health(&empty);
    assert_eq!(issues.len(), 2);
    assert!(issues
        .iter()
        .any(|i| i.severity == SceneHealthSeverity::Warn && i.message.contains("CameraComponent")));
    assert!(issues
        .iter()
        .any(|i| i.severity == SceneHealthSeverity::Warn && i.message.contains("LightComponent")));

    // Non-primary camera yields an Info diagnostic instead of missing-camera Warn.
    let cam = empty.spawn_entity("SecondaryCam");
    empty
        .world
        .insert_one(
            cam,
            CameraComponent {
                is_primary: false,
                ..Default::default()
            },
        )
        .expect("insert cam");
    let issues = audit_scene_health(&empty);
    assert!(issues
        .iter()
        .any(|i| i.severity == SceneHealthSeverity::Info && i.message.contains("primary")));
}

#[test]
fn scene_stats_audit_flags_zero_scale_and_non_finite_scale() {
    let (mut scene, _, _) = make_healthy_scene();
    let flat = scene.spawn_entity("ZeroY");
    scene
        .world
        .insert_one(
            flat,
            Transform::from_pos_rot_scale(Vec3::ZERO, Quat::IDENTITY, Vec3::new(1.0, 0.0, 1.0)),
        )
        .expect("insert zero scale");

    let nan_ent = scene.spawn_entity("NanScale");
    scene
        .world
        .insert_one(
            nan_ent,
            Transform::from_pos_rot_scale(Vec3::ZERO, Quat::IDENTITY, Vec3::new(1.0, f32::NAN, 1.0)),
        )
        .expect("insert nan scale");

    let issues = audit_scene_health(&scene);
    assert_eq!(issues.len(), 2);
    assert!(issues
        .iter()
        .all(|i| i.severity == SceneHealthSeverity::Error));
    assert!(issues
        .iter()
        .any(|i| i.entity == Some(flat) && i.message.contains("ZeroY")));
    assert!(issues
        .iter()
        .any(|i| i.entity == Some(nan_ent) && i.message.contains("NanScale")));
}

#[test]
fn scene_stats_audit_flags_duplicate_entity_names() {
    let (mut scene, _, _) = make_healthy_scene();
    assert!(audit_scene_health(&scene).is_empty());

    let e1 = scene.spawn_entity("Crate");
    let e2 = scene.spawn_entity("Crate");
    let issues = audit_scene_health(&scene);
    assert_eq!(issues.len(), 1);
    assert_eq!(issues[0].severity, SceneHealthSeverity::Warn);
    assert!(issues[0].message.contains("Crate"));
    assert!(issues[0].message.contains("2 entities"));
    assert!(issues[0].entity == Some(e1) || issues[0].entity == Some(e2));
}

#[test]
fn scene_stats_component_breakdown_and_headless_ui_render() {
    let (mut scene, cam, _) = make_healthy_scene();
    let prop = scene.spawn_entity("HeroProp");
    scene
        .world
        .insert(
            prop,
            (
                MeshRenderer::default(),
                RigidBody3DDesc::default(),
                Sprite2D::default(),
                Tilemap2D::default(),
                WasmScriptRef::default(),
                NetworkIdentity::default(),
                NavAgentComponent::default(),
            ),
        )
        .expect("insert components");
    let inactive = scene.spawn_entity("HiddenCrate");
    scene
        .world
        .insert_one(inactive, Active(false))
        .expect("insert inactive");
    // Add duplicate name so issue list renders non-empty path too.
    let _dup = scene.spawn_entity("HeroProp");

    let stats = SceneComponentStats::compute(&scene);
    assert_eq!(stats.total_entities, 5);
    assert_eq!(stats.active_entities, 4);
    assert_eq!(stats.mesh_renderers, 1);
    assert_eq!(stats.lights, 1);
    assert_eq!(stats.cameras, 1);
    assert_eq!(stats.rigid_bodies_3d, 1);
    assert_eq!(stats.sprites_2d, 1);
    assert_eq!(stats.tilemaps_2d, 1);
    assert_eq!(stats.wasm_scripts, 1);
    assert_eq!(stats.network_identities, 1);
    assert_eq!(stats.nav_agents, 1);

    let mut registry = EditorExtensionRegistry::with_builtins();
    let egui_ctx = egui::Context::default();
    let mut rendered = false;
    let mut commands = Vec::new();
    let mut output = egui_ctx.run_ui(egui::RawInput::default(), |ui| {
        let mut ctx = ExtensionUiContext {
            scene: &scene,
            selected_entity: Some(cam),
            camera_pivot: Vec3::ZERO,
            commands: &mut commands,
        };
        rendered = registry.render_tab("aether.scene_stats", &mut ctx, ui);
    });
    output.textures_delta.clear();
    assert!(rendered);
}

#[test]
fn bounds_and_light_gizmo_emits_selection_light_rings_and_nav_markers() {
    let (mut scene, _, _sun) = make_healthy_scene();

    let box_ent = scene.spawn_entity("TargetCrate");
    scene
        .world
        .insert_one(
            box_ent,
            Transform::from_pos_rot_scale(
                Vec3::new(1.0, 2.0, 3.0),
                Quat::from_rotation_y(0.5),
                Vec3::new(2.0, 4.0, 6.0),
            ),
        )
        .expect("insert transform");

    let point_light = scene.spawn_entity("Torch");
    scene
        .world
        .insert(
            point_light,
            (
                Transform::from_position(Vec3::new(4.0, 1.0, -2.0)),
                LightComponent {
                    kind: LightKind::Point { range: 8.5 },
                    ..Default::default()
                },
            ),
        )
        .expect("insert point light");

    let spot_light = scene.spawn_entity("Lamp");
    scene
        .world
        .insert(
            spot_light,
            (
                Transform::from_position(Vec3::new(-3.0, 3.0, 1.0)),
                LightComponent {
                    kind: LightKind::Spot {
                        range: 12.0,
                        inner_deg: 20.0,
                        outer_deg: 35.0,
                    },
                    ..Default::default()
                },
            ),
        )
        .expect("insert spot light");

    let disabled_light = scene.spawn_entity("OffTorch");
    scene
        .world
        .insert(
            disabled_light,
            (
                Active(false),
                LightComponent {
                    kind: LightKind::Point { range: 5.0 },
                    ..Default::default()
                },
            ),
        )
        .expect("insert disabled light");

    let agent = scene.spawn_entity("Guard");
    scene
        .world
        .insert(
            agent,
            (
                Transform::from_position(Vec3::new(2.0, 0.0, 5.0)),
                NavAgentComponent {
                    radius: 0.6,
                    target: Some([6.0, 0.0, 5.0]),
                    active: true,
                    ..Default::default()
                },
            ),
        )
        .expect("insert nav agent");

    let inactive_agent = scene.spawn_entity("SleepingGuard");
    scene
        .world
        .insert_one(
            inactive_agent,
            NavAgentComponent {
                active: false,
                ..Default::default()
            },
        )
        .expect("insert inactive nav agent");

    scene.propagate_transforms();

    let gizmo = BoundsAndLightGizmoExtension::new();
    let mut out = GizmoDrawList::new();
    gizmo.draw_overlay(
        &GizmoDrawContext {
            scene: &scene,
            selected_entity: Some(box_ent),
            camera_pos: Vec3::new(0.0, 5.0, 10.0),
        },
        &mut out,
    );

    let wire_boxes: Vec<_> = out
        .commands()
        .iter()
        .filter_map(|c| match c {
            GizmoDrawCommand::WireBox {
                center,
                half_extents,
                ..
            } => Some((*center, *half_extents)),
            _ => None,
        })
        .collect();
    assert_eq!(wire_boxes.len(), 1);
    assert!((wire_boxes[0].0 - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-4);
    assert!((wire_boxes[0].1 - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-4);

    assert!(out.commands().iter().any(|c| matches!(
        c,
        GizmoDrawCommand::Label { text, .. } if text == "TargetCrate"
    )));

    let circles: Vec<_> = out
        .commands()
        .iter()
        .filter_map(|c| match c {
            GizmoDrawCommand::WireCircle {
                center,
                radius,
                color,
                ..
            } => Some((*center, *radius, *color)),
            _ => None,
        })
        .collect();
    // 2 active lights (point + spot) + 1 active nav agent.
    assert_eq!(circles.len(), 3);
    assert!(circles
        .iter()
        .any(|(c, r, col)| (*c - Vec3::new(4.0, 1.0, -2.0)).length() < 1e-4
            && (*r - 8.5).abs() < 1e-4
            && col[0] > col[2])); // amber
    assert!(circles
        .iter()
        .any(|(c, r, col)| (*c - Vec3::new(-3.0, 3.0, 1.0)).length() < 1e-4
            && (*r - 12.0).abs() < 1e-4
            && col[0] > col[2])); // amber
    assert!(circles
        .iter()
        .any(|(c, r, col)| (*c - Vec3::new(2.0, 0.0, 5.0)).length() < 1e-4
            && (*r - 0.6).abs() < 1e-4
            && col[2] > col[0])); // cyan

    assert!(out.commands().iter().any(|c| matches!(
        c,
        GizmoDrawCommand::Line { start, end, .. }
            if (*start - Vec3::new(2.0, 0.0, 5.0)).length() < 1e-4
                && (*end - Vec3::new(6.0, 0.0, 5.0)).length() < 1e-4
    )));
}

#[test]
fn bounds_and_light_gizmo_handles_zero_scale_and_unpropagated_transform() {
    let mut scene = Scene::new("EdgeCase");
    let ent = scene.spawn_entity("Flat");
    scene
        .world
        .insert_one(
            ent,
            Transform::from_pos_rot_scale(
                Vec3::new(3.0, 1.0, 2.0),
                Quat::IDENTITY,
                Vec3::new(0.0, 0.0, 0.0),
            ),
        )
        .expect("insert transform");
    // Intentionally skip propagate_transforms() to verify fallback.
    let gizmo = BoundsAndLightGizmoExtension::new();
    let mut out = GizmoDrawList::new();
    gizmo.draw_overlay(
        &GizmoDrawContext {
            scene: &scene,
            selected_entity: Some(ent),
            camera_pos: Vec3::ZERO,
        },
        &mut out,
    );

    let wire = out.commands().iter().find_map(|c| match c {
        GizmoDrawCommand::WireBox {
            center,
            half_extents,
            rotation,
            ..
        } => Some((*center, *half_extents, *rotation)),
        _ => None,
    });
    let (center, half_extents, rotation) = wire.expect("wire box emitted");
    assert!((center - Vec3::new(3.0, 1.0, 2.0)).length() < 1e-4);
    assert!(half_extents.is_finite() && half_extents.min_element() >= 0.1);
    assert!(rotation.is_finite());
}

#[test]
fn ascii_heightmap_importer_parses_valid_grid_with_ccw_normals_and_aabb() {
    let importer = AsciiHeightmapImporter::new();
    let src = "\
# Sample 3x3 peak heightmap
0.0 0.5 0.0
0.5 2.0 0.5
0.0 0.5 0.0
";
    let output = importer
        .import("hills/peak.hmap", src.as_bytes())
        .expect("valid heightmap");
    let ImportedAssetOutput::Mesh { name, mesh } = output else {
        panic!("expected Mesh output");
    };
    assert_eq!(name, "peak");
    assert_eq!(mesh.vertices.len(), 9);
    assert_eq!(mesh.indices.len(), 2 * 2 * 6);
    assert!((mesh.aabb.min - Vec3::new(-1.0, 0.0, -1.0)).length() < 1e-4);
    assert!((mesh.aabb.max - Vec3::new(1.0, 2.0, 1.0)).length() < 1e-4);

    // Every vertex normal and tangent must be unit length and orthogonal, and every normal +Y.
    for v in &mesh.vertices {
        let n = Vec3::from(v.normal);
        assert!((n.length() - 1.0).abs() < 1e-3, "non-unit normal: {n:?}");
        assert!(n.y > 0.0, "expected upward normal, got {n:?}");
        let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
        assert!((t.length() - 1.0).abs() < 1e-3, "non-unit tangent: {t:?}");
        assert!(n.dot(t).abs() < 1e-2, "tangent not orthogonal to normal");
        assert!(v.tangent[3] == 1.0 || v.tangent[3] == -1.0);
        assert!((0.0..=1.0).contains(&v.uv[0]) && (0.0..=1.0).contains(&v.uv[1]));
    }

    // Verify CCW winding agrees with vertex normals and points +Y.
    for tri in mesh.indices.as_chunks::<3>().0 {
        let p0 = Vec3::from(mesh.vertices[tri[0] as usize].position);
        let p1 = Vec3::from(mesh.vertices[tri[1] as usize].position);
        let p2 = Vec3::from(mesh.vertices[tri[2] as usize].position);
        let face_n = (p1 - p0).cross(p2 - p0);
        assert!(face_n.y > 0.0, "triangle winding not +Y CCW: {face_n:?}");
        let avg_n = (Vec3::from(mesh.vertices[tri[0] as usize].normal)
            + Vec3::from(mesh.vertices[tri[1] as usize].normal)
            + Vec3::from(mesh.vertices[tri[2] as usize].normal))
        .normalize();
        assert!(face_n.dot(avg_n) > 0.0);
    }
}

#[test]
fn ascii_heightmap_importer_rejects_invalid_inputs() {
    let importer = AsciiHeightmapImporter::new();

    // Too small (1x3).
    assert!(matches!(
        importer.import("thin.hmap", b"0 1 2\n"),
        Err(SdkError::ImportFailed(_))
    ));
    // Too small (2x1).
    assert!(matches!(
        importer.import("narrow.hmap", b"0\n1\n"),
        Err(SdkError::ImportFailed(_))
    ));
    // Non-rectangular rows.
    assert!(matches!(
        importer.import("jagged.asc", b"0 1 2\n3 4\n"),
        Err(SdkError::ImportFailed(_))
    ));
    // Non-finite float.
    assert!(matches!(
        importer.import("nan.hmap", b"0 NaN\n1 2\n"),
        Err(SdkError::ImportFailed(_))
    ));
    // Garbage token.
    assert!(matches!(
        importer.import("bad.hmap", b"0 abc\n1 2\n"),
        Err(SdkError::ImportFailed(_))
    ));
    // Invalid UTF-8.
    assert!(matches!(
        importer.import("bin.hmap", &[0xFF, 0xFE]),
        Err(SdkError::ImportFailed(_))
    ));
}

#[test]
fn csv_waypoint_importer_parses_comments_header_and_rows() {
    let importer = CsvWaypointImporter::new();
    let src = "\
# Patrol route

name, x, y, z
StartGate, 0.0, 1.5, -2.0
# Midpoint
WatchTower, 10, 4.25, 8.5
Extract, -3.5, 0, 12
";
    let output = importer
        .import("routes/guard.waypoints", src.as_bytes())
        .expect("valid waypoints");
    let ImportedAssetOutput::SceneFragment {
        summary,
        spawned_names,
        positions,
    } = output
    else {
        panic!("expected SceneFragment output");
    };
    assert!(summary.contains("3"));
    assert_eq!(spawned_names, vec!["StartGate", "WatchTower", "Extract"]);
    assert_eq!(
        positions,
        vec![
            Vec3::new(0.0, 1.5, -2.0),
            Vec3::new(10.0, 4.25, 8.5),
            Vec3::new(-3.5, 0.0, 12.0),
        ]
    );
}

#[test]
fn csv_waypoint_importer_rejects_malformed_and_empty_inputs() {
    let importer = CsvWaypointImporter::new();

    // Missing Z column.
    assert!(matches!(
        importer.import("bad.csv", b"Alpha,1,2\n"),
        Err(SdkError::ImportFailed(_))
    ));
    // Empty name.
    assert!(matches!(
        importer.import("empty_name.csv", b",1,2,3\n"),
        Err(SdkError::ImportFailed(_))
    ));
    // Bad float.
    assert!(matches!(
        importer.import("bad_num.csv", b"Alpha,1,nope,3\n"),
        Err(SdkError::ImportFailed(_))
    ));
    // Non-finite float.
    assert!(matches!(
        importer.import("inf.csv", b"Alpha,inf,0,0\n"),
        Err(SdkError::ImportFailed(_))
    ));
    // Header only / no data rows.
    assert!(matches!(
        importer.import("header_only.csv", b"# comment\nname,x,y,z\n\n"),
        Err(SdkError::ImportFailed(_))
    ));
}

#[test]
fn registry_import_bytes_dispatches_case_insensitive_and_errors_properly() {
    let registry = EditorExtensionRegistry::with_builtins();

    let (id, out) = registry
        .import_bytes("MOUNTAIN.HMAP", b"0 1\n1 2\n")
        .expect("uppercase HMAP dispatch");
    assert_eq!(id, "aether.ascii_heightmap");
    assert!(matches!(out, ImportedAssetOutput::Mesh { .. }));

    let (id, out) = registry
        .import_bytes("terrain.asc", b"0 0\n0 0\n")
        .expect("asc dispatch");
    assert_eq!(id, "aether.ascii_heightmap");
    assert!(matches!(out, ImportedAssetOutput::Mesh { .. }));

    let (id, out) = registry
        .import_bytes("patrol.CSV", b"WP1, 1, 2, 3\n")
        .expect("uppercase CSV dispatch");
    assert_eq!(id, "aether.csv_waypoints");
    assert!(matches!(out, ImportedAssetOutput::SceneFragment { .. }));

    let err = registry
        .import_bytes("model.xyz", b"data")
        .expect_err("unknown extension rejected");
    assert!(matches!(err, SdkError::UnsupportedFormat(ref ext) if ext == "xyz"));

    let err = registry
        .import_bytes("README", b"no extension")
        .expect_err("missing extension rejected");
    assert!(matches!(err, SdkError::UnsupportedFormat(ref name) if name == "README"));
}

#[test]
fn extension_manifest_round_trip_discovery_and_semver_compat() {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("aether_sdk_manifest_{}_{unique}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");

    let catalog = aether_sdk::ExtensionManifest::sample_catalog();
    assert_eq!(catalog.len(), 4);
    for entry in &catalog {
        assert!(entry.is_compatible_with_engine("1.0.1"));
        assert!(entry.is_compatible_with_engine("1.2.0"));
        assert!(entry.is_compatible_with_engine("2.0.0"));
        assert!(!entry.is_compatible_with_engine("0.9.0"));
        let path = dir.join(format!("{}.aetherext.ron", entry.id));
        entry.save_ron(&path).expect("save manifest");
        let loaded = aether_sdk::ExtensionManifest::load_ron(&path).expect("load manifest");
        assert_eq!(&loaded, entry);
    }

    let discovered = aether_sdk::discover_manifests(&dir);
    assert_eq!(discovered.len(), 4);
    assert!(discovered.windows(2).all(|w| w[0].id <= w[1].id));

    let future = aether_sdk::ExtensionManifest {
        min_engine_version: "2.3.0".to_string(),
        ..catalog[0].clone()
    };
    assert!(!future.is_compatible_with_engine("1.0.1"));
    assert!(future.is_compatible_with_engine("2.3.0"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn scene_stats_renders_cleanly_in_narrow_360px_column() {
    let (scene, cam, _) = make_healthy_scene();
    let mut registry = EditorExtensionRegistry::with_builtins();
    let egui_ctx = egui::Context::default();
    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(360.0, 260.0),
        )),
        ..Default::default()
    };
    let mut rendered = false;
    let mut commands = Vec::new();
    let mut output = egui_ctx.run_ui(raw_input, |ui| {
        let mut ctx = ExtensionUiContext {
            scene: &scene,
            selected_entity: Some(cam),
            camera_pivot: Vec3::ZERO,
            commands: &mut commands,
        };
        rendered = registry.render_tab("aether.scene_stats", &mut ctx, ui);
    });
    output.textures_delta.clear();
    assert!(rendered);
}
