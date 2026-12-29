use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use aether_ai::{BehaviorTreeAsset, FsmAsset};
use aether_assets::{AssetKind, AssetServer, BUILTIN_RIGGED_BIPED};
use aether_core::{EntityGuid, InputMap};
use aether_fx::FxSystemAsset;
use aether_net::NetSessionConfig;
use aether_scene::{
    load_scene_ron, BehaviorTreeRef, BodyType, CameraComponent, CameraProjection, Collider2DDesc,
    FsmRef, Light2D, LightComponent, MeshRenderer, NavAgentComponent, NetworkAuthority,
    NetworkIdentity, ParticleEmitterComponent, PostProcessVolume, RhaiScriptRef, RigidBody2DDesc,
    SerializedScene, SkinnedMesh, Sprite2D, Tilemap2D, UiCanvasComponent, VirtualCamera,
};
use aether_templates::{
    build_template_input_map, build_template_scene, build_template_ui_document, scaffold_project,
    template_script_source, ProjectManifest, StarterTemplate, TemplateError, ENGINE_VERSION,
};
use aether_ui::{compute_layout, measure_text_width, UiDocument, UiRect, UiScaleMode, UiWidget};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "aether_templates_test_{}_{}_{}",
            std::process::id(),
            label,
            id
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp test dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn rects_overlap_strict(a: UiRect, b: UiRect) -> bool {
    let eps = 0.01;
    a.x + eps < b.right() && b.x + eps < a.right() && a.y + eps < b.bottom() && b.y + eps < a.bottom()
}

fn assert_layout_clean(doc: &UiDocument, vw: f32, vh: f32, template: StarterTemplate) {
    let tree = compute_layout(doc, vw, vh);
    let root = doc.find_node(doc.root).expect("root node");
    let scale = tree.scale;

    // Top-level cards under root must stay inside viewport and never overlap each other.
    let mut top_rects = Vec::new();
    for &child_id in &root.children {
        let rect = *tree.rects.get(&child_id).expect("top-level rect");
        let name = &doc.find_node(child_id).expect("child node").name;
        assert!(rect.w > 0.0 && rect.h > 0.0, "{template:?} {name} empty rect");
        assert!(
            rect.x >= -0.01
                && rect.y >= -0.01
                && rect.right() <= vw + 0.01
                && rect.bottom() <= vh + 0.01,
            "{template:?} {name} outside viewport {vw}x{vh}: {rect:?}"
        );
        top_rects.push((name.as_str(), rect));
    }

    for i in 0..top_rects.len() {
        for j in (i + 1)..top_rects.len() {
            let (name_a, a) = top_rects[i];
            let (name_b, b) = top_rects[j];
            assert!(
                !rects_overlap_strict(a, b),
                "{template:?} overlapping HUD cards {name_a} ({a:?}) and {name_b} ({b:?})"
            );
        }
    }

    // Every child must stay inside its parent's padded content rect, and text must fit its box.
    for node in &doc.nodes {
        let parent_rect = *tree.rects.get(&node.id).expect("node rect");
        let inner = UiRect::new(
            parent_rect.x + node.style.padding[0] * scale,
            parent_rect.y + node.style.padding[1] * scale,
            (parent_rect.w - (node.style.padding[0] + node.style.padding[2]) * scale).max(0.0),
            (parent_rect.h - (node.style.padding[1] + node.style.padding[3]) * scale).max(0.0),
        );
        for &cid in &node.children {
            let child = doc.find_node(cid).expect("child node");
            let crect = *tree.rects.get(&cid).expect("child rect");
            assert!(
                crect.x >= inner.x - 0.1
                    && crect.y >= inner.y - 0.1
                    && crect.right() <= inner.right() + 0.1
                    && crect.bottom() <= inner.bottom() + 0.1,
                "{template:?} child {} ({crect:?}) overflows parent {} inner ({inner:?})",
                child.name,
                node.name
            );
        }

        match &node.widget {
            UiWidget::Label {
                text, font_scale, ..
            } => {
                let text_w = measure_text_width(text, *font_scale * scale);
                let text_h = 8.0 * (*font_scale) * scale;
                assert!(
                    text_w <= inner.w + 0.01,
                    "{template:?} label '{}' ({text:?}) width {text_w:.1} exceeds box {:.1}",
                    node.name,
                    inner.w
                );
                assert!(
                    text_h <= inner.h + 0.01,
                    "{template:?} label '{}' ({text:?}) height {text_h:.1} exceeds box {:.1}",
                    node.name,
                    inner.h
                );
            }
            UiWidget::ProgressBar { label, .. } => {
                let text_w = measure_text_width(label, scale);
                let text_h = 8.0 * scale;
                assert!(
                    text_w <= parent_rect.w + 0.01,
                    "{template:?} progress bar '{}' ({label:?}) width {text_w:.1} exceeds {:.1}",
                    node.name,
                    parent_rect.w
                );
                assert!(
                    text_h <= parent_rect.h + 0.01,
                    "{template:?} progress bar '{}' height {text_h:.1} exceeds {:.1}",
                    node.name,
                    parent_rect.h
                );
            }
            _ => {}
        }
    }
}

fn expected_asset_count(template: StarterTemplate) -> usize {
    match template {
        StarterTemplate::FpsArena => 5,
        StarterTemplate::ThirdPersonAction => 7,
        StarterTemplate::Platformer2D => 5,
        StarterTemplate::TopDownRpg => 8,
    }
}

#[test]
fn cli_id_round_trips_and_rejects_unknown() {
    let mut ids = HashSet::new();
    for template in StarterTemplate::ALL {
        let id = template.id();
        assert!(ids.insert(id), "duplicate CLI id {id}");
        assert_eq!(StarterTemplate::from_cli_id(id), Some(template));
        assert_eq!(
            StarterTemplate::from_cli_id(&format!("  {}  ", id.to_ascii_uppercase())),
            Some(template)
        );
    }
    assert_eq!(StarterTemplate::from_cli_id(""), None);
    assert_eq!(StarterTemplate::from_cli_id("racing"), None);
    assert_eq!(StarterTemplate::from_cli_id("fps-invalid"), None);
    assert_eq!(StarterTemplate::FpsArena.id(), "fps");
    assert_eq!(StarterTemplate::ThirdPersonAction.id(), "third-person");
    assert_eq!(StarterTemplate::Platformer2D.id(), "platformer-2d");
    assert_eq!(StarterTemplate::TopDownRpg.id(), "top-down-rpg");
}

#[test]
fn template_metadata_is_populated_and_distinct() {
    let mut titles = HashSet::new();
    let mut defaults = HashSet::new();
    for template in StarterTemplate::ALL {
        assert!(!template.title().trim().is_empty());
        assert!(!template.tagline().trim().is_empty());
        assert!(!template.description().trim().is_empty());
        assert!(!template.default_project_name().trim().is_empty());
        assert!(template.highlights().len() >= 3);
        assert!(titles.insert(template.title()));
        assert!(defaults.insert(template.default_project_name()));
        assert_eq!(template.is_2d(), template == StarterTemplate::Platformer2D);
    }
    assert_eq!(ENGINE_VERSION, "1.0.0");
}

#[test]
fn manifest_save_and_load_round_trip() {
    let temp = TempDir::new("manifest");
    let manifest_path = temp.path().join("nested/aether_project.ron");
    let original = ProjectManifest::for_template(StarterTemplate::TopDownRpg, "Ruins Explorer");
    original.save_ron(&manifest_path).expect("save manifest");
    let loaded = ProjectManifest::load_ron(&manifest_path).expect("load manifest");
    assert_eq!(loaded, original);
    assert_eq!(loaded.engine_version, ENGINE_VERSION);
    assert_eq!(loaded.template, StarterTemplate::TopDownRpg);
    assert_eq!(loaded.entry_scene, "assets/scenes/main.aether.ron");
}

#[test]
fn scaffold_rejects_empty_and_control_char_project_names() {
    let temp = TempDir::new("invalid_name");
    for bad in ["", "   ", "\t\n", "Bad\nName", "Null\0Byte"] {
        let err = scaffold_project(StarterTemplate::FpsArena, bad, temp.path())
            .expect_err("expected InvalidProjectName");
        assert!(
            matches!(err, TemplateError::InvalidProjectName(_)),
            "unexpected error for {bad:?}: {err:?}"
        );
    }
    assert!(!temp.path().join("aether_project.ron").exists());
}

#[test]
fn scaffold_all_four_templates_creates_files_and_meta_sidecars() {
    for template in StarterTemplate::ALL {
        let temp = TempDir::new(template.id());
        let project = scaffold_project(
            template,
            &format!("  {} Project  ", template.title()),
            temp.path(),
        )
        .expect("scaffold project");

        assert_eq!(project.project_dir, temp.path());
        assert_eq!(project.manifest_path, temp.path().join("aether_project.ron"));
        assert_eq!(
            project.entry_scene_path,
            temp.path().join("assets/scenes/main.aether.ron")
        );
        assert_eq!(project.assets_dir, temp.path().join("assets"));
        let expected_assets = expected_asset_count(template);
        assert_eq!(
            project.indexed_assets, expected_assets,
            "unexpected indexed asset count for {template:?}"
        );
        // files_created holds manifest + authored assets.
        assert_eq!(project.files_created.len(), expected_assets + 1);
        for file in &project.files_created {
            assert!(file.is_file(), "missing created file {}", file.display());
        }

        // Manifest trimmed the project name.
        let manifest = ProjectManifest::load_ron(&project.manifest_path).expect("load manifest");
        assert_eq!(manifest.name, format!("{} Project", template.title()));
        assert_eq!(manifest.template, template);

        // Re-scan confirms every asset already received its `.meta` sidecar.
        let mut server = AssetServer::new(&project.assets_dir);
        assert_eq!(server.scan().expect("rescan"), expected_assets);
        for entry in server.entries() {
            let meta_path = PathBuf::from(format!("{}.meta", entry.abs_path.display()));
            assert!(
                meta_path.is_file(),
                "missing .meta sidecar for {}",
                entry.abs_path.display()
            );
        }
        assert_eq!(server.entries_of_kind(AssetKind::Scene).len(), 1);
        assert_eq!(server.entries_of_kind(AssetKind::UiDocument).len(), 1);
        assert_eq!(server.entries_of_kind(AssetKind::InputMap).len(), 1);
        assert_eq!(server.entries_of_kind(AssetKind::Script).len(), 1);
        assert_eq!(server.entries_of_kind(AssetKind::NetConfig).len(), 1);
    }
}

#[test]
fn scaffolded_scenes_load_via_load_scene_ron_and_have_valid_refs() {
    for template in StarterTemplate::ALL {
        let temp = TempDir::new(&format!("scene_refs_{}", template.id()));
        let project = scaffold_project(template, template.default_project_name(), temp.path())
            .expect("scaffold");
        let scene = load_scene_ron(&project.entry_scene_path).expect("load_scene_ron");
        assert!(scene.entity_count() >= 10, "scene too sparse for {template:?}");

        let primary_cams = scene
            .world
            .query::<&CameraComponent>()
            .iter()
            .filter(|c| c.is_primary)
            .count();
        assert_eq!(primary_cams, 1, "{template:?} should have 1 primary camera");

        for rhai in scene.world.query::<&RhaiScriptRef>().iter() {
            assert!(
                project.assets_dir.join(&rhai.path).is_file(),
                "{template:?} missing script ref {}",
                rhai.path
            );
        }
        for canvas in scene.world.query::<&UiCanvasComponent>().iter() {
            assert!(
                project.assets_dir.join(&canvas.asset_path).is_file(),
                "{template:?} missing UI ref {}",
                canvas.asset_path
            );
        }
        for bt in scene.world.query::<&BehaviorTreeRef>().iter() {
            assert!(
                project.assets_dir.join(&bt.path).is_file(),
                "{template:?} missing BT ref {}",
                bt.path
            );
        }
        for fsm in scene.world.query::<&FsmRef>().iter() {
            assert!(
                project.assets_dir.join(&fsm.path).is_file(),
                "{template:?} missing FSM ref {}",
                fsm.path
            );
        }
        for fx in scene.world.query::<&ParticleEmitterComponent>().iter() {
            assert!(
                project.assets_dir.join(&fx.asset_path).is_file(),
                "{template:?} missing FX ref {}",
                fx.asset_path
            );
        }
    }
}

#[test]
fn scaffolded_ui_documents_layout_cleanly_without_overlap_or_clipping() {
    for template in StarterTemplate::ALL {
        let temp = TempDir::new(&format!("ui_{}", template.id()));
        let project = scaffold_project(template, template.default_project_name(), temp.path())
            .expect("scaffold");
        let doc = UiDocument::load_ron(project.assets_dir.join("ui/hud.ui.ron"))
            .expect("load hud.ui.ron");
        assert_eq!(doc, build_template_ui_document(template));
        assert!(matches!(
            doc.scale_mode,
            UiScaleMode::ScaleWithScreenSize { .. }
        ));
        assert_layout_clean(&doc, 1280.0, 720.0, template);
        assert_layout_clean(&doc, 1920.0, 1080.0, template);
    }
}

#[test]
fn scaffolded_input_maps_round_trip_with_zero_conflicts() {
    let required: &[(StarterTemplate, &[&str])] = &[
        (
            StarterTemplate::FpsArena,
            &["Move", "Look", "Fire", "Aim", "Reload", "Jump", "Crouch"],
        ),
        (
            StarterTemplate::ThirdPersonAction,
            &["Move", "Attack", "Dodge", "LockOn", "Jump"],
        ),
        (
            StarterTemplate::Platformer2D,
            &["Move", "Jump", "Dash", "Interact"],
        ),
        (
            StarterTemplate::TopDownRpg,
            &["Move", "Interact", "CastSpell", "Inventory", "Map"],
        ),
    ];

    for &(template, actions) in required {
        let temp = TempDir::new(&format!("input_{}", template.id()));
        let project = scaffold_project(template, template.default_project_name(), temp.path())
            .expect("scaffold");
        let map = InputMap::load_ron(project.assets_dir.join("input/controls.input.ron"))
            .expect("load controls.input.ron");
        assert_eq!(map, build_template_input_map(template));
        let conflicts = map.find_conflicts();
        assert!(
            conflicts.is_empty(),
            "{template:?} input conflicts found: {conflicts:?}"
        );
        for action in actions {
            assert!(
                map.get_action(action).is_some(),
                "{template:?} missing input action {action}"
            );
        }
    }
}

#[test]
fn platformer_2d_is_orthographic_with_zero_3d_meshes() {
    let scene = build_template_scene(StarterTemplate::Platformer2D);
    let cam = scene
        .world
        .query::<&CameraComponent>()
        .iter()
        .find(|c| c.is_primary)
        .copied()
        .expect("primary camera");
    assert_eq!(cam.projection, CameraProjection::Orthographic { size: 13.0 });

    assert_eq!(
        scene.world.query::<&MeshRenderer>().iter().count(),
        0,
        "2D platformer must have zero 3D MeshRenderer entities"
    );
    assert_eq!(scene.world.query::<&Tilemap2D>().iter().count(), 1);
    assert!(scene.world.query::<&Light2D>().iter().count() >= 3);
    assert!(scene.world.query::<&Sprite2D>().iter().count() >= 10);

    let dynamic_bodies = scene
        .world
        .query::<(&RigidBody2DDesc, &Collider2DDesc)>()
        .iter()
        .filter(|(rb, _)| rb.body_type == BodyType::Dynamic)
        .count();
    assert!(dynamic_bodies >= 3, "expected hero + crates dynamic 2D bodies");

    let sensor_coins = scene
        .world
        .query::<&Collider2DDesc>()
        .iter()
        .filter(|col| col.is_sensor)
        .count();
    assert!(sensor_coins >= 5, "expected golden coin sensors");
    assert!(scene.world.query::<&RhaiScriptRef>().iter().count() >= 1);
}

#[test]
fn three_d_templates_use_perspective_camera_and_meshes() {
    for template in [
        StarterTemplate::FpsArena,
        StarterTemplate::ThirdPersonAction,
        StarterTemplate::TopDownRpg,
    ] {
        let scene = build_template_scene(template);
        let cam = scene
            .world
            .query::<&CameraComponent>()
            .iter()
            .find(|c| c.is_primary)
            .copied()
            .expect("primary camera");
        assert!(
            matches!(cam.projection, CameraProjection::Perspective { .. }),
            "{template:?} expected perspective camera, got {:?}",
            cam.projection
        );
        assert!(scene.world.query::<&MeshRenderer>().iter().count() >= 8);
        assert!(scene.world.query::<&LightComponent>().iter().count() >= 2);
        assert_eq!(scene.world.query::<&PostProcessVolume>().iter().count(), 1);
    }
}

#[test]
fn fps_arena_contains_drones_jump_pads_and_shared_codev_identities() {
    let scene = build_template_scene(StarterTemplate::FpsArena);
    let shared_drones = scene
        .world
        .query::<(&RhaiScriptRef, &NetworkIdentity)>()
        .iter()
        .filter(|(_, net)| net.authority == NetworkAuthority::SharedCoDev)
        .count();
    assert_eq!(shared_drones, 3);
    assert!(scene.find_by_name("BackCatwalk").is_some());
    assert!(scene.find_by_name("JumpPad_0").is_some());
    assert!(scene.find_by_name("JumpPad_1").is_some());
}

#[test]
fn third_person_action_contains_rigged_hero_vcam_sentinel_and_aura_fx() {
    let scene = build_template_scene(StarterTemplate::ThirdPersonAction);
    let skinned: Vec<_> = scene
        .world
        .query::<&SkinnedMesh>()
        .iter()
        .map(|s| s.skeleton_asset.clone())
        .collect();
    assert_eq!(skinned.len(), 2);
    assert!(skinned.iter().all(|s| s == BUILTIN_RIGGED_BIPED));
    assert_eq!(scene.world.query::<&VirtualCamera>().iter().count(), 1);
    assert_eq!(scene.world.query::<&BehaviorTreeRef>().iter().count(), 1);
    assert_eq!(scene.world.query::<&NavAgentComponent>().iter().count(), 1);
    assert_eq!(scene.world.query::<&NetworkIdentity>().iter().count(), 1);
    assert_eq!(
        scene
            .world
            .query::<&ParticleEmitterComponent>()
            .iter()
            .count(),
        1
    );
}

#[test]
fn top_down_rpg_contains_campfire_ruin_pillars_adventurer_guardians_and_treasure() {
    let scene = build_template_scene(StarterTemplate::TopDownRpg);
    for i in 0..6 {
        assert!(scene.find_by_name(&format!("RuinPillar_{i}")).is_some());
    }
    assert!(scene.find_by_name("CampfireEmbers").is_some());
    assert!(scene.find_by_name("CampfireLight").is_some());
    assert!(scene.find_by_name("TreasureChest").is_some());
    assert!(scene.find_by_name("RangerAdventurer").is_some());
    assert_eq!(scene.world.query::<&SkinnedMesh>().iter().count(), 3);
    assert_eq!(scene.world.query::<&FsmRef>().iter().count(), 2);
    assert_eq!(scene.world.query::<&BehaviorTreeRef>().iter().count(), 2);
    assert_eq!(scene.world.query::<&NetworkIdentity>().iter().count(), 2);
}

#[test]
fn template_scenes_have_deterministic_guids_and_serialized_bytes() {
    for template in StarterTemplate::ALL {
        let a = build_template_scene(template);
        let b = build_template_scene(template);
        let guids_a: Vec<EntityGuid> = SerializedScene::from_scene(&a)
            .entities
            .into_iter()
            .map(|e| e.guid)
            .collect();
        let guids_b: Vec<EntityGuid> = SerializedScene::from_scene(&b)
            .entities
            .into_iter()
            .map(|e| e.guid)
            .collect();
        assert_eq!(guids_a, guids_b, "non-deterministic GUIDs for {template:?}");
        let unique: HashSet<_> = guids_a.iter().copied().collect();
        assert_eq!(unique.len(), guids_a.len(), "duplicate GUID in {template:?}");
    }
}

#[test]
fn template_scripts_net_and_companion_assets_load_cleanly() {
    for template in StarterTemplate::ALL {
        let src = template_script_source(template);
        assert!(src.contains("fn on_start(ctx)"));
        assert!(src.contains("fn on_update(ctx, dt)"));

        let temp = TempDir::new(&format!("assets_{}", template.id()));
        let project = scaffold_project(template, template.default_project_name(), temp.path())
            .expect("scaffold");
        let net_cfg = NetSessionConfig::load_ron(project.assets_dir.join("net/session.net.ron"))
            .expect("load session.net.ron");
        assert_eq!(net_cfg, NetSessionConfig::preset_default_multiplayer());

        if template == StarterTemplate::ThirdPersonAction {
            let fx = FxSystemAsset::load_ron(project.assets_dir.join("fx/magic_aura.fx.ron"))
                .expect("load magic_aura.fx.ron");
            assert_eq!(fx, FxSystemAsset::preset_magic_aura());
            let bt = BehaviorTreeAsset::load_ron(project.assets_dir.join("ai/patrol_guard.bt.ron"))
                .expect("load patrol_guard.bt.ron");
            bt.validate().expect("valid BT");
        }
        if template == StarterTemplate::TopDownRpg {
            let fx = FxSystemAsset::load_ron(project.assets_dir.join("fx/ember_fountain.fx.ron"))
                .expect("load ember_fountain.fx.ron");
            assert_eq!(fx, FxSystemAsset::preset_ember_fountain());
            let bt = BehaviorTreeAsset::load_ron(project.assets_dir.join("ai/patrol_guard.bt.ron"))
                .expect("load patrol_guard.bt.ron");
            bt.validate().expect("valid BT");
            let fsm = FsmAsset::load_ron(project.assets_dir.join("ai/npc_guardian.fsm.ron"))
                .expect("load npc_guardian.fsm.ron");
            assert_eq!(fsm, FsmAsset::preset_npc_guardian());
        }
    }
}
