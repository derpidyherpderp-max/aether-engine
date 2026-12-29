//! Integration tests for Aether Hub registry, template creation, CLI parsing, and headless UI rendering.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use aether_hub::{
    exe_name, parse_args_from, run_screenshot_mode, spawn_engine_binary, CliArgs, EngineInstall,
    HubError, HubLaunchOptions, HubRegistry, HubSection, ProjectEntry,
};
use aether_templates::{ProjectManifest, StarterTemplate, ENGINE_VERSION};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "aether_hub_test_{tag}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn sample_registry(root: &Path) -> HubRegistry {
    HubRegistry {
        projects: vec![
            ProjectEntry {
                name: "Alpha Arena".to_string(),
                path: root.join("alpha"),
                entry_scene: "assets/scenes/main.aether.ron".to_string(),
                template: StarterTemplate::FpsArena,
                engine_version: ENGINE_VERSION.to_string(),
                pinned: false,
                last_opened_label: "2 hours ago".to_string(),
            },
            ProjectEntry {
                name: "Beta Courtyard".to_string(),
                path: root.join("beta"),
                entry_scene: "assets/scenes/main.aether.ron".to_string(),
                template: StarterTemplate::ThirdPersonAction,
                engine_version: ENGINE_VERSION.to_string(),
                pinned: true,
                last_opened_label: "Yesterday".to_string(),
            },
        ],
        installs: vec![EngineInstall {
            version: ENGINE_VERSION.to_string(),
            label: "Local Release".to_string(),
            root_dir: root.join("release"),
            editor_bin: root.join("release").join(exe_name("aether-editor")),
            runtime_bin: root.join("release").join(exe_name("aether-runtime")),
            is_default: true,
        }],
        default_projects_dir: root.join("projects"),
    }
}

#[test]
fn ron_registry_round_trip_and_corrupt_fallback() {
    let tmp = TempDir::new("roundtrip");
    let reg_path = tmp.path().join("nested").join("hub_registry.ron");
    let original = sample_registry(tmp.path());

    original.save(&reg_path).expect("save registry");
    assert!(reg_path.is_file());

    let loaded = HubRegistry::load_or_default(&reg_path);
    assert_eq!(loaded, original);

    // Corrupt RON gracefully falls back instead of panicking.
    fs::write(&reg_path, "{ not valid ron !!!").expect("write corrupt ron");
    let fallback = HubRegistry::load_or_default(&reg_path);
    assert!(!fallback.default_projects_dir.as_os_str().is_empty());
}

#[test]
fn discover_workspace_defaults_finds_showcases_and_prefers_release() {
    let tmp = TempDir::new("discover");
    let scenes = tmp.path().join("examples/showcase/assets/scenes");
    fs::create_dir_all(&scenes).expect("create showcase scenes dir");
    fs::write(scenes.join("demo_world.aether.ron"), "()").expect("write world scene");
    fs::write(scenes.join("demo_3d.aether.ron"), "()").expect("write 3d scene");

    // Without target/release or target/debug, installs stay empty.
    let reg_none = HubRegistry::discover_workspace_defaults(tmp.path());
    assert_eq!(reg_none.projects.len(), 2);
    assert_eq!(reg_none.projects[0].name, "Highland World Showcase");
    assert!(reg_none.projects[0].pinned);
    assert_eq!(reg_none.projects[1].name, "3D PBR Showcase");
    assert!(reg_none.installs.is_empty());

    // Debug binaries discovered when release is absent.
    let debug_dir = tmp.path().join("target/debug");
    fs::create_dir_all(&debug_dir).expect("create debug dir");
    fs::write(debug_dir.join(exe_name("aether-editor")), b"stub").expect("write debug editor");
    let reg_dbg = HubRegistry::discover_workspace_defaults(tmp.path());
    assert_eq!(reg_dbg.installs.len(), 1);
    assert_eq!(reg_dbg.installs[0].root_dir, debug_dir);
    assert!(reg_dbg.installs[0].is_default);
    assert_eq!(reg_dbg.installs[0].binaries_present(), (true, false));

    // Release binaries take priority over debug when present.
    let rel_dir = tmp.path().join("target/release");
    fs::create_dir_all(&rel_dir).expect("create release dir");
    fs::write(rel_dir.join(exe_name("aether-editor")), b"stub").expect("write rel editor");
    fs::write(rel_dir.join(exe_name("aether-runtime")), b"stub").expect("write rel runtime");
    let reg_rel = HubRegistry::discover_workspace_defaults(tmp.path());
    assert_eq!(reg_rel.installs.len(), 1);
    assert_eq!(reg_rel.installs[0].root_dir, rel_dir);
    assert_eq!(reg_rel.installs[0].binaries_present(), (true, true));
}

#[test]
fn discover_workspace_defaults_finds_packaged_root_binaries() {
    let tmp = TempDir::new("packaged");
    let root = tmp.path();
    let editor_name = exe_name("aether-editor");
    let runtime_name = exe_name("aether-runtime");

    // Packaged binaries inside bin/ are discovered as Bundled Release.
    let bin_dir = root.join("bin");
    fs::create_dir_all(&bin_dir).expect("create bin dir");
    fs::write(bin_dir.join(&editor_name), b"stub").expect("write bin editor");
    let reg_bin = HubRegistry::discover_workspace_defaults(root);
    assert_eq!(reg_bin.installs.len(), 1);
    assert_eq!(reg_bin.installs[0].root_dir, bin_dir);
    assert_eq!(reg_bin.installs[0].label, "Bundled Release");
    assert_eq!(reg_bin.installs[0].binaries_present(), (true, false));

    // Packaged binaries directly beside aether-hub take top priority over bin/ and target/.
    let rel_dir = root.join("target/release");
    fs::create_dir_all(&rel_dir).expect("create release dir");
    fs::write(rel_dir.join(&editor_name), b"stub").expect("write rel editor");
    fs::write(root.join(&editor_name), b"stub").expect("write root editor");
    fs::write(root.join(&runtime_name), b"stub").expect("write root runtime");
    let reg_root = HubRegistry::discover_workspace_defaults(root);
    assert_eq!(reg_root.installs.len(), 1);
    assert_eq!(reg_root.installs[0].root_dir, root);
    assert_eq!(reg_root.installs[0].label, "Bundled Release");
    assert_eq!(reg_root.installs[0].binaries_present(), (true, true));
}

#[test]
fn create_project_from_all_four_templates_prepends_entries() {
    let tmp = TempDir::new("templates");
    let mut reg = HubRegistry {
        projects: Vec::new(),
        installs: Vec::new(),
        default_projects_dir: tmp.path().to_path_buf(),
    };

    for template in StarterTemplate::ALL {
        let name = format!("kit-{}", template.id());
        let entry = reg
            .create_project_from_template(template, &name, tmp.path())
            .expect("scaffold project");

        assert_eq!(entry.name, name);
        assert_eq!(entry.template, template);
        assert_eq!(entry.engine_version, ENGINE_VERSION);
        assert_eq!(entry.entry_scene, "assets/scenes/main.aether.ron");
        assert_eq!(reg.projects[0], entry, "new project must be prepended");

        let manifest_path = entry.path.join("aether_project.ron");
        assert!(manifest_path.is_file());
        let manifest = ProjectManifest::load_ron(&manifest_path).expect("load manifest");
        assert_eq!(manifest.template, template);
        assert_eq!(manifest.name, name);
        assert!(entry.entry_scene_abs().is_file());
        assert!(entry
            .path
            .join("assets/scenes/main.aether.ron.meta")
            .is_file());
    }

    assert_eq!(reg.projects.len(), 4);
    assert_eq!(reg.projects[0].template, StarterTemplate::TopDownRpg);
    assert_eq!(reg.projects[3].template, StarterTemplate::FpsArena);
}

#[test]
fn create_project_rejects_invalid_names() {
    let tmp = TempDir::new("invalid_names");
    let mut reg = sample_registry(tmp.path());

    for bad in ["", "   ", ".", "..", "foo/bar", "foo\\bar", "bad\nname"] {
        let err = reg
            .create_project_from_template(StarterTemplate::FpsArena, bad, tmp.path())
            .expect_err("expected InvalidInput");
        assert!(matches!(err, HubError::InvalidInput(_)), "got {err:?}");
    }
}

#[test]
fn pin_ordering_and_case_insensitive_search_filtering() {
    let tmp = TempDir::new("filter");
    let mut reg = HubRegistry {
        projects: vec![
            ProjectEntry {
                name: "Orbit Arena".to_string(),
                path: tmp.path().join("orbit"),
                entry_scene: "assets/scenes/main.aether.ron".to_string(),
                template: StarterTemplate::FpsArena,
                engine_version: "1.0.0".to_string(),
                pinned: false,
                last_opened_label: "Today".to_string(),
            },
            ProjectEntry {
                name: "Meadow Platform".to_string(),
                path: tmp.path().join("meadow"),
                entry_scene: "assets/scenes/main.aether.ron".to_string(),
                template: StarterTemplate::Platformer2D,
                engine_version: "1.0.0".to_string(),
                pinned: true,
                last_opened_label: "Today".to_string(),
            },
            ProjectEntry {
                name: "Ruins Quest".to_string(),
                path: tmp.path().join("ruins"),
                entry_scene: "assets/scenes/main.aether.ron".to_string(),
                template: StarterTemplate::TopDownRpg,
                engine_version: "0.9.5".to_string(),
                pinned: false,
                last_opened_label: "Last week".to_string(),
            },
        ],
        installs: Vec::new(),
        default_projects_dir: tmp.path().to_path_buf(),
    };

    // Pinned entry appears first, preserving relative order among unpinned items.
    let all = reg.filtered_projects("");
    assert_eq!(all.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![1, 0, 2]);

    // Pin index 2 -> pinned order [1, 2], unpinned [0].
    assert!(reg.toggle_pin(2).expect("pin ruins"));
    let updated = reg.filtered_projects("");
    assert_eq!(
        updated.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
        vec![1, 2, 0]
    );

    // Unpin index 1 -> pinned [2], unpinned [0, 1].
    assert!(!reg.toggle_pin(1).expect("unpin meadow"));
    let unpinned = reg.filtered_projects("");
    assert_eq!(
        unpinned.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
        vec![2, 0, 1]
    );

    // Case-insensitive queries match name, template CLI id, template title, and version.
    assert_eq!(reg.filtered_projects("PLATFORMER-2D").len(), 1);
    assert_eq!(reg.filtered_projects("ORBIT")[0].1.name, "Orbit Arena");
    assert_eq!(reg.filtered_projects("0.9.5")[0].1.name, "Ruins Quest");
    assert!(reg.filtered_projects("nonexistent-xyz").is_empty());

    assert!(matches!(reg.toggle_pin(99), Err(HubError::NotFound(_))));
}

#[test]
fn remove_project_and_duplicate_add_handling() {
    let tmp = TempDir::new("remove");
    let mut reg = sample_registry(tmp.path());
    assert_eq!(reg.projects.len(), 2);

    // Adding duplicate (path, entry_scene) replaces and moves to front.
    let dup = reg.projects[1].clone();
    reg.add_project(dup);
    assert_eq!(reg.projects.len(), 2);
    assert_eq!(reg.projects[0].name, "Beta Courtyard");

    let removed = reg.remove_project(0).expect("remove first");
    assert_eq!(removed.name, "Beta Courtyard");
    assert_eq!(reg.projects.len(), 1);
    assert_eq!(reg.projects[0].name, "Alpha Arena");

    assert!(matches!(reg.remove_project(5), Err(HubError::NotFound(_))));
}

#[test]
fn default_install_switching_and_validation() {
    let tmp = TempDir::new("installs");
    let mut reg = HubRegistry {
        projects: Vec::new(),
        installs: Vec::new(),
        default_projects_dir: tmp.path().to_path_buf(),
    };
    assert!(reg.default_install().is_none());

    // First install automatically becomes default.
    let first = EngineInstall::from_root("1.0.0", "Stable", tmp.path().join("v1"), false);
    reg.add_install(first).expect("add first");
    assert!(reg.installs[0].is_default);
    assert_eq!(reg.default_install().unwrap().version, "1.0.0");

    // Adding second install with is_default=true flips the previous default off.
    let second = EngineInstall::from_root("1.1.0", "Nightly", tmp.path().join("v2"), true);
    reg.add_install(second).expect("add second");
    assert!(!reg.installs[0].is_default);
    assert!(reg.installs[1].is_default);
    assert_eq!(reg.default_install().unwrap().version, "1.1.0");

    // Explicit switch back to index 0.
    reg.set_default_install(0).expect("switch default");
    assert!(reg.installs[0].is_default);
    assert!(!reg.installs[1].is_default);

    // Validation rejects empty version/label and out-of-range index.
    let bad_ver = EngineInstall::from_root("  ", "Bad", tmp.path().join("v3"), false);
    assert!(matches!(
        reg.add_install(bad_ver),
        Err(HubError::InvalidInput(_))
    ));
    let bad_lbl = EngineInstall::from_root("2.0.0", "", tmp.path().join("v3"), false);
    assert!(matches!(
        reg.add_install(bad_lbl),
        Err(HubError::InvalidInput(_))
    ));
    assert!(matches!(
        reg.set_default_install(9),
        Err(HubError::NotFound(_))
    ));
}

#[test]
fn binaries_present_and_from_root_probing() {
    let tmp = TempDir::new("bins");
    let direct = tmp.path().join("direct");
    fs::create_dir_all(&direct).expect("create direct");

    let empty = EngineInstall::from_root("1.0.0", "Empty", direct.clone(), false);
    assert_eq!(empty.binaries_present(), (false, false));

    fs::write(direct.join(exe_name("aether-editor")), b"ed").expect("write editor");
    let ed_only = EngineInstall::from_root("1.0.0", "EditorOnly", direct.clone(), false);
    assert_eq!(ed_only.binaries_present(), (true, false));

    fs::write(direct.join(exe_name("aether-runtime")), b"rt").expect("write runtime");
    let both = EngineInstall::from_root("1.0.0", "Both", direct, false);
    assert_eq!(both.binaries_present(), (true, true));

    // Probing a workspace root finds target/release binaries automatically.
    let ws = tmp.path().join("ws");
    let ws_rel = ws.join("target/release");
    fs::create_dir_all(&ws_rel).expect("create ws release");
    fs::write(ws_rel.join(exe_name("aether-runtime")), b"rt").expect("write ws runtime");
    let probed = EngineInstall::from_root("1.0.0", "WS", ws, false);
    assert_eq!(probed.runtime_bin, ws_rel.join(exe_name("aether-runtime")));
    assert_eq!(probed.binaries_present(), (false, true));
}

#[test]
fn spawn_engine_binary_reports_missing_paths() {
    let tmp = TempDir::new("spawn");
    let missing_bin = tmp.path().join("no-such-binary");
    let scene = tmp.path().join("main.aether.ron");
    fs::write(&scene, "()").expect("write scene");

    let err_bin = spawn_engine_binary(&missing_bin, &scene).expect_err("missing bin");
    assert!(matches!(err_bin, HubError::NotFound(_)));

    let dummy_bin = tmp.path().join("dummy");
    fs::write(&dummy_bin, b"not exec").expect("write dummy");
    let missing_scene = tmp.path().join("missing.aether.ron");
    let err_scene = spawn_engine_binary(&dummy_bin, &missing_scene).expect_err("missing scene");
    assert!(matches!(err_scene, HubError::NotFound(_)));
}

#[test]
fn cli_parsing_and_hub_section_names() {
    assert_eq!(parse_args_from::<[&str; 0], _>([]).unwrap(), CliArgs::default());

    let parsed = parse_args_from([
        "--section",
        "templates",
        "--width",
        "1440",
        "--height",
        "900",
        "--screenshot-after-frames",
        "4",
        "out/hub.png",
        "--registry",
        "custom/hub.ron",
    ])
    .expect("parse full cli");
    assert_eq!(parsed.section, HubSection::Templates);
    assert_eq!(parsed.width, 1440);
    assert_eq!(parsed.height, 900);
    assert_eq!(parsed.screenshot, Some((4, PathBuf::from("out/hub.png"))));
    assert_eq!(parsed.registry_path, Some(PathBuf::from("custom/hub.ron")));
    assert!(!parsed.show_help);

    assert!(parse_args_from(["--help"]).expect("help").show_help);
    assert_eq!(
        HubSection::from_cli_name("starter-kits"),
        Some(HubSection::Templates)
    );
    assert_eq!(
        HubSection::from_cli_name("INSTALLS"),
        Some(HubSection::Installs)
    );
    assert_eq!(
        HubSection::from_cli_name("projects"),
        Some(HubSection::Projects)
    );
    assert_eq!(HubSection::from_cli_name("unknown"), None);

    assert!(parse_args_from(["--section", "bogus"]).is_err());
    assert!(parse_args_from(["--width", "0"]).is_err());
    assert!(parse_args_from(["--height", "abc"]).is_err());
    assert!(parse_args_from(["--screenshot-after-frames", "2"]).is_err());
    assert!(parse_args_from(["--unknown-flag"]).is_err());
}

#[test]
fn entry_scene_abs_handles_relative_and_absolute_paths() {
    let tmp = TempDir::new("abs_scene");
    let rel_entry = ProjectEntry {
        name: "Rel".to_string(),
        path: tmp.path().to_path_buf(),
        entry_scene: "assets/scenes/main.aether.ron".to_string(),
        template: StarterTemplate::FpsArena,
        engine_version: ENGINE_VERSION.to_string(),
        pinned: false,
        last_opened_label: "Now".to_string(),
    };
    assert_eq!(
        rel_entry.entry_scene_abs(),
        tmp.path().join("assets/scenes/main.aether.ron")
    );

    let abs_scene = tmp.path().join("override/custom.aether.ron");
    let abs_entry = ProjectEntry {
        entry_scene: abs_scene.to_string_lossy().into_owned(),
        ..rel_entry
    };
    assert_eq!(abs_entry.entry_scene_abs(), abs_scene);
}

#[test]
fn headless_screenshots_render_all_three_hub_sections() {
    let tmp = TempDir::new("screenshots");
    let reg_path = tmp.path().join("hub_registry.ron");
    let mut reg = sample_registry(tmp.path());
    reg.installs.push(EngineInstall::from_root(
        "0.9.5",
        "Archive Build",
        tmp.path().join("archive"),
        false,
    ));
    fs::create_dir_all(&reg.installs[0].root_dir).expect("create release dir");
    fs::write(&reg.installs[0].editor_bin, b"stub").expect("write editor stub");
    fs::write(&reg.installs[0].runtime_bin, b"stub").expect("write runtime stub");
    reg.save(&reg_path).expect("save screenshot registry");

    for (section, tag) in [
        (HubSection::Projects, "projects"),
        (HubSection::Templates, "templates"),
        (HubSection::Installs, "installs"),
    ] {
        let out = tmp.path().join(format!("hub_{tag}.png"));
        run_screenshot_mode(
            HubLaunchOptions {
                section,
                width: 1280,
                height: 800,
                registry_path: reg_path.clone(),
            },
            3,
            &out,
        )
        .expect("offscreen hub screenshot failed");

        let bytes = fs::read(&out).expect("read screenshot png");
        assert!(bytes.starts_with(&[137, 80, 78, 71]), "expected PNG header");
        let img = image::load_from_memory(&bytes)
            .expect("decode screenshot png")
            .to_rgba8();
        assert_eq!(img.dimensions(), (1280, 800));

        let mut dark_pixels = 0usize;
        let mut bright_pixels = 0usize;
        for px in img.pixels() {
            let luma = (px[0] as u32 + px[1] as u32 + px[2] as u32) / 3;
            if luma < 60 {
                dark_pixels += 1;
            } else if luma > 110 {
                bright_pixels += 1;
            }
        }
        assert!(
            dark_pixels > 500_000,
            "section {tag}: expected dark-slate UI background, got {dark_pixels}"
        );
        assert!(
            bright_pixels > 2_000,
            "section {tag}: expected crisp bright text/accent highlights, got {bright_pixels}"
        );
    }
}
