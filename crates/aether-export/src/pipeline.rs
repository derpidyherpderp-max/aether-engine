use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use aether_assets::AssetKind;
use aether_pak::{PakArchive, PakBuilder};
use tracing::{info, warn};

use crate::config::{ExportConfig, ExportProfile, ExportReport, ExportTarget, LaunchManifest};
use crate::error::ExportError;
use crate::templates;

const PAK_FILENAME: &str = "game.aetherpak";
const MANIFEST_FILENAME: &str = "aether_launch.ron";

/// Orchestrates validation, `.aetherpak` packing, verification, and platform staging.
pub struct ExportPipeline;

impl ExportPipeline {
    /// Exports `config.assets_dir` into a platform-specific bundle under `config.output_dir`.
    pub fn export(config: &ExportConfig) -> Result<ExportReport, ExportError> {
        let started = Instant::now();
        let mut warnings = Vec::new();
        let mut generated_files = Vec::new();

        // 1. Validate configuration and classify entry scene using `aether-assets`.
        if config.app_name.trim().is_empty() {
            return Err(ExportError::Validation(
                "app_name must not be empty".to_string(),
            ));
        }
        if config.entry_scene.trim().is_empty() {
            return Err(ExportError::Validation(
                "entry_scene must not be empty".to_string(),
            ));
        }
        if config.window_width == 0 || config.window_height == 0 {
            return Err(ExportError::Validation(format!(
                "window dimensions must be > 0 (got {}x{})",
                config.window_width, config.window_height
            )));
        }

        let normalized_scene = normalize_entry_scene(&config.entry_scene)?;
        if !config.assets_dir.is_dir() {
            return Err(ExportError::MissingAssetsDir(config.assets_dir.clone()));
        }

        let entry_scene_path = config.assets_dir.join(&normalized_scene);
        if !entry_scene_path.is_file() {
            return Err(ExportError::MissingEntryScene(entry_scene_path));
        }

        let scene_kind = AssetKind::from_path(&entry_scene_path);
        if scene_kind != AssetKind::Scene {
            let msg = format!(
                "entry_scene '{normalized_scene}' classified as {scene_kind:?} instead of AssetKind::Scene"
            );
            warn!("{msg}");
            warnings.push(msg);
        }

        // 2. Resolve layout, pack assets_dir into game.aetherpak, and verify every entry.
        fs::create_dir_all(&config.output_dir)?;
        let slug = config.app_slug();

        let (pak_path, manifest_path, mac_bundle_dirs) = match config.target {
            ExportTarget::MacOsArm64 | ExportTarget::MacOsX64 => {
                let bundle_name = sanitize_bundle_name(&config.app_name, &slug);
                let app_dir = config.output_dir.join(format!("{bundle_name}.app"));
                let contents_dir = app_dir.join("Contents");
                let macos_dir = contents_dir.join("MacOS");
                let resources_dir = contents_dir.join("Resources");
                fs::create_dir_all(&macos_dir)?;
                fs::create_dir_all(&resources_dir)?;
                (
                    resources_dir.join(PAK_FILENAME),
                    resources_dir.join(MANIFEST_FILENAME),
                    Some((contents_dir, macos_dir)),
                )
            }
            ExportTarget::LinuxX64
            | ExportTarget::WindowsX64
            | ExportTarget::WebAssemblyWebGpu => (
                config.output_dir.join(PAK_FILENAME),
                config.output_dir.join(MANIFEST_FILENAME),
                None,
            ),
        };

        let mut builder = PakBuilder::new();
        builder.add_directory(&config.assets_dir, config.compression.to_method())?;
        let pak_stats = builder.write_to_file(&pak_path)?;

        let archive = PakArchive::open(&pak_path)?;
        let verify_report = archive.verify_all()?;
        if !verify_report.ok {
            return Err(ExportError::Validation(format!(
                "packed archive verification failed: {}",
                verify_report.errors.join("; ")
            )));
        }
        if !archive.contains(&normalized_scene) {
            return Err(ExportError::Validation(format!(
                "entry scene '{normalized_scene}' was excluded from {PAK_FILENAME} (check hidden directories or .meta suffix)"
            )));
        }
        generated_files.push(relative_display(&config.output_dir, &pak_path));

        // 3. Write aether_launch.ron.
        let manifest = LaunchManifest {
            app_name: config.app_name.clone(),
            app_id: config.app_id.clone(),
            version: config.version.clone(),
            target_triple: config.target.triple().to_string(),
            entry_scene: normalized_scene.clone(),
            pak_filename: PAK_FILENAME.to_string(),
            pak_entry_count: pak_stats.entry_count,
            pak_size_bytes: pak_stats.archive_size_bytes,
            window_width: config.window_width,
            window_height: config.window_height,
            fullscreen: config.fullscreen,
        };
        let manifest_ron = ron::ser::to_string_pretty(&manifest, ron::ser::PrettyConfig::default())
            .map_err(|e| {
                ExportError::Serialization(format!("failed to serialize LaunchManifest: {e}"))
            })?;
        write_text_file(&manifest_path, &manifest_ron, false)?;
        generated_files.push(relative_display(&config.output_dir, &manifest_path));

        // 4. Generate platform deliverables and optionally bundle a prebuilt runtime binary.
        let mut binary_bundled = false;
        match config.target {
            ExportTarget::LinuxX64 => {
                let run_sh_path = config.output_dir.join("run.sh");
                write_text_file(
                    &run_sh_path,
                    &templates::linux_run_sh(config, &slug, &normalized_scene),
                    true,
                )?;
                generated_files.push(relative_display(&config.output_dir, &run_sh_path));

                let desktop_path = config.output_dir.join(format!("{slug}.desktop"));
                write_text_file(
                    &desktop_path,
                    &templates::linux_desktop_entry(config, &slug),
                    false,
                )?;
                generated_files.push(relative_display(&config.output_dir, &desktop_path));

                if config.compile_binary {
                    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
                        match find_prebuilt_runtime(config.profile, "aether-runtime") {
                            Some((src, used_profile)) => {
                                let dest = config.output_dir.join(&slug);
                                fs::copy(&src, &dest)?;
                                set_executable(&dest)?;
                                binary_bundled = true;
                                generated_files.push(relative_display(&config.output_dir, &dest));
                                if used_profile != config.profile {
                                    warnings.push(format!(
                                        "bundled {} runtime binary ({}) because {} binary was not built yet",
                                        used_profile.label(),
                                        src.display(),
                                        config.profile.label()
                                    ));
                                }
                            }
                            None => {
                                warnings.push(
                                    "aether-runtime binary not found in target/release or target/debug; build it to bundle the native executable".to_string(),
                                );
                            }
                        }
                    } else {
                        warnings.push(
                            "skipping Linux x86_64 binary bundling on non-Linux-x64 host".to_string(),
                        );
                    }
                }
            }
            ExportTarget::WindowsX64 => {
                let bat_path = config.output_dir.join("launch.bat");
                write_text_file(
                    &bat_path,
                    &templates::windows_launch_bat(config, &slug, &normalized_scene),
                    false,
                )?;
                generated_files.push(relative_display(&config.output_dir, &bat_path));

                let manifest_xml_path = config.output_dir.join(format!("{slug}.exe.manifest"));
                write_text_file(
                    &manifest_xml_path,
                    &templates::windows_exe_manifest(config),
                    false,
                )?;
                generated_files.push(relative_display(&config.output_dir, &manifest_xml_path));

                let ps1_path = config.output_dir.join("build-windows.ps1");
                write_text_file(
                    &ps1_path,
                    &templates::windows_build_ps1(config, &slug),
                    false,
                )?;
                generated_files.push(relative_display(&config.output_dir, &ps1_path));

                if config.compile_binary {
                    if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
                        match find_prebuilt_runtime(config.profile, "aether-runtime.exe") {
                            Some((src, used_profile)) => {
                                let dest = config
                                    .output_dir
                                    .join(ExportTarget::WindowsX64.executable_name(&slug));
                                fs::copy(&src, &dest)?;
                                binary_bundled = true;
                                generated_files.push(relative_display(&config.output_dir, &dest));
                                if used_profile != config.profile {
                                    warnings.push(format!(
                                        "bundled {} runtime binary ({}) because {} binary was not built yet",
                                        used_profile.label(),
                                        src.display(),
                                        config.profile.label()
                                    ));
                                }
                            }
                            None => {
                                warnings.push(
                                    "aether-runtime.exe not found; run build-windows.ps1 or cargo build -p aether-runtime".to_string(),
                                );
                            }
                        }
                    } else {
                        warnings.push(
                            "staged Windows deliverables without executable; run build-windows.ps1 on Windows or use cargo-xwin".to_string(),
                        );
                    }
                }
            }
            ExportTarget::MacOsArm64 | ExportTarget::MacOsX64 => {
                let (contents_dir, macos_dir) =
                    mac_bundle_dirs.expect("macOS bundle directories initialized");

                let plist_path = contents_dir.join("Info.plist");
                write_text_file(
                    &plist_path,
                    &templates::macos_info_plist(config, config.target, &normalized_scene),
                    false,
                )?;
                generated_files.push(relative_display(&config.output_dir, &plist_path));

                let launch_path = macos_dir.join("launch.command");
                write_text_file(
                    &launch_path,
                    &templates::macos_launch_command(config, &slug, &normalized_scene),
                    true,
                )?;
                generated_files.push(relative_display(&config.output_dir, &launch_path));

                if config.compile_binary {
                    let is_matching_host = config.target == ExportTarget::host_native();
                    if is_matching_host {
                        match find_prebuilt_runtime(config.profile, "aether-runtime") {
                            Some((src, _)) => {
                                let dest = macos_dir.join(&slug);
                                fs::copy(&src, &dest)?;
                                set_executable(&dest)?;
                                binary_bundled = true;
                                generated_files.push(relative_display(&config.output_dir, &dest));
                            }
                            None => {
                                warnings.push(
                                    "aether-runtime binary not found in target/release or target/debug; macOS app bundle staged without executable".to_string(),
                                );
                            }
                        }
                    } else {
                        warnings.push(format!(
                            "staged {} app bundle without executable on {} host",
                            config.target.display_name(),
                            ExportTarget::host_native().display_name()
                        ));
                    }
                }
            }
            ExportTarget::WebAssemblyWebGpu => {
                let index_path = config.output_dir.join("index.html");
                write_text_file(
                    &index_path,
                    &templates::web_index_html(
                        config,
                        &slug,
                        &normalized_scene,
                        pak_stats.entry_count,
                        pak_stats.archive_size_bytes,
                    ),
                    false,
                )?;
                generated_files.push(relative_display(&config.output_dir, &index_path));

                let loader_path = config.output_dir.join("aether_webgpu_loader.js");
                write_text_file(&loader_path, &templates::web_loader_js(), false)?;
                generated_files.push(relative_display(&config.output_dir, &loader_path));

                let webmanifest_path = config.output_dir.join("manifest.webmanifest");
                write_text_file(
                    &webmanifest_path,
                    &templates::web_manifest_json(config, &slug),
                    false,
                )?;
                generated_files.push(relative_display(&config.output_dir, &webmanifest_path));

                let build_sh_path = config.output_dir.join("build-wasm.sh");
                write_text_file(
                    &build_sh_path,
                    &templates::web_build_sh(config, &slug),
                    true,
                )?;
                generated_files.push(relative_display(&config.output_dir, &build_sh_path));

                let serve_sh_path = config.output_dir.join("serve.sh");
                write_text_file(&serve_sh_path, &templates::web_serve_sh(), true)?;
                generated_files.push(relative_display(&config.output_dir, &serve_sh_path));

                if config.compile_binary {
                    warnings.push(
                        "staged WebGPU bundle without compiling WASM; run ./build-wasm.sh to produce pkg/*.wasm".to_string(),
                    );
                }
            }
        }

        let duration_ms = started.elapsed().as_secs_f32() * 1000.0;
        info!(
            target = config.target.short_id(),
            entries = pak_stats.entry_count,
            pak_bytes = pak_stats.archive_size_bytes,
            binary_bundled,
            duration_ms,
            "export completed"
        );

        Ok(ExportReport {
            target: config.target,
            output_dir: config.output_dir.clone(),
            pak_path,
            pak_stats,
            verify_report,
            generated_files,
            binary_bundled,
            warnings,
            duration_ms,
        })
    }
}

fn normalize_entry_scene(raw: &str) -> Result<String, ExportError> {
    if raw.contains('\0') {
        return Err(ExportError::Validation(
            "entry_scene must not contain NUL bytes".to_string(),
        ));
    }
    let replaced = raw.trim().replace('\\', "/");
    let mut trimmed = replaced.as_str();
    while let Some(rest) = trimmed.strip_prefix("./") {
        trimmed = rest;
    }
    if trimmed.starts_with('/') {
        return Err(ExportError::Validation(format!(
            "entry_scene must be relative to assets_dir: '{raw}'"
        )));
    }
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(ExportError::Validation(format!(
            "entry_scene must not contain a drive prefix: '{raw}'"
        )));
    }

    let mut parts = Vec::new();
    for segment in trimmed.split('/') {
        match segment {
            "" | "." => continue,
            ".." => {
                return Err(ExportError::Validation(format!(
                    "entry_scene must not traverse parent directories: '{raw}'"
                )));
            }
            seg => parts.push(seg),
        }
    }
    if parts.is_empty() {
        return Err(ExportError::Validation(
            "entry_scene resolves to an empty path".to_string(),
        ));
    }
    Ok(parts.join("/"))
}

fn sanitize_bundle_name(app_name: &str, fallback_slug: &str) -> String {
    let cleaned: String = app_name
        .trim()
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '\0' => '-',
            _ => c,
        })
        .collect();
    let trimmed = cleaned.trim().trim_matches('.');
    if trimmed.is_empty() {
        fallback_slug.to_string()
    } else {
        trimmed.to_string()
    }
}

fn write_text_file(path: &Path, content: &str, executable: bool) -> Result<(), ExportError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, content)?;
    if executable {
        set_executable(path)?;
    }
    Ok(())
}

fn set_executable(path: &Path) -> Result<(), ExportError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = fs::Permissions::from_mode(0o755);
        fs::set_permissions(path, perms)?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

fn relative_display(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn find_prebuilt_runtime(
    preferred: ExportProfile,
    bin_name: &str,
) -> Option<(PathBuf, ExportProfile)> {
    let alternate = match preferred {
        ExportProfile::Release => ExportProfile::Debug,
        ExportProfile::Debug => ExportProfile::Release,
    };

    let mut roots = Vec::new();
    if let Some(target_dir) = env::var_os("CARGO_TARGET_DIR") {
        roots.push(PathBuf::from(target_dir));
    }
    roots.push(PathBuf::from("target"));

    for profile in [preferred, alternate] {
        for root in &roots {
            let candidate = root.join(profile.target_subdir()).join(bin_name);
            if candidate.is_file() {
                return Some((candidate, profile));
            }
        }
    }
    None
}
