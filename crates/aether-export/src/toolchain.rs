use std::env;
use std::path::Path;
use std::process::Command;

use crate::config::ExportTarget;

/// Host toolchain availability report for a given [`ExportTarget`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolchainReadiness {
    Ready {
        detail: String,
    },
    MissingRustupTarget {
        target_triple: String,
        install_cmd: String,
    },
    CrossLinkerNeeded {
        target_triple: String,
        notes: String,
    },
}

/// Probes whether the current host can compile binaries for `target`.
///
/// Inspects `rustup target list --installed` cleanly without failing or panicking
/// if `rustup` is unavailable on the host.
pub fn probe_target_toolchain(target: ExportTarget) -> ToolchainReadiness {
    let triple = target.triple();
    let is_host = target == ExportTarget::host_native();

    let installed_targets = match Command::new("rustup")
        .args(["target", "list", "--installed"])
        .output()
    {
        Ok(output) if output.status.success() => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            Some(
                stdout
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(str::to_string)
                    .collect::<Vec<_>>(),
            )
        }
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            if is_host {
                return ToolchainReadiness::Ready {
                    detail: format!(
                        "Host target {triple} (rustup returned status {}: {})",
                        output.status,
                        stderr.trim()
                    ),
                };
            }
            return ToolchainReadiness::MissingRustupTarget {
                target_triple: triple.to_string(),
                install_cmd: format!("rustup target add {triple}"),
            };
        }
        Err(_) => {
            if is_host {
                return ToolchainReadiness::Ready {
                    detail: format!("Host native target {triple} (rustup not found on PATH)"),
                };
            }
            return ToolchainReadiness::MissingRustupTarget {
                target_triple: triple.to_string(),
                install_cmd: format!("rustup target add {triple}"),
            };
        }
    };

    let targets = installed_targets.unwrap_or_default();
    if !targets.iter().any(|t| t == triple) {
        return ToolchainReadiness::MissingRustupTarget {
            target_triple: triple.to_string(),
            install_cmd: format!("rustup target add {triple}"),
        };
    }

    if is_host {
        return ToolchainReadiness::Ready {
            detail: format!("Host target {triple} is installed"),
        };
    }

    match target {
        ExportTarget::WebAssemblyWebGpu => {
            let detail = if command_exists("wasm-bindgen") {
                format!("{triple} and wasm-bindgen are installed")
            } else {
                format!("{triple} is installed (install wasm-bindgen-cli to generate JS glue)")
            };
            ToolchainReadiness::Ready { detail }
        }
        ExportTarget::WindowsX64 => {
            if let Some(tool) = find_first_command(&["cargo-xwin", "x86_64-w64-mingw32-gcc", "lld-link"]) {
                ToolchainReadiness::Ready {
                    detail: format!("{triple} installed with cross tool '{tool}'"),
                }
            } else {
                ToolchainReadiness::CrossLinkerNeeded {
                    target_triple: triple.to_string(),
                    notes: "Install cargo-xwin, lld-link, or mingw-w64, or run build-windows.ps1 on a Windows host.".to_string(),
                }
            }
        }
        ExportTarget::MacOsArm64 | ExportTarget::MacOsX64 => {
            let linker = if matches!(target, ExportTarget::MacOsArm64) {
                "oa64-clang"
            } else {
                "o64-clang"
            };
            if let Some(tool) = find_first_command(&[linker, "xcrun"]) {
                ToolchainReadiness::Ready {
                    detail: format!("{triple} installed with linker '{tool}'"),
                }
            } else {
                ToolchainReadiness::CrossLinkerNeeded {
                    target_triple: triple.to_string(),
                    notes: "macOS targets require Xcode command-line tools on macOS or an osxcross SDK/linker.".to_string(),
                }
            }
        }
        ExportTarget::LinuxX64 => {
            if let Some(tool) = find_first_command(&["x86_64-linux-gnu-gcc", "cargo-zigbuild", "zig"]) {
                ToolchainReadiness::Ready {
                    detail: format!("{triple} installed with cross tool '{tool}'"),
                }
            } else {
                ToolchainReadiness::CrossLinkerNeeded {
                    target_triple: triple.to_string(),
                    notes: "Install x86_64-linux-gnu-gcc or cargo-zigbuild to cross-link Linux x86_64 binaries.".to_string(),
                }
            }
        }
    }
}

fn find_first_command<'a>(candidates: &[&'a str]) -> Option<&'a str> {
    candidates.iter().copied().find(|cmd| command_exists(cmd))
}

fn command_exists(name: &str) -> bool {
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if is_executable(&candidate) {
            return true;
        }
        if cfg!(windows) {
            for ext in ["exe", "cmd", "bat"] {
                if is_executable(&dir.join(format!("{name}.{ext}"))) {
                    return true;
                }
            }
        }
    }
    false
}

fn is_executable(path: &Path) -> bool {
    let Ok(meta) = path.metadata() else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}
