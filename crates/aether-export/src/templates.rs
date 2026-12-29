use crate::config::{ExportConfig, ExportProfile, ExportTarget};

/// Escapes a string for safe inclusion inside single quotes in POSIX shell scripts.
pub(crate) fn shell_single_quote(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('\'');
    for ch in value.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

/// Escapes XML/HTML special characters.
fn escape_xml(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Escapes a string as a JSON double-quoted string literal (including quotes).
fn json_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Normalizes a semantic version string to four numeric segments required by Win32 manifests.
fn windows_quad_version(version: &str) -> String {
    let mut parts: Vec<u32> = version
        .split(['.', '-', '+'])
        .take(4)
        .filter_map(|p| p.parse::<u32>().ok())
        .collect();
    if parts.is_empty() {
        return "0.1.0.0".to_string();
    }
    while parts.len() < 4 {
        parts.push(0);
    }
    format!("{}.{}.{}.{}", parts[0], parts[1], parts[2], parts[3])
}

/// Generates a PowerShell single-quoted string literal.
fn ps_single_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "''"))
}

/// Generates a Windows batch value with `%` doubled and double-quotes stripped.
fn bat_safe_arg(value: &str) -> String {
    value.replace('%', "%%").replace('"', "")
}

/// Sanitizes an entry for Freedesktop `.desktop` single-line values.
fn desktop_value(value: &str) -> String {
    value.replace(['\n', '\r'], " ")
}

/// Generates the Linux `run.sh` launcher script.
pub(crate) fn linux_run_sh(config: &ExportConfig, slug: &str, entry_scene: &str) -> String {
    let quoted_scene = shell_single_quote(entry_scene);
    let quoted_slug = shell_single_quote(slug);
    let fullscreen_flag = if config.fullscreen { " --fullscreen" } else { "" };

    format!(
        r#"#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${{BASH_SOURCE[0]}}")" && pwd)"
PAK_PATH="$SCRIPT_DIR/game.aetherpak"

if [[ -x "$SCRIPT_DIR/{slug}" ]]; then
    RUNTIME_BIN="$SCRIPT_DIR/{slug}"
elif [[ -x "$SCRIPT_DIR/aether-runtime" ]]; then
    RUNTIME_BIN="$SCRIPT_DIR/aether-runtime"
elif command -v aether-runtime >/dev/null 2>&1; then
    RUNTIME_BIN="$(command -v aether-runtime)"
else
    echo "Error: runtime binary {quoted_slug} (or aether-runtime) not found." >&2
    echo "Build it with: cargo build --release -p aether-runtime" >&2
    exit 1
fi

exec "$RUNTIME_BIN" \
    --pak "$PAK_PATH" \
    --scene {quoted_scene} \
    --width {width} \
    --height {height}{fullscreen_flag} \
    "$@"
"#,
        width = config.window_width,
        height = config.window_height,
    )
}

/// Generates the Linux `<slug>.desktop` entry file.
pub(crate) fn linux_desktop_entry(config: &ExportConfig, _slug: &str) -> String {
    let name = desktop_value(&config.app_name);
    let version = desktop_value(&config.version);
    let app_id = desktop_value(&config.app_id);

    format!(
        r#"[Desktop Entry]
Type=Application
Version=1.0
Name={name}
Comment={name} (built with Aether Engine)
Exec=./run.sh
Terminal=false
Categories=Game;
StartupWMClass={app_id}
X-Aether-AppId={app_id}
X-Aether-Version={version}
"#
    )
}

/// Generates the Windows `launch.bat` launcher script.
pub(crate) fn windows_launch_bat(config: &ExportConfig, slug: &str, entry_scene: &str) -> String {
    let exe_name = ExportTarget::WindowsX64.executable_name(slug);
    let safe_scene = bat_safe_arg(entry_scene);
    let fullscreen_flag = if config.fullscreen { " --fullscreen" } else { "" };

    format!(
        "@echo off\r\n\
setlocal\r\n\
set \"SCRIPT_DIR=%~dp0\"\r\n\
set \"PAK_PATH=%SCRIPT_DIR%game.aetherpak\"\r\n\
if exist \"%SCRIPT_DIR%{exe_name}\" (\r\n\
    set \"RUNTIME_BIN=%SCRIPT_DIR%{exe_name}\"\r\n\
) else if exist \"%SCRIPT_DIR%aether-runtime.exe\" (\r\n\
    set \"RUNTIME_BIN=%SCRIPT_DIR%aether-runtime.exe\"\r\n\
) else (\r\n\
    where aether-runtime.exe >nul 2>&1\r\n\
    if errorlevel 1 (\r\n\
        echo Error: {exe_name} ^(or aether-runtime.exe^) not found. 1>&2\r\n\
        echo Run build-windows.ps1 on Windows to compile the runtime binary. 1>&2\r\n\
        exit /b 1\r\n\
    )\r\n\
    set \"RUNTIME_BIN=aether-runtime.exe\"\r\n\
)\r\n\
\"%RUNTIME_BIN%\" --pak \"%PAK_PATH%\" --scene \"{safe_scene}\" --width {width} --height {height}{fullscreen_flag} %*\r\n",
        width = config.window_width,
        height = config.window_height,
    )
}

/// Generates a Windows application manifest declaring PerMonitorV2 DPI awareness.
pub(crate) fn windows_exe_manifest(config: &ExportConfig) -> String {
    let identity_name = escape_xml(&config.app_id);
    let description = escape_xml(&config.app_name);
    let version = windows_quad_version(&config.version);

    format!(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <assemblyIdentity
      version="{version}"
      processorArchitecture="amd64"
      name="{identity_name}"
      type="win32" />
  <description>{description}</description>
  <dependency>
    <dependentAssembly>
      <assemblyIdentity
          type="win32"
          name="Microsoft.Windows.Common-Controls"
          version="6.0.0.0"
          processorArchitecture="amd64"
          publicKeyToken="6595b64144ccf1df"
          language="*" />
    </dependentAssembly>
  </dependency>
  <application xmlns="urn:schemas-microsoft-com:asm.v3">
    <windowsSettings>
      <dpiAware xmlns="http://schemas.microsoft.com/SMI/2005/WindowsSettings">true/pm</dpiAware>
      <dpiAwareness xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">PerMonitorV2</dpiAwareness>
      <activeCodePage xmlns="http://schemas.microsoft.com/SMI/2019/WindowsSettings">UTF-8</activeCodePage>
      <longPathAware xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">true</longPathAware>
    </windowsSettings>
  </application>
  <trustInfo xmlns="urn:schemas-microsoft-com:asm.v3">
    <security>
      <requestedPrivileges>
        <requestedExecutionLevel level="asInvoker" uiAccess="false" />
      </requestedPrivileges>
    </security>
  </trustInfo>
</assembly>
"#
    )
}

/// Generates the Windows `build-windows.ps1` build and staging script.
pub(crate) fn windows_build_ps1(config: &ExportConfig, slug: &str) -> String {
    let profile_subdir = config.profile.target_subdir();
    let release_flag = match config.profile {
        ExportProfile::Release => " --release",
        ExportProfile::Debug => "",
    };
    let exe_name = ExportTarget::WindowsX64.executable_name(slug);
    let quoted_exe = ps_single_quote(&exe_name);
    let quoted_app = ps_single_quote(&config.app_name);
    let triple = ExportTarget::WindowsX64.triple();

    format!(
        r#"# Build helper for {quoted_app} ({triple})
$ErrorActionPreference = 'Stop'

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$TargetTriple = '{triple}'

Write-Host "Ensuring Rust target $TargetTriple is installed..."
rustup target add $TargetTriple

Write-Host "Building aether-runtime ({profile_subdir})..."
cargo build -p aether-runtime --target $TargetTriple{release_flag}

$TargetRoot = if ($env:CARGO_TARGET_DIR) {{ $env:CARGO_TARGET_DIR }} else {{ 'target' }}
$BuiltExe = Join-Path $TargetRoot "$TargetTriple/{profile_subdir}/aether-runtime.exe"
if (-not (Test-Path $BuiltExe)) {{
    throw "Expected compiled runtime at $BuiltExe"
}}

$DestExe = Join-Path $ScriptDir {quoted_exe}
Copy-Item -Path $BuiltExe -Destination $DestExe -Force
Write-Host "Bundled Windows executable at $DestExe"
Write-Host "Launch with: .\launch.bat"
"#
    )
}

/// Generates the macOS `.app/Contents/Info.plist` property list XML.
pub(crate) fn macos_info_plist(
    config: &ExportConfig,
    target: ExportTarget,
    entry_scene: &str,
) -> String {
    let app_name = escape_xml(&config.app_name);
    let app_id = escape_xml(&config.app_id);
    let version = escape_xml(&config.version);
    let scene = escape_xml(entry_scene);
    let arch = match target {
        ExportTarget::MacOsArm64 => "arm64",
        _ => "x86_64",
    };
    let triple = escape_xml(target.triple());

    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleDisplayName</key>
  <string>{app_name}</string>
  <key>CFBundleName</key>
  <string>{app_name}</string>
  <key>CFBundleIdentifier</key>
  <string>{app_id}</string>
  <key>CFBundleVersion</key>
  <string>{version}</string>
  <key>CFBundleShortVersionString</key>
  <string>{version}</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleExecutable</key>
  <string>launch.command</string>
  <key>LSArchitecturePriority</key>
  <array>
    <string>{arch}</string>
  </array>
  <key>LSMinimumSystemVersion</key>
  <string>12.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>AetherTargetTriple</key>
  <string>{triple}</string>
  <key>AetherEntryScene</key>
  <string>{scene}</string>
</dict>
</plist>
"#
    )
}

/// Generates the macOS `.app/Contents/MacOS/launch.command` launcher script.
pub(crate) fn macos_launch_command(config: &ExportConfig, slug: &str, entry_scene: &str) -> String {
    let quoted_scene = shell_single_quote(entry_scene);
    let quoted_slug = shell_single_quote(slug);
    let fullscreen_flag = if config.fullscreen { " --fullscreen" } else { "" };

    format!(
        r#"#!/usr/bin/env bash
set -euo pipefail

MACOS_DIR="$(cd -- "$(dirname -- "${{BASH_SOURCE[0]}}")" && pwd)"
CONTENTS_DIR="$(cd -- "$MACOS_DIR/.." && pwd)"
RESOURCES_DIR="$CONTENTS_DIR/Resources"
PAK_PATH="$RESOURCES_DIR/game.aetherpak"

if [[ -x "$MACOS_DIR/{slug}" ]]; then
    RUNTIME_BIN="$MACOS_DIR/{slug}"
elif [[ -x "$MACOS_DIR/aether-runtime" ]]; then
    RUNTIME_BIN="$MACOS_DIR/aether-runtime"
elif command -v aether-runtime >/dev/null 2>&1; then
    RUNTIME_BIN="$(command -v aether-runtime)"
else
    echo "Error: runtime binary {quoted_slug} (or aether-runtime) not found in $MACOS_DIR or PATH." >&2
    exit 1
fi

exec "$RUNTIME_BIN" \
    --pak "$PAK_PATH" \
    --scene {quoted_scene} \
    --width {width} \
    --height {height}{fullscreen_flag} \
    "$@"
"#,
        width = config.window_width,
        height = config.window_height,
    )
}

/// Generates the WebGPU launcher `index.html` page (offline-friendly, no external CDN deps).
pub(crate) fn web_index_html(
    config: &ExportConfig,
    slug: &str,
    entry_scene: &str,
    pak_entry_count: usize,
    pak_size_bytes: u64,
) -> String {
    let title = escape_xml(&config.app_name);
    let version = escape_xml(&config.version);
    let scene_escaped = escape_xml(entry_scene);
    let inline_config = format!(
        r#"{{"appName":{name},"appId":{app_id},"slug":{slug_js},"version":{ver},"entryScene":{scene},"pakFilename":"game.aetherpak","expectedEntries":{pak_entry_count},"expectedPakBytes":{pak_size_bytes},"width":{w},"height":{h},"fullscreen":{fs}}}"#,
        name = json_string(&config.app_name),
        app_id = json_string(&config.app_id),
        slug_js = json_string(slug),
        ver = json_string(&config.version),
        scene = json_string(entry_scene),
        w = config.window_width,
        h = config.window_height,
        fs = config.fullscreen,
    );

    format!(
        r##"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="theme-color" content="#0b0f17" />
  <title>{title} — Aether WebGPU</title>
  <link rel="manifest" href="./manifest.webmanifest" />
  <style>
    :root {{
      color-scheme: dark;
      --bg: #070a11;
      --panel: rgba(15, 22, 36, 0.88);
      --border: rgba(114, 152, 220, 0.22);
      --text: #e6eefc;
      --muted: #8ea3c7;
      --accent: #4cc9f0;
      --ok: #34d399;
      --warn: #fbbf24;
      --err: #f87171;
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      height: 100%;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background:
        radial-gradient(circle at 20% 0%, rgba(76, 201, 240, 0.16), transparent 45%),
        radial-gradient(circle at 80% 100%, rgba(124, 92, 255, 0.14), transparent 50%),
        var(--bg);
      color: var(--text);
    }}
    .shell {{
      display: flex;
      flex-direction: column;
      min-height: 100vh;
      padding: 16px;
      gap: 12px;
      max-width: 1440px;
      margin: 0 auto;
    }}
    header {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 12px;
      padding: 12px 16px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      backdrop-filter: blur(10px);
    }}
    .brand {{
      display: flex;
      align-items: baseline;
      gap: 10px;
    }}
    .brand h1 {{
      margin: 0;
      font-size: 1.05rem;
      letter-spacing: 0.02em;
    }}
    .brand span {{
      color: var(--muted);
      font-size: 0.82rem;
    }}
    .badges {{
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .badge {{
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      background: rgba(255, 255, 255, 0.06);
      border: 1px solid var(--border);
      color: var(--muted);
    }}
    .badge.ok {{ color: var(--ok); border-color: rgba(52, 211, 153, 0.4); }}
    .badge.warn {{ color: var(--warn); border-color: rgba(251, 191, 36, 0.4); }}
    .badge.err {{ color: var(--err); border-color: rgba(248, 113, 113, 0.4); }}
    button {{
      cursor: pointer;
      padding: 6px 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: rgba(76, 201, 240, 0.14);
      color: var(--text);
      font-size: 0.8rem;
      font-weight: 600;
    }}
    button:hover {{ background: rgba(76, 201, 240, 0.24); }}
    .viewport-wrap {{
      position: relative;
      flex: 1;
      display: flex;
      align-items: center;
      justify-content: center;
      background: #04060b;
      border: 1px solid var(--border);
      border-radius: 14px;
      overflow: hidden;
      min-height: 360px;
    }}
    canvas#aether-canvas {{
      width: 100%;
      max-width: {w}px;
      aspect-ratio: {w} / {h};
      display: block;
      background: linear-gradient(180deg, #0b1322 0%, #060911 100%);
    }}
    .hud-fps {{
      position: absolute;
      top: 12px;
      left: 12px;
      padding: 6px 10px;
      border-radius: 8px;
      background: rgba(5, 8, 15, 0.78);
      border: 1px solid var(--border);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.76rem;
      color: var(--accent);
      pointer-events: none;
    }}
    .status-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 10px;
    }}
    .card {{
      padding: 12px 14px;
      border-radius: 10px;
      background: var(--panel);
      border: 1px solid var(--border);
    }}
    .card .label {{
      font-size: 0.72rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      margin-bottom: 4px;
    }}
    .card .value {{
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.86rem;
      word-break: break-word;
    }}
    pre#aether-log {{
      margin: 0;
      padding: 10px 14px;
      border-radius: 10px;
      background: rgba(4, 7, 13, 0.9);
      border: 1px solid var(--border);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.76rem;
      color: #b7c8e6;
      max-height: 150px;
      overflow: auto;
      white-space: pre-wrap;
    }}
  </style>
</head>
<body>
  <div class="shell">
    <header>
      <div class="brand">
        <h1>{title}</h1>
        <span>v{version} &middot; {scene_escaped}</span>
      </div>
      <div class="badges">
        <span id="gpu-badge" class="badge">WebGPU: probing&hellip;</span>
        <span id="pak-badge" class="badge">PAK: pending</span>
        <span id="wasm-badge" class="badge">WASM: pending</span>
        <button id="fullscreen-btn" type="button">Fullscreen</button>
      </div>
    </header>

    <main class="viewport-wrap">
      <canvas id="aether-canvas" width="{w}" height="{h}" aria-label="{title} WebGPU Viewport"></canvas>
      <div id="fps-hud" class="hud-fps">FPS: -- | Frame: -- ms</div>
    </main>

    <section class="status-grid" aria-label="Bundle Status">
      <div class="card">
        <div class="label">WebGPU Adapter</div>
        <div id="gpu-detail" class="value">Waiting for navigator.gpu&hellip;</div>
      </div>
      <div class="card">
        <div class="label">Asset Bundle (game.aetherpak)</div>
        <div id="pak-detail" class="value">Expected {pak_entry_count} entries ({pak_size_bytes} bytes)</div>
      </div>
      <div class="card">
        <div class="label">Runtime Module</div>
        <div id="wasm-detail" class="value">Awaiting WASM bootstrap</div>
      </div>
    </section>

    <pre id="aether-log" aria-live="polite">[Aether] Initializing WebGPU launcher...
</pre>
  </div>

  <script type="application/json" id="aether-config">{inline_config}</script>
  <script type="module" src="./aether_webgpu_loader.js"></script>
</body>
</html>
"##,
        w = config.window_width,
        h = config.window_height,
    )
}

/// Generates `aether_webgpu_loader.js` with WebGPU probing, exact 40-byte `AETHPAK\0` header
/// parsing matching `crates/aether-pak/src/format.rs`, and a WASM runtime bootstrap hook.
pub(crate) fn web_loader_js() -> String {
    r##"// Aether Engine WebGPU & .aetherpak Bootstrap Loader
// Header layout matches crates/aether-pak/src/format.rs (40 bytes, little-endian):
//   [0..8]   magic       = "AETHPAK\0"
//   [8..12]  version     = u32 LE (v1)
//   [12..16] flags       = u32 LE
//   [16..24] toc_offset  = u64 LE
//   [24..32] toc_len     = u64 LE
//   [32..36] entry_count = u32 LE
//   [36..40] toc_crc32   = u32 LE

export const PAK_MAGIC = "AETHPAK\0";
export const PAK_MAGIC_BYTES = new Uint8Array([0x41, 0x45, 0x54, 0x48, 0x50, 0x41, 0x4b, 0x00]);
export const PAK_VERSION = 1;
export const PAK_HEADER_SIZE = 40;

export function parseAetherPakHeader(buffer) {
  const bytes = buffer instanceof Uint8Array
    ? buffer
    : new Uint8Array(buffer);

  if (bytes.byteLength < PAK_HEADER_SIZE) {
    throw new Error(`Invalid .aetherpak: expected at least ${PAK_HEADER_SIZE} bytes, got ${bytes.byteLength}`);
  }

  for (let i = 0; i < PAK_MAGIC_BYTES.length; i += 1) {
    if (bytes[i] !== PAK_MAGIC_BYTES[i]) {
      throw new Error("Invalid .aetherpak magic bytes (expected AETHPAK\\0)");
    }
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = view.getUint32(8, true);
  if (version !== PAK_VERSION) {
    throw new Error(`Unsupported .aetherpak version ${version} (expected ${PAK_VERSION})`);
  }

  const flags = view.getUint32(12, true);
  const tocOffset = view.getBigUint64(16, true);
  const tocLen = view.getBigUint64(24, true);
  const entryCount = view.getUint32(32, true);
  const tocCrc32 = view.getUint32(36, true);

  if (tocOffset < BigInt(PAK_HEADER_SIZE)) {
    throw new Error(`Corrupt .aetherpak header: tocOffset ${tocOffset} overlaps 40-byte header`);
  }
  if (tocOffset + tocLen > BigInt(bytes.byteLength)) {
    throw new Error(`Corrupt .aetherpak header: TOC range [${tocOffset}, ${tocOffset + tocLen}) exceeds ${bytes.byteLength} bytes`);
  }

  return {
    magic: PAK_MAGIC,
    version,
    flags,
    tocOffset,
    tocLen,
    entryCount,
    tocCrc32,
  };
}

export async function probeWebGpu() {
  if (!("gpu" in navigator) || !navigator.gpu) {
    return {
      supported: false,
      reason: "navigator.gpu is unavailable in this browser or context (requires HTTPS or localhost).",
      adapter: null,
      device: null,
    };
  }

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    return {
      supported: false,
      reason: "No compatible WebGPU adapter was returned by the browser.",
      adapter: null,
      device: null,
    };
  }

  const device = await adapter.requestDevice();
  const info = adapter.info || null;
  const label = info
    ? [info.vendor, info.architecture, info.device].filter(Boolean).join(" / ") || "WebGPU Adapter"
    : "WebGPU Adapter";

  return {
    supported: true,
    label,
    limits: {
      maxTextureDimension2D: device.limits.maxTextureDimension2D,
      maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    },
    features: Array.from(device.features),
    adapter,
    device,
  };
}

export async function loadPakBundle(url = "./game.aetherpak") {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch ${url}: HTTP ${response.status}`);
  }
  const buffer = await response.arrayBuffer();
  const header = parseAetherPakHeader(buffer);
  return { buffer, header, byteLength: buffer.byteLength };
}

export async function bootstrapWasmRuntime({ canvas, gpu, pak, config, log }) {
  const modulePath = `./pkg/${config.slug}.js`;
  try {
    const wasmModule = await import(modulePath);
    if (typeof wasmModule.default === "function") {
      await wasmModule.default();
    }
    if (typeof wasmModule.start_aether_runtime === "function") {
      await wasmModule.start_aether_runtime(canvas, new Uint8Array(pak.buffer), config);
      return { started: true, mode: "wasm-module", path: modulePath };
    }
    log(`Loaded ${modulePath}; awaiting exported start_aether_runtime(canvas, pakBytes, config).`);
    return { started: false, mode: "wasm-no-entry", path: modulePath };
  } catch (_err) {
    return {
      started: false,
      mode: "awaiting-build",
      path: modulePath,
    };
  }
}

function readEmbeddedConfig() {
  const el = document.getElementById("aether-config");
  if (!el || !el.textContent) {
    return {
      appName: "Aether App",
      slug: "aether-app",
      entryScene: "scenes/showcase.aether.ron",
      pakFilename: "game.aetherpak",
      width: 1280,
      height: 720,
      fullscreen: false,
    };
  }
  return JSON.parse(el.textContent);
}

function setBadge(id, text, cls) {
  const el = document.getElementById(id);
  if (!el) return;
  el.textContent = text;
  el.className = cls ? `badge ${cls}` : "badge";
}

function setText(id, text) {
  const el = document.getElementById(id);
  if (el) el.textContent = text;
}

function startFpsHud(canvas, gpu, logLine) {
  const hud = document.getElementById("fps-hud");
  let frames = 0;
  let lastReport = performance.now();
  let lastFrame = lastReport;

  const ctx2d = !gpu.supported ? canvas.getContext("2d") : null;
  if (ctx2d) {
    ctx2d.fillStyle = "#080d17";
    ctx2d.fillRect(0, 0, canvas.width, canvas.height);
    ctx2d.fillStyle = "#8ea3c7";
    ctx2d.font = "20px ui-monospace, monospace";
    ctx2d.fillText("WebGPU adapter unavailable in this browser context.", 40, canvas.height / 2);
  }

  function tick(now) {
    const dt = now - lastFrame;
    lastFrame = now;
    frames += 1;
    if (now - lastReport >= 500 && hud) {
      const fps = Math.round((frames * 1000) / (now - lastReport));
      hud.textContent = `FPS: ${fps} | Frame: ${dt.toFixed(1)} ms`;
      frames = 0;
      lastReport = now;
    }
    requestAnimationFrame(tick);
  }

  logLine("HUD frame timer active.");
  requestAnimationFrame(tick);
}

async function main() {
  const config = readEmbeddedConfig();
  const canvas = document.getElementById("aether-canvas");
  const logEl = document.getElementById("aether-log");
  const log = (msg) => {
    if (!logEl) return;
    logEl.textContent += `[Aether] ${msg}\n`;
    logEl.scrollTop = logEl.scrollHeight;
  };

  const fsBtn = document.getElementById("fullscreen-btn");
  if (fsBtn && canvas) {
    fsBtn.addEventListener("click", () => {
      if (document.fullscreenElement) {
        document.exitFullscreen().catch(() => {});
      } else if (canvas.requestFullscreen) {
        canvas.requestFullscreen().catch(() => {});
      }
    });
  }

  const gpu = await probeWebGpu().catch((err) => ({
    supported: false,
    reason: err instanceof Error ? err.message : String(err),
    adapter: null,
    device: null,
  }));

  if (gpu.supported) {
    setBadge("gpu-badge", "WebGPU: ready", "ok");
    setText("gpu-detail", `${gpu.label} (${gpu.features.length} features)`);
    log(`WebGPU adapter ready: ${gpu.label}`);
  } else {
    setBadge("gpu-badge", "WebGPU: unavailable", "warn");
    setText("gpu-detail", gpu.reason);
    log(`WebGPU unavailable: ${gpu.reason}`);
  }

  let pak = null;
  try {
    pak = await loadPakBundle(`./${config.pakFilename}`);
    const crcHex = `0x${pak.header.tocCrc32.toString(16).padStart(8, "0")}`;
    setBadge("pak-badge", `PAK: ${pak.header.entryCount} entries`, "ok");
    setText(
      "pak-detail",
      `v${pak.header.version} | ${pak.header.entryCount} entries | ${pak.byteLength} B | TOC ${pak.header.tocLen} B @ ${pak.header.tocOffset} (${crcHex})`
    );
    log(`Verified ${config.pakFilename} header: ${pak.header.entryCount} entries, TOC CRC32 ${crcHex}`);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    setBadge("pak-badge", "PAK: error", "err");
    setText("pak-detail", msg);
    log(`PAK load error: ${msg}`);
  }

  if (canvas && pak) {
    const boot = await bootstrapWasmRuntime({ canvas, gpu, pak, config, log });
    if (boot.started) {
      setBadge("wasm-badge", "WASM: running", "ok");
      setText("wasm-detail", `Running ${boot.path}`);
      log(`Started WASM runtime from ${boot.path}`);
    } else {
      setBadge("wasm-badge", "WASM: run build-wasm.sh", "warn");
      setText("wasm-detail", `Run ./build-wasm.sh to emit ${boot.path}`);
      log(`WASM module not yet compiled at ${boot.path}. Run ./build-wasm.sh to build it.`);
    }
  }

  if (canvas) {
    startFpsHud(canvas, gpu, log);
  }
}

if (typeof window !== "undefined" && typeof document !== "undefined") {
  window.addEventListener("DOMContentLoaded", () => {
    void main();
  });
}
"##
    .to_string()
}

/// Generates `manifest.webmanifest` for WebGPU PWA hosting.
pub(crate) fn web_manifest_json(config: &ExportConfig, slug: &str) -> String {
    let short_name: String = config.app_name.chars().take(24).collect();
    format!(
        r##"{{
  "name": {name},
  "short_name": {short_name},
  "id": {id},
  "description": "Aether Engine WebGPU export ({slug})",
  "start_url": "./index.html",
  "scope": "./",
  "display": "standalone",
  "orientation": "landscape",
  "background_color": "#070a11",
  "theme_color": "#0b0f17",
  "categories": ["games"]
}}
"##,
        name = json_string(&config.app_name),
        short_name = json_string(&short_name),
        id = json_string(&config.app_id),
    )
}

/// Generates `build-wasm.sh` for compiling and binding the `wasm32-unknown-unknown` target.
pub(crate) fn web_build_sh(config: &ExportConfig, slug: &str) -> String {
    let triple = ExportTarget::WebAssemblyWebGpu.triple();
    let profile_subdir = config.profile.target_subdir();
    let release_flag = match config.profile {
        ExportProfile::Release => " --release",
        ExportProfile::Debug => "",
    };
    let quoted_slug = shell_single_quote(slug);

    format!(
        r#"#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${{BASH_SOURCE[0]}}")" && pwd)"
TARGET_TRIPLE="{triple}"
OUT_SLUG={quoted_slug}

if command -v rustup >/dev/null 2>&1; then
    rustup target add "$TARGET_TRIPLE"
fi

echo "Building aether-runtime for $TARGET_TRIPLE ({profile_subdir})..."
cargo build -p aether-runtime --target "$TARGET_TRIPLE"{release_flag}

TARGET_ROOT="${{CARGO_TARGET_DIR:-target}}"
WASM_INPUT="$TARGET_ROOT/$TARGET_TRIPLE/{profile_subdir}/aether-runtime.wasm"

if ! command -v wasm-bindgen >/dev/null 2>&1; then
    echo "wasm-bindgen CLI not found. Install with: cargo install wasm-bindgen-cli" >&2
    exit 1
fi

mkdir -p "$SCRIPT_DIR/pkg"
wasm-bindgen --target web --out-dir "$SCRIPT_DIR/pkg" --out-name "$OUT_SLUG" "$WASM_INPUT"
echo "Generated WebGPU module under $SCRIPT_DIR/pkg/"
echo "Serve locally with: ./serve.sh"
"#
    )
}

/// Generates `serve.sh` to serve the WebGPU export locally with COOP/COEP headers.
pub(crate) fn web_serve_sh() -> String {
    r#"#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PORT="${1:-8080}"

exec python3 - "$SCRIPT_DIR" "$PORT" <<'PY'
import functools
import http.server
import mimetypes
import sys

directory = sys.argv[1]
port = int(sys.argv[2])
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/manifest+json", ".webmanifest")

class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

handler = functools.partial(Handler, directory=directory)
with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
    print(f"Serving Aether WebGPU export from {directory} at http://127.0.0.1:{port}/")
    httpd.serve_forever()
PY
"#
    .to_string()
}
