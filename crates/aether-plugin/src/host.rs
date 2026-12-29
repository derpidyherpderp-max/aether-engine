//! Hot-reloadable native Rust plugin host using copy-on-load staging and `libloading`.

use crate::abi::{
    AetherPluginDescriptor, HostCallbackState, PluginEntryFn, PluginHostCallbacks,
    PluginStateBuffer, AETHER_PLUGIN_ABI_VERSION, AETHER_PLUGIN_ENTRY_SYMBOL,
};
use aether_scripting::ScriptHost;
use libloading::Library;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fmt;
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime};
use thiserror::Error;
use tracing::{error, info, warn};
use uuid::Uuid;

/// Opaque handle uniquely identifying a loaded plugin slot inside a [`PluginHost`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub struct PluginId(pub u64);

impl fmt::Display for PluginId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Plugin({})", self.0)
    }
}

/// Lifecycle state reported for a plugin slot.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum PluginStatus {
    Loaded,
    Reloaded,
    Error,
    Unloaded,
}

/// Snapshot of runtime metadata and telemetry for a plugin slot.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PluginInfo {
    pub id: PluginId,
    pub name: String,
    pub version: String,
    pub author: String,
    pub abi_version: u32,
    pub source_path: PathBuf,
    pub loaded_copy_path: PathBuf,
    pub reload_count: u32,
    pub last_state_bytes: usize,
    pub last_tick_us: u64,
    pub enabled: bool,
    pub last_error: Option<String>,
    pub status: PluginStatus,
}

/// Record emitted whenever a plugin successfully hot-reloads.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PluginReloadEvent {
    pub id: PluginId,
    pub name: String,
    pub new_version: String,
    pub reload_count: u32,
    pub state_bytes_preserved: usize,
}

/// Errors produced when loading, reloading, rebuilding, or ticking a native plugin.
#[derive(Debug, Error)]
pub enum PluginError {
    #[error("plugin library not found: {0}")]
    NotFound(PathBuf),

    #[error("plugin id not registered: {0}")]
    PluginNotFound(PluginId),

    #[error("failed to load shared library '{path}': {source}")]
    LibraryLoad {
        path: PathBuf,
        #[source]
        source: libloading::Error,
    },

    #[error("missing plugin entry symbol '{symbol}' in '{path}': {source}")]
    MissingSymbol {
        path: PathBuf,
        symbol: String,
        #[source]
        source: libloading::Error,
    },

    #[error("plugin '{path}' returned a null descriptor")]
    NullDescriptor { path: PathBuf },

    #[error("plugin ABI mismatch in '{path}': expected v{expected}, found v{found}")]
    AbiMismatch {
        path: PathBuf,
        expected: u32,
        found: u32,
    },

    #[error("plugin '{path}' failed to create an instance")]
    InstanceCreationFailed { path: PathBuf },

    #[error("plugin '{id}' has no active instance (status: {status:?})")]
    InactiveInstance { id: PluginId, status: PluginStatus },

    #[error("plugin '{id}' panicked during {phase}")]
    PluginPanic { id: PluginId, phase: &'static str },

    #[error("I/O error accessing '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("cargo build failed for plugin package '{package}': {details}")]
    BuildFailed { package: String, details: String },
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct FileStamp {
    modified: Option<SystemTime>,
    len: u64,
}

impl FileStamp {
    fn from_path(path: &Path) -> Result<Self, PluginError> {
        let meta = fs::metadata(path).map_err(|source| PluginError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(Self {
            modified: meta.modified().ok(),
            len: meta.len(),
        })
    }
}

#[derive(Copy, Clone)]
struct PluginVTable {
    destroy_fn: extern "C" fn(instance: *mut c_void),
    on_start_fn: extern "C" fn(instance: *mut c_void, host: *const PluginHostCallbacks),
    on_update_fn:
        extern "C" fn(instance: *mut c_void, host: *const PluginHostCallbacks, dt: f32),
    serialize_state_fn: extern "C" fn(instance: *const c_void) -> PluginStateBuffer,
    deserialize_state_fn: extern "C" fn(instance: *mut c_void, ptr: *const u8, len: usize),
    free_state_fn: extern "C" fn(buf: PluginStateBuffer),
}

impl From<&AetherPluginDescriptor> for PluginVTable {
    fn from(desc: &AetherPluginDescriptor) -> Self {
        Self {
            destroy_fn: desc.destroy_fn,
            on_start_fn: desc.on_start_fn,
            on_update_fn: desc.on_update_fn,
            serialize_state_fn: desc.serialize_state_fn,
            deserialize_state_fn: desc.deserialize_state_fn,
            free_state_fn: desc.free_state_fn,
        }
    }
}

struct LoadedBinary {
    library: Library,
    vtable: PluginVTable,
    instance: *mut c_void,
    copy_path: PathBuf,
    name: String,
    version: String,
    author: String,
    abi_version: u32,
}

struct LoadedPlugin {
    info: PluginInfo,
    stamp: FileStamp,
    library: Option<Library>,
    vtable: Option<PluginVTable>,
    instance: *mut c_void,
    needs_start: bool,
    pending_state: Option<Vec<u8>>,
}

// SAFETY: `AetherGameplayPlugin` requires `Send + 'static`, `libloading::Library` is `Send`,
// and `LoadedPlugin` owns `instance` exclusively without exposing it across threads.
unsafe impl Send for LoadedPlugin {}

impl LoadedPlugin {
    fn serialize_and_free_state(&self) -> Vec<u8> {
        if self.instance.is_null() {
            return self.pending_state.clone().unwrap_or_default();
        }
        let Some(vtable) = self.vtable else {
            return Vec::new();
        };
        let instance = self.instance;
        let result = catch_unwind(AssertUnwindSafe(|| {
            let buf = (vtable.serialize_state_fn)(instance.cast_const());
            // SAFETY: Plugin returned a buffer valid for reading `buf.len` bytes until freed.
            let bytes = unsafe { buf.as_bytes().to_vec() };
            (vtable.free_state_fn)(buf);
            bytes
        }));
        match result {
            Ok(bytes) => bytes,
            Err(_) => {
                warn!(plugin = %self.info.id, "plugin panicked while serializing state");
                Vec::new()
            }
        }
    }

    fn teardown_binary(&mut self) {
        if !self.instance.is_null() {
            let instance = self.instance;
            self.instance = std::ptr::null_mut();
            if let Some(vtable) = self.vtable {
                let _ = catch_unwind(AssertUnwindSafe(|| {
                    (vtable.destroy_fn)(instance);
                }));
            }
        }
        self.vtable = None;
        // Drop the dynamic library strictly after destroying the instance.
        self.library.take();
        if !self.info.loaded_copy_path.as_os_str().is_empty() {
            let _ = fs::remove_file(&self.info.loaded_copy_path);
            self.info.loaded_copy_path.clear();
        }
    }
}

impl Drop for LoadedPlugin {
    fn drop(&mut self) {
        self.teardown_binary();
    }
}

/// Manages native Rust gameplay `dylib` plugins with copy-on-load isolation and hot-reload.
pub struct PluginHost {
    staging_dir: PathBuf,
    next_id: u64,
    plugins: BTreeMap<PluginId, LoadedPlugin>,
    reload_log: Vec<PluginReloadEvent>,
}

impl Default for PluginHost {
    fn default() -> Self {
        Self::new()
    }
}

impl PluginHost {
    /// Creates a new plugin host backed by a unique temporary staging directory.
    pub fn new() -> Self {
        let staging_dir = std::env::temp_dir().join(format!("aether_plugins_{}", Uuid::new_v4()));
        Self {
            staging_dir,
            next_id: 1,
            plugins: BTreeMap::new(),
            reload_log: Vec::new(),
        }
    }

    /// Loads a native plugin shared library from `path` via a unique staged copy.
    pub fn load_plugin(&mut self, path: &Path) -> Result<PluginId, PluginError> {
        if !path.exists() {
            return Err(PluginError::NotFound(path.to_path_buf()));
        }
        let stamp = FileStamp::from_path(path)?;
        let loaded = self.load_staged_binary(path, 0)?;

        let id = PluginId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);

        let info = PluginInfo {
            id,
            name: loaded.name,
            version: loaded.version,
            author: loaded.author,
            abi_version: loaded.abi_version,
            source_path: path.to_path_buf(),
            loaded_copy_path: loaded.copy_path,
            reload_count: 0,
            last_state_bytes: 0,
            last_tick_us: 0,
            enabled: true,
            last_error: None,
            status: PluginStatus::Loaded,
        };

        info!(
            plugin = %id,
            name = %info.name,
            version = %info.version,
            source = %info.source_path.display(),
            "loaded native plugin"
        );

        self.plugins.insert(
            id,
            LoadedPlugin {
                info,
                stamp,
                library: Some(loaded.library),
                vtable: Some(loaded.vtable),
                instance: loaded.instance,
                needs_start: true,
                pending_state: None,
            },
        );
        Ok(id)
    }

    /// Hot-reloads `id`, preserving serialized state across the old-to-new binary swap.
    pub fn reload_plugin(&mut self, id: PluginId) -> Result<PluginReloadEvent, PluginError> {
        let staging_dir = self.staging_dir.clone();
        let plugin = self
            .plugins
            .get_mut(&id)
            .ok_or(PluginError::PluginNotFound(id))?;

        let source_path = plugin.info.source_path.clone();
        let next_revision = plugin.info.reload_count.saturating_add(1);

        // 1. Capture state from the active instance (or retain state from a failed prior reload).
        let saved_state = plugin.serialize_and_free_state();
        let state_bytes_preserved = saved_state.len();
        plugin.pending_state = Some(saved_state.clone());

        // 2. Destroy old instance, unload old Library, and remove old temp copy.
        plugin.teardown_binary();

        // 3. Verify source binary still exists and copy/load the new revision.
        if !source_path.exists() {
            let err = PluginError::NotFound(source_path);
            plugin.info.status = PluginStatus::Error;
            plugin.info.last_error = Some(err.to_string());
            error!(plugin = %id, error = %err, "plugin reload failed");
            return Err(err);
        }

        let new_stamp = match FileStamp::from_path(&source_path) {
            Ok(stamp) => stamp,
            Err(err) => {
                plugin.info.status = PluginStatus::Error;
                plugin.info.last_error = Some(err.to_string());
                error!(plugin = %id, error = %err, "plugin reload stat failed");
                return Err(err);
            }
        };

        let loaded = match load_staged_binary_in(&staging_dir, &source_path, next_revision) {
            Ok(loaded) => loaded,
            Err(err) => {
                plugin.stamp = new_stamp;
                plugin.info.status = PluginStatus::Error;
                plugin.info.last_error = Some(err.to_string());
                error!(plugin = %id, error = %err, "plugin reload failed");
                return Err(err);
            }
        };

        // 4. Restore serialized state into the new instance before marking the reload active.
        if !saved_state.is_empty() {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                (loaded.vtable.deserialize_state_fn)(
                    loaded.instance,
                    saved_state.as_ptr(),
                    saved_state.len(),
                );
            }));
        }

        plugin.stamp = new_stamp;
        plugin.library = Some(loaded.library);
        plugin.vtable = Some(loaded.vtable);
        plugin.instance = loaded.instance;
        plugin.needs_start = true;
        plugin.pending_state = None;

        plugin.info.name = loaded.name.clone();
        plugin.info.version = loaded.version.clone();
        plugin.info.author = loaded.author;
        plugin.info.abi_version = loaded.abi_version;
        plugin.info.loaded_copy_path = loaded.copy_path;
        plugin.info.reload_count = next_revision;
        plugin.info.last_state_bytes = state_bytes_preserved;
        plugin.info.last_error = None;
        plugin.info.status = PluginStatus::Reloaded;

        let event = PluginReloadEvent {
            id,
            name: loaded.name,
            new_version: loaded.version,
            reload_count: next_revision,
            state_bytes_preserved,
        };
        info!(
            plugin = %id,
            name = %event.name,
            version = %event.new_version,
            reload_count = event.reload_count,
            state_bytes = event.state_bytes_preserved,
            "hot-reloaded native plugin"
        );
        self.reload_log.push(event.clone());
        Ok(event)
    }

    /// Destroys, unloads, and deletes the staged copy for `id`. Returns `true` if removed.
    pub fn unload_plugin(&mut self, id: PluginId) -> bool {
        if let Some(removed) = self.plugins.remove(&id) {
            info!(plugin = %id, name = %removed.info.name, "unloaded native plugin");
            true
        } else {
            false
        }
    }

    /// Enables or disables ticking for `id`.
    pub fn set_enabled(&mut self, id: PluginId, enabled: bool) {
        if let Some(plugin) = self.plugins.get_mut(&id) {
            plugin.info.enabled = enabled;
        }
    }

    /// Checks every loaded plugin's source mtime and size, reloading any changed binaries.
    pub fn poll_hot_reload(&mut self) -> Vec<Result<PluginReloadEvent, PluginError>> {
        let dirty_ids: Vec<PluginId> = self
            .plugins
            .iter()
            .filter_map(|(id, plugin)| {
                let current = FileStamp::from_path(&plugin.info.source_path).ok()?;
                (current != plugin.stamp).then_some(*id)
            })
            .collect();

        dirty_ids
            .into_iter()
            .map(|id| self.reload_plugin(id))
            .collect()
    }

    /// Invokes `on_start` (if pending) and `on_update` on `id`, bridging callbacks to `host`.
    pub fn tick_plugin(
        &mut self,
        id: PluginId,
        host: &mut dyn ScriptHost,
        dt: f32,
    ) -> Result<(), PluginError> {
        let plugin = self
            .plugins
            .get_mut(&id)
            .ok_or(PluginError::PluginNotFound(id))?;

        if !plugin.info.enabled {
            return Ok(());
        }

        let (Some(vtable), false) = (plugin.vtable, plugin.instance.is_null()) else {
            return Err(PluginError::InactiveInstance {
                id,
                status: plugin.info.status,
            });
        };

        let start = Instant::now();
        let mut cb_state = HostCallbackState::new(host);
        let callbacks = cb_state.callbacks();
        let instance = plugin.instance;

        if plugin.needs_start {
            plugin.needs_start = false;
            let res = catch_unwind(AssertUnwindSafe(|| {
                (vtable.on_start_fn)(instance, &callbacks);
            }));
            if res.is_err() {
                let err = PluginError::PluginPanic {
                    id,
                    phase: "on_start",
                };
                plugin.info.status = PluginStatus::Error;
                plugin.info.last_error = Some(err.to_string());
                return Err(err);
            }
        }

        let res = catch_unwind(AssertUnwindSafe(|| {
            (vtable.on_update_fn)(instance, &callbacks, dt);
        }));
        plugin.info.last_tick_us = start.elapsed().as_micros().min(u64::MAX as u128) as u64;

        if res.is_err() {
            let err = PluginError::PluginPanic {
                id,
                phase: "on_update",
            };
            plugin.info.status = PluginStatus::Error;
            plugin.info.last_error = Some(err.to_string());
            return Err(err);
        }

        Ok(())
    }

    /// Ticks every enabled plugin in deterministic [`PluginId`] order and collects errors.
    pub fn tick_all(&mut self, host: &mut dyn ScriptHost, dt: f32) -> Vec<(PluginId, PluginError)> {
        let ids: Vec<PluginId> = self.plugins.keys().copied().collect();
        let mut errors = Vec::new();
        for id in ids {
            if let Err(err) = self.tick_plugin(id, host, dt) {
                errors.push((id, err));
            }
        }
        errors
    }

    /// Returns metadata snapshots for all currently registered plugin slots.
    pub fn plugins(&self) -> Vec<PluginInfo> {
        self.plugins.values().map(|p| p.info.clone()).collect()
    }

    /// Returns the metadata snapshot for `id`, if registered.
    pub fn plugin_info(&self, id: PluginId) -> Option<PluginInfo> {
        self.plugins.get(&id).map(|p| p.info.clone())
    }

    /// Returns the chronological log of successful hot-reload events.
    pub fn reload_log(&self) -> &[PluginReloadEvent] {
        &self.reload_log
    }

    fn load_staged_binary(&self, path: &Path, revision: u32) -> Result<LoadedBinary, PluginError> {
        load_staged_binary_in(&self.staging_dir, path, revision)
    }
}

impl Drop for PluginHost {
    fn drop(&mut self) {
        // Destroy every plugin instance and unload every Library before deleting staged files.
        self.plugins.clear();
        if self.staging_dir.exists() {
            let _ = fs::remove_dir_all(&self.staging_dir);
        }
    }
}

/// Returns the platform-native shared library filename for a crate library stem.
pub fn shared_library_filename(lib_stem: &str) -> String {
    if cfg!(target_os = "windows") {
        format!("{lib_stem}.dll")
    } else if cfg!(target_os = "macos") {
        format!("lib{lib_stem}.dylib")
    } else {
        format!("lib{lib_stem}.so")
    }
}

/// Runs `cargo build -p <package_name>` inside `workspace_root` and returns the built dylib path.
pub fn rebuild_plugin_crate(
    workspace_root: &Path,
    package_name: &str,
) -> Result<PathBuf, PluginError> {
    let output = Command::new("cargo")
        .arg("build")
        .arg("-p")
        .arg(package_name)
        .current_dir(workspace_root)
        .output()
        .map_err(|source| PluginError::Io {
            path: workspace_root.to_path_buf(),
            source,
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let details = format!("{stdout}{stderr}").trim().to_string();
        return Err(PluginError::BuildFailed {
            package: package_name.to_string(),
            details,
        });
    }

    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .map(|p| {
            if p.is_absolute() {
                p
            } else {
                workspace_root.join(p)
            }
        })
        .unwrap_or_else(|| workspace_root.join("target"));

    let lib_stem = package_name.replace('-', "_");
    let dylib_path = target_dir
        .join("debug")
        .join(shared_library_filename(&lib_stem));

    if !dylib_path.exists() {
        return Err(PluginError::NotFound(dylib_path));
    }

    Ok(dylib_path)
}

fn copy_to_staging(
    staging_dir: &Path,
    source_path: &Path,
    revision: u32,
) -> Result<PathBuf, PluginError> {
    fs::create_dir_all(staging_dir).map_err(|source| PluginError::Io {
        path: staging_dir.to_path_buf(),
        source,
    })?;

    let stem = source_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("plugin");
    let ext = source_path.extension().and_then(|e| e.to_str());
    let file_name = match ext {
        Some(ext) if !ext.is_empty() => format!("{stem}_rev{revision}_{}.{ext}", Uuid::new_v4()),
        _ => format!("{stem}_rev{revision}_{}", Uuid::new_v4()),
    };

    let copy_path = staging_dir.join(file_name);
    fs::copy(source_path, &copy_path).map_err(|source| PluginError::Io {
        path: copy_path.clone(),
        source,
    })?;
    Ok(copy_path)
}

fn load_staged_binary_in(
    staging_dir: &Path,
    source_path: &Path,
    revision: u32,
) -> Result<LoadedBinary, PluginError> {
    let copy_path = copy_to_staging(staging_dir, source_path, revision)?;

    let cleanup = |path: &Path| {
        let _ = fs::remove_file(path);
    };

    // SAFETY: Loading a native plugin executes library constructors as required by the plugin ABI.
    let library = match unsafe { Library::new(&copy_path) } {
        Ok(lib) => lib,
        Err(source) => {
            cleanup(&copy_path);
            return Err(PluginError::LibraryLoad {
                path: source_path.to_path_buf(),
                source,
            });
        }
    };

    let entry_fn: PluginEntryFn = match unsafe { library.get(AETHER_PLUGIN_ENTRY_SYMBOL) } {
        Ok(symbol) => *symbol,
        Err(source) => {
            drop(library);
            cleanup(&copy_path);
            return Err(PluginError::MissingSymbol {
                path: source_path.to_path_buf(),
                symbol: "aether_plugin_entry".to_string(),
                source,
            });
        }
    };

    // SAFETY: `entry_fn` was resolved from `AETHER_PLUGIN_ENTRY_SYMBOL` and returns a pointer
    // to a static descriptor (or null on failure).
    let desc_ptr = match catch_unwind(AssertUnwindSafe(|| unsafe { entry_fn() })) {
        Ok(ptr) => ptr,
        Err(_) => {
            drop(library);
            cleanup(&copy_path);
            return Err(PluginError::NullDescriptor {
                path: source_path.to_path_buf(),
            });
        }
    };

    if desc_ptr.is_null() {
        drop(library);
        cleanup(&copy_path);
        return Err(PluginError::NullDescriptor {
            path: source_path.to_path_buf(),
        });
    }

    // SAFETY: `desc_ptr` is non-null and valid while `library` stays loaded.
    let desc = unsafe { &*desc_ptr };

    if desc.abi_version != AETHER_PLUGIN_ABI_VERSION {
        let found = desc.abi_version;
        drop(library);
        cleanup(&copy_path);
        return Err(PluginError::AbiMismatch {
            path: source_path.to_path_buf(),
            expected: AETHER_PLUGIN_ABI_VERSION,
            found,
        });
    }

    // SAFETY: Descriptor string views remain valid while `library` stays loaded; copy them out.
    let name = unsafe { desc.name.as_str_lossy().into_owned() };
    let version = unsafe { desc.version.as_str_lossy().into_owned() };
    let author = unsafe { desc.author.as_str_lossy().into_owned() };
    let vtable = PluginVTable::from(desc);
    let create_fn = desc.create_fn;
    let abi_version = desc.abi_version;

    let instance = match catch_unwind(AssertUnwindSafe(|| create_fn())) {
        Ok(ptr) => ptr,
        Err(_) => std::ptr::null_mut(),
    };

    if instance.is_null() {
        drop(library);
        cleanup(&copy_path);
        return Err(PluginError::InstanceCreationFailed {
            path: source_path.to_path_buf(),
        });
    }

    Ok(LoadedBinary {
        library,
        vtable,
        instance,
        copy_path,
        name,
        version,
        author,
        abi_version,
    })
}
