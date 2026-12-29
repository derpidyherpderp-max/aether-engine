use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use aether_pak::{PakArchive, PakStats};
use crossbeam_channel::{unbounded, Receiver};
use notify::{EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::AssetError;
use crate::fbx::{load_fbx, load_fbx_from_bytes};
use crate::mesh::{load_gltf, load_gltf_from_bytes, load_obj, load_obj_from_bytes, MeshData};
use crate::skinning::{
    create_rigged_biped, load_gltf_rigged, load_gltf_rigged_from_bytes, RiggedModelData,
    BUILTIN_RIGGED_BIPED,
};
use crate::texture::{builtin_texture, load_texture, load_texture_from_bytes, TextureData};

/// Persistent GUID assigned to each asset via its `.meta` sidecar file.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct AssetId(pub Uuid);

impl AssetId {
    /// Generates a new random v4 asset ID.
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }
}

impl Default for AssetId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for AssetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Logical classification of project assets inferred from filename/extension.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AssetKind {
    Scene,
    Prefab,
    Mesh,
    Texture,
    Blueprint,
    Script,
    Material,
    MaterialGraph,
    Animation,
    Sequence,
    Tilemap,
    ParticleFx,
    Terrain,
    NavMesh,
    BehaviorTree,
    Fsm,
    UiDocument,
    InputMap,
    WasmScript,
    NativePlugin,
    PakArchive,
    ExportPreset,
    NetConfig,
    Audio,
    Unknown,
}

impl AssetKind {
    /// Infers the asset kind from a path's suffix or extension.
    pub fn from_path(path: &Path) -> Self {
        let lower_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();

        // Check compound `.ron` suffixes before any single-extension fallback.
        if lower_name.ends_with(".aether.ron") {
            return Self::Scene;
        }
        if lower_name.ends_with(".prefab.ron") {
            return Self::Prefab;
        }
        if lower_name.ends_with(".bp.ron") {
            return Self::Blueprint;
        }
        if lower_name.ends_with(".matgraph.ron") {
            return Self::MaterialGraph;
        }
        if lower_name.ends_with(".mat.ron") {
            return Self::Material;
        }
        if lower_name.ends_with(".anim.ron") {
            return Self::Animation;
        }
        if lower_name.ends_with(".seq.ron") {
            return Self::Sequence;
        }
        if lower_name.ends_with(".tilemap.ron") {
            return Self::Tilemap;
        }
        if lower_name.ends_with(".fx.ron") {
            return Self::ParticleFx;
        }
        if lower_name.ends_with(".terrain.ron") {
            return Self::Terrain;
        }
        if lower_name.ends_with(".navmesh.ron") {
            return Self::NavMesh;
        }
        if lower_name.ends_with(".bt.ron") {
            return Self::BehaviorTree;
        }
        if lower_name.ends_with(".fsm.ron") {
            return Self::Fsm;
        }
        if lower_name.ends_with(".ui.ron") {
            return Self::UiDocument;
        }
        if lower_name.ends_with(".input.ron") {
            return Self::InputMap;
        }
        if lower_name.ends_with(".export.ron") {
            return Self::ExportPreset;
        }
        if lower_name.ends_with(".net.ron") {
            return Self::NetConfig;
        }

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        match ext.as_str() {
            "rhai" => Self::Script,
            "wasm" | "wat" => Self::WasmScript,
            "so" | "dylib" | "dll" => Self::NativePlugin,
            "aetherpak" => Self::PakArchive,
            "gltf" | "glb" | "obj" | "fbx" => Self::Mesh,
            "png" | "jpg" | "jpeg" | "bmp" | "tga" => Self::Texture,
            "wav" | "ogg" | "mp3" | "flac" => Self::Audio,
            _ => Self::Unknown,
        }
    }
}

/// Metadata stored in `<asset>.meta` RON sidecar files.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetMeta {
    pub id: AssetId,
    pub kind: AssetKind,
}

/// Indexed asset record managed by [`AssetServer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssetEntry {
    pub id: AssetId,
    pub kind: AssetKind,
    pub rel_path: String,
    pub abs_path: PathBuf,
}

/// Filesystem and mounted `.aetherpak` VFS asset database with a typed CPU resource cache.
pub struct AssetServer {
    root: PathBuf,
    entries: Vec<AssetEntry>,
    mounted_paks: Vec<PakArchive>,
    mesh_cache: HashMap<PathBuf, Arc<MeshData>>,
    texture_cache: HashMap<(PathBuf, bool), Arc<TextureData>>,
    rigged_cache: HashMap<PathBuf, Arc<RiggedModelData>>,
    builtin_rigged_biped: Option<Arc<RiggedModelData>>,
}

impl AssetServer {
    /// Creates an asset server rooted at `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            entries: Vec::new(),
            mounted_paks: Vec::new(),
            mesh_cache: HashMap::new(),
            texture_cache: HashMap::new(),
            rigged_cache: HashMap::new(),
            builtin_rigged_biped: None,
        }
    }

    /// Returns the asset root directory path.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Opens and mounts an `.aetherpak` archive from disk as a VFS overlay.
    ///
    /// Later-mounted archives take precedence over earlier ones; loose files on disk always win.
    pub fn mount_pak(&mut self, pak_path: &Path) -> Result<PakStats, AssetError> {
        let archive = PakArchive::open(pak_path).map_err(|e| AssetError::Pak(e.to_string()))?;
        let stats = archive.stats();
        self.mount_pak_archive(archive);
        Ok(stats)
    }

    /// Mounts an already-opened [`PakArchive`] as a VFS overlay (last mounted wins).
    pub fn mount_pak_archive(&mut self, archive: PakArchive) {
        let keys: Vec<String> = archive
            .entries()
            .iter()
            .map(|e| e.rel_path.clone())
            .collect();
        self.mounted_paks.push(archive);
        self.invalidate_pak_paths(keys);
    }

    /// Unmounts all `.aetherpak` archives and evicts cached resources backed only by those paks.
    pub fn unmount_all_paks(&mut self) {
        let keys: Vec<String> = self
            .mounted_paks
            .iter()
            .flat_map(|pak| pak.entries().iter().map(|e| e.rel_path.clone()))
            .collect();
        self.mounted_paks.clear();
        self.invalidate_pak_paths(keys);
    }

    /// Returns all mounted `.aetherpak` archives in mount order (oldest first, highest priority last).
    pub fn mounted_paks(&self) -> &[PakArchive] {
        &self.mounted_paks
    }

    /// Returns the total number of entries across all mounted `.aetherpak` archives.
    pub fn pak_entry_count(&self) -> usize {
        self.mounted_paks.iter().map(|pak| pak.entries().len()).sum()
    }

    /// Normalizes a relative or absolute asset path into a pak-relative forward-slash key.
    ///
    /// Converts `\` to `/`, strips `self.root` when `self.root` is absolute and matches on a path
    /// boundary, and removes leading `./` and `/` prefixes.
    pub(crate) fn normalize_pak_key(&self, rel_or_abs: &str) -> String {
        normalize_pak_key_for_root(&self.root, rel_or_abs)
    }

    /// Reads raw asset bytes from a loose file on disk first, falling back to mounted `.aetherpak`
    /// archives searched in reverse mount order (last mounted wins).
    pub fn read_bytes(&self, rel_or_abs: &str) -> Result<Vec<u8>, AssetError> {
        let disk_path = self.resolve_path(rel_or_abs);
        if disk_path.is_file() {
            return fs::read(&disk_path).map_err(|e| AssetError::Io {
                path: disk_path,
                source: e,
            });
        }

        let key = self.normalize_pak_key(rel_or_abs);
        if !key.is_empty() {
            for pak in self.mounted_paks.iter().rev() {
                if pak.contains(&key) {
                    return pak.read_bytes(&key).map_err(|e| AssetError::Pak(e.to_string()));
                }
            }
        }

        Err(AssetError::NotFound(disk_path))
    }

    /// Reads a UTF-8 text asset from disk or mounted `.aetherpak` archives.
    pub fn read_to_string(&self, rel_or_abs: &str) -> Result<String, AssetError> {
        let bytes = self.read_bytes(rel_or_abs)?;
        String::from_utf8(bytes)
            .map_err(|e| AssetError::InvalidData(format!("invalid UTF-8 in '{rel_or_abs}': {e}")))
    }

    /// Returns `true` if `rel_or_abs` is a built-in resource, exists as a loose file on disk, or lives in a mounted pak.
    pub fn has_asset(&self, rel_or_abs: &str) -> bool {
        if rel_or_abs == BUILTIN_RIGGED_BIPED || builtin_texture(rel_or_abs, true).is_some() {
            return true;
        }
        if self.resolve_path(rel_or_abs).is_file() {
            return true;
        }
        let key = self.normalize_pak_key(rel_or_abs);
        !key.is_empty() && self.mounted_paks.iter().any(|pak| pak.contains(&key))
    }

    /// Recursively scans `root`, creating missing `.meta` sidecar files and indexing entries.
    pub fn scan(&mut self) -> Result<usize, AssetError> {
        self.entries.clear();
        if !self.root.exists() {
            return Ok(0);
        }

        let mut files = Vec::new();
        collect_files(&self.root, &mut files)?;
        files.sort();

        for abs_path in files {
            if is_meta_file(&abs_path) {
                continue;
            }
            let kind = AssetKind::from_path(&abs_path);
            let meta = read_or_create_meta(&abs_path, kind)?;
            let rel = abs_path
                .strip_prefix(&self.root)
                .unwrap_or(&abs_path)
                .to_string_lossy()
                .replace('\\', "/");
            self.entries.push(AssetEntry {
                id: meta.id,
                kind: meta.kind,
                rel_path: rel,
                abs_path,
            });
        }

        Ok(self.entries.len())
    }

    /// Returns all indexed asset entries.
    pub fn entries(&self) -> &[AssetEntry] {
        &self.entries
    }

    /// Returns all indexed entries matching `kind`.
    pub fn entries_of_kind(&self, kind: AssetKind) -> Vec<&AssetEntry> {
        self.entries.iter().filter(|e| e.kind == kind).collect()
    }

    /// Finds an indexed asset entry by its root-relative path (forward-slash normalized).
    pub fn find_by_rel_path(&self, rel_path: &str) -> Option<&AssetEntry> {
        let normalized = rel_path.replace('\\', "/");
        self.entries.iter().find(|e| e.rel_path == normalized)
    }

    /// Resolves a relative path against `self.root`, leaving absolute paths unchanged.
    pub fn resolve_path(&self, rel_or_abs: &str) -> PathBuf {
        let p = Path::new(rel_or_abs);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.root.join(p)
        }
    }

    /// Loads (or retrieves from cache) a mesh from `.obj`, `.gltf`, or `.glb` on disk or in a mounted pak.
    pub fn load_mesh(&mut self, rel_or_abs: &str) -> Result<Arc<MeshData>, AssetError> {
        let path = self.resolve_path(rel_or_abs);
        if let Some(cached) = self.mesh_cache.get(&path) {
            return Ok(Arc::clone(cached));
        }

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let mesh = match ext.as_str() {
            "obj" => {
                if path.is_file() {
                    load_obj(&path)?
                } else {
                    let bytes = self.read_bytes(rel_or_abs)?;
                    load_obj_from_bytes(&bytes, &path)?
                }
            }
            "fbx" => {
                if path.is_file() {
                    load_fbx(&path)?
                } else {
                    let bytes = self.read_bytes(rel_or_abs)?;
                    load_fbx_from_bytes(&bytes, &path)?
                }
            }
            "gltf" | "glb" => {
                let mut parts = if path.is_file() {
                    load_gltf(&path)?
                } else {
                    let bytes = self.read_bytes(rel_or_abs)?;
                    load_gltf_from_bytes(&bytes, &path)?
                };
                if parts.is_empty() {
                    return Err(AssetError::Gltf {
                        path,
                        message: "glTF file contains no triangle mesh primitives".to_string(),
                    });
                }
                let (_, mut merged) = parts.remove(0);
                for (_, part) in parts {
                    merged.merge(&part);
                }
                merged
            }
            _ => {
                return Err(AssetError::InvalidData(format!(
                    "unsupported mesh extension for '{}'",
                    path.display()
                )));
            }
        };

        let arc = Arc::new(mesh);
        self.mesh_cache.insert(path, Arc::clone(&arc));
        Ok(arc)
    }

    /// Returns the cached built-in stylized rigged biped model.
    pub fn load_rigged_biped(&mut self) -> Arc<RiggedModelData> {
        if let Some(cached) = &self.builtin_rigged_biped {
            return Arc::clone(cached);
        }
        let arc = Arc::new(create_rigged_biped());
        self.builtin_rigged_biped = Some(Arc::clone(&arc));
        arc
    }

    /// Loads (or retrieves from cache) a rigged model from `"builtin://rigged_biped"`, `.gltf`, or `.glb`
    /// on disk or in a mounted `.aetherpak`.
    pub fn load_rigged_model(
        &mut self,
        rel_or_abs: &str,
    ) -> Result<Arc<RiggedModelData>, AssetError> {
        if rel_or_abs == BUILTIN_RIGGED_BIPED {
            return Ok(self.load_rigged_biped());
        }

        let path = self.resolve_path(rel_or_abs);
        if let Some(cached) = self.rigged_cache.get(&path) {
            return Ok(Arc::clone(cached));
        }

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let model = match ext.as_str() {
            "gltf" | "glb" => {
                if path.is_file() {
                    load_gltf_rigged(&path)?
                } else {
                    let bytes = self.read_bytes(rel_or_abs)?;
                    load_gltf_rigged_from_bytes(&bytes, &path)?
                }
            }
            _ => {
                return Err(AssetError::InvalidData(format!(
                    "unsupported rigged model extension for '{}'",
                    path.display()
                )));
            }
        };

        let arc = Arc::new(model);
        self.rigged_cache.insert(path, Arc::clone(&arc));
        Ok(arc)
    }

    /// Loads (or retrieves from cache) a texture as RGBA8 pixel data from built-ins, disk, or a mounted pak.
    pub fn load_texture(
        &mut self,
        rel_or_abs: &str,
        srgb: bool,
    ) -> Result<Arc<TextureData>, AssetError> {
        if let Some(builtin) = builtin_texture(rel_or_abs, srgb) {
            let key = (PathBuf::from(rel_or_abs), srgb);
            if let Some(cached) = self.texture_cache.get(&key) {
                return Ok(Arc::clone(cached));
            }
            let tex = Arc::new(builtin);
            self.texture_cache.insert(key, Arc::clone(&tex));
            return Ok(tex);
        }

        let path = self.resolve_path(rel_or_abs);
        let key = (path.clone(), srgb);
        if let Some(cached) = self.texture_cache.get(&key) {
            return Ok(Arc::clone(cached));
        }

        let data = if path.is_file() {
            load_texture(&path, srgb)?
        } else {
            let bytes = self.read_bytes(rel_or_abs)?;
            load_texture_from_bytes(&bytes, &path, srgb)?
        };
        let tex = Arc::new(data);
        self.texture_cache.insert(key, Arc::clone(&tex));
        Ok(tex)
    }

    /// Removes cached mesh, rigged model, and texture entries associated with `path`.
    pub fn invalidate(&mut self, path: &Path) {
        let canonical = fs::canonicalize(path).ok();
        let matches = |candidate: &Path| {
            candidate == path
                || canonical
                    .as_deref()
                    .is_some_and(|canon| fs::canonicalize(candidate).ok().as_deref() == Some(canon))
        };

        self.mesh_cache.retain(|k, _| !matches(k));
        self.rigged_cache.retain(|k, _| !matches(k));
        self.texture_cache.retain(|(k, _), _| !matches(k));
    }

    fn invalidate_pak_paths(&mut self, rel_paths: Vec<String>) {
        if rel_paths.is_empty()
            || (self.mesh_cache.is_empty()
                && self.texture_cache.is_empty()
                && self.rigged_cache.is_empty())
        {
            return;
        }
        let keys: HashSet<String> = rel_paths
            .into_iter()
            .filter(|rel| !self.resolve_path(rel).is_file())
            .collect();
        if keys.is_empty() {
            return;
        }
        let root = &self.root;
        let matches = |candidate: &Path| {
            let key = candidate
                .strip_prefix(root)
                .ok()
                .map(|p| normalize_key_str(&p.to_string_lossy()))
                .unwrap_or_else(|| normalize_pak_key_for_root(root, &candidate.to_string_lossy()));
            keys.contains(&key)
        };
        self.mesh_cache.retain(|k, _| !matches(k));
        self.rigged_cache.retain(|k, _| !matches(k));
        self.texture_cache.retain(|(k, _), _| !matches(k));
    }
}

fn normalize_key_str(raw: &str) -> String {
    let replaced = raw.replace('\\', "/");
    let mut trimmed = replaced.as_str();
    loop {
        if let Some(rest) = trimmed.strip_prefix("./") {
            trimmed = rest;
        } else if let Some(rest) = trimmed.strip_prefix('/') {
            trimmed = rest;
        } else {
            break;
        }
    }
    trimmed.to_string()
}

fn normalize_pak_key_for_root(root: &Path, rel_or_abs: &str) -> String {
    let raw = rel_or_abs.replace('\\', "/");
    let mut candidate = raw.as_str();
    if root.is_absolute() {
        let root_str = root.to_string_lossy().replace('\\', "/");
        let root_trimmed = root_str.trim_end_matches('/');
        if !root_trimmed.is_empty() {
            if let Some(rest) = candidate.strip_prefix(root_trimmed) {
                if rest.is_empty() || rest.starts_with('/') {
                    candidate = rest;
                }
            }
        }
    }
    normalize_key_str(candidate)
}

/// Filesystem change notification emitted by [`HotReloadWatcher`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssetChangeEvent {
    Created(PathBuf),
    Modified(PathBuf),
    Removed(PathBuf),
}

/// Non-blocking recursive filesystem watcher backed by `notify` and `crossbeam-channel`.
pub struct HotReloadWatcher {
    _watcher: RecommendedWatcher,
    rx: Receiver<notify::Result<notify::Event>>,
}

impl HotReloadWatcher {
    /// Starts watching `root` recursively for asset file changes.
    pub fn new(root: &Path) -> Result<Self, AssetError> {
        let (tx, rx) = unbounded();
        let mut watcher = notify::recommended_watcher(move |res| {
            let _ = tx.send(res);
        })
        .map_err(|e| AssetError::Notify(e.to_string()))?;
        watcher
            .watch(root, RecursiveMode::Recursive)
            .map_err(|e| AssetError::Notify(e.to_string()))?;
        Ok(Self {
            _watcher: watcher,
            rx,
        })
    }

    /// Drains all pending filesystem events without blocking.
    pub fn poll_events(&self) -> Vec<AssetChangeEvent> {
        let mut out = Vec::new();
        while let Ok(res) = self.rx.try_recv() {
            let Ok(event) = res else {
                continue;
            };
            match event.kind {
                EventKind::Create(_) => {
                    for path in event.paths {
                        out.push(AssetChangeEvent::Created(path));
                    }
                }
                EventKind::Modify(_) => {
                    for path in event.paths {
                        out.push(AssetChangeEvent::Modified(path));
                    }
                }
                EventKind::Remove(_) => {
                    for path in event.paths {
                        out.push(AssetChangeEvent::Removed(path));
                    }
                }
                _ => {}
            }
        }
        out
    }
}

fn is_meta_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| name.ends_with(".meta"))
}

fn meta_path_for(asset_path: &Path) -> PathBuf {
    let mut name = asset_path.as_os_str().to_os_string();
    name.push(".meta");
    PathBuf::from(name)
}

fn read_or_create_meta(asset_path: &Path, kind: AssetKind) -> Result<AssetMeta, AssetError> {
    let meta_path = meta_path_for(asset_path);
    if meta_path.exists() {
        let text = fs::read_to_string(&meta_path).map_err(|e| AssetError::Io {
            path: meta_path.clone(),
            source: e,
        })?;
        let meta: AssetMeta = ron::from_str(&text).map_err(|e| AssetError::Ron {
            path: meta_path.clone(),
            message: e.to_string(),
        })?;
        return Ok(meta);
    }

    let meta = AssetMeta {
        id: AssetId::new(),
        kind,
    };
    let serialized =
        ron::ser::to_string_pretty(&meta, ron::ser::PrettyConfig::default()).map_err(|e| {
            AssetError::Ron {
                path: meta_path.clone(),
                message: e.to_string(),
            }
        })?;
    fs::write(&meta_path, serialized).map_err(|e| AssetError::Io {
        path: meta_path,
        source: e,
    })?;
    Ok(meta)
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), AssetError> {
    let read_dir = fs::read_dir(dir).map_err(|e| AssetError::Io {
        path: dir.to_path_buf(),
        source: e,
    })?;
    for entry in read_dir {
        let entry = entry.map_err(|e| AssetError::Io {
            path: dir.to_path_buf(),
            source: e,
        })?;
        let path = entry.path();
        if path.is_dir() {
            let skip = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with('.'));
            if !skip {
                collect_files(&path, out)?;
            }
        } else if path.is_file() {
            out.push(path);
        }
    }
    Ok(())
}
