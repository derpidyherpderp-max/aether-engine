use aether_plugin::{
    export_aether_plugin, rebuild_plugin_crate, shared_library_filename, with_script_host,
    AetherGameplayPlugin, AetherStringView, AetherVec3, PluginContext, PluginError, PluginHost,
    PluginId, PluginStateBuffer, PluginStatus, AETHER_PLUGIN_ABI_VERSION,
    AETHER_PLUGIN_ENTRY_SYMBOL,
};
use aether_scripting::{MockScriptHost, ScriptValue};
use glam::Vec3;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::Duration;
use uuid::Uuid;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{prefix}_{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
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

fn compile_cdylib(src_dir: &Path, name: &str, source: &str, out_path: &Path) {
    let rs_path = src_dir.join(format!("{name}.rs"));
    fs::write(&rs_path, source).expect("write plugin source");
    let status = Command::new("rustc")
        .arg("--edition=2021")
        .arg("--crate-type=cdylib")
        .arg(&rs_path)
        .arg("-o")
        .arg(out_path)
        .status()
        .expect("invoke rustc");
    assert!(status.success(), "rustc failed compiling {name}");
}

fn raw_plugin_source(version: &str, step_x: f32, start_log: &str, extra_padding: &str) -> String {
    format!(
        r##"
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::ptr;
use std::slice;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct AetherStringView {{
    pub ptr: *const u8,
    pub len: usize,
}}

impl AetherStringView {{
    const fn from_static(s: &'static str) -> Self {{
        Self {{ ptr: s.as_ptr(), len: s.len() }}
    }}
}}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct AetherVec3 {{
    pub x: f32,
    pub y: f32,
    pub z: f32,
}}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PluginStateBuffer {{
    pub ptr: *mut u8,
    pub len: usize,
    pub cap: usize,
}}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PluginHostCallbacks {{
    pub ctx: *mut c_void,
    pub log_info: extern "C" fn(ctx: *mut c_void, msg: AetherStringView),
    pub log_warn: extern "C" fn(ctx: *mut c_void, msg: AetherStringView),
    pub log_error: extern "C" fn(ctx: *mut c_void, msg: AetherStringView),
    pub get_position: extern "C" fn(ctx: *mut c_void) -> AetherVec3,
    pub set_position: extern "C" fn(ctx: *mut c_void, pos: AetherVec3),
    pub translate: extern "C" fn(ctx: *mut c_void, delta: AetherVec3),
    pub rotate_euler_deg: extern "C" fn(ctx: *mut c_void, delta_deg: AetherVec3),
    pub set_scale: extern "C" fn(ctx: *mut c_void, scale: AetherVec3),
    pub emit_signal_f32: extern "C" fn(ctx: *mut c_void, name: AetherStringView, value: f32),
    pub is_key_down: extern "C" fn(ctx: *mut c_void, key: AetherStringView) -> bool,
    pub elapsed_time: extern "C" fn(ctx: *mut c_void) -> f32,
}}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct AetherPluginDescriptor {{
    pub abi_version: u32,
    pub name: AetherStringView,
    pub version: AetherStringView,
    pub author: AetherStringView,
    pub create_fn: extern "C" fn() -> *mut c_void,
    pub destroy_fn: extern "C" fn(instance: *mut c_void),
    pub on_start_fn: extern "C" fn(instance: *mut c_void, host: *const PluginHostCallbacks),
    pub on_update_fn: extern "C" fn(instance: *mut c_void, host: *const PluginHostCallbacks, dt: f32),
    pub serialize_state_fn: extern "C" fn(instance: *const c_void) -> PluginStateBuffer,
    pub deserialize_state_fn: extern "C" fn(instance: *mut c_void, ptr: *const u8, len: usize),
    pub free_state_fn: extern "C" fn(buf: PluginStateBuffer),
}}

struct State {{
    counter: u64,
}}

extern "C" fn create() -> *mut c_void {{
    Box::into_raw(Box::new(State {{ counter: 0 }})).cast::<c_void>()
}}

extern "C" fn destroy(instance: *mut c_void) {{
    if !instance.is_null() {{
        unsafe {{
            drop(Box::from_raw(instance.cast::<State>()));
        }}
    }}
}}

extern "C" fn on_start(_instance: *mut c_void, host: *const PluginHostCallbacks) {{
    unsafe {{
        let host = &*host;
        (host.log_info)(host.ctx, AetherStringView::from_static("{start_log}"));
        let _pad = "{extra_padding}";
    }}
}}

extern "C" fn on_update(instance: *mut c_void, host: *const PluginHostCallbacks, _dt: f32) {{
    unsafe {{
        let state = &mut *instance.cast::<State>();
        let host = &*host;
        state.counter += 1;
        (host.translate)(host.ctx, AetherVec3 {{ x: {step_x:?}, y: 0.0, z: 0.0 }});
        (host.emit_signal_f32)(
            host.ctx,
            AetherStringView::from_static("counter"),
            state.counter as f32,
        );
    }}
}}

extern "C" fn serialize_state(instance: *const c_void) -> PluginStateBuffer {{
    unsafe {{
        let state = &*instance.cast::<State>();
        let bytes = state.counter.to_le_bytes().to_vec();
        let mut bytes = ManuallyDrop::new(bytes);
        PluginStateBuffer {{
            ptr: bytes.as_mut_ptr(),
            len: bytes.len(),
            cap: bytes.capacity(),
        }}
    }}
}}

extern "C" fn deserialize_state(instance: *mut c_void, ptr: *const u8, len: usize) {{
    if instance.is_null() || ptr.is_null() || len != 8 {{
        return;
    }}
    unsafe {{
        let state = &mut *instance.cast::<State>();
        let bytes = slice::from_raw_parts(ptr, len);
        let arr: [u8; 8] = bytes.try_into().unwrap();
        state.counter = u64::from_le_bytes(arr);
    }}
}}

extern "C" fn free_state(buf: PluginStateBuffer) {{
    if buf.ptr.is_null() || buf.cap == 0 {{
        return;
    }}
    unsafe {{
        drop(Vec::from_raw_parts(buf.ptr, buf.len, buf.cap));
    }}
}}

struct SyncDesc(AetherPluginDescriptor);
unsafe impl Sync for SyncDesc {{}}

static DESC: SyncDesc = SyncDesc(AetherPluginDescriptor {{
    abi_version: 1,
    name: AetherStringView::from_static("HotReloadTest"),
    version: AetherStringView::from_static("{version}"),
    author: AetherStringView::from_static("TestSuite"),
    create_fn: create,
    destroy_fn: destroy,
    on_start_fn: on_start,
    on_update_fn: on_update,
    serialize_state_fn: serialize_state,
    deserialize_state_fn: deserialize_state,
    free_state_fn: free_state,
}});

#[no_mangle]
pub extern "C" fn aether_plugin_entry() -> *const AetherPluginDescriptor {{
    let _ = ptr::null::<u8>();
    &DESC.0
}}
"##
    )
}

#[test]
fn abi_version_and_repr_c_layout() {
    assert_eq!(AETHER_PLUGIN_ABI_VERSION, 1);
    assert_eq!(AETHER_PLUGIN_ENTRY_SYMBOL, b"aether_plugin_entry\0");

    assert_eq!(std::mem::size_of::<AetherVec3>(), 12);
    assert_eq!(std::mem::align_of::<AetherVec3>(), 4);
    let v = Vec3::new(1.5, -2.0, 3.25);
    let av: AetherVec3 = v.into();
    assert_eq!(Vec3::from(av), v);

    let empty = AetherStringView::empty();
    assert!(empty.is_empty());
    assert_eq!(unsafe { empty.as_str_lossy() }, "");

    let sv = AetherStringView::from_str("hello-aether");
    assert!(!sv.is_empty());
    assert_eq!(unsafe { sv.as_str_lossy() }, "hello-aether");

    let empty_buf = PluginStateBuffer::from_vec(Vec::new());
    assert!(empty_buf.ptr.is_null());
    assert_eq!(empty_buf.len, 0);
    assert_eq!(empty_buf.cap, 0);
    assert_eq!(unsafe { empty_buf.into_vec() }, Vec::<u8>::new());

    let cap_buf = PluginStateBuffer::from_vec(Vec::with_capacity(16));
    assert!(!cap_buf.ptr.is_null());
    assert_eq!(cap_buf.len, 0);
    assert_eq!(cap_buf.cap, 16);
    assert_eq!(unsafe { cap_buf.as_bytes() }, &[]);
    assert_eq!(unsafe { cap_buf.into_vec() }, Vec::<u8>::new());

    let data_buf = PluginStateBuffer::from_vec(vec![1, 2, 3, 4]);
    assert_eq!(unsafe { data_buf.as_bytes() }, &[1, 2, 3, 4]);
    assert_eq!(unsafe { data_buf.into_vec() }, vec![1, 2, 3, 4]);
}

#[test]
fn plugin_context_bridges_all_callbacks_to_mock_host() {
    let mut mock = MockScriptHost {
        elapsed_time: 12.5,
        position: Vec3::new(1.0, 2.0, 3.0),
        ..Default::default()
    };
    mock.set_key_down("Space", true);

    with_script_host(&mut mock, |ctx| {
        assert_eq!(ctx.get_position(), Vec3::new(1.0, 2.0, 3.0));
        assert!((ctx.elapsed_time() - 12.5).abs() < f32::EPSILON);
        assert!(ctx.is_key_down("space"));
        assert!(!ctx.is_key_down("shift"));

        ctx.set_position(Vec3::new(4.0, 5.0, 6.0));
        ctx.translate(Vec3::new(-1.0, 2.0, 0.5));
        ctx.rotate_euler_deg(Vec3::new(10.0, 20.0, 30.0));
        ctx.set_scale(Vec3::new(2.0, 3.0, 4.0));
        ctx.emit_signal_f32("health", 87.5);
        ctx.log_info("info-msg");
        ctx.log_warn("warn-msg");
        ctx.log_error("error-msg");
    });

    assert_eq!(mock.position, Vec3::new(3.0, 7.0, 6.5));
    assert_eq!(mock.rotation_euler_deg, Vec3::new(10.0, 20.0, 30.0));
    assert_eq!(mock.scale, Vec3::new(2.0, 3.0, 4.0));
    assert_eq!(
        mock.emitted_signals,
        vec![("health".to_string(), ScriptValue::Float(87.5))]
    );
    assert_eq!(mock.logs_info, vec!["info-msg"]);
    assert_eq!(mock.logs_warn, vec!["warn-msg"]);
    assert_eq!(mock.logs_error, vec!["error-msg"]);
}

#[test]
fn load_missing_library_returns_not_found() {
    let mut host = PluginHost::new();
    let missing = PathBuf::from("/tmp/definitely_missing_aether_plugin_xyz.so");
    let err = host.load_plugin(&missing).unwrap_err();
    assert!(matches!(err, PluginError::NotFound(_)), "got {err:?}");
}

#[test]
fn load_invalid_non_library_file_returns_load_error() {
    let tmp = TempDir::new("aether_invalid_lib");
    let bad_path = tmp.path().join(shared_library_filename("not_a_lib"));
    fs::write(&bad_path, b"this is definitely not a shared object").unwrap();

    let mut host = PluginHost::new();
    let err = host.load_plugin(&bad_path).unwrap_err();
    assert!(matches!(err, PluginError::LibraryLoad { .. }), "got {err:?}");
}

#[test]
fn load_non_plugin_cdylib_returns_missing_symbol() {
    let tmp = TempDir::new("aether_no_sym");
    let lib_path = tmp.path().join(shared_library_filename("plain_lib"));
    compile_cdylib(
        tmp.path(),
        "plain_lib",
        "#[no_mangle] pub extern \"C\" fn unrelated_fn() -> i32 { 42 }",
        &lib_path,
    );

    let mut host = PluginHost::new();
    let err = host.load_plugin(&lib_path).unwrap_err();
    assert!(
        matches!(err, PluginError::MissingSymbol { .. }),
        "got {err:?}"
    );
    assert!(host.plugins().is_empty());
}

#[test]
fn load_abi_mismatch_cdylib_returns_abi_mismatch() {
    let tmp = TempDir::new("aether_abi_mismatch");
    let lib_path = tmp.path().join(shared_library_filename("bad_abi"));
    let src = r#"
use std::ffi::c_void;
use std::ptr;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct AetherStringView { pub ptr: *const u8, pub len: usize }

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PluginStateBuffer { pub ptr: *mut u8, pub len: usize, pub cap: usize }

#[repr(C)]
#[derive(Copy, Clone)]
pub struct AetherPluginDescriptor {
    pub abi_version: u32,
    pub name: AetherStringView,
    pub version: AetherStringView,
    pub author: AetherStringView,
    pub create_fn: extern "C" fn() -> *mut c_void,
    pub destroy_fn: extern "C" fn(*mut c_void),
    pub on_start_fn: extern "C" fn(*mut c_void, *const c_void),
    pub on_update_fn: extern "C" fn(*mut c_void, *const c_void, f32),
    pub serialize_state_fn: extern "C" fn(*const c_void) -> PluginStateBuffer,
    pub deserialize_state_fn: extern "C" fn(*mut c_void, *const u8, usize),
    pub free_state_fn: extern "C" fn(PluginStateBuffer),
}

extern "C" fn noop_create() -> *mut c_void { ptr::null_mut() }
extern "C" fn noop_destroy(_: *mut c_void) {}
extern "C" fn noop_start(_: *mut c_void, _: *const c_void) {}
extern "C" fn noop_update(_: *mut c_void, _: *const c_void, _: f32) {}
extern "C" fn noop_ser(_: *const c_void) -> PluginStateBuffer {
    PluginStateBuffer { ptr: ptr::null_mut(), len: 0, cap: 0 }
}
extern "C" fn noop_deser(_: *mut c_void, _: *const u8, _: usize) {}
extern "C" fn noop_free(_: PluginStateBuffer) {}

struct SyncDesc(AetherPluginDescriptor);
unsafe impl Sync for SyncDesc {}

static DESC: SyncDesc = SyncDesc(AetherPluginDescriptor {
    abi_version: 999,
    name: AetherStringView { ptr: ptr::null(), len: 0 },
    version: AetherStringView { ptr: ptr::null(), len: 0 },
    author: AetherStringView { ptr: ptr::null(), len: 0 },
    create_fn: noop_create,
    destroy_fn: noop_destroy,
    on_start_fn: noop_start,
    on_update_fn: noop_update,
    serialize_state_fn: noop_ser,
    deserialize_state_fn: noop_deser,
    free_state_fn: noop_free,
});

#[no_mangle]
pub extern "C" fn aether_plugin_entry() -> *const AetherPluginDescriptor {
    &DESC.0
}
"#;
    compile_cdylib(tmp.path(), "bad_abi", src, &lib_path);

    let mut host = PluginHost::new();
    let err = host.load_plugin(&lib_path).unwrap_err();
    assert!(
        matches!(
            err,
            PluginError::AbiMismatch {
                expected: 1,
                found: 999,
                ..
            }
        ),
        "got {err:?}"
    );
}

#[test]
fn load_null_descriptor_cdylib_returns_error() {
    let tmp = TempDir::new("aether_null_desc");
    let lib_path = tmp.path().join(shared_library_filename("null_desc"));
    compile_cdylib(
        tmp.path(),
        "null_desc",
        r#"
#[no_mangle]
pub extern "C" fn aether_plugin_entry() -> *const std::ffi::c_void {
    std::ptr::null()
}
"#,
        &lib_path,
    );

    let mut host = PluginHost::new();
    let err = host.load_plugin(&lib_path).unwrap_err();
    assert!(
        matches!(err, PluginError::NullDescriptor { .. }),
        "got {err:?}"
    );
}

#[test]
fn hot_reload_end_to_end_preserves_state_and_swaps_behavior() {
    let tmp = TempDir::new("aether_hot_reload");
    let lib_path = tmp.path().join(shared_library_filename("hot_test"));

    compile_cdylib(
        tmp.path(),
        "hot_v1",
        &raw_plugin_source("1.0.0", 1.0, "v1 started", "a"),
        &lib_path,
    );

    let mut host = PluginHost::new();
    let id = host.load_plugin(&lib_path).expect("load v1");

    let info_v1 = host.plugin_info(id).expect("plugin info v1");
    assert_eq!(info_v1.name, "HotReloadTest");
    assert_eq!(info_v1.version, "1.0.0");
    assert_eq!(info_v1.author, "TestSuite");
    assert_eq!(info_v1.abi_version, AETHER_PLUGIN_ABI_VERSION);
    assert_eq!(info_v1.status, PluginStatus::Loaded);
    assert_eq!(info_v1.reload_count, 0);
    assert_ne!(info_v1.loaded_copy_path, lib_path);
    assert!(info_v1.loaded_copy_path.exists());
    let old_copy_path = info_v1.loaded_copy_path.clone();

    let mut mock = MockScriptHost::default();
    for _ in 0..3 {
        host.tick_plugin(id, &mut mock, 1.0 / 60.0).expect("tick v1");
    }
    assert_eq!(mock.logs_info, vec!["v1 started"]);
    assert_eq!(mock.position, Vec3::new(3.0, 0.0, 0.0));
    assert_eq!(
        mock.emitted_signals.last(),
        Some(&("counter".to_string(), ScriptValue::Float(3.0)))
    );

    // Compile v2 directly over the exact same shared library path.
    compile_cdylib(
        tmp.path(),
        "hot_v2",
        &raw_plugin_source("2.0.0", 10.0, "v2 started", "extra_bytes_for_v2"),
        &lib_path,
    );

    let event = host.reload_plugin(id).expect("reload v2");
    assert_eq!(event.id, id);
    assert_eq!(event.name, "HotReloadTest");
    assert_eq!(event.new_version, "2.0.0");
    assert_eq!(event.reload_count, 1);
    assert_eq!(event.state_bytes_preserved, 8);
    assert_eq!(host.reload_log(), &[event]);

    let info_v2 = host.plugin_info(id).expect("plugin info v2");
    assert_eq!(info_v2.status, PluginStatus::Reloaded);
    assert_eq!(info_v2.version, "2.0.0");
    assert_eq!(info_v2.reload_count, 1);
    assert_eq!(info_v2.last_state_bytes, 8);
    assert!(!old_copy_path.exists(), "old staged copy should be removed");
    assert_ne!(info_v2.loaded_copy_path, old_copy_path);
    assert!(info_v2.loaded_copy_path.exists());

    for _ in 0..2 {
        host.tick_plugin(id, &mut mock, 1.0 / 60.0).expect("tick v2");
    }
    assert_eq!(mock.logs_info, vec!["v1 started", "v2 started"]);
    assert_eq!(mock.position, Vec3::new(23.0, 0.0, 0.0));
    assert_eq!(
        mock.emitted_signals.last(),
        Some(&("counter".to_string(), ScriptValue::Float(5.0)))
    );

    let new_copy_path = info_v2.loaded_copy_path;
    assert!(host.unload_plugin(id));
    assert!(!host.unload_plugin(id));
    assert!(!new_copy_path.exists());
    assert!(host.plugins().is_empty());
}

#[test]
fn poll_hot_reload_detects_mtime_and_size_change() {
    let tmp = TempDir::new("aether_poll_reload");
    let lib_path = tmp.path().join(shared_library_filename("poll_test"));

    compile_cdylib(
        tmp.path(),
        "poll_v1",
        &raw_plugin_source("1.0.0", 1.0, "p1", ""),
        &lib_path,
    );

    let mut host = PluginHost::new();
    let id = host.load_plugin(&lib_path).expect("load poll v1");
    assert!(host.poll_hot_reload().is_empty());

    // Ensure filesystem timestamp advances even on coarse-granularity filesystems.
    thread::sleep(Duration::from_millis(25));
    compile_cdylib(
        tmp.path(),
        "poll_v2",
        &raw_plugin_source("2.1.0", 5.0, "p2", "changed_binary_payload_1234567890"),
        &lib_path,
    );

    let results = host.poll_hot_reload();
    assert_eq!(results.len(), 1);
    let event = results.into_iter().next().unwrap().expect("poll reload ok");
    assert_eq!(event.id, id);
    assert_eq!(event.new_version, "2.1.0");
    assert_eq!(event.reload_count, 1);

    assert!(host.poll_hot_reload().is_empty());
}

#[test]
fn disabled_plugin_skips_ticks_and_unknown_id_errors() {
    let tmp = TempDir::new("aether_disable_test");
    let lib_path = tmp.path().join(shared_library_filename("disable_test"));
    compile_cdylib(
        tmp.path(),
        "disable_v1",
        &raw_plugin_source("1.0.0", 2.0, "started", ""),
        &lib_path,
    );

    let mut host = PluginHost::new();
    let id = host.load_plugin(&lib_path).expect("load plugin");
    let mut mock = MockScriptHost::default();

    host.set_enabled(id, false);
    assert!(host.tick_all(&mut mock, 0.016).is_empty());
    assert_eq!(mock.position, Vec3::ZERO);
    assert!(mock.logs_info.is_empty());

    host.set_enabled(id, true);
    assert!(host.tick_all(&mut mock, 0.016).is_empty());
    assert_eq!(mock.position, Vec3::new(2.0, 0.0, 0.0));

    let err = host.tick_plugin(PluginId(999), &mut mock, 0.016).unwrap_err();
    assert!(matches!(err, PluginError::PluginNotFound(PluginId(999))));
}

#[test]
fn rebuild_plugin_crate_reports_error_for_missing_package() {
    let tmp = TempDir::new("aether_rebuild_err");
    fs::write(
        tmp.path().join("Cargo.toml"),
        "[workspace]\nresolver = \"2\"\nmembers = []\n",
    )
    .unwrap();
    let err = rebuild_plugin_crate(tmp.path(), "nonexistent-aether-plugin").unwrap_err();
    assert!(matches!(err, PluginError::BuildFailed { .. }), "got {err:?}");
}

#[derive(Default)]
struct PanickingMacroPlugin {
    calls: u32,
}

impl AetherGameplayPlugin for PanickingMacroPlugin {
    fn name(&self) -> &str {
        "PanicTest"
    }

    fn version(&self) -> &str {
        "0.1.0"
    }

    fn author(&self) -> &str {
        "TestSuite"
    }

    fn on_start(&mut self, ctx: &mut PluginContext<'_>) {
        ctx.log_info("macro plugin started");
    }

    fn on_update(&mut self, _ctx: &mut PluginContext<'_>, _dt: f32) {
        self.calls += 1;
        panic!("boom inside plugin update");
    }

    fn serialize_state(&self) -> Vec<u8> {
        self.calls.to_le_bytes().to_vec()
    }

    fn deserialize_state(&mut self, bytes: &[u8]) {
        if let Ok(arr) = bytes.try_into() {
            self.calls = u32::from_le_bytes(arr);
        }
    }
}

export_aether_plugin!(PanickingMacroPlugin);

#[test]
fn export_macro_catches_panics_and_round_trips_state() {
    let desc_ptr = aether_plugin_entry();
    assert!(!desc_ptr.is_null());
    let desc = unsafe { &*desc_ptr };
    assert_eq!(desc.abi_version, AETHER_PLUGIN_ABI_VERSION);
    assert_eq!(unsafe { desc.name.as_str_lossy() }, "PanicTest");
    assert_eq!(unsafe { desc.version.as_str_lossy() }, "0.1.0");
    assert_eq!(unsafe { desc.author.as_str_lossy() }, "TestSuite");

    let instance = (desc.create_fn)();
    assert!(!instance.is_null());

    let mut mock = MockScriptHost::default();
    let mut state = aether_plugin::abi::PluginHostCallbacks {
        ctx: std::ptr::null_mut(),
        log_info: noop_log,
        log_warn: noop_log,
        log_error: noop_log,
        get_position: noop_get_pos,
        set_position: noop_set_pos,
        translate: noop_set_pos,
        rotate_euler_deg: noop_set_pos,
        set_scale: noop_set_pos,
        emit_signal_f32: noop_emit,
        is_key_down: noop_key,
        elapsed_time: noop_time,
    };

    // Pass real host callbacks through a tiny local bridge so we observe the caught panic log.
    struct LocalCtx<'a>(&'a mut MockScriptHost);
    extern "C" fn local_info(ctx: *mut std::ffi::c_void, msg: AetherStringView) {
        unsafe {
            let local = &mut *ctx.cast::<LocalCtx<'_>>();
            local.0.logs_info.push(msg.as_str_lossy().into_owned());
        }
    }
    extern "C" fn local_err(ctx: *mut std::ffi::c_void, msg: AetherStringView) {
        unsafe {
            let local = &mut *ctx.cast::<LocalCtx<'_>>();
            local.0.logs_error.push(msg.as_str_lossy().into_owned());
        }
    }
    let mut local = LocalCtx(&mut mock);
    state.ctx = (&mut local as *mut LocalCtx<'_>).cast();
    state.log_info = local_info;
    state.log_error = local_err;

    (desc.on_start_fn)(instance, &state);
    (desc.on_update_fn)(instance, &state, 0.016);

    assert_eq!(mock.logs_info, vec!["macro plugin started"]);
    assert_eq!(mock.logs_error, vec!["boom inside plugin update"]);

    let buf = (desc.serialize_state_fn)(instance.cast_const());
    let saved = unsafe { buf.as_bytes().to_vec() };
    (desc.free_state_fn)(buf);
    assert_eq!(saved, 1u32.to_le_bytes().to_vec());

    let restored = (desc.create_fn)();
    (desc.deserialize_state_fn)(restored, saved.as_ptr(), saved.len());
    let buf2 = (desc.serialize_state_fn)(restored.cast_const());
    let saved2 = unsafe { buf2.as_bytes().to_vec() };
    (desc.free_state_fn)(buf2);
    assert_eq!(saved2, saved);

    (desc.destroy_fn)(restored);
    (desc.destroy_fn)(instance);
}

extern "C" fn noop_log(_: *mut std::ffi::c_void, _: AetherStringView) {}
extern "C" fn noop_get_pos(_: *mut std::ffi::c_void) -> AetherVec3 {
    AetherVec3::ZERO
}
extern "C" fn noop_set_pos(_: *mut std::ffi::c_void, _: AetherVec3) {}
extern "C" fn noop_emit(_: *mut std::ffi::c_void, _: AetherStringView, _: f32) {}
extern "C" fn noop_key(_: *mut std::ffi::c_void, _: AetherStringView) -> bool {
    false
}
extern "C" fn noop_time(_: *mut std::ffi::c_void) -> f32 {
    0.0
}
