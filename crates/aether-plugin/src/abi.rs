//! Stable C ABI types, safe Rust authoring SDK, and export macro for native gameplay plugins.

use aether_scripting::{ScriptHost, ScriptValue};
use glam::Vec3;
use std::borrow::Cow;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

/// Current binary interface version checked by [`crate::host::PluginHost`] on load.
pub const AETHER_PLUGIN_ABI_VERSION: u32 = 1;

/// Null-terminated C symbol exported by every native Aether gameplay plugin library.
pub const AETHER_PLUGIN_ENTRY_SYMBOL: &[u8] = b"aether_plugin_entry\0";

/// Signature of the exported plugin entry point symbol.
pub type PluginEntryFn = unsafe extern "C" fn() -> *const AetherPluginDescriptor;

/// Non-owning UTF-8 byte view passed across the C plugin ABI.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct AetherStringView {
    pub ptr: *const u8,
    pub len: usize,
}

impl Default for AetherStringView {
    fn default() -> Self {
        Self::empty()
    }
}

impl AetherStringView {
    /// Returns an empty string view backed by a null pointer.
    pub const fn empty() -> Self {
        Self {
            ptr: ptr::null(),
            len: 0,
        }
    }

    /// Creates a view borrowing the bytes of `s` without copying.
    #[allow(clippy::should_implement_trait)]
    pub const fn from_str(s: &str) -> Self {
        Self {
            ptr: s.as_ptr(),
            len: s.len(),
        }
    }

    /// Returns `true` when the pointer is null or the byte length is zero.
    pub const fn is_empty(&self) -> bool {
        self.ptr.is_null() || self.len == 0
    }

    /// Interprets the referenced bytes as UTF-8, replacing invalid sequences with U+FFFD.
    ///
    /// # Safety
    /// If `self.ptr` is non-null and `self.len > 0`, `self.ptr` must be valid for reads of
    /// `self.len` contiguous initialized bytes for the lifetime of the returned borrow.
    pub unsafe fn as_str_lossy(&self) -> Cow<'_, str> {
        if self.ptr.is_null() || self.len == 0 {
            return Cow::Borrowed("");
        }
        let bytes = slice::from_raw_parts(self.ptr, self.len);
        String::from_utf8_lossy(bytes)
    }
}

/// C-ABI 3D vector matching [`glam::Vec3`] layout.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct AetherVec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl AetherVec3 {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);

    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
}

impl From<Vec3> for AetherVec3 {
    fn from(v: Vec3) -> Self {
        Self {
            x: v.x,
            y: v.y,
            z: v.z,
        }
    }
}

impl From<AetherVec3> for Vec3 {
    fn from(v: AetherVec3) -> Self {
        Self::new(v.x, v.y, v.z)
    }
}

/// Owned byte buffer returned by plugin state serialization and freed by the plugin allocator.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct PluginStateBuffer {
    pub ptr: *mut u8,
    pub len: usize,
    pub cap: usize,
}

impl Default for PluginStateBuffer {
    fn default() -> Self {
        Self::empty()
    }
}

impl PluginStateBuffer {
    /// Returns an empty state buffer with no heap allocation.
    pub const fn empty() -> Self {
        Self {
            ptr: ptr::null_mut(),
            len: 0,
            cap: 0,
        }
    }

    /// Transfers ownership of `bytes` into a C-ABI buffer without copying.
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        if bytes.is_empty() && bytes.capacity() == 0 {
            return Self::empty();
        }
        let mut bytes = ManuallyDrop::new(bytes);
        Self {
            ptr: bytes.as_mut_ptr(),
            len: bytes.len(),
            cap: bytes.capacity(),
        }
    }

    /// Borrows the serialized byte slice stored in this buffer.
    ///
    /// # Safety
    /// If `self.ptr` is non-null and `self.len > 0`, `self.ptr` must be valid for reads of
    /// `self.len` contiguous initialized bytes.
    pub unsafe fn as_bytes(&self) -> &[u8] {
        if self.ptr.is_null() || self.len == 0 {
            return &[];
        }
        slice::from_raw_parts(self.ptr, self.len)
    }

    /// Reconstructs the backing `Vec<u8>` so it is dropped using the originating allocator.
    ///
    /// # Safety
    /// Must only be called once, inside the same binary/allocator that called [`Self::from_vec`].
    pub unsafe fn into_vec(self) -> Vec<u8> {
        if self.ptr.is_null() || self.cap == 0 {
            return Vec::new();
        }
        Vec::from_raw_parts(self.ptr, self.len, self.cap)
    }
}

/// Table of host engine callbacks passed to plugin lifecycle functions for a single invocation.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct PluginHostCallbacks {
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
}

/// Descriptor returned by `aether_plugin_entry` describing metadata and ABI entry points.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct AetherPluginDescriptor {
    pub abi_version: u32,
    pub name: AetherStringView,
    pub version: AetherStringView,
    pub author: AetherStringView,
    pub create_fn: extern "C" fn() -> *mut c_void,
    pub destroy_fn: extern "C" fn(instance: *mut c_void),
    pub on_start_fn: extern "C" fn(instance: *mut c_void, host: *const PluginHostCallbacks),
    pub on_update_fn:
        extern "C" fn(instance: *mut c_void, host: *const PluginHostCallbacks, dt: f32),
    pub serialize_state_fn: extern "C" fn(instance: *const c_void) -> PluginStateBuffer,
    pub deserialize_state_fn: extern "C" fn(instance: *mut c_void, ptr: *const u8, len: usize),
    pub free_state_fn: extern "C" fn(buf: PluginStateBuffer),
}

/// Safe authoring wrapper over [`PluginHostCallbacks`] for a single plugin callback invocation.
pub struct PluginContext<'a> {
    callbacks: &'a PluginHostCallbacks,
}

impl<'a> PluginContext<'a> {
    /// Wraps a borrowed host callback table.
    ///
    /// # Safety
    /// `callbacks.ctx` must remain valid for `'a` and satisfy the preconditions expected by
    /// every function pointer in `callbacks`.
    pub unsafe fn from_callbacks(callbacks: &'a PluginHostCallbacks) -> Self {
        Self { callbacks }
    }

    pub fn log_info(&mut self, msg: &str) {
        (self.callbacks.log_info)(self.callbacks.ctx, AetherStringView::from_str(msg));
    }

    pub fn log_warn(&mut self, msg: &str) {
        (self.callbacks.log_warn)(self.callbacks.ctx, AetherStringView::from_str(msg));
    }

    pub fn log_error(&mut self, msg: &str) {
        (self.callbacks.log_error)(self.callbacks.ctx, AetherStringView::from_str(msg));
    }

    pub fn get_position(&self) -> Vec3 {
        (self.callbacks.get_position)(self.callbacks.ctx).into()
    }

    pub fn set_position(&mut self, pos: Vec3) {
        (self.callbacks.set_position)(self.callbacks.ctx, pos.into());
    }

    pub fn translate(&mut self, delta: Vec3) {
        (self.callbacks.translate)(self.callbacks.ctx, delta.into());
    }

    pub fn rotate_euler_deg(&mut self, delta_deg: Vec3) {
        (self.callbacks.rotate_euler_deg)(self.callbacks.ctx, delta_deg.into());
    }

    pub fn set_scale(&mut self, scale: Vec3) {
        (self.callbacks.set_scale)(self.callbacks.ctx, scale.into());
    }

    pub fn emit_signal_f32(&mut self, name: &str, value: f32) {
        (self.callbacks.emit_signal_f32)(
            self.callbacks.ctx,
            AetherStringView::from_str(name),
            value,
        );
    }

    pub fn is_key_down(&self, key: &str) -> bool {
        (self.callbacks.is_key_down)(self.callbacks.ctx, AetherStringView::from_str(key))
    }

    pub fn elapsed_time(&self) -> f32 {
        (self.callbacks.elapsed_time)(self.callbacks.ctx)
    }
}

/// Trait implemented by native Rust hot-reloadable gameplay plugins.
pub trait AetherGameplayPlugin: Send + 'static {
    fn name(&self) -> &str;
    fn version(&self) -> &str;
    fn author(&self) -> &str;

    /// Called on the first tick after initial load and after each hot-reload (post-deserialize).
    fn on_start(&mut self, _ctx: &mut PluginContext<'_>) {}

    /// Called once per simulation tick while the plugin is enabled.
    fn on_update(&mut self, ctx: &mut PluginContext<'_>, dt: f32);

    /// Serializes plugin state prior to unloading the old library during hot-reload.
    fn serialize_state(&self) -> Vec<u8> {
        Vec::new()
    }

    /// Restores plugin state produced by the previous revision during hot-reload.
    fn deserialize_state(&mut self, _bytes: &[u8]) {}
}

/// Thin-pointer wrapper storing a mutable [`ScriptHost`] trait object for C ABI callbacks.
pub(crate) struct HostCallbackState<'a> {
    host: &'a mut dyn ScriptHost,
}

impl<'a> HostCallbackState<'a> {
    pub(crate) fn new(host: &'a mut dyn ScriptHost) -> Self {
        Self { host }
    }

    pub(crate) fn callbacks(&mut self) -> PluginHostCallbacks {
        PluginHostCallbacks {
            ctx: (self as *mut Self).cast::<c_void>(),
            log_info: cb_log_info,
            log_warn: cb_log_warn,
            log_error: cb_log_error,
            get_position: cb_get_position,
            set_position: cb_set_position,
            translate: cb_translate,
            rotate_euler_deg: cb_rotate_euler_deg,
            set_scale: cb_set_scale,
            emit_signal_f32: cb_emit_signal_f32,
            is_key_down: cb_is_key_down,
            elapsed_time: cb_elapsed_time,
        }
    }
}

/// Invokes `f` with a safe [`PluginContext`] backed by any [`ScriptHost`].
pub fn with_script_host<R>(
    host: &mut dyn ScriptHost,
    f: impl FnOnce(&mut PluginContext<'_>) -> R,
) -> R {
    let mut state = HostCallbackState::new(host);
    let callbacks = state.callbacks();
    // SAFETY: `state` outlives `callbacks` and `ctx` for the full duration of `f`.
    let mut ctx = unsafe { PluginContext::from_callbacks(&callbacks) };
    f(&mut ctx)
}

unsafe fn with_state_mut<R>(
    ctx: *mut c_void,
    default: R,
    f: impl FnOnce(&mut dyn ScriptHost) -> R,
) -> R {
    if ctx.is_null() {
        return default;
    }
    let state = &mut *ctx.cast::<HostCallbackState<'_>>();
    catch_unwind(AssertUnwindSafe(|| f(state.host))).unwrap_or(default)
}

extern "C" fn cb_log_info(ctx: *mut c_void, msg: AetherStringView) {
    // SAFETY: `ctx` is created by `HostCallbackState::callbacks`; `msg` is valid for this call.
    unsafe {
        with_state_mut(ctx, (), |host| {
            let text = msg.as_str_lossy();
            host.log_info(&text);
        });
    }
}

extern "C" fn cb_log_warn(ctx: *mut c_void, msg: AetherStringView) {
    unsafe {
        with_state_mut(ctx, (), |host| {
            let text = msg.as_str_lossy();
            host.log_warn(&text);
        });
    }
}

extern "C" fn cb_log_error(ctx: *mut c_void, msg: AetherStringView) {
    unsafe {
        with_state_mut(ctx, (), |host| {
            let text = msg.as_str_lossy();
            host.log_error(&text);
        });
    }
}

extern "C" fn cb_get_position(ctx: *mut c_void) -> AetherVec3 {
    unsafe { with_state_mut(ctx, AetherVec3::ZERO, |host| host.get_position().into()) }
}

extern "C" fn cb_set_position(ctx: *mut c_void, pos: AetherVec3) {
    unsafe {
        with_state_mut(ctx, (), |host| host.set_position(pos.into()));
    }
}

extern "C" fn cb_translate(ctx: *mut c_void, delta: AetherVec3) {
    unsafe {
        with_state_mut(ctx, (), |host| host.translate(delta.into()));
    }
}

extern "C" fn cb_rotate_euler_deg(ctx: *mut c_void, delta_deg: AetherVec3) {
    unsafe {
        with_state_mut(ctx, (), |host| host.rotate_euler_deg(delta_deg.into()));
    }
}

extern "C" fn cb_set_scale(ctx: *mut c_void, scale: AetherVec3) {
    unsafe {
        with_state_mut(ctx, (), |host| host.set_scale(scale.into()));
    }
}

extern "C" fn cb_emit_signal_f32(ctx: *mut c_void, name: AetherStringView, value: f32) {
    unsafe {
        with_state_mut(ctx, (), |host| {
            let sig = name.as_str_lossy();
            host.emit_signal(&sig, ScriptValue::Float(value));
        });
    }
}

extern "C" fn cb_is_key_down(ctx: *mut c_void, key: AetherStringView) -> bool {
    unsafe {
        with_state_mut(ctx, false, |host| {
            let k = key.as_str_lossy();
            host.is_key_down(&k)
        })
    }
}

extern "C" fn cb_elapsed_time(ctx: *mut c_void) -> f32 {
    unsafe { with_state_mut(ctx, 0.0, |host| host.elapsed_time()) }
}

/// Wrapper allowing [`AetherPluginDescriptor`] to reside in a `static` inside `export_aether_plugin!`.
#[doc(hidden)]
#[repr(transparent)]
pub struct SyncPluginDescriptor(pub AetherPluginDescriptor);

// SAFETY: Metadata pointers refer to immutable leaked static strings and function pointers are
// stateless `extern "C"` trampolines.
unsafe impl Send for SyncPluginDescriptor {}
unsafe impl Sync for SyncPluginDescriptor {}

#[doc(hidden)]
pub fn build_sync_descriptor<T: AetherGameplayPlugin + Default>(
    create_fn: extern "C" fn() -> *mut c_void,
    destroy_fn: extern "C" fn(*mut c_void),
    on_start_fn: extern "C" fn(*mut c_void, *const PluginHostCallbacks),
    on_update_fn: extern "C" fn(*mut c_void, *const PluginHostCallbacks, f32),
    serialize_state_fn: extern "C" fn(*const c_void) -> PluginStateBuffer,
    deserialize_state_fn: extern "C" fn(*mut c_void, *const u8, usize),
    free_state_fn: extern "C" fn(PluginStateBuffer),
) -> SyncPluginDescriptor {
    let proto = T::default();
    let name: &'static str = Box::leak(proto.name().to_owned().into_boxed_str());
    let version: &'static str = Box::leak(proto.version().to_owned().into_boxed_str());
    let author: &'static str = Box::leak(proto.author().to_owned().into_boxed_str());
    SyncPluginDescriptor(AetherPluginDescriptor {
        abi_version: AETHER_PLUGIN_ABI_VERSION,
        name: AetherStringView::from_str(name),
        version: AetherStringView::from_str(version),
        author: AetherStringView::from_str(author),
        create_fn,
        destroy_fn,
        on_start_fn,
        on_update_fn,
        serialize_state_fn,
        deserialize_state_fn,
        free_state_fn,
    })
}

#[doc(hidden)]
pub fn format_panic_payload(payload: &(dyn std::any::Any + Send)) -> &'static str {
    if let Some(s) = payload.downcast_ref::<&'static str>() {
        s
    } else if let Some(s) = payload.downcast_ref::<String>() {
        if s.is_empty() {
            "plugin panicked"
        } else {
            "plugin panicked (see host stderr/logs)"
        }
    } else {
        "plugin panicked"
    }
}

/// Exports an [`AetherGameplayPlugin`] implementation via `aether_plugin_entry`.
///
/// Every generated `extern "C"` trampoline wraps plugin code in [`std::panic::catch_unwind`]
/// so panics never unwind across the C ABI boundary.
#[macro_export]
macro_rules! export_aether_plugin {
    ($plugin_ty:ty) => {
        #[no_mangle]
        pub extern "C" fn aether_plugin_entry() -> *const $crate::abi::AetherPluginDescriptor {
            extern "C" fn create_instance() -> *mut ::core::ffi::c_void {
                match ::std::panic::catch_unwind(|| {
                    let instance: $plugin_ty = <$plugin_ty as ::core::default::Default>::default();
                    ::std::boxed::Box::into_raw(::std::boxed::Box::new(instance))
                        .cast::<::core::ffi::c_void>()
                }) {
                    ::core::result::Result::Ok(ptr) => ptr,
                    ::core::result::Result::Err(_) => ::core::ptr::null_mut(),
                }
            }

            extern "C" fn destroy_instance(instance: *mut ::core::ffi::c_void) {
                if instance.is_null() {
                    return;
                }
                let _ = ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| {
                    // SAFETY: `instance` was allocated by `create_instance` with `Box::into_raw`.
                    unsafe {
                        ::core::mem::drop(::std::boxed::Box::from_raw(
                            instance.cast::<$plugin_ty>(),
                        ));
                    }
                }));
            }

            extern "C" fn on_start(
                instance: *mut ::core::ffi::c_void,
                host: *const $crate::abi::PluginHostCallbacks,
            ) {
                if instance.is_null() || host.is_null() {
                    return;
                }
                // SAFETY: Host guarantees both pointers are valid for the duration of this call.
                let res = ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| unsafe {
                    let plugin = &mut *instance.cast::<$plugin_ty>();
                    let mut ctx = $crate::abi::PluginContext::from_callbacks(&*host);
                    <$plugin_ty as $crate::abi::AetherGameplayPlugin>::on_start(plugin, &mut ctx);
                }));
                if let ::core::result::Result::Err(err) = res {
                    let msg = $crate::abi::format_panic_payload(err.as_ref());
                    unsafe {
                        let mut ctx = $crate::abi::PluginContext::from_callbacks(&*host);
                        ctx.log_error(msg);
                    }
                }
            }

            extern "C" fn on_update(
                instance: *mut ::core::ffi::c_void,
                host: *const $crate::abi::PluginHostCallbacks,
                dt: f32,
            ) {
                if instance.is_null() || host.is_null() {
                    return;
                }
                // SAFETY: Host guarantees both pointers are valid for the duration of this call.
                let res = ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| unsafe {
                    let plugin = &mut *instance.cast::<$plugin_ty>();
                    let mut ctx = $crate::abi::PluginContext::from_callbacks(&*host);
                    <$plugin_ty as $crate::abi::AetherGameplayPlugin>::on_update(
                        plugin, &mut ctx, dt,
                    );
                }));
                if let ::core::result::Result::Err(err) = res {
                    let msg = $crate::abi::format_panic_payload(err.as_ref());
                    unsafe {
                        let mut ctx = $crate::abi::PluginContext::from_callbacks(&*host);
                        ctx.log_error(msg);
                    }
                }
            }

            extern "C" fn serialize_state(
                instance: *const ::core::ffi::c_void,
            ) -> $crate::abi::PluginStateBuffer {
                if instance.is_null() {
                    return $crate::abi::PluginStateBuffer::empty();
                }
                // SAFETY: Host guarantees `instance` is a valid pointer produced by `create_instance`.
                match ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| unsafe {
                    let plugin = &*instance.cast::<$plugin_ty>();
                    let bytes =
                        <$plugin_ty as $crate::abi::AetherGameplayPlugin>::serialize_state(plugin);
                    $crate::abi::PluginStateBuffer::from_vec(bytes)
                })) {
                    ::core::result::Result::Ok(buf) => buf,
                    ::core::result::Result::Err(_) => $crate::abi::PluginStateBuffer::empty(),
                }
            }

            extern "C" fn deserialize_state(
                instance: *mut ::core::ffi::c_void,
                ptr: *const u8,
                len: usize,
            ) {
                if instance.is_null() || ptr.is_null() || len == 0 {
                    return;
                }
                // SAFETY: Host guarantees `instance` and `[ptr; len]` are valid for this call.
                let _ = ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| unsafe {
                    let plugin = &mut *instance.cast::<$plugin_ty>();
                    let bytes = ::core::slice::from_raw_parts(ptr, len);
                    <$plugin_ty as $crate::abi::AetherGameplayPlugin>::deserialize_state(
                        plugin, bytes,
                    );
                }));
            }

            extern "C" fn free_state(buf: $crate::abi::PluginStateBuffer) {
                let _ = ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| {
                    // SAFETY: Buffer originated from `serialize_state` inside this plugin library.
                    unsafe {
                        ::core::mem::drop(buf.into_vec());
                    }
                }));
            }

            static DESCRIPTOR: ::std::sync::OnceLock<
                ::core::option::Option<$crate::abi::SyncPluginDescriptor>,
            > = ::std::sync::OnceLock::new();

            let entry = DESCRIPTOR.get_or_init(|| {
                ::std::panic::catch_unwind(|| {
                    $crate::abi::build_sync_descriptor::<$plugin_ty>(
                        create_instance,
                        destroy_instance,
                        on_start,
                        on_update,
                        serialize_state,
                        deserialize_state,
                        free_state,
                    )
                })
                .ok()
            });

            match entry {
                ::core::option::Option::Some(sync_desc) => &sync_desc.0,
                ::core::option::Option::None => ::core::ptr::null(),
            }
        }
    };
}
