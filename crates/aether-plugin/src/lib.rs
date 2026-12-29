//! Native Rust hot-reloadable gameplay `dylib` plugin ABI and host.

pub mod abi;
pub mod host;

pub use abi::{
    with_script_host, AetherGameplayPlugin, AetherPluginDescriptor, AetherStringView, AetherVec3,
    PluginContext, PluginHostCallbacks, PluginStateBuffer, AETHER_PLUGIN_ABI_VERSION,
    AETHER_PLUGIN_ENTRY_SYMBOL,
};
pub use host::{
    rebuild_plugin_crate, shared_library_filename, PluginError, PluginHost, PluginId, PluginInfo,
    PluginReloadEvent, PluginStatus,
};
