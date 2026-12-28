use crate::host::ScriptHost;

/// Trait for compiled native Rust gameplay scripts attached to scene entities.
pub trait NativeScript: Send + Sync {
    fn on_start(&mut self, _host: &mut dyn ScriptHost) {}
    fn on_update(&mut self, _host: &mut dyn ScriptHost) {}
    fn on_fixed_update(&mut self, _host: &mut dyn ScriptHost) {}
}
