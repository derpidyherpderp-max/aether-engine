//! Aether Engine scripting crate: Aether Blueprints visual node compiler/VM, Rhai hot-reload runtime, NativeScript trait.

pub mod blueprint;
pub mod host;
pub mod native;
pub mod rhai_runtime;

pub use blueprint::{
    compile_blueprint, BlueprintError, BlueprintGraph, BlueprintInstance, BlueprintProgram,
    BlueprintVm, BpEdge, BpEvent, BpNode, BpNodeKind, BpOp, BpPin, CompileDiagnostic, EdgeId,
    NodeId, PinDirection, PinId, PinType, RuntimeError,
};
pub use host::{MockScriptHost, ScriptHost, ScriptValue};
pub use native::NativeScript;
pub use rhai_runtime::{RhaiScriptRuntime, SceneCmd, ScriptCtx, ScriptDiagnostic};
