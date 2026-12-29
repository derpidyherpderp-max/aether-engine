//! Aether Engine core crate: ECS integration, scheduler, reflection, signals, time, input, profiler.

pub mod id;
pub mod input;
pub mod input_map;
pub mod profiler;
pub mod reflect;
pub mod schedule;
pub mod signals;
pub mod time;

pub use glam;
pub use hecs;
pub use uuid;

pub use id::EntityGuid;
pub use input::{GamepadAxis, GamepadButton, InputState, KeyCode, MouseButton};
pub use input_map::{
    binding_display_label, ActionKind, AxisDir, InputActionDef, InputBinding, InputConflict,
    InputMap, InputMapError,
};
pub use profiler::{
    ConsoleLogBuffer, FlameSpan, FlamegraphFrame, FrameProfiler, GpuPassTiming, LogEntry, LogLevel,
    ScopeGuard, SpanCategory,
};
pub use reflect::{FieldMeta, FieldValue, FieldWidget, Reflect, TypeRegistration, TypeRegistry};
pub use schedule::{Schedule, Stage, SystemAccess, SystemContext};
pub use signals::{SignalBus, SignalEvent, SignalPayload};
pub use time::EngineTime;
