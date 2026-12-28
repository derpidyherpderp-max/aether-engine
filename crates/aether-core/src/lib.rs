//! Aether Engine core crate: ECS integration, scheduler, reflection, signals, time, input, profiler.

pub mod id;
pub mod input;
pub mod profiler;
pub mod reflect;
pub mod schedule;
pub mod signals;
pub mod time;

pub use glam;
pub use hecs;
pub use uuid;

pub use id::EntityGuid;
pub use input::{InputState, KeyCode, MouseButton};
pub use profiler::{ConsoleLogBuffer, FrameProfiler, LogEntry, LogLevel, ScopeGuard};
pub use reflect::{FieldMeta, FieldValue, FieldWidget, Reflect, TypeRegistration, TypeRegistry};
pub use schedule::{Schedule, Stage, SystemAccess, SystemContext};
pub use signals::{SignalBus, SignalEvent, SignalPayload};
pub use time::EngineTime;
