//! String-named and strongly typed event signal bus.

use crate::id::EntityGuid;
use glam::{Vec2, Vec3};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::Arc;

/// Payload carried by a named [`SignalEvent`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum SignalPayload {
    #[default]
    None,
    Bool(bool),
    Int(i64),
    Float(f32),
    Vec2(Vec2),
    Vec3(Vec3),
    String(String),
    Entity(EntityGuid),
}

/// Named signal emitted across gameplay, scripts, blueprints, and editor systems.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SignalEvent {
    pub name: String,
    pub sender: Option<EntityGuid>,
    pub payload: SignalPayload,
}

impl SignalEvent {
    pub fn new(
        name: impl Into<String>,
        sender: Option<EntityGuid>,
        payload: SignalPayload,
    ) -> Self {
        Self {
            name: name.into(),
            sender,
            payload,
        }
    }
}

type SignalCallback = Arc<dyn Fn(&SignalEvent) + Send + Sync>;

trait AnyTypedQueue: Send + Sync {
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn len(&self) -> usize;
    fn clear(&mut self);
}

impl<T: Send + Sync + 'static> AnyTypedQueue for Vec<T> {
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn len(&self) -> usize {
        Vec::len(self)
    }

    fn clear(&mut self) {
        Vec::clear(self);
    }
}

#[derive(Default)]
struct SignalBusInner {
    events: Vec<SignalEvent>,
    subscribers: HashMap<String, Vec<SignalCallback>>,
    typed_queues: HashMap<TypeId, Box<dyn AnyTypedQueue>>,
}

/// Thread-safe event bus supporting named string signals, subscribers, and typed queues.
///
/// Uses internal synchronization so parallel schedule systems can emit signals through `&SignalBus`.
#[derive(Default)]
pub struct SignalBus {
    inner: Mutex<SignalBusInner>,
}

impl SignalBus {
    /// Creates an empty signal bus.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a callback invoked immediately when a signal with `name` is emitted.
    ///
    /// Callbacks run outside the internal mutex so they may safely emit follow-up signals.
    pub fn subscribe(
        &self,
        name: impl Into<String>,
        callback: impl Fn(&SignalEvent) + Send + Sync + 'static,
    ) {
        let mut inner = self.inner.lock();
        inner
            .subscribers
            .entry(name.into())
            .or_default()
            .push(Arc::new(callback));
    }

    /// Emits a named signal into the queue and invokes matching subscribers.
    pub fn emit(
        &self,
        name: impl Into<String>,
        sender: Option<EntityGuid>,
        payload: SignalPayload,
    ) {
        self.emit_event(SignalEvent::new(name, sender, payload));
    }

    /// Emits a pre-built [`SignalEvent`] into the queue and invokes matching subscribers.
    pub fn emit_event(&self, event: SignalEvent) {
        let callbacks = {
            let mut inner = self.inner.lock();
            let cbs = inner.subscribers.get(&event.name).cloned();
            inner.events.push(event.clone());
            cbs
        };

        if let Some(cbs) = callbacks {
            for cb in cbs {
                cb(&event);
            }
        }
    }

    /// Drains all queued named signals in emission order.
    pub fn drain(&self) -> Vec<SignalEvent> {
        let mut inner = self.inner.lock();
        std::mem::take(&mut inner.events)
    }

    /// Returns a cloned snapshot of queued named signals without removing them.
    pub fn peek(&self) -> Vec<SignalEvent> {
        self.inner.lock().events.clone()
    }

    /// Number of queued named signals awaiting drain.
    pub fn len(&self) -> usize {
        self.inner.lock().events.len()
    }

    /// Returns `true` if no named signals are queued.
    pub fn is_empty(&self) -> bool {
        self.inner.lock().events.is_empty()
    }

    /// Clears queued named signals and all typed queues while keeping subscribers registered.
    pub fn clear(&self) {
        let mut inner = self.inner.lock();
        inner.events.clear();
        for queue in inner.typed_queues.values_mut() {
            queue.clear();
        }
    }

    /// Clears all registered callback subscribers.
    pub fn clear_subscribers(&self) {
        self.inner.lock().subscribers.clear();
    }

    /// Enqueues a strongly typed event of type `T`.
    pub fn emit_typed<T: Send + Sync + 'static>(&self, event: T) {
        let mut inner = self.inner.lock();
        let entry = inner
            .typed_queues
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Box::new(Vec::<T>::new()));
        if let Some(vec) = entry.as_any_mut().downcast_mut::<Vec<T>>() {
            vec.push(event);
        }
    }

    /// Drains all queued events of type `T` in emission order.
    pub fn drain_typed<T: 'static>(&self) -> Vec<T> {
        let mut inner = self.inner.lock();
        let Some(entry) = inner.typed_queues.get_mut(&TypeId::of::<T>()) else {
            return Vec::new();
        };
        if let Some(vec) = entry.as_any_mut().downcast_mut::<Vec<T>>() {
            std::mem::take(vec)
        } else {
            Vec::new()
        }
    }

    /// Returns the number of queued typed events for type `T`.
    pub fn typed_len<T: 'static>(&self) -> usize {
        let inner = self.inner.lock();
        inner
            .typed_queues
            .get(&TypeId::of::<T>())
            .map_or(0, |q| q.len())
    }
}
