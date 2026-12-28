//! Frame performance profiler and thread-safe bounded console log buffer.

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

const FRAME_HISTORY_LEN: usize = 240;
const DEFAULT_LOG_CAPACITY: usize = 2000;

/// Per-frame timing ring buffer, named scope timings, and render/scene counters.
#[derive(Clone, Debug)]
pub struct FrameProfiler {
    frame_times_ms: [f32; FRAME_HISTORY_LEN],
    frame_index: usize,
    frame_count: usize,
    scopes: HashMap<String, f32>,
    pub entity_count: usize,
    pub draw_calls: u32,
    pub triangles: u64,
}

impl Default for FrameProfiler {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameProfiler {
    /// Creates a new profiler with a 240-frame history buffer.
    pub fn new() -> Self {
        Self {
            frame_times_ms: [0.0; FRAME_HISTORY_LEN],
            frame_index: 0,
            frame_count: 0,
            scopes: HashMap::new(),
            entity_count: 0,
            draw_calls: 0,
            triangles: 0,
        }
    }

    /// Records a frame duration in milliseconds into the 240-frame ring buffer.
    pub fn record_frame_ms(&mut self, ms: f32) {
        let clamped = if ms.is_finite() && ms >= 0.0 { ms } else { 0.0 };
        self.frame_times_ms[self.frame_index] = clamped;
        self.frame_index = (self.frame_index + 1) % FRAME_HISTORY_LEN;
        if self.frame_count < FRAME_HISTORY_LEN {
            self.frame_count += 1;
        }
    }

    /// Returns recorded frame durations ordered oldest to newest.
    pub fn frame_history_ms(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.frame_count);
        if self.frame_count < FRAME_HISTORY_LEN {
            out.extend_from_slice(&self.frame_times_ms[..self.frame_count]);
        } else {
            out.extend_from_slice(&self.frame_times_ms[self.frame_index..]);
            out.extend_from_slice(&self.frame_times_ms[..self.frame_index]);
        }
        out
    }

    /// Returns the most recently recorded frame duration in milliseconds.
    pub fn last_frame_ms(&self) -> f32 {
        if self.frame_count == 0 {
            return 0.0;
        }
        let prev = (self.frame_index + FRAME_HISTORY_LEN - 1) % FRAME_HISTORY_LEN;
        self.frame_times_ms[prev]
    }

    /// Returns average frame duration across the ring buffer in milliseconds.
    pub fn avg_frame_ms(&self) -> f32 {
        if self.frame_count == 0 {
            return 0.0;
        }
        let sum: f32 = self.frame_times_ms[..self.frame_count].iter().sum();
        sum / self.frame_count as f32
    }

    /// Returns average FPS computed from the ring buffer.
    pub fn avg_fps(&self) -> f32 {
        let avg_ms = self.avg_frame_ms();
        if avg_ms > 0.0 {
            1000.0 / avg_ms
        } else {
            0.0
        }
    }

    /// Records the latest duration of a named profiler scope in milliseconds.
    pub fn record_scope(&mut self, name: impl Into<String>, ms: f32) {
        let clamped = if ms.is_finite() && ms >= 0.0 { ms } else { 0.0 };
        self.scopes.insert(name.into(), clamped);
    }

    /// Returns a RAII guard that records elapsed milliseconds into `name` when dropped.
    pub fn scope_guard(&mut self, name: impl Into<String>) -> ScopeGuard<'_> {
        ScopeGuard {
            profiler: self,
            name: name.into(),
            start: Instant::now(),
        }
    }

    /// Returns the latest duration recorded for `name`, or `0.0` if absent.
    pub fn last_scope_ms(&self, name: &str) -> f32 {
        self.scopes.get(name).copied().unwrap_or(0.0)
    }

    /// Returns all recorded scopes sorted by name.
    pub fn all_scopes(&self) -> Vec<(String, f32)> {
        let mut items: Vec<(String, f32)> = self
            .scopes
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        items.sort_by(|a, b| a.0.cmp(&b.0));
        items
    }

    /// Clears all recorded scope timings.
    pub fn clear_scopes(&mut self) {
        self.scopes.clear();
    }
}

/// RAII timer that logs its elapsed duration into [`FrameProfiler`] on drop.
pub struct ScopeGuard<'a> {
    profiler: &'a mut FrameProfiler,
    name: String,
    start: Instant,
}

impl Drop for ScopeGuard<'_> {
    fn drop(&mut self) {
        let ms = self.start.elapsed().as_secs_f32() * 1000.0;
        let name = std::mem::take(&mut self.name);
        self.profiler.record_scope(name, ms);
    }
}

/// Severity level for console log entries.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LogLevel {
    Info,
    Warn,
    Error,
}

/// Single entry inside [`ConsoleLogBuffer`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogEntry {
    pub timestamp_secs: f64,
    pub level: LogLevel,
    pub source: String,
    pub message: String,
}

/// Thread-safe, clonable, bounded ring buffer of console log entries.
#[derive(Clone, Debug)]
pub struct ConsoleLogBuffer {
    entries: Arc<Mutex<VecDeque<LogEntry>>>,
    max_entries: usize,
    start: Instant,
}

impl Default for ConsoleLogBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl ConsoleLogBuffer {
    /// Creates a log buffer bounded to 2000 entries.
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_LOG_CAPACITY)
    }

    /// Creates a log buffer bounded to `max_entries`.
    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            entries: Arc::new(Mutex::new(VecDeque::with_capacity(max_entries.min(256)))),
            max_entries,
            start: Instant::now(),
        }
    }

    /// Appends a log entry with an explicit timestamp, evicting oldest entries past capacity.
    pub fn push(
        &self,
        timestamp_secs: f64,
        level: LogLevel,
        source: impl Into<String>,
        message: impl Into<String>,
    ) {
        let mut guard = self.entries.lock();
        if self.max_entries == 0 {
            return;
        }
        while guard.len() >= self.max_entries {
            guard.pop_front();
        }
        guard.push_back(LogEntry {
            timestamp_secs,
            level,
            source: source.into(),
            message: message.into(),
        });
    }

    /// Logs an informational message using buffer elapsed time.
    pub fn info(&self, source: impl Into<String>, message: impl Into<String>) {
        self.push(
            self.start.elapsed().as_secs_f64(),
            LogLevel::Info,
            source,
            message,
        );
    }

    /// Logs a warning message using buffer elapsed time.
    pub fn warn(&self, source: impl Into<String>, message: impl Into<String>) {
        self.push(
            self.start.elapsed().as_secs_f64(),
            LogLevel::Warn,
            source,
            message,
        );
    }

    /// Logs an error message using buffer elapsed time.
    pub fn error(&self, source: impl Into<String>, message: impl Into<String>) {
        self.push(
            self.start.elapsed().as_secs_f64(),
            LogLevel::Error,
            source,
            message,
        );
    }

    /// Returns a cloned snapshot of all buffered entries oldest to newest.
    pub fn entries(&self) -> Vec<LogEntry> {
        self.entries.lock().iter().cloned().collect()
    }

    /// Returns the number of entries currently buffered.
    pub fn len(&self) -> usize {
        self.entries.lock().len()
    }

    /// Returns `true` if no entries are buffered.
    pub fn is_empty(&self) -> bool {
        self.entries.lock().is_empty()
    }

    /// Removes all buffered entries.
    pub fn clear(&self) {
        self.entries.lock().clear();
    }
}
