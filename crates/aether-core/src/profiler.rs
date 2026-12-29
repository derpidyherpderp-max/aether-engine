//! Frame performance profiler and thread-safe bounded console log buffer.

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

const FRAME_HISTORY_LEN: usize = 240;
const FLAME_HISTORY_LEN: usize = 120;
const DEFAULT_LOG_CAPACITY: usize = 2000;

fn clamp_ms(ms: f32) -> f32 {
    if ms.is_finite() && ms >= 0.0 {
        ms
    } else {
        0.0
    }
}

/// High-level subsystem category for CPU flamegraph spans.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpanCategory {
    Frame,
    Simulation,
    Physics,
    Script,
    Wasm,
    Plugin,
    Ai,
    Render,
    Gpu,
    Ui,
    Audio,
}

/// Single hierarchical CPU span captured within a [`FlamegraphFrame`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlameSpan {
    pub name: String,
    pub category: SpanCategory,
    pub depth: u16,
    pub start_ms: f32,
    pub duration_ms: f32,
}

/// Timing entry for a single GPU render pass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuPassTiming {
    pub name: String,
    pub duration_ms: f32,
    pub hardware_timestamp: bool,
}

/// Captured snapshot of CPU spans and GPU pass timings for one frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlamegraphFrame {
    pub frame_index: u64,
    pub total_cpu_ms: f32,
    pub total_gpu_ms: f32,
    pub hardware_gpu_timestamps: bool,
    pub cpu_spans: Vec<FlameSpan>,
    pub gpu_passes: Vec<GpuPassTiming>,
}

/// Per-frame timing ring buffer, named scope timings, and render/scene counters.
#[derive(Clone, Debug)]
pub struct FrameProfiler {
    frame_times_ms: [f32; FRAME_HISTORY_LEN],
    frame_index: usize,
    frame_count: usize,
    gpu_frame_times_ms: [f32; FRAME_HISTORY_LEN],
    gpu_frame_index: usize,
    gpu_frame_count: usize,
    scopes: HashMap<String, f32>,
    flame_history: VecDeque<FlamegraphFrame>,
    paused: bool,
    frame_counter: u64,
    frame_start: Option<Instant>,
    active_spans: Vec<FlameSpan>,
    open_stack: Vec<(String, SpanCategory, u16, f32)>,
    last_gpu_passes: Vec<GpuPassTiming>,
    last_hw_timestamps: bool,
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
            gpu_frame_times_ms: [0.0; FRAME_HISTORY_LEN],
            gpu_frame_index: 0,
            gpu_frame_count: 0,
            scopes: HashMap::new(),
            flame_history: VecDeque::with_capacity(FLAME_HISTORY_LEN),
            paused: false,
            frame_counter: 0,
            frame_start: None,
            active_spans: Vec::new(),
            open_stack: Vec::new(),
            last_gpu_passes: Vec::new(),
            last_hw_timestamps: false,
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

    fn elapsed_since_frame_start_ms(&self) -> f32 {
        match self.frame_start {
            Some(start) => clamp_ms(start.elapsed().as_secs_f32() * 1000.0),
            None => 0.0,
        }
    }

    /// Starts a new CPU flamegraph capture frame, resetting active spans and the open stack.
    pub fn begin_frame(&mut self) {
        self.active_spans.clear();
        self.open_stack.clear();
        self.frame_start = Some(Instant::now());
    }

    /// Opens a hierarchical CPU flamegraph span at the current stack depth.
    pub fn begin_span(&mut self, name: impl Into<String>, category: SpanCategory) {
        let start = *self.frame_start.get_or_insert_with(Instant::now);
        let start_ms = clamp_ms(start.elapsed().as_secs_f32() * 1000.0);
        let depth = self.open_stack.len().min(u16::MAX as usize) as u16;
        self.open_stack
            .push((name.into(), category, depth, start_ms));
    }

    /// Closes the most recently opened CPU flamegraph span and records its duration.
    pub fn end_span(&mut self) {
        let Some((name, category, depth, start_ms)) = self.open_stack.pop() else {
            return;
        };
        let end_ms = self.elapsed_since_frame_start_ms();
        let duration_ms = clamp_ms(end_ms - start_ms);
        self.active_spans.push(FlameSpan {
            name,
            category,
            depth,
            start_ms,
            duration_ms,
        });
    }

    /// Appends a pre-measured CPU flamegraph span, clamping start and duration to non-negative finite values.
    pub fn record_span_explicit(&mut self, mut span: FlameSpan) {
        span.start_ms = clamp_ms(span.start_ms);
        span.duration_ms = clamp_ms(span.duration_ms);
        self.active_spans.push(span);
    }

    /// Records GPU pass timings for the latest frame, updating the ring buffer and `"GPU"` scope unless paused.
    pub fn record_gpu_timings(&mut self, mut passes: Vec<GpuPassTiming>) {
        if self.paused {
            return;
        }
        let mut total_ms = 0.0_f32;
        let mut any_hw = false;
        for pass in &mut passes {
            pass.duration_ms = clamp_ms(pass.duration_ms);
            total_ms += pass.duration_ms;
            if pass.hardware_timestamp {
                any_hw = true;
            }
        }
        let total_ms = clamp_ms(total_ms);
        let hw_timestamps = !passes.is_empty() && any_hw;

        self.gpu_frame_times_ms[self.gpu_frame_index] = total_ms;
        self.gpu_frame_index = (self.gpu_frame_index + 1) % FRAME_HISTORY_LEN;
        if self.gpu_frame_count < FRAME_HISTORY_LEN {
            self.gpu_frame_count += 1;
        }
        self.last_gpu_passes = passes;
        self.last_hw_timestamps = hw_timestamps;
        self.record_scope("GPU", total_ms);
    }

    /// Finalizes the active frame, auto-closing any unclosed spans and appending to the bounded flamegraph history unless paused.
    pub fn end_frame(&mut self) {
        let end_ms = self.elapsed_since_frame_start_ms();
        while let Some((name, category, depth, start_ms)) = self.open_stack.pop() {
            let duration_ms = clamp_ms(end_ms - start_ms);
            self.active_spans.push(FlameSpan {
                name,
                category,
                depth,
                start_ms,
                duration_ms,
            });
        }

        let cpu_spans = std::mem::take(&mut self.active_spans);
        if !self.paused {
            let span_max_end = cpu_spans
                .iter()
                .map(|s| clamp_ms(s.start_ms + s.duration_ms))
                .fold(0.0_f32, f32::max);
            let total_cpu_ms = end_ms.max(span_max_end);
            let total_gpu_ms = self.last_gpu_ms();
            let frame = FlamegraphFrame {
                frame_index: self.frame_counter,
                total_cpu_ms,
                total_gpu_ms,
                hardware_gpu_timestamps: self.last_hw_timestamps,
                cpu_spans,
                gpu_passes: self.last_gpu_passes.clone(),
            };
            while self.flame_history.len() >= FLAME_HISTORY_LEN {
                self.flame_history.pop_front();
            }
            self.flame_history.push_back(frame);
        }

        self.frame_counter += 1;
        self.frame_start = None;
    }

    /// Enables or disables recording new flamegraph frames and GPU timing snapshots.
    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    /// Returns `true` if flamegraph and GPU timing capture is currently paused.
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// Returns the most recently captured flamegraph frame, if any.
    pub fn latest_flamegraph(&self) -> Option<&FlamegraphFrame> {
        self.flame_history.back()
    }

    /// Returns the bounded history of captured flamegraph frames, oldest to newest.
    pub fn flamegraph_history(&self) -> &VecDeque<FlamegraphFrame> {
        &self.flame_history
    }

    /// Returns recorded GPU frame durations ordered oldest to newest.
    pub fn gpu_history_ms(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.gpu_frame_count);
        if self.gpu_frame_count < FRAME_HISTORY_LEN {
            out.extend_from_slice(&self.gpu_frame_times_ms[..self.gpu_frame_count]);
        } else {
            out.extend_from_slice(&self.gpu_frame_times_ms[self.gpu_frame_index..]);
            out.extend_from_slice(&self.gpu_frame_times_ms[..self.gpu_frame_index]);
        }
        out
    }

    /// Returns the most recently recorded total GPU frame duration in milliseconds.
    pub fn last_gpu_ms(&self) -> f32 {
        if self.gpu_frame_count == 0 {
            return 0.0;
        }
        let prev = (self.gpu_frame_index + FRAME_HISTORY_LEN - 1) % FRAME_HISTORY_LEN;
        self.gpu_frame_times_ms[prev]
    }

    /// Returns average GPU frame duration across the ring buffer in milliseconds.
    pub fn avg_gpu_ms(&self) -> f32 {
        if self.gpu_frame_count == 0 {
            return 0.0;
        }
        let sum: f32 = self.gpu_frame_times_ms[..self.gpu_frame_count].iter().sum();
        sum / self.gpu_frame_count as f32
    }

    /// Returns `true` if the latest non-empty GPU timing batch included hardware timestamps.
    pub fn hardware_gpu_timestamps(&self) -> bool {
        self.last_hw_timestamps
    }

    /// Returns the GPU pass timings from the latest recorded frame.
    pub fn last_gpu_passes(&self) -> &[GpuPassTiming] {
        &self.last_gpu_passes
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn nested_cpu_spans_record_depths_0_1_2() {
        let mut profiler = FrameProfiler::new();
        profiler.begin_frame();
        profiler.begin_span("Frame", SpanCategory::Frame);
        profiler.begin_span("Physics", SpanCategory::Physics);
        profiler.begin_span("Broadphase", SpanCategory::Physics);
        thread::sleep(Duration::from_millis(1));
        profiler.end_span(); // Broadphase (depth 2)
        profiler.end_span(); // Physics (depth 1)
        profiler.begin_span("Render", SpanCategory::Render);
        profiler.end_span(); // Render (depth 1)
        profiler.end_span(); // Frame (depth 0)
        profiler.end_frame();

        let frame = profiler
            .latest_flamegraph()
            .expect("expected captured flamegraph frame");
        assert_eq!(frame.frame_index, 0);
        assert_eq!(frame.cpu_spans.len(), 4);

        let by_name = |name: &str| {
            frame
                .cpu_spans
                .iter()
                .find(|s| s.name == name)
                .unwrap_or_else(|| panic!("missing span {name}"))
        };

        let broadphase = by_name("Broadphase");
        assert_eq!(broadphase.depth, 2);
        assert_eq!(broadphase.category, SpanCategory::Physics);
        assert!(broadphase.duration_ms.is_finite() && broadphase.duration_ms > 0.0);

        let physics = by_name("Physics");
        assert_eq!(physics.depth, 1);
        assert_eq!(physics.category, SpanCategory::Physics);
        assert!(physics.duration_ms >= broadphase.duration_ms);

        let render = by_name("Render");
        assert_eq!(render.depth, 1);
        assert_eq!(render.category, SpanCategory::Render);
        assert!(render.start_ms >= physics.start_ms + physics.duration_ms - 1e-3);

        let root = by_name("Frame");
        assert_eq!(root.depth, 0);
        assert_eq!(root.category, SpanCategory::Frame);
        assert!(root.duration_ms.is_finite() && root.duration_ms >= physics.duration_ms);

        assert!(frame.total_cpu_ms.is_finite());
        assert!(frame.total_cpu_ms >= root.start_ms + root.duration_ms);
    }

    #[test]
    fn gpu_pass_timings_sum_and_ring_wraparound() {
        let mut profiler = FrameProfiler::new();
        assert_eq!(profiler.last_gpu_ms(), 0.0);
        assert_eq!(profiler.avg_gpu_ms(), 0.0);
        assert!(!profiler.hardware_gpu_timestamps());
        assert!(profiler.last_gpu_passes().is_empty());

        // Empty batch keeps hardware flag false.
        profiler.record_gpu_timings(Vec::new());
        assert!(!profiler.hardware_gpu_timestamps());
        assert_eq!(profiler.last_gpu_ms(), 0.0);

        // Software-only timings keep hardware flag false and clamp invalid values.
        profiler.record_gpu_timings(vec![
            GpuPassTiming {
                name: "Shadow".to_string(),
                duration_ms: -2.0,
                hardware_timestamp: false,
            },
            GpuPassTiming {
                name: "GBuffer".to_string(),
                duration_ms: f32::NAN,
                hardware_timestamp: false,
            },
            GpuPassTiming {
                name: "Lighting".to_string(),
                duration_ms: 3.5,
                hardware_timestamp: false,
            },
        ]);
        assert!(!profiler.hardware_gpu_timestamps());
        assert_eq!(profiler.last_gpu_ms(), 3.5);
        assert_eq!(profiler.last_scope_ms("GPU"), 3.5);
        assert_eq!(profiler.last_gpu_passes()[0].duration_ms, 0.0);
        assert_eq!(profiler.last_gpu_passes()[1].duration_ms, 0.0);

        // Record 260 frames so the 240-entry ring buffer wraps around.
        for i in 1..=260 {
            let pass_a = i as f32 * 0.5;
            let pass_b = i as f32 * 0.5;
            profiler.record_gpu_timings(vec![
                GpuPassTiming {
                    name: "Opaque".to_string(),
                    duration_ms: pass_a,
                    hardware_timestamp: false,
                },
                GpuPassTiming {
                    name: "Post".to_string(),
                    duration_ms: pass_b,
                    hardware_timestamp: true,
                },
            ]);
        }

        assert!(profiler.hardware_gpu_timestamps());
        assert_eq!(profiler.last_gpu_ms(), 260.0);
        assert_eq!(profiler.last_scope_ms("GPU"), 260.0);
        assert_eq!(profiler.last_gpu_passes().len(), 2);

        let history = profiler.gpu_history_ms();
        assert_eq!(history.len(), 240);
        assert_eq!(history.first().copied(), Some(21.0));
        assert_eq!(history.last().copied(), Some(260.0));
        let expected_avg = (21..=260).sum::<u32>() as f32 / 240.0;
        assert!((profiler.avg_gpu_ms() - expected_avg).abs() < 1e-4);
    }

    #[test]
    fn pause_freezes_flamegraph_and_gpu_history() {
        let mut profiler = FrameProfiler::new();
        assert!(!profiler.is_paused());

        let initial_passes = vec![
            GpuPassTiming {
                name: "Shadow".to_string(),
                duration_ms: 1.25,
                hardware_timestamp: true,
            },
            GpuPassTiming {
                name: "Forward".to_string(),
                duration_ms: 2.75,
                hardware_timestamp: false,
            },
        ];
        profiler.record_gpu_timings(initial_passes.clone());
        profiler.begin_frame();
        profiler.record_span_explicit(FlameSpan {
            name: "Initial".to_string(),
            category: SpanCategory::Simulation,
            depth: 0,
            start_ms: 0.0,
            duration_ms: 4.0,
        });
        profiler.end_frame();

        profiler.set_paused(true);
        assert!(profiler.is_paused());

        // Subsequent GPU and frame submissions must not mutate frozen snapshots.
        profiler.record_gpu_timings(vec![GpuPassTiming {
            name: "PausedPass".to_string(),
            duration_ms: 99.0,
            hardware_timestamp: false,
        }]);
        profiler.begin_frame();
        profiler.begin_span("PausedSpan", SpanCategory::Script);
        profiler.end_span();
        profiler.end_frame();

        assert_eq!(profiler.flamegraph_history().len(), 1);
        assert_eq!(profiler.latest_flamegraph().unwrap().frame_index, 0);
        assert_eq!(profiler.latest_flamegraph().unwrap().total_gpu_ms, 4.0);
        assert_eq!(profiler.gpu_history_ms(), vec![4.0]);
        assert_eq!(profiler.last_gpu_ms(), 4.0);
        assert_eq!(profiler.last_scope_ms("GPU"), 4.0);
        assert!(profiler.hardware_gpu_timestamps());
        assert_eq!(profiler.last_gpu_passes(), initial_passes.as_slice());

        // Unpausing resumes capture with incremented frame_counter.
        profiler.set_paused(false);
        profiler.record_gpu_timings(vec![GpuPassTiming {
            name: "ResumedPass".to_string(),
            duration_ms: 6.0,
            hardware_timestamp: false,
        }]);
        profiler.begin_frame();
        profiler.begin_span("ResumedSpan", SpanCategory::Wasm);
        profiler.end_span();
        profiler.end_frame();

        assert_eq!(profiler.flamegraph_history().len(), 2);
        assert_eq!(profiler.latest_flamegraph().unwrap().frame_index, 2);
        assert_eq!(profiler.gpu_history_ms(), vec![4.0, 6.0]);
        assert!(!profiler.hardware_gpu_timestamps());
    }

    #[test]
    fn unclosed_spans_auto_finalize_on_end_frame() {
        let mut profiler = FrameProfiler::new();
        profiler.end_span(); // Safe no-op on empty stack.

        profiler.begin_frame();
        profiler.begin_span("Root", SpanCategory::Frame);
        profiler.begin_span("Scripts", SpanCategory::Script);
        profiler.begin_span("AiTick", SpanCategory::Ai);
        profiler.end_frame();

        let frame = profiler.latest_flamegraph().unwrap();
        assert_eq!(frame.cpu_spans.len(), 3);
        assert_eq!(frame.cpu_spans[0].name, "AiTick");
        assert_eq!(frame.cpu_spans[0].depth, 2);
        assert_eq!(frame.cpu_spans[1].name, "Scripts");
        assert_eq!(frame.cpu_spans[1].depth, 1);
        assert_eq!(frame.cpu_spans[2].name, "Root");
        assert_eq!(frame.cpu_spans[2].depth, 0);
        for span in &frame.cpu_spans {
            assert!(span.start_ms.is_finite() && span.start_ms >= 0.0);
            assert!(span.duration_ms.is_finite() && span.duration_ms >= 0.0);
        }

        // Next frame starts cleanly with no leftover spans.
        profiler.begin_frame();
        profiler.end_frame();
        let next = profiler.latest_flamegraph().unwrap();
        assert_eq!(next.frame_index, 1);
        assert!(next.cpu_spans.is_empty());
    }

    #[test]
    fn flamegraph_history_is_bounded_to_120() {
        let mut profiler = FrameProfiler::new();
        for _ in 0..150 {
            profiler.begin_frame();
            profiler.end_frame();
        }
        let history = profiler.flamegraph_history();
        assert_eq!(history.len(), 120);
        assert_eq!(history.front().map(|f| f.frame_index), Some(30));
        assert_eq!(history.back().map(|f| f.frame_index), Some(149));
        assert_eq!(
            profiler.latest_flamegraph().map(|f| f.frame_index),
            Some(149)
        );
    }

    #[test]
    fn explicit_spans_and_ron_serde_roundtrip() {
        let mut profiler = FrameProfiler::new();
        profiler.begin_frame();
        let categories = [
            SpanCategory::Frame,
            SpanCategory::Simulation,
            SpanCategory::Physics,
            SpanCategory::Script,
            SpanCategory::Wasm,
            SpanCategory::Plugin,
            SpanCategory::Ai,
            SpanCategory::Render,
            SpanCategory::Gpu,
            SpanCategory::Ui,
            SpanCategory::Audio,
        ];
        for (i, &category) in categories.iter().enumerate() {
            profiler.record_span_explicit(FlameSpan {
                name: format!("{category:?}"),
                category,
                depth: (i % 3) as u16,
                start_ms: if i == 0 { -1.0 } else { i as f32 * 0.5 },
                duration_ms: if i == 1 { f32::INFINITY } else { 1.25 },
            });
        }
        profiler.record_gpu_timings(vec![
            GpuPassTiming {
                name: "Shadow".to_string(),
                duration_ms: 0.9,
                hardware_timestamp: true,
            },
            GpuPassTiming {
                name: "Composite".to_string(),
                duration_ms: 1.1,
                hardware_timestamp: true,
            },
        ]);
        profiler.end_frame();

        let original = profiler.latest_flamegraph().unwrap();
        assert_eq!(original.cpu_spans[0].start_ms, 0.0);
        assert_eq!(original.cpu_spans[1].duration_ms, 0.0);
        assert!(original.total_cpu_ms >= 6.25);

        let encoded = ron::to_string(original).expect("serialize FlamegraphFrame to RON");
        let decoded: FlamegraphFrame =
            ron::from_str(&encoded).expect("deserialize FlamegraphFrame from RON");
        assert_eq!(&decoded, original);
    }
}
