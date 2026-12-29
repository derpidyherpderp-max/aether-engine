//! Hardware GPU timestamp query profiling with double-buffered async staging readback
//! and automatic software pass-list fallback on adapters without `TIMESTAMP_QUERY`.

use std::sync::mpsc::{self, TryRecvError};

use aether_core::GpuPassTiming;

/// Maximum number of GPU passes timed per frame.
pub const MAX_PASSES: usize = 32;
/// Maximum number of timestamp query slots allocated (`2` per pass: begin + end).
pub const MAX_QUERIES: u32 = (MAX_PASSES * 2) as u32;
const QUERY_SIZE_BYTES: u64 = std::mem::size_of::<u64>() as u64;
const BUFFER_SIZE_BYTES: u64 = MAX_QUERIES as u64 * QUERY_SIZE_BYTES;
const STAGING_SLOT_COUNT: usize = 2;

enum SlotState {
    Idle,
    InFlight {
        seq: u64,
        query_count: u32,
        passes: Vec<(String, Option<(u32, u32)>)>,
        rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    },
}

struct StagingSlot {
    buffer: wgpu::Buffer,
    state: SlotState,
}

struct HardwareState {
    query_set: wgpu::QuerySet,
    resolve_buffer: wgpu::Buffer,
    staging: [StagingSlot; STAGING_SLOT_COUNT],
}

/// Per-frame GPU pass profiler backed by `wgpu::QueryType::Timestamp` when available.
///
/// Uses two double-buffered `MAP_READ | COPY_DST` staging buffers with explicit slot states
/// so the encoder never copies into a mapped or pending readback buffer.
pub struct GpuTimestampProfiler {
    hw: Option<HardwareState>,
    active_passes: Vec<(String, Option<(u32, u32)>)>,
    next_query: u32,
    next_seq: u64,
    last_completed_seq: Option<u64>,
    last_timings: Vec<GpuPassTiming>,
}

impl GpuTimestampProfiler {
    /// Creates a profiler for `device`, enabling hardware timestamp queries if supported.
    pub fn new(device: &wgpu::Device) -> Self {
        let hw = if device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("aether gpu profiler query set"),
                ty: wgpu::QueryType::Timestamp,
                count: MAX_QUERIES,
            });
            let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("aether gpu profiler resolve buffer"),
                size: BUFFER_SIZE_BYTES,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = std::array::from_fn(|idx| StagingSlot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(match idx {
                        0 => "aether gpu profiler staging 0",
                        _ => "aether gpu profiler staging 1",
                    }),
                    size: BUFFER_SIZE_BYTES,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                state: SlotState::Idle,
            });
            Some(HardwareState {
                query_set,
                resolve_buffer,
                staging,
            })
        } else {
            None
        };

        Self {
            hw,
            active_passes: Vec::with_capacity(MAX_PASSES),
            next_query: 0,
            next_seq: 0,
            last_completed_seq: None,
            last_timings: Vec::new(),
        }
    }

    /// Returns `true` when hardware GPU timestamp queries are enabled on this device.
    pub fn supports_timestamps(&self) -> bool {
        self.hw.is_some()
    }

    /// Returns the underlying timestamp [`wgpu::QuerySet`] when hardware queries are active.
    pub fn query_set(&self) -> Option<&wgpu::QuerySet> {
        self.hw.as_ref().map(|hw| &hw.query_set)
    }

    /// Clears per-frame pass records and resets the query write cursor.
    pub fn begin_frame(&mut self) {
        self.active_passes.clear();
        self.next_query = 0;
    }

    fn record_pass(&mut self, name: &str) -> Option<(u32, u32)> {
        if self.active_passes.len() >= MAX_PASSES {
            return None;
        }
        if self.hw.is_some() && self.next_query + 2 <= MAX_QUERIES {
            let start = self.next_query;
            let end = start + 1;
            self.next_query += 2;
            self.active_passes.push((name.to_string(), Some((start, end))));
            Some((start, end))
        } else {
            self.active_passes.push((name.to_string(), None));
            None
        }
    }

    /// Reserves begin/end timestamp indices for a render pass named `name`.
    ///
    /// Always records `name` for software fallback reporting when hardware timestamps are
    /// unavailable, returning `None` in that case.
    pub fn render_pass_writes(&mut self, name: &str) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let (start, end) = self.record_pass(name)?;
        let hw = self.hw.as_ref()?;
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &hw.query_set,
            beginning_of_pass_write_index: Some(start),
            end_of_pass_write_index: Some(end),
        })
    }

    /// Reserves begin/end timestamp indices for a compute pass named `name`.
    ///
    /// Always records `name` for software fallback reporting when hardware timestamps are
    /// unavailable, returning `None` in that case.
    pub fn compute_pass_writes(
        &mut self,
        name: &str,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let (start, end) = self.record_pass(name)?;
        let hw = self.hw.as_ref()?;
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &hw.query_set,
            beginning_of_pass_write_index: Some(start),
            end_of_pass_write_index: Some(end),
        })
    }

    /// Resolves recorded timestamp queries into an idle staging buffer slot before submit.
    ///
    /// Returns `Some(slot_idx)` when resolve and copy commands were encoded; returns `None`
    /// if hardware timestamps are disabled, no queries were written, or both staging slots are
    /// currently in flight.
    pub fn resolve_into(&mut self, encoder: &mut wgpu::CommandEncoder) -> Option<usize> {
        let hw = self.hw.as_ref()?;
        if self.next_query == 0 {
            return None;
        }
        let slot_idx = hw
            .staging
            .iter()
            .position(|slot| matches!(slot.state, SlotState::Idle))?;
        let copy_bytes = self.next_query as u64 * QUERY_SIZE_BYTES;
        encoder.resolve_query_set(&hw.query_set, 0..self.next_query, &hw.resolve_buffer, 0);
        encoder.copy_buffer_to_buffer(
            &hw.resolve_buffer,
            0,
            &hw.staging[slot_idx].buffer,
            0,
            copy_bytes,
        );
        Some(slot_idx)
    }

    /// Begins async map readback for `slot` (if provided), polls the device, and drains any
    /// completed staging slots into [`Self::last_timings`].
    pub fn after_submit(
        &mut self,
        slot: Option<usize>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        blocking: bool,
    ) {
        let Some(hw) = self.hw.as_mut() else {
            if !self.active_passes.is_empty() {
                let passes = std::mem::take(&mut self.active_passes);
                self.last_timings = aggregate_software_passes(&passes);
            }
            return;
        };

        if let Some(idx) = slot {
            if idx < hw.staging.len() && matches!(hw.staging[idx].state, SlotState::Idle) {
                let query_count = self.next_query;
                let passes = std::mem::take(&mut self.active_passes);
                if query_count > 0 {
                    let seq = self.next_seq;
                    self.next_seq = self.next_seq.wrapping_add(1);
                    let copy_bytes = query_count as u64 * QUERY_SIZE_BYTES;
                    let (tx, rx) = mpsc::channel();
                    hw.staging[idx]
                        .buffer
                        .slice(0..copy_bytes)
                        .map_async(wgpu::MapMode::Read, move |res| {
                            let _ = tx.send(res);
                        });
                    hw.staging[idx].state = SlotState::InFlight {
                        seq,
                        query_count,
                        passes,
                        rx,
                    };
                }
            }
        }

        let any_in_flight = hw
            .staging
            .iter()
            .any(|s| matches!(s.state, SlotState::InFlight { .. }));
        if any_in_flight {
            let poll_type = if blocking {
                wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                }
            } else {
                wgpu::PollType::Poll
            };
            if let Err(err) = device.poll(poll_type) {
                tracing::warn!("GPU timestamp profiler poll failed: {err:?}");
            }
        }

        let period_ns = queue.get_timestamp_period() as f64;
        let mut completed: Vec<(u64, Vec<GpuPassTiming>)> = Vec::new();

        for staging_slot in &mut hw.staging {
            let ready = match &staging_slot.state {
                SlotState::Idle => continue,
                SlotState::InFlight { rx, .. } => match rx.try_recv() {
                    Ok(res) => Some(res),
                    Err(TryRecvError::Empty) => None,
                    Err(TryRecvError::Disconnected) => {
                        tracing::warn!("GPU timestamp map_async channel disconnected");
                        staging_slot.state = SlotState::Idle;
                        continue;
                    }
                },
            };

            let Some(map_res) = ready else {
                continue;
            };

            let prev = std::mem::replace(&mut staging_slot.state, SlotState::Idle);
            let SlotState::InFlight {
                seq,
                query_count,
                passes,
                ..
            } = prev
            else {
                continue;
            };

            if let Err(err) = map_res {
                tracing::warn!("GPU timestamp staging map failed: {err:?}");
                continue;
            }

            let copy_bytes = query_count as u64 * QUERY_SIZE_BYTES;
            match staging_slot.buffer.slice(0..copy_bytes).get_mapped_range() {
                Ok(view) => {
                    let timestamps = decode_u64_le(&view);
                    let timings = aggregate_hardware_passes(&passes, &timestamps, period_ns);
                    drop(view);
                    staging_slot.buffer.unmap();
                    completed.push((seq, timings));
                }
                Err(err) => {
                    tracing::warn!("GPU timestamp get_mapped_range failed: {err:?}");
                    staging_slot.buffer.unmap();
                }
            }
        }

        completed.sort_by_key(|(seq, _)| *seq);
        if let Some((seq, timings)) = completed.pop() {
            if self.last_completed_seq.is_none_or(|prev| seq > prev) {
                self.last_completed_seq = Some(seq);
                self.last_timings = timings;
            }
        }
    }

    /// Blocks until any in-flight timestamp readback finishes and updates [`Self::last_timings`].
    pub fn flush(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.after_submit(None, device, queue, true);
    }

    /// Returns the most recently completed per-pass GPU timings (aggregated by pass name).
    pub fn last_timings(&self) -> &[GpuPassTiming] {
        &self.last_timings
    }

    /// Returns the summed duration in milliseconds of [`Self::last_timings`].
    pub fn last_total_ms(&self) -> f32 {
        let sum: f64 = self
            .last_timings
            .iter()
            .map(|t| {
                if t.duration_ms.is_finite() && t.duration_ms >= 0.0 {
                    t.duration_ms as f64
                } else {
                    0.0
                }
            })
            .sum();
        if sum.is_finite() && sum >= 0.0 {
            sum as f32
        } else {
            0.0
        }
    }
}

fn decode_u64_le(bytes: &[u8]) -> Vec<u64> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(u64::from_le_bytes)
        .collect()
}

fn aggregate_software_passes(passes: &[(String, Option<(u32, u32)>)]) -> Vec<GpuPassTiming> {
    let mut out: Vec<GpuPassTiming> = Vec::new();
    for (name, _) in passes {
        if !out.iter().any(|entry| entry.name == *name) {
            out.push(GpuPassTiming {
                name: name.clone(),
                duration_ms: 0.0,
                hardware_timestamp: false,
            });
        }
    }
    out
}

fn aggregate_hardware_passes(
    passes: &[(String, Option<(u32, u32)>)],
    timestamps: &[u64],
    period_ns: f64,
) -> Vec<GpuPassTiming> {
    let mut out: Vec<GpuPassTiming> = Vec::new();
    for (name, indices) in passes {
        let (duration_ms, hw) = match *indices {
            Some((start_idx, end_idx)) => {
                if let (Some(&start), Some(&end)) = (
                    timestamps.get(start_idx as usize),
                    timestamps.get(end_idx as usize),
                ) {
                    let raw_ms = (end.saturating_sub(start)) as f64 * period_ns / 1_000_000.0;
                    let ms = if raw_ms.is_finite() && raw_ms >= 0.0 {
                        raw_ms as f32
                    } else {
                        0.0
                    };
                    (ms, true)
                } else {
                    (0.0, false)
                }
            }
            None => (0.0, false),
        };

        if let Some(existing) = out.iter_mut().find(|entry| entry.name == *name) {
            existing.duration_ms += duration_ms;
            existing.hardware_timestamp |= hw;
        } else {
            out.push(GpuPassTiming {
                name: name.clone(),
                duration_ms,
                hardware_timestamp: hw,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregates_duplicate_passes_preserving_first_seen_order() {
        let passes = vec![
            ("ShadowCSM".to_string(), Some((0, 1))),
            ("ShadowCSM".to_string(), Some((2, 3))),
            ("Forward+ HDR".to_string(), Some((4, 5))),
            ("Bloom".to_string(), Some((6, 7))),
            ("Bloom".to_string(), Some((8, 9))),
            ("Bloom".to_string(), Some((10, 11))),
            ("ShadowCSM".to_string(), Some((12, 13))),
        ];
        // 1 ns period => 1_000_000 ticks = 1.0 ms.
        let timestamps = vec![
            100, 1_000_100, // 1.0 ms
            2_000_000, 2_500_000, // 0.5 ms
            3_000_000, 5_000_000, // 2.0 ms
            6_000_000, 6_250_000, // 0.25 ms
            7_000_000, 7_500_000, // 0.5 ms
            8_000_000, 8_250_000, // 0.25 ms
            9_000_000, 9_500_000, // 0.5 ms
        ];

        let timings = aggregate_hardware_passes(&passes, &timestamps, 1.0);
        assert_eq!(timings.len(), 3);
        assert_eq!(timings[0].name, "ShadowCSM");
        assert!((timings[0].duration_ms - 2.0).abs() < 1e-4);
        assert!(timings[0].hardware_timestamp);

        assert_eq!(timings[1].name, "Forward+ HDR");
        assert!((timings[1].duration_ms - 2.0).abs() < 1e-4);
        assert!(timings[1].hardware_timestamp);

        assert_eq!(timings[2].name, "Bloom");
        assert!((timings[2].duration_ms - 1.0).abs() < 1e-4);
        assert!(timings[2].hardware_timestamp);
    }

    #[test]
    fn software_fallback_deduplicates_in_order() {
        let passes = vec![
            ("ShadowCSM".to_string(), None),
            ("ShadowCSM".to_string(), None),
            ("Tonemap".to_string(), None),
        ];
        let timings = aggregate_software_passes(&passes);
        assert_eq!(timings.len(), 2);
        assert_eq!(timings[0].name, "ShadowCSM");
        assert_eq!(timings[0].duration_ms, 0.0);
        assert!(!timings[0].hardware_timestamp);
        assert_eq!(timings[1].name, "Tonemap");
    }
}
