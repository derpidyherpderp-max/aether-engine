//! Frame timing, fixed-timestep accumulation, and smoothed FPS tracking.

const FPS_RING_SIZE: usize = 64;
const MAX_RAW_DT: f32 = 0.25;

/// Engine frame clock with fixed-timestep accumulator and smoothed FPS calculation.
#[derive(Clone, Debug)]
pub struct EngineTime {
    /// Clamped frame delta time in seconds.
    pub delta_secs: f32,
    /// Total elapsed clamped time in seconds since startup.
    pub elapsed_secs: f64,
    /// Fixed simulation step duration in seconds (default: `1.0 / 60.0`).
    pub fixed_dt: f32,
    /// Unconsumed time accumulated for fixed-timestep updates.
    pub accumulator: f32,
    /// Number of frames ticked since startup.
    pub frame_count: u64,
    dt_samples: [f32; FPS_RING_SIZE],
    dt_index: usize,
    dt_count: usize,
}

impl Default for EngineTime {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineTime {
    /// Creates a new clock with a 60 Hz fixed timestep.
    pub fn new() -> Self {
        Self {
            delta_secs: 0.0,
            elapsed_secs: 0.0,
            fixed_dt: 1.0 / 60.0,
            accumulator: 0.0,
            frame_count: 0,
            dt_samples: [0.0; FPS_RING_SIZE],
            dt_index: 0,
            dt_count: 0,
        }
    }

    /// Advances frame timing by `raw_dt`, clamping invalid or huge deltas to `[0.0, 0.25]`.
    pub fn tick(&mut self, raw_dt: f32) {
        let clamped = if raw_dt.is_finite() {
            raw_dt.clamp(0.0, MAX_RAW_DT)
        } else {
            0.0
        };
        self.delta_secs = clamped;
        self.elapsed_secs += f64::from(clamped);
        self.accumulator += clamped;
        self.frame_count += 1;

        if clamped > 0.0 {
            self.dt_samples[self.dt_index] = clamped;
            self.dt_index = (self.dt_index + 1) % FPS_RING_SIZE;
            if self.dt_count < FPS_RING_SIZE {
                self.dt_count += 1;
            }
        }
    }

    /// Consumes one fixed simulation step if enough time has accumulated.
    pub fn consume_fixed_step(&mut self) -> bool {
        if self.fixed_dt > 0.0 && self.accumulator >= self.fixed_dt {
            self.accumulator -= self.fixed_dt;
            true
        } else {
            false
        }
    }

    /// Returns the interpolation factor in `[0.0, 1.0]` within the current fixed step.
    pub fn fixed_alpha(&self) -> f32 {
        if self.fixed_dt > 0.0 {
            (self.accumulator / self.fixed_dt).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Returns smoothed frames per second from the internal ring buffer.
    pub fn fps(&self) -> f32 {
        if self.dt_count == 0 {
            return 0.0;
        }
        let sum: f32 = self.dt_samples[..self.dt_count].iter().sum();
        if sum > 0.0 {
            self.dt_count as f32 / sum
        } else {
            0.0
        }
    }
}
