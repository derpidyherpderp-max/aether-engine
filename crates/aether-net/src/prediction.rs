//! Client-side prediction, server reconciliation replay, and server-side lag compensation.

use crate::protocol::{seq_more_recent, PeerId};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const WALK_SPEED: f32 = 5.5;
const SPRINT_MULTIPLIER: f32 = 1.65;
const JUMP_IMPULSE: f32 = 6.2;
const GRAVITY: f32 = 18.0;
const ARENA_HALF_EXTENT: f32 = 24.0;
const MAX_PENDING_INPUTS: usize = 256;
const MAX_HITBOX_HISTORY_FRAMES: usize = 120;

/// Single player movement input command submitted to both local prediction and server authority.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlayerInputCmd {
    pub seq: u32,
    pub tick: u32,
    pub move_dir: Vec3,
    pub jump: bool,
    pub sprint: bool,
    pub yaw: f32,
    pub dt: f32,
}

/// Deterministic character kinematic state used by prediction and server simulation.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KinematicState {
    pub position: Vec3,
    pub velocity: Vec3,
    pub grounded: bool,
    pub yaw: f32,
}

impl Default for KinematicState {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            grounded: true,
            yaw: 0.0,
        }
    }
}

/// Advances `state` deterministically by one `input` step with gravity, jumping, sprinting,
/// a `y = 0` ground plane, and horizontal arena bounds.
pub fn simulate_kinematic_step(state: &mut KinematicState, input: &PlayerInputCmd) {
    let dt = input.dt.clamp(0.0, 0.1);
    let mut flat_dir = Vec3::new(input.move_dir.x, 0.0, input.move_dir.z);
    if flat_dir.length_squared() > 1e-6 {
        flat_dir = flat_dir.normalize();
    } else {
        flat_dir = Vec3::ZERO;
    }

    let speed = WALK_SPEED * if input.sprint { SPRINT_MULTIPLIER } else { 1.0 };
    state.velocity.x = flat_dir.x * speed;
    state.velocity.z = flat_dir.z * speed;

    if input.jump && state.grounded {
        state.velocity.y = JUMP_IMPULSE;
        state.grounded = false;
    }

    state.velocity.y -= GRAVITY * dt;
    state.position += state.velocity * dt;

    if state.position.y <= 0.0 {
        state.position.y = 0.0;
        state.velocity.y = 0.0;
        state.grounded = true;
    }

    state.position.x = state.position.x.clamp(-ARENA_HALF_EXTENT, ARENA_HALF_EXTENT);
    state.position.z = state.position.z.clamp(-ARENA_HALF_EXTENT, ARENA_HALF_EXTENT);
    state.yaw = input.yaw;
}

/// Authoritative acknowledgment emitted by the server after processing client inputs.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ServerInputAck {
    pub peer_id: PeerId,
    pub last_processed_seq: u32,
    pub server_tick: u32,
    pub state: KinematicState,
}

/// Diagnostic result returned by [`PredictedEntityController::reconcile`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ReconciliationReport {
    pub corrected: bool,
    pub error_m: f32,
    pub replayed_inputs: usize,
}

/// Predicts local movement immediately and reconciles divergences by rewinding and replaying
/// unacknowledged input commands against authoritative server state.
#[derive(Clone, Debug)]
pub struct PredictedEntityController {
    state: KinematicState,
    prediction_enabled: bool,
    pending: VecDeque<(PlayerInputCmd, KinematicState)>,
    reconciliation_count: u64,
    last_error_m: f32,
    last_acked_seq: u32,
    has_ack: bool,
}

impl PredictedEntityController {
    /// Creates a new controller initialized at `initial` with client-side prediction enabled.
    pub fn new(initial: KinematicState) -> Self {
        Self {
            state: initial,
            prediction_enabled: true,
            pending: VecDeque::new(),
            reconciliation_count: 0,
            last_error_m: 0.0,
            last_acked_seq: 0,
            has_ack: false,
        }
    }

    /// Returns the current kinematic state (predicted when enabled, otherwise authoritative).
    pub fn state(&self) -> &KinematicState {
        &self.state
    }

    /// Returns `true` when local client-side prediction is enabled.
    pub fn prediction_enabled(&self) -> bool {
        self.prediction_enabled
    }

    /// Enables or disables local prediction simulation on [`Self::push_input`].
    pub fn set_prediction_enabled(&mut self, enabled: bool) {
        self.prediction_enabled = enabled;
    }

    /// Buffers `cmd` for reconciliation and simulates it immediately when prediction is enabled.
    pub fn push_input(&mut self, cmd: PlayerInputCmd) {
        if self.prediction_enabled {
            simulate_kinematic_step(&mut self.state, &cmd);
        }
        if self.pending.len() >= MAX_PENDING_INPUTS {
            self.pending.pop_front();
        }
        self.pending.push_back((cmd, self.state));
    }

    /// Reconciles local predicted history against `ack`, rewinding and replaying unacknowledged
    /// commands whenever the position divergence exceeds `threshold_m`.
    pub fn reconcile(&mut self, ack: &ServerInputAck, threshold_m: f32) -> ReconciliationReport {
        if self.has_ack
            && ack.last_processed_seq != self.last_acked_seq
            && !seq_more_recent(ack.last_processed_seq, self.last_acked_seq)
        {
            return ReconciliationReport {
                corrected: false,
                error_m: self.last_error_m,
                replayed_inputs: 0,
            };
        }

        let predicted_at_ack = self
            .pending
            .iter()
            .find(|(cmd, _)| cmd.seq == ack.last_processed_seq)
            .map(|(_, st)| *st)
            .unwrap_or(self.state);

        self.pending.retain(|(cmd, _)| {
            seq_more_recent(cmd.seq, ack.last_processed_seq)
        });
        self.has_ack = true;
        self.last_acked_seq = ack.last_processed_seq;

        let error_m = predicted_at_ack.position.distance(ack.state.position);
        self.last_error_m = error_m;

        if !self.prediction_enabled {
            let corrected = error_m > threshold_m;
            if corrected {
                self.reconciliation_count += 1;
            }
            self.state = ack.state;
            return ReconciliationReport {
                corrected,
                error_m,
                replayed_inputs: 0,
            };
        }

        if error_m > threshold_m {
            let mut corrected_state = ack.state;
            let mut replayed = 0usize;
            for (cmd, saved) in &mut self.pending {
                simulate_kinematic_step(&mut corrected_state, cmd);
                *saved = corrected_state;
                replayed += 1;
            }
            self.state = corrected_state;
            self.reconciliation_count += 1;
            ReconciliationReport {
                corrected: true,
                error_m,
                replayed_inputs: replayed,
            }
        } else {
            ReconciliationReport {
                corrected: false,
                error_m,
                replayed_inputs: 0,
            }
        }
    }

    /// Returns the number of unacknowledged input commands currently buffered.
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Returns how many server corrections have occurred since creation.
    pub fn reconciliation_count(&self) -> u64 {
        self.reconciliation_count
    }

    /// Returns the most recent reconciliation position error in meters.
    pub fn last_error_m(&self) -> f32 {
        self.last_error_m
    }
}

/// Axis-aligned hitbox snapshot for a single peer.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HitboxEntry {
    pub peer_id: PeerId,
    pub center: Vec3,
    pub half_extents: Vec3,
}

/// Full hitbox snapshot captured at an authoritative server tick.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldHitboxFrame {
    pub tick: u32,
    pub time_ms: f64,
    pub hitboxes: Vec<HitboxEntry>,
}

/// Shot validation request sent from a client to the authoritative server.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LagCompHitRequest {
    pub request_id: u32,
    pub shooter: PeerId,
    pub target: PeerId,
    pub ray_origin: Vec3,
    pub ray_dir: Vec3,
    pub max_dist: f32,
    pub client_view_time_ms: f64,
}

/// Server-authoritative result of a lag-compensated ray-hitbox validation test.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LagCompHitResult {
    pub request_id: u32,
    pub shooter: PeerId,
    pub target: PeerId,
    pub hit: bool,
    pub hit_point: Option<Vec3>,
    pub rewound_ms: f64,
    pub hitbox_center_at_hit: Option<Vec3>,
}

/// Maintains a 120-frame historical hitbox ring for bounded server-side rewind hit validation.
#[derive(Clone, Debug)]
pub struct LagCompensator {
    frames: VecDeque<WorldHitboxFrame>,
    max_rewind_ms: f64,
}

impl Default for LagCompensator {
    fn default() -> Self {
        Self::new(500.0)
    }
}

impl LagCompensator {
    /// Creates a new lag compensator clamping historical rewind to `max_rewind_ms`.
    pub fn new(max_rewind_ms: f64) -> Self {
        Self {
            frames: VecDeque::with_capacity(MAX_HITBOX_HISTORY_FRAMES),
            max_rewind_ms: max_rewind_ms.max(0.0),
        }
    }

    /// Returns the maximum permitted rewind duration in milliseconds.
    pub fn max_rewind_ms(&self) -> f64 {
        self.max_rewind_ms
    }

    /// Updates the maximum permitted rewind duration in milliseconds.
    pub fn set_max_rewind_ms(&mut self, max_rewind_ms: f64) {
        self.max_rewind_ms = max_rewind_ms.max(0.0);
    }

    /// Appends a server hitbox frame to the bounded history ring.
    pub fn record_frame(&mut self, frame: WorldHitboxFrame) {
        if let Some(last) = self.frames.back_mut() {
            if frame.tick == last.tick {
                *last = frame;
                return;
            }
        }
        if self.frames.len() >= MAX_HITBOX_HISTORY_FRAMES {
            self.frames.pop_front();
        }
        let insert_idx = self
            .frames
            .iter()
            .position(|existing| existing.time_ms > frame.time_ms);
        match insert_idx {
            Some(idx) => self.frames.insert(idx, frame),
            None => self.frames.push_back(frame),
        }
    }

    /// Evaluates `req` by clamping rewind to `<= max_rewind_ms`, linearly interpolating the
    /// target hitbox center between bracketing frames, and executing a slab ray-AABB test.
    pub fn evaluate_shot(
        &self,
        req: &LagCompHitRequest,
        current_server_time_ms: f64,
    ) -> LagCompHitResult {
        let requested_rewind = (current_server_time_ms - req.client_view_time_ms).max(0.0);
        let rewound_ms = requested_rewind.min(self.max_rewind_ms);
        let eval_time_ms = current_server_time_ms - rewound_ms;

        let dir_len_sq = req.ray_dir.length_squared();
        if dir_len_sq <= 1e-10 || req.max_dist <= 0.0 {
            return LagCompHitResult {
                request_id: req.request_id,
                shooter: req.shooter,
                target: req.target,
                hit: false,
                hit_point: None,
                rewound_ms,
                hitbox_center_at_hit: None,
            };
        }
        let dir = req.ray_dir / dir_len_sq.sqrt();

        let Some((center, half_extents)) = self.sample_target_hitbox(req.target, eval_time_ms)
        else {
            return LagCompHitResult {
                request_id: req.request_id,
                shooter: req.shooter,
                target: req.target,
                hit: false,
                hit_point: None,
                rewound_ms,
                hitbox_center_at_hit: None,
            };
        };

        let hit_dist = intersect_ray_aabb(req.ray_origin, dir, req.max_dist, center, half_extents);
        match hit_dist {
            Some(t) => LagCompHitResult {
                request_id: req.request_id,
                shooter: req.shooter,
                target: req.target,
                hit: true,
                hit_point: Some(req.ray_origin + dir * t),
                rewound_ms,
                hitbox_center_at_hit: Some(center),
            },
            None => LagCompHitResult {
                request_id: req.request_id,
                shooter: req.shooter,
                target: req.target,
                hit: false,
                hit_point: None,
                rewound_ms,
                hitbox_center_at_hit: None,
            },
        }
    }

    fn sample_target_hitbox(&self, target: PeerId, eval_time_ms: f64) -> Option<(Vec3, Vec3)> {
        let mut before: Option<(f64, HitboxEntry)> = None;
        let mut after: Option<(f64, HitboxEntry)> = None;

        for frame in &self.frames {
            let Some(entry) = frame.hitboxes.iter().find(|h| h.peer_id == target).copied() else {
                continue;
            };
            if frame.time_ms <= eval_time_ms {
                before = Some((frame.time_ms, entry));
            } else {
                after = Some((frame.time_ms, entry));
                break;
            }
        }

        match (before, after) {
            (Some((t0, h0)), Some((t1, h1))) => {
                let span = t1 - t0;
                let alpha = if span > 1e-6 {
                    ((eval_time_ms - t0) / span).clamp(0.0, 1.0) as f32
                } else {
                    1.0
                };
                Some((
                    h0.center.lerp(h1.center, alpha),
                    h0.half_extents.lerp(h1.half_extents, alpha),
                ))
            }
            (Some((_, h0)), None) => Some((h0.center, h0.half_extents)),
            (None, Some((_, h1))) => Some((h1.center, h1.half_extents)),
            (None, None) => None,
        }
    }
}

/// Slab-method ray vs. axis-aligned bounding box intersection test.
fn intersect_ray_aabb(
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    center: Vec3,
    half_extents: Vec3,
) -> Option<f32> {
    let min_b = center - half_extents;
    let max_b = center + half_extents;

    let mut t_min = 0.0_f32;
    let mut t_max = max_dist;

    for axis in 0..3 {
        let o = origin[axis];
        let d = dir[axis];
        let lo = min_b[axis];
        let hi = max_b[axis];

        if d.abs() < 1e-8 {
            if o < lo || o > hi {
                return None;
            }
        } else {
            let inv_d = 1.0 / d;
            let mut t1 = (lo - o) * inv_d;
            let mut t2 = (hi - o) * inv_d;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            t_min = t_min.max(t1);
            t_max = t_max.min(t2);
            if t_min > t_max {
                return None;
            }
        }
    }

    if t_min >= 0.0 && t_min <= max_dist {
        Some(t_min)
    } else {
        None
    }
}
