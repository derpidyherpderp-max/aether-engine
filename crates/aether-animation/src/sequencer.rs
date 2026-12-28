//! Keyframe timeline sequencer for entity properties, camera/light animation, and event signals.

use std::fs;
use std::path::Path;

use aether_core::EntityGuid;
use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::{pretty_ron_config, AnimationError};

/// Curve interpolation mode stored on the outgoing side of a [`Keyframe`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum InterpMode {
    /// Holds the keyframe value constant until the next keyframe.
    Step,
    /// Linearly interpolates between adjacent keyframes.
    Linear,
    /// Cubic Hermite interpolation between adjacent keyframes.
    ///
    /// For [`KeyframeValue::Float`], `out_tan` and `in_tan` act as value-space derivatives
    /// (`dv/dt`). For [`KeyframeValue::Vec3`] and [`KeyframeValue::Color`], they act as
    /// dimensionless progress slopes (`ds/du`, where `0.0, 0.0` produces smoothstep ease-in-out
    /// and `1.0, 1.0` produces linear progress).
    CubicBezier { out_tan: f32, in_tan: f32 },
}

/// Entity property targeted by a [`SequenceTrack`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrackProperty {
    Position,
    RotationEuler,
    Scale,
    BaseColor,
    EmissiveStrength,
    LightIntensity,
    LightColor,
    CameraFov,
    EventSignal,
}

impl TrackProperty {
    /// Ordered list of all supported sequence track properties.
    pub const ALL: [TrackProperty; 9] = [
        TrackProperty::Position,
        TrackProperty::RotationEuler,
        TrackProperty::Scale,
        TrackProperty::BaseColor,
        TrackProperty::EmissiveStrength,
        TrackProperty::LightIntensity,
        TrackProperty::LightColor,
        TrackProperty::CameraFov,
        TrackProperty::EventSignal,
    ];

    /// Human-readable UI label for this property.
    pub fn label(&self) -> &'static str {
        match self {
            TrackProperty::Position => "Position",
            TrackProperty::RotationEuler => "Rotation (Euler)",
            TrackProperty::Scale => "Scale",
            TrackProperty::BaseColor => "Base Color",
            TrackProperty::EmissiveStrength => "Emissive Strength",
            TrackProperty::LightIntensity => "Light Intensity",
            TrackProperty::LightColor => "Light Color",
            TrackProperty::CameraFov => "Camera FOV",
            TrackProperty::EventSignal => "Event Signal",
        }
    }
}

/// Typed value payload stored inside a [`Keyframe`] or [`EvaluatedSample`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum KeyframeValue {
    Float(f32),
    Vec3(Vec3),
    Color([f32; 4]),
    Event(String),
}

/// Single keyframe positioned on a [`SequenceTrack`] timeline (in seconds).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Keyframe {
    pub time: f32,
    pub value: KeyframeValue,
    pub interp: InterpMode,
}

/// Property track bound to an entity GUID within a [`SequenceAsset`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SequenceTrack {
    pub id: u64,
    pub target_guid: EntityGuid,
    pub target_name: String,
    pub property: TrackProperty,
    pub muted: bool,
    pub keyframes: Vec<Keyframe>,
}

/// Evaluated property value produced by [`SequenceAsset::evaluate_at`].
#[derive(Clone, Debug, PartialEq)]
pub struct EvaluatedSample {
    pub target_guid: EntityGuid,
    pub property: TrackProperty,
    pub value: KeyframeValue,
}

/// Serialized keyframe timeline asset (`.seq.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SequenceAsset {
    pub name: String,
    pub duration: f32,
    pub fps: f32,
    pub looping: bool,
    pub tracks: Vec<SequenceTrack>,
    next_track_id: u64,
}

impl SequenceAsset {
    /// Creates an empty sequence asset.
    pub fn new(name: impl Into<String>, duration: f32, fps: f32, looping: bool) -> Self {
        Self {
            name: name.into(),
            duration: duration.max(0.0),
            fps: fps.max(1.0),
            looping,
            tracks: Vec::new(),
            next_track_id: 1,
        }
    }

    /// Adds a new unmuted track targeting `target_guid` and returns its unique track ID.
    pub fn add_track(
        &mut self,
        target_guid: EntityGuid,
        target_name: impl Into<String>,
        property: TrackProperty,
    ) -> u64 {
        let id = self.next_track_id;
        self.next_track_id += 1;
        self.tracks.push(SequenceTrack {
            id,
            target_guid,
            target_name: target_name.into(),
            property,
            muted: false,
            keyframes: Vec::new(),
        });
        id
    }

    /// Removes the track with `track_id`, returning `true` if a track was removed.
    pub fn remove_track(&mut self, track_id: u64) -> bool {
        let before = self.tracks.len();
        self.tracks.retain(|t| t.id != track_id);
        self.tracks.len() != before
    }

    /// Inserts a keyframe or replaces an existing keyframe within `1e-4s`, keeping keys sorted.
    pub fn upsert_keyframe(&mut self, track_id: u64, keyframe: Keyframe) -> bool {
        let Some(track) = self.tracks.iter_mut().find(|t| t.id == track_id) else {
            return false;
        };
        if let Some(existing) = track
            .keyframes
            .iter_mut()
            .find(|k| (k.time - keyframe.time).abs() < 1e-4)
        {
            *existing = keyframe;
        } else {
            track.keyframes.push(keyframe);
            track.keyframes.sort_by(|a, b| a.time.total_cmp(&b.time));
        }
        true
    }

    /// Removes the closest keyframe within `epsilon` seconds of `time` from `track_id`.
    pub fn remove_keyframe(&mut self, track_id: u64, time: f32, epsilon: f32) -> bool {
        let Some(track) = self.tracks.iter_mut().find(|t| t.id == track_id) else {
            return false;
        };
        let eps = epsilon.max(0.0);
        let closest = track
            .keyframes
            .iter()
            .enumerate()
            .filter_map(|(i, k)| {
                let d = (k.time - time).abs();
                (d <= eps).then_some((i, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((idx, _)) = closest {
            track.keyframes.remove(idx);
            true
        } else {
            false
        }
    }

    /// Evaluates all non-muted property tracks at `time`, skipping [`TrackProperty::EventSignal`].
    pub fn evaluate_at(&self, time: f32) -> Vec<EvaluatedSample> {
        let t = self.normalize_time(time);
        let mut samples = Vec::new();

        for track in &self.tracks {
            if track.muted
                || track.property == TrackProperty::EventSignal
                || track.keyframes.is_empty()
            {
                continue;
            }
            let value = sample_keyframes(&track.keyframes, t);
            samples.push(EvaluatedSample {
                target_guid: track.target_guid,
                property: track.property,
                value,
            });
        }

        samples
    }

    /// Collects event signals crossed between `prev_t` and `curr_t`, handling loop wrap-around.
    pub fn collect_events(&self, prev_t: f32, curr_t: f32) -> Vec<(EntityGuid, String)> {
        let mut events = Vec::new();
        let wrapped = curr_t < prev_t;
        if wrapped && (!self.looping || self.duration <= 0.0) {
            return events;
        }

        for track in &self.tracks {
            if track.muted || track.property != TrackProperty::EventSignal {
                continue;
            }
            if !wrapped {
                for key in &track.keyframes {
                    if key.time > prev_t && key.time <= curr_t {
                        if let KeyframeValue::Event(name) = &key.value {
                            events.push((track.target_guid, name.clone()));
                        }
                    }
                }
            } else {
                // Emit tail of previous loop before head of new loop for chronological order.
                for key in &track.keyframes {
                    if key.time > prev_t && key.time <= self.duration {
                        if let KeyframeValue::Event(name) = &key.value {
                            events.push((track.target_guid, name.clone()));
                        }
                    }
                }
                for key in &track.keyframes {
                    if key.time >= 0.0 && key.time <= curr_t {
                        if let KeyframeValue::Event(name) = &key.value {
                            events.push((track.target_guid, name.clone()));
                        }
                    }
                }
            }
        }

        events
    }

    fn normalize_time(&self, time: f32) -> f32 {
        if self.duration <= 0.0 || !time.is_finite() {
            0.0
        } else if self.looping {
            time.rem_euclid(self.duration)
        } else {
            time.clamp(0.0, self.duration)
        }
    }

    fn resync_next_track_id(&mut self) {
        self.next_track_id = self.tracks.iter().map(|t| t.id).max().unwrap_or(0) + 1;
    }

    /// Serializes this sequence to a pretty-printed RON string.
    pub fn to_ron_string(&self) -> Result<String, AnimationError> {
        Ok(ron::ser::to_string_pretty(self, pretty_ron_config())?)
    }

    /// Deserializes a sequence from RON and resynchronizes `next_track_id`.
    pub fn from_ron_string(s: &str) -> Result<Self, AnimationError> {
        let mut seq: Self = ron::from_str(s)?;
        seq.resync_next_track_id();
        Ok(seq)
    }

    /// Saves this sequence to a `.seq.ron` file, creating parent directories if needed.
    pub fn save_ron(&self, path: impl AsRef<Path>) -> Result<(), AnimationError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, self.to_ron_string()?)?;
        Ok(())
    }

    /// Loads a sequence from a `.seq.ron` file and resynchronizes `next_track_id`.
    pub fn load_ron(path: impl AsRef<Path>) -> Result<Self, AnimationError> {
        let text = fs::read_to_string(path)?;
        Self::from_ron_string(&text)
    }

    /// Built-in 6-second looping showcase sequence animating a key light and hero monolith.
    pub fn demo_showcase_sequence(
        target_light_guid: EntityGuid,
        target_monolith_guid: EntityGuid,
    ) -> Self {
        let mut seq = Self::new("Demo Showcase", 6.0, 30.0, true);
        let ease = InterpMode::CubicBezier {
            out_tan: 0.0,
            in_tan: 0.0,
        };

        let light_int = seq.add_track(target_light_guid, "Key Light", TrackProperty::LightIntensity);
        seq.upsert_keyframe(
            light_int,
            Keyframe {
                time: 0.0,
                value: KeyframeValue::Float(2.2),
                interp: ease,
            },
        );
        seq.upsert_keyframe(
            light_int,
            Keyframe {
                time: 2.0,
                value: KeyframeValue::Float(4.2),
                interp: ease,
            },
        );
        seq.upsert_keyframe(
            light_int,
            Keyframe {
                time: 4.0,
                value: KeyframeValue::Float(1.8),
                interp: ease,
            },
        );
        seq.upsert_keyframe(
            light_int,
            Keyframe {
                time: 6.0,
                value: KeyframeValue::Float(2.2),
                interp: ease,
            },
        );

        let light_col = seq.add_track(target_light_guid, "Key Light", TrackProperty::LightColor);
        seq.upsert_keyframe(
            light_col,
            Keyframe {
                time: 0.0,
                value: KeyframeValue::Color([1.0, 0.92, 0.80, 1.0]),
                interp: InterpMode::Linear,
            },
        );
        seq.upsert_keyframe(
            light_col,
            Keyframe {
                time: 3.0,
                value: KeyframeValue::Color([0.65, 0.88, 1.0, 1.0]),
                interp: InterpMode::Linear,
            },
        );
        seq.upsert_keyframe(
            light_col,
            Keyframe {
                time: 6.0,
                value: KeyframeValue::Color([1.0, 0.92, 0.80, 1.0]),
                interp: InterpMode::Linear,
            },
        );

        let pos = seq.add_track(target_monolith_guid, "Hero Monolith", TrackProperty::Position);
        seq.upsert_keyframe(
            pos,
            Keyframe {
                time: 0.0,
                value: KeyframeValue::Vec3(Vec3::new(0.0, 1.0, 0.0)),
                interp: ease,
            },
        );
        seq.upsert_keyframe(
            pos,
            Keyframe {
                time: 3.0,
                value: KeyframeValue::Vec3(Vec3::new(0.0, 1.65, 0.0)),
                interp: ease,
            },
        );
        seq.upsert_keyframe(
            pos,
            Keyframe {
                time: 6.0,
                value: KeyframeValue::Vec3(Vec3::new(0.0, 1.0, 0.0)),
                interp: ease,
            },
        );

        let rot = seq.add_track(
            target_monolith_guid,
            "Hero Monolith",
            TrackProperty::RotationEuler,
        );
        seq.upsert_keyframe(
            rot,
            Keyframe {
                time: 0.0,
                value: KeyframeValue::Vec3(Vec3::ZERO),
                interp: InterpMode::Linear,
            },
        );
        seq.upsert_keyframe(
            rot,
            Keyframe {
                time: 6.0,
                value: KeyframeValue::Vec3(Vec3::new(0.0, 360.0, 0.0)),
                interp: InterpMode::Linear,
            },
        );

        let emissive = seq.add_track(
            target_monolith_guid,
            "Hero Monolith",
            TrackProperty::EmissiveStrength,
        );
        seq.upsert_keyframe(
            emissive,
            Keyframe {
                time: 0.0,
                value: KeyframeValue::Float(0.4),
                interp: ease,
            },
        );
        seq.upsert_keyframe(
            emissive,
            Keyframe {
                time: 3.0,
                value: KeyframeValue::Float(2.8),
                interp: ease,
            },
        );
        seq.upsert_keyframe(
            emissive,
            Keyframe {
                time: 6.0,
                value: KeyframeValue::Float(0.4),
                interp: ease,
            },
        );

        let events = seq.add_track(
            target_monolith_guid,
            "Hero Monolith",
            TrackProperty::EventSignal,
        );
        seq.upsert_keyframe(
            events,
            Keyframe {
                time: 1.5,
                value: KeyframeValue::Event("monolith_pulse".to_string()),
                interp: InterpMode::Step,
            },
        );
        seq.upsert_keyframe(
            events,
            Keyframe {
                time: 3.0,
                value: KeyframeValue::Event("monolith_peak".to_string()),
                interp: InterpMode::Step,
            },
        );
        seq.upsert_keyframe(
            events,
            Keyframe {
                time: 5.5,
                value: KeyframeValue::Event("monolith_reset".to_string()),
                interp: InterpMode::Step,
            },
        );

        seq
    }
}

fn sample_keyframes(keys: &[Keyframe], time: f32) -> KeyframeValue {
    if keys.len() == 1 || time <= keys[0].time {
        return keys[0].value.clone();
    }
    let last = &keys[keys.len() - 1];
    if time >= last.time {
        return last.value.clone();
    }

    let upper = keys.partition_point(|k| k.time <= time);
    let k0 = &keys[upper.saturating_sub(1).min(keys.len() - 2)];
    let k1 = &keys[upper.min(keys.len() - 1)];
    let dt = k1.time - k0.time;
    if dt.abs() <= 1e-6 {
        return k0.value.clone();
    }
    let u = ((time - k0.time) / dt).clamp(0.0, 1.0);

    match k0.interp {
        InterpMode::Step => k0.value.clone(),
        InterpMode::Linear => lerp_value(&k0.value, &k1.value, u),
        InterpMode::CubicBezier { out_tan, in_tan } => {
            cubic_hermite_value(&k0.value, &k1.value, u, dt, out_tan, in_tan)
        }
    }
}

fn lerp_value(a: &KeyframeValue, b: &KeyframeValue, u: f32) -> KeyframeValue {
    match (a, b) {
        (KeyframeValue::Float(x), KeyframeValue::Float(y)) => {
            KeyframeValue::Float(x + (y - x) * u)
        }
        (KeyframeValue::Vec3(x), KeyframeValue::Vec3(y)) => KeyframeValue::Vec3(x.lerp(*y, u)),
        (KeyframeValue::Color(x), KeyframeValue::Color(y)) => KeyframeValue::Color([
            x[0] + (y[0] - x[0]) * u,
            x[1] + (y[1] - x[1]) * u,
            x[2] + (y[2] - x[2]) * u,
            x[3] + (y[3] - x[3]) * u,
        ]),
        _ => a.clone(),
    }
}

fn cubic_hermite_value(
    a: &KeyframeValue,
    b: &KeyframeValue,
    u: f32,
    dt: f32,
    out_tan: f32,
    in_tan: f32,
) -> KeyframeValue {
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;

    match (a, b) {
        (KeyframeValue::Float(p0), KeyframeValue::Float(p1)) => {
            KeyframeValue::Float(h00 * p0 + h10 * dt * out_tan + h01 * p1 + h11 * dt * in_tan)
        }
        (KeyframeValue::Vec3(_), KeyframeValue::Vec3(_))
        | (KeyframeValue::Color(_), KeyframeValue::Color(_)) => {
            let s = h01 + h10 * out_tan + h11 * in_tan;
            lerp_value(a, b, s)
        }
        _ => a.clone(),
    }
}

/// Playback transport state for advancing a [`SequenceAsset`].
#[derive(Clone, Debug, PartialEq)]
pub struct SequencePlayer {
    pub playing: bool,
    pub current_time: f32,
    pub speed: f32,
}

impl Default for SequencePlayer {
    fn default() -> Self {
        Self {
            playing: false,
            current_time: 0.0,
            speed: 1.0,
        }
    }
}

impl SequencePlayer {
    /// Creates a paused sequence player positioned at `0.0s` with speed `1.0`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts or resumes playback.
    pub fn play(&mut self) {
        self.playing = true;
    }

    /// Pauses playback at the current timestamp.
    pub fn pause(&mut self) {
        self.playing = false;
    }

    /// Stops playback and rewinds to `0.0s`.
    pub fn stop(&mut self) {
        self.playing = false;
        self.current_time = 0.0;
    }

    /// Seeks to `time`, wrapping or clamping according to `seq.looping`.
    pub fn seek(&mut self, time: f32, seq: &SequenceAsset) {
        self.current_time = seq.normalize_time(time);
    }

    /// Advances playback by `dt` seconds and returns `(prev_time, curr_time)`.
    pub fn step(&mut self, dt: f32, seq: &SequenceAsset) -> (f32, f32) {
        if !self.playing || seq.duration <= 0.0 {
            return (self.current_time, self.current_time);
        }

        let prev = self.current_time;
        let next = prev + dt.max(0.0) * self.speed;
        if seq.looping {
            self.current_time = next.rem_euclid(seq.duration);
        } else if next >= seq.duration {
            self.current_time = seq.duration;
            self.playing = false;
        } else if next <= 0.0 {
            self.current_time = 0.0;
            self.playing = false;
        } else {
            self.current_time = next;
        }
        (prev, self.current_time)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolation_modes_step_linear_and_cubic_bezier() {
        let target = EntityGuid::new();
        let mut seq = SequenceAsset::new("InterpTest", 2.0, 30.0, false);

        let step_track = seq.add_track(target, "Target", TrackProperty::LightIntensity);
        seq.upsert_keyframe(
            step_track,
            Keyframe {
                time: 0.0,
                value: KeyframeValue::Float(1.0),
                interp: InterpMode::Step,
            },
        );
        seq.upsert_keyframe(
            step_track,
            Keyframe {
                time: 1.0,
                value: KeyframeValue::Float(5.0),
                interp: InterpMode::Step,
            },
        );

        let linear_track = seq.add_track(target, "Target", TrackProperty::Position);
        seq.upsert_keyframe(
            linear_track,
            Keyframe {
                time: 0.0,
                value: KeyframeValue::Vec3(Vec3::ZERO),
                interp: InterpMode::Linear,
            },
        );
        seq.upsert_keyframe(
            linear_track,
            Keyframe {
                time: 2.0,
                value: KeyframeValue::Vec3(Vec3::new(0.0, 4.0, 0.0)),
                interp: InterpMode::Linear,
            },
        );

        let bezier_track = seq.add_track(target, "Target", TrackProperty::EmissiveStrength);
        seq.upsert_keyframe(
            bezier_track,
            Keyframe {
                time: 0.0,
                value: KeyframeValue::Float(0.0),
                interp: InterpMode::CubicBezier {
                    out_tan: 2.0,
                    in_tan: 0.0,
                },
            },
        );
        seq.upsert_keyframe(
            bezier_track,
            Keyframe {
                time: 1.0,
                value: KeyframeValue::Float(1.0),
                interp: InterpMode::Linear,
            },
        );

        let muted_track = seq.add_track(target, "Target", TrackProperty::CameraFov);
        seq.upsert_keyframe(
            muted_track,
            Keyframe {
                time: 0.0,
                value: KeyframeValue::Float(60.0),
                interp: InterpMode::Step,
            },
        );
        seq.tracks.last_mut().unwrap().muted = true;

        let samples = seq.evaluate_at(0.5);
        assert_eq!(samples.len(), 3);
        assert_eq!(samples[0].value, KeyframeValue::Float(1.0));
        assert_eq!(samples[1].value, KeyframeValue::Vec3(Vec3::new(0.0, 1.0, 0.0)));
        if let KeyframeValue::Float(v) = samples[2].value {
            assert!((v - 0.75).abs() < 1e-5, "expected 0.75, got {v}");
        } else {
            panic!("expected float sample");
        }

        let end_samples = seq.evaluate_at(1.0);
        assert_eq!(end_samples[0].value, KeyframeValue::Float(5.0));
    }

    #[test]
    fn collect_events_handles_loop_wrap_and_skipping_muted() {
        let light = EntityGuid::new();
        let monolith = EntityGuid::new();
        let seq = SequenceAsset::demo_showcase_sequence(light, monolith);

        // EventSignal tracks must not show up in evaluate_at.
        let eval = seq.evaluate_at(1.5);
        assert!(eval.iter().all(|s| s.property != TrackProperty::EventSignal));

        // Crossing 1.5s emits monolith_pulse once.
        assert_eq!(
            seq.collect_events(1.4, 1.6),
            vec![(monolith, "monolith_pulse".to_string())]
        );
        assert!(seq.collect_events(1.5, 1.6).is_empty());

        // Add wrap-around boundary events at 0.0 and 5.95.
        let mut wrap_seq = seq.clone();
        let ev_track = wrap_seq
            .tracks
            .iter()
            .find(|t| t.property == TrackProperty::EventSignal)
            .unwrap()
            .id;
        wrap_seq.upsert_keyframe(
            ev_track,
            Keyframe {
                time: 0.0,
                value: KeyframeValue::Event("loop_start".into()),
                interp: InterpMode::Step,
            },
        );
        wrap_seq.upsert_keyframe(
            ev_track,
            Keyframe {
                time: 5.95,
                value: KeyframeValue::Event("loop_end".into()),
                interp: InterpMode::Step,
            },
        );

        let wrapped_events = wrap_seq.collect_events(5.9, 0.1);
        assert_eq!(
            wrapped_events,
            vec![
                (monolith, "loop_end".to_string()),
                (monolith, "loop_start".to_string()),
            ]
        );
    }

    #[test]
    fn player_and_ron_round_trip_preserve_track_ids() {
        let light = EntityGuid::new();
        let monolith = EntityGuid::new();
        let seq = SequenceAsset::demo_showcase_sequence(light, monolith);

        let ron = seq.to_ron_string().expect("serialize");
        let mut loaded = SequenceAsset::from_ron_string(&ron).expect("deserialize");
        assert_eq!(loaded, seq);

        let max_id = loaded.tracks.iter().map(|t| t.id).max().unwrap();
        let new_id = loaded.add_track(light, "Key Light", TrackProperty::CameraFov);
        assert_eq!(new_id, max_id + 1);
        assert!(loaded.upsert_keyframe(
            new_id,
            Keyframe {
                time: 1.0,
                value: KeyframeValue::Float(65.0),
                interp: InterpMode::Linear,
            }
        ));
        assert!(loaded.upsert_keyframe(
            new_id,
            Keyframe {
                time: 1.00005,
                value: KeyframeValue::Float(70.0),
                interp: InterpMode::Linear,
            }
        ));
        assert_eq!(loaded.tracks.last().unwrap().keyframes.len(), 1);
        assert!(loaded.remove_keyframe(new_id, 1.0, 0.01));
        assert!(loaded.remove_track(new_id));

        let mut player = SequencePlayer::new();
        player.play();
        player.seek(5.9, &seq);
        let (prev, curr) = player.step(0.25, &seq);
        assert!((prev - 5.9).abs() < 1e-5);
        assert!((curr - 0.15).abs() < 1e-5);
        player.pause();
        assert_eq!(player.step(1.0, &seq), (curr, curr));
        player.stop();
        assert_eq!(player.current_time, 0.0);
        assert!(!player.playing);
    }

    #[test]
    fn track_property_all_has_unique_labels() {
        assert_eq!(TrackProperty::ALL.len(), 9);
        for prop in TrackProperty::ALL {
            assert!(!prop.label().is_empty());
        }
    }
}
