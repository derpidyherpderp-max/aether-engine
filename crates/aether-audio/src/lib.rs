//! Aether Engine audio crate: kira spatial 3D/2D audio with bus mixing and graceful headless fallback.

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use glam::{Quat, Vec3};
use kira::backend::mock::{MockBackend, MockBackendSettings};
use kira::backend::Backend;
use kira::effect::eq_filter::{EqFilterBuilder, EqFilterHandle, EqFilterKind};
use kira::effect::filter::{FilterBuilder, FilterHandle, FilterMode};
use kira::effect::reverb::{ReverbBuilder, ReverbHandle};
use kira::listener::ListenerHandle;
use kira::sound::static_sound::{StaticSoundData, StaticSoundHandle, StaticSoundSettings};
use kira::sound::PlaybackState;
use kira::track::{
    MainTrackBuilder, SpatialTrackBuilder, SpatialTrackHandle, TrackBuilder, TrackHandle,
};
use kira::{AudioManager, AudioManagerSettings, Decibels, DefaultBackend, Frame, Mix, Tween};
use thiserror::Error;

const TEST_TONE_SAMPLE_RATE: u32 = 48_000;
const MIN_DB: f32 = -60.0;
const MAX_DB: f32 = 6.0;
const METER_DECAY_RATE: f32 = 6.0;
const ACTIVE_VOICE_FLOOR: f32 = 0.35;

/// Real-time per-bus DSP effect chain parameters (Low-Pass Filter, 3-band EQ, Stereo Reverb).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BusDspSettings {
    pub lowpass_enabled: bool,
    pub lowpass_cutoff_hz: f32,
    pub lowpass_resonance: f32,
    pub eq_low_db: f32,
    pub eq_mid_db: f32,
    pub eq_high_db: f32,
    pub reverb_mix: f32,
    pub reverb_feedback: f32,
    pub reverb_damping: f32,
}

impl Default for BusDspSettings {
    fn default() -> Self {
        Self::clean()
    }
}

impl BusDspSettings {
    /// Neutral bypass DSP configuration.
    pub fn clean() -> Self {
        Self {
            lowpass_enabled: false,
            lowpass_cutoff_hz: 18_000.0,
            lowpass_resonance: 0.0,
            eq_low_db: 0.0,
            eq_mid_db: 0.0,
            eq_high_db: 0.0,
            reverb_mix: 0.0,
            reverb_feedback: 0.65,
            reverb_damping: 0.35,
        }
    }

    /// Lush hall/cathedral reverb preset with gentle bass lift.
    pub fn cathedral_reverb() -> Self {
        Self {
            lowpass_enabled: false,
            lowpass_cutoff_hz: 14_000.0,
            lowpass_resonance: 0.05,
            eq_low_db: 2.5,
            eq_mid_db: -1.0,
            eq_high_db: 1.5,
            reverb_mix: 0.45,
            reverb_feedback: 0.90,
            reverb_damping: 0.22,
        }
    }

    /// Muffled underwater low-pass filter preset with subtle ambience.
    pub fn underwater_muffle() -> Self {
        Self {
            lowpass_enabled: true,
            lowpass_cutoff_hz: 520.0,
            lowpass_resonance: 0.35,
            eq_low_db: 5.0,
            eq_mid_db: -4.0,
            eq_high_db: -12.0,
            reverb_mix: 0.28,
            reverb_feedback: 0.72,
            reverb_damping: 0.68,
        }
    }

    /// Mid-focused tactical radio comms preset.
    pub fn radio_comms() -> Self {
        Self {
            lowpass_enabled: true,
            lowpass_cutoff_hz: 2_800.0,
            lowpass_resonance: 0.22,
            eq_low_db: -14.0,
            eq_mid_db: 6.5,
            eq_high_db: -8.0,
            reverb_mix: 0.06,
            reverb_feedback: 0.35,
            reverb_damping: 0.75,
        }
    }

    /// Returns `true` when all active DSP stages are effectively neutral/bypassed.
    pub fn is_clean(&self) -> bool {
        !self.lowpass_enabled
            && self.eq_low_db.abs() < 0.05
            && self.eq_mid_db.abs() < 0.05
            && self.eq_high_db.abs() < 0.05
            && self.reverb_mix < 0.005
    }

    /// Clamps every field to finite, safe real-time audio ranges.
    pub fn sanitized(self) -> Self {
        let finite_or = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        Self {
            lowpass_enabled: self.lowpass_enabled,
            lowpass_cutoff_hz: finite_or(self.lowpass_cutoff_hz, 18_000.0).clamp(80.0, 20_000.0),
            lowpass_resonance: finite_or(self.lowpass_resonance, 0.0).clamp(0.0, 0.95),
            eq_low_db: finite_or(self.eq_low_db, 0.0).clamp(-18.0, 18.0),
            eq_mid_db: finite_or(self.eq_mid_db, 0.0).clamp(-18.0, 18.0),
            eq_high_db: finite_or(self.eq_high_db, 0.0).clamp(-18.0, 18.0),
            reverb_mix: finite_or(self.reverb_mix, 0.0).clamp(0.0, 0.98),
            reverb_feedback: finite_or(self.reverb_feedback, 0.65).clamp(0.0, 0.98),
            reverb_damping: finite_or(self.reverb_damping, 0.35).clamp(0.0, 0.98),
        }
    }
}

struct BusDspHandles {
    filter: FilterHandle,
    eq_low: EqFilterHandle,
    eq_mid: EqFilterHandle,
    eq_high: EqFilterHandle,
    reverb: ReverbHandle,
}

impl BusDspHandles {
    fn attach_main(builder: &mut MainTrackBuilder) -> Self {
        let filter = builder.add_effect(
            FilterBuilder::new()
                .mode(FilterMode::LowPass)
                .cutoff(18_000.0)
                .resonance(0.0)
                .mix(Mix::DRY),
        );
        let eq_low = builder.add_effect(EqFilterBuilder::new(
            EqFilterKind::LowShelf,
            120.0,
            Decibels(0.0),
            0.707,
        ));
        let eq_mid = builder.add_effect(EqFilterBuilder::new(
            EqFilterKind::Bell,
            1_000.0,
            Decibels(0.0),
            1.0,
        ));
        let eq_high = builder.add_effect(EqFilterBuilder::new(
            EqFilterKind::HighShelf,
            6_000.0,
            Decibels(0.0),
            0.707,
        ));
        let reverb = builder.add_effect(
            ReverbBuilder::new()
                .feedback(0.65)
                .damping(0.35)
                .mix(Mix::DRY),
        );
        Self {
            filter,
            eq_low,
            eq_mid,
            eq_high,
            reverb,
        }
    }

    fn attach_sub(builder: &mut TrackBuilder) -> Self {
        let filter = builder.add_effect(
            FilterBuilder::new()
                .mode(FilterMode::LowPass)
                .cutoff(18_000.0)
                .resonance(0.0)
                .mix(Mix::DRY),
        );
        let eq_low = builder.add_effect(EqFilterBuilder::new(
            EqFilterKind::LowShelf,
            120.0,
            Decibels(0.0),
            0.707,
        ));
        let eq_mid = builder.add_effect(EqFilterBuilder::new(
            EqFilterKind::Bell,
            1_000.0,
            Decibels(0.0),
            1.0,
        ));
        let eq_high = builder.add_effect(EqFilterBuilder::new(
            EqFilterKind::HighShelf,
            6_000.0,
            Decibels(0.0),
            0.707,
        ));
        let reverb = builder.add_effect(
            ReverbBuilder::new()
                .feedback(0.65)
                .damping(0.35)
                .mix(Mix::DRY),
        );
        Self {
            filter,
            eq_low,
            eq_mid,
            eq_high,
            reverb,
        }
    }

    fn apply(&mut self, settings: BusDspSettings) {
        let s = settings.sanitized();
        let tween = Tween::default();
        self.filter.set_cutoff(f64::from(s.lowpass_cutoff_hz), tween);
        self.filter.set_resonance(f64::from(s.lowpass_resonance), tween);
        self.filter
            .set_mix(if s.lowpass_enabled { Mix::WET } else { Mix::DRY }, tween);
        self.eq_low.set_gain(Decibels(s.eq_low_db), tween);
        self.eq_mid.set_gain(Decibels(s.eq_mid_db), tween);
        self.eq_high.set_gain(Decibels(s.eq_high_db), tween);
        self.reverb.set_mix(Mix(s.reverb_mix), tween);
        self.reverb.set_feedback(f64::from(s.reverb_feedback), tween);
        self.reverb.set_damping(f64::from(s.reverb_damping), tween);
    }
}

/// Logical mixer buses routed into Kira's main output track.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AudioBus {
    Master,
    Sfx,
    Music,
    Ui,
}

impl AudioBus {
    /// Ordered list of all mixer buses.
    pub const ALL: [Self; 4] = [Self::Master, Self::Sfx, Self::Music, Self::Ui];

    /// Human-readable display label for mixer strips.
    pub fn label(self) -> &'static str {
        match self {
            Self::Master => "Master",
            Self::Sfx => "SFX",
            Self::Music => "Music",
            Self::Ui => "UI",
        }
    }

    fn index(self) -> usize {
        match self {
            Self::Master => 0,
            Self::Sfx => 1,
            Self::Music => 2,
            Self::Ui => 3,
        }
    }
}

/// Unique handle identifying a playing sound instance.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SoundInstanceId(pub u64);

/// Errors emitted when loading or playing audio clips.
#[derive(Debug, Error)]
pub enum AudioError {
    #[error("failed to load audio file '{path}': {message}")]
    LoadFailed { path: PathBuf, message: String },
    #[error("failed to play sound: {0}")]
    PlayFailed(String),
    #[error("audio resource limit reached: {0}")]
    ResourceLimit(String),
}

fn linear_to_decibels(linear: f32) -> Decibels {
    let v = linear.max(0.0);
    if v <= 0.0001 {
        Decibels::SILENCE
    } else {
        Decibels((20.0 * v.log10()).max(Decibels::SILENCE.0))
    }
}

struct ActiveMixer<B: Backend> {
    manager: AudioManager<B>,
    sfx_track: TrackHandle,
    music_track: TrackHandle,
    ui_track: TrackHandle,
    bus_dsp_handles: [BusDspHandles; 4],
    listener: ListenerHandle,
    sounds: HashMap<SoundInstanceId, StaticSoundHandle>,
    spatial_tracks: HashMap<SoundInstanceId, SpatialTrackHandle>,
}

impl<B: Backend> ActiveMixer<B> {
    fn from_manager(
        mut manager: AudioManager<B>,
        master_dsp: BusDspHandles,
    ) -> Result<Self, AudioError> {
        let mut sfx_builder = TrackBuilder::new();
        let sfx_dsp = BusDspHandles::attach_sub(&mut sfx_builder);
        let sfx_track = manager
            .add_sub_track(sfx_builder)
            .map_err(|e| AudioError::ResourceLimit(e.to_string()))?;

        let mut music_builder = TrackBuilder::new();
        let music_dsp = BusDspHandles::attach_sub(&mut music_builder);
        let music_track = manager
            .add_sub_track(music_builder)
            .map_err(|e| AudioError::ResourceLimit(e.to_string()))?;

        let mut ui_builder = TrackBuilder::new();
        let ui_dsp = BusDspHandles::attach_sub(&mut ui_builder);
        let ui_track = manager
            .add_sub_track(ui_builder)
            .map_err(|e| AudioError::ResourceLimit(e.to_string()))?;

        let listener = manager
            .add_listener(Vec3::ZERO, Quat::IDENTITY)
            .map_err(|e| AudioError::ResourceLimit(e.to_string()))?;
        Ok(Self {
            manager,
            sfx_track,
            music_track,
            ui_track,
            bus_dsp_handles: [master_dsp, sfx_dsp, music_dsp, ui_dsp],
            listener,
            sounds: HashMap::new(),
            spatial_tracks: HashMap::new(),
        })
    }

    fn set_bus_volume(&mut self, bus: AudioBus, linear_volume: f32) {
        let db = linear_to_decibels(linear_volume);
        let tween = Tween::default();
        match bus {
            AudioBus::Master => self.manager.main_track().set_volume(db, tween),
            AudioBus::Sfx => self.sfx_track.set_volume(db, tween),
            AudioBus::Music => self.music_track.set_volume(db, tween),
            AudioBus::Ui => self.ui_track.set_volume(db, tween),
        }
    }

    fn set_bus_dsp(&mut self, bus: AudioBus, settings: BusDspSettings) {
        self.bus_dsp_handles[bus.index()].apply(settings);
    }

    fn update_listener(&mut self, position: Vec3, rotation: Quat) {
        let tween = Tween::default();
        self.listener.set_position(position, tween);
        self.listener.set_orientation(rotation, tween);
    }

    fn prune_stopped(&mut self) -> Vec<SoundInstanceId> {
        let stopped: Vec<SoundInstanceId> = self
            .sounds
            .iter()
            .filter_map(|(id, handle)| {
                (handle.state() == PlaybackState::Stopped).then_some(*id)
            })
            .collect();
        for &id in &stopped {
            self.sounds.remove(&id);
            self.spatial_tracks.remove(&id);
        }
        stopped
    }

    fn is_voice_active(&self, id: SoundInstanceId) -> bool {
        self.sounds
            .get(&id)
            .is_some_and(|handle| handle.state() != PlaybackState::Stopped)
    }

    fn active_voice_count(&self) -> usize {
        self.sounds
            .values()
            .filter(|handle| handle.state() != PlaybackState::Stopped)
            .count()
    }

    fn play_static(
        &mut self,
        id: SoundInstanceId,
        data: StaticSoundData,
        bus: AudioBus,
    ) -> Result<Vec<SoundInstanceId>, AudioError> {
        let pruned = self.prune_stopped();
        let handle = match bus {
            AudioBus::Master => self.manager.play(data),
            AudioBus::Sfx => self.sfx_track.play(data),
            AudioBus::Music => self.music_track.play(data),
            AudioBus::Ui => self.ui_track.play(data),
        }
        .map_err(|e| AudioError::PlayFailed(e.to_string()))?;
        self.sounds.insert(id, handle);
        Ok(pruned)
    }

    fn play_spatial(
        &mut self,
        id: SoundInstanceId,
        data: StaticSoundData,
        position: Vec3,
    ) -> Result<Vec<SoundInstanceId>, AudioError> {
        let pruned = self.prune_stopped();
        let mut track = self
            .sfx_track
            .add_spatial_sub_track(&self.listener, position, SpatialTrackBuilder::new())
            .map_err(|e| AudioError::ResourceLimit(e.to_string()))?;
        let handle = track
            .play(data)
            .map_err(|e| AudioError::PlayFailed(e.to_string()))?;
        self.sounds.insert(id, handle);
        self.spatial_tracks.insert(id, track);
        Ok(pruned)
    }

    fn update_emitter(&mut self, id: SoundInstanceId, position: Vec3) {
        if let Some(track) = self.spatial_tracks.get_mut(&id) {
            track.set_position(position, Tween::default());
        }
    }

    fn stop_all(&mut self) {
        let tween = Tween::default();
        for handle in self.sounds.values_mut() {
            handle.stop(tween);
        }
        self.sounds.clear();
        self.spatial_tracks.clear();
    }
}

enum AudioBackend {
    Hardware(Box<ActiveMixer<DefaultBackend>>),
    Mock(Box<ActiveMixer<MockBackend>>),
}

/// High-level Kira audio mixer supporting bus mixing, mute/solo, dB controls, per-bus DSP, metering, 3D spatial emitters, and headless fallback.
pub struct AudioEngine {
    backend: AudioBackend,
    bus_volumes: [f32; 4],
    bus_dsp: [BusDspSettings; 4],
    mute: [bool; 4],
    solo: [bool; 4],
    meter_levels: [f32; 4],
    voice_buses: HashMap<SoundInstanceId, AudioBus>,
    listener_position: Vec3,
    listener_rotation: Quat,
    emitter_positions: HashMap<SoundInstanceId, Vec3>,
    next_id: u64,
}

impl Default for AudioEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioEngine {
    /// Initializes hardware audio via Kira's `DefaultBackend`, falling back cleanly to headless mode if unavailable.
    pub fn new() -> Self {
        let hardware_attempt = catch_unwind(AssertUnwindSafe(|| {
            let mut main_track_builder = MainTrackBuilder::new();
            let master_dsp = BusDspHandles::attach_main(&mut main_track_builder);
            let settings = AudioManagerSettings::<DefaultBackend> {
                main_track_builder,
                ..Default::default()
            };
            AudioManager::<DefaultBackend>::new(settings).map(|manager| (manager, master_dsp))
        }));

        match hardware_attempt {
            Ok(Ok((manager, master_dsp))) => match ActiveMixer::from_manager(manager, master_dsp) {
                Ok(mixer) => {
                    return Self::with_backend(AudioBackend::Hardware(Box::new(mixer)));
                }
                Err(err) => {
                    tracing::warn!("Audio mixer initialization failed ({err}); using headless backend");
                }
            },
            Ok(Err(err)) => {
                tracing::warn!("Audio device unavailable ({err}); falling back to headless backend");
            }
            Err(_) => {
                tracing::warn!("Audio backend panicked during init; falling back to headless backend");
            }
        }

        Self::new_headless()
    }

    /// Initializes a silent in-memory `MockBackend` with no OS audio device dependency.
    pub fn new_headless() -> Self {
        let mut main_track_builder = MainTrackBuilder::new();
        let master_dsp = BusDspHandles::attach_main(&mut main_track_builder);
        let settings = AudioManagerSettings::<MockBackend> {
            backend_settings: MockBackendSettings { sample_rate: 48_000 },
            main_track_builder,
            ..Default::default()
        };
        let manager =
            AudioManager::<MockBackend>::new(settings).expect("mock audio backend always initializes");
        let mixer = ActiveMixer::from_manager(manager, master_dsp)
            .expect("mock audio mixer always has capacity");
        Self::with_backend(AudioBackend::Mock(Box::new(mixer)))
    }

    fn with_backend(backend: AudioBackend) -> Self {
        Self {
            backend,
            bus_volumes: [1.0; 4],
            bus_dsp: [BusDspSettings::clean(); 4],
            mute: [false; 4],
            solo: [false; 4],
            meter_levels: [0.0; 4],
            voice_buses: HashMap::new(),
            listener_position: Vec3::ZERO,
            listener_rotation: Quat::IDENTITY,
            emitter_positions: HashMap::new(),
            next_id: 1,
        }
    }

    /// Returns the active DSP effect rack parameters for `bus`.
    pub fn bus_dsp(&self, bus: AudioBus) -> BusDspSettings {
        self.bus_dsp[bus.index()]
    }

    /// Updates and applies real-time Kira DSP effect parameters for `bus`.
    pub fn set_bus_dsp(&mut self, bus: AudioBus, settings: BusDspSettings) {
        let sanitized = settings.sanitized();
        self.bus_dsp[bus.index()] = sanitized;
        match &mut self.backend {
            AudioBackend::Hardware(m) => m.set_bus_dsp(bus, sanitized),
            AudioBackend::Mock(m) => m.set_bus_dsp(bus, sanitized),
        }
    }

    /// Resets all DSP effects on `bus` to neutral bypass settings.
    pub fn reset_bus_dsp(&mut self, bus: AudioBus) {
        self.set_bus_dsp(bus, BusDspSettings::clean());
    }

    /// Returns `true` when running on the fallback headless mock backend.
    pub fn is_headless(&self) -> bool {
        matches!(self.backend, AudioBackend::Mock(_))
    }

    /// Sets the linear volume multiplier (`>= 0.0`) for `bus` and re-applies effective mixer gains.
    pub fn set_bus_volume(&mut self, bus: AudioBus, linear_volume: f32) {
        let clamped = if linear_volume.is_finite() {
            linear_volume.max(0.0)
        } else {
            0.0
        };
        self.bus_volumes[bus.index()] = clamped;
        self.apply_effective_gains();
    }

    /// Returns the last configured linear volume multiplier for `bus`.
    pub fn bus_volume(&self, bus: AudioBus) -> f32 {
        self.bus_volumes[bus.index()]
    }

    /// Mutes or unmutes `bus` and re-applies effective gains to all Kira tracks.
    pub fn set_bus_mute(&mut self, bus: AudioBus, muted: bool) {
        self.mute[bus.index()] = muted;
        self.apply_effective_gains();
    }

    /// Returns `true` if `bus` is explicitly muted.
    pub fn is_bus_muted(&self, bus: AudioBus) -> bool {
        self.mute[bus.index()]
    }

    /// Solos or un-solos `bus` and re-applies effective gains to all Kira tracks.
    pub fn set_bus_solo(&mut self, bus: AudioBus, soloed: bool) {
        self.solo[bus.index()] = soloed;
        self.apply_effective_gains();
    }

    /// Returns `true` if `bus` is explicitly soloed.
    pub fn is_bus_soloed(&self, bus: AudioBus) -> bool {
        self.solo[bus.index()]
    }

    /// Computes the effective linear gain for `bus` after applying mute and solo rules.
    ///
    /// Master mute silences every bus. If any non-Master bus is soloed, non-soloed sub-buses
    /// evaluate to `0.0`.
    pub fn effective_bus_gain(&self, bus: AudioBus) -> f32 {
        if self.mute[AudioBus::Master.index()] || self.mute[bus.index()] {
            return 0.0;
        }
        if bus != AudioBus::Master {
            let any_sub_solo = [AudioBus::Sfx, AudioBus::Music, AudioBus::Ui]
                .iter()
                .any(|&b| self.solo[b.index()]);
            if any_sub_solo && !self.solo[bus.index()] {
                return 0.0;
            }
        }
        self.bus_volumes[bus.index()]
    }

    /// Returns the configured volume of `bus` in decibels, clamped to `-60.0..=6.0`.
    pub fn bus_db(&self, bus: AudioBus) -> f32 {
        let linear = self.bus_volumes[bus.index()];
        if linear <= 0.0 {
            MIN_DB
        } else {
            (20.0 * linear.log10()).clamp(MIN_DB, MAX_DB)
        }
    }

    /// Sets the volume of `bus` in decibels, clamped to `-60.0..=6.0` (`-60.0` maps to `0.0` linear).
    pub fn set_bus_db(&mut self, bus: AudioBus, db: f32) {
        let clamped_db = if db.is_nan() {
            MIN_DB
        } else {
            db.clamp(MIN_DB, MAX_DB)
        };
        let linear = if clamped_db <= MIN_DB {
            0.0
        } else {
            10.0f32.powf(clamped_db / 20.0)
        };
        self.set_bus_volume(bus, linear);
    }

    /// Returns the smoothed peak meter level (`0.0..=1.0`) for `bus`.
    pub fn bus_meter_level(&self, bus: AudioBus) -> f32 {
        self.meter_levels[bus.index()].clamp(0.0, 1.0)
    }

    /// Prunes stopped voices, decays meter levels exponentially, and keeps active voices subtly visible.
    pub fn tick_meters(&mut self, dt: f32) {
        let pruned = match &mut self.backend {
            AudioBackend::Hardware(m) => m.prune_stopped(),
            AudioBackend::Mock(m) => m.prune_stopped(),
        };
        self.remove_pruned_ids(&pruned);

        let decay = (-dt.max(0.0) * METER_DECAY_RATE).exp();
        for level in &mut self.meter_levels {
            *level *= decay;
            if *level < 1e-4 {
                *level = 0.0;
            }
        }

        let mut max_sub_level = 0.0f32;
        for bus in [AudioBus::Sfx, AudioBus::Music, AudioBus::Ui] {
            if self.active_voices_on_bus(bus) > 0 {
                let floor = (ACTIVE_VOICE_FLOOR * self.effective_bus_gain(bus).min(1.0)).clamp(0.0, 1.0);
                let idx = bus.index();
                self.meter_levels[idx] = self.meter_levels[idx].max(floor);
                max_sub_level = max_sub_level.max(self.meter_levels[idx]);
            }
        }

        if self.active_voice_count() > 0 {
            let master_gain = self.effective_bus_gain(AudioBus::Master).min(1.0);
            let master_floor = (ACTIVE_VOICE_FLOOR.max(max_sub_level) * master_gain).clamp(0.0, 1.0);
            let master_idx = AudioBus::Master.index();
            self.meter_levels[master_idx] = self.meter_levels[master_idx].max(master_floor);
        }
    }

    /// Returns the total number of currently active (non-stopped) sound voices.
    pub fn active_voice_count(&self) -> usize {
        match &self.backend {
            AudioBackend::Hardware(m) => m.active_voice_count(),
            AudioBackend::Mock(m) => m.active_voice_count(),
        }
    }

    /// Returns the number of currently active (non-stopped) sound voices routed directly to `bus`.
    pub fn active_voices_on_bus(&self, bus: AudioBus) -> usize {
        self.voice_buses
            .iter()
            .filter(|(id, assigned)| {
                **assigned == bus
                    && match &self.backend {
                        AudioBackend::Hardware(m) => m.is_voice_active(**id),
                        AudioBackend::Mock(m) => m.is_voice_active(**id),
                    }
            })
            .count()
    }

    /// Synthesizes an in-memory 48 kHz sine envelope tone, plays it on `bus`, and spikes meters.
    pub fn play_test_tone(
        &mut self,
        bus: AudioBus,
        freq_hz: f32,
        duration_secs: f32,
    ) -> Result<SoundInstanceId, AudioError> {
        let data = build_test_tone(freq_hz, duration_secs);
        let id = self.alloc_id();
        let pruned = match &mut self.backend {
            AudioBackend::Hardware(m) => m.play_static(id, data, bus)?,
            AudioBackend::Mock(m) => m.play_static(id, data, bus)?,
        };
        self.remove_pruned_ids(&pruned);
        self.voice_buses.insert(id, bus);
        self.spike_meters(bus, 0.85);
        Ok(id)
    }

    /// Updates the 3D spatial listener world position and orientation.
    pub fn update_listener(&mut self, position: Vec3, rotation: Quat) {
        self.listener_position = position;
        self.listener_rotation = rotation;
        match &mut self.backend {
            AudioBackend::Hardware(m) => m.update_listener(position, rotation),
            AudioBackend::Mock(m) => m.update_listener(position, rotation),
        }
    }

    /// Returns the current listener `(position, rotation)`.
    pub fn listener_pose(&self) -> (Vec3, Quat) {
        (self.listener_position, self.listener_rotation)
    }

    /// Loads and plays a non-spatial sound file routed to `bus`.
    pub fn play_file(
        &mut self,
        path: &Path,
        bus: AudioBus,
        volume: f32,
        looping: bool,
    ) -> Result<SoundInstanceId, AudioError> {
        let data = load_sound_data(path, volume, looping)?;
        let id = self.alloc_id();
        let pruned = match &mut self.backend {
            AudioBackend::Hardware(m) => m.play_static(id, data, bus)?,
            AudioBackend::Mock(m) => m.play_static(id, data, bus)?,
        };
        self.remove_pruned_ids(&pruned);
        self.voice_buses.insert(id, bus);
        self.spike_meters(bus, volume.clamp(0.0, 1.0));
        Ok(id)
    }

    /// Loads and plays a 3D spatialized sound file at `position` routed through the SFX bus.
    pub fn play_spatial_file(
        &mut self,
        path: &Path,
        position: Vec3,
        volume: f32,
        looping: bool,
    ) -> Result<SoundInstanceId, AudioError> {
        let data = load_sound_data(path, volume, looping)?;
        let id = self.alloc_id();
        let pruned = match &mut self.backend {
            AudioBackend::Hardware(m) => m.play_spatial(id, data, position)?,
            AudioBackend::Mock(m) => m.play_spatial(id, data, position)?,
        };
        self.remove_pruned_ids(&pruned);
        self.voice_buses.insert(id, AudioBus::Sfx);
        self.emitter_positions.insert(id, position);
        self.spike_meters(AudioBus::Sfx, volume.clamp(0.0, 1.0));
        Ok(id)
    }

    /// Updates the world-space position of an active spatial sound emitter.
    pub fn update_emitter(&mut self, id: SoundInstanceId, position: Vec3) {
        if self.emitter_positions.contains_key(&id) {
            self.emitter_positions.insert(id, position);
        }
        match &mut self.backend {
            AudioBackend::Hardware(m) => m.update_emitter(id, position),
            AudioBackend::Mock(m) => m.update_emitter(id, position),
        }
    }

    /// Stops all active sounds and releases spatial emitter tracks.
    pub fn stop_all(&mut self) {
        match &mut self.backend {
            AudioBackend::Hardware(m) => m.stop_all(),
            AudioBackend::Mock(m) => m.stop_all(),
        }
        self.emitter_positions.clear();
        self.voice_buses.clear();
        self.meter_levels = [0.0; 4];
    }

    fn apply_effective_gains(&mut self) {
        for bus in AudioBus::ALL {
            let effective = self.effective_bus_gain(bus);
            match &mut self.backend {
                AudioBackend::Hardware(m) => m.set_bus_volume(bus, effective),
                AudioBackend::Mock(m) => m.set_bus_volume(bus, effective),
            }
        }
    }

    fn remove_pruned_ids(&mut self, pruned: &[SoundInstanceId]) {
        for id in pruned {
            self.voice_buses.remove(id);
            self.emitter_positions.remove(id);
        }
    }

    fn spike_meters(&mut self, bus: AudioBus, amplitude: f32) {
        let bus_peak = (amplitude * self.effective_bus_gain(bus)).clamp(0.0, 1.0);
        let idx = bus.index();
        self.meter_levels[idx] = self.meter_levels[idx].max(bus_peak);

        let master_peak = if bus == AudioBus::Master {
            bus_peak
        } else {
            (bus_peak * self.effective_bus_gain(AudioBus::Master)).clamp(0.0, 1.0)
        };
        let master_idx = AudioBus::Master.index();
        self.meter_levels[master_idx] = self.meter_levels[master_idx].max(master_peak);
    }

    fn alloc_id(&mut self) -> SoundInstanceId {
        let id = SoundInstanceId(self.next_id);
        self.next_id += 1;
        id
    }
}

fn build_test_tone(freq_hz: f32, duration_secs: f32) -> StaticSoundData {
    let safe_freq = if freq_hz.is_finite() {
        freq_hz.clamp(20.0, 20_000.0)
    } else {
        440.0
    };
    let safe_dur = if duration_secs.is_finite() {
        duration_secs.clamp(0.01, 10.0)
    } else {
        0.25
    };
    let num_frames = ((safe_dur * TEST_TONE_SAMPLE_RATE as f32).round() as usize).max(1);
    let fade_frames = (num_frames / 10).clamp(1, (TEST_TONE_SAMPLE_RATE as usize) / 100);
    let mut frames = Vec::with_capacity(num_frames);
    for i in 0..num_frames {
        let t = i as f32 / TEST_TONE_SAMPLE_RATE as f32;
        let attack = if i < fade_frames {
            i as f32 / fade_frames as f32
        } else {
            1.0
        };
        let release = if i + fade_frames >= num_frames {
            (num_frames - 1 - i) as f32 / fade_frames as f32
        } else {
            1.0
        };
        let env = attack.min(release);
        let sample = (std::f32::consts::TAU * safe_freq * t).sin() * env * 0.4;
        frames.push(Frame::from_mono(sample));
    }
    StaticSoundData {
        sample_rate: TEST_TONE_SAMPLE_RATE,
        frames: Arc::from(frames),
        settings: StaticSoundSettings::new(),
        slice: None,
    }
}

fn load_sound_data(
    path: &Path,
    volume: f32,
    looping: bool,
) -> Result<StaticSoundData, AudioError> {
    let mut data = StaticSoundData::from_file(path).map_err(|e| AudioError::LoadFailed {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    data = data.volume(linear_to_decibels(volume));
    if looping {
        data = data.loop_region(..);
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn write_test_wav() -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "aether_audio_test_{}_{}.wav",
            std::process::id(),
            n
        ));
        let sample_rate: u32 = 44_100;
        let num_samples: u32 = 441;
        let data_bytes = num_samples * 2;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..num_samples {
            let s = ((i as f32 * 0.05).sin() * 8000.0) as i16;
            wav.extend_from_slice(&s.to_le_bytes());
        }
        fs::write(&path, wav).expect("write wav");
        path
    }

    #[test]
    fn headless_init_buses_and_listener() {
        let mut audio = AudioEngine::new_headless();
        assert!(audio.is_headless());

        for bus in AudioBus::ALL {
            assert_eq!(audio.bus_volume(bus), 1.0);
        }
        assert_eq!(AudioBus::Master.label(), "Master");
        assert_eq!(AudioBus::Sfx.label(), "SFX");
        assert_eq!(AudioBus::Music.label(), "Music");
        assert_eq!(AudioBus::Ui.label(), "UI");

        audio.set_bus_volume(AudioBus::Music, 0.35);
        audio.set_bus_volume(AudioBus::Sfx, -2.0);
        assert!((audio.bus_volume(AudioBus::Music) - 0.35).abs() < 1e-6);
        assert_eq!(audio.bus_volume(AudioBus::Sfx), 0.0);

        let pos = Vec3::new(1.0, 2.0, -3.0);
        let rot = Quat::from_rotation_y(0.5);
        audio.update_listener(pos, rot);
        assert_eq!(audio.listener_pose(), (pos, rot));
    }

    #[test]
    fn mute_solo_and_db_controls() {
        let mut audio = AudioEngine::new_headless();
        audio.set_bus_volume(AudioBus::Sfx, 0.8);
        audio.set_bus_volume(AudioBus::Music, 0.6);
        audio.set_bus_volume(AudioBus::Ui, 0.5);

        // Soloing SFX silences Music and UI while keeping SFX and Master active.
        audio.set_bus_solo(AudioBus::Sfx, true);
        assert!(audio.is_bus_soloed(AudioBus::Sfx));
        assert!((audio.effective_bus_gain(AudioBus::Sfx) - 0.8).abs() < 1e-6);
        assert_eq!(audio.effective_bus_gain(AudioBus::Music), 0.0);
        assert_eq!(audio.effective_bus_gain(AudioBus::Ui), 0.0);
        assert!((audio.effective_bus_gain(AudioBus::Master) - 1.0).abs() < 1e-6);

        // Soloing Music as well allows both SFX and Music.
        audio.set_bus_solo(AudioBus::Music, true);
        assert!((audio.effective_bus_gain(AudioBus::Music) - 0.6).abs() < 1e-6);
        assert_eq!(audio.effective_bus_gain(AudioBus::Ui), 0.0);

        // Bus mute overrides solo.
        audio.set_bus_mute(AudioBus::Sfx, true);
        assert!(audio.is_bus_muted(AudioBus::Sfx));
        assert_eq!(audio.effective_bus_gain(AudioBus::Sfx), 0.0);
        assert!((audio.effective_bus_gain(AudioBus::Music) - 0.6).abs() < 1e-6);

        // Master mute silences every bus.
        audio.set_bus_mute(AudioBus::Master, true);
        for bus in AudioBus::ALL {
            assert_eq!(audio.effective_bus_gain(bus), 0.0);
        }
        audio.set_bus_mute(AudioBus::Master, false);
        audio.set_bus_mute(AudioBus::Sfx, false);
        audio.set_bus_solo(AudioBus::Sfx, false);
        audio.set_bus_solo(AudioBus::Music, false);
        assert!((audio.effective_bus_gain(AudioBus::Ui) - 0.5).abs() < 1e-6);

        // dB clamping and round-trip.
        audio.set_bus_db(AudioBus::Music, -60.0);
        assert_eq!(audio.bus_volume(AudioBus::Music), 0.0);
        assert_eq!(audio.bus_db(AudioBus::Music), -60.0);

        audio.set_bus_db(AudioBus::Music, -120.0);
        assert_eq!(audio.bus_volume(AudioBus::Music), 0.0);
        assert_eq!(audio.bus_db(AudioBus::Music), -60.0);

        audio.set_bus_db(AudioBus::Music, 0.0);
        assert!((audio.bus_volume(AudioBus::Music) - 1.0).abs() < 1e-5);
        assert!(audio.bus_db(AudioBus::Music).abs() < 1e-4);

        audio.set_bus_db(AudioBus::Music, 24.0);
        assert!((audio.bus_db(AudioBus::Music) - 6.0).abs() < 1e-4);
        assert!((audio.bus_volume(AudioBus::Music) - 10.0f32.powf(6.0 / 20.0)).abs() < 1e-4);

        audio.set_bus_db(AudioBus::Sfx, -6.0);
        assert!((audio.bus_db(AudioBus::Sfx) + 6.0).abs() < 1e-4);
    }

    #[test]
    fn test_tone_meters_and_voice_counts() {
        let mut audio = AudioEngine::new_headless();
        assert_eq!(audio.active_voice_count(), 0);
        assert_eq!(audio.bus_meter_level(AudioBus::Sfx), 0.0);

        let id1 = audio
            .play_test_tone(AudioBus::Sfx, 440.0, 0.25)
            .expect("play sfx test tone");
        let id2 = audio
            .play_test_tone(AudioBus::Ui, 880.0, 0.25)
            .expect("play ui test tone");
        assert_ne!(id1, id2);

        assert_eq!(audio.active_voice_count(), 2);
        assert_eq!(audio.active_voices_on_bus(AudioBus::Sfx), 1);
        assert_eq!(audio.active_voices_on_bus(AudioBus::Ui), 1);
        assert_eq!(audio.active_voices_on_bus(AudioBus::Music), 0);

        let initial_sfx = audio.bus_meter_level(AudioBus::Sfx);
        let initial_master = audio.bus_meter_level(AudioBus::Master);
        assert!(initial_sfx > 0.8);
        assert!(initial_master > 0.8);

        // Decays exponentially while staying above the active-voice floor.
        audio.tick_meters(0.2);
        let after_decay = audio.bus_meter_level(AudioBus::Sfx);
        assert!(after_decay < initial_sfx);
        assert!(after_decay >= 0.34);

        audio.stop_all();
        assert_eq!(audio.active_voice_count(), 0);
        assert_eq!(audio.active_voices_on_bus(AudioBus::Sfx), 0);
        assert_eq!(audio.bus_meter_level(AudioBus::Sfx), 0.0);
        assert_eq!(audio.bus_meter_level(AudioBus::Master), 0.0);
    }

    #[test]
    fn auto_fallback_never_panics() {
        let mut audio = AudioEngine::new();
        audio.set_bus_volume(AudioBus::Master, 0.8);
        assert!((audio.bus_volume(AudioBus::Master) - 0.8).abs() < 1e-6);
    }

    #[test]
    fn play_spatial_update_emitter_and_stop_all() {
        let wav = write_test_wav();
        let mut audio = AudioEngine::new_headless();

        let id1 = audio
            .play_file(&wav, AudioBus::Ui, 0.5, false)
            .expect("play ui wav");
        let id2 = audio
            .play_spatial_file(&wav, Vec3::new(2.0, 0.0, -5.0), 0.75, true)
            .expect("play spatial wav");
        assert_ne!(id1, id2);
        assert_eq!(audio.active_voices_on_bus(AudioBus::Ui), 1);
        assert_eq!(audio.active_voices_on_bus(AudioBus::Sfx), 1);

        audio.update_emitter(id2, Vec3::new(-4.0, 1.0, 3.0));
        assert_eq!(
            audio.emitter_positions.get(&id2).copied(),
            Some(Vec3::new(-4.0, 1.0, 3.0))
        );

        audio.stop_all();
        assert!(audio.emitter_positions.is_empty());
        assert!(audio.voice_buses.is_empty());

        let missing = audio.play_file(Path::new("/nonexistent/sound.wav"), AudioBus::Sfx, 1.0, false);
        assert!(matches!(missing, Err(AudioError::LoadFailed { .. })));

        let _ = fs::remove_file(wav);
    }

    #[test]
    fn bus_dsp_presets_sanitization_and_playback() {
        let mut audio = AudioEngine::new_headless();
        for bus in AudioBus::ALL {
            assert!(audio.bus_dsp(bus).is_clean());
        }

        // Clamping guards NaN/inf and out-of-range parameters.
        audio.set_bus_dsp(
            AudioBus::Master,
            BusDspSettings {
                lowpass_enabled: true,
                lowpass_cutoff_hz: 10.0,
                lowpass_resonance: 5.0,
                eq_low_db: -50.0,
                eq_mid_db: f32::NAN,
                eq_high_db: 40.0,
                reverb_mix: 2.0,
                reverb_feedback: -1.0,
                reverb_damping: f32::INFINITY,
            },
        );
        let m = audio.bus_dsp(AudioBus::Master);
        assert_eq!(m.lowpass_cutoff_hz, 80.0);
        assert_eq!(m.lowpass_resonance, 0.95);
        assert_eq!(m.eq_low_db, -18.0);
        assert_eq!(m.eq_mid_db, 0.0);
        assert_eq!(m.eq_high_db, 18.0);
        assert_eq!(m.reverb_mix, 0.98);
        assert_eq!(m.reverb_feedback, 0.0);
        assert_eq!(m.reverb_damping, 0.35);
        assert!(!m.is_clean());

        // Presets apply cleanly across all buses and play tones without error.
        audio.set_bus_dsp(AudioBus::Sfx, BusDspSettings::cathedral_reverb());
        audio.set_bus_dsp(AudioBus::Music, BusDspSettings::underwater_muffle());
        audio.set_bus_dsp(AudioBus::Ui, BusDspSettings::radio_comms());
        assert!(audio.play_test_tone(AudioBus::Sfx, 440.0, 0.1).is_ok());
        assert!(audio.play_test_tone(AudioBus::Music, 220.0, 0.1).is_ok());
        assert!(audio.play_test_tone(AudioBus::Ui, 880.0, 0.1).is_ok());
        audio.stop_all();

        audio.reset_bus_dsp(AudioBus::Master);
        assert!(audio.bus_dsp(AudioBus::Master).is_clean());
    }
}
