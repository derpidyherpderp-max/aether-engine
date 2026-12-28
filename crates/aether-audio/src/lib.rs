//! Aether Engine audio crate: kira spatial 3D/2D audio with bus mixing and graceful headless fallback.

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};

use glam::{Quat, Vec3};
use kira::backend::mock::{MockBackend, MockBackendSettings};
use kira::backend::Backend;
use kira::listener::ListenerHandle;
use kira::sound::static_sound::{StaticSoundData, StaticSoundHandle};
use kira::sound::PlaybackState;
use kira::track::{SpatialTrackBuilder, SpatialTrackHandle, TrackBuilder, TrackHandle};
use kira::{AudioManager, AudioManagerSettings, Decibels, DefaultBackend, Tween};
use thiserror::Error;

/// Logical mixer buses routed into Kira's main output track.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AudioBus {
    Master,
    Sfx,
    Music,
    Ui,
}

impl AudioBus {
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
    listener: ListenerHandle,
    sounds: HashMap<SoundInstanceId, StaticSoundHandle>,
    spatial_tracks: HashMap<SoundInstanceId, SpatialTrackHandle>,
}

impl<B: Backend> ActiveMixer<B> {
    fn from_manager(mut manager: AudioManager<B>) -> Result<Self, AudioError> {
        let sfx_track = manager
            .add_sub_track(TrackBuilder::new())
            .map_err(|e| AudioError::ResourceLimit(e.to_string()))?;
        let music_track = manager
            .add_sub_track(TrackBuilder::new())
            .map_err(|e| AudioError::ResourceLimit(e.to_string()))?;
        let ui_track = manager
            .add_sub_track(TrackBuilder::new())
            .map_err(|e| AudioError::ResourceLimit(e.to_string()))?;
        let listener = manager
            .add_listener(Vec3::ZERO, Quat::IDENTITY)
            .map_err(|e| AudioError::ResourceLimit(e.to_string()))?;
        Ok(Self {
            manager,
            sfx_track,
            music_track,
            ui_track,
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

    fn update_listener(&mut self, position: Vec3, rotation: Quat) {
        let tween = Tween::default();
        self.listener.set_position(position, tween);
        self.listener.set_orientation(rotation, tween);
    }

    fn prune_stopped(&mut self) {
        let stopped: Vec<SoundInstanceId> = self
            .sounds
            .iter()
            .filter_map(|(id, handle)| {
                (handle.state() == PlaybackState::Stopped).then_some(*id)
            })
            .collect();
        for id in stopped {
            self.sounds.remove(&id);
            self.spatial_tracks.remove(&id);
        }
    }

    fn play_static(
        &mut self,
        id: SoundInstanceId,
        data: StaticSoundData,
        bus: AudioBus,
    ) -> Result<(), AudioError> {
        self.prune_stopped();
        let handle = match bus {
            AudioBus::Master => self.manager.play(data),
            AudioBus::Sfx => self.sfx_track.play(data),
            AudioBus::Music => self.music_track.play(data),
            AudioBus::Ui => self.ui_track.play(data),
        }
        .map_err(|e| AudioError::PlayFailed(e.to_string()))?;
        self.sounds.insert(id, handle);
        Ok(())
    }

    fn play_spatial(
        &mut self,
        id: SoundInstanceId,
        data: StaticSoundData,
        position: Vec3,
    ) -> Result<(), AudioError> {
        self.prune_stopped();
        let mut track = self
            .sfx_track
            .add_spatial_sub_track(&self.listener, position, SpatialTrackBuilder::new())
            .map_err(|e| AudioError::ResourceLimit(e.to_string()))?;
        let handle = track
            .play(data)
            .map_err(|e| AudioError::PlayFailed(e.to_string()))?;
        self.sounds.insert(id, handle);
        self.spatial_tracks.insert(id, track);
        Ok(())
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

/// High-level Kira audio mixer supporting bus mixing, 3D spatial emitters, and headless fallback.
pub struct AudioEngine {
    backend: AudioBackend,
    bus_volumes: [f32; 4],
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
            AudioManager::<DefaultBackend>::new(AudioManagerSettings::default())
        }));

        match hardware_attempt {
            Ok(Ok(manager)) => match ActiveMixer::from_manager(manager) {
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
        let settings = AudioManagerSettings::<MockBackend> {
            backend_settings: MockBackendSettings { sample_rate: 48_000 },
            ..Default::default()
        };
        let manager =
            AudioManager::<MockBackend>::new(settings).expect("mock audio backend always initializes");
        let mixer =
            ActiveMixer::from_manager(manager).expect("mock audio mixer always has capacity");
        Self::with_backend(AudioBackend::Mock(Box::new(mixer)))
    }

    fn with_backend(backend: AudioBackend) -> Self {
        Self {
            backend,
            bus_volumes: [1.0; 4],
            listener_position: Vec3::ZERO,
            listener_rotation: Quat::IDENTITY,
            emitter_positions: HashMap::new(),
            next_id: 1,
        }
    }

    /// Returns `true` when running on the fallback headless mock backend.
    pub fn is_headless(&self) -> bool {
        matches!(self.backend, AudioBackend::Mock(_))
    }

    /// Sets the linear volume multiplier (`>= 0.0`) for `bus`.
    pub fn set_bus_volume(&mut self, bus: AudioBus, linear_volume: f32) {
        let clamped = linear_volume.max(0.0);
        self.bus_volumes[bus.index()] = clamped;
        match &mut self.backend {
            AudioBackend::Hardware(m) => m.set_bus_volume(bus, clamped),
            AudioBackend::Mock(m) => m.set_bus_volume(bus, clamped),
        }
    }

    /// Returns the last configured linear volume multiplier for `bus`.
    pub fn bus_volume(&self, bus: AudioBus) -> f32 {
        self.bus_volumes[bus.index()]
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
        match &mut self.backend {
            AudioBackend::Hardware(m) => m.play_static(id, data, bus)?,
            AudioBackend::Mock(m) => m.play_static(id, data, bus)?,
        }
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
        match &mut self.backend {
            AudioBackend::Hardware(m) => m.play_spatial(id, data, position)?,
            AudioBackend::Mock(m) => m.play_spatial(id, data, position)?,
        }
        self.emitter_positions.insert(id, position);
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
    }

    fn alloc_id(&mut self) -> SoundInstanceId {
        let id = SoundInstanceId(self.next_id);
        self.next_id += 1;
        id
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

        for bus in [AudioBus::Master, AudioBus::Sfx, AudioBus::Music, AudioBus::Ui] {
            assert_eq!(audio.bus_volume(bus), 1.0);
        }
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

        audio.update_emitter(id2, Vec3::new(-4.0, 1.0, 3.0));
        assert_eq!(
            audio.emitter_positions.get(&id2).copied(),
            Some(Vec3::new(-4.0, 1.0, 3.0))
        );

        audio.stop_all();
        assert!(audio.emitter_positions.is_empty());

        let missing = audio.play_file(Path::new("/nonexistent/sound.wav"), AudioBus::Sfx, 1.0, false);
        assert!(matches!(missing, Err(AudioError::LoadFailed { .. })));

        let _ = fs::remove_file(wav);
    }
}
