//! Authoring assets, emitter shapes, modules, GPU parameter compilation, RON I/O, and presets.

use std::fs;
use std::path::Path;

use glam::Vec3;
use ron::ser::PrettyConfig;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::gpu_types::GpuEmitterParams;

/// Maximum particles simulated per emitter on both GPU and CPU reference backends.
pub const MAX_PARTICLES_PER_EMITTER: u32 = 4096;

/// Errors produced when loading, saving, or serializing Aether FX assets.
#[derive(Debug, Error)]
pub enum FxError {
    #[error("FX I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("FX RON serialization error: {0}")]
    RonSerialize(#[from] ron::Error),
    #[error("FX RON deserialization error: {0}")]
    RonDeserialize(#[from] ron::error::SpannedError),
}

/// Spatial region used to sample initial particle spawn positions and outward directions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum EmitterShape {
    #[default]
    Point,
    Sphere {
        radius: f32,
        shell_only: bool,
    },
    Cone {
        angle_deg: f32,
        radius: f32,
    },
    Box {
        half_extents: Vec3,
    },
    Ring {
        radius: f32,
    },
}

impl EmitterShape {
    /// Returns the numeric shape discriminant stored in `GpuEmitterParams::time_seed_max_shape.w`.
    pub fn kind_id(&self) -> f32 {
        match self {
            Self::Point => 0.0,
            Self::Sphere { .. } => 1.0,
            Self::Cone { .. } => 2.0,
            Self::Box { .. } => 3.0,
            Self::Ring { .. } => 4.0,
        }
    }

    /// Human-readable label for editor inspectors.
    pub fn title(&self) -> &'static str {
        match self {
            Self::Point => "Point",
            Self::Sphere { .. } => "Sphere",
            Self::Cone { .. } => "Cone",
            Self::Box { .. } => "Box",
            Self::Ring { .. } => "Ring",
        }
    }
}

/// Particle billboard compositing mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FxBlendMode {
    #[default]
    Additive,
    AlphaBlend,
}

impl FxBlendMode {
    /// Returns the numeric blend discriminant stored in `GpuEmitterParams::spawn_emissive_blend.z`.
    pub fn id(&self) -> f32 {
        match self {
            Self::Additive => 0.0,
            Self::AlphaBlend => 1.0,
        }
    }
}

/// Composable emitter module (Niagara-style stack entry).
///
/// When compiling to [`GpuEmitterParams`], `SpawnRate` and `Gravity` modules accumulate,
/// while other module variants override previous entries of the same kind.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum FxModule {
    SpawnRate {
        rate: f32,
    },
    SpawnBurst {
        count: u32,
        interval: f32,
    },
    InitialVelocity {
        min: Vec3,
        max: Vec3,
    },
    InitialSpeed {
        min: f32,
        max: f32,
    },
    InitialSize {
        min: f32,
        max: f32,
    },
    InitialLifetime {
        min: f32,
        max: f32,
    },
    Gravity {
        accel: Vec3,
    },
    Drag {
        coefficient: f32,
    },
    VortexForce {
        axis: Vec3,
        strength: f32,
        radius: f32,
    },
    CurlTurbulence {
        frequency: f32,
        strength: f32,
    },
    ColorOverLife {
        start: [f32; 4],
        mid: [f32; 4],
        end: [f32; 4],
    },
    SizeOverLife {
        start_scale: f32,
        end_scale: f32,
    },
}

impl FxModule {
    /// Returns a concise display name suitable for editor module stacks.
    pub fn title(&self) -> &'static str {
        match self {
            Self::SpawnRate { .. } => "Spawn Rate",
            Self::SpawnBurst { .. } => "Spawn Burst",
            Self::InitialVelocity { .. } => "Initial Velocity",
            Self::InitialSpeed { .. } => "Initial Speed",
            Self::InitialSize { .. } => "Initial Size",
            Self::InitialLifetime { .. } => "Initial Lifetime",
            Self::Gravity { .. } => "Gravity",
            Self::Drag { .. } => "Drag",
            Self::VortexForce { .. } => "Vortex Force",
            Self::CurlTurbulence { .. } => "Curl Turbulence",
            Self::ColorOverLife { .. } => "Color Over Life",
            Self::SizeOverLife { .. } => "Size Over Life",
        }
    }

    /// Returns the default catalog of all module types for the editor "Add Module" menu.
    pub fn catalog() -> Vec<FxModule> {
        vec![
            Self::SpawnRate { rate: 120.0 },
            Self::SpawnBurst {
                count: 24,
                interval: 1.5,
            },
            Self::InitialVelocity {
                min: Vec3::new(-0.5, 1.0, -0.5),
                max: Vec3::new(0.5, 2.5, 0.5),
            },
            Self::InitialSpeed { min: 0.5, max: 2.0 },
            Self::InitialSize {
                min: 0.06,
                max: 0.14,
            },
            Self::InitialLifetime { min: 0.8, max: 2.0 },
            Self::Gravity {
                accel: Vec3::new(0.0, -2.5, 0.0),
            },
            Self::Drag { coefficient: 0.4 },
            Self::VortexForce {
                axis: Vec3::Y,
                strength: 4.0,
                radius: 1.5,
            },
            Self::CurlTurbulence {
                frequency: 1.5,
                strength: 1.0,
            },
            Self::ColorOverLife {
                start: [1.0, 1.0, 1.0, 1.0],
                mid: [0.6, 0.85, 1.0, 0.85],
                end: [0.2, 0.4, 1.0, 0.0],
            },
            Self::SizeOverLife {
                start_scale: 1.0,
                end_scale: 0.1,
            },
        ]
    }
}

/// Serializable particle system asset (`.fx.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FxSystemAsset {
    pub name: String,
    pub max_particles: u32,
    pub looping: bool,
    pub blend_mode: FxBlendMode,
    pub shape: EmitterShape,
    pub emissive_boost: f32,
    pub modules: Vec<FxModule>,
}

impl Default for FxSystemAsset {
    fn default() -> Self {
        Self {
            name: "New FX System".to_string(),
            max_particles: 512,
            looping: true,
            blend_mode: FxBlendMode::Additive,
            shape: EmitterShape::Point,
            emissive_boost: 1.5,
            modules: vec![
                FxModule::SpawnRate { rate: 100.0 },
                FxModule::InitialVelocity {
                    min: Vec3::new(-0.4, 1.0, -0.4),
                    max: Vec3::new(0.4, 2.5, 0.4),
                },
                FxModule::InitialSize {
                    min: 0.06,
                    max: 0.14,
                },
                FxModule::InitialLifetime { min: 1.0, max: 2.0 },
                FxModule::ColorOverLife {
                    start: [1.0, 1.0, 1.0, 1.0],
                    mid: [0.7, 0.85, 1.0, 0.8],
                    end: [0.3, 0.6, 1.0, 0.0],
                },
                FxModule::SizeOverLife {
                    start_scale: 1.0,
                    end_scale: 0.1,
                },
            ],
        }
    }
}

impl FxSystemAsset {
    /// Compiles this authoring asset and per-frame runtime inputs into a 256-byte [`GpuEmitterParams`].
    ///
    /// `seed` is masked to 24 bits and stored as an exact integer float so WGSL `u32(...)`
    /// conversion is lossless and never introduces NaN/subnormal bit patterns.
    /// `intensity_scale` is stored in `vortex_extra.w` (not pre-multiplied into `spawn_rate` or
    /// `burst_count`) so GPU and CPU simulators apply it consistently without double-scaling.
    pub fn compile_gpu_params(
        &self,
        emitter_pos: Vec3,
        dt: f32,
        elapsed: f32,
        seed: u32,
        intensity_scale: f32,
    ) -> GpuEmitterParams {
        let mut spawn_rate = 0.0_f32;
        let mut burst_count = 0.0_f32;
        let mut burst_interval = 0.0_f32;
        let mut vel_min = Vec3::ZERO;
        let mut vel_max = Vec3::ZERO;
        let mut speed_min = 0.0_f32;
        let mut speed_max = 0.0_f32;
        let mut size_min = 0.08_f32;
        let mut size_max = 0.16_f32;
        let mut life_min = 1.0_f32;
        let mut life_max = 2.0_f32;
        let mut gravity = Vec3::ZERO;
        let mut drag = 0.0_f32;
        let mut vortex_axis = Vec3::Y;
        let mut vortex_strength = 0.0_f32;
        let mut vortex_radius = 1.0_f32;
        let mut turb_freq = 0.0_f32;
        let mut turb_strength = 0.0_f32;
        let mut color_start = [1.0_f32, 1.0, 1.0, 1.0];
        let mut color_mid = [1.0_f32, 1.0, 1.0, 0.8];
        let mut color_end = [1.0_f32, 1.0, 1.0, 0.0];
        let mut start_scale = 1.0_f32;
        let mut end_scale = 0.0_f32;

        for module in &self.modules {
            match *module {
                FxModule::SpawnRate { rate } => {
                    spawn_rate += sanitize_non_neg(rate);
                }
                FxModule::SpawnBurst { count, interval } => {
                    burst_count = count.min(MAX_PARTICLES_PER_EMITTER) as f32;
                    burst_interval = sanitize_non_neg(interval);
                }
                FxModule::InitialVelocity { min, max } => {
                    let a = sanitize_vec3(min);
                    let b = sanitize_vec3(max);
                    vel_min = a.min(b);
                    vel_max = a.max(b);
                }
                FxModule::InitialSpeed { min, max } => {
                    let a = sanitize_non_neg(min);
                    let b = sanitize_non_neg(max);
                    speed_min = a.min(b);
                    speed_max = a.max(b);
                }
                FxModule::InitialSize { min, max } => {
                    let a = sanitize_non_neg(min);
                    let b = sanitize_non_neg(max);
                    size_min = a.min(b);
                    size_max = a.max(b);
                }
                FxModule::InitialLifetime { min, max } => {
                    let a = sanitize_non_neg(min).max(0.01);
                    let b = sanitize_non_neg(max).max(0.01);
                    life_min = a.min(b);
                    life_max = a.max(b);
                }
                FxModule::Gravity { accel } => {
                    gravity += sanitize_vec3(accel);
                }
                FxModule::Drag { coefficient } => {
                    drag = sanitize_non_neg(coefficient);
                }
                FxModule::VortexForce {
                    axis,
                    strength,
                    radius,
                } => {
                    let clean_axis = sanitize_vec3(axis);
                    vortex_axis = if clean_axis.length_squared() > 1e-6 {
                        clean_axis.normalize()
                    } else {
                        Vec3::Y
                    };
                    vortex_strength = sanitize_finite(strength, 0.0);
                    vortex_radius = sanitize_non_neg(radius).max(0.05);
                }
                FxModule::CurlTurbulence {
                    frequency,
                    strength,
                } => {
                    turb_freq = sanitize_non_neg(frequency);
                    turb_strength = sanitize_non_neg(strength);
                }
                FxModule::ColorOverLife { start, mid, end } => {
                    color_start = sanitize_color(start);
                    color_mid = sanitize_color(mid);
                    color_end = sanitize_color(end);
                }
                FxModule::SizeOverLife {
                    start_scale: s0,
                    end_scale: s1,
                } => {
                    start_scale = sanitize_non_neg(s0);
                    end_scale = sanitize_non_neg(s1);
                }
            }
        }

        let pos = sanitize_vec3(emitter_pos);
        let safe_dt = sanitize_non_neg(dt).min(0.25);
        let safe_elapsed = sanitize_non_neg(elapsed);
        let safe_seed = (seed & 0x00FF_FFFF) as f32;
        let max_particles = self.max_particles.min(MAX_PARTICLES_PER_EMITTER) as f32;
        let safe_emissive = sanitize_non_neg(self.emissive_boost);
        let safe_intensity = sanitize_non_neg(intensity_scale);

        let shape_params = match self.shape {
            EmitterShape::Point => [0.0; 4],
            EmitterShape::Sphere { radius, shell_only } => [
                sanitize_non_neg(radius),
                if shell_only { 1.0 } else { 0.0 },
                0.0,
                0.0,
            ],
            EmitterShape::Cone { angle_deg, radius } => [
                sanitize_finite(angle_deg, 0.0)
                    .clamp(0.0, 180.0)
                    .to_radians(),
                sanitize_non_neg(radius),
                0.0,
                0.0,
            ],
            EmitterShape::Box { half_extents } => {
                let h = sanitize_vec3(half_extents).max(Vec3::ZERO);
                [h.x, h.y, h.z, 0.0]
            }
            EmitterShape::Ring { radius } => [sanitize_non_neg(radius), 0.0, 0.0, 0.0],
        };

        GpuEmitterParams {
            emitter_pos_dt: [pos.x, pos.y, pos.z, safe_dt],
            time_seed_max_shape: [safe_elapsed, safe_seed, max_particles, self.shape.kind_id()],
            shape_params,
            vel_min_speed_min: [vel_min.x, vel_min.y, vel_min.z, speed_min],
            vel_max_speed_max: [vel_max.x, vel_max.y, vel_max.z, speed_max],
            gravity_drag: [gravity.x, gravity.y, gravity.z, drag],
            vortex_axis_strength: [vortex_axis.x, vortex_axis.y, vortex_axis.z, vortex_strength],
            turbulence_size_range: [turb_freq, turb_strength, size_min, size_max],
            life_range_size_curve: [life_min, life_max, start_scale, end_scale],
            color_start,
            color_mid,
            color_end,
            spawn_emissive_blend: [
                spawn_rate,
                safe_emissive,
                self.blend_mode.id(),
                if self.looping { 1.0 } else { 0.0 },
            ],
            vortex_extra: [vortex_radius, burst_count, burst_interval, safe_intensity],
            _pad0: [0.0; 4],
            _pad1: [0.0; 4],
        }
    }

    /// Serializes this particle system asset to a pretty-formatted RON string.
    pub fn to_ron_string(&self) -> Result<String, FxError> {
        let cfg = PrettyConfig::new().depth_limit(6).enumerate_arrays(false);
        Ok(ron::ser::to_string_pretty(self, cfg)?)
    }

    /// Deserializes a particle system asset from RON text.
    pub fn from_ron_string(source: &str) -> Result<Self, FxError> {
        Ok(ron::from_str(source)?)
    }

    /// Saves this particle system asset to disk in RON format, creating parent directories if needed.
    pub fn save_ron(&self, path: impl AsRef<Path>) -> Result<(), FxError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let text = self.to_ron_string()?;
        fs::write(path, text)?;
        Ok(())
    }

    /// Loads a particle system asset from a RON file on disk.
    pub fn load_ron(path: impl AsRef<Path>) -> Result<Self, FxError> {
        let text = fs::read_to_string(path)?;
        Self::from_ron_string(&text)
    }

    /// Looks up a built-in FX preset by slug or display name (case-insensitive, `-`/space normalized).
    pub fn preset_by_name(name: &str) -> Option<Self> {
        let key = name.trim().to_ascii_lowercase().replace(['-', ' '], "_");
        match key.as_str() {
            "plasma_sparks" => Some(Self::preset_plasma_sparks()),
            "ember_fountain" => Some(Self::preset_ember_fountain()),
            "magic_aura" => Some(Self::preset_magic_aura()),
            _ => None,
        }
    }

    /// Cyan -> magenta -> gold sparks swirling upward in a vortex around a ring.
    pub fn preset_plasma_sparks() -> Self {
        Self {
            name: "Plasma Sparks".to_string(),
            max_particles: 1024,
            looping: true,
            blend_mode: FxBlendMode::Additive,
            shape: EmitterShape::Ring { radius: 0.85 },
            emissive_boost: 3.5,
            modules: vec![
                FxModule::SpawnRate { rate: 320.0 },
                FxModule::SpawnBurst {
                    count: 24,
                    interval: 1.8,
                },
                FxModule::InitialVelocity {
                    min: Vec3::new(-0.35, 1.4, -0.35),
                    max: Vec3::new(0.35, 2.8, 0.35),
                },
                FxModule::InitialSpeed { min: 0.3, max: 0.9 },
                FxModule::InitialSize {
                    min: 0.045,
                    max: 0.11,
                },
                FxModule::InitialLifetime { min: 0.9, max: 2.1 },
                FxModule::Gravity {
                    accel: Vec3::new(0.0, -0.45, 0.0),
                },
                FxModule::Drag { coefficient: 0.35 },
                FxModule::VortexForce {
                    axis: Vec3::Y,
                    strength: 6.5,
                    radius: 1.4,
                },
                FxModule::CurlTurbulence {
                    frequency: 1.6,
                    strength: 1.1,
                },
                FxModule::ColorOverLife {
                    start: [0.15, 0.95, 1.0, 1.0],
                    mid: [0.95, 0.22, 1.0, 0.92],
                    end: [1.0, 0.82, 0.18, 0.0],
                },
                FxModule::SizeOverLife {
                    start_scale: 1.15,
                    end_scale: 0.1,
                },
            ],
        }
    }

    /// Warm amber -> orange -> crimson embers rising from a cone with gravity and curl turbulence.
    pub fn preset_ember_fountain() -> Self {
        Self {
            name: "Ember Fountain".to_string(),
            max_particles: 768,
            looping: true,
            blend_mode: FxBlendMode::Additive,
            shape: EmitterShape::Cone {
                angle_deg: 24.0,
                radius: 0.35,
            },
            emissive_boost: 2.8,
            modules: vec![
                FxModule::SpawnRate { rate: 220.0 },
                FxModule::SpawnBurst {
                    count: 16,
                    interval: 2.2,
                },
                FxModule::InitialVelocity {
                    min: Vec3::new(-0.2, 0.5, -0.2),
                    max: Vec3::new(0.2, 1.1, 0.2),
                },
                FxModule::InitialSpeed { min: 2.2, max: 4.2 },
                FxModule::InitialSize {
                    min: 0.05,
                    max: 0.12,
                },
                FxModule::InitialLifetime { min: 1.0, max: 2.4 },
                FxModule::Gravity {
                    accel: Vec3::new(0.0, -1.65, 0.0),
                },
                FxModule::Drag { coefficient: 0.45 },
                FxModule::CurlTurbulence {
                    frequency: 2.0,
                    strength: 1.6,
                },
                FxModule::ColorOverLife {
                    start: [1.0, 0.85, 0.28, 1.0],
                    mid: [1.0, 0.38, 0.08, 0.95],
                    end: [0.75, 0.08, 0.05, 0.0],
                },
                FxModule::SizeOverLife {
                    start_scale: 1.0,
                    end_scale: 0.15,
                },
            ],
        }
    }

    /// Violet -> cyan arcane orbs drifting gently upward from a wide ring.
    pub fn preset_magic_aura() -> Self {
        Self {
            name: "Magic Aura".to_string(),
            max_particles: 512,
            looping: true,
            blend_mode: FxBlendMode::Additive,
            shape: EmitterShape::Ring { radius: 1.1 },
            emissive_boost: 2.4,
            modules: vec![
                FxModule::SpawnRate { rate: 110.0 },
                FxModule::InitialVelocity {
                    min: Vec3::new(-0.18, 0.35, -0.18),
                    max: Vec3::new(0.18, 0.85, 0.18),
                },
                FxModule::InitialSpeed {
                    min: 0.12,
                    max: 0.35,
                },
                FxModule::InitialSize {
                    min: 0.08,
                    max: 0.2,
                },
                FxModule::InitialLifetime { min: 1.8, max: 3.4 },
                FxModule::Drag { coefficient: 0.25 },
                FxModule::VortexForce {
                    axis: Vec3::Y,
                    strength: 1.8,
                    radius: 1.6,
                },
                FxModule::CurlTurbulence {
                    frequency: 0.9,
                    strength: 0.65,
                },
                FxModule::ColorOverLife {
                    start: [0.58, 0.24, 1.0, 0.95],
                    mid: [0.35, 0.58, 1.0, 0.9],
                    end: [0.16, 0.96, 1.0, 0.0],
                },
                FxModule::SizeOverLife {
                    start_scale: 0.85,
                    end_scale: 0.15,
                },
            ],
        }
    }
}

#[inline]
fn sanitize_finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

#[inline]
fn sanitize_non_neg(v: f32) -> f32 {
    sanitize_finite(v, 0.0).max(0.0)
}

#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    Vec3::new(
        sanitize_finite(v.x, 0.0),
        sanitize_finite(v.y, 0.0),
        sanitize_finite(v.z, 0.0),
    )
}

#[inline]
fn sanitize_color(c: [f32; 4]) -> [f32; 4] {
    [
        sanitize_finite(c[0], 0.0).max(0.0),
        sanitize_finite(c[1], 0.0).max(0.0),
        sanitize_finite(c[2], 0.0).max(0.0),
        sanitize_finite(c[3], 0.0).clamp(0.0, 1.0),
    ]
}
