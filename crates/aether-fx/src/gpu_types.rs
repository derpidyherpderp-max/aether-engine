//! GPU-aligned particle and emitter parameter layouts matching WGSL compute shaders 1:1.

use bytemuck::{Pod, Zeroable};

/// Per-particle state stored in the GPU compute storage buffer (64 bytes, 4 x `vec4<f32>`).
///
/// Field layout:
/// - `pos_age`: `xyz` = world-space position, `w` = age in seconds (`< 0.0` means never spawned).
/// - `vel_life`: `xyz` = world-space velocity, `w` = lifetime in seconds (`<= 0.0` means dead).
/// - `color`: linear RGBA color.
/// - `size_seed`: `x` = current world-space size, `y` = base spawned size,
///   `z` = deterministic per-particle unit seed in `[0.0, 1.0)`, `w` = normalized age in `[0.0, 1.0]`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuParticle {
    pub pos_age: [f32; 4],
    pub vel_life: [f32; 4],
    pub color: [f32; 4],
    pub size_seed: [f32; 4],
}

impl Default for GpuParticle {
    fn default() -> Self {
        Self {
            pos_age: [0.0, 0.0, 0.0, -1.0],
            vel_life: [0.0, 0.0, 0.0, 0.0],
            color: [0.0; 4],
            size_seed: [0.0; 4],
        }
    }
}

impl GpuParticle {
    /// Returns `true` when the particle has a positive lifetime and has not expired.
    #[inline]
    pub fn is_alive(&self) -> bool {
        self.vel_life[3] > 0.0 && self.pos_age[3] >= 0.0 && self.pos_age[3] < self.vel_life[3]
    }
}

/// GPU emitter uniform/storage parameter block (256 bytes, 16 x `vec4<f32>`).
///
/// Matches the WGSL uniform buffer layout 1:1 with explicit 16-byte row alignment.
///
/// Field layout:
/// - `emitter_pos_dt`: `xyz` = world origin, `w` = frame delta time (`dt`, seconds).
/// - `time_seed_max_shape`: `x` = elapsed time, `y` = seed masked to 24-bit exact integer float,
///   `z` = `max_particles`, `w` = shape kind (`0`=Point, `1`=Sphere, `2`=Cone, `3`=Box, `4`=Ring).
/// - `shape_params`:
///   - Point: unused.
///   - Sphere: `x` = radius, `y` = shell_only (`1.0` or `0.0`).
///   - Cone: `x` = half/cone angle in radians, `y` = base radius.
///   - Box: `xyz` = half extents.
///   - Ring: `x` = radius.
/// - `vel_min_speed_min`: `xyz` = minimum initial velocity, `w` = minimum initial speed.
/// - `vel_max_speed_max`: `xyz` = maximum initial velocity, `w` = maximum initial speed.
/// - `gravity_drag`: `xyz` = gravity acceleration, `w` = linear drag coefficient.
/// - `vortex_axis_strength`: `xyz` = normalized vortex axis, `w` = swirl strength.
/// - `turbulence_size_range`: `x` = frequency, `y` = strength, `z` = min size, `w` = max size.
/// - `life_range_size_curve`: `x` = min life, `y` = max life, `z` = start scale, `w` = end scale.
/// - `color_start`: initial RGBA color at normalized age `0.0`.
/// - `color_mid`: midpoint RGBA color at normalized age `0.5`.
/// - `color_end`: final RGBA color at normalized age `1.0`.
/// - `spawn_emissive_blend`: `x` = spawn rate (particles/sec), `y` = emissive boost,
///   `z` = blend mode (`0.0`=Additive, `1.0`=AlphaBlend), `w` = looping (`1.0` or `0.0`).
/// - `vortex_extra`: `x` = vortex radius, `y` = burst count, `z` = burst interval (seconds),
///   `w` = intensity scale.
/// - `_pad0`, `_pad1`: reserved padding keeping struct size at 256 bytes.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuEmitterParams {
    pub emitter_pos_dt: [f32; 4],
    pub time_seed_max_shape: [f32; 4],
    pub shape_params: [f32; 4],
    pub vel_min_speed_min: [f32; 4],
    pub vel_max_speed_max: [f32; 4],
    pub gravity_drag: [f32; 4],
    pub vortex_axis_strength: [f32; 4],
    pub turbulence_size_range: [f32; 4],
    pub life_range_size_curve: [f32; 4],
    pub color_start: [f32; 4],
    pub color_mid: [f32; 4],
    pub color_end: [f32; 4],
    pub spawn_emissive_blend: [f32; 4],
    pub vortex_extra: [f32; 4],
    pub _pad0: [f32; 4],
    pub _pad1: [f32; 4],
}

impl Default for GpuEmitterParams {
    fn default() -> Self {
        Self::zeroed()
    }
}

const _: () = assert!(std::mem::size_of::<GpuParticle>() == 64);
const _: () = assert!(std::mem::size_of::<GpuEmitterParams>() == 256);
