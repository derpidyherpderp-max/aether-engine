//! Deterministic CPU reference simulation matching the GPU compute particle math.

use std::f32::consts::TAU;

use glam::Vec3;

use crate::gpu_types::{GpuEmitterParams, GpuParticle};
use crate::system::MAX_PARTICLES_PER_EMITTER;

/// Allocates and initializes a dead particle buffer sized up to [`MAX_PARTICLES_PER_EMITTER`].
///
/// Each slot starts with `pos_age.w = -1.0` (never spawned) and `vel_life.w = 0.0` (dead),
/// plus a deterministic per-particle unit seed in `size_seed.z`.
pub fn init_particles_cpu(max_particles: u32, seed: u32) -> Vec<GpuParticle> {
    let count = max_particles.min(MAX_PARTICLES_PER_EMITTER) as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let mut rng = pcg_hash((i as u32) ^ seed.wrapping_mul(0x9E37_79B9));
        let unit_seed = rand01(&mut rng);
        out.push(GpuParticle {
            pos_age: [0.0, 0.0, 0.0, -1.0],
            vel_life: [0.0, 0.0, 0.0, 0.0],
            color: [0.0; 4],
            size_seed: [0.0, 0.0, unit_seed, 0.0],
        });
    }
    out
}

/// Advances a particle slice by one simulation step using [`GpuEmitterParams`].
///
/// All floating-point inputs and outputs are sanitized so malformed parameters or prior state
/// never propagate NaNs or infinities.
pub fn step_particles_cpu(particles: &mut [GpuParticle], params: &GpuEmitterParams) {
    let param_max = sanitize_finite(params.time_seed_max_shape[2], 0.0)
        .max(0.0)
        .min(MAX_PARTICLES_PER_EMITTER as f32) as usize;
    let count = particles.len().min(param_max);
    if count == 0 {
        return;
    }

    let emitter_pos = sanitize_vec3(Vec3::new(
        params.emitter_pos_dt[0],
        params.emitter_pos_dt[1],
        params.emitter_pos_dt[2],
    ));
    let dt = sanitize_finite(params.emitter_pos_dt[3], 0.0).clamp(0.0, 0.25);
    let elapsed = sanitize_finite(params.time_seed_max_shape[0], 0.0).max(0.0);
    let seed = sanitize_finite(params.time_seed_max_shape[1], 0.0).max(0.0) as u32;
    let shape_kind = sanitize_finite(params.time_seed_max_shape[3], 0.0).round() as u32;
    let shape_params = sanitize_arr4(params.shape_params);

    let vel_min = sanitize_vec3(Vec3::new(
        params.vel_min_speed_min[0],
        params.vel_min_speed_min[1],
        params.vel_min_speed_min[2],
    ));
    let vel_max = sanitize_vec3(Vec3::new(
        params.vel_max_speed_max[0],
        params.vel_max_speed_max[1],
        params.vel_max_speed_max[2],
    ));
    let lo_vel = vel_min.min(vel_max);
    let hi_vel = vel_min.max(vel_max);

    let speed_a = sanitize_finite(params.vel_min_speed_min[3], 0.0).max(0.0);
    let speed_b = sanitize_finite(params.vel_max_speed_max[3], 0.0).max(0.0);
    let speed_min = speed_a.min(speed_b);
    let speed_max = speed_a.max(speed_b);

    let gravity = sanitize_vec3(Vec3::new(
        params.gravity_drag[0],
        params.gravity_drag[1],
        params.gravity_drag[2],
    ));
    let drag = sanitize_finite(params.gravity_drag[3], 0.0).max(0.0);

    let vortex_axis = safe_normalize(
        sanitize_vec3(Vec3::new(
            params.vortex_axis_strength[0],
            params.vortex_axis_strength[1],
            params.vortex_axis_strength[2],
        )),
        Vec3::Y,
    );
    let vortex_strength = sanitize_finite(params.vortex_axis_strength[3], 0.0);
    let vortex_radius = sanitize_finite(params.vortex_extra[0], 1.0).max(0.05);

    let turb_freq = sanitize_finite(params.turbulence_size_range[0], 0.0).max(0.0);
    let turb_strength = sanitize_finite(params.turbulence_size_range[1], 0.0).max(0.0);

    let size_a = sanitize_finite(params.turbulence_size_range[2], 0.0).max(0.0);
    let size_b = sanitize_finite(params.turbulence_size_range[3], 0.0).max(0.0);
    let size_min = size_a.min(size_b);
    let size_max = size_a.max(size_b);

    let life_a = sanitize_finite(params.life_range_size_curve[0], 1.0).max(0.01);
    let life_b = sanitize_finite(params.life_range_size_curve[1], 1.0).max(0.01);
    let life_min = life_a.min(life_b);
    let life_max = life_a.max(life_b);
    let start_scale = sanitize_finite(params.life_range_size_curve[2], 1.0).max(0.0);
    let end_scale = sanitize_finite(params.life_range_size_curve[3], 0.0).max(0.0);

    let color_start = sanitize_color(params.color_start);
    let color_mid = sanitize_color(params.color_mid);
    let color_end = sanitize_color(params.color_end);

    let intensity = sanitize_finite(params.vortex_extra[3], 1.0).max(0.0);
    let spawn_rate = sanitize_finite(params.spawn_emissive_blend[0], 0.0).max(0.0) * intensity;
    let looping = params.spawn_emissive_blend[3] > 0.5;
    let burst_count = sanitize_finite(params.vortex_extra[1], 0.0).max(0.0) * intensity;
    let burst_interval = sanitize_finite(params.vortex_extra[2], 0.0).max(0.0);

    let mut expected_spawns = spawn_rate * dt;
    if burst_count > 0.0 && dt > 0.0 {
        let prev_t = (elapsed - dt).max(0.0);
        let initial_burst = elapsed <= dt;
        let interval_crossed = burst_interval > 0.0
            && (elapsed / burst_interval).floor() > (prev_t / burst_interval).floor();
        if initial_burst || (looping && interval_crossed) {
            expected_spawns += burst_count;
        }
    }
    let spawn_prob = (expected_spawns / count as f32).clamp(0.0, 1.0);
    let time_salt = (elapsed * 1000.0) as u32;

    for (idx, p) in particles[..count].iter_mut().enumerate() {
        let mut rng = pcg_hash(
            (idx as u32)
                .wrapping_mul(0x85EB_CA6B)
                .wrapping_add(seed.wrapping_mul(0xC2B2_AE35))
                .wrapping_add(time_salt.wrapping_mul(0x27D4_EB2D)),
        );

        let raw_age = sanitize_finite(p.pos_age[3], -1.0);
        let raw_life = sanitize_finite(p.vel_life[3], 0.0);
        let unit_seed = if p.size_seed[2].is_finite() {
            p.size_seed[2].clamp(0.0, 1.0)
        } else {
            rand01(&mut rng)
        };

        let is_alive = raw_life > 0.0 && raw_age >= 0.0 && raw_age < raw_life;
        if !is_alive {
            let never_spawned = raw_age < 0.0;
            let can_spawn = (looping || never_spawned) && spawn_prob > 0.0;
            if can_spawn && (spawn_prob >= 1.0 || rand01(&mut rng) < spawn_prob) {
                let (local_offset, shape_dir) = sample_shape(shape_kind, shape_params, &mut rng);
                let base_vel = Vec3::new(
                    lerp(lo_vel.x, hi_vel.x, rand01(&mut rng)),
                    lerp(lo_vel.y, hi_vel.y, rand01(&mut rng)),
                    lerp(lo_vel.z, hi_vel.z, rand01(&mut rng)),
                );
                let speed = lerp(speed_min, speed_max, rand01(&mut rng));
                let vel = base_vel + shape_dir * speed;
                let pos = emitter_pos + local_offset;
                let life = lerp(life_min, life_max, rand01(&mut rng));
                let base_size = lerp(size_min, size_max, rand01(&mut rng));
                let cur_size = base_size * start_scale;

                p.pos_age = [pos.x, pos.y, pos.z, 0.0];
                p.vel_life = [vel.x, vel.y, vel.z, life];
                p.color = color_start;
                p.size_seed = [cur_size, base_size, unit_seed, 0.0];
            } else {
                // Keep completed particles marked at `age == life` so non-looping emitters stay retired.
                let retired_age = if never_spawned { -1.0 } else { raw_life.max(0.0) };
                p.pos_age = [0.0, 0.0, 0.0, retired_age];
                p.vel_life = [0.0, 0.0, 0.0, raw_life.max(0.0)];
                p.color = [0.0; 4];
                p.size_seed = [0.0, 0.0, unit_seed, 0.0];
            }
            continue;
        }

        let new_age = raw_age + dt;
        if new_age >= raw_life {
            p.pos_age[3] = raw_life;
            p.color = [0.0; 4];
            p.size_seed = [0.0, 0.0, unit_seed, 0.0];
            continue;
        }

        let mut pos = sanitize_vec3(Vec3::new(p.pos_age[0], p.pos_age[1], p.pos_age[2]));
        let mut vel = sanitize_vec3(Vec3::new(p.vel_life[0], p.vel_life[1], p.vel_life[2]));
        let base_size = sanitize_finite(p.size_seed[1], size_min).max(0.0);

        let mut accel = gravity;
        if vortex_strength.abs() > 0.0 {
            accel += vortex_accel(pos - emitter_pos, vortex_axis, vortex_strength, vortex_radius);
        }
        if turb_strength > 0.0 && turb_freq > 0.0 {
            accel += curl_turbulence(pos, elapsed, turb_freq, turb_strength);
        }

        vel += accel * dt;
        if drag > 0.0 {
            let damp = (-drag * dt).exp();
            vel *= damp;
        }
        pos += vel * dt;

        let t = (new_age / raw_life).clamp(0.0, 1.0);
        let color = eval_color_over_life(color_start, color_mid, color_end, t);
        let cur_size = (base_size * lerp(start_scale, end_scale, t)).max(0.0);

        // Final finiteness guard in case external memory contained extreme floats that overflowed.
        if !pos.is_finite() || !vel.is_finite() || !cur_size.is_finite() {
            p.pos_age = [0.0, 0.0, 0.0, raw_life];
            p.vel_life = [0.0, 0.0, 0.0, raw_life];
            p.color = [0.0; 4];
            p.size_seed = [0.0, 0.0, unit_seed, 0.0];
            continue;
        }

        p.pos_age = [pos.x, pos.y, pos.z, new_age];
        p.vel_life = [vel.x, vel.y, vel.z, raw_life];
        p.color = sanitize_color(color);
        p.size_seed = [cur_size, base_size, unit_seed, t];
    }
}

/// Evaluates the 3-stop Color Over Life curve (`0.0 -> 0.5 -> 1.0`).
#[inline]
fn eval_color_over_life(start: [f32; 4], mid: [f32; 4], end: [f32; 4], t: f32) -> [f32; 4] {
    if t < 0.5 {
        lerp_arr4(start, mid, t * 2.0)
    } else {
        lerp_arr4(mid, end, (t - 0.5) * 2.0)
    }
}

#[inline]
fn sample_shape(shape_kind: u32, p: [f32; 4], rng: &mut u32) -> (Vec3, Vec3) {
    match shape_kind {
        // Sphere
        1 => {
            let radius = p[0].max(0.0);
            let shell_only = p[1] > 0.5;
            let dir = sample_unit_sphere(rng);
            let r = if shell_only {
                radius
            } else {
                radius * rand01(rng).cbrt()
            };
            (dir * r, dir)
        }
        // Cone aligned along +Y
        2 => {
            let angle_rad = p[0].clamp(0.0, std::f32::consts::PI);
            let base_radius = p[1].max(0.0);
            let disk_phi = rand01(rng) * TAU;
            let disk_r = base_radius * rand01(rng).sqrt();
            let offset = Vec3::new(disk_phi.cos() * disk_r, 0.0, disk_phi.sin() * disk_r);

            let dir_phi = rand01(rng) * TAU;
            let cos_theta_min = angle_rad.cos();
            let cos_theta = lerp(cos_theta_min, 1.0, rand01(rng));
            let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
            let dir = Vec3::new(
                sin_theta * dir_phi.cos(),
                cos_theta,
                sin_theta * dir_phi.sin(),
            );
            (offset, dir)
        }
        // Box
        3 => {
            let hx = p[0].max(0.0);
            let hy = p[1].max(0.0);
            let hz = p[2].max(0.0);
            let offset = Vec3::new(
                lerp(-hx, hx, rand01(rng)),
                lerp(-hy, hy, rand01(rng)),
                lerp(-hz, hz, rand01(rng)),
            );
            let dir = safe_normalize(offset, Vec3::Y);
            (offset, dir)
        }
        // Ring in XZ plane
        4 => {
            let radius = p[0].max(0.0);
            let phi = rand01(rng) * TAU;
            let radial = Vec3::new(phi.cos(), 0.0, phi.sin());
            let dir = safe_normalize(radial * 0.65 + Vec3::Y * 0.76, Vec3::Y);
            (radial * radius, dir)
        }
        // Point (default)
        _ => (Vec3::ZERO, sample_unit_sphere(rng)),
    }
}

#[inline]
fn sample_unit_sphere(rng: &mut u32) -> Vec3 {
    let z = lerp(-1.0, 1.0, rand01(rng));
    let phi = rand01(rng) * TAU;
    let r = (1.0 - z * z).max(0.0).sqrt();
    Vec3::new(r * phi.cos(), z, r * phi.sin())
}

/// Smooth bounded tangential vortex acceleration with a gentle inward pull.
#[inline]
fn vortex_accel(offset: Vec3, axis: Vec3, strength: f32, radius: f32) -> Vec3 {
    let along = axis * offset.dot(axis);
    let radial = offset - along;
    let dist = radial.length();
    if dist < 1e-4 {
        return Vec3::ZERO;
    }
    let radial_dir = radial / dist;
    let tangent = safe_normalize(axis.cross(radial), Vec3::ZERO);
    let inv_r = dist / radius.max(0.05);
    let falloff = (dist / (dist + 0.15)) / (1.0 + inv_r * inv_r);
    tangent * (strength * falloff) - radial_dir * (strength.abs() * 0.2 * falloff)
}

/// Analytic divergence-free trigonometric curl-noise approximation (identical in WGSL).
#[inline]
fn curl_turbulence(p: Vec3, time: f32, freq: f32, strength: f32) -> Vec3 {
    let q = p * freq + Vec3::new(time * 0.37, time * 0.23, -time * 0.31);
    let cx = 0.7 * (q.x + 0.7 * q.y).cos() - (q.z + 0.7 * q.x).cos();
    let cy = 0.7 * (q.y + 0.7 * q.z).cos() - (q.x + 0.7 * q.y).cos();
    let cz = 0.7 * (q.z + 0.7 * q.x).cos() - (q.y + 0.7 * q.z).cos();
    Vec3::new(cx, cy, cz) * (0.5 * strength)
}

#[inline]
fn pcg_hash(input: u32) -> u32 {
    let state = input.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let shift = (state >> 28).wrapping_add(4);
    let word = ((state >> shift) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

#[inline]
fn rand01(state: &mut u32) -> f32 {
    *state = pcg_hash(*state);
    (*state & 0x00FF_FFFF) as f32 / 16_777_216.0
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp_arr4(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    [
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
        lerp(a[3], b[3], t),
    ]
}

#[inline]
fn safe_normalize(v: Vec3, fallback: Vec3) -> Vec3 {
    let len_sq = v.length_squared();
    if len_sq.is_finite() && len_sq > 1e-8 {
        v / len_sq.sqrt()
    } else {
        fallback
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
fn sanitize_vec3(v: Vec3) -> Vec3 {
    Vec3::new(
        sanitize_finite(v.x, 0.0),
        sanitize_finite(v.y, 0.0),
        sanitize_finite(v.z, 0.0),
    )
}

#[inline]
fn sanitize_arr4(a: [f32; 4]) -> [f32; 4] {
    [
        sanitize_finite(a[0], 0.0),
        sanitize_finite(a[1], 0.0),
        sanitize_finite(a[2], 0.0),
        sanitize_finite(a[3], 0.0),
    ]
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
