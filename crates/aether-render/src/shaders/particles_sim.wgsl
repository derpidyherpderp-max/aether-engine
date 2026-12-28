// Aether FX GPU compute particle simulation shader.
// Matches crates/aether-fx/src/gpu_types.rs and cpu_sim.rs math 1:1.

const TAU: f32 = 6.28318530718;
const PI: f32 = 3.14159265359;

struct GpuParticle {
    pos_age: vec4<f32>,   // xyz = world position, w = age (< 0 means never spawned)
    vel_life: vec4<f32>,  // xyz = world velocity, w = lifetime (<= 0 means dead)
    color: vec4<f32>,     // linear RGBA
    size_seed: vec4<f32>, // x = cur size, y = base size, z = unit seed, w = normalized age
};

struct GpuEmitterParams {
    emitter_pos_dt: vec4<f32>,
    time_seed_max_shape: vec4<f32>,
    shape_params: vec4<f32>,
    vel_min_speed_min: vec4<f32>,
    vel_max_speed_max: vec4<f32>,
    gravity_drag: vec4<f32>,
    vortex_axis_strength: vec4<f32>,
    turbulence_size_range: vec4<f32>,
    life_range_size_curve: vec4<f32>,
    color_start: vec4<f32>,
    color_mid: vec4<f32>,
    color_end: vec4<f32>,
    spawn_emissive_blend: vec4<f32>,
    vortex_extra: vec4<f32>,
    _pad0: vec4<f32>,
    _pad1: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> params: GpuEmitterParams;
@group(0) @binding(1)
var<storage, read_write> particles: array<GpuParticle>;

fn pcg_hash(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let shift = (state >> 28u) + 4u;
    let word = ((state >> shift) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(state: ptr<function, u32>) -> f32 {
    *state = pcg_hash(*state);
    return f32(*state & 0x00FFFFFFu) / 16777216.0;
}

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let lsq = dot(v, v);
    if lsq > 1e-8 && lsq < 1e20 {
        return v / sqrt(lsq);
    }
    return fallback;
}

fn sample_unit_sphere(rng: ptr<function, u32>) -> vec3<f32> {
    let z = mix(-1.0, 1.0, rand01(rng));
    let phi = rand01(rng) * TAU;
    let r = sqrt(max(1.0 - z * z, 0.0));
    return vec3<f32>(r * cos(phi), z, r * sin(phi));
}

struct ShapeSample {
    offset: vec3<f32>,
    dir: vec3<f32>,
};

fn sample_shape(shape_kind: u32, p: vec4<f32>, rng: ptr<function, u32>) -> ShapeSample {
    var out: ShapeSample;
    if shape_kind == 1u {
        // Sphere
        let radius = max(p.x, 0.0);
        let dir = sample_unit_sphere(rng);
        let r = select(radius * pow(max(rand01(rng), 0.0), 1.0 / 3.0), radius, p.y > 0.5);
        out.offset = dir * r;
        out.dir = dir;
    } else if shape_kind == 2u {
        // Cone aligned along +Y
        let angle_rad = clamp(p.x, 0.0, PI);
        let base_radius = max(p.y, 0.0);
        let disk_phi = rand01(rng) * TAU;
        let disk_r = base_radius * sqrt(rand01(rng));
        out.offset = vec3<f32>(cos(disk_phi) * disk_r, 0.0, sin(disk_phi) * disk_r);
        let dir_phi = rand01(rng) * TAU;
        let cos_theta = mix(cos(angle_rad), 1.0, rand01(rng));
        let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
        out.dir = vec3<f32>(sin_theta * cos(dir_phi), cos_theta, sin_theta * sin(dir_phi));
    } else if shape_kind == 3u {
        // Box
        let hx = max(p.x, 0.0);
        let hy = max(p.y, 0.0);
        let hz = max(p.z, 0.0);
        let offset = vec3<f32>(
            mix(-hx, hx, rand01(rng)),
            mix(-hy, hy, rand01(rng)),
            mix(-hz, hz, rand01(rng)),
        );
        out.offset = offset;
        out.dir = safe_normalize(offset, vec3<f32>(0.0, 1.0, 0.0));
    } else if shape_kind == 4u {
        // Ring in XZ plane
        let radius = max(p.x, 0.0);
        let phi = rand01(rng) * TAU;
        let radial = vec3<f32>(cos(phi), 0.0, sin(phi));
        out.offset = radial * radius;
        out.dir = safe_normalize(radial * 0.65 + vec3<f32>(0.0, 0.76, 0.0), vec3<f32>(0.0, 1.0, 0.0));
    } else {
        // Point
        out.offset = vec3<f32>(0.0);
        out.dir = sample_unit_sphere(rng);
    }
    return out;
}

fn vortex_accel(offset: vec3<f32>, axis: vec3<f32>, strength: f32, radius: f32) -> vec3<f32> {
    let along = axis * dot(offset, axis);
    let radial = offset - along;
    let dist = length(radial);
    if dist < 1e-4 {
        return vec3<f32>(0.0);
    }
    let radial_dir = radial / dist;
    let tangent = safe_normalize(cross(axis, radial), vec3<f32>(0.0));
    let inv_r = dist / max(radius, 0.05);
    let falloff = (dist / (dist + 0.15)) / (1.0 + inv_r * inv_r);
    return tangent * (strength * falloff) - radial_dir * (abs(strength) * 0.2 * falloff);
}

fn curl_turbulence(p: vec3<f32>, time: f32, freq: f32, strength: f32) -> vec3<f32> {
    let q = p * freq + vec3<f32>(time * 0.37, time * 0.23, -time * 0.31);
    let cx = 0.7 * cos(q.x + 0.7 * q.y) - cos(q.z + 0.7 * q.x);
    let cy = 0.7 * cos(q.y + 0.7 * q.z) - cos(q.x + 0.7 * q.y);
    let cz = 0.7 * cos(q.z + 0.7 * q.x) - cos(q.y + 0.7 * q.z);
    return vec3<f32>(cx, cy, cz) * (0.5 * strength);
}

fn eval_color_over_life(start: vec4<f32>, mid: vec4<f32>, end: vec4<f32>, t: f32) -> vec4<f32> {
    if t < 0.5 {
        return mix(start, mid, t * 2.0);
    }
    return mix(mid, end, (t - 0.5) * 2.0);
}

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = u32(max(params.time_seed_max_shape.z, 0.0));
    if idx >= count || idx >= arrayLength(&particles) {
        return;
    }

    let emitter_pos = params.emitter_pos_dt.xyz;
    let dt = clamp(params.emitter_pos_dt.w, 0.0, 0.25);
    let elapsed = max(params.time_seed_max_shape.x, 0.0);
    let seed = u32(max(params.time_seed_max_shape.y, 0.0));
    let shape_kind = u32(params.time_seed_max_shape.w + 0.5);

    let lo_vel = min(params.vel_min_speed_min.xyz, params.vel_max_speed_max.xyz);
    let hi_vel = max(params.vel_min_speed_min.xyz, params.vel_max_speed_max.xyz);
    let speed_min = min(max(params.vel_min_speed_min.w, 0.0), max(params.vel_max_speed_max.w, 0.0));
    let speed_max = max(max(params.vel_min_speed_min.w, 0.0), max(params.vel_max_speed_max.w, 0.0));

    let gravity = params.gravity_drag.xyz;
    let drag = max(params.gravity_drag.w, 0.0);
    let vortex_axis = safe_normalize(params.vortex_axis_strength.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let vortex_strength = params.vortex_axis_strength.w;
    let vortex_radius = max(params.vortex_extra.x, 0.05);
    let turb_freq = max(params.turbulence_size_range.x, 0.0);
    let turb_strength = max(params.turbulence_size_range.y, 0.0);
    let size_min = min(max(params.turbulence_size_range.z, 0.0), max(params.turbulence_size_range.w, 0.0));
    let size_max = max(max(params.turbulence_size_range.z, 0.0), max(params.turbulence_size_range.w, 0.0));
    let life_min = min(max(params.life_range_size_curve.x, 0.01), max(params.life_range_size_curve.y, 0.01));
    let life_max = max(max(params.life_range_size_curve.x, 0.01), max(params.life_range_size_curve.y, 0.01));
    let start_scale = max(params.life_range_size_curve.z, 0.0);
    let end_scale = max(params.life_range_size_curve.w, 0.0);

    let intensity = max(params.vortex_extra.w, 0.0);
    let spawn_rate = max(params.spawn_emissive_blend.x, 0.0) * intensity;
    let looping = params.spawn_emissive_blend.w > 0.5;
    let burst_count = max(params.vortex_extra.y, 0.0) * intensity;
    let burst_interval = max(params.vortex_extra.z, 0.0);

    var expected_spawns = spawn_rate * dt;
    if burst_count > 0.0 && dt > 0.0 {
        let prev_t = max(elapsed - dt, 0.0);
        let initial_burst = elapsed <= dt;
        let interval_crossed = burst_interval > 0.0 && floor(elapsed / burst_interval) > floor(prev_t / burst_interval);
        if initial_burst || (looping && interval_crossed) {
            expected_spawns += burst_count;
        }
    }
    let spawn_prob = clamp(expected_spawns / max(f32(count), 1.0), 0.0, 1.0);
    let time_salt = u32(elapsed * 1000.0);

    var rng = pcg_hash(idx * 0x85EBCA6Bu + seed * 0xC2B2AE35u + time_salt * 0x27D4EB2Du);
    var p = particles[idx];
    let raw_age = p.pos_age.w;
    let raw_life = p.vel_life.w;
    let unit_seed = clamp(p.size_seed.z, 0.0, 1.0);
    let is_alive = raw_life > 0.0 && raw_age >= 0.0 && raw_age < raw_life;

    if !is_alive {
        let never_spawned = raw_age < 0.0;
        let can_spawn = (looping || never_spawned) && spawn_prob > 0.0;
        if can_spawn && (spawn_prob >= 1.0 || rand01(&rng) < spawn_prob) {
            let s = sample_shape(shape_kind, params.shape_params, &rng);
            let base_vel = vec3<f32>(
                mix(lo_vel.x, hi_vel.x, rand01(&rng)),
                mix(lo_vel.y, hi_vel.y, rand01(&rng)),
                mix(lo_vel.z, hi_vel.z, rand01(&rng)),
            );
            let speed = mix(speed_min, speed_max, rand01(&rng));
            let vel = base_vel + s.dir * speed;
            let pos = emitter_pos + s.offset;
            let life = mix(life_min, life_max, rand01(&rng));
            let base_size = mix(size_min, size_max, rand01(&rng));
            p.pos_age = vec4<f32>(pos, 0.0);
            p.vel_life = vec4<f32>(vel, life);
            p.color = params.color_start;
            p.size_seed = vec4<f32>(base_size * start_scale, base_size, unit_seed, 0.0);
        } else {
            let retired_age = select(max(raw_life, 0.0), -1.0, never_spawned);
            p.pos_age = vec4<f32>(0.0, 0.0, 0.0, retired_age);
            p.vel_life = vec4<f32>(0.0, 0.0, 0.0, max(raw_life, 0.0));
            p.color = vec4<f32>(0.0);
            p.size_seed = vec4<f32>(0.0, 0.0, unit_seed, 0.0);
        }
        particles[idx] = p;
        return;
    }

    let new_age = raw_age + dt;
    if new_age >= raw_life {
        p.pos_age.w = raw_life;
        p.color = vec4<f32>(0.0);
        p.size_seed = vec4<f32>(0.0, 0.0, unit_seed, 0.0);
        particles[idx] = p;
        return;
    }

    var pos = p.pos_age.xyz;
    var vel = p.vel_life.xyz;
    let base_size = max(p.size_seed.y, 0.0);

    var accel = gravity;
    if abs(vortex_strength) > 0.0 {
        accel += vortex_accel(pos - emitter_pos, vortex_axis, vortex_strength, vortex_radius);
    }
    if turb_strength > 0.0 && turb_freq > 0.0 {
        accel += curl_turbulence(pos, elapsed, turb_freq, turb_strength);
    }

    vel += accel * dt;
    if drag > 0.0 {
        vel *= exp(-drag * dt);
    }
    pos += vel * dt;

    let t = clamp(new_age / raw_life, 0.0, 1.0);
    p.pos_age = vec4<f32>(pos, new_age);
    p.vel_life = vec4<f32>(vel, raw_life);
    p.color = eval_color_over_life(params.color_start, params.color_mid, params.color_end, t);
    p.size_seed = vec4<f32>(max(base_size * mix(start_scale, end_scale, t), 0.0), base_size, unit_seed, t);
    particles[idx] = p;
}
