// Aether FX camera-facing soft radial HDR billboard particle render shader.
// Supports both Additive and AlphaBlend pipelines feeding into HDR Bloom + ACES tonemap.

struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    cascade_view_proj: array<mat4x4<f32>, 3>,
    cascade_splits: vec4<f32>,
    camera_pos: vec4<f32>,
    params: vec4<f32>,
    clear_color: vec4<f32>,
    sun_dir: vec4<f32>,
    features: vec4<f32>,
    post_params: vec4<f32>,
    m3_features: vec4<f32>,
    fog_color_density: vec4<f32>,
    fog_params: vec4<f32>,
    grade_params: vec4<f32>,
    viewport_info: vec4<f32>,
};

struct GpuParticle {
    pos_age: vec4<f32>,
    vel_life: vec4<f32>,
    color: vec4<f32>,
    size_seed: vec4<f32>,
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
    spawn_emissive_blend: vec4<f32>, // y = emissive boost, z = blend mode
    vortex_extra: vec4<f32>,
    _pad0: vec4<f32>,
    _pad1: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;
@group(1) @binding(0)
var<uniform> params: GpuEmitterParams;
@group(1) @binding(1)
var<storage, read> particles: array<GpuParticle>;

struct ParticleVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

fn quad_offset(corner: u32) -> vec2<f32> {
    switch corner {
        case 0u: { return vec2<f32>(-1.0, -1.0); }
        case 1u: { return vec2<f32>( 1.0, -1.0); }
        case 2u: { return vec2<f32>( 1.0,  1.0); }
        case 3u: { return vec2<f32>(-1.0, -1.0); }
        case 4u: { return vec2<f32>( 1.0,  1.0); }
        default: { return vec2<f32>(-1.0,  1.0); }
    }
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> ParticleVsOut {
    let p_idx = vid / 6u;
    let corner = vid % 6u;
    var out: ParticleVsOut;
    out.local_uv = vec2<f32>(0.0);
    out.color = vec4<f32>(0.0);

    if p_idx >= arrayLength(&particles) {
        out.clip_pos = vec4<f32>(0.0, 0.0, -2.0, 1.0);
        return out;
    }

    let p = particles[p_idx];
    let age = p.pos_age.w;
    let life = p.vel_life.w;
    let size = p.size_seed.x;
    if life <= 0.0 || age < 0.0 || age >= life || size <= 0.0001 || p.color.a <= 0.001 {
        out.clip_pos = vec4<f32>(0.0, 0.0, -2.0, 1.0);
        return out;
    }

    let right = vec3<f32>(camera.view[0].x, camera.view[1].x, camera.view[2].x);
    let up = vec3<f32>(camera.view[0].y, camera.view[1].y, camera.view[2].y);
    let offset = quad_offset(corner);
    let world_pos = p.pos_age.xyz + (right * offset.x + up * offset.y) * size;

    out.clip_pos = camera.view_proj * vec4<f32>(world_pos, 1.0);
    out.local_uv = offset;
    out.color = p.color;
    return out;
}

@fragment
fn fs_main(in: ParticleVsOut) -> @location(0) vec4<f32> {
    let d2 = dot(in.local_uv, in.local_uv);
    if d2 >= 1.0 {
        discard;
    }

    let d = sqrt(d2);
    let core = exp(-d2 * 8.5) * 1.15;
    let halo = pow(clamp(1.0 - d, 0.0, 1.0), 1.8) * 0.55;
    let mask = clamp(core + halo, 0.0, 1.6);
    let alpha = clamp(in.color.a * pow(clamp(1.0 - d, 0.0, 1.0), 1.5), 0.0, 1.0);
    let boost = max(params.spawn_emissive_blend.y, 0.0);

    return vec4<f32>(in.color.rgb * boost * mask, alpha);
}
