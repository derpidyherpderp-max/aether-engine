// Half-res 24-step CSM volumetric fog raymarch with exponential height falloff,
// animated 3D noise wisps, Henyey-Greenstein sun scattering (god-rays), and local light glow.
// Output: rgb = in-scattered HDR radiance, a = transmittance (1.0 = clear).

const PI: f32 = 3.14159265359;
const MAX_LIGHTS: u32 = 64u;
const FOG_STEPS: u32 = 24u;

struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    cascade_view_proj: array<mat4x4<f32>, 3>,
    cascade_splits: vec4<f32>,
    camera_pos: vec4<f32>,
    params: vec4<f32>,            // x=far, y=aspect, z=mode_2d, w=has_clear_override
    clear_color: vec4<f32>,
    sun_dir: vec4<f32>,
    features: vec4<f32>,          // w=elapsed_time
    post_params: vec4<f32>,       // w=enable_csm
    m3_features: vec4<f32>,       // y=fog_enabled_eff
    fog_color_density: vec4<f32>, // xyz=fog_color, w=fog_density
    fog_params: vec4<f32>,        // x=height_falloff, y=scattering
    grade_params: vec4<f32>,
    viewport_info: vec4<f32>,
};

struct GpuLight {
    pos_type: vec4<f32>,
    dir_range: vec4<f32>,
    color_int: vec4<f32>,
    spot_params: vec4<f32>,
};

struct LightBuffer {
    header: vec4<u32>,
    lights: array<GpuLight, 64>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;
@group(0) @binding(1)
var<uniform> lighting: LightBuffer;
@group(0) @binding(2)
var shadow_map: texture_depth_2d_array;
@group(0) @binding(3)
var shadow_sampler: sampler_comparison;
@group(0) @binding(4)
var depth_tex: texture_depth_2d;

struct FullscreenOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    var out: FullscreenOut;
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

fn reconstruct_world(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
    let world_h = camera.inv_view_proj * ndc;
    return world_h.xyz / max(abs(world_h.w), 1e-6);
}

fn interleaved_gradient_noise(px: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715))));
}

fn phase_hg(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4), 1.5));
}

fn fog_noise(p: vec3<f32>, t: f32) -> f32 {
    let q = p * 0.35 + vec3<f32>(t * 0.14, -t * 0.04, t * 0.09);
    let n = sin(q.x + sin(q.z * 1.13)) * cos(q.y * 0.85 + sin(q.x * 0.72));
    return clamp(0.75 + 0.25 * n, 0.35, 1.25);
}

fn sample_fog_shadow(world_pos: vec3<f32>) -> f32 {
    let view_depth = max(-(camera.view * vec4<f32>(world_pos, 1.0)).z, 0.0);
    var cascade_idx = 0;
    var light_vp = camera.cascade_view_proj[0];
    if view_depth > camera.cascade_splits.y {
        cascade_idx = 2;
        light_vp = camera.cascade_view_proj[2];
    } else if view_depth > camera.cascade_splits.x {
        cascade_idx = 1;
        light_vp = camera.cascade_view_proj[1];
    }
    let lc = light_vp * vec4<f32>(world_pos, 1.0);
    let proj = lc.xyz / max(abs(lc.w), 1e-6);
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    let s = textureSampleCompareLevel(
        shadow_map,
        shadow_sampler,
        clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)),
        cascade_idx,
        proj.z - 0.004,
    );
    let valid = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && proj.z >= 0.0 && proj.z <= 1.0 && view_depth <= camera.cascade_splits.z;
    let enabled = lighting.header.z > 0u && camera.post_params.w > 0.5;
    return select(1.0, s, valid && enabled);
}

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let density_base = max(camera.fog_color_density.w, 0.0);
    if camera.params.z > 0.5 || camera.m3_features.y <= 0.5 || density_base <= 0.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let dims = vec2<i32>(textureDimensions(depth_tex));
    let max_c = max(dims - vec2<i32>(1), vec2<i32>(0));
    let dims_f = vec2<f32>(max(dims, vec2<i32>(1)));
    let px = clamp(vec2<i32>(in.uv * dims_f), vec2<i32>(0), max_c);
    let depth = textureLoad(depth_tex, px, 0);

    // Avoid washing out explicit black/custom clear_color test backgrounds on sky pixels.
    if depth >= 0.9999 && camera.params.w > 0.5 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let world_end = reconstruct_world(in.uv, depth);
    let to_end = world_end - camera.camera_pos.xyz;
    let raw_dist = length(to_end);
    let ray_dir = to_end / max(raw_dist, 1e-4);
    let march_dist = min(raw_dist, 75.0);
    let step_len = march_dist / f32(FOG_STEPS);
    let jitter = interleaved_gradient_noise(in.clip_pos.xy);

    let sun_dir = normalize(camera.sun_dir.xyz);
    let sun_phase = phase_hg(dot(ray_dir, sun_dir), 0.68);
    let fog_col = max(camera.fog_color_density.rgb, vec3<f32>(0.0));
    let height_falloff = max(camera.fog_params.x, 0.01);
    let scatter_strength = clamp(camera.fog_params.y, 0.0, 1.5);
    let time = camera.features.w;
    let total_lights = min(lighting.header.x, MAX_LIGHTS);

    var transmittance = 1.0;
    var scattered = vec3<f32>(0.0);

    for (var s: u32 = 0u; s < FOG_STEPS; s = s + 1u) {
        let t = (f32(s) + jitter) * step_len;
        let p = camera.camera_pos.xyz + ray_dir * t;
        let height_factor = exp(-max(p.y + 0.5, 0.0) * height_falloff);
        let sigma = density_base * height_factor * fog_noise(p, time);
        if sigma <= 1e-5 {
            continue;
        }

        let vis = sample_fog_shadow(p);
        var in_scatter = fog_col * 0.24 + vec3<f32>(1.0, 0.92, 0.78) * (vis * sun_phase * scatter_strength * 1.4);

        // Add subtle local point/spot light scattering glow.
        for (var i: u32 = 0u; i < total_lights; i = i + 1u) {
            let light = lighting.lights[i];
            let kind = u32(light.pos_type.w + 0.5);
            if kind == 0u {
                continue;
            }
            let dist = length(light.pos_type.xyz - p);
            let range = max(light.dir_range.w, 0.01);
            if dist < range {
                let ratio = dist / range;
                let fade = clamp(1.0 - ratio * ratio, 0.0, 1.0);
                in_scatter += light.color_int.rgb * (light.color_int.w * fade * fade * 0.08 / max(dist * dist, 0.4));
            }
        }

        let step_t = exp(-sigma * step_len);
        scattered += transmittance * in_scatter * (1.0 - step_t);
        transmittance *= step_t;
        if transmittance < 0.02 {
            break;
        }
    }

    return vec4<f32>(min(scattered, vec3<f32>(4.0)), clamp(transmittance, 0.0, 1.0));
}
