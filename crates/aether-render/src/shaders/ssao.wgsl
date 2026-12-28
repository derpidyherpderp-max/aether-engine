// Depth-based 12-tap hemisphere Screen-Space Ambient Occlusion (SSAO) pass.
// Reads scene Depth32Float via textureLoad (no depth-filter requirement) and outputs R8Unorm AO.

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
    _pad: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;
@group(0) @binding(1)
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

fn load_depth_clamped(coord: vec2<i32>, max_coord: vec2<i32>) -> f32 {
    let c = clamp(coord, vec2<i32>(0), max_coord);
    return textureLoad(depth_tex, c, 0);
}

fn interleaved_gradient_noise(px: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715))));
}

fn hemisphere_sample(idx: u32) -> vec3<f32> {
    switch idx {
        case 0u:  { return vec3<f32>( 0.14,  0.12,  0.22); }
        case 1u:  { return vec3<f32>(-0.26,  0.08,  0.28); }
        case 2u:  { return vec3<f32>( 0.05, -0.31,  0.34); }
        case 3u:  { return vec3<f32>( 0.38,  0.24,  0.18); }
        case 4u:  { return vec3<f32>(-0.18,  0.42,  0.25); }
        case 5u:  { return vec3<f32>(-0.46, -0.14,  0.30); }
        case 6u:  { return vec3<f32>( 0.22, -0.48,  0.26); }
        case 7u:  { return vec3<f32>( 0.54, -0.12,  0.42); }
        case 8u:  { return vec3<f32>(-0.34,  0.52,  0.44); }
        case 9u:  { return vec3<f32>( 0.08,  0.28,  0.76); }
        case 10u: { return vec3<f32>(-0.58, -0.38,  0.52); }
        default:  { return vec3<f32>( 0.42,  0.46,  0.64); }
    }
}

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) f32 {
    if camera.params.z > 0.5 || camera.features.y <= 0.5 {
        return 1.0;
    }

    let dims = vec2<i32>(textureDimensions(depth_tex));
    let max_c = max(dims - vec2<i32>(1), vec2<i32>(0));
    let dims_f = vec2<f32>(max(dims, vec2<i32>(1)));
    let center_c = clamp(vec2<i32>(in.uv * dims_f), vec2<i32>(0), max_c);
    let center_d = load_depth_clamped(center_c, max_c);

    // Skip sky pixels completely.
    if center_d >= 0.9999 {
        return 1.0;
    }

    let center_uv = (vec2<f32>(center_c) + vec2<f32>(0.5)) / dims_f;
    let center_w = reconstruct_world(center_uv, center_d);
    let center_z = -(camera.view * vec4<f32>(center_w, 1.0)).z;

    // Reconstruct world-space normal using smaller-depth neighbor deltas to minimize halo artifacts.
    let d_r = load_depth_clamped(center_c + vec2<i32>(1, 0), max_c);
    let d_l = load_depth_clamped(center_c + vec2<i32>(-1, 0), max_c);
    let d_d = load_depth_clamped(center_c + vec2<i32>(0, 1), max_c);
    let d_u = load_depth_clamped(center_c + vec2<i32>(0, -1), max_c);

    let inv_dims = vec2<f32>(1.0) / dims_f;
    var dx = vec3<f32>(1.0, 0.0, 0.0);
    if abs(d_r - center_d) <= abs(d_l - center_d) {
        dx = reconstruct_world(center_uv + vec2<f32>(inv_dims.x, 0.0), d_r) - center_w;
    } else {
        dx = center_w - reconstruct_world(center_uv - vec2<f32>(inv_dims.x, 0.0), d_l);
    }

    var dy = vec3<f32>(0.0, 1.0, 0.0);
    if abs(d_u - center_d) <= abs(d_d - center_d) {
        dy = reconstruct_world(center_uv - vec2<f32>(0.0, inv_dims.y), d_u) - center_w;
    } else {
        dy = center_w - reconstruct_world(center_uv + vec2<f32>(0.0, inv_dims.y), d_d);
    }

    let n_raw = cross(dx, dy);
    if dot(n_raw, n_raw) < 1e-10 {
        return 1.0;
    }
    var n = normalize(n_raw);
    let to_cam = camera.camera_pos.xyz - center_w;
    if dot(n, to_cam) < 0.0 {
        n = -n;
    }

    let angle = interleaved_gradient_noise(in.clip_pos.xy) * 6.2831853;
    let rand_vec = vec3<f32>(cos(angle), sin(angle), 0.0);
    let ref_up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.92);
    let raw_t = rand_vec - n * dot(rand_vec, n);
    let tangent = select(normalize(cross(ref_up, n)), normalize(raw_t), dot(raw_t, raw_t) > 1e-5);
    let bitangent = normalize(cross(n, tangent));

    let radius = 0.55;
    let bias = 0.04;
    var occlusion = 0.0;

    for (var i: u32 = 0u; i < 12u; i = i + 1u) {
        let s = hemisphere_sample(i);
        let offset = tangent * s.x + bitangent * s.y + n * s.z;
        let sample_w = center_w + offset * radius;
        let sample_clip = camera.view_proj * vec4<f32>(sample_w, 1.0);
        if sample_clip.w <= 1e-5 {
            continue;
        }
        let sample_ndc = sample_clip.xyz / sample_clip.w;
        let sample_uv = vec2<f32>(sample_ndc.x * 0.5 + 0.5, 0.5 - sample_ndc.y * 0.5);
        if sample_uv.x < 0.0 || sample_uv.x > 1.0 || sample_uv.y < 0.0 || sample_uv.y > 1.0 {
            continue;
        }

        let sc = clamp(vec2<i32>(sample_uv * dims_f), vec2<i32>(0), max_c);
        let scene_d = load_depth_clamped(sc, max_c);
        if scene_d >= 0.9999 {
            continue;
        }
        let occ_w = reconstruct_world(sample_uv, scene_d);
        let occ_z = -(camera.view * vec4<f32>(occ_w, 1.0)).z;
        let sample_z = -(camera.view * vec4<f32>(sample_w, 1.0)).z;

        let range_check = smoothstep(0.0, 1.0, radius / max(abs(center_z - occ_z), 0.001));
        if occ_z < sample_z - bias {
            occlusion += range_check;
        }
    }

    return clamp(1.0 - occlusion / 12.0, 0.0, 1.0);
}
