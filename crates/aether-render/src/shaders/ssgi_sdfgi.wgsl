// Half-res SSGI + Analytical SDFGI indirect bounce illumination pass.
// Combines 6 screen-space depth bounce rays (SSGI) with up to 32 analytical SDF sphere/box proxies (SDFGI).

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

struct GpuSdfProxy {
    center_radius: vec4<f32>,   // xyz = world center, w = radius
    extents_kind: vec4<f32>,    // xyz = box half extents, w = 0 (sphere) / 1 (box)
    color_emissive: vec4<f32>,  // rgb = linear bounce color, w = intensity
};

struct SdfProxyBuffer {
    header: vec4<u32>,          // x = proxy_count
    proxies: array<GpuSdfProxy, 32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;
@group(0) @binding(1)
var hdr_tex: texture_2d<f32>;
@group(0) @binding(2)
var hdr_sampler: sampler;
@group(0) @binding(3)
var depth_tex: texture_depth_2d;
@group(0) @binding(4)
var<storage, read> sdf_buf: SdfProxyBuffer;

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

fn sd_box(p: vec3<f32>, b: vec3<f32>) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn eval_proxy_sdf(p: vec3<f32>, proxy: GpuSdfProxy) -> f32 {
    let rel = p - proxy.center_radius.xyz;
    if proxy.extents_kind.w > 0.5 {
        return sd_box(rel, max(proxy.extents_kind.xyz, vec3<f32>(0.05)));
    }
    return length(rel) - max(proxy.center_radius.w, 0.05);
}

fn bounce_dir(idx: u32) -> vec3<f32> {
    switch idx {
        case 0u: { return normalize(vec3<f32>( 0.80,  0.15,  0.48)); }
        case 1u: { return normalize(vec3<f32>(-0.78,  0.22,  0.50)); }
        case 2u: { return normalize(vec3<f32>( 0.12,  0.86,  0.38)); }
        case 3u: { return normalize(vec3<f32>(-0.24, -0.78,  0.48)); }
        case 4u: { return normalize(vec3<f32>( 0.62, -0.55,  0.46)); }
        default: { return normalize(vec3<f32>(-0.56,  0.58,  0.52)); }
    }
}

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let mode = u32(camera.viewport_info.z + 0.5);
    if camera.params.z > 0.5 || (camera.m3_features.x <= 0.0 && mode != 5u) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let dims = vec2<i32>(textureDimensions(depth_tex));
    let max_c = max(dims - vec2<i32>(1), vec2<i32>(0));
    let dims_f = vec2<f32>(max(dims, vec2<i32>(1)));
    let center_c = clamp(vec2<i32>(in.uv * dims_f), vec2<i32>(0), max_c);
    let center_d = textureLoad(depth_tex, center_c, 0);

    if center_d >= 0.9999 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let center_uv = (vec2<f32>(center_c) + vec2<f32>(0.5)) / dims_f;
    let center_w = reconstruct_world(center_uv, center_d);

    let d_r = textureLoad(depth_tex, clamp(center_c + vec2<i32>(1, 0), vec2<i32>(0), max_c), 0);
    let d_l = textureLoad(depth_tex, clamp(center_c + vec2<i32>(-1, 0), vec2<i32>(0), max_c), 0);
    let d_d = textureLoad(depth_tex, clamp(center_c + vec2<i32>(0, 1), vec2<i32>(0), max_c), 0);
    let d_u = textureLoad(depth_tex, clamp(center_c + vec2<i32>(0, -1), vec2<i32>(0), max_c), 0);
    let inv_dims = vec2<f32>(1.0) / dims_f;
    let dx = select(
        center_w - reconstruct_world(center_uv - vec2<f32>(inv_dims.x, 0.0), d_l),
        reconstruct_world(center_uv + vec2<f32>(inv_dims.x, 0.0), d_r) - center_w,
        abs(d_r - center_d) <= abs(d_l - center_d),
    );
    let dy = select(
        center_w - reconstruct_world(center_uv + vec2<f32>(0.0, inv_dims.y), d_d),
        reconstruct_world(center_uv - vec2<f32>(0.0, inv_dims.y), d_u) - center_w,
        abs(d_u - center_d) <= abs(d_d - center_d),
    );
    let n_raw = cross(dx, dy);
    if dot(n_raw, n_raw) < 1e-10 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    var n = normalize(n_raw);
    if dot(n, camera.camera_pos.xyz - center_w) < 0.0 {
        n = -n;
    }

    // Build jittered tangent basis.
    let angle = interleaved_gradient_noise(in.clip_pos.xy) * 6.2831853;
    let ref_up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.92);
    let base_t = normalize(cross(ref_up, n));
    let base_b = normalize(cross(n, base_t));
    let t = base_t * cos(angle) + base_b * sin(angle);
    let b = -base_t * sin(angle) + base_b * cos(angle);

    // 1. Screen-space 6-ray hemisphere indirect bounce (SSGI).
    var ssgi = vec3<f32>(0.0);
    for (var r: u32 = 0u; r < 6u; r = r + 1u) {
        let ld = bounce_dir(r);
        let ray_dir = normalize(t * ld.x + b * ld.y + n * max(ld.z, 0.12));
        for (var s: u32 = 1u; s <= 4u; s = s + 1u) {
            let dist = f32(s) * 0.48;
            let sample_w = center_w + ray_dir * dist + n * 0.08;
            let clip = camera.view_proj * vec4<f32>(sample_w, 1.0);
            if clip.w <= 1e-4 {
                break;
            }
            let ndc = clip.xyz / clip.w;
            let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            if suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0 {
                break;
            }
            let sc = clamp(vec2<i32>(suv * dims_f), vec2<i32>(0), max_c);
            let sd = textureLoad(depth_tex, sc, 0);
            if sd < 0.9999 && ndc.z > sd + 0.0008 && ndc.z < sd + 0.06 {
                let sample_col = min(max(textureSampleLevel(hdr_tex, hdr_sampler, suv, 0.0).rgb, vec3<f32>(0.0)), vec3<f32>(6.0));
                let falloff = 1.0 / (1.0 + dist * dist * 0.65);
                ssgi += sample_col * max(dot(n, ray_dir), 0.1) * falloff;
                break;
            }
        }
    }
    ssgi /= 6.0;

    // 2. Analytical SDF proxy colored bounce illumination (SDFGI).
    let proxy_count = min(sdf_buf.header.x, 32u);
    var sdfgi = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < proxy_count; i = i + 1u) {
        let proxy = sdf_buf.proxies[i];
        let to_p = proxy.center_radius.xyz - center_w;
        let d_center = length(to_p);
        if d_center < 0.001 {
            continue;
        }
        let sd = max(eval_proxy_sdf(center_w, proxy), 0.15);
        let dir = to_p / d_center;
        let wrap = clamp(dot(n, dir) * 0.65 + 0.35, 0.0, 1.0);
        // Self-surface suppression keeps objects from blowing themselves out.
        let self_fade = smoothstep(0.08, 0.65, sd);
        let atten = self_fade / (1.0 + sd * sd * 0.85);
        sdfgi += proxy.color_emissive.rgb * proxy.color_emissive.w * wrap * atten * 0.32;
    }

    let gi_total = min(ssgi * 0.72 + sdfgi * 0.65, vec3<f32>(4.0));
    return vec4<f32>(gi_total, 1.0);
}
