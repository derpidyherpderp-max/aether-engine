// Fullscreen physically-based Rayleigh + Ozone + Henyey-Greenstein Mie atmospheric sky shader.
// Also serves clean dark-slate or explicit clear_color backgrounds in 2D or override modes.

const PI: f32 = 3.14159265359;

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

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

struct SkyVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> SkyVsOut {
    var out: SkyVsOut;
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    out.clip_pos = vec4<f32>(x, y, 0.9999, 1.0);
    out.ndc = vec2<f32>(x, y);
    return out;
}

fn phase_rayleigh(cos_theta: f32) -> f32 {
    return (3.0 / (16.0 * PI)) * (1.0 + cos_theta * cos_theta);
}

fn phase_mie_hg(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4);
    return (1.0 - g2) / (4.0 * PI * pow(denom, 1.5));
}

@fragment
fn fs_main(in: SkyVsOut) -> @location(0) vec4<f32> {
    if camera.params.w > 0.5 {
        return vec4<f32>(camera.clear_color.rgb, 1.0);
    }

    if camera.params.z > 0.5 {
        let grad = clamp(in.ndc.y * 0.5 + 0.5, 0.0, 1.0);
        let bottom = vec3<f32>(0.025, 0.030, 0.042);
        let top = vec3<f32>(0.042, 0.050, 0.068);
        return vec4<f32>(mix(bottom, top, grad), 1.0);
    }

    let far_h = camera.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let near_h = camera.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);
    let far_p = far_h.xyz / max(abs(far_h.w), 1e-6);
    let near_p = near_h.xyz / max(abs(near_h.w), 1e-6);
    let dir = normalize(far_p - near_p);

    let sun_dir = normalize(camera.sun_dir.xyz);
    let up = clamp(dir.y, -1.0, 1.0);
    let cos_theta = dot(dir, sun_dir);

    // Physical optical-depth Rayleigh + ozone absorption + Henyey-Greenstein Mie scattering.
    let beta_r = vec3<f32>(5.8, 13.5, 33.1) * 0.022;
    let beta_o = vec3<f32>(0.65, 1.88, 0.085) * 0.015;
    let beta_m = vec3<f32>(0.032, 0.028, 0.024);

    let view_airmass = 1.0 / (max(up, 0.0) + 0.14);
    let sun_airmass = 1.0 / (max(sun_dir.y, 0.0) + 0.18);
    let tau_view = (beta_r + beta_o) * view_airmass + beta_m * (view_airmass * 0.55);
    let tau_sun = (beta_r + beta_o) * sun_airmass;
    let view_trans = exp(-tau_view * 0.65);
    let sun_trans = exp(-tau_sun * 0.42);

    let pr = phase_rayleigh(cos_theta);
    let pm = phase_mie_hg(cos_theta, 0.78);
    let in_scatter_r = (beta_r / max(beta_r + beta_o, vec3<f32>(1e-4))) * (1.0 - view_trans) * (1.6 + 6.0 * pr);
    let horizon_band = exp(-max(up, 0.0) * 6.5);
    let sun_warmth = mix(vec3<f32>(1.0, 0.89, 0.72), sun_trans, 0.35);
    let in_scatter_m = sun_warmth * pm * (0.28 + 0.95 * horizon_band);

    // Blend analytical Rayleigh/Mie sky with calibrated sky horizon/zenith palette for stable daylight exposure.
    let zenith_base = vec3<f32>(0.05, 0.18, 0.58);
    let mid_sky = vec3<f32>(0.22, 0.47, 0.88);
    let horizon_base = vec3<f32>(0.88, 0.78, 0.68);
    let ground_horizon = vec3<f32>(0.18, 0.17, 0.16);
    let ground_nadir = vec3<f32>(0.045, 0.045, 0.05);

    var sky_col: vec3<f32>;
    if up >= 0.0 {
        let t_low = smoothstep(0.0, 0.28, up);
        let t_high = smoothstep(0.18, 0.92, up);
        let grad_col = mix(mix(horizon_base, mid_sky, t_low), zenith_base, t_high);
        let phys_col = in_scatter_r * vec3<f32>(0.75, 0.95, 1.35) * 1.15 + in_scatter_m * 0.45;
        sky_col = mix(grad_col, phys_col, 0.48) + vec3<f32>(0.01, 0.04, 0.14) * t_low;
    } else {
        let t_down = smoothstep(0.0, 0.45, -up);
        sky_col = mix(ground_horizon, ground_nadir, t_down);
    }

    let sun_dot = max(cos_theta, 0.0);
    let mie_glow = pow(sun_dot, 10.0) * 0.55 * exp(-abs(up) * 7.5) + pow(sun_dot, 72.0) * 0.95;
    let sun_disc = smoothstep(0.9992, 0.9997, cos_theta) * 14.0;
    let sun_tint = vec3<f32>(1.0, 0.90, 0.74);
    sky_col += sun_tint * (mie_glow + sun_disc * select(0.0, 1.0, up > -0.05));

    return vec4<f32>(max(sky_col, vec3<f32>(0.0)), 1.0);
}
