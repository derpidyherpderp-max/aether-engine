// Fullscreen atmospheric gradient sky with horizon scatter, ground bounce, and sun disc.
// Also serves clean dark-slate or explicit clear_color backgrounds in 2D or override modes.

struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    cascade_view_proj: array<mat4x4<f32>, 3>,
    cascade_splits: vec4<f32>,
    camera_pos: vec4<f32>,
    params: vec4<f32>,      // x=far, y=aspect, z=mode_2d, w=has_clear_override
    clear_color: vec4<f32>,
    sun_dir: vec4<f32>,     // xyz=direction toward sun, w=has_shadow
    features: vec4<f32>,    // x=enable_ibl, y=enable_ssao, z=enable_bloom, w=elapsed_time
    post_params: vec4<f32>, // x=bloom_intensity, y=ssao_strength, z=debug_cascades, w=enable_csm
    _pad: vec4<f32>,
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

@fragment
fn fs_main(in: SkyVsOut) -> @location(0) vec4<f32> {
    if camera.params.w > 0.5 {
        return vec4<f32>(camera.clear_color.rgb, 1.0);
    }

    if camera.params.z > 0.5 {
        // Subtle dark-slate viewport background for 2D scenes.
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

    // Physical-feeling Rayleigh/Mie sky gradient in linear HDR space.
    let zenith = vec3<f32>(0.06, 0.19, 0.56);
    let mid_sky = vec3<f32>(0.24, 0.48, 0.85);
    let horizon = vec3<f32>(0.92, 0.78, 0.64);
    let ground_horizon = vec3<f32>(0.18, 0.17, 0.16);
    let ground_nadir = vec3<f32>(0.045, 0.045, 0.05);

    var sky_col: vec3<f32>;
    if up >= 0.0 {
        let t_low = smoothstep(0.0, 0.28, up);
        let t_high = smoothstep(0.18, 0.92, up);
        sky_col = mix(horizon, mid_sky, t_low);
        sky_col = mix(sky_col, zenith, t_high);
    } else {
        let t_down = smoothstep(0.0, 0.45, -up);
        sky_col = mix(ground_horizon, ground_nadir, t_down);
    }

    // Warm horizon scatter concentrated toward the sun azimuth.
    let sun_dot = max(dot(dir, sun_dir), 0.0);
    let horizon_band = exp(-abs(up) * 8.0);
    let mie_glow = pow(sun_dot, 8.0) * 0.65 * horizon_band + pow(sun_dot, 64.0) * 1.1;
    let sun_disc = smoothstep(0.9991, 0.9997, dot(dir, sun_dir)) * 12.0;
    let sun_tint = vec3<f32>(1.0, 0.89, 0.72);
    sky_col += sun_tint * (mie_glow + sun_disc * select(0.0, 1.0, up > -0.05));

    return vec4<f32>(sky_col, 1.0);
}
