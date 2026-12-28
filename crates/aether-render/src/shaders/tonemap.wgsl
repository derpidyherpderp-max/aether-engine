// Fullscreen HDR post-process composite:
// Chromatic Aberration + SSAO + SSGI/SDFGI + Volumetric Fog + HDR Bloom + Exposure +
// White Balance (Temperature/Tint) + ACES Filmic + Contrast + Saturation + Vignette.
// Output target is Rgba8UnormSrgb, so hardware performs linear -> sRGB encoding automatically.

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
    features: vec4<f32>,          // x=enable_ibl, y=enable_ssao, z=enable_bloom, w=elapsed_time
    post_params: vec4<f32>,       // x=bloom_intensity, y=ssao_strength, z=debug_cascades, w=enable_csm
    m3_features: vec4<f32>,       // x=gi_intensity_eff, y=fog_enabled_eff, z=bloom_threshold, w=exposure
    fog_color_density: vec4<f32>,
    fog_params: vec4<f32>,        // x=falloff, y=scattering, z=vignette_intensity, w=chromatic_aberration
    grade_params: vec4<f32>,      // x=saturation, y=contrast, z=temperature, w=tint
    viewport_info: vec4<f32>,     // x=width, y=height, z=shading_mode, w=delta_time
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;
@group(0) @binding(1)
var hdr_tex: texture_2d<f32>;
@group(0) @binding(2)
var hdr_sampler: sampler;
@group(0) @binding(3)
var ssao_tex: texture_2d<f32>;
@group(0) @binding(4)
var bloom_tex: texture_2d<f32>;
@group(0) @binding(5)
var ssgi_tex: texture_2d<f32>;
@group(0) @binding(6)
var fog_tex: texture_2d<f32>;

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

fn aces_film(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn apply_white_balance(color: vec3<f32>, temp: f32, tint: f32) -> vec3<f32> {
    let r_gain = 1.0 + temp * 0.28 + tint * 0.10;
    let g_gain = 1.0 - tint * 0.20;
    let b_gain = 1.0 - temp * 0.28 + tint * 0.10;
    return max(color * max(vec3<f32>(r_gain, g_gain, b_gain), vec3<f32>(0.1)), vec3<f32>(0.0));
}

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    // Preserve exact linear sprite/tile/UI colors in 2D mode without GI, fog, grading, or ACES.
    if camera.params.z > 0.5 {
        let hdr2d = textureSampleLevel(hdr_tex, hdr_sampler, in.uv, 0.0).rgb;
        return vec4<f32>(clamp(hdr2d, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    let exposure = max(camera.m3_features.w, 0.01);
    let shading_mode = u32(camera.viewport_info.z + 0.5);

    // ShadingMode::GlobalIllumination (5): display indirect bounce buffer directly.
    if shading_mode == 5u {
        let gi_dbg = max(textureSampleLevel(ssgi_tex, hdr_sampler, in.uv, 0.0).rgb, vec3<f32>(0.0));
        return vec4<f32>(aces_film(gi_dbg * exposure * 1.8), 1.0);
    }

    // Subtle radial chromatic aberration on HDR input.
    let ca_strength = max(camera.fog_params.w, 0.0);
    let center_delta = in.uv - vec2<f32>(0.5, 0.5);
    let uv_r = clamp(in.uv + center_delta * ca_strength, vec2<f32>(0.0), vec2<f32>(1.0));
    let uv_b = clamp(in.uv - center_delta * ca_strength, vec2<f32>(0.0), vec2<f32>(1.0));
    let hdr_r = textureSampleLevel(hdr_tex, hdr_sampler, uv_r, 0.0).r;
    let hdr_g = textureSampleLevel(hdr_tex, hdr_sampler, in.uv, 0.0).g;
    let hdr_b = textureSampleLevel(hdr_tex, hdr_sampler, uv_b, 0.0).b;
    var color = max(vec3<f32>(hdr_r, hdr_g, hdr_b), vec3<f32>(0.0));

    // Gentle 4-tap softened SSAO composite.
    if camera.features.y > 0.5 {
        let ao_dims = vec2<f32>(textureDimensions(ssao_tex));
        let ao_texel = 1.0 / max(ao_dims, vec2<f32>(1.0));
        let ao0 = textureSampleLevel(ssao_tex, hdr_sampler, in.uv + vec2<f32>(-ao_texel.x, -ao_texel.y), 0.0).r;
        let ao1 = textureSampleLevel(ssao_tex, hdr_sampler, in.uv + vec2<f32>( ao_texel.x, -ao_texel.y), 0.0).r;
        let ao2 = textureSampleLevel(ssao_tex, hdr_sampler, in.uv + vec2<f32>(-ao_texel.x,  ao_texel.y), 0.0).r;
        let ao3 = textureSampleLevel(ssao_tex, hdr_sampler, in.uv + vec2<f32>( ao_texel.x,  ao_texel.y), 0.0).r;
        let ao = clamp((ao0 + ao1 + ao2 + ao3) * 0.25, 0.0, 1.0);
        let ao_strength = clamp(camera.post_params.y, 0.0, 1.0);
        let ao_factor = mix(1.0, ao, ao_strength);
        let luma = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
        let emissive_mask = clamp(1.0 - max(luma - 1.0, 0.0) * 0.5, 0.25, 1.0);
        color *= mix(1.0, ao_factor, emissive_mask);
    }

    // Additive SSGI + SDFGI indirect bounce illumination (Lit mode only).
    let gi_intensity = max(camera.m3_features.x, 0.0);
    if gi_intensity > 0.0 && shading_mode == 0u {
        let gi = max(textureSampleLevel(ssgi_tex, hdr_sampler, in.uv, 0.0).rgb, vec3<f32>(0.0));
        color += gi * gi_intensity;
    }

    // Volumetric fog + god-ray scattering composite.
    if camera.m3_features.y > 0.5 && shading_mode == 0u {
        let fog = textureSampleLevel(fog_tex, hdr_sampler, in.uv, 0.0);
        let transmittance = clamp(fog.a, 0.0, 1.0);
        let scattered = max(fog.rgb, vec3<f32>(0.0));
        color = color * transmittance + scattered;
    }

    // Additive multi-pass HDR bloom.
    if camera.features.z > 0.5 {
        let bloom = max(textureSampleLevel(bloom_tex, hdr_sampler, in.uv, 0.0).rgb, vec3<f32>(0.0));
        color += bloom * max(camera.post_params.x, 0.0);
    }

    // Exposure & white balance before ACES Filmic tonemapping.
    color *= exposure;
    color = apply_white_balance(color, clamp(camera.grade_params.z, -1.0, 1.0), clamp(camera.grade_params.w, -1.0, 1.0));
    var mapped = aces_film(max(color, vec3<f32>(0.0)));

    // Post-tonemap contrast and saturation grading.
    let contrast = max(camera.grade_params.y, 0.0);
    mapped = clamp((mapped - vec3<f32>(0.5)) * contrast + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    let saturation = max(camera.grade_params.x, 0.0);
    let mapped_luma = dot(mapped, vec3<f32>(0.2126, 0.7152, 0.0722));
    mapped = clamp(mix(vec3<f32>(mapped_luma), mapped, saturation), vec3<f32>(0.0), vec3<f32>(1.0));

    // Vignette.
    let vig_strength = clamp(camera.fog_params.z, 0.0, 1.0);
    if vig_strength > 0.0 {
        let d = length(in.uv * 2.0 - vec2<f32>(1.0));
        let vig = 1.0 - vig_strength * smoothstep(0.38, 1.38, d);
        mapped *= vig;
    }

    return vec4<f32>(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
