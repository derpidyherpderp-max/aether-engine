// Fullscreen HDR post-process: SSAO composite + multi-pass bloom + ACES Filmic tonemapping.
// Output target is Rgba8UnormSrgb, so hardware performs linear -> sRGB encoding automatically.

struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    cascade_view_proj: array<mat4x4<f32>, 3>,
    cascade_splits: vec4<f32>,
    camera_pos: vec4<f32>,
    params: vec4<f32>,      // x=far, y=aspect, z=mode_2d, w=has_clear_override
    clear_color: vec4<f32>,
    sun_dir: vec4<f32>,
    features: vec4<f32>,    // x=enable_ibl, y=enable_ssao, z=enable_bloom, w=elapsed_time
    post_params: vec4<f32>, // x=bloom_intensity, y=ssao_strength, z=debug_cascades, w=enable_csm
    _pad: vec4<f32>,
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

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let hdr = textureSampleLevel(hdr_tex, hdr_sampler, in.uv, 0.0).rgb;

    // Preserve exact linear sprite/tile/UI colors in 2D mode without SSAO, bloom, or filmic roll-off.
    if camera.params.z > 0.5 {
        return vec4<f32>(clamp(hdr, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    var color = max(hdr, vec3<f32>(0.0));

    // Gentle 4-tap softened SSAO composite (attenuates less on bright emissive regions).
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

    // Additive multi-pass HDR bloom before ACES Filmic tonemapping.
    if camera.features.z > 0.5 {
        let bloom = max(textureSampleLevel(bloom_tex, hdr_sampler, in.uv, 0.0).rgb, vec3<f32>(0.0));
        color += bloom * max(camera.post_params.x, 0.0);
    }

    let mapped = aces_film(max(color, vec3<f32>(0.0)));
    return vec4<f32>(mapped, 1.0);
}
