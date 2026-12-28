// Fullscreen HDR post-process: soft emissive glow + ACES Filmic tonemapping.
// Output target is Rgba8UnormSrgb, so hardware performs linear -> sRGB encoding automatically
// (no manual pow(c, 1/2.2) here, preventing washed-out double-gamma output).

struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    params: vec4<f32>,      // x=far, y=aspect, z=mode_2d, w=has_clear_override
    clear_color: vec4<f32>,
    sun_dir: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;
@group(0) @binding(1)
var hdr_tex: texture_2d<f32>;
@group(0) @binding(2)
var hdr_sampler: sampler;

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

fn bloom_extract(c: vec3<f32>) -> vec3<f32> {
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let w = max(luma - 1.0, 0.0) / max(luma, 1e-4);
    return c * w;
}

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let hdr = textureSample(hdr_tex, hdr_sampler, in.uv).rgb;

    // Preserve exact linear sprite/UI colors in 2D mode without filmic roll-off.
    if camera.params.z > 0.5 {
        return vec4<f32>(clamp(hdr, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    let dims = vec2<f32>(textureDimensions(hdr_tex));
    let texel = 2.0 / max(dims, vec2<f32>(1.0));
    let b0 = bloom_extract(textureSampleLevel(hdr_tex, hdr_sampler, in.uv + vec2<f32>( texel.x,  0.0), 0.0).rgb);
    let b1 = bloom_extract(textureSampleLevel(hdr_tex, hdr_sampler, in.uv + vec2<f32>(-texel.x,  0.0), 0.0).rgb);
    let b2 = bloom_extract(textureSampleLevel(hdr_tex, hdr_sampler, in.uv + vec2<f32>( 0.0,  texel.y), 0.0).rgb);
    let b3 = bloom_extract(textureSampleLevel(hdr_tex, hdr_sampler, in.uv + vec2<f32>( 0.0, -texel.y), 0.0).rgb);
    let bloom = (b0 + b1 + b2 + b3) * 0.25;

    let mapped = aces_film(max(hdr + bloom * 0.22, vec3<f32>(0.0)));
    return vec4<f32>(mapped, 1.0);
}
