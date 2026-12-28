// Half-res HDR bright-pass extraction shader feeding separable Gaussian bloom blur.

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
    m3_features: vec4<f32>,       // z = bloom_threshold
    fog_color_density: vec4<f32>,
    fog_params: vec4<f32>,
    grade_params: vec4<f32>,
    viewport_info: vec4<f32>,
};

@group(0) @binding(0)
var hdr_tex: texture_2d<f32>;
@group(0) @binding(1)
var hdr_sampler: sampler;
@group(0) @binding(2)
var<uniform> camera: CameraUniform;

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

fn bright_threshold(c: vec3<f32>, threshold: f32) -> vec3<f32> {
    let clamped = min(max(c, vec3<f32>(0.0)), vec3<f32>(16.0));
    let luma = dot(clamped, vec3<f32>(0.2126, 0.7152, 0.0722));
    let knee = 0.25;
    let soft = clamp(luma - threshold + knee, 0.0, 2.0 * knee);
    let soft_term = (soft * soft) / max(4.0 * knee, 1e-4);
    let contrib = max(soft_term, luma - threshold) / max(luma, 1e-4);
    return clamped * max(contrib, 0.0);
}

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let threshold = max(camera.m3_features.z, 0.05);
    let dims = vec2<f32>(textureDimensions(hdr_tex));
    let half_texel = 0.5 / max(dims, vec2<f32>(1.0));
    let c0 = bright_threshold(textureSampleLevel(hdr_tex, hdr_sampler, in.uv + vec2<f32>(-half_texel.x, -half_texel.y), 0.0).rgb, threshold);
    let c1 = bright_threshold(textureSampleLevel(hdr_tex, hdr_sampler, in.uv + vec2<f32>( half_texel.x, -half_texel.y), 0.0).rgb, threshold);
    let c2 = bright_threshold(textureSampleLevel(hdr_tex, hdr_sampler, in.uv + vec2<f32>(-half_texel.x,  half_texel.y), 0.0).rgb, threshold);
    let c3 = bright_threshold(textureSampleLevel(hdr_tex, hdr_sampler, in.uv + vec2<f32>( half_texel.x,  half_texel.y), 0.0).rgb, threshold);
    return vec4<f32>((c0 + c1 + c2 + c3) * 0.25, 1.0);
}
