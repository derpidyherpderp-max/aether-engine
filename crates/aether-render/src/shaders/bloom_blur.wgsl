// Separable 9-tap Gaussian blur shader for half-res HDR bloom ping-pong passes.

struct BloomBlurUniform {
    direction: vec4<f32>, // xy = unit blur axis, z = step scale in texels
    _pad: array<vec4<f32>, 15>,
};

@group(0) @binding(0)
var<uniform> blur: BloomBlurUniform;
@group(0) @binding(1)
var src_tex: texture_2d<f32>;
@group(0) @binding(2)
var src_sampler: sampler;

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

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex));
    let texel = 1.0 / max(dims, vec2<f32>(1.0));
    let step_uv = blur.direction.xy * texel * max(blur.direction.z, 1.0);

    var acc = textureSampleLevel(src_tex, src_sampler, in.uv, 0.0).rgb * 0.2270270270;
    acc += textureSampleLevel(src_tex, src_sampler, in.uv + step_uv * 1.0, 0.0).rgb * 0.1945945946;
    acc += textureSampleLevel(src_tex, src_sampler, in.uv - step_uv * 1.0, 0.0).rgb * 0.1945945946;
    acc += textureSampleLevel(src_tex, src_sampler, in.uv + step_uv * 2.0, 0.0).rgb * 0.1216216216;
    acc += textureSampleLevel(src_tex, src_sampler, in.uv - step_uv * 2.0, 0.0).rgb * 0.1216216216;
    acc += textureSampleLevel(src_tex, src_sampler, in.uv + step_uv * 3.0, 0.0).rgb * 0.0540540541;
    acc += textureSampleLevel(src_tex, src_sampler, in.uv - step_uv * 3.0, 0.0).rgb * 0.0540540541;
    acc += textureSampleLevel(src_tex, src_sampler, in.uv + step_uv * 4.0, 0.0).rgb * 0.0162162162;
    acc += textureSampleLevel(src_tex, src_sampler, in.uv - step_uv * 4.0, 0.0).rgb * 0.0162162162;

    return vec4<f32>(max(acc, vec3<f32>(0.0)), 1.0);
}
