// Post-tonemap screen-space Retained UI overlay shader.
// Renders instanced GpuUiQuad primitives (80 B each) as 6-vertex rounded-rect SDF or bitmap-text quads.
// Output target is Rgba8UnormSrgb, so authored sRGB UI colors are converted to linear before blending.

struct UiParams {
    viewport: vec4<f32>, // x = vp_w, y = vp_h, z = 1 / vp_w, w = 1 / vp_h
};

struct GpuUiQuad {
    rect: vec4<f32>,         // x, y, w, h in viewport pixels
    uv_rect: vec4<f32>,      // u0, v0, u1, v1
    color: vec4<f32>,        // sRGB RGBA fill or glyph tint
    border_color: vec4<f32>, // sRGB RGBA border stroke
    params: vec4<f32>,       // x = corner_radius, y = border_width, z = is_text_flag, w = reserved
};

@group(0) @binding(0)
var<uniform> ui_params: UiParams;
@group(0) @binding(1)
var<storage, read> quads: array<GpuUiQuad>;
@group(0) @binding(2)
var font_atlas: texture_2d<f32>;
@group(0) @binding(3)
var font_sampler: sampler;

struct UiVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) local_uv: vec2<f32>,
    @location(2) rect_size: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) border_color: vec4<f32>,
    @location(5) params: vec4<f32>,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> UiVsOut {
    // 6-vertex CCW quad corners in normalized [0, 1]^2 space.
    var corner = vec2<f32>(0.0, 0.0);
    switch vid {
        case 0u: { corner = vec2<f32>(0.0, 0.0); }
        case 1u: { corner = vec2<f32>(0.0, 1.0); }
        case 2u: { corner = vec2<f32>(1.0, 1.0); }
        case 3u: { corner = vec2<f32>(0.0, 0.0); }
        case 4u: { corner = vec2<f32>(1.0, 1.0); }
        default: { corner = vec2<f32>(1.0, 0.0); }
    }

    let q = quads[iid];
    let px = q.rect.x + corner.x * q.rect.z;
    let py = q.rect.y + corner.y * q.rect.w;
    let ndc_x = (px * ui_params.viewport.z) * 2.0 - 1.0;
    let ndc_y = 1.0 - (py * ui_params.viewport.w) * 2.0;

    var out: UiVsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = mix(q.uv_rect.xy, q.uv_rect.zw, corner);
    out.local_uv = corner;
    out.rect_size = max(q.rect.zw, vec2<f32>(1.0));
    out.color = q.color;
    out.border_color = q.border_color;
    out.params = q.params;
    return out;
}

fn srgb_to_linear_channel(c: f32) -> f32 {
    let clamped = clamp(c, 0.0, 1.0);
    return select(
        pow((clamped + 0.055) / 1.055, 2.4),
        clamped / 12.92,
        clamped <= 0.04045,
    );
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_channel(rgb.r),
        srgb_to_linear_channel(rgb.g),
        srgb_to_linear_channel(rgb.b),
    );
}

@fragment
fn fs_main(in: UiVsOut) -> @location(0) vec4<f32> {
    let glyph_sample = textureSampleLevel(font_atlas, font_sampler, in.uv, 0.0);
    let fill_lin = srgb_to_linear(in.color.rgb);

    if in.params.z > 0.5 {
        let text_alpha = glyph_sample.a * in.color.a;
        if text_alpha <= 0.001 {
            discard;
        }
        return vec4<f32>(fill_lin, text_alpha);
    }

    let half_size = in.rect_size * 0.5;
    let local_px = (in.local_uv - vec2<f32>(0.5)) * in.rect_size;
    let r = clamp(in.params.x, 0.0, min(half_size.x, half_size.y));
    let q_pt = abs(local_px) - (half_size - vec2<f32>(r));
    let dist = length(max(q_pt, vec2<f32>(0.0))) + min(max(q_pt.x, q_pt.y), 0.0) - r;

    let outer_alpha = 1.0 - smoothstep(-0.75, 0.75, dist);
    let border_w = max(in.params.y, 0.0);
    let has_border = border_w > 0.01 && in.border_color.a > 0.0;
    let fill_mask = select(1.0, 1.0 - smoothstep(-0.75, 0.75, dist + border_w), has_border);

    let border_lin = srgb_to_linear(in.border_color.rgb);
    let out_rgb = mix(border_lin, fill_lin, fill_mask);
    let out_a = mix(in.border_color.a, in.color.a, fill_mask) * outer_alpha;
    if out_a <= 0.001 {
        discard;
    }
    return vec4<f32>(out_rgb, out_a);
}
