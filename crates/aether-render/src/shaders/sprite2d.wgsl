// Instanced alpha-blended 2D sprite & auto-tiled Tilemap2D shader with dynamic Light2D support.

const MAX_LIGHTS_2D: u32 = 16u;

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

struct GpuLight2D {
    pos_kind: vec4<f32>,    // xy = world pos, z = kind (0=Point, 1=Spot, 2=Ambient), w = radius
    color_int: vec4<f32>,   // rgb = linear color, w = intensity
    params: vec4<f32>,      // x = falloff, y = dir_x, z = dir_y, w = cos_half_cone
};

struct Light2DBuffer {
    header: vec4<u32>,      // x = light2d_count
    lights: array<GpuLight2D, 16>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;
@group(0) @binding(1)
var<uniform> lights2d: Light2DBuffer;

@group(1) @binding(0)
var sprite_tex: texture_2d<f32>;
@group(1) @binding(1)
var sprite_sampler: sampler;

struct InstanceIn {
    @location(0) model_col0: vec4<f32>,
    @location(1) model_col1: vec4<f32>,
    @location(2) model_col2: vec4<f32>,
    @location(3) model_col3: vec4<f32>,
    @location(4) color: vec4<f32>,
    @location(5) uv_rect: vec4<f32>,     // u0, v0, u1, v1
    @location(6) size_pivot: vec4<f32>,  // size.x, size.y, pivot.x, pivot.y
    @location(7) flags: vec4<f32>,       // x = flip_x, y = flip_y, z = is_selected, w = 0 (sprite) or 1+mask (tile)
};

struct SpriteVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) quad_uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) is_selected: f32,
    @location(4) tile_mask: f32,
    @location(5) world_pos: vec2<f32>,
};

fn quad_corner(vid: u32) -> vec2<f32> {
    switch vid {
        case 0u: { return vec2<f32>(0.0, 0.0); }
        case 1u: { return vec2<f32>(1.0, 0.0); }
        case 2u: { return vec2<f32>(1.0, 1.0); }
        case 3u: { return vec2<f32>(0.0, 0.0); }
        case 4u: { return vec2<f32>(1.0, 1.0); }
        default: { return vec2<f32>(0.0, 1.0); }
    }
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: InstanceIn) -> SpriteVsOut {
    var out: SpriteVsOut;
    let c = quad_corner(vid);
    let local_xy = (c - inst.size_pivot.zw) * inst.size_pivot.xy;
    let model = mat4x4<f32>(
        inst.model_col0,
        inst.model_col1,
        inst.model_col2,
        inst.model_col3,
    );
    let world_pos = model * vec4<f32>(local_xy.x, local_xy.y, 0.0, 1.0);
    out.clip_pos = camera.view_proj * world_pos;

    var tex_t = vec2<f32>(c.x, 1.0 - c.y);
    if inst.flags.x > 0.5 {
        tex_t.x = 1.0 - tex_t.x;
    }
    if inst.flags.y > 0.5 {
        tex_t.y = 1.0 - tex_t.y;
    }

    out.uv = mix(inst.uv_rect.xy, inst.uv_rect.zw, tex_t);
    out.quad_uv = c;
    out.color = inst.color;
    out.is_selected = inst.flags.z;
    out.tile_mask = inst.flags.w;
    out.world_pos = world_pos.xy;
    return out;
}

@fragment
fn fs_main(in: SpriteVsOut) -> @location(0) vec4<f32> {
    let texel = textureSample(sprite_tex, sprite_sampler, in.uv);
    var col = texel * in.color;

    // Auto-tiled bevel highlights and shadows strictly on exposed outer edges (Y-up: N=1, E=2, S=4, W=8).
    if in.tile_mask >= 0.5 {
        let mask = u32(max(in.tile_mask - 0.5, 0.0));
        let edge_w = 0.13;
        let inner_w = 0.04;
        var rgb = col.rgb;

        // Exposed North edge (top highlight).
        if (mask & 1u) == 0u && in.quad_uv.y > 1.0 - edge_w {
            let t = clamp((in.quad_uv.y - (1.0 - edge_w)) / edge_w, 0.0, 1.0);
            rgb = mix(rgb, min(rgb * 1.48 + vec3<f32>(0.10), vec3<f32>(1.0)), 0.45 + 0.45 * t);
        }
        // Exposed West edge (soft left highlight).
        if (mask & 8u) == 0u && in.quad_uv.x < edge_w {
            let t = clamp((edge_w - in.quad_uv.x) / edge_w, 0.0, 1.0);
            rgb = mix(rgb, min(rgb * 1.28 + vec3<f32>(0.05), vec3<f32>(1.0)), 0.35 + 0.40 * t);
        }
        // Exposed South edge (bottom shadow bevel).
        if (mask & 4u) == 0u && in.quad_uv.y < edge_w {
            let t = clamp((edge_w - in.quad_uv.y) / edge_w, 0.0, 1.0);
            rgb = mix(rgb, rgb * 0.46, 0.50 + 0.45 * t);
        }
        // Exposed East edge (right shadow bevel).
        if (mask & 2u) == 0u && in.quad_uv.x > 1.0 - edge_w {
            let t = clamp((in.quad_uv.x - (1.0 - edge_w)) / edge_w, 0.0, 1.0);
            rgb = mix(rgb, rgb * 0.62, 0.40 + 0.45 * t);
        }
        // Subtle crisp outline on exposed perimeter.
        let on_perimeter = ((mask & 1u) == 0u && in.quad_uv.y > 1.0 - inner_w)
                        || ((mask & 2u) == 0u && in.quad_uv.x > 1.0 - inner_w)
                        || ((mask & 4u) == 0u && in.quad_uv.y < inner_w)
                        || ((mask & 8u) == 0u && in.quad_uv.x < inner_w);
        if on_perimeter {
            rgb *= 0.88;
        }
        col = vec4<f32>(rgb, col.a);
    }

    // Dynamic 2D lighting when at least one active Light2D exists; exact unlit pass-through when 0.
    let light_count = min(lights2d.header.x, MAX_LIGHTS_2D);
    if light_count > 0u {
        var total_light = vec3<f32>(0.0);
        for (var i: u32 = 0u; i < light_count; i = i + 1u) {
            let l = lights2d.lights[i];
            let kind = u32(l.pos_kind.z + 0.5);
            let l_col = l.color_int.rgb * max(l.color_int.w, 0.0);
            if kind == 2u {
                total_light += l_col;
            } else {
                let diff = in.world_pos - l.pos_kind.xy;
                let dist = length(diff);
                let radius = max(l.pos_kind.w, 0.001);
                if dist < radius {
                    let norm_d = clamp(1.0 - dist / radius, 0.0, 1.0);
                    var atten = pow(norm_d, max(l.params.x, 0.05));
                    if kind == 1u {
                        let to_frag = diff / max(dist, 1e-5);
                        let dir = vec2<f32>(l.params.y, l.params.z);
                        let cos_theta = dot(to_frag, dir);
                        let cos_cone = l.params.w;
                        atten *= smoothstep(cos_cone, mix(cos_cone, 1.0, 0.35), cos_theta);
                    }
                    total_light += l_col * atten;
                }
            }
        }
        col = vec4<f32>(col.rgb * total_light, col.a);
    }

    if in.is_selected > 0.5 {
        let edge_x = min(in.quad_uv.x, 1.0 - in.quad_uv.x);
        let edge_y = min(in.quad_uv.y, 1.0 - in.quad_uv.y);
        let border = select(0.0, 1.0, min(edge_x, edge_y) < 0.045);
        col = vec4<f32>(mix(col.rgb, vec3<f32>(1.0, 0.62, 0.12), border * 0.85), max(col.a, border));
    }

    if col.a <= 0.004 {
        discard;
    }
    return col;
}
