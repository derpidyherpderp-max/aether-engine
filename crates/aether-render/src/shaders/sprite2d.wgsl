// Instanced alpha-blended 2D sprite shader supporting uv_rect, flip_x/flip_y, pivot, and selection tint.

struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    params: vec4<f32>,
    clear_color: vec4<f32>,
    sun_dir: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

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
    @location(7) flags: vec4<f32>,       // x = flip_x, y = flip_y, z = is_selected, w = unused
};

struct SpriteVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) quad_uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) is_selected: f32,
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
    return out;
}

@fragment
fn fs_main(in: SpriteVsOut) -> @location(0) vec4<f32> {
    let texel = textureSample(sprite_tex, sprite_sampler, in.uv);
    var col = texel * in.color;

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
