// Infinite analytical anti-aliased XZ editor ground grid with proper depth testing.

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

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

struct GridVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) near_point: vec3<f32>,
    @location(1) far_point: vec3<f32>,
};

struct GridFsOut {
    @builtin(frag_depth) depth: f32,
    @location(0) color: vec4<f32>,
};

fn unproject(ndc: vec3<f32>) -> vec3<f32> {
    let p = camera.inv_view_proj * vec4<f32>(ndc, 1.0);
    return p.xyz / max(abs(p.w), 1e-6);
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> GridVsOut {
    var out: GridVsOut;
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.near_point = unproject(vec3<f32>(x, y, 0.0));
    out.far_point = unproject(vec3<f32>(x, y, 1.0));
    return out;
}

@fragment
fn fs_main(in: GridVsOut) -> GridFsOut {
    let ray_dir = in.far_point - in.near_point;
    let denom = ray_dir.y;
    let safe_denom = select(denom, 1e-6, abs(denom) < 1e-6);
    let t = -in.near_point.y / safe_denom;
    let world_pos = in.near_point + t * ray_dir;

    // Compute screen-space derivatives in uniform control flow before discarding.
    let coord = world_pos.xz;
    let deriv_minor = max(fwidth(coord), vec2<f32>(1e-5));
    let deriv_major = max(fwidth(coord * 0.1), vec2<f32>(1e-5));

    if abs(denom) < 1e-5 || t <= 0.0 {
        discard;
    }

    let clip = camera.view_proj * vec4<f32>(world_pos, 1.0);
    let frag_depth = clip.z / max(abs(clip.w), 1e-6);
    if frag_depth < 0.0 || frag_depth > 1.0 {
        discard;
    }

    // Minor grid (1m spacing) and major grid (10m spacing).
    let g_minor = abs(fract(coord - 0.5) - 0.5) / deriv_minor;
    let minor_line = 1.0 - min(min(g_minor.x, g_minor.y), 1.0);

    let g_major = abs(fract(coord * 0.1 - 0.5) - 0.5) / deriv_major;
    let major_line = 1.0 - min(min(g_major.x, g_major.y), 1.0);

    // Axis highlight lines: crisp red X axis (z == 0) and blue Z axis (x == 0).
    let axis_z_dist = abs(world_pos.z) / max(deriv_minor.y, 1e-5);
    let axis_x_dist = abs(world_pos.x) / max(deriv_minor.x, 1e-5);
    let x_axis = 1.0 - min(axis_z_dist * 0.65, 1.0);
    let z_axis = 1.0 - min(axis_x_dist * 0.65, 1.0);

    var color = vec3<f32>(0.24, 0.27, 0.32);
    var alpha = minor_line * 0.32;

    if major_line > 0.0 {
        let major_col = vec3<f32>(0.36, 0.40, 0.47);
        let m_alpha = major_line * 0.58;
        color = mix(color, major_col, clamp(major_line, 0.0, 1.0));
        alpha = max(alpha, m_alpha);
    }

    if x_axis > 0.0 {
        color = mix(color, vec3<f32>(0.90, 0.20, 0.20), x_axis);
        alpha = max(alpha, x_axis * 0.92);
    }
    if z_axis > 0.0 {
        color = mix(color, vec3<f32>(0.22, 0.48, 0.96), z_axis);
        alpha = max(alpha, z_axis * 0.92);
    }

    let dist = length(world_pos.xz - camera.camera_pos.xz);
    let fade = 1.0 - smoothstep(28.0, 120.0, dist);
    alpha *= fade;

    if alpha <= 0.002 {
        discard;
    }

    var out: GridFsOut;
    out.depth = frag_depth;
    out.color = vec4<f32>(color, alpha);
    return out;
}
