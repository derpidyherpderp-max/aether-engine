// Deferred PBR MRT G-Buffer geometry pass (20 bytes/sample total <= 32 B WebGPU limit):
// - @location(0) albedo_metal   : Rgba8Unorm   (4 B) — RGB = albedo, A = metallic
// - @location(1) normal_rough   : Rgba16Float  (8 B) — RGB = world normal, A = roughness
// - @location(2) emissive_flags : Rgba16Float  (8 B) — RGB = emissive/direct color, A = flags
//   flags: 0.0 = Lit PBR, 1.0 = Lit PBR (selected), 2.0 = Pre-shaded direct output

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
    m3_features: vec4<f32>,
    fog_color_density: vec4<f32>,
    fog_params: vec4<f32>,
    grade_params: vec4<f32>,
    viewport_info: vec4<f32>,
};

struct ObjectUniform {
    model: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
    base_color: vec4<f32>,
    emissive_strength: vec4<f32>,
    mat_params: vec4<f32>,  // x = metallic, y = roughness, z = is_selected, w = lod_level_plus1
    pick_info: vec4<u32>,   // x = pick_id, y = wireframe_line_mode, z = is_skinned, w = cluster_id
    _pad0: vec4<f32>,
    _pad1: vec4<f32>,
    _pad2: vec4<f32>,
    _pad3: vec4<f32>,
};

struct BonePalette {
    matrices: array<mat4x4<f32>, 64>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;
@group(1) @binding(0)
var<uniform> obj: ObjectUniform;
@group(2) @binding(0)
var albedo_tex: texture_2d<f32>;
@group(2) @binding(1)
var albedo_sampler: sampler;
@group(3) @binding(0)
var<uniform> bones: BonePalette;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) color: vec4<f32>,
    @location(5) joints: vec4<u32>,
    @location(6) weights: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) local_pos: vec3<f32>,
};

struct GBufferOut {
    @location(0) albedo_metal: vec4<f32>,
    @location(1) normal_rough: vec4<f32>,
    @location(2) emissive_flags: vec4<f32>,
};

fn hash_u32(val: u32) -> u32 {
    var x = val + 0x7ED55D16u;
    x = x ^ (x >> 16u);
    x = x * 0x7FEB352Du;
    x = x ^ (x >> 15u);
    x = x * 0x846CA68Bu;
    x = x ^ (x >> 16u);
    return x;
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> vec3<f32> {
    let h6 = (h - floor(h)) * 6.0;
    let sector = u32(floor(h6));
    let f = h6 - f32(sector);
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    switch sector {
        case 0u: { return vec3<f32>(v, t, p); }
        case 1u: { return vec3<f32>(q, v, p); }
        case 2u: { return vec3<f32>(p, v, t); }
        case 3u: { return vec3<f32>(p, q, v); }
        case 4u: { return vec3<f32>(t, p, v); }
        default: { return vec3<f32>(v, p, q); }
    }
}

fn cluster_debug_color(cluster_id: u32) -> vec3<f32> {
    let h0 = hash_u32((cluster_id * 0x9E3779B1u) ^ 0xA3C59AC3u);
    let h1 = hash_u32(h0 ^ 0x517CC1B7u);
    let h2 = hash_u32(h1 ^ 0x85EBCA6Bu);
    let inv = 1.0 / 4294967295.0;
    return hsv_to_rgb(f32(h0) * inv, 0.52 + 0.20 * (f32(h1) * inv), 0.78 + 0.18 * (f32(h2) * inv));
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var local_pos = in.position;
    var local_normal = in.normal;
    if obj.pick_info.z == 1u {
        let j0 = min(in.joints.x, 63u);
        let j1 = min(in.joints.y, 63u);
        let j2 = min(in.joints.z, 63u);
        let j3 = min(in.joints.w, 63u);
        let skin_mat = bones.matrices[j0] * in.weights.x
                     + bones.matrices[j1] * in.weights.y
                     + bones.matrices[j2] * in.weights.z
                     + bones.matrices[j3] * in.weights.w;
        local_pos = (skin_mat * vec4<f32>(in.position, 1.0)).xyz;
        let skin_n = mat3x3<f32>(
            skin_mat[0].xyz,
            skin_mat[1].xyz,
            skin_mat[2].xyz,
        );
        local_normal = skin_n * in.normal;
    }

    var out: VertexOut;
    let world_pos = obj.model * vec4<f32>(local_pos, 1.0);
    let nmat = mat3x3<f32>(
        obj.normal_matrix[0].xyz,
        obj.normal_matrix[1].xyz,
        obj.normal_matrix[2].xyz,
    );
    let wn = nmat * local_normal;
    out.clip_pos = camera.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    out.world_normal = select(vec3<f32>(0.0, 1.0, 0.0), normalize(wn), dot(wn, wn) > 1e-8);
    out.uv = in.uv;
    out.color = in.color;
    out.local_pos = in.position;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> GBufferOut {
    let tex_color = textureSample(albedo_tex, albedo_sampler, in.uv);
    let local_deriv = fwidth(in.local_pos * 4.0);
    let uv_deriv = fwidth(in.uv * 4.0);

    let n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(in.world_normal), dot(in.world_normal, in.world_normal) > 1e-8);
    let v_raw = camera.camera_pos.xyz - in.world_pos;
    let v = select(vec3<f32>(0.0, 0.0, 1.0), normalize(v_raw), dot(v_raw, v_raw) > 1e-8);
    let albedo = clamp(obj.base_color.rgb * tex_color.rgb * in.color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let metallic = clamp(obj.mat_params.x, 0.0, 1.0);
    let roughness = clamp(obj.mat_params.y, 0.045, 1.0);
    let emissive = obj.emissive_strength.rgb * max(obj.emissive_strength.w, 0.0);
    let is_selected = obj.mat_params.z;
    let mode = u32(camera.viewport_info.z + 0.5);

    var out: GBufferOut;
    out.albedo_metal = vec4<f32>(albedo, metallic);
    out.normal_rough = vec4<f32>(n, roughness);
    out.emissive_flags = vec4<f32>(emissive, select(0.0, 1.0, is_selected > 0.5));

    if mode == 1u {
        var direct = vec3<f32>(0.0);
        if obj.pick_info.y == 1u {
            direct = select(vec3<f32>(0.76, 0.86, 0.98), vec3<f32>(1.0, 0.62, 0.14), is_selected > 0.5);
        } else {
            let grid_local = abs(fract(in.local_pos * 4.0 - 0.5) - 0.5) / max(local_deriv, vec3<f32>(1e-4));
            let edge_local = 1.0 - min(min(grid_local.x, min(grid_local.y, grid_local.z)), 1.0);
            let grid_uv = abs(fract(in.uv * 4.0 - 0.5) - 0.5) / max(uv_deriv, vec2<f32>(1e-4));
            let edge_uv = 1.0 - min(min(grid_uv.x, grid_uv.y), 1.0);
            let edge = clamp(max(edge_local, edge_uv), 0.0, 1.0);
            let base_tint = albedo * 0.16 + vec3<f32>(0.04, 0.06, 0.10);
            let wire_col = select(vec3<f32>(0.55, 0.82, 1.0), vec3<f32>(1.0, 0.65, 0.18), is_selected > 0.5);
            direct = mix(base_tint, wire_col, edge);
        }
        out.emissive_flags = vec4<f32>(direct, 2.0);
    } else if mode == 2u {
        var direct = albedo + emissive;
        if is_selected > 0.5 {
            let rim = pow(clamp(1.0 - max(dot(n, v), 0.0), 0.0, 1.0), 2.5);
            direct += vec3<f32>(1.0, 0.58, 0.12) * rim * 1.4;
        }
        out.emissive_flags = vec4<f32>(direct, 2.0);
    } else if mode == 3u {
        out.emissive_flags = vec4<f32>(n * 0.5 + vec3<f32>(0.5), 2.0);
    } else if mode == 4u {
        let cell_hash = u32(floor(in.local_pos.x * 2.5 + 16.0)) * 73u
                      + u32(floor(in.local_pos.y * 2.5 + 16.0)) * 151u
                      + u32(floor(in.local_pos.z * 2.5 + 16.0)) * 283u;
        let base_id = select(obj.pick_info.x * 37u + cell_hash, obj.pick_info.w, obj.mat_params.w > 0.5);
        let c = cluster_debug_color(base_id);
        let shade = 0.42 + 0.58 * max(dot(n, normalize(camera.sun_dir.xyz)), 0.0);
        out.emissive_flags = vec4<f32>(c * shade, 2.0);
    }

    return out;
}
