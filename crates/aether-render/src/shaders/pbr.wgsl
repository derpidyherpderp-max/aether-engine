// Cook-Torrance GGX PBR shader (Forward+) with:
// - 3-cascade directional shadow maps (CSM) with 3x3 PCF
// - Procedural cubemap IBL (diffuse irradiance + roughness-prefiltered specular)
// - GPU skeletal skinning (up to 64 bone matrices)
// - Dynamic MaterialGraph WGSL splice region
// - Clustered 64 directional/point/spot lights (16x9x24 grid, 16 lights/cluster)
// - Shading modes: 0=Lit, 1=Wireframe, 2=Unlit, 3=Normals, 4=Meshlets, 5=GlobalIllumination

const PI: f32 = 3.14159265359;
const MAX_LIGHTS: u32 = 64u;
const CLUSTER_X: u32 = 16u;
const CLUSTER_Y: u32 = 9u;
const CLUSTER_Z: u32 = 24u;
const MAX_LIGHTS_PER_CLUSTER: u32 = 16u;
const IBL_MAX_MIP: f32 = 4.0;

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

struct GpuLight {
    pos_type: vec4<f32>,
    dir_range: vec4<f32>,
    color_int: vec4<f32>,
    spot_params: vec4<f32>,
};

struct LightBuffer {
    header: vec4<u32>,      // x = light_count, y = shading_mode, z = has_shadow_map, w = unused
    lights: array<GpuLight, 64>,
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
@group(0) @binding(1)
var<uniform> lighting: LightBuffer;
@group(0) @binding(2)
var shadow_map: texture_depth_2d_array;
@group(0) @binding(3)
var shadow_sampler: sampler_comparison;
@group(0) @binding(4)
var env_cube: texture_cube<f32>;
@group(0) @binding(5)
var irradiance_cube: texture_cube<f32>;
@group(0) @binding(6)
var ibl_sampler: sampler;
@group(0) @binding(7)
var<storage, read> cluster_counts: array<u32>;
@group(0) @binding(8)
var<storage, read> cluster_indices: array<u32>;

@group(1) @binding(0)
var<uniform> obj: ObjectUniform;

@group(2) @binding(0)
var albedo_tex: texture_2d<f32>;
@group(2) @binding(1)
var albedo_sampler: sampler;

@group(3) @binding(0)
var<uniform> bones: BonePalette;

// @@AETHER_MATERIAL_GRAPH_BEGIN@@
struct GraphSurface {
    base_color: vec3<f32>,
    metallic: f32,
    roughness: f32,
    emissive: vec3<f32>,
    alpha: f32,
};

fn eval_material_graph(
    uv: vec2<f32>,
    world_pos: vec3<f32>,
    world_normal: vec3<f32>,
    view_dir: vec3<f32>,
    time: f32,
    tex_color: vec4<f32>,
) -> GraphSurface {
    var surface: GraphSurface;
    surface.base_color = obj.base_color.rgb * tex_color.rgb;
    surface.metallic = clamp(obj.mat_params.x, 0.0, 1.0);
    surface.roughness = clamp(obj.mat_params.y, 0.045, 1.0);
    surface.emissive = obj.emissive_strength.rgb * max(obj.emissive_strength.w, 0.0);
    surface.alpha = obj.base_color.a * tex_color.a;
    return surface;
}
// @@AETHER_MATERIAL_GRAPH_END@@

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
    let hue = f32(h0) * inv;
    let sat = 0.52 + 0.20 * (f32(h1) * inv);
    let val = 0.78 + 0.18 * (f32(h2) * inv);
    return hsv_to_rgb(hue, sat, val);
}

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom_term = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom_term * denom_term, 1e-6);
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-6);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let f = pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * f;
}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let f = pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
    return f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * f;
}

fn eval_brdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    let n_dot_v = max(dot(n, v), 1e-4);
    let h = normalize(v + l);
    let n_dot_h = max(dot(n, h), 0.0);
    let h_dot_v = max(dot(h, v), 0.0);

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let ndf = distribution_ggx(n_dot_h, roughness);
    let geom = geometry_smith(n_dot_v, n_dot_l, roughness);
    let fres = fresnel_schlick(h_dot_v, f0);

    let specular = (ndf * geom * fres) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    let k_d = (vec3<f32>(1.0) - fres) * (1.0 - metallic);
    let diffuse = k_d * albedo / PI;

    return (diffuse + specular) * radiance * n_dot_l;
}

fn select_cascade(view_depth: f32) -> i32 {
    if view_depth <= camera.cascade_splits.x {
        return 0;
    }
    if view_depth <= camera.cascade_splits.y {
        return 1;
    }
    return 2;
}

fn sample_shadow_csm(world_pos: vec3<f32>, n: vec3<f32>, l_dir: vec3<f32>) -> vec2<f32> {
    let view_pos = camera.view * vec4<f32>(world_pos, 1.0);
    let view_depth = max(-view_pos.z, 0.0);
    let cascade_idx = select_cascade(view_depth);

    var light_vp = camera.cascade_view_proj[0];
    var bias_scale = 1.0;
    if cascade_idx == 1 {
        light_vp = camera.cascade_view_proj[1];
        bias_scale = 1.75;
    } else if cascade_idx == 2 {
        light_vp = camera.cascade_view_proj[2];
        bias_scale = 2.8;
    }

    let ndl = max(dot(n, l_dir), 0.0);
    let normal_offset = (0.025 * (1.0 - ndl) + 0.008) * bias_scale;
    let biased_pos = world_pos + n * normal_offset;
    let light_clip = light_vp * vec4<f32>(biased_pos, 1.0);
    let inv_w = 1.0 / max(abs(light_clip.w), 1e-6);
    let proj = light_clip.xyz * inv_w;

    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    let depth_bias = max(0.0022 * (1.0 - ndl), 0.0007) * bias_scale;
    let current_depth = proj.z - depth_bias;

    let dims = vec2<f32>(textureDimensions(shadow_map));
    let texel = 1.0 / max(dims, vec2<f32>(1.0));

    var sum = 0.0;
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let offset = vec2<f32>(f32(ox), f32(oy)) * texel;
            let sample_uv = clamp(uv + offset, vec2<f32>(0.0), vec2<f32>(1.0));
            sum += textureSampleCompareLevel(
                shadow_map,
                shadow_sampler,
                sample_uv,
                cascade_idx,
                current_depth,
            );
        }
    }
    let pcf = sum / 9.0;

    let in_bounds = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0
                 && proj.z >= 0.0 && proj.z <= 1.0
                 && view_depth <= camera.cascade_splits.z;
    let enabled = lighting.header.z > 0u && camera.post_params.w > 0.5;
    return vec2<f32>(select(1.0, pcf, in_bounds && enabled), f32(cascade_idx));
}

fn compute_cluster_index(frag_px: vec2<f32>, world_pos: vec3<f32>) -> u32 {
    let vp_size = max(camera.viewport_info.xy, vec2<f32>(1.0));
    let uv = clamp(frag_px / vp_size, vec2<f32>(0.0), vec2<f32>(0.9999));
    let cx = min(u32(uv.x * f32(CLUSTER_X)), CLUSTER_X - 1u);
    let cy = min(u32(uv.y * f32(CLUSTER_Y)), CLUSTER_Y - 1u);

    let near = max(camera.camera_pos.w, 0.01);
    let far = max(camera.params.x, near + 0.1);
    let view_z = max(-(camera.view * vec4<f32>(world_pos, 1.0)).z, near);
    let z_norm = clamp(log(view_z / near) / max(log(far / near), 1e-4), 0.0, 0.9999);
    let cz = min(u32(z_norm * f32(CLUSTER_Z)), CLUSTER_Z - 1u);

    return (cz * CLUSTER_Y + cy) * CLUSTER_X + cx;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let tex_color = textureSample(albedo_tex, albedo_sampler, in.uv);
    let local_deriv = fwidth(in.local_pos * 4.0);
    let uv_deriv = fwidth(in.uv * 4.0);

    let n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(in.world_normal), dot(in.world_normal, in.world_normal) > 1e-8);
    let v_raw = camera.camera_pos.xyz - in.world_pos;
    let v = select(vec3<f32>(0.0, 0.0, 1.0), normalize(v_raw), dot(v_raw, v_raw) > 1e-8);

    let gsurf = eval_material_graph(in.uv, in.world_pos, n, v, camera.features.w, tex_color);
    let albedo = gsurf.base_color * in.color.rgb;
    let alpha = gsurf.alpha * in.color.a;
    let metallic = clamp(gsurf.metallic, 0.0, 1.0);
    let roughness = clamp(gsurf.roughness, 0.045, 1.0);
    let emissive = gsurf.emissive;
    let is_selected = obj.mat_params.z;

    let sun_l = normalize(camera.sun_dir.xyz);
    let shadow_sample = sample_shadow_csm(in.world_pos, n, sun_l);
    let primary_shadow = shadow_sample.x;
    let cascade_idx = u32(shadow_sample.y + 0.5);

    let mode = lighting.header.y;

    // Mode 1: Wireframe.
    if mode == 1u {
        if obj.pick_info.y == 1u {
            let line_col = select(vec3<f32>(0.76, 0.86, 0.98), vec3<f32>(1.0, 0.62, 0.14), is_selected > 0.5);
            return vec4<f32>(line_col, 1.0);
        }
        let grid_local = abs(fract(in.local_pos * 4.0 - 0.5) - 0.5) / max(local_deriv, vec3<f32>(1e-4));
        let edge_local = 1.0 - min(min(grid_local.x, min(grid_local.y, grid_local.z)), 1.0);
        let grid_uv = abs(fract(in.uv * 4.0 - 0.5) - 0.5) / max(uv_deriv, vec2<f32>(1e-4));
        let edge_uv = 1.0 - min(min(grid_uv.x, grid_uv.y), 1.0);
        let edge = clamp(max(edge_local, edge_uv), 0.0, 1.0);
        let base_tint = albedo * 0.16 + vec3<f32>(0.04, 0.06, 0.10);
        let wire_col = select(vec3<f32>(0.55, 0.82, 1.0), vec3<f32>(1.0, 0.65, 0.18), is_selected > 0.5);
        return vec4<f32>(mix(base_tint, wire_col, edge), 1.0);
    }

    // Mode 2: Unlit.
    if mode == 2u {
        var col = albedo + emissive;
        if is_selected > 0.5 {
            let rim = pow(clamp(1.0 - max(dot(n, v), 0.0), 0.0, 1.0), 2.5);
            col += vec3<f32>(1.0, 0.58, 0.12) * rim * 1.4;
        }
        return vec4<f32>(col, alpha);
    }

    // Mode 3: World-space normals debug view.
    if mode == 3u {
        return vec4<f32>(n * 0.5 + vec3<f32>(0.5), 1.0);
    }

    // Mode 4: Meshlets / deterministic cluster debug visualization.
    if mode == 4u {
        let cell_hash = u32(floor(in.local_pos.x * 2.5 + 16.0)) * 73u
                      + u32(floor(in.local_pos.y * 2.5 + 16.0)) * 151u
                      + u32(floor(in.local_pos.z * 2.5 + 16.0)) * 283u;
        let base_id = select(obj.pick_info.x * 37u + cell_hash, obj.pick_info.w, obj.mat_params.w > 0.5);
        let c = cluster_debug_color(base_id);
        let shade = 0.42 + 0.58 * max(dot(n, sun_l), 0.0);
        return vec4<f32>(c * shade, 1.0);
    }

    // Clustered 64-light GGX PBR evaluation.
    let cluster_idx = compute_cluster_index(in.clip_pos.xy, in.world_pos);
    let cluster_count = min(cluster_counts[cluster_idx], MAX_LIGHTS_PER_CLUSTER);
    let cluster_base = cluster_idx * MAX_LIGHTS_PER_CLUSTER;
    let total_lights = min(lighting.header.x, MAX_LIGHTS);

    var lo = vec3<f32>(0.0);
    for (var k: u32 = 0u; k < cluster_count; k = k + 1u) {
        let i = cluster_indices[cluster_base + k];
        if i >= total_lights {
            continue;
        }
        let light = lighting.lights[i];
        let kind = u32(light.pos_type.w + 0.5);
        let light_col = light.color_int.rgb * max(light.color_int.w, 0.0);

        var l = vec3<f32>(0.0, 1.0, 0.0);
        var attenuation = 1.0;
        var shadow = 1.0;

        if kind == 0u {
            l = normalize(-light.dir_range.xyz);
            if light.spot_params.z > 0.5 {
                shadow = primary_shadow;
            }
        } else {
            let to_light = light.pos_type.xyz - in.world_pos;
            let dist = length(to_light);
            l = to_light / max(dist, 1e-4);
            let range = max(light.dir_range.w, 0.001);
            let dist_ratio = dist / range;
            let range_fade = clamp(1.0 - dist_ratio * dist_ratio * dist_ratio * dist_ratio, 0.0, 1.0);
            attenuation = (range_fade * range_fade) / max(dist * dist, 0.05);

            if kind == 2u {
                let spot_dir = normalize(light.dir_range.xyz);
                let cos_theta = dot(-l, spot_dir);
                let cos_inner = light.spot_params.x;
                let cos_outer = light.spot_params.y;
                let eps = max(cos_inner - cos_outer, 1e-4);
                attenuation *= clamp((cos_theta - cos_outer) / eps, 0.0, 1.0);
            }
        }

        lo += eval_brdf(n, v, l, albedo, metallic, roughness, light_col * attenuation * shadow);
    }

    let refl = reflect(-v, n);
    let ibl_irrad = textureSampleLevel(irradiance_cube, ibl_sampler, n, 0.0).rgb;
    let ibl_prefiltered = textureSampleLevel(env_cube, ibl_sampler, refl, roughness * IBL_MAX_MIP).rgb;
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let ndotv = max(dot(n, v), 0.0);

    var ambient: vec3<f32>;
    if camera.features.x > 0.5 {
        let fres_ibl = fresnel_schlick_roughness(ndotv, f0, roughness);
        let kd_ibl = (vec3<f32>(1.0) - fres_ibl) * (1.0 - metallic);
        let spec_att = 1.0 - roughness * 0.62;
        ambient = kd_ibl * albedo * ibl_irrad * 0.58 + fres_ibl * ibl_prefiltered * spec_att * 0.92;
    } else {
        let hemi = n.y * 0.5 + 0.5;
        let sky_ambient = vec3<f32>(0.24, 0.34, 0.56);
        let ground_ambient = vec3<f32>(0.11, 0.095, 0.085);
        let ambient_irrad = mix(ground_ambient, sky_ambient, hemi);
        let k_d_amb = (1.0 - metallic) * 0.55;
        let refl_hemi = refl.y * 0.5 + 0.5;
        let env_spec_color = mix(ground_ambient * 0.7, sky_ambient * 1.4, refl_hemi);
        let fres_amb = fresnel_schlick(ndotv, f0);
        ambient = k_d_amb * albedo * ambient_irrad + fres_amb * env_spec_color * (1.0 - roughness * 0.78);
    }

    var color = ambient + lo + emissive;

    if camera.post_params.z > 0.5 {
        var tint = vec3<f32>(0.25, 1.0, 0.35);
        if cascade_idx == 1u {
            tint = vec3<f32>(0.25, 0.55, 1.0);
        } else if cascade_idx == 2u {
            tint = vec3<f32>(1.0, 0.30, 0.25);
        }
        color = mix(color, color * tint + tint * 0.14, 0.45);
    }

    if is_selected > 0.5 {
        let rim = pow(clamp(1.0 - ndotv, 0.0, 1.0), 2.5);
        color += vec3<f32>(1.0, 0.56, 0.10) * rim * 1.65;
    }

    return vec4<f32>(color, alpha);
}
