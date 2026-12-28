// Deferred PBR fullscreen lighting pass reconstructing world position from depth,
// reading the 20 B/sample MRT G-Buffer, 3-cascade CSM shadows, cubemap IBL, and 64 clustered lights.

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
    header: vec4<u32>,
    lights: array<GpuLight, 64>,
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
var gbuf_albedo_metal: texture_2d<f32>;
@group(1) @binding(1)
var gbuf_normal_rough: texture_2d<f32>;
@group(1) @binding(2)
var gbuf_emissive_flags: texture_2d<f32>;
@group(1) @binding(3)
var depth_tex: texture_depth_2d;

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

fn reconstruct_world(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
    let world_h = camera.inv_view_proj * ndc;
    return world_h.xyz / max(abs(world_h.w), 1e-6);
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
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(depth_tex));
    let max_c = max(dims - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0), max_c);
    let depth = textureLoad(depth_tex, px, 0);

    // Keep underlying sky pass untouched on background pixels.
    if depth >= 0.9999 {
        discard;
    }

    let g_am = textureLoad(gbuf_albedo_metal, px, 0);
    let g_nr = textureLoad(gbuf_normal_rough, px, 0);
    let g_ef = textureLoad(gbuf_emissive_flags, px, 0);

    let flags = g_ef.a;
    if flags >= 1.5 {
        return vec4<f32>(g_ef.rgb, 1.0);
    }

    let dims_f = vec2<f32>(max(dims, vec2<i32>(1)));
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) / dims_f;
    let world_pos = reconstruct_world(uv, depth);
    let albedo = g_am.rgb;
    let metallic = clamp(g_am.a, 0.0, 1.0);
    let n_raw = g_nr.rgb;
    let n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n_raw), dot(n_raw, n_raw) > 1e-8);
    let roughness = clamp(g_nr.a, 0.045, 1.0);
    let emissive = g_ef.rgb;
    let is_selected = flags >= 0.5;

    let v_raw = camera.camera_pos.xyz - world_pos;
    let v = select(vec3<f32>(0.0, 0.0, 1.0), normalize(v_raw), dot(v_raw, v_raw) > 1e-8);
    let sun_l = normalize(camera.sun_dir.xyz);
    let shadow_sample = sample_shadow_csm(world_pos, n, sun_l);
    let primary_shadow = shadow_sample.x;
    let cascade_idx = u32(shadow_sample.y + 0.5);

    let cluster_idx = compute_cluster_index(in.clip_pos.xy, world_pos);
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
            let to_light = light.pos_type.xyz - world_pos;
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

    if is_selected {
        let rim = pow(clamp(1.0 - ndotv, 0.0, 1.0), 2.5);
        color += vec3<f32>(1.0, 0.56, 0.10) * rim * 1.65;
    }

    return vec4<f32>(color, 1.0);
}
