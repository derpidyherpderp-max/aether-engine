// Cook-Torrance GGX PBR shader with up to 16 directional/point/spot lights,
// 3x3 PCF directional shadow mapping, hemisphere ambient IBL, albedo texture,
// selection rim highlight, and shading modes (0=Lit, 1=Wireframe, 2=Unlit, 3=WorldNormals).

const PI: f32 = 3.14159265359;
const MAX_LIGHTS: u32 = 16u;

struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    params: vec4<f32>,
    clear_color: vec4<f32>,
    sun_dir: vec4<f32>,
};

struct GpuLight {
    pos_type: vec4<f32>,    // xyz = world position, w = kind (0=dir, 1=point, 2=spot)
    dir_range: vec4<f32>,   // xyz = direction light shines toward, w = range
    color_int: vec4<f32>,   // xyz = linear RGB color, w = intensity
    spot_params: vec4<f32>, // x = cos(inner), y = cos(outer), z = cast_shadows, w = unused
};

struct LightBuffer {
    header: vec4<u32>,      // x = light_count, y = shading_mode, z = has_shadow_map, w = unused
    lights: array<GpuLight, 16>,
};

struct ObjectUniform {
    model: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
    base_color: vec4<f32>,
    emissive_strength: vec4<f32>,
    mat_params: vec4<f32>,  // x = metallic, y = roughness, z = is_selected, w = unused
    pick_info: vec4<u32>,   // x = pick_id, y = wireframe_line_mode (1 if hardware polygon lines)
    _pad0: vec4<f32>,
    _pad1: vec4<f32>,
    _pad2: vec4<f32>,
    _pad3: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;
@group(0) @binding(1)
var<uniform> lighting: LightBuffer;
@group(0) @binding(2)
var shadow_map: texture_depth_2d;
@group(0) @binding(3)
var shadow_sampler: sampler_comparison;

@group(1) @binding(0)
var<uniform> obj: ObjectUniform;

@group(2) @binding(0)
var albedo_tex: texture_2d<f32>;
@group(2) @binding(1)
var albedo_sampler: sampler;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) color: vec4<f32>,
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
    var out: VertexOut;
    let world_pos = obj.model * vec4<f32>(in.position, 1.0);
    let nmat = mat3x3<f32>(
        obj.normal_matrix[0].xyz,
        obj.normal_matrix[1].xyz,
        obj.normal_matrix[2].xyz,
    );
    out.clip_pos = camera.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    out.world_normal = normalize(nmat * in.normal);
    out.uv = in.uv;
    out.color = in.color;
    out.local_pos = in.position;
    return out;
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

fn sample_shadow_pcf(world_pos: vec3<f32>, n: vec3<f32>, l_dir: vec3<f32>) -> f32 {
    let ndl = max(dot(n, l_dir), 0.0);
    let normal_offset = 0.025 * (1.0 - ndl) + 0.008;
    let biased_pos = world_pos + n * normal_offset;
    let light_clip = camera.light_view_proj * vec4<f32>(biased_pos, 1.0);
    let inv_w = 1.0 / max(abs(light_clip.w), 1e-6);
    let proj = light_clip.xyz * inv_w;

    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    let depth_bias = max(0.0022 * (1.0 - ndl), 0.0006);
    let current_depth = proj.z - depth_bias;

    let dims = vec2<f32>(textureDimensions(shadow_map));
    let texel = 1.0 / max(dims, vec2<f32>(1.0));

    // Unconditional textureSampleCompareLevel satisfies uniform control-flow rules.
    var sum = 0.0;
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let offset = vec2<f32>(f32(ox), f32(oy)) * texel;
            let sample_uv = clamp(uv + offset, vec2<f32>(0.0), vec2<f32>(1.0));
            sum += textureSampleCompareLevel(shadow_map, shadow_sampler, sample_uv, current_depth);
        }
    }
    let pcf = sum / 9.0;

    let in_bounds = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && proj.z >= 0.0 && proj.z <= 1.0;
    let enabled = lighting.header.z > 0u;
    return select(1.0, pcf, in_bounds && enabled);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let tex_color = textureSample(albedo_tex, albedo_sampler, in.uv);
    let local_deriv = fwidth(in.local_pos * 4.0);
    let uv_deriv = fwidth(in.uv * 4.0);

    let n = normalize(in.world_normal);
    let v = normalize(camera.camera_pos.xyz - in.world_pos);
    let albedo = obj.base_color.rgb * tex_color.rgb * in.color.rgb;
    let alpha = obj.base_color.a * tex_color.a * in.color.a;
    let metallic = clamp(obj.mat_params.x, 0.0, 1.0);
    let roughness = clamp(obj.mat_params.y, 0.045, 1.0);
    let emissive = obj.emissive_strength.rgb * max(obj.emissive_strength.w, 0.0);
    let is_selected = obj.mat_params.z;

    let sun_l = normalize(camera.sun_dir.xyz);
    let primary_shadow = sample_shadow_pcf(in.world_pos, n, sun_l);

    let mode = lighting.header.y;

    // Mode 1: Wireframe (real line rasterization when supported, procedural edge fallback otherwise).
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

    // Mode 0: Full Cook-Torrance GGX PBR lighting.
    var lo = vec3<f32>(0.0);
    let count = min(lighting.header.x, MAX_LIGHTS);

    for (var i: u32 = 0u; i < count; i = i + 1u) {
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

    // Subtle hemisphere ambient IBL approximation (sky blue zenith vs warm ground bounce).
    let hemi = n.y * 0.5 + 0.5;
    let sky_ambient = vec3<f32>(0.24, 0.34, 0.56);
    let ground_ambient = vec3<f32>(0.11, 0.095, 0.085);
    let ambient_irrad = mix(ground_ambient, sky_ambient, hemi);
    let k_d_amb = (1.0 - metallic) * 0.55;
    let refl = reflect(-v, n);
    let refl_hemi = refl.y * 0.5 + 0.5;
    let env_spec_color = mix(ground_ambient * 0.7, sky_ambient * 1.4, refl_hemi);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let fres_amb = fresnel_schlick(max(dot(n, v), 0.0), f0);
    let ambient = k_d_amb * albedo * ambient_irrad + fres_amb * env_spec_color * (1.0 - roughness * 0.78);

    var color = ambient + lo + emissive;

    // Selection rim highlight tint.
    if is_selected > 0.5 {
        let rim = pow(clamp(1.0 - max(dot(n, v), 0.0), 0.0, 1.0), 2.5);
        color += vec3<f32>(1.0, 0.56, 0.10) * rim * 1.65;
    }

    return vec4<f32>(color, alpha);
}
