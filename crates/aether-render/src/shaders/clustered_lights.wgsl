// Clustered Forward+/Deferred light assignment compute pass.
// Grid: 16 x 9 x 24 = 3,456 view-space frustum clusters, up to 16 light indices per cluster.

const MAX_LIGHTS: u32 = 64u;
const CLUSTER_X: u32 = 16u;
const CLUSTER_Y: u32 = 9u;
const CLUSTER_Z: u32 = 24u;
const MAX_LIGHTS_PER_CLUSTER: u32 = 16u;

struct ClusterParams {
    inv_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    near_far_dims: vec4<f32>, // x = near, y = far, z = CLUSTER_X, w = CLUSTER_Y
    z_info: vec4<f32>,        // x = CLUSTER_Z, y = light_count, z = 0, w = 0
};

struct GpuLight {
    pos_type: vec4<f32>,      // xyz = world pos, w = kind (0=dir, 1=point, 2=spot)
    dir_range: vec4<f32>,     // xyz = light forward, w = range
    color_int: vec4<f32>,
    spot_params: vec4<f32>,
};

struct LightBuffer {
    header: vec4<u32>,
    lights: array<GpuLight, 64>,
};

@group(0) @binding(0)
var<uniform> params: ClusterParams;
@group(0) @binding(1)
var<uniform> lighting: LightBuffer;
@group(0) @binding(2)
var<storage, read_write> cluster_counts: array<u32>;
@group(0) @binding(3)
var<storage, read_write> cluster_indices: array<u32>;

fn unproject_view(ndc: vec3<f32>) -> vec3<f32> {
    let p = params.inv_proj * vec4<f32>(ndc, 1.0);
    return p.xyz / max(abs(p.w), 1e-6);
}

fn intersect_z_plane(p0: vec3<f32>, p1: vec3<f32>, target_z: f32) -> vec3<f32> {
    let dz = p1.z - p0.z;
    let safe_dz = select(dz, -1e-6, abs(dz) < 1e-6);
    let t = clamp((target_z - p0.z) / safe_dz, -1000.0, 1000.0);
    return p0 + (p1 - p0) * t;
}

fn sphere_intersects_aabb(center: vec3<f32>, radius: f32, bmin: vec3<f32>, bmax: vec3<f32>) -> bool {
    let closest = clamp(center, bmin, bmax);
    let delta = center - closest;
    return dot(delta, delta) <= radius * radius;
}

@compute @workgroup_size(4, 4, 4)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= CLUSTER_X || gid.y >= CLUSTER_Y || gid.z >= CLUSTER_Z {
        return;
    }

    let cluster_id = (gid.z * CLUSTER_Y + gid.y) * CLUSTER_X + gid.x;
    let near = max(params.near_far_dims.x, 0.01);
    let far = max(params.near_far_dims.y, near + 0.1);
    let ratio = far / near;

    let z_near = near * pow(ratio, f32(gid.z) / f32(CLUSTER_Z));
    let z_far = near * pow(ratio, f32(gid.z + 1u) / f32(CLUSTER_Z));

    // Match screen pixel-top UV convention: frag_uv.y = 0 is top (ndc.y = +1), frag_uv.y = 1 is bottom (ndc.y = -1).
    let uv0 = vec2<f32>(f32(gid.x) / f32(CLUSTER_X), f32(gid.y) / f32(CLUSTER_Y));
    let uv1 = vec2<f32>(f32(gid.x + 1u) / f32(CLUSTER_X), f32(gid.y + 1u) / f32(CLUSTER_Y));

    let x0 = uv0.x * 2.0 - 1.0;
    let x1 = uv1.x * 2.0 - 1.0;
    let y0 = 1.0 - uv1.y * 2.0;
    let y1 = 1.0 - uv0.y * 2.0;

    let n00 = unproject_view(vec3<f32>(x0, y0, 0.0));
    let n10 = unproject_view(vec3<f32>(x1, y0, 0.0));
    let n01 = unproject_view(vec3<f32>(x0, y1, 0.0));
    let n11 = unproject_view(vec3<f32>(x1, y1, 0.0));

    let f00 = unproject_view(vec3<f32>(x0, y0, 1.0));
    let f10 = unproject_view(vec3<f32>(x1, y0, 1.0));
    let f01 = unproject_view(vec3<f32>(x0, y1, 1.0));
    let f11 = unproject_view(vec3<f32>(x1, y1, 1.0));

    let c0 = intersect_z_plane(n00, f00, -z_near);
    let c1 = intersect_z_plane(n10, f10, -z_near);
    let c2 = intersect_z_plane(n01, f01, -z_near);
    let c3 = intersect_z_plane(n11, f11, -z_near);
    let c4 = intersect_z_plane(n00, f00, -z_far);
    let c5 = intersect_z_plane(n10, f10, -z_far);
    let c6 = intersect_z_plane(n01, f01, -z_far);
    let c7 = intersect_z_plane(n11, f11, -z_far);

    let bmin = min(min(min(c0, c1), min(c2, c3)), min(min(c4, c5), min(c6, c7)));
    let bmax = max(max(max(c0, c1), max(c2, c3)), max(max(c4, c5), max(c6, c7)));

    let total_lights = min(lighting.header.x, MAX_LIGHTS);
    let base_offset = cluster_id * MAX_LIGHTS_PER_CLUSTER;
    var count = 0u;

    for (var i: u32 = 0u; i < total_lights; i = i + 1u) {
        if count >= MAX_LIGHTS_PER_CLUSTER {
            break;
        }
        let light = lighting.lights[i];
        let kind = u32(light.pos_type.w + 0.5);
        var affects = false;
        if kind == 0u {
            affects = true;
        } else {
            let light_view = (params.view * vec4<f32>(light.pos_type.xyz, 1.0)).xyz;
            let radius = max(light.dir_range.w, 0.01);
            affects = sphere_intersects_aabb(light_view, radius, bmin, bmax);
        }
        if affects {
            cluster_indices[base_offset + count] = i;
            count = count + 1u;
        }
    }

    cluster_counts[cluster_id] = count;
}
