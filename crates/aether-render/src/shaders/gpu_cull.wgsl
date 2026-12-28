// GPU frustum, normal-cone backface, and Hi-Z occlusion culling compute shader for meshlets.
// Emits core WebGPU DrawIndexedIndirectArgs (first_instance = 0, no MULTI_DRAW_INDIRECT required).

struct CullParams {
    model: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    camera_pos_hiz: vec4<f32>, // xyz = camera_pos, w = enable_hiz (1.0 or 0.0)
    counts: vec4<u32>,         // x = meshlet_start, y = meshlet_count, z = indirect_offset, w = cull_enabled
    hiz_info: vec4<f32>,       // x = hiz_w, y = hiz_h, z = hiz_mips, w = 0
};

struct GpuMeshlet {
    vertex_offset: u32,
    triangle_offset: u32,
    vertex_count: u32,
    triangle_count: u32,
    lod_level: u32,
    cluster_id: u32,
    _pad0: u32,
    _pad1: u32,
};

struct GpuMeshletBounds {
    center_radius: vec4<f32>,
    cone_axis_cutoff: vec4<f32>,
    error_metrics: vec4<f32>,
};

struct DrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

@group(0) @binding(0)
var<uniform> cull: CullParams;
@group(0) @binding(1)
var hiz_tex: texture_2d<f32>;

@group(1) @binding(0)
var<storage, read> meshlets: array<GpuMeshlet>;
@group(1) @binding(1)
var<storage, read> bounds: array<GpuMeshletBounds>;

@group(2) @binding(0)
var<storage, read_write> indirect_args: array<DrawIndexedIndirectArgs>;

fn hiz_occluded(world_center: vec3<f32>, world_radius: f32) -> bool {
    let cam_dist = length(world_center - cull.camera_pos_hiz.xyz);
    if cam_dist <= world_radius * 1.5 {
        return false;
    }

    let c_clip = cull.view_proj * vec4<f32>(world_center, 1.0);
    if c_clip.w <= 1e-4 {
        return false;
    }

    // Build conservative projected NDC bounds using 8 corners of the world-space bounding box.
    var uv_min = vec2<f32>(1.0, 1.0);
    var uv_max = vec2<f32>(0.0, 0.0);
    var min_z = 1.0;

    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let sx = select(-world_radius, world_radius, (i & 1u) != 0u);
        let sy = select(-world_radius, world_radius, (i & 2u) != 0u);
        let sz = select(-world_radius, world_radius, (i & 4u) != 0u);
        let corner_clip = cull.view_proj * vec4<f32>(world_center + vec3<f32>(sx, sy, sz), 1.0);
        if corner_clip.w <= 1e-4 {
            return false;
        }
        let ndc = corner_clip.xyz / corner_clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        uv_min = min(uv_min, uv);
        uv_max = max(uv_max, uv);
        min_z = min(min_z, ndc.z);
    }

    if min_z <= 0.0 || uv_max.x < 0.0 || uv_min.x > 1.0 || uv_max.y < 0.0 || uv_min.y > 1.0 {
        return false;
    }

    uv_min = clamp(uv_min, vec2<f32>(0.0), vec2<f32>(1.0));
    uv_max = clamp(uv_max, vec2<f32>(0.0), vec2<f32>(1.0));

    let hiz_dims = max(cull.hiz_info.xy, vec2<f32>(1.0));
    let span_px = max((uv_max.x - uv_min.x) * hiz_dims.x, (uv_max.y - uv_min.y) * hiz_dims.y);
    let max_mip = max(i32(cull.hiz_info.z) - 1, 0);
    let mip = clamp(i32(ceil(log2(max(span_px, 1.0)))), 0, max_mip);

    let mip_dims = max(vec2<i32>(textureDimensions(hiz_tex, mip)), vec2<i32>(1));
    let max_c = mip_dims - vec2<i32>(1);
    let mip_f = vec2<f32>(mip_dims);

    let c0 = clamp(vec2<i32>(uv_min * mip_f), vec2<i32>(0), max_c);
    let c1 = clamp(vec2<i32>(uv_max * mip_f), vec2<i32>(0), max_c);

    // Conservative max depth over the full covered texel footprint (capped defensively).
    var max_hiz = 0.0;
    let span_x = min(c1.x - c0.x, 7);
    let span_y = min(c1.y - c0.y, 7);
    if c1.x - c0.x > 7 || c1.y - c0.y > 7 {
        return false;
    }
    for (var dy: i32 = 0; dy <= span_y; dy = dy + 1) {
        for (var dx: i32 = 0; dx <= span_x; dx = dx + 1) {
            let z = textureLoad(hiz_tex, vec2<i32>(c0.x + dx, c0.y + dy), mip).r;
            max_hiz = max(max_hiz, z);
        }
    }

    return min_z > max_hiz + 0.0025;
}

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_idx = gid.x;
    if local_idx >= cull.counts.y {
        return;
    }

    let meshlet_idx = cull.counts.x + local_idx;
    let m = meshlets[meshlet_idx];
    let b = bounds[meshlet_idx];

    var visible = true;
    if cull.counts.w != 0u {
        let max_scale = max(
            length(cull.model[0].xyz),
            max(length(cull.model[1].xyz), length(cull.model[2].xyz)),
        );
        let world_center = (cull.model * vec4<f32>(b.center_radius.xyz, 1.0)).xyz;
        let world_radius = max(b.center_radius.w * max_scale, 0.0);

        // 1. Gribb-Hartmann frustum sphere rejection.
        for (var i: u32 = 0u; i < 6u; i = i + 1u) {
            let p = cull.frustum_planes[i];
            if dot(p.xyz, world_center) + p.w < -world_radius {
                visible = false;
                break;
            }
        }

        // 2. Normal-cone backface rejection matching aether_meshlet::select_visible_meshlets.
        if visible && b.cone_axis_cutoff.w < 1.0 {
            let nmat = mat3x3<f32>(
                cull.normal_matrix[0].xyz,
                cull.normal_matrix[1].xyz,
                cull.normal_matrix[2].xyz,
            );
            let axis_raw = nmat * b.cone_axis_cutoff.xyz;
            if dot(axis_raw, axis_raw) > 1e-8 {
                let world_axis = normalize(axis_raw);
                let to_center = world_center - cull.camera_pos_hiz.xyz;
                let dist = length(to_center);
                if dist > world_radius && dot(world_axis, to_center) >= b.cone_axis_cutoff.w * dist + world_radius {
                    visible = false;
                }
            }
        }

        // 3. Hi-Z pyramid occlusion check (uses previous frame max depth).
        // Evaluate outside short-circuit `&&` to keep control flow uniform across SIMD lanes
        // (avoids a Lavapipe/llvmpipe lane-mask bug when lane 0 is already backface-culled).
        let occluded = hiz_occluded(world_center, world_radius);
        if cull.camera_pos_hiz.w > 0.5 && occluded {
            visible = false;
        }
    }

    let out_idx = cull.counts.z + local_idx;
    indirect_args[out_idx] = DrawIndexedIndirectArgs(
        m.triangle_count * 3u,
        select(0u, 1u, visible),
        m.triangle_offset,
        0,
        0u,
    );
}
