// 5-mip R32Float Hi-Z max-depth pyramid compute shader.
// Uses non-filterable textureLoad reads and texture_storage_2d<r32float, write> stores (core WebGPU).

struct HiZParams {
    info: vec4<u32>, // x = dst_w, y = dst_h, z = src_w, w = src_h
    flags: vec4<u32>, // x = clear_to_far (1u clears pyramid to 1.0)
};

@group(0) @binding(0)
var<uniform> params: HiZParams;
@group(0) @binding(1)
var depth_tex: texture_depth_2d;
@group(0) @binding(2)
var src_mip: texture_2d<f32>;
@group(0) @binding(3)
var dst_mip: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn cs_from_depth(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.info.x || gid.y >= params.info.y {
        return;
    }

    if params.flags.x == 1u {
        textureStore(dst_mip, vec2<i32>(gid.xy), vec4<f32>(1.0, 0.0, 0.0, 0.0));
        return;
    }

    let src_dims = vec2<i32>(textureDimensions(depth_tex));
    let max_c = max(src_dims - vec2<i32>(1), vec2<i32>(0));
    let dst_dims = max(vec2<f32>(f32(params.info.x), f32(params.info.y)), vec2<f32>(1.0));
    let src_dims_f = vec2<f32>(max(src_dims, vec2<i32>(1)));

    let uv0 = vec2<f32>(gid.xy) / dst_dims;
    let uv1 = vec2<f32>(gid.xy + vec2<u32>(1u)) / dst_dims;
    let c0 = clamp(vec2<i32>(uv0 * src_dims_f), vec2<i32>(0), max_c);
    let c1 = clamp(vec2<i32>(uv1 * src_dims_f), vec2<i32>(0), max_c);

    let d00 = textureLoad(depth_tex, vec2<i32>(c0.x, c0.y), 0);
    let d10 = textureLoad(depth_tex, vec2<i32>(c1.x, c0.y), 0);
    let d01 = textureLoad(depth_tex, vec2<i32>(c0.x, c1.y), 0);
    let d11 = textureLoad(depth_tex, vec2<i32>(c1.x, c1.y), 0);
    let max_d = max(max(d00, d10), max(d01, d11));

    textureStore(dst_mip, vec2<i32>(gid.xy), vec4<f32>(max_d, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn cs_downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.info.x || gid.y >= params.info.y {
        return;
    }

    let max_c = max(vec2<i32>(i32(params.info.z) - 1, i32(params.info.w) - 1), vec2<i32>(0));
    let base = vec2<i32>(gid.xy) * 2;
    let odd_x = (gid.x + 1u == params.info.x) && ((params.info.z & 1u) != 0u);
    let odd_y = (gid.y + 1u == params.info.y) && ((params.info.w & 1u) != 0u);

    let d00 = textureLoad(src_mip, clamp(base + vec2<i32>(0, 0), vec2<i32>(0), max_c), 0).r;
    let d10 = textureLoad(src_mip, clamp(base + vec2<i32>(1, 0), vec2<i32>(0), max_c), 0).r;
    let d01 = textureLoad(src_mip, clamp(base + vec2<i32>(0, 1), vec2<i32>(0), max_c), 0).r;
    let d11 = textureLoad(src_mip, clamp(base + vec2<i32>(1, 1), vec2<i32>(0), max_c), 0).r;
    var max_d = max(max(d00, d10), max(d01, d11));

    if odd_x {
        let d20 = textureLoad(src_mip, clamp(base + vec2<i32>(2, 0), vec2<i32>(0), max_c), 0).r;
        let d21 = textureLoad(src_mip, clamp(base + vec2<i32>(2, 1), vec2<i32>(0), max_c), 0).r;
        max_d = max(max_d, max(d20, d21));
    }
    if odd_y {
        let d02 = textureLoad(src_mip, clamp(base + vec2<i32>(0, 2), vec2<i32>(0), max_c), 0).r;
        let d12 = textureLoad(src_mip, clamp(base + vec2<i32>(1, 2), vec2<i32>(0), max_c), 0).r;
        max_d = max(max_d, max(d02, d12));
    }
    if odd_x && odd_y {
        let d22 = textureLoad(src_mip, clamp(base + vec2<i32>(2, 2), vec2<i32>(0), max_c), 0).r;
        max_d = max(max_d, d22);
    }

    textureStore(dst_mip, vec2<i32>(gid.xy), vec4<f32>(max_d, 0.0, 0.0, 0.0));
}
