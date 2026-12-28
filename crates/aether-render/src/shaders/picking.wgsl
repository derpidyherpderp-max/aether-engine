// Flat u32 entity ID shader targeting an R32Uint picking buffer (0 = empty background).
// Supports GPU skeletal skinning matching shadow.wgsl, pbr.wgsl, and gbuffer.wgsl.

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
    mat_params: vec4<f32>,
    pick_info: vec4<u32>,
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
var<uniform> bones: BonePalette;

struct PickingVsIn {
    @location(0) position: vec3<f32>,
    @location(5) joints: vec4<u32>,
    @location(6) weights: vec4<f32>,
};

struct PickingVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) entity_id: u32,
};

@vertex
fn vs_main(in: PickingVsIn) -> PickingVsOut {
    var local_pos = in.position;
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
    }
    var out: PickingVsOut;
    let world_pos = obj.model * vec4<f32>(local_pos, 1.0);
    out.clip_pos = camera.view_proj * world_pos;
    out.entity_id = obj.pick_info.x;
    return out;
}

@fragment
fn fs_main(in: PickingVsOut) -> @location(0) u32 {
    return in.entity_id;
}
