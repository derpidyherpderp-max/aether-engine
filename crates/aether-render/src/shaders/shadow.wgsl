// Depth-only Cascaded Shadow Map (CSM) pass shader with GPU skeletal skinning.

struct ShadowCascadeUniform {
    light_view_proj: mat4x4<f32>,
    _pad0: array<vec4<f32>, 12>,
};

struct ObjectUniform {
    model: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
    base_color: vec4<f32>,
    emissive_strength: vec4<f32>,
    mat_params: vec4<f32>,
    pick_info: vec4<u32>,   // z = is_skinned (1u when GPU skeletal skinning active)
    _pad0: vec4<f32>,
    _pad1: vec4<f32>,
    _pad2: vec4<f32>,
    _pad3: vec4<f32>,
};

struct BonePalette {
    matrices: array<mat4x4<f32>, 64>,
};

@group(0) @binding(0)
var<uniform> cascade: ShadowCascadeUniform;

@group(1) @binding(0)
var<uniform> obj: ObjectUniform;

@group(2) @binding(0)
var<uniform> bones: BonePalette;

struct ShadowVsIn {
    @location(0) position: vec3<f32>,
    @location(5) joints: vec4<u32>,
    @location(6) weights: vec4<f32>,
};

@vertex
fn vs_main(in: ShadowVsIn) -> @builtin(position) vec4<f32> {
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
    let world_pos = obj.model * vec4<f32>(local_pos, 1.0);
    return cascade.light_view_proj * world_pos;
}
