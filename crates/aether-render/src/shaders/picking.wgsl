// Flat u32 entity ID shader targeting an R32Uint picking buffer (0 = empty background).

struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    params: vec4<f32>,
    clear_color: vec4<f32>,
    sun_dir: vec4<f32>,
};

struct ObjectUniform {
    model: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
    base_color: vec4<f32>,
    emissive_strength: vec4<f32>,
    mat_params: vec4<f32>,
    pick_info: vec4<u32>,   // x = entity_slot + 1
    _pad0: vec4<f32>,
    _pad1: vec4<f32>,
    _pad2: vec4<f32>,
    _pad3: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

@group(1) @binding(0)
var<uniform> obj: ObjectUniform;

struct PickingVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) entity_id: u32,
};

@vertex
fn vs_main(@location(0) position: vec3<f32>) -> PickingVsOut {
    var out: PickingVsOut;
    let world_pos = obj.model * vec4<f32>(position, 1.0);
    out.clip_pos = camera.view_proj * world_pos;
    out.entity_id = obj.pick_info.x;
    return out;
}

@fragment
fn fs_main(in: PickingVsOut) -> @location(0) u32 {
    return in.entity_id;
}
