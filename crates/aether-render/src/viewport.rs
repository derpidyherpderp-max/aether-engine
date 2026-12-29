//! Offscreen PBR 3D, 2D sprite/tilemap/light2d, CSM shadow, IBL, GPU skinning,
//! dynamic MaterialGraph, SSAO, multi-pass Bloom, ACES tonemap, and picking renderer.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;
use std::path::Path;
use std::sync::{mpsc, Arc};

use aether_animation::MAX_JOINTS;
use aether_core::GpuPassTiming;
use aether_assets::{
    create_capsule, create_cube, create_cylinder, create_plane, create_quad, create_torus,
    create_uv_sphere, white_1x1, AssetServer, MeshData, RiggedModelData, SkinVertexData,
    TextureData, Vertex3D, BUILTIN_RIGGED_BIPED,
};
use aether_fx::{init_particles_cpu, step_particles_cpu, FxBlendMode, FxSystemAsset, GpuEmitterParams};
use aether_material::{compile_material_graph, MaterialGraph};
use aether_meshlet::{
    build_meshlet_mesh, extract_frustum_planes, select_lod_level, select_visible_meshlets,
    MeshletBuildConfig,
};
use aether_scene::{
    Active, GlobalTransform, Light2D, Light2DKind, LightComponent, LightKind, MeshRenderer,
    MeshSource, ParticleEmitterComponent, PrimitiveKind, ResolvedPostProcess, Scene, SkinnedMesh,
    Sprite2D, Tilemap2D,
};
use aether_terrain::{build_foliage_species_mesh, FoliageKind, GpuFoliageInstance};
use aether_ui::{generate_bitmap_font_atlas, GpuUiQuad, UiDrawList};
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3, Vec4};
use wgpu::util::DeviceExt;

use crate::camera::ViewportCamera;
use crate::context::GpuContext;
use crate::error::RenderError;
use crate::gpu_profiler::GpuTimestampProfiler;
use crate::graph::{AliasingPlan, RenderGraph};
use crate::ibl::IblEnvironment;
use crate::m3_gpu::{
    count_active_light_clusters, create_compute_pipeline, create_gbuffer_pipeline,
    create_hiz_dispatch_params, create_hiz_pyramid, create_meshlet_forward_pipeline,
    create_particle_pipeline, ClusterParamsUniform, CullParamsUniform, GpuMeshletMesh,
    GpuParticleEmitter, GpuSdfProxy, HiZPyramid, SdfProxyBuffer, CULL_PARAMS_STRIDE, HIZ_MIPS,
    HIZ_PARAMS_STRIDE, INDIRECT_ARGS_STRIDE, MAX_LIGHTS, MAX_LIGHTS_PER_CLUSTER, MAX_SDF_PROXIES,
    TOTAL_CLUSTERS,
};
use crate::shaders::{
    splice_material_graph_wgsl, validate_wgsl, BLOOM_BLUR_WGSL, BLOOM_EXTRACT_WGSL,
    CLUSTERED_LIGHTS_WGSL, DEFERRED_LIGHTING_WGSL, FOLIAGE_WGSL, GBUFFER_WGSL, GPU_CULL_WGSL,
    GRID_WGSL, HIZ_BUILD_WGSL, MESHLET_WGSL, PARTICLES_RENDER_WGSL, PARTICLES_SIM_WGSL, PBR_WGSL,
    PICKING_WGSL, SHADOW_WGSL, SKY_WGSL, SPRITE2D_WGSL, SSAO_WGSL, SSGI_SDFGI_WGSL, TONEMAP_WGSL,
    UI_WGSL, VOLUMETRIC_FOG_WGSL,
};

/// Render target format exposed by [`ViewportRenderer`] (`Rgba8UnormSrgb`).
pub const OUTPUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// Internal linear HDR render target format feeding bloom + ACES tonemap passes.
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Internal depth buffer format for 3D geometry, SSAO reconstruction, and shadow cascades.
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Screen-space ambient occlusion target format.
const SSAO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
/// Deferred G-Buffer MRT formats: 4 + 8 + 8 = 20 bytes/sample (<= 32 B WebGPU limit).
const GBUFFER_ALBEDO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const GBUFFER_NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const GBUFFER_EMISSIVE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Picking buffer format storing `entity_slot + 1` (`0` = background).
const PICKING_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;

/// Number of directional light shadow cascades (CSM).
pub const SHADOW_CASCADES: u32 = 3;
/// Resolution per layer of the directional light cascaded shadow map array (square).
pub const SHADOW_MAP_SIZE: u32 = 1024;
/// Maximum number of active 2D lights uploaded to the sprite/tilemap shader per frame.
const MAX_LIGHTS_2D: usize = 16;
/// Maximum number of skeletal joints per bone palette (`aether_animation::MAX_JOINTS`).
const MAX_BONES: usize = MAX_JOINTS;
/// Dynamic uniform stride for per-object draw data (aligned to WebGPU minimum of 256 bytes).
const OBJECT_STRIDE: u64 = 256;
/// Dynamic uniform stride for per-cascade shadow projection matrices.
const SHADOW_CASCADE_STRIDE: u64 = 256;
/// Dynamic uniform stride for separable bloom blur direction parameters.
const BLUR_PARAM_STRIDE: u64 = 256;
/// Dynamic uniform stride for a 64-bone `mat4x4<f32>` palette (4096 bytes).
const BONE_PALETTE_STRIDE: u64 = (MAX_BONES * std::mem::size_of::<[[f32; 4]; 4]>()) as u64;

/// Rendering pipeline path selector for 3D geometry.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum RenderPath {
    #[default]
    ForwardPlus,
    Deferred,
}

/// Shading mode selector for 3D viewport rendering.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ShadingMode {
    #[default]
    Lit,
    Wireframe,
    Unlit,
    Normals,
    Meshlets,
    GlobalIllumination,
}

impl ShadingMode {
    /// Returns the numeric discriminant matching WGSL `shading_mode` values (`0..=5`).
    pub fn as_u32(self) -> u32 {
        match self {
            Self::Lit => 0,
            Self::Wireframe => 1,
            Self::Unlit => 2,
            Self::Normals => 3,
            Self::Meshlets => 4,
            Self::GlobalIllumination => 5,
        }
    }
}

/// Per-frame viewport rendering configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderOptions {
    pub show_grid: bool,
    pub shading_mode: ShadingMode,
    pub selected_entity: Option<hecs::Entity>,
    pub mode_2d: bool,
    pub clear_color: Option<[f32; 4]>,
    pub enable_csm: bool,
    pub enable_ibl: bool,
    pub enable_ssao: bool,
    pub enable_bloom: bool,
    pub bloom_intensity: f32,
    pub ssao_strength: f32,
    pub elapsed_time: f32,
    pub debug_cascades: bool,
    pub render_path: RenderPath,
    pub enable_gi: bool,
    pub gi_intensity: f32,
    pub enable_volumetric_fog: bool,
    pub enable_particles: bool,
    pub enable_gpu_culling: bool,
    pub post_process: ResolvedPostProcess,
    pub delta_time: f32,
    pub show_navmesh: bool,
    pub show_ui_overlay: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            show_grid: true,
            shading_mode: ShadingMode::Lit,
            selected_entity: None,
            mode_2d: false,
            clear_color: None,
            enable_csm: true,
            enable_ibl: true,
            enable_ssao: true,
            enable_bloom: true,
            bloom_intensity: 0.38,
            ssao_strength: 0.55,
            elapsed_time: 0.0,
            debug_cascades: false,
            render_path: RenderPath::ForwardPlus,
            enable_gi: true,
            gi_intensity: 0.45,
            enable_volumetric_fog: true,
            enable_particles: true,
            enable_gpu_culling: true,
            post_process: ResolvedPostProcess::default(),
            delta_time: 1.0 / 60.0,
            show_navmesh: false,
            show_ui_overlay: true,
        }
    }
}

/// Per-frame telemetry returned by [`ViewportRenderer::render_scene`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct RenderStats {
    pub draw_calls: u32,
    pub triangles: u32,
    pub sprites: u32,
    pub tilemap_tiles: u32,
    pub gpu_meshes: u32,
    pub lights: u32,
    pub lights_2d: u32,
    pub skinned_meshes: u32,
    pub custom_material_pipelines: u32,
    pub meshlets_total: u32,
    pub meshlets_visible: u32,
    pub gpu_culled_instances: u32,
    pub active_particles: u32,
    pub active_light_clusters: u32,
    pub logical_transient_resources: u32,
    pub aliased_transient_slots: u32,
    pub foliage_instances: u32,
    pub dynamic_meshes: u32,
    pub ui_quads: u32,
    pub gpu_frame_us: u32,
    pub gpu_passes_timed: u32,
    pub gpu_hardware_timestamps: bool,
}

impl RenderStats {
    /// Returns the last completed GPU frame duration in milliseconds.
    pub fn gpu_frame_ms(self) -> f32 {
        self.gpu_frame_us as f32 / 1000.0
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    cascade_view_proj: [[[f32; 4]; 4]; SHADOW_CASCADES as usize],
    cascade_splits: [f32; 4],
    camera_pos: [f32; 4],
    params: [f32; 4],
    clear_color: [f32; 4],
    sun_dir: [f32; 4],
    features: [f32; 4],
    post_params: [f32; 4],
    m3_features: [f32; 4],
    fog_color_density: [f32; 4],
    fog_params: [f32; 4],
    grade_params: [f32; 4],
    viewport_info: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ShadowCascadeUniform {
    light_view_proj: [[f32; 4]; 4],
    _pad: [[f32; 4]; 12],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BloomBlurUniform {
    direction: [f32; 4],
    _pad: [[f32; 4]; 15],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuLight {
    pos_type: [f32; 4],
    dir_range: [f32; 4],
    color_int: [f32; 4],
    spot_params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LightUniform {
    header: [u32; 4],
    lights: [GpuLight; MAX_LIGHTS],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuLight2D {
    pos_kind: [f32; 4],
    color_int: [f32; 4],
    params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Light2DBuffer {
    header: [u32; 4],
    lights: [GpuLight2D; MAX_LIGHTS_2D],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ObjectUniform {
    model: [[f32; 4]; 4],
    normal_matrix: [[f32; 4]; 4],
    base_color: [f32; 4],
    emissive_strength: [f32; 4],
    mat_params: [f32; 4],
    pick_info: [u32; 4],
    _pad: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BonePaletteUniform {
    matrices: [[[f32; 4]; 4]; MAX_BONES],
}

impl Default for BonePaletteUniform {
    fn default() -> Self {
        Self {
            matrices: [Mat4::IDENTITY.to_cols_array_2d(); MAX_BONES],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SpriteInstance {
    model_col0: [f32; 4],
    model_col1: [f32; 4],
    model_col2: [f32; 4],
    model_col3: [f32; 4],
    color: [f32; 4],
    uv_rect: [f32; 4],
    size_pivot: [f32; 4],
    flags: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<Vertex3D>() == 64);
    assert!(std::mem::size_of::<SkinVertexData>() == 32);
    assert!(std::mem::size_of::<CameraUniform>() == 576);
    assert!(std::mem::size_of::<ShadowCascadeUniform>() == SHADOW_CASCADE_STRIDE as usize);
    assert!(std::mem::size_of::<BloomBlurUniform>() == BLUR_PARAM_STRIDE as usize);
    assert!(std::mem::size_of::<GpuLight>() == 64);
    assert!(std::mem::size_of::<LightUniform>() == 4112);
    assert!(std::mem::size_of::<GpuLight2D>() == 48);
    assert!(std::mem::size_of::<Light2DBuffer>() == 784);
    assert!(std::mem::size_of::<ObjectUniform>() == OBJECT_STRIDE as usize);
    assert!(std::mem::size_of::<BonePaletteUniform>() == BONE_PALETTE_STRIDE as usize);
    assert!(std::mem::size_of::<SpriteInstance>() == 128);
};

struct GpuMesh {
    vertex_buffer: wgpu::Buffer,
    skin_buffer: Option<wgpu::Buffer>,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    vertex_count: u32,
}

struct CachedAssetMesh {
    cpu: Arc<MeshData>,
    gpu: GpuMesh,
}

struct CachedDynamicMesh {
    cpu: MeshData,
    gpu: GpuMesh,
}

struct FoliageGpuBatch {
    kind: FoliageKind,
    instance_buffer: wgpu::Buffer,
    capacity: usize,
    instance_count: u32,
}

struct CachedRiggedModel {
    cpu: Arc<RiggedModelData>,
    parts: Vec<(String, GpuMesh)>,
}

struct GpuTexture {
    _texture: wgpu::Texture,
    _view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
}

struct CachedAssetTexture {
    cpu: Arc<TextureData>,
    gpu: GpuTexture,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum MeshKey {
    Primitive(PrimitiveKind),
    Asset(String),
    RiggedPart { path: String, part_index: usize },
}

struct DrawMeshItem {
    entity: hecs::Entity,
    mesh_key: MeshKey,
    model: Mat4,
    normal_matrix: Mat4,
    base_color: [f32; 4],
    emissive: [f32; 3],
    emissive_strength: f32,
    metallic: f32,
    roughness: f32,
    cast_shadows: bool,
    is_selected: bool,
    texture_path: Option<String>,
    material_graph_key: Option<String>,
    bone_slot: u32,
    is_skinned: bool,
    use_meshlets: bool,
    index_count: u32,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

struct MeshletDrawBatch {
    regular_slot: usize,
    mesh_key: MeshKey,
    model: Mat4,
    normal_matrix: Mat4,
    base_color: [f32; 4],
    emissive: [f32; 3],
    emissive_strength: f32,
    metallic: f32,
    roughness: f32,
    is_selected: bool,
    texture_path: Option<String>,
    meshlet_start: u32,
    meshlet_count: u32,
    lod_level: u32,
    indirect_offset: u32,
    object_slot_base: u32,
    cluster_ids: Vec<u32>,
    triangles: u32,
}

struct DrawSpriteItem {
    entity: hecs::Entity,
    model: Mat4,
    picking_model: Mat4,
    color: [f32; 4],
    uv_rect: [f32; 4],
    size: [f32; 2],
    pivot: [f32; 2],
    flip_x: bool,
    flip_y: bool,
    z_order: i32,
    world_z: f32,
    is_selected: bool,
    tile_mask: Option<u8>,
    texture_path: Option<String>,
}

struct SpriteBatch {
    texture_path: Option<String>,
    start: u32,
    count: u32,
}

struct DrawLists {
    meshes: Vec<DrawMeshItem>,
    sprites: Vec<DrawSpriteItem>,
    sprite_count: u32,
    tile_count: u32,
    skinned_entity_count: u32,
    bone_palettes: Vec<BonePaletteUniform>,
    max_unskinned_vertices: u32,
}

/// Offscreen `wgpu` viewport renderer implementing Forward+ & Deferred PBR, Clustered 64 Lights,
/// Virtualized Meshlets + GPU Frustum/Cone/Hi-Z Culling, SSGI + SDFGI, Rayleigh/Mie Atmosphere,
/// CSM Volumetric Fog, Aether FX GPU Compute Particles, Post-Process Volume Grading, CSM Shadows,
/// Procedural Cubemap IBL, Dynamic Shader Graphs, GPU Skeletal Skinning, SSAO, Infinite Grid,
/// Instanced 2D Sprites / Auto-Tiled `Tilemap2D` / `Light2D`, Multi-Pass HDR Bloom, ACES Tonemap,
/// and `R32Uint` Entity Picking.
pub struct ViewportRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    width: u32,
    height: u32,
    supports_polygon_line: bool,

    // Targets
    hdr_texture: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    gbuf_albedo_texture: wgpu::Texture,
    gbuf_albedo_view: wgpu::TextureView,
    gbuf_normal_texture: wgpu::Texture,
    gbuf_normal_view: wgpu::TextureView,
    gbuf_emissive_texture: wgpu::Texture,
    gbuf_emissive_view: wgpu::TextureView,
    ssao_texture: wgpu::Texture,
    ssao_view: wgpu::TextureView,
    ssgi_texture: wgpu::Texture,
    ssgi_view: wgpu::TextureView,
    fog_texture: wgpu::Texture,
    fog_view: wgpu::TextureView,
    bloom_a_texture: wgpu::Texture,
    bloom_a_view: wgpu::TextureView,
    bloom_b_texture: wgpu::Texture,
    bloom_b_view: wgpu::TextureView,
    output_texture: wgpu::Texture,
    output_view: wgpu::TextureView,
    picking_texture: wgpu::Texture,
    picking_view: wgpu::TextureView,
    picking_depth_texture: wgpu::Texture,
    picking_depth_view: wgpu::TextureView,
    _shadow_texture: wgpu::Texture,
    _shadow_array_view: wgpu::TextureView,
    shadow_cascade_views: [wgpu::TextureView; SHADOW_CASCADES as usize],
    hiz: HiZPyramid,

    // Procedural IBL cubemaps
    _ibl: IblEnvironment,

    // Samplers & fallback buffers/textures
    linear_sampler: wgpu::Sampler,
    clamp_sampler: wgpu::Sampler,
    nearest_sampler: wgpu::Sampler,
    shadow_sampler: wgpu::Sampler,
    white_texture: GpuTexture,
    _font_atlas_texture: wgpu::Texture,
    font_atlas_view: wgpu::TextureView,
    fallback_skin_buffer: wgpu::Buffer,
    fallback_skin_capacity: u32,

    // Uniform, storage & instance buffers
    camera_buffer: wgpu::Buffer,
    shadow_cascade_buffer: wgpu::Buffer,
    light_buffer: wgpu::Buffer,
    light2d_buffer: wgpu::Buffer,
    cluster_params_buffer: wgpu::Buffer,
    _cluster_counts_buffer: wgpu::Buffer,
    _cluster_indices_buffer: wgpu::Buffer,
    sdf_proxy_buffer: wgpu::Buffer,
    hiz_params_buffer: wgpu::Buffer,
    cull_params_buffer: wgpu::Buffer,
    cull_params_capacity: usize,
    meshlet_indirect_buffer: wgpu::Buffer,
    meshlet_indirect_capacity: usize,
    bloom_blur_buffer: wgpu::Buffer,
    object_buffer: wgpu::Buffer,
    object_capacity: usize,
    bone_buffer: wgpu::Buffer,
    bone_capacity: usize,
    sprite_buffer: wgpu::Buffer,
    sprite_capacity: usize,
    ui_params_buffer: wgpu::Buffer,
    ui_quad_buffer: wgpu::Buffer,
    ui_quad_capacity: usize,
    ui_quad_count: u32,
    ui_viewport: [f32; 2],

    // Bind group layouts & bind groups
    texture_bgl: wgpu::BindGroupLayout,
    object_bgl: wgpu::BindGroupLayout,
    bone_bgl: wgpu::BindGroupLayout,
    gbuffer_read_bgl: wgpu::BindGroupLayout,
    hiz_from_depth_bgl: wgpu::BindGroupLayout,
    hiz_downsample_bgl: wgpu::BindGroupLayout,
    cull_frame_bgl: wgpu::BindGroupLayout,
    meshlet_data_bgl: wgpu::BindGroupLayout,
    cull_indirect_bgl: wgpu::BindGroupLayout,
    ssao_bgl: wgpu::BindGroupLayout,
    ssgi_bgl: wgpu::BindGroupLayout,
    fog_bgl: wgpu::BindGroupLayout,
    bloom_extract_bgl: wgpu::BindGroupLayout,
    bloom_blur_bgl: wgpu::BindGroupLayout,
    tonemap_bgl: wgpu::BindGroupLayout,
    particles_sim_bgl: wgpu::BindGroupLayout,
    particles_render_bgl: wgpu::BindGroupLayout,
    ui_bgl: wgpu::BindGroupLayout,
    camera_bg: wgpu::BindGroup,
    shadow_cascade_bg: wgpu::BindGroup,
    sprite_frame_bg: wgpu::BindGroup,
    pbr_frame_bg: wgpu::BindGroup,
    cluster_bg: wgpu::BindGroup,
    gbuffer_read_bg: wgpu::BindGroup,
    cull_frame_bg: wgpu::BindGroup,
    cull_indirect_bg: wgpu::BindGroup,
    object_bg: wgpu::BindGroup,
    bone_bg: wgpu::BindGroup,
    ssao_bg: wgpu::BindGroup,
    ssgi_bg: wgpu::BindGroup,
    fog_bg: wgpu::BindGroup,
    bloom_extract_bg: wgpu::BindGroup,
    bloom_h_bg: wgpu::BindGroup,
    bloom_v_bg: wgpu::BindGroup,
    tonemap_bg: wgpu::BindGroup,
    ui_bg: wgpu::BindGroup,

    // Shared pipeline layout for dynamic material graphs
    pbr_pl: wgpu::PipelineLayout,

    // Pipelines
    shadow_pipeline: wgpu::RenderPipeline,
    cluster_lights_pipeline: wgpu::ComputePipeline,
    hiz_from_depth_pipeline: wgpu::ComputePipeline,
    hiz_downsample_pipeline: wgpu::ComputePipeline,
    gpu_cull_pipeline: wgpu::ComputePipeline,
    sky_pipeline: wgpu::RenderPipeline,
    sky_no_depth_pipeline: wgpu::RenderPipeline,
    pbr_lit_pipeline: wgpu::RenderPipeline,
    pbr_wireframe_pipeline: wgpu::RenderPipeline,
    gbuffer_pipeline: wgpu::RenderPipeline,
    gbuffer_wireframe_pipeline: wgpu::RenderPipeline,
    deferred_lighting_pipeline: wgpu::RenderPipeline,
    meshlet_lit_pipeline: wgpu::RenderPipeline,
    meshlet_gbuffer_pipeline: wgpu::RenderPipeline,
    ssao_pipeline: wgpu::RenderPipeline,
    ssgi_pipeline: wgpu::RenderPipeline,
    fog_pipeline: wgpu::RenderPipeline,
    grid_pipeline: wgpu::RenderPipeline,
    sprite_pipeline: wgpu::RenderPipeline,
    sprite_2d_pipeline: wgpu::RenderPipeline,
    particles_sim_pipeline: wgpu::ComputePipeline,
    particles_additive_pipeline: wgpu::RenderPipeline,
    particles_alpha_pipeline: wgpu::RenderPipeline,
    foliage_shadow_pipeline: wgpu::RenderPipeline,
    foliage_lit_pipeline: wgpu::RenderPipeline,
    foliage_gbuffer_pipeline: wgpu::RenderPipeline,
    navmesh_overlay_pipeline: wgpu::RenderPipeline,
    ui_pipeline: wgpu::RenderPipeline,
    bloom_extract_pipeline: wgpu::RenderPipeline,
    bloom_blur_pipeline: wgpu::RenderPipeline,
    tonemap_pipeline: wgpu::RenderPipeline,
    picking_pipeline: wgpu::RenderPipeline,
    picking_double_sided_pipeline: wgpu::RenderPipeline,

    // Resource caches
    primitive_cpu_meshes: HashMap<PrimitiveKind, MeshData>,
    primitive_meshes: HashMap<PrimitiveKind, GpuMesh>,
    asset_meshes: HashMap<String, CachedAssetMesh>,
    dynamic_meshes: HashMap<String, CachedDynamicMesh>,
    navmesh_overlay: Option<GpuMesh>,
    foliage_species_meshes: HashMap<FoliageKind, GpuMesh>,
    foliage_batches: Vec<FoliageGpuBatch>,
    rigged_models: HashMap<String, CachedRiggedModel>,
    meshlet_meshes: HashMap<MeshKey, GpuMeshletMesh>,
    asset_textures: HashMap<String, CachedAssetTexture>,
    material_graph_hashes: HashMap<String, u64>,
    material_graph_pipelines: HashMap<(String, u64), wgpu::RenderPipeline>,
    fx_systems: HashMap<String, FxSystemAsset>,
    particle_emitters: HashMap<u64, GpuParticleEmitter>,
    failed_mesh_paths: HashSet<String>,
    failed_rigged_paths: HashSet<String>,
    failed_texture_paths: HashSet<String>,
    failed_material_graphs: HashSet<String>,
    failed_fx_paths: HashSet<String>,

    // Precomputed transient resource aliasing plans
    forward_aliasing_plan: AliasingPlan,
    deferred_aliasing_plan: AliasingPlan,

    // Hardware timestamp query profiler
    gpu_profiler: GpuTimestampProfiler,
}

impl ViewportRenderer {
    /// Creates a new offscreen viewport renderer sharing `device` and `queue`.
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        width: u32,
        height: u32,
    ) -> Result<Self, RenderError> {
        let width = width.max(1);
        let height = height.max(1);
        let half_w = (width / 2).max(1);
        let half_h = (height / 2).max(1);
        let supports_polygon_line = device.features().contains(wgpu::Features::POLYGON_MODE_LINE);

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("aether linear sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("aether clamp sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("aether shadow sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let (hdr_texture, hdr_view) = create_color_target(
            &device,
            width,
            height,
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether hdr target",
        );
        let (depth_texture, depth_view) = create_depth_target(
            &device,
            width,
            height,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether depth",
        );
        let (gbuf_albedo_texture, gbuf_albedo_view) = create_color_target(
            &device,
            width,
            height,
            GBUFFER_ALBEDO_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether gbuf albedo_metal",
        );
        let (gbuf_normal_texture, gbuf_normal_view) = create_color_target(
            &device,
            width,
            height,
            GBUFFER_NORMAL_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether gbuf normal_rough",
        );
        let (gbuf_emissive_texture, gbuf_emissive_view) = create_color_target(
            &device,
            width,
            height,
            GBUFFER_EMISSIVE_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether gbuf emissive_flags",
        );
        let (ssao_texture, ssao_view) = create_color_target(
            &device,
            half_w,
            half_h,
            SSAO_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether ssao target",
        );
        let (ssgi_texture, ssgi_view) = create_color_target(
            &device,
            half_w,
            half_h,
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether ssgi_sdfgi target",
        );
        let (fog_texture, fog_view) = create_color_target(
            &device,
            half_w,
            half_h,
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether volumetric fog target",
        );
        let (bloom_a_texture, bloom_a_view) = create_color_target(
            &device,
            half_w,
            half_h,
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether bloom a target",
        );
        let (bloom_b_texture, bloom_b_view) = create_color_target(
            &device,
            half_w,
            half_h,
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether bloom b target",
        );
        let (output_texture, output_view) = create_color_target(
            &device,
            width,
            height,
            OUTPUT_FORMAT,
            wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC,
            "aether output target",
        );
        let (picking_texture, picking_view) = create_color_target(
            &device,
            width,
            height,
            PICKING_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            "aether picking target",
        );
        let (picking_depth_texture, picking_depth_view) = create_depth_target(
            &device,
            width,
            height,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
            "aether picking depth",
        );
        let (shadow_texture, shadow_array_view, shadow_cascade_views) = create_shadow_csm_targets(
            &device,
            SHADOW_MAP_SIZE,
            SHADOW_CASCADES,
        );

        let ibl = IblEnvironment::generate(
            &device,
            &queue,
            Vec3::new(0.45, 0.72, 0.52).normalize(),
        );

        // Bind group layouts
        let camera_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether camera bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<CameraUniform>() as u64),
                },
                count: None,
            }],
        });

        let shadow_cascade_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("aether shadow cascade bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(SHADOW_CASCADE_STRIDE),
                    },
                    count: None,
                }],
            });

        let sprite_frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether sprite frame bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<CameraUniform>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<Light2DBuffer>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });

        let pbr_frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether pbr frame bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<CameraUniform>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<LightUniform>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let cluster_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether cluster lights bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<ClusterParamsUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<LightUniform>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let gbuffer_read_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether gbuffer read bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let hiz_from_depth_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("aether hiz from depth bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: NonZeroU64::new(HIZ_PARAMS_STRIDE),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::R32Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });

        let hiz_downsample_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("aether hiz downsample bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: NonZeroU64::new(HIZ_PARAMS_STRIDE),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::R32Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });

        let cull_frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether cull frame bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(CULL_PARAMS_STRIDE),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let meshlet_data_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether meshlet data bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let cull_indirect_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether cull indirect bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let object_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether object bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(OBJECT_STRIDE),
                },
                count: None,
            }],
        });

        let bone_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether bone bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(BONE_PALETTE_STRIDE),
                },
                count: None,
            }],
        });

        let texture_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether texture bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let ssao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether ssao bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<CameraUniform>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let ssgi_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether ssgi_sdfgi bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<CameraUniform>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let fog_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether volumetric fog bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<CameraUniform>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<LightUniform>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let bloom_extract_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("aether bloom extract bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<CameraUniform>() as u64,
                            ),
                        },
                        count: None,
                    },
                ],
            });

        let bloom_blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether bloom blur bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(BLUR_PARAM_STRIDE),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let tonemap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether tonemap bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<CameraUniform>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let particles_sim_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether particles sim bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<GpuEmitterParams>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let particles_render_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("aether particles render bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GpuEmitterParams>() as u64,
                            ),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        // Uniform, storage, bone, blur, and fallback skin buffers
        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether camera uniform"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_cascade_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether shadow cascade uniform"),
            size: SHADOW_CASCADES as u64 * SHADOW_CASCADE_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let light_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether light uniform"),
            size: std::mem::size_of::<LightUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let light2d_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether light2d uniform"),
            size: std::mem::size_of::<Light2DBuffer>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cluster_params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether cluster params uniform"),
            size: std::mem::size_of::<ClusterParamsUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cluster_counts_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether cluster light counts"),
            size: (TOTAL_CLUSTERS * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cluster_indices_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether cluster light indices"),
            size: (TOTAL_CLUSTERS * MAX_LIGHTS_PER_CLUSTER * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sdf_proxy_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether sdfgi proxies"),
            size: std::mem::size_of::<SdfProxyBuffer>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hiz_params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether hiz params uniform"),
            size: HIZ_MIPS as u64 * HIZ_PARAMS_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cull_params_capacity = 64usize;
        let cull_params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether cull params ring"),
            size: cull_params_capacity as u64 * CULL_PARAMS_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let meshlet_indirect_capacity = 512usize;
        let meshlet_indirect_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether meshlet indirect args"),
            size: meshlet_indirect_capacity as u64 * INDIRECT_ARGS_STRIDE,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | if cfg!(test) {
                    wgpu::BufferUsages::COPY_SRC
                } else {
                    wgpu::BufferUsages::empty()
                },
            mapped_at_creation: false,
        });

        let hiz = create_hiz_pyramid(
            &device,
            width,
            height,
            &depth_view,
            &hiz_params_buffer,
            &hiz_from_depth_bgl,
            &hiz_downsample_bgl,
        );

        let blur_params = [
            BloomBlurUniform {
                direction: [1.0, 0.0, 1.5, 0.0],
                _pad: [[0.0; 4]; 15],
            },
            BloomBlurUniform {
                direction: [0.0, 1.0, 1.5, 0.0],
                _pad: [[0.0; 4]; 15],
            },
        ];
        let bloom_blur_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("aether bloom blur uniform"),
            contents: bytemuck::cast_slice(&blur_params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let object_capacity = 512usize;
        let object_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether object uniform ring"),
            size: object_capacity as u64 * OBJECT_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bone_capacity = 16usize;
        let bone_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether bone palette ring"),
            size: bone_capacity as u64 * BONE_PALETTE_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &bone_buffer,
            0,
            bytemuck::bytes_of(&BonePaletteUniform::default()),
        );

        let sprite_capacity = 512usize;
        let sprite_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether sprite instances"),
            size: (sprite_capacity * std::mem::size_of::<SpriteInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let fallback_skin_capacity = 4096u32;
        let fallback_skin_buffer = create_fallback_skin_buffer(&device, fallback_skin_capacity);

        // Bind groups
        let camera_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("aether camera bg"),
            layout: &camera_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        let shadow_cascade_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("aether shadow cascade bg"),
            layout: &shadow_cascade_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &shadow_cascade_buffer,
                    offset: 0,
                    size: NonZeroU64::new(SHADOW_CASCADE_STRIDE),
                }),
            }],
        });

        let sprite_frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("aether sprite frame bg"),
            layout: &sprite_frame_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: light2d_buffer.as_entire_binding(),
                },
            ],
        });

        let pbr_frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("aether pbr frame bg"),
            layout: &pbr_frame_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: light_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&shadow_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&ibl.env_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&ibl.irradiance_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&ibl.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: cluster_counts_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: cluster_indices_buffer.as_entire_binding(),
                },
            ],
        });

        let cluster_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("aether cluster lights bg"),
            layout: &cluster_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cluster_params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: light_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cluster_counts_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cluster_indices_buffer.as_entire_binding(),
                },
            ],
        });

        let gbuffer_read_bg = create_gbuffer_read_bind_group(
            &device,
            &gbuffer_read_bgl,
            &gbuf_albedo_view,
            &gbuf_normal_view,
            &gbuf_emissive_view,
            &depth_view,
        );
        let cull_frame_bg = create_cull_frame_bind_group(
            &device,
            &cull_frame_bgl,
            &cull_params_buffer,
            &hiz.full_view,
        );
        let cull_indirect_bg = create_cull_indirect_bind_group(
            &device,
            &cull_indirect_bgl,
            &meshlet_indirect_buffer,
        );

        let object_bg = create_object_bind_group(&device, &object_bgl, &object_buffer);
        let bone_bg = create_bone_bind_group(&device, &bone_bgl, &bone_buffer);
        let ssao_bg = create_ssao_bind_group(&device, &ssao_bgl, &camera_buffer, &depth_view);
        let ssgi_bg = create_ssgi_bind_group(
            &device,
            &ssgi_bgl,
            &camera_buffer,
            &hdr_view,
            &clamp_sampler,
            &depth_view,
            &sdf_proxy_buffer,
        );
        let fog_bg = create_fog_bind_group(
            &device,
            &fog_bgl,
            &camera_buffer,
            &light_buffer,
            &shadow_array_view,
            &shadow_sampler,
            &depth_view,
        );
        let bloom_extract_bg = create_bloom_extract_bind_group(
            &device,
            &bloom_extract_bgl,
            &hdr_view,
            &clamp_sampler,
            &camera_buffer,
        );
        let bloom_h_bg = create_bloom_blur_bind_group(
            &device,
            &bloom_blur_bgl,
            &bloom_blur_buffer,
            &bloom_a_view,
            &clamp_sampler,
            "aether bloom h bg",
        );
        let bloom_v_bg = create_bloom_blur_bind_group(
            &device,
            &bloom_blur_bgl,
            &bloom_blur_buffer,
            &bloom_b_view,
            &clamp_sampler,
            "aether bloom v bg",
        );
        let tonemap_bg = create_tonemap_bind_group(
            &device,
            &tonemap_bgl,
            &camera_buffer,
            &hdr_view,
            &clamp_sampler,
            &ssao_view,
            &bloom_a_view,
            &ssgi_view,
            &fog_view,
        );

        let white_texture = upload_gpu_texture(
            &device,
            &queue,
            &texture_bgl,
            &linear_sampler,
            &white_1x1(),
            "aether white 1x1",
        );

        // Compile shader modules
        let shadow_shader = create_shader(&device, "shadow.wgsl", SHADOW_WGSL);
        let sky_shader = create_shader(&device, "sky.wgsl", SKY_WGSL);
        let pbr_shader = create_shader(&device, "pbr.wgsl", PBR_WGSL);
        let ssao_shader = create_shader(&device, "ssao.wgsl", SSAO_WGSL);
        let grid_shader = create_shader(&device, "grid.wgsl", GRID_WGSL);
        let sprite_shader = create_shader(&device, "sprite2d.wgsl", SPRITE2D_WGSL);
        let bloom_extract_shader = create_shader(&device, "bloom_extract.wgsl", BLOOM_EXTRACT_WGSL);
        let bloom_blur_shader = create_shader(&device, "bloom_blur.wgsl", BLOOM_BLUR_WGSL);
        let tonemap_shader = create_shader(&device, "tonemap.wgsl", TONEMAP_WGSL);
        let picking_shader = create_shader(&device, "picking.wgsl", PICKING_WGSL);
        let clustered_lights_shader =
            create_shader(&device, "clustered_lights.wgsl", CLUSTERED_LIGHTS_WGSL);
        let gbuffer_shader = create_shader(&device, "gbuffer.wgsl", GBUFFER_WGSL);
        let deferred_lighting_shader =
            create_shader(&device, "deferred_lighting.wgsl", DEFERRED_LIGHTING_WGSL);
        let hiz_build_shader = create_shader(&device, "hiz_build.wgsl", HIZ_BUILD_WGSL);
        let gpu_cull_shader = create_shader(&device, "gpu_cull.wgsl", GPU_CULL_WGSL);
        let meshlet_shader = create_shader(&device, "meshlet.wgsl", MESHLET_WGSL);
        let ssgi_shader = create_shader(&device, "ssgi_sdfgi.wgsl", SSGI_SDFGI_WGSL);
        let fog_shader = create_shader(&device, "volumetric_fog.wgsl", VOLUMETRIC_FOG_WGSL);
        let particles_sim_shader =
            create_shader(&device, "particles_sim.wgsl", PARTICLES_SIM_WGSL);
        let particles_render_shader =
            create_shader(&device, "particles_render.wgsl", PARTICLES_RENDER_WGSL);

        let pos_only_attrs = [wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 0,
            shader_location: 0,
        }];
        let skin_attrs = wgpu::vertex_attr_array![
            5 => Uint32x4,
            6 => Float32x4,
        ];
        let pos_skin_layout = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Vertex3D>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &pos_only_attrs,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<SkinVertexData>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &skin_attrs,
            }),
        ];

        let pbr_attrs = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x4,
            3 => Float32x2,
            4 => Float32x4,
        ];
        let pbr_vertex_layout = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Vertex3D>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &pbr_attrs,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<SkinVertexData>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &skin_attrs,
            }),
        ];

        let sprite_attrs = wgpu::vertex_attr_array![
            0 => Float32x4,
            1 => Float32x4,
            2 => Float32x4,
            3 => Float32x4,
            4 => Float32x4,
            5 => Float32x4,
            6 => Float32x4,
            7 => Float32x4,
        ];
        let sprite_instance_layout = [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SpriteInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &sprite_attrs,
        })];

        // Shadow CSM pipeline
        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether shadow pl"),
            bind_group_layouts: &[
                Some(&shadow_cascade_bgl),
                Some(&object_bgl),
                Some(&bone_bgl),
            ],
            immediate_size: 0,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("aether shadow csm pipeline"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &shadow_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &pos_skin_layout,
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });

        // Sky pipeline
        let sky_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether sky pl"),
            bind_group_layouts: &[Some(&camera_bgl)],
            immediate_size: 0,
        });
        let sky_pipeline = create_fullscreen_pipeline(
            &device,
            &sky_pl,
            &sky_shader,
            HDR_FORMAT,
            Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            None,
            "aether sky pipeline",
        );
        let sky_no_depth_pipeline = create_fullscreen_pipeline(
            &device,
            &sky_pl,
            &sky_shader,
            HDR_FORMAT,
            None,
            None,
            "aether sky no-depth pipeline",
        );

        // PBR pipelines (Lit + Wireframe)
        let pbr_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether pbr pl"),
            bind_group_layouts: &[
                Some(&pbr_frame_bgl),
                Some(&object_bgl),
                Some(&texture_bgl),
                Some(&bone_bgl),
            ],
            immediate_size: 0,
        });
        let pbr_lit_pipeline = create_pbr_pipeline(
            &device,
            &pbr_pl,
            &pbr_shader,
            &pbr_vertex_layout,
            false,
            "aether pbr lit pipeline",
        );
        let pbr_wireframe_pipeline = create_pbr_pipeline(
            &device,
            &pbr_pl,
            &pbr_shader,
            &pbr_vertex_layout,
            supports_polygon_line,
            "aether pbr wireframe pipeline",
        );

        // SSAO pipeline
        let ssao_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether ssao pl"),
            bind_group_layouts: &[Some(&ssao_bgl)],
            immediate_size: 0,
        });
        let ssao_pipeline = create_fullscreen_pipeline(
            &device,
            &ssao_pl,
            &ssao_shader,
            SSAO_FORMAT,
            None,
            None,
            "aether ssao pipeline",
        );

        // Editor grid pipeline
        let grid_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether grid pl"),
            bind_group_layouts: &[Some(&camera_bgl)],
            immediate_size: 0,
        });
        let grid_pipeline = create_fullscreen_pipeline(
            &device,
            &grid_pl,
            &grid_shader,
            HDR_FORMAT,
            Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            Some(wgpu::BlendState::ALPHA_BLENDING),
            "aether grid pipeline",
        );

        // Sprite2D / Tilemap2D pipelines (3D depth-tested & pure 2D z-order)
        let sprite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether sprite pl"),
            bind_group_layouts: &[Some(&sprite_frame_bgl), Some(&texture_bgl)],
            immediate_size: 0,
        });
        let sprite_pipeline = create_sprite_pipeline(
            &device,
            &sprite_pl,
            &sprite_shader,
            &sprite_instance_layout,
            wgpu::CompareFunction::LessEqual,
            "aether sprite3d pipeline",
        );
        let sprite_2d_pipeline = create_sprite_pipeline(
            &device,
            &sprite_pl,
            &sprite_shader,
            &sprite_instance_layout,
            wgpu::CompareFunction::Always,
            "aether sprite2d pipeline",
        );

        // Bloom extract & separable Gaussian blur pipelines
        let bloom_extract_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether bloom extract pl"),
            bind_group_layouts: &[Some(&bloom_extract_bgl)],
            immediate_size: 0,
        });
        let bloom_extract_pipeline = create_fullscreen_pipeline(
            &device,
            &bloom_extract_pl,
            &bloom_extract_shader,
            HDR_FORMAT,
            None,
            None,
            "aether bloom extract pipeline",
        );

        let bloom_blur_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether bloom blur pl"),
            bind_group_layouts: &[Some(&bloom_blur_bgl)],
            immediate_size: 0,
        });
        let bloom_blur_pipeline = create_fullscreen_pipeline(
            &device,
            &bloom_blur_pl,
            &bloom_blur_shader,
            HDR_FORMAT,
            None,
            None,
            "aether bloom blur pipeline",
        );

        // Tonemap pipeline
        let tonemap_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether tonemap pl"),
            bind_group_layouts: &[Some(&tonemap_bgl)],
            immediate_size: 0,
        });
        let tonemap_pipeline = create_fullscreen_pipeline(
            &device,
            &tonemap_pl,
            &tonemap_shader,
            OUTPUT_FORMAT,
            None,
            None,
            "aether tonemap pipeline",
        );

        // Picking pipelines (back-face culled for 3D meshes, double-sided for sprites/tiles)
        let picking_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether picking pl"),
            bind_group_layouts: &[Some(&camera_bgl), Some(&object_bgl), Some(&bone_bgl)],
            immediate_size: 0,
        });
        let picking_pipeline = create_picking_pipeline(
            &device,
            &picking_pl,
            &picking_shader,
            &pos_skin_layout,
            Some(wgpu::Face::Back),
            "aether picking pipeline",
        );
        let picking_double_sided_pipeline = create_picking_pipeline(
            &device,
            &picking_pl,
            &picking_shader,
            &pos_skin_layout,
            None,
            "aether picking double-sided pipeline",
        );

        let meshlet_vertex_layout = [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex3D>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &pbr_attrs,
        })];

        // M3 Compute & Render Pipelines
        let cluster_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether cluster lights pl"),
            bind_group_layouts: &[Some(&cluster_bgl)],
            immediate_size: 0,
        });
        let cluster_lights_pipeline = create_compute_pipeline(
            &device,
            &cluster_pl,
            &clustered_lights_shader,
            "cs_main",
            "aether cluster lights pipeline",
        );

        let hiz_from_depth_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether hiz from depth pl"),
            bind_group_layouts: &[Some(&hiz_from_depth_bgl)],
            immediate_size: 0,
        });
        let hiz_from_depth_pipeline = create_compute_pipeline(
            &device,
            &hiz_from_depth_pl,
            &hiz_build_shader,
            "cs_from_depth",
            "aether hiz from depth pipeline",
        );

        let hiz_downsample_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether hiz downsample pl"),
            bind_group_layouts: &[Some(&hiz_downsample_bgl)],
            immediate_size: 0,
        });
        let hiz_downsample_pipeline = create_compute_pipeline(
            &device,
            &hiz_downsample_pl,
            &hiz_build_shader,
            "cs_downsample",
            "aether hiz downsample pipeline",
        );

        let gpu_cull_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether gpu cull pl"),
            bind_group_layouts: &[
                Some(&cull_frame_bgl),
                Some(&meshlet_data_bgl),
                Some(&cull_indirect_bgl),
            ],
            immediate_size: 0,
        });
        let gpu_cull_pipeline = create_compute_pipeline(
            &device,
            &gpu_cull_pl,
            &gpu_cull_shader,
            "cs_main",
            "aether gpu cull pipeline",
        );

        let gbuffer_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether gbuffer pl"),
            bind_group_layouts: &[
                Some(&camera_bgl),
                Some(&object_bgl),
                Some(&texture_bgl),
                Some(&bone_bgl),
            ],
            immediate_size: 0,
        });
        let gbuffer_pipeline = create_gbuffer_pipeline(
            &device,
            &gbuffer_pl,
            &gbuffer_shader,
            "fs_main",
            &pbr_vertex_layout,
            false,
            "aether gbuffer pipeline",
        );
        let gbuffer_wireframe_pipeline = create_gbuffer_pipeline(
            &device,
            &gbuffer_pl,
            &gbuffer_shader,
            "fs_main",
            &pbr_vertex_layout,
            supports_polygon_line,
            "aether gbuffer wireframe pipeline",
        );

        let deferred_lighting_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether deferred lighting pl"),
            bind_group_layouts: &[Some(&pbr_frame_bgl), Some(&gbuffer_read_bgl)],
            immediate_size: 0,
        });
        let deferred_lighting_pipeline = create_fullscreen_pipeline(
            &device,
            &deferred_lighting_pl,
            &deferred_lighting_shader,
            HDR_FORMAT,
            None,
            None,
            "aether deferred lighting pipeline",
        );

        let meshlet_lit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether meshlet lit pl"),
            bind_group_layouts: &[Some(&pbr_frame_bgl), Some(&object_bgl), Some(&texture_bgl)],
            immediate_size: 0,
        });
        let meshlet_lit_pipeline = create_meshlet_forward_pipeline(
            &device,
            &meshlet_lit_pl,
            &meshlet_shader,
            &meshlet_vertex_layout,
            HDR_FORMAT,
            "aether meshlet lit pipeline",
        );

        let meshlet_gbuffer_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether meshlet gbuffer pl"),
            bind_group_layouts: &[Some(&camera_bgl), Some(&object_bgl), Some(&texture_bgl)],
            immediate_size: 0,
        });
        let meshlet_gbuffer_pipeline = create_gbuffer_pipeline(
            &device,
            &meshlet_gbuffer_pl,
            &meshlet_shader,
            "fs_gbuffer",
            &meshlet_vertex_layout,
            false,
            "aether meshlet gbuffer pipeline",
        );

        let ssgi_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether ssgi_sdfgi pl"),
            bind_group_layouts: &[Some(&ssgi_bgl)],
            immediate_size: 0,
        });
        let ssgi_pipeline = create_fullscreen_pipeline(
            &device,
            &ssgi_pl,
            &ssgi_shader,
            HDR_FORMAT,
            None,
            None,
            "aether ssgi_sdfgi pipeline",
        );

        let fog_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether volumetric fog pl"),
            bind_group_layouts: &[Some(&fog_bgl)],
            immediate_size: 0,
        });
        let fog_pipeline = create_fullscreen_pipeline(
            &device,
            &fog_pl,
            &fog_shader,
            HDR_FORMAT,
            None,
            None,
            "aether volumetric fog pipeline",
        );

        let particles_sim_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether particles sim pl"),
            bind_group_layouts: &[Some(&particles_sim_bgl)],
            immediate_size: 0,
        });
        let particles_sim_pipeline = create_compute_pipeline(
            &device,
            &particles_sim_pl,
            &particles_sim_shader,
            "cs_main",
            "aether particles sim pipeline",
        );

        let particles_render_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether particles render pl"),
            bind_group_layouts: &[Some(&camera_bgl), Some(&particles_render_bgl)],
            immediate_size: 0,
        });
        let particles_additive_pipeline = create_particle_pipeline(
            &device,
            &particles_render_pl,
            &particles_render_shader,
            HDR_FORMAT,
            true,
            "aether particles additive pipeline",
        );
        let particles_alpha_pipeline = create_particle_pipeline(
            &device,
            &particles_render_pl,
            &particles_render_shader,
            HDR_FORMAT,
            false,
            "aether particles alpha pipeline",
        );

        // M4: Bitmap font atlas, Retained UI overlay pipeline, foliage instancing, and NavMesh overlay
        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("aether nearest clamp sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let (font_atlas_texture, font_atlas_view) = upload_font_atlas(&device, &queue);
        let ui_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether ui bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(16),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let ui_params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("aether ui params uniform"),
            contents: bytemuck::cast_slice(&[
                width.max(1) as f32,
                height.max(1) as f32,
                1.0 / width.max(1) as f32,
                1.0 / height.max(1) as f32,
            ]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let ui_quad_capacity = 256usize;
        let ui_quad_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether ui quad storage"),
            size: (ui_quad_capacity * std::mem::size_of::<GpuUiQuad>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ui_bg = create_ui_bind_group(
            &device,
            &ui_bgl,
            &ui_params_buffer,
            &ui_quad_buffer,
            &font_atlas_view,
            &nearest_sampler,
        );

        let foliage_shader = create_shader(&device, "foliage.wgsl", FOLIAGE_WGSL);
        let ui_shader = create_shader(&device, "ui.wgsl", UI_WGSL);

        let foliage_vert_attrs = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x4,
            3 => Float32x2,
            4 => Float32x4,
        ];
        let foliage_inst_attrs = wgpu::vertex_attr_array![
            5 => Float32x4,
            6 => Float32x4,
            7 => Float32x4,
            8 => Float32x4,
        ];
        let foliage_vertex_layout = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Vertex3D>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &foliage_vert_attrs,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuFoliageInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &foliage_inst_attrs,
            }),
        ];
        let foliage_pos_attrs = [wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 0,
            shader_location: 0,
        }];
        let foliage_shadow_layout = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Vertex3D>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &foliage_pos_attrs,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuFoliageInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &foliage_inst_attrs,
            }),
        ];
        let navmesh_vertex_layout = [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex3D>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &foliage_vert_attrs,
        })];

        let foliage_shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether foliage shadow pl"),
            bind_group_layouts: &[Some(&camera_bgl), Some(&shadow_cascade_bgl)],
            immediate_size: 0,
        });
        let foliage_shadow_pipeline = create_foliage_shadow_pipeline(
            &device,
            &foliage_shadow_pl,
            &foliage_shader,
            &foliage_shadow_layout,
        );
        let foliage_lit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether foliage lit pl"),
            bind_group_layouts: &[Some(&pbr_frame_bgl)],
            immediate_size: 0,
        });
        let foliage_lit_pipeline = create_foliage_lit_pipeline(
            &device,
            &foliage_lit_pl,
            &foliage_shader,
            &foliage_vertex_layout,
        );
        let foliage_gbuffer_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether foliage gbuffer pl"),
            bind_group_layouts: &[Some(&camera_bgl)],
            immediate_size: 0,
        });
        let foliage_gbuffer_pipeline = create_gbuffer_pipeline(
            &device,
            &foliage_gbuffer_pl,
            &foliage_shader,
            "fs_gbuffer",
            &foliage_vertex_layout,
            false,
            "aether foliage gbuffer pipeline",
        );
        let navmesh_overlay_pipeline = create_navmesh_overlay_pipeline(
            &device,
            &foliage_gbuffer_pl,
            &foliage_shader,
            &navmesh_vertex_layout,
        );
        let ui_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether ui pl"),
            bind_group_layouts: &[Some(&ui_bgl)],
            immediate_size: 0,
        });
        let ui_pipeline = create_ui_pipeline(&device, &ui_pl, &ui_shader);

        // Pre-upload all 7 built-in procedural primitives (keeping CPU copies for lazy meshletization)
        let mut primitive_cpu_meshes = HashMap::new();
        let mut primitive_meshes = HashMap::new();
        for kind in [
            PrimitiveKind::Cube,
            PrimitiveKind::Sphere,
            PrimitiveKind::Plane,
            PrimitiveKind::Cylinder,
            PrimitiveKind::Capsule,
            PrimitiveKind::Torus,
            PrimitiveKind::Quad,
        ] {
            let cpu = build_primitive(kind);
            primitive_meshes.insert(kind, upload_gpu_mesh(&device, &cpu, &format!("{kind:?}")));
            primitive_cpu_meshes.insert(kind, cpu);
        }

        let forward_aliasing_plan = RenderGraph::default_frame_graph()
            .compile_aliasing_plan(&RenderGraph::default_transient_specs())?;
        let deferred_aliasing_plan = RenderGraph::deferred_frame_graph()
            .compile_aliasing_plan(&RenderGraph::deferred_transient_specs())?;
        let gpu_profiler = GpuTimestampProfiler::new(&device);

        Ok(Self {
            device,
            queue,
            width,
            height,
            supports_polygon_line,
            hdr_texture,
            hdr_view,
            depth_texture,
            depth_view,
            gbuf_albedo_texture,
            gbuf_albedo_view,
            gbuf_normal_texture,
            gbuf_normal_view,
            gbuf_emissive_texture,
            gbuf_emissive_view,
            ssao_texture,
            ssao_view,
            ssgi_texture,
            ssgi_view,
            fog_texture,
            fog_view,
            bloom_a_texture,
            bloom_a_view,
            bloom_b_texture,
            bloom_b_view,
            output_texture,
            output_view,
            picking_texture,
            picking_view,
            picking_depth_texture,
            picking_depth_view,
            _shadow_texture: shadow_texture,
            _shadow_array_view: shadow_array_view,
            shadow_cascade_views,
            hiz,
            _ibl: ibl,
            linear_sampler,
            clamp_sampler,
            nearest_sampler,
            shadow_sampler,
            white_texture,
            _font_atlas_texture: font_atlas_texture,
            font_atlas_view,
            fallback_skin_buffer,
            fallback_skin_capacity,
            camera_buffer,
            shadow_cascade_buffer,
            light_buffer,
            light2d_buffer,
            cluster_params_buffer,
            _cluster_counts_buffer: cluster_counts_buffer,
            _cluster_indices_buffer: cluster_indices_buffer,
            sdf_proxy_buffer,
            hiz_params_buffer,
            cull_params_buffer,
            cull_params_capacity,
            meshlet_indirect_buffer,
            meshlet_indirect_capacity,
            bloom_blur_buffer,
            object_buffer,
            object_capacity,
            bone_buffer,
            bone_capacity,
            sprite_buffer,
            sprite_capacity,
            ui_params_buffer,
            ui_quad_buffer,
            ui_quad_capacity,
            ui_quad_count: 0,
            ui_viewport: [width as f32, height as f32],
            texture_bgl,
            object_bgl,
            bone_bgl,
            gbuffer_read_bgl,
            hiz_from_depth_bgl,
            hiz_downsample_bgl,
            cull_frame_bgl,
            meshlet_data_bgl,
            cull_indirect_bgl,
            ssao_bgl,
            ssgi_bgl,
            fog_bgl,
            bloom_extract_bgl,
            bloom_blur_bgl,
            tonemap_bgl,
            particles_sim_bgl,
            particles_render_bgl,
            ui_bgl,
            camera_bg,
            shadow_cascade_bg,
            sprite_frame_bg,
            pbr_frame_bg,
            cluster_bg,
            gbuffer_read_bg,
            cull_frame_bg,
            cull_indirect_bg,
            object_bg,
            bone_bg,
            ssao_bg,
            ssgi_bg,
            fog_bg,
            bloom_extract_bg,
            bloom_h_bg,
            bloom_v_bg,
            tonemap_bg,
            ui_bg,
            pbr_pl,
            shadow_pipeline,
            cluster_lights_pipeline,
            hiz_from_depth_pipeline,
            hiz_downsample_pipeline,
            gpu_cull_pipeline,
            sky_pipeline,
            sky_no_depth_pipeline,
            pbr_lit_pipeline,
            pbr_wireframe_pipeline,
            gbuffer_pipeline,
            gbuffer_wireframe_pipeline,
            deferred_lighting_pipeline,
            meshlet_lit_pipeline,
            meshlet_gbuffer_pipeline,
            ssao_pipeline,
            ssgi_pipeline,
            fog_pipeline,
            grid_pipeline,
            sprite_pipeline,
            sprite_2d_pipeline,
            particles_sim_pipeline,
            particles_additive_pipeline,
            particles_alpha_pipeline,
            foliage_shadow_pipeline,
            foliage_lit_pipeline,
            foliage_gbuffer_pipeline,
            navmesh_overlay_pipeline,
            ui_pipeline,
            bloom_extract_pipeline,
            bloom_blur_pipeline,
            tonemap_pipeline,
            picking_pipeline,
            picking_double_sided_pipeline,
            primitive_cpu_meshes,
            primitive_meshes,
            asset_meshes: HashMap::new(),
            dynamic_meshes: HashMap::new(),
            navmesh_overlay: None,
            foliage_species_meshes: HashMap::new(),
            foliage_batches: Vec::new(),
            rigged_models: HashMap::new(),
            meshlet_meshes: HashMap::new(),
            asset_textures: HashMap::new(),
            material_graph_hashes: HashMap::new(),
            material_graph_pipelines: HashMap::new(),
            fx_systems: HashMap::new(),
            particle_emitters: HashMap::new(),
            failed_mesh_paths: HashSet::new(),
            failed_rigged_paths: HashSet::new(),
            failed_texture_paths: HashSet::new(),
            failed_material_graphs: HashSet::new(),
            failed_fx_paths: HashSet::new(),
            forward_aliasing_plan,
            deferred_aliasing_plan,
            gpu_profiler,
        })
    }

    /// Creates a new offscreen viewport renderer from an existing [`GpuContext`].
    pub fn new_headless(ctx: &GpuContext, width: u32, height: u32) -> Result<Self, RenderError> {
        Self::new(Arc::clone(&ctx.device), Arc::clone(&ctx.queue), width, height)
    }

    /// Current viewport target dimensions `(width, height)`.
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Returns the most recently completed per-pass GPU timings (aggregated by pass name).
    pub fn last_gpu_timings(&self) -> &[GpuPassTiming] {
        self.gpu_profiler.last_timings()
    }

    /// Returns `true` when hardware GPU timestamp queries are enabled on this device.
    pub fn supports_gpu_timestamps(&self) -> bool {
        self.gpu_profiler.supports_timestamps()
    }

    /// Blocks until any in-flight GPU timestamp readback completes and updates timings.
    pub fn flush_gpu_timings(&mut self) {
        self.gpu_profiler.flush(&self.device, &self.queue);
    }

    /// Registers an authored [`FxSystemAsset`] under `key` for GPU compute particle simulation.
    pub fn register_fx_system(&mut self, key: &str, asset: &FxSystemAsset) {
        self.fx_systems.insert(key.to_string(), asset.clone());
        self.failed_fx_paths.remove(key);
    }

    /// Uploads or replaces a procedural/sculpted GPU mesh under `key` (e.g. `"dynamic://terrain"`).
    ///
    /// Entities referencing either `key`, `dynamic://<key>`, or the stripped suffix via
    /// `MeshSource::Asset(...)` resolve directly to this GPU mesh without hitting `AssetServer`.
    pub fn register_dynamic_mesh(&mut self, key: &str, mesh: &MeshData) {
        self.meshlet_meshes.remove(&MeshKey::Asset(key.to_string()));
        if let Some(stripped) = key.strip_prefix("dynamic://") {
            self.meshlet_meshes
                .remove(&MeshKey::Asset(stripped.to_string()));
        } else {
            self.meshlet_meshes
                .remove(&MeshKey::Asset(format!("dynamic://{key}")));
        }
        if mesh.vertices.is_empty() || mesh.indices.is_empty() {
            self.dynamic_meshes.remove(key);
            return;
        }
        let gpu = upload_gpu_mesh(&self.device, mesh, key);
        self.dynamic_meshes.insert(
            key.to_string(),
            CachedDynamicMesh {
                cpu: mesh.clone(),
                gpu,
            },
        );
    }

    /// Removes a previously registered dynamic mesh and any cached meshlets associated with `key`.
    pub fn remove_dynamic_mesh(&mut self, key: &str) {
        self.dynamic_meshes.remove(key);
        self.meshlet_meshes.remove(&MeshKey::Asset(key.to_string()));
        if let Some(stripped) = key.strip_prefix("dynamic://") {
            self.dynamic_meshes.remove(stripped);
            self.meshlet_meshes
                .remove(&MeshKey::Asset(stripped.to_string()));
        } else {
            let prefixed = format!("dynamic://{key}");
            self.dynamic_meshes.remove(&prefixed);
            self.meshlet_meshes.remove(&MeshKey::Asset(prefixed));
        }
    }

    /// Sets or clears the optional alpha-blended NavMesh debug overlay mesh.
    pub fn set_navmesh_overlay(&mut self, mesh: Option<&MeshData>) {
        self.navmesh_overlay = mesh
            .filter(|m| !m.vertices.is_empty() && !m.indices.is_empty())
            .map(|m| upload_gpu_mesh(&self.device, m, "navmesh overlay"));
    }

    /// Uploads hardware-instanced procedural foliage batches grouped by [`FoliageKind`].
    ///
    /// Species meshes are generated lazily via [`build_foliage_species_mesh`] and cached.
    pub fn set_foliage_batches(&mut self, batches: &[(FoliageKind, Vec<GpuFoliageInstance>)]) {
        let mut old_batches = std::mem::take(&mut self.foliage_batches);
        let inst_stride = std::mem::size_of::<GpuFoliageInstance>();

        for (kind, instances) in batches {
            if instances.is_empty() {
                continue;
            }
            if !self.foliage_species_meshes.contains_key(kind) {
                let cpu = build_foliage_species_mesh(*kind);
                let gpu = upload_gpu_mesh(&self.device, &cpu, &format!("foliage::{kind:?}"));
                self.foliage_species_meshes.insert(*kind, gpu);
            }

            let reusable_idx = old_batches
                .iter()
                .position(|b| b.capacity >= instances.len());
            let (instance_buffer, capacity) = if let Some(idx) = reusable_idx {
                let reused = old_batches.swap_remove(idx);
                (reused.instance_buffer, reused.capacity)
            } else {
                let cap = instances.len().next_power_of_two().max(16);
                let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("aether foliage instance buffer"),
                    size: (cap * inst_stride) as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                (buf, cap)
            };

            self.queue
                .write_buffer(&instance_buffer, 0, bytemuck::cast_slice(instances));
            self.foliage_batches.push(FoliageGpuBatch {
                kind: *kind,
                instance_buffer,
                capacity,
                instance_count: instances.len() as u32,
            });
        }
    }

    /// Uploads or clears the post-tonemap Retained UI quad draw list.
    pub fn set_ui_draw_list(&mut self, draw_list: Option<&UiDrawList>) {
        let Some(draw_list) = draw_list else {
            self.ui_quad_count = 0;
            return;
        };
        self.ui_viewport = draw_list.viewport;
        if draw_list.quads.is_empty() {
            self.ui_quad_count = 0;
            return;
        }
        self.ensure_ui_quad_capacity(draw_list.quads.len());
        self.queue.write_buffer(
            &self.ui_quad_buffer,
            0,
            bytemuck::cast_slice(&draw_list.quads),
        );
        self.ui_quad_count = draw_list.quads.len() as u32;
    }

    fn ensure_ui_quad_capacity(&mut self, needed: usize) {
        if needed <= self.ui_quad_capacity {
            return;
        }
        let next_cap = needed.next_power_of_two().max(self.ui_quad_capacity * 2);
        self.ui_quad_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether ui quad storage"),
            size: (next_cap * std::mem::size_of::<GpuUiQuad>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.ui_bg = create_ui_bind_group(
            &self.device,
            &self.ui_bgl,
            &self.ui_params_buffer,
            &self.ui_quad_buffer,
            &self.font_atlas_view,
            &self.nearest_sampler,
        );
        self.ui_quad_capacity = next_cap;
    }

    fn encode_foliage_shadow_draws(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        cascade_offset: u32,
        stats: &mut RenderStats,
    ) {
        pass.set_pipeline(&self.foliage_shadow_pipeline);
        pass.set_bind_group(0, &self.camera_bg, &[]);
        pass.set_bind_group(1, &self.shadow_cascade_bg, &[cascade_offset]);
        for batch in &self.foliage_batches {
            let Some(mesh) = self.foliage_species_meshes.get(&batch.kind) else {
                continue;
            };
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_vertex_buffer(1, batch.instance_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..batch.instance_count);
            stats.draw_calls += 1;
        }
    }

    fn encode_foliage_draws(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        gbuffer: bool,
        stats: &mut RenderStats,
    ) {
        if gbuffer {
            pass.set_pipeline(&self.foliage_gbuffer_pipeline);
            pass.set_bind_group(0, &self.camera_bg, &[]);
        } else {
            pass.set_pipeline(&self.foliage_lit_pipeline);
            pass.set_bind_group(0, &self.pbr_frame_bg, &[]);
        }
        for batch in &self.foliage_batches {
            let Some(mesh) = self.foliage_species_meshes.get(&batch.kind) else {
                continue;
            };
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_vertex_buffer(1, batch.instance_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..batch.instance_count);
            stats.draw_calls += 1;
            stats.triangles += (mesh.index_count / 3) * batch.instance_count;
        }
    }

    fn encode_navmesh_overlay(&self, pass: &mut wgpu::RenderPass<'_>, stats: &mut RenderStats) {
        let Some(nav) = &self.navmesh_overlay else {
            return;
        };
        pass.set_pipeline(&self.navmesh_overlay_pipeline);
        pass.set_bind_group(0, &self.camera_bg, &[]);
        pass.set_vertex_buffer(0, nav.vertex_buffer.slice(..));
        pass.set_index_buffer(nav.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..nav.index_count, 0, 0..1);
        stats.draw_calls += 1;
        stats.triangles += nav.index_count / 3;
    }

    /// Compiles, validates with `naga`, and caches a dynamic [`MaterialGraph`] PBR pipeline under `key`.
    ///
    /// Replacing an existing `key` with a graph producing a different `content_hash` replaces the
    /// active cached pipeline cleanly. Entities referencing `key` via `MaterialData::shader_graph`
    /// automatically bind the compiled pipeline during `Lit`/`Unlit`/`Normals` rendering.
    pub fn register_material_graph(
        &mut self,
        key: &str,
        graph: &MaterialGraph,
    ) -> Result<(), RenderError> {
        let compiled = compile_material_graph(graph).map_err(|errs| {
            let msg = errs
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ");
            RenderError::ShaderValidation {
                name: key.to_string(),
                message: msg,
            }
        })?;

        if self.material_graph_hashes.get(key) == Some(&compiled.content_hash)
            && self
                .material_graph_pipelines
                .contains_key(&(key.to_string(), compiled.content_hash))
        {
            self.failed_material_graphs.remove(key);
            return Ok(());
        }

        let spliced_wgsl = splice_material_graph_wgsl(&compiled.wgsl_eval_block)?;
        validate_wgsl(key, &spliced_wgsl)?;

        let shader = create_shader(&self.device, key, &spliced_wgsl);
        let pbr_attrs = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x4,
            3 => Float32x2,
            4 => Float32x4,
        ];
        let skin_attrs = wgpu::vertex_attr_array![
            5 => Uint32x4,
            6 => Float32x4,
        ];
        let pbr_vertex_layout = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Vertex3D>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &pbr_attrs,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<SkinVertexData>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &skin_attrs,
            }),
        ];

        let pipeline = create_pbr_pipeline(
            &self.device,
            &self.pbr_pl,
            &shader,
            &pbr_vertex_layout,
            false,
            &format!("aether matgraph pipeline: {key}"),
        );

        if let Some(old_hash) = self
            .material_graph_hashes
            .insert(key.to_string(), compiled.content_hash)
        {
            if old_hash != compiled.content_hash {
                self.material_graph_pipelines
                    .remove(&(key.to_string(), old_hash));
            }
        }
        self.material_graph_pipelines
            .insert((key.to_string(), compiled.content_hash), pipeline);
        self.failed_material_graphs.remove(key);
        Ok(())
    }

    /// Reallocates size-dependent offscreen targets when dimensions change.
    pub fn resize(&mut self, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if self.width == width && self.height == height {
            return;
        }
        self.width = width;
        self.height = height;
        let half_w = (width / 2).max(1);
        let half_h = (height / 2).max(1);

        let (hdr_texture, hdr_view) = create_color_target(
            &self.device,
            width,
            height,
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether hdr target",
        );
        let (depth_texture, depth_view) = create_depth_target(
            &self.device,
            width,
            height,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether depth",
        );
        let (gbuf_albedo_texture, gbuf_albedo_view) = create_color_target(
            &self.device,
            width,
            height,
            GBUFFER_ALBEDO_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether gbuf albedo_metal",
        );
        let (gbuf_normal_texture, gbuf_normal_view) = create_color_target(
            &self.device,
            width,
            height,
            GBUFFER_NORMAL_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether gbuf normal_rough",
        );
        let (gbuf_emissive_texture, gbuf_emissive_view) = create_color_target(
            &self.device,
            width,
            height,
            GBUFFER_EMISSIVE_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether gbuf emissive_flags",
        );
        let (ssao_texture, ssao_view) = create_color_target(
            &self.device,
            half_w,
            half_h,
            SSAO_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether ssao target",
        );
        let (ssgi_texture, ssgi_view) = create_color_target(
            &self.device,
            half_w,
            half_h,
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether ssgi_sdfgi target",
        );
        let (fog_texture, fog_view) = create_color_target(
            &self.device,
            half_w,
            half_h,
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether volumetric fog target",
        );
        let (bloom_a_texture, bloom_a_view) = create_color_target(
            &self.device,
            half_w,
            half_h,
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether bloom a target",
        );
        let (bloom_b_texture, bloom_b_view) = create_color_target(
            &self.device,
            half_w,
            half_h,
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether bloom b target",
        );
        let (output_texture, output_view) = create_color_target(
            &self.device,
            width,
            height,
            OUTPUT_FORMAT,
            wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC,
            "aether output target",
        );
        let (picking_texture, picking_view) = create_color_target(
            &self.device,
            width,
            height,
            PICKING_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            "aether picking target",
        );
        let (picking_depth_texture, picking_depth_view) = create_depth_target(
            &self.device,
            width,
            height,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
            "aether picking depth",
        );
        let hiz = create_hiz_pyramid(
            &self.device,
            width,
            height,
            &depth_view,
            &self.hiz_params_buffer,
            &self.hiz_from_depth_bgl,
            &self.hiz_downsample_bgl,
        );

        self.gbuffer_read_bg = create_gbuffer_read_bind_group(
            &self.device,
            &self.gbuffer_read_bgl,
            &gbuf_albedo_view,
            &gbuf_normal_view,
            &gbuf_emissive_view,
            &depth_view,
        );
        self.cull_frame_bg = create_cull_frame_bind_group(
            &self.device,
            &self.cull_frame_bgl,
            &self.cull_params_buffer,
            &hiz.full_view,
        );
        self.ssao_bg =
            create_ssao_bind_group(&self.device, &self.ssao_bgl, &self.camera_buffer, &depth_view);
        self.ssgi_bg = create_ssgi_bind_group(
            &self.device,
            &self.ssgi_bgl,
            &self.camera_buffer,
            &hdr_view,
            &self.clamp_sampler,
            &depth_view,
            &self.sdf_proxy_buffer,
        );
        self.fog_bg = create_fog_bind_group(
            &self.device,
            &self.fog_bgl,
            &self.camera_buffer,
            &self.light_buffer,
            &self._shadow_array_view,
            &self.shadow_sampler,
            &depth_view,
        );
        self.bloom_extract_bg = create_bloom_extract_bind_group(
            &self.device,
            &self.bloom_extract_bgl,
            &hdr_view,
            &self.clamp_sampler,
            &self.camera_buffer,
        );
        self.bloom_h_bg = create_bloom_blur_bind_group(
            &self.device,
            &self.bloom_blur_bgl,
            &self.bloom_blur_buffer,
            &bloom_a_view,
            &self.clamp_sampler,
            "aether bloom h bg",
        );
        self.bloom_v_bg = create_bloom_blur_bind_group(
            &self.device,
            &self.bloom_blur_bgl,
            &self.bloom_blur_buffer,
            &bloom_b_view,
            &self.clamp_sampler,
            "aether bloom v bg",
        );
        self.tonemap_bg = create_tonemap_bind_group(
            &self.device,
            &self.tonemap_bgl,
            &self.camera_buffer,
            &hdr_view,
            &self.clamp_sampler,
            &ssao_view,
            &bloom_a_view,
            &ssgi_view,
            &fog_view,
        );

        self.hdr_texture = hdr_texture;
        self.hdr_view = hdr_view;
        self.depth_texture = depth_texture;
        self.depth_view = depth_view;
        self.gbuf_albedo_texture = gbuf_albedo_texture;
        self.gbuf_albedo_view = gbuf_albedo_view;
        self.gbuf_normal_texture = gbuf_normal_texture;
        self.gbuf_normal_view = gbuf_normal_view;
        self.gbuf_emissive_texture = gbuf_emissive_texture;
        self.gbuf_emissive_view = gbuf_emissive_view;
        self.ssao_texture = ssao_texture;
        self.ssao_view = ssao_view;
        self.ssgi_texture = ssgi_texture;
        self.ssgi_view = ssgi_view;
        self.fog_texture = fog_texture;
        self.fog_view = fog_view;
        self.bloom_a_texture = bloom_a_texture;
        self.bloom_a_view = bloom_a_view;
        self.bloom_b_texture = bloom_b_texture;
        self.bloom_b_view = bloom_b_view;
        self.output_texture = output_texture;
        self.output_view = output_view;
        self.picking_texture = picking_texture;
        self.picking_view = picking_view;
        self.picking_depth_texture = picking_depth_texture;
        self.picking_depth_view = picking_depth_view;
        self.hiz = hiz;
    }

    /// Texture format of [`Self::output_texture`] (`Rgba8UnormSrgb`).
    pub fn output_format(&self) -> wgpu::TextureFormat {
        OUTPUT_FORMAT
    }

    /// Final tonemapped output texture suitable for `egui-wgpu` display or PNG readback.
    pub fn output_texture(&self) -> &wgpu::Texture {
        &self.output_texture
    }

    /// View over [`Self::output_texture`].
    pub fn output_texture_view(&self) -> &wgpu::TextureView {
        &self.output_view
    }

    /// Executes the full Milestone 3 Forward+ or Deferred frame render graph for `scene`
    /// and returns per-frame telemetry.
    pub fn render_scene(
        &mut self,
        scene: &Scene,
        assets: &mut AssetServer,
        camera: &ViewportCamera,
        opts: &RenderOptions,
    ) -> RenderStats {
        let lists = self.gather_draw_lists(scene, assets, opts);
        let (light_uniform, active_scene_lights, sun_dir, has_shadow) =
            gather_lights(scene, opts.shading_mode);
        let (light2d_uniform, active_lights_2d) = gather_lights_2d(scene);

        let aspect = self.width as f32 / self.height.max(1) as f32;
        let view = camera.view_matrix();
        let proj = camera.proj_matrix(aspect);
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();
        let inv_proj = proj.inverse();
        let frustum_planes = extract_frustum_planes(view_proj);

        let pp_default = ResolvedPostProcess::default();
        let eff_bloom_intensity = if (opts.post_process.bloom_intensity - pp_default.bloom_intensity).abs() > 1e-4 {
            opts.post_process.bloom_intensity.max(0.0)
        } else {
            opts.bloom_intensity.max(0.0)
        };
        let eff_ssao_strength = if (opts.post_process.ssao_strength - pp_default.ssao_strength).abs() > 1e-4 {
            opts.post_process.ssao_strength.clamp(0.0, 2.0)
        } else {
            opts.ssao_strength.clamp(0.0, 2.0)
        };
        let eff_gi_intensity = if !opts.enable_gi {
            0.0
        } else if (opts.post_process.ssgi_intensity - pp_default.ssgi_intensity).abs() > 1e-4 {
            opts.post_process.ssgi_intensity.max(0.0)
        } else {
            opts.gi_intensity.max(0.0)
        };
        let do_csm = !opts.mode_2d && has_shadow && opts.enable_csm;
        let do_ssao = !opts.mode_2d && opts.enable_ssao && eff_ssao_strength > 0.0;
        let do_gi = !opts.mode_2d
            && ((opts.enable_gi && eff_gi_intensity > 0.0)
                || opts.shading_mode == ShadingMode::GlobalIllumination);
        let do_fog = !opts.mode_2d
            && opts.enable_volumetric_fog
            && opts.post_process.fog_enabled
            && opts.post_process.fog_density > 0.0;
        let do_bloom = !opts.mode_2d && opts.enable_bloom && eff_bloom_intensity > 0.0;
        let do_particles = !opts.mode_2d
            && opts.enable_particles
            && matches!(opts.shading_mode, ShadingMode::Lit | ShadingMode::Unlit);

        let (cascade_mats, cascade_splits) = if do_csm {
            compute_csm_matrices(camera, aspect, sun_dir)
        } else {
            ([Mat4::IDENTITY; SHADOW_CASCADES as usize], [10.0, 28.0, 85.0])
        };

        let (has_clear, clear_col) = match opts.clear_color {
            Some(c) => (1.0, c),
            None => (0.0, [0.0, 0.0, 0.0, 1.0]),
        };

        let cam_uniform = CameraUniform {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            cascade_view_proj: cascade_mats.map(|m| m.to_cols_array_2d()),
            cascade_splits: [
                cascade_splits[0],
                cascade_splits[1],
                cascade_splits[2],
                if do_csm { SHADOW_CASCADES as f32 } else { 0.0 },
            ],
            camera_pos: [camera.position.x, camera.position.y, camera.position.z, camera.near],
            params: [
                camera.far,
                aspect,
                if opts.mode_2d { 1.0 } else { 0.0 },
                has_clear,
            ],
            clear_color: clear_col,
            sun_dir: [
                sun_dir.x,
                sun_dir.y,
                sun_dir.z,
                if do_csm { 1.0 } else { 0.0 },
            ],
            features: [
                if opts.enable_ibl { 1.0 } else { 0.0 },
                if do_ssao { 1.0 } else { 0.0 },
                if do_bloom { 1.0 } else { 0.0 },
                opts.elapsed_time,
            ],
            post_params: [
                eff_bloom_intensity,
                eff_ssao_strength.clamp(0.0, 1.0),
                if opts.debug_cascades { 1.0 } else { 0.0 },
                if do_csm { 1.0 } else { 0.0 },
            ],
            m3_features: [
                eff_gi_intensity,
                if do_fog { 1.0 } else { 0.0 },
                opts.post_process.bloom_threshold.max(0.05),
                opts.post_process.exposure.max(0.01),
            ],
            fog_color_density: [
                opts.post_process.fog_color[0],
                opts.post_process.fog_color[1],
                opts.post_process.fog_color[2],
                opts.post_process.fog_density.max(0.0),
            ],
            fog_params: [
                opts.post_process.fog_height_falloff.max(0.01),
                opts.post_process.fog_scattering.clamp(0.0, 1.5),
                opts.post_process.vignette_intensity.clamp(0.0, 1.0),
                opts.post_process.chromatic_aberration.clamp(0.0, 0.05),
            ],
            grade_params: [
                opts.post_process.saturation.max(0.0),
                opts.post_process.contrast.max(0.0),
                opts.post_process.temperature.clamp(-1.0, 1.0),
                opts.post_process.tint.clamp(-1.0, 1.0),
            ],
            viewport_info: [
                self.width as f32,
                self.height as f32,
                opts.shading_mode.as_u32() as f32,
                opts.delta_time.clamp(0.0, 0.25),
            ],
        };
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&cam_uniform));
        self.queue
            .write_buffer(&self.light_buffer, 0, bytemuck::bytes_of(&light_uniform));
        self.queue
            .write_buffer(&self.light2d_buffer, 0, bytemuck::bytes_of(&light2d_uniform));

        // Upload clustered light assignment params.
        let cluster_params = ClusterParamsUniform {
            inv_proj: inv_proj.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            near_far_dims: [
                camera.near.max(0.01),
                camera.far.max(camera.near.max(0.01) + 0.1),
                16.0,
                9.0,
            ],
            z_info: [24.0, light_uniform.header[0] as f32, 0.0, 0.0],
        };
        self.queue.write_buffer(
            &self.cluster_params_buffer,
            0,
            bytemuck::bytes_of(&cluster_params),
        );

        let active_light_clusters = if opts.mode_2d {
            0
        } else {
            let pos_types: Vec<[f32; 4]> = light_uniform.lights
                [..light_uniform.header[0] as usize]
                .iter()
                .map(|l| l.pos_type)
                .collect();
            let dir_ranges: Vec<[f32; 4]> = light_uniform.lights
                [..light_uniform.header[0] as usize]
                .iter()
                .map(|l| l.dir_range)
                .collect();
            count_active_light_clusters(
                light_uniform.header[0] as usize,
                &pos_types,
                &dir_ranges,
                view,
                proj,
                camera.near,
                camera.far,
            )
        };

        // Upload SDF proxy buffer for analytical SDFGI bounce.
        let sdf_buf = build_sdf_proxies(&lists.meshes);
        self.queue
            .write_buffer(&self.sdf_proxy_buffer, 0, bytemuck::bytes_of(&sdf_buf));

        if do_csm {
            for (c_idx, mat) in cascade_mats.iter().enumerate() {
                let cascade_u = ShadowCascadeUniform {
                    light_view_proj: mat.to_cols_array_2d(),
                    _pad: [[0.0; 4]; 12],
                };
                self.queue.write_buffer(
                    &self.shadow_cascade_buffer,
                    c_idx as u64 * SHADOW_CASCADE_STRIDE,
                    bytemuck::bytes_of(&cascade_u),
                );
            }
        }

        // Upload bone palettes (slot 0 is always identity).
        self.ensure_bone_capacity(lists.bone_palettes.len());
        for (slot, palette) in lists.bone_palettes.iter().enumerate() {
            self.queue.write_buffer(
                &self.bone_buffer,
                slot as u64 * BONE_PALETTE_STRIDE,
                bytemuck::bytes_of(palette),
            );
        }

        // Ensure fallback rigid skin buffer covers the largest unskinned mesh vertex count.
        self.ensure_fallback_skin_capacity(lists.max_unskinned_vertices);

        let line_flag = if opts.shading_mode == ShadingMode::Wireframe && self.supports_polygon_line
        {
            1u32
        } else {
            0u32
        };
        let draw_meshes = if opts.mode_2d {
            &[][..]
        } else {
            &lists.meshes[..]
        };

        // Prepare virtualized meshlet batches for meshes requesting `use_meshlets == true`.
        let mut meshlet_batches: Vec<MeshletDrawBatch> = Vec::new();
        let mut meshlet_handled: HashSet<usize> = HashSet::new();
        let mut meshlets_total = 0u32;
        let mut meshlets_visible = 0u32;
        let mut gpu_culled_instances = 0u32;
        let mut total_indirect_args = 0usize;
        let mut total_meshlet_obj_slots = 0usize;

        if !opts.mode_2d {
            let fov_y_rad = camera.fov_y_deg.clamp(1.0, 170.0).to_radians();
            for (slot, item) in draw_meshes.iter().enumerate() {
                if !item.use_meshlets || item.is_skinned || item.material_graph_key.is_some() {
                    continue;
                }
                if !self.ensure_meshlet_mesh(&item.mesh_key) {
                    continue;
                }
                let Some(gm) = self.meshlet_meshes.get(&item.mesh_key) else {
                    continue;
                };
                if gm.cpu.lod_levels.is_empty() {
                    continue;
                }

                let world_pos = item.model.w_axis.truncate();
                let dist = (world_pos - camera.position).length();
                let max_scale = item
                    .model
                    .x_axis
                    .truncate()
                    .length()
                    .max(item.model.y_axis.truncate().length())
                    .max(item.model.z_axis.truncate().length());
                let lod_level = select_lod_level(
                    &gm.cpu,
                    max_scale,
                    dist,
                    fov_y_rad,
                    self.height as f32,
                    1.5,
                );
                let Some(lod_meta) = gm
                    .cpu
                    .lod_levels
                    .iter()
                    .find(|l| l.level == lod_level)
                    .or_else(|| gm.cpu.lod_levels.last())
                else {
                    continue;
                };

                let lod_count = lod_meta.meshlet_range.len() as u32;
                let visible = if opts.enable_gpu_culling {
                    select_visible_meshlets(
                        &gm.cpu,
                        lod_meta.level,
                        &frustum_planes,
                        item.model,
                        camera.position,
                    )
                } else {
                    lod_meta.meshlet_range.clone().collect()
                };

                let vis_count = visible.len() as u32;
                let culled = lod_count.saturating_sub(vis_count);
                meshlets_total += lod_count;
                meshlets_visible += vis_count;
                gpu_culled_instances += culled;

                let cluster_ids: Vec<u32> = gm.cpu.meshlets[lod_meta.meshlet_range.clone()]
                    .iter()
                    .map(|m| m.cluster_id)
                    .collect();

                let indirect_offset = total_indirect_args as u32;
                let object_slot_base = (draw_meshes.len() + total_meshlet_obj_slots) as u32;
                total_indirect_args += lod_count as usize;
                total_meshlet_obj_slots += lod_count as usize;

                meshlet_handled.insert(slot);
                meshlet_batches.push(MeshletDrawBatch {
                    regular_slot: slot,
                    mesh_key: item.mesh_key.clone(),
                    model: item.model,
                    normal_matrix: item.normal_matrix,
                    base_color: item.base_color,
                    emissive: item.emissive,
                    emissive_strength: item.emissive_strength,
                    metallic: item.metallic,
                    roughness: item.roughness,
                    is_selected: item.is_selected,
                    texture_path: item.texture_path.clone(),
                    meshlet_start: lod_meta.meshlet_range.start as u32,
                    meshlet_count: lod_count,
                    lod_level: lod_meta.level,
                    indirect_offset,
                    object_slot_base,
                    cluster_ids,
                    triangles: lod_meta.triangle_count,
                });
            }
        }

        // Resize object, cull params, and indirect arg buffers as needed.
        self.ensure_object_capacity((draw_meshes.len() + total_meshlet_obj_slots).max(1));
        self.ensure_cull_capacity(meshlet_batches.len().max(1));
        self.ensure_indirect_capacity(total_indirect_args.max(1));

        // Upload regular per-mesh dynamic uniforms.
        for (slot, item) in draw_meshes.iter().enumerate() {
            let uniform = ObjectUniform {
                model: item.model.to_cols_array_2d(),
                normal_matrix: item.normal_matrix.to_cols_array_2d(),
                base_color: item.base_color,
                emissive_strength: [
                    item.emissive[0],
                    item.emissive[1],
                    item.emissive[2],
                    item.emissive_strength,
                ],
                mat_params: [
                    item.metallic,
                    item.roughness,
                    if item.is_selected { 1.0 } else { 0.0 },
                    0.0,
                ],
                pick_info: [
                    (slot as u32) + 1,
                    line_flag,
                    if item.is_skinned { 1 } else { 0 },
                    0,
                ],
                _pad: [[0.0; 4]; 4],
            };
            self.queue.write_buffer(
                &self.object_buffer,
                slot as u64 * OBJECT_STRIDE,
                bytemuck::bytes_of(&uniform),
            );
        }

        // Upload per-meshlet uniforms and GPU cull parameters.
        let use_prev_hiz =
            self.hiz.valid && (camera.position - self.hiz.prev_cam_pos).length_squared() < 0.25;
        let frustum_arr: [[f32; 4]; 6] = std::array::from_fn(|i| frustum_planes[i].to_array());
        for (batch_idx, batch) in meshlet_batches.iter().enumerate() {
            let cull_u = CullParamsUniform {
                model: batch.model.to_cols_array_2d(),
                normal_matrix: batch.normal_matrix.to_cols_array_2d(),
                view_proj: view_proj.to_cols_array_2d(),
                frustum_planes: frustum_arr,
                camera_pos_hiz: [
                    camera.position.x,
                    camera.position.y,
                    camera.position.z,
                    if use_prev_hiz { 1.0 } else { 0.0 },
                ],
                counts: [
                    batch.meshlet_start,
                    batch.meshlet_count,
                    batch.indirect_offset,
                    if opts.enable_gpu_culling { 1 } else { 0 },
                ],
                hiz_info: [self.hiz.width as f32, self.hiz.height as f32, HIZ_MIPS as f32, 0.0],
                _pad: [[0.0; 4]; 11],
            };
            self.queue.write_buffer(
                &self.cull_params_buffer,
                batch_idx as u64 * CULL_PARAMS_STRIDE,
                bytemuck::bytes_of(&cull_u),
            );

            for (k, &cluster_id) in batch.cluster_ids.iter().enumerate() {
                let obj_slot = batch.object_slot_base + k as u32;
                let uniform = ObjectUniform {
                    model: batch.model.to_cols_array_2d(),
                    normal_matrix: batch.normal_matrix.to_cols_array_2d(),
                    base_color: batch.base_color,
                    emissive_strength: [
                        batch.emissive[0],
                        batch.emissive[1],
                        batch.emissive[2],
                        batch.emissive_strength,
                    ],
                    mat_params: [
                        batch.metallic,
                        batch.roughness,
                        if batch.is_selected { 1.0 } else { 0.0 },
                        batch.lod_level as f32 + 1.0,
                    ],
                    pick_info: [(batch.regular_slot as u32) + 1, line_flag, 0, cluster_id],
                    _pad: [[0.0; 4]; 4],
                };
                self.queue.write_buffer(
                    &self.object_buffer,
                    obj_slot as u64 * OBJECT_STRIDE,
                    bytemuck::bytes_of(&uniform),
                );
            }
        }

        // Prepare & step GPU compute particle emitters.
        let (particle_keys, particle_sim_keys, active_particles) =
            self.prepare_particles(scene, assets, opts.delta_time, do_particles);

        // Upload instanced sprite & tilemap quad data grouped into texture-contiguous batches.
        self.ensure_sprite_capacity(lists.sprites.len().max(1));
        let mut sprite_instances = Vec::with_capacity(lists.sprites.len());
        let mut sprite_batches: Vec<SpriteBatch> = Vec::new();
        for item in &lists.sprites {
            let idx = sprite_instances.len() as u32;
            let cols = item.model.to_cols_array_2d();
            let tile_flag = item.tile_mask.map_or(0.0, |m| 1.0 + m as f32);
            sprite_instances.push(SpriteInstance {
                model_col0: cols[0],
                model_col1: cols[1],
                model_col2: cols[2],
                model_col3: cols[3],
                color: item.color,
                uv_rect: item.uv_rect,
                size_pivot: [item.size[0], item.size[1], item.pivot[0], item.pivot[1]],
                flags: [
                    if item.flip_x { 1.0 } else { 0.0 },
                    if item.flip_y { 1.0 } else { 0.0 },
                    if item.is_selected { 1.0 } else { 0.0 },
                    tile_flag,
                ],
            });
            if let Some(last) = sprite_batches.last_mut() {
                if last.texture_path == item.texture_path {
                    last.count += 1;
                    continue;
                }
            }
            sprite_batches.push(SpriteBatch {
                texture_path: item.texture_path.clone(),
                start: idx,
                count: 1,
            });
        }
        if !sprite_instances.is_empty() {
            self.queue.write_buffer(
                &self.sprite_buffer,
                0,
                bytemuck::cast_slice(&sprite_instances),
            );
        }

        let aliasing_plan = match opts.render_path {
            RenderPath::ForwardPlus => &self.forward_aliasing_plan,
            RenderPath::Deferred => &self.deferred_aliasing_plan,
        };

        let gpu_mesh_count = self.primitive_meshes.len()
            + self.asset_meshes.len()
            + self.dynamic_meshes.len()
            + self
                .rigged_models
                .values()
                .map(|r| r.parts.len())
                .sum::<usize>();
        let foliage_instances: u32 = if opts.mode_2d {
            0
        } else {
            self.foliage_batches
                .iter()
                .map(|b| b.instance_count)
                .sum()
        };
        let ui_quads = if opts.show_ui_overlay {
            self.ui_quad_count
        } else {
            0
        };

        let mut stats = RenderStats {
            draw_calls: 0,
            triangles: 0,
            sprites: lists.sprite_count,
            tilemap_tiles: lists.tile_count,
            gpu_meshes: gpu_mesh_count as u32,
            lights: active_scene_lights,
            lights_2d: active_lights_2d,
            skinned_meshes: lists.skinned_entity_count,
            custom_material_pipelines: self.material_graph_pipelines.len() as u32,
            meshlets_total,
            meshlets_visible,
            gpu_culled_instances,
            active_particles,
            active_light_clusters,
            logical_transient_resources: aliasing_plan.logical_count as u32,
            aliased_transient_slots: aliasing_plan.physical_slot_count as u32,
            foliage_instances,
            dynamic_meshes: self.dynamic_meshes.len() as u32,
            ui_quads,
            gpu_frame_us: 0,
            gpu_passes_timed: 0,
            gpu_hardware_timestamps: false,
        };

        self.gpu_profiler.begin_frame();
        let ts_qs = self.gpu_profiler.query_set().cloned();

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("aether frame encoder"),
            });

        // 1. Compute passes: Clustered Lights (64 lights -> 16x9x24), GPU Cull (meshlets), Particle Sim.
        // Note: when !self.hiz.valid (frame 0 / post-resize), `use_prev_hiz` is false so gpu_cull skips
        // Hi-Z sampling and step 9 builds the initial pyramid without racing over `hiz_params_buffer`.
        if !opts.mode_2d {
            {
                let ts = self.gpu_profiler.compute_pass_writes("ClusteredLights");
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("aether clustered lights compute"),
                    timestamp_writes: ts,
                });
                cpass.set_pipeline(&self.cluster_lights_pipeline);
                cpass.set_bind_group(0, &self.cluster_bg, &[]);
                cpass.dispatch_workgroups(4, 3, 6);
            }

            if !meshlet_batches.is_empty() {
                let ts = self.gpu_profiler.compute_pass_writes("GpuCull");
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("aether gpu cull compute"),
                    timestamp_writes: ts,
                });
                cpass.set_pipeline(&self.gpu_cull_pipeline);
                cpass.set_bind_group(2, &self.cull_indirect_bg, &[]);
                for (batch_idx, batch) in meshlet_batches.iter().enumerate() {
                    if let Some(gm) = self.meshlet_meshes.get(&batch.mesh_key) {
                        let cull_offset = (batch_idx as u32) * (CULL_PARAMS_STRIDE as u32);
                        cpass.set_bind_group(0, &self.cull_frame_bg, &[cull_offset]);
                        cpass.set_bind_group(1, &gm.meshlet_data_bg, &[]);
                        cpass.dispatch_workgroups(batch.meshlet_count.div_ceil(64), 1, 1);
                    }
                }
            }

            if !particle_sim_keys.is_empty() {
                let ts = self.gpu_profiler.compute_pass_writes("ParticleSim");
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("aether particles sim compute"),
                    timestamp_writes: ts,
                });
                cpass.set_pipeline(&self.particles_sim_pipeline);
                for key in &particle_sim_keys {
                    if let Some(emitter) = self.particle_emitters.get(key) {
                        cpass.set_bind_group(0, &emitter.sim_bg, &[]);
                        cpass.dispatch_workgroups(emitter.max_particles.div_ceil(64), 1, 1);
                    }
                }
            }
        }

        // 2. 3-Cascade Shadow Map (CSM) pass.
        if do_csm {
            for c_idx in 0..(SHADOW_CASCADES as usize) {
                let ts = self.gpu_profiler.render_pass_writes("ShadowCSM").and_then(|w| {
                    ts_qs.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: w.beginning_of_pass_write_index,
                        end_of_pass_write_index: w.end_of_pass_write_index,
                    })
                });
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("aether shadow csm pass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.shadow_cascade_views[c_idx],
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: ts,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.shadow_pipeline);
                let cascade_offset = (c_idx as u32) * (SHADOW_CASCADE_STRIDE as u32);
                pass.set_bind_group(0, &self.shadow_cascade_bg, &[cascade_offset]);
                for (slot, item) in draw_meshes.iter().enumerate() {
                    if !item.cast_shadows {
                        continue;
                    }
                    if let Some(gpu_mesh) = self.resolve_gpu_mesh(&item.mesh_key) {
                        let dyn_offset = (slot as u32) * (OBJECT_STRIDE as u32);
                        let bone_offset = item.bone_slot * (BONE_PALETTE_STRIDE as u32);
                        let skin_buf = gpu_mesh
                            .skin_buffer
                            .as_ref()
                            .unwrap_or(&self.fallback_skin_buffer);
                        pass.set_bind_group(1, &self.object_bg, &[dyn_offset]);
                        pass.set_bind_group(2, &self.bone_bg, &[bone_offset]);
                        pass.set_vertex_buffer(0, gpu_mesh.vertex_buffer.slice(..));
                        pass.set_vertex_buffer(1, skin_buf.slice(..));
                        pass.set_index_buffer(
                            gpu_mesh.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        pass.draw_indexed(0..gpu_mesh.index_count, 0, 0..1);
                        stats.draw_calls += 1;
                    }
                }
                if !self.foliage_batches.is_empty() {
                    self.encode_foliage_shadow_draws(&mut pass, cascade_offset, &mut stats);
                }
            }
        }

        // 3. Geometry & Lighting (Forward+ OR Deferred PBR MRT -> Lighting -> Custom Shader Graphs).
        if opts.mode_2d || opts.render_path == RenderPath::ForwardPlus {
            let ts = self.gpu_profiler.render_pass_writes("Forward+ HDR").and_then(|w| {
                ts_qs.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: w.beginning_of_pass_write_index,
                    end_of_pass_write_index: w.end_of_pass_write_index,
                })
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("aether main forward+ hdr pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            pass.set_pipeline(&self.sky_pipeline);
            pass.set_bind_group(0, &self.camera_bg, &[]);
            pass.draw(0..3, 0..1);

            if !opts.mode_2d && !draw_meshes.is_empty() {
                let mut current_pipeline: Option<*const wgpu::RenderPipeline> = None;
                pass.set_bind_group(0, &self.pbr_frame_bg, &[]);
                for (slot, item) in draw_meshes.iter().enumerate() {
                    if meshlet_handled.contains(&slot) {
                        continue;
                    }
                    let Some(gpu_mesh) = self.resolve_gpu_mesh(&item.mesh_key) else {
                        continue;
                    };
                    let pipeline = if opts.shading_mode == ShadingMode::Wireframe {
                        &self.pbr_wireframe_pipeline
                    } else if let Some(key) = &item.material_graph_key {
                        self.material_graph_hashes
                            .get(key)
                            .and_then(|hash| {
                                self.material_graph_pipelines
                                    .get(&(key.clone(), *hash))
                            })
                            .unwrap_or(&self.pbr_lit_pipeline)
                    } else {
                        &self.pbr_lit_pipeline
                    };
                    let p_ptr = pipeline as *const wgpu::RenderPipeline;
                    if current_pipeline != Some(p_ptr) {
                        pass.set_pipeline(pipeline);
                        pass.set_bind_group(0, &self.pbr_frame_bg, &[]);
                        current_pipeline = Some(p_ptr);
                    }

                    let tex_bg = self.resolve_texture_bind_group(item.texture_path.as_deref());
                    let dyn_offset = (slot as u32) * (OBJECT_STRIDE as u32);
                    let bone_offset = item.bone_slot * (BONE_PALETTE_STRIDE as u32);
                    let skin_buf = gpu_mesh
                        .skin_buffer
                        .as_ref()
                        .unwrap_or(&self.fallback_skin_buffer);
                    pass.set_bind_group(1, &self.object_bg, &[dyn_offset]);
                    pass.set_bind_group(2, tex_bg, &[]);
                    pass.set_bind_group(3, &self.bone_bg, &[bone_offset]);
                    pass.set_vertex_buffer(0, gpu_mesh.vertex_buffer.slice(..));
                    pass.set_vertex_buffer(1, skin_buf.slice(..));
                    pass.set_index_buffer(
                        gpu_mesh.index_buffer.slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    pass.draw_indexed(0..gpu_mesh.index_count, 0, 0..1);
                    stats.draw_calls += 1;
                    stats.triangles += item.index_count / 3;
                }

                // Draw virtualized meshlet clusters via core WebGPU draw_indexed_indirect.
                if !meshlet_batches.is_empty() {
                    pass.set_pipeline(&self.meshlet_lit_pipeline);
                    pass.set_bind_group(0, &self.pbr_frame_bg, &[]);
                    for batch in &meshlet_batches {
                        let Some(gm) = self.meshlet_meshes.get(&batch.mesh_key) else {
                            continue;
                        };
                        let tex_bg = self.resolve_texture_bind_group(batch.texture_path.as_deref());
                        pass.set_bind_group(2, tex_bg, &[]);
                        pass.set_vertex_buffer(0, gm.vertex_buffer.slice(..));
                        pass.set_index_buffer(gm.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                        for k in 0..batch.meshlet_count {
                            let dyn_offset = (batch.object_slot_base + k) * (OBJECT_STRIDE as u32);
                            let ind_offset =
                                (batch.indirect_offset + k) as u64 * INDIRECT_ARGS_STRIDE;
                            pass.set_bind_group(1, &self.object_bg, &[dyn_offset]);
                            pass.draw_indexed_indirect(&self.meshlet_indirect_buffer, ind_offset);
                            stats.draw_calls += 1;
                        }
                        stats.triangles += batch.triangles;
                    }
                }
            }

            if !opts.mode_2d && !self.foliage_batches.is_empty() {
                self.encode_foliage_draws(&mut pass, false, &mut stats);
            }

            // Aether FX HDR particle billboards (depth-tested, no depth write).
            if do_particles && !particle_keys.is_empty() {
                self.encode_particle_draws(&mut pass, &particle_keys, &mut stats);
            }

            // Infinite editor ground grid.
            if !opts.mode_2d && opts.show_grid && opts.shading_mode != ShadingMode::GlobalIllumination
            {
                pass.set_pipeline(&self.grid_pipeline);
                pass.set_bind_group(0, &self.camera_bg, &[]);
                pass.draw(0..3, 0..1);
                stats.draw_calls += 1;
            }

            if !opts.mode_2d && opts.show_navmesh {
                self.encode_navmesh_overlay(&mut pass, &mut stats);
            }

            // Instanced Sprite2D & auto-tiled Tilemap2D pass.
            if !sprite_batches.is_empty() {
                let pipeline = if opts.mode_2d {
                    &self.sprite_2d_pipeline
                } else {
                    &self.sprite_pipeline
                };
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.sprite_frame_bg, &[]);
                pass.set_vertex_buffer(0, self.sprite_buffer.slice(..));
                for batch in &sprite_batches {
                    let tex_bg = self.resolve_texture_bind_group(batch.texture_path.as_deref());
                    pass.set_bind_group(1, tex_bg, &[]);
                    pass.draw(0..6, batch.start..(batch.start + batch.count));
                    stats.draw_calls += 1;
                    stats.triangles += batch.count * 2;
                }
            }
        } else {
            // DEFERRED PBR PATH:
            // 3a. MRT G-Buffer pass (opaque non-matgraph meshes + meshlet indirect draws).
            {
                let ts = self.gpu_profiler.render_pass_writes("GBuffer").and_then(|w| {
                    ts_qs.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: w.beginning_of_pass_write_index,
                        end_of_pass_write_index: w.end_of_pass_write_index,
                    })
                });
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("aether deferred gbuffer pass"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: &self.gbuf_albedo_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &self.gbuf_normal_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &self.gbuf_emissive_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: ts,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });

                let gb_pipe = if opts.shading_mode == ShadingMode::Wireframe {
                    &self.gbuffer_wireframe_pipeline
                } else {
                    &self.gbuffer_pipeline
                };
                pass.set_pipeline(gb_pipe);
                pass.set_bind_group(0, &self.camera_bg, &[]);
                for (slot, item) in draw_meshes.iter().enumerate() {
                    if meshlet_handled.contains(&slot) || item.material_graph_key.is_some() {
                        continue;
                    }
                    let Some(gpu_mesh) = self.resolve_gpu_mesh(&item.mesh_key) else {
                        continue;
                    };
                    let tex_bg = self.resolve_texture_bind_group(item.texture_path.as_deref());
                    let dyn_offset = (slot as u32) * (OBJECT_STRIDE as u32);
                    let bone_offset = item.bone_slot * (BONE_PALETTE_STRIDE as u32);
                    let skin_buf = gpu_mesh
                        .skin_buffer
                        .as_ref()
                        .unwrap_or(&self.fallback_skin_buffer);
                    pass.set_bind_group(1, &self.object_bg, &[dyn_offset]);
                    pass.set_bind_group(2, tex_bg, &[]);
                    pass.set_bind_group(3, &self.bone_bg, &[bone_offset]);
                    pass.set_vertex_buffer(0, gpu_mesh.vertex_buffer.slice(..));
                    pass.set_vertex_buffer(1, skin_buf.slice(..));
                    pass.set_index_buffer(
                        gpu_mesh.index_buffer.slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    pass.draw_indexed(0..gpu_mesh.index_count, 0, 0..1);
                    stats.draw_calls += 1;
                    stats.triangles += item.index_count / 3;
                }

                if !meshlet_batches.is_empty() {
                    pass.set_pipeline(&self.meshlet_gbuffer_pipeline);
                    pass.set_bind_group(0, &self.camera_bg, &[]);
                    for batch in &meshlet_batches {
                        let Some(gm) = self.meshlet_meshes.get(&batch.mesh_key) else {
                            continue;
                        };
                        let tex_bg = self.resolve_texture_bind_group(batch.texture_path.as_deref());
                        pass.set_bind_group(2, tex_bg, &[]);
                        pass.set_vertex_buffer(0, gm.vertex_buffer.slice(..));
                        pass.set_index_buffer(gm.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                        for k in 0..batch.meshlet_count {
                            let dyn_offset = (batch.object_slot_base + k) * (OBJECT_STRIDE as u32);
                            let ind_offset =
                                (batch.indirect_offset + k) as u64 * INDIRECT_ARGS_STRIDE;
                            pass.set_bind_group(1, &self.object_bg, &[dyn_offset]);
                            pass.draw_indexed_indirect(&self.meshlet_indirect_buffer, ind_offset);
                            stats.draw_calls += 1;
                        }
                        stats.triangles += batch.triangles;
                    }
                }

                if !self.foliage_batches.is_empty() {
                    self.encode_foliage_draws(&mut pass, true, &mut stats);
                }
            }

            // 3b. Sky + Fullscreen Deferred Lighting pass (no depth attachment so depth_tex can be read).
            {
                let ts = self.gpu_profiler.render_pass_writes("DeferredLighting");
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("aether deferred sky and lighting pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.hdr_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: ts,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.sky_no_depth_pipeline);
                pass.set_bind_group(0, &self.camera_bg, &[]);
                pass.draw(0..3, 0..1);

                pass.set_pipeline(&self.deferred_lighting_pipeline);
                pass.set_bind_group(0, &self.pbr_frame_bg, &[]);
                pass.set_bind_group(1, &self.gbuffer_read_bg, &[]);
                pass.draw(0..3, 0..1);
            }

            // 3c. Forward overlay: custom .matgraph.ron meshes + particles + grid + sprites.
            {
                let ts = self.gpu_profiler.render_pass_writes("DeferredOverlay").and_then(|w| {
                    ts_qs.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: w.beginning_of_pass_write_index,
                        end_of_pass_write_index: w.end_of_pass_write_index,
                    })
                });
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("aether deferred forward overlay pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.hdr_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: ts,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });

                let mut current_pipeline: Option<*const wgpu::RenderPipeline> = None;
                for (slot, item) in draw_meshes.iter().enumerate() {
                    let Some(key) = &item.material_graph_key else {
                        continue;
                    };
                    let Some(gpu_mesh) = self.resolve_gpu_mesh(&item.mesh_key) else {
                        continue;
                    };
                    let pipeline = self
                        .material_graph_hashes
                        .get(key)
                        .and_then(|hash| {
                            self.material_graph_pipelines
                                .get(&(key.clone(), *hash))
                        })
                        .unwrap_or(&self.pbr_lit_pipeline);
                    let p_ptr = pipeline as *const wgpu::RenderPipeline;
                    if current_pipeline != Some(p_ptr) {
                        pass.set_pipeline(pipeline);
                        pass.set_bind_group(0, &self.pbr_frame_bg, &[]);
                        current_pipeline = Some(p_ptr);
                    }
                    let tex_bg = self.resolve_texture_bind_group(item.texture_path.as_deref());
                    let dyn_offset = (slot as u32) * (OBJECT_STRIDE as u32);
                    let bone_offset = item.bone_slot * (BONE_PALETTE_STRIDE as u32);
                    let skin_buf = gpu_mesh
                        .skin_buffer
                        .as_ref()
                        .unwrap_or(&self.fallback_skin_buffer);
                    pass.set_bind_group(1, &self.object_bg, &[dyn_offset]);
                    pass.set_bind_group(2, tex_bg, &[]);
                    pass.set_bind_group(3, &self.bone_bg, &[bone_offset]);
                    pass.set_vertex_buffer(0, gpu_mesh.vertex_buffer.slice(..));
                    pass.set_vertex_buffer(1, skin_buf.slice(..));
                    pass.set_index_buffer(
                        gpu_mesh.index_buffer.slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    pass.draw_indexed(0..gpu_mesh.index_count, 0, 0..1);
                    stats.draw_calls += 1;
                    stats.triangles += item.index_count / 3;
                }

                if do_particles && !particle_keys.is_empty() {
                    self.encode_particle_draws(&mut pass, &particle_keys, &mut stats);
                }

                if opts.show_grid && opts.shading_mode != ShadingMode::GlobalIllumination {
                    pass.set_pipeline(&self.grid_pipeline);
                    pass.set_bind_group(0, &self.camera_bg, &[]);
                    pass.draw(0..3, 0..1);
                    stats.draw_calls += 1;
                }

                if opts.show_navmesh {
                    self.encode_navmesh_overlay(&mut pass, &mut stats);
                }

                if !sprite_batches.is_empty() {
                    pass.set_pipeline(&self.sprite_pipeline);
                    pass.set_bind_group(0, &self.sprite_frame_bg, &[]);
                    pass.set_vertex_buffer(0, self.sprite_buffer.slice(..));
                    for batch in &sprite_batches {
                        let tex_bg = self.resolve_texture_bind_group(batch.texture_path.as_deref());
                        pass.set_bind_group(1, tex_bg, &[]);
                        pass.draw(0..6, batch.start..(batch.start + batch.count));
                        stats.draw_calls += 1;
                        stats.triangles += batch.count * 2;
                    }
                }
            }
        }

        // 4. Depth-based half-res SSAO pass (3D mode only).
        if do_ssao {
            let ts = self.gpu_profiler.render_pass_writes("SSAO");
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("aether ssao pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.ssao_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.ssao_pipeline);
            pass.set_bind_group(0, &self.ssao_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // 5. Half-res SSGI + Analytical SDFGI pass.
        if do_gi {
            let ts = self.gpu_profiler.render_pass_writes("SSGI/SDFGI");
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("aether ssgi_sdfgi pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.ssgi_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.ssgi_pipeline);
            pass.set_bind_group(0, &self.ssgi_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // 6. Half-res 24-step CSM Volumetric Fog pass.
        if do_fog {
            let ts = self.gpu_profiler.render_pass_writes("VolumetricFog");
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("aether volumetric fog pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.fog_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: 0.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.fog_pipeline);
            pass.set_bind_group(0, &self.fog_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // 7. Multi-pass half-res HDR Bloom (extract -> horizontal Gaussian -> vertical Gaussian).
        if do_bloom {
            {
                let ts = self.gpu_profiler.render_pass_writes("Bloom");
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("aether bloom extract pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.bloom_a_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: ts,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.bloom_extract_pipeline);
                pass.set_bind_group(0, &self.bloom_extract_bg, &[]);
                pass.draw(0..3, 0..1);
            }
            {
                let ts = self.gpu_profiler.render_pass_writes("Bloom");
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("aether bloom blur h pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.bloom_b_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: ts,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.bloom_blur_pipeline);
                pass.set_bind_group(0, &self.bloom_h_bg, &[0]);
                pass.draw(0..3, 0..1);
            }
            {
                let ts = self.gpu_profiler.render_pass_writes("Bloom");
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("aether bloom blur v pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.bloom_a_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: ts,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.bloom_blur_pipeline);
                pass.set_bind_group(0, &self.bloom_v_bg, &[BLUR_PARAM_STRIDE as u32]);
                pass.draw(0..3, 0..1);
            }
        }

        // 8. Post-process tonemap pass (SSAO + GI + Fog + Bloom + Volume Grading + ACES -> Rgba8UnormSrgb).
        {
            let ts = self.gpu_profiler.render_pass_writes("Tonemap");
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("aether tonemap pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.output_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.tonemap_pipeline);
            pass.set_bind_group(0, &self.tonemap_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // 8b. Post-tonemap Retained UI screen-space overlay pass (sRGB-aware alpha blending).
        if opts.show_ui_overlay && self.ui_quad_count > 0 {
            let ui_vp = if self.ui_viewport[0] > 0.0 && self.ui_viewport[1] > 0.0 {
                self.ui_viewport
            } else {
                [self.width.max(1) as f32, self.height.max(1) as f32]
            };
            let ui_params = [ui_vp[0], ui_vp[1], 1.0 / ui_vp[0], 1.0 / ui_vp[1]];
            self.queue.write_buffer(
                &self.ui_params_buffer,
                0,
                bytemuck::bytes_of(&ui_params),
            );
            let ts = self.gpu_profiler.render_pass_writes("UI Overlay");
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("aether ui overlay pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.output_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.ui_pipeline);
            pass.set_bind_group(0, &self.ui_bg, &[]);
            pass.draw(0..6, 0..self.ui_quad_count);
            stats.draw_calls += 1;
            stats.triangles += self.ui_quad_count * 2;
        }

        // 9. Update 5-mip Hi-Z pyramid from scene depth for the next frame's occlusion culling.
        if !opts.mode_2d {
            self.encode_hiz_build(&mut encoder, false);
            self.hiz.valid = true;
            self.hiz.prev_cam_pos = camera.position;
        }

        let readback_slot = self.gpu_profiler.resolve_into(&mut encoder);
        self.queue.submit(std::iter::once(encoder.finish()));
        self.gpu_profiler
            .after_submit(readback_slot, &self.device, &self.queue, false);

        let last_timings = self.gpu_profiler.last_timings();
        let total_ms = self.gpu_profiler.last_total_ms();
        stats.gpu_frame_us = (total_ms * 1000.0).round().max(0.0) as u32;
        stats.gpu_passes_timed = last_timings.len() as u32;
        stats.gpu_hardware_timestamps = last_timings.iter().any(|t| t.hardware_timestamp);
        stats
    }

    /// Renders the flat `R32Uint` entity ID picking pass (including GPU skinning and tilemaps)
    /// and returns the entity under `(px, py)`, or `None` for empty background or out-of-bounds.
    pub fn pick_entity_at(
        &mut self,
        scene: &Scene,
        assets: &mut AssetServer,
        camera: &ViewportCamera,
        opts: &RenderOptions,
        px: u32,
        py: u32,
    ) -> Option<hecs::Entity> {
        if px >= self.width || py >= self.height {
            return None;
        }

        let lists = self.gather_draw_lists(scene, assets, opts);
        let draw_meshes = if opts.mode_2d {
            &[][..]
        } else {
            &lists.meshes[..]
        };

        let aspect = self.width as f32 / self.height.max(1) as f32;
        let view = camera.view_matrix();
        let view_proj = camera.proj_matrix(aspect) * view;
        let cam_uniform = CameraUniform {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            cascade_view_proj: [Mat4::IDENTITY.to_cols_array_2d(); SHADOW_CASCADES as usize],
            cascade_splits: [10.0, 28.0, 85.0, 0.0],
            camera_pos: [camera.position.x, camera.position.y, camera.position.z, camera.near],
            params: [
                camera.far,
                aspect,
                if opts.mode_2d { 1.0 } else { 0.0 },
                0.0,
            ],
            clear_color: [0.0; 4],
            sun_dir: [0.0, 1.0, 0.0, 0.0],
            features: [0.0; 4],
            post_params: [0.0; 4],
            m3_features: [0.0; 4],
            fog_color_density: [0.0; 4],
            fog_params: [0.0; 4],
            grade_params: [1.0, 1.0, 0.0, 0.0],
            viewport_info: [self.width as f32, self.height as f32, 0.0, 0.0],
        };
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&cam_uniform));

        self.ensure_bone_capacity(lists.bone_palettes.len());
        for (slot, palette) in lists.bone_palettes.iter().enumerate() {
            self.queue.write_buffer(
                &self.bone_buffer,
                slot as u64 * BONE_PALETTE_STRIDE,
                bytemuck::bytes_of(palette),
            );
        }
        self.ensure_fallback_skin_capacity(lists.max_unskinned_vertices.max(4));

        let total_pickables = draw_meshes.len() + lists.sprites.len();
        self.ensure_object_capacity(total_pickables.max(1));

        let mut pick_entities = Vec::with_capacity(total_pickables);
        for item in draw_meshes {
            let slot = pick_entities.len();
            pick_entities.push(item.entity);
            let uniform = ObjectUniform {
                model: item.model.to_cols_array_2d(),
                normal_matrix: Mat4::IDENTITY.to_cols_array_2d(),
                base_color: [0.0; 4],
                emissive_strength: [0.0; 4],
                mat_params: [0.0; 4],
                pick_info: [
                    (slot as u32) + 1,
                    0,
                    if item.is_skinned { 1 } else { 0 },
                    0,
                ],
                _pad: [[0.0; 4]; 4],
            };
            self.queue.write_buffer(
                &self.object_buffer,
                slot as u64 * OBJECT_STRIDE,
                bytemuck::bytes_of(&uniform),
            );
        }

        let sprite_slot_base = pick_entities.len();
        for item in &lists.sprites {
            let slot = pick_entities.len();
            pick_entities.push(item.entity);
            let uniform = ObjectUniform {
                model: item.picking_model.to_cols_array_2d(),
                normal_matrix: Mat4::IDENTITY.to_cols_array_2d(),
                base_color: [0.0; 4],
                emissive_strength: [0.0; 4],
                mat_params: [0.0; 4],
                pick_info: [(slot as u32) + 1, 0, 0, 0],
                _pad: [[0.0; 4]; 4],
            };
            self.queue.write_buffer(
                &self.object_buffer,
                slot as u64 * OBJECT_STRIDE,
                bytemuck::bytes_of(&uniform),
            );
        }

        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether pick readback"),
            size: wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("aether picking encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("aether picking pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.picking_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.picking_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            pass.set_bind_group(0, &self.camera_bg, &[]);

            if !draw_meshes.is_empty() {
                pass.set_pipeline(&self.picking_pipeline);
                for (slot, item) in draw_meshes.iter().enumerate() {
                    if let Some(gpu_mesh) = self.resolve_gpu_mesh(&item.mesh_key) {
                        let dyn_offset = (slot as u32) * (OBJECT_STRIDE as u32);
                        let bone_offset = item.bone_slot * (BONE_PALETTE_STRIDE as u32);
                        let skin_buf = gpu_mesh
                            .skin_buffer
                            .as_ref()
                            .unwrap_or(&self.fallback_skin_buffer);
                        pass.set_bind_group(1, &self.object_bg, &[dyn_offset]);
                        pass.set_bind_group(2, &self.bone_bg, &[bone_offset]);
                        pass.set_vertex_buffer(0, gpu_mesh.vertex_buffer.slice(..));
                        pass.set_vertex_buffer(1, skin_buf.slice(..));
                        pass.set_index_buffer(
                            gpu_mesh.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        pass.draw_indexed(0..gpu_mesh.index_count, 0, 0..1);
                    }
                }
            }

            if !lists.sprites.is_empty() {
                if let Some(quad) = self.primitive_meshes.get(&PrimitiveKind::Quad) {
                    pass.set_pipeline(&self.picking_double_sided_pipeline);
                    pass.set_bind_group(2, &self.bone_bg, &[0]);
                    pass.set_vertex_buffer(0, quad.vertex_buffer.slice(..));
                    pass.set_vertex_buffer(1, self.fallback_skin_buffer.slice(..));
                    pass.set_index_buffer(quad.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    for i in 0..lists.sprites.len() {
                        let dyn_offset = ((sprite_slot_base + i) as u32) * (OBJECT_STRIDE as u32);
                        pass.set_bind_group(1, &self.object_bg, &[dyn_offset]);
                        pass.draw_indexed(0..quad.index_count, 0, 0..1);
                    }
                }
            }
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.picking_texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: px, y: py, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(std::iter::once(encoder.finish()));

        let id = read_u32_buffer(&self.device, &readback).ok()?;
        if id == 0 {
            return None;
        }
        pick_entities.get((id - 1) as usize).copied()
    }

    /// Reads the rendered `output_texture` back to CPU memory as tightly packed RGBA8 bytes
    /// (`width * height * 4`), stripping row alignment padding.
    pub fn readback_rgba(&self) -> Result<Vec<u8>, RenderError> {
        let bytes_per_pixel = 4u32;
        let unpadded_row = self.width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = unpadded_row.div_ceil(align) * align;

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether output readback"),
            size: padded_row as u64 * self.height as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("aether readback encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.output_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| RenderError::DevicePoll(e.to_string()))?;
        rx.recv()
            .map_err(|e| RenderError::BufferMap(e.to_string()))?
            .map_err(|e| RenderError::BufferMap(e.to_string()))?;

        let mut pixels = Vec::with_capacity((unpadded_row * self.height) as usize);
        {
            let data = slice
                .get_mapped_range()
                .map_err(|e| RenderError::BufferMap(e.to_string()))?;
            for row in 0..self.height as usize {
                let start = row * padded_row as usize;
                pixels.extend_from_slice(&data[start..start + unpadded_row as usize]);
            }
        }
        staging.unmap();
        Ok(pixels)
    }

    /// Saves the current `output_texture` to a PNG file on disk.
    pub fn save_png(&self, path: &Path) -> Result<(), RenderError> {
        let rgba = self.readback_rgba()?;
        let img = image::RgbaImage::from_raw(self.width, self.height, rgba)
            .ok_or_else(|| RenderError::Image("buffer size mismatch".to_string()))?;
        img.save(path)
            .map_err(|e| RenderError::Image(e.to_string()))?;
        Ok(())
    }

    fn gather_draw_lists(
        &mut self,
        scene: &Scene,
        assets: &mut AssetServer,
        opts: &RenderOptions,
    ) -> DrawLists {
        let mut meshes = Vec::new();
        let mut bone_palettes = vec![BonePaletteUniform::default()];
        let mut skinned_entity_count = 0u32;
        let mut max_unskinned_vertices = 0u32;

        if !opts.mode_2d {
            for (entity, gt, mr, skinned, active) in scene
                .world
                .query::<(
                    hecs::Entity,
                    &GlobalTransform,
                    &MeshRenderer,
                    Option<&SkinnedMesh>,
                    Option<&Active>,
                )>()
                .iter()
            {
                if active.is_some_and(|a| !a.0) || !mr.visible {
                    continue;
                }

                let texture_path = mr
                    .material
                    .albedo_texture
                    .as_deref()
                    .filter(|p| !p.is_empty())
                    .and_then(|p| self.ensure_asset_texture(p, assets).then(|| p.to_string()));

                let material_graph_key = mr
                    .material
                    .shader_graph
                    .as_deref()
                    .filter(|p| !p.is_empty())
                    .and_then(|p| self.ensure_material_graph_key(p, assets));

                let model = gt.0;
                let upper = Mat3::from_mat4(model);
                let det = upper.determinant();
                let normal_mat3 = if det.abs() > 1e-8 {
                    upper.inverse().transpose()
                } else {
                    Mat3::IDENTITY
                };
                let normal_matrix = Mat4::from_mat3(normal_mat3);

                let (bone_slot, has_bones) = if let Some(sm) = skinned {
                    if !sm.bone_matrices.is_empty() {
                        let slot = bone_palettes.len() as u32;
                        let mut pal = BonePaletteUniform::default();
                        for (dst, src) in pal.matrices.iter_mut().zip(sm.bone_matrices.iter()) {
                            *dst = if src.is_finite() {
                                src.to_cols_array_2d()
                            } else {
                                Mat4::IDENTITY.to_cols_array_2d()
                            };
                        }
                        bone_palettes.push(pal);
                        (slot, true)
                    } else {
                        (0u32, false)
                    }
                } else {
                    (0u32, false)
                };

                let is_rigged_asset = match &mr.mesh {
                    MeshSource::Asset(path) => {
                        path == BUILTIN_RIGGED_BIPED
                            || (skinned.is_some()
                                && Path::new(path)
                                    .extension()
                                    .and_then(|e| e.to_str())
                                    .is_some_and(|ext| {
                                        ext.eq_ignore_ascii_case("gltf")
                                            || ext.eq_ignore_ascii_case("glb")
                                    }))
                    }
                    MeshSource::Primitive(_) => false,
                };

                if is_rigged_asset {
                    if let MeshSource::Asset(path) = &mr.mesh {
                        let Some(parts_info) = self.ensure_rigged_model(path, assets) else {
                            continue;
                        };
                        if skinned.is_some() || has_bones {
                            skinned_entity_count += 1;
                        }
                        for (part_idx, (part_name, index_count, vertex_count, has_skin)) in
                            parts_info.into_iter().enumerate()
                        {
                            if !has_skin {
                                max_unskinned_vertices = max_unskinned_vertices.max(vertex_count);
                            }
                            let is_visor = part_name.eq_ignore_ascii_case("Visor");
                            let has_custom_emissive = mr.material.emissive[0] > 0.0
                                || mr.material.emissive[1] > 0.0
                                || mr.material.emissive[2] > 0.0;
                            let (emissive, emissive_strength, metallic, roughness) =
                                if is_visor && !has_custom_emissive {
                                    ([0.15, 0.92, 1.0], 3.2, 0.1, 0.12)
                                } else {
                                    (
                                        mr.material.emissive,
                                        mr.material.emissive_strength,
                                        mr.material.metallic,
                                        mr.material.roughness,
                                    )
                                };

                            let (aabb_min, aabb_max) = self
                                .rigged_models
                                .get(path)
                                .and_then(|r| r.cpu.meshes.get(part_idx))
                                .map(|(_, m)| (m.aabb.min, m.aabb.max))
                                .unwrap_or((Vec3::splat(-0.5), Vec3::splat(0.5)));

                            meshes.push(DrawMeshItem {
                                entity,
                                mesh_key: MeshKey::RiggedPart {
                                    path: path.clone(),
                                    part_index: part_idx,
                                },
                                model,
                                normal_matrix,
                                base_color: mr.material.base_color,
                                emissive,
                                emissive_strength,
                                metallic,
                                roughness,
                                cast_shadows: mr.cast_shadows,
                                is_selected: opts.selected_entity == Some(entity),
                                texture_path: texture_path.clone(),
                                material_graph_key: material_graph_key.clone(),
                                bone_slot,
                                is_skinned: has_bones && has_skin,
                                use_meshlets: mr.use_meshlets,
                                index_count,
                                aabb_min,
                                aabb_max,
                            });
                        }
                        continue;
                    }
                }

                let (mesh_key, index_count, vertex_count, has_skin, aabb_min, aabb_max) =
                    match &mr.mesh {
                        MeshSource::Primitive(kind) => {
                            let (ic, vc) = self
                                .primitive_meshes
                                .get(kind)
                                .map(|m| (m.index_count, m.vertex_count))
                                .unwrap_or((0, 0));
                            let (min_b, max_b) = self
                                .primitive_cpu_meshes
                                .get(kind)
                                .map(|m| (m.aabb.min, m.aabb.max))
                                .unwrap_or((Vec3::splat(-0.5), Vec3::splat(0.5)));
                            (MeshKey::Primitive(*kind), ic, vc, false, min_b, max_b)
                        }
                        MeshSource::Asset(path) => {
                            if let Some(dyn_key) = resolve_dynamic_key(&self.dynamic_meshes, path) {
                                let entry = &self.dynamic_meshes[dyn_key];
                                (
                                    MeshKey::Asset(dyn_key.to_string()),
                                    entry.gpu.index_count,
                                    entry.gpu.vertex_count,
                                    entry.gpu.skin_buffer.is_some(),
                                    entry.cpu.aabb.min,
                                    entry.cpu.aabb.max,
                                )
                            } else if let Some((ic, vc, skin)) =
                                self.ensure_asset_mesh(path, assets)
                            {
                                let (min_b, max_b) = self
                                    .asset_meshes
                                    .get(path)
                                    .map(|e| (e.cpu.aabb.min, e.cpu.aabb.max))
                                    .unwrap_or((Vec3::splat(-0.5), Vec3::splat(0.5)));
                                (MeshKey::Asset(path.clone()), ic, vc, skin, min_b, max_b)
                            } else {
                                continue;
                            }
                        }
                    };
                if index_count == 0 {
                    continue;
                }
                if !has_skin {
                    max_unskinned_vertices = max_unskinned_vertices.max(vertex_count);
                }
                if has_bones && has_skin {
                    skinned_entity_count += 1;
                }

                meshes.push(DrawMeshItem {
                    entity,
                    mesh_key,
                    model,
                    normal_matrix,
                    base_color: mr.material.base_color,
                    emissive: mr.material.emissive,
                    emissive_strength: mr.material.emissive_strength,
                    metallic: mr.material.metallic,
                    roughness: mr.material.roughness,
                    cast_shadows: mr.cast_shadows,
                    is_selected: opts.selected_entity == Some(entity),
                    texture_path,
                    material_graph_key,
                    bone_slot,
                    is_skinned: has_bones && has_skin,
                    use_meshlets: mr.use_meshlets,
                    index_count,
                    aabb_min,
                    aabb_max,
                });
            }
        }

        let mut sprites = Vec::new();
        let mut sprite_count = 0u32;
        for (entity, gt, sprite, active) in scene
            .world
            .query::<(hecs::Entity, &GlobalTransform, &Sprite2D, Option<&Active>)>()
            .iter()
        {
            if active.is_some_and(|a| !a.0) {
                continue;
            }
            let texture_path = sprite
                .texture
                .as_deref()
                .filter(|p| !p.is_empty())
                .and_then(|p| self.ensure_asset_texture(p, assets).then(|| p.to_string()));

            let world_z = gt.0.w_axis.z;
            let sx = sprite.size.x;
            let sy = sprite.size.y;
            let px = sprite.pivot.x;
            let py = sprite.pivot.y;
            let picking_model = gt.0
                * Mat4::from_translation(Vec3::new((0.5 - px) * sx, (0.5 - py) * sy, 0.0))
                * Mat4::from_scale(Vec3::new(sx, sy, 1.0));

            sprites.push(DrawSpriteItem {
                entity,
                model: gt.0,
                picking_model,
                color: sprite.color,
                uv_rect: sprite.uv_rect,
                size: [sx, sy],
                pivot: [px, py],
                flip_x: sprite.flip_x,
                flip_y: sprite.flip_y,
                z_order: sprite.z_order,
                world_z,
                is_selected: opts.selected_entity == Some(entity),
                tile_mask: None,
                texture_path,
            });
            sprite_count += 1;
        }

        // Extract auto-tiled Tilemap2D cells into instanced quads.
        let mut tile_count = 0u32;
        for (entity, gt, tilemap, active) in scene
            .world
            .query::<(hecs::Entity, &GlobalTransform, &Tilemap2D, Option<&Active>)>()
            .iter()
        {
            if active.is_some_and(|a| !a.0) || tilemap.tile_size <= 0.0 {
                continue;
            }
            let is_selected = opts.selected_entity == Some(entity);
            let ts = tilemap.tile_size;
            let world_z = gt.0.w_axis.z;

            for y in 0..tilemap.height {
                for x in 0..tilemap.width {
                    let tile_id = tilemap.get_tile(x, y);
                    if tile_id == 0 {
                        continue;
                    }
                    let Some(def) = tilemap.palette.get((tile_id - 1) as usize) else {
                        continue;
                    };
                    let idx = (y as usize)
                        .saturating_mul(tilemap.width as usize)
                        .saturating_add(x as usize);
                    let mask = tilemap.auto_tile_masks.get(idx).copied().unwrap_or(0);
                    let center = tilemap.tile_to_local_center(x, y);
                    let tile_model = gt.0 * Mat4::from_translation(Vec3::new(center.x, center.y, 0.0));
                    let picking_model = tile_model * Mat4::from_scale(Vec3::new(ts, ts, 1.0));

                    sprites.push(DrawSpriteItem {
                        entity,
                        model: tile_model,
                        picking_model,
                        color: def.color,
                        uv_rect: [0.0, 0.0, 1.0, 1.0],
                        size: [ts, ts],
                        pivot: [0.5, 0.5],
                        flip_x: false,
                        flip_y: false,
                        z_order: tilemap.z_order,
                        world_z,
                        is_selected,
                        tile_mask: Some(mask),
                        texture_path: None,
                    });
                    tile_count += 1;
                }
            }
        }

        // Back-to-front ordering: z_order first, then world Z.
        sprites.sort_by(|a, b| {
            a.z_order
                .cmp(&b.z_order)
                .then_with(|| a.world_z.partial_cmp(&b.world_z).unwrap_or(std::cmp::Ordering::Equal))
        });

        DrawLists {
            meshes,
            sprites,
            sprite_count,
            tile_count,
            skinned_entity_count,
            bone_palettes,
            max_unskinned_vertices,
        }
    }

    fn ensure_material_graph_key(&mut self, key: &str, assets: &AssetServer) -> Option<String> {
        if self.material_graph_hashes.contains_key(key) {
            return Some(key.to_string());
        }
        if self.failed_material_graphs.contains(key) {
            return None;
        }
        let resolved = assets.resolve_path(key);
        match MaterialGraph::load_ron(&resolved) {
            Ok(graph) => match self.register_material_graph(key, &graph) {
                Ok(()) => Some(key.to_string()),
                Err(err) => {
                    tracing::warn!("Failed to compile material graph '{key}': {err}");
                    self.failed_material_graphs.insert(key.to_string());
                    None
                }
            },
            Err(err) => {
                tracing::warn!(
                    "Failed to load material graph '{key}' ({}): {err}",
                    resolved.display()
                );
                self.failed_material_graphs.insert(key.to_string());
                None
            }
        }
    }

    fn ensure_asset_mesh(
        &mut self,
        path: &str,
        assets: &mut AssetServer,
    ) -> Option<(u32, u32, bool)> {
        if let Some(dyn_key) = resolve_dynamic_key(&self.dynamic_meshes, path) {
            let gpu = &self.dynamic_meshes[dyn_key].gpu;
            return Some((gpu.index_count, gpu.vertex_count, gpu.skin_buffer.is_some()));
        }
        let cpu = match assets.load_mesh(path) {
            Ok(m) => {
                self.failed_mesh_paths.remove(path);
                m
            }
            Err(err) => {
                if self.failed_mesh_paths.insert(path.to_string()) {
                    tracing::warn!("Failed to load mesh asset '{path}': {err}");
                }
                return self.asset_meshes.get(path).map(|e| {
                    (
                        e.gpu.index_count,
                        e.gpu.vertex_count,
                        e.gpu.skin_buffer.is_some(),
                    )
                });
            }
        };

        if let Some(entry) = self.asset_meshes.get(path) {
            if Arc::ptr_eq(&entry.cpu, &cpu) {
                return Some((
                    entry.gpu.index_count,
                    entry.gpu.vertex_count,
                    entry.gpu.skin_buffer.is_some(),
                ));
            }
        }

        let gpu = upload_gpu_mesh(&self.device, &cpu, path);
        let info = (gpu.index_count, gpu.vertex_count, gpu.skin_buffer.is_some());
        self.asset_meshes
            .insert(path.to_string(), CachedAssetMesh { cpu, gpu });
        Some(info)
    }

    fn ensure_rigged_model(
        &mut self,
        path: &str,
        assets: &mut AssetServer,
    ) -> Option<Vec<(String, u32, u32, bool)>> {
        let cpu = if path == BUILTIN_RIGGED_BIPED {
            assets.load_rigged_biped()
        } else {
            match assets.load_rigged_model(path) {
                Ok(m) => {
                    self.failed_rigged_paths.remove(path);
                    m
                }
                Err(err) => {
                    if self.failed_rigged_paths.insert(path.to_string()) {
                        tracing::warn!("Failed to load rigged model '{path}': {err}");
                    }
                    return self.rigged_models.get(path).map(|entry| {
                        entry
                            .parts
                            .iter()
                            .map(|(n, g)| {
                                (n.clone(), g.index_count, g.vertex_count, g.skin_buffer.is_some())
                            })
                            .collect()
                    });
                }
            }
        };

        if let Some(entry) = self.rigged_models.get(path) {
            if Arc::ptr_eq(&entry.cpu, &cpu) {
                return Some(
                    entry
                        .parts
                        .iter()
                        .map(|(n, g)| {
                            (n.clone(), g.index_count, g.vertex_count, g.skin_buffer.is_some())
                        })
                        .collect(),
                );
            }
        }

        let mut parts = Vec::with_capacity(cpu.meshes.len());
        let mut info = Vec::with_capacity(cpu.meshes.len());
        for (name, mesh_data) in &cpu.meshes {
            let gpu = upload_gpu_mesh(&self.device, mesh_data, &format!("{path}::{name}"));
            info.push((
                name.clone(),
                gpu.index_count,
                gpu.vertex_count,
                gpu.skin_buffer.is_some(),
            ));
            parts.push((name.clone(), gpu));
        }

        self.rigged_models
            .insert(path.to_string(), CachedRiggedModel { cpu, parts });
        Some(info)
    }

    fn ensure_asset_texture(&mut self, path: &str, assets: &mut AssetServer) -> bool {
        let cpu = match assets.load_texture(path, true) {
            Ok(t) => {
                self.failed_texture_paths.remove(path);
                t
            }
            Err(err) => {
                if self.failed_texture_paths.insert(path.to_string()) {
                    tracing::warn!(
                        "Failed to load texture asset '{path}', using white fallback: {err}"
                    );
                }
                return false;
            }
        };

        if let Some(entry) = self.asset_textures.get(path) {
            if Arc::ptr_eq(&entry.cpu, &cpu) {
                return true;
            }
        }

        let sampler = if path.starts_with("builtin://") {
            &self.clamp_sampler
        } else {
            &self.linear_sampler
        };
        let gpu = upload_gpu_texture(
            &self.device,
            &self.queue,
            &self.texture_bgl,
            sampler,
            &cpu,
            path,
        );
        self.asset_textures
            .insert(path.to_string(), CachedAssetTexture { cpu, gpu });
        true
    }

    fn resolve_gpu_mesh(&self, key: &MeshKey) -> Option<&GpuMesh> {
        match key {
            MeshKey::Primitive(kind) => self.primitive_meshes.get(kind),
            MeshKey::Asset(path) => resolve_dynamic_key(&self.dynamic_meshes, path)
                .map(|k| &self.dynamic_meshes[k].gpu)
                .or_else(|| self.asset_meshes.get(path).map(|c| &c.gpu)),
            MeshKey::RiggedPart { path, part_index } => self
                .rigged_models
                .get(path)
                .and_then(|r| r.parts.get(*part_index))
                .map(|(_, gpu)| gpu),
        }
    }

    fn resolve_texture_bind_group(&self, path: Option<&str>) -> &wgpu::BindGroup {
        path.and_then(|p| self.asset_textures.get(p))
            .map(|c| &c.gpu.bind_group)
            .unwrap_or(&self.white_texture.bind_group)
    }

    fn ensure_object_capacity(&mut self, needed: usize) {
        if needed <= self.object_capacity {
            return;
        }
        let next_cap = needed.next_power_of_two().max(self.object_capacity * 2);
        self.object_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether object uniform ring"),
            size: next_cap as u64 * OBJECT_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.object_bg =
            create_object_bind_group(&self.device, &self.object_bgl, &self.object_buffer);
        self.object_capacity = next_cap;
    }

    fn ensure_bone_capacity(&mut self, needed: usize) {
        if needed <= self.bone_capacity {
            return;
        }
        let next_cap = needed.next_power_of_two().max(self.bone_capacity * 2);
        self.bone_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether bone palette ring"),
            size: next_cap as u64 * BONE_PALETTE_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.bone_bg = create_bone_bind_group(&self.device, &self.bone_bgl, &self.bone_buffer);
        self.bone_capacity = next_cap;
    }

    fn ensure_fallback_skin_capacity(&mut self, needed_vertices: u32) {
        if needed_vertices <= self.fallback_skin_capacity {
            return;
        }
        let next_cap = needed_vertices
            .next_power_of_two()
            .max(self.fallback_skin_capacity.saturating_mul(2));
        self.fallback_skin_buffer = create_fallback_skin_buffer(&self.device, next_cap);
        self.fallback_skin_capacity = next_cap;
    }

    fn ensure_sprite_capacity(&mut self, needed: usize) {
        if needed <= self.sprite_capacity {
            return;
        }
        let next_cap = needed.next_power_of_two().max(self.sprite_capacity * 2);
        self.sprite_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether sprite instances"),
            size: (next_cap * std::mem::size_of::<SpriteInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.sprite_capacity = next_cap;
    }

    fn ensure_cull_capacity(&mut self, needed: usize) {
        if needed <= self.cull_params_capacity {
            return;
        }
        let next_cap = needed.next_power_of_two().max(self.cull_params_capacity * 2);
        self.cull_params_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether cull params ring"),
            size: next_cap as u64 * CULL_PARAMS_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.cull_frame_bg = create_cull_frame_bind_group(
            &self.device,
            &self.cull_frame_bgl,
            &self.cull_params_buffer,
            &self.hiz.full_view,
        );
        self.cull_params_capacity = next_cap;
    }

    fn ensure_indirect_capacity(&mut self, needed: usize) {
        if needed <= self.meshlet_indirect_capacity {
            return;
        }
        let next_cap = needed
            .next_power_of_two()
            .max(self.meshlet_indirect_capacity * 2);
        self.meshlet_indirect_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether meshlet indirect args"),
            size: next_cap as u64 * INDIRECT_ARGS_STRIDE,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | if cfg!(test) {
                    wgpu::BufferUsages::COPY_SRC
                } else {
                    wgpu::BufferUsages::empty()
                },
            mapped_at_creation: false,
        });
        self.cull_indirect_bg = create_cull_indirect_bind_group(
            &self.device,
            &self.cull_indirect_bgl,
            &self.meshlet_indirect_buffer,
        );
        self.meshlet_indirect_capacity = next_cap;
    }

    fn ensure_meshlet_mesh(&mut self, key: &MeshKey) -> bool {
        if self.meshlet_meshes.contains_key(key) {
            return true;
        }
        let cpu_src: Option<MeshData> = match key {
            MeshKey::Primitive(kind) => self.primitive_cpu_meshes.get(kind).cloned(),
            MeshKey::Asset(path) => resolve_dynamic_key(&self.dynamic_meshes, path)
                .map(|k| self.dynamic_meshes[k].cpu.clone())
                .or_else(|| self.asset_meshes.get(path).map(|e| (*e.cpu).clone())),
            MeshKey::RiggedPart { path, part_index } => self
                .rigged_models
                .get(path)
                .and_then(|r| r.cpu.meshes.get(*part_index))
                .map(|(_, m)| m.clone()),
        };
        let Some(mesh_data) = cpu_src else {
            return false;
        };
        let meshlet_mesh = match build_meshlet_mesh(&mesh_data, &MeshletBuildConfig::default()) {
            Ok(m) => m,
            Err(err) => {
                tracing::warn!("Failed to build meshlets for {key:?}: {err}");
                return false;
            }
        };

        let vertex_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("aether meshlet vb"),
                contents: bytemuck::cast_slice(&meshlet_mesh.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let index_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("aether meshlet ib"),
                contents: bytemuck::cast_slice(&meshlet_mesh.meshlet_indices),
                usage: wgpu::BufferUsages::INDEX,
            });
        let meshlets_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("aether meshlet descriptors"),
                contents: bytemuck::cast_slice(&meshlet_mesh.meshlets),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let bounds_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("aether meshlet bounds"),
                contents: bytemuck::cast_slice(&meshlet_mesh.bounds),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let meshlet_data_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("aether meshlet data bg"),
            layout: &self.meshlet_data_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: meshlets_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bounds_buffer.as_entire_binding(),
                },
            ],
        });

        self.meshlet_meshes.insert(
            key.clone(),
            GpuMeshletMesh {
                cpu: meshlet_mesh,
                vertex_buffer,
                index_buffer,
                _meshlets_buffer: meshlets_buffer,
                _bounds_buffer: bounds_buffer,
                meshlet_data_bg,
            },
        );
        true
    }

    fn resolve_fx_asset(
        &mut self,
        emitter: &ParticleEmitterComponent,
        assets: &AssetServer,
    ) -> Option<(String, FxSystemAsset)> {
        if !emitter.asset_path.is_empty() {
            if let Some(asset) = self.fx_systems.get(&emitter.asset_path) {
                return Some((emitter.asset_path.clone(), asset.clone()));
            }
            if !self.failed_fx_paths.contains(&emitter.asset_path) {
                let resolved = assets.resolve_path(&emitter.asset_path);
                match FxSystemAsset::load_ron(&resolved) {
                    Ok(asset) => {
                        self.fx_systems
                            .insert(emitter.asset_path.clone(), asset.clone());
                        return Some((emitter.asset_path.clone(), asset));
                    }
                    Err(err) => {
                        tracing::warn!(
                            "Failed to load FX asset '{}' ({}): {err}",
                            emitter.asset_path,
                            resolved.display()
                        );
                        self.failed_fx_paths.insert(emitter.asset_path.clone());
                    }
                }
            }
        }
        if let Some(preset_name) = &emitter.preset_fallback {
            if let Some(preset) = FxSystemAsset::preset_by_name(preset_name) {
                let key = format!("preset::{preset_name}");
                return Some((key, preset));
            }
        }
        None
    }

    fn prepare_particles(
        &mut self,
        scene: &Scene,
        assets: &AssetServer,
        delta_time: f32,
        enabled: bool,
    ) -> (Vec<u64>, Vec<u64>, u32) {
        if !enabled {
            return (Vec::new(), Vec::new(), 0);
        }

        let dt = delta_time.clamp(0.0, 0.25);
        let mut draw_keys = Vec::new();
        let mut sim_keys = Vec::new();
        let mut seen = HashSet::new();
        let mut total_active = 0u32;

        // Collect emitter metadata first so we can mutably borrow self for caching.
        let mut entries = Vec::new();
        for (entity, gt, em, active) in scene
            .world
            .query::<(
                hecs::Entity,
                &GlobalTransform,
                &ParticleEmitterComponent,
                Option<&Active>,
            )>()
            .iter()
        {
            if active.is_some_and(|a| !a.0) {
                continue;
            }
            entries.push((entity.to_bits().get(), gt.0.w_axis.truncate(), em.clone()));
        }

        for (key, pos, em) in entries {
            let Some((asset_key, asset)) = self.resolve_fx_asset(&em, assets) else {
                continue;
            };
            let max_particles = asset.max_particles.clamp(1, aether_fx::MAX_PARTICLES_PER_EMITTER);
            seen.insert(key);

            let needs_init = match self.particle_emitters.get(&key) {
                Some(existing) => {
                    existing.asset_key != asset_key
                        || existing.max_particles != max_particles
                        || existing.seed != em.seed
                }
                None => true,
            };
            if needs_init {
                let initial = init_particles_cpu(max_particles, em.seed);
                let particle_buffer =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("aether fx particle buffer"),
                            contents: bytemuck::cast_slice(&initial),
                            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        });
                let params_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("aether fx emitter params"),
                    size: std::mem::size_of::<GpuEmitterParams>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let sim_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("aether fx sim bg"),
                    layout: &self.particles_sim_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: particle_buffer.as_entire_binding(),
                        },
                    ],
                });
                let render_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("aether fx render bg"),
                    layout: &self.particles_render_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: particle_buffer.as_entire_binding(),
                        },
                    ],
                });
                self.particle_emitters.insert(
                    key,
                    GpuParticleEmitter {
                        asset_key,
                        max_particles,
                        blend_mode: asset.blend_mode,
                        elapsed: 0.0,
                        seed: em.seed,
                        cpu_mirror: initial,
                        _particle_buffer: particle_buffer,
                        params_buffer,
                        sim_bg,
                        render_bg,
                        active_count: 0,
                    },
                );
            }

            if let Some(state) = self.particle_emitters.get_mut(&key) {
                state.blend_mode = asset.blend_mode;
                let step_dt = if em.playing { dt } else { 0.0 };
                if em.playing && step_dt > 0.0 {
                    state.elapsed += step_dt;
                    let params = asset.compile_gpu_params(
                        pos,
                        step_dt,
                        state.elapsed,
                        em.seed,
                        em.intensity_scale,
                    );
                    self.queue
                        .write_buffer(&state.params_buffer, 0, bytemuck::bytes_of(&params));
                    step_particles_cpu(&mut state.cpu_mirror, &params);
                    state.active_count = state
                        .cpu_mirror
                        .iter()
                        .filter(|p| p.is_alive())
                        .count() as u32;
                    sim_keys.push(key);
                } else {
                    let params = asset.compile_gpu_params(
                        pos,
                        0.0,
                        state.elapsed,
                        em.seed,
                        em.intensity_scale,
                    );
                    self.queue
                        .write_buffer(&state.params_buffer, 0, bytemuck::bytes_of(&params));
                }
                total_active += state.active_count;
                draw_keys.push(key);
            }
        }

        // Remove stale emitters no longer present in the active scene.
        self.particle_emitters.retain(|k, _| seen.contains(k));
        (draw_keys, sim_keys, total_active)
    }

    fn encode_particle_draws<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        keys: &[u64],
        stats: &mut RenderStats,
    ) {
        pass.set_bind_group(0, &self.camera_bg, &[]);
        for &key in keys {
            let Some(emitter) = self.particle_emitters.get(&key) else {
                continue;
            };
            let pipeline = match emitter.blend_mode {
                FxBlendMode::Additive => &self.particles_additive_pipeline,
                FxBlendMode::AlphaBlend => &self.particles_alpha_pipeline,
            };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(1, &emitter.render_bg, &[]);
            pass.draw(0..(emitter.max_particles * 6), 0..1);
            stats.draw_calls += 1;
            stats.triangles += emitter.active_count * 2;
        }
    }

    fn encode_hiz_build(&mut self, encoder: &mut wgpu::CommandEncoder, clear: bool) {
        let params =
            create_hiz_dispatch_params(self.hiz.width, self.hiz.height, self.width, self.height, clear);
        for (mip, p) in params.iter().enumerate() {
            self.queue.write_buffer(
                &self.hiz_params_buffer,
                mip as u64 * HIZ_PARAMS_STRIDE,
                bytemuck::bytes_of(p),
            );
        }

        // Separate compute pass per mip guarantees no intra-pass storage/sampled resource aliasing.
        {
            let ts = self.gpu_profiler.compute_pass_writes("HiZBuild");
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("aether hiz mip0"),
                timestamp_writes: ts,
            });
            cpass.set_pipeline(&self.hiz_from_depth_pipeline);
            cpass.set_bind_group(0, &self.hiz.from_depth_bgs, &[0]);
            cpass.dispatch_workgroups(params[0].info[0].div_ceil(8), params[0].info[1].div_ceil(8), 1);
        }
        for mip in 1..HIZ_MIPS as usize {
            let ts = self.gpu_profiler.compute_pass_writes("HiZBuild");
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("aether hiz downsample"),
                timestamp_writes: ts,
            });
            cpass.set_pipeline(&self.hiz_downsample_pipeline);
            cpass.set_bind_group(
                0,
                &self.hiz.downsample_bgs[mip - 1],
                &[(mip as u32) * (HIZ_PARAMS_STRIDE as u32)],
            );
            cpass.dispatch_workgroups(
                params[mip].info[0].div_ceil(8),
                params[mip].info[1].div_ceil(8),
                1,
            );
        }
    }

    #[cfg(test)]
    pub(crate) fn debug_readback_indirect_args(&self, count: usize) -> Vec<[u32; 5]> {
        let size = (count as u64) * INDIRECT_ARGS_STRIDE;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diag indirect staging"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(&self.meshlet_indirect_buffer, 0, &staging, 0, size);
        self.queue.submit(std::iter::once(encoder.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range().unwrap();
        let out: Vec<[u32; 5]> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        out
    }
}

fn gather_lights(scene: &Scene, shading_mode: ShadingMode) -> (LightUniform, u32, Vec3, bool) {
    let default_sun_to = Vec3::new(0.45, 0.72, 0.52).normalize();
    let mut uniform = LightUniform {
        header: [0, shading_mode.as_u32(), 0, 0],
        lights: [GpuLight {
            pos_type: [0.0; 4],
            dir_range: [0.0, -1.0, 0.0, 10.0],
            color_int: [0.0; 4],
            spot_params: [1.0, 0.9, 0.0, 0.0],
        }; MAX_LIGHTS],
    };

    let mut count = 0usize;
    let mut sun_dir = default_sun_to;
    let mut has_shadow = false;

    for (_, gt, light, active) in scene
        .world
        .query::<(hecs::Entity, &GlobalTransform, &LightComponent, Option<&Active>)>()
        .iter()
    {
        if active.is_some_and(|a| !a.0) {
            continue;
        }
        if count >= MAX_LIGHTS {
            break;
        }

        let pos = gt.0.w_axis.truncate();
        let light_forward = gt
            .0
            .transform_vector3(Vec3::NEG_Z)
            .normalize_or(Vec3::new(-0.45, -0.72, -0.52).normalize());

        let (kind_id, range, cos_inner, cos_outer, casts_shadow) = match light.kind {
            LightKind::Directional => {
                let first_shadow = !has_shadow && light.cast_shadows;
                if !has_shadow {
                    sun_dir = (-light_forward).normalize_or(default_sun_to);
                }
                if first_shadow {
                    has_shadow = true;
                }
                (0.0, 0.0, 1.0, 0.0, if first_shadow { 1.0 } else { 0.0 })
            }
            LightKind::Point { range } => (1.0, range.max(0.01), 1.0, 0.0, 0.0),
            LightKind::Spot {
                range,
                inner_deg,
                outer_deg,
            } => {
                let outer = outer_deg.clamp(0.1, 89.9);
                let inner = inner_deg.clamp(0.0, outer);
                (
                    2.0,
                    range.max(0.01),
                    inner.to_radians().cos(),
                    outer.to_radians().cos(),
                    0.0,
                )
            }
        };

        uniform.lights[count] = GpuLight {
            pos_type: [pos.x, pos.y, pos.z, kind_id],
            dir_range: [light_forward.x, light_forward.y, light_forward.z, range],
            color_int: [
                light.color[0],
                light.color[1],
                light.color[2],
                light.intensity.max(0.0),
            ],
            spot_params: [cos_inner, cos_outer, casts_shadow, 0.0],
        };
        count += 1;
    }

    let scene_light_count = count as u32;
    if count == 0 {
        let fill_dir = -default_sun_to;
        uniform.lights[0] = GpuLight {
            pos_type: [0.0, 0.0, 0.0, 0.0],
            dir_range: [fill_dir.x, fill_dir.y, fill_dir.z, 0.0],
            color_int: [1.0, 0.97, 0.92, 1.2],
            spot_params: [1.0, 0.0, 0.0, 0.0],
        };
        uniform.header[0] = 1;
    } else {
        uniform.header[0] = scene_light_count;
    }
    uniform.header[2] = if has_shadow { 1 } else { 0 };

    (uniform, scene_light_count, sun_dir, has_shadow)
}

fn gather_lights_2d(scene: &Scene) -> (Light2DBuffer, u32) {
    let mut buffer = Light2DBuffer {
        header: [0; 4],
        lights: [GpuLight2D {
            pos_kind: [0.0; 4],
            color_int: [0.0; 4],
            params: [1.0, 1.0, 0.0, 0.0],
        }; MAX_LIGHTS_2D],
    };

    let mut count = 0usize;
    for (_, gt, light, active) in scene
        .world
        .query::<(hecs::Entity, &GlobalTransform, &Light2D, Option<&Active>)>()
        .iter()
    {
        if active.is_some_and(|a| !a.0) {
            continue;
        }
        if count >= MAX_LIGHTS_2D {
            break;
        }
        let pos = gt.0.w_axis.truncate();
        let (kind_id, dir_x, dir_y, cos_cone) = match light.kind {
            Light2DKind::Point => (0.0, 1.0, 0.0, -1.0),
            Light2DKind::Spot {
                direction_deg,
                cone_deg,
            } => {
                let rad = direction_deg.to_radians();
                let world_dir = gt
                    .0
                    .transform_vector3(Vec3::new(rad.cos(), rad.sin(), 0.0))
                    .truncate()
                    .normalize_or(vec2_from_angle(rad));
                let cos_half = (cone_deg * 0.5).clamp(0.5, 90.0).to_radians().cos();
                (1.0, world_dir.x, world_dir.y, cos_half)
            }
            Light2DKind::Ambient => (2.0, 1.0, 0.0, -1.0),
        };
        buffer.lights[count] = GpuLight2D {
            pos_kind: [pos.x, pos.y, kind_id, light.radius.max(0.01)],
            color_int: [
                light.color[0],
                light.color[1],
                light.color[2],
                light.intensity.max(0.0),
            ],
            params: [light.falloff.max(0.05), dir_x, dir_y, cos_cone],
        };
        count += 1;
    }

    buffer.header[0] = count as u32;
    (buffer, count as u32)
}

fn vec2_from_angle(rad: f32) -> glam::Vec2 {
    glam::Vec2::new(rad.cos(), rad.sin())
}

/// Computes 3 stabilized orthographic light-space cascade view-projection matrices from camera frustum slices.
fn compute_csm_matrices(
    camera: &ViewportCamera,
    aspect: f32,
    sun_dir_to_light: Vec3,
) -> ([Mat4; SHADOW_CASCADES as usize], [f32; 3]) {
    let near = camera.near.max(0.05);
    let far_eff = camera.far.min(85.0).max(near + 12.0);
    let s1 = (far_eff * 0.12).clamp(near + 2.0, 12.0);
    let s2 = (far_eff * 0.33).clamp(s1 + 4.0, 32.0);
    let s3 = far_eff.max(s2 + 8.0);
    let splits = [s1, s2, s3];
    let depths = [near, s1, s2, s3];

    let dir = sun_dir_to_light.normalize_or(Vec3::new(0.45, 0.72, 0.52).normalize());
    let up = if dir.dot(Vec3::Y).abs() > 0.98 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let inv_view = camera.view_matrix().inverse();

    let mut mats = [Mat4::IDENTITY; SHADOW_CASCADES as usize];
    for i in 0..(SHADOW_CASCADES as usize) {
        let d0 = depths[i];
        let d1 = depths[i + 1];
        let corners = frustum_slice_world_corners(camera, aspect, inv_view, d0, d1);

        let mut center = Vec3::ZERO;
        for c in corners {
            center += c;
        }
        center /= 8.0;

        let mut radius = 0.0f32;
        for c in corners {
            radius = radius.max((c - center).length());
        }
        radius = radius.max(2.0);

        // Snap cascade center to shadow-map texels in light space to prevent shimmering.
        let light_view_raw = glam::camera::rh::view::look_at_mat4(center + dir * (radius + 32.0), center, up);
        let center_ls = light_view_raw.transform_point3(center);
        let texel_world = (2.0 * radius) / SHADOW_MAP_SIZE as f32;
        let snapped_x = (center_ls.x / texel_world).round() * texel_world;
        let snapped_y = (center_ls.y / texel_world).round() * texel_world;
        let delta_ls = Vec3::new(snapped_x - center_ls.x, snapped_y - center_ls.y, 0.0);
        let snapped_center = center + light_view_raw.inverse().transform_vector3(delta_ls);

        let back_dist = radius * 2.0 + 40.0;
        let eye = snapped_center + dir * back_dist;
        let view = glam::camera::rh::view::look_at_mat4(eye, snapped_center, up);
        let proj = glam::camera::rh::proj::directx::orthographic(
            -radius,
            radius,
            -radius,
            radius,
            0.5,
            back_dist + radius * 2.0 + 40.0,
        );
        mats[i] = proj * view;
    }

    (mats, splits)
}

fn frustum_slice_world_corners(
    camera: &ViewportCamera,
    aspect: f32,
    inv_view: Mat4,
    d0: f32,
    d1: f32,
) -> [Vec3; 8] {
    let aspect = aspect.max(1e-4);
    let (h0, w0, h1, w1) = if camera.ortho {
        let h = camera.ortho_size.max(0.01) * 0.5;
        let w = h * aspect;
        (h, w, h, w)
    } else {
        let tan_half = (camera.fov_y_deg.clamp(1.0, 170.0).to_radians() * 0.5).tan();
        let h0 = d0 * tan_half;
        let h1 = d1 * tan_half;
        (h0, h0 * aspect, h1, h1 * aspect)
    };

    let view_corners = [
        Vec3::new(-w0, -h0, -d0),
        Vec3::new(w0, -h0, -d0),
        Vec3::new(w0, h0, -d0),
        Vec3::new(-w0, h0, -d0),
        Vec3::new(-w1, -h1, -d1),
        Vec3::new(w1, -h1, -d1),
        Vec3::new(w1, h1, -d1),
        Vec3::new(-w1, h1, -d1),
    ];

    std::array::from_fn(|i| inv_view.transform_point3(view_corners[i]))
}

fn build_primitive(kind: PrimitiveKind) -> MeshData {
    match kind {
        PrimitiveKind::Cube => create_cube(1.0),
        PrimitiveKind::Sphere => create_uv_sphere(0.5, 24, 32),
        PrimitiveKind::Plane => create_plane(1.0, 1.0, 1),
        PrimitiveKind::Cylinder => create_cylinder(0.5, 1.0, 24),
        PrimitiveKind::Capsule => create_capsule(0.5, 0.5, 24),
        PrimitiveKind::Torus => create_torus(0.5, 0.18, 32, 16),
        PrimitiveKind::Quad => create_quad(1.0, 1.0),
    }
}

fn create_fallback_skin_buffer(device: &wgpu::Device, vertex_capacity: u32) -> wgpu::Buffer {
    let data = vec![SkinVertexData::default(); vertex_capacity.max(1) as usize];
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("aether fallback rigid skin vb"),
        contents: bytemuck::cast_slice(&data),
        usage: wgpu::BufferUsages::VERTEX,
    })
}

fn upload_gpu_mesh(device: &wgpu::Device, mesh: &MeshData, label: &str) -> GpuMesh {
    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("aether mesh vb: {label}")),
        contents: bytemuck::cast_slice(&mesh.vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let skin_buffer = mesh.skin.as_ref().and_then(|skin| {
        if skin.len() >= mesh.vertices.len() && !skin.is_empty() {
            Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("aether mesh skin vb: {label}")),
                    contents: bytemuck::cast_slice(skin),
                    usage: wgpu::BufferUsages::VERTEX,
                }),
            )
        } else {
            None
        }
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("aether mesh ib: {label}")),
        contents: bytemuck::cast_slice(&mesh.indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    GpuMesh {
        vertex_buffer,
        skin_buffer,
        index_buffer,
        index_count: mesh.indices.len() as u32,
        vertex_count: mesh.vertices.len() as u32,
    }
}

fn upload_gpu_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    tex: &TextureData,
    label: &str,
) -> GpuTexture {
    let format = if tex.srgb {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };
    let size = wgpu::Extent3d {
        width: tex.width.max(1),
        height: tex.height.max(1),
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(&format!("aether tex: {label}")),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &tex.rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * size.width),
            rows_per_image: Some(size.height),
        },
        size,
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&format!("aether tex bg: {label}")),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    GpuTexture {
        _texture: texture,
        _view: view,
        bind_group,
    }
}

fn create_color_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
    label: &str,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn create_depth_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    usage: wgpu::TextureUsages,
    label: &str,
) -> (wgpu::Texture, wgpu::TextureView) {
    create_color_target(device, width, height, DEPTH_FORMAT, usage, label)
}

fn create_shadow_csm_targets(
    device: &wgpu::Device,
    size: u32,
    cascades: u32,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    [wgpu::TextureView; SHADOW_CASCADES as usize],
) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("aether shadow csm array"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: cascades,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let array_view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("aether shadow csm array view"),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        base_array_layer: 0,
        array_layer_count: Some(cascades),
        ..Default::default()
    });
    let layer_views = std::array::from_fn(|i| {
        texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("aether shadow csm layer view"),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: i as u32,
            array_layer_count: Some(1),
            ..Default::default()
        })
    });
    (texture, array_view, layer_views)
}

fn create_object_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("aether object bg"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size: NonZeroU64::new(OBJECT_STRIDE),
            }),
        }],
    })
}

fn create_bone_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("aether bone bg"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size: NonZeroU64::new(BONE_PALETTE_STRIDE),
            }),
        }],
    })
}

fn create_ssao_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    camera_buffer: &wgpu::Buffer,
    depth_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("aether ssao bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(depth_view),
            },
        ],
    })
}

fn build_sdf_proxies(meshes: &[DrawMeshItem]) -> SdfProxyBuffer {
    let mut candidates: Vec<(f32, GpuSdfProxy)> = Vec::with_capacity(meshes.len());
    for item in meshes {
        let em_mag = item.emissive[0].max(item.emissive[1]).max(item.emissive[2])
            * item.emissive_strength.max(0.0);
        let center_local = (item.aabb_min + item.aabb_max) * 0.5;
        let half_local = (item.aabb_max - item.aabb_min) * 0.5;
        let scale = Vec3::new(
            item.model.x_axis.truncate().length(),
            item.model.y_axis.truncate().length(),
            item.model.z_axis.truncate().length(),
        )
        .abs();
        let half_world = (half_local * scale).max(Vec3::splat(0.05));
        let max_extent = half_world.x.max(half_world.y).max(half_world.z);
        // Skip very flat huge floors unless emissive so SDFGI concentrates bounce on hero props.
        if em_mag < 0.05 && max_extent > 8.0 && half_world.y < 0.25 {
            continue;
        }
        let world_center = item.model.transform_point3(center_local);
        let radius = half_world.length().max(0.1);
        let is_box = matches!(item.mesh_key, MeshKey::Primitive(PrimitiveKind::Cube));
        let bounce_rgb = [
            (item.base_color[0] * 0.55 + item.emissive[0] * item.emissive_strength).min(8.0),
            (item.base_color[1] * 0.55 + item.emissive[1] * item.emissive_strength).min(8.0),
            (item.base_color[2] * 0.55 + item.emissive[2] * item.emissive_strength).min(8.0),
        ];
        let color_sat = (bounce_rgb[0].max(bounce_rgb[1]).max(bounce_rgb[2])
            - bounce_rgb[0].min(bounce_rgb[1]).min(bounce_rgb[2]))
        .max(0.0);
        let priority = em_mag * 10.0 + color_sat * 2.0 + (1.0 / (1.0 + max_extent * 0.2));
        let intensity = (0.35 + em_mag * 0.35).clamp(0.1, 3.0);

        candidates.push((
            priority,
            GpuSdfProxy {
                center_radius: [world_center.x, world_center.y, world_center.z, radius],
                extents_kind: [
                    half_world.x,
                    half_world.y,
                    half_world.z,
                    if is_box { 1.0 } else { 0.0 },
                ],
                color_emissive: [bounce_rgb[0], bounce_rgb[1], bounce_rgb[2], intensity],
            },
        ));
    }

    candidates.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut buf = SdfProxyBuffer {
        header: [0; 4],
        proxies: [GpuSdfProxy {
            center_radius: [0.0; 4],
            extents_kind: [0.0; 4],
            color_emissive: [0.0; 4],
        }; MAX_SDF_PROXIES],
    };
    let count = candidates.len().min(MAX_SDF_PROXIES);
    for (i, (_, proxy)) in candidates.into_iter().take(count).enumerate() {
        buf.proxies[i] = proxy;
    }
    buf.header[0] = count as u32;
    buf
}

fn create_gbuffer_read_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    albedo_view: &wgpu::TextureView,
    normal_view: &wgpu::TextureView,
    emissive_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("aether gbuffer read bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(albedo_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(normal_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(emissive_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(depth_view),
            },
        ],
    })
}

fn create_cull_frame_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    cull_params_buffer: &wgpu::Buffer,
    hiz_full_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("aether cull frame bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: cull_params_buffer,
                    offset: 0,
                    size: NonZeroU64::new(CULL_PARAMS_STRIDE),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(hiz_full_view),
            },
        ],
    })
}

fn create_cull_indirect_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    indirect_buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("aether cull indirect bg"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: indirect_buffer.as_entire_binding(),
        }],
    })
}

fn create_ssgi_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    camera_buffer: &wgpu::Buffer,
    hdr_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    depth_view: &wgpu::TextureView,
    sdf_proxy_buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("aether ssgi_sdfgi bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: sdf_proxy_buffer.as_entire_binding(),
            },
        ],
    })
}

fn create_fog_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    camera_buffer: &wgpu::Buffer,
    light_buffer: &wgpu::Buffer,
    shadow_array_view: &wgpu::TextureView,
    shadow_sampler: &wgpu::Sampler,
    depth_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("aether volumetric fog bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: light_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(shadow_array_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(shadow_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(depth_view),
            },
        ],
    })
}

fn create_bloom_extract_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    hdr_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    camera_buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("aether bloom extract bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: camera_buffer.as_entire_binding(),
            },
        ],
    })
}

fn create_bloom_blur_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    blur_buffer: &wgpu::Buffer,
    src_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    label: &str,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: blur_buffer,
                    offset: 0,
                    size: NonZeroU64::new(BLUR_PARAM_STRIDE),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(src_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn create_tonemap_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    camera_buffer: &wgpu::Buffer,
    hdr_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    ssao_view: &wgpu::TextureView,
    bloom_view: &wgpu::TextureView,
    ssgi_view: &wgpu::TextureView,
    fog_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("aether tonemap bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(ssao_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(bloom_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(ssgi_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(fog_view),
            },
        ],
    })
}

fn create_shader(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

fn create_fullscreen_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
    depth_stencil: Option<wgpu::DepthStencilState>,
    blend: Option<wgpu::BlendState>,
    label: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_pbr_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    vertex_buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    wireframe_lines: bool,
    label: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: vertex_buffers,
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: if wireframe_lines {
                None
            } else {
                Some(wgpu::Face::Back)
            },
            polygon_mode: if wireframe_lines {
                wgpu::PolygonMode::Line
            } else {
                wgpu::PolygonMode::Fill
            },
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_sprite_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    instance_buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    depth_compare: wgpu::CompareFunction,
    label: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: instance_buffers,
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(depth_compare),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_picking_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    vertex_buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    cull_mode: Option<wgpu::Face>,
    label: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: vertex_buffers,
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: PICKING_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn read_u32_buffer(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Result<u32, RenderError> {
    let slice = buffer.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .map_err(|e| RenderError::DevicePoll(e.to_string()))?;
    rx.recv()
        .map_err(|e| RenderError::BufferMap(e.to_string()))?
        .map_err(|e| RenderError::BufferMap(e.to_string()))?;

    let val = {
        let view = slice
            .get_mapped_range()
            .map_err(|e| RenderError::BufferMap(e.to_string()))?;
        let mut bytes = [0u8; 4];
        bytes.copy_from_slice(&view[0..4]);
        u32::from_le_bytes(bytes)
    };
    buffer.unmap();
    Ok(val)
}

fn resolve_dynamic_key<'a>(
    map: &'a HashMap<String, CachedDynamicMesh>,
    path: &str,
) -> Option<&'a str> {
    if let Some((k, _)) = map.get_key_value(path) {
        return Some(k.as_str());
    }
    if let Some(stripped) = path.strip_prefix("dynamic://") {
        if let Some((k, _)) = map.get_key_value(stripped) {
            return Some(k.as_str());
        }
    } else {
        let prefixed = format!("dynamic://{path}");
        if let Some((k, _)) = map.get_key_value(&prefixed) {
            return Some(k.as_str());
        }
    }
    None
}

fn upload_font_atlas(device: &wgpu::Device, queue: &wgpu::Queue) -> (wgpu::Texture, wgpu::TextureView) {
    let (width, height, rgba) = generate_bitmap_font_atlas();
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("aether ui bitmap font atlas"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn create_ui_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    params_buffer: &wgpu::Buffer,
    quad_buffer: &wgpu::Buffer,
    font_view: &wgpu::TextureView,
    nearest_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("aether ui bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: quad_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(font_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(nearest_sampler),
            },
        ],
    })
}

fn create_foliage_shadow_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    vertex_buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("aether foliage shadow csm pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_shadow"),
            compilation_options: Default::default(),
            buffers: vertex_buffers,
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 2.0,
                clamp: 0.0,
            },
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: None,
        multiview_mask: None,
        cache: None,
    })
}

fn create_foliage_lit_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    vertex_buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("aether foliage forward+ lit pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: vertex_buffers,
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_navmesh_overlay_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    vertex_buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("aether navmesh overlay pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_navmesh"),
            compilation_options: Default::default(),
            buffers: vertex_buffers,
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_navmesh"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_ui_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("aether ui overlay pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: OUTPUT_FORMAT,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[allow(dead_code)]
fn _assert_vec4_layout(_: Vec4) {}
