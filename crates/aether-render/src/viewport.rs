//! Offscreen PBR 3D, 2D sprite, grid, shadow, tonemap, and entity-picking viewport renderer.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;
use std::path::Path;
use std::sync::{mpsc, Arc};

use aether_assets::{
    create_capsule, create_cube, create_cylinder, create_plane, create_quad, create_torus,
    create_uv_sphere, white_1x1, AssetServer, MeshData, TextureData, Vertex3D,
};
use aether_scene::{
    Active, GlobalTransform, LightComponent, LightKind, MeshRenderer, MeshSource, PrimitiveKind,
    Scene, Sprite2D,
};
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3, Vec4};
use wgpu::util::DeviceExt;

use crate::camera::ViewportCamera;
use crate::context::GpuContext;
use crate::error::RenderError;
use crate::shaders::{
    GRID_WGSL, PBR_WGSL, PICKING_WGSL, SHADOW_WGSL, SKY_WGSL, SPRITE2D_WGSL, TONEMAP_WGSL,
};

/// Render target format exposed by [`ViewportRenderer`] (`Rgba8UnormSrgb`).
pub const OUTPUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// Internal linear HDR render target format feeding the bloom + ACES tonemap pass.
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Internal depth buffer format for 3D geometry and shadow mapping.
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Picking buffer format storing `entity_slot + 1` (`0` = background).
const PICKING_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
/// Resolution of the directional light shadow map (square).
pub const SHADOW_MAP_SIZE: u32 = 2048;
/// Maximum number of active lights uploaded to the PBR shader per frame.
const MAX_LIGHTS: usize = 16;
/// Dynamic uniform stride for per-object draw data (aligned to WebGPU minimum of 256 bytes).
const OBJECT_STRIDE: u64 = 256;

/// Shading mode selector for 3D viewport rendering.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ShadingMode {
    #[default]
    Lit,
    Wireframe,
    Unlit,
    Normals,
}

impl ShadingMode {
    fn as_u32(self) -> u32 {
        match self {
            Self::Lit => 0,
            Self::Wireframe => 1,
            Self::Unlit => 2,
            Self::Normals => 3,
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
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            show_grid: true,
            shading_mode: ShadingMode::Lit,
            selected_entity: None,
            mode_2d: false,
            clear_color: None,
        }
    }
}

/// Per-frame telemetry returned by [`ViewportRenderer::render_scene`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct RenderStats {
    pub draw_calls: u32,
    pub triangles: u32,
    pub sprites: u32,
    pub gpu_meshes: u32,
    pub lights: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    params: [f32; 4],
    clear_color: [f32; 4],
    sun_dir: [f32; 4],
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
    assert!(std::mem::size_of::<CameraUniform>() == 256);
    assert!(std::mem::size_of::<GpuLight>() == 64);
    assert!(std::mem::size_of::<LightUniform>() == 1040);
    assert!(std::mem::size_of::<ObjectUniform>() == OBJECT_STRIDE as usize);
    assert!(std::mem::size_of::<SpriteInstance>() == 128);
};

struct GpuMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
}

struct CachedAssetMesh {
    cpu: Arc<MeshData>,
    gpu: GpuMesh,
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

enum MeshKey {
    Primitive(PrimitiveKind),
    Asset(String),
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
    index_count: u32,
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
    texture_path: Option<String>,
}

struct SpriteBatch {
    texture_path: Option<String>,
    start: u32,
    count: u32,
}

/// Offscreen `wgpu` viewport renderer implementing Shadow, Sky, Cook-Torrance GGX PBR,
/// Infinite Grid, Instanced 2D Sprites, ACES Tonemap, and `R32Uint` Entity Picking passes.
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
    output_texture: wgpu::Texture,
    output_view: wgpu::TextureView,
    picking_texture: wgpu::Texture,
    picking_view: wgpu::TextureView,
    picking_depth_texture: wgpu::Texture,
    picking_depth_view: wgpu::TextureView,
    _shadow_texture: wgpu::Texture,
    shadow_view: wgpu::TextureView,

    // Samplers & fallback texture
    linear_sampler: wgpu::Sampler,
    clamp_sampler: wgpu::Sampler,
    white_texture: GpuTexture,

    // Uniform & instance buffers
    camera_buffer: wgpu::Buffer,
    light_buffer: wgpu::Buffer,
    object_buffer: wgpu::Buffer,
    object_capacity: usize,
    sprite_buffer: wgpu::Buffer,
    sprite_capacity: usize,

    // Bind group layouts & bind groups
    texture_bgl: wgpu::BindGroupLayout,
    object_bgl: wgpu::BindGroupLayout,
    camera_bg: wgpu::BindGroup,
    pbr_frame_bg: wgpu::BindGroup,
    object_bg: wgpu::BindGroup,
    tonemap_bg: wgpu::BindGroup,

    // Pipelines
    shadow_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    pbr_lit_pipeline: wgpu::RenderPipeline,
    pbr_wireframe_pipeline: wgpu::RenderPipeline,
    grid_pipeline: wgpu::RenderPipeline,
    sprite_pipeline: wgpu::RenderPipeline,
    sprite_2d_pipeline: wgpu::RenderPipeline,
    tonemap_pipeline: wgpu::RenderPipeline,
    picking_pipeline: wgpu::RenderPipeline,
    picking_double_sided_pipeline: wgpu::RenderPipeline,

    // Resource caches
    primitive_meshes: HashMap<PrimitiveKind, GpuMesh>,
    asset_meshes: HashMap<String, CachedAssetMesh>,
    asset_textures: HashMap<String, CachedAssetTexture>,
    failed_mesh_paths: HashSet<String>,
    failed_texture_paths: HashSet<String>,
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
        let (depth_texture, depth_view) =
            create_depth_target(&device, width, height, wgpu::TextureUsages::RENDER_ATTACHMENT, "aether depth");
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
        let (shadow_texture, shadow_view) = create_depth_target(
            &device,
            SHADOW_MAP_SIZE,
            SHADOW_MAP_SIZE,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "aether shadow map",
        );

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
                        view_dimension: wgpu::TextureViewDimension::D2,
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
            ],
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
            ],
        });

        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether camera uniform"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let light_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether light uniform"),
            size: std::mem::size_of::<LightUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let object_capacity = 256usize;
        let object_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether object uniform ring"),
            size: object_capacity as u64 * OBJECT_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sprite_capacity = 256usize;
        let sprite_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("aether sprite instances"),
            size: (sprite_capacity * std::mem::size_of::<SpriteInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let camera_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("aether camera bg"),
            layout: &camera_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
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
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });

        let object_bg = create_object_bind_group(&device, &object_bgl, &object_buffer);
        let tonemap_bg = create_tonemap_bind_group(
            &device,
            &tonemap_bgl,
            &camera_buffer,
            &hdr_view,
            &clamp_sampler,
        );

        let white_texture =
            upload_gpu_texture(&device, &queue, &texture_bgl, &linear_sampler, &white_1x1(), "aether white 1x1");

        // Compile shader modules.
        let shadow_shader = create_shader(&device, "shadow.wgsl", SHADOW_WGSL);
        let sky_shader = create_shader(&device, "sky.wgsl", SKY_WGSL);
        let pbr_shader = create_shader(&device, "pbr.wgsl", PBR_WGSL);
        let grid_shader = create_shader(&device, "grid.wgsl", GRID_WGSL);
        let sprite_shader = create_shader(&device, "sprite2d.wgsl", SPRITE2D_WGSL);
        let tonemap_shader = create_shader(&device, "tonemap.wgsl", TONEMAP_WGSL);
        let picking_shader = create_shader(&device, "picking.wgsl", PICKING_WGSL);

        let pos_only_attrs = [wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 0,
            shader_location: 0,
        }];
        let pos_only_layout = [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex3D>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &pos_only_attrs,
        })];

        let pbr_attrs = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x4,
            3 => Float32x2,
            4 => Float32x4,
        ];
        let pbr_vertex_layout = [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex3D>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &pbr_attrs,
        })];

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

        // Shadow pipeline
        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether shadow pl"),
            bind_group_layouts: &[Some(&camera_bgl), Some(&object_bgl)],
            immediate_size: 0,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("aether shadow pipeline"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &shadow_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &pos_only_layout,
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
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("aether sky pipeline"),
            layout: Some(&sky_pl),
            vertex: wgpu::VertexState {
                module: &sky_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &sky_shader,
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
        });

        // PBR pipelines (Lit + Wireframe)
        let pbr_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether pbr pl"),
            bind_group_layouts: &[Some(&pbr_frame_bgl), Some(&object_bgl), Some(&texture_bgl)],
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

        // Editor grid pipeline
        let grid_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether grid pl"),
            bind_group_layouts: &[Some(&camera_bgl)],
            immediate_size: 0,
        });
        let grid_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("aether grid pipeline"),
            layout: Some(&grid_pl),
            vertex: wgpu::VertexState {
                module: &grid_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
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
                module: &grid_shader,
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
        });

        // Sprite2D pipelines (3D depth-tested & pure 2D z-order)
        let sprite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether sprite pl"),
            bind_group_layouts: &[Some(&camera_bgl), Some(&texture_bgl)],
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

        // Tonemap pipeline
        let tonemap_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether tonemap pl"),
            bind_group_layouts: &[Some(&tonemap_bgl)],
            immediate_size: 0,
        });
        let tonemap_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("aether tonemap pipeline"),
            layout: Some(&tonemap_pl),
            vertex: wgpu::VertexState {
                module: &tonemap_shader,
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
                module: &tonemap_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: OUTPUT_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // Picking pipelines (back-face culled for 3D meshes, double-sided for sprites)
        let picking_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether picking pl"),
            bind_group_layouts: &[Some(&camera_bgl), Some(&object_bgl)],
            immediate_size: 0,
        });
        let picking_pipeline = create_picking_pipeline(
            &device,
            &picking_pl,
            &picking_shader,
            &pos_only_layout,
            Some(wgpu::Face::Back),
            "aether picking pipeline",
        );
        let picking_double_sided_pipeline = create_picking_pipeline(
            &device,
            &picking_pl,
            &picking_shader,
            &pos_only_layout,
            None,
            "aether picking double-sided pipeline",
        );

        // Pre-upload all 7 built-in procedural primitives.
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
        }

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
            output_texture,
            output_view,
            picking_texture,
            picking_view,
            picking_depth_texture,
            picking_depth_view,
            _shadow_texture: shadow_texture,
            shadow_view,
            linear_sampler,
            clamp_sampler,
            white_texture,
            camera_buffer,
            light_buffer,
            object_buffer,
            object_capacity,
            sprite_buffer,
            sprite_capacity,
            texture_bgl,
            object_bgl,
            camera_bg,
            pbr_frame_bg,
            object_bg,
            tonemap_bg,
            shadow_pipeline,
            sky_pipeline,
            pbr_lit_pipeline,
            pbr_wireframe_pipeline,
            grid_pipeline,
            sprite_pipeline,
            sprite_2d_pipeline,
            tonemap_pipeline,
            picking_pipeline,
            picking_double_sided_pipeline,
            primitive_meshes,
            asset_meshes: HashMap::new(),
            asset_textures: HashMap::new(),
            failed_mesh_paths: HashSet::new(),
            failed_texture_paths: HashSet::new(),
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

    /// Reallocates size-dependent offscreen targets when dimensions change.
    pub fn resize(&mut self, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if self.width == width && self.height == height {
            return;
        }
        self.width = width;
        self.height = height;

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
            wgpu::TextureUsages::RENDER_ATTACHMENT,
            "aether depth",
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

        let tonemap_bgl = self.tonemap_pipeline.get_bind_group_layout(0);
        self.tonemap_bg = create_tonemap_bind_group(
            &self.device,
            &tonemap_bgl,
            &self.camera_buffer,
            &hdr_view,
            &self.clamp_sampler,
        );

        self.hdr_texture = hdr_texture;
        self.hdr_view = hdr_view;
        self.depth_texture = depth_texture;
        self.depth_view = depth_view;
        self.output_texture = output_texture;
        self.output_view = output_view;
        self.picking_texture = picking_texture;
        self.picking_view = picking_view;
        self.picking_depth_texture = picking_depth_texture;
        self.picking_depth_view = picking_depth_view;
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

    /// Executes the full frame render graph for `scene` and returns per-frame render statistics.
    pub fn render_scene(
        &mut self,
        scene: &Scene,
        assets: &mut AssetServer,
        camera: &ViewportCamera,
        opts: &RenderOptions,
    ) -> RenderStats {
        let (meshes, sprites) = self.gather_draw_lists(scene, assets, opts);
        let (light_uniform, active_scene_lights, sun_dir, has_shadow) =
            gather_lights(scene, opts.shading_mode);

        let light_view_proj = if has_shadow && !opts.mode_2d {
            compute_shadow_matrix(sun_dir, &meshes)
        } else {
            Mat4::IDENTITY
        };

        let aspect = self.width as f32 / self.height.max(1) as f32;
        let view_proj = camera.view_proj(aspect);
        let inv_view_proj = view_proj.inverse();
        let (has_clear, clear_col) = match opts.clear_color {
            Some(c) => (1.0, c),
            None => (0.0, [0.0, 0.0, 0.0, 1.0]),
        };

        let cam_uniform = CameraUniform {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            light_view_proj: light_view_proj.to_cols_array_2d(),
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
                if has_shadow { 1.0 } else { 0.0 },
            ],
        };
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&cam_uniform));
        self.queue
            .write_buffer(&self.light_buffer, 0, bytemuck::bytes_of(&light_uniform));

        // Upload per-mesh dynamic uniform data.
        let line_flag = if opts.shading_mode == ShadingMode::Wireframe && self.supports_polygon_line
        {
            1u32
        } else {
            0u32
        };
        let draw_meshes = if opts.mode_2d { &[][..] } else { &meshes[..] };
        self.ensure_object_capacity(draw_meshes.len().max(1));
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
                pick_info: [(slot as u32) + 1, line_flag, 0, 0],
                _pad: [[0.0; 4]; 4],
            };
            self.queue.write_buffer(
                &self.object_buffer,
                slot as u64 * OBJECT_STRIDE,
                bytemuck::bytes_of(&uniform),
            );
        }

        // Upload instanced sprite data grouped into texture-contiguous z-ordered batches.
        self.ensure_sprite_capacity(sprites.len().max(1));
        let mut sprite_instances = Vec::with_capacity(sprites.len());
        let mut sprite_batches: Vec<SpriteBatch> = Vec::new();
        for item in &sprites {
            let idx = sprite_instances.len() as u32;
            let cols = item.model.to_cols_array_2d();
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
                    0.0,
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

        let mut stats = RenderStats {
            draw_calls: 0,
            triangles: 0,
            sprites: sprites.len() as u32,
            gpu_meshes: (self.primitive_meshes.len() + self.asset_meshes.len()) as u32,
            lights: active_scene_lights,
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("aether frame encoder"),
            });

        // 1. Shadow pass (3D mode with shadow-casting directional light).
        if !opts.mode_2d && has_shadow {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("aether shadow pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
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
            pass.set_pipeline(&self.shadow_pipeline);
            pass.set_bind_group(0, &self.camera_bg, &[]);
            for (slot, item) in draw_meshes.iter().enumerate() {
                if !item.cast_shadows {
                    continue;
                }
                if let Some(gpu_mesh) = self.resolve_gpu_mesh(&item.mesh_key) {
                    let dyn_offset = (slot as u32) * (OBJECT_STRIDE as u32);
                    pass.set_bind_group(1, &self.object_bg, &[dyn_offset]);
                    pass.set_vertex_buffer(0, gpu_mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(gpu_mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..gpu_mesh.index_count, 0, 0..1);
                    stats.draw_calls += 1;
                }
            }
        }

        // 2-5. Sky -> PBR 3D -> EditorGrid -> Sprite2D into HDR target.
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("aether main hdr pass"),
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
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            // 2. Sky / background pass.
            pass.set_pipeline(&self.sky_pipeline);
            pass.set_bind_group(0, &self.camera_bg, &[]);
            pass.draw(0..3, 0..1);

            // 3. PBR 3D pass.
            if !opts.mode_2d && !draw_meshes.is_empty() {
                let pipeline = if opts.shading_mode == ShadingMode::Wireframe {
                    &self.pbr_wireframe_pipeline
                } else {
                    &self.pbr_lit_pipeline
                };
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.pbr_frame_bg, &[]);
                for (slot, item) in draw_meshes.iter().enumerate() {
                    if let Some(gpu_mesh) = self.resolve_gpu_mesh(&item.mesh_key) {
                        let tex_bg = self.resolve_texture_bind_group(item.texture_path.as_deref());
                        let dyn_offset = (slot as u32) * (OBJECT_STRIDE as u32);
                        pass.set_bind_group(1, &self.object_bg, &[dyn_offset]);
                        pass.set_bind_group(2, tex_bg, &[]);
                        pass.set_vertex_buffer(0, gpu_mesh.vertex_buffer.slice(..));
                        pass.set_index_buffer(
                            gpu_mesh.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        pass.draw_indexed(0..gpu_mesh.index_count, 0, 0..1);
                        stats.draw_calls += 1;
                        stats.triangles += item.index_count / 3;
                    }
                }
            }

            // 4. Infinite editor ground grid (3D mode only).
            if !opts.mode_2d && opts.show_grid {
                pass.set_pipeline(&self.grid_pipeline);
                pass.set_bind_group(0, &self.camera_bg, &[]);
                pass.draw(0..3, 0..1);
                stats.draw_calls += 1;
            }

            // 5. Instanced Sprite2D pass.
            if !sprite_batches.is_empty() {
                let pipeline = if opts.mode_2d {
                    &self.sprite_2d_pipeline
                } else {
                    &self.sprite_pipeline
                };
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.camera_bg, &[]);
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

        // 6. Post-process tonemap pass (HDR -> Rgba8UnormSrgb).
        {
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
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.tonemap_pipeline);
            pass.set_bind_group(0, &self.tonemap_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        stats
    }

    /// Renders the flat `R32Uint` entity ID picking pass and returns the entity under `(px, py)`,
    /// or `None` for empty background or out-of-bounds coordinates.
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

        let (meshes, sprites) = self.gather_draw_lists(scene, assets, opts);
        let draw_meshes = if opts.mode_2d { &[][..] } else { &meshes[..] };

        let aspect = self.width as f32 / self.height.max(1) as f32;
        let view_proj = camera.view_proj(aspect);
        let cam_uniform = CameraUniform {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            light_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [camera.position.x, camera.position.y, camera.position.z, camera.near],
            params: [
                camera.far,
                aspect,
                if opts.mode_2d { 1.0 } else { 0.0 },
                0.0,
            ],
            clear_color: [0.0; 4],
            sun_dir: [0.0, 1.0, 0.0, 0.0],
        };
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&cam_uniform));

        let total_pickables = draw_meshes.len() + sprites.len();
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
                pick_info: [(slot as u32) + 1, 0, 0, 0],
                _pad: [[0.0; 4]; 4],
            };
            self.queue.write_buffer(
                &self.object_buffer,
                slot as u64 * OBJECT_STRIDE,
                bytemuck::bytes_of(&uniform),
            );
        }

        let sprite_slot_base = pick_entities.len();
        for item in &sprites {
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
                        pass.set_bind_group(1, &self.object_bg, &[dyn_offset]);
                        pass.set_vertex_buffer(0, gpu_mesh.vertex_buffer.slice(..));
                        pass.set_index_buffer(
                            gpu_mesh.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        pass.draw_indexed(0..gpu_mesh.index_count, 0, 0..1);
                    }
                }
            }

            if !sprites.is_empty() {
                if let Some(quad) = self.primitive_meshes.get(&PrimitiveKind::Quad) {
                    pass.set_pipeline(&self.picking_double_sided_pipeline);
                    pass.set_vertex_buffer(0, quad.vertex_buffer.slice(..));
                    pass.set_index_buffer(quad.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    for i in 0..sprites.len() {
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
    ) -> (Vec<DrawMeshItem>, Vec<DrawSpriteItem>) {
        let mut meshes = Vec::new();
        if !opts.mode_2d {
            for (entity, gt, mr, active) in scene
                .world
                .query::<(hecs::Entity, &GlobalTransform, &MeshRenderer, Option<&Active>)>()
                .iter()
            {
                if active.is_some_and(|a| !a.0) || !mr.visible {
                    continue;
                }
                let (mesh_key, index_count) = match &mr.mesh {
                    MeshSource::Primitive(kind) => {
                        let count = self
                            .primitive_meshes
                            .get(kind)
                            .map(|m| m.index_count)
                            .unwrap_or(0);
                        (MeshKey::Primitive(*kind), count)
                    }
                    MeshSource::Asset(path) => {
                        if let Some(count) = self.ensure_asset_mesh(path, assets) {
                            (MeshKey::Asset(path.clone()), count)
                        } else {
                            continue;
                        }
                    }
                };
                if index_count == 0 {
                    continue;
                }

                let texture_path = mr
                    .material
                    .albedo_texture
                    .as_deref()
                    .filter(|p| !p.is_empty())
                    .and_then(|p| self.ensure_asset_texture(p, assets).then(|| p.to_string()));

                let model = gt.0;
                let upper = Mat3::from_mat4(model);
                let det = upper.determinant();
                let normal_mat3 = if det.abs() > 1e-8 {
                    upper.inverse().transpose()
                } else {
                    Mat3::IDENTITY
                };
                let normal_matrix = Mat4::from_mat3(normal_mat3);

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
                    index_count,
                });
            }
        }

        let mut sprites = Vec::new();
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
            // Adjust unit [-0.5..0.5] quad to match (c - pivot) * size layout in sprite2d.wgsl.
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
                texture_path,
            });
        }

        // Back-to-front ordering: z_order first, then world Z.
        sprites.sort_by(|a, b| {
            a.z_order
                .cmp(&b.z_order)
                .then_with(|| a.world_z.partial_cmp(&b.world_z).unwrap_or(std::cmp::Ordering::Equal))
        });

        (meshes, sprites)
    }

    fn ensure_asset_mesh(&mut self, path: &str, assets: &mut AssetServer) -> Option<u32> {
        let cpu = match assets.load_mesh(path) {
            Ok(m) => {
                self.failed_mesh_paths.remove(path);
                m
            }
            Err(err) => {
                if self.failed_mesh_paths.insert(path.to_string()) {
                    tracing::warn!("Failed to load mesh asset '{path}': {err}");
                }
                return self.asset_meshes.get(path).map(|e| e.gpu.index_count);
            }
        };

        if let Some(entry) = self.asset_meshes.get(path) {
            if Arc::ptr_eq(&entry.cpu, &cpu) {
                return Some(entry.gpu.index_count);
            }
        }

        let gpu = upload_gpu_mesh(&self.device, &cpu, path);
        let count = gpu.index_count;
        self.asset_meshes
            .insert(path.to_string(), CachedAssetMesh { cpu, gpu });
        Some(count)
    }

    fn ensure_asset_texture(&mut self, path: &str, assets: &mut AssetServer) -> bool {
        let cpu = match assets.load_texture(path, true) {
            Ok(t) => {
                self.failed_texture_paths.remove(path);
                t
            }
            Err(err) => {
                if self.failed_texture_paths.insert(path.to_string()) {
                    tracing::warn!("Failed to load texture asset '{path}', using white fallback: {err}");
                }
                return false;
            }
        };

        if let Some(entry) = self.asset_textures.get(path) {
            if Arc::ptr_eq(&entry.cpu, &cpu) {
                return true;
            }
        }

        let gpu = upload_gpu_texture(
            &self.device,
            &self.queue,
            &self.texture_bgl,
            &self.linear_sampler,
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
            MeshKey::Asset(path) => self.asset_meshes.get(path).map(|c| &c.gpu),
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
        let light_forward = (gt.0.transform_vector3(Vec3::NEG_Z)).normalize_or(Vec3::new(-0.45, -0.72, -0.52).normalize());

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
        // Subtle default key light so unlit/empty-light scenes still reveal 3D form.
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

fn compute_shadow_matrix(sun_dir_to_light: Vec3, meshes: &[DrawMeshItem]) -> Mat4 {
    let mut min_p = Vec3::splat(f32::INFINITY);
    let mut max_p = Vec3::splat(f32::NEG_INFINITY);
    let mut any = false;
    for item in meshes {
        if !item.cast_shadows {
            continue;
        }
        let p = item.model.w_axis.truncate();
        min_p = min_p.min(p - Vec3::splat(2.0));
        max_p = max_p.max(p + Vec3::splat(2.0));
        any = true;
    }
    let (center, half_extent) = if any {
        let c = (min_p + max_p) * 0.5;
        let r = ((max_p - min_p).length() * 0.5).clamp(12.0, 64.0);
        (c, r)
    } else {
        (Vec3::ZERO, 16.0)
    };

    let dir = sun_dir_to_light.normalize_or(Vec3::new(0.45, 0.72, 0.52).normalize());
    let up = if dir.dot(Vec3::Y).abs() > 0.98 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let eye = center + dir * (half_extent * 2.0);
    let view = glam::camera::rh::view::look_at_mat4(eye, center, up);
    let proj = glam::camera::rh::proj::directx::orthographic(
        -half_extent,
        half_extent,
        -half_extent,
        half_extent,
        0.5,
        half_extent * 5.0,
    );
    proj * view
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

fn upload_gpu_mesh(device: &wgpu::Device, mesh: &MeshData, label: &str) -> GpuMesh {
    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("aether mesh vb: {label}")),
        contents: bytemuck::cast_slice(&mesh.vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("aether mesh ib: {label}")),
        contents: bytemuck::cast_slice(&mesh.indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    GpuMesh {
        vertex_buffer,
        index_buffer,
        index_count: mesh.indices.len() as u32,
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

fn create_tonemap_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    camera_buffer: &wgpu::Buffer,
    hdr_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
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
        ],
    })
}

fn create_shader(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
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

#[allow(dead_code)]
fn _assert_vec4_layout(_: Vec4) {}
