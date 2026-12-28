//! Internal Milestone 3 GPU data structures, limits, pipeline helpers, and CPU parity utilities.

use std::num::NonZeroU64;

use aether_fx::{GpuEmitterParams, GpuParticle};
use aether_meshlet::{GpuMeshlet, GpuMeshletBounds, MeshletMesh};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};

pub const MAX_LIGHTS: usize = 64;
pub const CLUSTER_X: usize = 16;
pub const CLUSTER_Y: usize = 9;
pub const CLUSTER_Z: usize = 24;
pub const TOTAL_CLUSTERS: usize = CLUSTER_X * CLUSTER_Y * CLUSTER_Z;
pub const MAX_LIGHTS_PER_CLUSTER: usize = 16;
pub const HIZ_MIPS: u32 = 5;
pub const MAX_SDF_PROXIES: usize = 32;

pub const HIZ_PARAMS_STRIDE: u64 = 256;
pub const CULL_PARAMS_STRIDE: u64 = 512;
pub const INDIRECT_ARGS_STRIDE: u64 = 20;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct ClusterParamsUniform {
    pub inv_proj: [[f32; 4]; 4],
    pub view: [[f32; 4]; 4],
    pub near_far_dims: [f32; 4],
    pub z_info: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct HiZParamsUniform {
    pub info: [u32; 4],
    pub flags: [u32; 4],
    pub _pad: [u32; 56],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct CullParamsUniform {
    pub model: [[f32; 4]; 4],
    pub normal_matrix: [[f32; 4]; 4],
    pub view_proj: [[f32; 4]; 4],
    pub frustum_planes: [[f32; 4]; 6],
    pub camera_pos_hiz: [f32; 4],
    pub counts: [u32; 4],
    pub hiz_info: [f32; 4],
    pub _pad: [[f32; 4]; 11],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct DrawIndexedIndirectArgs {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct GpuSdfProxy {
    pub center_radius: [f32; 4],
    pub extents_kind: [f32; 4],
    pub color_emissive: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct SdfProxyBuffer {
    pub header: [u32; 4],
    pub proxies: [GpuSdfProxy; MAX_SDF_PROXIES],
}

const _: () = {
    assert!(std::mem::size_of::<ClusterParamsUniform>() == 160);
    assert!(std::mem::size_of::<HiZParamsUniform>() == HIZ_PARAMS_STRIDE as usize);
    assert!(std::mem::size_of::<CullParamsUniform>() == CULL_PARAMS_STRIDE as usize);
    assert!(std::mem::size_of::<DrawIndexedIndirectArgs>() == INDIRECT_ARGS_STRIDE as usize);
    assert!(std::mem::size_of::<GpuSdfProxy>() == 48);
    assert!(std::mem::size_of::<SdfProxyBuffer>() == 1552);
    assert!(std::mem::size_of::<GpuMeshlet>() == 32);
    assert!(std::mem::size_of::<GpuMeshletBounds>() == 48);
    assert!(std::mem::size_of::<GpuParticle>() == 64);
    assert!(std::mem::size_of::<GpuEmitterParams>() == 256);
};

pub struct GpuMeshletMesh {
    pub cpu: MeshletMesh,
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub _meshlets_buffer: wgpu::Buffer,
    pub _bounds_buffer: wgpu::Buffer,
    pub meshlet_data_bg: wgpu::BindGroup,
}

pub struct GpuParticleEmitter {
    pub asset_key: String,
    pub max_particles: u32,
    pub blend_mode: aether_fx::FxBlendMode,
    pub elapsed: f32,
    pub seed: u32,
    pub cpu_mirror: Vec<GpuParticle>,
    pub _particle_buffer: wgpu::Buffer,
    pub params_buffer: wgpu::Buffer,
    pub sim_bg: wgpu::BindGroup,
    pub render_bg: wgpu::BindGroup,
    pub active_count: u32,
}

pub struct HiZPyramid {
    pub width: u32,
    pub height: u32,
    pub _texture: wgpu::Texture,
    pub full_view: wgpu::TextureView,
    pub _mip_views: Vec<wgpu::TextureView>,
    pub from_depth_bgs: wgpu::BindGroup,
    pub downsample_bgs: Vec<wgpu::BindGroup>,
    pub valid: bool,
    pub prev_cam_pos: Vec3,
}

pub fn create_hiz_pyramid(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    depth_view: &wgpu::TextureView,
    hiz_params_buf: &wgpu::Buffer,
    hiz_from_depth_bgl: &wgpu::BindGroupLayout,
    hiz_downsample_bgl: &wgpu::BindGroupLayout,
) -> HiZPyramid {
    let hiz_w = width.max(16);
    let hiz_h = height.max(16);

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("aether hiz depth pyramid"),
        size: wgpu::Extent3d {
            width: hiz_w,
            height: hiz_h,
            depth_or_array_layers: 1,
        },
        mip_level_count: HIZ_MIPS,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    let full_view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("aether hiz full view"),
        base_mip_level: 0,
        mip_level_count: Some(HIZ_MIPS),
        ..Default::default()
    });

    let mip_views: Vec<wgpu::TextureView> = (0..HIZ_MIPS)
        .map(|mip| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("aether hiz mip view"),
                base_mip_level: mip,
                mip_level_count: Some(1),
                ..Default::default()
            })
        })
        .collect();

    let from_depth_bgs = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("aether hiz from depth bg"),
        layout: hiz_from_depth_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: hiz_params_buf,
                    offset: 0,
                    size: NonZeroU64::new(HIZ_PARAMS_STRIDE),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&mip_views[0]),
            },
        ],
    });

    let mut downsample_bgs = Vec::with_capacity((HIZ_MIPS - 1) as usize);
    for mip in 1..HIZ_MIPS {
        downsample_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("aether hiz downsample bg"),
            layout: hiz_downsample_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: hiz_params_buf,
                        offset: 0,
                        size: NonZeroU64::new(HIZ_PARAMS_STRIDE),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&mip_views[(mip - 1) as usize]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&mip_views[mip as usize]),
                },
            ],
        }));
    }

    HiZPyramid {
        width: hiz_w,
        height: hiz_h,
        _texture: texture,
        full_view,
        _mip_views: mip_views,
        from_depth_bgs,
        downsample_bgs,
        valid: false,
        prev_cam_pos: Vec3::ZERO,
    }
}

pub fn create_hiz_dispatch_params(hiz_w: u32, hiz_h: u32, src_w: u32, src_h: u32, clear: bool) -> [HiZParamsUniform; HIZ_MIPS as usize] {
    let mut out = [HiZParamsUniform {
        info: [1, 1, 1, 1],
        flags: [0; 4],
        _pad: [0; 56],
    }; HIZ_MIPS as usize];
    out[0] = HiZParamsUniform {
        info: [hiz_w.max(1), hiz_h.max(1), src_w.max(1), src_h.max(1)],
        flags: [if clear { 1 } else { 0 }, 0, 0, 0],
        _pad: [0; 56],
    };
    let mut prev_w = hiz_w.max(1);
    let mut prev_h = hiz_h.max(1);
    for slot in out.iter_mut().skip(1) {
        let cur_w = (prev_w / 2).max(1);
        let cur_h = (prev_h / 2).max(1);
        *slot = HiZParamsUniform {
            info: [cur_w, cur_h, prev_w, prev_h],
            flags: [if clear { 1 } else { 0 }, 0, 0, 0],
            _pad: [0; 56],
        };
        prev_w = cur_w;
        prev_h = cur_h;
    }
    out
}

pub fn create_compute_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    entry_point: &str,
    label: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module: shader,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

pub fn create_gbuffer_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    fragment_entry: &str,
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
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fragment_entry),
            compilation_options: Default::default(),
            targets: &[
                // 4B + 8B + 8B = 20 bytes/sample (<= 32 B WebGPU guaranteed limit).
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
        }),
        multiview_mask: None,
        cache: None,
    })
}

pub fn create_meshlet_forward_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    vertex_buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    hdr_format: wgpu::TextureFormat,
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
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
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
                format: hdr_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

pub fn create_particle_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    hdr_format: wgpu::TextureFormat,
    additive: bool,
    label: &str,
) -> wgpu::RenderPipeline {
    let blend = if additive {
        wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        }
    } else {
        wgpu::BlendState::ALPHA_BLENDING
    };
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
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(false),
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
                format: hdr_format,
                blend: Some(blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// CPU parity counter matching `clustered_lights.wgsl` cluster assignment without stalling the GPU.
pub fn count_active_light_clusters(
    light_count: usize,
    light_pos_type: &[[f32; 4]],
    light_dir_range: &[[f32; 4]],
    view: Mat4,
    proj: Mat4,
    near: f32,
    far: f32,
) -> u32 {
    if light_count == 0 {
        return 0;
    }
    let count = light_count.min(MAX_LIGHTS);
    // Any directional light touches every frustum cluster.
    for p in &light_pos_type[..count] {
        if (p[3] + 0.5) as u32 == 0 {
            return TOTAL_CLUSTERS as u32;
        }
    }

    let inv_proj = proj.inverse();
    let near = near.max(0.01);
    let far = far.max(near + 0.1);
    let ratio = far / near;

    let mut view_spheres: Vec<(Vec3, f32)> = Vec::with_capacity(count);
    for i in 0..count {
        let p = light_pos_type[i];
        let v = view.transform_point3(Vec3::new(p[0], p[1], p[2]));
        let r = light_dir_range[i][3].max(0.01);
        view_spheres.push((v, r * r));
    }

    let unproj = |ndc: Vec3| -> Vec3 {
        let v = inv_proj * Vec4::new(ndc.x, ndc.y, ndc.z, 1.0);
        v.truncate() / v.w.abs().max(1e-6)
    };
    let hit_z = |p0: Vec3, p1: Vec3, tz: f32| -> Vec3 {
        let dz = p1.z - p0.z;
        let safe_dz = if dz.abs() < 1e-6 { -1e-6 } else { dz };
        let t = ((tz - p0.z) / safe_dz).clamp(-1000.0, 1000.0);
        p0 + (p1 - p0) * t
    };

    let mut active = 0u32;
    for cz in 0..CLUSTER_Z {
        let z_near = near * ratio.powf(cz as f32 / CLUSTER_Z as f32);
        let z_far = near * ratio.powf((cz + 1) as f32 / CLUSTER_Z as f32);
        for cy in 0..CLUSTER_Y {
            let y0 = 1.0 - (cy + 1) as f32 / CLUSTER_Y as f32 * 2.0;
            let y1 = 1.0 - cy as f32 / CLUSTER_Y as f32 * 2.0;
            for cx in 0..CLUSTER_X {
                let x0 = cx as f32 / CLUSTER_X as f32 * 2.0 - 1.0;
                let x1 = (cx + 1) as f32 / CLUSTER_X as f32 * 2.0 - 1.0;

                let n00 = unproj(Vec3::new(x0, y0, 0.0));
                let n10 = unproj(Vec3::new(x1, y0, 0.0));
                let n01 = unproj(Vec3::new(x0, y1, 0.0));
                let n11 = unproj(Vec3::new(x1, y1, 0.0));
                let f00 = unproj(Vec3::new(x0, y0, 1.0));
                let f10 = unproj(Vec3::new(x1, y0, 1.0));
                let f01 = unproj(Vec3::new(x0, y1, 1.0));
                let f11 = unproj(Vec3::new(x1, y1, 1.0));

                let corners = [
                    hit_z(n00, f00, -z_near),
                    hit_z(n10, f10, -z_near),
                    hit_z(n01, f01, -z_near),
                    hit_z(n11, f11, -z_near),
                    hit_z(n00, f00, -z_far),
                    hit_z(n10, f10, -z_far),
                    hit_z(n01, f01, -z_far),
                    hit_z(n11, f11, -z_far),
                ];
                let mut bmin = corners[0];
                let mut bmax = corners[0];
                for &c in &corners[1..] {
                    bmin = bmin.min(c);
                    bmax = bmax.max(c);
                }
                if view_spheres.iter().any(|&(center, r2)| {
                    let closest = center.clamp(bmin, bmax);
                    (center - closest).length_squared() <= r2
                }) {
                    active += 1;
                }
            }
        }
    }
    active
}
