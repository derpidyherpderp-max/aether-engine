//! Shared `wgpu` instance, adapter, device, and queue context.

use std::sync::Arc;

use crate::error::RenderError;

/// Capability snapshot describing the active `wgpu` adapter and enabled device features.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuCapabilities {
    pub adapter_name: String,
    pub backend: wgpu::Backend,
    pub device_type: wgpu::DeviceType,
    pub supports_wireframe: bool,
    pub supports_timestamps: bool,
    pub max_texture_dimension_2d: u32,
    pub max_storage_buffers_per_shader_stage: u32,
}

/// Owns or shares the core `wgpu` handles used by viewports, editors, and headless renders.
#[derive(Clone, Debug)]
pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub adapter_name: String,
    pub backend: wgpu::Backend,
}

impl GpuContext {
    /// Initializes a headless `wgpu` context across Vulkan, Metal, DX12, and OpenGL, retrying with a
    /// software fallback adapter (such as Mesa Lavapipe) when no hardware adapter is available.
    pub fn new_headless() -> Result<Self, RenderError> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends =
            wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY | wgpu::Backends::GL);
        let instance = wgpu::Instance::new(desc);

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .or_else(|_| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                force_fallback_adapter: true,
                compatible_surface: None,
                apply_limit_buckets: false,
            }))
        })
        .map_err(|e| RenderError::NoAdapter(e.to_string()))?;

        let mut required_features = wgpu::Features::empty();
        if adapter.features().contains(wgpu::Features::POLYGON_MODE_LINE) {
            required_features |= wgpu::Features::POLYGON_MODE_LINE;
        }
        if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }

        let adapter_limits = adapter.limits();
        let required_limits = wgpu::Limits::default().using_resolution(adapter_limits);

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("aether-render headless device"),
            required_features,
            required_limits,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))?;

        Ok(Self::from_device_queue(
            instance,
            adapter,
            Arc::new(device),
            Arc::new(queue),
        ))
    }

    /// Wraps an existing `wgpu` device and queue so the renderer can share GPU resources with
    /// `egui-wgpu` or a windowed runtime surface.
    pub fn from_device_queue(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
    ) -> Self {
        let info = adapter.get_info();
        Self {
            instance,
            adapter,
            device,
            queue,
            adapter_name: info.name,
            backend: info.backend,
        }
    }

    /// Returns a capability snapshot derived from the active adapter and device.
    pub fn capabilities(&self) -> GpuCapabilities {
        let info = self.adapter.get_info();
        let limits = self.device.limits();
        let features = self.device.features();
        GpuCapabilities {
            adapter_name: info.name,
            backend: info.backend,
            device_type: info.device_type,
            supports_wireframe: features.contains(wgpu::Features::POLYGON_MODE_LINE),
            supports_timestamps: features.contains(wgpu::Features::TIMESTAMP_QUERY),
            max_texture_dimension_2d: limits.max_texture_dimension_2d,
            max_storage_buffers_per_shader_stage: limits.max_storage_buffers_per_shader_stage,
        }
    }
}
