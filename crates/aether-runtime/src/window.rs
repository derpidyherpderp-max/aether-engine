//! Interactive windowed runner built on `winit 0.30` and `wgpu 30` surface presentation.

use std::sync::Arc;
use std::time::Instant;

use aether_core::{KeyCode as EngineKeyCode, MouseButton as EngineMouseButton};
use aether_render::{GpuContext, ViewportRenderer};
use anyhow::{Context, Result};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode as WinitKeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

use crate::runner::GameRunner;

const BLIT_WGSL: &str = r#"
@group(0) @binding(0)
var src_tex: texture_2d<f32>;
@group(0) @binding(1)
var src_sampler: sampler;

struct BlitOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> BlitOut {
    var out: BlitOut;
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

@fragment
fn fs_main(in: BlitOut) -> @location(0) vec4<f32> {
    return textureSample(src_tex, src_sampler, in.uv);
}
"#;

/// Launches the standalone runtime in an interactive OS window presenting `ViewportRenderer`
/// output via a fullscreen WGSL blit onto the `wgpu` swapchain surface.
pub fn run_windowed(mut runner: GameRunner, width: u32, height: u32) -> Result<()> {
    runner.start();
    let event_loop = EventLoop::new().context("failed to create winit event loop")?;
    let mut app = WindowedApp {
        runner,
        width: width.max(1),
        height: height.max(1),
        gfx: None,
        init_error: None,
        last_frame: Instant::now(),
        last_cursor_pos: None,
    };
    event_loop
        .run_app(&mut app)
        .context("winit event loop failed")?;
    if let Some(err) = app.init_error {
        return Err(err);
    }
    Ok(())
}

struct WindowGfx {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    renderer: ViewportRenderer,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bgl: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    blit_bg: wgpu::BindGroup,
}

impl WindowGfx {
    fn new(event_loop: &ActiveEventLoop, title: &str, width: u32, height: u32) -> Result<Self> {
        let attrs = WindowAttributes::default()
            .with_title(title)
            .with_inner_size(LogicalSize::new(width, height));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .context("failed to create OS window")?,
        );

        let desc = wgpu::InstanceDescriptor::new_with_display_handle_from_env(Box::new(
            event_loop.owned_display_handle(),
        ));
        let instance = wgpu::Instance::new(desc);
        let surface = instance
            .create_surface(Arc::clone(&window))
            .context("failed to create wgpu surface")?;

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: Some(&surface),
            apply_limit_buckets: false,
        }))
        .or_else(|_| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                force_fallback_adapter: true,
                compatible_surface: Some(&surface),
                apply_limit_buckets: false,
            }))
        })
        .context("failed to find a compatible GPU adapter")?;

        let mut required_features = wgpu::Features::empty();
        if adapter.features().contains(wgpu::Features::POLYGON_MODE_LINE) {
            required_features |= wgpu::Features::POLYGON_MODE_LINE;
        }
        if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("aether-runtime device"),
            required_features,
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .context("failed to request GPU device")?;
        let device = Arc::new(device);
        let queue = Arc::new(queue);

        let physical = window.inner_size();
        let surf_w = physical.width.max(1);
        let surf_h = physical.height.max(1);

        let caps = surface.get_capabilities(&adapter);
        let preferred_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .context("surface exposes no supported formats")?;

        let mut surface_config = surface
            .get_default_config(&adapter, surf_w, surf_h)
            .context("surface is incompatible with selected adapter")?;
        surface_config.format = preferred_format;
        surface_config.present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else {
            caps.present_modes[0]
        };
        surface.configure(&device, &surface_config);

        let gpu = GpuContext::from_device_queue(
            instance,
            adapter,
            Arc::clone(&device),
            Arc::clone(&queue),
        );
        let renderer = ViewportRenderer::new(Arc::clone(&gpu.device), Arc::clone(&gpu.queue), surf_w, surf_h)
            .context("failed to initialize ViewportRenderer")?;

        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("aether runtime blit shader"),
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });
        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("aether runtime blit bgl"),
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
        let blit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("aether runtime blit pl"),
            bind_group_layouts: &[Some(&blit_bgl)],
            immediate_size: 0,
        });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("aether runtime blit pipeline"),
            layout: Some(&blit_pl),
            vertex: wgpu::VertexState {
                module: &blit_shader,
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
                module: &blit_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_config.format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("aether runtime blit sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let blit_bg = create_blit_bind_group(
            &device,
            &blit_bgl,
            renderer.output_texture_view(),
            &blit_sampler,
        );

        Ok(Self {
            window,
            surface,
            surface_config,
            device,
            queue,
            renderer,
            blit_pipeline,
            blit_bgl,
            blit_sampler,
            blit_bg,
        })
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface.configure(&self.device, &self.surface_config);
        self.renderer.resize(width, height);
        self.blit_bg = create_blit_bind_group(
            &self.device,
            &self.blit_bgl,
            self.renderer.output_texture_view(),
            &self.blit_sampler,
        );
    }

    fn present(&mut self, runner: &mut GameRunner) {
        if self.surface_config.width == 0 || self.surface_config.height == 0 {
            return;
        }

        let _ = runner.render_into(&mut self.renderer);

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex) => tex,
            wgpu::CurrentSurfaceTexture::Suboptimal(tex) => {
                self.surface.configure(&self.device, &self.surface_config);
                tex
            }
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.surface_config);
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => {
                return;
            }
        };

        let target_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("aether runtime blit encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("aether runtime blit pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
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
            pass.set_pipeline(&self.blit_pipeline);
            pass.set_bind_group(0, &self.blit_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        self.queue.present(frame);
    }
}

fn create_blit_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    src_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("aether runtime blit bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(src_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

struct WindowedApp {
    runner: GameRunner,
    width: u32,
    height: u32,
    gfx: Option<WindowGfx>,
    init_error: Option<anyhow::Error>,
    last_frame: Instant,
    last_cursor_pos: Option<(f32, f32)>,
}

impl ApplicationHandler for WindowedApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        let title = format!("Aether Engine — {}", self.runner.scene.name);
        match WindowGfx::new(event_loop, &title, self.width, self.height) {
            Ok(gfx) => {
                gfx.window.request_redraw();
                self.last_frame = Instant::now();
                self.gfx = Some(gfx);
            }
            Err(err) => {
                self.init_error = Some(err);
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if let Some(gfx) = self.gfx.as_mut() {
                    gfx.resize(size.width, size.height);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if let Some(mapped) = map_key_code(code) {
                        self.runner
                            .input
                            .set_key(mapped, event.state == ElementState::Pressed);
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let mapped = match button {
                    MouseButton::Left => Some(EngineMouseButton::Left),
                    MouseButton::Right => Some(EngineMouseButton::Right),
                    MouseButton::Middle => Some(EngineMouseButton::Middle),
                    _ => None,
                };
                if let Some(btn) = mapped {
                    self.runner
                        .input
                        .set_mouse_button(btn, state == ElementState::Pressed);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let x = position.x as f32;
                let y = position.y as f32;
                if let Some((px, py)) = self.last_cursor_pos {
                    self.runner.input.mouse_delta.x += x - px;
                    self.runner.input.mouse_delta.y += y - py;
                }
                self.last_cursor_pos = Some((x, y));
                self.runner.input.mouse_pos = glam::Vec2::new(x, y);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let (dx, dy) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => (x, y),
                    MouseScrollDelta::PixelDelta(pos) => (pos.x as f32, pos.y as f32),
                };
                self.runner.input.scroll_delta.x += dx;
                self.runner.input.scroll_delta.y += dy;
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32();
                self.last_frame = now;

                self.runner.profiler.begin_frame();
                self.runner.update_frame(dt);
                if let Some(gfx) = self.gfx.as_mut() {
                    gfx.present(&mut self.runner);
                    self.runner
                        .profiler
                        .record_gpu_timings(gfx.renderer.last_gpu_timings().to_vec());
                    gfx.window.request_redraw();
                }
                self.runner.profiler.end_frame();
                self.runner.input.begin_frame();
            }
            _ => {}
        }
    }
}

/// Maps a `winit` physical key code into the engine-canonical [`EngineKeyCode`].
fn map_key_code(code: WinitKeyCode) -> Option<EngineKeyCode> {
    match code {
        WinitKeyCode::KeyA => Some(EngineKeyCode::A),
        WinitKeyCode::KeyB => Some(EngineKeyCode::B),
        WinitKeyCode::KeyC => Some(EngineKeyCode::C),
        WinitKeyCode::KeyD => Some(EngineKeyCode::D),
        WinitKeyCode::KeyE => Some(EngineKeyCode::E),
        WinitKeyCode::KeyF => Some(EngineKeyCode::F),
        WinitKeyCode::KeyG => Some(EngineKeyCode::G),
        WinitKeyCode::KeyH => Some(EngineKeyCode::H),
        WinitKeyCode::KeyI => Some(EngineKeyCode::I),
        WinitKeyCode::KeyJ => Some(EngineKeyCode::J),
        WinitKeyCode::KeyK => Some(EngineKeyCode::K),
        WinitKeyCode::KeyL => Some(EngineKeyCode::L),
        WinitKeyCode::KeyM => Some(EngineKeyCode::M),
        WinitKeyCode::KeyN => Some(EngineKeyCode::N),
        WinitKeyCode::KeyO => Some(EngineKeyCode::O),
        WinitKeyCode::KeyP => Some(EngineKeyCode::P),
        WinitKeyCode::KeyQ => Some(EngineKeyCode::Q),
        WinitKeyCode::KeyR => Some(EngineKeyCode::R),
        WinitKeyCode::KeyS => Some(EngineKeyCode::S),
        WinitKeyCode::KeyT => Some(EngineKeyCode::T),
        WinitKeyCode::KeyU => Some(EngineKeyCode::U),
        WinitKeyCode::KeyV => Some(EngineKeyCode::V),
        WinitKeyCode::KeyW => Some(EngineKeyCode::W),
        WinitKeyCode::KeyX => Some(EngineKeyCode::X),
        WinitKeyCode::KeyY => Some(EngineKeyCode::Y),
        WinitKeyCode::KeyZ => Some(EngineKeyCode::Z),
        WinitKeyCode::Digit0 => Some(EngineKeyCode::Num0),
        WinitKeyCode::Digit1 => Some(EngineKeyCode::Num1),
        WinitKeyCode::Digit2 => Some(EngineKeyCode::Num2),
        WinitKeyCode::Digit3 => Some(EngineKeyCode::Num3),
        WinitKeyCode::Digit4 => Some(EngineKeyCode::Num4),
        WinitKeyCode::Digit5 => Some(EngineKeyCode::Num5),
        WinitKeyCode::Digit6 => Some(EngineKeyCode::Num6),
        WinitKeyCode::Digit7 => Some(EngineKeyCode::Num7),
        WinitKeyCode::Digit8 => Some(EngineKeyCode::Num8),
        WinitKeyCode::Digit9 => Some(EngineKeyCode::Num9),
        WinitKeyCode::Space => Some(EngineKeyCode::Space),
        WinitKeyCode::Enter => Some(EngineKeyCode::Enter),
        WinitKeyCode::Escape => Some(EngineKeyCode::Escape),
        WinitKeyCode::ShiftLeft => Some(EngineKeyCode::LShift),
        WinitKeyCode::ShiftRight => Some(EngineKeyCode::RShift),
        WinitKeyCode::ControlLeft => Some(EngineKeyCode::LCtrl),
        WinitKeyCode::ControlRight => Some(EngineKeyCode::RCtrl),
        WinitKeyCode::AltLeft => Some(EngineKeyCode::LAlt),
        WinitKeyCode::AltRight => Some(EngineKeyCode::RAlt),
        WinitKeyCode::ArrowUp => Some(EngineKeyCode::Up),
        WinitKeyCode::ArrowDown => Some(EngineKeyCode::Down),
        WinitKeyCode::ArrowLeft => Some(EngineKeyCode::Left),
        WinitKeyCode::ArrowRight => Some(EngineKeyCode::Right),
        WinitKeyCode::Tab => Some(EngineKeyCode::Tab),
        WinitKeyCode::Backspace => Some(EngineKeyCode::Backspace),
        WinitKeyCode::Delete => Some(EngineKeyCode::Delete),
        WinitKeyCode::F1 => Some(EngineKeyCode::F1),
        WinitKeyCode::F2 => Some(EngineKeyCode::F2),
        WinitKeyCode::F3 => Some(EngineKeyCode::F3),
        WinitKeyCode::F4 => Some(EngineKeyCode::F4),
        WinitKeyCode::F5 => Some(EngineKeyCode::F5),
        WinitKeyCode::F6 => Some(EngineKeyCode::F6),
        WinitKeyCode::F7 => Some(EngineKeyCode::F7),
        WinitKeyCode::F8 => Some(EngineKeyCode::F8),
        WinitKeyCode::F9 => Some(EngineKeyCode::F9),
        WinitKeyCode::F10 => Some(EngineKeyCode::F10),
        WinitKeyCode::F11 => Some(EngineKeyCode::F11),
        WinitKeyCode::F12 => Some(EngineKeyCode::F12),
        _ => None,
    }
}
