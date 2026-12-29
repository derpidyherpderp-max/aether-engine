//! `wgpu 30` + `egui-wgpu 0.38` windowed and offscreen screenshot bridge for Aether Hub.

use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};

use aether_render::GpuContext;
use anyhow::{Context, Result};
use egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

use crate::ui::{apply_theme, draw_hub_ui, HubApp, HubSection};

/// Non-sRGB format matching `egui-wgpu`'s gamma framebuffer path.
const UI_OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Startup configuration shared by windowed and headless screenshot modes.
#[derive(Clone, Debug)]
pub struct HubLaunchOptions {
    pub section: HubSection,
    pub width: u32,
    pub height: u32,
    pub registry_path: PathBuf,
}

fn create_offscreen_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("aether hub offscreen ui target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: UI_OFFSCREEN_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn readback_texture_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    let bpp = 4u32;
    let unpadded_row = width * bpp;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_row = unpadded_row.div_ceil(align) * align;

    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("aether hub readback staging"),
        size: padded_row as u64 * height as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("aether hub readback encoder"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .context("device poll failed during hub screenshot readback")?;
    rx.recv()
        .context("readback channel closed")?
        .context("buffer map failed")?;

    let mut pixels = Vec::with_capacity((unpadded_row * height) as usize);
    {
        let data = slice
            .get_mapped_range()
            .context("get_mapped_range failed")?;
        for row in 0..height as usize {
            let start = row * padded_row as usize;
            pixels.extend_from_slice(&data[start..start + unpadded_row as usize]);
        }
    }
    staging.unmap();
    Ok(pixels)
}

/// Renders Aether Hub offscreen onto `Rgba8Unorm` for `frames` iterations and saves `out_path` PNG.
pub fn run_screenshot_mode(opts: HubLaunchOptions, frames: u32, out_path: &Path) -> Result<()> {
    let w = opts.width.max(320);
    let h = opts.height.max(240);
    let total_frames = frames.max(2);

    let gpu = GpuContext::new_headless().context("initialize headless GPU context")?;
    let egui_ctx = egui::Context::default();
    apply_theme(&egui_ctx);

    let mut egui_renderer = EguiRenderer::new(
        &gpu.device,
        UI_OFFSCREEN_FORMAT,
        RendererOptions {
            dithering: false,
            ..RendererOptions::default()
        },
    );
    let mut app = HubApp::new(opts.registry_path, opts.section);
    let (target_tex, target_view) = create_offscreen_target(&gpu.device, w, h);

    let screen_desc = ScreenDescriptor {
        size_in_pixels: [w, h],
        pixels_per_point: 1.0,
    };

    for frame_idx in 0..total_frames {
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(w as f32, h as f32),
            )),
            time: Some(frame_idx as f64 / 60.0),
            predicted_dt: 1.0 / 60.0,
            focused: true,
            ..Default::default()
        };

        let mut full_output = egui_ctx.run_ui(raw_input, |ui| {
            draw_hub_ui(&mut app, ui);
        });
        let paint_jobs = egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);

        for (id, deltas) in &full_output.textures_delta.set {
            for delta in deltas {
                egui_renderer.update_texture(&gpu.device, &gpu.queue, *id, delta);
            }
        }

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("aether hub ui encoder"),
            });
        let user_cmds = egui_renderer.update_buffers(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &paint_jobs,
            &screen_desc,
        );

        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("aether hub offscreen ui pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.067,
                            g: 0.078,
                            b: 0.106,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut static_pass = pass.forget_lifetime();
            egui_renderer.render(&mut static_pass, &paint_jobs, &screen_desc);
        }

        gpu.queue
            .submit(user_cmds.into_iter().chain(std::iter::once(encoder.finish())));

        for id in &full_output.textures_delta.free {
            egui_renderer.free_texture(id);
        }
        full_output.textures_delta.clear();
    }

    let rgba = readback_texture_rgba(&gpu.device, &gpu.queue, &target_tex, w, h)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).context("create screenshot parent dir")?;
        }
    }
    image::save_buffer(out_path, &rgba, w, h, image::ColorType::Rgba8)
        .context("save hub screenshot PNG")?;
    tracing::info!(
        path = %out_path.display(),
        width = w,
        height = h,
        frames = total_frames,
        "Saved offscreen Aether Hub screenshot"
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Interactive windowed mode (winit 0.30 + wgpu 30 surface presentation)
// ---------------------------------------------------------------------------

struct WindowedState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: EguiRenderer,
}

struct HubWindowApp {
    app: HubApp,
    width: u32,
    height: u32,
    gfx: Option<WindowedState>,
}

impl ApplicationHandler for HubWindowApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("Aether Hub — Project Launcher & Version Manager")
            .with_inner_size(LogicalSize::new(self.width as f64, self.height as f64));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(err) => {
                tracing::error!("Failed to create window: {err}");
                event_loop.exit();
                return;
            }
        };

        let mut desc = wgpu::InstanceDescriptor::new_with_display_handle(Box::new(window.clone()));
        desc.backends =
            wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY | wgpu::Backends::GL);
        let instance = wgpu::Instance::new(desc);

        let surface = match instance.create_surface(window.clone()) {
            Ok(s) => s,
            Err(err) => {
                tracing::error!("Failed to create surface: {err}");
                event_loop.exit();
                return;
            }
        };

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .or_else(|_| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: Some(&surface),
                force_fallback_adapter: true,
                apply_limit_buckets: false,
            }))
        });
        let adapter = match adapter {
            Ok(a) => a,
            Err(err) => {
                tracing::error!("No compatible GPU adapter: {err}");
                event_loop.exit();
                return;
            }
        };

        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("aether hub device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            }))
        else {
            tracing::error!("Failed to request wgpu device");
            event_loop.exit();
            return;
        };
        let device = Arc::new(device);
        let queue = Arc::new(queue);

        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let phys = window.inner_size();
        let w = phys.width.max(1);
        let h = phys.height.max(1);
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: w,
            height: h,
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let egui_ctx = egui::Context::default();
        apply_theme(&egui_ctx);
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &*window,
            Some(window.scale_factor() as f32),
            None,
            Some(2048),
        );
        let egui_renderer =
            EguiRenderer::new(&device, surface_format, RendererOptions::default());

        self.gfx = Some(WindowedState {
            window,
            surface,
            surface_config,
            device,
            queue,
            egui_ctx,
            egui_state,
            egui_renderer,
        });
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(gfx) = self.gfx.as_mut() else {
            return;
        };

        let resp = gfx.egui_state.on_window_event(&gfx.window, &event);
        if resp.repaint {
            gfx.window.request_redraw();
        }

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    gfx.surface_config.width = new_size.width;
                    gfx.surface_config.height = new_size.height;
                    gfx.surface.configure(&gfx.device, &gfx.surface_config);
                    gfx.window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => {
                if self.app.should_exit {
                    event_loop.exit();
                    return;
                }

                let raw_input = gfx.egui_state.take_egui_input(&gfx.window);
                let mut full_output = gfx.egui_ctx.run_ui(raw_input, |ui| {
                    draw_hub_ui(&mut self.app, ui);
                });
                gfx.egui_state
                    .handle_platform_output(&gfx.window, full_output.platform_output);
                let paint_jobs = gfx
                    .egui_ctx
                    .tessellate(full_output.shapes, full_output.pixels_per_point);

                // Upload texture deltas BEFORE acquiring the swapchain surface texture.
                for (id, deltas) in &full_output.textures_delta.set {
                    for delta in deltas {
                        gfx.egui_renderer
                            .update_texture(&gfx.device, &gfx.queue, *id, delta);
                    }
                }

                let frame = match gfx.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(tex)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
                    wgpu::CurrentSurfaceTexture::Outdated => {
                        for id in &full_output.textures_delta.free {
                            gfx.egui_renderer.free_texture(id);
                        }
                        full_output.textures_delta.clear();
                        gfx.surface.configure(&gfx.device, &gfx.surface_config);
                        gfx.window.request_redraw();
                        return;
                    }
                    _ => {
                        for id in &full_output.textures_delta.free {
                            gfx.egui_renderer.free_texture(id);
                        }
                        full_output.textures_delta.clear();
                        gfx.window.request_redraw();
                        return;
                    }
                };
                let view = frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());

                let screen_desc = ScreenDescriptor {
                    size_in_pixels: [gfx.surface_config.width, gfx.surface_config.height],
                    pixels_per_point: full_output.pixels_per_point,
                };

                let mut encoder =
                    gfx.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("aether hub window encoder"),
                        });
                let user_cmds = gfx.egui_renderer.update_buffers(
                    &gfx.device,
                    &gfx.queue,
                    &mut encoder,
                    &paint_jobs,
                    &screen_desc,
                );
                {
                    let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("aether hub window ui pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: 0.067,
                                    g: 0.078,
                                    b: 0.106,
                                    a: 1.0,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    let mut static_pass = pass.forget_lifetime();
                    gfx.egui_renderer
                        .render(&mut static_pass, &paint_jobs, &screen_desc);
                }
                gfx.queue
                    .submit(user_cmds.into_iter().chain(std::iter::once(encoder.finish())));
                gfx.queue.present(frame);

                for id in &full_output.textures_delta.free {
                    gfx.egui_renderer.free_texture(id);
                }
                full_output.textures_delta.clear();
                gfx.window.request_redraw();
            }
            _ => {}
        }
    }
}

/// Launches the interactive windowed Aether Hub launcher.
pub fn run_windowed_mode(opts: HubLaunchOptions) -> Result<()> {
    let event_loop = EventLoop::new().context("create winit event loop")?;
    let app = HubApp::new(opts.registry_path, opts.section);
    let mut runner = HubWindowApp {
        app,
        width: opts.width,
        height: opts.height,
        gfx: None,
    };
    event_loop.run_app(&mut runner).context("run event loop")?;
    Ok(())
}
