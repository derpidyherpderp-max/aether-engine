//! Shared `wgpu 30` + `egui-wgpu 0.38` + `ViewportRenderer` bridge for both
//! deterministic offscreen screenshot capture and interactive `winit 0.30` windows.

use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};
use std::time::Instant;

use aether_render::{GpuContext, ViewportRenderer};
use anyhow::{Context, Result};
use egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

use crate::app::draw_editor_ui;
use crate::state::EditorApp;
use crate::theme;

/// Non-sRGB format matching `egui-wgpu`'s preferred `fs_main_gamma_framebuffer` shader path.
const UI_OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Owns the offscreen 3D/2D `ViewportRenderer` plus an `Rgba8Unorm` copy texture so `egui.wgsl`
/// displays exact sRGB pixels without double-gamma darkening.
struct ViewportDisplayBridge {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    renderer: ViewportRenderer,
    copy_texture: wgpu::Texture,
    copy_view: wgpu::TextureView,
    egui_tex_id: egui::TextureId,
    size: (u32, u32),
}

impl ViewportDisplayBridge {
    fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        egui_renderer: &mut EguiRenderer,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let w = width.max(64);
        let h = height.max(64);
        let renderer = ViewportRenderer::new(device.clone(), queue.clone(), w, h)
            .context("create ViewportRenderer")?;
        let (copy_texture, copy_view) = create_vp_copy_target(&device, w, h);
        let egui_tex_id =
            egui_renderer.register_native_texture(&device, &copy_view, wgpu::FilterMode::Linear);
        Ok(Self {
            device,
            queue,
            renderer,
            copy_texture,
            copy_view,
            egui_tex_id,
            size: (w, h),
        })
    }

    fn ensure_size(&mut self, egui_renderer: &mut EguiRenderer, width: u32, height: u32) {
        let w = width.clamp(64, 4096);
        let h = height.clamp(64, 4096);
        if self.size == (w, h) {
            return;
        }
        self.renderer.resize(w, h);
        let (tex, view) = create_vp_copy_target(&self.device, w, h);
        self.copy_texture = tex;
        self.copy_view = view;
        egui_renderer.update_egui_texture_from_wgpu_texture(
            &self.device,
            &self.copy_view,
            wgpu::FilterMode::Linear,
            self.egui_tex_id,
        );
        self.size = (w, h);
    }

    fn flush_and_record_gpu_timings(&mut self, app: &mut EditorApp) {
        self.renderer.flush_gpu_timings();
        app.profiler
            .record_gpu_timings(self.renderer.last_gpu_timings().to_vec());
    }

    fn render_and_sync(&mut self, app: &mut EditorApp) {
        app.profiler
            .begin_span("WorldSync", aether_core::SpanCategory::Simulation);

        // Flush any pending live MaterialGraph edits straight into ViewportRenderer.
        let pending = std::mem::take(&mut app.pending_material_graphs);
        for (key, graph) in pending {
            match self.renderer.register_material_graph(&key, &graph) {
                Ok(()) => {
                    app.console
                        .info("shader_graph", format!("Registered GPU pipeline '{key}'"));
                }
                Err(err) => {
                    app.console
                        .error("shader_graph", format!("GPU pipeline '{key}' failed: {err}"));
                }
            }
        }

        // Flush any pending live Aether FX systems straight into ViewportRenderer.
        let pending_fx = std::mem::take(&mut app.pending_fx_systems);
        for (key, asset) in pending_fx {
            self.renderer.register_fx_system(&key, &asset);
            app.console
                .info("fx", format!("Registered GPU FX system '{key}'"));
        }

        // Sync M4 world dynamic meshes (terrain, voxel cave, spline road) and foliage batches.
        let world_active =
            app.has_world_scene_content() || app.terrain_editor.force_preview_in_viewport;
        if world_active {
            if app.terrain_editor.terrain_dirty {
                let mesh = app.terrain_editor.build_terrain_mesh();
                self.renderer.register_dynamic_mesh("dynamic://terrain", &mesh);
                app.terrain_editor.terrain_dirty = false;
            }
            if app.terrain_editor.voxel_dirty {
                let mesh = app.terrain_editor.build_voxel_mesh();
                self.renderer
                    .register_dynamic_mesh("dynamic://voxel_cave", &mesh);
                app.terrain_editor.voxel_dirty = false;
            }
            if app.terrain_editor.road_dirty {
                let mesh = app.terrain_editor.build_road_mesh();
                self.renderer
                    .register_dynamic_mesh("dynamic://spline_road", &mesh);
                app.terrain_editor.road_dirty = false;
            }
            if app.terrain_editor.foliage_dirty {
                let batches = app.terrain_editor.build_foliage_batches();
                self.renderer.set_foliage_batches(&batches);
                app.terrain_editor.foliage_dirty = false;
            }
        } else {
            self.renderer.remove_dynamic_mesh("dynamic://terrain");
            self.renderer.remove_dynamic_mesh("dynamic://voxel_cave");
            self.renderer.remove_dynamic_mesh("dynamic://spline_road");
            self.renderer.set_foliage_batches(&[]);
            // Re-upload cleanly if a world scene is opened later.
            app.terrain_editor.terrain_dirty = true;
            app.terrain_editor.voxel_dirty = true;
            app.terrain_editor.road_dirty = true;
            app.terrain_editor.foliage_dirty = true;
        }

        // Sync NavMesh debug overlay when toggled or rebuilt.
        if app.show_navmesh && app.ai_editor.navmesh.polygons.is_empty() && world_active {
            app.ai_editor
                .bake_navmesh_from_terrain(&app.terrain_editor.terrain, 2);
        }
        if app.ai_editor.nav_dirty {
            self.renderer
                .set_navmesh_overlay(app.ai_editor.nav_debug_mesh.as_ref());
            app.ai_editor.nav_dirty = false;
        }

        // Sync live Retained UI HUD overlay draw list (with live WP/AI/Nav counts).
        if app.show_ui_overlay {
            let wp = app.terrain_editor.wp_grid.stats();
            let bt_label = app
                .ai_editor
                .bt_last_status
                .map(|s| format!("{s:?}"))
                .unwrap_or_else(|| "Idle".to_string());
            let draw_list = app.ui_editor.build_live_draw_list(
                self.size.0 as f32,
                self.size.1 as f32,
                crate::ui_panel::LiveHudStats {
                    wp_loaded: wp.loaded_cells,
                    wp_loading: wp.loading_cells,
                    ai_state: app.ai_editor.current_fsm_state_name(),
                    bt_status: &bt_label,
                    nav_polys: app.ai_editor.navmesh.polygons.len(),
                },
            );
            self.renderer.set_ui_draw_list(Some(&draw_list));
        } else {
            self.renderer.set_ui_draw_list(None);
        }

        app.profiler.end_span(); // WorldSync

        let cam = app.active_viewport_camera();
        let opts = app.render_options();

        // Fulfill any queued viewport LMB entity-picking request on GPU.
        if let Some((px, py)) = app.pending_pick_px.take() {
            app.profiler
                .begin_span("Picking", aether_core::SpanCategory::Render);
            let hit = self
                .renderer
                .pick_entity_at(&app.scene, &mut app.assets, &cam, &opts, px, py);
            app.selected_entity = hit;
            app.profiler.end_span();
        }

        let t0 = Instant::now();
        app.profiler
            .begin_span("Render", aether_core::SpanCategory::Render);
        app.profiler
            .begin_span("RenderEncodeSubmit", aether_core::SpanCategory::Render);
        let stats = self
            .renderer
            .render_scene(&app.scene, &mut app.assets, &cam, &opts);
        app.last_render_stats = stats;
        app.profiler.draw_calls = stats.draw_calls;
        app.profiler.triangles = stats.triangles as u64;
        app.profiler.end_span(); // RenderEncodeSubmit

        app.profiler
            .begin_span("ViewportCopy", aether_core::SpanCategory::Gpu);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("aether viewport copy encoder"),
            });
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: self.renderer.output_texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &self.copy_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.size.0,
                height: self.size.1,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(std::iter::once(encoder.finish()));
        app.profiler.end_span(); // ViewportCopy
        app.profiler.end_span(); // Render

        app.profiler
            .record_gpu_timings(self.renderer.last_gpu_timings().to_vec());
        app.profiler
            .record_scope("Render", t0.elapsed().as_secs_f32() * 1000.0);
        app.viewport_texture_id = Some(self.egui_tex_id);
    }
}

fn create_vp_copy_target(device: &wgpu::Device, width: u32, height: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("aether editor viewport unorm copy"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: UI_OFFSCREEN_FORMAT,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn create_offscreen_editor_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("aether editor offscreen ui target"),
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
        label: Some("aether editor readback staging"),
        size: padded_row as u64 * height as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("aether editor readback encoder"),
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
        .context("device poll failed during screenshot readback")?;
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

/// Startup configuration shared by windowed and headless screenshot modes.
#[derive(Clone, Debug)]
pub struct LaunchOptions {
    pub scene_path: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub focus_tab: Option<crate::dock::EditorTab>,
    pub render_path: Option<aether_render::RenderPath>,
    pub shading_mode: Option<aether_render::ShadingMode>,
    pub show_navmesh: bool,
    pub show_guide: bool,
    pub no_ui: bool,
}

/// Renders the FULL dockable Aether Studio UI + live 3D `ViewportRenderer` offscreen for `frames`
/// iterations and writes `<out_path>` PNG. Works deterministically under headless Linux / Lavapipe.
pub fn run_screenshot_mode(opts: LaunchOptions, frames: u32, out_path: &Path) -> Result<()> {
    let w = opts.width.max(320);
    let h = opts.height.max(240);
    let total_frames = frames.max(2);

    let gpu = GpuContext::new_headless().context("initialize headless GPU context")?;
    let egui_ctx = egui::Context::default();
    theme::apply_theme(&egui_ctx);

    let mut egui_renderer = EguiRenderer::new(
        &gpu.device,
        UI_OFFSCREEN_FORMAT,
        RendererOptions {
            dithering: false,
            ..RendererOptions::default()
        },
    );

    let mut app = EditorApp::new(opts.scene_path, w, h);
    if let Some(tab) = opts.focus_tab {
        crate::dock::focus_tab(&mut app.dock_state, tab);
        if tab == crate::dock::EditorTab::UiDesigner && !opts.no_ui {
            app.show_ui_overlay = true;
        }
    }
    if let Some(path) = opts.render_path {
        app.render_path = path;
    }
    if let Some(mode) = opts.shading_mode {
        app.shading_mode = mode;
    }
    if opts.show_navmesh {
        app.show_navmesh = true;
    }
    if opts.show_guide {
        app.show_quick_guide = true;
    }
    if opts.no_ui {
        app.show_ui_overlay = false;
    }
    app.set_adapter_info(gpu.adapter_name.clone(), format!("{:?}", gpu.backend));

    let mut vp_bridge = ViewportDisplayBridge::new(
        gpu.device.clone(),
        gpu.queue.clone(),
        &mut egui_renderer,
        app.viewport_desired_size.0,
        app.viewport_desired_size.1,
    )?;
    let (target_tex, target_view) = create_offscreen_editor_target(&gpu.device, w, h);

    let screen_desc = ScreenDescriptor {
        size_in_pixels: [w, h],
        pixels_per_point: 1.0,
    };

    for frame_idx in 0..total_frames {
        app.profiler.begin_frame();
        app.profiler
            .begin_span("Frame", aether_core::SpanCategory::Frame);

        app.tick_frame(1.0 / 60.0);

        // Ensure viewport texture matches the exact docked panel rect computed on the previous pass.
        vp_bridge.ensure_size(
            &mut egui_renderer,
            app.viewport_desired_size.0,
            app.viewport_desired_size.1,
        );
        vp_bridge.render_and_sync(&mut app);

        if frame_idx + 2 >= total_frames {
            vp_bridge.flush_and_record_gpu_timings(&mut app);
        }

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

        let t_ui = Instant::now();
        app.profiler
            .begin_span("EditorUI", aether_core::SpanCategory::Ui);
        let mut full_output = egui_ctx.run_ui(raw_input, |ui| {
            draw_editor_ui(&mut app, ui);
        });
        let paint_jobs = egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
        app.profiler.end_span(); // EditorUI
        app.profiler
            .record_scope("UI", t_ui.elapsed().as_secs_f32() * 1000.0);

        for (id, deltas) in &full_output.textures_delta.set {
            for delta in deltas {
                egui_renderer.update_texture(&gpu.device, &gpu.queue, *id, delta);
            }
        }

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("aether editor ui encoder"),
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
                label: Some("aether editor offscreen ui pass"),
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

        app.profiler.end_span(); // Frame
        app.profiler.end_frame();
    }

    let rgba = readback_texture_rgba(&gpu.device, &gpu.queue, &target_tex, w, h)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).context("create screenshot parent dir")?;
        }
    }
    image::save_buffer(out_path, &rgba, w, h, image::ColorType::Rgba8)
        .context("save editor screenshot PNG")?;
    tracing::info!(
        path = %out_path.display(),
        width = w,
        height = h,
        frames = total_frames,
        "Saved offscreen Aether Studio screenshot"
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
    vp_bridge: ViewportDisplayBridge,
    last_frame: Instant,
}

struct EditorWindowApp {
    app: EditorApp,
    scene_path: Option<PathBuf>,
    width: u32,
    height: u32,
    gfx: Option<WindowedState>,
}

impl ApplicationHandler for EditorWindowApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("Aether Engine Studio")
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

        let mut required_features = wgpu::Features::empty();
        if adapter.features().contains(wgpu::Features::POLYGON_MODE_LINE) {
            required_features |= wgpu::Features::POLYGON_MODE_LINE;
        }
        if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("aether editor device"),
                required_features,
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
        let info = adapter.get_info();
        self.app
            .set_adapter_info(info.name, format!("{:?}", info.backend));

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
        theme::apply_theme(&egui_ctx);
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &*window,
            Some(window.scale_factor() as f32),
            None,
            Some(2048),
        );
        let mut egui_renderer =
            EguiRenderer::new(&device, surface_format, RendererOptions::default());

        let vp_bridge = match ViewportDisplayBridge::new(
            device.clone(),
            queue.clone(),
            &mut egui_renderer,
            self.app.viewport_desired_size.0,
            self.app.viewport_desired_size.1,
        ) {
            Ok(b) => b,
            Err(err) => {
                tracing::error!("Viewport init failed: {err}");
                event_loop.exit();
                return;
            }
        };

        let _ = self.scene_path.as_ref();
        self.gfx = Some(WindowedState {
            window,
            surface,
            surface_config,
            device,
            queue,
            egui_ctx,
            egui_state,
            egui_renderer,
            vp_bridge,
            last_frame: Instant::now(),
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
                let now = Instant::now();
                let dt = now.duration_since(gfx.last_frame).as_secs_f32();
                gfx.last_frame = now;
                self.app.profiler.begin_frame();
                self.app
                    .profiler
                    .begin_span("Frame", aether_core::SpanCategory::Frame);
                self.app.tick_frame(dt);

                if self.app.should_exit {
                    self.app.profiler.end_span();
                    self.app.profiler.end_frame();
                    event_loop.exit();
                    return;
                }

                gfx.vp_bridge.ensure_size(
                    &mut gfx.egui_renderer,
                    self.app.viewport_desired_size.0,
                    self.app.viewport_desired_size.1,
                );
                gfx.vp_bridge.render_and_sync(&mut self.app);

                let raw_input = gfx.egui_state.take_egui_input(&gfx.window);
                let t_ui = Instant::now();
                self.app
                    .profiler
                    .begin_span("EditorUI", aether_core::SpanCategory::Ui);
                let mut full_output = gfx.egui_ctx.run_ui(raw_input, |ui| {
                    draw_editor_ui(&mut self.app, ui);
                });
                gfx.egui_state
                    .handle_platform_output(&gfx.window, full_output.platform_output);
                let paint_jobs = gfx
                    .egui_ctx
                    .tessellate(full_output.shapes, full_output.pixels_per_point);
                self.app.profiler.end_span(); // EditorUI
                self.app
                    .profiler
                    .record_scope("UI", t_ui.elapsed().as_secs_f32() * 1000.0);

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
                        self.app.profiler.end_span();
                        self.app.profiler.end_frame();
                        gfx.window.request_redraw();
                        return;
                    }
                    _ => {
                        for id in &full_output.textures_delta.free {
                            gfx.egui_renderer.free_texture(id);
                        }
                        full_output.textures_delta.clear();
                        self.app.profiler.end_span();
                        self.app.profiler.end_frame();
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
                            label: Some("aether editor window encoder"),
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
                        label: Some("aether editor window ui pass"),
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
                self.app.profiler.end_span(); // Frame
                self.app.profiler.end_frame();
                gfx.window.request_redraw();
            }
            _ => {}
        }
    }
}

/// Launches the interactive windowed Aether Studio editor.
pub fn run_windowed_mode(opts: LaunchOptions) -> Result<()> {
    let event_loop = EventLoop::new().context("create winit event loop")?;
    let mut app = EditorApp::new(opts.scene_path.clone(), opts.width, opts.height);
    if let Some(tab) = opts.focus_tab {
        crate::dock::focus_tab(&mut app.dock_state, tab);
        if tab == crate::dock::EditorTab::UiDesigner && !opts.no_ui {
            app.show_ui_overlay = true;
        }
    }
    if let Some(path) = opts.render_path {
        app.render_path = path;
    }
    if let Some(mode) = opts.shading_mode {
        app.shading_mode = mode;
    }
    if opts.show_navmesh {
        app.show_navmesh = true;
    }
    if opts.show_guide {
        app.show_quick_guide = true;
    }
    if opts.no_ui {
        app.show_ui_overlay = false;
    }
    let mut runner = EditorWindowApp {
        app,
        scene_path: opts.scene_path,
        width: opts.width,
        height: opts.height,
        gfx: None,
    };
    event_loop.run_app(&mut runner).context("run event loop")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dock::EditorTab;
    use aether_render::{RenderPath, ShadingMode};

    fn verify_offscreen_tab_screenshot(
        tab: Option<EditorTab>,
        render_path: Option<RenderPath>,
        shading_mode: Option<ShadingMode>,
        show_guide: bool,
        tag: &str,
    ) {
        let out = std::env::temp_dir().join(format!("aether_editor_headless_{tag}.png"));
        run_screenshot_mode(
            LaunchOptions {
                scene_path: None,
                width: 1280,
                height: 720,
                focus_tab: tab,
                render_path,
                shading_mode,
                show_navmesh: false,
                show_guide,
                no_ui: false,
            },
            3,
            &out,
        )
        .expect("screenshot capture failed");
        let bytes = std::fs::read(&out).expect("read screenshot png");
        assert!(bytes.starts_with(&[137, 80, 78, 71]), "expected PNG header");
        let img = image::load_from_memory(&bytes).expect("decode png").to_rgba8();
        assert_eq!(img.dimensions(), (1280, 720));

        let mut bright_pixels = 0usize;
        let mut dark_pixels = 0usize;
        for px in img.pixels() {
            let luma = (px[0] as u32 + px[1] as u32 + px[2] as u32) / 3;
            if luma > 110 {
                bright_pixels += 1;
            } else if luma < 45 {
                dark_pixels += 1;
            }
        }
        assert!(
            bright_pixels > 400,
            "tab {tag}: expected visible highlights, got {bright_pixels}"
        );
        assert!(
            dark_pixels > 100_000,
            "tab {tag}: expected dark-slate studio chrome, got {dark_pixels}"
        );
        let _ = std::fs::remove_file(&out);
    }

    #[test]
    fn headless_offscreen_editor_screenshots_render_tabs() {
        verify_offscreen_tab_screenshot(Some(EditorTab::Viewport), None, None, false, "viewport");
        verify_offscreen_tab_screenshot(
            Some(EditorTab::Viewport),
            Some(RenderPath::Deferred),
            None,
            false,
            "viewport_deferred",
        );
        verify_offscreen_tab_screenshot(
            Some(EditorTab::Viewport),
            None,
            Some(ShadingMode::Meshlets),
            false,
            "viewport_meshlets",
        );
        verify_offscreen_tab_screenshot(Some(EditorTab::AetherFx), None, None, false, "aether_fx");
        verify_offscreen_tab_screenshot(Some(EditorTab::ShaderGraph), None, None, false, "shader_graph");
        verify_offscreen_tab_screenshot(Some(EditorTab::Sequencer), None, None, false, "sequencer");
        verify_offscreen_tab_screenshot(Some(EditorTab::Multiplayer), None, None, true, "net_guide");
        verify_offscreen_tab_screenshot(Some(EditorTab::Extensions), None, None, false, "extensions");
    }
}
