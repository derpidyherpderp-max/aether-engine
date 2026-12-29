//! Terrain & World Editor panel: heightmap sculpting, splatmap painting, Surface Nets voxel cave,
//! spline roads, procedural foliage scatter, and live World Partition streaming grid map.

use std::collections::HashMap;
use std::path::Path;

use aether_assets::MeshData;
use aether_terrain::{
    build_terrain_mesh, default_foliage_palette, extract_surface_nets_mesh, scatter_foliage,
    BrushFalloff, CellState, FoliageInstance, FoliageKind, FoliageSpecies, GpuFoliageInstance,
    SculptBrush, SculptBrushKind, Spline3D, TerrainAsset, TerrainHistory, TerrainSnapshot,
    VoxelBrushOp, VoxelVolume, WorldPartitionConfig, WorldPartitionGrid,
};
use egui::{
    Align2, Button, Color32, ColorImage, ComboBox, CornerRadius, DragValue, FontId, Pos2, Rect,
    RichText, ScrollArea, Sense, Slider, Stroke, StrokeKind, TextureHandle, TextureOptions,
};
use glam::{Vec2, Vec3};

use crate::state::EditorApp;
use crate::theme;

const PREVIEW_RES: usize = 128;

/// Complete interactive editor state for Terrain, Voxels, Spline Roads, Foliage, and World Partition.
pub struct TerrainEditorState {
    pub terrain: TerrainAsset,
    pub terrain_path: String,
    pub voxel: VoxelVolume,
    pub road: Spline3D,
    pub foliage_palette: Vec<FoliageSpecies>,
    pub foliage_instances: Vec<FoliageInstance>,
    pub foliage_density: f32,
    pub foliage_seed: u64,
    pub wp_config: WorldPartitionConfig,
    pub wp_grid: WorldPartitionGrid,
    pub brush_kind: SculptBrushKind,
    pub brush_radius: f32,
    pub brush_strength: f32,
    pub brush_falloff: BrushFalloff,
    pub flatten_height: f32,
    pub erosion_droplets: u32,
    pub thermal_iterations: u32,
    pub history: TerrainHistory,
    pub stroke_undo_captured: bool,
    pub show_splat_overlay: bool,
    pub terrain_dirty: bool,
    pub voxel_dirty: bool,
    pub road_dirty: bool,
    pub foliage_dirty: bool,
    pub preview_dirty: bool,
    pub preview_texture: Option<TextureHandle>,
    pub force_preview_in_viewport: bool,
    pub dirty_file: bool,
    pub last_sculpt_uv: Option<[f32; 2]>,
    pub status_msg: String,
}

impl Default for TerrainEditorState {
    fn default() -> Self {
        let terrain = TerrainAsset::preset_highland_valley();
        let voxel = VoxelVolume::preset_stone_arch_cave();
        let mut road = Spline3D::preset_valley_road(&terrain);
        road.conform_to_terrain(&terrain, 0.06);
        let foliage_palette = default_foliage_palette();
        let foliage_density = 1.0;
        let foliage_seed = 0xA374_E91D;
        let foliage_instances = scatter_foliage(
            &terrain,
            &foliage_palette,
            std::slice::from_ref(&road),
            foliage_density,
            foliage_seed,
        );
        let wp_config = WorldPartitionConfig {
            cell_size: 16.0,
            load_radius: 24.0,
            unload_radius: 36.0,
            max_concurrent_loads: 4,
        };
        let mut wp_grid = WorldPartitionGrid::new(wp_config);
        let _ = wp_grid.update_streaming(
            &[Vec3::ZERO],
            &terrain,
            &foliage_palette,
            std::slice::from_ref(&road),
            foliage_seed,
        );

        Self {
            terrain,
            terrain_path: "terrain/highland_valley.terrain.ron".to_string(),
            voxel,
            road,
            foliage_palette,
            foliage_instances,
            foliage_density,
            foliage_seed,
            wp_config,
            wp_grid,
            brush_kind: SculptBrushKind::Raise,
            brush_radius: 6.0,
            brush_strength: 3.5,
            brush_falloff: BrushFalloff::Smoothstep,
            flatten_height: 4.5,
            erosion_droplets: 800,
            thermal_iterations: 12,
            history: TerrainHistory::new(),
            stroke_undo_captured: false,
            show_splat_overlay: true,
            terrain_dirty: true,
            voxel_dirty: true,
            road_dirty: true,
            foliage_dirty: true,
            preview_dirty: true,
            preview_texture: None,
            force_preview_in_viewport: false,
            dirty_file: false,
            last_sculpt_uv: None,
            status_msg: "Highland Valley preset ready".to_string(),
        }
    }
}

impl TerrainEditorState {
    /// Loads a `.terrain.ron` file from disk, or keeps the preset fallback on error.
    pub fn load_terrain_ron(&mut self, abs_path: &Path, rel_path: String) -> bool {
        if let Ok(loaded) = TerrainAsset::load_ron(abs_path) {
            self.terrain = loaded;
            self.terrain_path = rel_path;
            self.road.conform_to_terrain(&self.terrain, 0.06);
            self.rescatter_foliage();
            self.terrain_dirty = true;
            self.road_dirty = true;
            self.preview_dirty = true;
            self.dirty_file = false;
            self.status_msg = format!("Loaded {}", self.terrain_path);
            true
        } else {
            false
        }
    }

    /// Captures a pre-edit terrain snapshot onto the bounded undo stack.
    pub fn capture_undo_snapshot(&mut self) {
        self.history.push(TerrainSnapshot::capture(&self.terrain));
    }

    /// Reverts the most recent terrain sculpt, splat, road carve, or erosion change.
    pub fn undo_terrain(&mut self) -> bool {
        if self.history.undo(&mut self.terrain) {
            self.terrain_dirty = true;
            self.preview_dirty = true;
            self.dirty_file = true;
            self.force_preview_in_viewport = true;
            self.status_msg = format!("Undo terrain edit ({} left)", self.history.undo_len());
            true
        } else {
            false
        }
    }

    /// Re-applies the most recently undone terrain edit.
    pub fn redo_terrain(&mut self) -> bool {
        if self.history.redo(&mut self.terrain) {
            self.terrain_dirty = true;
            self.preview_dirty = true;
            self.dirty_file = true;
            self.force_preview_in_viewport = true;
            self.status_msg = format!("Redo terrain edit ({} left)", self.history.redo_len());
            true
        } else {
            false
        }
    }

    /// Runs a full-terrain droplet hydraulic erosion pass with undo support.
    pub fn run_hydraulic_erosion(&mut self) -> bool {
        let snap = TerrainSnapshot::capture(&self.terrain);
        let droplets = self.erosion_droplets.max(50);
        if self.terrain.erode_hydraulic(droplets, self.foliage_seed, 1.15) {
            self.history.push(snap);
            self.terrain_dirty = true;
            self.preview_dirty = true;
            self.dirty_file = true;
            self.force_preview_in_viewport = true;
            self.status_msg = format!("Ran hydraulic erosion ({droplets} droplets)");
            true
        } else {
            false
        }
    }

    /// Runs a full-terrain thermal talus relaxation pass with undo support.
    pub fn run_thermal_erosion(&mut self) -> bool {
        let snap = TerrainSnapshot::capture(&self.terrain);
        let iterations = self.thermal_iterations.max(1);
        if self.terrain.erode_thermal(iterations, 0.42, 0.35) {
            self.history.push(snap);
            self.terrain_dirty = true;
            self.preview_dirty = true;
            self.dirty_file = true;
            self.force_preview_in_viewport = true;
            self.status_msg = format!("Ran thermal erosion ({iterations} iterations)");
            true
        } else {
            false
        }
    }

    /// Resets the terrain, road, voxel arch, and foliage to the deterministic presets.
    pub fn reset_valley(&mut self) {
        self.capture_undo_snapshot();
        self.terrain = TerrainAsset::preset_highland_valley();
        self.voxel = VoxelVolume::preset_stone_arch_cave();
        self.road = Spline3D::preset_valley_road(&self.terrain);
        self.road.conform_to_terrain(&self.terrain, 0.06);
        self.rescatter_foliage();
        self.terrain_dirty = true;
        self.voxel_dirty = true;
        self.road_dirty = true;
        self.preview_dirty = true;
        self.dirty_file = false;
        self.status_msg = "Reset Highland Valley preset".to_string();
    }

    /// Applies the active sculpt or splat brush at normalized heightmap UV `[0..1, 0..1]`.
    pub fn apply_sculpt_at_uv(&mut self, u: f32, v: f32, dt: f32) -> bool {
        let (min_b, max_b) = self.terrain.world_bounds();
        let x = min_b.x + u.clamp(0.0, 1.0) * (max_b.x - min_b.x);
        let z = min_b.y + v.clamp(0.0, 1.0) * (max_b.y - min_b.y);
        let kind = match self.brush_kind {
            SculptBrushKind::Flatten(_) => SculptBrushKind::Flatten(self.flatten_height),
            other => other,
        };
        let brush = SculptBrush {
            kind,
            radius: self.brush_radius,
            strength: self.brush_strength,
            falloff: self.brush_falloff,
        };
        let modified = self.terrain.apply_brush(Vec2::new(x, z), brush, dt);
        if modified {
            self.terrain_dirty = true;
            self.preview_dirty = true;
            self.dirty_file = true;
            self.last_sculpt_uv = Some([u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)]);
            self.status_msg = format!("Sculpted {:?} at ({x:.1}, {z:.1})", kind);
        }
        modified
    }

    /// Carves a central tunnel through the voxel volume along Z.
    pub fn voxel_carve_tunnel(&mut self) {
        self.voxel.apply_voxel_brush(
            VoxelBrushOp::CarveTunnel,
            Vec3::new(0.0, 2.85, 0.0),
            1.65,
            3.2,
        );
        self.voxel_dirty = true;
        self.status_msg = "Carved voxel tunnel".to_string();
    }

    /// Adds a rocky sphere onto the voxel arch volume.
    pub fn voxel_add_rock(&mut self) {
        self.voxel.apply_voxel_brush(
            VoxelBrushOp::AddSphere,
            Vec3::new(-1.8, 4.1, 0.4),
            1.8,
            2.6,
        );
        self.voxel_dirty = true;
        self.status_msg = "Added voxel rock bulge".to_string();
    }

    /// Subtracts a spherical alcove from the voxel volume.
    pub fn voxel_subtract_sphere(&mut self) {
        self.voxel.apply_voxel_brush(
            VoxelBrushOp::SubtractSphere,
            Vec3::new(1.8, 3.2, 0.0),
            1.7,
            3.0,
        );
        self.voxel_dirty = true;
        self.status_msg = "Subtracted voxel sphere".to_string();
    }

    /// Restores the stone arch cave voxel preset.
    pub fn voxel_reset_arch(&mut self) {
        self.voxel = VoxelVolume::preset_stone_arch_cave();
        self.voxel_dirty = true;
        self.status_msg = "Reset stone arch cave".to_string();
    }

    /// Conforms the road spline to terrain elevation and carves a smooth dirt roadbed into the heightmap.
    pub fn conform_and_carve_road(&mut self) {
        self.capture_undo_snapshot();
        self.road.conform_to_terrain(&self.terrain, 0.06);
        self.road.carve_into_terrain(&mut self.terrain, 3.0, 1);
        self.rescatter_foliage();
        self.terrain_dirty = true;
        self.road_dirty = true;
        self.preview_dirty = true;
        self.dirty_file = true;
        self.status_msg = "Conformed & carved spline road into heightmap".to_string();
    }

    /// Re-scatters procedural foliage instances using current density and seed.
    pub fn rescatter_foliage(&mut self) {
        self.foliage_instances = scatter_foliage(
            &self.terrain,
            &self.foliage_palette,
            std::slice::from_ref(&self.road),
            self.foliage_density.max(0.05),
            self.foliage_seed,
        );
        self.foliage_dirty = true;
        self.status_msg = format!("Scattered {} foliage instances", self.foliage_instances.len());
    }

    /// Updates World Partition async streaming for `focus_pos`.
    pub fn tick_world_partition(&mut self, focus_pos: Vec3) {
        let _ = self.wp_grid.update_streaming(
            &[focus_pos],
            &self.terrain,
            &self.foliage_palette,
            std::slice::from_ref(&self.road),
            self.foliage_seed,
        );
    }

    /// Reconfigures the World Partition streaming grid.
    pub fn reset_world_partition(&mut self, cfg: WorldPartitionConfig) {
        self.wp_config = cfg;
        self.wp_grid = WorldPartitionGrid::new(cfg);
    }

    /// Builds GPU-uploadable terrain heightmap mesh.
    pub fn build_terrain_mesh(&self) -> MeshData {
        build_terrain_mesh(&self.terrain)
    }

    /// Builds GPU-uploadable Surface Nets voxel cave mesh.
    pub fn build_voxel_mesh(&self) -> MeshData {
        extract_surface_nets_mesh(&self.voxel, 0.0)
    }

    /// Builds GPU-uploadable spline road ribbon mesh.
    pub fn build_road_mesh(&self) -> MeshData {
        self.road
            .build_spline_ribbon_mesh(8, 0.08, [0.44, 0.36, 0.27, 1.0])
    }

    /// Groups scattered foliage instances into GPU batches keyed by [`FoliageKind`].
    pub fn build_foliage_batches(&self) -> Vec<(FoliageKind, Vec<GpuFoliageInstance>)> {
        let mut grouped: HashMap<FoliageKind, Vec<GpuFoliageInstance>> = HashMap::new();
        for inst in &self.foliage_instances {
            if let Some(sp) = self.foliage_palette.get(inst.species_index as usize) {
                grouped.entry(sp.kind).or_default().push(inst.to_gpu());
            }
        }
        FoliageKind::ALL
            .iter()
            .filter_map(|&kind| grouped.remove(&kind).map(|v| (kind, v)))
            .collect()
    }

    /// Generates an RGBA8 colorized heightmap/splatmap preview image with subtle directional hillshade.
    pub fn render_preview_rgba(&self) -> Vec<u8> {
        let mut pixels = Vec::with_capacity(PREVIEW_RES * PREVIEW_RES * 4);
        let (min_b, max_b) = self.terrain.world_bounds();
        let light_dir = Vec3::new(0.55, 0.72, 0.42).normalize();
        let max_h = self.terrain.max_height.max(1.0);

        for py in 0..PREVIEW_RES {
            let v = py as f32 / (PREVIEW_RES - 1) as f32;
            let z = min_b.y + v * (max_b.y - min_b.y);
            for px in 0..PREVIEW_RES {
                let u = px as f32 / (PREVIEW_RES - 1) as f32;
                let x = min_b.x + u * (max_b.x - min_b.x);
                let h = self.terrain.sample_height(x, z);
                let n = self.terrain.sample_normal(x, z);
                let shade = (0.36 + 0.64 * n.dot(light_dir).max(0.0)).clamp(0.25, 1.15);

                let base_rgb = if self.show_splat_overlay {
                    let w = self.terrain.sample_splat(x, z);
                    let mut rgb = [0.0f32; 3];
                    for c in 0..4 {
                        let lc = self.terrain.layers[c].color;
                        rgb[0] += lc[0] * w[c];
                        rgb[1] += lc[1] * w[c];
                        rgb[2] += lc[2] * w[c];
                    }
                    rgb
                } else {
                    let t = (h / max_h).clamp(0.0, 1.0);
                    [
                        0.12 + t * 0.76,
                        0.26 + (0.5 - (t - 0.5).abs()) * 0.45 + t * 0.25,
                        0.32 + t * 0.58,
                    ]
                };

                // Faint topographic contour lines every 2m.
                let contour = ((h * 0.5).fract() - 0.5).abs();
                let contour_dim = if contour < 0.04 { 0.86 } else { 1.0 };

                let r = (base_rgb[0] * shade * contour_dim * 255.0).clamp(0.0, 255.0) as u8;
                let g = (base_rgb[1] * shade * contour_dim * 255.0).clamp(0.0, 255.0) as u8;
                let b = (base_rgb[2] * shade * contour_dim * 255.0).clamp(0.0, 255.0) as u8;
                pixels.extend_from_slice(&[r, g, b, 255]);
            }
        }
        pixels
    }
}

fn brush_kind_matches(a: SculptBrushKind, b: SculptBrushKind) -> bool {
    matches!(
        (a, b),
        (SculptBrushKind::Raise, SculptBrushKind::Raise)
            | (SculptBrushKind::Lower, SculptBrushKind::Lower)
            | (SculptBrushKind::Smooth, SculptBrushKind::Smooth)
            | (SculptBrushKind::Flatten(_), SculptBrushKind::Flatten(_))
            | (SculptBrushKind::Noise, SculptBrushKind::Noise)
            | (SculptBrushKind::HydraulicErode, SculptBrushKind::HydraulicErode)
            | (SculptBrushKind::ThermalErode, SculptBrushKind::ThermalErode)
    ) || matches!((a, b), (SculptBrushKind::PaintSplat(x), SculptBrushKind::PaintSplat(y)) if x == y)
}

fn falloff_label(f: BrushFalloff) -> &'static str {
    match f {
        BrushFalloff::Smoothstep => "Smoothstep",
        BrushFalloff::Linear => "Linear",
        BrushFalloff::Constant => "Constant",
    }
}

/// Renders the Terrain & World Studio dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    let mut save_requested = false;
    let mut reset_requested = false;

    // Header toolbar
    theme::header_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            theme::badge(ui, "WORLD", theme::ACCENT_GREEN);
            ui.label(
                RichText::new(&app.terrain_editor.terrain.name)
                    .strong()
                    .color(theme::TEXT_PRIMARY)
                    .size(12.0),
            );
            if app.terrain_editor.dirty_file {
                theme::badge(ui, "UNSAVED", theme::ACCENT_AMBER);
            }
            ui.separator();
            ui.label(
                RichText::new(format!(
                    "{}×{}  ·  {:.0}m  ·  {} foliage",
                    app.terrain_editor.terrain.width,
                    app.terrain_editor.terrain.depth,
                    app.terrain_editor.terrain.max_height,
                    app.terrain_editor.foliage_instances.len()
                ))
                .monospace()
                .size(10.0)
                .color(theme::TEXT_MUTED),
            );

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Reset Valley").clicked() {
                    reset_requested = true;
                }
                if ui.small_button("Rebuild GPU").clicked() {
                    app.terrain_editor.terrain_dirty = true;
                    app.terrain_editor.voxel_dirty = true;
                    app.terrain_editor.road_dirty = true;
                    app.terrain_editor.foliage_dirty = true;
                    app.terrain_editor.force_preview_in_viewport = true;
                    app.set_toast("Queued full world GPU rebuild");
                }
                if ui
                    .add(
                        Button::new(RichText::new("Save .terrain.ron").size(10.5).color(theme::ACCENT_CYAN))
                            .fill(theme::BG_CARD),
                    )
                    .clicked()
                {
                    save_requested = true;
                }
                ui.separator();
                let can_redo = app.terrain_editor.history.can_redo();
                if ui
                    .add_enabled(can_redo, Button::new(RichText::new("Redo").size(10.5)).small())
                    .on_hover_text("Redo terrain sculpt or erosion")
                    .clicked()
                {
                    app.terrain_editor.redo_terrain();
                }
                let can_undo = app.terrain_editor.history.can_undo();
                if ui
                    .add_enabled(can_undo, Button::new(RichText::new("Undo").size(10.5)).small())
                    .on_hover_text("Undo terrain sculpt or erosion")
                    .clicked()
                {
                    app.terrain_editor.undo_terrain();
                }
            });
        });
    });

    if reset_requested {
        app.terrain_editor.reset_valley();
        app.set_toast("Reset Highland Valley preset");
    }
    if save_requested {
        let rel = app.terrain_editor.terrain_path.clone();
        let abs = app.assets.resolve_path(&rel);
        match app.terrain_editor.terrain.save_ron(&abs) {
            Ok(()) => {
                app.terrain_editor.dirty_file = false;
                app.terrain_editor.status_msg = format!("Saved {rel}");
                let _ = app.assets.scan();
                app.console.info("terrain", format!("Saved '{rel}'"));
                app.set_toast(format!("Saved {rel}"));
            }
            Err(err) => {
                app.console.error("terrain", format!("Save failed: {err}"));
            }
        }
    }

    ui.add_space(4.0);

    let total_w = ui.available_width();
    let left_w = (total_w * 0.34).clamp(220.0, 290.0);
    let body_h = ui.available_height().max(180.0);

    ui.horizontal_top(|ui| {
        // Left scrollable tool stack
        ui.allocate_ui_with_layout(
            egui::vec2(left_w, body_h),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ScrollArea::vertical()
                    .id_salt("terrain_tools_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 6.0;
                        show_sculpt_card(&mut app.terrain_editor, ui);
                        show_voxel_card(&mut app.terrain_editor, ui);
                        show_spline_card(&mut app.terrain_editor, ui);
                        show_foliage_card(&mut app.terrain_editor, ui);
                    });
            },
        );

        ui.add_space(4.0);

        // Right column: Interactive 2D Heightmap/Splatmap canvas + World Partition Grid
        let right_w = ui.available_width().max(180.0);
        ui.allocate_ui_with_layout(
            egui::vec2(right_w, body_h),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                let map_h = (body_h * 0.60).max(130.0);
                show_heightmap_canvas(&mut app.terrain_editor, ui, right_w, map_h);
                ui.add_space(6.0);
                show_world_partition_panel(&mut app.terrain_editor, app.camera.pivot, ui);
            },
        );
    });
}

fn show_sculpt_card(state: &mut TerrainEditorState, ui: &mut egui::Ui) {
    theme::card_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("▌").color(theme::ACCENT_CYAN).strong());
            ui.label(RichText::new("Heightmap Sculpt").strong().size(11.5).color(theme::TEXT_PRIMARY));
        });
        ui.add_space(4.0);

        let tools: [(&str, SculptBrushKind, Color32); 7] = [
            ("Raise", SculptBrushKind::Raise, theme::ACCENT_GREEN),
            ("Lower", SculptBrushKind::Lower, theme::ACCENT_RED),
            ("Smooth", SculptBrushKind::Smooth, theme::ACCENT_CYAN),
            ("Flatten", SculptBrushKind::Flatten(state.flatten_height), theme::ACCENT_AMBER),
            ("Noise", SculptBrushKind::Noise, theme::ACCENT_VIOLET),
            ("Hydraulic", SculptBrushKind::HydraulicErode, theme::ACCENT_TEAL),
            ("Thermal", SculptBrushKind::ThermalErode, theme::ACCENT_GOLD),
        ];
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
            for (label, kind, accent) in tools {
                let active = brush_kind_matches(state.brush_kind, kind);
                let btn = Button::new(
                    RichText::new(label)
                        .size(10.5)
                        .color(if active { Color32::WHITE } else { theme::TEXT_MUTED }),
                )
                .fill(if active {
                    Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 0x45)
                } else {
                    theme::BG_INPUT
                })
                .stroke(Stroke::new(1.0, if active { accent } else { theme::BORDER_SUBTLE }))
                .min_size(egui::vec2(52.0, 22.0));
                if ui.add(btn).clicked() {
                    state.brush_kind = kind;
                }
            }
        });

        ui.add_space(4.0);
        ui.label(RichText::new("Erosion Passes").size(10.0).color(theme::TEXT_DIM));
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
            if ui
                .add(
                    Button::new(
                        RichText::new(format!("Hydraulic ({})", state.erosion_droplets))
                            .size(10.0)
                            .color(theme::ACCENT_TEAL),
                    )
                    .fill(theme::BG_INPUT)
                    .stroke(Stroke::new(1.0, theme::ACCENT_TEAL)),
                )
                .on_hover_text("Simulate water droplets carving gullies across the terrain")
                .clicked()
            {
                state.run_hydraulic_erosion();
            }
            if ui
                .add(
                    Button::new(
                        RichText::new(format!("Thermal ({})", state.thermal_iterations))
                            .size(10.0)
                            .color(theme::ACCENT_GOLD),
                    )
                    .fill(theme::BG_INPUT)
                    .stroke(Stroke::new(1.0, theme::ACCENT_GOLD)),
                )
                .on_hover_text("Relax steep slopes downhill via talus erosion")
                .clicked()
            {
                state.run_thermal_erosion();
            }
        });

        ui.add_space(4.0);
        ui.label(RichText::new("Paint Splat Layer").size(10.0).color(theme::TEXT_DIM));
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
            for i in 0..4u8 {
                let layer = &state.terrain.layers[i as usize];
                let col = Color32::from_rgb(
                    (layer.color[0] * 255.0).clamp(0.0, 255.0) as u8,
                    (layer.color[1] * 255.0).clamp(0.0, 255.0) as u8,
                    (layer.color[2] * 255.0).clamp(0.0, 255.0) as u8,
                );
                let kind = SculptBrushKind::PaintSplat(i);
                let active = brush_kind_matches(state.brush_kind, kind);
                let btn = Button::new(
                    RichText::new(format!("Splat {i}"))
                        .size(10.0)
                        .color(if active { Color32::WHITE } else { theme::TEXT_PRIMARY }),
                )
                .fill(Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), if active { 0xB8 } else { 0x55 }))
                .stroke(Stroke::new(1.2, if active { theme::ACCENT_CYAN } else { col }))
                .min_size(egui::vec2(54.0, 20.0));
                if ui
                    .add(btn)
                    .on_hover_text(format!("Paint biome layer {i}: {}", layer.name))
                    .clicked()
                {
                    state.brush_kind = kind;
                }
            }
        });

        ui.add_space(4.0);
        ui.spacing_mut().slider_width = 104.0;
        ui.horizontal(|ui| {
            ui.label(RichText::new("Radius").size(10.5).color(theme::TEXT_MUTED));
            ui.add(Slider::new(&mut state.brush_radius, 1.0..=18.0).suffix(" m").fixed_decimals(1));
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Strength").size(10.5).color(theme::TEXT_MUTED));
            ui.add(Slider::new(&mut state.brush_strength, 0.2..=12.0).fixed_decimals(1));
        });
        if matches!(state.brush_kind, SculptBrushKind::Flatten(_)) {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Target Y").size(10.5).color(theme::TEXT_MUTED));
                ui.add(
                    Slider::new(&mut state.flatten_height, 0.0..=state.terrain.max_height)
                        .suffix(" m")
                        .fixed_decimals(1),
                );
            });
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new("Falloff").size(10.5).color(theme::TEXT_MUTED));
            ComboBox::from_id_salt("terrain_falloff_combo")
                .width(120.0)
                .selected_text(falloff_label(state.brush_falloff))
                .show_ui(ui, |ui| {
                    for f in [
                        BrushFalloff::Smoothstep,
                        BrushFalloff::Linear,
                        BrushFalloff::Constant,
                    ] {
                        ui.selectable_value(&mut state.brush_falloff, f, falloff_label(f));
                    }
                });
        });

        ui.horizontal(|ui| {
            if ui
                .checkbox(&mut state.show_splat_overlay, "Splatmap")
                .changed()
            {
                state.preview_dirty = true;
            }
            if ui.small_button("Auto Splats").clicked() {
                state.capture_undo_snapshot();
                state.terrain.recompute_auto_splats();
                state.terrain_dirty = true;
                state.preview_dirty = true;
                state.dirty_file = true;
                state.status_msg = "Recomputed slope/height biome splats".to_string();
            }
        });
    });
}

fn show_voxel_card(state: &mut TerrainEditorState, ui: &mut egui::Ui) {
    theme::card_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("▌").color(theme::ACCENT_AMBER).strong());
            ui.label(RichText::new("Voxel Cave (Surface Nets)").strong().size(11.5).color(theme::TEXT_PRIMARY));
        });
        ui.label(
            RichText::new(format!(
                "Grid {}×{}×{}  ·  voxel {:.2}m",
                state.voxel.nx, state.voxel.ny, state.voxel.nz, state.voxel.voxel_size
            ))
            .monospace()
            .size(9.5)
            .color(theme::TEXT_DIM),
        );
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
            if ui.small_button("Carve Tunnel").clicked() {
                state.voxel_carve_tunnel();
            }
            if ui.small_button("Add Rock").clicked() {
                state.voxel_add_rock();
            }
            if ui.small_button("Subtract Sphere").clicked() {
                state.voxel_subtract_sphere();
            }
            if ui.small_button("Reset Arch").clicked() {
                state.voxel_reset_arch();
            }
        });
    });
}

fn show_spline_card(state: &mut TerrainEditorState, ui: &mut egui::Ui) {
    theme::card_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("▌").color(theme::ACCENT_GOLD).strong());
            ui.label(RichText::new("Spline Road").strong().size(11.5).color(theme::TEXT_PRIMARY));
        });
        ui.label(
            RichText::new(format!(
                "{}  ·  {} pts  ·  {:?}",
                state.road.name,
                state.road.points.len(),
                state.road.kind
            ))
            .size(10.0)
            .color(theme::TEXT_MUTED),
        );
        ui.add_space(4.0);
        if ui
            .add(
                Button::new(RichText::new("Conform & Carve Road").size(10.5).color(theme::ACCENT_GOLD))
                    .fill(theme::BG_INPUT)
                    .stroke(Stroke::new(1.0, theme::ACCENT_GOLD)),
            )
            .clicked()
        {
            state.conform_and_carve_road();
        }
    });
}

fn show_foliage_card(state: &mut TerrainEditorState, ui: &mut egui::Ui) {
    theme::card_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("▌").color(theme::ACCENT_GREEN).strong());
            ui.label(RichText::new("Procedural Foliage").strong().size(11.5).color(theme::TEXT_PRIMARY));
        });
        ui.add_space(3.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Density").size(10.5).color(theme::TEXT_MUTED));
            ui.add(Slider::new(&mut state.foliage_density, 0.1..=2.5).fixed_decimals(2));
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Seed").size(10.5).color(theme::TEXT_MUTED));
            let mut seed_i64 = state.foliage_seed as i64;
            if ui.add(DragValue::new(&mut seed_i64).speed(1.0)).changed() {
                state.foliage_seed = seed_i64.max(0) as u64;
            }
            if ui
                .add(
                    Button::new(RichText::new("Scatter").size(10.5).color(theme::ACCENT_GREEN))
                        .fill(theme::BG_INPUT)
                        .stroke(Stroke::new(1.0, theme::ACCENT_GREEN)),
                )
                .clicked()
            {
                state.rescatter_foliage();
            }
        });
        ui.label(
            RichText::new(format!(
                "{} instances · {} species",
                state.foliage_instances.len(),
                state.foliage_palette.len()
            ))
            .monospace()
            .size(9.5)
            .color(theme::TEXT_DIM),
        );
    });
}

fn show_heightmap_canvas(
    state: &mut TerrainEditorState,
    ui: &mut egui::Ui,
    avail_w: f32,
    avail_h: f32,
) {
    theme::card_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Heightmap & Splatmap Canvas").strong().size(11.5).color(theme::TEXT_PRIMARY));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new("Click-drag to sculpt live")
                        .size(9.5)
                        .color(theme::TEXT_DIM),
                );
            });
        });
        ui.add_space(4.0);

        if state.preview_dirty || state.preview_texture.is_none() {
            let rgba = state.render_preview_rgba();
            let img = ColorImage::from_rgba_unmultiplied([PREVIEW_RES, PREVIEW_RES], &rgba);
            if let Some(tex) = state.preview_texture.as_mut() {
                tex.set(img, TextureOptions::LINEAR);
            } else {
                state.preview_texture = Some(ui.ctx().load_texture(
                    "terrain_heightmap_preview",
                    img,
                    TextureOptions::LINEAR,
                ));
            }
            state.preview_dirty = false;
        }

        let inner_h = (avail_h - 46.0).max(96.0);
        let side = (avail_w - 20.0).min(inner_h).max(96.0);
        let (canvas_rect, response) = ui.allocate_exact_size(egui::vec2(side, side), Sense::click_and_drag());
        let painter = ui.painter().with_clip_rect(canvas_rect);

        if let Some(tex) = &state.preview_texture {
            painter.image(
                tex.id(),
                canvas_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        } else {
            painter.rect_filled(canvas_rect, CornerRadius::same(4), theme::BG_INPUT);
        }

        // Overlay road spline path in warm amber.
        let (min_b, max_b) = state.terrain.world_bounds();
        let span_x = (max_b.x - min_b.x).max(1.0);
        let span_z = (max_b.y - min_b.y).max(1.0);
        let world_to_canvas = |p: Vec3| -> Pos2 {
            let u = (p.x - min_b.x) / span_x;
            let v = (p.z - min_b.y) / span_z;
            Pos2::new(
                canvas_rect.left() + u * canvas_rect.width(),
                canvas_rect.top() + v * canvas_rect.height(),
            )
        };
        let samples = state.road.sample_uniform(1.5);
        if samples.len() >= 2 {
            let pts: Vec<Pos2> = samples.iter().map(|(p, _, _)| world_to_canvas(*p)).collect();
            painter.add(egui::Shape::line(
                pts,
                Stroke::new(2.0, Color32::from_rgba_unmultiplied(0xFB, 0xBF, 0x24, 0xCC)),
            ));
        }

        // Interactive click-drag sculpting with single undo snapshot per stroke.
        if (response.clicked() || response.dragged()) && response.interact_pointer_pos().is_some() {
            if !state.stroke_undo_captured {
                state.capture_undo_snapshot();
                state.stroke_undo_captured = true;
            }
            if let Some(pos) = response.interact_pointer_pos() {
                let u = (pos.x - canvas_rect.left()) / canvas_rect.width();
                let v = (pos.y - canvas_rect.top()) / canvas_rect.height();
                let dt = ui.input(|i| i.stable_dt).clamp(0.016, 0.08);
                if state.apply_sculpt_at_uv(u, v, dt) {
                    state.force_preview_in_viewport = true;
                }
            }
        } else if !response.dragged() {
            state.stroke_undo_captured = false;
        }

        // Brush cursor ring.
        if let Some(hover) = response.hover_pos() {
            let radius_px = (state.brush_radius / span_x) * canvas_rect.width();
            painter.circle_stroke(hover, radius_px.max(4.0), Stroke::new(1.5, theme::ACCENT_CYAN));
        }

        painter.rect_stroke(
            canvas_rect,
            CornerRadius::same(4),
            Stroke::new(1.0, theme::BORDER_STRONG),
            StrokeKind::Inside,
        );
    });
}

fn show_world_partition_panel(
    state: &mut TerrainEditorState,
    camera_focus: Vec3,
    ui: &mut egui::Ui,
) {
    let stats = state.wp_grid.stats();
    let cells = state.wp_grid.cell_states();

    theme::card_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("▌").color(theme::ACCENT_TEAL).strong());
            ui.label(RichText::new("World Partition").strong().size(11.5).color(theme::TEXT_PRIMARY));
            theme::badge(ui, &format!("Loaded {}", stats.loaded_cells), theme::ACCENT_GREEN);
            theme::badge(ui, &format!("Loading {}", stats.loading_cells), theme::ACCENT_AMBER);
            theme::badge(
                ui,
                &format!("Unloaded {}", stats.unloaded_cells),
                Color32::from_rgb(0x64, 0x74, 0x8B),
            );
            ui.label(
                RichText::new(format!("{} inst", stats.total_streamed_instances))
                    .monospace()
                    .size(9.5)
                    .color(theme::TEXT_MUTED),
            );
        });
        ui.add_space(4.0);

        let grid_h = ui.available_height().clamp(72.0, 170.0);
        let grid_w = ui.available_width().max(120.0);
        let (rect, _) = ui.allocate_exact_size(egui::vec2(grid_w, grid_h), Sense::hover());
        let painter = ui.painter().with_clip_rect(rect);
        painter.rect_filled(rect, CornerRadius::same(4), theme::BG_INPUT);
        painter.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0, theme::BORDER_SUBTLE),
            StrokeKind::Inside,
        );

        if cells.is_empty() {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "Streaming grid initializing...",
                FontId::proportional(11.0),
                theme::TEXT_DIM,
            );
            return;
        }

        let min_cx = cells.iter().map(|(c, _)| c.cx).min().unwrap_or(0);
        let max_cx = cells.iter().map(|(c, _)| c.cx).max().unwrap_or(0);
        let min_cz = cells.iter().map(|(c, _)| c.cz).min().unwrap_or(0);
        let max_cz = cells.iter().map(|(c, _)| c.cz).max().unwrap_or(0);
        let cols = (max_cx - min_cx + 1).max(1) as f32;
        let rows = (max_cz - min_cz + 1).max(1) as f32;

        let pad = 10.0;
        let inner_w = (rect.width() - pad * 2.0).max(10.0);
        let inner_h = (rect.height() - pad * 2.0).max(10.0);
        let cell_px = (inner_w / cols).min(inner_h / rows).clamp(10.0, 38.0);
        let map_w = cell_px * cols;
        let map_h = cell_px * rows;
        let origin = Pos2::new(
            rect.center().x - map_w * 0.5,
            rect.center().y - map_h * 0.5,
        );

        for (coord, st) in &cells {
            let x = origin.x + (coord.cx - min_cx) as f32 * cell_px;
            let y = origin.y + (coord.cz - min_cz) as f32 * cell_px;
            let cell_rect = Rect::from_min_size(Pos2::new(x, y), egui::vec2(cell_px, cell_px))
                .shrink(1.5);
            let (fill, stroke) = match st {
                CellState::Loaded => (
                    Color32::from_rgba_unmultiplied(0x22, 0xC5, 0x5E, 0x88),
                    theme::ACCENT_GREEN,
                ),
                CellState::Loading => (
                    Color32::from_rgba_unmultiplied(0xF5, 0x9E, 0x0B, 0x88),
                    theme::ACCENT_AMBER,
                ),
                CellState::Unloaded => (
                    Color32::from_rgba_unmultiplied(0x33, 0x41, 0x55, 0x70),
                    Color32::from_rgb(0x47, 0x55, 0x69),
                ),
            };
            painter.rect_filled(cell_rect, CornerRadius::same(2), fill);
            painter.rect_stroke(cell_rect, CornerRadius::same(2), Stroke::new(1.0, stroke), StrokeKind::Inside);
            if cell_px >= 34.0 {
                painter.text(
                    cell_rect.center(),
                    Align2::CENTER_CENTER,
                    format!("{},{}", coord.cx, coord.cz),
                    FontId::monospace(8.5),
                    theme::TEXT_PRIMARY,
                );
            } else if cell_px >= 20.0 {
                painter.text(
                    cell_rect.center(),
                    Align2::CENTER_CENTER,
                    format!("{}:{}", coord.cx, coord.cz),
                    FontId::monospace(7.0),
                    theme::TEXT_PRIMARY,
                );
            }
        }

        // Camera streaming source marker
        let cs = state.wp_config.cell_size.max(1.0);
        let fx = origin.x + ((camera_focus.x / cs) - min_cx as f32) * cell_px;
        let fz = origin.y + ((camera_focus.z / cs) - min_cz as f32) * cell_px;
        let cam_pt = Pos2::new(
            fx.clamp(origin.x, origin.x + map_w),
            fz.clamp(origin.y, origin.y + map_h),
        );
        painter.circle_filled(cam_pt, 4.0, theme::ACCENT_CYAN);
        painter.circle_stroke(cam_pt, 6.0, Stroke::new(1.2, Color32::WHITE));
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_brush_sculpting_modifies_height_and_marks_dirty() {
        let mut ed = TerrainEditorState {
            terrain_dirty: false,
            preview_dirty: false,
            brush_kind: SculptBrushKind::Raise,
            brush_radius: 6.0,
            brush_strength: 5.0,
            ..Default::default()
        };

        let h_before = ed.terrain.sample_height(0.0, 0.0);
        assert!(ed.apply_sculpt_at_uv(0.5, 0.5, 0.25));
        let h_after = ed.terrain.sample_height(0.0, 0.0);
        assert!(h_after > h_before, "Raise brush should lift center height");
        assert!(ed.terrain_dirty);
        assert!(ed.preview_dirty);
        assert!(ed.dirty_file);
    }

    #[test]
    fn terrain_splat_paint_voxel_spline_and_foliage_ops_work() {
        let mut ed = TerrainEditorState {
            brush_kind: SculptBrushKind::PaintSplat(3),
            brush_strength: 10.0,
            ..Default::default()
        };
        assert!(ed.apply_sculpt_at_uv(0.5, 0.5, 1.0));
        let splat = ed.terrain.sample_splat(0.0, 0.0);
        assert!(splat[3] > 0.9, "expected snow splat layer painted");

        ed.voxel_dirty = false;
        ed.voxel_carve_tunnel();
        assert!(ed.voxel_dirty);
        let mesh = ed.build_voxel_mesh();
        assert!(!mesh.vertices.is_empty() && !mesh.indices.is_empty());

        ed.road_dirty = false;
        ed.conform_and_carve_road();
        assert!(ed.road_dirty);

        ed.foliage_density = 0.8;
        ed.foliage_seed = 99;
        ed.rescatter_foliage();
        assert!(!ed.foliage_instances.is_empty());
        let batches = ed.build_foliage_batches();
        assert!(!batches.is_empty());

        let rgba = ed.render_preview_rgba();
        assert_eq!(rgba.len(), PREVIEW_RES * PREVIEW_RES * 4);
    }

    #[test]
    fn erosion_and_undo_redo_round_trip() {
        let mut ed = TerrainEditorState::default();
        let baseline = ed.terrain.heights.clone();

        ed.capture_undo_snapshot();
        ed.brush_kind = SculptBrushKind::Raise;
        assert!(ed.apply_sculpt_at_uv(0.5, 0.5, 0.3));
        let sculpted = ed.terrain.heights.clone();
        assert_ne!(sculpted, baseline);

        assert!(ed.run_hydraulic_erosion());
        let eroded = ed.terrain.heights.clone();
        assert_ne!(eroded, sculpted);

        assert!(ed.run_thermal_erosion());
        assert_ne!(ed.terrain.heights, eroded);

        assert!(ed.undo_terrain());
        assert_eq!(ed.terrain.heights, eroded);
        assert!(ed.undo_terrain());
        assert_eq!(ed.terrain.heights, sculpted);
        assert!(ed.undo_terrain());
        assert_eq!(ed.terrain.heights, baseline);

        assert!(ed.redo_terrain());
        assert_eq!(ed.terrain.heights, sculpted);
    }
}
