//! Heightmap terrain storage, deterministic presets, sculpting brushes, RON I/O, and mesh builders.

use std::fs;
use std::path::Path;

use aether_assets::{MeshData, Vertex3D};
use glam::{Vec2, Vec3};
use ron::ser::PrettyConfig;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors produced when reading or writing terrain RON assets.
#[derive(Debug, Error)]
pub enum TerrainError {
    #[error("terrain I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("terrain RON serialization error: {0}")]
    RonSerialize(#[from] ron::Error),
    #[error("terrain RON deserialization error: {0}")]
    RonDeserialize(#[from] ron::error::SpannedError),
}

/// Visual/material metadata for one of the four terrain splat layers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerrainLayer {
    pub name: String,
    pub color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
}

/// Sculpting or splat-painting operation applied through [`TerrainAsset::apply_brush`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum SculptBrushKind {
    Raise,
    Lower,
    Smooth,
    Flatten(f32),
    Noise,
    PaintSplat(u8),
}

/// Radial weight curve used by [`SculptBrush`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BrushFalloff {
    Smoothstep,
    Linear,
    Constant,
}

impl BrushFalloff {
    /// Evaluates radial falloff for normalized distance `d` in `[0.0, 1.0]`.
    pub fn evaluate(self, d: f32) -> f32 {
        let clamped = d.clamp(0.0, 1.0);
        match self {
            Self::Smoothstep => {
                let t = 1.0 - clamped;
                t * t * (3.0 - 2.0 * t)
            }
            Self::Linear => 1.0 - clamped,
            Self::Constant => 1.0,
        }
    }
}

/// Interactive terrain sculpt / splat brush parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SculptBrush {
    pub kind: SculptBrushKind,
    pub radius: f32,
    pub strength: f32,
    pub falloff: BrushFalloff,
}

/// Regular-grid heightfield with 4-channel normalized biome splat weights.
///
/// Uses right-handed Y-up coordinates centered around `(0.0, 0.0)` in the XZ plane.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerrainAsset {
    pub name: String,
    pub width: u32,
    pub depth: u32,
    pub cell_size: f32,
    pub max_height: f32,
    pub heights: Vec<f32>,
    pub splat_weights: Vec<[f32; 4]>,
    pub layers: [TerrainLayer; 4],
}

impl TerrainAsset {
    /// Creates a deterministic 65x65 Highland Valley preset (`cell_size: 1.0`, `max_height: 16.0`)
    /// centered at `(0, 0)` with lush grass lowlands, warm dirt meadows, rocky slopes, and snowy ridges.
    pub fn preset_highland_valley() -> Self {
        let width: u32 = 65;
        let depth: u32 = 65;
        let cell_size = 1.0_f32;
        let max_height = 16.0_f32;
        let half_w = (width - 1) as f32 * cell_size * 0.5;
        let half_d = (depth - 1) as f32 * cell_size * 0.5;

        let total = (width * depth) as usize;
        let mut heights = Vec::with_capacity(total);
        let splat_weights = vec![[1.0, 0.0, 0.0, 0.0]; total];

        for iz in 0..depth {
            let z = -half_d + iz as f32 * cell_size;
            for ix in 0..width {
                let x = -half_w + ix as f32 * cell_size;

                // Winding central valley axis curving gently from +Z toward -Z.
                let valley_center_x = (z * 0.085).sin() * 5.2 + (z * 0.031 + 0.6).cos() * 2.0;
                let dist_from_valley = (x - valley_center_x).abs();

                // Broad valley bowl rising into flanking foothills and dramatic outer ridges.
                let side_rise = smoothstep(5.0, 29.0, dist_from_valley);
                let back_ridge = smoothstep(-8.0, -31.0, z) * 0.72;
                let front_knoll = smoothstep(18.0, 32.0, z) * 0.25;
                let ridge_mask = (side_rise + back_ridge * (1.0 - side_rise * 0.4) + front_knoll)
                    .clamp(0.0, 1.0);

                // Layered deterministic fBm noise for rolling hills and rugged peaks.
                let macro_hill = fbm2d(x * 0.048 + 3.1, z * 0.048 - 1.7, 4);
                let detail = fbm2d(x * 0.14 - 7.4, z * 0.14 + 5.2, 3);
                let crag = (1.0 - (fbm2d(x * 0.09 + 11.0, z * 0.09 - 4.0, 3) * 2.0 - 1.0).abs())
                    .powf(1.6);

                let base_floor = 2.0 + macro_hill * 1.4 + (detail - 0.5) * 0.45;
                let hill_height = ridge_mask * (8.6 + macro_hill * 4.2 + crag * 2.6)
                    + ridge_mask * ridge_mask * 1.4;

                let h = (base_floor + hill_height).clamp(0.0, max_height);
                heights.push(h);
            }
        }

        let layers = [
            TerrainLayer {
                name: "Lush Grass".to_string(),
                color: [0.15, 0.36, 0.09, 1.0],
                roughness: 0.86,
                metallic: 0.0,
            },
            TerrainLayer {
                name: "Warm Dirt".to_string(),
                color: [0.36, 0.25, 0.14, 1.0],
                roughness: 0.92,
                metallic: 0.0,
            },
            TerrainLayer {
                name: "Alpine Rock".to_string(),
                color: [0.27, 0.26, 0.25, 1.0],
                roughness: 0.80,
                metallic: 0.04,
            },
            TerrainLayer {
                name: "Ridge Snow".to_string(),
                color: [0.85, 0.89, 0.95, 1.0],
                roughness: 0.58,
                metallic: 0.0,
            },
        ];

        let mut asset = Self {
            name: "Highland Valley".to_string(),
            width,
            depth,
            cell_size,
            max_height,
            heights,
            splat_weights,
            layers,
        };
        asset.recompute_auto_splats();
        asset
    }

    /// Saves this terrain asset as pretty-printed RON.
    pub fn save_ron(&self, path: impl AsRef<Path>) -> Result<(), TerrainError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let encoded = ron::ser::to_string_pretty(self, PrettyConfig::default())?;
        fs::write(path, encoded)?;
        Ok(())
    }

    /// Loads a terrain asset from a RON file.
    pub fn load_ron(path: impl AsRef<Path>) -> Result<Self, TerrainError> {
        let raw = fs::read_to_string(path)?;
        let asset: Self = ron::from_str(&raw)?;
        Ok(asset)
    }

    /// Returns the `(min_xz, max_xz)` world-space bounds of the heightfield.
    pub fn world_bounds(&self) -> (Vec2, Vec2) {
        let half_w = self.width.saturating_sub(1) as f32 * self.cell_size * 0.5;
        let half_d = self.depth.saturating_sub(1) as f32 * self.cell_size * 0.5;
        (Vec2::new(-half_w, -half_d), Vec2::new(half_w, half_d))
    }

    /// Returns the world-space `(x, z)` coordinate of grid vertex `(ix, iz)`.
    #[inline]
    pub fn vertex_xz(&self, ix: usize, iz: usize) -> Vec2 {
        let (min_b, _) = self.world_bounds();
        Vec2::new(
            min_b.x + ix as f32 * self.cell_size,
            min_b.y + iz as f32 * self.cell_size,
        )
    }

    #[inline]
    pub(crate) fn grid_index(&self, ix: usize, iz: usize) -> usize {
        iz * self.width as usize + ix
    }

    #[inline]
    fn is_valid_grid(&self) -> bool {
        self.width >= 2
            && self.depth >= 2
            && self.cell_size.is_finite()
            && self.cell_size > 0.0
            && self.heights.len() >= (self.width * self.depth) as usize
    }

    /// Bilinearly samples world-space terrain height at `(x, z)`, clamping outside bounds.
    pub fn sample_height(&self, x: f32, z: f32) -> f32 {
        if !self.is_valid_grid() || !x.is_finite() || !z.is_finite() {
            return 0.0;
        }
        let (min_b, _) = self.world_bounds();
        let max_ix = (self.width - 1) as f32;
        let max_iz = (self.depth - 1) as f32;

        let gx = ((x - min_b.x) / self.cell_size).clamp(0.0, max_ix);
        let gz = ((z - min_b.y) / self.cell_size).clamp(0.0, max_iz);

        let x0 = gx.floor() as usize;
        let z0 = gz.floor() as usize;
        let x1 = (x0 + 1).min(self.width as usize - 1);
        let z1 = (z0 + 1).min(self.depth as usize - 1);
        let tx = gx - x0 as f32;
        let tz = gz - z0 as f32;

        let h00 = self.heights[self.grid_index(x0, z0)];
        let h10 = self.heights[self.grid_index(x1, z0)];
        let h01 = self.heights[self.grid_index(x0, z1)];
        let h11 = self.heights[self.grid_index(x1, z1)];

        let hx0 = h00 + (h10 - h00) * tx;
        let hx1 = h01 + (h11 - h01) * tx;
        hx0 + (hx1 - hx0) * tz
    }

    /// Estimates the smooth outward unit surface normal at `(x, z)` via central finite differences.
    pub fn sample_normal(&self, x: f32, z: f32) -> Vec3 {
        if !self.is_valid_grid() {
            return Vec3::Y;
        }
        let eps = (self.cell_size * 0.5).max(0.05);
        let h_l = self.sample_height(x - eps, z);
        let h_r = self.sample_height(x + eps, z);
        let h_d = self.sample_height(x, z - eps);
        let h_u = self.sample_height(x, z + eps);

        Vec3::new(h_l - h_r, 2.0 * eps, h_d - h_u).normalize_or(Vec3::Y)
    }

    /// Bilinearly samples and normalizes the 4-layer splat weights at `(x, z)`.
    pub fn sample_splat(&self, x: f32, z: f32) -> [f32; 4] {
        let required = (self.width * self.depth) as usize;
        if !self.is_valid_grid()
            || self.splat_weights.len() < required
            || !x.is_finite()
            || !z.is_finite()
        {
            return [1.0, 0.0, 0.0, 0.0];
        }
        let (min_b, _) = self.world_bounds();
        let max_ix = (self.width - 1) as f32;
        let max_iz = (self.depth - 1) as f32;

        let gx = ((x - min_b.x) / self.cell_size).clamp(0.0, max_ix);
        let gz = ((z - min_b.y) / self.cell_size).clamp(0.0, max_iz);

        let x0 = gx.floor() as usize;
        let z0 = gz.floor() as usize;
        let x1 = (x0 + 1).min(self.width as usize - 1);
        let z1 = (z0 + 1).min(self.depth as usize - 1);
        let tx = gx - x0 as f32;
        let tz = gz - z0 as f32;

        let s00 = self.splat_weights[self.grid_index(x0, z0)];
        let s10 = self.splat_weights[self.grid_index(x1, z0)];
        let s01 = self.splat_weights[self.grid_index(x0, z1)];
        let s11 = self.splat_weights[self.grid_index(x1, z1)];

        let mut out = [0.0_f32; 4];
        for c in 0..4 {
            let sx0 = s00[c] + (s10[c] - s00[c]) * tx;
            let sx1 = s01[c] + (s11[c] - s01[c]) * tx;
            out[c] = (sx0 + (sx1 - sx0) * tz).max(0.0);
        }
        normalize_splat(out)
    }

    /// Recomputes normalized biome splat weights from elevation, slope, and meadow noise.
    pub fn recompute_auto_splats(&mut self) {
        if !self.is_valid_grid() {
            return;
        }
        let w = self.width as usize;
        let d = self.depth as usize;
        let total = w * d;
        if self.splat_weights.len() != total {
            self.splat_weights.resize(total, [1.0, 0.0, 0.0, 0.0]);
        }
        let max_h = self.max_height.max(1e-4);

        for iz in 0..d {
            for ix in 0..w {
                let idx = self.grid_index(ix, iz);
                let xz = self.vertex_xz(ix, iz);
                let h_norm = (self.heights[idx] / max_h).clamp(0.0, 1.0);
                let normal = self.sample_normal(xz.x, xz.y);
                let slope = (1.0 - normal.y.clamp(0.0, 1.0)).clamp(0.0, 1.0);

                // Gentle deterministic patch noise breaks up uniform lowland grass with warm dirt.
                let dirt_patch = fbm2d(xz.x * 0.11 + 19.3, xz.y * 0.11 - 8.7, 2);

                let rock = smoothstep(0.11, 0.34, slope) * 1.15
                    + smoothstep(0.56, 0.80, h_norm) * 0.35;
                let snow = smoothstep(0.64, 0.86, h_norm) * (1.0 - smoothstep(0.20, 0.42, slope));
                let dirt = (smoothstep(0.04, 0.16, slope) * 0.55
                    + smoothstep(0.58, 0.82, dirt_patch) * 0.55)
                    * (1.0 - smoothstep(0.55, 0.78, h_norm));
                let grass = (1.0 - smoothstep(0.46, 0.76, h_norm))
                    * (1.0 - smoothstep(0.12, 0.30, slope))
                    * 1.05;

                let mut weights = [
                    grass.max(0.0),
                    dirt.max(0.0),
                    rock.max(0.0),
                    snow.max(0.0),
                ];
                let sum: f32 = weights.iter().sum();
                if sum <= 1e-6 {
                    weights = [1.0, 0.0, 0.0, 0.0];
                } else {
                    let inv = 1.0 / sum;
                    for item in &mut weights {
                        *item *= inv;
                    }
                }
                self.splat_weights[idx] = weights;
            }
        }
    }

    /// Applies a sculpting or splat-painting brush centered at `world_xz`.
    ///
    /// Returns `true` if at least one grid vertex was modified.
    pub fn apply_brush(&mut self, world_xz: Vec2, brush: SculptBrush, dt: f32) -> bool {
        if !self.is_valid_grid()
            || !world_xz.is_finite()
            || !brush.radius.is_finite()
            || !brush.strength.is_finite()
            || !dt.is_finite()
            || brush.radius <= 0.0
            || brush.strength <= 0.0
            || dt <= 0.0
        {
            return false;
        }

        let w = self.width as usize;
        let d = self.depth as usize;
        let (min_b, _) = self.world_bounds();
        let min_ix = (((world_xz.x - brush.radius - min_b.x) / self.cell_size).floor() as isize)
            .clamp(0, w as isize - 1) as usize;
        let max_ix = (((world_xz.x + brush.radius - min_b.x) / self.cell_size).ceil() as isize)
            .clamp(0, w as isize - 1) as usize;
        let min_iz = (((world_xz.y - brush.radius - min_b.y) / self.cell_size).floor() as isize)
            .clamp(0, d as isize - 1) as usize;
        let max_iz = (((world_xz.y + brush.radius - min_b.y) / self.cell_size).ceil() as isize)
            .clamp(0, d as isize - 1) as usize;

        if min_ix > max_ix || min_iz > max_iz {
            return false;
        }

        let snapshot = if matches!(brush.kind, SculptBrushKind::Smooth) {
            Some(self.heights.clone())
        } else {
            None
        };
        let total = w * d;
        if matches!(brush.kind, SculptBrushKind::PaintSplat(_)) && self.splat_weights.len() != total
        {
            self.splat_weights.resize(total, [1.0, 0.0, 0.0, 0.0]);
        }

        let mut changed = false;
        for iz in min_iz..=max_iz {
            for ix in min_ix..=max_ix {
                let p = self.vertex_xz(ix, iz);
                let dist = p.distance(world_xz);
                if dist > brush.radius {
                    continue;
                }
                let falloff = brush.falloff.evaluate(dist / brush.radius);
                if falloff <= 0.0 {
                    continue;
                }

                let idx = self.grid_index(ix, iz);
                match brush.kind {
                    SculptBrushKind::Raise => {
                        let old = self.heights[idx];
                        let next = (old + brush.strength * falloff * dt).clamp(0.0, self.max_height);
                        self.heights[idx] = next;
                        if (next - old).abs() > 1e-6 {
                            changed = true;
                        }
                    }
                    SculptBrushKind::Lower => {
                        let old = self.heights[idx];
                        let next = (old - brush.strength * falloff * dt).clamp(0.0, self.max_height);
                        self.heights[idx] = next;
                        if (next - old).abs() > 1e-6 {
                            changed = true;
                        }
                    }
                    SculptBrushKind::Flatten(target_h) => {
                        if target_h.is_finite() {
                            let target = target_h.clamp(0.0, self.max_height);
                            let alpha = (brush.strength * falloff * dt).clamp(0.0, 1.0);
                            let old = self.heights[idx];
                            let next = old + (target - old) * alpha;
                            self.heights[idx] = next;
                            if (next - old).abs() > 1e-6 {
                                changed = true;
                            }
                        }
                    }
                    SculptBrushKind::Smooth => {
                        let src = snapshot.as_ref().expect("snapshot created for Smooth");
                        let mut sum = 0.0_f32;
                        let mut count = 0_u32;
                        let x0 = ix.saturating_sub(1);
                        let x1 = (ix + 1).min(w - 1);
                        let z0 = iz.saturating_sub(1);
                        let z1 = (iz + 1).min(d - 1);
                        for nz in z0..=z1 {
                            for nx in x0..=x1 {
                                sum += src[nz * w + nx];
                                count += 1;
                            }
                        }
                        if count > 0 {
                            let avg = sum / count as f32;
                            let alpha = (brush.strength * falloff * dt).clamp(0.0, 1.0);
                            let old = src[idx];
                            let next = (old + (avg - old) * alpha).clamp(0.0, self.max_height);
                            self.heights[idx] = next;
                            if (next - old).abs() > 1e-6 {
                                changed = true;
                            }
                        }
                    }
                    SculptBrushKind::Noise => {
                        let n = fbm2d(p.x * 0.27 + 4.3, p.y * 0.27 - 2.9, 3) * 2.0 - 1.0;
                        let old = self.heights[idx];
                        let next =
                            (old + n * brush.strength * falloff * dt).clamp(0.0, self.max_height);
                        self.heights[idx] = next;
                        if (next - old).abs() > 1e-6 {
                            changed = true;
                        }
                    }
                    SculptBrushKind::PaintSplat(layer) => {
                        let target_ch = (layer as usize).min(3);
                        let alpha = (brush.strength * falloff * dt).clamp(0.0, 1.0);
                        let mut wts = self.splat_weights[idx];
                        let old = wts;
                        for (c, wt) in wts.iter_mut().enumerate() {
                            let goal = if c == target_ch { 1.0 } else { 0.0 };
                            *wt = (*wt + (goal - *wt) * alpha).max(0.0);
                        }
                        let norm = normalize_splat(wts);
                        self.splat_weights[idx] = norm;
                        if (0..4).any(|c| (norm[c] - old[c]).abs() > 1e-6) {
                            changed = true;
                        }
                    }
                }
            }
        }

        changed
    }
}

/// Builds a full-resolution indexed mesh for the entire [`TerrainAsset`].
///
/// Triangles use outward counter-clockwise winding facing `+Y`, smooth normals sampled
/// from the heightfield, tiled UVs, and blended 4-layer linear vertex colors.
pub fn build_terrain_mesh(terrain: &TerrainAsset) -> MeshData {
    if !terrain.is_valid_grid() {
        return MeshData::new(Vec::new(), Vec::new());
    }
    build_terrain_subgrid_mesh(
        terrain,
        0,
        0,
        terrain.width as usize - 1,
        terrain.depth as usize - 1,
    )
}

/// Builds an indexed mesh for chunk `(cx, cz)` covering `chunk_cells x chunk_cells` quads.
///
/// Adjacent chunks sample the global heightfield normals so seams match without cracks.
pub fn build_terrain_chunk_mesh(
    terrain: &TerrainAsset,
    cx: usize,
    cz: usize,
    chunk_cells: usize,
) -> MeshData {
    if !terrain.is_valid_grid() || chunk_cells == 0 {
        return MeshData::new(Vec::new(), Vec::new());
    }
    let max_x = terrain.width as usize - 1;
    let max_z = terrain.depth as usize - 1;
    let x0 = cx.saturating_mul(chunk_cells);
    let z0 = cz.saturating_mul(chunk_cells);
    if x0 >= max_x || z0 >= max_z {
        return MeshData::new(Vec::new(), Vec::new());
    }
    let x1 = x0.saturating_add(chunk_cells).min(max_x);
    let z1 = z0.saturating_add(chunk_cells).min(max_z);
    build_terrain_subgrid_mesh(terrain, x0, z0, x1, z1)
}

/// Builds the terrain mesh overlapping the given world-space XZ bounds, snapped to grid vertices.
pub(crate) fn build_terrain_region_mesh(
    terrain: &TerrainAsset,
    bounds_min: Vec2,
    bounds_max: Vec2,
) -> Option<MeshData> {
    if !terrain.is_valid_grid() {
        return None;
    }
    let (t_min, t_max) = terrain.world_bounds();
    if bounds_max.x <= t_min.x
        || bounds_min.x >= t_max.x
        || bounds_max.y <= t_min.y
        || bounds_min.y >= t_max.y
    {
        return None;
    }
    let max_x = terrain.width as usize - 1;
    let max_z = terrain.depth as usize - 1;

    let fx0 = ((bounds_min.x - t_min.x) / terrain.cell_size).floor();
    let fz0 = ((bounds_min.y - t_min.y) / terrain.cell_size).floor();
    let fx1 = ((bounds_max.x - t_min.x) / terrain.cell_size).ceil();
    let fz1 = ((bounds_max.y - t_min.y) / terrain.cell_size).ceil();

    let x0 = (fx0 as isize).clamp(0, max_x as isize) as usize;
    let z0 = (fz0 as isize).clamp(0, max_z as isize) as usize;
    let x1 = (fx1 as isize).clamp(0, max_x as isize) as usize;
    let z1 = (fz1 as isize).clamp(0, max_z as isize) as usize;

    if x0 >= x1 || z0 >= z1 {
        return None;
    }
    Some(build_terrain_subgrid_mesh(terrain, x0, z0, x1, z1))
}

fn build_terrain_subgrid_mesh(
    terrain: &TerrainAsset,
    x0: usize,
    z0: usize,
    x1: usize,
    z1: usize,
) -> MeshData {
    let cols = x1 - x0 + 1;
    let rows = z1 - z0 + 1;
    let uv_scale = 0.125_f32;
    let has_splats = terrain.splat_weights.len() >= (terrain.width * terrain.depth) as usize;

    let mut vertices = Vec::with_capacity(cols * rows);
    let mut indices = Vec::with_capacity((cols - 1) * (rows - 1) * 6);

    for iz in z0..=z1 {
        for ix in x0..=x1 {
            let xz = terrain.vertex_xz(ix, iz);
            let idx = terrain.grid_index(ix, iz);
            let y = terrain.heights[idx];
            let normal = terrain.sample_normal(xz.x, xz.y);
            let weights = if has_splats {
                normalize_splat(terrain.splat_weights[idx])
            } else {
                [1.0, 0.0, 0.0, 0.0]
            };

            let mut color = [0.0_f32; 4];
            for (layer_idx, weight) in weights.iter().enumerate() {
                let lc = terrain.layers[layer_idx].color;
                color[0] += lc[0] * weight;
                color[1] += lc[1] * weight;
                color[2] += lc[2] * weight;
                color[3] += lc[3] * weight;
            }
            // Subtle deterministic micro-tint adds depth across large meadows/ridges.
            let tint = 0.93 + 0.14 * value_noise2d(xz.x * 0.42 + 13.7, xz.y * 0.42 - 9.1);
            color[0] = (color[0] * tint).clamp(0.0, 1.0);
            color[1] = (color[1] * tint).clamp(0.0, 1.0);
            color[2] = (color[2] * tint).clamp(0.0, 1.0);
            color[3] = color[3].clamp(0.0, 1.0);

            vertices.push(Vertex3D {
                position: [xz.x, y, xz.y],
                normal: normal.to_array(),
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv: [xz.x * uv_scale, xz.y * uv_scale],
                color,
            });
        }
    }

    let stride = cols as u32;
    for r in 0..(rows - 1) as u32 {
        for c in 0..(cols - 1) as u32 {
            // Matches aether-assets `create_plane`: CCW outward winding facing +Y.
            let a = r * stride + c;
            let b = a + 1;
            let cc = a + stride;
            let d = cc + 1;
            indices.extend_from_slice(&[a, cc, d, a, d, b]);
        }
    }

    let mut mesh = MeshData::new(vertices, indices);
    mesh.compute_tangents();
    mesh.compute_aabb();
    mesh
}

pub(crate) fn normalize_splat(mut weights: [f32; 4]) -> [f32; 4] {
    for w in &mut weights {
        if !w.is_finite() || *w < 0.0 {
            *w = 0.0;
        }
    }
    let sum: f32 = weights.iter().sum();
    if sum <= 1e-8 || !sum.is_finite() {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let inv = 1.0 / sum;
    for w in &mut weights {
        *w *= inv;
    }
    weights
}

pub(crate) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() <= 1e-8 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn hash2i(x: i32, z: i32) -> f32 {
    let mut n = (x as u32).wrapping_mul(374_761_393) ^ (z as u32).wrapping_mul(668_265_263);
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    n ^= n >> 16;
    (n as f32) / (u32::MAX as f32)
}

pub(crate) fn value_noise2d(x: f32, z: f32) -> f32 {
    let xi = x.floor() as i32;
    let zi = z.floor() as i32;
    let xf = x - xi as f32;
    let zf = z - zi as f32;
    let u = xf * xf * (3.0 - 2.0 * xf);
    let v = zf * zf * (3.0 - 2.0 * zf);

    let a = hash2i(xi, zi);
    let b = hash2i(xi + 1, zi);
    let c = hash2i(xi, zi + 1);
    let d = hash2i(xi + 1, zi + 1);

    let ab = a + (b - a) * u;
    let cd = c + (d - c) * u;
    ab + (cd - ab) * v
}

pub(crate) fn fbm2d(x: f32, z: f32, octaves: u32) -> f32 {
    let mut sum = 0.0_f32;
    let mut amp = 0.5_f32;
    let mut freq = 1.0_f32;
    let mut norm = 0.0_f32;
    for _ in 0..octaves.max(1) {
        sum += amp * value_noise2d(x * freq, z * freq);
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    if norm > 0.0 {
        sum / norm
    } else {
        0.0
    }
}
