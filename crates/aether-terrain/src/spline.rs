//! 3D Catmull-Rom splines for roads, rivers, fences, and paths with terrain carving and ribbon meshes.

use aether_assets::{MeshData, Vertex3D};
use glam::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::heightmap::{normalize_splat, smoothstep, TerrainAsset};

/// Semantic category of a [`Spline3D`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SplineKind {
    Road,
    River,
    Fence,
    Path,
}

/// Control vertex of a [`Spline3D`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SplineControlPoint {
    pub position: Vec3,
    pub width: f32,
    pub roll: f32,
}

/// Uniform Catmull-Rom 3D spline supporting open or closed loops.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Spline3D {
    pub name: String,
    pub kind: SplineKind,
    pub closed: bool,
    pub points: Vec<SplineControlPoint>,
}

impl Spline3D {
    /// Creates a graceful S-curving valley road preset conformed to `terrain`.
    pub fn preset_valley_road(terrain: &TerrainAsset) -> Self {
        let (min_b, max_b) = terrain.world_bounds();
        let z_min = min_b.y + 4.0;
        let z_max = max_b.y - 4.0;
        let sample_count = 9_usize;
        let mut points = Vec::with_capacity(sample_count);
        for i in 0..sample_count {
            let frac = i as f32 / (sample_count - 1) as f32;
            let z = z_max + (z_min - z_max) * frac;
            let x = (z * 0.085).sin() * 5.2 + (z * 0.031 + 0.6).cos() * 2.0;
            let y = terrain.sample_height(x, z) + 0.04;
            let width = 3.2 + 0.4 * (frac * std::f32::consts::PI).sin();
            points.push(SplineControlPoint {
                position: Vec3::new(x, y, z),
                width,
                roll: 0.0,
            });
        }
        Self {
            name: "Valley Road".to_string(),
            kind: SplineKind::Road,
            closed: false,
            points,
        }
    }

    fn span_count(&self) -> usize {
        if self.points.len() < 2 {
            0
        } else if self.closed {
            self.points.len()
        } else {
            self.points.len() - 1
        }
    }

    fn control_point(&self, idx: isize) -> SplineControlPoint {
        let n = self.points.len() as isize;
        if self.closed {
            self.points[idx.rem_euclid(n) as usize]
        } else if idx < 0 {
            let p0 = self.points[0];
            let p1 = self.points[1];
            SplineControlPoint {
                position: p0.position * 2.0 - p1.position,
                width: p0.width,
                roll: p0.roll,
            }
        } else if idx >= n {
            let last = self.points[(n - 1) as usize];
            let prev = self.points[(n - 2) as usize];
            SplineControlPoint {
                position: last.position * 2.0 - prev.position,
                width: last.width,
                roll: last.roll,
            }
        } else {
            self.points[idx as usize]
        }
    }

    fn segment_params(&self, t: f32) -> Option<(usize, f32)> {
        let spans = self.span_count();
        if spans == 0 {
            return None;
        }
        let u = if self.closed {
            t.rem_euclid(1.0)
        } else {
            t.clamp(0.0, 1.0)
        };
        let scaled = u * spans as f32;
        if !self.closed && u >= 1.0 {
            Some((spans - 1, 1.0))
        } else {
            let seg = (scaled.floor() as usize).min(spans - 1);
            Some((seg, scaled - seg as f32))
        }
    }

    fn evaluate_full(&self, t: f32) -> (Vec3, f32, f32) {
        if self.points.is_empty() {
            return (Vec3::ZERO, 1.0, 0.0);
        }
        if self.points.len() == 1 {
            let p = self.points[0];
            return (p.position, p.width.max(0.05), p.roll);
        }
        let (seg, u) = self.segment_params(t).expect("len >= 2");
        let i = seg as isize;
        let p0 = self.control_point(i - 1);
        let p1 = self.control_point(i);
        let p2 = self.control_point(i + 1);
        let p3 = self.control_point(i + 2);

        let pos = catmull_rom_vec3(p0.position, p1.position, p2.position, p3.position, u);
        let width = catmull_rom_f32(p0.width, p1.width, p2.width, p3.width, u).max(0.05);
        let roll = catmull_rom_f32(p0.roll, p1.roll, p2.roll, p3.roll, u);
        (pos, width, roll)
    }

    /// Evaluates `(position, width)` along the Catmull-Rom spline at normalized parameter `t`.
    pub fn evaluate(&self, t: f32) -> (Vec3, f32) {
        let (pos, width, _roll) = self.evaluate_full(t);
        (pos, width)
    }

    /// Evaluates the normalized forward tangent along the spline at normalized parameter `t`.
    pub fn tangent(&self, t: f32) -> Vec3 {
        let Some((seg, u)) = self.segment_params(t) else {
            return Vec3::NEG_Z;
        };
        let i = seg as isize;
        let p0 = self.control_point(i - 1).position;
        let p1 = self.control_point(i).position;
        let p2 = self.control_point(i + 1).position;
        let p3 = self.control_point(i + 2).position;

        catmull_rom_derivative(p0, p1, p2, p3, u).normalize_or(Vec3::NEG_Z)
    }

    /// Samples `(position, tangent, width)` at approximately uniform arc-length intervals `step`.
    pub fn sample_uniform(&self, step: f32) -> Vec<(Vec3, Vec3, f32)> {
        let spans = self.span_count();
        if spans == 0 {
            return self
                .points
                .first()
                .map(|p| vec![(p.position, Vec3::NEG_Z, p.width.max(0.05))])
                .unwrap_or_default();
        }
        let step = step.max(0.05);
        let lut_steps = (spans * 32).max(32);
        let mut ts = Vec::with_capacity(lut_steps + 1);
        let mut dists = Vec::with_capacity(lut_steps + 1);

        let mut prev_pos = self.evaluate(0.0).0;
        let mut total_len = 0.0_f32;
        ts.push(0.0_f32);
        dists.push(0.0_f32);

        for i in 1..=lut_steps {
            let t = i as f32 / lut_steps as f32;
            let p = self.evaluate(t).0;
            total_len += p.distance(prev_pos);
            ts.push(t);
            dists.push(total_len);
            prev_pos = p;
        }

        if total_len <= 1e-5 {
            let (p, w) = self.evaluate(0.0);
            return vec![(p, self.tangent(0.0), w)];
        }

        let mut samples = Vec::new();
        let mut target = 0.0_f32;
        let mut cursor = 0_usize;

        while target < total_len {
            while cursor + 1 < dists.len() && dists[cursor + 1] < target {
                cursor += 1;
            }
            let d0 = dists[cursor];
            let d1 = dists[(cursor + 1).min(dists.len() - 1)];
            let t0 = ts[cursor];
            let t1 = ts[(cursor + 1).min(ts.len() - 1)];
            let frac = if (d1 - d0) > 1e-6 {
                (target - d0) / (d1 - d0)
            } else {
                0.0
            };
            let t = t0 + (t1 - t0) * frac;
            let (pos, width) = self.evaluate(t);
            samples.push((pos, self.tangent(t), width));
            target += step;
        }

        if !self.closed {
            let (pos, width) = self.evaluate(1.0);
            let append = samples
                .last()
                .map(|last| last.0.distance(pos) > 1e-3)
                .unwrap_or(true);
            if append {
                samples.push((pos, self.tangent(1.0), width));
            }
        }

        samples
    }

    /// Snaps every control point's Y coordinate onto `terrain.sample_height(x, z) + y_offset`.
    pub fn conform_to_terrain(&mut self, terrain: &TerrainAsset, y_offset: f32) {
        for pt in &mut self.points {
            pt.position.y = terrain.sample_height(pt.position.x, pt.position.z) + y_offset;
        }
    }

    /// Flattens terrain heights smoothly along the spline bed and blends the target splat layer.
    pub fn carve_into_terrain(
        &self,
        terrain: &mut TerrainAsset,
        blend_width: f32,
        splat_layer: usize,
    ) {
        if self.points.len() < 2 || terrain.width < 2 || terrain.depth < 2 {
            return;
        }
        let step = (terrain.cell_size * 0.5).max(0.25);
        let samples = self.sample_uniform(step);
        if samples.len() < 2 {
            return;
        }

        let target_layer = splat_layer.min(3);
        let blend_width = blend_width.max(0.0);
        let mut max_half_w = 0.0_f32;
        let mut s_min = Vec2::splat(f32::INFINITY);
        let mut s_max = Vec2::splat(f32::NEG_INFINITY);
        for &(pos, _, width) in &samples {
            let xz = Vec2::new(pos.x, pos.z);
            s_min = s_min.min(xz);
            s_max = s_max.max(xz);
            max_half_w = max_half_w.max(width * 0.5);
        }
        let pad = max_half_w + blend_width + terrain.cell_size;
        s_min -= Vec2::splat(pad);
        s_max += Vec2::splat(pad);

        let w = terrain.width as usize;
        let d = terrain.depth as usize;
        let total = w * d;
        if terrain.splat_weights.len() != total {
            terrain.splat_weights.resize(total, [1.0, 0.0, 0.0, 0.0]);
        }

        let seg_count = if self.closed {
            samples.len()
        } else {
            samples.len() - 1
        };

        let (t_min, _) = terrain.world_bounds();
        let min_ix = (((s_min.x - t_min.x) / terrain.cell_size).floor() as isize)
            .clamp(0, w as isize - 1) as usize;
        let max_ix = (((s_max.x - t_min.x) / terrain.cell_size).ceil() as isize)
            .clamp(0, w as isize - 1) as usize;
        let min_iz = (((s_min.y - t_min.y) / terrain.cell_size).floor() as isize)
            .clamp(0, d as isize - 1) as usize;
        let max_iz = (((s_max.y - t_min.y) / terrain.cell_size).ceil() as isize)
            .clamp(0, d as isize - 1) as usize;

        for iz in min_iz..=max_iz {
            for ix in min_ix..=max_ix {
                let p = terrain.vertex_xz(ix, iz);
                let mut best_dist = f32::INFINITY;
                let mut best_y = 0.0_f32;
                let mut best_half_w = 0.0_f32;

                for s in 0..seg_count {
                    let (a_pos, _, a_w) = samples[s];
                    let (b_pos, _, b_w) = samples[(s + 1) % samples.len()];
                    let a_xz = Vec2::new(a_pos.x, a_pos.z);
                    let b_xz = Vec2::new(b_pos.x, b_pos.z);
                    let (dist, t_seg) = point_to_segment_xz(p, a_xz, b_xz);
                    if dist < best_dist {
                        best_dist = dist;
                        best_y = a_pos.y + (b_pos.y - a_pos.y) * t_seg;
                        best_half_w = (a_w + (b_w - a_w) * t_seg) * 0.5;
                    }
                }

                let outer = best_half_w + blend_width;
                if best_dist > outer {
                    continue;
                }

                let influence = if best_dist <= best_half_w {
                    1.0
                } else {
                    1.0 - smoothstep(best_half_w, outer, best_dist)
                };

                let idx = terrain.grid_index(ix, iz);
                let old_h = terrain.heights[idx];
                terrain.heights[idx] =
                    (old_h + (best_y - old_h) * influence).clamp(0.0, terrain.max_height);

                let mut wts = terrain.splat_weights[idx];
                for (ch, wt) in wts.iter_mut().enumerate() {
                    let goal = if ch == target_layer { 1.0 } else { 0.0 };
                    *wt = (*wt + (goal - *wt) * influence).max(0.0);
                }
                terrain.splat_weights[idx] = normalize_splat(wts);
            }
        }
    }

    /// Computes the minimum horizontal (XZ) distance from point `p` to the spline curve.
    pub fn distance_to_xz(&self, p: Vec2) -> f32 {
        if self.points.is_empty() {
            return f32::INFINITY;
        }
        if self.points.len() == 1 {
            let pt = self.points[0].position;
            return p.distance(Vec2::new(pt.x, pt.z));
        }
        let spans = self.span_count();
        let total_segs = (spans * 16).max(16);
        let mut min_dist = f32::INFINITY;
        let mut prev = {
            let pos = self.evaluate(0.0).0;
            Vec2::new(pos.x, pos.z)
        };
        for i in 1..=total_segs {
            let t = i as f32 / total_segs as f32;
            let pos = self.evaluate(t).0;
            let cur = Vec2::new(pos.x, pos.z);
            let (d, _) = point_to_segment_xz(p, prev, cur);
            if d < min_dist {
                min_dist = d;
            }
            prev = cur;
        }
        min_dist
    }

    /// Builds a smooth, outward CCW ribbon mesh following the spline centerline and widths.
    pub fn build_spline_ribbon_mesh(
        &self,
        segments_per_span: usize,
        y_lift: f32,
        color: [f32; 4],
    ) -> MeshData {
        let spans = self.span_count();
        if spans == 0 {
            return MeshData::new(Vec::new(), Vec::new());
        }
        let segs_per_span = segments_per_span.max(1);
        let total_segs = spans * segs_per_span;

        let mut vertices = Vec::with_capacity((total_segs + 1) * 2);
        let mut indices = Vec::with_capacity(total_segs * 6);
        let mut arc_len = 0.0_f32;
        let mut prev_pos = self.evaluate_full(0.0).0;

        for i in 0..=total_segs {
            let t = if self.closed && i == total_segs {
                0.0
            } else {
                i as f32 / total_segs as f32
            };
            let (pos, width, roll) = self.evaluate_full(t);
            if i > 0 {
                arc_len += pos.distance(prev_pos);
            }
            prev_pos = pos;

            let fwd = self.tangent(t);
            let base_right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
            let right = if roll.abs() > 1e-5 {
                Quat::from_axis_angle(fwd, roll) * base_right
            } else {
                base_right
            };
            let up = right.cross(fwd).normalize_or(Vec3::Y);
            let half_w = width * 0.5;
            let lifted = pos + Vec3::Y * y_lift;
            let v = arc_len / width.max(0.5);

            vertices.push(Vertex3D {
                position: (lifted - right * half_w).to_array(),
                normal: up.to_array(),
                tangent: [right.x, right.y, right.z, 1.0],
                uv: [0.0, v],
                color,
            });
            vertices.push(Vertex3D {
                position: (lifted + right * half_w).to_array(),
                normal: up.to_array(),
                tangent: [right.x, right.y, right.z, 1.0],
                uv: [1.0, v],
                color,
            });
        }

        for i in 0..total_segs as u32 {
            let l0 = i * 2;
            let r0 = l0 + 1;
            let l1 = l0 + 2;
            let r1 = l0 + 3;
            // (r0 - l0) x (r1 - l0) = right x fwd = +up (CCW facing +Y).
            indices.extend_from_slice(&[l0, r0, r1, l0, r1, l1]);
        }

        let mut mesh = MeshData::new(vertices, indices);
        mesh.compute_tangents();
        mesh.compute_aabb();
        mesh
    }
}

fn catmull_rom_vec3(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, u: f32) -> Vec3 {
    let u2 = u * u;
    let u3 = u2 * u;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3)
}

fn catmull_rom_derivative(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, u: f32) -> Vec3 {
    let u2 = u * u;
    0.5 * ((-p0 + p2)
        + 2.0 * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u
        + 3.0 * (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u2)
}

fn catmull_rom_f32(p0: f32, p1: f32, p2: f32, p3: f32, u: f32) -> f32 {
    let u2 = u * u;
    let u3 = u2 * u;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3)
}

fn point_to_segment_xz(p: Vec2, a: Vec2, b: Vec2) -> (f32, f32) {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-10 {
        return (p.distance(a), 0.0);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let proj = a + ab * t;
    (p.distance(proj), t)
}
