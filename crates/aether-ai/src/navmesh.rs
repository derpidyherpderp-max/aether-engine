use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;

use aether_assets::{MeshData, Vertex3D};
use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::error::{load_ron_file, save_ron_file, AiError};

/// Configuration parameters for Recast-style navmesh baking.
///
/// Uses right-handed Y-up coordinates (`+X` right, `+Y` up, `-Z` forward).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NavBuildConfig {
    pub cell_size: f32,
    pub cell_height: f32,
    pub agent_radius: f32,
    pub agent_height: f32,
    pub max_slope_deg: f32,
    pub max_climb: f32,
}

impl Default for NavBuildConfig {
    fn default() -> Self {
        Self {
            cell_size: 1.0,
            cell_height: 0.25,
            agent_radius: 0.6,
            agent_height: 1.8,
            max_slope_deg: 42.0,
            max_climb: 0.6,
        }
    }
}

/// A single convex walkable navigation polygon in CCW `+Y`-up winding.
///
/// `neighbors[i]` is the neighbor polygon sharing boundary edge `(vertices[i], vertices[(i + 1) % n])`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NavPoly {
    pub id: u32,
    pub vertices: Vec<Vec3>,
    pub neighbors: Vec<Option<u32>>,
    pub center: Vec3,
    pub area: u8,
}

/// Baked navigation mesh containing convex walkable polygons and portal adjacency.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NavMesh {
    pub polygons: Vec<NavPoly>,
    pub cell_size: f32,
    pub build_config: NavBuildConfig,
}

#[derive(Copy, Clone, Debug)]
struct AStarNode {
    poly_idx: usize,
    f_score: f32,
}

impl PartialEq for AStarNode {
    fn eq(&self, other: &Self) -> bool {
        self.poly_idx == other.poly_idx && self.f_score.to_bits() == other.f_score.to_bits()
    }
}

impl Eq for AStarNode {}

impl Ord for AStarNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering for min-heap behavior.
        other
            .f_score
            .total_cmp(&self.f_score)
            .then_with(|| other.poly_idx.cmp(&self.poly_idx))
    }
}

impl PartialOrd for AStarNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl NavMesh {
    /// Saves the navmesh to a `.navmesh.ron` file.
    pub fn save_ron(&self, path: impl AsRef<Path>) -> Result<(), AiError> {
        save_ron_file(self, path.as_ref())
    }

    /// Loads a navmesh from a `.navmesh.ron` file.
    pub fn load_ron(path: impl AsRef<Path>) -> Result<Self, AiError> {
        load_ron_file(path.as_ref())
    }

    /// Returns the ID of the walkable polygon containing `p` in XZ within vertical tolerance.
    pub fn find_poly(&self, p: Vec3) -> Option<u32> {
        if self.polygons.is_empty() {
            return None;
        }
        let max_v_dist = self.build_config.agent_height.max(1.0);
        let mut best: Option<(u32, f32)> = None;

        for poly in &self.polygons {
            if poly.vertices.len() < 3 || !point_in_poly_xz(poly, p, 1e-3) {
                continue;
            }
            let surface_y = sample_poly_y(poly, p.x, p.z);
            let dy = (p.y - surface_y).abs();
            if dy <= max_v_dist && best.is_none_or(|(_, best_dy)| dy < best_dy) {
                best = Some((poly.id, dy));
            }
        }

        best.map(|(id, _)| id)
    }

    /// Returns the nearest polygon ID and closest point on its surface to `p`.
    pub fn closest_point(&self, p: Vec3) -> Option<(u32, Vec3)> {
        let mut best: Option<(u32, Vec3, f32)> = None;

        for poly in &self.polygons {
            if poly.vertices.len() < 3 {
                continue;
            }
            let q = closest_point_on_poly(poly, p);
            let dist_sq = p.distance_squared(q);
            if best.is_none_or(|(_, _, best_d)| dist_sq < best_d) {
                best = Some((poly.id, q, dist_sq));
            }
        }

        best.map(|(id, q, _)| (id, q))
    }

    /// Finds a tight, obstacle-free path from `start` to `goal` using A* and funnel string-pulling.
    pub fn find_path(&self, start: Vec3, goal: Vec3) -> Option<Vec<Vec3>> {
        if self.polygons.is_empty() {
            return None;
        }

        let (start_id, start_pt) = self.closest_point(start)?;
        let (goal_id, goal_pt) = self.closest_point(goal)?;

        let id_to_idx: HashMap<u32, usize> = self
            .polygons
            .iter()
            .enumerate()
            .map(|(idx, poly)| (poly.id, idx))
            .collect();

        let start_idx = *id_to_idx.get(&start_id)?;
        let goal_idx = *id_to_idx.get(&goal_id)?;

        if start_idx == goal_idx {
            if start_pt.distance_squared(goal_pt) < 1e-8 {
                return Some(vec![goal_pt]);
            }
            return Some(vec![start_pt, goal_pt]);
        }

        let poly_count = self.polygons.len();
        let mut g_score = vec![f32::INFINITY; poly_count];
        let mut came_from: Vec<Option<(usize, usize)>> = vec![None; poly_count];
        let mut entry_pos = vec![Vec3::ZERO; poly_count];
        let mut closed = vec![false; poly_count];
        let mut open = BinaryHeap::new();

        g_score[start_idx] = 0.0;
        entry_pos[start_idx] = start_pt;
        open.push(AStarNode {
            poly_idx: start_idx,
            f_score: start_pt.distance(goal_pt),
        });

        let mut found = false;
        while let Some(current) = open.pop() {
            let cur_idx = current.poly_idx;
            if cur_idx == goal_idx {
                found = true;
                break;
            }
            if closed[cur_idx] {
                continue;
            }
            closed[cur_idx] = true;

            let cur_poly = &self.polygons[cur_idx];
            let n_verts = cur_poly.vertices.len();
            if n_verts < 3 {
                continue;
            }

            for (edge_idx, maybe_neighbor) in cur_poly.neighbors.iter().enumerate() {
                let Some(nid) = maybe_neighbor else {
                    continue;
                };
                let Some(&n_idx) = id_to_idx.get(nid) else {
                    continue;
                };
                if closed[n_idx] || edge_idx >= n_verts {
                    continue;
                }

                let a = cur_poly.vertices[edge_idx];
                let b = cur_poly.vertices[(edge_idx + 1) % n_verts];
                let portal_mid = (a + b) * 0.5;
                let tentative_g = g_score[cur_idx] + entry_pos[cur_idx].distance(portal_mid);

                if tentative_g < g_score[n_idx] {
                    g_score[n_idx] = tentative_g;
                    came_from[n_idx] = Some((cur_idx, edge_idx));
                    entry_pos[n_idx] = portal_mid;
                    let h = portal_mid.distance(goal_pt);
                    open.push(AStarNode {
                        poly_idx: n_idx,
                        f_score: tentative_g + h,
                    });
                }
            }
        }

        if !found {
            return None;
        }

        // Reconstruct sequence of portal edges (left, right) from start_idx -> goal_idx.
        let mut portals_rev: Vec<(Vec3, Vec3)> = Vec::new();
        let mut cur = goal_idx;
        while let Some((prev, edge_idx)) = came_from[cur] {
            let prev_poly = &self.polygons[prev];
            let n_verts = prev_poly.vertices.len();
            // Standing inside a +Y CCW polygon looking across edge a -> b:
            // `b` is on the left and `a` is on the right.
            let right = prev_poly.vertices[edge_idx];
            let left = prev_poly.vertices[(edge_idx + 1) % n_verts];
            portals_rev.push((left, right));
            cur = prev;
        }
        portals_rev.reverse();

        Some(string_pull(start_pt, goal_pt, &portals_rev))
    }

    /// Builds a fan-triangulated debug visualization mesh elevated by `y_offset`.
    ///
    /// Uses bright cyan translucent vertex color `[0.08, 0.88, 1.0, 0.65]` and outward `+Y` CCW winding.
    pub fn build_navmesh_debug_mesh(&self, y_offset: f32) -> MeshData {
        const DEBUG_COLOR: [f32; 4] = [0.08, 0.88, 1.0, 0.65];

        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        for poly in &self.polygons {
            let n = poly.vertices.len();
            if n < 3 {
                continue;
            }
            let base = vertices.len() as u32;
            let normal = estimate_poly_normal(poly);
            let n_arr = normal.to_array();
            let center_pos = poly.center + Vec3::Y * y_offset;

            vertices.push(Vertex3D {
                position: center_pos.to_array(),
                normal: n_arr,
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv: [0.5, 0.5],
                color: DEBUG_COLOR,
            });

            for (i, &v) in poly.vertices.iter().enumerate() {
                let p = v + Vec3::Y * y_offset;
                let angle = i as f32 / n as f32 * std::f32::consts::TAU;
                vertices.push(Vertex3D {
                    position: p.to_array(),
                    normal: n_arr,
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv: [0.5 + 0.5 * angle.cos(), 0.5 + 0.5 * angle.sin()],
                    color: DEBUG_COLOR,
                });
            }

            for i in 0..n as u32 {
                let next = (i + 1) % n as u32;
                // (center, v_i, v_{i+1}) keeps outward +Y CCW winding for convex +Y CCW polygons.
                indices.extend_from_slice(&[base, base + 1 + i, base + 1 + next]);
            }
        }

        let mut mesh = MeshData::new(vertices, indices);
        mesh.compute_tangents();
        mesh.compute_aabb();
        mesh
    }
}

#[derive(Copy, Clone, Debug)]
struct ObstacleSpan {
    y_min: f32,
    y_max: f32,
}

#[derive(Clone, Debug, Default)]
struct CellData {
    walkable_hits: Vec<f32>,
    obstacles: Vec<ObstacleSpan>,
}

#[derive(Copy, Clone, Debug)]
struct RawRect {
    x0: usize,
    z0: usize,
    x1: usize,
    z1: usize,
    avg_y: f32,
}

/// Bakes a Recast-style [`NavMesh`] from world-space triangles.
///
/// Pipeline:
/// 1. Rasterize triangles into a heightfield grid storing walkable surface Y and obstacle spans
///    (slope exceeding `max_slope_deg` or overhead/wall obstacles within `agent_height`).
/// 2. Erode walkable cells within `agent_radius` of obstacles, cliff edges, or grid boundaries.
/// 3. Greedy-merge adjacent walkable cells of matching height into convex rectangles.
/// 4. Subdivide collinear neighbor breakpoints and link shared boundary edges into `neighbors` portals.
pub fn bake_navmesh(triangles: &[(Vec3, Vec3, Vec3)], config: &NavBuildConfig) -> NavMesh {
    let cell_size = config.cell_size.max(0.05);
    let cell_height = config.cell_height.max(0.02);
    let agent_radius = config.agent_radius.max(0.0);
    let agent_height = config.agent_height.max(0.1);
    let max_slope_deg = config.max_slope_deg.clamp(0.0, 89.0);
    let max_climb = config.max_climb.max(0.0);
    let clean_cfg = NavBuildConfig {
        cell_size,
        cell_height,
        agent_radius,
        agent_height,
        max_slope_deg,
        max_climb,
    };

    if triangles.is_empty() {
        return NavMesh {
            polygons: Vec::new(),
            cell_size,
            build_config: clean_cfg,
        };
    }

    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    let mut valid_tris: Vec<(Vec3, Vec3, Vec3, bool)> = Vec::with_capacity(triangles.len());
    let min_walkable_ny = max_slope_deg.to_radians().cos();

    for &(a, b, c) in triangles {
        if !a.is_finite() || !b.is_finite() || !c.is_finite() {
            continue;
        }
        let normal = (b - a).cross(c - a);
        let len_sq = normal.length_squared();
        if len_sq < 1e-10 {
            continue;
        }
        let n = normal / len_sq.sqrt();
        let walkable = n.y >= min_walkable_ny;
        min_x = min_x.min(a.x).min(b.x).min(c.x);
        max_x = max_x.max(a.x).max(b.x).max(c.x);
        min_z = min_z.min(a.z).min(b.z).min(c.z);
        max_z = max_z.max(a.z).max(b.z).max(c.z);
        valid_tris.push((a, b, c, walkable));
    }

    if valid_tris.is_empty() || !min_x.is_finite() {
        return NavMesh {
            polygons: Vec::new(),
            cell_size,
            build_config: clean_cfg,
        };
    }

    let width = (((max_x - min_x) / cell_size).ceil() as usize).max(1);
    let depth = (((max_z - min_z) / cell_size).ceil() as usize).max(1);
    let grid_len = width * depth;
    let mut cells = vec![CellData::default(); grid_len];
    let clearance_eps = (cell_height * 0.25).clamp(0.02, 0.08);

    // (a) Rasterize triangles into grid cells.
    for &(a, b, c, walkable) in &valid_tris {
        let tri_min_x = a.x.min(b.x).min(c.x);
        let tri_max_x = a.x.max(b.x).max(c.x);
        let tri_min_z = a.z.min(b.z).min(c.z);
        let tri_max_z = a.z.max(b.z).max(c.z);
        let tri_min_y = a.y.min(b.y).min(c.y);
        let tri_max_y = a.y.max(b.y).max(c.y);

        let gx0 = (((tri_min_x - min_x - 1e-4) / cell_size).floor() as isize).max(0) as usize;
        let gx1 = (((tri_max_x - min_x + 1e-4) / cell_size).floor() as isize)
            .clamp(0, width as isize - 1) as usize;
        let gz0 = (((tri_min_z - min_z - 1e-4) / cell_size).floor() as isize).max(0) as usize;
        let gz1 = (((tri_max_z - min_z + 1e-4) / cell_size).floor() as isize)
            .clamp(0, depth as isize - 1) as usize;

        for gz in gz0..=gz1 {
            let cz0 = min_z + gz as f32 * cell_size;
            let cz1 = cz0 + cell_size;
            let cz = cz0 + 0.5 * cell_size;
            for gx in gx0..=gx1 {
                let cx0 = min_x + gx as f32 * cell_size;
                let cx1 = cx0 + cell_size;
                let cx = cx0 + 0.5 * cell_size;
                let idx = gz * width + gx;

                if walkable {
                    if let Some(y) = sample_triangle_y_xz(a, b, c, cx, cz, 1e-3) {
                        cells[idx].walkable_hits.push(y);
                    }
                } else if triangle_overlaps_rect_xz(
                    a,
                    b,
                    c,
                    cx0 - 1e-4,
                    cz0 - 1e-4,
                    cx1 + 1e-4,
                    cz1 + 1e-4,
                ) {
                    cells[idx].obstacles.push(ObstacleSpan {
                        y_min: tri_min_y,
                        y_max: tri_max_y,
                    });
                }
            }
        }
    }

    // Resolve top unobstructed walkable surface Y per cell.
    let mut cell_walkable = vec![false; grid_len];
    let mut cell_y = vec![0.0_f32; grid_len];

    for idx in 0..grid_len {
        let cell = &mut cells[idx];
        if cell.walkable_hits.is_empty() {
            continue;
        }
        cell.walkable_hits.sort_by(|a, b| b.total_cmp(a));
        for &y in &cell.walkable_hits {
            let blocked = cell
                .obstacles
                .iter()
                .any(|obs| obs.y_max > y + clearance_eps && obs.y_min < y + agent_height);
            if !blocked {
                cell_walkable[idx] = true;
                cell_y[idx] = y;
                break;
            }
        }
    }

    // (b) Erode walkable cells within agent_radius of obstacles, cliffs, or domain borders.
    let mut eroded_walkable = cell_walkable.clone();
    if agent_radius > 1e-4 {
        let search_cells = (agent_radius / cell_size).ceil() as isize;
        let radius_sq = agent_radius * agent_radius;

        for gz in 0..depth {
            for gx in 0..width {
                let idx = gz * width + gx;
                if !cell_walkable[idx] {
                    continue;
                }
                let cy = cell_y[idx];
                let mut erode = false;

                'outer: for dz in -search_cells..=search_cells {
                    for dx in -search_cells..=search_cells {
                        if dx == 0 && dz == 0 {
                            continue;
                        }
                        let dist_sq = cell_box_distance_sq(dx, dz, cell_size);
                        if dist_sq >= radius_sq {
                            continue;
                        }
                        let nx = gx as isize + dx;
                        let nz = gz as isize + dz;
                        if nx < 0 || nz < 0 || nx >= width as isize || nz >= depth as isize {
                            erode = true;
                            break 'outer;
                        }
                        let n_idx = nz as usize * width + nx as usize;
                        if !cell_walkable[n_idx] || (cell_y[n_idx] - cy).abs() > max_climb {
                            erode = true;
                            break 'outer;
                        }
                    }
                }

                if erode {
                    eroded_walkable[idx] = false;
                }
            }
        }
    }

    // (c) Greedy-merge adjacent walkable cells of matching height into convex rectangles.
    let merge_tol = cell_height.min(max_climb).max(0.02);
    let mut visited = vec![false; grid_len];
    let mut cell_to_poly: Vec<Option<u32>> = vec![None; grid_len];
    let mut rects: Vec<RawRect> = Vec::new();

    for gz in 0..depth {
        for gx in 0..width {
            let start_idx = gz * width + gx;
            if !eroded_walkable[start_idx] || visited[start_idx] {
                continue;
            }
            let seed_y = cell_y[start_idx];
            let mut rect_min_y = seed_y;
            let mut rect_max_y = seed_y;

            let mut w = 1usize;
            while gx + w < width {
                let idx = gz * width + (gx + w);
                if !eroded_walkable[idx] || visited[idx] {
                    break;
                }
                let h = cell_y[idx];
                let next_min = rect_min_y.min(h);
                let next_max = rect_max_y.max(h);
                if next_max - next_min > merge_tol {
                    break;
                }
                rect_min_y = next_min;
                rect_max_y = next_max;
                w += 1;
            }

            let mut d = 1usize;
            while gz + d < depth {
                let mut row_ok = true;
                let mut row_min = rect_min_y;
                let mut row_max = rect_max_y;
                for x in gx..(gx + w) {
                    let idx = (gz + d) * width + x;
                    if !eroded_walkable[idx] || visited[idx] {
                        row_ok = false;
                        break;
                    }
                    let h = cell_y[idx];
                    row_min = row_min.min(h);
                    row_max = row_max.max(h);
                    if row_max - row_min > merge_tol {
                        row_ok = false;
                        break;
                    }
                }
                if !row_ok {
                    break;
                }
                rect_min_y = row_min;
                rect_max_y = row_max;
                d += 1;
            }

            let poly_id = rects.len() as u32;
            let mut sum_y = 0.0_f32;
            let mut count = 0usize;
            for z in gz..(gz + d) {
                for x in gx..(gx + w) {
                    let idx = z * width + x;
                    visited[idx] = true;
                    cell_to_poly[idx] = Some(poly_id);
                    sum_y += cell_y[idx];
                    count += 1;
                }
            }
            rects.push(RawRect {
                x0: gx,
                z0: gz,
                x1: gx + w,
                z1: gz + d,
                avg_y: sum_y / count.max(1) as f32,
            });
        }
    }

    // (d) Build convex polygons with collinear edge splits so T-junction neighbors never drop.
    let mut polygons = Vec::with_capacity(rects.len());
    for (pid, rect) in rects.iter().enumerate() {
        let my_id = pid as u32;
        let mut vertices = Vec::new();
        let mut neighbors = Vec::new();

        // Helper closure emits merged collinear runs along one side in +Y CCW order.
        let mut push_side = |steps: Vec<([usize; 2], Option<u32>)>| {
            if steps.is_empty() {
                return;
            }
            let mut run_start = 0usize;
            while run_start < steps.len() {
                let nb = steps[run_start].1;
                let mut run_end = run_start + 1;
                while run_end < steps.len() && steps[run_end].1 == nb {
                    run_end += 1;
                }
                let [vx, vz] = steps[run_start].0;
                let wx = min_x + vx as f32 * cell_size;
                let wz = min_z + vz as f32 * cell_size;
                let wy = corner_height_for_rect(
                    &valid_tris,
                    wx,
                    wz,
                    rect.avg_y,
                    max_climb,
                );
                vertices.push(Vec3::new(wx, wy, wz));
                neighbors.push(nb);
                run_start = run_end;
            }
        };

        let link_neighbor = |my_cell: usize, nb_cell: Option<usize>| -> Option<u32> {
            let n_idx = nb_cell?;
            let nid = cell_to_poly[n_idx]?;
            if nid == my_id {
                return None;
            }
            if (cell_y[my_cell] - cell_y[n_idx]).abs() <= max_climb {
                Some(nid)
            } else {
                None
            }
        };

        // Side 0: South (+Z), moving +X from (x0, z1) to (x1, z1).
        let mut south = Vec::with_capacity(rect.x1 - rect.x0);
        for gx in rect.x0..rect.x1 {
            let my_cell = (rect.z1 - 1) * width + gx;
            let nb_cell = (rect.z1 < depth).then_some(rect.z1 * width + gx);
            south.push(([gx, rect.z1], link_neighbor(my_cell, nb_cell)));
        }
        push_side(south);

        // Side 1: East (+X), moving -Z from (x1, z1) to (x1, z0).
        let mut east = Vec::with_capacity(rect.z1 - rect.z0);
        for gz in (rect.z0..rect.z1).rev() {
            let my_cell = gz * width + (rect.x1 - 1);
            let nb_cell = (rect.x1 < width).then_some(gz * width + rect.x1);
            east.push(([rect.x1, gz + 1], link_neighbor(my_cell, nb_cell)));
        }
        push_side(east);

        // Side 2: North (-Z), moving -X from (x1, z0) to (x0, z0).
        let mut north = Vec::with_capacity(rect.x1 - rect.x0);
        for gx in (rect.x0..rect.x1).rev() {
            let my_cell = rect.z0 * width + gx;
            let nb_cell = (rect.z0 > 0).then_some((rect.z0 - 1) * width + gx);
            north.push(([gx + 1, rect.z0], link_neighbor(my_cell, nb_cell)));
        }
        push_side(north);

        // Side 3: West (-X), moving +Z from (x0, z0) to (x0, z1).
        let mut west = Vec::with_capacity(rect.z1 - rect.z0);
        for gz in rect.z0..rect.z1 {
            let my_cell = gz * width + rect.x0;
            let nb_cell = (rect.x0 > 0).then_some(gz * width + (rect.x0 - 1));
            west.push(([rect.x0, gz], link_neighbor(my_cell, nb_cell)));
        }
        push_side(west);

        let center_x = min_x + (rect.x0 + rect.x1) as f32 * 0.5 * cell_size;
        let center_z = min_z + (rect.z0 + rect.z1) as f32 * 0.5 * cell_size;
        let center = Vec3::new(center_x, rect.avg_y, center_z);

        polygons.push(NavPoly {
            id: my_id,
            vertices,
            neighbors,
            center,
            area: 0,
        });
    }

    NavMesh {
        polygons,
        cell_size,
        build_config: clean_cfg,
    }
}

#[inline]
fn cell_box_distance_sq(dx: isize, dz: isize, cell_size: f32) -> f32 {
    let gx = (dx.unsigned_abs() as f32 - 0.5).max(0.0) * cell_size;
    let gz = (dz.unsigned_abs() as f32 - 0.5).max(0.0) * cell_size;
    gx * gx + gz * gz
}

#[inline]
fn tri_area_2(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    (b.z - a.z) * (c.x - a.x) - (b.x - a.x) * (c.z - a.z)
}

fn string_pull(start: Vec3, goal: Vec3, portals: &[(Vec3, Vec3)]) -> Vec<Vec3> {
    let mut all_portals = Vec::with_capacity(portals.len() + 2);
    all_portals.push((start, start));
    all_portals.extend_from_slice(portals);
    all_portals.push((goal, goal));

    let mut path = vec![start];
    let mut portal_apex = start;
    let mut portal_left = start;
    let mut portal_right = start;
    let mut left_index = 0usize;
    let mut right_index = 0usize;

    let mut i = 1usize;
    while i < all_portals.len() {
        let (left, right) = all_portals[i];

        // Update right funnel leg.
        if tri_area_2(portal_apex, portal_right, right) >= 0.0 {
            if portal_apex.distance_squared(portal_right) < 1e-10
                || tri_area_2(portal_apex, portal_left, right) < 0.0
            {
                portal_right = right;
                right_index = i;
            } else {
                if path
                    .last()
                    .is_none_or(|last| last.distance_squared(portal_left) > 1e-8)
                {
                    path.push(portal_left);
                }
                portal_apex = portal_left;
                let apex_index = left_index;
                portal_left = portal_apex;
                portal_right = portal_apex;
                left_index = apex_index;
                right_index = apex_index;
                i = apex_index + 1;
                continue;
            }
        }

        // Update left funnel leg.
        if tri_area_2(portal_apex, portal_left, left) <= 0.0 {
            if portal_apex.distance_squared(portal_left) < 1e-10
                || tri_area_2(portal_apex, portal_right, left) > 0.0
            {
                portal_left = left;
                left_index = i;
            } else {
                if path
                    .last()
                    .is_none_or(|last| last.distance_squared(portal_right) > 1e-8)
                {
                    path.push(portal_right);
                }
                portal_apex = portal_right;
                let apex_index = right_index;
                portal_left = portal_apex;
                portal_right = portal_apex;
                left_index = apex_index;
                right_index = apex_index;
                i = apex_index + 1;
                continue;
            }
        }

        i += 1;
    }

    if path
        .last()
        .is_none_or(|last| last.distance_squared(goal) > 1e-8)
    {
        path.push(goal);
    }
    path
}

fn point_in_poly_xz(poly: &NavPoly, p: Vec3, eps: f32) -> bool {
    let n = poly.vertices.len();
    for i in 0..n {
        let a = poly.vertices[i];
        let b = poly.vertices[(i + 1) % n];
        if tri_area_2(a, b, p) < -eps {
            return false;
        }
    }
    true
}

fn sample_poly_y(poly: &NavPoly, x: f32, z: f32) -> f32 {
    let n = poly.vertices.len();
    if n < 3 {
        return poly.center.y;
    }
    let p = Vec3::new(x, 0.0, z);
    let c = poly.center;
    for i in 0..n {
        let a = poly.vertices[i];
        let b = poly.vertices[(i + 1) % n];
        if let Some(y) = sample_triangle_y_xz(c, a, b, p.x, p.z, 1e-3) {
            return y;
        }
    }
    poly.center.y
}

fn closest_point_on_poly(poly: &NavPoly, p: Vec3) -> Vec3 {
    if point_in_poly_xz(poly, p, 1e-4) {
        return Vec3::new(p.x, sample_poly_y(poly, p.x, p.z), p.z);
    }

    let n = poly.vertices.len();
    let mut best = poly.center;
    let mut best_d2 = f32::INFINITY;

    for i in 0..n {
        let a = poly.vertices[i];
        let b = poly.vertices[(i + 1) % n];
        let q = closest_point_on_segment_xz(a, b, p);
        let dx = p.x - q.x;
        let dz = p.z - q.z;
        let d2 = dx * dx + dz * dz;
        if d2 < best_d2 {
            best_d2 = d2;
            best = q;
        }
    }
    best
}

fn closest_point_on_segment_xz(a: Vec3, b: Vec3, p: Vec3) -> Vec3 {
    let abx = b.x - a.x;
    let abz = b.z - a.z;
    let len_sq = abx * abx + abz * abz;
    if len_sq <= 1e-10 {
        return a;
    }
    let t = (((p.x - a.x) * abx + (p.z - a.z) * abz) / len_sq).clamp(0.0, 1.0);
    a.lerp(b, t)
}

fn estimate_poly_normal(poly: &NavPoly) -> Vec3 {
    let mut acc = Vec3::ZERO;
    let n = poly.vertices.len();
    for i in 0..n {
        let a = poly.vertices[i];
        let b = poly.vertices[(i + 1) % n];
        acc += (a - poly.center).cross(b - poly.center);
    }
    acc.normalize_or(Vec3::Y)
}

fn sample_triangle_y_xz(a: Vec3, b: Vec3, c: Vec3, px: f32, pz: f32, eps: f32) -> Option<f32> {
    let det = (b.z - c.z) * (a.x - c.x) + (c.x - b.x) * (a.z - c.z);
    if det.abs() < 1e-8 {
        return None;
    }
    let inv = 1.0 / det;
    let u = ((b.z - c.z) * (px - c.x) + (c.x - b.x) * (pz - c.z)) * inv;
    let v = ((c.z - a.z) * (px - c.x) + (a.x - c.x) * (pz - c.z)) * inv;
    let w = 1.0 - u - v;
    if u >= -eps && v >= -eps && w >= -eps {
        Some(u * a.y + v * b.y + w * c.y)
    } else {
        None
    }
}

fn corner_height_for_rect(
    tris: &[(Vec3, Vec3, Vec3, bool)],
    wx: f32,
    wz: f32,
    avg_y: f32,
    max_climb: f32,
) -> f32 {
    let mut best_y: Option<f32> = None;
    let mut best_dy = f32::INFINITY;
    for &(a, b, c, walkable) in tris {
        if !walkable {
            continue;
        }
        if let Some(y) = sample_triangle_y_xz(a, b, c, wx, wz, 1e-2) {
            let dy = (y - avg_y).abs();
            if dy <= max_climb && dy < best_dy {
                best_dy = dy;
                best_y = Some(y);
            }
        }
    }
    best_y.unwrap_or(avg_y)
}

fn triangle_overlaps_rect_xz(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    rx0: f32,
    rz0: f32,
    rx1: f32,
    rz1: f32,
) -> bool {
    let tri_min_x = a.x.min(b.x).min(c.x);
    let tri_max_x = a.x.max(b.x).max(c.x);
    let tri_min_z = a.z.min(b.z).min(c.z);
    let tri_max_z = a.z.max(b.z).max(c.z);
    if tri_max_x < rx0 || tri_min_x > rx1 || tri_max_z < rz0 || tri_min_z > rz1 {
        return false;
    }

    // Any triangle vertex inside the cell rect.
    for v in [a, b, c] {
        if v.x >= rx0 && v.x <= rx1 && v.z >= rz0 && v.z <= rz1 {
            return true;
        }
    }

    // Any rect corner inside triangle XZ projection.
    let corners = [(rx0, rz0), (rx1, rz0), (rx1, rz1), (rx0, rz1)];
    for (cx, cz) in corners {
        if sample_triangle_y_xz(a, b, c, cx, cz, 1e-4).is_some() {
            return true;
        }
    }

    // Any triangle edge intersecting any rect edge.
    let tri_edges = [(a, b), (b, c), (c, a)];
    let rect_edges = [
        ((rx0, rz0), (rx1, rz0)),
        ((rx1, rz0), (rx1, rz1)),
        ((rx1, rz1), (rx0, rz1)),
        ((rx0, rz1), (rx0, rz0)),
    ];
    for (p0, p1) in tri_edges {
        for (q0, q1) in rect_edges {
            if segments_intersect_2d((p0.x, p0.z), (p1.x, p1.z), q0, q1) {
                return true;
            }
        }
    }
    false
}

fn segments_intersect_2d(
    p0: (f32, f32),
    p1: (f32, f32),
    q0: (f32, f32),
    q1: (f32, f32),
) -> bool {
    let orient = |a: (f32, f32), b: (f32, f32), c: (f32, f32)| -> f32 {
        (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
    };
    let on_seg = |a: (f32, f32), b: (f32, f32), p: (f32, f32)| -> bool {
        p.0 >= a.0.min(b.0) - 1e-5
            && p.0 <= a.0.max(b.0) + 1e-5
            && p.1 >= a.1.min(b.1) - 1e-5
            && p.1 <= a.1.max(b.1) + 1e-5
    };

    let o1 = orient(p0, p1, q0);
    let o2 = orient(p0, p1, q1);
    let o3 = orient(q0, q1, p0);
    let o4 = orient(q0, q1, p1);

    if (o1 > 0.0 && o2 < 0.0 || o1 < 0.0 && o2 > 0.0)
        && (o3 > 0.0 && o4 < 0.0 || o3 < 0.0 && o4 > 0.0)
    {
        return true;
    }
    if o1.abs() <= 1e-5 && on_seg(p0, p1, q0) {
        return true;
    }
    if o2.abs() <= 1e-5 && on_seg(p0, p1, q1) {
        return true;
    }
    if o3.abs() <= 1e-5 && on_seg(q0, q1, p0) {
        return true;
    }
    if o4.abs() <= 1e-5 && on_seg(q0, q1, p1) {
        return true;
    }
    false
}
