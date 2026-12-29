//! Asynchronous World Partition cell streaming backed by `rayon` and `crossbeam-channel`.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use aether_assets::MeshData;
use crossbeam_channel::{unbounded, Receiver, Sender};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::foliage::{scatter_foliage_in_bounds, FoliageInstance, FoliageSpecies};
use crate::heightmap::{build_terrain_region_mesh, TerrainAsset};
use crate::spline::Spline3D;

/// Integer grid coordinate of a World Partition streaming cell in the XZ plane.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub struct CellCoord {
    pub cx: i32,
    pub cz: i32,
}

/// Lifecycle state of a World Partition streaming cell.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum CellState {
    Unloaded,
    Loading,
    Loaded,
}

/// Streaming radii and concurrency budget for [`WorldPartitionGrid`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldPartitionConfig {
    pub cell_size: f32,
    pub load_radius: f32,
    pub unload_radius: f32,
    pub max_concurrent_loads: usize,
}

impl Default for WorldPartitionConfig {
    fn default() -> Self {
        Self {
            cell_size: 16.0,
            load_radius: 40.0,
            unload_radius: 56.0,
            max_concurrent_loads: 4,
        }
    }
}

/// Completed terrain + foliage payload produced by a background streaming job.
#[derive(Clone, Debug)]
pub struct LoadedCellPayload {
    pub coord: CellCoord,
    pub terrain_mesh: Option<MeshData>,
    pub foliage: Vec<FoliageInstance>,
    pub entity_count: u32,
    pub build_ms: f32,
}

/// Aggregate telemetry across the World Partition grid.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct WorldPartitionStats {
    pub loaded_cells: usize,
    pub loading_cells: usize,
    pub unloaded_cells: usize,
    pub total_streamed_instances: usize,
    pub total_loads_completed: u64,
}

struct FinishedJob {
    job_id: u64,
    payload: LoadedCellPayload,
}

/// Spatial cell manager that streams terrain meshes and foliage asynchronously on `rayon`.
pub struct WorldPartitionGrid {
    config: WorldPartitionConfig,
    states: HashMap<CellCoord, CellState>,
    in_flight_jobs: HashMap<CellCoord, u64>,
    loaded_instance_counts: HashMap<CellCoord, usize>,
    unloaded_queue: Vec<CellCoord>,
    next_job_id: u64,
    total_loads_completed: u64,
    tx: Sender<FinishedJob>,
    rx: Receiver<FinishedJob>,
}

impl WorldPartitionGrid {
    /// Creates a new World Partition grid with the supplied streaming configuration.
    pub fn new(config: WorldPartitionConfig) -> Self {
        let (tx, rx) = unbounded();
        Self {
            config: WorldPartitionConfig {
                cell_size: config.cell_size.max(1.0),
                load_radius: config.load_radius.max(0.0),
                unload_radius: config.unload_radius.max(config.load_radius.max(0.0)),
                max_concurrent_loads: config.max_concurrent_loads.max(1),
            },
            states: HashMap::new(),
            in_flight_jobs: HashMap::new(),
            loaded_instance_counts: HashMap::new(),
            unloaded_queue: Vec::new(),
            next_job_id: 1,
            total_loads_completed: 0,
            tx,
            rx,
        }
    }

    /// Returns the grid cell containing world-space position `pos`.
    pub fn world_to_cell(&self, pos: Vec3) -> CellCoord {
        CellCoord {
            cx: (pos.x / self.config.cell_size).floor() as i32,
            cz: (pos.z / self.config.cell_size).floor() as i32,
        }
    }

    /// Returns the `(min_xz, max_xz)` world-space footprint of `coord`.
    pub fn cell_bounds(&self, coord: CellCoord) -> (Vec2, Vec2) {
        let s = self.config.cell_size;
        let min = Vec2::new(coord.cx as f32 * s, coord.cz as f32 * s);
        (min, min + Vec2::splat(s))
    }

    /// Polls finished background loads, unloads out-of-range cells, and dispatches new `rayon` jobs.
    pub fn update_streaming(
        &mut self,
        sources: &[Vec3],
        terrain: &TerrainAsset,
        palette: &[FoliageSpecies],
        roads: &[Spline3D],
        seed: u64,
    ) -> Vec<LoadedCellPayload> {
        let mut completed = Vec::new();

        // Drain completed worker jobs first, discarding stale/cancelled generations.
        while let Ok(done) = self.rx.try_recv() {
            let coord = done.payload.coord;
            let matches_current = self
                .in_flight_jobs
                .get(&coord)
                .is_some_and(|&id| id == done.job_id);
            if !matches_current {
                continue;
            }
            self.in_flight_jobs.remove(&coord);
            self.states.insert(coord, CellState::Loaded);
            self.loaded_instance_counts
                .insert(coord, done.payload.foliage.len());
            self.total_loads_completed += 1;
            completed.push(done.payload);
        }

        // Register all cells overlapping the terrain bounds so stats report unloaded coverage.
        let (t_min, t_max) = terrain.world_bounds();
        let s = self.config.cell_size;
        let min_cx = (t_min.x / s).floor() as i32;
        let max_cx = (t_max.x / s).ceil() as i32;
        let min_cz = (t_min.y / s).floor() as i32;
        let max_cz = (t_max.y / s).ceil() as i32;
        for cz in min_cz..max_cz {
            for cx in min_cx..max_cx {
                self.states
                    .entry(CellCoord { cx, cz })
                    .or_insert(CellState::Unloaded);
            }
        }

        let source_xz: Vec<Vec2> = sources.iter().map(|p| Vec2::new(p.x, p.z)).collect();
        let cell_size = self.config.cell_size;
        let min_dist_to_sources = |coord: CellCoord| -> f32 {
            if source_xz.is_empty() {
                return f32::INFINITY;
            }
            let center = Vec2::new(
                (coord.cx as f32 + 0.5) * cell_size,
                (coord.cz as f32 + 0.5) * cell_size,
            );
            source_xz
                .iter()
                .map(|src| src.distance(center))
                .fold(f32::INFINITY, f32::min)
        };

        // Unload loaded or loading cells beyond `unload_radius`.
        let coords: Vec<CellCoord> = self.states.keys().copied().collect();
        for coord in coords {
            let state = self.states[&coord];
            if state == CellState::Unloaded {
                continue;
            }
            if min_dist_to_sources(coord) > self.config.unload_radius {
                if state == CellState::Loaded {
                    self.loaded_instance_counts.remove(&coord);
                    self.unloaded_queue.push(coord);
                } else {
                    self.in_flight_jobs.remove(&coord);
                }
                self.states.insert(coord, CellState::Unloaded);
            }
        }

        // Collect candidates within `load_radius`, ordered nearest-first.
        let mut candidates: Vec<(f32, CellCoord)> = self
            .states
            .iter()
            .filter_map(|(&coord, &state)| {
                if state != CellState::Unloaded {
                    return None;
                }
                let dist = min_dist_to_sources(coord);
                (dist <= self.config.load_radius).then_some((dist, coord))
            })
            .collect();
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let available = self
            .config
            .max_concurrent_loads
            .saturating_sub(self.in_flight_jobs.len());
        if available > 0 && !candidates.is_empty() {
            let terrain_arc = Arc::new(terrain.clone());
            let palette_arc: Arc<[FoliageSpecies]> = Arc::from(palette.to_vec());
            let roads_arc: Arc<[Spline3D]> = Arc::from(roads.to_vec());

            for (_, coord) in candidates.into_iter().take(available) {
                let job_id = self.next_job_id;
                self.next_job_id = self.next_job_id.wrapping_add(1).max(1);
                self.states.insert(coord, CellState::Loading);
                self.in_flight_jobs.insert(coord, job_id);

                let (bmin, bmax) = self.cell_bounds(coord);
                let terrain_job = Arc::clone(&terrain_arc);
                let palette_job = Arc::clone(&palette_arc);
                let roads_job = Arc::clone(&roads_arc);
                let tx = self.tx.clone();

                rayon::spawn(move || {
                    let start = Instant::now();
                    let terrain_mesh = build_terrain_region_mesh(&terrain_job, bmin, bmax);
                    let foliage = scatter_foliage_in_bounds(
                        &terrain_job,
                        &palette_job,
                        &roads_job,
                        bmin,
                        bmax,
                        1.0,
                        seed,
                    );
                    let entity_count =
                        foliage.len() as u32 + u32::from(terrain_mesh.is_some());
                    let build_ms = start.elapsed().as_secs_f32() * 1000.0;

                    let _ = tx.send(FinishedJob {
                        job_id,
                        payload: LoadedCellPayload {
                            coord,
                            terrain_mesh,
                            foliage,
                            entity_count,
                            build_ms,
                        },
                    });
                });
            }
        }

        completed
    }

    /// Returns all tracked `(coord, state)` pairs sorted deterministically by `(cz, cx)`.
    pub fn cell_states(&self) -> Vec<(CellCoord, CellState)> {
        let mut out: Vec<(CellCoord, CellState)> =
            self.states.iter().map(|(&c, &s)| (c, s)).collect();
        out.sort_by_key(|(c, _)| (c.cz, c.cx));
        out
    }

    /// Computes summary counts across all tracked streaming cells.
    pub fn stats(&self) -> WorldPartitionStats {
        let mut loaded_cells = 0_usize;
        let mut loading_cells = 0_usize;
        let mut unloaded_cells = 0_usize;
        for &state in self.states.values() {
            match state {
                CellState::Loaded => loaded_cells += 1,
                CellState::Loading => loading_cells += 1,
                CellState::Unloaded => unloaded_cells += 1,
            }
        }
        let total_streamed_instances = self.loaded_instance_counts.values().sum();
        WorldPartitionStats {
            loaded_cells,
            loading_cells,
            unloaded_cells,
            total_streamed_instances,
            total_loads_completed: self.total_loads_completed,
        }
    }

    /// Drains the coordinates of cells unloaded since the previous call.
    pub fn unloaded_since_last(&mut self) -> Vec<CellCoord> {
        std::mem::take(&mut self.unloaded_queue)
    }
}
