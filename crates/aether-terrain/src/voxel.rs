//! Signed-density voxel volume sculpting and pure-Rust Surface Nets isosurface extraction.

use aether_assets::{MeshData, Vertex3D};
use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::heightmap::fbm2d;

/// Interactive CSG/sculpting operation on a [`VoxelVolume`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VoxelBrushOp {
    AddSphere,
    SubtractSphere,
    Smooth,
    CarveTunnel,
}

/// Dense signed-density voxel grid (`> iso` = solid, `< iso` = air).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoxelVolume {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub voxel_size: f32,
    pub origin: Vec3,
    pub densities: Vec<f32>,
    pub materials: Vec<u8>,
}

impl VoxelVolume {
    /// Creates an empty (all-air) voxel volume initialized to `-1.0` density.
    pub fn new_empty(nx: usize, ny: usize, nz: usize, voxel_size: f32, origin: Vec3) -> Self {
        let total = nx * ny * nz;
        Self {
            nx,
            ny,
            nz,
            voxel_size,
            origin,
            densities: vec![-1.0; total],
            materials: vec![0; total],
        }
    }

    /// Creates a sculpted stone arch cave preset (28x20x24 voxels, `voxel_size: 0.45`) with
    /// a solid ground base and a clean tunnel opening visible along the Z axis.
    pub fn preset_stone_arch_cave() -> Self {
        let nx = 28_usize;
        let ny = 20_usize;
        let nz = 24_usize;
        let voxel_size = 0.45_f32;
        let origin = Vec3::new(
            -((nx - 1) as f32) * voxel_size * 0.5,
            0.0,
            -((nz - 1) as f32) * voxel_size * 0.5,
        );
        let mut vol = Self::new_empty(nx, ny, nz, voxel_size, origin);

        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let idx = vol.index(ix, iy, iz);
                    // Keep a 1-voxel air border so Surface Nets extracts a closed manifold island.
                    if ix == 0
                        || iy == 0
                        || iz == 0
                        || ix == nx - 1
                        || iy == ny - 1
                        || iz == nz - 1
                    {
                        vol.densities[idx] = -2.0;
                        vol.materials[idx] = 0;
                        continue;
                    }

                    let p = vol.grid_to_world(ix, iy, iz);
                    let rock_noise = (fbm2d(p.x * 0.36 + 2.7, p.z * 0.36 - 4.1, 3) - 0.5) * 0.72
                        + (fbm2d(p.x * 0.65 - 1.9, p.y * 0.55 + 3.4, 2) - 0.5) * 0.38;

                    // Ground plinth spanning inside the XZ border.
                    let plinth_top = 1.45 + (fbm2d(p.x * 0.35 + 8.0, p.z * 0.35 + 1.5, 2) - 0.5) * 0.45;
                    let plinth_xy = ((p.x / 5.2).powi(2) + (p.z / 4.2).powi(2)).sqrt();
                    let plinth = (plinth_top - p.y).min((1.0 - plinth_xy) * 4.0);

                    // Main sculpted rocky arch spanning X across the middle of Z.
                    let arch_center = Vec3::new(0.0, 1.35, 0.0);
                    let rel = p - arch_center;
                    let major_r = 3.35_f32;
                    let arch_xy_dist = (rel.x * rel.x + rel.y * rel.y).sqrt();
                    let tube_r = 1.85 + 0.32 * (p.x * 0.7).cos();
                    let tube_xy = arch_xy_dist - major_r;
                    let arch_z = rel.z / 1.45;
                    let arch_shell = if rel.y >= -1.2 {
                        tube_r - (tube_xy * tube_xy + arch_z * arch_z).sqrt()
                    } else {
                        -2.0
                    };

                    // Flanking rocky buttresses blending the arch firmly into the ground plinth.
                    let left_pillar = 2.05
                        - ((p.x + 3.45).powi(2) * 0.85 + (p.y - 2.3).powi(2) * 0.25 + p.z.powi(2) * 0.45)
                            .sqrt();
                    let right_pillar = 2.15
                        - ((p.x - 3.35).powi(2) * 0.80 + (p.y - 2.4).powi(2) * 0.24 + p.z.powi(2) * 0.42)
                            .sqrt();

                    // Combine ground + arch + pillars with noise.
                    let mut density = plinth.max(arch_shell).max(left_pillar).max(right_pillar)
                        + rock_noise * 0.65;

                    // Keep bottom edge smoothly rounded inside the volume above iy == 0.
                    density = density.min(p.y - voxel_size * 0.9);
                    // Taper near top so the crest never clips the ceiling border.
                    let ceiling = ((ny - 1) as f32 * voxel_size) - voxel_size * 0.9;
                    density = density.min(ceiling - p.y);

                    // Clean walkable archway cave opening along Z so you see straight through.
                    let tunnel_y = (p.y - 2.75) / 1.12;
                    let tunnel_x = p.x / 0.92;
                    let tunnel_r = 2.15 + (p.z * 0.25).sin() * 0.14;
                    let tunnel_sdf = tunnel_r - (tunnel_x * tunnel_x + tunnel_y * tunnel_y).sqrt();
                    if p.y > 1.25 {
                        density = density.min(-tunnel_sdf * 1.35);
                    }

                    vol.densities[idx] = density.clamp(-3.0, 3.0);

                    // Material IDs: 0 = mossy crest, 1 = warm sandstone, 2 = dark cave slate.
                    vol.materials[idx] = if p.y > 5.0 || (p.y > 1.1 && p.y < 1.8 && p.z.abs() > 2.0) {
                        0
                    } else if p.z.abs() < 1.8 && p.y < 4.2 {
                        2
                    } else {
                        1
                    };
                }
            }
        }

        // Reinforce tunnel visibility with explicit brush carve along Z.
        vol.apply_voxel_brush(
            VoxelBrushOp::CarveTunnel,
            Vec3::new(0.0, 2.85, 0.0),
            1.75,
            2.4,
        );

        // Two gentle interior smoothing passes eliminate 1-voxel saddle pinches
        // and soften the arch rim for natural weathered limestone geometry.
        for _ in 0..2 {
            let snapshot = vol.densities.clone();
            for iz in 1..(nz - 1) {
                for iy in 1..(ny - 1) {
                    for ix in 1..(nx - 1) {
                        let idx = vol.index(ix, iy, iz);
                        let avg = (snapshot[vol.index(ix - 1, iy, iz)]
                            + snapshot[vol.index(ix + 1, iy, iz)]
                            + snapshot[vol.index(ix, iy - 1, iz)]
                            + snapshot[vol.index(ix, iy + 1, iz)]
                            + snapshot[vol.index(ix, iy, iz - 1)]
                            + snapshot[vol.index(ix, iy, iz + 1)])
                            / 6.0;
                        vol.densities[idx] = snapshot[idx] * 0.55 + avg * 0.45;
                    }
                }
            }
        }

        // Enforce air border after carving/smoothing.
        vol.enforce_air_border();
        vol
    }

    #[inline]
    pub fn index(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (iz * self.ny + iy) * self.nx + ix
    }

    #[inline]
    pub fn grid_to_world(&self, ix: usize, iy: usize, iz: usize) -> Vec3 {
        self.origin + Vec3::new(ix as f32, iy as f32, iz as f32) * self.voxel_size
    }

    #[inline]
    fn is_valid(&self) -> bool {
        self.nx >= 3
            && self.ny >= 3
            && self.nz >= 3
            && self.voxel_size.is_finite()
            && self.voxel_size > 0.0
            && self.densities.len() >= self.nx * self.ny * self.nz
    }

    fn enforce_air_border(&mut self) {
        for iz in 0..self.nz {
            for iy in 0..self.ny {
                for ix in 0..self.nx {
                    if ix == 0
                        || iy == 0
                        || iz == 0
                        || ix == self.nx - 1
                        || iy == self.ny - 1
                        || iz == self.nz - 1
                    {
                        let idx = self.index(ix, iy, iz);
                        if self.densities[idx] > -0.5 {
                            self.densities[idx] = -0.5;
                        }
                    }
                }
            }
        }
    }

    /// Trilinearly samples the density field at `world_pos`.
    pub fn sample_density(&self, world_pos: Vec3) -> f32 {
        if !self.is_valid() || !world_pos.is_finite() {
            return -1.0;
        }
        let local = (world_pos - self.origin) / self.voxel_size;
        let gx = local.x.clamp(0.0, (self.nx - 1) as f32);
        let gy = local.y.clamp(0.0, (self.ny - 1) as f32);
        let gz = local.z.clamp(0.0, (self.nz - 1) as f32);

        let x0 = gx.floor() as usize;
        let y0 = gy.floor() as usize;
        let z0 = gz.floor() as usize;
        let x1 = (x0 + 1).min(self.nx - 1);
        let y1 = (y0 + 1).min(self.ny - 1);
        let z1 = (z0 + 1).min(self.nz - 1);

        let tx = gx - x0 as f32;
        let ty = gy - y0 as f32;
        let tz = gz - z0 as f32;

        let c000 = self.densities[self.index(x0, y0, z0)];
        let c100 = self.densities[self.index(x1, y0, z0)];
        let c010 = self.densities[self.index(x0, y1, z0)];
        let c110 = self.densities[self.index(x1, y1, z0)];
        let c001 = self.densities[self.index(x0, y0, z1)];
        let c101 = self.densities[self.index(x1, y0, z1)];
        let c011 = self.densities[self.index(x0, y1, z1)];
        let c111 = self.densities[self.index(x1, y1, z1)];

        let c00 = c000 + (c100 - c000) * tx;
        let c10 = c010 + (c110 - c010) * tx;
        let c01 = c001 + (c101 - c001) * tx;
        let c11 = c011 + (c111 - c011) * tx;

        let c0 = c00 + (c10 - c00) * ty;
        let c1 = c01 + (c11 - c01) * ty;
        c0 + (c1 - c0) * tz
    }

    /// Computes the outward normal pointing from solid (`+`) toward air (`-`).
    fn sample_outward_normal(&self, world_pos: Vec3) -> Vec3 {
        let eps = (self.voxel_size * 0.5).max(0.05);
        let dx = self.sample_density(world_pos + Vec3::X * eps)
            - self.sample_density(world_pos - Vec3::X * eps);
        let dy = self.sample_density(world_pos + Vec3::Y * eps)
            - self.sample_density(world_pos - Vec3::Y * eps);
        let dz = self.sample_density(world_pos + Vec3::Z * eps)
            - self.sample_density(world_pos - Vec3::Z * eps);
        // Gradient points toward higher (solid) density, so negate to point toward air.
        Vec3::new(-dx, -dy, -dz).normalize_or(Vec3::Y)
    }

    /// Applies a sculpting brush operation centered at `world_pos`.
    ///
    /// For [`VoxelBrushOp::CarveTunnel`], an elongated capsule along the Z axis is carved.
    /// Returns `true` if any voxel density changed.
    pub fn apply_voxel_brush(
        &mut self,
        op: VoxelBrushOp,
        world_pos: Vec3,
        radius: f32,
        strength: f32,
    ) -> bool {
        if !self.is_valid()
            || !world_pos.is_finite()
            || !radius.is_finite()
            || !strength.is_finite()
            || radius <= 0.0
            || strength <= 0.0
        {
            return false;
        }

        let half_len = if op == VoxelBrushOp::CarveTunnel {
            radius * 2.5
        } else {
            0.0
        };
        let ext = Vec3::new(radius, radius, radius + half_len);
        let min_p = (world_pos - ext - self.origin) / self.voxel_size;
        let max_p = (world_pos + ext - self.origin) / self.voxel_size;

        // Keep outer 1-voxel boundary untouched as air so extracted meshes stay closed.
        let x0 = (min_p.x.floor() as isize).clamp(1, self.nx as isize - 2) as usize;
        let y0 = (min_p.y.floor() as isize).clamp(1, self.ny as isize - 2) as usize;
        let z0 = (min_p.z.floor() as isize).clamp(1, self.nz as isize - 2) as usize;
        let x1 = (max_p.x.ceil() as isize).clamp(1, self.nx as isize - 2) as usize;
        let y1 = (max_p.y.ceil() as isize).clamp(1, self.ny as isize - 2) as usize;
        let z1 = (max_p.z.ceil() as isize).clamp(1, self.nz as isize - 2) as usize;

        if x0 > x1 || y0 > y1 || z0 > z1 {
            return false;
        }

        let total = self.nx * self.ny * self.nz;
        if self.materials.len() < total {
            self.materials.resize(total, 1);
        }

        let snapshot = if op == VoxelBrushOp::Smooth {
            Some(self.densities.clone())
        } else {
            None
        };

        let mut changed = false;
        for iz in z0..=z1 {
            for iy in y0..=y1 {
                for ix in x0..=x1 {
                    let p = self.grid_to_world(ix, iy, iz);
                    let dist = match op {
                        VoxelBrushOp::CarveTunnel => {
                            let dz = (p.z - world_pos.z).clamp(-half_len, half_len);
                            let closest = Vec3::new(world_pos.x, world_pos.y, world_pos.z + dz);
                            p.distance(closest)
                        }
                        _ => p.distance(world_pos),
                    };
                    if dist > radius {
                        continue;
                    }
                    let t = 1.0 - (dist / radius).clamp(0.0, 1.0);
                    let falloff = t * t * (3.0 - 2.0 * t);
                    let idx = self.index(ix, iy, iz);
                    let old = self.densities[idx];

                    let next = match op {
                        VoxelBrushOp::AddSphere => {
                            if old < 0.0 {
                                self.materials[idx] = 1;
                            }
                            (old + strength * falloff).clamp(-3.0, 3.0)
                        }
                        VoxelBrushOp::SubtractSphere | VoxelBrushOp::CarveTunnel => {
                            (old - strength * falloff).clamp(-3.0, 3.0)
                        }
                        VoxelBrushOp::Smooth => {
                            let src = snapshot.as_ref().expect("snapshot created for Smooth");
                            let avg = (src[self.index(ix - 1, iy, iz)]
                                + src[self.index(ix + 1, iy, iz)]
                                + src[self.index(ix, iy - 1, iz)]
                                + src[self.index(ix, iy + 1, iz)]
                                + src[self.index(ix, iy, iz - 1)]
                                + src[self.index(ix, iy, iz + 1)])
                                / 6.0;
                            let alpha = (strength * falloff).clamp(0.0, 1.0);
                            (old + (avg - old) * alpha).clamp(-3.0, 3.0)
                        }
                    };

                    self.densities[idx] = next;
                    if (next - old).abs() > 1e-6 {
                        changed = true;
                    }
                }
            }
        }

        changed
    }
}

/// Cube corner offsets (`bit 0 = +X`, `bit 1 = +Y`, `bit 2 = +Z`).
const CUBE_CORNERS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

/// Twelve edges of a unit voxel cell expressed as pairs of indices into [`CUBE_CORNERS`].
const CUBE_EDGES: [[usize; 2]; 12] = [
    [0, 1],
    [2, 3],
    [4, 5],
    [6, 7], // X-parallel
    [0, 2],
    [1, 3],
    [4, 6],
    [5, 7], // Y-parallel
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7], // Z-parallel
];

/// Extracts an outward-wound manifold triangle mesh from `volume` at isovalue `iso`
/// using pure-Rust Naive Surface Nets.
pub fn extract_surface_nets_mesh(volume: &VoxelVolume, iso: f32) -> MeshData {
    if !volume.is_valid() || !iso.is_finite() {
        return MeshData::new(Vec::new(), Vec::new());
    }

    let cx = volume.nx - 1;
    let cy = volume.ny - 1;
    let cz = volume.nz - 1;
    let cell_idx = |x: usize, y: usize, z: usize| -> usize { (z * cy + y) * cx + x };

    let mut cell_to_vert = vec![u32::MAX; cx * cy * cz];
    let mut vertices = Vec::new();
    let has_mats = volume.materials.len() >= volume.nx * volume.ny * volume.nz;

    // Pass 1: create one centroid vertex per sign-changing active cell.
    for z in 0..cz {
        for y in 0..cy {
            for x in 0..cx {
                let mut vals = [0.0_f32; 8];
                let mut mask = 0_u8;
                for (i, &[dx, dy, dz]) in CUBE_CORNERS.iter().enumerate() {
                    let v = volume.densities[volume.index(x + dx, y + dy, z + dz)];
                    vals[i] = v;
                    if v >= iso {
                        mask |= 1 << i;
                    }
                }
                if mask == 0 || mask == 255 {
                    continue;
                }

                let mut sum = Vec3::ZERO;
                let mut crossings = 0_u32;
                for &[a, b] in &CUBE_EDGES {
                    let sa = vals[a] >= iso;
                    let sb = vals[b] >= iso;
                    if sa == sb {
                        continue;
                    }
                    let denom = vals[b] - vals[a];
                    let t = if denom.abs() > 1e-8 {
                        ((iso - vals[a]) / denom).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let pa = Vec3::new(
                        CUBE_CORNERS[a][0] as f32,
                        CUBE_CORNERS[a][1] as f32,
                        CUBE_CORNERS[a][2] as f32,
                    );
                    let pb = Vec3::new(
                        CUBE_CORNERS[b][0] as f32,
                        CUBE_CORNERS[b][1] as f32,
                        CUBE_CORNERS[b][2] as f32,
                    );
                    sum += pa.lerp(pb, t);
                    crossings += 1;
                }

                let local_centroid = if crossings > 0 {
                    sum / crossings as f32
                } else {
                    Vec3::splat(0.5)
                };
                let world_pos = volume.origin
                    + (Vec3::new(x as f32, y as f32, z as f32) + local_centroid)
                        * volume.voxel_size;
                let normal = volume.sample_outward_normal(world_pos);
                let mat = if has_mats {
                    // Pick material from the first solid corner in the cell.
                    let mut m = 1_u8;
                    for (i, &[dx, dy, dz]) in CUBE_CORNERS.iter().enumerate() {
                        if (mask & (1 << i)) != 0 {
                            m = volume.materials[volume.index(x + dx, y + dy, z + dz)];
                            break;
                        }
                    }
                    m
                } else {
                    1
                };
                let color = rock_moss_color(mat, normal, world_pos);
                let uv = triplanar_uv(world_pos, normal, 0.25);

                let v_index = vertices.len() as u32;
                cell_to_vert[cell_idx(x, y, z)] = v_index;
                vertices.push(Vertex3D {
                    position: world_pos.to_array(),
                    normal: normal.to_array(),
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv,
                    color,
                });
            }
        }
    }

    // Pass 2: emit a quad for each interior grid edge crossing the isosurface.
    let mut indices = Vec::new();
    let emit_quad = |indices: &mut Vec<u32>,
                     verts: &[Vertex3D],
                     quad: [u32; 4],
                     outward_dir: Vec3| {
        if quad.contains(&u32::MAX) {
            return;
        }
        let p0 = Vec3::from(verts[quad[0] as usize].position);
        let p1 = Vec3::from(verts[quad[1] as usize].position);
        let p2 = Vec3::from(verts[quad[2] as usize].position);
        let p3 = Vec3::from(verts[quad[3] as usize].position);

        let quad_n = (p1 - p0).cross(p2 - p0) + (p2 - p0).cross(p3 - p0);
        if quad_n.dot(outward_dir) >= 0.0 {
            indices.extend_from_slice(&[quad[0], quad[1], quad[2], quad[0], quad[2], quad[3]]);
        } else {
            indices.extend_from_slice(&[quad[0], quad[2], quad[1], quad[0], quad[3], quad[2]]);
        }
    };

    // X-parallel interior edges: (x, y, z) -> (x+1, y, z).
    for z in 1..cz {
        for y in 1..cy {
            for x in 0..cx {
                let s0 = volume.densities[volume.index(x, y, z)] >= iso;
                let s1 = volume.densities[volume.index(x + 1, y, z)] >= iso;
                if s0 == s1 {
                    continue;
                }
                let outward = if s0 { Vec3::X } else { Vec3::NEG_X };
                let quad = [
                    cell_to_vert[cell_idx(x, y - 1, z - 1)],
                    cell_to_vert[cell_idx(x, y, z - 1)],
                    cell_to_vert[cell_idx(x, y, z)],
                    cell_to_vert[cell_idx(x, y - 1, z)],
                ];
                emit_quad(&mut indices, &vertices, quad, outward);
            }
        }
    }

    // Y-parallel interior edges: (x, y, z) -> (x, y+1, z).
    for z in 1..cz {
        for y in 0..cy {
            for x in 1..cx {
                let s0 = volume.densities[volume.index(x, y, z)] >= iso;
                let s1 = volume.densities[volume.index(x, y + 1, z)] >= iso;
                if s0 == s1 {
                    continue;
                }
                let outward = if s0 { Vec3::Y } else { Vec3::NEG_Y };
                let quad = [
                    cell_to_vert[cell_idx(x - 1, y, z - 1)],
                    cell_to_vert[cell_idx(x, y, z - 1)],
                    cell_to_vert[cell_idx(x, y, z)],
                    cell_to_vert[cell_idx(x - 1, y, z)],
                ];
                emit_quad(&mut indices, &vertices, quad, outward);
            }
        }
    }

    // Z-parallel interior edges: (x, y, z) -> (x, y, z+1).
    for z in 0..cz {
        for y in 1..cy {
            for x in 1..cx {
                let s0 = volume.densities[volume.index(x, y, z)] >= iso;
                let s1 = volume.densities[volume.index(x, y, z + 1)] >= iso;
                if s0 == s1 {
                    continue;
                }
                let outward = if s0 { Vec3::Z } else { Vec3::NEG_Z };
                let quad = [
                    cell_to_vert[cell_idx(x - 1, y - 1, z)],
                    cell_to_vert[cell_idx(x, y - 1, z)],
                    cell_to_vert[cell_idx(x, y, z)],
                    cell_to_vert[cell_idx(x - 1, y, z)],
                ];
                emit_quad(&mut indices, &vertices, quad, outward);
            }
        }
    }

    let mut mesh = MeshData::new(vertices, indices);
    mesh.compute_tangents();
    mesh.compute_aabb();
    mesh
}

fn rock_moss_color(mat: u8, normal: Vec3, world_pos: Vec3) -> [f32; 4] {
    let base = match mat {
        0 => Vec3::new(0.20, 0.31, 0.14), // moss-flecked cap stone
        2 => Vec3::new(0.19, 0.18, 0.19), // dark cavern slate
        _ => Vec3::new(0.36, 0.31, 0.25), // warm limestone/sandstone
    };
    let moss = Vec3::new(0.17, 0.34, 0.11);
    let moss_mask = ((normal.y - 0.42) / 0.45).clamp(0.0, 1.0);
    let overhang_shade = 0.72 + 0.28 * (normal.y * 0.5 + 0.5);
    let noise_var = 0.90 + 0.20 * fbm2d(world_pos.x * 0.8 + world_pos.y * 0.3, world_pos.z * 0.8, 2);

    let rgb = (base.lerp(moss, moss_mask * 0.72) * overhang_shade * noise_var)
        .clamp(Vec3::ZERO, Vec3::ONE);
    [rgb.x, rgb.y, rgb.z, 1.0]
}

fn triplanar_uv(pos: Vec3, normal: Vec3, scale: f32) -> [f32; 2] {
    let n = normal.abs();
    if n.y >= n.x && n.y >= n.z {
        [pos.x * scale, pos.z * scale]
    } else if n.x >= n.z {
        [pos.z * scale, pos.y * scale]
    } else {
        [pos.x * scale, pos.y * scale]
    }
}
