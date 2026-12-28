//! Procedural Image-Based Lighting (IBL) cubemap generator (`Rgba16Float`).
//!
//! Produces a prefiltered specular environment cubemap (`64x64x6` with mip chain)
//! and a cosine-convolved diffuse irradiance cubemap (`16x16x6`) matching `sky.wgsl`
//! using pure-Rust IEEE 754 `f32 -> f16` conversion.

use glam::Vec3;

/// Resolution per face of the specular environment cubemap.
pub const IBL_ENV_SIZE: u32 = 64;
/// Number of roughness mip levels in the specular environment cubemap (`64 -> 32 -> 16 -> 8 -> 4`).
pub const IBL_ENV_MIPS: u32 = 5;
/// Resolution per face of the diffuse irradiance cubemap.
pub const IBL_IRRADIANCE_SIZE: u32 = 16;

/// GPU resources backing procedural cubemap Image-Based Lighting.
pub struct IblEnvironment {
    _env_texture: wgpu::Texture,
    pub env_view: wgpu::TextureView,
    _irradiance_texture: wgpu::Texture,
    pub irradiance_view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
}

impl IblEnvironment {
    /// Generates and uploads procedural sky/horizon/ground/sun environment and irradiance cubemaps.
    pub fn generate(device: &wgpu::Device, queue: &wgpu::Queue, sun_dir: Vec3) -> Self {
        let sun = sun_dir.normalize_or(Vec3::new(0.45, 0.72, 0.52).normalize());

        let env_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("aether ibl env cubemap"),
            size: wgpu::Extent3d {
                width: IBL_ENV_SIZE,
                height: IBL_ENV_SIZE,
                depth_or_array_layers: 6,
            },
            mip_level_count: IBL_ENV_MIPS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let env_mip0 = generate_env_mip0(IBL_ENV_SIZE, sun);
        upload_cubemap_mip(queue, &env_texture, 0, IBL_ENV_SIZE, &env_mip0);

        let mut prev_faces = env_mip0;
        let mut prev_size = IBL_ENV_SIZE;
        for mip in 1..IBL_ENV_MIPS {
            let next_size = (prev_size / 2).max(1);
            // Blend box-downsampled previous mip with wider angular cone sampling for smooth roughness falloff.
            let roughness = mip as f32 / (IBL_ENV_MIPS - 1) as f32;
            let next_faces = build_prefiltered_mip(&prev_faces, prev_size, next_size, roughness, sun);
            upload_cubemap_mip(queue, &env_texture, mip, next_size, &next_faces);
            prev_faces = next_faces;
            prev_size = next_size;
        }

        let env_view = env_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("aether ibl env cube view"),
            dimension: Some(wgpu::TextureViewDimension::Cube),
            base_array_layer: 0,
            array_layer_count: Some(6),
            ..Default::default()
        });

        let irradiance_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("aether ibl irradiance cubemap"),
            size: wgpu::Extent3d {
                width: IBL_IRRADIANCE_SIZE,
                height: IBL_IRRADIANCE_SIZE,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let irradiance_faces = generate_irradiance_cubemap(IBL_IRRADIANCE_SIZE, sun);
        upload_cubemap_mip(
            queue,
            &irradiance_texture,
            0,
            IBL_IRRADIANCE_SIZE,
            &irradiance_faces,
        );

        let irradiance_view = irradiance_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("aether ibl irradiance cube view"),
            dimension: Some(wgpu::TextureViewDimension::Cube),
            base_array_layer: 0,
            array_layer_count: Some(6),
            ..Default::default()
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("aether ibl sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        Self {
            _env_texture: env_texture,
            env_view,
            _irradiance_texture: irradiance_texture,
            irradiance_view,
            sampler,
        }
    }
}

/// Converts an IEEE 754 `f32` into an IEEE 754 binary16 (`f16`) bit pattern.
///
/// Handles zeros, subnormals, normal values, infinities, NaNs, and clamping overflow to `±inf`.
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }

    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7C00; // Overflow to infinity
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign; // Underflow to signed zero
        }
        // Subnormal half-float with round-to-nearest-even.
        let mant = frac | 0x0080_0000;
        let shift = (14 - unbiased) as u32;
        let half_mant = (mant + ((1u32 << (shift - 1)) - 1) + ((mant >> shift) & 1)) >> shift;
        return sign | (half_mant as u16);
    }

    // Normal half-float with round-to-nearest.
    let rounded_frac = frac + 0x0000_1000;
    if rounded_frac & 0x0080_0000 != 0 {
        let next_exp = unbiased + 1;
        if next_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((unbiased as u16) << 10) | ((rounded_frac >> 13) as u16)
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Evaluates the procedural linear-HDR sky environment matching `sky.wgsl`.
fn eval_procedural_sky(dir: Vec3, sun_dir: Vec3) -> Vec3 {
    let d = dir.normalize_or(Vec3::Y);
    let up = d.y.clamp(-1.0, 1.0);

    let zenith = Vec3::new(0.06, 0.19, 0.56);
    let mid_sky = Vec3::new(0.24, 0.48, 0.85);
    let horizon = Vec3::new(0.92, 0.78, 0.64);
    let ground_horizon = Vec3::new(0.18, 0.17, 0.16);
    let ground_nadir = Vec3::new(0.045, 0.045, 0.05);

    let mut sky_col = if up >= 0.0 {
        let t_low = smoothstep(0.0, 0.28, up);
        let t_high = smoothstep(0.18, 0.92, up);
        horizon.lerp(mid_sky, t_low).lerp(zenith, t_high)
    } else {
        let t_down = smoothstep(0.0, 0.45, -up);
        ground_horizon.lerp(ground_nadir, t_down)
    };

    let sun_dot = d.dot(sun_dir).max(0.0);
    let horizon_band = (-up.abs() * 8.0).exp();
    let mie_glow = sun_dot.powf(8.0) * 0.65 * horizon_band + sun_dot.powf(64.0) * 1.1;
    // Slightly softened sun highlight for stable specular reflections on rough metals.
    let sun_disc = smoothstep(0.992, 0.999, d.dot(sun_dir)) * 4.5 * if up > -0.05 { 1.0 } else { 0.0 };
    let sun_tint = Vec3::new(1.0, 0.89, 0.72);
    sky_col += sun_tint * (mie_glow + sun_disc);
    sky_col.max(Vec3::ZERO)
}

/// Maps cubemap face index (`0..6`: `+X, -X, +Y, -Y, +Z, -Z`) and normalized `(u, v)` in `[-1, 1]`
/// to a world-space sampling direction matching Vulkan/WebGPU cubemap conventions.
fn cubemap_face_dir(face: usize, u: f32, v: f32) -> Vec3 {
    let raw = match face {
        0 => Vec3::new(1.0, -v, -u),  // +X
        1 => Vec3::new(-1.0, -v, u),  // -X
        2 => Vec3::new(u, 1.0, v),    // +Y
        3 => Vec3::new(u, -1.0, -v),  // -Y
        4 => Vec3::new(u, -v, 1.0),   // +Z
        _ => Vec3::new(-u, -v, -1.0), // -Z
    };
    raw.normalize()
}

fn generate_env_mip0(size: u32, sun_dir: Vec3) -> Vec<Vec<Vec3>> {
    let mut faces = Vec::with_capacity(6);
    for face in 0..6 {
        let mut pixels = Vec::with_capacity((size * size) as usize);
        for y in 0..size {
            let v = ((y as f32 + 0.5) / size as f32) * 2.0 - 1.0;
            for x in 0..size {
                let u = ((x as f32 + 0.5) / size as f32) * 2.0 - 1.0;
                let dir = cubemap_face_dir(face, u, v);
                pixels.push(eval_procedural_sky(dir, sun_dir));
            }
        }
        faces.push(pixels);
    }
    faces
}

fn build_basis(n: Vec3) -> (Vec3, Vec3) {
    let up = if n.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
    let tangent = up.cross(n).normalize();
    let bitangent = n.cross(tangent);
    (tangent, bitangent)
}

fn build_prefiltered_mip(
    prev_faces: &[Vec<Vec3>],
    prev_size: u32,
    next_size: u32,
    roughness: f32,
    sun_dir: Vec3,
) -> Vec<Vec<Vec3>> {
    let sample_count = 16usize;
    let max_cone = roughness * roughness * 1.15;
    let mut faces = Vec::with_capacity(6);

    for (face, prev_face) in prev_faces.iter().enumerate().take(6) {
        let mut pixels = Vec::with_capacity((next_size * next_size) as usize);
        for y in 0..next_size {
            let v = ((y as f32 + 0.5) / next_size as f32) * 2.0 - 1.0;
            for x in 0..next_size {
                // 2x2 box downsample from previous mip as low-variance anchor.
                let px0 = (x * 2).min(prev_size - 1);
                let py0 = (y * 2).min(prev_size - 1);
                let px1 = (px0 + 1).min(prev_size - 1);
                let py1 = (py0 + 1).min(prev_size - 1);
                let box_avg = (prev_face[(py0 * prev_size + px0) as usize]
                    + prev_face[(py0 * prev_size + px1) as usize]
                    + prev_face[(py1 * prev_size + px0) as usize]
                    + prev_face[(py1 * prev_size + px1) as usize])
                    * 0.25;

                // Angular cone-filter over procedural sky to keep cubemap edges seamless across roughness levels.
                let n = cubemap_face_dir(face, ((x as f32 + 0.5) / next_size as f32) * 2.0 - 1.0, v);
                let (tangent, bitangent) = build_basis(n);
                let mut acc = Vec3::ZERO;
                let mut w_sum = 0.0f32;
                let golden = 2.399_963_2_f32;
                for i in 0..sample_count {
                    let frac = (i as f32 + 0.5) / sample_count as f32;
                    let r = frac.sqrt() * max_cone;
                    let phi = i as f32 * golden;
                    let offset = tangent * (phi.cos() * r) + bitangent * (phi.sin() * r);
                    let s_dir = (n + offset).normalize();
                    let weight = s_dir.dot(n).max(0.0);
                    acc += eval_procedural_sky(s_dir, sun_dir) * weight;
                    w_sum += weight;
                }
                let cone_avg = if w_sum > 1e-4 { acc / w_sum } else { box_avg };
                pixels.push(box_avg.lerp(cone_avg, roughness.clamp(0.25, 1.0)));
            }
        }
        faces.push(pixels);
    }
    faces
}

fn generate_irradiance_cubemap(size: u32, sun_dir: Vec3) -> Vec<Vec<Vec3>> {
    let samples = 64usize;
    let golden = 2.399_963_2_f32;
    let mut faces = Vec::with_capacity(6);

    for face in 0..6 {
        let mut pixels = Vec::with_capacity((size * size) as usize);
        for y in 0..size {
            let v = ((y as f32 + 0.5) / size as f32) * 2.0 - 1.0;
            for x in 0..size {
                let u = ((x as f32 + 0.5) / size as f32) * 2.0 - 1.0;
                let n = cubemap_face_dir(face, u, v);
                let (tangent, bitangent) = build_basis(n);

                let mut sum = Vec3::ZERO;
                let mut w_sum = 0.0f32;
                for i in 0..samples {
                    // Cosine-weighted Fibonacci hemisphere sampling.
                    let t = (i as f32 + 0.5) / samples as f32;
                    let cos_theta = (1.0 - t).sqrt();
                    let sin_theta = t.sqrt();
                    let phi = i as f32 * golden;
                    let s_dir = (tangent * (phi.cos() * sin_theta)
                        + bitangent * (phi.sin() * sin_theta)
                        + n * cos_theta)
                        .normalize();
                    let sample = eval_procedural_sky(s_dir, sun_dir);
                    sum += sample * cos_theta;
                    w_sum += cos_theta;
                }
                let irrad = if w_sum > 1e-4 {
                    sum / w_sum
                } else {
                    eval_procedural_sky(n, sun_dir)
                };
                pixels.push(irrad);
            }
        }
        faces.push(pixels);
    }
    faces
}

fn upload_cubemap_mip(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    mip_level: u32,
    size: u32,
    faces: &[Vec<Vec3>],
) {
    let bytes_per_pixel = 8u32; // Rgba16Float = 4 * u16
    let unpadded_row = size * bytes_per_pixel;
    let mut raw = Vec::with_capacity((unpadded_row * size) as usize);

    for (face_idx, pixels) in faces.iter().enumerate().take(6) {
        raw.clear();
        for p in pixels {
            raw.extend_from_slice(&f32_to_f16(p.x).to_le_bytes());
            raw.extend_from_slice(&f32_to_f16(p.y).to_le_bytes());
            raw.extend_from_slice(&f32_to_f16(p.z).to_le_bytes());
            raw.extend_from_slice(&f32_to_f16(1.0).to_le_bytes());
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: face_idx as u32,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &raw,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(unpadded_row),
                rows_per_image: Some(size),
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_to_f16_handles_special_and_normal_values() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-1.0), 0xBC00);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(2.0), 0x4000);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
        assert_ne!(f32_to_f16(f32::NAN) & 0x03FF, 0);
        assert_eq!(f32_to_f16(100_000.0), 0x7C00); // overflow clamps to +inf
        assert_eq!(f32_to_f16(1e-9), 0x0000); // tiny underflows to 0
    }
}
