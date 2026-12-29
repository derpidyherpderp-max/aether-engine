use std::path::Path;

use crate::error::AssetError;

/// Decoded RGBA8 CPU-side texture image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureData {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub srgb: bool,
}

/// Loads an image file (PNG/JPEG/BMP/TGA) into RGBA8 pixel bytes.
pub fn load_texture(path: &Path, srgb: bool) -> Result<TextureData, AssetError> {
    let img = image::open(path).map_err(|e| AssetError::Image {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    let rgba_img = img.to_rgba8();
    let width = rgba_img.width();
    let height = rgba_img.height();
    Ok(TextureData {
        width,
        height,
        rgba: rgba_img.into_raw(),
        srgb,
    })
}

/// Decodes an image buffer (PNG/JPEG/BMP/TGA) from memory into RGBA8 pixel bytes.
pub fn load_texture_from_bytes(
    bytes: &[u8],
    label: &Path,
    srgb: bool,
) -> Result<TextureData, AssetError> {
    let img = match image::load_from_memory(bytes) {
        Ok(img) => img,
        Err(first_err) => {
            if let Ok(fmt) = image::ImageFormat::from_path(label) {
                image::load_from_memory_with_format(bytes, fmt).map_err(|e| AssetError::Image {
                    path: label.to_path_buf(),
                    message: e.to_string(),
                })?
            } else {
                return Err(AssetError::Image {
                    path: label.to_path_buf(),
                    message: first_err.to_string(),
                });
            }
        }
    };
    let rgba_img = img.to_rgba8();
    let width = rgba_img.width();
    let height = rgba_img.height();
    Ok(TextureData {
        width,
        height,
        rgba: rgba_img.into_raw(),
        srgb,
    })
}

/// Creates a 1x1 opaque white sRGB fallback texture.
pub fn white_1x1() -> TextureData {
    TextureData {
        width: 1,
        height: 1,
        rgba: vec![255, 255, 255, 255],
        srgb: true,
    }
}

/// Creates a 1x1 flat tangent-space normal map (`(0, 0, 1)` encoded linearly).
pub fn flat_normal_1x1() -> TextureData {
    TextureData {
        width: 1,
        height: 1,
        rgba: vec![128, 128, 255, 255],
        srgb: false,
    }
}

/// Creates a square checkerboard sRGB texture with tile edge length `tile`.
pub fn checkerboard(size: u32, tile: u32, c1: [u8; 4], c2: [u8; 4]) -> TextureData {
    let size = size.max(1);
    let tile = tile.max(1);
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let color = if ((x / tile) + (y / tile)).is_multiple_of(2) {
                c1
            } else {
                c2
            };
            rgba.extend_from_slice(&color);
        }
    }
    TextureData {
        width: size,
        height: size,
        rgba,
        srgb: true,
    }
}

/// Creates a developer UV alignment grid texture showing UV gradient, cells, and borders.
pub fn uv_grid(size: u32) -> TextureData {
    let size = size.max(1);
    let major_cells = 8u32;
    let minor_cells = 32u32;
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);

    for y in 0..size {
        let v = (y as f32 + 0.5) / size as f32;
        for x in 0..size {
            let u = (x as f32 + 0.5) / size as f32;

            let is_border = x == 0 || y == 0 || x + 1 == size || y + 1 == size;
            let major_x = (x * major_cells) % size < major_cells;
            let major_y = (y * major_cells) % size < major_cells;
            let minor_x = (x * minor_cells) % size < minor_cells;
            let minor_y = (y * minor_cells) % size < minor_cells;

            let cell_x = (x * major_cells) / size;
            let cell_y = (y * major_cells) / size;
            let parity = (cell_x + cell_y).is_multiple_of(2);

            let color = if is_border {
                [255, 220, 64, 255]
            } else if major_x || major_y {
                [240, 240, 245, 255]
            } else if minor_x || minor_y {
                [150, 155, 165, 255]
            } else {
                let base = if parity { 0.85 } else { 0.55 };
                let r = ((u * 210.0 + 35.0) * base).clamp(0.0, 255.0) as u8;
                let g = (((1.0 - v) * 200.0 + 35.0) * base).clamp(0.0, 255.0) as u8;
                let b = ((0.45 * 220.0 + (1.0 - u) * 35.0) * base).clamp(0.0, 255.0) as u8;
                [r, g, b, 255]
            };
            rgba.extend_from_slice(&color);
        }
    }

    TextureData {
        width: size,
        height: size,
        rgba,
        srgb: true,
    }
}

/// Built-in procedural smooth rolling hill silhouette texture (`builtin://soft_hill`).
pub const BUILTIN_TEX_SOFT_HILL: &str = "builtin://soft_hill";
/// Built-in procedural fluffy multi-lobe cloud texture (`builtin://soft_cloud`).
pub const BUILTIN_TEX_SOFT_CLOUD: &str = "builtin://soft_cloud";
/// Built-in procedural antialiased circle/coin texture (`builtin://soft_circle`).
pub const BUILTIN_TEX_SOFT_CIRCLE: &str = "builtin://soft_circle";
/// Built-in procedural smooth radial glow texture (`builtin://soft_glow`).
pub const BUILTIN_TEX_SOFT_GLOW: &str = "builtin://soft_glow";

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Resolves a `builtin://` procedural 2D texture key into RGBA8 pixels.
pub fn builtin_texture(key: &str, srgb: bool) -> Option<TextureData> {
    let mut tex = match key {
        BUILTIN_TEX_SOFT_HILL => soft_hill_texture(256, 128),
        BUILTIN_TEX_SOFT_CLOUD => soft_cloud_texture(256, 128),
        BUILTIN_TEX_SOFT_CIRCLE => soft_circle_texture(128),
        BUILTIN_TEX_SOFT_GLOW => soft_glow_texture(128),
        _ => return None,
    };
    tex.srgb = srgb;
    Some(tex)
}

/// Generates a smooth domed rolling hill silhouette with antialiased crest and grounded bottom edge.
pub fn soft_hill_texture(width: u32, height: u32) -> TextureData {
    let width = width.max(2);
    let height = height.max(2);
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    let aa_h = 2.5 / height as f32;

    for y in 0..height {
        // v = 0 at bottom (grounded), v = 1 at top of sprite quad.
        let v = 1.0 - (y as f32 + 0.5) / height as f32;
        for x in 0..width {
            let u = (x as f32 + 0.5) / width as f32;
            let nx = (u * 2.0 - 1.0).abs().min(1.0);
            let dome = (1.0 - nx * nx).max(0.0).powf(1.35);
            let crest = 0.08 + 0.84 * dome;
            // Side shoulder fade near horizontal edges + smooth crest AA; bottom stays solid.
            let crest_alpha = 1.0 - smoothstep(crest - aa_h, crest + aa_h, v);
            let edge_alpha = smoothstep(0.0, 0.08, u) * smoothstep(1.0, 0.92, u);
            let alpha = (crest_alpha * edge_alpha).clamp(0.0, 1.0);

            // Subtle sunlit crest highlight to deeper valley base.
            let h_frac = (v / crest.max(0.001)).clamp(0.0, 1.0);
            let shade = 0.72 + 0.34 * h_frac;
            let c = (shade * 255.0).clamp(0.0, 255.0) as u8;
            let a = (alpha * 255.0).clamp(0.0, 255.0) as u8;
            rgba.extend_from_slice(&[c, c, c, a]);
        }
    }

    TextureData {
        width,
        height,
        rgba,
        srgb: true,
    }
}

/// Generates a soft multi-lobe fluffy cloud texture with a flatter base and antialiased edge.
pub fn soft_cloud_texture(width: u32, height: u32) -> TextureData {
    let width = width.max(2);
    let height = height.max(2);
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);

    // (cx, cy, rx, ry) in normalized [0..1] space with y=0 at bottom.
    let lobes: [(f32, f32, f32, f32); 4] = [
        (0.28, 0.42, 0.21, 0.26),
        (0.46, 0.56, 0.23, 0.33),
        (0.64, 0.50, 0.20, 0.27),
        (0.76, 0.39, 0.17, 0.22),
    ];

    for y in 0..height {
        let v = 1.0 - (y as f32 + 0.5) / height as f32;
        for x in 0..width {
            let u = (x as f32 + 0.5) / width as f32;
            let mut min_sdf = f32::MAX;
            for (cx, cy, rx, ry) in lobes {
                let dx = (u - cx) / rx;
                let dy = (v - cy) / ry;
                let sdf = (dx * dx + dy * dy).sqrt() - 1.0;
                min_sdf = min_sdf.min(sdf);
            }
            // Gently flatten the cloud underside.
            let base_cut = 0.24 - v;
            let sdf = min_sdf.max(base_cut * 3.0);
            let alpha = 1.0 - smoothstep(-0.08, 0.08, sdf);
            let shade = 0.88 + 0.12 * smoothstep(0.24, 0.82, v);
            let c = (shade * 255.0).clamp(0.0, 255.0) as u8;
            let a = (alpha * 255.0).clamp(0.0, 255.0) as u8;
            rgba.extend_from_slice(&[c, c, c, a]);
        }
    }

    TextureData {
        width,
        height,
        rgba,
        srgb: true,
    }
}

/// Generates a crisp antialiased disc with a subtle upper-left highlight for coins and pickups.
pub fn soft_circle_texture(size: u32) -> TextureData {
    let size = size.max(2);
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    let aa = 2.0 / size as f32;

    for y in 0..size {
        let v = 1.0 - (y as f32 + 0.5) / size as f32;
        for x in 0..size {
            let u = (x as f32 + 0.5) / size as f32;
            let dx = u - 0.5;
            let dy = v - 0.5;
            let dist = (dx * dx + dy * dy).sqrt();
            let alpha = 1.0 - smoothstep(0.45 - aa, 0.45 + aa, dist);
            let rim = 1.0 - smoothstep(0.32, 0.45, dist) * 0.25;
            let spec_dx = u - 0.37;
            let spec_dy = v - 0.65;
            let spec = 1.0 - smoothstep(0.0, 0.16, (spec_dx * spec_dx + spec_dy * spec_dy).sqrt());
            let shade = (rim * 0.90 + 0.22 * spec).clamp(0.0, 1.0);
            let c = (shade * 255.0).clamp(0.0, 255.0) as u8;
            let a = (alpha * 255.0).clamp(0.0, 255.0) as u8;
            rgba.extend_from_slice(&[c, c, c, a]);
        }
    }

    TextureData {
        width: size,
        height: size,
        rgba,
        srgb: true,
    }
}

/// Generates a pure white smooth cubic radial glow sprite tinted cleanly by `Sprite2D::color`.
pub fn soft_glow_texture(size: u32) -> TextureData {
    let size = size.max(2);
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);

    for y in 0..size {
        let v = (y as f32 + 0.5) / size as f32;
        for x in 0..size {
            let u = (x as f32 + 0.5) / size as f32;
            let dx = u - 0.5;
            let dy = v - 0.5;
            let dist = (dx * dx + dy * dy).sqrt();
            let falloff = 1.0 - smoothstep(0.0, 0.5, dist);
            let alpha = (falloff * falloff).clamp(0.0, 1.0);
            let a = (alpha * 255.0).clamp(0.0, 255.0) as u8;
            rgba.extend_from_slice(&[255, 255, 255, a]);
        }
    }

    TextureData {
        width: size,
        height: size,
        rgba,
        srgb: true,
    }
}
