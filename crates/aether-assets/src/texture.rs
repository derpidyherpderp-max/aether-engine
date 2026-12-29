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
