//! Embedded WGSL shader sources and Naga validation helpers.

use crate::error::RenderError;

/// Depth-only directional shadow map pass shader.
pub const SHADOW_WGSL: &str = include_str!("shadow.wgsl");
/// Fullscreen physical sky gradient and sun disc shader.
pub const SKY_WGSL: &str = include_str!("sky.wgsl");
/// Cook-Torrance GGX PBR shader with PCF shadows, multi-light support, and shading modes.
pub const PBR_WGSL: &str = include_str!("pbr.wgsl");
/// Infinite anti-aliased XZ editor ground grid shader with depth testing.
pub const GRID_WGSL: &str = include_str!("grid.wgsl");
/// Instanced alpha-blended 2D sprite shader.
pub const SPRITE2D_WGSL: &str = include_str!("sprite2d.wgsl");
/// Fullscreen HDR bloom-glow and ACES Filmic tonemapping shader.
pub const TONEMAP_WGSL: &str = include_str!("tonemap.wgsl");
/// Flat `R32Uint` entity ID picking shader.
pub const PICKING_WGSL: &str = include_str!("picking.wgsl");

/// All embedded WGSL shader sources paired with their human-readable names.
pub const ALL_SHADERS: &[(&str, &str)] = &[
    ("shadow.wgsl", SHADOW_WGSL),
    ("sky.wgsl", SKY_WGSL),
    ("pbr.wgsl", PBR_WGSL),
    ("grid.wgsl", GRID_WGSL),
    ("sprite2d.wgsl", SPRITE2D_WGSL),
    ("tonemap.wgsl", TONEMAP_WGSL),
    ("picking.wgsl", PICKING_WGSL),
];

/// Parses and validates a WGSL shader string using `naga`.
pub fn validate_wgsl(name: &str, source: &str) -> Result<(), RenderError> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| RenderError::ShaderParse {
        name: name.to_string(),
        message: e.emit_to_string(source),
    })?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    validator
        .validate(&module)
        .map_err(|e| RenderError::ShaderValidation {
            name: name.to_string(),
            message: e.emit_to_string(source),
        })?;
    Ok(())
}
