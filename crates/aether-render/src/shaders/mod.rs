//! Embedded WGSL shader sources, MaterialGraph splicing, and Naga validation helpers.

use crate::error::RenderError;

/// Depth-only Cascaded Shadow Map (CSM) pass shader with GPU skinning.
pub const SHADOW_WGSL: &str = include_str!("shadow.wgsl");
/// Fullscreen physical sky gradient and sun disc shader.
pub const SKY_WGSL: &str = include_str!("sky.wgsl");
/// Cook-Torrance GGX PBR shader with CSM shadows, cubemap IBL, GPU skinning, and MaterialGraph slot.
pub const PBR_WGSL: &str = include_str!("pbr.wgsl");
/// Infinite anti-aliased XZ editor ground grid shader with depth testing.
pub const GRID_WGSL: &str = include_str!("grid.wgsl");
/// Instanced alpha-blended 2D sprite and auto-tiled `Tilemap2D` shader with dynamic `Light2D`.
pub const SPRITE2D_WGSL: &str = include_str!("sprite2d.wgsl");
/// Depth-based 12-tap hemisphere Screen-Space Ambient Occlusion (SSAO) shader.
pub const SSAO_WGSL: &str = include_str!("ssao.wgsl");
/// Half-resolution HDR bloom bright-pass extraction shader.
pub const BLOOM_EXTRACT_WGSL: &str = include_str!("bloom_extract.wgsl");
/// Separable 9-tap Gaussian blur shader for HDR bloom ping-pong passes.
pub const BLOOM_BLUR_WGSL: &str = include_str!("bloom_blur.wgsl");
/// Fullscreen SSAO + multi-pass bloom + ACES Filmic tonemapping shader.
pub const TONEMAP_WGSL: &str = include_str!("tonemap.wgsl");
/// Flat `R32Uint` entity ID picking shader with GPU skinning.
pub const PICKING_WGSL: &str = include_str!("picking.wgsl");

const MATERIAL_GRAPH_BEGIN_MARKER: &str = "// @@AETHER_MATERIAL_GRAPH_BEGIN@@";
const MATERIAL_GRAPH_END_MARKER: &str = "// @@AETHER_MATERIAL_GRAPH_END@@";

/// All embedded standalone-valid WGSL shader sources paired with their human-readable names.
pub const ALL_SHADERS: &[(&str, &str)] = &[
    ("shadow.wgsl", SHADOW_WGSL),
    ("sky.wgsl", SKY_WGSL),
    ("pbr.wgsl", PBR_WGSL),
    ("grid.wgsl", GRID_WGSL),
    ("sprite2d.wgsl", SPRITE2D_WGSL),
    ("ssao.wgsl", SSAO_WGSL),
    ("bloom_extract.wgsl", BLOOM_EXTRACT_WGSL),
    ("bloom_blur.wgsl", BLOOM_BLUR_WGSL),
    ("tonemap.wgsl", TONEMAP_WGSL),
    ("picking.wgsl", PICKING_WGSL),
];

/// Splices a compiled `aether-material` WGSL evaluation block into [`PBR_WGSL`].
///
/// The spliced shader inherits full CSM shadows, cubemap IBL, GPU skeletal skinning,
/// multi-light GGX BRDF, and editor shading modes automatically.
pub fn splice_material_graph_wgsl(wgsl_eval_block: &str) -> Result<String, RenderError> {
    let Some(start) = PBR_WGSL.find(MATERIAL_GRAPH_BEGIN_MARKER) else {
        return Err(RenderError::ShaderValidation {
            name: "pbr.wgsl".to_string(),
            message: "missing @@AETHER_MATERIAL_GRAPH_BEGIN@@ marker".to_string(),
        });
    };
    let Some(end_rel) = PBR_WGSL[start..].find(MATERIAL_GRAPH_END_MARKER) else {
        return Err(RenderError::ShaderValidation {
            name: "pbr.wgsl".to_string(),
            message: "missing @@AETHER_MATERIAL_GRAPH_END@@ marker".to_string(),
        });
    };
    let end = start + end_rel + MATERIAL_GRAPH_END_MARKER.len();
    let mut out = String::with_capacity(PBR_WGSL.len() + wgsl_eval_block.len());
    out.push_str(&PBR_WGSL[..start]);
    out.push_str(wgsl_eval_block);
    out.push_str(&PBR_WGSL[end..]);
    Ok(out)
}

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
