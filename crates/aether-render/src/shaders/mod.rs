//! Embedded WGSL shader sources, MaterialGraph splicing, and Naga validation helpers.

use crate::error::RenderError;

/// Depth-only Cascaded Shadow Map (CSM) pass shader with GPU skinning.
pub const SHADOW_WGSL: &str = include_str!("shadow.wgsl");
/// Fullscreen physically-based Rayleigh/Ozone/Mie atmospheric sky shader.
pub const SKY_WGSL: &str = include_str!("sky.wgsl");
/// Clustered Forward+ Cook-Torrance GGX PBR shader with CSM, IBL, GPU skinning, and MaterialGraph slot.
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
/// Fullscreen SSAO + SSGI/SDFGI + Volumetric Fog + Bloom + Volume Color Grading + ACES tonemap shader.
pub const TONEMAP_WGSL: &str = include_str!("tonemap.wgsl");
/// Flat `R32Uint` entity ID picking shader with GPU skinning.
pub const PICKING_WGSL: &str = include_str!("picking.wgsl");
/// Clustered 64-light assignment compute shader (`16x9x24`, up to 16 lights per cluster).
pub const CLUSTERED_LIGHTS_WGSL: &str = include_str!("clustered_lights.wgsl");
/// Deferred PBR MRT G-Buffer geometry pass shader (20 B/sample total).
pub const GBUFFER_WGSL: &str = include_str!("gbuffer.wgsl");
/// Deferred PBR fullscreen lighting shader reading G-Buffer, CSM, IBL, and 64 clustered lights.
pub const DEFERRED_LIGHTING_WGSL: &str = include_str!("deferred_lighting.wgsl");
/// 5-mip `R32Float` Hi-Z max-depth pyramid compute shader.
pub const HIZ_BUILD_WGSL: &str = include_str!("hiz_build.wgsl");
/// GPU frustum, normal-cone, and Hi-Z occlusion culling compute shader emitting indirect draw args.
pub const GPU_CULL_WGSL: &str = include_str!("gpu_cull.wgsl");
/// Virtualized meshlet cluster shader supporting Forward+ PBR, Deferred G-Buffer, and cluster debug view.
pub const MESHLET_WGSL: &str = include_str!("meshlet.wgsl");
/// Half-res SSGI + analytical SDFGI indirect bounce illumination shader.
pub const SSGI_SDFGI_WGSL: &str = include_str!("ssgi_sdfgi.wgsl");
/// Half-res 24-step CSM volumetric fog raymarch shader with god-rays and local light scattering.
pub const VOLUMETRIC_FOG_WGSL: &str = include_str!("volumetric_fog.wgsl");
/// Aether FX GPU compute particle simulation shader.
pub const PARTICLES_SIM_WGSL: &str = include_str!("particles_sim.wgsl");
/// Aether FX camera-facing soft radial HDR billboard particle render shader.
pub const PARTICLES_RENDER_WGSL: &str = include_str!("particles_render.wgsl");
/// Hardware-instanced procedural foliage PBR/G-Buffer/CSM and NavMesh debug overlay shader.
pub const FOLIAGE_WGSL: &str = include_str!("foliage.wgsl");
/// Post-tonemap screen-space Retained UI rounded-rect SDF and bitmap-font overlay shader.
pub const UI_WGSL: &str = include_str!("ui.wgsl");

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
    ("clustered_lights.wgsl", CLUSTERED_LIGHTS_WGSL),
    ("gbuffer.wgsl", GBUFFER_WGSL),
    ("deferred_lighting.wgsl", DEFERRED_LIGHTING_WGSL),
    ("hiz_build.wgsl", HIZ_BUILD_WGSL),
    ("gpu_cull.wgsl", GPU_CULL_WGSL),
    ("meshlet.wgsl", MESHLET_WGSL),
    ("ssgi_sdfgi.wgsl", SSGI_SDFGI_WGSL),
    ("volumetric_fog.wgsl", VOLUMETRIC_FOG_WGSL),
    ("particles_sim.wgsl", PARTICLES_SIM_WGSL),
    ("particles_render.wgsl", PARTICLES_RENDER_WGSL),
    ("foliage.wgsl", FOLIAGE_WGSL),
    ("ui.wgsl", UI_WGSL),
];

/// Splices a compiled `aether-material` WGSL evaluation block into [`PBR_WGSL`].
///
/// The spliced shader inherits full CSM shadows, cubemap IBL, GPU skeletal skinning,
/// clustered 64-light GGX BRDF, and editor shading modes automatically.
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

/// Parses and validates a WGSL shader string using `naga` with empty capabilities (strict WebGPU core).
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

/// Output metrics produced by [`validate_wgsl_cross_backend`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderPortabilityReport {
    pub name: String,
    pub spirv_words: usize,
    pub hlsl_bytes: usize,
    pub msl_bytes: usize,
}

/// Parses, validates (WebGPU core capabilities), and compiles a WGSL shader to
/// SPIR-V (Vulkan), HLSL (DirectX 12), and MSL (Metal) to catch driver/backend portability issues.
pub fn validate_wgsl_cross_backend(
    name: &str,
    source: &str,
) -> Result<ShaderPortabilityReport, RenderError> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| RenderError::ShaderParse {
        name: name.to_string(),
        message: e.emit_to_string(source),
    })?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    let info = validator
        .validate(&module)
        .map_err(|e| RenderError::ShaderValidation {
            name: name.to_string(),
            message: e.emit_to_string(source),
        })?;

    let spv_opts = naga::back::spv::Options::default();
    let spirv_words = naga::back::spv::write_vec(&module, &info, &spv_opts, None)
        .map_err(|e| RenderError::ShaderValidation {
            name: name.to_string(),
            message: format!("SPIR-V backend failed: {e}"),
        })?
        .len();

    let mut hlsl_buf = String::new();
    let hlsl_opts = naga::back::hlsl::Options::default();
    let hlsl_pipe_opts = naga::back::hlsl::PipelineOptions::default();
    let mut hlsl_writer =
        naga::back::hlsl::Writer::new(&mut hlsl_buf, &hlsl_opts, &hlsl_pipe_opts);
    hlsl_writer
        .write(&module, &info, None)
        .map_err(|e| RenderError::ShaderValidation {
            name: name.to_string(),
            message: format!("HLSL backend failed: {e}"),
        })?;
    let hlsl_bytes = hlsl_buf.len();

    let msl_opts = naga::back::msl::Options {
        lang_version: (2, 1),
        ..Default::default()
    };
    let msl_pipe_opts = naga::back::msl::PipelineOptions::default();
    let (msl_src, _) = naga::back::msl::write_string(&module, &info, &msl_opts, &msl_pipe_opts)
        .map_err(|e| RenderError::ShaderValidation {
            name: name.to_string(),
            message: format!("MSL backend failed: {e}"),
        })?;
    let msl_bytes = msl_src.len();

    Ok(ShaderPortabilityReport {
        name: name.to_string(),
        spirv_words,
        hlsl_bytes,
        msl_bytes,
    })
}
