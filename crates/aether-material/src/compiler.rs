//! Material graph compiler emitting `aether_mg_`-prefixed WGSL validated via `naga`.

use crate::graph::{
    MatEdge, MatNode, MatNodeId, MatNodeKind, MatPin, MatPinDirection, MatPinId, MatPinType,
    MaterialGraph,
};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fmt::Write as _;

/// Compiler error reported for a specific node or the graph as a whole.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatCompileError {
    pub node: Option<MatNodeId>,
    pub message: String,
}

impl fmt::Display for MatCompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.node {
            Some(id) => write!(f, "[node {}] {}", id.0, self.message),
            None => f.write_str(&self.message),
        }
    }
}

impl std::error::Error for MatCompileError {}

/// Successfully compiled and `naga`-validated WGSL artifacts for a [`MaterialGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledMaterialGraph {
    /// Embeddable WGSL containing `aether_mg_*` helpers, `struct GraphSurface`, and
    /// `fn eval_material_graph(...) -> GraphSurface`.
    pub wgsl_eval_block: String,
    /// Full shader module wrapping `wgsl_eval_block` with a `@fragment` validation entry point.
    pub standalone_wgsl: String,
    /// Deterministic FNV-1a 64-bit hash of `wgsl_eval_block` for shader cache keys.
    pub content_hash: u64,
}

const WGSL_HELPERS: &str = r#"fn aether_mg_hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
    return fract((p3.x + p3.y) * p3.z);
}

fn aether_mg_hash22(p: vec2<f32>) -> vec2<f32> {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
    return fract((p3.xx + p3.yz) * p3.zy);
}

fn aether_mg_value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let a = aether_mg_hash21(i);
    let b = aether_mg_hash21(i + vec2<f32>(1.0, 0.0));
    let c = aether_mg_hash21(i + vec2<f32>(0.0, 1.0));
    let d = aether_mg_hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn aether_mg_noise2d(uv: vec2<f32>, scale: f32) -> f32 {
    let p = uv * max(scale, 0.001);
    let n0 = aether_mg_value_noise(p);
    let n1 = aether_mg_value_noise(p * 2.03 + vec2<f32>(17.1, 31.7));
    let n2 = aether_mg_value_noise(p * 4.07 + vec2<f32>(43.3, 11.9));
    return n0 * 0.5714 + n1 * 0.2857 + n2 * 0.1429;
}

fn aether_mg_voronoi2d(uv: vec2<f32>, scale: f32) -> f32 {
    let p = uv * max(scale, 0.001);
    let cell = floor(p);
    let frac_p = fract(p);
    var min_dist = 8.0;
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let neighbor = vec2<f32>(f32(ox), f32(oy));
            let point = neighbor + aether_mg_hash22(cell + neighbor);
            let diff = point - frac_p;
            let dist = length(diff);
            min_dist = min(min_dist, dist);
        }
    }
    return clamp(min_dist, 0.0, 1.0);
}

fn aether_mg_checkerboard(uv: vec2<f32>, scale: f32) -> f32 {
    let s = max(scale, 0.001);
    let cell = floor(uv * s);
    return abs(fract((cell.x + cell.y) * 0.5) * 2.0);
}

fn aether_mg_safe_normalize(v: vec3<f32>) -> vec3<f32> {
    let len = length(v);
    return select(vec3<f32>(0.0, 1.0, 0.0), v / max(len, 1e-6), len > 1e-6);
}

fn aether_mg_fresnel(n: vec3<f32>, v: vec3<f32>, power: f32) -> f32 {
    let nn = aether_mg_safe_normalize(n);
    let nv = aether_mg_safe_normalize(v);
    let ndotv = clamp(dot(nn, nv), 0.0, 1.0);
    return pow(clamp(1.0 - ndotv, 0.0, 1.0), max(power, 0.01));
}

fn aether_mg_safe_div(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let eps = select(vec3<f32>(-1e-6), vec3<f32>(1e-6), b >= vec3<f32>(0.0));
    let safe_b = select(b, eps, abs(b) < vec3<f32>(1e-6));
    return a / safe_b;
}

fn aether_mg_safe_pow(base: f32, exp: f32) -> f32 {
    return pow(max(base, 0.0001), exp);
}

fn aether_mg_clamp(value: f32, lo: f32, hi: f32) -> f32 {
    return clamp(value, min(lo, hi), max(lo, hi));
}

fn aether_mg_smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let diff = edge1 - edge0;
    let denom = select(diff, select(-1e-5, 1e-5, diff >= 0.0), abs(diff) < 1e-5);
    let t = clamp((x - edge0) / denom, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

struct GraphSurface {
    base_color: vec3<f32>,
    metallic: f32,
    roughness: f32,
    emissive: vec3<f32>,
    alpha: f32,
};
"#;

/// Compiles a [`MaterialGraph`] into embeddable and standalone WGSL and validates it with `naga`.
pub fn compile_material_graph(
    graph: &MaterialGraph,
) -> Result<CompiledMaterialGraph, Vec<MatCompileError>> {
    let mut errors = Vec::new();

    // 1. Validate exactly one PbrOutput node.
    let output_nodes: Vec<&MatNode> = graph
        .nodes
        .iter()
        .filter(|n| matches!(n.kind, MatNodeKind::PbrOutput))
        .collect();

    if output_nodes.is_empty() {
        errors.push(MatCompileError {
            node: None,
            message: "material graph must contain exactly one PbrOutput node (found 0)".to_string(),
        });
    } else if output_nodes.len() > 1 {
        for extra in &output_nodes[1..] {
            errors.push(MatCompileError {
                node: Some(extra.id),
                message: format!(
                    "duplicate PbrOutput node (expected exactly 1, found {})",
                    output_nodes.len()
                ),
            });
        }
    }

    // 2. Index nodes deterministically and validate all edges.
    let mut node_map: HashMap<MatNodeId, &MatNode> = HashMap::with_capacity(graph.nodes.len());
    for node in &graph.nodes {
        if node_map.insert(node.id, node).is_some() {
            errors.push(MatCompileError {
                node: Some(node.id),
                message: format!("duplicate node id {}", node.id.0),
            });
        }
    }

    let mut incoming: HashMap<MatPinId, &MatEdge> = HashMap::with_capacity(graph.edges.len());
    // Outgoing dependencies: consumer node -> producer nodes.
    let mut deps_map: HashMap<MatNodeId, Vec<MatNodeId>> = HashMap::new();

    for edge in &graph.edges {
        let Some(src_node) = node_map.get(&edge.from_node).copied() else {
            errors.push(MatCompileError {
                node: Some(edge.from_node),
                message: format!("edge {} references missing source node {}", edge.id.0, edge.from_node.0),
            });
            continue;
        };
        let Some(dst_node) = node_map.get(&edge.to_node).copied() else {
            errors.push(MatCompileError {
                node: Some(edge.to_node),
                message: format!("edge {} references missing target node {}", edge.id.0, edge.to_node.0),
            });
            continue;
        };

        let Some(src_pin) = find_node_pin(src_node, edge.from_pin) else {
            errors.push(MatCompileError {
                node: Some(src_node.id),
                message: format!("edge {} references missing source pin {}", edge.id.0, edge.from_pin.0),
            });
            continue;
        };
        let Some(dst_pin) = find_node_pin(dst_node, edge.to_pin) else {
            errors.push(MatCompileError {
                node: Some(dst_node.id),
                message: format!("edge {} references missing target pin {}", edge.id.0, edge.to_pin.0),
            });
            continue;
        };

        if src_pin.direction != MatPinDirection::Output
            || dst_pin.direction != MatPinDirection::Input
        {
            errors.push(MatCompileError {
                node: Some(dst_node.id),
                message: format!("edge {} must connect an Output pin to an Input pin", edge.id.0),
            });
            continue;
        }
        if !src_pin.pin_type.is_compatible_with(dst_pin.pin_type) {
            errors.push(MatCompileError {
                node: Some(dst_node.id),
                message: format!(
                    "edge {} has incompatible pin types ({} -> {})",
                    edge.id.0, src_pin.pin_type, dst_pin.pin_type
                ),
            });
            continue;
        }

        incoming.insert(edge.to_pin, edge);
        deps_map.entry(edge.to_node).or_default().push(edge.from_node);
    }

    // Sort dependency lists deterministically by node ID.
    for deps in deps_map.values_mut() {
        deps.sort_unstable();
        deps.dedup();
    }

    // 3. 3-color DFS across ALL nodes to detect cycles even in disconnected subgraphs.
    let mut sorted_ids: Vec<MatNodeId> = node_map.keys().copied().collect();
    sorted_ids.sort_unstable();

    let mut color: HashMap<MatNodeId, u8> = HashMap::with_capacity(sorted_ids.len());
    let mut reported_cycle_nodes: HashSet<MatNodeId> = HashSet::new();
    for id in sorted_ids {
        if color.get(&id).copied().unwrap_or(0) == 0 {
            detect_cycles_dfs(
                id,
                &node_map,
                &deps_map,
                &mut color,
                &mut reported_cycle_nodes,
                &mut errors,
            );
        }
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    let output_node = output_nodes[0];

    // 4. Collect reachable nodes from PbrOutput in topological (dependency-first) order.
    let mut visited: HashSet<MatNodeId> = HashSet::new();
    let mut topo_order: Vec<MatNodeId> = Vec::new();
    collect_topo_order(output_node.id, &deps_map, &mut visited, &mut topo_order);

    // 5. Emit WGSL eval block.
    let mut wgsl_eval_block = String::with_capacity(2048);
    wgsl_eval_block.push_str(WGSL_HELPERS);
    wgsl_eval_block.push('\n');
    wgsl_eval_block.push_str(
        "fn eval_material_graph(\n\
             \x20   uv: vec2<f32>,\n\
             \x20   world_pos: vec3<f32>,\n\
             \x20   world_normal: vec3<f32>,\n\
             \x20   view_dir: vec3<f32>,\n\
             \x20   time: f32,\n\
             \x20   tex_color: vec4<f32>,\n\
         ) -> GraphSurface {\n",
    );

    let mut emitted_pins: HashMap<MatPinId, (String, MatPinType)> = HashMap::new();

    for node_id in &topo_order {
        let node = node_map[node_id];
        if matches!(node.kind, MatNodeKind::PbrOutput) {
            continue;
        }
        let bindings = {
            let ctx = EmitCtx {
                incoming: &incoming,
                emitted_pins: &emitted_pins,
            };
            emit_node(node, &ctx, &mut wgsl_eval_block)
        };
        for (pin_id, var_name, pin_type) in bindings {
            emitted_pins.insert(pin_id, (var_name, pin_type));
        }
    }

    let out_ctx = EmitCtx {
        incoming: &incoming,
        emitted_pins: &emitted_pins,
    };

    let base_color = out_ctx.input_expr(output_node, "BaseColor", MatPinType::Vec3, "vec3<f32>(0.8)");
    let metallic = out_ctx.input_expr(output_node, "Metallic", MatPinType::Float, "0.0");
    let roughness = out_ctx.input_expr(output_node, "Roughness", MatPinType::Float, "0.5");
    let emissive = out_ctx.input_expr(output_node, "Emissive", MatPinType::Vec3, "vec3<f32>(0.0)");
    let alpha = out_ctx.input_expr(output_node, "Alpha", MatPinType::Float, "1.0");

    let _ = writeln!(wgsl_eval_block, "    var surface: GraphSurface;");
    let _ = writeln!(
        wgsl_eval_block,
        "    surface.base_color = max({base_color}, vec3<f32>(0.0));"
    );
    let _ = writeln!(
        wgsl_eval_block,
        "    surface.metallic = clamp({metallic}, 0.0, 1.0);"
    );
    let _ = writeln!(
        wgsl_eval_block,
        "    surface.roughness = clamp({roughness}, 0.045, 1.0);"
    );
    let _ = writeln!(
        wgsl_eval_block,
        "    surface.emissive = max({emissive}, vec3<f32>(0.0));"
    );
    let _ = writeln!(
        wgsl_eval_block,
        "    surface.alpha = clamp({alpha}, 0.0, 1.0);"
    );
    wgsl_eval_block.push_str("    return surface;\n}\n");

    // 6. Wrap in standalone shader module for naga validation.
    let standalone_wgsl = format!(
        "{wgsl_eval_block}\n\
         @fragment\n\
         fn fs_material_main(\n\
             \x20   @location(0) uv: vec2<f32>,\n\
             \x20   @location(1) world_pos: vec3<f32>,\n\
             \x20   @location(2) world_normal: vec3<f32>,\n\
             \x20   @location(3) view_dir: vec3<f32>,\n\
         ) -> @location(0) vec4<f32> {{\n\
             \x20   let surf = eval_material_graph(\n\
                 \x20       uv,\n\
                 \x20       world_pos,\n\
                 \x20       world_normal,\n\
                 \x20       view_dir,\n\
                 \x20       0.0,\n\
                 \x20       vec4<f32>(1.0, 1.0, 1.0, 1.0),\n\
             \x20   );\n\
             \x20   let lit = surf.base_color * (1.0 - surf.metallic * 0.35)\n\
                 \x20       + surf.emissive\n\
                 \x20       + vec3<f32>(surf.roughness * 0.0);\n\
             \x20   return vec4<f32>(lit, surf.alpha);\n\
         }}\n"
    );

    // 7. Validate generated WGSL with naga.
    let module = naga::front::wgsl::parse_str(&standalone_wgsl).map_err(|e| {
        vec![MatCompileError {
            node: None,
            message: format!("WGSL parse error:\n{}", e.emit_to_string(&standalone_wgsl)),
        }]
    })?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator.validate(&module).map_err(|e| {
        vec![MatCompileError {
            node: None,
            message: format!(
                "WGSL validation error:\n{}",
                e.emit_to_string(&standalone_wgsl)
            ),
        }]
    })?;

    let content_hash = fnv1a_64(wgsl_eval_block.as_bytes());
    Ok(CompiledMaterialGraph {
        wgsl_eval_block,
        standalone_wgsl,
        content_hash,
    })
}

fn find_node_pin(node: &MatNode, pin_id: MatPinId) -> Option<&MatPin> {
    node.inputs
        .iter()
        .chain(node.outputs.iter())
        .find(|p| p.id == pin_id)
}

fn detect_cycles_dfs(
    node_id: MatNodeId,
    node_map: &HashMap<MatNodeId, &MatNode>,
    deps_map: &HashMap<MatNodeId, Vec<MatNodeId>>,
    color: &mut HashMap<MatNodeId, u8>,
    reported: &mut HashSet<MatNodeId>,
    errors: &mut Vec<MatCompileError>,
) {
    color.insert(node_id, 1);
    if let Some(deps) = deps_map.get(&node_id) {
        for &dep in deps {
            match color.get(&dep).copied().unwrap_or(0) {
                1 => {
                    if reported.insert(node_id) {
                        let title = node_map
                            .get(&node_id)
                            .map(|n| n.kind.title())
                            .unwrap_or("Unknown");
                        errors.push(MatCompileError {
                            node: Some(node_id),
                            message: format!(
                                "cycle detected involving node {} ({title}) -> node {}",
                                node_id.0, dep.0
                            ),
                        });
                    }
                }
                0 => detect_cycles_dfs(dep, node_map, deps_map, color, reported, errors),
                _ => {}
            }
        }
    }
    color.insert(node_id, 2);
}

fn collect_topo_order(
    node_id: MatNodeId,
    deps_map: &HashMap<MatNodeId, Vec<MatNodeId>>,
    visited: &mut HashSet<MatNodeId>,
    order: &mut Vec<MatNodeId>,
) {
    if !visited.insert(node_id) {
        return;
    }
    if let Some(deps) = deps_map.get(&node_id) {
        for &dep in deps {
            collect_topo_order(dep, deps_map, visited, order);
        }
    }
    order.push(node_id);
}

struct EmitCtx<'a> {
    incoming: &'a HashMap<MatPinId, &'a MatEdge>,
    emitted_pins: &'a HashMap<MatPinId, (String, MatPinType)>,
}

impl<'a> EmitCtx<'a> {
    fn input_expr(
        &self,
        node: &MatNode,
        pin_name: &str,
        expected: MatPinType,
        default_expr: &str,
    ) -> String {
        let Some(pin) = node.input_pin(pin_name) else {
            return default_expr.to_string();
        };
        let Some(edge) = self.incoming.get(&pin.id) else {
            return default_expr.to_string();
        };
        let Some((var_name, from_type)) = self.emitted_pins.get(&edge.from_pin) else {
            return default_expr.to_string();
        };
        coerce_expr(var_name, *from_type, expected)
    }
}

fn coerce_expr(expr: &str, from: MatPinType, to: MatPinType) -> String {
    if from == to {
        return expr.to_string();
    }
    match (from, to) {
        (MatPinType::Float, MatPinType::Vec2) => format!("vec2<f32>({expr})"),
        (MatPinType::Float, MatPinType::Vec3) => format!("vec3<f32>({expr})"),
        (MatPinType::Float, MatPinType::Vec4) => format!("vec4<f32>({expr})"),
        (MatPinType::Vec2 | MatPinType::Vec3 | MatPinType::Vec4, MatPinType::Float) => {
            format!("({expr}).x")
        }
        (MatPinType::Vec2, MatPinType::Vec3) => format!("vec3<f32>({expr}, 0.0)"),
        (MatPinType::Vec2, MatPinType::Vec4) => format!("vec4<f32>({expr}, 0.0, 1.0)"),
        (MatPinType::Vec3, MatPinType::Vec2) => format!("({expr}).xy"),
        (MatPinType::Vec3, MatPinType::Vec4) => format!("vec4<f32>({expr}, 1.0)"),
        (MatPinType::Vec4, MatPinType::Vec2) => format!("({expr}).xy"),
        (MatPinType::Vec4, MatPinType::Vec3) => format!("({expr}).xyz"),
        _ => expr.to_string(),
    }
}

fn var_name(node_id: MatNodeId, pin_name: &str) -> String {
    format!("n{}_{}", node_id.0, pin_name.to_ascii_lowercase())
}

fn bind_out(
    out: &mut String,
    bindings: &mut Vec<(MatPinId, String, MatPinType)>,
    node: &MatNode,
    pin_name: &str,
    expr: String,
) {
    if let Some(pin) = node.output_pin(pin_name) {
        let name = var_name(node.id, pin_name);
        let _ = writeln!(out, "    let {name} = {expr};");
        bindings.push((pin.id, name, pin.pin_type));
    }
}

fn emit_node(
    node: &MatNode,
    ctx: &EmitCtx<'_>,
    out: &mut String,
) -> Vec<(MatPinId, String, MatPinType)> {
    let mut b = Vec::new();
    match &node.kind {
        MatNodeKind::PbrOutput => {}
        MatNodeKind::Time => bind_out(out, &mut b, node, "Time", "time".to_string()),
        MatNodeKind::Uv => bind_out(out, &mut b, node, "Uv", "uv".to_string()),
        MatNodeKind::WorldPos => bind_out(out, &mut b, node, "Position", "world_pos".to_string()),
        MatNodeKind::WorldNormal => {
            bind_out(out, &mut b, node, "Normal", "world_normal".to_string())
        }
        MatNodeKind::ViewDir => bind_out(out, &mut b, node, "Dir", "view_dir".to_string()),
        MatNodeKind::Fresnel { power } => {
            let n = ctx.input_expr(node, "Normal", MatPinType::Vec3, "world_normal");
            let v = ctx.input_expr(node, "ViewDir", MatPinType::Vec3, "view_dir");
            let p_def = fmt_f32(*power);
            let p = ctx.input_expr(node, "Power", MatPinType::Float, &p_def);
            bind_out(
                out,
                &mut b,
                node,
                "Factor",
                format!("aether_mg_fresnel({n}, {v}, {p})"),
            );
        }
        MatNodeKind::AlbedoTexture => {
            let col = var_name(node.id, "Color");
            let _ = writeln!(out, "    let {col} = tex_color;");
            if let Some(pin) = node.output_pin("Color") {
                b.push((pin.id, col.clone(), pin.pin_type));
            }
            bind_out(out, &mut b, node, "Rgb", format!("{col}.rgb"));
            bind_out(out, &mut b, node, "Alpha", format!("{col}.a"));
        }
        MatNodeKind::ConstFloat(val) => {
            bind_out(out, &mut b, node, "Value", fmt_f32(*val));
        }
        MatNodeKind::ConstVec2(v) => {
            bind_out(
                out,
                &mut b,
                node,
                "Value",
                format!("vec2<f32>({}, {})", fmt_f32(v.x), fmt_f32(v.y)),
            );
        }
        MatNodeKind::ConstVec3(v) => {
            bind_out(
                out,
                &mut b,
                node,
                "Value",
                format!(
                    "vec3<f32>({}, {}, {})",
                    fmt_f32(v.x),
                    fmt_f32(v.y),
                    fmt_f32(v.z)
                ),
            );
        }
        MatNodeKind::ConstColor(c) => {
            let col = var_name(node.id, "Color");
            let _ = writeln!(
                out,
                "    let {col} = vec4<f32>({}, {}, {}, {});",
                fmt_f32(c[0]),
                fmt_f32(c[1]),
                fmt_f32(c[2]),
                fmt_f32(c[3])
            );
            if let Some(pin) = node.output_pin("Color") {
                b.push((pin.id, col.clone(), pin.pin_type));
            }
            bind_out(out, &mut b, node, "Rgb", format!("{col}.rgb"));
            bind_out(out, &mut b, node, "Alpha", format!("{col}.a"));
        }
        MatNodeKind::Checkerboard { scale } => {
            let u = ctx.input_expr(node, "Uv", MatPinType::Vec2, "uv");
            let s_def = fmt_f32(*scale);
            let s = ctx.input_expr(node, "Scale", MatPinType::Float, &s_def);
            bind_out(
                out,
                &mut b,
                node,
                "Mask",
                format!("aether_mg_checkerboard({u}, {s})"),
            );
        }
        MatNodeKind::Noise2D { scale } => {
            let u = ctx.input_expr(node, "Uv", MatPinType::Vec2, "uv");
            let s_def = fmt_f32(*scale);
            let s = ctx.input_expr(node, "Scale", MatPinType::Float, &s_def);
            bind_out(
                out,
                &mut b,
                node,
                "Value",
                format!("aether_mg_noise2d({u}, {s})"),
            );
        }
        MatNodeKind::Voronoi2D { scale } => {
            let u = ctx.input_expr(node, "Uv", MatPinType::Vec2, "uv");
            let s_def = fmt_f32(*scale);
            let s = ctx.input_expr(node, "Scale", MatPinType::Float, &s_def);
            bind_out(
                out,
                &mut b,
                node,
                "Distance",
                format!("aether_mg_voronoi2d({u}, {s})"),
            );
        }
        MatNodeKind::GradientLinear => {
            let u = ctx.input_expr(node, "Uv", MatPinType::Vec2, "uv");
            let uv_tmp = format!("n{}_grad_uv", node.id.0);
            let _ = writeln!(out, "    let {uv_tmp} = {u};");
            bind_out(out, &mut b, node, "X", format!("{uv_tmp}.x"));
            bind_out(out, &mut b, node, "Y", format!("{uv_tmp}.y"));
        }
        MatNodeKind::UvTile { scale } => {
            let u = ctx.input_expr(node, "Uv", MatPinType::Vec2, "uv");
            bind_out(
                out,
                &mut b,
                node,
                "Uv",
                format!("({u} * vec2<f32>({}, {}))", fmt_f32(scale.x), fmt_f32(scale.y)),
            );
        }
        MatNodeKind::UvScroll { speed } => {
            let u = ctx.input_expr(node, "Uv", MatPinType::Vec2, "uv");
            let t = ctx.input_expr(node, "Time", MatPinType::Float, "time");
            bind_out(
                out,
                &mut b,
                node,
                "Uv",
                format!(
                    "({u} + vec2<f32>({}, {}) * {t})",
                    fmt_f32(speed.x),
                    fmt_f32(speed.y)
                ),
            );
        }
        MatNodeKind::Add => {
            let a = ctx.input_expr(node, "A", MatPinType::Vec3, "vec3<f32>(0.0)");
            let bb = ctx.input_expr(node, "B", MatPinType::Vec3, "vec3<f32>(0.0)");
            bind_out(out, &mut b, node, "Out", format!("({a} + {bb})"));
        }
        MatNodeKind::Sub => {
            let a = ctx.input_expr(node, "A", MatPinType::Vec3, "vec3<f32>(0.0)");
            let bb = ctx.input_expr(node, "B", MatPinType::Vec3, "vec3<f32>(0.0)");
            bind_out(out, &mut b, node, "Out", format!("({a} - {bb})"));
        }
        MatNodeKind::Mul => {
            let a = ctx.input_expr(node, "A", MatPinType::Vec3, "vec3<f32>(1.0)");
            let bb = ctx.input_expr(node, "B", MatPinType::Vec3, "vec3<f32>(1.0)");
            bind_out(out, &mut b, node, "Out", format!("({a} * {bb})"));
        }
        MatNodeKind::Div => {
            let a = ctx.input_expr(node, "A", MatPinType::Vec3, "vec3<f32>(0.0)");
            let bb = ctx.input_expr(node, "B", MatPinType::Vec3, "vec3<f32>(1.0)");
            bind_out(
                out,
                &mut b,
                node,
                "Out",
                format!("aether_mg_safe_div({a}, {bb})"),
            );
        }
        MatNodeKind::Sin => {
            let v = ctx.input_expr(node, "Value", MatPinType::Float, "0.0");
            bind_out(out, &mut b, node, "Out", format!("sin({v})"));
        }
        MatNodeKind::Cos => {
            let v = ctx.input_expr(node, "Value", MatPinType::Float, "0.0");
            bind_out(out, &mut b, node, "Out", format!("cos({v})"));
        }
        MatNodeKind::Abs => {
            let v = ctx.input_expr(node, "Value", MatPinType::Float, "0.0");
            bind_out(out, &mut b, node, "Out", format!("abs({v})"));
        }
        MatNodeKind::Power => {
            let base = ctx.input_expr(node, "Base", MatPinType::Float, "1.0");
            let exp = ctx.input_expr(node, "Exp", MatPinType::Float, "1.0");
            bind_out(
                out,
                &mut b,
                node,
                "Out",
                format!("aether_mg_safe_pow({base}, {exp})"),
            );
        }
        MatNodeKind::Clamp => {
            let v = ctx.input_expr(node, "Value", MatPinType::Float, "0.0");
            let lo = ctx.input_expr(node, "Min", MatPinType::Float, "0.0");
            let hi = ctx.input_expr(node, "Max", MatPinType::Float, "1.0");
            bind_out(
                out,
                &mut b,
                node,
                "Out",
                format!("aether_mg_clamp({v}, {lo}, {hi})"),
            );
        }
        MatNodeKind::Lerp => {
            let a = ctx.input_expr(node, "A", MatPinType::Vec3, "vec3<f32>(0.0)");
            let bb = ctx.input_expr(node, "B", MatPinType::Vec3, "vec3<f32>(1.0)");
            let t = ctx.input_expr(node, "T", MatPinType::Float, "0.5");
            bind_out(out, &mut b, node, "Out", format!("mix({a}, {bb}, {t})"));
        }
        MatNodeKind::OneMinus => {
            let v = ctx.input_expr(node, "Value", MatPinType::Float, "0.0");
            bind_out(out, &mut b, node, "Out", format!("(1.0 - {v})"));
        }
        MatNodeKind::Smoothstep => {
            let e0 = ctx.input_expr(node, "Edge0", MatPinType::Float, "0.0");
            let e1 = ctx.input_expr(node, "Edge1", MatPinType::Float, "1.0");
            let x = ctx.input_expr(node, "X", MatPinType::Float, "0.5");
            bind_out(
                out,
                &mut b,
                node,
                "Out",
                format!("aether_mg_smoothstep({e0}, {e1}, {x})"),
            );
        }
        MatNodeKind::Dot => {
            let a = ctx.input_expr(node, "A", MatPinType::Vec3, "vec3<f32>(0.0)");
            let bb = ctx.input_expr(node, "B", MatPinType::Vec3, "vec3<f32>(0.0)");
            bind_out(out, &mut b, node, "Out", format!("dot({a}, {bb})"));
        }
        MatNodeKind::Normalize => {
            let v = ctx.input_expr(node, "Value", MatPinType::Vec3, "vec3<f32>(0.0, 1.0, 0.0)");
            bind_out(
                out,
                &mut b,
                node,
                "Out",
                format!("aether_mg_safe_normalize({v})"),
            );
        }
        MatNodeKind::SplitVec3 => {
            let v = ctx.input_expr(node, "Vector", MatPinType::Vec3, "vec3<f32>(0.0)");
            let vec_tmp = format!("n{}_split_v", node.id.0);
            let _ = writeln!(out, "    let {vec_tmp} = {v};");
            bind_out(out, &mut b, node, "X", format!("{vec_tmp}.x"));
            bind_out(out, &mut b, node, "Y", format!("{vec_tmp}.y"));
            bind_out(out, &mut b, node, "Z", format!("{vec_tmp}.z"));
        }
        MatNodeKind::CombineVec3 => {
            let x = ctx.input_expr(node, "X", MatPinType::Float, "0.0");
            let y = ctx.input_expr(node, "Y", MatPinType::Float, "0.0");
            let z = ctx.input_expr(node, "Z", MatPinType::Float, "0.0");
            bind_out(
                out,
                &mut b,
                node,
                "Vector",
                format!("vec3<f32>({x}, {y}, {z})"),
            );
        }
    }
    b
}

fn fmt_f32(value: f32) -> String {
    if !value.is_finite() {
        return "0.0".to_string();
    }
    let v = if value == 0.0 { 0.0 } else { value };
    let s = format!("{v}");
    if let Some(idx) = s.find(['e', 'E']) {
        let (mant, exp) = s.split_at(idx);
        if mant.contains('.') {
            s
        } else {
            format!("{mant}.0{exp}")
        }
    } else if s.contains('.') {
        s
    } else {
        format!("{s}.0")
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}
