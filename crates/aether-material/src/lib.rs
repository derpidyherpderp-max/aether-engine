//! Aether Engine PBR Material / Shader Graph crate compiling node graphs to naga-validated WGSL.

pub mod compiler;
pub mod graph;

pub use compiler::{compile_material_graph, CompiledMaterialGraph, MatCompileError};
pub use graph::{
    MatEdge, MatEdgeId, MatNode, MatNodeId, MatNodeKind, MatPin, MatPinDirection, MatPinId,
    MatPinType, MaterialError, MaterialGraph,
};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Vec2, Vec3};

    fn assert_valid_empty_caps(wgsl: &str) {
        let module = naga::front::wgsl::parse_str(wgsl)
            .unwrap_or_else(|e| panic!("WGSL parse failed:\n{}", e.emit_to_string(wgsl)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("WGSL validate failed:\n{}", e.emit_to_string(wgsl)));
    }

    #[test]
    fn presets_compile_and_validate() {
        let presets = [
            MaterialGraph::preset_plasma_energy(),
            MaterialGraph::preset_iridescent_metal(),
            MaterialGraph::preset_procedural_checker(),
        ];

        let mut hashes = Vec::new();
        for preset in &presets {
            let compiled = compile_material_graph(preset)
                .unwrap_or_else(|e| panic!("preset '{}' failed: {e:?}", preset.name));
            assert!(compiled.wgsl_eval_block.contains("struct GraphSurface"));
            assert!(compiled.wgsl_eval_block.contains("fn eval_material_graph("));
            assert!(compiled.wgsl_eval_block.contains("aether_mg_"));
            assert_valid_empty_caps(&compiled.standalone_wgsl);
            assert_ne!(compiled.content_hash, 0);
            hashes.push(compiled.content_hash);

            // Recompiling yields identical deterministic output and hash.
            let compiled2 = compile_material_graph(preset).unwrap();
            assert_eq!(compiled, compiled2);
        }

        // All 3 presets must produce distinct WGSL hashes.
        assert_ne!(hashes[0], hashes[1]);
        assert_ne!(hashes[1], hashes[2]);
        assert_ne!(hashes[0], hashes[2]);
    }

    #[test]
    fn missing_and_duplicate_pbr_output_rejected() {
        let mut empty = MaterialGraph::new("Empty");
        empty.add_node(MatNodeKind::ConstFloat(1.0), [0.0, 0.0]);
        let errs = compile_material_graph(&empty).expect_err("expected missing PbrOutput error");
        assert!(errs.iter().any(|e| e.message.contains("found 0")));

        let mut dup = MaterialGraph::new("Dup");
        let _o1 = dup.add_node(MatNodeKind::PbrOutput, [0.0, 0.0]);
        let o2 = dup.add_node(MatNodeKind::PbrOutput, [300.0, 0.0]);
        let errs = compile_material_graph(&dup).expect_err("expected duplicate PbrOutput error");
        assert!(errs
            .iter()
            .any(|e| e.node == Some(o2) && e.message.contains("duplicate")));
    }

    #[test]
    fn cycle_detection_catches_direct_and_indirect_cycles() {
        let mut g = MaterialGraph::new("Cycle");
        let out = g.add_node(MatNodeKind::PbrOutput, [600.0, 0.0]);
        let add = g.add_node(MatNodeKind::Add, [200.0, 0.0]);
        let sin = g.add_node(MatNodeKind::Sin, [400.0, 0.0]);

        let add_out = g.find_node(add).unwrap().output_pin("Out").unwrap().id;
        let add_a = g.find_node(add).unwrap().input_pin("A").unwrap().id;
        let sin_in = g.find_node(sin).unwrap().input_pin("Value").unwrap().id;
        let sin_out = g.find_node(sin).unwrap().output_pin("Out").unwrap().id;
        let out_rough = g.find_node(out).unwrap().input_pin("Roughness").unwrap().id;

        g.connect(add, add_out, sin, sin_in).unwrap();
        g.connect(sin, sin_out, add, add_a).unwrap();
        g.connect(sin, sin_out, out, out_rough).unwrap();

        let errs = compile_material_graph(&g).expect_err("expected cycle error");
        assert!(errs.iter().any(|e| e.message.contains("cycle")));

        // Self-loop on a disconnected node must also be rejected.
        let mut g2 = MaterialGraph::new("SelfLoop");
        g2.add_node(MatNodeKind::PbrOutput, [300.0, 0.0]);
        let abs = g2.add_node(MatNodeKind::Abs, [0.0, 0.0]);
        let abs_in = g2.find_node(abs).unwrap().input_pin("Value").unwrap().id;
        let abs_out = g2.find_node(abs).unwrap().output_pin("Out").unwrap().id;
        g2.connect(abs, abs_out, abs, abs_in).unwrap();

        let errs2 = compile_material_graph(&g2).expect_err("expected self-loop cycle error");
        assert!(errs2.iter().any(|e| e.node == Some(abs) && e.message.contains("cycle")));
    }

    #[test]
    fn numeric_promotions_and_connection_validation() {
        assert!(MatPinType::Float.is_compatible_with(MatPinType::Vec2));
        assert!(MatPinType::Float.is_compatible_with(MatPinType::Vec3));
        assert!(MatPinType::Float.is_compatible_with(MatPinType::Vec4));
        assert!(MatPinType::Vec4.is_compatible_with(MatPinType::Float));
        assert!(MatPinType::Vec2.is_compatible_with(MatPinType::Vec4));
        assert!(MatPinType::Texture2D.is_compatible_with(MatPinType::Texture2D));
        assert!(!MatPinType::Texture2D.is_compatible_with(MatPinType::Float));
        assert!(!MatPinType::Texture2D.is_compatible_with(MatPinType::Vec4));
        assert!(!MatPinType::Vec3.is_compatible_with(MatPinType::Texture2D));

        let mut g = MaterialGraph::new("Promotions");
        let out = g.add_node(MatNodeKind::PbrOutput, [400.0, 0.0]);
        let f = g.add_node(MatNodeKind::ConstFloat(0.6), [0.0, -100.0]);
        let v2 = g.add_node(MatNodeKind::ConstVec2(Vec2::new(0.2, 0.8)), [0.0, 0.0]);
        let v3 = g.add_node(MatNodeKind::ConstVec3(Vec3::new(0.3, 0.6, 0.9)), [0.0, 100.0]);
        let col = g.add_node(MatNodeKind::ConstColor([0.9, 0.4, 0.2, 0.7]), [0.0, 200.0]);

        let f_out = g.find_node(f).unwrap().output_pin("Value").unwrap().id;
        let v2_out = g.find_node(v2).unwrap().output_pin("Value").unwrap().id;
        let v3_out = g.find_node(v3).unwrap().output_pin("Value").unwrap().id;
        let col_out = g.find_node(col).unwrap().output_pin("Color").unwrap().id;

        let base_in = g.find_node(out).unwrap().input_pin("BaseColor").unwrap().id;
        let metal_in = g.find_node(out).unwrap().input_pin("Metallic").unwrap().id;
        let rough_in = g.find_node(out).unwrap().input_pin("Roughness").unwrap().id;
        let em_in = g.find_node(out).unwrap().input_pin("Emissive").unwrap().id;
        let alpha_in = g.find_node(out).unwrap().input_pin("Alpha").unwrap().id;

        // Float -> Vec3, Vec4 -> Vec3, Vec3 -> Float, Vec2 -> Float, Vec4 -> Float
        g.connect(f, f_out, out, base_in).unwrap();
        g.connect(col, col_out, out, em_in).unwrap();
        g.connect(v3, v3_out, out, metal_in).unwrap();
        g.connect(v2, v2_out, out, rough_in).unwrap();
        g.connect(col, col_out, out, alpha_in).unwrap();

        // Replacing an incoming edge replaces cleanly instead of duplicating.
        let before_edges = g.edges.len();
        g.connect(v2, v2_out, out, base_in).unwrap();
        assert_eq!(g.edges.len(), before_edges);

        // Same-direction and reversed connections rejected.
        assert!(matches!(
            g.connect(f, f_out, v2, v2_out),
            Err(MaterialError::SameDirection(MatPinDirection::Output))
        ));
        assert!(matches!(
            g.connect(out, base_in, out, metal_in),
            Err(MaterialError::SameDirection(MatPinDirection::Input))
        ));
        assert!(matches!(
            g.connect(out, base_in, f, f_out),
            Err(MaterialError::ReversedDirection)
        ));
        // Dangling node/pin refs rejected.
        assert!(matches!(
            g.connect(MatNodeId(999), f_out, out, base_in),
            Err(MaterialError::MissingNode(_))
        ));
        assert!(matches!(
            g.connect(f, MatPinId(999), out, base_in),
            Err(MaterialError::MissingPin(_, _))
        ));

        // Directly verify connect() rejects Texture2D <-> numeric mismatches.
        let tex_node_id = MatNodeId(10_000);
        let tex_pin_id = MatPinId(10_001);
        g.nodes.push(MatNode {
            id: tex_node_id,
            kind: MatNodeKind::AlbedoTexture,
            position: [0.0, 300.0],
            inputs: vec![MatPin {
                id: tex_pin_id,
                name: "Tex".to_string(),
                pin_type: MatPinType::Texture2D,
                direction: MatPinDirection::Input,
            }],
            outputs: Vec::new(),
        });
        assert!(matches!(
            g.connect(f, f_out, tex_node_id, tex_pin_id),
            Err(MaterialError::IncompatibleTypes {
                from: MatPinType::Float,
                to: MatPinType::Texture2D,
            })
        ));
        g.remove_node(tex_node_id);

        let compiled = compile_material_graph(&g).unwrap();
        assert_valid_empty_caps(&compiled.standalone_wgsl);
    }

    #[test]
    fn ron_round_trip_and_next_id_resync() {
        let original = MaterialGraph::preset_plasma_energy();
        let ron_text = original.to_ron_string().unwrap();
        let mut restored = MaterialGraph::from_ron_string(&ron_text).unwrap();

        assert_eq!(original, restored);

        let existing_node_ids: std::collections::HashSet<_> =
            restored.nodes.iter().map(|n| n.id).collect();
        let existing_pin_ids: std::collections::HashSet<_> = restored
            .nodes
            .iter()
            .flat_map(|n| n.inputs.iter().chain(n.outputs.iter()))
            .map(|p| p.id)
            .collect();
        let existing_edge_ids: std::collections::HashSet<_> =
            restored.edges.iter().map(|e| e.id).collect();

        // Adding a node and edge after RON load must allocate fresh, non-colliding IDs.
        let new_node = restored.add_node(MatNodeKind::ConstFloat(0.42), [0.0, 0.0]);
        assert!(!existing_node_ids.contains(&new_node));
        let new_pin = restored.find_node(new_node).unwrap().output_pin("Value").unwrap().id;
        assert!(!existing_pin_ids.contains(&new_pin));

        let out_id = restored
            .nodes
            .iter()
            .find(|n| matches!(n.kind, MatNodeKind::PbrOutput))
            .unwrap()
            .id;
        let alpha_in = restored.find_node(out_id).unwrap().input_pin("Alpha").unwrap().id;
        let new_edge = restored.connect(new_node, new_pin, out_id, alpha_in).unwrap();
        assert!(!existing_edge_ids.contains(&new_edge));

        // File save/load round-trip.
        let path = std::env::temp_dir().join("aether_material_roundtrip_test.ron");
        restored.save_ron(&path).unwrap();
        let from_file = MaterialGraph::load_ron(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(restored, from_file);
        assert!(compile_material_graph(&from_file).is_ok());
    }

    #[test]
    fn every_node_kind_in_catalog_compiles_cleanly() {
        let mut g = MaterialGraph::new("All Nodes");
        let out = g.add_node(MatNodeKind::PbrOutput, [1000.0, 0.0]);
        let base_in = g.find_node(out).unwrap().input_pin("BaseColor").unwrap().id;
        let mut prev: Option<(MatNodeId, MatPinId)> = None;

        for (i, kind) in MatNodeKind::catalog().into_iter().enumerate() {
            if matches!(kind, MatNodeKind::PbrOutput) {
                continue;
            }
            let id = g.add_node(kind, [0.0, i as f32 * 40.0]);
            let node = g.find_node(id).unwrap().clone();
            assert!(!node.outputs.is_empty(), "node {:?} must have outputs", node.kind);
            let out_pin = node.outputs[0].id;

            // Chain each output into an Add node so every node is reachable from PbrOutput.
            prev = match prev {
                None => Some((id, out_pin)),
                Some((prev_node, prev_pin)) => {
                    let add = g.add_node(MatNodeKind::Add, [500.0, i as f32 * 40.0]);
                    let a_in = g.find_node(add).unwrap().input_pin("A").unwrap().id;
                    let b_in = g.find_node(add).unwrap().input_pin("B").unwrap().id;
                    let add_out = g.find_node(add).unwrap().output_pin("Out").unwrap().id;
                    g.connect(prev_node, prev_pin, add, a_in).unwrap();
                    g.connect(id, out_pin, add, b_in).unwrap();
                    Some((add, add_out))
                }
            };
        }

        let (final_node, final_pin) = prev.unwrap();
        g.connect(final_node, final_pin, out, base_in).unwrap();

        let compiled = compile_material_graph(&g).expect("all catalog nodes must compile cleanly");
        assert_valid_empty_caps(&compiled.standalone_wgsl);
    }

    #[test]
    fn remove_node_and_disconnect_clean_up_edges() {
        let mut g = MaterialGraph::new("Cleanup");
        let c = g.add_node(MatNodeKind::ConstFloat(0.2), [0.0, 0.0]);
        let out = g.add_node(MatNodeKind::PbrOutput, [200.0, 0.0]);
        let c_out = g.find_node(c).unwrap().output_pin("Value").unwrap().id;
        let rough_in = g.find_node(out).unwrap().input_pin("Roughness").unwrap().id;
        let edge = g.connect(c, c_out, out, rough_in).unwrap();

        assert!(g.disconnect(edge));
        assert!(!g.disconnect(edge));
        assert!(g.edges.is_empty());

        g.connect(c, c_out, out, rough_in).unwrap();
        assert!(g.remove_node(c));
        assert!(!g.remove_node(c));
        assert!(g.edges.is_empty());
        assert!(g.find_node(c).is_none());
    }

    #[test]
    fn non_finite_and_extreme_constants_compile() {
        let mut g = MaterialGraph::new("Extreme");
        let out = g.add_node(MatNodeKind::PbrOutput, [400.0, 0.0]);
        let nan_node = g.add_node(MatNodeKind::ConstFloat(f32::NAN), [0.0, 0.0]);
        let inf_node = g.add_node(MatNodeKind::ConstFloat(f32::INFINITY), [0.0, 60.0]);
        let tiny_node = g.add_node(MatNodeKind::ConstFloat(1.0e-7), [0.0, 120.0]);
        let big_node = g.add_node(MatNodeKind::ConstFloat(1.0e12), [0.0, 180.0]);

        let out_m = g.find_node(out).unwrap().input_pin("Metallic").unwrap().id;
        let out_r = g.find_node(out).unwrap().input_pin("Roughness").unwrap().id;
        let out_a = g.find_node(out).unwrap().input_pin("Alpha").unwrap().id;
        let out_b = g.find_node(out).unwrap().input_pin("BaseColor").unwrap().id;

        g.connect(
            nan_node,
            g.find_node(nan_node).unwrap().output_pin("Value").unwrap().id,
            out,
            out_m,
        )
        .unwrap();
        g.connect(
            inf_node,
            g.find_node(inf_node).unwrap().output_pin("Value").unwrap().id,
            out,
            out_r,
        )
        .unwrap();
        g.connect(
            tiny_node,
            g.find_node(tiny_node).unwrap().output_pin("Value").unwrap().id,
            out,
            out_a,
        )
        .unwrap();
        g.connect(
            big_node,
            g.find_node(big_node).unwrap().output_pin("Value").unwrap().id,
            out,
            out_b,
        )
        .unwrap();

        let compiled = compile_material_graph(&g).unwrap();
        assert_valid_empty_caps(&compiled.standalone_wgsl);
    }
}
