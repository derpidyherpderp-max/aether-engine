//! Declarative frame render graph with topological execution ordering.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::error::RenderError;

/// Logical passes composing the Aether Engine frame graph.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum RenderPassId {
    ShadowCsm,
    Sky,
    Pbr3d,
    Ssao,
    EditorGrid,
    Sprite2d,
    Bloom,
    PostProcess,
    Picking,
}

/// A single pass node declaring the transient resources it reads and writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderPassNode {
    pub id: RenderPassId,
    pub name: &'static str,
    pub reads: Vec<&'static str>,
    pub writes: Vec<&'static str>,
}

/// Directed acyclic frame render graph describing pass dependencies.
#[derive(Clone, Debug, Default)]
pub struct RenderGraph {
    nodes: Vec<RenderPassNode>,
}

impl RenderGraph {
    /// Creates an empty render graph.
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    /// Appends a pass node to the graph.
    pub fn add_pass(&mut self, node: RenderPassNode) {
        self.nodes.push(node);
    }

    /// Returns all declared pass nodes in insertion order.
    pub fn nodes(&self) -> &[RenderPassNode] {
        &self.nodes
    }

    /// Constructs the default Aether Engine Milestone 2 frame graph:
    /// `ShadowCsm -> Sky -> Pbr3d -> Ssao -> EditorGrid -> Sprite2d -> Bloom -> PostProcess`,
    /// plus `Picking`.
    pub fn default_frame_graph() -> Self {
        let mut graph = Self::new();
        graph.add_pass(RenderPassNode {
            id: RenderPassId::ShadowCsm,
            name: "ShadowCsm",
            reads: vec![],
            writes: vec!["shadow_csm"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::Sky,
            name: "Sky",
            reads: vec![],
            writes: vec!["hdr_color"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::Pbr3d,
            name: "Pbr3d",
            reads: vec!["shadow_csm"],
            writes: vec!["hdr_color", "depth"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::Ssao,
            name: "Ssao",
            reads: vec!["depth"],
            writes: vec!["ssao_ao"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::EditorGrid,
            name: "EditorGrid",
            reads: vec!["depth"],
            writes: vec!["hdr_color"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::Sprite2d,
            name: "Sprite2d",
            reads: vec!["depth"],
            writes: vec!["hdr_color"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::Bloom,
            name: "Bloom",
            reads: vec!["hdr_color"],
            writes: vec!["bloom_tex"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::PostProcess,
            name: "PostProcess",
            reads: vec!["hdr_color", "ssao_ao", "bloom_tex"],
            writes: vec!["output_color"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::Picking,
            name: "Picking",
            reads: vec![],
            writes: vec!["picking_id", "picking_depth"],
        });
        graph
    }

    /// Computes a deterministic topological execution order honoring read-after-write
    /// dependencies and declaration-order write-after-write chains.
    ///
    /// Returns [`RenderError::InvalidGraph`] if a dependency cycle is detected.
    pub fn execution_order(&self) -> Result<Vec<RenderPassId>, RenderError> {
        let n = self.nodes.len();
        if n == 0 {
            return Ok(Vec::new());
        }

        let mut writers: HashMap<&'static str, Vec<usize>> = HashMap::new();
        for (idx, node) in self.nodes.iter().enumerate() {
            for &res in &node.writes {
                writers.entry(res).or_default().push(idx);
            }
        }

        let mut adj: Vec<HashSet<usize>> = vec![HashSet::new(); n];
        let mut indegree = vec![0usize; n];

        let mut add_edge = |from: usize, to: usize| {
            if from != to && adj[from].insert(to) {
                indegree[to] += 1;
            }
        };

        // Chain multiple writers of the same resource in declaration order (e.g. hdr_color).
        for writer_list in writers.values() {
            for pair in writer_list.windows(2) {
                add_edge(pair[0], pair[1]);
            }
        }

        // Link readers to the most recent writer of each resource (ignoring self-dependencies).
        for (reader_idx, node) in self.nodes.iter().enumerate() {
            for &res in &node.reads {
                if let Some(writer_list) = writers.get(res) {
                    if let Some(&producer) = writer_list
                        .iter()
                        .rev()
                        .find(|&&w| w != reader_idx && w < reader_idx)
                        .or_else(|| writer_list.iter().rev().find(|&&w| w != reader_idx))
                    {
                        add_edge(producer, reader_idx);
                    }
                }
            }
        }

        // Kahn's algorithm preserving declaration order among ready nodes.
        let mut ready = VecDeque::new();
        let mut pushed = vec![false; n];
        for (idx, &deg) in indegree.iter().enumerate() {
            if deg == 0 {
                ready.push_back(idx);
                pushed[idx] = true;
            }
        }

        let mut order = Vec::with_capacity(n);
        while let Some(curr) = ready.pop_front() {
            order.push(self.nodes[curr].id);
            let mut nexts: Vec<usize> = adj[curr].iter().copied().collect();
            nexts.sort_unstable();
            for next in nexts {
                indegree[next] -= 1;
                if indegree[next] == 0 && !pushed[next] {
                    ready.push_back(next);
                    pushed[next] = true;
                }
            }
        }

        if order.len() != n {
            return Err(RenderError::InvalidGraph(
                "cycle detected among render pass dependencies".to_string(),
            ));
        }

        Ok(order)
    }
}
