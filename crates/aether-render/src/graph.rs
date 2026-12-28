//! Declarative frame render graph with topological execution ordering and transient resource aliasing.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::error::RenderError;

/// Logical passes composing the Aether Engine frame graph.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum RenderPassId {
    ShadowCsm,
    HiZBuild,
    GpuCull,
    ClusterLights,
    GBuffer,
    DeferredLighting,
    Sky,
    Pbr3d,
    Ssao,
    SsgiSdfgi,
    VolumetricFog,
    ParticleSim,
    ParticleRender,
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

/// Logical specification of a transient render target eligible for lifetime-based aliasing.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct TransientResourceSpec {
    pub name: &'static str,
    pub scale_div: u32,
    pub format: &'static str,
}

/// Physical render-target slot reused across non-overlapping transient resources.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AliasedSlot {
    pub slot_index: usize,
    pub format: &'static str,
    pub scale_div: u32,
    pub resources: Vec<&'static str>,
}

/// Compiled transient resource aliasing plan summarizing memory sharing across a frame graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AliasingPlan {
    pub logical_count: usize,
    pub physical_slot_count: usize,
    pub slots: Vec<AliasedSlot>,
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

    /// Constructs the default Forward+ frame graph:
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

    /// Constructs the Milestone 3 Deferred PBR frame graph with GPU culling, clustered lights,
    /// MRT G-Buffer, deferred lighting, SSGI/SDFGI, volumetric fog, particles, and post-processing.
    pub fn deferred_frame_graph() -> Self {
        let mut graph = Self::new();
        graph.add_pass(RenderPassNode {
            id: RenderPassId::ShadowCsm,
            name: "ShadowCsm",
            reads: vec![],
            writes: vec!["shadow_csm"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::HiZBuild,
            name: "HiZBuild",
            reads: vec![],
            writes: vec!["hiz_pyramid"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::GpuCull,
            name: "GpuCull",
            reads: vec!["hiz_pyramid"],
            writes: vec!["indirect_args"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::ClusterLights,
            name: "ClusterLights",
            reads: vec![],
            writes: vec!["light_clusters"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::GBuffer,
            name: "GBuffer",
            reads: vec!["indirect_args"],
            writes: vec!["gbuf_albedo_metal", "gbuf_normal_rough", "gbuf_emissive_flags", "depth"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::Sky,
            name: "Sky",
            reads: vec![],
            writes: vec!["hdr_color"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::DeferredLighting,
            name: "DeferredLighting",
            reads: vec![
                "shadow_csm",
                "light_clusters",
                "gbuf_albedo_metal",
                "gbuf_normal_rough",
                "gbuf_emissive_flags",
                "depth",
            ],
            writes: vec!["hdr_color"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::Ssao,
            name: "Ssao",
            reads: vec!["depth"],
            writes: vec!["ssao_ao"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::SsgiSdfgi,
            name: "SsgiSdfgi",
            reads: vec!["hdr_color", "depth"],
            writes: vec!["ssgi_tex"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::VolumetricFog,
            name: "VolumetricFog",
            reads: vec!["shadow_csm", "depth"],
            writes: vec!["fog_tex"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::ParticleSim,
            name: "ParticleSim",
            reads: vec![],
            writes: vec!["particle_buffer"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::ParticleRender,
            name: "ParticleRender",
            reads: vec!["particle_buffer", "depth"],
            writes: vec!["hdr_color"],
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
            writes: vec!["bloom_a", "bloom_b"],
        });
        graph.add_pass(RenderPassNode {
            id: RenderPassId::PostProcess,
            name: "PostProcess",
            reads: vec!["hdr_color", "ssao_ao", "ssgi_tex", "fog_tex", "bloom_a"],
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

    /// Declares transient render targets for [`Self::default_frame_graph`].
    pub fn default_transient_specs() -> Vec<TransientResourceSpec> {
        vec![
            TransientResourceSpec {
                name: "shadow_csm",
                scale_div: 0,
                format: "Depth32Float",
            },
            TransientResourceSpec {
                name: "hdr_color",
                scale_div: 1,
                format: "Rgba16Float",
            },
            TransientResourceSpec {
                name: "depth",
                scale_div: 1,
                format: "Depth32Float",
            },
            TransientResourceSpec {
                name: "ssao_ao",
                scale_div: 2,
                format: "R8Unorm",
            },
            TransientResourceSpec {
                name: "bloom_tex",
                scale_div: 2,
                format: "Rgba16Float",
            },
            TransientResourceSpec {
                name: "output_color",
                scale_div: 1,
                format: "Rgba8UnormSrgb",
            },
            TransientResourceSpec {
                name: "picking_id",
                scale_div: 1,
                format: "R32Uint",
            },
            TransientResourceSpec {
                name: "picking_depth",
                scale_div: 1,
                format: "Depth32Float",
            },
        ]
    }

    /// Declares transient render targets for [`Self::deferred_frame_graph`].
    pub fn deferred_transient_specs() -> Vec<TransientResourceSpec> {
        vec![
            TransientResourceSpec {
                name: "shadow_csm",
                scale_div: 0,
                format: "Depth32Float",
            },
            TransientResourceSpec {
                name: "hiz_pyramid",
                scale_div: 1,
                format: "R32Float",
            },
            TransientResourceSpec {
                name: "gbuf_albedo_metal",
                scale_div: 1,
                format: "Rgba8Unorm",
            },
            TransientResourceSpec {
                name: "gbuf_normal_rough",
                scale_div: 1,
                format: "Rgba16Float",
            },
            TransientResourceSpec {
                name: "gbuf_emissive_flags",
                scale_div: 1,
                format: "Rgba16Float",
            },
            TransientResourceSpec {
                name: "hdr_color",
                scale_div: 1,
                format: "Rgba16Float",
            },
            TransientResourceSpec {
                name: "depth",
                scale_div: 1,
                format: "Depth32Float",
            },
            TransientResourceSpec {
                name: "ssao_ao",
                scale_div: 2,
                format: "R8Unorm",
            },
            TransientResourceSpec {
                name: "ssgi_tex",
                scale_div: 2,
                format: "Rgba16Float",
            },
            TransientResourceSpec {
                name: "fog_tex",
                scale_div: 2,
                format: "Rgba16Float",
            },
            TransientResourceSpec {
                name: "bloom_a",
                scale_div: 2,
                format: "Rgba16Float",
            },
            TransientResourceSpec {
                name: "bloom_b",
                scale_div: 2,
                format: "Rgba16Float",
            },
            TransientResourceSpec {
                name: "output_color",
                scale_div: 1,
                format: "Rgba8UnormSrgb",
            },
            TransientResourceSpec {
                name: "picking_id",
                scale_div: 1,
                format: "R32Uint",
            },
            TransientResourceSpec {
                name: "picking_depth",
                scale_div: 1,
                format: "Depth32Float",
            },
        ]
    }

    /// Computes a deterministic topological execution order honoring read-after-write
    /// dependencies and declaration-order write-after-write chains.
    ///
    /// Returns [`RenderError::InvalidGraph`] if a dependency cycle is detected.
    pub fn execution_order(&self) -> Result<Vec<RenderPassId>, RenderError> {
        let indices = self.execution_order_indices()?;
        Ok(indices.into_iter().map(|i| self.nodes[i].id).collect())
    }

    /// Computes lifetime intervals `[first_use, last_use]` in topological order and greedily
    /// aliases non-overlapping transient resources sharing identical `(scale_div, format)`.
    pub fn compile_aliasing_plan(
        &self,
        specs: &[TransientResourceSpec],
    ) -> Result<AliasingPlan, RenderError> {
        let order = self.execution_order_indices()?;

        let mut lifetimes: HashMap<&'static str, (usize, usize)> = HashMap::new();
        for (step, &node_idx) in order.iter().enumerate() {
            let node = &self.nodes[node_idx];
            for &res in node.reads.iter().chain(node.writes.iter()) {
                lifetimes
                    .entry(res)
                    .and_modify(|(first, last)| {
                        *first = (*first).min(step);
                        *last = (*last).max(step);
                    })
                    .or_insert((step, step));
            }
        }

        // Order participating resources deterministically by lifetime start, end, and input order.
        let mut entries: Vec<(usize, TransientResourceSpec, usize, usize)> = specs
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(idx, spec)| {
                lifetimes
                    .get(spec.name)
                    .map(|&(start, end)| (idx, spec, start, end))
            })
            .collect();
        entries.sort_by_key(|&(idx, _, start, end)| (start, end, idx));

        let mut slots: Vec<AliasedSlot> = Vec::new();
        let mut slot_last_end: Vec<usize> = Vec::new();

        for (_, spec, start, end) in entries {
            let mut reused = None;
            for (slot_idx, slot) in slots.iter().enumerate() {
                if slot.scale_div == spec.scale_div
                    && slot.format == spec.format
                    && slot_last_end[slot_idx] < start
                {
                    reused = Some(slot_idx);
                    break;
                }
            }

            if let Some(slot_idx) = reused {
                slots[slot_idx].resources.push(spec.name);
                slot_last_end[slot_idx] = end;
            } else {
                let slot_index = slots.len();
                slots.push(AliasedSlot {
                    slot_index,
                    format: spec.format,
                    scale_div: spec.scale_div,
                    resources: vec![spec.name],
                });
                slot_last_end.push(end);
            }
        }

        // Account for any spec not referenced by a pass as its own standalone logical resource.
        let logical_count = specs.len();
        for spec in specs {
            if !lifetimes.contains_key(spec.name) {
                let slot_index = slots.len();
                slots.push(AliasedSlot {
                    slot_index,
                    format: spec.format,
                    scale_div: spec.scale_div,
                    resources: vec![spec.name],
                });
            }
        }

        Ok(AliasingPlan {
            logical_count,
            physical_slot_count: slots.len(),
            slots,
        })
    }

    fn execution_order_indices(&self) -> Result<Vec<usize>, RenderError> {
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
            order.push(curr);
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
