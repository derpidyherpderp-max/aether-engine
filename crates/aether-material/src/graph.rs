//! Node graph data model, validation, RON serialization, and built-in PBR material presets.

use glam::{Vec2, Vec3};
use ron::ser::PrettyConfig;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs;
use std::path::Path;
use thiserror::Error;

/// Data type carried by a material graph pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MatPinType {
    Float,
    Vec2,
    Vec3,
    Vec4,
    Texture2D,
}

impl MatPinType {
    /// Returns `true` for scalar and vector numeric pin types that support automatic coercion.
    pub fn is_numeric(self) -> bool {
        matches!(self, Self::Float | Self::Vec2 | Self::Vec3 | Self::Vec4)
    }

    /// Returns `true` if a value of type `self` can connect to an input of type `target`.
    ///
    /// Exact matches are always valid; numeric types (`Float`, `Vec2`, `Vec3`, `Vec4`) promote
    /// and narrow automatically, while `Texture2D` never converts to or from numeric types.
    pub fn is_compatible_with(self, target: Self) -> bool {
        self == target || (self.is_numeric() && target.is_numeric())
    }

    /// Human-readable label for UI display and diagnostics.
    pub fn label(self) -> &'static str {
        match self {
            Self::Float => "Float",
            Self::Vec2 => "Vec2",
            Self::Vec3 => "Vec3",
            Self::Vec4 => "Vec4",
            Self::Texture2D => "Texture2D",
        }
    }
}

impl fmt::Display for MatPinType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Direction of a pin on a material node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MatPinDirection {
    Input,
    Output,
}

/// Unique identifier for a node inside a [`MaterialGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MatNodeId(pub u64);

/// Unique identifier for a pin inside a [`MaterialGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MatPinId(pub u64);

/// Unique identifier for an edge inside a [`MaterialGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MatEdgeId(pub u64);

/// A single input or output socket on a [`MatNode`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatPin {
    pub id: MatPinId,
    pub name: String,
    pub pin_type: MatPinType,
    pub direction: MatPinDirection,
}

/// Operation or constant represented by a node in a [`MaterialGraph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MatNodeKind {
    // Output
    PbrOutput,

    // Built-ins
    Time,
    Uv,
    WorldPos,
    WorldNormal,
    ViewDir,
    Fresnel { power: f32 },
    AlbedoTexture,

    // Constants
    ConstFloat(f32),
    ConstVec2(Vec2),
    ConstVec3(Vec3),
    ConstColor([f32; 4]),

    // Procedural
    Checkerboard { scale: f32 },
    Noise2D { scale: f32 },
    Voronoi2D { scale: f32 },
    GradientLinear,

    // UV / Math / Vector
    UvTile { scale: Vec2 },
    UvScroll { speed: Vec2 },
    Add,
    Sub,
    Mul,
    Div,
    Sin,
    Cos,
    Abs,
    Power,
    Clamp,
    Lerp,
    OneMinus,
    Smoothstep,
    Dot,
    Normalize,
    SplitVec3,
    CombineVec3,
}

impl MatNodeKind {
    /// Human-readable title for the node header.
    pub fn title(&self) -> &'static str {
        match self {
            Self::PbrOutput => "PBR Output",
            Self::Time => "Time",
            Self::Uv => "UV",
            Self::WorldPos => "World Position",
            Self::WorldNormal => "World Normal",
            Self::ViewDir => "View Direction",
            Self::Fresnel { .. } => "Fresnel",
            Self::AlbedoTexture => "Albedo Texture",
            Self::ConstFloat(_) => "Float",
            Self::ConstVec2(_) => "Vec2",
            Self::ConstVec3(_) => "Vec3",
            Self::ConstColor(_) => "Color",
            Self::Checkerboard { .. } => "Checkerboard",
            Self::Noise2D { .. } => "Noise 2D",
            Self::Voronoi2D { .. } => "Voronoi 2D",
            Self::GradientLinear => "Gradient Linear",
            Self::UvTile { .. } => "UV Tile",
            Self::UvScroll { .. } => "UV Scroll",
            Self::Add => "Add",
            Self::Sub => "Subtract",
            Self::Mul => "Multiply",
            Self::Div => "Divide",
            Self::Sin => "Sin",
            Self::Cos => "Cos",
            Self::Abs => "Abs",
            Self::Power => "Power",
            Self::Clamp => "Clamp",
            Self::Lerp => "Lerp",
            Self::OneMinus => "One Minus",
            Self::Smoothstep => "Smoothstep",
            Self::Dot => "Dot",
            Self::Normalize => "Normalize",
            Self::SplitVec3 => "Split Vec3",
            Self::CombineVec3 => "Combine Vec3",
        }
    }

    /// Category label used for grouping nodes in editor menus.
    pub fn category(&self) -> &'static str {
        match self {
            Self::PbrOutput => "Output",
            Self::Time
            | Self::Uv
            | Self::WorldPos
            | Self::WorldNormal
            | Self::ViewDir
            | Self::Fresnel { .. }
            | Self::AlbedoTexture => "Input",
            Self::ConstFloat(_) | Self::ConstVec2(_) | Self::ConstVec3(_) | Self::ConstColor(_) => {
                "Constant"
            }
            Self::Checkerboard { .. }
            | Self::Noise2D { .. }
            | Self::Voronoi2D { .. }
            | Self::GradientLinear => "Procedural",
            Self::UvTile { .. } | Self::UvScroll { .. } => "UV",
            Self::Add
            | Self::Sub
            | Self::Mul
            | Self::Div
            | Self::Sin
            | Self::Cos
            | Self::Abs
            | Self::Power
            | Self::Clamp
            | Self::Lerp
            | Self::OneMinus
            | Self::Smoothstep => "Math",
            Self::Dot | Self::Normalize | Self::SplitVec3 | Self::CombineVec3 => "Vector",
        }
    }

    /// Pin specification list `(name, type, direction)` for this node kind.
    pub fn pin_specs(&self) -> Vec<(&'static str, MatPinType, MatPinDirection)> {
        use MatPinDirection::{Input, Output};
        use MatPinType::{Float, Vec2 as T2, Vec3 as T3, Vec4 as T4};
        match self {
            Self::PbrOutput => vec![
                ("BaseColor", T3, Input),
                ("Metallic", Float, Input),
                ("Roughness", Float, Input),
                ("Emissive", T3, Input),
                ("Alpha", Float, Input),
            ],
            Self::Time => vec![("Time", Float, Output)],
            Self::Uv => vec![("Uv", T2, Output)],
            Self::WorldPos => vec![("Position", T3, Output)],
            Self::WorldNormal => vec![("Normal", T3, Output)],
            Self::ViewDir => vec![("Dir", T3, Output)],
            Self::Fresnel { .. } => vec![
                ("Normal", T3, Input),
                ("ViewDir", T3, Input),
                ("Power", Float, Input),
                ("Factor", Float, Output),
            ],
            Self::AlbedoTexture => vec![
                ("Color", T4, Output),
                ("Rgb", T3, Output),
                ("Alpha", Float, Output),
            ],
            Self::ConstFloat(_) => vec![("Value", Float, Output)],
            Self::ConstVec2(_) => vec![("Value", T2, Output)],
            Self::ConstVec3(_) => vec![("Value", T3, Output)],
            Self::ConstColor(_) => vec![
                ("Color", T4, Output),
                ("Rgb", T3, Output),
                ("Alpha", Float, Output),
            ],
            Self::Checkerboard { .. } => vec![
                ("Uv", T2, Input),
                ("Scale", Float, Input),
                ("Mask", Float, Output),
            ],
            Self::Noise2D { .. } => vec![
                ("Uv", T2, Input),
                ("Scale", Float, Input),
                ("Value", Float, Output),
            ],
            Self::Voronoi2D { .. } => vec![
                ("Uv", T2, Input),
                ("Scale", Float, Input),
                ("Distance", Float, Output),
            ],
            Self::GradientLinear => vec![("Uv", T2, Input), ("X", Float, Output), ("Y", Float, Output)],
            Self::UvTile { .. } => vec![("Uv", T2, Input), ("Uv", T2, Output)],
            Self::UvScroll { .. } => vec![
                ("Uv", T2, Input),
                ("Time", Float, Input),
                ("Uv", T2, Output),
            ],
            Self::Add | Self::Sub | Self::Mul | Self::Div => vec![
                ("A", T3, Input),
                ("B", T3, Input),
                ("Out", T3, Output),
            ],
            Self::Sin | Self::Cos | Self::Abs | Self::OneMinus => {
                vec![("Value", Float, Input), ("Out", Float, Output)]
            }
            Self::Power => vec![
                ("Base", Float, Input),
                ("Exp", Float, Input),
                ("Out", Float, Output),
            ],
            Self::Clamp => vec![
                ("Value", Float, Input),
                ("Min", Float, Input),
                ("Max", Float, Input),
                ("Out", Float, Output),
            ],
            Self::Lerp => vec![
                ("A", T3, Input),
                ("B", T3, Input),
                ("T", Float, Input),
                ("Out", T3, Output),
            ],
            Self::Smoothstep => vec![
                ("Edge0", Float, Input),
                ("Edge1", Float, Input),
                ("X", Float, Input),
                ("Out", Float, Output),
            ],
            Self::Dot => vec![("A", T3, Input), ("B", T3, Input), ("Out", Float, Output)],
            Self::Normalize => vec![("Value", T3, Input), ("Out", T3, Output)],
            Self::SplitVec3 => vec![
                ("Vector", T3, Input),
                ("X", Float, Output),
                ("Y", Float, Output),
                ("Z", Float, Output),
            ],
            Self::CombineVec3 => vec![
                ("X", Float, Input),
                ("Y", Float, Input),
                ("Z", Float, Input),
                ("Vector", T3, Output),
            ],
        }
    }

    /// Returns one default instance of every available node kind for editor palettes.
    pub fn catalog() -> Vec<MatNodeKind> {
        vec![
            Self::PbrOutput,
            Self::Time,
            Self::Uv,
            Self::WorldPos,
            Self::WorldNormal,
            Self::ViewDir,
            Self::Fresnel { power: 3.0 },
            Self::AlbedoTexture,
            Self::ConstFloat(0.5),
            Self::ConstVec2(Vec2::ONE),
            Self::ConstVec3(Vec3::ONE),
            Self::ConstColor([1.0, 1.0, 1.0, 1.0]),
            Self::Checkerboard { scale: 6.0 },
            Self::Noise2D { scale: 4.0 },
            Self::Voronoi2D { scale: 5.0 },
            Self::GradientLinear,
            Self::UvTile {
                scale: Vec2::splat(2.0),
            },
            Self::UvScroll {
                speed: Vec2::new(0.2, 0.0),
            },
            Self::Add,
            Self::Sub,
            Self::Mul,
            Self::Div,
            Self::Sin,
            Self::Cos,
            Self::Abs,
            Self::Power,
            Self::Clamp,
            Self::Lerp,
            Self::OneMinus,
            Self::Smoothstep,
            Self::Dot,
            Self::Normalize,
            Self::SplitVec3,
            Self::CombineVec3,
        ]
    }
}

/// A node instance placed inside a [`MaterialGraph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatNode {
    pub id: MatNodeId,
    pub kind: MatNodeKind,
    pub position: [f32; 2],
    pub inputs: Vec<MatPin>,
    pub outputs: Vec<MatPin>,
}

impl MatNode {
    /// Finds an input pin on this node by name.
    pub fn input_pin(&self, name: &str) -> Option<&MatPin> {
        self.inputs.iter().find(|p| p.name == name)
    }

    /// Finds an output pin on this node by name.
    pub fn output_pin(&self, name: &str) -> Option<&MatPin> {
        self.outputs.iter().find(|p| p.name == name)
    }
}

/// Directed connection from an output pin to an input pin.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MatEdge {
    pub id: MatEdgeId,
    pub from_node: MatNodeId,
    pub from_pin: MatPinId,
    pub to_node: MatNodeId,
    pub to_pin: MatPinId,
}

/// Errors produced by [`MaterialGraph`] mutations and RON serialization.
#[derive(Debug, Error)]
pub enum MaterialError {
    #[error("node {0:?} does not exist in material graph")]
    MissingNode(MatNodeId),

    #[error("pin {0:?} does not exist on node {1:?}")]
    MissingPin(MatPinId, MatNodeId),

    #[error("cannot connect pins with the same direction ({0:?})")]
    SameDirection(MatPinDirection),

    #[error("connection must go from an Output pin to an Input pin")]
    ReversedDirection,

    #[error("incompatible pin types: cannot connect {from} to {to}")]
    IncompatibleTypes { from: MatPinType, to: MatPinType },

    #[error("RON serialization failed: {0}")]
    Serialize(#[from] ron::Error),

    #[error("RON deserialization failed: {0}")]
    Deserialize(#[from] ron::error::SpannedError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Serializable PBR material/shader node graph.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaterialGraph {
    pub name: String,
    pub nodes: Vec<MatNode>,
    pub edges: Vec<MatEdge>,
    #[serde(default)]
    next_id: u64,
}

impl MaterialGraph {
    /// Creates an empty material graph with the given display name.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            nodes: Vec::new(),
            edges: Vec::new(),
            next_id: 1,
        }
    }

    fn alloc_id(&mut self) -> u64 {
        if self.next_id == 0 {
            self.next_id = 1;
        }
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    /// Adds a node of `kind` at 2D canvas `position`, allocating unique node and pin IDs.
    pub fn add_node(&mut self, kind: MatNodeKind, position: [f32; 2]) -> MatNodeId {
        let node_id = MatNodeId(self.alloc_id());
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();

        for (name, pin_type, direction) in kind.pin_specs() {
            let pin = MatPin {
                id: MatPinId(self.alloc_id()),
                name: name.to_string(),
                pin_type,
                direction,
            };
            match direction {
                MatPinDirection::Input => inputs.push(pin),
                MatPinDirection::Output => outputs.push(pin),
            }
        }

        self.nodes.push(MatNode {
            id: node_id,
            kind,
            position,
            inputs,
            outputs,
        });
        node_id
    }

    /// Removes a node and all edges attached to it. Returns `true` if the node existed.
    pub fn remove_node(&mut self, id: MatNodeId) -> bool {
        let before = self.nodes.len();
        self.nodes.retain(|n| n.id != id);
        if self.nodes.len() == before {
            return false;
        }
        self.edges
            .retain(|e| e.from_node != id && e.to_node != id);
        true
    }

    /// Returns an immutable reference to the node with `id`, if present.
    pub fn find_node(&self, id: MatNodeId) -> Option<&MatNode> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// Returns a mutable reference to the node with `id`, if present.
    pub fn find_node_mut(&mut self, id: MatNodeId) -> Option<&mut MatNode> {
        self.nodes.iter_mut().find(|n| n.id == id)
    }

    /// Finds the owning node and pin matching `id`.
    pub fn find_pin(&self, id: MatPinId) -> Option<(&MatNode, &MatPin)> {
        for node in &self.nodes {
            if let Some(pin) = node.inputs.iter().chain(node.outputs.iter()).find(|p| p.id == id) {
                return Some((node, pin));
            }
        }
        None
    }

    /// Connects an output pin on `from_node` to an input pin on `to_node`.
    ///
    /// Numeric types (`Float`, `Vec2`, `Vec3`, `Vec4`) coerce automatically, while `Texture2D`
    /// only connects to `Texture2D`. Any existing edge driving `to_pin` is replaced.
    /// Graph cycles are intentionally permitted here so the compiler reports them explicitly.
    pub fn connect(
        &mut self,
        from_node: MatNodeId,
        from_pin: MatPinId,
        to_node: MatNodeId,
        to_pin: MatPinId,
    ) -> Result<MatEdgeId, MaterialError> {
        let src_node = self
            .find_node(from_node)
            .ok_or(MaterialError::MissingNode(from_node))?;
        let src_pin = src_node
            .inputs
            .iter()
            .chain(src_node.outputs.iter())
            .find(|p| p.id == from_pin)
            .ok_or(MaterialError::MissingPin(from_pin, from_node))?;

        let dst_node = self
            .find_node(to_node)
            .ok_or(MaterialError::MissingNode(to_node))?;
        let dst_pin = dst_node
            .inputs
            .iter()
            .chain(dst_node.outputs.iter())
            .find(|p| p.id == to_pin)
            .ok_or(MaterialError::MissingPin(to_pin, to_node))?;

        if src_pin.direction == dst_pin.direction {
            return Err(MaterialError::SameDirection(src_pin.direction));
        }
        if src_pin.direction != MatPinDirection::Output || dst_pin.direction != MatPinDirection::Input
        {
            return Err(MaterialError::ReversedDirection);
        }
        if !src_pin.pin_type.is_compatible_with(dst_pin.pin_type) {
            return Err(MaterialError::IncompatibleTypes {
                from: src_pin.pin_type,
                to: dst_pin.pin_type,
            });
        }

        // Each input pin accepts a single incoming edge.
        self.edges
            .retain(|e| !(e.to_node == to_node && e.to_pin == to_pin));

        let edge_id = MatEdgeId(self.alloc_id());
        self.edges.push(MatEdge {
            id: edge_id,
            from_node,
            from_pin,
            to_node,
            to_pin,
        });
        Ok(edge_id)
    }

    /// Removes the edge with `edge_id`. Returns `true` if the edge existed.
    pub fn disconnect(&mut self, edge_id: MatEdgeId) -> bool {
        let before = self.edges.len();
        self.edges.retain(|e| e.id != edge_id);
        self.edges.len() != before
    }

    /// Recomputes `next_id` strictly above every existing node, pin, and edge ID.
    fn resync_next_id(&mut self) {
        let mut max_id = 0u64;
        for node in &self.nodes {
            max_id = max_id.max(node.id.0);
            for pin in node.inputs.iter().chain(node.outputs.iter()) {
                max_id = max_id.max(pin.id.0);
            }
        }
        for edge in &self.edges {
            max_id = max_id.max(edge.id.0);
        }
        self.next_id = self.next_id.max(max_id.saturating_add(1)).max(1);
    }

    /// Serializes this graph to a pretty-printed RON string.
    pub fn to_ron_string(&self) -> Result<String, MaterialError> {
        let cfg = PrettyConfig::new()
            .depth_limit(6)
            .separate_tuple_members(true);
        Ok(ron::ser::to_string_pretty(self, cfg)?)
    }

    /// Deserializes a graph from RON and resynchronizes `next_id` to prevent ID collisions.
    pub fn from_ron_string(source: &str) -> Result<Self, MaterialError> {
        let mut graph: Self = ron::from_str(source)?;
        graph.resync_next_id();
        Ok(graph)
    }

    /// Writes this graph as RON to `path`.
    pub fn save_ron(&self, path: impl AsRef<Path>) -> Result<(), MaterialError> {
        let text = self.to_ron_string()?;
        fs::write(path, text)?;
        Ok(())
    }

    /// Loads a graph from a RON file at `path` and resynchronizes `next_id`.
    pub fn load_ron(path: impl AsRef<Path>) -> Result<Self, MaterialError> {
        let text = fs::read_to_string(path)?;
        Self::from_ron_string(&text)
    }

    fn wire(
        &mut self,
        from_node: MatNodeId,
        from_pin_name: &str,
        to_node: MatNodeId,
        to_pin_name: &str,
    ) {
        let from_pin = self
            .find_node(from_node)
            .and_then(|n| n.output_pin(from_pin_name))
            .map(|p| p.id)
            .expect("preset source pin must exist");
        let to_pin = self
            .find_node(to_node)
            .and_then(|n| n.input_pin(to_pin_name))
            .map(|p| p.id)
            .expect("preset destination pin must exist");
        self.connect(from_node, from_pin, to_node, to_pin)
            .expect("preset connection must be valid");
    }

    /// Preset: animated pulsing cyan-to-magenta plasma with Fresnel HDR rim glow.
    pub fn preset_plasma_energy() -> Self {
        let mut g = Self::new("Plasma Energy");

        let uv = g.add_node(MatNodeKind::Uv, [-760.0, -140.0]);
        let time = g.add_node(MatNodeKind::Time, [-760.0, 20.0]);
        let scroll = g.add_node(
            MatNodeKind::UvScroll {
                speed: Vec2::new(0.18, -0.11),
            },
            [-540.0, -100.0],
        );
        let noise = g.add_node(MatNodeKind::Noise2D { scale: 4.5 }, [-320.0, -100.0]);

        let pulse_rate = g.add_node(MatNodeKind::ConstFloat(0.45), [-540.0, 80.0]);
        let time_scaled = g.add_node(MatNodeKind::Mul, [-320.0, 80.0]);
        let phase_sum = g.add_node(MatNodeKind::Add, [-120.0, -40.0]);
        let tau = g.add_node(
            MatNodeKind::ConstFloat(std::f32::consts::TAU),
            [-320.0, 210.0],
        );
        let phase_rad = g.add_node(MatNodeKind::Mul, [70.0, -20.0]);
        let wave = g.add_node(MatNodeKind::Sin, [250.0, -20.0]);
        let half = g.add_node(MatNodeKind::ConstFloat(0.5), [250.0, 110.0]);
        let wave_bias = g.add_node(MatNodeKind::Mul, [430.0, 20.0]);
        let wave_01 = g.add_node(MatNodeKind::Add, [600.0, 20.0]);

        let edge_lo = g.add_node(MatNodeKind::ConstFloat(0.18), [600.0, 150.0]);
        let edge_hi = g.add_node(MatNodeKind::ConstFloat(0.84), [600.0, 250.0]);
        let plasma_mask = g.add_node(MatNodeKind::Smoothstep, [780.0, 80.0]);

        let cyan = g.add_node(
            MatNodeKind::ConstColor([0.04, 0.92, 1.0, 1.0]),
            [780.0, -180.0],
        );
        let magenta = g.add_node(
            MatNodeKind::ConstColor([1.0, 0.12, 0.86, 1.0]),
            [780.0, -50.0],
        );
        let plasma_col = g.add_node(MatNodeKind::Lerp, [980.0, -80.0]);

        let fresnel = g.add_node(MatNodeKind::Fresnel { power: 2.6 }, [780.0, 260.0]);
        let rim_gain = g.add_node(MatNodeKind::ConstFloat(3.4), [780.0, 410.0]);
        let rim_boost = g.add_node(MatNodeKind::Mul, [980.0, 280.0]);
        let base_glow = g.add_node(MatNodeKind::ConstFloat(1.35), [980.0, 140.0]);
        let emissive_mult = g.add_node(MatNodeKind::Add, [1160.0, 200.0]);
        let emissive = g.add_node(MatNodeKind::Mul, [1340.0, 80.0]);

        let metallic = g.add_node(MatNodeKind::ConstFloat(0.25), [1160.0, -180.0]);
        let roughness = g.add_node(MatNodeKind::ConstFloat(0.18), [1160.0, -70.0]);
        let alpha = g.add_node(MatNodeKind::ConstFloat(1.0), [1160.0, 320.0]);
        let out = g.add_node(MatNodeKind::PbrOutput, [1540.0, -40.0]);

        g.wire(uv, "Uv", scroll, "Uv");
        g.wire(time, "Time", scroll, "Time");
        g.wire(scroll, "Uv", noise, "Uv");

        g.wire(time, "Time", time_scaled, "A");
        g.wire(pulse_rate, "Value", time_scaled, "B");
        g.wire(noise, "Value", phase_sum, "A");
        g.wire(time_scaled, "Out", phase_sum, "B");
        g.wire(phase_sum, "Out", phase_rad, "A");
        g.wire(tau, "Value", phase_rad, "B");
        g.wire(phase_rad, "Out", wave, "Value");
        g.wire(wave, "Out", wave_bias, "A");
        g.wire(half, "Value", wave_bias, "B");
        g.wire(wave_bias, "Out", wave_01, "A");
        g.wire(half, "Value", wave_01, "B");

        g.wire(edge_lo, "Value", plasma_mask, "Edge0");
        g.wire(edge_hi, "Value", plasma_mask, "Edge1");
        g.wire(wave_01, "Out", plasma_mask, "X");

        g.wire(cyan, "Rgb", plasma_col, "A");
        g.wire(magenta, "Rgb", plasma_col, "B");
        g.wire(plasma_mask, "Out", plasma_col, "T");

        g.wire(fresnel, "Factor", rim_boost, "A");
        g.wire(rim_gain, "Value", rim_boost, "B");
        g.wire(base_glow, "Value", emissive_mult, "A");
        g.wire(rim_boost, "Out", emissive_mult, "B");
        g.wire(plasma_col, "Out", emissive, "A");
        g.wire(emissive_mult, "Out", emissive, "B");

        g.wire(plasma_col, "Out", out, "BaseColor");
        g.wire(metallic, "Value", out, "Metallic");
        g.wire(roughness, "Value", out, "Roughness");
        g.wire(emissive, "Out", out, "Emissive");
        g.wire(alpha, "Value", out, "Alpha");
        g
    }

    /// Preset: view-angle iridescent metal shifting between gold, violet, and cyan.
    pub fn preset_iridescent_metal() -> Self {
        let mut g = Self::new("Iridescent Metal");

        let fresnel = g.add_node(MatNodeKind::Fresnel { power: 1.8 }, [-520.0, 20.0]);
        let stop0 = g.add_node(MatNodeKind::ConstFloat(0.05), [-520.0, -140.0]);
        let stop1 = g.add_node(MatNodeKind::ConstFloat(0.52), [-520.0, -40.0]);
        let stop2 = g.add_node(MatNodeKind::ConstFloat(0.45), [-520.0, 170.0]);
        let stop3 = g.add_node(MatNodeKind::ConstFloat(0.95), [-520.0, 270.0]);

        let t_gold_violet = g.add_node(MatNodeKind::Smoothstep, [-260.0, -80.0]);
        let t_violet_cyan = g.add_node(MatNodeKind::Smoothstep, [-260.0, 140.0]);

        let gold = g.add_node(
            MatNodeKind::ConstColor([1.0, 0.78, 0.24, 1.0]),
            [-260.0, -320.0],
        );
        let violet = g.add_node(
            MatNodeKind::ConstColor([0.56, 0.16, 0.96, 1.0]),
            [-260.0, -210.0],
        );
        let cyan = g.add_node(
            MatNodeKind::ConstColor([0.12, 0.94, 0.96, 1.0]),
            [0.0, 160.0],
        );

        let gold_violet = g.add_node(MatNodeKind::Lerp, [20.0, -120.0]);
        let sheen_color = g.add_node(MatNodeKind::Lerp, [240.0, 0.0]);

        let sheen_strength = g.add_node(MatNodeKind::ConstFloat(0.28), [20.0, 280.0]);
        let rim_factor = g.add_node(MatNodeKind::Mul, [240.0, 200.0]);
        let emissive = g.add_node(MatNodeKind::Mul, [460.0, 160.0]);

        let metallic = g.add_node(MatNodeKind::ConstFloat(0.95), [460.0, -160.0]);
        let roughness = g.add_node(MatNodeKind::ConstFloat(0.14), [460.0, -50.0]);
        let alpha = g.add_node(MatNodeKind::ConstFloat(1.0), [460.0, 300.0]);
        let out = g.add_node(MatNodeKind::PbrOutput, [700.0, -20.0]);

        g.wire(stop0, "Value", t_gold_violet, "Edge0");
        g.wire(stop1, "Value", t_gold_violet, "Edge1");
        g.wire(fresnel, "Factor", t_gold_violet, "X");

        g.wire(stop2, "Value", t_violet_cyan, "Edge0");
        g.wire(stop3, "Value", t_violet_cyan, "Edge1");
        g.wire(fresnel, "Factor", t_violet_cyan, "X");

        g.wire(gold, "Rgb", gold_violet, "A");
        g.wire(violet, "Rgb", gold_violet, "B");
        g.wire(t_gold_violet, "Out", gold_violet, "T");

        g.wire(gold_violet, "Out", sheen_color, "A");
        g.wire(cyan, "Rgb", sheen_color, "B");
        g.wire(t_violet_cyan, "Out", sheen_color, "T");

        g.wire(fresnel, "Factor", rim_factor, "A");
        g.wire(sheen_strength, "Value", rim_factor, "B");
        g.wire(sheen_color, "Out", emissive, "A");
        g.wire(rim_factor, "Out", emissive, "B");

        g.wire(sheen_color, "Out", out, "BaseColor");
        g.wire(metallic, "Value", out, "Metallic");
        g.wire(roughness, "Value", out, "Roughness");
        g.wire(emissive, "Out", out, "Emissive");
        g.wire(alpha, "Value", out, "Alpha");
        g
    }

    /// Preset: crisp procedural checkerboard with paired roughness and metallic contrast.
    pub fn preset_procedural_checker() -> Self {
        let mut g = Self::new("Procedural Checker");

        let uv = g.add_node(MatNodeKind::Uv, [-540.0, 0.0]);
        let tile = g.add_node(
            MatNodeKind::UvTile {
                scale: Vec2::new(1.0, 1.0),
            },
            [-340.0, 0.0],
        );
        let checker = g.add_node(MatNodeKind::Checkerboard { scale: 6.0 }, [-120.0, 0.0]);

        let dark_tile = g.add_node(
            MatNodeKind::ConstColor([0.09, 0.11, 0.15, 1.0]),
            [-120.0, -240.0],
        );
        let light_tile = g.add_node(
            MatNodeKind::ConstColor([0.92, 0.89, 0.82, 1.0]),
            [-120.0, -120.0],
        );
        let albedo = g.add_node(MatNodeKind::Lerp, [140.0, -140.0]);

        let rough_glossy = g.add_node(MatNodeKind::ConstFloat(0.18), [-120.0, 140.0]);
        let rough_matte = g.add_node(MatNodeKind::ConstFloat(0.68), [-120.0, 240.0]);
        let roughness = g.add_node(MatNodeKind::Lerp, [140.0, 140.0]);

        let metal_dark = g.add_node(MatNodeKind::ConstFloat(0.35), [-120.0, 350.0]);
        let metal_light = g.add_node(MatNodeKind::ConstFloat(0.04), [-120.0, 450.0]);
        let metallic = g.add_node(MatNodeKind::Lerp, [140.0, 340.0]);

        let alpha = g.add_node(MatNodeKind::ConstFloat(1.0), [140.0, 460.0]);
        let out = g.add_node(MatNodeKind::PbrOutput, [420.0, 0.0]);

        g.wire(uv, "Uv", tile, "Uv");
        g.wire(tile, "Uv", checker, "Uv");

        g.wire(dark_tile, "Rgb", albedo, "A");
        g.wire(light_tile, "Rgb", albedo, "B");
        g.wire(checker, "Mask", albedo, "T");

        g.wire(rough_glossy, "Value", roughness, "A");
        g.wire(rough_matte, "Value", roughness, "B");
        g.wire(checker, "Mask", roughness, "T");

        g.wire(metal_dark, "Value", metallic, "A");
        g.wire(metal_light, "Value", metallic, "B");
        g.wire(checker, "Mask", metallic, "T");

        g.wire(albedo, "Out", out, "BaseColor");
        g.wire(metallic, "Out", out, "Metallic");
        g.wire(roughness, "Out", out, "Roughness");
        g.wire(alpha, "Value", out, "Alpha");
        g
    }
}
