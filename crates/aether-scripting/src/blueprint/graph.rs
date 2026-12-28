use glam::Vec3;
use ron::ser::PrettyConfig;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs;
use std::path::Path;
use thiserror::Error;

/// Pin value kind carried by a Blueprint connection.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PinType {
    Exec,
    Bool,
    Int,
    Float,
    Vec2,
    Vec3,
    String,
    Entity,
}

impl fmt::Display for PinType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

/// Direction of a Blueprint node pin.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PinDirection {
    Input,
    Output,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PinId(pub u64);

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct NodeId(pub u64);

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct EdgeId(pub u64);

/// A single typed input or output socket on a [`BpNode`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BpPin {
    pub id: PinId,
    pub name: String,
    pub pin_type: PinType,
    pub direction: PinDirection,
}

/// Semantic kind and configuration payload of a Blueprint node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BpNodeKind {
    // Events
    EventOnStart,
    EventOnUpdate,
    EventOnCollision,
    EventOnSignal { signal_name: String },

    // Flow
    Branch,
    Sequence,
    ForLoop,

    // Constants & Variables
    ConstFloat(f32),
    ConstInt(i64),
    ConstBool(bool),
    ConstVec3(Vec3),
    ConstString(String),
    GetVar(String),
    SetVar(String),
    GetElapsedTime,
    GetDeltaTime,

    // Math
    Add,
    Sub,
    Mul,
    Div,
    Sin,
    Cos,
    Lerp,
    Clamp,
    CompareGt,
    CompareLt,
    CompareEq,
    Vec3Make,
    Vec3Break,
    Vec3Add,
    Vec3Scale,

    // Actions
    GetPosition,
    SetPosition,
    TranslateEntity,
    RotateEntity,
    SetScale,
    ApplyImpulse,
    EmitSignal,
    GetInputKey,
    PrintLog,
}

impl BpNodeKind {
    pub fn title(&self) -> &'static str {
        match self {
            Self::EventOnStart => "Event On Start",
            Self::EventOnUpdate => "Event On Update",
            Self::EventOnCollision => "Event On Collision",
            Self::EventOnSignal { .. } => "Event On Signal",
            Self::Branch => "Branch",
            Self::Sequence => "Sequence",
            Self::ForLoop => "For Loop",
            Self::ConstFloat(_) => "Float",
            Self::ConstInt(_) => "Int",
            Self::ConstBool(_) => "Bool",
            Self::ConstVec3(_) => "Vec3",
            Self::ConstString(_) => "String",
            Self::GetVar(_) => "Get Var",
            Self::SetVar(_) => "Set Var",
            Self::GetElapsedTime => "Get Elapsed Time",
            Self::GetDeltaTime => "Get Delta Time",
            Self::Add => "Add",
            Self::Sub => "Sub",
            Self::Mul => "Mul",
            Self::Div => "Div",
            Self::Sin => "Sin",
            Self::Cos => "Cos",
            Self::Lerp => "Lerp",
            Self::Clamp => "Clamp",
            Self::CompareGt => "Greater Than (>)",
            Self::CompareLt => "Less Than (<)",
            Self::CompareEq => "Equal (==)",
            Self::Vec3Make => "Make Vec3",
            Self::Vec3Break => "Break Vec3",
            Self::Vec3Add => "Vec3 Add",
            Self::Vec3Scale => "Vec3 Scale",
            Self::GetPosition => "Get Position",
            Self::SetPosition => "Set Position",
            Self::TranslateEntity => "Translate Entity",
            Self::RotateEntity => "Rotate Entity",
            Self::SetScale => "Set Scale",
            Self::ApplyImpulse => "Apply Impulse",
            Self::EmitSignal => "Emit Signal",
            Self::GetInputKey => "Get Input Key",
            Self::PrintLog => "Print Log",
        }
    }

    pub fn category(&self) -> &'static str {
        match self {
            Self::EventOnStart
            | Self::EventOnUpdate
            | Self::EventOnCollision
            | Self::EventOnSignal { .. } => "Events",
            Self::Branch | Self::Sequence | Self::ForLoop => "Flow",
            Self::ConstFloat(_)
            | Self::ConstInt(_)
            | Self::ConstBool(_)
            | Self::ConstVec3(_)
            | Self::ConstString(_)
            | Self::GetVar(_)
            | Self::SetVar(_)
            | Self::GetElapsedTime
            | Self::GetDeltaTime => "Constants & Variables",
            Self::Add
            | Self::Sub
            | Self::Mul
            | Self::Div
            | Self::Sin
            | Self::Cos
            | Self::Lerp
            | Self::Clamp
            | Self::CompareGt
            | Self::CompareLt
            | Self::CompareEq
            | Self::Vec3Make
            | Self::Vec3Break
            | Self::Vec3Add
            | Self::Vec3Scale => "Math",
            Self::GetPosition
            | Self::SetPosition
            | Self::TranslateEntity
            | Self::RotateEntity
            | Self::SetScale
            | Self::ApplyImpulse
            | Self::EmitSignal
            | Self::GetInputKey
            | Self::PrintLog => "Actions",
        }
    }

    pub fn is_event(&self) -> bool {
        matches!(
            self,
            Self::EventOnStart
                | Self::EventOnUpdate
                | Self::EventOnCollision
                | Self::EventOnSignal { .. }
        )
    }

    /// True if this node has no Exec pins (evaluated lazily on demand).
    pub fn is_pure(&self) -> bool {
        !self
            .pin_specs()
            .into_iter()
            .any(|(_, pin_type, _)| pin_type == PinType::Exec)
    }

    pub fn pin_specs(&self) -> Vec<(&'static str, PinType, PinDirection)> {
        use PinDirection::{Input, Output};
        use PinType::{Bool, Entity, Exec, Float, Int, String as Str, Vec3 as V3};

        match self {
            // Events
            Self::EventOnStart => vec![("Exec", Exec, Output)],
            Self::EventOnUpdate => vec![("Exec", Exec, Output), ("DeltaTime", Float, Output)],
            Self::EventOnCollision => vec![("Exec", Exec, Output), ("Other", Entity, Output)],
            Self::EventOnSignal { .. } => {
                vec![("Exec", Exec, Output), ("Value", Float, Output)]
            }

            // Flow
            Self::Branch => vec![
                ("Exec", Exec, Input),
                ("Cond", Bool, Input),
                ("True", Exec, Output),
                ("False", Exec, Output),
            ],
            Self::Sequence => vec![
                ("Exec", Exec, Input),
                ("Then 0", Exec, Output),
                ("Then 1", Exec, Output),
                ("Then 2", Exec, Output),
            ],
            Self::ForLoop => vec![
                ("Exec", Exec, Input),
                ("Start", Int, Input),
                ("End", Int, Input),
                ("Loop Body", Exec, Output),
                ("Index", Int, Output),
                ("Completed", Exec, Output),
            ],

            // Constants & Variables
            Self::ConstFloat(_) => vec![("Value", Float, Output)],
            Self::ConstInt(_) => vec![("Value", Int, Output)],
            Self::ConstBool(_) => vec![("Value", Bool, Output)],
            Self::ConstVec3(_) => vec![("Value", V3, Output)],
            Self::ConstString(_) => vec![("Value", Str, Output)],
            Self::GetVar(_) => vec![("Value", Float, Output)],
            Self::SetVar(_) => vec![
                ("Exec", Exec, Input),
                ("Value", Float, Input),
                ("Exec", Exec, Output),
            ],
            Self::GetElapsedTime => vec![("Time", Float, Output)],
            Self::GetDeltaTime => vec![("Delta", Float, Output)],

            // Math
            Self::Add | Self::Sub | Self::Mul | Self::Div => vec![
                ("A", Float, Input),
                ("B", Float, Input),
                ("Result", Float, Output),
            ],
            Self::Sin | Self::Cos => vec![("X", Float, Input), ("Result", Float, Output)],
            Self::Lerp => vec![
                ("A", Float, Input),
                ("B", Float, Input),
                ("T", Float, Input),
                ("Result", Float, Output),
            ],
            Self::Clamp => vec![
                ("Value", Float, Input),
                ("Min", Float, Input),
                ("Max", Float, Input),
                ("Result", Float, Output),
            ],
            Self::CompareGt | Self::CompareLt | Self::CompareEq => vec![
                ("A", Float, Input),
                ("B", Float, Input),
                ("Result", Bool, Output),
            ],
            Self::Vec3Make => vec![
                ("X", Float, Input),
                ("Y", Float, Input),
                ("Z", Float, Input),
                ("Vec", V3, Output),
            ],
            Self::Vec3Break => vec![
                ("Vec", V3, Input),
                ("X", Float, Output),
                ("Y", Float, Output),
                ("Z", Float, Output),
            ],
            Self::Vec3Add => vec![
                ("A", V3, Input),
                ("B", V3, Input),
                ("Result", V3, Output),
            ],
            Self::Vec3Scale => vec![
                ("Vec", V3, Input),
                ("Scale", Float, Input),
                ("Result", V3, Output),
            ],

            // Actions
            Self::GetPosition => vec![("Position", V3, Output)],
            Self::SetPosition => vec![
                ("Exec", Exec, Input),
                ("Position", V3, Input),
                ("Exec", Exec, Output),
            ],
            Self::TranslateEntity => vec![
                ("Exec", Exec, Input),
                ("Delta", V3, Input),
                ("Exec", Exec, Output),
            ],
            Self::RotateEntity => vec![
                ("Exec", Exec, Input),
                ("EulerDeg", V3, Input),
                ("Exec", Exec, Output),
            ],
            Self::SetScale => vec![
                ("Exec", Exec, Input),
                ("Scale", V3, Input),
                ("Exec", Exec, Output),
            ],
            Self::ApplyImpulse => vec![
                ("Exec", Exec, Input),
                ("Impulse", V3, Input),
                ("Exec", Exec, Output),
            ],
            Self::EmitSignal => vec![
                ("Exec", Exec, Input),
                ("Name", Str, Input),
                ("Value", Float, Input),
                ("Exec", Exec, Output),
            ],
            Self::GetInputKey => vec![("Key", Str, Input), ("Down", Bool, Output)],
            Self::PrintLog => vec![
                ("Exec", Exec, Input),
                ("Message", Str, Input),
                ("Exec", Exec, Output),
            ],
        }
    }

    /// Representative list of every node kind for editor Add Node palettes.
    pub fn catalog() -> Vec<BpNodeKind> {
        vec![
            Self::EventOnStart,
            Self::EventOnUpdate,
            Self::EventOnCollision,
            Self::EventOnSignal {
                signal_name: "signal".to_string(),
            },
            Self::Branch,
            Self::Sequence,
            Self::ForLoop,
            Self::ConstFloat(0.0),
            Self::ConstInt(0),
            Self::ConstBool(false),
            Self::ConstVec3(Vec3::ZERO),
            Self::ConstString(String::new()),
            Self::GetVar("var".to_string()),
            Self::SetVar("var".to_string()),
            Self::GetElapsedTime,
            Self::GetDeltaTime,
            Self::Add,
            Self::Sub,
            Self::Mul,
            Self::Div,
            Self::Sin,
            Self::Cos,
            Self::Lerp,
            Self::Clamp,
            Self::CompareGt,
            Self::CompareLt,
            Self::CompareEq,
            Self::Vec3Make,
            Self::Vec3Break,
            Self::Vec3Add,
            Self::Vec3Scale,
            Self::GetPosition,
            Self::SetPosition,
            Self::TranslateEntity,
            Self::RotateEntity,
            Self::SetScale,
            Self::ApplyImpulse,
            Self::EmitSignal,
            Self::GetInputKey,
            Self::PrintLog,
        ]
    }
}

/// Returns true if a data pin accepts any non-`Exec` value type (used by dynamic variables).
pub(crate) fn is_wildcard_data_pin(kind: &BpNodeKind, pin_name: &str) -> bool {
    matches!(
        (kind, pin_name),
        (BpNodeKind::GetVar(_), "Value") | (BpNodeKind::SetVar(_), "Value")
    )
}

/// Returns true if a wire from `from_pin` on `from_kind` to `to_pin` on `to_kind` is type-compatible.
pub fn is_connection_type_compatible(
    from_kind: &BpNodeKind,
    from_pin: &BpPin,
    to_kind: &BpNodeKind,
    to_pin: &BpPin,
) -> bool {
    match (from_pin.pin_type, to_pin.pin_type) {
        (PinType::Exec, PinType::Exec) => true,
        (PinType::Exec, _) | (_, PinType::Exec) => false,
        _ if is_wildcard_data_pin(from_kind, &from_pin.name)
            || is_wildcard_data_pin(to_kind, &to_pin.name) =>
        {
            true
        }
        (a, b) if a == b => true,
        (PinType::Int, PinType::Float) | (PinType::Float, PinType::Int) => true,
        _ => false,
    }
}

/// A node placed inside a [`BlueprintGraph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BpNode {
    pub id: NodeId,
    pub kind: BpNodeKind,
    pub position: [f32; 2],
    pub inputs: Vec<BpPin>,
    pub outputs: Vec<BpPin>,
}

impl BpNode {
    pub fn input_pin(&self, name: &str) -> Option<&BpPin> {
        self.inputs.iter().find(|p| p.name == name)
    }

    pub fn output_pin(&self, name: &str) -> Option<&BpPin> {
        self.outputs.iter().find(|p| p.name == name)
    }

    pub fn input_pin_id(&self, name: &str) -> Option<PinId> {
        self.input_pin(name).map(|p| p.id)
    }

    pub fn output_pin_id(&self, name: &str) -> Option<PinId> {
        self.output_pin(name).map(|p| p.id)
    }
}

/// Directed wire connecting an output pin to an input pin.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BpEdge {
    pub id: EdgeId,
    pub from_node: NodeId,
    pub from_pin: PinId,
    pub to_node: NodeId,
    pub to_pin: PinId,
}

#[derive(Error, Debug)]
pub enum BlueprintError {
    #[error("pin {0:?} not found")]
    PinNotFound(PinId),
    #[error("node {0:?} not found")]
    NodeNotFound(NodeId),
    #[error("invalid pin direction: expected Output -> Input, got {from:?} -> {to:?}")]
    InvalidDirection {
        from: PinDirection,
        to: PinDirection,
    },
    #[error("cannot connect node {0:?} to itself")]
    SelfConnection(NodeId),
    #[error("incompatible pin types: {from} -> {to}")]
    TypeMismatch { from: PinType, to: PinType },
    #[error("edge already exists between pins {from:?} and {to:?}")]
    DuplicateEdge { from: PinId, to: PinId },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("RON serialize error: {0}")]
    RonSerialize(#[from] ron::Error),
    #[error("RON deserialize error: {0}")]
    RonDeserialize(#[from] ron::error::SpannedError),
}

/// Serialized visual node graph for Aether Blueprints (`.bp.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlueprintGraph {
    pub name: String,
    pub nodes: Vec<BpNode>,
    pub edges: Vec<BpEdge>,
    next_id: u64,
}

impl BlueprintGraph {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            nodes: Vec::new(),
            edges: Vec::new(),
            next_id: 1,
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn add_node(&mut self, kind: BpNodeKind, position: [f32; 2]) -> NodeId {
        let node_id = NodeId(self.alloc_id());
        let specs = kind.pin_specs();
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();

        for (name, pin_type, direction) in specs {
            let pin = BpPin {
                id: PinId(self.alloc_id()),
                name: name.to_string(),
                pin_type,
                direction,
            };
            match direction {
                PinDirection::Input => inputs.push(pin),
                PinDirection::Output => outputs.push(pin),
            }
        }

        self.nodes.push(BpNode {
            id: node_id,
            kind,
            position,
            inputs,
            outputs,
        });
        node_id
    }

    pub fn remove_node(&mut self, id: NodeId) -> bool {
        let before = self.nodes.len();
        self.nodes.retain(|n| n.id != id);
        if self.nodes.len() == before {
            return false;
        }
        self.edges.retain(|e| e.from_node != id && e.to_node != id);
        true
    }

    pub fn find_node(&self, node_id: NodeId) -> Option<&BpNode> {
        self.nodes.iter().find(|n| n.id == node_id)
    }

    pub fn find_node_mut(&mut self, node_id: NodeId) -> Option<&mut BpNode> {
        self.nodes.iter_mut().find(|n| n.id == node_id)
    }

    pub fn find_pin(&self, pin_id: PinId) -> Option<(NodeId, &BpPin)> {
        for node in &self.nodes {
            if let Some(pin) = node.inputs.iter().find(|p| p.id == pin_id) {
                return Some((node.id, pin));
            }
            if let Some(pin) = node.outputs.iter().find(|p| p.id == pin_id) {
                return Some((node.id, pin));
            }
        }
        None
    }

    /// Connects an output pin to an input pin.
    ///
    /// Replaces an existing wire when connecting to an already-wired data input pin or
    /// already-wired `Exec` output pin. Multiple `Exec` outputs may merge into one `Exec`
    /// input, and one data output may fan out to multiple data inputs.
    pub fn connect(&mut self, from_pin: PinId, to_pin: PinId) -> Result<EdgeId, BlueprintError> {
        let (from_node_id, from_pin_ref, from_kind) = {
            let (nid, pin) = self
                .find_pin(from_pin)
                .ok_or(BlueprintError::PinNotFound(from_pin))?;
            let node = self
                .find_node(nid)
                .ok_or(BlueprintError::NodeNotFound(nid))?;
            (nid, pin.clone(), node.kind.clone())
        };
        let (to_node_id, to_pin_ref, to_kind) = {
            let (nid, pin) = self
                .find_pin(to_pin)
                .ok_or(BlueprintError::PinNotFound(to_pin))?;
            let node = self
                .find_node(nid)
                .ok_or(BlueprintError::NodeNotFound(nid))?;
            (nid, pin.clone(), node.kind.clone())
        };

        if from_pin_ref.direction != PinDirection::Output
            || to_pin_ref.direction != PinDirection::Input
        {
            return Err(BlueprintError::InvalidDirection {
                from: from_pin_ref.direction,
                to: to_pin_ref.direction,
            });
        }

        if from_node_id == to_node_id {
            return Err(BlueprintError::SelfConnection(from_node_id));
        }

        if !is_connection_type_compatible(&from_kind, &from_pin_ref, &to_kind, &to_pin_ref) {
            return Err(BlueprintError::TypeMismatch {
                from: from_pin_ref.pin_type,
                to: to_pin_ref.pin_type,
            });
        }

        if self
            .edges
            .iter()
            .any(|e| e.from_pin == from_pin && e.to_pin == to_pin)
        {
            return Err(BlueprintError::DuplicateEdge {
                from: from_pin,
                to: to_pin,
            });
        }

        if to_pin_ref.pin_type == PinType::Exec {
            self.edges.retain(|e| e.from_pin != from_pin);
        } else {
            self.edges.retain(|e| e.to_pin != to_pin);
        }

        let edge_id = EdgeId(self.alloc_id());
        self.edges.push(BpEdge {
            id: edge_id,
            from_node: from_node_id,
            from_pin,
            to_node: to_node_id,
            to_pin,
        });
        Ok(edge_id)
    }

    pub fn disconnect(&mut self, edge_id: EdgeId) -> bool {
        let before = self.edges.len();
        self.edges.retain(|e| e.id != edge_id);
        self.edges.len() != before
    }

    pub fn to_ron_string(&self) -> Result<String, BlueprintError> {
        let pretty = PrettyConfig::new()
            .depth_limit(4)
            .separate_tuple_members(true)
            .enumerate_arrays(false);
        Ok(ron::ser::to_string_pretty(self, pretty)?)
    }

    pub fn from_ron_string(s: &str) -> Result<Self, BlueprintError> {
        let mut graph: Self = ron::from_str(s)?;
        graph.resync_next_id();
        Ok(graph)
    }

    pub fn save_ron(&self, path: impl AsRef<Path>) -> Result<(), BlueprintError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, self.to_ron_string()?)?;
        Ok(())
    }

    pub fn load_ron(path: impl AsRef<Path>) -> Result<Self, BlueprintError> {
        let text = fs::read_to_string(path)?;
        Self::from_ron_string(&text)
    }

    fn resync_next_id(&mut self) {
        let mut max_id = 0u64;
        for n in &self.nodes {
            max_id = max_id.max(n.id.0);
            for p in n.inputs.iter().chain(n.outputs.iter()) {
                max_id = max_id.max(p.id.0);
            }
        }
        for e in &self.edges {
            max_id = max_id.max(e.id.0);
        }
        if self.next_id <= max_id {
            self.next_id = max_id + 1;
        }
    }

    /// Demo Blueprint graph that logs on start, rotates on Y by `dt * 45.0` deg/s,
    /// and smoothly bobs Y around `2.0 + sin(elapsed * 2.0) * 0.35` preserving X and Z.
    pub fn demo_spin_and_bob() -> Self {
        let mut g = Self::new("demo_spin_and_bob");

        // OnStart: log banner
        let on_start = g.add_node(BpNodeKind::EventOnStart, [60.0, 60.0]);
        let start_msg = g.add_node(
            BpNodeKind::ConstString("Blueprint Crystal online!".to_string()),
            [60.0, 160.0],
        );
        let print_log = g.add_node(BpNodeKind::PrintLog, [320.0, 80.0]);

        let p = |g: &BlueprintGraph, n: NodeId, out: bool, name: &str| {
            let node = g.find_node(n).expect("demo node exists");
            if out {
                node.output_pin_id(name).expect("demo output pin exists")
            } else {
                node.input_pin_id(name).expect("demo input pin exists")
            }
        };

        g.connect(p(&g, on_start, true, "Exec"), p(&g, print_log, false, "Exec"))
            .expect("valid demo edge");
        g.connect(
            p(&g, start_msg, true, "Value"),
            p(&g, print_log, false, "Message"),
        )
        .expect("valid demo edge");

        // OnUpdate: rotate Y by dt * 45.0 deg
        let on_update = g.add_node(BpNodeKind::EventOnUpdate, [60.0, 300.0]);
        let spin_speed = g.add_node(BpNodeKind::ConstFloat(45.0), [60.0, 420.0]);
        let mul_dt = g.add_node(BpNodeKind::Mul, [280.0, 390.0]);
        let make_rot = g.add_node(BpNodeKind::Vec3Make, [480.0, 390.0]);
        let rotate = g.add_node(BpNodeKind::RotateEntity, [720.0, 300.0]);

        // OnUpdate: set Y = 2.0 + sin(elapsed * 2.0) * 0.35 while preserving X and Z
        let get_pos = g.add_node(BpNodeKind::GetPosition, [60.0, 560.0]);
        let break_pos = g.add_node(BpNodeKind::Vec3Break, [280.0, 560.0]);
        let elapsed = g.add_node(BpNodeKind::GetElapsedTime, [60.0, 700.0]);
        let freq = g.add_node(BpNodeKind::ConstFloat(2.0), [60.0, 790.0]);
        let mul_freq = g.add_node(BpNodeKind::Mul, [260.0, 710.0]);
        let sin_node = g.add_node(BpNodeKind::Sin, [440.0, 710.0]);
        let amp = g.add_node(BpNodeKind::ConstFloat(0.35), [440.0, 810.0]);
        let mul_amp = g.add_node(BpNodeKind::Mul, [620.0, 730.0]);
        let base_y = g.add_node(BpNodeKind::ConstFloat(2.0), [620.0, 830.0]);
        let add_y = g.add_node(BpNodeKind::Add, [800.0, 750.0]);
        let make_pos = g.add_node(BpNodeKind::Vec3Make, [980.0, 580.0]);
        let set_pos = g.add_node(BpNodeKind::SetPosition, [1180.0, 300.0]);

        // Exec chain: OnUpdate -> RotateEntity -> SetPosition
        g.connect(p(&g, on_update, true, "Exec"), p(&g, rotate, false, "Exec"))
            .expect("valid demo edge");
        g.connect(p(&g, rotate, true, "Exec"), p(&g, set_pos, false, "Exec"))
            .expect("valid demo edge");

        // Rotation math
        g.connect(
            p(&g, on_update, true, "DeltaTime"),
            p(&g, mul_dt, false, "A"),
        )
        .expect("valid demo edge");
        g.connect(p(&g, spin_speed, true, "Value"), p(&g, mul_dt, false, "B"))
            .expect("valid demo edge");
        g.connect(p(&g, mul_dt, true, "Result"), p(&g, make_rot, false, "Y"))
            .expect("valid demo edge");
        g.connect(
            p(&g, make_rot, true, "Vec"),
            p(&g, rotate, false, "EulerDeg"),
        )
        .expect("valid demo edge");

        // Bobbing math
        g.connect(
            p(&g, get_pos, true, "Position"),
            p(&g, break_pos, false, "Vec"),
        )
        .expect("valid demo edge");
        g.connect(p(&g, break_pos, true, "X"), p(&g, make_pos, false, "X"))
            .expect("valid demo edge");
        g.connect(p(&g, break_pos, true, "Z"), p(&g, make_pos, false, "Z"))
            .expect("valid demo edge");
        g.connect(p(&g, elapsed, true, "Time"), p(&g, mul_freq, false, "A"))
            .expect("valid demo edge");
        g.connect(p(&g, freq, true, "Value"), p(&g, mul_freq, false, "B"))
            .expect("valid demo edge");
        g.connect(p(&g, mul_freq, true, "Result"), p(&g, sin_node, false, "X"))
            .expect("valid demo edge");
        g.connect(p(&g, sin_node, true, "Result"), p(&g, mul_amp, false, "A"))
            .expect("valid demo edge");
        g.connect(p(&g, amp, true, "Value"), p(&g, mul_amp, false, "B"))
            .expect("valid demo edge");
        g.connect(p(&g, mul_amp, true, "Result"), p(&g, add_y, false, "A"))
            .expect("valid demo edge");
        g.connect(p(&g, base_y, true, "Value"), p(&g, add_y, false, "B"))
            .expect("valid demo edge");
        g.connect(p(&g, add_y, true, "Result"), p(&g, make_pos, false, "Y"))
            .expect("valid demo edge");
        g.connect(
            p(&g, make_pos, true, "Vec"),
            p(&g, set_pos, false, "Position"),
        )
        .expect("valid demo edge");

        g
    }
}
