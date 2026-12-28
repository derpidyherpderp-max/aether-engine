use crate::blueprint::graph::{
    is_connection_type_compatible, BlueprintGraph, BpNode, BpNodeKind, NodeId, PinDirection,
    PinId, PinType,
};
use crate::host::ScriptValue;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::fmt;

/// Register index inside a compiled [`BlueprintProgram`].
pub type Reg = u32;

/// Diagnostic emitted by [`compile_blueprint`] on graph validation failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompileDiagnostic {
    pub node: Option<NodeId>,
    pub message: String,
}

impl fmt::Display for CompileDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.node {
            Some(nid) => write!(f, "[node {}] {}", nid.0, self.message),
            None => write!(f, "{}", self.message),
        }
    }
}

/// Entry event trigger for a compiled Blueprint program.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BpEvent {
    OnStart,
    OnUpdate,
    OnCollision,
    OnSignal(String),
}

/// Bytecode instruction executed by [`BlueprintVm`](crate::blueprint::BlueprintVm).
#[derive(Clone, Debug, PartialEq)]
pub enum BpOp {
    LoadConst { dst: Reg, value: ScriptValue },
    Copy { dst: Reg, src: Reg },
    GetVar { dst: Reg, name: String },
    SetVar { name: String, src: Reg },

    // Host queries
    GetElapsedTime { dst: Reg },
    GetDeltaTime { dst: Reg },
    GetPosition { dst: Reg },
    GetInputKey { dst: Reg, key: Reg },
    LoadEventDelta { dst: Reg },
    LoadEventEntity { dst: Reg },
    LoadEventSignalValue { dst: Reg },

    // Scalar math & comparisons
    Add { dst: Reg, a: Reg, b: Reg },
    Sub { dst: Reg, a: Reg, b: Reg },
    Mul { dst: Reg, a: Reg, b: Reg },
    Div { dst: Reg, a: Reg, b: Reg },
    Sin { dst: Reg, x: Reg },
    Cos { dst: Reg, x: Reg },
    Lerp { dst: Reg, a: Reg, b: Reg, t: Reg },
    Clamp { dst: Reg, value: Reg, min: Reg, max: Reg },
    CompareGt { dst: Reg, a: Reg, b: Reg },
    CompareLt { dst: Reg, a: Reg, b: Reg },
    CompareEq { dst: Reg, a: Reg, b: Reg },

    // Vector math
    Vec3Make { dst: Reg, x: Reg, y: Reg, z: Reg },
    Vec3Break { vec: Reg, x: Reg, y: Reg, z: Reg },
    Vec3Add { dst: Reg, a: Reg, b: Reg },
    Vec3Scale { dst: Reg, vec: Reg, scale: Reg },

    // Host actions
    SetPosition { pos: Reg },
    TranslateEntity { delta: Reg },
    RotateEntity { euler_deg: Reg },
    SetScale { scale: Reg },
    ApplyImpulse { impulse: Reg },
    EmitSignal { name: Reg, value: Reg },
    PrintLog { message: Reg },

    // Control flow
    Jump { target: usize },
    JumpIfFalse { cond: Reg, target: usize },
    JumpIfGe { lhs: Reg, rhs: Reg, target: usize },
    IncInt { reg: Reg },
    CallSub { target: usize },
    Ret,
}

/// Compiled register-machine bytecode for a [`BlueprintGraph`].
#[derive(Clone, Debug)]
pub struct BlueprintProgram {
    pub name: String,
    pub ops: Vec<BpOp>,
    pub register_count: usize,
    pub entry_points: HashMap<BpEvent, Vec<usize>>,
}

impl BlueprintProgram {
    pub fn entry_pcs(&self, event: &BpEvent) -> &[usize] {
        self.entry_points
            .get(event)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}

/// Validates and compiles a [`BlueprintGraph`] into a [`BlueprintProgram`].
pub fn compile_blueprint(graph: &BlueprintGraph) -> Result<BlueprintProgram, Vec<CompileDiagnostic>> {
    let mut diagnostics = Vec::new();
    let node_map: HashMap<NodeId, &BpNode> = graph.nodes.iter().map(|n| (n.id, n)).collect();

    // 1. Validate all edges (dangling refs, directions, type compatibility)
    let mut data_in_edges: HashMap<PinId, (NodeId, PinId)> = HashMap::new();
    let mut exec_out_edges: HashMap<PinId, NodeId> = HashMap::new();
    let mut pure_adj: HashMap<NodeId, Vec<NodeId>> = HashMap::new();

    for edge in &graph.edges {
        let Some(from_node) = node_map.get(&edge.from_node).copied() else {
            diagnostics.push(CompileDiagnostic {
                node: Some(edge.from_node),
                message: format!(
                    "Edge {} references missing source node {}",
                    edge.id.0, edge.from_node.0
                ),
            });
            continue;
        };
        let Some(to_node) = node_map.get(&edge.to_node).copied() else {
            diagnostics.push(CompileDiagnostic {
                node: Some(edge.to_node),
                message: format!(
                    "Edge {} references missing target node {}",
                    edge.id.0, edge.to_node.0
                ),
            });
            continue;
        };

        let from_pin = from_node
            .outputs
            .iter()
            .chain(from_node.inputs.iter())
            .find(|p| p.id == edge.from_pin);
        let Some(from_pin) = from_pin else {
            diagnostics.push(CompileDiagnostic {
                node: Some(from_node.id),
                message: format!(
                    "Edge {} references dangling source pin {} on node {}",
                    edge.id.0, edge.from_pin.0, from_node.id.0
                ),
            });
            continue;
        };

        let to_pin = to_node
            .inputs
            .iter()
            .chain(to_node.outputs.iter())
            .find(|p| p.id == edge.to_pin);
        let Some(to_pin) = to_pin else {
            diagnostics.push(CompileDiagnostic {
                node: Some(to_node.id),
                message: format!(
                    "Edge {} references dangling target pin {} on node {}",
                    edge.id.0, edge.to_pin.0, to_node.id.0
                ),
            });
            continue;
        };

        if from_pin.direction != PinDirection::Output || to_pin.direction != PinDirection::Input {
            diagnostics.push(CompileDiagnostic {
                node: Some(from_node.id),
                message: format!(
                    "Edge {} has invalid direction {:?} -> {:?} (expected Output -> Input)",
                    edge.id.0, from_pin.direction, to_pin.direction
                ),
            });
            continue;
        }

        if !is_connection_type_compatible(&from_node.kind, from_pin, &to_node.kind, to_pin) {
            diagnostics.push(CompileDiagnostic {
                node: Some(to_node.id),
                message: format!(
                    "Pin type mismatch on edge {}: {}.{} ({}) -> {}.{} ({})",
                    edge.id.0,
                    from_node.kind.title(),
                    from_pin.name,
                    from_pin.pin_type,
                    to_node.kind.title(),
                    to_pin.name,
                    to_pin.pin_type
                ),
            });
            continue;
        }

        if from_pin.pin_type == PinType::Exec {
            exec_out_edges.insert(edge.from_pin, edge.to_node);
        } else {
            if data_in_edges.contains_key(&edge.to_pin) {
                diagnostics.push(CompileDiagnostic {
                    node: Some(to_node.id),
                    message: format!(
                        "Input pin {}.{} has multiple incoming data edges",
                        to_node.kind.title(),
                        to_pin.name
                    ),
                });
            }
            data_in_edges.insert(edge.to_pin, (edge.from_node, edge.from_pin));
            pure_adj.entry(edge.from_node).or_default().push(edge.to_node);
        }
    }

    // 2. Detect pure data cycles across the entire graph (3-color DFS)
    detect_data_cycles(&graph.nodes, &node_map, &pure_adj, &mut diagnostics);

    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }

    // 3. Emit bytecode
    let mut compiler = Compiler {
        node_map,
        data_in_edges,
        exec_out_edges,
        ops: Vec::new(),
        next_reg: 0,
        compiled_exec: HashMap::new(),
        deferred_calls: VecDeque::new(),
        event_output_regs: HashMap::new(),
        loop_index_regs: HashMap::new(),
    };

    // Pre-allocate persistent registers for event outputs and ForLoop index pins
    for node in &graph.nodes {
        match &node.kind {
            BpNodeKind::EventOnUpdate => {
                let r = compiler.alloc_reg();
                compiler
                    .event_output_regs
                    .insert((node.id, "DeltaTime".to_string()), r);
            }
            BpNodeKind::EventOnCollision => {
                let r = compiler.alloc_reg();
                compiler
                    .event_output_regs
                    .insert((node.id, "Other".to_string()), r);
            }
            BpNodeKind::EventOnSignal { .. } => {
                let r = compiler.alloc_reg();
                compiler
                    .event_output_regs
                    .insert((node.id, "Value".to_string()), r);
            }
            BpNodeKind::ForLoop => {
                let r = compiler.alloc_reg();
                compiler.loop_index_regs.insert(node.id, r);
            }
            _ => {}
        }
    }

    let mut entry_points: HashMap<BpEvent, Vec<usize>> = HashMap::new();

    for node in &graph.nodes {
        let event = match &node.kind {
            BpNodeKind::EventOnStart => BpEvent::OnStart,
            BpNodeKind::EventOnUpdate => BpEvent::OnUpdate,
            BpNodeKind::EventOnCollision => BpEvent::OnCollision,
            BpNodeKind::EventOnSignal { signal_name } => BpEvent::OnSignal(signal_name.clone()),
            _ => continue,
        };

        let entry_pc = compiler.ops.len();
        entry_points.entry(event).or_default().push(entry_pc);

        match &node.kind {
            BpNodeKind::EventOnUpdate => {
                let dst = compiler.event_output_regs[&(node.id, "DeltaTime".to_string())];
                compiler.ops.push(BpOp::LoadEventDelta { dst });
            }
            BpNodeKind::EventOnCollision => {
                let dst = compiler.event_output_regs[&(node.id, "Other".to_string())];
                compiler.ops.push(BpOp::LoadEventEntity { dst });
            }
            BpNodeKind::EventOnSignal { .. } => {
                let dst = compiler.event_output_regs[&(node.id, "Value".to_string())];
                compiler.ops.push(BpOp::LoadEventSignalValue { dst });
            }
            _ => {}
        }

        if let Some(exec_pin) = node.output_pin("Exec") {
            if let Some(&target) = compiler.exec_out_edges.get(&exec_pin.id) {
                compiler.compile_exec_chain(target);
            } else {
                compiler.ops.push(BpOp::Ret);
            }
        } else {
            compiler.ops.push(BpOp::Ret);
        }
    }

    // Compile deferred Sequence/ForLoop subroutine targets and patch their CallSub sites
    while let Some((call_pc, target_node)) = compiler.deferred_calls.pop_front() {
        let target_pc = if let Some(&existing_pc) = compiler.compiled_exec.get(&target_node) {
            existing_pc
        } else {
            let pc = compiler.ops.len();
            compiler.compile_exec_chain(target_node);
            pc
        };
        if let Some(BpOp::CallSub { target }) = compiler.ops.get_mut(call_pc) {
            *target = target_pc;
        }
    }

    Ok(BlueprintProgram {
        name: graph.name.clone(),
        ops: compiler.ops,
        register_count: compiler.next_reg as usize,
        entry_points,
    })
}

fn detect_data_cycles(
    nodes: &[BpNode],
    node_map: &HashMap<NodeId, &BpNode>,
    adj: &HashMap<NodeId, Vec<NodeId>>,
    diagnostics: &mut Vec<CompileDiagnostic>,
) {
    #[derive(Copy, Clone, PartialEq, Eq)]
    enum Color {
        White,
        Gray,
        Black,
    }

    let mut color: HashMap<NodeId, Color> = nodes.iter().map(|n| (n.id, Color::White)).collect();

    fn dfs(
        u: NodeId,
        node_map: &HashMap<NodeId, &BpNode>,
        adj: &HashMap<NodeId, Vec<NodeId>>,
        color: &mut HashMap<NodeId, Color>,
        diagnostics: &mut Vec<CompileDiagnostic>,
    ) {
        color.insert(u, Color::Gray);
        if let Some(neighbors) = adj.get(&u) {
            for &v in neighbors {
                match color.get(&v).copied().unwrap_or(Color::White) {
                    Color::Gray => {
                        let title = node_map
                            .get(&v)
                            .map(|n| n.kind.title())
                            .unwrap_or("Unknown");
                        diagnostics.push(CompileDiagnostic {
                            node: Some(v),
                            message: format!(
                                "Pure data cycle detected involving node {} ({})",
                                v.0, title
                            ),
                        });
                    }
                    Color::White => dfs(v, node_map, adj, color, diagnostics),
                    Color::Black => {}
                }
            }
        }
        color.insert(u, Color::Black);
    }

    for node in nodes {
        if color.get(&node.id).copied() == Some(Color::White) {
            dfs(node.id, node_map, adj, &mut color, diagnostics);
        }
    }
}

struct Compiler<'a> {
    node_map: HashMap<NodeId, &'a BpNode>,
    data_in_edges: HashMap<PinId, (NodeId, PinId)>,
    exec_out_edges: HashMap<PinId, NodeId>,
    ops: Vec<BpOp>,
    next_reg: Reg,
    compiled_exec: HashMap<NodeId, usize>,
    deferred_calls: VecDeque<(usize, NodeId)>,
    event_output_regs: HashMap<(NodeId, String), Reg>,
    loop_index_regs: HashMap<NodeId, Reg>,
}

impl<'a> Compiler<'a> {
    fn alloc_reg(&mut self) -> Reg {
        let r = self.next_reg;
        self.next_reg += 1;
        r
    }

    fn emit(&mut self, op: BpOp) -> usize {
        let pc = self.ops.len();
        self.ops.push(op);
        pc
    }

    fn load_default(&mut self, pin_type: PinType, override_val: Option<ScriptValue>) -> Reg {
        let dst = self.alloc_reg();
        let value = override_val.unwrap_or(match pin_type {
            PinType::Bool => ScriptValue::Bool(false),
            PinType::Int => ScriptValue::Int(0),
            PinType::Float => ScriptValue::Float(0.0),
            PinType::Vec2 => ScriptValue::Vec2(glam::Vec2::ZERO),
            PinType::Vec3 => ScriptValue::Vec3(Vec3::ZERO),
            PinType::String => ScriptValue::String(String::new()),
            PinType::Entity => ScriptValue::Entity(uuid::Uuid::nil()),
            PinType::Exec => ScriptValue::None,
        });
        self.emit(BpOp::LoadConst { dst, value });
        dst
    }

    fn eval_input(
        &mut self,
        node: &BpNode,
        pin_name: &str,
        default_override: Option<ScriptValue>,
        memo: &mut HashMap<PinId, Reg>,
    ) -> Reg {
        let Some(pin) = node.input_pin(pin_name) else {
            return self.load_default(PinType::Float, default_override);
        };
        if let Some(&(src_node_id, src_pin_id)) = self.data_in_edges.get(&pin.id) {
            self.eval_output_pin(src_node_id, src_pin_id, memo)
        } else {
            self.load_default(pin.pin_type, default_override)
        }
    }

    fn eval_output_pin(
        &mut self,
        node_id: NodeId,
        pin_id: PinId,
        memo: &mut HashMap<PinId, Reg>,
    ) -> Reg {
        if let Some(&reg) = memo.get(&pin_id) {
            return reg;
        }
        let node = self.node_map[&node_id];
        let pin_name = node
            .outputs
            .iter()
            .find(|p| p.id == pin_id)
            .map(|p| p.name.as_str())
            .unwrap_or("");

        // Persistent output registers on Event and ForLoop nodes
        if let Some(&reg) = self
            .event_output_regs
            .get(&(node_id, pin_name.to_string()))
        {
            memo.insert(pin_id, reg);
            return reg;
        }
        if matches!(node.kind, BpNodeKind::ForLoop) && pin_name == "Index" {
            let reg = self.loop_index_regs[&node_id];
            memo.insert(pin_id, reg);
            return reg;
        }

        let cache = |node: &BpNode, name: &str, reg: Reg, memo: &mut HashMap<PinId, Reg>| {
            if let Some(pid) = node.output_pin_id(name) {
                memo.insert(pid, reg);
            }
        };

        match &node.kind {
            BpNodeKind::ConstFloat(v) => {
                let dst = self.alloc_reg();
                self.emit(BpOp::LoadConst {
                    dst,
                    value: ScriptValue::Float(*v),
                });
                cache(node, "Value", dst, memo);
            }
            BpNodeKind::ConstInt(v) => {
                let dst = self.alloc_reg();
                self.emit(BpOp::LoadConst {
                    dst,
                    value: ScriptValue::Int(*v),
                });
                cache(node, "Value", dst, memo);
            }
            BpNodeKind::ConstBool(v) => {
                let dst = self.alloc_reg();
                self.emit(BpOp::LoadConst {
                    dst,
                    value: ScriptValue::Bool(*v),
                });
                cache(node, "Value", dst, memo);
            }
            BpNodeKind::ConstVec3(v) => {
                let dst = self.alloc_reg();
                self.emit(BpOp::LoadConst {
                    dst,
                    value: ScriptValue::Vec3(*v),
                });
                cache(node, "Value", dst, memo);
            }
            BpNodeKind::ConstString(s) => {
                let dst = self.alloc_reg();
                self.emit(BpOp::LoadConst {
                    dst,
                    value: ScriptValue::String(s.clone()),
                });
                cache(node, "Value", dst, memo);
            }
            BpNodeKind::GetVar(name) => {
                let dst = self.alloc_reg();
                self.emit(BpOp::GetVar {
                    dst,
                    name: name.clone(),
                });
                cache(node, "Value", dst, memo);
            }
            BpNodeKind::GetElapsedTime => {
                let dst = self.alloc_reg();
                self.emit(BpOp::GetElapsedTime { dst });
                cache(node, "Time", dst, memo);
            }
            BpNodeKind::GetDeltaTime => {
                let dst = self.alloc_reg();
                self.emit(BpOp::GetDeltaTime { dst });
                cache(node, "Delta", dst, memo);
            }
            BpNodeKind::GetPosition => {
                let dst = self.alloc_reg();
                self.emit(BpOp::GetPosition { dst });
                cache(node, "Position", dst, memo);
            }
            BpNodeKind::GetInputKey => {
                let key = self.eval_input(node, "Key", None, memo);
                let dst = self.alloc_reg();
                self.emit(BpOp::GetInputKey { dst, key });
                cache(node, "Down", dst, memo);
            }
            BpNodeKind::Add => {
                let a = self.eval_input(node, "A", None, memo);
                let b = self.eval_input(node, "B", None, memo);
                let dst = self.alloc_reg();
                self.emit(BpOp::Add { dst, a, b });
                cache(node, "Result", dst, memo);
            }
            BpNodeKind::Sub => {
                let a = self.eval_input(node, "A", None, memo);
                let b = self.eval_input(node, "B", None, memo);
                let dst = self.alloc_reg();
                self.emit(BpOp::Sub { dst, a, b });
                cache(node, "Result", dst, memo);
            }
            BpNodeKind::Mul => {
                let a = self.eval_input(node, "A", None, memo);
                let b = self.eval_input(node, "B", None, memo);
                let dst = self.alloc_reg();
                self.emit(BpOp::Mul { dst, a, b });
                cache(node, "Result", dst, memo);
            }
            BpNodeKind::Div => {
                let a = self.eval_input(node, "A", None, memo);
                let b = self.eval_input(node, "B", None, memo);
                let dst = self.alloc_reg();
                self.emit(BpOp::Div { dst, a, b });
                cache(node, "Result", dst, memo);
            }
            BpNodeKind::Sin => {
                let x = self.eval_input(node, "X", None, memo);
                let dst = self.alloc_reg();
                self.emit(BpOp::Sin { dst, x });
                cache(node, "Result", dst, memo);
            }
            BpNodeKind::Cos => {
                let x = self.eval_input(node, "X", None, memo);
                let dst = self.alloc_reg();
                self.emit(BpOp::Cos { dst, x });
                cache(node, "Result", dst, memo);
            }
            BpNodeKind::Lerp => {
                let a = self.eval_input(node, "A", None, memo);
                let b = self.eval_input(node, "B", None, memo);
                let t = self.eval_input(node, "T", None, memo);
                let dst = self.alloc_reg();
                self.emit(BpOp::Lerp { dst, a, b, t });
                cache(node, "Result", dst, memo);
            }
            BpNodeKind::Clamp => {
                let value = self.eval_input(node, "Value", None, memo);
                let min = self.eval_input(node, "Min", Some(ScriptValue::Float(0.0)), memo);
                let max = self.eval_input(node, "Max", Some(ScriptValue::Float(1.0)), memo);
                let dst = self.alloc_reg();
                self.emit(BpOp::Clamp {
                    dst,
                    value,
                    min,
                    max,
                });
                cache(node, "Result", dst, memo);
            }
            BpNodeKind::CompareGt => {
                let a = self.eval_input(node, "A", None, memo);
                let b = self.eval_input(node, "B", None, memo);
                let dst = self.alloc_reg();
                self.emit(BpOp::CompareGt { dst, a, b });
                cache(node, "Result", dst, memo);
            }
            BpNodeKind::CompareLt => {
                let a = self.eval_input(node, "A", None, memo);
                let b = self.eval_input(node, "B", None, memo);
                let dst = self.alloc_reg();
                self.emit(BpOp::CompareLt { dst, a, b });
                cache(node, "Result", dst, memo);
            }
            BpNodeKind::CompareEq => {
                let a = self.eval_input(node, "A", None, memo);
                let b = self.eval_input(node, "B", None, memo);
                let dst = self.alloc_reg();
                self.emit(BpOp::CompareEq { dst, a, b });
                cache(node, "Result", dst, memo);
            }
            BpNodeKind::Vec3Make => {
                let x = self.eval_input(node, "X", None, memo);
                let y = self.eval_input(node, "Y", None, memo);
                let z = self.eval_input(node, "Z", None, memo);
                let dst = self.alloc_reg();
                self.emit(BpOp::Vec3Make { dst, x, y, z });
                cache(node, "Vec", dst, memo);
            }
            BpNodeKind::Vec3Break => {
                let vec = self.eval_input(node, "Vec", None, memo);
                let x = self.alloc_reg();
                let y = self.alloc_reg();
                let z = self.alloc_reg();
                self.emit(BpOp::Vec3Break { vec, x, y, z });
                cache(node, "X", x, memo);
                cache(node, "Y", y, memo);
                cache(node, "Z", z, memo);
            }
            BpNodeKind::Vec3Add => {
                let a = self.eval_input(node, "A", None, memo);
                let b = self.eval_input(node, "B", None, memo);
                let dst = self.alloc_reg();
                self.emit(BpOp::Vec3Add { dst, a, b });
                cache(node, "Result", dst, memo);
            }
            BpNodeKind::Vec3Scale => {
                let vec = self.eval_input(node, "Vec", None, memo);
                let scale = self.eval_input(node, "Scale", Some(ScriptValue::Float(1.0)), memo);
                let dst = self.alloc_reg();
                self.emit(BpOp::Vec3Scale { dst, vec, scale });
                cache(node, "Result", dst, memo);
            }
            // Exec nodes have no pure outputs other than persistent Event/ForLoop regs above.
            _ => {
                let dst = self.load_default(PinType::Float, None);
                memo.insert(pin_id, dst);
            }
        }

        memo.get(&pin_id).copied().unwrap_or(0)
    }

    fn exec_target(&self, node: &BpNode, pin_name: &str) -> Option<NodeId> {
        let pin = node.output_pin(pin_name)?;
        self.exec_out_edges.get(&pin.id).copied()
    }

    fn compile_exec_chain(&mut self, node_id: NodeId) {
        if let Some(&existing_pc) = self.compiled_exec.get(&node_id) {
            self.emit(BpOp::Jump {
                target: existing_pc,
            });
            return;
        }

        let start_pc = self.ops.len();
        self.compiled_exec.insert(node_id, start_pc);

        let node = self.node_map[&node_id];
        let mut memo = HashMap::new();

        match &node.kind {
            BpNodeKind::Branch => {
                let cond = self.eval_input(node, "Cond", None, &mut memo);
                let jz_pc = self.emit(BpOp::JumpIfFalse { cond, target: 0 });
                if let Some(true_target) = self.exec_target(node, "True") {
                    self.compile_exec_chain(true_target);
                } else {
                    self.emit(BpOp::Ret);
                }
                let false_pc = self.ops.len();
                if let Some(BpOp::JumpIfFalse { target, .. }) = self.ops.get_mut(jz_pc) {
                    *target = false_pc;
                }
                if let Some(false_target) = self.exec_target(node, "False") {
                    self.compile_exec_chain(false_target);
                } else {
                    self.emit(BpOp::Ret);
                }
            }
            BpNodeKind::Sequence => {
                for pin_name in ["Then 0", "Then 1", "Then 2"] {
                    if let Some(target_node) = self.exec_target(node, pin_name) {
                        let call_pc = self.emit(BpOp::CallSub { target: 0 });
                        self.deferred_calls.push_back((call_pc, target_node));
                    }
                }
                self.emit(BpOp::Ret);
            }
            BpNodeKind::ForLoop => {
                let start = self.eval_input(node, "Start", Some(ScriptValue::Int(0)), &mut memo);
                let end = self.eval_input(node, "End", Some(ScriptValue::Int(0)), &mut memo);
                let idx_reg = self.loop_index_regs[&node_id];
                self.emit(BpOp::Copy {
                    dst: idx_reg,
                    src: start,
                });

                let loop_head = self.ops.len();
                let exit_jump = self.emit(BpOp::JumpIfGe {
                    lhs: idx_reg,
                    rhs: end,
                    target: 0,
                });

                if let Some(body_target) = self.exec_target(node, "Loop Body") {
                    let call_pc = self.emit(BpOp::CallSub { target: 0 });
                    self.deferred_calls.push_back((call_pc, body_target));
                }

                self.emit(BpOp::IncInt { reg: idx_reg });
                self.emit(BpOp::Jump { target: loop_head });

                let completed_pc = self.ops.len();
                if let Some(BpOp::JumpIfGe { target, .. }) = self.ops.get_mut(exit_jump) {
                    *target = completed_pc;
                }
                if let Some(completed_target) = self.exec_target(node, "Completed") {
                    self.compile_exec_chain(completed_target);
                } else {
                    self.emit(BpOp::Ret);
                }
            }
            BpNodeKind::SetVar(name) => {
                let src = self.eval_input(node, "Value", None, &mut memo);
                self.emit(BpOp::SetVar {
                    name: name.clone(),
                    src,
                });
                self.compile_next_exec(node);
            }
            BpNodeKind::SetPosition => {
                let pos = self.eval_input(node, "Position", None, &mut memo);
                self.emit(BpOp::SetPosition { pos });
                self.compile_next_exec(node);
            }
            BpNodeKind::TranslateEntity => {
                let delta = self.eval_input(node, "Delta", None, &mut memo);
                self.emit(BpOp::TranslateEntity { delta });
                self.compile_next_exec(node);
            }
            BpNodeKind::RotateEntity => {
                let euler_deg = self.eval_input(node, "EulerDeg", None, &mut memo);
                self.emit(BpOp::RotateEntity { euler_deg });
                self.compile_next_exec(node);
            }
            BpNodeKind::SetScale => {
                let scale =
                    self.eval_input(node, "Scale", Some(ScriptValue::Vec3(Vec3::ONE)), &mut memo);
                self.emit(BpOp::SetScale { scale });
                self.compile_next_exec(node);
            }
            BpNodeKind::ApplyImpulse => {
                let impulse = self.eval_input(node, "Impulse", None, &mut memo);
                self.emit(BpOp::ApplyImpulse { impulse });
                self.compile_next_exec(node);
            }
            BpNodeKind::EmitSignal => {
                let name = self.eval_input(node, "Name", None, &mut memo);
                let value = self.eval_input(node, "Value", None, &mut memo);
                self.emit(BpOp::EmitSignal { name, value });
                self.compile_next_exec(node);
            }
            BpNodeKind::PrintLog => {
                let message = self.eval_input(node, "Message", None, &mut memo);
                self.emit(BpOp::PrintLog { message });
                self.compile_next_exec(node);
            }
            _ => {
                self.emit(BpOp::Ret);
            }
        }
    }

    fn compile_next_exec(&mut self, node: &BpNode) {
        if let Some(next) = self.exec_target(node, "Exec") {
            self.compile_exec_chain(next);
        } else {
            self.emit(BpOp::Ret);
        }
    }
}
