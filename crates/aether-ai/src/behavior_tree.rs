use std::collections::{HashMap, HashSet};
use std::path::Path;

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::error::{load_ron_file, save_ron_file, AiError};

/// Typed value stored in an AI [`Blackboard`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BbValue {
    Bool(bool),
    Int(i64),
    Float(f32),
    Str(String),
    Vec3(Vec3),
    Waypoints(Vec<Vec3>),
}

/// Comparison operator used by behavior tree guards, checks, and FSM transitions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlackboardCmp {
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
}

/// Shared key-value memory consumed by behavior trees and finite state machines.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Blackboard {
    values: HashMap<String, BbValue>,
}

impl Blackboard {
    /// Creates an empty blackboard.
    pub fn new() -> Self {
        Self {
            values: HashMap::new(),
        }
    }

    /// Reads a value by key.
    pub fn get(&self, key: &str) -> Option<&BbValue> {
        self.values.get(key)
    }

    /// Inserts or replaces a value under `key`.
    pub fn set(&mut self, key: impl Into<String>, value: BbValue) {
        self.values.insert(key.into(), value);
    }

    /// Removes and returns the value stored under `key`, if any.
    pub fn remove(&mut self, key: &str) -> Option<BbValue> {
        self.values.remove(key)
    }

    /// Returns a read-only reference to all blackboard entries.
    pub fn entries(&self) -> &HashMap<String, BbValue> {
        &self.values
    }

    /// Compares the value stored at `key` against `val` using `cmp`.
    ///
    /// Returns `false` if `key` is absent or if the types are incompatible.
    pub fn compare(&self, key: &str, cmp: BlackboardCmp, val: &BbValue) -> bool {
        let Some(lhs) = self.values.get(key) else {
            return false;
        };
        compare_values(lhs, cmp, val)
    }
}

fn compare_values(lhs: &BbValue, cmp: BlackboardCmp, rhs: &BbValue) -> bool {
    match (lhs, rhs) {
        (BbValue::Bool(a), BbValue::Bool(b)) => match cmp {
            BlackboardCmp::Eq => a == b,
            BlackboardCmp::Ne => a != b,
            BlackboardCmp::Gt => a > b,
            BlackboardCmp::Ge => a >= b,
            BlackboardCmp::Lt => a < b,
            BlackboardCmp::Le => a <= b,
        },
        (BbValue::Int(a), BbValue::Int(b)) => match cmp {
            BlackboardCmp::Eq => a == b,
            BlackboardCmp::Ne => a != b,
            BlackboardCmp::Gt => a > b,
            BlackboardCmp::Ge => a >= b,
            BlackboardCmp::Lt => a < b,
            BlackboardCmp::Le => a <= b,
        },
        (BbValue::Float(a), BbValue::Float(b)) => compare_f64(*a as f64, cmp, *b as f64),
        (BbValue::Int(a), BbValue::Float(b)) => compare_f64(*a as f64, cmp, *b as f64),
        (BbValue::Float(a), BbValue::Int(b)) => compare_f64(*a as f64, cmp, *b as f64),
        (BbValue::Str(a), BbValue::Str(b)) => match cmp {
            BlackboardCmp::Eq => a == b,
            BlackboardCmp::Ne => a != b,
            BlackboardCmp::Gt => a > b,
            BlackboardCmp::Ge => a >= b,
            BlackboardCmp::Lt => a < b,
            BlackboardCmp::Le => a <= b,
        },
        (BbValue::Vec3(a), BbValue::Vec3(b)) => match cmp {
            BlackboardCmp::Eq => a.distance_squared(*b) <= 1e-6,
            BlackboardCmp::Ne => a.distance_squared(*b) > 1e-6,
            _ => false,
        },
        (BbValue::Waypoints(a), BbValue::Waypoints(b)) => match cmp {
            BlackboardCmp::Eq => a == b,
            BlackboardCmp::Ne => a != b,
            _ => false,
        },
        _ => false,
    }
}

#[inline]
fn compare_f64(a: f64, cmp: BlackboardCmp, b: f64) -> bool {
    if a.is_nan() || b.is_nan() {
        return false;
    }
    match cmp {
        BlackboardCmp::Eq => (a - b).abs() <= 1e-5,
        BlackboardCmp::Ne => (a - b).abs() > 1e-5,
        BlackboardCmp::Gt => a > b,
        BlackboardCmp::Ge => a >= b,
        BlackboardCmp::Lt => a < b,
        BlackboardCmp::Le => a <= b,
    }
}

/// Result status returned by ticking a behavior tree node.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BtStatus {
    Running,
    Success,
    Failure,
}

/// Unique node identifier inside a [`BehaviorTreeAsset`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BtNodeId(pub u32);

/// Behavior tree node kind covering composites, decorators, and leaves.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BtNodeKind {
    // Composites
    Selector,
    Sequence,
    Parallel {
        success_threshold: usize,
    },
    // Decorators
    Inverter,
    /// Repeats its child `count` times (`0` repeats indefinitely until failure).
    Repeater {
        count: u32,
    },
    Cooldown {
        secs: f32,
    },
    Succeeder,
    ConditionGuard {
        key: String,
        cmp: BlackboardCmp,
        value: BbValue,
    },
    // Leaves
    CheckBlackboard {
        key: String,
        cmp: BlackboardCmp,
        value: BbValue,
    },
    SetBlackboard {
        key: String,
        value: BbValue,
    },
    Wait {
        duration: f32,
    },
    MoveToTarget {
        target_key: String,
        arrival_dist: f32,
    },
    PatrolWaypoints {
        waypoints_key: String,
        loop_patrol: bool,
    },
    SetAnimState {
        state_name: String,
    },
    EmitSignal {
        signal_name: String,
    },
    LogMessage {
        message: String,
    },
}

/// A single node in a serializable [`BehaviorTreeAsset`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BtNode {
    pub id: BtNodeId,
    pub name: String,
    pub kind: BtNodeKind,
    pub children: Vec<BtNodeId>,
    pub editor_pos: [f32; 2],
}

/// Serializable behavior tree graph asset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BehaviorTreeAsset {
    pub name: String,
    pub root: BtNodeId,
    pub nodes: Vec<BtNode>,
}

impl BehaviorTreeAsset {
    /// Saves the behavior tree to a `.bt.ron` file.
    pub fn save_ron(&self, path: impl AsRef<Path>) -> Result<(), AiError> {
        save_ron_file(self, path.as_ref())
    }

    /// Loads a behavior tree from a `.bt.ron` file.
    pub fn load_ron(path: impl AsRef<Path>) -> Result<Self, AiError> {
        load_ron_file(path.as_ref())
    }

    /// Validates root existence, unique node IDs, child references, and acyclicity.
    pub fn validate(&self) -> Result<(), AiError> {
        let mut by_id: HashMap<BtNodeId, &BtNode> = HashMap::with_capacity(self.nodes.len());
        for node in &self.nodes {
            if by_id.insert(node.id, node).is_some() {
                return Err(AiError::InvalidBehaviorTree(format!(
                    "duplicate node id {}",
                    node.id.0
                )));
            }
        }

        if !by_id.contains_key(&self.root) {
            return Err(AiError::InvalidBehaviorTree(format!(
                "root node {} does not exist",
                self.root.0
            )));
        }

        for node in &self.nodes {
            for &child in &node.children {
                if !by_id.contains_key(&child) {
                    return Err(AiError::InvalidBehaviorTree(format!(
                        "node {} references missing child {}",
                        node.id.0, child.0
                    )));
                }
            }
        }

        // 3-color DFS: 0 = unvisited, 1 = visiting, 2 = visited.
        let mut state: HashMap<BtNodeId, u8> = HashMap::with_capacity(self.nodes.len());
        fn dfs(
            id: BtNodeId,
            by_id: &HashMap<BtNodeId, &BtNode>,
            state: &mut HashMap<BtNodeId, u8>,
        ) -> Result<(), AiError> {
            match state.get(&id).copied().unwrap_or(0) {
                1 => {
                    return Err(AiError::InvalidBehaviorTree(format!(
                        "cycle detected at node {}",
                        id.0
                    )));
                }
                2 => return Ok(()),
                _ => {}
            }
            state.insert(id, 1);
            if let Some(node) = by_id.get(&id) {
                for &child in &node.children {
                    dfs(child, by_id, state)?;
                }
            }
            state.insert(id, 2);
            Ok(())
        }

        dfs(self.root, &by_id, &mut state)?;
        Ok(())
    }

    /// Returns a ready-to-use guard behavior tree with alert, investigate, and patrol branches.
    pub fn preset_patrol_guard() -> Self {
        Self {
            name: "PatrolGuard".to_string(),
            root: BtNodeId(1),
            nodes: vec![
                BtNode {
                    id: BtNodeId(1),
                    name: "Guard Root".to_string(),
                    kind: BtNodeKind::Selector,
                    children: vec![BtNodeId(2), BtNodeId(7), BtNodeId(12)],
                    editor_pos: [420.0, 40.0],
                },
                // Alert branch
                BtNode {
                    id: BtNodeId(2),
                    name: "Alert Response".to_string(),
                    kind: BtNodeKind::Sequence,
                    children: vec![BtNodeId(3), BtNodeId(4), BtNodeId(5), BtNodeId(6)],
                    editor_pos: [120.0, 170.0],
                },
                BtNode {
                    id: BtNodeId(3),
                    name: "Is Alerted?".to_string(),
                    kind: BtNodeKind::CheckBlackboard {
                        key: "alerted".to_string(),
                        cmp: BlackboardCmp::Eq,
                        value: BbValue::Bool(true),
                    },
                    children: vec![],
                    editor_pos: [20.0, 310.0],
                },
                BtNode {
                    id: BtNodeId(4),
                    name: "Anim Run".to_string(),
                    kind: BtNodeKind::SetAnimState {
                        state_name: "Run".to_string(),
                    },
                    children: vec![],
                    editor_pos: [120.0, 310.0],
                },
                BtNode {
                    id: BtNodeId(5),
                    name: "Signal Alert".to_string(),
                    kind: BtNodeKind::EmitSignal {
                        signal_name: "guard_alert".to_string(),
                    },
                    children: vec![],
                    editor_pos: [220.0, 310.0],
                },
                BtNode {
                    id: BtNodeId(6),
                    name: "Chase Target".to_string(),
                    kind: BtNodeKind::MoveToTarget {
                        target_key: "target_pos".to_string(),
                        arrival_dist: 1.0,
                    },
                    children: vec![],
                    editor_pos: [320.0, 310.0],
                },
                // Investigate branch
                BtNode {
                    id: BtNodeId(7),
                    name: "Investigate".to_string(),
                    kind: BtNodeKind::Sequence,
                    children: vec![BtNodeId(8), BtNodeId(10), BtNodeId(11)],
                    editor_pos: [450.0, 170.0],
                },
                BtNode {
                    id: BtNodeId(8),
                    name: "Heard Noise?".to_string(),
                    kind: BtNodeKind::ConditionGuard {
                        key: "heard_noise".to_string(),
                        cmp: BlackboardCmp::Eq,
                        value: BbValue::Bool(true),
                    },
                    children: vec![BtNodeId(9)],
                    editor_pos: [420.0, 310.0],
                },
                BtNode {
                    id: BtNodeId(9),
                    name: "Pause & Listen".to_string(),
                    kind: BtNodeKind::Wait { duration: 1.5 },
                    children: vec![],
                    editor_pos: [420.0, 440.0],
                },
                BtNode {
                    id: BtNodeId(10),
                    name: "Anim LookAround".to_string(),
                    kind: BtNodeKind::SetAnimState {
                        state_name: "LookAround".to_string(),
                    },
                    children: vec![],
                    editor_pos: [540.0, 310.0],
                },
                BtNode {
                    id: BtNodeId(11),
                    name: "Clear Noise".to_string(),
                    kind: BtNodeKind::SetBlackboard {
                        key: "heard_noise".to_string(),
                        value: BbValue::Bool(false),
                    },
                    children: vec![],
                    editor_pos: [660.0, 310.0],
                },
                // Patrol branch
                BtNode {
                    id: BtNodeId(12),
                    name: "Patrol Loop".to_string(),
                    kind: BtNodeKind::Sequence,
                    children: vec![BtNodeId(13), BtNodeId(14), BtNodeId(15)],
                    editor_pos: [780.0, 170.0],
                },
                BtNode {
                    id: BtNodeId(13),
                    name: "Anim Walk".to_string(),
                    kind: BtNodeKind::SetAnimState {
                        state_name: "Walk".to_string(),
                    },
                    children: vec![],
                    editor_pos: [760.0, 310.0],
                },
                BtNode {
                    id: BtNodeId(14),
                    name: "Walk Waypoints".to_string(),
                    kind: BtNodeKind::PatrolWaypoints {
                        waypoints_key: "patrol_points".to_string(),
                        loop_patrol: true,
                    },
                    children: vec![],
                    editor_pos: [880.0, 310.0],
                },
                BtNode {
                    id: BtNodeId(15),
                    name: "Idle Wait".to_string(),
                    kind: BtNodeKind::Wait { duration: 1.0 },
                    children: vec![],
                    editor_pos: [1000.0, 310.0],
                },
            ],
        }
    }
}

/// Side-effect command emitted by behavior tree leaf execution.
#[derive(Clone, Debug, PartialEq)]
pub enum BtCommand {
    MoveTo(Vec3),
    SetAnim(String),
    EmitSignal(String),
    Log(String),
}

/// Per-agent runtime execution state for a [`BehaviorTreeAsset`].
#[derive(Clone, Debug, Default)]
pub struct BtInstance {
    pub node_statuses: HashMap<BtNodeId, BtStatus>,
    pub active_nodes: Vec<BtNodeId>,
    wait_timers: HashMap<BtNodeId, f32>,
    repeat_counts: HashMap<BtNodeId, u32>,
    cooldown_remaining: HashMap<BtNodeId, f32>,
    patrol_indices: HashMap<BtNodeId, usize>,
    running_child: HashMap<BtNodeId, usize>,
}

impl BtInstance {
    /// Creates a fresh behavior tree runtime instance.
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets all node statuses, timers, counters, cooldowns, and patrol state.
    pub fn reset(&mut self) {
        self.node_statuses.clear();
        self.active_nodes.clear();
        self.wait_timers.clear();
        self.repeat_counts.clear();
        self.cooldown_remaining.clear();
        self.patrol_indices.clear();
        self.running_child.clear();
    }
}

/// Evaluates `asset` for one tick and returns the root status alongside emitted commands.
pub fn tick_behavior_tree(
    asset: &BehaviorTreeAsset,
    instance: &mut BtInstance,
    bb: &mut Blackboard,
    dt: f32,
    agent_pos: Vec3,
) -> (BtStatus, Vec<BtCommand>) {
    let safe_dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };

    // Advance active cooldown timers before evaluating the tree.
    instance.cooldown_remaining.retain(|_, rem| {
        *rem -= safe_dt;
        *rem > 0.0
    });
    instance.active_nodes.clear();

    let by_id: HashMap<BtNodeId, &BtNode> = asset.nodes.iter().map(|n| (n.id, n)).collect();
    let mut commands = Vec::new();
    let mut visiting = HashSet::new();

    let status = eval_node(
        asset.root,
        &by_id,
        instance,
        bb,
        safe_dt,
        agent_pos,
        &mut commands,
        &mut visiting,
    );
    (status, commands)
}

#[allow(clippy::too_many_arguments)]
fn eval_node(
    id: BtNodeId,
    by_id: &HashMap<BtNodeId, &BtNode>,
    instance: &mut BtInstance,
    bb: &mut Blackboard,
    dt: f32,
    agent_pos: Vec3,
    commands: &mut Vec<BtCommand>,
    visiting: &mut HashSet<BtNodeId>,
) -> BtStatus {
    let Some(node) = by_id.get(&id).copied() else {
        instance.node_statuses.insert(id, BtStatus::Failure);
        return BtStatus::Failure;
    };
    if !visiting.insert(id) {
        instance.node_statuses.insert(id, BtStatus::Failure);
        return BtStatus::Failure;
    }

    instance.active_nodes.push(id);

    let status = match &node.kind {
        BtNodeKind::Selector => {
            let mut result = BtStatus::Failure;
            for &child in &node.children {
                let s = eval_node(child, by_id, instance, bb, dt, agent_pos, commands, visiting);
                if s != BtStatus::Failure {
                    result = s;
                    break;
                }
            }
            result
        }
        BtNodeKind::Sequence => {
            let start = instance.running_child.get(&id).copied().unwrap_or(0);
            let mut aborted = false;
            // Re-check earlier condition nodes so higher-level state changes abort cleanly.
            for &child in node.children.iter().take(start) {
                if let Some(child_node) = by_id.get(&child) {
                    let is_cond = match &child_node.kind {
                        BtNodeKind::CheckBlackboard { key, cmp, value } => {
                            Some(bb.compare(key, *cmp, value))
                        }
                        BtNodeKind::ConditionGuard { key, cmp, value } => {
                            Some(bb.compare(key, *cmp, value))
                        }
                        _ => None,
                    };
                    if is_cond == Some(false) {
                        instance.node_statuses.insert(child, BtStatus::Failure);
                        instance.running_child.remove(&id);
                        aborted = true;
                        break;
                    }
                }
            }

            if aborted {
                BtStatus::Failure
            } else {
                let mut result = BtStatus::Success;
                for (i, &child) in node.children.iter().enumerate().skip(start) {
                    let s =
                        eval_node(child, by_id, instance, bb, dt, agent_pos, commands, visiting);
                    match s {
                        BtStatus::Running => {
                            instance.running_child.insert(id, i);
                            result = BtStatus::Running;
                            break;
                        }
                        BtStatus::Failure => {
                            instance.running_child.remove(&id);
                            result = BtStatus::Failure;
                            break;
                        }
                        BtStatus::Success => {}
                    }
                }
                if result == BtStatus::Success {
                    instance.running_child.remove(&id);
                }
                result
            }
        }
        BtNodeKind::Parallel { success_threshold } => {
            if node.children.is_empty() {
                BtStatus::Success
            } else {
                let threshold = (*success_threshold).max(1).min(node.children.len());
                let mut successes = 0usize;
                let mut failures = 0usize;
                for &child in &node.children {
                    match eval_node(child, by_id, instance, bb, dt, agent_pos, commands, visiting) {
                        BtStatus::Success => successes += 1,
                        BtStatus::Failure => failures += 1,
                        BtStatus::Running => {}
                    }
                }
                if successes >= threshold {
                    BtStatus::Success
                } else if node.children.len() - failures < threshold {
                    BtStatus::Failure
                } else {
                    BtStatus::Running
                }
            }
        }
        BtNodeKind::Inverter => match node.children.first() {
            Some(&child) => {
                match eval_node(child, by_id, instance, bb, dt, agent_pos, commands, visiting) {
                    BtStatus::Success => BtStatus::Failure,
                    BtStatus::Failure => BtStatus::Success,
                    BtStatus::Running => BtStatus::Running,
                }
            }
            None => BtStatus::Failure,
        },
        BtNodeKind::Repeater { count } => match node.children.first() {
            Some(&child) => {
                let s = eval_node(child, by_id, instance, bb, dt, agent_pos, commands, visiting);
                match s {
                    BtStatus::Running => BtStatus::Running,
                    BtStatus::Failure => {
                        instance.repeat_counts.remove(&id);
                        BtStatus::Failure
                    }
                    BtStatus::Success => {
                        if *count == 0 {
                            BtStatus::Running
                        } else {
                            let done = instance.repeat_counts.entry(id).or_insert(0);
                            *done += 1;
                            if *done >= *count {
                                instance.repeat_counts.remove(&id);
                                BtStatus::Success
                            } else {
                                BtStatus::Running
                            }
                        }
                    }
                }
            }
            None => BtStatus::Success,
        },
        BtNodeKind::Cooldown { secs } => {
            if instance.cooldown_remaining.get(&id).copied().unwrap_or(0.0) > 0.0 {
                BtStatus::Failure
            } else if let Some(&child) = node.children.first() {
                let s = eval_node(child, by_id, instance, bb, dt, agent_pos, commands, visiting);
                if s != BtStatus::Running && *secs > 0.0 {
                    instance.cooldown_remaining.insert(id, *secs);
                }
                s
            } else {
                BtStatus::Failure
            }
        }
        BtNodeKind::Succeeder => match node.children.first() {
            Some(&child) => {
                match eval_node(child, by_id, instance, bb, dt, agent_pos, commands, visiting) {
                    BtStatus::Running => BtStatus::Running,
                    BtStatus::Success | BtStatus::Failure => BtStatus::Success,
                }
            }
            None => BtStatus::Success,
        },
        BtNodeKind::ConditionGuard { key, cmp, value } => {
            if bb.compare(key, *cmp, value) {
                match node.children.first() {
                    Some(&child) => eval_node(
                        child, by_id, instance, bb, dt, agent_pos, commands, visiting,
                    ),
                    None => BtStatus::Success,
                }
            } else {
                BtStatus::Failure
            }
        }
        BtNodeKind::CheckBlackboard { key, cmp, value } => {
            if bb.compare(key, *cmp, value) {
                BtStatus::Success
            } else {
                BtStatus::Failure
            }
        }
        BtNodeKind::SetBlackboard { key, value } => {
            bb.set(key.clone(), value.clone());
            BtStatus::Success
        }
        BtNodeKind::Wait { duration } => {
            let elapsed = instance.wait_timers.entry(id).or_insert(0.0);
            *elapsed += dt;
            if *elapsed >= duration.max(0.0) {
                instance.wait_timers.remove(&id);
                BtStatus::Success
            } else {
                BtStatus::Running
            }
        }
        BtNodeKind::MoveToTarget {
            target_key,
            arrival_dist,
        } => match bb.get(target_key) {
            Some(BbValue::Vec3(target)) => {
                if agent_pos.distance(*target) <= arrival_dist.max(0.0) {
                    BtStatus::Success
                } else {
                    commands.push(BtCommand::MoveTo(*target));
                    BtStatus::Running
                }
            }
            _ => BtStatus::Failure,
        },
        BtNodeKind::PatrolWaypoints {
            waypoints_key,
            loop_patrol,
        } => match bb.get(waypoints_key) {
            Some(BbValue::Waypoints(points)) if !points.is_empty() => {
                let mut idx = instance.patrol_indices.get(&id).copied().unwrap_or(0);
                if idx >= points.len() {
                    if *loop_patrol {
                        idx = 0;
                    } else {
                        return finish_node(id, BtStatus::Success, instance, visiting);
                    }
                }
                const WAYPOINT_REACH_DIST: f32 = 0.6;
                let mut completed_non_loop = false;
                let mut guard_steps = 0usize;
                while agent_pos.distance(points[idx]) <= WAYPOINT_REACH_DIST
                    && guard_steps < points.len()
                {
                    guard_steps += 1;
                    idx += 1;
                    if idx >= points.len() {
                        if *loop_patrol {
                            idx = 0;
                        } else {
                            completed_non_loop = true;
                            break;
                        }
                    }
                }
                instance.patrol_indices.insert(id, idx);
                if completed_non_loop {
                    BtStatus::Success
                } else {
                    commands.push(BtCommand::MoveTo(points[idx]));
                    BtStatus::Running
                }
            }
            _ => BtStatus::Failure,
        },
        BtNodeKind::SetAnimState { state_name } => {
            commands.push(BtCommand::SetAnim(state_name.clone()));
            BtStatus::Success
        }
        BtNodeKind::EmitSignal { signal_name } => {
            commands.push(BtCommand::EmitSignal(signal_name.clone()));
            BtStatus::Success
        }
        BtNodeKind::LogMessage { message } => {
            commands.push(BtCommand::Log(message.clone()));
            BtStatus::Success
        }
    };

    finish_node(id, status, instance, visiting)
}

#[inline]
fn finish_node(
    id: BtNodeId,
    status: BtStatus,
    instance: &mut BtInstance,
    visiting: &mut HashSet<BtNodeId>,
) -> BtStatus {
    visiting.remove(&id);
    instance.node_statuses.insert(id, status);
    status
}
