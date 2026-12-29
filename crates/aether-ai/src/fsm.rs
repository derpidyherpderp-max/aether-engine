use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::behavior_tree::{BbValue, Blackboard, BlackboardCmp};
use crate::error::{load_ron_file, save_ron_file, AiError};

/// Unique identifier for a state inside an [`FsmAsset`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct FsmStateId(pub u32);

/// A single state in a finite state machine asset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FsmState {
    pub id: FsmStateId,
    pub name: String,
    pub color: [f32; 4],
    pub editor_pos: [f32; 2],
    pub on_enter_anim: Option<String>,
    pub on_enter_signal: Option<String>,
}

/// Conditional prioritized transition between two FSM states.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FsmTransition {
    pub from: FsmStateId,
    pub to: FsmStateId,
    pub key: String,
    pub cmp: BlackboardCmp,
    pub value: BbValue,
    pub priority: i32,
}

/// Serializable finite state machine graph asset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FsmAsset {
    pub name: String,
    pub initial_state: FsmStateId,
    pub states: Vec<FsmState>,
    pub transitions: Vec<FsmTransition>,
}

impl FsmAsset {
    /// Saves the FSM to a `.fsm.ron` file.
    pub fn save_ron(&self, path: impl AsRef<Path>) -> Result<(), AiError> {
        save_ron_file(self, path.as_ref())
    }

    /// Loads an FSM from a `.fsm.ron` file.
    pub fn load_ron(path: impl AsRef<Path>) -> Result<Self, AiError> {
        load_ron_file(path.as_ref())
    }

    /// Looks up a state definition by ID.
    pub fn state(&self, id: FsmStateId) -> Option<&FsmState> {
        self.states.iter().find(|s| s.id == id)
    }

    /// Creates a preset NPC Guardian FSM with Idle, Patrol, Investigate, and Alert states.
    pub fn preset_npc_guardian() -> Self {
        let idle = FsmStateId(1);
        let patrol = FsmStateId(2);
        let investigate = FsmStateId(3);
        let alert = FsmStateId(4);

        Self {
            name: "NpcGuardian".to_string(),
            initial_state: idle,
            states: vec![
                FsmState {
                    id: idle,
                    name: "Idle".to_string(),
                    color: [0.35, 0.55, 0.85, 1.0],
                    editor_pos: [80.0, 180.0],
                    on_enter_anim: Some("Idle".to_string()),
                    on_enter_signal: None,
                },
                FsmState {
                    id: patrol,
                    name: "Patrol".to_string(),
                    color: [0.22, 0.76, 0.48, 1.0],
                    editor_pos: [320.0, 180.0],
                    on_enter_anim: Some("Walk".to_string()),
                    on_enter_signal: Some("fsm_patrol".to_string()),
                },
                FsmState {
                    id: investigate,
                    name: "Investigate".to_string(),
                    color: [0.95, 0.68, 0.18, 1.0],
                    editor_pos: [560.0, 80.0],
                    on_enter_anim: Some("LookAround".to_string()),
                    on_enter_signal: Some("fsm_investigate".to_string()),
                },
                FsmState {
                    id: alert,
                    name: "Alert".to_string(),
                    color: [0.92, 0.24, 0.24, 1.0],
                    editor_pos: [560.0, 290.0],
                    on_enter_anim: Some("Run".to_string()),
                    on_enter_signal: Some("fsm_alert".to_string()),
                },
            ],
            transitions: vec![
                // High-priority transitions to Alert
                FsmTransition {
                    from: idle,
                    to: alert,
                    key: "alerted".to_string(),
                    cmp: BlackboardCmp::Eq,
                    value: BbValue::Bool(true),
                    priority: 10,
                },
                FsmTransition {
                    from: patrol,
                    to: alert,
                    key: "alerted".to_string(),
                    cmp: BlackboardCmp::Eq,
                    value: BbValue::Bool(true),
                    priority: 10,
                },
                FsmTransition {
                    from: investigate,
                    to: alert,
                    key: "alerted".to_string(),
                    cmp: BlackboardCmp::Eq,
                    value: BbValue::Bool(true),
                    priority: 10,
                },
                // Medium-priority transitions to Investigate
                FsmTransition {
                    from: idle,
                    to: investigate,
                    key: "heard_noise".to_string(),
                    cmp: BlackboardCmp::Eq,
                    value: BbValue::Bool(true),
                    priority: 5,
                },
                FsmTransition {
                    from: patrol,
                    to: investigate,
                    key: "heard_noise".to_string(),
                    cmp: BlackboardCmp::Eq,
                    value: BbValue::Bool(true),
                    priority: 5,
                },
                // Normal patrol loop transitions
                FsmTransition {
                    from: idle,
                    to: patrol,
                    key: "patrol_active".to_string(),
                    cmp: BlackboardCmp::Eq,
                    value: BbValue::Bool(true),
                    priority: 1,
                },
                FsmTransition {
                    from: patrol,
                    to: idle,
                    key: "patrol_active".to_string(),
                    cmp: BlackboardCmp::Eq,
                    value: BbValue::Bool(false),
                    priority: 1,
                },
                // Calm-down transitions
                FsmTransition {
                    from: investigate,
                    to: patrol,
                    key: "heard_noise".to_string(),
                    cmp: BlackboardCmp::Eq,
                    value: BbValue::Bool(false),
                    priority: 2,
                },
                FsmTransition {
                    from: alert,
                    to: investigate,
                    key: "alerted".to_string(),
                    cmp: BlackboardCmp::Eq,
                    value: BbValue::Bool(false),
                    priority: 2,
                },
            ],
        }
    }
}

/// Per-agent runtime state for an [`FsmAsset`].
#[derive(Clone, Debug, PartialEq)]
pub struct FsmInstance {
    pub current_state: FsmStateId,
    pub time_in_state: f32,
}

impl FsmInstance {
    /// Creates a new instance starting at `asset.initial_state`.
    pub fn new(asset: &FsmAsset) -> Self {
        Self {
            current_state: asset.initial_state,
            time_in_state: 0.0,
        }
    }
}

/// Steps the FSM by `dt` seconds and triggers the highest-priority satisfied transition.
///
/// Returns `Some((old_state, new_state))` when a state transition occurs.
pub fn tick_fsm(
    asset: &FsmAsset,
    instance: &mut FsmInstance,
    bb: &Blackboard,
    dt: f32,
) -> Option<(FsmStateId, FsmStateId)> {
    let safe_dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
    instance.time_in_state += safe_dt;

    let mut chosen: Option<&FsmTransition> = None;
    for tr in &asset.transitions {
        if tr.from != instance.current_state || tr.to == instance.current_state {
            continue;
        }
        if !asset.states.iter().any(|s| s.id == tr.to) {
            continue;
        }
        if !bb.compare(&tr.key, tr.cmp, &tr.value) {
            continue;
        }
        if chosen.is_none_or(|best| tr.priority > best.priority) {
            chosen = Some(tr);
        }
    }

    if let Some(tr) = chosen {
        let prev = instance.current_state;
        instance.current_state = tr.to;
        instance.time_in_state = 0.0;
        Some((prev, tr.to))
    } else {
        None
    }
}
