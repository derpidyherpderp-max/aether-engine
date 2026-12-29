//! AI & NavMesh Studio panel with Behavior Tree node-graph canvas, FSM state graph,
//! live Blackboard inspector, and NavMesh bake / crowd steering tools.

use std::path::Path;

use aether_ai::{
    bake_navmesh, tick_behavior_tree, tick_fsm, BbValue, BehaviorTreeAsset, Blackboard, BtInstance,
    BtNode, BtNodeId, BtNodeKind, BtStatus, CrowdManager, FsmAsset, FsmInstance, FsmStateId,
    NavBuildConfig, NavMesh,
};
use aether_assets::MeshData;
use aether_terrain::TerrainAsset;
use egui::epaint::CubicBezierShape;
use egui::{
    Align2, Button, Color32, CornerRadius, DragValue, FontId, Pos2, Rect, RichText, ScrollArea,
    Sense, Slider, Stroke, StrokeKind, TextEdit,
};
use glam::Vec3;

use crate::state::EditorApp;
use crate::theme;

/// Active sub-mode inside the AI & NavMesh panel.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum AiPanelMode {
    #[default]
    BehaviorTree,
    Fsm,
    NavMesh,
}

/// Template kinds available from the `+ Add Node` button in the Behavior Tree toolbar.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum BtAddKind {
    Selector,
    Sequence,
    Inverter,
    #[default]
    Wait,
    SetAnimState,
    EmitSignal,
    LogMessage,
}

impl BtAddKind {
    const ALL: [Self; 7] = [
        Self::Selector,
        Self::Sequence,
        Self::Inverter,
        Self::Wait,
        Self::SetAnimState,
        Self::EmitSignal,
        Self::LogMessage,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Selector => "Selector",
            Self::Sequence => "Sequence",
            Self::Inverter => "Inverter",
            Self::Wait => "Wait",
            Self::SetAnimState => "Set Anim",
            Self::EmitSignal => "Emit Signal",
            Self::LogMessage => "Log Message",
        }
    }

    fn into_node_kind(self) -> BtNodeKind {
        match self {
            Self::Selector => BtNodeKind::Selector,
            Self::Sequence => BtNodeKind::Sequence,
            Self::Inverter => BtNodeKind::Inverter,
            Self::Wait => BtNodeKind::Wait { duration: 1.0 },
            Self::SetAnimState => BtNodeKind::SetAnimState {
                state_name: "Idle".to_string(),
            },
            Self::EmitSignal => BtNodeKind::EmitSignal {
                signal_name: "ai_event".to_string(),
            },
            Self::LogMessage => BtNodeKind::LogMessage {
                message: "AI tick".to_string(),
            },
        }
    }
}

/// Editor state for Behavior Tree, FSM, Blackboard, NavMesh baking, and Crowd steering.
pub struct AiEditorState {
    pub mode: AiPanelMode,
    pub bt: BehaviorTreeAsset,
    pub bt_path: String,
    pub bt_instance: BtInstance,
    pub bt_selected_node: Option<BtNodeId>,
    pub bt_pan: egui::Vec2,
    pub bt_zoom: f32,
    pub bt_dragging_node: Option<BtNodeId>,
    pub bt_last_status: Option<BtStatus>,
    pub bt_last_commands: Vec<String>,
    pub bt_tick_count: u64,
    pub bt_dirty: bool,
    pub add_node_kind: BtAddKind,

    pub fsm: FsmAsset,
    pub fsm_path: String,
    pub fsm_instance: FsmInstance,
    pub fsm_selected_state: Option<FsmStateId>,
    pub fsm_pan: egui::Vec2,
    pub fsm_zoom: f32,
    pub fsm_dragging_state: Option<FsmStateId>,
    pub fsm_last_transition: Option<String>,
    pub fsm_dirty: bool,

    pub blackboard: Blackboard,
    pub new_bb_key: String,
    pub new_bb_value: String,

    pub navmesh: NavMesh,
    pub navmesh_path: String,
    pub nav_config: NavBuildConfig,
    pub nav_debug_mesh: Option<MeshData>,
    pub nav_dirty: bool,
    pub nav_y_offset: f32,
    pub crowd: CrowdManager,
    pub crowd_sim_running: bool,
    pub status_msg: String,
}

impl Default for AiEditorState {
    fn default() -> Self {
        let bt = BehaviorTreeAsset::preset_patrol_guard();
        let bt_selected_node = Some(bt.root);
        let fsm = FsmAsset::preset_npc_guardian();
        let fsm_instance = FsmInstance::new(&fsm);
        let fsm_selected_state = Some(fsm.initial_state);

        let mut blackboard = Blackboard::new();
        blackboard.set("alerted", BbValue::Bool(false));
        blackboard.set("heard_noise", BbValue::Bool(false));
        blackboard.set("patrol_active", BbValue::Bool(true));
        blackboard.set("target_pos", BbValue::Vec3(Vec3::new(6.0, 0.0, -4.0)));
        blackboard.set(
            "patrol_points",
            BbValue::Waypoints(vec![
                Vec3::new(-8.0, 0.0, -4.0),
                Vec3::new(8.0, 0.0, -4.0),
                Vec3::new(8.0, 0.0, 6.0),
                Vec3::new(-8.0, 0.0, 6.0),
            ]),
        );

        let mut state = Self {
            mode: AiPanelMode::BehaviorTree,
            bt,
            bt_path: "ai/patrol_guard.bt.ron".to_string(),
            bt_instance: BtInstance::new(),
            bt_selected_node,
            bt_pan: egui::vec2(14.0, 22.0),
            bt_zoom: 0.56,
            bt_dragging_node: None,
            bt_last_status: None,
            bt_last_commands: Vec::new(),
            bt_tick_count: 0,
            bt_dirty: false,
            add_node_kind: BtAddKind::Wait,
            fsm,
            fsm_path: "ai/npc_guardian.fsm.ron".to_string(),
            fsm_instance,
            fsm_selected_state,
            fsm_pan: egui::vec2(24.0, 24.0),
            fsm_zoom: 0.95,
            fsm_dragging_state: None,
            fsm_last_transition: None,
            fsm_dirty: false,
            blackboard,
            new_bb_key: String::new(),
            new_bb_value: "true".to_string(),
            navmesh: NavMesh::default(),
            navmesh_path: "nav/world.navmesh.ron".to_string(),
            nav_config: NavBuildConfig::default(),
            nav_debug_mesh: None,
            nav_dirty: true,
            nav_y_offset: 0.25,
            crowd: CrowdManager::new(),
            crowd_sim_running: false,
            status_msg: "AI & NavMesh studio ready".to_string(),
        };
        // Run one initial tick so nodes immediately show live status glow.
        state.step_bt(0.1);
        state
    }
}

impl AiEditorState {
    /// Executes one Behavior Tree tick against the live Blackboard and records commands.
    pub fn step_bt(&mut self, dt: f32) -> BtStatus {
        let (status, cmds) = tick_behavior_tree(
            &self.bt,
            &mut self.bt_instance,
            &mut self.blackboard,
            dt,
            Vec3::ZERO,
        );
        self.bt_last_status = Some(status);
        self.bt_tick_count += 1;
        self.bt_last_commands = cmds.into_iter().map(|c| format!("{c:?}")).collect();
        self.status_msg = format!("BT tick #{}: {status:?}", self.bt_tick_count);
        status
    }

    /// Resets Behavior Tree runtime statuses, timers, and command history.
    pub fn reset_bt(&mut self) {
        self.bt_instance.reset();
        self.bt_last_status = None;
        self.bt_last_commands.clear();
        self.bt_tick_count = 0;
        self.status_msg = "BT instance reset".to_string();
    }

    /// Adds a new node to the Behavior Tree, attaching it under `parent` if specified/composite.
    pub fn add_bt_node(&mut self, parent: Option<BtNodeId>, kind: BtAddKind) -> BtNodeId {
        let next_id = self
            .bt
            .nodes
            .iter()
            .map(|n| n.id.0)
            .max()
            .unwrap_or(0)
            + 1;
        let new_id = BtNodeId(next_id);
        let target_parent = parent.or(self.bt_selected_node).or(Some(self.bt.root));
        let mut editor_pos = [120.0, 260.0];
        if let Some(pid) = target_parent {
            if let Some(pnode) = self.bt.nodes.iter_mut().find(|n| n.id == pid) {
                let offset_x = pnode.children.len() as f32 * 165.0 - 40.0;
                editor_pos = [pnode.editor_pos[0] + offset_x, pnode.editor_pos[1] + 108.0];
                if is_parent_kind(&pnode.kind) {
                    pnode.children.push(new_id);
                }
            }
        }
        self.bt.nodes.push(BtNode {
            id: new_id,
            name: format!("{} #{next_id}", kind.label()),
            kind: kind.into_node_kind(),
            children: Vec::new(),
            editor_pos,
        });
        self.bt_selected_node = Some(new_id);
        self.bt_dirty = true;
        self.status_msg = format!("Added BT node #{next_id} ({})", kind.label());
        new_id
    }

    /// Advances the FSM by `dt` seconds against the live Blackboard.
    pub fn step_fsm(&mut self, dt: f32) -> Option<(FsmStateId, FsmStateId)> {
        let transition = tick_fsm(&self.fsm, &mut self.fsm_instance, &self.blackboard, dt);
        if let Some((from, to)) = transition {
            let fn_name = self
                .fsm
                .state(from)
                .map(|s| s.name.as_str())
                .unwrap_or("?");
            let tn_name = self
                .fsm
                .state(to)
                .map(|s| s.name.as_str())
                .unwrap_or("?");
            let msg = format!("{fn_name} → {tn_name}");
            self.fsm_last_transition = Some(msg.clone());
            self.status_msg = format!("FSM: {msg}");
        }
        transition
    }

    /// Resets the FSM back to its initial state.
    pub fn reset_fsm(&mut self) {
        self.fsm_instance = FsmInstance::new(&self.fsm);
        self.fsm_last_transition = None;
        self.status_msg = "FSM reset to initial state".to_string();
    }

    /// Current FSM state display name.
    pub fn current_fsm_state_name(&self) -> &str {
        self.fsm
            .state(self.fsm_instance.current_state)
            .map(|s| s.name.as_str())
            .unwrap_or("Idle")
    }

    /// Bakes a NavMesh directly from terrain heightmap triangles (striding optionally for speed).
    pub fn bake_navmesh_from_terrain(&mut self, terrain: &TerrainAsset, stride: usize) {
        let s = stride.max(1);
        let w = terrain.width as usize;
        let d = terrain.depth as usize;
        let mut tris = Vec::new();
        let mut iz = 0usize;
        while iz + s < d {
            let nz = (iz + s).min(d - 1);
            let mut ix = 0usize;
            while ix + s < w {
                let nx = (ix + s).min(w - 1);
                let p00 = terrain.vertex_xz(ix, iz);
                let p10 = terrain.vertex_xz(nx, iz);
                let p01 = terrain.vertex_xz(ix, nz);
                let p11 = terrain.vertex_xz(nx, nz);
                let v00 = Vec3::new(p00.x, terrain.sample_height(p00.x, p00.y), p00.y);
                let v10 = Vec3::new(p10.x, terrain.sample_height(p10.x, p10.y), p10.y);
                let v01 = Vec3::new(p01.x, terrain.sample_height(p01.x, p01.y), p01.y);
                let v11 = Vec3::new(p11.x, terrain.sample_height(p11.x, p11.y), p11.y);
                // +Y CCW winding
                tris.push((v00, v01, v11));
                tris.push((v00, v11, v10));
                ix += s;
            }
            iz += s;
        }
        self.navmesh = bake_navmesh(&tris, &self.nav_config);
        self.rebuild_nav_debug_mesh();
        self.seed_demo_crowd_agents();
        self.status_msg = format!("Baked {} nav polygons", self.navmesh.polygons.len());
    }

    /// Rebuilds the cached cyan debug overlay mesh from the current `NavMesh`.
    pub fn rebuild_nav_debug_mesh(&mut self) {
        self.nav_debug_mesh = (!self.navmesh.polygons.is_empty())
            .then(|| self.navmesh.build_navmesh_debug_mesh(self.nav_y_offset));
        self.nav_dirty = true;
    }

    /// Loads a `.navmesh.ron` file from disk if present.
    pub fn load_navmesh_ron(&mut self, abs_path: &Path, rel_path: String) -> bool {
        if let Ok(nav) = NavMesh::load_ron(abs_path) {
            self.navmesh = nav;
            self.navmesh_path = rel_path;
            self.rebuild_nav_debug_mesh();
            self.seed_demo_crowd_agents();
            self.status_msg = format!("Loaded {} ({} polys)", self.navmesh_path, self.navmesh.polygons.len());
            true
        } else {
            false
        }
    }

    /// Loads a `.bt.ron` file from disk if present.
    pub fn load_bt_ron(&mut self, abs_path: &Path, rel_path: String) -> bool {
        if let Ok(bt) = BehaviorTreeAsset::load_ron(abs_path) {
            self.bt = bt;
            self.bt_path = rel_path;
            self.bt_selected_node = Some(self.bt.root);
            self.bt_instance.reset();
            self.bt_dirty = false;
            self.step_bt(0.1);
            true
        } else {
            false
        }
    }

    /// Loads a `.fsm.ron` file from disk if present.
    pub fn load_fsm_ron(&mut self, abs_path: &Path, rel_path: String) -> bool {
        if let Ok(fsm) = FsmAsset::load_ron(abs_path) {
            self.fsm_instance = FsmInstance::new(&fsm);
            self.fsm_selected_state = Some(fsm.initial_state);
            self.fsm = fsm;
            self.fsm_path = rel_path;
            self.fsm_dirty = false;
            true
        } else {
            false
        }
    }

    /// Seeds a few demo crowd agents onto the navmesh if none are present.
    pub fn seed_demo_crowd_agents(&mut self) {
        if !self.crowd.agents().is_empty() || self.navmesh.polygons.is_empty() {
            return;
        }
        let step = (self.navmesh.polygons.len() / 4).max(1);
        for i in 0..3 {
            let poly = &self.navmesh.polygons[(i * step) % self.navmesh.polygons.len()];
            let id = self.crowd.add_agent(poly.center, 0.5, 3.8, 12.0);
            let goal_poly = &self.navmesh.polygons[((i * step) + self.navmesh.polygons.len() / 2) % self.navmesh.polygons.len()];
            let _ = self.crowd.set_agent_target(id, goal_poly.center, &self.navmesh);
        }
    }
}

fn is_parent_kind(kind: &BtNodeKind) -> bool {
    matches!(
        kind,
        BtNodeKind::Selector
            | BtNodeKind::Sequence
            | BtNodeKind::Parallel { .. }
            | BtNodeKind::Inverter
            | BtNodeKind::Repeater { .. }
            | BtNodeKind::Cooldown { .. }
            | BtNodeKind::Succeeder
            | BtNodeKind::ConditionGuard { .. }
    )
}

fn node_category_color(kind: &BtNodeKind) -> (&'static str, Color32) {
    match kind {
        BtNodeKind::Selector | BtNodeKind::Sequence | BtNodeKind::Parallel { .. } => {
            ("COMPOSITE", theme::ACCENT_CYAN)
        }
        BtNodeKind::Inverter
        | BtNodeKind::Repeater { .. }
        | BtNodeKind::Cooldown { .. }
        | BtNodeKind::Succeeder
        | BtNodeKind::ConditionGuard { .. } => ("DECORATOR", theme::ACCENT_VIOLET),
        BtNodeKind::CheckBlackboard { .. } | BtNodeKind::SetBlackboard { .. } => {
            ("BLACKBOARD", theme::ACCENT_AMBER)
        }
        _ => ("ACTION", theme::ACCENT_GREEN),
    }
}

fn status_glow_color(status: Option<BtStatus>) -> Option<Color32> {
    match status {
        Some(BtStatus::Running) => Some(theme::ACCENT_AMBER),
        Some(BtStatus::Success) => Some(theme::ACCENT_GREEN),
        Some(BtStatus::Failure) => Some(theme::ACCENT_RED),
        None => None,
    }
}

fn bt_kind_subtitle(kind: &BtNodeKind) -> String {
    match kind {
        BtNodeKind::Selector => "Selector".to_string(),
        BtNodeKind::Sequence => "Sequence".to_string(),
        BtNodeKind::Parallel { success_threshold } => format!("Parallel ({success_threshold})"),
        BtNodeKind::Inverter => "Inverter".to_string(),
        BtNodeKind::Repeater { count } => format!("Repeat ×{count}"),
        BtNodeKind::Cooldown { secs } => format!("Cooldown {secs:.1}s"),
        BtNodeKind::Succeeder => "Succeeder".to_string(),
        BtNodeKind::ConditionGuard { key, cmp, .. } => format!("Guard {key} {cmp:?}"),
        BtNodeKind::CheckBlackboard { key, cmp, .. } => format!("Check {key} {cmp:?}"),
        BtNodeKind::SetBlackboard { key, value } => format!("Set {key} = {value:?}"),
        BtNodeKind::Wait { duration } => format!("Wait {duration:.1}s"),
        BtNodeKind::MoveToTarget { target_key, .. } => format!("MoveTo {target_key}"),
        BtNodeKind::PatrolWaypoints { waypoints_key, .. } => format!("Patrol {waypoints_key}"),
        BtNodeKind::SetAnimState { state_name } => format!("Anim: {state_name}"),
        BtNodeKind::EmitSignal { signal_name } => format!("Signal: {signal_name}"),
        BtNodeKind::LogMessage { message } => format!("Log: {message}"),
    }
}

/// Renders the AI & NavMesh dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    // Sub-mode tabs + status header
    theme::header_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            theme::badge(ui, "AI", theme::ACCENT_VIOLET);
            for (mode, label) in [
                (AiPanelMode::BehaviorTree, "Behavior Tree"),
                (AiPanelMode::Fsm, "FSM"),
                (AiPanelMode::NavMesh, "NavMesh & Crowd"),
            ] {
                let active = app.ai_editor.mode == mode;
                let btn = Button::new(
                    RichText::new(label)
                        .size(11.0)
                        .strong()
                        .color(if active { Color32::WHITE } else { theme::TEXT_MUTED }),
                )
                .fill(if active {
                    theme::ACCENT_CYAN_DIM
                } else {
                    theme::BG_CARD
                })
                .stroke(Stroke::new(
                    1.0,
                    if active {
                        theme::ACCENT_CYAN
                    } else {
                        theme::BORDER_SUBTLE
                    },
                ));
                if ui.add(btn).clicked() {
                    app.ai_editor.mode = mode;
                }
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(&app.ai_editor.status_msg)
                        .size(10.0)
                        .color(theme::TEXT_MUTED),
                );
            });
        });
    });

    ui.add_space(4.0);

    match app.ai_editor.mode {
        AiPanelMode::BehaviorTree => show_bt_tab(app, ui),
        AiPanelMode::Fsm => show_fsm_tab(app, ui),
        AiPanelMode::NavMesh => show_navmesh_tab(app, ui),
    }
}

fn show_bt_tab(app: &mut EditorApp, ui: &mut egui::Ui) {
    let mut save_bt = false;

    ui.horizontal_wrapped(|ui| {
        egui::ComboBox::from_id_salt("bt_add_node_kind")
            .width(104.0)
            .selected_text(app.ai_editor.add_node_kind.label())
            .show_ui(ui, |ui| {
                for k in BtAddKind::ALL {
                    ui.selectable_value(&mut app.ai_editor.add_node_kind, k, k.label());
                }
            });
        if ui.small_button("+ Add Node").clicked() {
            let kind = app.ai_editor.add_node_kind;
            app.ai_editor.add_bt_node(None, kind);
        }
        if ui
            .add(
                Button::new(RichText::new("Step Tick").size(10.5).color(theme::ACCENT_GREEN))
                    .fill(theme::BG_CARD),
            )
            .clicked()
        {
            app.ai_editor.step_bt(0.25);
        }
        if ui.small_button("Reset").clicked() {
            app.ai_editor.reset_bt();
        }
        if ui.small_button("Save .bt.ron").clicked() {
            save_bt = true;
        }
        if let Some(st) = app.ai_editor.bt_last_status {
            let col = status_glow_color(Some(st)).unwrap_or(theme::TEXT_MUTED);
            theme::badge(ui, &format!("{st:?}"), col);
        }
        let valid = app.ai_editor.bt.validate().is_ok();
        theme::badge(
            ui,
            if valid { "VALID" } else { "INVALID" },
            if valid { theme::ACCENT_GREEN } else { theme::ACCENT_RED },
        );
    });

    if save_bt {
        let rel = app.ai_editor.bt_path.clone();
        let abs = app.assets.resolve_path(&rel);
        match app.ai_editor.bt.save_ron(&abs) {
            Ok(()) => {
                app.ai_editor.bt_dirty = false;
                let _ = app.assets.scan();
                app.set_toast(format!("Saved {rel}"));
            }
            Err(err) => app.console.error("ai", format!("BT save failed: {err}")),
        }
    }

    ui.add_space(4.0);
    let body_h = ui.available_height().max(160.0);
    let bb_w = (ui.available_width() * 0.28).clamp(200.0, 260.0);

    ui.horizontal_top(|ui| {
        let canvas_w = (ui.available_width() - bb_w - 10.0).max(200.0);
        show_bt_canvas(&mut app.ai_editor, ui, canvas_w, body_h);
        ui.add_space(4.0);
        show_blackboard_sidebar(&mut app.ai_editor, ui, bb_w, body_h, true);
    });
}

fn show_bt_canvas(state: &mut AiEditorState, ui: &mut egui::Ui, width: f32, height: f32) {
    let (rect, response) =
        ui.allocate_exact_size(egui::vec2(width, height), Sense::click_and_drag());
    let painter = ui.painter().with_clip_rect(rect);

    painter.rect_filled(rect, CornerRadius::same(5), theme::BG_BASE);
    draw_dot_grid(&painter, rect, state.bt_pan, 28.0 * state.bt_zoom);

    // Handle panning with middle mouse or dragging empty canvas.
    let zoom = state.bt_zoom;
    let pan = state.bt_pan;
    let to_screen = |p: [f32; 2]| -> Pos2 {
        Pos2::new(
            rect.left() + pan.x + p[0] * zoom,
            rect.top() + pan.y + p[1] * zoom,
        )
    };

    let node_w = 152.0 * zoom;
    let node_h = 58.0 * zoom;

    // Draw cubic Bézier parent -> child links.
    let pos_lookup: std::collections::HashMap<BtNodeId, [f32; 2]> = state
        .bt
        .nodes
        .iter()
        .map(|n| (n.id, n.editor_pos))
        .collect();
    for node in &state.bt.nodes {
        let start = to_screen([node.editor_pos[0], node.editor_pos[1]])
            + egui::vec2(node_w * 0.5, node_h);
        for &cid in &node.children {
            if let Some(&cpos) = pos_lookup.get(&cid) {
                let end = to_screen(cpos) + egui::vec2(node_w * 0.5, 0.0);
                let mid_y = ((end.y - start.y) * 0.55).max(26.0 * zoom);
                let ctrl1 = Pos2::new(start.x, start.y + mid_y);
                let ctrl2 = Pos2::new(end.x, end.y - mid_y);
                let is_active = state.bt_instance.active_nodes.contains(&cid);
                let col = if is_active {
                    status_glow_color(state.bt_instance.node_statuses.get(&cid).copied())
                        .unwrap_or(theme::ACCENT_CYAN)
                } else {
                    theme::BORDER_STRONG
                };
                let bezier = CubicBezierShape::from_points_stroke(
                    [start, ctrl1, ctrl2, end],
                    false,
                    Color32::TRANSPARENT,
                    Stroke::new(if is_active { 2.4 } else { 1.5 }, col),
                );
                painter.add(bezier);
            }
        }
    }

    // Track pointer interaction on nodes.
    let pointer_pos = ui.input(|i| i.pointer.interact_pos());
    let primary_pressed = ui.input(|i| i.pointer.primary_pressed());
    let primary_down = ui.input(|i| i.pointer.primary_down());
    let drag_delta = ui.input(|i| i.pointer.delta());

    if primary_pressed && response.hovered() {
        let mut hit = None;
        if let Some(pp) = pointer_pos {
            for node in state.bt.nodes.iter().rev() {
                let nr = Rect::from_min_size(to_screen(node.editor_pos), egui::vec2(node_w, node_h));
                if nr.contains(pp) {
                    hit = Some(node.id);
                    break;
                }
            }
        }
        if let Some(nid) = hit {
            state.bt_selected_node = Some(nid);
            state.bt_dragging_node = Some(nid);
        } else {
            state.bt_dragging_node = None;
        }
    }
    if primary_down && response.dragged() {
        if let Some(nid) = state.bt_dragging_node {
            if let Some(node) = state.bt.nodes.iter_mut().find(|n| n.id == nid) {
                node.editor_pos[0] += drag_delta.x / zoom;
                node.editor_pos[1] += drag_delta.y / zoom;
            }
        } else {
            state.bt_pan += drag_delta;
        }
    } else if !primary_down {
        state.bt_dragging_node = None;
    }

    // Draw node cards with color-coded headers and status glow borders.
    for node in &state.bt.nodes {
        let nr = Rect::from_min_size(to_screen(node.editor_pos), egui::vec2(node_w, node_h));
        let (cat, header_col) = node_category_color(&node.kind);
        let status = state.bt_instance.node_statuses.get(&node.id).copied();
        let glow = status_glow_color(status);
        let selected = state.bt_selected_node == Some(node.id);

        if let Some(gc) = glow {
            painter.rect_stroke(
                nr.expand(2.5),
                CornerRadius::same(7),
                Stroke::new(3.0, Color32::from_rgba_unmultiplied(gc.r(), gc.g(), gc.b(), 0x58)),
                StrokeKind::Outside,
            );
        }

        painter.rect_filled(nr, CornerRadius::same(5), theme::BG_CARD);
        let header_h = 19.0 * zoom;
        let header_rect = Rect::from_min_size(nr.min, egui::vec2(nr.width(), header_h));
        painter.rect_filled(
            header_rect,
            CornerRadius {
                nw: 5,
                ne: 5,
                sw: 0,
                se: 0,
            },
            Color32::from_rgba_unmultiplied(header_col.r(), header_col.g(), header_col.b(), 0x55),
        );
        let border_col = glow.unwrap_or(if selected {
            theme::ACCENT_CYAN
        } else {
            theme::BORDER_STRONG
        });
        painter.rect_stroke(
            nr,
            CornerRadius::same(5),
            Stroke::new(if selected || glow.is_some() { 1.8 } else { 1.0 }, border_col),
            StrokeKind::Inside,
        );

        painter.text(
            Pos2::new(header_rect.left() + 6.0, header_rect.center().y),
            Align2::LEFT_CENTER,
            cat,
            FontId::monospace((8.5 * zoom).clamp(7.0, 10.5)),
            header_col,
        );
        if let Some(st) = status {
            painter.circle_filled(
                Pos2::new(header_rect.right() - 8.0, header_rect.center().y),
                3.5 * zoom,
                status_glow_color(Some(st)).unwrap_or(theme::TEXT_MUTED),
            );
        }
        painter.text(
            Pos2::new(nr.left() + 6.0, header_rect.bottom() + 9.0 * zoom),
            Align2::LEFT_CENTER,
            &node.name,
            FontId::proportional((10.8 * zoom).clamp(8.5, 13.0)),
            theme::TEXT_PRIMARY,
        );
        painter.text(
            Pos2::new(nr.left() + 6.0, nr.bottom() - 10.0 * zoom),
            Align2::LEFT_CENTER,
            bt_kind_subtitle(&node.kind),
            FontId::monospace((8.8 * zoom).clamp(7.5, 10.5)),
            theme::TEXT_MUTED,
        );
    }

    painter.rect_stroke(
        rect,
        CornerRadius::same(5),
        Stroke::new(1.0, theme::BORDER_SUBTLE),
        StrokeKind::Inside,
    );
}

fn show_fsm_tab(app: &mut EditorApp, ui: &mut egui::Ui) {
    let mut save_fsm = false;
    ui.horizontal_wrapped(|ui| {
        if ui
            .add(
                Button::new(RichText::new("Step FSM").size(10.5).color(theme::ACCENT_GREEN))
                    .fill(theme::BG_CARD),
            )
            .clicked()
        {
            app.ai_editor.step_fsm(0.25);
        }
        if ui.small_button("Reset FSM").clicked() {
            app.ai_editor.reset_fsm();
        }
        if ui.small_button("Save .fsm.ron").clicked() {
            save_fsm = true;
        }
        theme::badge(
            ui,
            &format!("State: {}", app.ai_editor.current_fsm_state_name()),
            theme::ACCENT_CYAN,
        );
        if let Some(ref tr) = app.ai_editor.fsm_last_transition {
            theme::badge(ui, tr, theme::ACCENT_AMBER);
        }
    });

    if save_fsm {
        let rel = app.ai_editor.fsm_path.clone();
        let abs = app.assets.resolve_path(&rel);
        match app.ai_editor.fsm.save_ron(&abs) {
            Ok(()) => {
                app.ai_editor.fsm_dirty = false;
                let _ = app.assets.scan();
                app.set_toast(format!("Saved {rel}"));
            }
            Err(err) => app.console.error("ai", format!("FSM save failed: {err}")),
        }
    }

    ui.add_space(4.0);
    let body_h = ui.available_height().max(160.0);
    let bb_w = (ui.available_width() * 0.28).clamp(200.0, 260.0);
    let canvas_w = (ui.available_width() - bb_w - 10.0).max(200.0);

    ui.horizontal_top(|ui| {
        show_fsm_canvas(&mut app.ai_editor, ui, canvas_w, body_h);
        ui.add_space(4.0);
        show_blackboard_sidebar(&mut app.ai_editor, ui, bb_w, body_h, false);
    });
}

fn show_fsm_canvas(state: &mut AiEditorState, ui: &mut egui::Ui, width: f32, height: f32) {
    let (rect, response) =
        ui.allocate_exact_size(egui::vec2(width, height), Sense::click_and_drag());
    let painter = ui.painter().with_clip_rect(rect);
    painter.rect_filled(rect, CornerRadius::same(5), theme::BG_BASE);
    draw_dot_grid(&painter, rect, state.fsm_pan, 28.0 * state.fsm_zoom);

    let zoom = state.fsm_zoom;
    let pan = state.fsm_pan;
    let to_screen = |p: [f32; 2]| -> Pos2 {
        Pos2::new(
            rect.left() + pan.x + p[0] * zoom,
            rect.top() + pan.y + p[1] * zoom,
        )
    };
    let card_w = 138.0 * zoom;
    let card_h = 62.0 * zoom;

    // Transition arrows
    let centers: std::collections::HashMap<FsmStateId, Pos2> = state
        .fsm
        .states
        .iter()
        .map(|s| {
            (
                s.id,
                to_screen(s.editor_pos) + egui::vec2(card_w * 0.5, card_h * 0.5),
            )
        })
        .collect();

    for (idx, tr) in state.fsm.transitions.iter().enumerate() {
        let (Some(&a), Some(&b)) = (centers.get(&tr.from), centers.get(&tr.to)) else {
            continue;
        };
        let dir = (b - a).normalized();
        let perp = egui::vec2(-dir.y, dir.x);
        let curve = 22.0 * zoom * if idx % 2 == 0 { 1.0 } else { -1.0 };
        let start = a + dir * (card_w * 0.34);
        let end = b - dir * (card_w * 0.34);
        let ctrl = ((start.to_vec2() + end.to_vec2()) * 0.5 + perp * curve).to_pos2();
        let active = tr.from == state.fsm_instance.current_state;
        let col = if active {
            theme::ACCENT_CYAN
        } else {
            theme::BORDER_STRONG
        };
        painter.add(egui::epaint::QuadraticBezierShape::from_points_stroke(
            [start, ctrl, end],
            false,
            Color32::TRANSPARENT,
            Stroke::new(if active { 2.0 } else { 1.3 }, col),
        ));
        // Arrowhead
        let tip_dir = (end - ctrl).normalized();
        let tip_perp = egui::vec2(-tip_dir.y, tip_dir.x);
        painter.add(egui::Shape::convex_polygon(
            vec![
                end,
                end - tip_dir * 9.0 + tip_perp * 4.5,
                end - tip_dir * 9.0 - tip_perp * 4.5,
            ],
            col,
            Stroke::NONE,
        ));
        // Label pill near curve midpoint
        let mid = start.to_vec2() * 0.25 + ctrl.to_vec2() * 0.5 + end.to_vec2() * 0.25;
        let label_pos = mid.to_pos2();
        let g = painter.layout_no_wrap(
            format!("{} (p{})", tr.key, tr.priority),
            FontId::monospace(8.2),
            if active { theme::TEXT_PRIMARY } else { theme::TEXT_MUTED },
        );
        let lr = Rect::from_center_size(label_pos, g.size() + egui::vec2(6.0, 2.0));
        painter.rect_filled(lr, CornerRadius::same(3), Color32::from_rgba_unmultiplied(0x11, 0x14, 0x1B, 0xDC));
        painter.galley(lr.min + egui::vec2(3.0, 1.0), g, theme::TEXT_PRIMARY);
    }

    // Drag states or pan canvas
    let pointer_pos = ui.input(|i| i.pointer.interact_pos());
    let primary_pressed = ui.input(|i| i.pointer.primary_pressed());
    let primary_down = ui.input(|i| i.pointer.primary_down());
    let delta = ui.input(|i| i.pointer.delta());
    if primary_pressed && response.hovered() {
        let mut hit = None;
        if let Some(pp) = pointer_pos {
            for st in state.fsm.states.iter().rev() {
                let r = Rect::from_min_size(to_screen(st.editor_pos), egui::vec2(card_w, card_h));
                if r.contains(pp) {
                    hit = Some(st.id);
                    break;
                }
            }
        }
        state.fsm_dragging_state = hit;
        if hit.is_some() {
            state.fsm_selected_state = hit;
        }
    }
    if primary_down && response.dragged() {
        if let Some(sid) = state.fsm_dragging_state {
            if let Some(st) = state.fsm.states.iter_mut().find(|s| s.id == sid) {
                st.editor_pos[0] += delta.x / zoom;
                st.editor_pos[1] += delta.y / zoom;
            }
        } else {
            state.fsm_pan += delta;
        }
    } else if !primary_down {
        state.fsm_dragging_state = None;
    }

    // Draw state nodes
    for st in &state.fsm.states {
        let r = Rect::from_min_size(to_screen(st.editor_pos), egui::vec2(card_w, card_h));
        let col = Color32::from_rgb(
            (st.color[0] * 255.0).clamp(0.0, 255.0) as u8,
            (st.color[1] * 255.0).clamp(0.0, 255.0) as u8,
            (st.color[2] * 255.0).clamp(0.0, 255.0) as u8,
        );
        let is_current = state.fsm_instance.current_state == st.id;
        if is_current {
            painter.rect_stroke(
                r.expand(3.0),
                CornerRadius::same(9),
                Stroke::new(3.2, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 0x60)),
                StrokeKind::Outside,
            );
        }
        painter.rect_filled(r, CornerRadius::same(8), theme::BG_CARD);
        painter.rect_stroke(
            r,
            CornerRadius::same(8),
            Stroke::new(if is_current { 2.2 } else { 1.2 }, col),
            StrokeKind::Inside,
        );
        painter.text(
            r.center() - egui::vec2(0.0, 8.0 * zoom),
            Align2::CENTER_CENTER,
            &st.name,
            FontId::proportional((12.5 * zoom).clamp(9.5, 14.5)),
            Color32::WHITE,
        );
        let sub = st
            .on_enter_anim
            .as_deref()
            .map(|a| format!("Anim: {a}"))
            .unwrap_or_else(|| "No anim".to_string());
        painter.text(
            r.center() + egui::vec2(0.0, 11.0 * zoom),
            Align2::CENTER_CENTER,
            sub,
            FontId::monospace(9.0),
            theme::TEXT_MUTED,
        );
    }

    painter.rect_stroke(
        rect,
        CornerRadius::same(5),
        Stroke::new(1.0, theme::BORDER_SUBTLE),
        StrokeKind::Inside,
    );
}

fn show_blackboard_sidebar(
    state: &mut AiEditorState,
    ui: &mut egui::Ui,
    width: f32,
    height: f32,
    show_commands: bool,
) {
    ui.allocate_ui_with_layout(
        egui::vec2(width, height),
        egui::Layout::top_down(egui::Align::Min),
        |ui| {
            theme::card_frame().show(ui, |ui| {
                ui.set_width(width - 16.0);
                ui.label(
                    RichText::new("Live Blackboard")
                        .strong()
                        .size(11.5)
                        .color(theme::ACCENT_AMBER),
                );
                ui.add_space(4.0);

                ScrollArea::vertical()
                    .id_salt("ai_bb_scroll")
                    .max_height((height - 135.0).max(80.0))
                    .show(ui, |ui| {
                        let mut keys: Vec<String> =
                            state.blackboard.entries().keys().cloned().collect();
                        keys.sort();
                        for key in keys {
                            let Some(val) = state.blackboard.get(&key).cloned() else {
                                continue;
                            };
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(&key)
                                        .monospace()
                                        .size(10.0)
                                        .color(theme::TEXT_MUTED),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| match val {
                                        BbValue::Bool(mut b) => {
                                            if ui.checkbox(&mut b, "").changed() {
                                                state.blackboard.set(key, BbValue::Bool(b));
                                            }
                                        }
                                        BbValue::Int(mut i) => {
                                            if ui.add(DragValue::new(&mut i)).changed() {
                                                state.blackboard.set(key, BbValue::Int(i));
                                            }
                                        }
                                        BbValue::Float(mut f) => {
                                            if ui.add(DragValue::new(&mut f).speed(0.1)).changed() {
                                                state.blackboard.set(key, BbValue::Float(f));
                                            }
                                        }
                                        BbValue::Str(mut s) => {
                                            if ui
                                                .add_sized(
                                                    egui::vec2(84.0, 18.0),
                                                    TextEdit::singleline(&mut s),
                                                )
                                                .changed()
                                            {
                                                state.blackboard.set(key, BbValue::Str(s));
                                            }
                                        }
                                        BbValue::Vec3(v) => {
                                            ui.label(
                                                RichText::new(format!(
                                                    "({:.1},{:.1},{:.1})",
                                                    v.x, v.y, v.z
                                                ))
                                                .monospace()
                                                .size(9.5)
                                                .color(theme::TEXT_PRIMARY),
                                            );
                                        }
                                        BbValue::Waypoints(pts) => {
                                            ui.label(
                                                RichText::new(format!("{} pts", pts.len()))
                                                    .monospace()
                                                    .size(9.5)
                                                    .color(theme::ACCENT_CYAN),
                                            );
                                        }
                                    },
                                );
                            });
                        }
                    });

                ui.separator();
                ui.horizontal(|ui| {
                    ui.add_sized(
                        egui::vec2(84.0, 19.0),
                        TextEdit::singleline(&mut state.new_bb_key).hint_text("key"),
                    );
                    ui.add_sized(
                        egui::vec2(52.0, 19.0),
                        TextEdit::singleline(&mut state.new_bb_value).hint_text("val"),
                    );
                    if ui.small_button("+").clicked() && !state.new_bb_key.trim().is_empty() {
                        let k = state.new_bb_key.trim().to_string();
                        let v_str = state.new_bb_value.trim();
                        let val = if let Ok(b) = v_str.parse::<bool>() {
                            BbValue::Bool(b)
                        } else if let Ok(i) = v_str.parse::<i64>() {
                            BbValue::Int(i)
                        } else if let Ok(f) = v_str.parse::<f32>() {
                            BbValue::Float(f)
                        } else {
                            BbValue::Str(v_str.to_string())
                        };
                        state.blackboard.set(k, val);
                        state.new_bb_key.clear();
                    }
                });

                if show_commands && !state.bt_last_commands.is_empty() {
                    ui.separator();
                    ui.label(
                        RichText::new("Last Commands")
                            .size(9.5)
                            .color(theme::TEXT_DIM),
                    );
                    for cmd in state.bt_last_commands.iter().take(4) {
                        ui.label(
                            RichText::new(cmd)
                                .monospace()
                                .size(9.0)
                                .color(theme::ACCENT_GREEN),
                        );
                    }
                }
            });
        },
    );
}

fn show_navmesh_tab(app: &mut EditorApp, ui: &mut egui::Ui) {
    let mut bake_now = false;
    let mut save_nav = false;
    let mut step_crowd = false;
    let mut spawn_agent = false;

    ui.horizontal_wrapped(|ui| {
        if ui
            .add(
                Button::new(RichText::new("Bake NavMesh").size(10.5).color(theme::ACCENT_CYAN))
                    .fill(theme::BG_CARD)
                    .stroke(Stroke::new(1.0, theme::ACCENT_CYAN)),
            )
            .clicked()
        {
            bake_now = true;
        }
        ui.checkbox(&mut app.show_navmesh, "Show NavMesh");
        if ui.small_button("Save .navmesh.ron").clicked() {
            save_nav = true;
        }
        if ui.small_button("+ Agent").clicked() {
            spawn_agent = true;
        }
        if ui.small_button("Step Crowd").clicked() {
            step_crowd = true;
        }
        ui.checkbox(&mut app.ai_editor.crowd_sim_running, "Live Crowd");
        theme::badge(
            ui,
            &format!("{} polys", app.ai_editor.navmesh.polygons.len()),
            theme::ACCENT_CYAN,
        );
        theme::badge(
            ui,
            &format!("{} agents", app.ai_editor.crowd.agents().len()),
            theme::ACCENT_GREEN,
        );
    });

    if bake_now {
        app.ai_editor
            .bake_navmesh_from_terrain(&app.terrain_editor.terrain, 2);
        app.show_navmesh = true;
        app.set_toast(format!(
            "Baked {} NavMesh polygons",
            app.ai_editor.navmesh.polygons.len()
        ));
    }
    if save_nav {
        let rel = app.ai_editor.navmesh_path.clone();
        let abs = app.assets.resolve_path(&rel);
        match app.ai_editor.navmesh.save_ron(&abs) {
            Ok(()) => {
                let _ = app.assets.scan();
                app.set_toast(format!("Saved {rel}"));
            }
            Err(err) => app.console.error("ai", format!("NavMesh save failed: {err}")),
        }
    }
    if spawn_agent && !app.ai_editor.navmesh.polygons.is_empty() {
        let idx = app.ai_editor.crowd.agents().len() % app.ai_editor.navmesh.polygons.len();
        let start = app.ai_editor.navmesh.polygons[idx].center;
        let goal = app.ai_editor.navmesh.polygons
            [(idx + app.ai_editor.navmesh.polygons.len() / 2) % app.ai_editor.navmesh.polygons.len()]
        .center;
        let id = app.ai_editor.crowd.add_agent(start, 0.5, 3.8, 12.0);
        let _ = app
            .ai_editor
            .crowd
            .set_agent_target(id, goal, &app.ai_editor.navmesh);
    }
    if step_crowd {
        app.ai_editor.crowd.step(0.1, &app.ai_editor.navmesh);
    }

    ui.add_space(4.0);
    let body_h = ui.available_height().max(150.0);
    let left_w = (ui.available_width() * 0.34).clamp(210.0, 270.0);

    ui.horizontal_top(|ui| {
        theme::card_frame().show(ui, |ui| {
            ui.set_width(left_w - 16.0);
            ui.label(
                RichText::new("Build Config")
                    .strong()
                    .size(11.5)
                    .color(theme::ACCENT_CYAN),
            );
            ui.add_space(3.0);
            let cfg = &mut app.ai_editor.nav_config;
            ui.horizontal(|ui| {
                ui.label(RichText::new("Cell Size").size(10.0).color(theme::TEXT_MUTED));
                ui.add(Slider::new(&mut cfg.cell_size, 0.5..=3.0).fixed_decimals(2));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Agent Rad").size(10.0).color(theme::TEXT_MUTED));
                ui.add(Slider::new(&mut cfg.agent_radius, 0.2..=2.0).fixed_decimals(2));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Max Slope").size(10.0).color(theme::TEXT_MUTED));
                ui.add(Slider::new(&mut cfg.max_slope_deg, 15.0..=65.0).suffix("°").fixed_decimals(0));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Max Climb").size(10.0).color(theme::TEXT_MUTED));
                ui.add(Slider::new(&mut cfg.max_climb, 0.2..=2.0).fixed_decimals(2));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Overlay Y").size(10.0).color(theme::TEXT_MUTED));
                if ui
                    .add(Slider::new(&mut app.ai_editor.nav_y_offset, 0.05..=1.2).fixed_decimals(2))
                    .changed()
                {
                    app.ai_editor.rebuild_nav_debug_mesh();
                }
            });
        });

        ui.add_space(4.0);

        // Top-down NavMesh & Crowd preview
        let map_w = ui.available_width().max(160.0);
        let (rect, _) = ui.allocate_exact_size(egui::vec2(map_w, body_h), Sense::hover());
        let painter = ui.painter().with_clip_rect(rect);
        painter.rect_filled(rect, CornerRadius::same(5), theme::BG_INPUT);
        painter.rect_stroke(
            rect,
            CornerRadius::same(5),
            Stroke::new(1.0, theme::BORDER_SUBTLE),
            StrokeKind::Inside,
        );

        let (min_b, max_b) = app.terrain_editor.terrain.world_bounds();
        let span = (max_b.x - min_b.x).max(1.0);
        let side = (rect.width().min(rect.height()) - 18.0).max(40.0);
        let origin = Pos2::new(rect.center().x - side * 0.5, rect.center().y - side * 0.5);
        let to_map = |p: Vec3| -> Pos2 {
            Pos2::new(
                origin.x + ((p.x - min_b.x) / span) * side,
                origin.y + ((p.z - min_b.y) / span) * side,
            )
        };

        if app.ai_editor.navmesh.polygons.is_empty() {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "Click 'Bake NavMesh' to generate walkable polygons",
                FontId::proportional(11.0),
                theme::TEXT_DIM,
            );
        } else {
            for poly in &app.ai_editor.navmesh.polygons {
                if poly.vertices.len() >= 3 {
                    let pts: Vec<Pos2> = poly.vertices.iter().map(|v| to_map(*v)).collect();
                    painter.add(egui::Shape::convex_polygon(
                        pts,
                        Color32::from_rgba_unmultiplied(0x14, 0xE0, 0xFF, 0x48),
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(0x38, 0xBD, 0xF8, 0xB8)),
                    ));
                }
            }
            for ag in app.ai_editor.crowd.agents() {
                let p = to_map(ag.position);
                painter.circle_filled(p, 4.5, theme::ACCENT_GREEN);
                painter.circle_stroke(p, 5.5, Stroke::new(1.0, Color32::WHITE));
            }
        }
    });
}

fn draw_dot_grid(painter: &egui::Painter, rect: Rect, pan: egui::Vec2, step: f32) {
    let s = step.max(12.0);
    let ox = pan.x.rem_euclid(s);
    let oy = pan.y.rem_euclid(s);
    let mut y = rect.top() + oy;
    while y < rect.bottom() {
        let mut x = rect.left() + ox;
        while x < rect.right() {
            painter.circle_filled(
                Pos2::new(x, y),
                1.0,
                Color32::from_rgb(0x28, 0x31, 0x43),
            );
            x += s;
        }
        y += s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn behavior_tree_step_reset_and_add_node_work() {
        let mut ai = AiEditorState::default();
        assert!(ai.bt.validate().is_ok());
        assert_eq!(ai.bt_tick_count, 1);

        let before_count = ai.bt.nodes.len();
        let added = ai.add_bt_node(Some(ai.bt.root), BtAddKind::LogMessage);
        assert_eq!(ai.bt.nodes.len(), before_count + 1);
        assert!(ai.bt.nodes.iter().any(|n| n.id == added));
        assert!(ai.bt.validate().is_ok());

        ai.blackboard.set("alerted", BbValue::Bool(true));
        let st = ai.step_bt(0.2);
        assert_eq!(st, BtStatus::Running);
        assert!(ai.bt_tick_count >= 2);

        ai.reset_bt();
        assert_eq!(ai.bt_tick_count, 0);
        assert!(ai.bt_last_status.is_none());
        assert!(ai.bt_instance.node_statuses.is_empty());
    }

    #[test]
    fn fsm_tick_transitions_on_blackboard_changes() {
        let mut ai = AiEditorState::default();
        let initial = ai.fsm.initial_state;
        assert_eq!(ai.fsm_instance.current_state, initial);

        ai.blackboard.set("patrol_active", BbValue::Bool(true));
        let tr = ai.step_fsm(0.2);
        assert!(tr.is_some(), "expected Idle -> Patrol transition");
        assert_eq!(ai.current_fsm_state_name(), "Patrol");

        ai.blackboard.set("alerted", BbValue::Bool(true));
        let tr2 = ai.step_fsm(0.2);
        assert!(tr2.is_some(), "expected Patrol -> Alert transition");
        assert_eq!(ai.current_fsm_state_name(), "Alert");

        ai.reset_fsm();
        assert_eq!(ai.fsm_instance.current_state, initial);
    }

    #[test]
    fn navmesh_bakes_from_terrain_and_builds_debug_overlay() {
        let terrain = TerrainAsset::preset_highland_valley();
        let mut ai = AiEditorState::default();
        ai.bake_navmesh_from_terrain(&terrain, 4);
        assert!(!ai.navmesh.polygons.is_empty());
        assert!(ai.nav_debug_mesh.is_some());
        assert!(!ai.crowd.agents().is_empty());
    }
}
