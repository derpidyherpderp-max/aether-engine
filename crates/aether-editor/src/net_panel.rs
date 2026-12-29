//! Live Multiplayer, Replication, RPC & Concurrent Co-Development (`Co-Dev`) panel.

use std::collections::VecDeque;
use std::net::IpAddr;
use std::time::Duration;

use aether_core::EntityGuid;
use aether_net::{
    peer_color, CoDevOp, CoDevRole, CoDevSession, MultiPieSession, NetEmulationConfig,
    ReplicatedValue,
};
use aether_scene::{MeshRenderer, NetworkIdentity, NetworkSyncState, Scene};
use egui::{
    Align2, Button, Color32, ComboBox, CornerRadius, FontId, Pos2, Rect, RichText, ScrollArea,
    Sense, Slider, Stroke, StrokeKind, TextEdit,
};
use glam::Vec3;

use crate::state::EditorApp;
use crate::theme;

const MAX_CODEV_EVENTS: usize = 64;
const PRESENCE_INTERVAL_SECS: f32 = 0.25;
const DEMO_PEER_PING_INTERVAL_SECS: f32 = 4.5;
const DEMO_PEER_NAME: &str = "Alex (Co-Dev)";

/// Editor-side state owning the live Co-Dev session, optional loopback demo peer, and Multi-Client PIE harness.
pub struct NetEditorState {
    pub display_name: String,
    pub address: String,
    pub chat_input: String,
    pub codev: CoDevSession,
    pub demo_peer: Option<CoDevSession>,
    pub demo_peer_scene: Option<Scene>,
    pub demo_peer_timer: f32,
    pub codev_events: VecDeque<String>,

    pub multi_pie: Option<MultiPieSession>,
    pub client_count: usize,
    pub emulation_preset: usize,
    pub emulation: NetEmulationConfig,
    pub prediction_enabled: bool,
    pub lag_comp_enabled: bool,
    pub demo_walk_phase: f32,

    pub status_msg: String,
    pub last_error: Option<String>,
    pub security: aether_net::SessionSecurityConfig,
    presence_accum: f32,
    demo_peer_target_pos: Vec3,
    demo_peer_ping_count: u32,
    pub pending_open_guide: bool,
}

impl Default for NetEditorState {
    fn default() -> Self {
        let mut events = VecDeque::with_capacity(MAX_CODEV_EVENTS);
        events.push_back(
            "Tip: click '+ Demo Co-Dev Peer' to collaborate locally or 'Start Multi-Client PIE' to test prediction & lag-comp."
                .to_string(),
        );
        Self {
            display_name: "Host Dev".to_string(),
            address: "127.0.0.1:7777".to_string(),
            chat_input: String::new(),
            codev: CoDevSession::new(),
            demo_peer: None,
            demo_peer_scene: None,
            demo_peer_timer: 0.0,
            codev_events: events,
            multi_pie: None,
            client_count: 3,
            emulation_preset: 1,
            emulation: NetEmulationConfig::broadband(),
            prediction_enabled: true,
            lag_comp_enabled: true,
            demo_walk_phase: 0.0,
            status_msg: "Idle — click '+ Demo Co-Dev Peer' or 'Start Multi-Client PIE'.".to_string(),
            last_error: None,
            security: aether_net::SessionSecurityConfig::default(),
            presence_accum: 0.0,
            demo_peer_target_pos: Vec3::new(0.0, 1.5, 0.0),
            demo_peer_ping_count: 0,
            pending_open_guide: false,
        }
    }
}

impl NetEditorState {
    /// Maps preset selector indices (`0..=3`) to [`NetEmulationConfig`] profiles.
    pub fn emulation_preset_config(idx: usize) -> NetEmulationConfig {
        match idx {
            0 => NetEmulationConfig::lan(),
            1 => NetEmulationConfig::broadband(),
            2 => NetEmulationConfig::poor_wifi(),
            _ => NetEmulationConfig::stress_test(),
        }
    }

    pub fn emulation_preset_label(idx: usize) -> &'static str {
        match idx {
            0 => "LAN",
            1 => "Broadband",
            2 => "Poor WiFi",
            _ => "Stress",
        }
    }

    pub fn push_event(&mut self, msg: impl Into<String>) {
        if self.codev_events.len() >= MAX_CODEV_EVENTS {
            self.codev_events.pop_front();
        }
        self.codev_events.push_back(msg.into());
    }

    /// Starts hosting a real UDP Co-Dev session at `self.address`.
    pub fn host_codev(&mut self) -> Result<String, String> {
        self.disconnect_codev();
        let bind_addr = self.address.trim().to_string();
        let name = sanitized_name(&self.display_name, "Host Dev");
        match CoDevSession::host(&bind_addr, name) {
            Ok(session) => {
                let bound = session
                    .local_addr()
                    .map(|a| a.to_string())
                    .unwrap_or(bind_addr);
                self.codev = session;
                self.last_error = None;
                let msg = format!("Hosting Co-Dev on {bound}");
                self.status_msg = msg.clone();
                self.push_event(msg.clone());
                Ok(msg)
            }
            Err(err) => {
                let msg = format!("Host failed: {err}");
                self.last_error = Some(msg.clone());
                self.push_event(msg.clone());
                Err(msg)
            }
        }
    }

    /// Joins an existing Co-Dev host at `self.address`.
    pub fn join_codev(&mut self) -> Result<String, String> {
        self.disconnect_codev();
        let addr = self.address.trim().to_string();
        let name = sanitized_name(&self.display_name, "Client Dev");
        match CoDevSession::join(&addr, name) {
            Ok(session) => {
                self.codev = session;
                self.last_error = None;
                let msg = format!("Joining Co-Dev host {addr}...");
                self.status_msg = msg.clone();
                self.push_event(msg.clone());
                Ok(msg)
            }
            Err(err) => {
                let msg = format!("Join failed: {err}");
                self.last_error = Some(msg.clone());
                self.push_event(msg.clone());
                Err(msg)
            }
        }
    }

    /// Disconnects the local Co-Dev session and tears down any local demo teammate.
    pub fn disconnect_codev(&mut self) {
        if let Some(mut peer) = self.demo_peer.take() {
            peer.disconnect();
        }
        self.demo_peer_scene = None;
        self.demo_peer_timer = 0.0;
        self.demo_peer_ping_count = 0;

        if self.codev.role() != CoDevRole::Offline {
            self.codev.disconnect();
            let msg = "Disconnected from Co-Dev session".to_string();
            self.status_msg = msg.clone();
            self.push_event(msg);
        }
    }

    /// Auto-hosts on loopback if offline and spawns a real UDP collaborator (`Alex (Co-Dev)`)
    /// who joins, receives chunked scene sync, soft-locks an entity, pings it, and chats.
    pub fn spawn_demo_peer(&mut self, scene: &mut Scene) -> Result<String, String> {
        if self.codev.role() == CoDevRole::Offline {
            let name = sanitized_name(&self.display_name, "Host Dev");
            let host = CoDevSession::host("127.0.0.1:0", name).map_err(|e| {
                let msg = format!("Auto-host failed: {e}");
                self.last_error = Some(msg.clone());
                msg
            })?;
            if let Some(local) = host.local_addr() {
                self.address = local.to_string();
            }
            self.codev = host;
            let host_addr = self
                .codev
                .local_addr()
                .map(|a| a.to_string())
                .unwrap_or_else(|| "127.0.0.1:0".to_string());
            self.push_event(format!("Auto-hosted Co-Dev on {host_addr}"));
        } else if self.codev.role() != CoDevRole::Host {
            let msg = "Disconnect client session before spawning a demo host peer.".to_string();
            self.last_error = Some(msg.clone());
            return Err(msg);
        }

        if let Some(mut old) = self.demo_peer.take() {
            old.disconnect();
        }

        let Some(host_addr) = self.codev.local_addr() else {
            return Err("Host socket has no local address".to_string());
        };
        let connect_ip = match host_addr.ip() {
            IpAddr::V4(v4) if v4.is_unspecified() => "127.0.0.1".to_string(),
            IpAddr::V6(v6) if v6.is_unspecified() => "::1".to_string(),
            other => other.to_string(),
        };
        let join_addr = format!("{connect_ip}:{}", host_addr.port());

        let mut peer = CoDevSession::join(&join_addr, DEMO_PEER_NAME).map_err(|e| {
            let msg = format!("Demo peer join failed: {e}");
            self.last_error = Some(msg.clone());
            msg
        })?;
        let mut peer_scene = Scene::new("CoDevDemoPeer");

        // Pump loopback UDP until the handshake completes and chunked scene sync lands.
        for _ in 0..24 {
            for ev in self.codev.poll(scene, 0.016) {
                self.push_event(ev);
            }
            let _ = peer.poll(&mut peer_scene, 0.016);
            if peer.local_peer_id().0 != 0 && peer_scene.entity_count() >= scene.entity_count().min(1) {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }

        // Choose a hero entity for Alex to inspect & soft-lock.
        let target_info = pick_demo_peer_entity(scene);
        let (target_guid, target_name, target_pos) = match target_info {
            Some(info) => info,
            None => (None, "Origin".to_string(), Vec3::new(0.0, 1.5, 0.0)),
        };
        self.demo_peer_target_pos = target_pos;

        if let Some(guid) = target_guid {
            let _ = peer.lock_entity(&mut peer_scene, guid);
        }
        let color = peer_color(peer.local_peer_id());
        peer.apply_local_op(
            &mut peer_scene,
            CoDevOp::PingWorld {
                position: target_pos + Vec3::new(0.0, 1.4, 0.0),
                label: format!("Check {target_name}"),
                color,
            },
        );
        peer.apply_local_op(
            &mut peer_scene,
            CoDevOp::ChatMessage {
                text: format!("Joined Co-Dev! Locking '{target_name}' to check framing & lighting."),
            },
        );
        peer.broadcast_presence(
            target_pos + Vec3::new(5.5, 3.2, 4.5),
            target_pos,
            target_guid,
        );

        // Deliver lock, ping, chat, and presence across loopback immediately.
        for _ in 0..10 {
            let _ = peer.poll(&mut peer_scene, 0.016);
            for ev in self.codev.poll(scene, 0.016) {
                self.push_event(ev);
            }
            if !self.codev.chat_log().is_empty() && !self.codev.pings().is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }

        self.demo_peer = Some(peer);
        self.demo_peer_scene = Some(peer_scene);
        self.demo_peer_timer = 0.0;
        self.demo_peer_ping_count = 1;
        self.last_error = None;
        let msg = format!("Demo teammate '{DEMO_PEER_NAME}' joined & locked '{target_name}'");
        self.status_msg = msg.clone();
        self.push_event(msg.clone());
        Ok(msg)
    }

    /// Sends a chat line from the local Co-Dev peer.
    pub fn send_chat(&mut self, scene: &mut Scene) {
        let text = self.chat_input.trim().to_string();
        if text.is_empty() {
            return;
        }
        if self.codev.role() == CoDevRole::Offline {
            self.push_event(format!("(offline) {}: {text}", self.display_name));
            self.chat_input.clear();
            return;
        }
        self.codev.apply_local_op(scene, CoDevOp::ChatMessage { text });
        self.chat_input.clear();
    }

    /// Drops a temporary 3D callout ping at `target`.
    pub fn ping_world(&mut self, scene: &mut Scene, target: Vec3, label: impl Into<String>) {
        let label_str = label.into();
        if self.codev.role() == CoDevRole::Offline {
            self.push_event(format!("Start Co-Dev first to broadcast ping '{label_str}'"));
            return;
        }
        let color = peer_color(self.codev.local_peer_id());
        self.codev.apply_local_op(
            scene,
            CoDevOp::PingWorld {
                position: target,
                label: label_str,
                color,
            },
        );
    }

    /// Starts the real loopback UDP 1-Server + N-Client Multi-PIE harness.
    pub fn start_multi_pie(&mut self) -> Result<String, String> {
        let count = self.client_count.clamp(2, 4);
        match MultiPieSession::start(count, self.emulation) {
            Ok(mut session) => {
                session.set_prediction_enabled(self.prediction_enabled);
                session.set_lag_comp_enabled(self.lag_comp_enabled);
                self.multi_pie = Some(session);
                self.demo_walk_phase = 0.0;
                self.last_error = None;
                let msg = format!(
                    "Multi-PIE live: 1 server + {count} loopback clients ({})",
                    Self::emulation_preset_label(self.emulation_preset)
                );
                self.status_msg = msg.clone();
                self.push_event(msg.clone());
                Ok(msg)
            }
            Err(err) => {
                let msg = format!("Multi-PIE failed: {err}");
                self.last_error = Some(msg.clone());
                self.push_event(msg.clone());
                Err(msg)
            }
        }
    }

    /// Stops the active Multi-PIE harness cleanly.
    pub fn stop_multi_pie(&mut self) {
        if let Some(mut session) = self.multi_pie.take() {
            session.stop();
            let msg = "Stopped Multi-Client PIE".to_string();
            self.status_msg = msg.clone();
            self.push_event(msg);
        }
    }

    /// Updates WAN emulation settings on both Multi-PIE and Co-Dev endpoints when active.
    pub fn apply_emulation(&mut self, cfg: NetEmulationConfig) {
        self.emulation = cfg;
        if let Some(mp) = &mut self.multi_pie {
            mp.set_emulation(cfg);
        }
    }

    /// Fires a lag-compensated shot from Client 0 toward Client 1 inside Multi-PIE.
    pub fn fire_demo_lag_comp_shot(&mut self) -> Option<String> {
        let mp = self.multi_pie.as_mut()?;
        let res = mp.fire_lag_compensated_shot(0, 1)?;
        let verdict = if res.hit { "HIT" } else { "MISS" };
        let msg = format!(
            "Lag-Comp shot #{}: {verdict} (rewound {:.0} ms)",
            res.request_id, res.rewound_ms
        );
        self.status_msg = msg.clone();
        self.push_event(msg.clone());
        Some(msg)
    }

    /// Sends a demo RPC call from Client 0 to the authoritative Multi-PIE server.
    pub fn broadcast_demo_rpc(&mut self) {
        let Some(mp) = self.multi_pie.as_mut() else {
            return;
        };
        mp.send_demo_rpc(
            "Ping",
            vec![
                ReplicatedValue::String("studio_broadcast".to_string()),
                ReplicatedValue::Float(self.demo_walk_phase),
            ],
        );
        self.push_event("Broadcast RPC 'Ping' from Client 1".to_string());
    }

    /// Advances Co-Dev UDP polling, local presence heartbeats, demo teammate, and Multi-PIE.
    pub fn tick(
        &mut self,
        scene: &mut Scene,
        dt: f32,
        camera_pos: Vec3,
        camera_target: Vec3,
        selected_guid: Option<EntityGuid>,
    ) {
        let dt_clamped = dt.clamp(0.0, 0.1);

        if self.codev.role() != CoDevRole::Offline {
            self.presence_accum += dt_clamped;
            if self.presence_accum >= PRESENCE_INTERVAL_SECS {
                self.presence_accum = 0.0;
                self.codev
                    .broadcast_presence(camera_pos, camera_target, selected_guid);
            }
            for ev in self.codev.poll(scene, dt_clamped) {
                self.push_event(ev);
            }
        } else {
            // Still decay any residual ping TTLs cleanly.
            let _ = self.codev.poll(scene, dt_clamped);
        }

        if let (Some(peer), Some(peer_scene)) = (&mut self.demo_peer, &mut self.demo_peer_scene) {
            self.demo_peer_timer += dt_clamped;
            let orbit_angle = self.demo_peer_timer * 0.55;
            let target = self.demo_peer_target_pos;
            let cam_pos = target + Vec3::new(orbit_angle.cos() * 5.5, 3.0, orbit_angle.sin() * 5.5);
            let locked = peer.peers().iter().find_map(|p| p.locked_entity);
            if self.presence_accum == 0.0 {
                peer.broadcast_presence(cam_pos, target, locked);
            }
            if self.demo_peer_timer >= DEMO_PEER_PING_INTERVAL_SECS {
                self.demo_peer_timer = 0.0;
                self.demo_peer_ping_count += 1;
                let color = peer_color(peer.local_peer_id());
                peer.apply_local_op(
                    peer_scene,
                    CoDevOp::PingWorld {
                        position: target + Vec3::new(0.0, 1.5, 0.0),
                        label: format!("Review #{}", self.demo_peer_ping_count),
                        color,
                    },
                );
            }
            let _ = peer.poll(peer_scene, dt_clamped);
        }

        if let Some(mp) = &mut self.multi_pie {
            if mp.is_running() {
                self.demo_walk_phase += dt_clamped * 1.1;
                let move_dir = Vec3::new(
                    self.demo_walk_phase.cos(),
                    0.0,
                    (self.demo_walk_phase * 0.7).sin(),
                )
                .normalize_or_zero();
                let jump = (self.demo_walk_phase % 6.2) < 0.04;
                mp.step(dt_clamped, move_dir, jump, false);
            }
        }
    }

    /// Returns `(active_peers, rtt_ms)` summary for the Profiler panel.
    pub fn profiler_summary(&self) -> (usize, f32) {
        if let Some(mp) = &self.multi_pie {
            let stats = mp.server_stats();
            return (mp.peers().len(), stats.rtt_ms);
        }
        if self.codev.role() != CoDevRole::Offline {
            let stats = self.codev.stats();
            return (self.codev.peers().len(), stats.rtt_ms);
        }
        (0, 0.0)
    }
}

fn sanitized_name(raw: &str, fallback: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

fn rgba_to_color32(c: [f32; 4]) -> Color32 {
    Color32::from_rgba_unmultiplied(
        (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[3].clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}

fn pick_demo_peer_entity(scene: &Scene) -> Option<(Option<EntityGuid>, String, Vec3)> {
    let mut fallback = None;
    for entity in scene.roots() {
        let Ok(name) = scene.world.get::<&aether_scene::Name>(*entity) else {
            continue;
        };
        let guid = scene.guid_of(*entity);
        let pos = scene
            .world
            .get::<&aether_scene::Transform>(*entity)
            .map(|t| t.position)
            .unwrap_or(Vec3::ZERO);
        if scene.world.get::<&MeshRenderer>(*entity).is_ok() {
            return Some((guid, name.0.clone(), pos));
        }
        if fallback.is_none() {
            fallback = Some((guid, name.0.clone(), pos));
        }
    }
    fallback
}

/// Renders the `Net & Co-Dev` dock tab.
pub fn show(app: &mut EditorApp, ui: &mut egui::Ui) {
    let avail_w = ui.available_width();
    let avail_h = ui.available_height();

    // Header strip
    egui::Frame::NONE
        .fill(theme::BG_BASE)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(8, 5))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("MULTIPLAYER & CO-DEV LAB")
                        .color(theme::ACCENT_CYAN)
                        .strong()
                        .size(12.0),
                );
                let (role_label, role_col) = match app.net_editor.codev.role() {
                    CoDevRole::Offline => ("CO-DEV: OFFLINE", theme::TEXT_DIM),
                    CoDevRole::Host => ("CO-DEV: HOST", theme::ACCENT_GREEN),
                    CoDevRole::Client => ("CO-DEV: CLIENT", theme::ACCENT_CYAN),
                };
                theme::badge(ui, role_label, role_col);
                if app.net_editor.multi_pie.is_some() {
                    theme::badge(ui, "MULTI-PIE: LIVE", theme::ACCENT_GREEN);
                } else {
                    theme::badge(ui, "MULTI-PIE: IDLE", theme::TEXT_DIM);
                }
                if ui.small_button("Quick Start (F1)").clicked() {
                    app.net_editor.pending_open_guide = true;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if let Some(ref err) = app.net_editor.last_error {
                        ui.label(RichText::new(err).size(10.0).color(theme::ACCENT_RED));
                    } else {
                        ui.label(
                            RichText::new(&app.net_editor.status_msg)
                                .size(10.0)
                                .color(theme::TEXT_MUTED),
                        );
                    }
                });
            });
        });

    if app.net_editor.pending_open_guide {
        app.net_editor.pending_open_guide = false;
        app.show_quick_guide = true;
    }

    ui.add_space(6.0);

    let wide = avail_w >= 860.0;
    if wide {
        let gap = 8.0;
        let col_w = ((avail_w - gap * 2.0) / 3.0).max(240.0);
        let col_h = (avail_h - 46.0).max(200.0);
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            let col_layout = egui::Layout::top_down(egui::Align::Min);
            ui.allocate_ui_with_layout(egui::vec2(col_w, col_h), col_layout, |ui| {
                ui.set_max_width(col_w);
                ScrollArea::vertical()
                    .id_salt("net_col1_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| draw_codev_column(app, ui));
            });
            ui.allocate_ui_with_layout(egui::vec2(col_w, col_h), col_layout, |ui| {
                ui.set_max_width(col_w);
                ScrollArea::vertical()
                    .id_salt("net_col2_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| draw_multi_pie_column(app, ui));
            });
            ui.allocate_ui_with_layout(egui::vec2(col_w, col_h), col_layout, |ui| {
                ui.set_max_width(col_w);
                ScrollArea::vertical()
                    .id_salt("net_col3_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| draw_replication_column(app, ui));
            });
        });
    } else {
        ScrollArea::vertical()
            .id_salt("net_stacked_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                draw_codev_column(app, ui);
                ui.add_space(6.0);
                draw_multi_pie_column(app, ui);
                ui.add_space(6.0);
                draw_replication_column(app, ui);
            });
    }
}

fn draw_codev_column(app: &mut EditorApp, ui: &mut egui::Ui) {
    theme::card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let role = app.net_editor.codev.role();
        let (role_text, role_col) = match role {
            CoDevRole::Offline => ("OFFLINE", theme::TEXT_DIM),
            CoDevRole::Host => ("HOST", theme::ACCENT_GREEN),
            CoDevRole::Client => ("CLIENT", theme::ACCENT_CYAN),
        };
        ui.horizontal(|ui| {
            ui.label(RichText::new("1. Live Co-Dev Session").strong().size(11.5).color(theme::TEXT_PRIMARY));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                theme::badge(ui, role_text, role_col);
            });
        });
        if let Some(addr) = app.net_editor.codev.local_addr() {
            ui.label(
                RichText::new(format!(
                    "UDP {}  ·  {}  ·  Lamport #{}",
                    addr,
                    app.net_editor.codev.local_peer_id(),
                    app.net_editor.codev.lamport()
                ))
                .monospace()
                .size(9.5)
                .color(theme::ACCENT_TEAL),
            );
        }
        ui.add_space(3.0);

        ui.horizontal(|ui| {
            ui.label(RichText::new("Name").size(10.5).color(theme::TEXT_MUTED));
            ui.add_sized(
                egui::vec2((ui.available_width() - 4.0).max(80.0), 20.0),
                TextEdit::singleline(&mut app.net_editor.display_name),
            );
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Addr ").size(10.5).color(theme::TEXT_MUTED));
            ui.add_sized(
                egui::vec2((ui.available_width() - 4.0).max(80.0), 20.0),
                TextEdit::singleline(&mut app.net_editor.address),
            );
        });
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(
                &mut app.net_editor.security.enabled,
                RichText::new("ChaCha20+HMAC").size(10.0),
            );
            theme::badge(ui, "STUN / Relay Ready", theme::ACCENT_TEAL);
        });

        ui.add_space(2.0);
        ui.horizontal_wrapped(|ui| {
            if ui
                .add(
                    Button::new(RichText::new("Host Co-Dev").size(10.5).color(Color32::WHITE))
                        .fill(theme::ACCENT_GREEN_DIM)
                        .stroke(Stroke::new(1.0, theme::ACCENT_GREEN)),
                )
                .clicked()
            {
                let _ = app.net_editor.host_codev();
            }
            if ui.add(Button::new(RichText::new("Join").size(10.5))).clicked() {
                let _ = app.net_editor.join_codev();
            }
            if ui
                .add_enabled(
                    role != CoDevRole::Offline,
                    Button::new(RichText::new("Disconnect").size(10.5)),
                )
                .clicked()
            {
                app.net_editor.disconnect_codev();
            }
            if ui
                .add(
                    Button::new(
                        RichText::new("+ Demo Co-Dev Peer")
                            .size(10.5)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(theme::ACCENT_CYAN_DIM)
                    .stroke(Stroke::new(1.0, theme::ACCENT_CYAN)),
                )
                .on_hover_text("Auto-hosts on loopback and joins a live UDP teammate named Alex")
                .clicked()
            {
                let _ = app.net_editor.spawn_demo_peer(&mut app.scene);
            }
        });

        ui.separator();
        ui.label(RichText::new("Collaborators").size(10.5).strong().color(theme::TEXT_MUTED));
        let peers = app.net_editor.codev.peers().to_vec();
        if peers.is_empty() {
            ui.label(
                RichText::new("No remote collaborators connected.")
                    .size(10.0)
                    .color(theme::TEXT_DIM),
            );
        } else {
            for p in &peers {
                let col = rgba_to_color32(p.color);
                let sel_name = p
                    .selected_entity
                    .and_then(|g| app.scene.entity_by_guid(g))
                    .map(|e| app.entity_name(e))
                    .unwrap_or_else(|| "—".to_string());
                ui.horizontal(|ui| {
                    ui.label(RichText::new("●").color(col).size(11.0));
                    ui.label(RichText::new(&p.name).size(10.5).color(theme::TEXT_PRIMARY).strong());
                    ui.label(RichText::new(sel_name).size(10.0).color(theme::TEXT_MUTED));
                    if p.locked_entity.is_some() {
                        theme::badge(ui, "LOCK", theme::ACCENT_AMBER);
                    }
                });
            }
        }

        ui.add_space(3.0);
        ui.horizontal_wrapped(|ui| {
            if ui
                .button(RichText::new("Ping Camera Target").size(10.5))
                .clicked()
            {
                let target = app.camera.pivot;
                app.net_editor
                    .ping_world(&mut app.scene, target, "Look here");
            }
            if let Some(entity) = app.selected_entity {
                if let Some(guid) = app.scene.guid_of(entity) {
                    let locked_by_me = app
                        .net_editor
                        .codev
                        .locked_by(guid)
                        .is_some_and(|(owner, _)| owner == app.net_editor.codev.local_peer_id());
                    let locked_by_other = app.net_editor.codev.is_locked_by_other(guid);
                    if locked_by_me {
                        if ui.button(RichText::new("Unlock Selected").size(10.5)).clicked() {
                            app.net_editor.codev.unlock_entity(&mut app.scene, guid);
                        }
                    } else if !locked_by_other
                        && ui.button(RichText::new("Lock Selected").size(10.5)).clicked()
                    {
                        app.net_editor.codev.lock_entity(&mut app.scene, guid);
                    }
                }
            }
        });

        ui.separator();
        ui.horizontal(|ui| {
            let input_resp = ui.add_sized(
                egui::vec2((ui.available_width() - 56.0).max(80.0), 20.0),
                TextEdit::singleline(&mut app.net_editor.chat_input)
                    .hint_text("Team chat message..."),
            );
            let enter = input_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if ui.button("Send").clicked() || enter {
                app.net_editor.send_chat(&mut app.scene);
            }
        });

        ui.add_space(3.0);
        ui.label(RichText::new("Chat & Event Log").size(10.5).strong().color(theme::TEXT_MUTED));
        egui::Frame::NONE
            .fill(theme::BG_INPUT)
            .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(egui::Margin::same(6))
            .show(ui, |ui| {
                ScrollArea::vertical()
                    .id_salt("codev_chat_scroll")
                    .max_height(150.0)
                    .stick_to_bottom(true)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for entry in app.net_editor.codev.chat_log() {
                            let col = rgba_to_color32(entry.color);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(format!("{}:", entry.sender_name))
                                        .size(10.0)
                                        .strong()
                                        .color(col),
                                );
                                ui.label(
                                    RichText::new(&entry.text)
                                        .size(10.0)
                                        .color(theme::TEXT_PRIMARY),
                                );
                            });
                        }
                        for ev in &app.net_editor.codev_events {
                            ui.label(
                                RichText::new(format!("• {ev}"))
                                    .size(9.5)
                                    .color(theme::TEXT_DIM),
                            );
                        }
                    });
            });
    });
}

fn draw_multi_pie_column(app: &mut EditorApp, ui: &mut egui::Ui) {
    theme::card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let running = app.net_editor.multi_pie.is_some();
        ui.horizontal(|ui| {
            ui.label(RichText::new("2. Multi-Client PIE").strong().size(11.5).color(theme::TEXT_PRIMARY));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                theme::badge(
                    ui,
                    if running { "LIVE" } else { "IDLE" },
                    if running { theme::ACCENT_GREEN } else { theme::TEXT_DIM },
                );
            });
        });

        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Clients").size(10.5).color(theme::TEXT_MUTED));
            for n in 2..=4usize {
                let selected = app.net_editor.client_count == n;
                if ui.selectable_label(selected, format!("{n}")).clicked() {
                    app.net_editor.client_count = n;
                }
            }
            if running {
                if ui
                    .add(
                        Button::new(RichText::new("Stop").size(10.5).color(theme::ACCENT_RED))
                            .stroke(Stroke::new(1.0, theme::ACCENT_RED)),
                    )
                    .clicked()
                {
                    app.net_editor.stop_multi_pie();
                }
            } else if ui
                .add(
                    Button::new(
                        RichText::new("Start Multi-Client PIE")
                            .size(10.5)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(theme::ACCENT_GREEN_DIM)
                    .stroke(Stroke::new(1.0, theme::ACCENT_GREEN)),
                )
                .clicked()
            {
                let _ = app.net_editor.start_multi_pie();
            }
        });

        // Emulation profile selector + sliders
        let mut emu_changed = false;
        ui.horizontal(|ui| {
            ui.label(RichText::new("WAN").size(10.5).color(theme::TEXT_MUTED));
            ComboBox::from_id_salt("net_emu_preset_combo")
                .width(104.0)
                .selected_text(NetEditorState::emulation_preset_label(
                    app.net_editor.emulation_preset,
                ))
                .show_ui(ui, |ui| {
                    for idx in 0..4usize {
                        if ui
                            .selectable_value(
                                &mut app.net_editor.emulation_preset,
                                idx,
                                NetEditorState::emulation_preset_label(idx),
                            )
                            .clicked()
                        {
                            app.net_editor.emulation = NetEditorState::emulation_preset_config(idx);
                            emu_changed = true;
                        }
                    }
                });
        });

        ui.horizontal(|ui| {
            ui.label(RichText::new("Latency").size(10.0).color(theme::TEXT_MUTED));
            emu_changed |= ui
                .add(
                    Slider::new(&mut app.net_editor.emulation.latency_ms, 0.0..=300.0)
                        .suffix(" ms")
                        .fixed_decimals(0),
                )
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Jitter ").size(10.0).color(theme::TEXT_MUTED));
            emu_changed |= ui
                .add(
                    Slider::new(&mut app.net_editor.emulation.jitter_ms, 0.0..=50.0)
                        .suffix(" ms")
                        .fixed_decimals(0),
                )
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Loss   ").size(10.0).color(theme::TEXT_MUTED));
            emu_changed |= ui
                .add(
                    Slider::new(&mut app.net_editor.emulation.packet_loss_pct, 0.0..=25.0)
                        .suffix(" %")
                        .fixed_decimals(1),
                )
                .changed();
        });
        if emu_changed {
            app.net_editor.emulation.enabled = true;
            let cfg = app.net_editor.emulation;
            app.net_editor.apply_emulation(cfg);
        }

        ui.horizontal_wrapped(|ui| {
            if ui
                .checkbox(&mut app.net_editor.prediction_enabled, "Prediction")
                .changed()
            {
                let on = app.net_editor.prediction_enabled;
                if let Some(mp) = &mut app.net_editor.multi_pie {
                    mp.set_prediction_enabled(on);
                }
            }
            if ui
                .checkbox(&mut app.net_editor.lag_comp_enabled, "Lag Comp")
                .changed()
            {
                let on = app.net_editor.lag_comp_enabled;
                if let Some(mp) = &mut app.net_editor.multi_pie {
                    mp.set_lag_comp_enabled(on);
                }
            }
        });

        ui.horizontal_wrapped(|ui| {
            let can_act = app.net_editor.multi_pie.is_some();
            if ui
                .add_enabled(
                    can_act,
                    Button::new(RichText::new("Fire Lag-Comp Shot").size(10.5)),
                )
                .clicked()
            {
                let _ = app.net_editor.fire_demo_lag_comp_shot();
            }
            if ui
                .add_enabled(
                    can_act,
                    Button::new(RichText::new("Broadcast RPC").size(10.5)),
                )
                .clicked()
            {
                app.net_editor.broadcast_demo_rpc();
            }
        });

        if let Some(mp) = &app.net_editor.multi_pie {
            if let Some(hit) = mp.last_hit() {
                let (tag, col) = if hit.hit {
                    ("HIT", theme::ACCENT_GREEN)
                } else {
                    ("MISS", theme::ACCENT_RED)
                };
                ui.horizontal(|ui| {
                    theme::badge(ui, tag, col);
                    ui.label(
                        RichText::new(format!(
                            "Shot #{} · rewound {:.0} ms",
                            hit.request_id, hit.rewound_ms
                        ))
                        .monospace()
                        .size(9.5)
                        .color(theme::TEXT_MUTED),
                    );
                });
            }
        }

        ui.add_space(4.0);
        ui.label(
            RichText::new("Top-Down Reconciliation Radar")
                .size(10.5)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        draw_reconciliation_radar(ui, app.net_editor.multi_pie.as_ref());
    });
}

fn draw_reconciliation_radar(ui: &mut egui::Ui, multi_pie: Option<&MultiPieSession>) {
    let width = ui.available_width().max(180.0);
    let height = 195.0;
    let (rect, _resp) = ui.allocate_exact_size(egui::vec2(width, height), Sense::hover());
    let painter = ui.painter().with_clip_rect(rect);

    painter.rect_filled(rect, CornerRadius::same(5), theme::BG_INPUT);
    painter.rect_stroke(
        rect,
        CornerRadius::same(5),
        Stroke::new(1.0, theme::BORDER_STRONG),
        StrokeKind::Inside,
    );

    let center = rect.center();
    let max_radius = (rect.width().min(rect.height()) * 0.44).max(40.0);
    let world_extent = 12.0_f32;
    let to_screen = |p: Vec3| -> Pos2 {
        Pos2::new(
            center.x + (p.x / world_extent).clamp(-1.1, 1.1) * max_radius,
            center.y + (p.z / world_extent).clamp(-1.1, 1.1) * max_radius,
        )
    };

    // Grid rings & crosshairs
    let grid_col = Color32::from_rgba_unmultiplied(0x64, 0x74, 0x8B, 0x45);
    for frac in [0.33_f32, 0.66, 1.0] {
        painter.circle_stroke(center, max_radius * frac, Stroke::new(0.8, grid_col));
    }
    painter.line_segment(
        [Pos2::new(rect.left() + 8.0, center.y), Pos2::new(rect.right() - 8.0, center.y)],
        Stroke::new(0.8, grid_col),
    );
    painter.line_segment(
        [Pos2::new(center.x, rect.top() + 8.0), Pos2::new(center.x, rect.bottom() - 8.0)],
        Stroke::new(0.8, grid_col),
    );

    if let Some(mp) = multi_pie {
        // Draw latest Lag-Comp rewind ray & historical ghost hitbox
        if let Some((origin, dir, hit_pt, hit)) = mp.last_shot_ray() {
            let end_world = hit_pt.unwrap_or(origin + dir * 18.0);
            let p0 = to_screen(origin);
            let p1 = to_screen(end_world);
            let ray_col = if hit {
                theme::ACCENT_GREEN
            } else {
                theme::ACCENT_RED
            };
            painter.line_segment([p0, p1], Stroke::new(1.8, ray_col));
            painter.circle_filled(p1, 3.5, ray_col);
        }
        if let Some(hit) = mp.last_hit() {
            if let Some(box_center) = hit.hitbox_center_at_hit {
                let sc = to_screen(box_center);
                let half_px = (0.65 / world_extent) * max_radius;
                let ghost_rect = Rect::from_center_size(sc, egui::vec2(half_px * 2.0, half_px * 2.0));
                painter.rect_filled(
                    ghost_rect,
                    CornerRadius::same(2),
                    Color32::from_rgba_unmultiplied(0xA7, 0x8B, 0xFA, 0x55),
                );
                painter.rect_stroke(
                    ghost_rect,
                    CornerRadius::same(2),
                    Stroke::new(1.3, theme::ACCENT_VIOLET),
                    StrokeKind::Inside,
                );
            }
        }

        for (idx, peer) in mp.peers().iter().enumerate() {
            let srv = to_screen(peer.server_pos);
            let pred = to_screen(peer.predicted_pos);
            let interp = to_screen(peer.interpolated_pos);

            // Authoritative Server circle + ring
            painter.circle_stroke(srv, 7.5, Stroke::new(1.2, theme::ACCENT_GREEN));
            painter.circle_filled(srv, 3.8, theme::ACCENT_GREEN);

            if idx == 0 {
                // Error tether line between Predicted Client 0 and Authoritative Server
                painter.line_segment([srv, pred], Stroke::new(1.4, theme::ACCENT_CYAN));
                painter.circle_filled(pred, 4.5, theme::ACCENT_CYAN);
                painter.circle_stroke(pred, 6.2, Stroke::new(1.0, Color32::WHITE));
            } else {
                // Interpolated remote client marker (amber)
                painter.circle_filled(interp, 4.2, theme::ACCENT_AMBER);
            }

            painter.text(
                srv + egui::vec2(8.0, -7.0),
                Align2::LEFT_CENTER,
                format!("P{}", idx + 1),
                FontId::monospace(8.5),
                theme::TEXT_PRIMARY,
            );
        }
    } else {
        painter.text(
            center,
            Align2::CENTER_CENTER,
            "Click 'Start Multi-Client PIE'\nto plot live UDP prediction & rewind",
            FontId::proportional(10.5),
            theme::TEXT_DIM,
        );
    }

    // Bottom legend bar
    let legend_y = rect.bottom() - 10.0;
    let mut lx = rect.left() + 8.0;
    for (label, col) in [
        ("Server", theme::ACCENT_GREEN),
        ("Predicted", theme::ACCENT_CYAN),
        ("Interp", theme::ACCENT_AMBER),
        ("Ghost", theme::ACCENT_VIOLET),
    ] {
        painter.circle_filled(Pos2::new(lx + 3.0, legend_y), 3.0, col);
        let g = painter.layout_no_wrap(label.to_string(), FontId::monospace(8.5), theme::TEXT_MUTED);
        let w = g.size().x;
        painter.galley(Pos2::new(lx + 9.0, legend_y - g.size().y * 0.5), g, theme::TEXT_MUTED);
        lx += w + 18.0;
        if lx > rect.right() - 24.0 {
            break;
        }
    }
}

fn draw_replication_column(app: &mut EditorApp, ui: &mut egui::Ui) {
    theme::card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            RichText::new("3. Replication, RPC & Telemetry")
                .strong()
                .size(11.5)
                .color(theme::TEXT_PRIMARY),
        );
        ui.add_space(3.0);

        let (rtt_ms, tx_kbps, rx_kbps, packets, reconciles, lc_hits, source_label) =
            if let Some(mp) = &app.net_editor.multi_pie {
                let s = mp.server_stats();
                (
                    s.rtt_ms,
                    s.tx_bytes_per_sec / 1024.0,
                    s.rx_bytes_per_sec / 1024.0,
                    s.packets_sent + s.packets_received,
                    mp.total_reconciliations(),
                    mp.lag_comp_hits(),
                    format!("Multi-PIE Tick #{}", mp.server_tick()),
                )
            } else {
                let s = app.net_editor.codev.stats();
                (
                    s.rtt_ms,
                    s.tx_bytes_per_sec / 1024.0,
                    s.rx_bytes_per_sec / 1024.0,
                    s.packets_sent + s.packets_received,
                    0,
                    0,
                    "Co-Dev Transport".to_string(),
                )
            };

        ui.label(RichText::new(source_label).monospace().size(9.5).color(theme::ACCENT_TEAL));
        ui.add_space(2.0);

        // KPI cards grid
        ui.horizontal_wrapped(|ui| {
            draw_kpi_card(ui, "RTT", &format!("{rtt_ms:.1} ms"), theme::ACCENT_CYAN);
            draw_kpi_card(
                ui,
                "Tx/Rx",
                &format!("{tx_kbps:.1}/{rx_kbps:.1} KB/s"),
                theme::ACCENT_GREEN,
            );
            draw_kpi_card(ui, "Packets", &format!("{packets}"), theme::ACCENT_AMBER);
            draw_kpi_card(ui, "Reconciles", &format!("{reconciles}"), theme::ACCENT_VIOLET);
            draw_kpi_card(ui, "LC Hits", &format!("{lc_hits}"), theme::ACCENT_TEAL);
        });

        ui.separator();
        ui.label(
            RichText::new("Replicated Scene Entities")
                .size(10.5)
                .strong()
                .color(theme::TEXT_MUTED),
        );

        let mut net_rows = Vec::new();
        for entity in app.scene.world.iter().map(|r| r.entity()) {
            let Ok(nid) = app.scene.world.get::<&NetworkIdentity>(entity) else {
                continue;
            };
            let rate_hz = app
                .scene
                .world
                .get::<&NetworkSyncState>(entity)
                .map(|s| s.send_rate_hz)
                .unwrap_or(20);
            let name = app.entity_name(entity);
            let lock_label = app
                .scene
                .guid_of(entity)
                .and_then(|g| app.net_editor.codev.locked_by(g))
                .map(|(_, who)| who)
                .unwrap_or_else(|| "—".to_string());
            net_rows.push((
                name,
                nid.net_id,
                format!("{:?}", nid.authority),
                nid.owner_peer,
                rate_hz,
                lock_label,
            ));
        }

        if net_rows.is_empty() {
            ui.label(
                RichText::new("No entities carry NetworkIdentity yet. Select one and add it in Inspector.")
                    .size(9.5)
                    .color(theme::TEXT_DIM),
            );
        } else {
            ScrollArea::horizontal()
                .id_salt("net_entities_hscroll")
                .show(ui, |ui| {
                    egui::Grid::new("net_entities_grid")
                        .striped(true)
                        .spacing([8.0, 3.0])
                        .show(ui, |ui| {
                            for hdr in ["Name", "Net ID", "Auth", "Owner", "Hz", "Lock"] {
                                ui.label(RichText::new(hdr).size(9.5).strong().color(theme::TEXT_DIM));
                            }
                            ui.end_row();
                            for (name, net_id, auth, owner, hz, lock) in net_rows {
                                ui.label(RichText::new(name).size(9.5).color(theme::TEXT_PRIMARY));
                                ui.label(RichText::new(format!("{net_id}")).monospace().size(9.5).color(theme::ACCENT_CYAN));
                                ui.label(RichText::new(auth).size(9.5).color(theme::TEXT_MUTED));
                                ui.label(RichText::new(format!("{owner}")).monospace().size(9.5).color(theme::TEXT_MUTED));
                                ui.label(RichText::new(format!("{hz}")).monospace().size(9.5).color(theme::ACCENT_TEAL));
                                let lock_col = if lock == "—" { theme::TEXT_DIM } else { theme::ACCENT_AMBER };
                                ui.label(RichText::new(lock).size(9.5).color(lock_col));
                                ui.end_row();
                            }
                        });
                });
        }

        ui.separator();
        ui.label(
            RichText::new("Recent RPC Audit Log")
                .size(10.5)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        egui::Frame::NONE
            .fill(theme::BG_INPUT)
            .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(egui::Margin::same(6))
            .show(ui, |ui| {
                ScrollArea::vertical()
                    .id_salt("net_rpc_scroll")
                    .max_height(150.0)
                    .stick_to_bottom(true)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let rpcs = app
                            .net_editor
                            .multi_pie
                            .as_ref()
                            .map(MultiPieSession::recent_rpcs)
                            .unwrap_or(&[]);
                        if rpcs.is_empty() {
                            ui.label(
                                RichText::new("No RPC calls recorded yet. Start Multi-PIE and click 'Broadcast RPC'.")
                                    .size(9.5)
                                    .color(theme::TEXT_DIM),
                            );
                        } else {
                            for entry in rpcs.iter().rev().take(24) {
                                ui.horizontal_wrapped(|ui| {
                                    let (tag, col) = if entry.accepted {
                                        ("OK", theme::ACCENT_GREEN)
                                    } else {
                                        ("DENY", theme::ACCENT_RED)
                                    };
                                    theme::badge(ui, tag, col);
                                    ui.label(
                                        RichText::new(format!(
                                            "t{} · {} · {}",
                                            entry.tick, entry.call.method, entry.call.sender
                                        ))
                                        .monospace()
                                        .size(9.5)
                                        .color(theme::TEXT_PRIMARY),
                                    );
                                    if !entry.accepted {
                                        ui.label(
                                            RichText::new(&entry.reason)
                                                .size(9.0)
                                                .color(theme::ACCENT_AMBER),
                                        );
                                    }
                                });
                            }
                        }
                    });
            });
    });
}

fn draw_kpi_card(ui: &mut egui::Ui, label: &str, value: &str, accent: Color32) {
    egui::Frame::NONE
        .fill(theme::BG_INPUT)
        .stroke(Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 0x70),
        ))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(8, 5))
        .show(ui, |ui| {
            ui.set_min_width(72.0);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 1.0;
                ui.label(RichText::new(label).size(9.0).color(theme::TEXT_DIM));
                ui.label(RichText::new(value).monospace().strong().size(11.0).color(accent));
            });
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::default_scene::build_default_3d_scene;

    #[test]
    fn demo_peer_loopback_locks_chats_and_pings() {
        let (mut scene, _hero) = build_default_3d_scene();
        let mut net = NetEditorState::default();
        assert_eq!(net.codev.role(), CoDevRole::Offline);
        assert!(net.multi_pie.is_none());

        let msg = net.spawn_demo_peer(&mut scene).expect("spawn demo peer");
        assert!(msg.contains(DEMO_PEER_NAME));
        assert_eq!(net.codev.role(), CoDevRole::Host);
        assert!(!net.codev.peers().is_empty());
        assert!(!net.codev.chat_log().is_empty());
        assert!(!net.codev.pings().is_empty());

        // Find the locked entity and verify the host respects the remote teammate's soft lock.
        let locked_guid = net
            .codev
            .peers()
            .iter()
            .find_map(|p| p.locked_entity)
            .or_else(|| {
                scene.roots().iter().find_map(|e| {
                    let g = scene.guid_of(*e)?;
                    net.codev.is_locked_by_other(g).then_some(g)
                })
            });
        let locked_guid = locked_guid.expect("demo peer should lock a scene entity");
        assert!(net.codev.is_locked_by_other(locked_guid));
        assert!(!net.codev.apply_local_op(
            &mut scene,
            CoDevOp::SetName {
                guid: locked_guid,
                name: "BlockedRename".to_string(),
            }
        ));

        net.disconnect_codev();
        assert_eq!(net.codev.role(), CoDevRole::Offline);
    }

    #[test]
    fn multi_pie_steps_reconciles_and_fires_lag_comp_shot() {
        let mut net = NetEditorState {
            client_count: 3,
            emulation: NetEmulationConfig::lan(),
            ..Default::default()
        };
        net.start_multi_pie().expect("start multi-pie");

        let mut scene = Scene::new("Empty");
        for _ in 0..30 {
            net.tick(&mut scene, 1.0 / 60.0, Vec3::ZERO, Vec3::ZERO, None);
        }
        net.broadcast_demo_rpc();
        for _ in 0..10 {
            net.tick(&mut scene, 1.0 / 60.0, Vec3::ZERO, Vec3::ZERO, None);
        }

        let shot_msg = net.fire_demo_lag_comp_shot();
        assert!(shot_msg.is_some(), "expected lag-comp shot response");

        let mp = net.multi_pie.as_ref().unwrap();
        assert_eq!(mp.peers().len(), 3);
        assert!(mp.lag_comp_shots() >= 1);
        assert!(mp.server_tick() > 0);
        assert!(!mp.recent_rpcs().is_empty());

        net.stop_multi_pie();
        assert!(net.multi_pie.is_none());
    }
}
