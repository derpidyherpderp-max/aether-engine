//! Real loopback UDP 1-Server + N-Client Multi-PIE harness wiring replication,
//! prediction, reconciliation, lag compensation, and RPC routing together.

use crate::codev::peer_color;
use crate::error::NetError;
use crate::prediction::{
    simulate_kinematic_step, HitboxEntry, KinematicState, LagCompHitRequest, LagCompHitResult,
    LagCompensator, PlayerInputCmd, PredictedEntityController, WorldHitboxFrame,
};
use crate::protocol::{
    decode_packet, encode_packet, seq_more_recent, ChannelKind, NetMessage, PeerId,
    ReliabilityTracker, AETHNET_PROTOCOL_VERSION,
};
use crate::replication::{EntityNetState, ReplicatedValue, ReplicationServer, SnapshotBuffer};
use crate::rpc::{RpcCall, RpcLogEntry, RpcPermission, RpcReliability, RpcRouter, RpcTarget};
use crate::transport::{NetEmulationConfig, NetStats, UdpEndpoint};
use aether_core::EntityGuid;
use glam::{Quat, Vec3};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::net::SocketAddr;

const TICK_INTERVAL_MS: f64 = 1000.0 / 60.0;
const SNAPSHOT_INTERVAL_MS: f64 = 1000.0 / 20.0;
const HEARTBEAT_INTERVAL_MS: u64 = 200;
const RETRANSMIT_RTO_MS: u64 = 180;
const HITBOX_HALF_EXTENTS: Vec3 = Vec3::new(0.6, 0.9, 0.6);
const HITBOX_CENTER_OFFSET: Vec3 = Vec3::new(0.0, 0.9, 0.0);

/// Per-client telemetry snapshot rendered by the Multi-PIE radar visualizer.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiPiePeerSnapshot {
    pub peer_id: PeerId,
    pub label: String,
    pub color: [f32; 4],
    pub server_pos: Vec3,
    pub predicted_pos: Vec3,
    pub interpolated_pos: Vec3,
    pub rtt_ms: f32,
    pub reconciliations: u64,
    pub last_error_m: f32,
}

struct ServerPeerSlot {
    peer_id: PeerId,
    addr: SocketAddr,
    guid: EntityGuid,
    kinematic: KinematicState,
    last_processed_seq: u32,
    has_processed_input: bool,
    reliability: ReliabilityTracker,
    snapshot_seq_to_tick: HashMap<u32, u32>,
}

struct ClientSlot {
    peer_id: PeerId,
    label: String,
    guid: EntityGuid,
    endpoint: UdpEndpoint,
    reliability: ReliabilityTracker,
    controller: PredictedEntityController,
    snapshot_buffer: SnapshotBuffer,
    recent_inputs: VecDeque<PlayerInputCmd>,
    next_input_seq: u32,
    orbit_phase: f32,
    orbit_radius: f32,
    orbit_speed: f32,
    last_heartbeat_ms: u64,
}

/// Real loopback UDP multiplayer simulation hosting 1 authoritative server and 2..=4 clients.
pub struct MultiPieSession {
    running: bool,
    emulation: NetEmulationConfig,
    lag_comp_enabled: bool,
    prediction_enabled: bool,
    server_endpoint: UdpEndpoint,
    replication_server: ReplicationServer,
    lag_compensator: LagCompensator,
    rpc_router: RpcRouter,
    server_peers: Vec<ServerPeerSlot>,
    server_addr_to_idx: HashMap<SocketAddr, usize>,
    clients: Vec<ClientSlot>,
    sim_time_ms: f64,
    tick_accum_ms: f64,
    snapshot_accum_ms: f64,
    next_rpc_id: u32,
    next_shot_id: u32,
    last_hit: Option<LagCompHitResult>,
    last_shot_ray: Option<(Vec3, Vec3, Option<Vec3>, bool)>,
    lag_comp_hits: u64,
    lag_comp_shots: u64,
}

impl MultiPieSession {
    /// Binds an authoritative loopback server and `client_count` (`2..=4`) client UDP sockets,
    /// performs real handshake negotiation, and activates `emulation`.
    pub fn start(client_count: usize, emulation: NetEmulationConfig) -> Result<Self, NetError> {
        let count = client_count.clamp(2, 4);
        let server_endpoint = UdpEndpoint::bind("127.0.0.1:0")?;
        let server_addr = server_endpoint.local_addr();

        let mut rpc_router = RpcRouter::new();
        rpc_router.register("Ping", RpcPermission::AnyClient);
        rpc_router.register("Chat", RpcPermission::AnyClient);
        rpc_router.register("SpawnMarker", RpcPermission::AnyClient);
        rpc_router.register("TriggerFx", RpcPermission::AnyClient);
        rpc_router.register("FireWeapon", RpcPermission::OwnerOnly);
        rpc_router.register("AdminReset", RpcPermission::ServerOnly);

        let mut replication_server = ReplicationServer::new();
        let mut server_peers = Vec::with_capacity(count);
        let mut server_addr_to_idx = HashMap::with_capacity(count);
        let mut clients = Vec::with_capacity(count);

        for idx in 0..count {
            let client_endpoint = UdpEndpoint::bind("127.0.0.1:0")?;
            let client_addr = client_endpoint.local_addr();
            let peer_id = PeerId((idx + 1) as u64);
            let guid = EntityGuid::new();
            let initial_pos = if idx == 0 {
                Vec3::ZERO
            } else {
                let angle = (idx as f32 - 1.0) * std::f32::consts::TAU / ((count - 1).max(1) as f32);
                let radius = 4.5 + (idx as f32) * 1.25;
                Vec3::new(angle.cos() * radius, 0.0, angle.sin() * radius)
            };
            let initial_state = KinematicState {
                position: initial_pos,
                velocity: Vec3::ZERO,
                grounded: true,
                yaw: 0.0,
            };

            replication_server.upsert_entity(EntityNetState {
                guid,
                net_id: peer_id.0,
                owner_peer: peer_id,
                name: format!("Player {}", idx + 1),
                position: initial_pos,
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
                relevance_radius: 120.0,
                properties: BTreeMap::new(),
            });

            server_addr_to_idx.insert(client_addr, idx);
            server_peers.push(ServerPeerSlot {
                peer_id,
                addr: client_addr,
                guid,
                kinematic: initial_state,
                last_processed_seq: 0,
                has_processed_input: false,
                reliability: ReliabilityTracker::new(),
                snapshot_seq_to_tick: HashMap::new(),
            });

            clients.push(ClientSlot {
                peer_id,
                label: if idx == 0 {
                    "Client 1 (Local)".to_string()
                } else {
                    format!("Client {} (Bot)", idx + 1)
                },
                guid,
                endpoint: client_endpoint,
                reliability: ReliabilityTracker::new(),
                controller: PredictedEntityController::new(initial_state),
                snapshot_buffer: SnapshotBuffer::new(100.0),
                recent_inputs: VecDeque::new(),
                next_input_seq: 1,
                orbit_phase: (idx as f32) * 1.9,
                orbit_radius: 4.5 + (idx as f32) * 1.25,
                orbit_speed: if idx % 2 == 0 { 0.85 } else { -1.15 },
                last_heartbeat_ms: 0,
            });
        }

        let mut session = Self {
            running: true,
            emulation,
            lag_comp_enabled: true,
            prediction_enabled: true,
            server_endpoint,
            replication_server,
            lag_compensator: LagCompensator::new(500.0),
            rpc_router,
            server_peers,
            server_addr_to_idx,
            clients,
            sim_time_ms: 0.0,
            tick_accum_ms: 0.0,
            snapshot_accum_ms: 0.0,
            next_rpc_id: 1,
            next_shot_id: 1,
            last_hit: None,
            last_shot_ray: None,
            lag_comp_hits: 0,
            lag_comp_shots: 0,
        };

        // Run a clean initial loopback handshake before enabling synthetic loss/latency.
        session.perform_initial_handshakes(server_addr);
        session.record_hitbox_frame();
        session.broadcast_snapshots();
        session.apply_emulation_to_endpoints();

        Ok(session)
    }

    /// Stops the session cleanly.
    pub fn stop(&mut self) {
        self.running = false;
    }

    /// Returns `true` while the simulation harness is running.
    pub fn is_running(&self) -> bool {
        self.running
    }

    /// Advances clients, server physics ticks, snapshot replication, and loopback UDP transport.
    pub fn step(&mut self, dt: f32, local_move_dir: Vec3, jump: bool, sprint: bool) {
        if !self.running {
            return;
        }
        self.step_inner(dt, local_move_dir, jump, sprint, true);
    }

    /// Updates WAN emulation settings across the server and every client endpoint.
    pub fn set_emulation(&mut self, emulation: NetEmulationConfig) {
        self.emulation = emulation;
        self.apply_emulation_to_endpoints();
    }

    /// Returns the active WAN emulation configuration.
    pub fn emulation(&self) -> NetEmulationConfig {
        self.emulation
    }

    /// Enables or disables local client-side prediction across all clients.
    pub fn set_prediction_enabled(&mut self, enabled: bool) {
        self.prediction_enabled = enabled;
        for client in &mut self.clients {
            client.controller.set_prediction_enabled(enabled);
        }
    }

    /// Returns whether client-side prediction is enabled.
    pub fn prediction_enabled(&self) -> bool {
        self.prediction_enabled
    }

    /// Enables or disables server-side hitbox rewind during shot validation.
    pub fn set_lag_comp_enabled(&mut self, enabled: bool) {
        self.lag_comp_enabled = enabled;
    }

    /// Returns whether server-side lag compensation is enabled.
    pub fn lag_comp_enabled(&self) -> bool {
        self.lag_comp_enabled
    }

    /// Fires a ray from `shooter_idx` toward `shooter`'s interpolated/perceived view of
    /// `target_idx`, transmits `LagCompHitReq` over loopback UDP, and returns the server result.
    pub fn fire_lag_compensated_shot(
        &mut self,
        shooter_idx: usize,
        target_idx: usize,
    ) -> Option<LagCompHitResult> {
        if !self.running || shooter_idx >= self.clients.len() || target_idx >= self.clients.len() {
            return None;
        }

        let target_guid = self.clients[target_idx].guid;
        let shooter_peer = self.clients[shooter_idx].peer_id;
        let target_peer = self.clients[target_idx].peer_id;

        let shooter_origin = self.clients[shooter_idx].controller.state().position + HITBOX_CENTER_OFFSET;
        let view_time_ms = self.sim_time_ms - self.clients[shooter_idx].snapshot_buffer.interp_delay_ms();
        let perceived_target_pos = self.clients[shooter_idx]
            .snapshot_buffer
            .sample_entity(target_guid, self.sim_time_ms)
            .map(|(p, _, _)| p)
            .unwrap_or(self.server_peers[target_idx].kinematic.position);
        let target_center = perceived_target_pos + HITBOX_CENTER_OFFSET;

        let diff = target_center - shooter_origin;
        let ray_dir = if diff.length_squared() > 1e-8 {
            diff.normalize()
        } else {
            Vec3::NEG_Z
        };

        let request_id = self.next_shot_id;
        self.next_shot_id += 1;
        let req = LagCompHitRequest {
            request_id,
            shooter: shooter_peer,
            target: target_peer,
            ray_origin: shooter_origin,
            ray_dir,
            max_dist: 64.0,
            client_view_time_ms: view_time_ms,
        };

        self.lag_comp_shots += 1;
        self.last_shot_ray = Some((shooter_origin, ray_dir, None, false));

        let msg = NetMessage::LagCompHitReq(req);
        let server_addr = self.server_endpoint.local_addr();
        let now_ms = self.now_ms();
        let client = &mut self.clients[shooter_idx];
        let seq = client.reliability.next_seq();
        let (ack, ack_bits) = client.reliability.ack_header();
        if let Ok(bytes) = encode_packet(ChannelKind::ReliableOrdered, seq, ack, ack_bits, &msg) {
            client
                .reliability
                .record_reliable_sent(seq, server_addr, bytes.clone(), now_ms);
            client.endpoint.send_to(server_addr, bytes, now_ms);
        }

        // Pump loopback UDP in realistic 10 ms increments until the response arrives.
        for _ in 0..120 {
            self.step_inner(0.010, Vec3::ZERO, false, false, false);
            if let Some(res) = self.last_hit {
                if res.request_id == request_id {
                    return Some(res);
                }
            }
        }

        None
    }

    /// Sends a demo RPC from client 0 to the authoritative server over loopback UDP.
    pub fn send_demo_rpc(&mut self, method: impl Into<String>, args: Vec<ReplicatedValue>) {
        if !self.running || self.clients.is_empty() {
            return;
        }
        let rpc_id = self.next_rpc_id;
        self.next_rpc_id += 1;
        let server_addr = self.server_endpoint.local_addr();
        let now_ms = self.now_ms();
        let client = &mut self.clients[0];
        let call = RpcCall {
            rpc_id,
            method: method.into(),
            sender: client.peer_id,
            target: RpcTarget::AllClients,
            reliability: RpcReliability::ReliableOrdered,
            args,
        };
        let msg = NetMessage::Rpc(call);
        let seq = client.reliability.next_seq();
        let (ack, ack_bits) = client.reliability.ack_header();
        if let Ok(bytes) = encode_packet(ChannelKind::ReliableOrdered, seq, ack, ack_bits, &msg) {
            client
                .reliability
                .record_reliable_sent(seq, server_addr, bytes.clone(), now_ms);
            client.endpoint.send_to(server_addr, bytes, now_ms);
            client.endpoint.flush_outbound(now_ms);
        }
    }

    /// Returns per-peer authoritative, predicted, and interpolated positions for visualization.
    pub fn peers(&self) -> Vec<MultiPiePeerSnapshot> {
        let observer = self.clients.first();
        self.clients
            .iter()
            .enumerate()
            .map(|(idx, client)| {
                let server_pos = self.server_peers[idx].kinematic.position;
                let predicted_pos = client.controller.state().position;
                let interpolated_pos = observer
                    .and_then(|obs| obs.snapshot_buffer.sample_entity(client.guid, self.sim_time_ms))
                    .map(|(p, _, _)| p)
                    .unwrap_or(server_pos);
                MultiPiePeerSnapshot {
                    peer_id: client.peer_id,
                    label: client.label.clone(),
                    color: peer_color(client.peer_id),
                    server_pos,
                    predicted_pos,
                    interpolated_pos,
                    rtt_ms: client.endpoint.stats().rtt_ms,
                    reconciliations: client.controller.reconciliation_count(),
                    last_error_m: client.controller.last_error_m(),
                }
            })
            .collect()
    }

    /// Returns the most recent lag-compensation shot validation result.
    pub fn last_hit(&self) -> Option<&LagCompHitResult> {
        self.last_hit.as_ref()
    }

    /// Returns `(origin, dir, hit_point, hit)` for the most recent shot ray.
    pub fn last_shot_ray(&self) -> Option<(Vec3, Vec3, Option<Vec3>, bool)> {
        self.last_shot_ray
    }

    /// Returns recent server RPC authorization log entries.
    pub fn recent_rpcs(&self) -> &[RpcLogEntry] {
        self.rpc_router.recent_log()
    }

    /// Returns transport statistics for the authoritative server socket.
    pub fn server_stats(&self) -> NetStats {
        self.server_endpoint.stats()
    }

    /// Returns transport statistics for client `idx`.
    pub fn client_stats(&self, idx: usize) -> Option<NetStats> {
        self.clients.get(idx).map(|c| c.endpoint.stats())
    }

    /// Returns the server's most recently committed snapshot tick.
    pub fn server_tick(&self) -> u32 {
        self.replication_server.current_tick()
    }

    /// Returns the cumulative count of client reconciliation corrections across all peers.
    pub fn total_reconciliations(&self) -> u64 {
        self.clients
            .iter()
            .map(|c| c.controller.reconciliation_count())
            .sum()
    }

    /// Returns total confirmed hits recorded by lag-compensation checks.
    pub fn lag_comp_hits(&self) -> u64 {
        self.lag_comp_hits
    }

    /// Returns total shot requests submitted through the harness.
    pub fn lag_comp_shots(&self) -> u64 {
        self.lag_comp_shots
    }

    fn now_ms(&self) -> u64 {
        self.sim_time_ms.round() as u64
    }

    fn apply_emulation_to_endpoints(&mut self) {
        let half = self.emulation.split_bidirectional();
        self.server_endpoint.set_emulation(half);
        for client in &mut self.clients {
            client.endpoint.set_emulation(half);
        }
    }

    fn perform_initial_handshakes(&mut self, server_addr: SocketAddr) {
        let disabled = NetEmulationConfig::default();
        self.server_endpoint.set_emulation(disabled);
        for client in &mut self.clients {
            client.endpoint.set_emulation(disabled);
            let req = NetMessage::HandshakeReq {
                client_name: client.label.clone(),
                protocol_version: AETHNET_PROTOCOL_VERSION,
            };
            let seq = client.reliability.next_seq();
            if let Ok(bytes) = encode_packet(ChannelKind::ReliableOrdered, seq, 0, 0, &req) {
                client.endpoint.send_to(server_addr, bytes, 0);
            }
        }
        let incoming = self.server_endpoint.poll_recv(0);
        for (src, bytes) in incoming {
            if let (Ok((header, NetMessage::HandshakeReq { .. })), Some(&idx)) =
                (decode_packet(&bytes), self.server_addr_to_idx.get(&src))
            {
                let slot = &mut self.server_peers[idx];
                slot.reliability.on_packet_received(header.seq);
                let ack = NetMessage::HandshakeAck {
                    peer_id: slot.peer_id,
                    accepted: true,
                    reason: "ok".to_string(),
                };
                let seq = slot.reliability.next_seq();
                let (ack_seq, ack_bits) = slot.reliability.ack_header();
                if let Ok(out) = encode_packet(ChannelKind::ReliableOrdered, seq, ack_seq, ack_bits, &ack) {
                    self.server_endpoint.send_to(src, out, 0);
                }
            }
        }
        for client in &mut self.clients {
            for (_, bytes) in client.endpoint.poll_recv(0) {
                if let Ok((header, NetMessage::HandshakeAck { .. })) = decode_packet(&bytes) {
                    client.reliability.on_packet_received(header.seq);
                    client.reliability.on_ack_received(header.ack, header.ack_bits, 0);
                }
            }
        }
    }

    fn step_inner(
        &mut self,
        dt: f32,
        local_move_dir: Vec3,
        jump: bool,
        sprint: bool,
        submit_new_inputs: bool,
    ) {
        let clamped_dt = dt.clamp(0.0, 0.1);
        let dt_ms = f64::from(clamped_dt) * 1000.0;
        self.sim_time_ms += dt_ms;
        self.tick_accum_ms += dt_ms;
        self.snapshot_accum_ms += dt_ms;
        let now_ms = self.now_ms();
        let server_addr = self.server_endpoint.local_addr();
        let server_tick = self.replication_server.current_tick();

        // Generate inputs and send periodic heartbeats from each client.
        for (idx, client) in self.clients.iter_mut().enumerate() {
            // Retransmit due reliable packets.
            for (_, addr, bytes) in client.reliability.collect_retransmits(now_ms, RETRANSMIT_RTO_MS) {
                client.endpoint.send_to(addr, bytes, now_ms);
            }

            if submit_new_inputs {
                let (move_dir, wants_jump, wants_sprint, yaw) = if idx == 0 {
                    let yaw = if local_move_dir.length_squared() > 1e-4 {
                        local_move_dir.x.atan2(local_move_dir.z)
                    } else {
                        client.controller.state().yaw
                    };
                    (local_move_dir, jump, sprint, yaw)
                } else {
                    client.orbit_phase += client.orbit_speed * clamped_dt;
                    let target = Vec3::new(
                        client.orbit_phase.cos() * client.orbit_radius,
                        0.0,
                        client.orbit_phase.sin() * client.orbit_radius,
                    );
                    let to_target = target - client.controller.state().position;
                    let flat = Vec3::new(to_target.x, 0.0, to_target.z);
                    let dir = if flat.length_squared() > 0.04 {
                        flat.normalize()
                    } else {
                        Vec3::new(-client.orbit_phase.sin(), 0.0, client.orbit_phase.cos())
                    };
                    (dir, false, false, dir.x.atan2(dir.z))
                };

                let seq = client.next_input_seq;
                client.next_input_seq = client.next_input_seq.wrapping_add(1);
                let cmd = PlayerInputCmd {
                    seq,
                    tick: server_tick,
                    move_dir,
                    jump: wants_jump,
                    sprint: wants_sprint,
                    yaw,
                    dt: clamped_dt,
                };
                client.controller.push_input(cmd);
                if client.recent_inputs.len() >= 4 {
                    client.recent_inputs.pop_front();
                }
                client.recent_inputs.push_back(cmd);

                let batch = NetMessage::InputBatch {
                    peer_id: client.peer_id,
                    inputs: client.recent_inputs.iter().copied().collect(),
                };
                let pkt_seq = client.reliability.next_seq();
                let (ack, ack_bits) = client.reliability.ack_header();
                if let Ok(bytes) =
                    encode_packet(ChannelKind::UnreliableSequenced, pkt_seq, ack, ack_bits, &batch)
                {
                    client.endpoint.send_to(server_addr, bytes, now_ms);
                }
            }

            if now_ms.saturating_sub(client.last_heartbeat_ms) >= HEARTBEAT_INTERVAL_MS {
                client.last_heartbeat_ms = now_ms;
                let hb = NetMessage::Heartbeat { sent_ms: now_ms };
                let pkt_seq = client.reliability.next_seq();
                let (ack, ack_bits) = client.reliability.ack_header();
                if let Ok(bytes) = encode_packet(ChannelKind::Unreliable, pkt_seq, ack, ack_bits, &hb)
                {
                    client.endpoint.send_to(server_addr, bytes, now_ms);
                }
            }

            client.endpoint.flush_outbound(now_ms);
        }

        // Retransmit due reliable packets on server.
        for slot in &mut self.server_peers {
            for (_, addr, bytes) in slot.reliability.collect_retransmits(now_ms, RETRANSMIT_RTO_MS) {
                self.server_endpoint.send_to(addr, bytes, now_ms);
            }
        }

        // Poll server socket.
        let server_incoming = self.server_endpoint.poll_recv(now_ms);
        for (src, bytes) in server_incoming {
            let Some(&idx) = self.server_addr_to_idx.get(&src) else {
                continue;
            };
            let Ok((header, msg)) = decode_packet(&bytes) else {
                continue;
            };
            self.process_server_packet(idx, header.channel, header.seq, header.ack, header.ack_bits, msg, now_ms);
        }

        // Fixed-rate authoritative hitbox history recording.
        while self.tick_accum_ms >= TICK_INTERVAL_MS {
            self.tick_accum_ms -= TICK_INTERVAL_MS;
            self.record_hitbox_frame();
        }

        // Fixed-rate snapshot replication broadcast.
        while self.snapshot_accum_ms >= SNAPSHOT_INTERVAL_MS {
            self.snapshot_accum_ms -= SNAPSHOT_INTERVAL_MS;
            self.broadcast_snapshots();
        }

        self.server_endpoint.flush_outbound(now_ms);

        // Poll all client sockets.
        let mut rtt_sum = 0.0_f32;
        let mut rtt_count = 0usize;
        for client in &mut self.clients {
            let incoming = client.endpoint.poll_recv(now_ms);
            for (_, bytes) in incoming {
                let Ok((header, msg)) = decode_packet(&bytes) else {
                    continue;
                };
                client.reliability.on_ack_received(header.ack, header.ack_bits, now_ms);
                let is_new = client.reliability.on_packet_received(header.seq);
                if header.channel == ChannelKind::ReliableOrdered && !is_new {
                    continue;
                }
                match msg {
                    NetMessage::Snapshot(snap) => {
                        client.snapshot_buffer.push_snapshot(&snap);
                    }
                    NetMessage::ServerInputAck(ack) => {
                        client.controller.reconcile(&ack, 0.05);
                    }
                    NetMessage::HeartbeatAck { echoed_ms } => {
                        if echoed_ms > 0 {
                            let sample = now_ms.saturating_sub(echoed_ms) as f32;
                            client.reliability.note_rtt(sample);
                            client.endpoint.note_rtt(sample);
                        }
                    }
                    NetMessage::LagCompHitResp(res) => {
                        if res.hit {
                            self.lag_comp_hits += 1;
                        }
                        if let Some((origin, dir, _, _)) = self.last_shot_ray {
                            self.last_shot_ray = Some((origin, dir, res.hit_point, res.hit));
                        }
                        self.last_hit = Some(res);
                    }
                    _ => {}
                }
            }
            client
                .endpoint
                .set_packets_retransmitted(client.reliability.retransmitted_count());
            client.endpoint.set_active_peers(1);
            client.endpoint.update_rates(now_ms);

            let rtt = client.endpoint.stats().rtt_ms;
            if rtt > 0.0 {
                rtt_sum += rtt;
                rtt_count += 1;
            }
        }

        if rtt_count > 0 {
            self.server_endpoint.note_rtt(rtt_sum / rtt_count as f32);
        }
        let server_retrans = self
            .server_peers
            .iter()
            .map(|p| p.reliability.retransmitted_count())
            .sum();
        self.server_endpoint.set_packets_retransmitted(server_retrans);
        self.server_endpoint.set_active_peers(self.clients.len());
        self.server_endpoint.update_rates(now_ms);
    }

    #[allow(clippy::too_many_arguments)]
    fn process_server_packet(
        &mut self,
        idx: usize,
        channel: ChannelKind,
        seq: u32,
        ack: u32,
        ack_bits: u32,
        msg: NetMessage,
        now_ms: u64,
    ) {
        let (peer_id, addr, acked_seqs, is_new) = {
            let slot = &mut self.server_peers[idx];
            let acked = slot.reliability.on_ack_received(ack, ack_bits, now_ms);
            let is_new = slot.reliability.on_packet_received(seq);
            (slot.peer_id, slot.addr, acked, is_new)
        };

        for acked_seq in acked_seqs {
            if let Some(snap_tick) = self.server_peers[idx].snapshot_seq_to_tick.remove(&acked_seq) {
                self.replication_server.ack_client_tick(peer_id, snap_tick);
            }
        }

        if channel == ChannelKind::ReliableOrdered && !is_new {
            return;
        }

        match msg {
            NetMessage::InputBatch { inputs, .. } => {
                let server_tick = self.replication_server.current_tick();
                let mut processed_any = false;
                for cmd in inputs {
                    let slot = &mut self.server_peers[idx];
                    if slot.has_processed_input && !seq_more_recent(cmd.seq, slot.last_processed_seq)
                    {
                        continue;
                    }
                    simulate_kinematic_step(&mut slot.kinematic, &cmd);
                    slot.last_processed_seq = cmd.seq;
                    slot.has_processed_input = true;
                    processed_any = true;
                }
                if processed_any {
                    let slot = &self.server_peers[idx];
                    let state = slot.kinematic;
                    let guid = slot.guid;
                    let last_seq = slot.last_processed_seq;
                    self.replication_server.upsert_entity(EntityNetState {
                        guid,
                        net_id: peer_id.0,
                        owner_peer: peer_id,
                        name: format!("Player {}", idx + 1),
                        position: state.position,
                        rotation: Quat::from_rotation_y(state.yaw),
                        scale: Vec3::ONE,
                        relevance_radius: 120.0,
                        properties: BTreeMap::new(),
                    });
                    self.replication_server
                        .set_client_interest(peer_id, state.position);
                    let ack_msg = NetMessage::ServerInputAck(crate::prediction::ServerInputAck {
                        peer_id,
                        last_processed_seq: last_seq,
                        server_tick,
                        state,
                    });
                    self.send_server_packet(idx, ChannelKind::UnreliableSequenced, &ack_msg, now_ms);
                }
            }
            NetMessage::Heartbeat { sent_ms } => {
                let reply = NetMessage::HeartbeatAck { echoed_ms: sent_ms };
                self.send_server_packet(idx, ChannelKind::Unreliable, &reply, now_ms);
            }
            NetMessage::Rpc(call) => {
                let tick = self.replication_server.current_tick();
                let entity_owner = Some(peer_id);
                if let Ok(target) =
                    self.rpc_router
                        .validate_and_route(call.clone(), false, entity_owner, tick)
                {
                    let rpc_msg = NetMessage::Rpc(call);
                    match target {
                        RpcTarget::Server => {}
                        RpcTarget::AllClients => {
                            for target_idx in 0..self.server_peers.len() {
                                self.send_server_packet(
                                    target_idx,
                                    ChannelKind::ReliableOrdered,
                                    &rpc_msg,
                                    now_ms,
                                );
                            }
                        }
                        RpcTarget::Others => {
                            for target_idx in 0..self.server_peers.len() {
                                if target_idx != idx {
                                    self.send_server_packet(
                                        target_idx,
                                        ChannelKind::ReliableOrdered,
                                        &rpc_msg,
                                        now_ms,
                                    );
                                }
                            }
                        }
                        RpcTarget::Client(dst) => {
                            if let Some(target_idx) =
                                self.server_peers.iter().position(|p| p.peer_id == dst)
                            {
                                self.send_server_packet(
                                    target_idx,
                                    ChannelKind::ReliableOrdered,
                                    &rpc_msg,
                                    now_ms,
                                );
                            }
                        }
                    }
                }
                let _ = addr;
            }
            NetMessage::LagCompHitReq(req) => {
                let result = if self.lag_comp_enabled {
                    self.lag_compensator.evaluate_shot(&req, self.sim_time_ms)
                } else {
                    let mut live_req = req;
                    live_req.client_view_time_ms = self.sim_time_ms;
                    self.lag_compensator
                        .evaluate_shot(&live_req, self.sim_time_ms)
                };
                let reply = NetMessage::LagCompHitResp(result);
                self.send_server_packet(idx, ChannelKind::ReliableOrdered, &reply, now_ms);
            }
            _ => {}
        }
    }

    fn record_hitbox_frame(&mut self) {
        let hitboxes = self
            .server_peers
            .iter()
            .map(|slot| HitboxEntry {
                peer_id: slot.peer_id,
                center: slot.kinematic.position + HITBOX_CENTER_OFFSET,
                half_extents: HITBOX_HALF_EXTENTS,
            })
            .collect();
        self.lag_compensator.record_frame(WorldHitboxFrame {
            tick: self.replication_server.current_tick(),
            time_ms: self.sim_time_ms,
            hitboxes,
        });
    }

    fn broadcast_snapshots(&mut self) {
        let tick = self.replication_server.commit_tick(self.sim_time_ms);
        let now_ms = self.now_ms();
        for idx in 0..self.server_peers.len() {
            let peer_id = self.server_peers[idx].peer_id;
            let snap = self.replication_server.build_snapshot_for_peer(peer_id);
            let msg = NetMessage::Snapshot(snap);
            if let Some(pkt_seq) =
                self.send_server_packet(idx, ChannelKind::UnreliableSequenced, &msg, now_ms)
            {
                let map = &mut self.server_peers[idx].snapshot_seq_to_tick;
                if map.len() >= 128 {
                    map.clear();
                }
                map.insert(pkt_seq, tick);
            }
        }
    }

    fn send_server_packet(
        &mut self,
        idx: usize,
        channel: ChannelKind,
        msg: &NetMessage,
        now_ms: u64,
    ) -> Option<u32> {
        let slot = &mut self.server_peers[idx];
        let seq = slot.reliability.next_seq();
        let (ack, ack_bits) = slot.reliability.ack_header();
        let addr = slot.addr;
        let bytes = encode_packet(channel, seq, ack, ack_bits, msg).ok()?;
        if channel == ChannelKind::ReliableOrdered {
            slot.reliability
                .record_reliable_sent(seq, addr, bytes.clone(), now_ms);
        }
        self.server_endpoint.send_to(addr, bytes, now_ms);
        Some(seq)
    }
}
