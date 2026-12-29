//! Concurrent collaborative editing (Co-Dev) over UDP with Lamport LWW convergence,
//! chunked full-scene transfer, soft entity locks, world pings, presence, and chat.

use crate::error::NetError;
use crate::protocol::{
    decode_packet, encode_packet, ChannelKind, NetMessage, PeerId, ReliabilityTracker,
    AETHNET_PROTOCOL_VERSION, CODEV_CHUNK_SIZE,
};
use crate::transport::{NetEmulationConfig, NetStats, UdpEndpoint};
use aether_core::EntityGuid;
use aether_scene::{
    MaterialData, MeshRenderer, MeshSource, Name, PrimitiveKind, Scene, SerializedScene, Transform,
};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::net::SocketAddr;

const MAX_RECENT_OPS: usize = 64;
const MAX_CHAT_ENTRIES: usize = 128;
const MAX_PINGS: usize = 32;
const PING_TTL_SECS: f32 = 6.0;
const RETRANSMIT_RTO_MS: u64 = 200;
const HEARTBEAT_INTERVAL_MS: u64 = 250;

const PEER_PALETTE: &[[f32; 4]] = &[
    [0.24, 0.72, 0.98, 1.0], // host cyan-blue
    [0.98, 0.52, 0.20, 1.0], // coral orange
    [0.36, 0.88, 0.46, 1.0], // mint green
    [0.86, 0.40, 0.96, 1.0], // orchid purple
    [0.98, 0.82, 0.22, 1.0], // amber yellow
    [0.96, 0.34, 0.52, 1.0], // rose pink
];

/// Returns a distinct RGBA color assigned to a collaborator peer.
pub fn peer_color(peer_id: PeerId) -> [f32; 4] {
    PEER_PALETTE[(peer_id.0 as usize) % PEER_PALETTE.len()]
}

/// Real-time camera, selection, and lock presence published by a co-dev collaborator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PeerPresence {
    pub peer_id: PeerId,
    pub name: String,
    pub color: [f32; 4],
    pub camera_pos: Vec3,
    pub camera_target: Vec3,
    pub selected_entity: Option<EntityGuid>,
    pub locked_entity: Option<EntityGuid>,
    pub last_seen_ms: u64,
}

/// Replicated collaborative editing operation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CoDevOp {
    SpawnEntity {
        guid: EntityGuid,
        name: String,
        position: Vec3,
        primitive_name: String,
    },
    DeleteEntity {
        guid: EntityGuid,
    },
    SetTransform {
        guid: EntityGuid,
        position: Vec3,
        rotation: Quat,
        scale: Vec3,
    },
    SetName {
        guid: EntityGuid,
        name: String,
    },
    SetMaterialColor {
        guid: EntityGuid,
        color: [f32; 4],
    },
    LockEntity {
        guid: EntityGuid,
        peer_id: PeerId,
    },
    UnlockEntity {
        guid: EntityGuid,
        peer_id: PeerId,
    },
    PingWorld {
        position: Vec3,
        label: String,
        color: [f32; 4],
    },
    ChatMessage {
        text: String,
    },
}

/// A [`CoDevOp`] stamped with a Lamport clock and originating peer ID for LWW ordering.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StampedCoDevOp {
    pub lamport: u64,
    pub peer_id: PeerId,
    pub op: CoDevOp,
}

/// Temporary 3D callout ping dropped into the shared viewport.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoDevPing {
    pub id: u64,
    pub peer_id: PeerId,
    pub sender_name: String,
    pub position: Vec3,
    pub label: String,
    pub color: [f32; 4],
    pub ttl_secs: f32,
}

/// Entry in the collaborative session chat log.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoDevChatEntry {
    pub peer_id: PeerId,
    pub sender_name: String,
    pub color: [f32; 4],
    pub text: String,
    pub lamport: u64,
}

/// Current role of a [`CoDevSession`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CoDevRole {
    #[default]
    Offline,
    Host,
    Client,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum CoDevField {
    Existence,
    Transform,
    Name,
    MaterialColor,
}

#[derive(Clone, Debug)]
struct SceneTransfer {
    total_chunks: u16,
    chunks: BTreeMap<u16, Vec<u8>>,
}

#[derive(Clone, Debug)]
struct ConnectedPeer {
    addr: SocketAddr,
    reliability: ReliabilityTracker,
    needs_ack: bool,
}

/// Collaborative multi-user scene editing session backed by real UDP transport.
pub struct CoDevSession {
    role: CoDevRole,
    display_name: String,
    local_peer_id: PeerId,
    endpoint: Option<UdpEndpoint>,
    server_addr: Option<SocketAddr>,
    server_reliability: ReliabilityTracker,
    server_needs_ack: bool,
    connected_clients: HashMap<PeerId, ConnectedPeer>,
    addr_to_peer: HashMap<SocketAddr, PeerId>,
    next_peer_id: u64,
    next_transfer_id: u64,
    next_ping_id: u64,
    lamport: u64,
    lww_stamps: HashMap<(EntityGuid, CoDevField), (u64, u64)>,
    locks: HashMap<EntityGuid, (PeerId, String)>,
    peers: Vec<PeerPresence>,
    display_names: HashMap<PeerId, String>,
    pings: Vec<CoDevPing>,
    chat_log: Vec<CoDevChatEntry>,
    recent_ops: Vec<StampedCoDevOp>,
    incoming_transfers: HashMap<u64, SceneTransfer>,
    sim_time_ms: f64,
    last_heartbeat_ms: u64,
    local_locked_entity: Option<EntityGuid>,
}

impl Default for CoDevSession {
    fn default() -> Self {
        Self {
            role: CoDevRole::Offline,
            display_name: "Offline".to_string(),
            local_peer_id: PeerId::SERVER,
            endpoint: None,
            server_addr: None,
            server_reliability: ReliabilityTracker::new(),
            server_needs_ack: false,
            connected_clients: HashMap::new(),
            addr_to_peer: HashMap::new(),
            next_peer_id: 1,
            next_transfer_id: 1,
            next_ping_id: 1,
            lamport: 0,
            lww_stamps: HashMap::new(),
            locks: HashMap::new(),
            peers: Vec::new(),
            display_names: HashMap::new(),
            pings: Vec::new(),
            chat_log: Vec::new(),
            recent_ops: Vec::new(),
            incoming_transfers: HashMap::new(),
            sim_time_ms: 0.0,
            last_heartbeat_ms: 0,
            local_locked_entity: None,
        }
    }
}

impl CoDevSession {
    /// Creates an offline co-dev session.
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts hosting a collaborative editing session bound to `bind_addr`.
    pub fn host(bind_addr: &str, display_name: impl Into<String>) -> Result<Self, NetError> {
        let endpoint = UdpEndpoint::bind(bind_addr)?;
        let name = display_name.into();
        let mut session = Self {
            role: CoDevRole::Host,
            display_name: name.clone(),
            local_peer_id: PeerId::SERVER,
            endpoint: Some(endpoint),
            ..Self::default()
        };
        session.display_names.insert(PeerId::SERVER, name);
        Ok(session)
    }

    /// Joins an existing collaborative editing host at `server_addr`.
    pub fn join(server_addr: &str, display_name: impl Into<String>) -> Result<Self, NetError> {
        let remote: SocketAddr = server_addr
            .parse()
            .map_err(|e| NetError::InvalidConfig(format!("invalid server_addr '{server_addr}': {e}")))?;
        let bind_addr = if remote.is_ipv6() {
            "[::]:0"
        } else {
            "0.0.0.0:0"
        };
        let endpoint = UdpEndpoint::bind(bind_addr)?;
        let name = display_name.into();

        let mut session = Self {
            role: CoDevRole::Client,
            display_name: name.clone(),
            local_peer_id: PeerId(0),
            endpoint: Some(endpoint),
            server_addr: Some(remote),
            ..Self::default()
        };

        let req = NetMessage::HandshakeReq {
            client_name: name,
            protocol_version: AETHNET_PROTOCOL_VERSION,
        };
        session.send_to_server_reliable(&req);
        session.flush_now();
        Ok(session)
    }

    /// Gracefully notifies peers and resets this session back to [`CoDevRole::Offline`].
    pub fn disconnect(&mut self) {
        if self.role == CoDevRole::Offline {
            return;
        }
        let msg = NetMessage::Disconnect {
            peer_id: self.local_peer_id,
            reason: "user disconnected".to_string(),
        };
        match self.role {
            CoDevRole::Host => {
                let ids: Vec<PeerId> = self.connected_clients.keys().copied().collect();
                for id in ids {
                    self.send_to_client(id, ChannelKind::Unreliable, &msg);
                }
                self.flush_now();
            }
            CoDevRole::Client => {
                self.send_to_server_channel(ChannelKind::Unreliable, &msg);
                self.flush_now();
            }
            CoDevRole::Offline => {}
        }

        let name = self.display_name.clone();
        *self = Self::default();
        self.display_name = name;
    }

    /// Returns the bound local socket address when active.
    pub fn local_addr(&self) -> Option<SocketAddr> {
        self.endpoint.as_ref().map(UdpEndpoint::local_addr)
    }

    /// Returns the active session role.
    pub fn role(&self) -> CoDevRole {
        self.role
    }

    /// Returns this peer's assigned [`PeerId`].
    pub fn local_peer_id(&self) -> PeerId {
        self.local_peer_id
    }

    /// Returns the local collaborator's display name.
    pub fn display_name(&self) -> &str {
        &self.display_name
    }

    /// Configures WAN emulation on the underlying UDP socket if active.
    pub fn set_emulation(&mut self, cfg: NetEmulationConfig) {
        if let Some(ep) = &mut self.endpoint {
            ep.set_emulation(cfg);
        }
    }

    /// Returns the current WAN emulation configuration.
    pub fn emulation(&self) -> NetEmulationConfig {
        self.endpoint
            .as_ref()
            .map(UdpEndpoint::emulation)
            .unwrap_or_default()
    }

    /// Returns the peer ID and display name currently holding a soft lock on `guid`.
    pub fn locked_by(&self, guid: EntityGuid) -> Option<(PeerId, String)> {
        self.locks.get(&guid).cloned()
    }

    /// Returns `true` when `guid` is soft-locked by another collaborator.
    pub fn is_locked_by_other(&self, guid: EntityGuid) -> bool {
        self.locks
            .get(&guid)
            .is_some_and(|(owner, _)| *owner != self.local_peer_id)
    }

    /// Attempts to acquire a soft lock on `guid` and replicate it to collaborators.
    pub fn lock_entity(&mut self, scene: &mut Scene, guid: EntityGuid) -> bool {
        if self.is_locked_by_other(guid) {
            return false;
        }
        let op = CoDevOp::LockEntity {
            guid,
            peer_id: self.local_peer_id,
        };
        let ok = self.apply_local_op(scene, op);
        if ok {
            self.local_locked_entity = Some(guid);
        }
        ok
    }

    /// Releases a soft lock held by this peer on `guid` and replicates the unlock.
    pub fn unlock_entity(&mut self, scene: &mut Scene, guid: EntityGuid) -> bool {
        if let Some((owner, _)) = self.locks.get(&guid) {
            if *owner != self.local_peer_id {
                return false;
            }
        }
        let op = CoDevOp::UnlockEntity {
            guid,
            peer_id: self.local_peer_id,
        };
        let ok = self.apply_local_op(scene, op);
        if self.local_locked_entity == Some(guid) {
            self.local_locked_entity = None;
        }
        ok
    }

    /// Applies a local editing op (rejecting mutations blocked by another peer's soft lock),
    /// stamps it with an incremented Lamport clock, and broadcasts it reliably.
    pub fn apply_local_op(&mut self, scene: &mut Scene, op: CoDevOp) -> bool {
        if self.op_blocked_by_lock(&op, self.local_peer_id) {
            return false;
        }

        self.lamport = self.lamport.saturating_add(1);
        let stamped = StampedCoDevOp {
            lamport: self.lamport,
            peer_id: self.local_peer_id,
            op,
        };

        self.apply_stamped_op(scene, &stamped);
        self.push_recent_op(stamped.clone());

        let msg = NetMessage::CoDevOp(stamped);
        match self.role {
            CoDevRole::Host => self.broadcast_from_host(&msg, None),
            CoDevRole::Client => self.send_to_server_reliable(&msg),
            CoDevRole::Offline => {}
        }
        true
    }

    /// Broadcasts this collaborator's current camera pose, selection, and locked entity.
    pub fn broadcast_presence(
        &mut self,
        camera_pos: Vec3,
        camera_target: Vec3,
        selected_entity: Option<EntityGuid>,
    ) {
        if self.role == CoDevRole::Offline {
            return;
        }
        let presence = PeerPresence {
            peer_id: self.local_peer_id,
            name: self.display_name.clone(),
            color: peer_color(self.local_peer_id),
            camera_pos,
            camera_target,
            selected_entity,
            locked_entity: self.local_locked_entity,
            last_seen_ms: self.now_ms(),
        };
        let msg = NetMessage::CoDevPresence(presence);
        match self.role {
            CoDevRole::Host => self.broadcast_from_host_unreliable(&msg, None),
            CoDevRole::Client => self.send_to_server_channel(ChannelKind::Unreliable, &msg),
            CoDevRole::Offline => {}
        }
    }

    /// Advances session timers, processes retransmissions and inbound UDP messages,
    /// performs chunked scene sync, and returns human-readable event summaries.
    pub fn poll(&mut self, scene: &mut Scene, dt: f32) -> Vec<String> {
        let mut events = Vec::new();
        let dt_clamped = dt.max(0.0);
        self.sim_time_ms += f64::from(dt_clamped) * 1000.0;
        let now_ms = self.now_ms();

        for ping in &mut self.pings {
            ping.ttl_secs -= dt_clamped;
        }
        self.pings.retain(|p| p.ttl_secs > 0.0);

        if self.role == CoDevRole::Offline || self.endpoint.is_none() {
            return events;
        }

        // Retransmit due reliable packets.
        self.process_retransmits(now_ms);

        // Periodic heartbeats keep RTT estimates fresh even when idle.
        if now_ms.saturating_sub(self.last_heartbeat_ms) >= HEARTBEAT_INTERVAL_MS {
            self.last_heartbeat_ms = now_ms;
            let hb = NetMessage::Heartbeat { sent_ms: now_ms };
            match self.role {
                CoDevRole::Host => self.broadcast_from_host_unreliable(&hb, None),
                CoDevRole::Client => self.send_to_server_channel(ChannelKind::Unreliable, &hb),
                CoDevRole::Offline => {}
            }
        }

        // Flush outbound packets and drain incoming UDP datagrams.
        let incoming = if let Some(ep) = &mut self.endpoint {
            ep.poll_recv(now_ms)
        } else {
            Vec::new()
        };

        for (src, bytes) in incoming {
            let (header, msg) = match decode_packet(&bytes) {
                Ok(parsed) => parsed,
                Err(err) => {
                    tracing::debug!("co-dev dropped invalid packet from {src}: {err}");
                    continue;
                }
            };

            self.handle_packet(scene, src, header.channel, header.seq, header.ack, header.ack_bits, msg, now_ms, &mut events);
        }

        // Send lightweight ACKs if we received reliable traffic and haven't replied yet.
        self.flush_pending_acks(now_ms);

        if let Some(ep) = &mut self.endpoint {
            let retransmitted = match self.role {
                CoDevRole::Host => self
                    .connected_clients
                    .values()
                    .map(|c| c.reliability.retransmitted_count())
                    .sum(),
                CoDevRole::Client => self.server_reliability.retransmitted_count(),
                CoDevRole::Offline => 0,
            };
            ep.set_packets_retransmitted(retransmitted);
            ep.set_active_peers(self.peers.len());
            ep.update_rates(now_ms);
            ep.flush_outbound(now_ms);
        }

        events
    }

    /// Returns active remote collaborator presence records sorted by peer ID.
    pub fn peers(&self) -> &[PeerPresence] {
        &self.peers
    }

    /// Returns active temporary 3D viewport pings.
    pub fn pings(&self) -> &[CoDevPing] {
        &self.pings
    }

    /// Returns recent session chat entries.
    pub fn chat_log(&self) -> &[CoDevChatEntry] {
        &self.chat_log
    }

    /// Returns the bounded ring of recently applied collaborative operations.
    pub fn recent_ops(&self) -> &[StampedCoDevOp] {
        &self.recent_ops
    }

    /// Returns transport statistics for this session's UDP endpoint.
    pub fn stats(&self) -> NetStats {
        self.endpoint
            .as_ref()
            .map(UdpEndpoint::stats)
            .unwrap_or_default()
    }

    /// Returns the current Lamport logical clock value.
    pub fn lamport(&self) -> u64 {
        self.lamport
    }

    fn now_ms(&self) -> u64 {
        self.sim_time_ms.round() as u64
    }

    fn flush_now(&mut self) {
        let now_ms = self.now_ms();
        if let Some(ep) = &mut self.endpoint {
            ep.flush_outbound(now_ms);
        }
    }

    fn process_retransmits(&mut self, now_ms: u64) {
        let mut to_send = Vec::new();
        match self.role {
            CoDevRole::Host => {
                for client in self.connected_clients.values_mut() {
                    to_send.extend(client.reliability.collect_retransmits(now_ms, RETRANSMIT_RTO_MS));
                }
            }
            CoDevRole::Client => {
                to_send.extend(
                    self.server_reliability
                        .collect_retransmits(now_ms, RETRANSMIT_RTO_MS),
                );
            }
            CoDevRole::Offline => {}
        }

        if let Some(ep) = &mut self.endpoint {
            for (_, addr, bytes) in to_send {
                ep.send_to(addr, bytes, now_ms);
            }
        }
    }

    fn flush_pending_acks(&mut self, now_ms: u64) {
        let ack_msg = NetMessage::HeartbeatAck { echoed_ms: 0 };
        match self.role {
            CoDevRole::Host => {
                let need_ack: Vec<PeerId> = self
                    .connected_clients
                    .iter()
                    .filter(|(_, c)| c.needs_ack)
                    .map(|(id, _)| *id)
                    .collect();
                for id in need_ack {
                    self.send_to_client(id, ChannelKind::Unreliable, &ack_msg);
                    if let Some(c) = self.connected_clients.get_mut(&id) {
                        c.needs_ack = false;
                    }
                }
            }
            CoDevRole::Client => {
                if self.server_needs_ack {
                    self.send_to_server_channel(ChannelKind::Unreliable, &ack_msg);
                    self.server_needs_ack = false;
                }
            }
            CoDevRole::Offline => {}
        }
        if let Some(ep) = &mut self.endpoint {
            ep.flush_outbound(now_ms);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_packet(
        &mut self,
        scene: &mut Scene,
        src: SocketAddr,
        channel: ChannelKind,
        seq: u32,
        ack: u32,
        ack_bits: u32,
        msg: NetMessage,
        now_ms: u64,
        events: &mut Vec<String>,
    ) {
        match self.role {
            CoDevRole::Host => {
                if let NetMessage::HandshakeReq {
                    client_name,
                    protocol_version,
                } = msg
                {
                    self.handle_host_handshake(scene, src, seq, client_name, protocol_version, now_ms, events);
                    return;
                }

                let Some(&peer_id) = self.addr_to_peer.get(&src) else {
                    return;
                };
                let is_new = if let Some(client) = self.connected_clients.get_mut(&peer_id) {
                    client.reliability.on_ack_received(ack, ack_bits, now_ms);
                    let newly_seen = client.reliability.on_packet_received(seq);
                    if channel == ChannelKind::ReliableOrdered {
                        client.needs_ack = true;
                    }
                    newly_seen
                } else {
                    return;
                };
                if channel == ChannelKind::ReliableOrdered && !is_new {
                    return;
                }

                match msg {
                    NetMessage::Heartbeat { sent_ms } => {
                        let reply = NetMessage::HeartbeatAck { echoed_ms: sent_ms };
                        self.send_to_client(peer_id, ChannelKind::Unreliable, &reply);
                        if let Some(c) = self.connected_clients.get_mut(&peer_id) {
                            c.needs_ack = false;
                        }
                    }
                    NetMessage::HeartbeatAck { echoed_ms } => {
                        if echoed_ms > 0 {
                            let rtt = now_ms.saturating_sub(echoed_ms) as f32;
                            if let Some(c) = self.connected_clients.get_mut(&peer_id) {
                                c.reliability.note_rtt(rtt);
                            }
                            if let Some(ep) = &mut self.endpoint {
                                ep.note_rtt(rtt);
                            }
                        }
                    }
                    NetMessage::CoDevOp(stamped) => {
                        self.lamport = self.lamport.max(stamped.lamport);
                        if self.op_blocked_by_lock(&stamped.op, stamped.peer_id) {
                            events.push(format!("Rejected locked op from {}", stamped.peer_id));
                            return;
                        }
                        self.apply_stamped_op(scene, &stamped);
                        self.push_recent_op(stamped.clone());
                        let relay = NetMessage::CoDevOp(stamped);
                        self.broadcast_from_host(&relay, Some(peer_id));
                    }
                    NetMessage::CoDevPresence(mut presence) => {
                        presence.peer_id = peer_id;
                        presence.last_seen_ms = now_ms;
                        self.display_names.insert(peer_id, presence.name.clone());
                        self.upsert_peer_presence(presence.clone());
                        let relay = NetMessage::CoDevPresence(presence);
                        self.broadcast_from_host_unreliable(&relay, Some(peer_id));
                    }
                    NetMessage::Disconnect { peer_id: _, reason } => {
                        self.remove_client(peer_id);
                        events.push(format!("{peer_id} left: {reason}"));
                    }
                    _ => {}
                }
            }
            CoDevRole::Client => {
                self.server_reliability.on_ack_received(ack, ack_bits, now_ms);
                let is_new = self.server_reliability.on_packet_received(seq);
                if channel == ChannelKind::ReliableOrdered {
                    self.server_needs_ack = true;
                    if !is_new {
                        return;
                    }
                }

                match msg {
                    NetMessage::HandshakeAck {
                        peer_id,
                        accepted,
                        reason,
                    } => {
                        if accepted {
                            self.local_peer_id = peer_id;
                            self.display_names.insert(peer_id, self.display_name.clone());
                            events.push(format!("Joined co-dev host as {peer_id}"));
                        } else {
                            events.push(format!("Co-dev handshake rejected: {reason}"));
                            self.disconnect();
                        }
                    }
                    NetMessage::Heartbeat { sent_ms } => {
                        let reply = NetMessage::HeartbeatAck { echoed_ms: sent_ms };
                        self.send_to_server_channel(ChannelKind::Unreliable, &reply);
                        self.server_needs_ack = false;
                    }
                    NetMessage::HeartbeatAck { echoed_ms } => {
                        if echoed_ms > 0 {
                            let rtt = now_ms.saturating_sub(echoed_ms) as f32;
                            self.server_reliability.note_rtt(rtt);
                            if let Some(ep) = &mut self.endpoint {
                                ep.note_rtt(rtt);
                            }
                        }
                    }
                    NetMessage::CoDevSceneChunk {
                        transfer_id,
                        chunk_index,
                        total_chunks,
                        data,
                    } => {
                        if let Some(summary) = self.handle_scene_chunk(
                            scene,
                            transfer_id,
                            chunk_index,
                            total_chunks,
                            data,
                        ) {
                            events.push(summary);
                        }
                    }
                    NetMessage::CoDevOp(stamped) => {
                        self.lamport = self.lamport.max(stamped.lamport);
                        self.apply_stamped_op(scene, &stamped);
                        self.push_recent_op(stamped);
                    }
                    NetMessage::CoDevPresence(presence) => {
                        if presence.peer_id != self.local_peer_id {
                            self.display_names
                                .insert(presence.peer_id, presence.name.clone());
                            self.upsert_peer_presence(presence);
                        }
                    }
                    NetMessage::Disconnect { peer_id, reason } => {
                        if peer_id == PeerId::SERVER {
                            events.push(format!("Host disconnected: {reason}"));
                            self.disconnect();
                        } else {
                            self.peers.retain(|p| p.peer_id != peer_id);
                            self.locks.retain(|_, (owner, _)| *owner != peer_id);
                            events.push(format!("{peer_id} left: {reason}"));
                        }
                    }
                    _ => {}
                }
            }
            CoDevRole::Offline => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_host_handshake(
        &mut self,
        scene: &Scene,
        src: SocketAddr,
        seq: u32,
        client_name: String,
        protocol_version: u16,
        now_ms: u64,
        events: &mut Vec<String>,
    ) {
        if protocol_version != AETHNET_PROTOCOL_VERSION {
            let reject = NetMessage::HandshakeAck {
                peer_id: PeerId(0),
                accepted: false,
                reason: format!(
                    "protocol version mismatch (server {AETHNET_PROTOCOL_VERSION}, client {protocol_version})"
                ),
            };
            if let Ok(bytes) = encode_packet(ChannelKind::ReliableOrdered, 1, seq, 0, &reject) {
                if let Some(ep) = &mut self.endpoint {
                    ep.send_to(src, bytes, now_ms);
                }
            }
            return;
        }

        // Reuse existing peer id if this is a duplicate handshake retransmit.
        let peer_id = if let Some(&existing) = self.addr_to_peer.get(&src) {
            existing
        } else {
            let id = PeerId(self.next_peer_id);
            self.next_peer_id += 1;
            let mut tracker = ReliabilityTracker::new();
            tracker.on_packet_received(seq);
            self.addr_to_peer.insert(src, id);
            self.connected_clients.insert(
                id,
                ConnectedPeer {
                    addr: src,
                    reliability: tracker,
                    needs_ack: false,
                },
            );
            id
        };

        self.display_names.insert(peer_id, client_name.clone());
        let new_presence = PeerPresence {
            peer_id,
            name: client_name.clone(),
            color: peer_color(peer_id),
            camera_pos: Vec3::ZERO,
            camera_target: Vec3::ZERO,
            selected_entity: None,
            locked_entity: None,
            last_seen_ms: now_ms,
        };
        self.upsert_peer_presence(new_presence.clone());

        let ack = NetMessage::HandshakeAck {
            peer_id,
            accepted: true,
            reason: "ok".to_string(),
        };
        self.send_to_client(peer_id, ChannelKind::ReliableOrdered, &ack);

        // Send host presence and existing collaborator presence.
        let host_presence = PeerPresence {
            peer_id: PeerId::SERVER,
            name: self.display_name.clone(),
            color: peer_color(PeerId::SERVER),
            camera_pos: Vec3::ZERO,
            camera_target: Vec3::ZERO,
            selected_entity: None,
            locked_entity: self.local_locked_entity,
            last_seen_ms: now_ms,
        };
        self.send_to_client(
            peer_id,
            ChannelKind::Unreliable,
            &NetMessage::CoDevPresence(host_presence),
        );
        let existing_peers: Vec<PeerPresence> = self
            .peers
            .iter()
            .filter(|p| p.peer_id != peer_id)
            .cloned()
            .collect();
        for existing in existing_peers {
            self.send_to_client(
                peer_id,
                ChannelKind::Unreliable,
                &NetMessage::CoDevPresence(existing),
            );
        }

        // Notify existing collaborators about the newcomer.
        self.broadcast_from_host_unreliable(&NetMessage::CoDevPresence(new_presence), Some(peer_id));

        // Send full chunked .aether.ron scene sync.
        self.send_scene_chunks_to_client(scene, peer_id);

        // Send current active entity locks.
        let active_locks: Vec<(EntityGuid, PeerId)> =
            self.locks.iter().map(|(&g, &(p, _))| (g, p)).collect();
        for (guid, owner) in active_locks {
            let lock_op = StampedCoDevOp {
                lamport: self.lamport,
                peer_id: owner,
                op: CoDevOp::LockEntity {
                    guid,
                    peer_id: owner,
                },
            };
            self.send_to_client(
                peer_id,
                ChannelKind::ReliableOrdered,
                &NetMessage::CoDevOp(lock_op),
            );
        }

        events.push(format!("{client_name} joined as {peer_id}"));
    }

    fn send_scene_chunks_to_client(&mut self, scene: &Scene, peer_id: PeerId) {
        let serialized = SerializedScene::from_scene(scene);
        let ron_text = match ron::to_string(&serialized) {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!("failed to serialize scene for late-joiner sync: {err}");
                return;
            }
        };
        let raw_bytes = ron_text.as_bytes();
        let total_chunks = raw_bytes.len().max(1).div_ceil(CODEV_CHUNK_SIZE);
        let Ok(total_chunks_u16) = u16::try_from(total_chunks) else {
            tracing::warn!("scene too large to chunk into u16 fragments ({total_chunks} chunks)");
            return;
        };

        let transfer_id = self.next_transfer_id;
        self.next_transfer_id += 1;

        for idx in 0..total_chunks_u16 {
            let start = idx as usize * CODEV_CHUNK_SIZE;
            let end = (start + CODEV_CHUNK_SIZE).min(raw_bytes.len());
            let data = if start < raw_bytes.len() {
                raw_bytes[start..end].to_vec()
            } else {
                Vec::new()
            };
            let chunk_msg = NetMessage::CoDevSceneChunk {
                transfer_id,
                chunk_index: idx,
                total_chunks: total_chunks_u16,
                data,
            };
            self.send_to_client(peer_id, ChannelKind::ReliableOrdered, &chunk_msg);
        }
    }

    fn handle_scene_chunk(
        &mut self,
        scene: &mut Scene,
        transfer_id: u64,
        chunk_index: u16,
        total_chunks: u16,
        data: Vec<u8>,
    ) -> Option<String> {
        if total_chunks == 0 || chunk_index >= total_chunks {
            return None;
        }
        let transfer = self
            .incoming_transfers
            .entry(transfer_id)
            .or_insert_with(|| SceneTransfer {
                total_chunks,
                chunks: BTreeMap::new(),
            });
        transfer.chunks.entry(chunk_index).or_insert(data);
        if transfer.chunks.len() < transfer.total_chunks as usize {
            return None;
        }

        let completed = self.incoming_transfers.remove(&transfer_id)?;
        let mut assembled = Vec::new();
        for idx in 0..completed.total_chunks {
            let part = completed.chunks.get(&idx)?;
            assembled.extend_from_slice(part);
        }

        let ron_text = std::str::from_utf8(&assembled).ok()?;
        let serialized: SerializedScene = match ron::from_str(ron_text) {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!("failed to decode synced scene RON: {err}");
                return Some(format!("Scene sync decode error: {err}"));
            }
        };
        match serialized.into_scene() {
            Ok(loaded) => {
                let count = loaded.entity_count();
                *scene = loaded;
                Some(format!(
                    "Synced scene '{}' ({count} entities across {} chunks)",
                    scene.name, completed.total_chunks
                ))
            }
            Err(err) => {
                tracing::warn!("failed to rebuild synced scene: {err}");
                Some(format!("Scene sync rebuild error: {err}"))
            }
        }
    }

    fn remove_client(&mut self, peer_id: PeerId) {
        if let Some(removed) = self.connected_clients.remove(&peer_id) {
            self.addr_to_peer.remove(&removed.addr);
        }
        self.peers.retain(|p| p.peer_id != peer_id);
        self.locks.retain(|_, (owner, _)| *owner != peer_id);
        let msg = NetMessage::Disconnect {
            peer_id,
            reason: "disconnected".to_string(),
        };
        self.broadcast_from_host_unreliable(&msg, Some(peer_id));
    }

    fn op_blocked_by_lock(&self, op: &CoDevOp, actor: PeerId) -> bool {
        let target_guid = match op {
            CoDevOp::DeleteEntity { guid }
            | CoDevOp::SetTransform { guid, .. }
            | CoDevOp::SetName { guid, .. }
            | CoDevOp::SetMaterialColor { guid, .. }
            | CoDevOp::LockEntity { guid, .. } => Some(*guid),
            CoDevOp::SpawnEntity { .. }
            | CoDevOp::UnlockEntity { .. }
            | CoDevOp::PingWorld { .. }
            | CoDevOp::ChatMessage { .. } => None,
        };
        target_guid
            .and_then(|g| self.locks.get(&g))
            .is_some_and(|(owner, _)| *owner != actor)
    }

    fn lww_accept(&mut self, guid: EntityGuid, field: CoDevField, lamport: u64, peer_id: PeerId) -> bool {
        let incoming = (lamport, peer_id.0);
        match self.lww_stamps.get(&(guid, field)).copied() {
            Some(existing) if incoming < existing => false,
            _ => {
                self.lww_stamps.insert((guid, field), incoming);
                true
            }
        }
    }

    fn apply_stamped_op(&mut self, scene: &mut Scene, stamped: &StampedCoDevOp) {
        let lamport = stamped.lamport;
        let peer_id = stamped.peer_id;

        match &stamped.op {
            CoDevOp::SpawnEntity {
                guid,
                name,
                position,
                primitive_name,
            } => {
                if !self.lww_accept(*guid, CoDevField::Existence, lamport, peer_id) {
                    return;
                }
                if scene.entity_by_guid(*guid).is_none() {
                    let entity = scene.spawn_with_guid(*guid, name.clone());
                    let _ = scene
                        .world
                        .insert_one(entity, Transform::from_position(*position));
                    let _ = scene.world.insert_one(
                        entity,
                        MeshRenderer {
                            mesh: MeshSource::Primitive(parse_primitive(primitive_name)),
                            material: MaterialData::default(),
                            ..MeshRenderer::default()
                        },
                    );
                    scene.propagate_transforms();
                }
                self.lww_accept(*guid, CoDevField::Transform, lamport, peer_id);
                self.lww_accept(*guid, CoDevField::Name, lamport, peer_id);
            }
            CoDevOp::DeleteEntity { guid } => {
                if !self.lww_accept(*guid, CoDevField::Existence, lamport, peer_id) {
                    return;
                }
                if let Some(entity) = scene.entity_by_guid(*guid) {
                    scene.despawn_recursive(entity);
                }
                self.locks.remove(guid);
            }
            CoDevOp::SetTransform {
                guid,
                position,
                rotation,
                scale,
            } => {
                if !self.lww_accept(*guid, CoDevField::Transform, lamport, peer_id) {
                    return;
                }
                if let Some(entity) = scene.entity_by_guid(*guid) {
                    if let Ok(mut tr) = scene.world.get::<&mut Transform>(entity) {
                        tr.position = *position;
                        tr.rotation = *rotation;
                        tr.scale = *scale;
                    }
                    scene.propagate_transforms();
                }
            }
            CoDevOp::SetName { guid, name } => {
                if !self.lww_accept(*guid, CoDevField::Name, lamport, peer_id) {
                    return;
                }
                if let Some(entity) = scene.entity_by_guid(*guid) {
                    if let Ok(mut n) = scene.world.get::<&mut Name>(entity) {
                        n.0.clone_from(name);
                    }
                }
            }
            CoDevOp::SetMaterialColor { guid, color } => {
                if !self.lww_accept(*guid, CoDevField::MaterialColor, lamport, peer_id) {
                    return;
                }
                if let Some(entity) = scene.entity_by_guid(*guid) {
                    let updated = match scene.world.get::<&mut MeshRenderer>(entity) {
                        Ok(mut mr) => {
                            mr.material.base_color = *color;
                            true
                        }
                        Err(_) => false,
                    };
                    if !updated {
                        let _ = scene.world.insert_one(
                            entity,
                            MeshRenderer {
                                material: MaterialData {
                                    base_color: *color,
                                    ..MaterialData::default()
                                },
                                ..MeshRenderer::default()
                            },
                        );
                    }
                }
            }
            CoDevOp::LockEntity { guid, peer_id: lock_owner } => {
                if let Some((existing, _)) = self.locks.get(guid) {
                    if *existing != *lock_owner {
                        return;
                    }
                }
                let sender_name = self.peer_display_name(*lock_owner);
                self.locks.insert(*guid, (*lock_owner, sender_name));
            }
            CoDevOp::UnlockEntity { guid, peer_id: lock_owner } => {
                if self
                    .locks
                    .get(guid)
                    .is_some_and(|(existing, _)| *existing == *lock_owner)
                {
                    self.locks.remove(guid);
                }
            }
            CoDevOp::PingWorld {
                position,
                label,
                color,
            } => {
                let id = self.next_ping_id;
                self.next_ping_id += 1;
                if self.pings.len() >= MAX_PINGS {
                    self.pings.remove(0);
                }
                self.pings.push(CoDevPing {
                    id,
                    peer_id,
                    sender_name: self.peer_display_name(peer_id),
                    position: *position,
                    label: label.clone(),
                    color: *color,
                    ttl_secs: PING_TTL_SECS,
                });
            }
            CoDevOp::ChatMessage { text } => {
                if self.chat_log.len() >= MAX_CHAT_ENTRIES {
                    self.chat_log.remove(0);
                }
                self.chat_log.push(CoDevChatEntry {
                    peer_id,
                    sender_name: self.peer_display_name(peer_id),
                    color: peer_color(peer_id),
                    text: text.clone(),
                    lamport,
                });
            }
        }
    }

    fn peer_display_name(&self, peer_id: PeerId) -> String {
        self.display_names
            .get(&peer_id)
            .cloned()
            .unwrap_or_else(|| format!("Peer {}", peer_id.0))
    }

    fn upsert_peer_presence(&mut self, presence: PeerPresence) {
        if let Some(existing) = self.peers.iter_mut().find(|p| p.peer_id == presence.peer_id) {
            *existing = presence;
        } else {
            self.peers.push(presence);
            self.peers.sort_by_key(|p| p.peer_id);
        }
    }

    fn push_recent_op(&mut self, stamped: StampedCoDevOp) {
        if self.recent_ops.len() >= MAX_RECENT_OPS {
            self.recent_ops.remove(0);
        }
        self.recent_ops.push(stamped);
    }

    fn send_to_server_reliable(&mut self, msg: &NetMessage) {
        self.send_to_server_channel(ChannelKind::ReliableOrdered, msg);
    }

    fn send_to_server_channel(&mut self, channel: ChannelKind, msg: &NetMessage) {
        let Some(addr) = self.server_addr else {
            return;
        };
        let now_ms = self.now_ms();
        let seq = self.server_reliability.next_seq();
        let (ack, ack_bits) = self.server_reliability.ack_header();
        let Ok(bytes) = encode_packet(channel, seq, ack, ack_bits, msg) else {
            return;
        };
        if channel == ChannelKind::ReliableOrdered {
            self.server_reliability
                .record_reliable_sent(seq, addr, bytes.clone(), now_ms);
        }
        if let Some(ep) = &mut self.endpoint {
            ep.send_to(addr, bytes, now_ms);
        }
    }

    fn send_to_client(&mut self, peer_id: PeerId, channel: ChannelKind, msg: &NetMessage) {
        let now_ms = self.now_ms();
        let Some(client) = self.connected_clients.get_mut(&peer_id) else {
            return;
        };
        let seq = client.reliability.next_seq();
        let (ack, ack_bits) = client.reliability.ack_header();
        let addr = client.addr;
        let Ok(bytes) = encode_packet(channel, seq, ack, ack_bits, msg) else {
            return;
        };
        if channel == ChannelKind::ReliableOrdered {
            client
                .reliability
                .record_reliable_sent(seq, addr, bytes.clone(), now_ms);
        }
        if let Some(ep) = &mut self.endpoint {
            ep.send_to(addr, bytes, now_ms);
        }
    }

    fn broadcast_from_host(&mut self, msg: &NetMessage, exclude: Option<PeerId>) {
        let ids: Vec<PeerId> = self
            .connected_clients
            .keys()
            .copied()
            .filter(|id| Some(*id) != exclude)
            .collect();
        for id in ids {
            self.send_to_client(id, ChannelKind::ReliableOrdered, msg);
        }
    }

    fn broadcast_from_host_unreliable(&mut self, msg: &NetMessage, exclude: Option<PeerId>) {
        let ids: Vec<PeerId> = self
            .connected_clients
            .keys()
            .copied()
            .filter(|id| Some(*id) != exclude)
            .collect();
        for id in ids {
            self.send_to_client(id, ChannelKind::Unreliable, msg);
        }
    }
}

fn parse_primitive(name: &str) -> PrimitiveKind {
    match name.to_ascii_lowercase().as_str() {
        "sphere" => PrimitiveKind::Sphere,
        "plane" => PrimitiveKind::Plane,
        "cylinder" => PrimitiveKind::Cylinder,
        "capsule" => PrimitiveKind::Capsule,
        "torus" => PrimitiveKind::Torus,
        "quad" => PrimitiveKind::Quad,
        _ => PrimitiveKind::Cube,
    }
}
