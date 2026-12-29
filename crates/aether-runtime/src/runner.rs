//! Standalone fixed-timestep game runner orchestrating ECS, physics, Blueprints, Rhai, audio, and rendering.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::net::{SocketAddr, ToSocketAddrs};
use std::path::{Path, PathBuf};

use aether_ai::{
    bake_navmesh, tick_behavior_tree, tick_fsm, BbValue, BehaviorTreeAsset, Blackboard, BtCommand,
    BtInstance, CrowdAgentId, CrowdAgentState, CrowdManager, FsmAsset, FsmInstance, NavBuildConfig,
    NavMesh,
};
use aether_animation::{
    AnimStateMachine, AnimationClip, KeyframeValue, SequenceAsset, SequencePlayer, TrackProperty,
};
use aether_assets::{AssetServer, MeshData};
use aether_audio::{AudioBus, AudioEngine, SoundInstanceId};
use aether_core::hecs::Entity;
use aether_core::{
    ConsoleLogBuffer, EngineTime, EntityGuid, FrameProfiler, GpuPassTiming, InputMap, InputState,
    SignalBus, SignalPayload, SpanCategory,
};
use aether_fx::FxSystemAsset;
use aether_material::MaterialGraph;
use aether_net::{
    decode_packet, encode_packet, ChannelKind, LagCompHitResult, MultiPieSession,
    NetEmulationConfig, NetMessage, PeerId, ReliabilityTracker, ReplicationServer, SnapshotBuffer,
    UdpEndpoint, AETHNET_PROTOCOL_VERSION,
};
use aether_pak::PakStats;
use aether_physics::{PhysicsWorld2D, PhysicsWorld3D};
use aether_plugin::PluginHost;
use aether_render::{
    GpuContext, RenderOptions, RenderPath, RenderStats, ShadingMode, ViewportCamera,
    ViewportRenderer,
};
use aether_scene::{
    load_scene_ron, resolve_post_process, Active, AudioListenerTag, AudioSourceDesc,
    BehaviorTreeRef, BlueprintRef, CameraComponent, CameraProjection, FsmRef, GlobalTransform,
    LightComponent, MeshRenderer, NativePluginRef, NavAgentComponent, ParticleEmitterComponent,
    ResolvedCameraPose, ResolvedPostProcess, RhaiScriptRef, Scene, SequencePlayerRef,
    SerializedScene, SkinnedMesh, SplineComponent, Sprite2D, TerrainComponent, Tilemap2D,
    Transform, UiCanvasComponent, VirtualCameraBrain, VoxelTerrainComponent, WasmScriptRef,
    WorldPartitionComponent,
};
use aether_scripting::{
    compile_blueprint, BlueprintGraph, BlueprintInstance, BlueprintProgram, BlueprintVm, BpEvent,
    RhaiScriptRuntime,
};
use aether_terrain::{
    build_terrain_mesh, default_foliage_palette, extract_surface_nets_mesh, scatter_foliage,
    FoliageKind, FoliageSpecies, GpuFoliageInstance, Spline3D, SplineControlPoint, SplineKind,
    TerrainAsset, VoxelVolume, WorldPartitionConfig, WorldPartitionGrid, WorldPartitionStats,
};
use aether_templates::{
    build_template_input_map, build_template_scene, build_template_ui_document,
    template_script_source, StarterTemplate,
};
use aether_ui::{build_ui_draw_list, compute_layout, UiDocument, UiInteractionState};
use aether_wasm::WasmScriptRuntime;
use anyhow::{Context, Result};
use glam::{Quat, Vec2, Vec3};

use crate::host_bridge::SceneScriptHost;
use crate::showcase;

/// Maximum fixed-timestep catch-up substeps allowed per interactive frame.
const MAX_FIXED_SUBSTEPS: usize = 8;
/// Interval between authoritative server snapshot broadcasts (20 Hz).
const NET_SNAPSHOT_INTERVAL_MS: f64 = 1000.0 / 20.0;
/// Interval between client RTT heartbeat probes.
const NET_HEARTBEAT_INTERVAL_MS: u64 = 200;
/// Interval between client handshake retries while unconnected.
const NET_HANDSHAKE_RETRY_MS: u64 = 500;
/// Retransmission timeout for reliable ordered UDP packets.
const NET_RETRANSMIT_RTO_MS: u64 = 180;
/// Multi-PIE tick index on which the automated demonstration lag-comp shot fires.
const NET_DEMO_SHOT_TICK: u64 = 10;

/// Configuration for initializing a [`GameRunner`].
#[derive(Clone, Debug)]
pub struct RunnerConfig {
    pub scene_path: Option<PathBuf>,
    pub assets_root: Option<PathBuf>,
    pub pak_path: Option<PathBuf>,
    pub plugin_paths: Vec<PathBuf>,
    pub net_server_bind: Option<String>,
    pub net_client_connect: Option<String>,
    pub net_multi_pie_clients: Option<usize>,
    pub width: u32,
    pub height: u32,
    pub show_grid: bool,
    pub show_navmesh: bool,
    pub show_ui_overlay: bool,
    pub fixed_dt: f32,
    pub render_path: RenderPath,
    pub shading_mode: ShadingMode,
}

impl Default for RunnerConfig {
    fn default() -> Self {
        Self {
            scene_path: None,
            assets_root: None,
            pak_path: None,
            plugin_paths: Vec::new(),
            net_server_bind: None,
            net_client_connect: None,
            net_multi_pie_clients: None,
            width: 1280,
            height: 720,
            show_grid: false,
            show_navmesh: false,
            show_ui_overlay: true,
            fixed_dt: 1.0 / 60.0,
            render_path: RenderPath::ForwardPlus,
            shading_mode: ShadingMode::Lit,
        }
    }
}

/// Default canonical 3D showcase scene path relative to the workspace root.
pub fn default_scene_path() -> PathBuf {
    PathBuf::from("examples/showcase/assets/scenes/demo_3d.aether.ron")
}

/// Default canonical showcase assets root relative to the workspace root.
pub fn default_assets_root() -> PathBuf {
    PathBuf::from("examples/showcase/assets")
}

/// Infers an asset root from `scene_path`.
///
/// When `scene_path` lives under `.../assets/scenes/<file>`, returns `.../assets`;
/// otherwise returns `examples/showcase/assets`.
pub fn infer_assets_root(scene_path: &Path) -> PathBuf {
    if let Some(scenes_dir) = scene_path.parent() {
        if scenes_dir.file_name().and_then(|s| s.to_str()) == Some("scenes") {
            if let Some(assets_dir) = scenes_dir.parent() {
                if assets_dir.file_name().and_then(|s| s.to_str()) == Some("assets") {
                    return assets_dir.to_path_buf();
                }
            }
        }
    }
    default_assets_root()
}

/// Returns `true` when `scene` should be rendered in 2D orthographic sprite/tilemap mode:
/// either the primary camera uses `CameraProjection::Orthographic`, or the scene contains
/// at least one active `Sprite2D` or `Tilemap2D` entity and zero active visible `MeshRenderer` entities.
pub fn detect_2d_mode(scene: &Scene) -> bool {
    if let Some((_, _, cam)) = scene.primary_camera() {
        if matches!(cam.projection, CameraProjection::Orthographic { .. }) {
            return true;
        }
    }

    let mut has_2d = false;
    for (_, _, active) in scene
        .world
        .query::<(Entity, &Sprite2D, Option<&Active>)>()
        .iter()
    {
        if active.is_none_or(|a| a.0) {
            has_2d = true;
            break;
        }
    }
    if !has_2d {
        for (_, _, active) in scene
            .world
            .query::<(Entity, &Tilemap2D, Option<&Active>)>()
            .iter()
        {
            if active.is_none_or(|a| a.0) {
                has_2d = true;
                break;
            }
        }
    }
    if !has_2d {
        return false;
    }

    for (_, mr, active) in scene
        .world
        .query::<(Entity, &MeshRenderer, Option<&Active>)>()
        .iter()
    {
        if active.is_none_or(|a| a.0) && mr.visible {
            return false;
        }
    }
    true
}

struct AiAgentState {
    crowd_id: CrowdAgentId,
    bt_path: Option<String>,
    bt_instance: Option<BtInstance>,
    fsm_path: Option<String>,
    fsm_instance: Option<FsmInstance>,
    blackboard: Blackboard,
    last_target: Option<Vec3>,
    last_fsm_state_name: String,
}

struct NetServerClient {
    peer_id: PeerId,
    addr: SocketAddr,
    reliability: ReliabilityTracker,
    snapshot_seq_to_tick: HashMap<u32, u32>,
}

struct NetServerState {
    endpoint: UdpEndpoint,
    replication: ReplicationServer,
    clients: HashMap<SocketAddr, NetServerClient>,
    next_peer_id: u64,
    sim_time_ms: f64,
    snapshot_accum_ms: f64,
}

impl NetServerState {
    fn start(bind_addr: &str, scene: &Scene) -> Result<Self> {
        let endpoint = UdpEndpoint::bind(bind_addr)
            .with_context(|| format!("failed to bind --net-server UDP socket at {bind_addr}"))?;
        let mut replication = ReplicationServer::new();
        replication.sync_from_scene(scene);
        Ok(Self {
            endpoint,
            replication,
            clients: HashMap::new(),
            next_peer_id: 1,
            sim_time_ms: 0.0,
            snapshot_accum_ms: 0.0,
        })
    }

    fn send_to_client(
        endpoint: &mut UdpEndpoint,
        client: &mut NetServerClient,
        channel: ChannelKind,
        msg: &NetMessage,
        now_ms: u64,
    ) -> Option<u32> {
        let seq = client.reliability.next_seq();
        let (ack, ack_bits) = client.reliability.ack_header();
        let bytes = encode_packet(channel, seq, ack, ack_bits, msg).ok()?;
        if channel == ChannelKind::ReliableOrdered {
            client
                .reliability
                .record_reliable_sent(seq, client.addr, bytes.clone(), now_ms);
        }
        endpoint.send_to(client.addr, bytes, now_ms);
        Some(seq)
    }

    fn step(&mut self, scene: &Scene, dt: f32, logs: &ConsoleLogBuffer) {
        let clamped_dt = dt.clamp(0.0, 0.1);
        let dt_ms = f64::from(clamped_dt) * 1000.0;
        self.sim_time_ms += dt_ms;
        self.snapshot_accum_ms += dt_ms;
        let now_ms = self.sim_time_ms.round() as u64;

        for client in self.clients.values_mut() {
            for (_, addr, bytes) in client
                .reliability
                .collect_retransmits(now_ms, NET_RETRANSMIT_RTO_MS)
            {
                self.endpoint.send_to(addr, bytes, now_ms);
            }
        }

        let incoming = self.endpoint.poll_recv(now_ms);
        for (src, bytes) in incoming {
            let Ok((header, msg)) = decode_packet(&bytes) else {
                continue;
            };
            match msg {
                NetMessage::HandshakeReq {
                    client_name,
                    protocol_version,
                } => {
                    if protocol_version != AETHNET_PROTOCOL_VERSION {
                        let mut temp = NetServerClient {
                            peer_id: PeerId::SERVER,
                            addr: src,
                            reliability: ReliabilityTracker::new(),
                            snapshot_seq_to_tick: HashMap::new(),
                        };
                        temp.reliability.on_packet_received(header.seq);
                        let reply = NetMessage::HandshakeAck {
                            peer_id: PeerId::SERVER,
                            accepted: false,
                            reason: format!(
                                "protocol mismatch: server={}, client={protocol_version}",
                                AETHNET_PROTOCOL_VERSION
                            ),
                        };
                        Self::send_to_client(
                            &mut self.endpoint,
                            &mut temp,
                            ChannelKind::ReliableOrdered,
                            &reply,
                            now_ms,
                        );
                        logs.warn(
                            "net",
                            format!(
                                "rejected handshake from {src} ('{client_name}'): version {protocol_version}"
                            ),
                        );
                        continue;
                    }

                    let is_new_peer = !self.clients.contains_key(&src);
                    let next_id = self.next_peer_id;
                    let client = self.clients.entry(src).or_insert_with(|| {
                        self.next_peer_id = self.next_peer_id.wrapping_add(1);
                        NetServerClient {
                            peer_id: PeerId(next_id),
                            addr: src,
                            reliability: ReliabilityTracker::new(),
                            snapshot_seq_to_tick: HashMap::new(),
                        }
                    });
                    client.reliability.on_ack_received(header.ack, header.ack_bits, now_ms);
                    client.reliability.on_packet_received(header.seq);
                    let reply = NetMessage::HandshakeAck {
                        peer_id: client.peer_id,
                        accepted: true,
                        reason: "ok".to_string(),
                    };
                    Self::send_to_client(
                        &mut self.endpoint,
                        client,
                        ChannelKind::ReliableOrdered,
                        &reply,
                        now_ms,
                    );
                    if is_new_peer {
                        logs.info(
                            "net",
                            format!(
                                "accepted client '{}' as {} from {src}",
                                client_name, client.peer_id
                            ),
                        );
                        tracing::info!(
                            "Net server accepted client '{}' as {} from {src}",
                            client_name,
                            client.peer_id
                        );
                    }
                }
                other => {
                    let Some(client) = self.clients.get_mut(&src) else {
                        continue;
                    };
                    let acked_seqs = client
                        .reliability
                        .on_ack_received(header.ack, header.ack_bits, now_ms);
                    for acked_seq in acked_seqs {
                        if let Some(snap_tick) = client.snapshot_seq_to_tick.remove(&acked_seq) {
                            self.replication.ack_client_tick(client.peer_id, snap_tick);
                        }
                    }
                    let is_new = client.reliability.on_packet_received(header.seq);
                    if header.channel == ChannelKind::ReliableOrdered && !is_new {
                        continue;
                    }
                    match other {
                        NetMessage::Heartbeat { sent_ms } => {
                            let reply = NetMessage::HeartbeatAck { echoed_ms: sent_ms };
                            Self::send_to_client(
                                &mut self.endpoint,
                                client,
                                ChannelKind::Unreliable,
                                &reply,
                                now_ms,
                            );
                        }
                        NetMessage::Disconnect { reason, .. } => {
                            let peer_id = client.peer_id;
                            self.clients.remove(&src);
                            self.replication.remove_client(peer_id);
                            logs.info("net", format!("{peer_id} disconnected: {reason}"));
                        }
                        _ => {}
                    }
                }
            }
        }

        self.replication.sync_from_scene(scene);
        while self.snapshot_accum_ms >= NET_SNAPSHOT_INTERVAL_MS {
            self.snapshot_accum_ms -= NET_SNAPSHOT_INTERVAL_MS;
            let tick = self.replication.commit_tick(self.sim_time_ms);
            let mut addrs: Vec<SocketAddr> = self.clients.keys().copied().collect();
            addrs.sort_by_key(|a| self.clients[a].peer_id);
            for addr in addrs {
                let Some(client) = self.clients.get_mut(&addr) else {
                    continue;
                };
                let snap = self.replication.build_snapshot_for_peer(client.peer_id);
                let msg = NetMessage::Snapshot(snap);
                if let Some(pkt_seq) = Self::send_to_client(
                    &mut self.endpoint,
                    client,
                    ChannelKind::UnreliableSequenced,
                    &msg,
                    now_ms,
                ) {
                    if client.snapshot_seq_to_tick.len() >= 128 {
                        client.snapshot_seq_to_tick.clear();
                    }
                    client.snapshot_seq_to_tick.insert(pkt_seq, tick);
                }
            }
        }

        self.endpoint.flush_outbound(now_ms);
        let total_retrans: u64 = self
            .clients
            .values()
            .map(|c| c.reliability.retransmitted_count())
            .sum();
        self.endpoint.set_packets_retransmitted(total_retrans);
        self.endpoint.set_active_peers(self.clients.len());
        self.endpoint.update_rates(now_ms);
    }
}

struct NetClientState {
    endpoint: UdpEndpoint,
    server_addr: SocketAddr,
    reliability: ReliabilityTracker,
    snapshots: SnapshotBuffer,
    peer_id: Option<PeerId>,
    sim_time_ms: f64,
    last_heartbeat_ms: u64,
    last_handshake_ms: u64,
    connected: bool,
}

impl NetClientState {
    fn connect(server_addr_str: &str) -> Result<Self> {
        let server_addr = server_addr_str
            .to_socket_addrs()
            .with_context(|| format!("failed to resolve --net-client address '{server_addr_str}'"))?
            .next()
            .with_context(|| format!("--net-client address '{server_addr_str}' resolved to no endpoints"))?;
        let bind = if server_addr.is_ipv6() {
            "[::]:0"
        } else {
            "0.0.0.0:0"
        };
        let endpoint = UdpEndpoint::bind(bind)
            .with_context(|| format!("failed to bind --net-client UDP socket at {bind}"))?;
        let mut state = Self {
            endpoint,
            server_addr,
            reliability: ReliabilityTracker::new(),
            snapshots: SnapshotBuffer::default(),
            peer_id: None,
            sim_time_ms: 0.0,
            last_heartbeat_ms: 0,
            last_handshake_ms: 0,
            connected: false,
        };
        state.send_handshake(0);
        Ok(state)
    }

    fn send_packet(&mut self, channel: ChannelKind, msg: &NetMessage, now_ms: u64) {
        let seq = self.reliability.next_seq();
        let (ack, ack_bits) = self.reliability.ack_header();
        if let Ok(bytes) = encode_packet(channel, seq, ack, ack_bits, msg) {
            if channel == ChannelKind::ReliableOrdered {
                self.reliability
                    .record_reliable_sent(seq, self.server_addr, bytes.clone(), now_ms);
            }
            self.endpoint.send_to(self.server_addr, bytes, now_ms);
        }
    }

    fn send_handshake(&mut self, now_ms: u64) {
        self.last_handshake_ms = now_ms;
        let req = NetMessage::HandshakeReq {
            client_name: "aether-runtime".to_string(),
            protocol_version: AETHNET_PROTOCOL_VERSION,
        };
        self.send_packet(ChannelKind::ReliableOrdered, &req, now_ms);
        self.endpoint.flush_outbound(now_ms);
    }

    fn send_heartbeat(&mut self, now_ms: u64) {
        self.last_heartbeat_ms = now_ms;
        let hb = NetMessage::Heartbeat { sent_ms: now_ms };
        self.send_packet(ChannelKind::Unreliable, &hb, now_ms);
    }

    fn step(&mut self, scene: &mut Scene, dt: f32, logs: &ConsoleLogBuffer) {
        let clamped_dt = dt.clamp(0.0, 0.1);
        self.sim_time_ms += f64::from(clamped_dt) * 1000.0;
        let now_ms = self.sim_time_ms.round() as u64;

        for (_, addr, bytes) in self
            .reliability
            .collect_retransmits(now_ms, NET_RETRANSMIT_RTO_MS)
        {
            self.endpoint.send_to(addr, bytes, now_ms);
        }

        if !self.connected && now_ms.saturating_sub(self.last_handshake_ms) >= NET_HANDSHAKE_RETRY_MS
        {
            self.send_handshake(now_ms);
        } else if self.connected
            && now_ms.saturating_sub(self.last_heartbeat_ms) >= NET_HEARTBEAT_INTERVAL_MS
        {
            self.send_heartbeat(now_ms);
        }

        self.endpoint.flush_outbound(now_ms);
        let incoming = self.endpoint.poll_recv(now_ms);
        let mut ack_handshake_now = false;
        for (src, bytes) in incoming {
            if src != self.server_addr {
                continue;
            }
            let Ok((header, msg)) = decode_packet(&bytes) else {
                continue;
            };
            self.reliability
                .on_ack_received(header.ack, header.ack_bits, now_ms);
            let is_new = self.reliability.on_packet_received(header.seq);
            if header.channel == ChannelKind::ReliableOrdered && !is_new {
                continue;
            }
            match msg {
                NetMessage::HandshakeAck {
                    peer_id,
                    accepted,
                    reason,
                } => {
                    if accepted {
                        self.peer_id = Some(peer_id);
                        self.connected = true;
                        ack_handshake_now = true;
                        logs.info(
                            "net",
                            format!("connected to {} as {peer_id}", self.server_addr),
                        );
                        tracing::info!(
                            "Net client connected to {} as {peer_id}",
                            self.server_addr
                        );
                    } else {
                        logs.error(
                            "net",
                            format!("server {} rejected handshake: {reason}", self.server_addr),
                        );
                    }
                }
                NetMessage::HeartbeatAck { echoed_ms } => {
                    if echoed_ms > 0 {
                        let sample = now_ms.saturating_sub(echoed_ms) as f32;
                        self.reliability.note_rtt(sample);
                        self.endpoint.note_rtt(sample);
                    }
                }
                NetMessage::Snapshot(snap) => {
                    self.snapshots.push_snapshot(&snap);
                    ReplicationServer::apply_snapshot_to_scene(scene, &snap);
                }
                NetMessage::Disconnect { reason, .. } => {
                    self.connected = false;
                    self.peer_id = None;
                    logs.warn("net", format!("disconnected from server: {reason}"));
                }
                _ => {}
            }
        }

        if ack_handshake_now {
            self.send_heartbeat(now_ms);
            self.endpoint.flush_outbound(now_ms);
        }

        self.endpoint
            .set_packets_retransmitted(self.reliability.retransmitted_count());
        self.endpoint
            .set_active_peers(usize::from(self.connected));
        self.endpoint.update_rates(now_ms);
    }
}

/// Standalone zero-editor game simulation runner.
pub struct GameRunner {
    pub scene: Scene,
    pub assets: AssetServer,
    pub physics3d: PhysicsWorld3D,
    pub physics2d: PhysicsWorld2D,
    pub signals: SignalBus,
    pub input: InputState,
    pub time: EngineTime,
    pub logs: ConsoleLogBuffer,
    pub audio: AudioEngine,
    pub rhai: RhaiScriptRuntime,
    pub wasm: WasmScriptRuntime,
    pub plugins: PluginHost,
    pub profiler: FrameProfiler,
    pub show_grid: bool,
    pub show_navmesh: bool,
    pub show_ui_overlay: bool,
    pub render_path: RenderPath,
    pub shading_mode: ShadingMode,
    mode_2d: bool,
    started: bool,
    blueprint_vm: BlueprintVm,
    blueprint_programs: HashMap<String, BlueprintProgram>,
    blueprint_instances: HashMap<Entity, (String, BlueprintInstance)>,
    rhai_bindings: HashMap<Entity, String>,
    started_rhai: HashSet<Entity>,
    started_wasm: HashSet<Entity>,
    wasm_loaded_paths: HashSet<String>,
    failed_wasm_scripts: HashSet<String>,
    plugin_loaded_paths: HashSet<PathBuf>,
    failed_plugin_paths: HashSet<PathBuf>,
    started_audio: HashSet<Entity>,
    active_audio_emitters: HashMap<Entity, SoundInstanceId>,
    loaded_material_graphs: HashMap<String, MaterialGraph>,
    failed_material_graphs: HashSet<String>,
    loaded_fx_systems: HashMap<String, FxSystemAsset>,
    failed_fx_systems: HashSet<String>,
    anim_machines: HashMap<Entity, (String, AnimStateMachine)>,
    anim_times: HashMap<Entity, f32>,
    failed_anim_assets: HashSet<String>,
    sequences: HashMap<String, SequenceAsset>,
    sequence_players: HashMap<Entity, (String, SequencePlayer)>,
    failed_sequences: HashSet<String>,
    virtual_camera_brain: VirtualCameraBrain,
    active_vcam_pose: Option<ResolvedCameraPose>,
    last_render_stats: RenderStats,
    // M4 open-world, AI, UI & input map runtime state.
    terrain: Option<TerrainAsset>,
    terrain_asset_path: Option<String>,
    terrain_splines: Vec<Spline3D>,
    terrain_mesh: Option<MeshData>,
    voxel_cave_mesh: Option<MeshData>,
    spline_road_mesh: Option<MeshData>,
    foliage_palette: Vec<FoliageSpecies>,
    foliage_batches: Vec<(FoliageKind, Vec<GpuFoliageInstance>)>,
    foliage_instance_count: usize,
    foliage_seed: u64,
    world_partition: Option<WorldPartitionGrid>,
    world_partition_enabled: bool,
    world_partition_stats: WorldPartitionStats,
    navmesh: Option<NavMesh>,
    navmesh_debug_mesh: Option<MeshData>,
    crowd: CrowdManager,
    ai_agents: HashMap<Entity, AiAgentState>,
    behavior_trees: HashMap<String, BehaviorTreeAsset>,
    failed_behavior_trees: HashSet<String>,
    fsms: HashMap<String, FsmAsset>,
    failed_fsms: HashSet<String>,
    input_map: InputMap,
    ui_document: Option<UiDocument>,
    ui_doc_path: Option<String>,
    ui_interaction: UiInteractionState,
    world_synced: bool,
    dynamic_meshes_dirty: bool,
    foliage_batches_dirty: bool,
    navmesh_overlay_dirty: bool,
    // M6 networking runtime state.
    net_server: Option<NetServerState>,
    net_client: Option<NetClientState>,
    net_multi_pie: Option<MultiPieSession>,
    net_tick_count: u64,
    net_shot_fired: bool,
}

impl GameRunner {
    /// Builds a runner from CLI/runtime configuration, loading the requested scene or falling
    /// back to the canonical 3D showcase scene.
    pub fn from_config(config: &RunnerConfig) -> Result<Self> {
        Self::from_config_inner(config, false)
    }

    /// Builds a runner using a guaranteed silent mock audio backend (ideal for headless runs and tests).
    pub fn from_config_headless(config: &RunnerConfig) -> Result<Self> {
        Self::from_config_inner(config, true)
    }

    fn from_config_inner(config: &RunnerConfig, force_headless_audio: bool) -> Result<Self> {
        let inferred_assets_root = match &config.assets_root {
            Some(root) => root.clone(),
            None => config
                .scene_path
                .as_deref()
                .map(infer_assets_root)
                .unwrap_or_else(default_assets_root),
        };

        let mut assets = AssetServer::new(&inferred_assets_root);
        if inferred_assets_root.is_dir() {
            if let Err(err) = assets.scan() {
                tracing::warn!(
                    "AssetServer scan failed for {}: {err}",
                    inferred_assets_root.display()
                );
            }
        }

        if let Some(pak_path) = &config.pak_path {
            let stats: PakStats = assets
                .mount_pak(pak_path)
                .with_context(|| format!("failed to mount pak archive {}", pak_path.display()))?;
            tracing::info!(
                "Mounted pak archive {} ({} entries, {} bytes, {:.1}% savings)",
                pak_path.display(),
                stats.entry_count,
                stats.archive_size_bytes,
                stats.savings_percent()
            );
        }

        let scene = if let Some(explicit) = &config.scene_path {
            if explicit.is_file() {
                load_scene_ron(explicit)
                    .with_context(|| format!("failed to load scene {}", explicit.display()))?
            } else if config.pak_path.is_some() {
                let rel = explicit.to_string_lossy().replace('\\', "/");
                let text = assets
                    .read_to_string(&rel)
                    .with_context(|| format!("failed to read scene '{rel}' from pak/assets"))?;
                let serialized: SerializedScene = ron::from_str(&text)
                    .with_context(|| format!("failed to parse scene RON '{rel}'"))?;
                serialized
                    .into_scene()
                    .with_context(|| format!("failed to instantiate scene '{rel}'"))?
            } else {
                load_scene_ron(explicit)
                    .with_context(|| format!("failed to load scene {}", explicit.display()))?
            }
        } else if config.pak_path.is_some() && assets.has_asset("scenes/demo_3d.aether.ron") {
            let rel = "scenes/demo_3d.aether.ron";
            let text = assets
                .read_to_string(rel)
                .with_context(|| format!("failed to read default scene '{rel}' from pak/assets"))?;
            let serialized: SerializedScene = ron::from_str(&text)
                .with_context(|| format!("failed to parse default scene RON '{rel}'"))?;
            serialized
                .into_scene()
                .with_context(|| format!("failed to instantiate default scene '{rel}'"))?
        } else {
            let candidate = default_scene_path();
            if candidate.exists() {
                load_scene_ron(&candidate).with_context(|| {
                    format!("failed to load default scene {}", candidate.display())
                })?
            } else {
                tracing::info!(
                    "Default scene {} not found; launching programmatic 3D showcase",
                    candidate.display()
                );
                showcase::build_demo_3d_scene()
            }
        };

        let audio = if force_headless_audio {
            AudioEngine::new_headless()
        } else {
            AudioEngine::new()
        };

        let mut runner = Self::from_scene_with_assets(
            scene,
            assets,
            config.show_grid,
            config.fixed_dt,
            audio,
        );
        runner.show_navmesh = config.show_navmesh;
        runner.show_ui_overlay = config.show_ui_overlay;
        runner.render_path = config.render_path;
        runner.shading_mode = config.shading_mode;

        runner.attach_plugins_and_net(config)?;
        Ok(runner)
    }

    /// Loads any configured native plugins and starts server/client/Multi-PIE networking modes.
    pub fn attach_plugins_and_net(&mut self, config: &RunnerConfig) -> Result<()> {
        for plugin_path in &config.plugin_paths {
            self.plugins.load_plugin(plugin_path).with_context(|| {
                format!("failed to load native plugin {}", plugin_path.display())
            })?;
            self.plugin_loaded_paths.insert(plugin_path.clone());
        }

        if let Some(bind_addr) = &config.net_server_bind {
            let server = NetServerState::start(bind_addr, &self.scene)?;
            let local_addr = server.endpoint.local_addr();
            tracing::info!(
                "Started authoritative UDP net server on {local_addr} ({} replicated entities)",
                server.replication.entity_count()
            );
            self.logs.info(
                "net",
                format!(
                    "authoritative server listening on {local_addr} ({} entities)",
                    server.replication.entity_count()
                ),
            );
            self.net_server = Some(server);
        }

        if let Some(server_addr) = &config.net_client_connect {
            let client = NetClientState::connect(server_addr)?;
            tracing::info!(
                "Started UDP net client on {} connecting to {}",
                client.endpoint.local_addr(),
                client.server_addr
            );
            self.logs.info(
                "net",
                format!(
                    "client bound on {}, connecting to {}",
                    client.endpoint.local_addr(),
                    client.server_addr
                ),
            );
            self.net_client = Some(client);
        }

        if let Some(count) = config.net_multi_pie_clients {
            let clamped = count.clamp(2, 4);
            let session = MultiPieSession::start(clamped, NetEmulationConfig::broadband())
                .with_context(|| {
                    format!("failed to start Multi-PIE loopback session ({clamped} clients)")
                })?;
            tracing::info!(
                "Started Multi-PIE loopback session ({clamped} clients, broadband emulation)"
            );
            self.logs.info(
                "net",
                format!("Multi-PIE session started ({clamped} clients, broadband emulation)"),
            );
            self.net_multi_pie = Some(session);
        }

        Ok(())
    }

    /// Builds a runner directly from a built-in [`StarterTemplate`] with its scene, HUD UI
    /// document, conflict-free [`InputMap`], Rhai gameplay script, and companion FX/AI presets
    /// installed in memory so no loose project files on disk are required.
    pub fn from_starter_template(
        template: StarterTemplate,
        fixed_dt: f32,
        force_headless_audio: bool,
    ) -> Self {
        let scene = build_template_scene(template);
        let audio = if force_headless_audio {
            AudioEngine::new_headless()
        } else {
            AudioEngine::new()
        };
        let assets = AssetServer::new(PathBuf::new());
        let mut runner = Self::from_scene_with_assets(scene, assets, false, fixed_dt, audio);

        runner.input_map = build_template_input_map(template);
        runner.ui_document = Some(build_template_ui_document(template));
        runner.ui_doc_path = Some("ui/hud.ui.ron".to_string());
        runner.show_ui_overlay = true;
        runner.render_path = if template.is_2d() {
            RenderPath::ForwardPlus
        } else {
            RenderPath::Deferred
        };
        runner.shading_mode = ShadingMode::Lit;

        if let Err(diag) = runner
            .rhai
            .compile_source("scripts/gameplay.rhai", template_script_source(template))
        {
            runner.logs.error(
                "rhai",
                format!("starter script scripts/gameplay.rhai: {}", diag.message),
            );
        }

        match template {
            StarterTemplate::FpsArena | StarterTemplate::Platformer2D => {}
            StarterTemplate::ThirdPersonAction => {
                runner.loaded_fx_systems.insert(
                    "fx/magic_aura.fx.ron".to_string(),
                    FxSystemAsset::preset_magic_aura(),
                );
                runner.behavior_trees.insert(
                    "ai/patrol_guard.bt.ron".to_string(),
                    BehaviorTreeAsset::preset_patrol_guard(),
                );
            }
            StarterTemplate::TopDownRpg => {
                runner.loaded_fx_systems.insert(
                    "fx/ember_fountain.fx.ron".to_string(),
                    FxSystemAsset::preset_ember_fountain(),
                );
                runner.behavior_trees.insert(
                    "ai/patrol_guard.bt.ron".to_string(),
                    BehaviorTreeAsset::preset_patrol_guard(),
                );
                runner.fsms.insert(
                    "ai/npc_guardian.fsm.ron".to_string(),
                    FsmAsset::preset_npc_guardian(),
                );
            }
        }

        runner
    }

    /// Builds a runner directly from an in-memory [`Scene`] with default audio fallback.
    pub fn from_scene(scene: Scene, assets_root: PathBuf, show_grid: bool, fixed_dt: f32) -> Self {
        Self::from_scene_with_audio(scene, assets_root, show_grid, fixed_dt, AudioEngine::new())
    }

    /// Builds a runner directly from an in-memory [`Scene`] using the provided [`AudioEngine`].
    pub fn from_scene_with_audio(
        scene: Scene,
        assets_root: PathBuf,
        show_grid: bool,
        fixed_dt: f32,
        audio: AudioEngine,
    ) -> Self {
        let mut assets = AssetServer::new(&assets_root);
        if assets_root.is_dir() {
            if let Err(err) = assets.scan() {
                tracing::warn!(
                    "AssetServer scan failed for {}: {err}",
                    assets_root.display()
                );
            }
        }
        Self::from_scene_with_assets(scene, assets, show_grid, fixed_dt, audio)
    }

    fn from_scene_with_assets(
        mut scene: Scene,
        assets: AssetServer,
        show_grid: bool,
        fixed_dt: f32,
        audio: AudioEngine,
    ) -> Self {
        scene.propagate_transforms();
        let mut time = EngineTime::new();
        if fixed_dt.is_finite() && fixed_dt > 0.0 {
            time.fixed_dt = fixed_dt;
        }
        let mode_2d = detect_2d_mode(&scene);
        let input_map = load_input_map(&assets);

        Self {
            scene,
            assets,
            physics3d: PhysicsWorld3D::new(),
            physics2d: PhysicsWorld2D::new(),
            signals: SignalBus::new(),
            input: InputState::new(),
            time,
            logs: ConsoleLogBuffer::new(),
            audio,
            rhai: RhaiScriptRuntime::new(),
            wasm: WasmScriptRuntime::default(),
            plugins: PluginHost::new(),
            profiler: FrameProfiler::new(),
            show_grid,
            show_navmesh: false,
            show_ui_overlay: true,
            render_path: RenderPath::ForwardPlus,
            shading_mode: ShadingMode::Lit,
            mode_2d,
            started: false,
            blueprint_vm: BlueprintVm::default(),
            blueprint_programs: HashMap::new(),
            blueprint_instances: HashMap::new(),
            rhai_bindings: HashMap::new(),
            started_rhai: HashSet::new(),
            started_wasm: HashSet::new(),
            wasm_loaded_paths: HashSet::new(),
            failed_wasm_scripts: HashSet::new(),
            plugin_loaded_paths: HashSet::new(),
            failed_plugin_paths: HashSet::new(),
            started_audio: HashSet::new(),
            active_audio_emitters: HashMap::new(),
            loaded_material_graphs: HashMap::new(),
            failed_material_graphs: HashSet::new(),
            loaded_fx_systems: HashMap::new(),
            failed_fx_systems: HashSet::new(),
            anim_machines: HashMap::new(),
            anim_times: HashMap::new(),
            failed_anim_assets: HashSet::new(),
            sequences: HashMap::new(),
            sequence_players: HashMap::new(),
            failed_sequences: HashSet::new(),
            virtual_camera_brain: VirtualCameraBrain::new(),
            active_vcam_pose: None,
            last_render_stats: RenderStats::default(),
            terrain: None,
            terrain_asset_path: None,
            terrain_splines: Vec::new(),
            terrain_mesh: None,
            voxel_cave_mesh: None,
            spline_road_mesh: None,
            foliage_palette: default_foliage_palette(),
            foliage_batches: Vec::new(),
            foliage_instance_count: 0,
            foliage_seed: 42,
            world_partition: None,
            world_partition_enabled: false,
            world_partition_stats: WorldPartitionStats::default(),
            navmesh: None,
            navmesh_debug_mesh: None,
            crowd: CrowdManager::new(),
            ai_agents: HashMap::new(),
            behavior_trees: HashMap::new(),
            failed_behavior_trees: HashSet::new(),
            fsms: HashMap::new(),
            failed_fsms: HashSet::new(),
            input_map,
            ui_document: None,
            ui_doc_path: None,
            ui_interaction: UiInteractionState::default(),
            world_synced: false,
            dynamic_meshes_dirty: false,
            foliage_batches_dirty: false,
            navmesh_overlay_dirty: false,
            net_server: None,
            net_client: None,
            net_multi_pie: None,
            net_tick_count: 0,
            net_shot_fired: false,
        }
    }

    /// Returns `true` when running in 2D orthographic sprite mode.
    pub fn is_2d_mode(&self) -> bool {
        self.mode_2d
    }

    /// Returns `true` when any runtime networking mode (server, client, or Multi-PIE) is active.
    pub fn is_net_active(&self) -> bool {
        self.net_server.is_some() || self.net_client.is_some() || self.net_multi_pie.is_some()
    }

    /// Returns the active connected peer count across enabled networking modes.
    pub fn net_peer_count(&self) -> usize {
        let mut peers = 0usize;
        if let Some(ref mp) = self.net_multi_pie {
            peers += mp.peers().len();
        }
        if let Some(ref srv) = self.net_server {
            peers += srv.endpoint.stats().active_peers;
        }
        if let Some(ref cli) = self.net_client {
            peers += cli.endpoint.stats().active_peers;
        }
        peers
    }

    /// Returns the smoothed RTT in milliseconds reported by the active networking endpoint.
    pub fn net_rtt_ms(&self) -> f32 {
        if let Some(ref mp) = self.net_multi_pie {
            let rtt = mp.server_stats().rtt_ms;
            if rtt > 0.0 {
                return rtt;
            }
            if let Some(st) = mp.client_stats(0) {
                return st.rtt_ms;
            }
        }
        if let Some(ref cli) = self.net_client {
            return cli.endpoint.stats().rtt_ms;
        }
        if let Some(ref srv) = self.net_server {
            return srv.endpoint.stats().rtt_ms;
        }
        0.0
    }

    /// Returns cumulative client reconciliation corrections in Multi-PIE mode.
    pub fn net_reconciliation_count(&self) -> u64 {
        self.net_multi_pie
            .as_ref()
            .map_or(0, MultiPieSession::total_reconciliations)
    }

    /// Returns cumulative confirmed lag-compensated hits in Multi-PIE mode.
    pub fn net_lag_comp_hits(&self) -> u64 {
        self.net_multi_pie
            .as_ref()
            .map_or(0, MultiPieSession::lag_comp_hits)
    }

    /// Returns cumulative lag-compensated shot requests submitted in Multi-PIE mode.
    pub fn net_lag_comp_shots(&self) -> u64 {
        self.net_multi_pie
            .as_ref()
            .map_or(0, MultiPieSession::lag_comp_shots)
    }

    /// Returns the most recent lag-compensation shot validation result, if any.
    pub fn net_last_hit(&self) -> Option<&LagCompHitResult> {
        self.net_multi_pie.as_ref().and_then(MultiPieSession::last_hit)
    }

    /// Returns total UDP `(packets_sent, packets_received)` across active networking endpoints.
    pub fn net_packet_totals(&self) -> (u64, u64) {
        let mut sent = 0u64;
        let mut recv = 0u64;
        if let Some(ref mp) = self.net_multi_pie {
            let s = mp.server_stats();
            sent += s.packets_sent;
            recv += s.packets_received;
            for idx in 0..mp.peers().len() {
                if let Some(cs) = mp.client_stats(idx) {
                    sent += cs.packets_sent;
                    recv += cs.packets_received;
                }
            }
        }
        if let Some(ref srv) = self.net_server {
            let s = srv.endpoint.stats();
            sent += s.packets_sent;
            recv += s.packets_received;
        }
        if let Some(ref cli) = self.net_client {
            let s = cli.endpoint.stats();
            sent += s.packets_sent;
            recv += s.packets_received;
        }
        (sent, recv)
    }

    /// Returns the bound local socket address when running in `--net-server` mode.
    pub fn net_server_local_addr(&self) -> Option<SocketAddr> {
        self.net_server.as_ref().map(|s| s.endpoint.local_addr())
    }

    /// Returns the bound local socket address when running in `--net-client` mode.
    pub fn net_client_local_addr(&self) -> Option<SocketAddr> {
        self.net_client.as_ref().map(|c| c.endpoint.local_addr())
    }

    /// Returns a shared reference to the live Multi-PIE loopback session, if active.
    pub fn net_multi_pie(&self) -> Option<&MultiPieSession> {
        self.net_multi_pie.as_ref()
    }

    /// Returns render stats from the most recent frame rendered with [`Self::render_into`].
    pub fn last_render_stats(&self) -> RenderStats {
        self.last_render_stats
    }

    /// Returns the most recently recorded per-pass GPU timings.
    pub fn last_gpu_timings(&self) -> &[GpuPassTiming] {
        self.profiler.last_gpu_passes()
    }

    /// Returns the total number of entries across all mounted `.aetherpak` bundles.
    pub fn pak_entry_count(&self) -> usize {
        self.assets.pak_entry_count()
    }

    /// Returns the number of compiled WebAssembly script modules loaded in the runtime.
    pub fn wasm_module_count(&self) -> usize {
        self.wasm.module_count()
    }

    /// Returns the number of loaded native hot-reloadable gameplay plugins.
    pub fn loaded_plugin_count(&self) -> usize {
        self.plugins.plugins().len()
    }

    /// Returns the number of cached compiled Blueprint programs.
    pub fn loaded_blueprint_count(&self) -> usize {
        self.blueprint_programs.len()
    }

    /// Returns the number of live Blueprint entity instances.
    pub fn blueprint_instance_count(&self) -> usize {
        self.blueprint_instances.len()
    }

    /// Returns the number of entities bound to compiled Rhai scripts.
    pub fn rhai_binding_count(&self) -> usize {
        self.rhai_bindings.len()
    }

    /// Returns the number of `.matgraph.ron` shader graphs loaded from scene materials.
    pub fn loaded_material_graph_count(&self) -> usize {
        self.loaded_material_graphs.len()
    }

    /// Returns the number of `.fx.ron` particle system assets loaded from scene emitters.
    pub fn loaded_fx_system_count(&self) -> usize {
        self.loaded_fx_systems.len()
    }

    /// Returns the number of loaded `.seq.ron` sequence assets.
    pub fn loaded_sequence_count(&self) -> usize {
        self.sequences.len()
    }

    /// Returns the number of active skeletal animation state machine instances.
    pub fn active_anim_machine_count(&self) -> usize {
        self.anim_machines.len()
    }

    /// Returns the GUID of the currently active `VirtualCamera`, if any.
    pub fn active_virtual_camera_guid(&self) -> Option<EntityGuid> {
        self.virtual_camera_brain.active_camera_guid()
    }

    /// Evaluates blended post-processing settings at the active camera position.
    pub fn resolved_post_process(&self) -> ResolvedPostProcess {
        resolve_post_process(&self.scene, self.active_camera().position)
    }

    /// Returns `true` if a terrain heightfield is loaded for the active scene.
    pub fn has_terrain(&self) -> bool {
        self.terrain.is_some()
    }

    /// Samples world-space height from the loaded terrain heightfield, if present.
    pub fn terrain_sample_height(&self, x: f32, z: f32) -> Option<f32> {
        self.terrain.as_ref().map(|t| t.sample_height(x, z))
    }

    /// Returns the total number of scattered procedural foliage instances.
    pub fn foliage_instance_count(&self) -> usize {
        self.foliage_instance_count
    }

    /// Returns the latest World Partition streaming telemetry snapshot.
    pub fn world_partition_stats(&self) -> WorldPartitionStats {
        self.world_partition_stats
    }

    /// Returns the number of convex polygons in the loaded/baked NavMesh.
    pub fn navmesh_poly_count(&self) -> usize {
        self.navmesh.as_ref().map_or(0, |n| n.polygons.len())
    }

    /// Returns the number of active AI / crowd agents tracked by the runner.
    pub fn ai_agent_count(&self) -> usize {
        self.ai_agents.len()
    }

    /// Returns `(entity_name, world_position, fsm_state)` for all active AI agents, sorted by name.
    pub fn ai_agent_states(&self) -> Vec<(String, Vec3, String)> {
        let mut out: Vec<(String, Vec3, String)> = self
            .ai_agents
            .iter()
            .map(|(&entity, state)| {
                let name = self
                    .scene
                    .world
                    .get::<&aether_scene::Name>(entity)
                    .map(|n| n.0.clone())
                    .unwrap_or_default();
                let pos = self
                    .scene
                    .world
                    .get::<&Transform>(entity)
                    .map(|tf| tf.position)
                    .unwrap_or(Vec3::ZERO);
                (name, pos, state.last_fsm_state_name.clone())
            })
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// Returns the loaded UI document name, if any.
    pub fn loaded_ui_document_name(&self) -> Option<&str> {
        self.ui_document.as_ref().map(|d| d.name.as_str())
    }

    /// Returns a shared reference to the active [`InputMap`].
    pub fn input_map(&self) -> &InputMap {
        &self.input_map
    }

    /// Evaluates whether a named gameplay action is currently held in [`Self::input`].
    pub fn action_pressed(&self, action: &str) -> bool {
        self.input_map.action_pressed(action, &self.input)
    }

    /// Evaluates whether a named gameplay action was just pressed this frame.
    pub fn action_just_pressed(&self, action: &str) -> bool {
        self.input_map.action_just_pressed(action, &self.input)
    }

    /// Evaluates a named 2D gameplay action axis clamped to the unit circle.
    pub fn action_axis_2d(&self, action: &str) -> Vec2 {
        self.input_map.action_axis_2d(action, &self.input)
    }

    /// Resolves an asset path relative to the asset root (falling back to absolute path as-is).
    fn resolve_asset_path(&self, rel_or_abs: &str) -> PathBuf {
        let p = Path::new(rel_or_abs);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.assets.root().join(p)
        }
    }

    /// Performs idempotent simulation startup: compiles Blueprints/Rhai, syncs physics bodies,
    /// fires `OnStart` / `on_start`, triggers `play_on_start` audio, and propagates transforms.
    pub fn start(&mut self) {
        if self.started {
            return;
        }
        self.started = true;

        self.scene.propagate_transforms();
        self.mode_2d = detect_2d_mode(&self.scene);

        self.sync_script_assets();
        self.sync_wasm_scripts();
        self.sync_native_plugins();
        self.sync_material_graphs();
        self.sync_fx_systems();
        self.sync_world_assets();
        self.physics3d.sync_from_scene(&self.scene);
        self.physics2d.sync_from_scene(&self.scene);

        // Apply initial sequence & skeletal poses so frame 0 renders accurately.
        self.step_sequences(0.0);

        // Fire Blueprint OnStart once per entity in deterministic entity-id order.
        let bp_entities = self.sorted_blueprint_entities();
        for entity in bp_entities {
            self.fire_blueprint_event(entity, &BpEvent::OnStart);
        }

        // Fire Rhai on_start once per entity in deterministic entity-id order.
        let rhai_entities = self.sorted_rhai_entities();
        for entity in rhai_entities {
            if self.started_rhai.contains(&entity) {
                continue;
            }
            if let Some(script_key) = self.rhai_bindings.get(&entity).cloned() {
                let guid = self.scene.guid_of(entity).unwrap_or_default();
                let mut host = SceneScriptHost::new(
                    &mut self.scene,
                    &mut self.physics3d,
                    &mut self.physics2d,
                    &mut self.signals,
                    &self.input,
                    &self.logs,
                    entity,
                    guid,
                    self.time.fixed_dt,
                    self.time.elapsed_secs as f32,
                );
                if let Err(diag) = self.rhai.call_on_start(&script_key, &mut host) {
                    self.logs.error(
                        "rhai",
                        format!("on_start failed for {}: {}", diag.key, diag.message),
                    );
                }
                self.started_rhai.insert(entity);
            }
        }

        // Fire WASM on_start once per entity in deterministic entity-id order.
        self.run_pending_wasm_starts();

        self.sync_ai_agents();
        self.step_world_partition();
        self.step_skinned_meshes(0.0);
        self.scene.propagate_transforms();
        self.active_vcam_pose = self.virtual_camera_brain.evaluate(&self.scene, 0.0);
        self.sync_audio(true);
    }

    /// Advances simulation by one exact fixed timestep `dt`, keeping `EngineTime` in sync.
    pub fn step_fixed(&mut self, dt: f32) {
        if !self.started {
            self.start();
        }
        let clamped_dt = if dt.is_finite() && dt > 0.0 {
            dt
        } else {
            self.time.fixed_dt
        };
        self.time.delta_secs = clamped_dt;
        self.time.elapsed_secs += f64::from(clamped_dt);
        self.time.frame_count += 1;
        self.profiler.begin_frame();
        self.step_sim(clamped_dt);
        self.profiler.end_frame();
    }

    /// Advances timing by `raw_dt` and runs up to `MAX_FIXED_SUBSTEPS` fixed simulation steps.
    pub fn update_frame(&mut self, raw_dt: f32) {
        if !self.started {
            self.start();
        }
        self.time.tick(raw_dt);
        let mut steps = 0usize;
        while self.time.consume_fixed_step() && steps < MAX_FIXED_SUBSTEPS {
            self.step_sim(self.time.fixed_dt);
            steps += 1;
        }
        // Prevent runaway accumulator backlog after long pauses.
        if steps == MAX_FIXED_SUBSTEPS {
            self.time.accumulator = 0.0;
        }
    }

    fn step_sim(&mut self, dt: f32) {
        self.sync_script_assets();
        self.sync_wasm_scripts();
        self.sync_native_plugins();
        self.sync_material_graphs();
        self.sync_fx_systems();
        if !self.world_synced {
            self.sync_world_assets();
        }

        // 1. Advance unified 3D & 2D physics worlds.
        self.profiler.begin_span("Physics", SpanCategory::Physics);
        self.physics3d.step(dt, &mut self.scene, &mut self.signals);
        self.physics2d.step(dt, &mut self.scene, &mut self.signals);
        self.profiler.end_span();

        // 2. Drain queued signals (firing Blueprint OnCollision & matching OnSignal handlers).
        self.profiler.begin_span("Signals", SpanCategory::Simulation);
        let pending_signals = self.signals.drain();
        if !pending_signals.is_empty() {
            let bp_entities = self.sorted_blueprint_entities();
            for sig in &pending_signals {
                if sig.name == "physics.collision_enter" || sig.name == "physics.collision_exit" {
                    if let Some(sender_guid) = sig.sender {
                        if let Some(entity) = self.scene.entity_by_guid(sender_guid) {
                            if self.blueprint_instances.contains_key(&entity) {
                                self.fire_blueprint_event(entity, &BpEvent::OnCollision);
                            }
                        }
                    }
                }
                let sig_event = BpEvent::OnSignal(sig.name.clone());
                for &entity in &bp_entities {
                    let has_handler = self
                        .blueprint_instances
                        .get(&entity)
                        .and_then(|(path, _)| self.blueprint_programs.get(path))
                        .is_some_and(|prog| !prog.entry_pcs(&sig_event).is_empty());
                    if has_handler {
                        self.fire_blueprint_event(entity, &sig_event);
                    }
                }
            }
        }
        self.profiler.end_span();

        // 3. Step timeline sequences before Blueprints/Rhai so additive gameplay scripts stay harmonious
        //    while emitted EventSignals remain visible on SignalBus until the next step's drain.
        self.profiler.begin_span("Sequences", SpanCategory::Simulation);
        self.step_sequences(dt);
        self.profiler.end_span();

        // 4. Fire Blueprint OnUpdate and Rhai on_update for every enabled scripted entity.
        self.profiler.begin_span("Scripts", SpanCategory::Script);
        let bp_entities = self.sorted_blueprint_entities();
        for entity in bp_entities {
            self.fire_blueprint_event(entity, &BpEvent::OnUpdate);
        }

        let rhai_entities = self.sorted_rhai_entities();
        for entity in rhai_entities {
            if let Some(script_key) = self.rhai_bindings.get(&entity).cloned() {
                let guid = self.scene.guid_of(entity).unwrap_or_default();
                let mut host = SceneScriptHost::new(
                    &mut self.scene,
                    &mut self.physics3d,
                    &mut self.physics2d,
                    &mut self.signals,
                    &self.input,
                    &self.logs,
                    entity,
                    guid,
                    dt,
                    self.time.elapsed_secs as f32,
                );
                if let Err(diag) = self.rhai.call_on_update(&script_key, &mut host) {
                    self.logs.error(
                        "rhai",
                        format!("on_update failed for {}: {}", diag.key, diag.message),
                    );
                }
            }
        }
        self.profiler.end_span();

        // 5. Tick sandboxed WASM script entities (fuel-metered via wasmtime).
        self.profiler.begin_span("Wasm", SpanCategory::Wasm);
        self.run_pending_wasm_starts();
        let wasm_entities = self.sorted_wasm_entities();
        for (entity, path, fuel_budget) in wasm_entities {
            if !self.wasm.has_module(&path) {
                continue;
            }
            let guid = self.scene.guid_of(entity).unwrap_or_default();
            let mut host = SceneScriptHost::new(
                &mut self.scene,
                &mut self.physics3d,
                &mut self.physics2d,
                &mut self.signals,
                &self.input,
                &self.logs,
                entity,
                guid,
                dt,
                self.time.elapsed_secs as f32,
            );
            if let Err(err) = self
                .wasm
                .run_on_update_with_fuel(guid.0, &path, dt, fuel_budget, &mut host)
            {
                self.logs
                    .error("wasm", format!("on_update failed for '{path}': {err}"));
            }
        }
        self.profiler.end_span();

        // 6. Poll native plugin hot-reload and tick all loaded native plugins.
        self.profiler.begin_span("Plugins", SpanCategory::Plugin);
        for reload_res in self.plugins.poll_hot_reload() {
            match reload_res {
                Ok(ev) => {
                    self.logs.info(
                        "plugin",
                        format!(
                            "hot-reloaded '{}' v{} (rev #{}, {} bytes state)",
                            ev.name, ev.new_version, ev.reload_count, ev.state_bytes_preserved
                        ),
                    );
                }
                Err(err) => {
                    self.logs
                        .error("plugin", format!("hot-reload failed: {err}"));
                }
            }
        }
        if !self.plugins.plugins().is_empty() {
            let host_entity = self
                .sorted_native_plugin_entities()
                .into_iter()
                .next()
                .or_else(|| {
                    self.scene
                        .world
                        .query::<Entity>()
                        .iter()
                        .min_by_key(|e| e.to_bits())
                });
            if let Some(entity) = host_entity {
                let guid = self.scene.guid_of(entity).unwrap_or_default();
                let mut host = SceneScriptHost::new(
                    &mut self.scene,
                    &mut self.physics3d,
                    &mut self.physics2d,
                    &mut self.signals,
                    &self.input,
                    &self.logs,
                    entity,
                    guid,
                    dt,
                    self.time.elapsed_secs as f32,
                );
                for (id, err) in self.plugins.tick_all(&mut host, dt) {
                    self.logs
                        .error("plugin", format!("{id} tick failed: {err}"));
                }
            }
        }
        self.profiler.end_span();

        // 7. Step World Partition streaming & AI (FSM + BehaviorTree + Crowd steering).
        self.profiler.begin_span("AI", SpanCategory::Ai);
        self.step_world_partition();
        self.sync_ai_agents();
        self.step_ai(dt);
        self.profiler.end_span();

        // 8. Step skeletal animation state machines & clips, writing skinning matrices.
        self.profiler.begin_span("Animation", SpanCategory::Simulation);
        self.step_skinned_meshes(dt);
        self.profiler.end_span();

        // 9. Propagate final world transforms, refresh 2D mode, step virtual cameras, sync spatial audio & decay meters.
        self.profiler.begin_span("SceneSync", SpanCategory::Simulation);
        self.scene.propagate_transforms();
        self.mode_2d = detect_2d_mode(&self.scene);
        self.active_vcam_pose = self.virtual_camera_brain.evaluate(&self.scene, dt);
        self.sync_audio(false);
        self.audio.tick_meters(dt);
        self.profiler.end_span();

        // 10. Step UDP replication server, client, or embedded Multi-PIE loopback session.
        if self.is_net_active() {
            self.profiler.begin_span("Networking", SpanCategory::Simulation);
            self.step_networking(dt);
            self.profiler.end_span();
        }
    }

    fn step_networking(&mut self, dt: f32) {
        if let Some(ref mut server) = self.net_server {
            server.step(&self.scene, dt, &self.logs);
        }
        if let Some(ref mut client) = self.net_client {
            client.step(&mut self.scene, dt, &self.logs);
        }
        if let Some(ref mut mp) = self.net_multi_pie {
            self.net_tick_count += 1;
            let t = self.time.elapsed_secs as f32;
            let move_dir = Vec3::new((t * 0.9).cos(), 0.0, (t * 0.9).sin());
            let jump = self.net_tick_count.is_multiple_of(30);
            let sprint = (self.net_tick_count / 20) % 2 == 1;
            mp.step(dt, move_dir, jump, sprint);

            if self.net_tick_count >= NET_DEMO_SHOT_TICK && !self.net_shot_fired {
                self.net_shot_fired = true;
                if let Some(hit) = mp.fire_lag_compensated_shot(0, 1) {
                    let msg = format!(
                        "Multi-PIE lag-comp shot #{}: hit={} target={} rewound={:.1}ms rtt={:.1}ms reconciles={}",
                        hit.request_id,
                        hit.hit,
                        hit.target,
                        hit.rewound_ms,
                        mp.server_stats().rtt_ms,
                        mp.total_reconciliations(),
                    );
                    self.logs.info("net", msg.clone());
                    tracing::info!("{msg}");
                } else {
                    let msg = "Multi-PIE lag-comp shot timed out awaiting response";
                    self.logs.warn("net", msg);
                    tracing::warn!("{msg}");
                }
            }
        }
    }

    /// Ensures all active entities with `BlueprintRef` or `RhaiScriptRef` have compiled assets
    /// loaded and instances bound.
    fn sync_script_assets(&mut self) {
        let bp_refs: Vec<(Entity, String)> = self
            .scene
            .world
            .query::<(Entity, &BlueprintRef, Option<&Active>)>()
            .iter()
            .filter_map(|(entity, bp, active)| {
                if !bp.enabled || bp.path.trim().is_empty() || active.is_some_and(|a| !a.0) {
                    return None;
                }
                Some((entity, bp.path.clone()))
            })
            .collect();

        let live_bp_entities: HashSet<Entity> = bp_refs.iter().map(|(e, _)| *e).collect();
        self.blueprint_instances
            .retain(|e, _| live_bp_entities.contains(e));

        for (entity, path) in bp_refs {
            if !self.blueprint_programs.contains_key(&path) {
                match self.load_and_compile_blueprint(&path) {
                    Ok(program) => {
                        self.blueprint_programs.insert(path.clone(), program);
                    }
                    Err(msg) => {
                        self.logs.error("blueprint", format!("{path}: {msg}"));
                        tracing::warn!(target: "aether_runtime::blueprint", path = %path, "{msg}");
                        continue;
                    }
                }
            }
            let needs_insert = self
                .blueprint_instances
                .get(&entity)
                .is_none_or(|(bound_path, _)| bound_path != &path);
            if needs_insert {
                self.blueprint_instances
                    .insert(entity, (path, BlueprintInstance::new()));
            }
        }

        let rhai_refs: Vec<(Entity, String)> = self
            .scene
            .world
            .query::<(Entity, &RhaiScriptRef, Option<&Active>)>()
            .iter()
            .filter_map(|(entity, sr, active)| {
                if !sr.enabled || sr.path.trim().is_empty() || active.is_some_and(|a| !a.0) {
                    return None;
                }
                Some((entity, sr.path.clone()))
            })
            .collect();

        let live_rhai_entities: HashSet<Entity> = rhai_refs.iter().map(|(e, _)| *e).collect();
        self.rhai_bindings
            .retain(|e, _| live_rhai_entities.contains(e));
        self.started_rhai
            .retain(|e| live_rhai_entities.contains(e));

        for (entity, path) in rhai_refs {
            let key = path.clone();
            if !self.rhai.has_script(&key) {
                match self.assets.read_to_string(&path) {
                    Ok(code) => {
                        if let Err(diag) = self.rhai.compile_source(key.clone(), &code) {
                            self.logs.error("rhai", format!("{path}: {}", diag.message));
                            continue;
                        }
                    }
                    Err(err) => {
                        self.logs.error("rhai", format!("{path}: {err}"));
                        continue;
                    }
                }
            }
            let prev = self.rhai_bindings.insert(entity, key.clone());
            if prev.as_deref() != Some(key.as_str()) {
                self.started_rhai.remove(&entity);
            }
        }
    }

    /// Loads any referenced `WasmScriptRef` modules from disk or mounted `.aetherpak` bundles.
    fn sync_wasm_scripts(&mut self) {
        let wasm_refs = self.sorted_wasm_entities();
        let live_entities: HashSet<Entity> = wasm_refs.iter().map(|(e, _, _)| *e).collect();
        self.started_wasm.retain(|e| live_entities.contains(e));
        self.wasm_loaded_paths.retain(|p| self.wasm.has_module(p));

        for (_, path, _) in wasm_refs {
            if self.wasm_loaded_paths.contains(&path) || self.failed_wasm_scripts.contains(&path) {
                continue;
            }
            if self.wasm.has_module(&path) {
                self.wasm_loaded_paths.insert(path);
                continue;
            }
            match self.assets.read_bytes(&path) {
                Ok(bytes) => match self.wasm.load_bytes(&path, &bytes) {
                    Ok(()) => {
                        self.wasm_loaded_paths.insert(path);
                    }
                    Err(err) => {
                        self.failed_wasm_scripts.insert(path.clone());
                        let msg = format!("failed to compile WASM module '{path}': {err}");
                        self.logs.error("wasm", msg.clone());
                        tracing::warn!(target: "aether_runtime::wasm", "{msg}");
                    }
                },
                Err(err) => {
                    self.failed_wasm_scripts.insert(path.clone());
                    let msg = format!("failed to load WASM module '{path}': {err}");
                    self.logs.error("wasm", msg.clone());
                    tracing::warn!(target: "aether_runtime::wasm", "{msg}");
                }
            }
        }
    }

    fn run_pending_wasm_starts(&mut self) {
        let wasm_entities = self.sorted_wasm_entities();
        for (entity, path, _) in wasm_entities {
            if self.started_wasm.contains(&entity) || !self.wasm.has_module(&path) {
                continue;
            }
            let guid = self.scene.guid_of(entity).unwrap_or_default();
            let mut host = SceneScriptHost::new(
                &mut self.scene,
                &mut self.physics3d,
                &mut self.physics2d,
                &mut self.signals,
                &self.input,
                &self.logs,
                entity,
                guid,
                self.time.fixed_dt,
                self.time.elapsed_secs as f32,
            );
            if let Err(err) = self.wasm.run_on_start(guid.0, &path, &mut host) {
                self.logs
                    .error("wasm", format!("on_start failed for '{path}': {err}"));
            }
            self.started_wasm.insert(entity);
        }
    }

    /// Loads any enabled `NativePluginRef` shared libraries referenced by scene entities.
    fn sync_native_plugins(&mut self) {
        let plugin_entities = self.sorted_native_plugin_entities();
        let mut paths: Vec<String> = Vec::new();
        for entity in plugin_entities {
            if let Ok(np) = self.scene.world.get::<&NativePluginRef>(entity) {
                if np.enabled && !np.library_path.trim().is_empty() {
                    paths.push(np.library_path.clone());
                }
            }
        }
        paths.sort();
        paths.dedup();

        for lib_path in paths {
            let resolved = {
                let p = Path::new(&lib_path);
                if p.is_absolute() {
                    p.to_path_buf()
                } else {
                    let under_assets = self.assets.root().join(p);
                    if under_assets.exists() {
                        under_assets
                    } else {
                        p.to_path_buf()
                    }
                }
            };
            if self.plugin_loaded_paths.contains(&resolved)
                || self.failed_plugin_paths.contains(&resolved)
            {
                continue;
            }
            match self.plugins.load_plugin(&resolved) {
                Ok(_) => {
                    self.plugin_loaded_paths.insert(resolved);
                }
                Err(err) => {
                    self.failed_plugin_paths.insert(resolved);
                    let msg = format!("failed to load native plugin '{lib_path}': {err}");
                    self.logs.error("plugin", msg.clone());
                    tracing::warn!(target: "aether_runtime::plugin", "{msg}");
                }
            }
        }
    }

    /// Ensures all active entities with `MaterialData::shader_graph` have their `.matgraph.ron`
    /// asset loaded and cached for registration into [`ViewportRenderer`].
    fn sync_material_graphs(&mut self) {
        let mut graph_paths: Vec<String> = self
            .scene
            .world
            .query::<(Entity, &MeshRenderer, Option<&Active>)>()
            .iter()
            .filter_map(|(_, mr, active)| {
                if active.is_some_and(|a| !a.0) || !mr.visible {
                    return None;
                }
                mr.material
                    .shader_graph
                    .as_deref()
                    .filter(|p| !p.trim().is_empty())
                    .map(str::to_string)
            })
            .collect();
        graph_paths.sort();
        graph_paths.dedup();

        for key in graph_paths {
            if self.loaded_material_graphs.contains_key(&key)
                || self.failed_material_graphs.contains(&key)
            {
                continue;
            }
            match self
                .assets
                .read_to_string(&key)
                .map_err(|e| e.to_string())
                .and_then(|text| MaterialGraph::from_ron_string(&text).map_err(|e| e.to_string()))
            {
                Ok(graph) => {
                    self.loaded_material_graphs.insert(key, graph);
                }
                Err(err) => {
                    self.failed_material_graphs.insert(key.clone());
                    let msg = format!("failed to load material graph '{key}': {err}");
                    self.logs.warn("material", msg.clone());
                    tracing::warn!(target: "aether_runtime::material", "{msg}");
                }
            }
        }
    }

    /// Ensures all active entities with `ParticleEmitterComponent::asset_path` have their
    /// `.fx.ron` asset loaded and cached for registration into [`ViewportRenderer`].
    fn sync_fx_systems(&mut self) {
        let mut fx_paths: Vec<String> = self
            .scene
            .world
            .query::<(Entity, &ParticleEmitterComponent, Option<&Active>)>()
            .iter()
            .filter_map(|(_, emitter, active)| {
                if active.is_some_and(|a| !a.0) || emitter.asset_path.trim().is_empty() {
                    return None;
                }
                Some(emitter.asset_path.clone())
            })
            .collect();
        fx_paths.sort();
        fx_paths.dedup();

        for key in fx_paths {
            if self.loaded_fx_systems.contains_key(&key) || self.failed_fx_systems.contains(&key) {
                continue;
            }
            match self
                .assets
                .read_to_string(&key)
                .map_err(|e| e.to_string())
                .and_then(|text| FxSystemAsset::from_ron_string(&text).map_err(|e| e.to_string()))
            {
                Ok(asset) => {
                    self.loaded_fx_systems.insert(key, asset);
                }
                Err(err) => {
                    self.failed_fx_systems.insert(key.clone());
                    let msg = format!("failed to load FX system '{key}': {err}");
                    self.logs.warn("fx", msg.clone());
                    tracing::warn!(target: "aether_runtime::fx", "{msg}");
                }
            }
        }
    }

    /// Advances active `SkinnedMesh` entities via `AnimStateMachine` or direct clip sampling
    /// and writes evaluated skinning matrices onto `SkinnedMesh::bone_matrices`.
    fn step_skinned_meshes(&mut self, dt: f32) {
        struct SkinnedEntry {
            entity: Entity,
            skeleton_asset: String,
            animator_asset: Option<String>,
            active_clip: Option<String>,
            speed: f32,
            playing: bool,
            blend_param: f32,
        }

        let mut entries: Vec<SkinnedEntry> = self
            .scene
            .world
            .query::<(Entity, &SkinnedMesh, Option<&Active>)>()
            .iter()
            .filter_map(|(entity, sm, active)| {
                if active.is_some_and(|a| !a.0) || sm.skeleton_asset.trim().is_empty() {
                    return None;
                }
                Some(SkinnedEntry {
                    entity,
                    skeleton_asset: sm.skeleton_asset.clone(),
                    animator_asset: sm.animator_asset.clone(),
                    active_clip: sm.active_clip.clone(),
                    speed: sm.speed,
                    playing: sm.playing,
                    blend_param: sm.blend_param,
                })
            })
            .collect();
        entries.sort_by_key(|e| e.entity.to_bits());

        let live_entities: HashSet<Entity> = entries.iter().map(|e| e.entity).collect();
        self.anim_machines.retain(|e, _| live_entities.contains(e));
        self.anim_times.retain(|e, _| live_entities.contains(e));

        for SkinnedEntry {
            entity,
            skeleton_asset,
            animator_asset,
            active_clip,
            speed,
            playing,
            blend_param,
        } in entries
        {
            let rigged = match self.assets.load_rigged_model(&skeleton_asset) {
                Ok(model) => model,
                Err(err) => {
                    if self.failed_anim_assets.insert(skeleton_asset.clone()) {
                        let msg = format!("failed to load rigged model '{skeleton_asset}': {err}");
                        self.logs.warn("animation", msg.clone());
                        tracing::warn!(target: "aether_runtime::animation", "{msg}");
                    }
                    continue;
                }
            };

            let clips_map: HashMap<String, AnimationClip> = rigged
                .clips
                .iter()
                .map(|c| (c.name.clone(), c.clone()))
                .collect();

            let scaled_dt = if playing && speed.is_finite() {
                (dt * speed).max(0.0)
            } else {
                0.0
            };

            let mut used_state_machine = false;
            let mut local_poses = None;

            if let Some(anim_path) = animator_asset.as_deref().filter(|p| !p.trim().is_empty()) {
                let needs_load = self
                    .anim_machines
                    .get(&entity)
                    .is_none_or(|(bound_path, _)| bound_path != anim_path);
                if needs_load && !self.failed_anim_assets.contains(anim_path) {
                    match self
                        .assets
                        .read_to_string(anim_path)
                        .map_err(|e| e.to_string())
                        .and_then(|text| {
                            AnimStateMachine::from_ron_string(&text).map_err(|e| e.to_string())
                        })
                    {
                        Ok(sm) => {
                            self.anim_machines
                                .insert(entity, (anim_path.to_string(), sm));
                        }
                        Err(err) => {
                            self.failed_anim_assets.insert(anim_path.to_string());
                            let msg = format!("failed to load animator '{anim_path}': {err}");
                            self.logs.warn("animation", msg.clone());
                            tracing::warn!(target: "aether_runtime::animation", "{msg}");
                        }
                    }
                }

                if let Some((_, sm)) = self.anim_machines.get_mut(&entity) {
                    sm.set_float("speed", blend_param);
                    if let Some(clip_name) = active_clip.as_deref() {
                        if clip_name.eq_ignore_ascii_case("wave") {
                            sm.set_bool("wave", true);
                        } else if clip_name.eq_ignore_ascii_case("idle")
                            || clip_name.eq_ignore_ascii_case("walk")
                            || clip_name.eq_ignore_ascii_case("locomotion")
                        {
                            sm.set_bool("wave", false);
                        }
                    } else {
                        sm.set_bool("wave", false);
                    }
                    local_poses = Some(sm.step(scaled_dt, &clips_map, &rigged.skeleton));
                    used_state_machine = true;
                }
            }

            if !used_state_machine {
                self.anim_machines.remove(&entity);
                let time = self.anim_times.entry(entity).or_insert(0.0);
                *time += scaled_dt;
                let selected_clip = active_clip
                    .as_deref()
                    .and_then(|name| clips_map.get(name))
                    .or_else(|| rigged.clips.first());
                local_poses = Some(match selected_clip {
                    Some(clip) => clip.sample_poses(*time, &rigged.skeleton),
                    None => rigged.skeleton.rest_poses(),
                });
            }

            if let Some(poses) = local_poses {
                let skin_mats = rigged.skeleton.compute_skin_matrices(&poses);
                if let Ok(mut sm_comp) = self.scene.world.get::<&mut SkinnedMesh>(entity) {
                    sm_comp.bone_matrices = skin_mats;
                }
            }
        }
    }

    /// Loads and steps active `SequencePlayerRef` timeline assets, applying evaluated tracks to
    /// matching `EntityGuid` entities and emitting `EventSignal` keyframes onto [`SignalBus`].
    fn step_sequences(&mut self, dt: f32) {
        let mut refs: Vec<(Entity, String, bool, bool, f32)> = self
            .scene
            .world
            .query::<(Entity, &SequencePlayerRef, Option<&Active>)>()
            .iter()
            .filter_map(|(entity, sr, active)| {
                if active.is_some_and(|a| !a.0) || sr.path.trim().is_empty() {
                    return None;
                }
                Some((entity, sr.path.clone(), sr.playing, sr.looping, sr.time))
            })
            .collect();
        refs.sort_by_key(|r| r.0.to_bits());

        let live_entities: HashSet<Entity> = refs.iter().map(|r| r.0).collect();
        self.sequence_players
            .retain(|e, _| live_entities.contains(e));

        for (entity, path, playing, looping, ref_time) in refs {
            if !self.sequences.contains_key(&path) && !self.failed_sequences.contains(&path) {
                match self
                    .assets
                    .read_to_string(&path)
                    .map_err(|e| e.to_string())
                    .and_then(|text| {
                        SequenceAsset::from_ron_string(&text).map_err(|e| e.to_string())
                    })
                {
                    Ok(asset) => {
                        self.sequences.insert(path.clone(), asset);
                    }
                    Err(err) => {
                        self.failed_sequences.insert(path.clone());
                        let msg = format!("failed to load sequence '{path}': {err}");
                        self.logs.warn("sequencer", msg.clone());
                        tracing::warn!(target: "aether_runtime::sequencer", "{msg}");
                        continue;
                    }
                }
            }

            let Some(seq) = self.sequences.get(&path) else {
                continue;
            };

            let needs_init = self
                .sequence_players
                .get(&entity)
                .is_none_or(|(bound_path, _)| bound_path != &path);
            if needs_init {
                let mut player = SequencePlayer::new();
                player.playing = playing;
                player.seek(ref_time, seq);
                self.sequence_players.insert(entity, (path.clone(), player));
            }

            let Some((_, player)) = self.sequence_players.get_mut(&entity) else {
                continue;
            };

            let was_playing = playing;
            player.playing = playing;
            if (player.current_time - ref_time).abs() > 1e-3 {
                player.seek(ref_time, seq);
            }

            let (prev_t, curr_t) = step_sequence_player(player, dt, seq, looping);
            let next_playing = player.playing;

            if let Ok(mut sr) = self.scene.world.get::<&mut SequencePlayerRef>(entity) {
                sr.time = curr_t;
                sr.playing = next_playing;
            }

            if was_playing && dt > 0.0 {
                let events = if seq.looping == looping || curr_t >= prev_t {
                    seq.collect_events(prev_t, curr_t)
                } else {
                    let mut patched = seq.clone();
                    patched.looping = looping;
                    patched.collect_events(prev_t, curr_t)
                };
                for (target_guid, signal_name) in events {
                    self.signals
                        .emit(signal_name, Some(target_guid), SignalPayload::None);
                }
            }

            if was_playing || dt == 0.0 {
                let samples = if seq.looping == looping {
                    seq.evaluate_at(curr_t)
                } else {
                    let mut patched = seq.clone();
                    patched.looping = looping;
                    patched.evaluate_at(curr_t)
                };
                for sample in samples {
                    if let Some(target_entity) = self.scene.entity_by_guid(sample.target_guid) {
                        apply_sequence_sample(
                            &mut self.scene,
                            target_entity,
                            sample.property,
                            &sample.value,
                        );
                    }
                }
            }
        }
    }

    /// Loads terrain, spline roads, voxel cave arch, procedural foliage, World Partition grid,
    /// NavMesh overlay, and retained UI HUD document declared in the active scene.
    fn sync_world_assets(&mut self) {
        self.world_synced = true;

        // 1. Load optional TerrainComponent + carve active SplineComponent roads.
        let mut terrain_entries: Vec<(Entity, TerrainComponent)> = self
            .scene
            .world
            .query::<(Entity, &TerrainComponent, Option<&Active>)>()
            .iter()
            .filter_map(|(e, tc, active)| {
                if active.is_some_and(|a| !a.0) {
                    None
                } else {
                    Some((e, tc.clone()))
                }
            })
            .collect();
        terrain_entries.sort_by_key(|(e, _)| e.to_bits());

        let mut loaded_terrain: Option<(TerrainAsset, TerrainComponent)> = None;
        if let Some((_, tc)) = terrain_entries.into_iter().next() {
            let asset_res = if tc.asset_path.trim().is_empty() {
                Ok(TerrainAsset::preset_highland_valley())
            } else {
                self.assets
                    .read_to_string(&tc.asset_path)
                    .map_err(|e| format!("{}: {e}", tc.asset_path))
                    .and_then(|text| {
                        ron::from_str::<TerrainAsset>(&text)
                            .map_err(|e| format!("{}: {e}", tc.asset_path))
                    })
            };
            match asset_res {
                Ok(t) => {
                    self.terrain_asset_path = (!tc.asset_path.trim().is_empty()).then(|| tc.asset_path.clone());
                    self.foliage_seed = tc.foliage_seed;
                    loaded_terrain = Some((t, tc));
                }
                Err(msg) => {
                    self.logs.warn("terrain", format!("failed to load terrain: {msg}"));
                    tracing::warn!(target: "aether_runtime::terrain", "{msg}");
                }
            }
        }

        // Gather active splines sorted deterministically.
        let mut spline_entries: Vec<(Entity, SplineComponent)> = self
            .scene
            .world
            .query::<(Entity, &SplineComponent, Option<&Active>)>()
            .iter()
            .filter_map(|(e, sc, active)| {
                if active.is_some_and(|a| !a.0) || sc.points.len() < 2 {
                    None
                } else {
                    Some((e, sc.clone()))
                }
            })
            .collect();
        spline_entries.sort_by_key(|(e, _)| e.to_bits());

        let mut built_splines = Vec::with_capacity(spline_entries.len());
        let mut primary_ribbon: Option<MeshData> = None;

        if let Some((mut terrain, tc)) = loaded_terrain {
            for (_, sc) in spline_entries {
                let kind = match sc.kind.to_ascii_lowercase().as_str() {
                    "river" => SplineKind::River,
                    "fence" => SplineKind::Fence,
                    "path" => SplineKind::Path,
                    _ => SplineKind::Road,
                };
                let mut spline = Spline3D {
                    name: sc.name,
                    kind,
                    closed: sc.closed,
                    points: sc
                        .points
                        .into_iter()
                        .map(|p| SplineControlPoint {
                            position: Vec3::from_array(p),
                            width: sc.width.max(0.5),
                            roll: 0.0,
                        })
                        .collect(),
                };
                if sc.conform_to_terrain {
                    spline.conform_to_terrain(&terrain, 0.0);
                }
                if matches!(kind, SplineKind::Road | SplineKind::Path) {
                    spline.carve_into_terrain(&mut terrain, 2.8, 1);
                }
                if tc.show_splines && primary_ribbon.is_none() {
                    let mut ribbon_spline = spline.clone();
                    ribbon_spline.conform_to_terrain(&terrain, 0.02);
                    primary_ribbon = Some(ribbon_spline.build_spline_ribbon_mesh(
                        8,
                        0.08,
                        [0.62, 0.51, 0.39, 1.0],
                    ));
                }
                built_splines.push(spline);
            }

            let t_mesh = build_terrain_mesh(&terrain);
            self.terrain_mesh = Some(t_mesh);
            self.spline_road_mesh = primary_ribbon;
            self.terrain_splines = built_splines;
            self.terrain = Some(terrain);
        } else {
            self.terrain_mesh = None;
            self.spline_road_mesh = None;
            self.terrain_splines.clear();
            self.terrain = None;
        }

        // 2. Build Surface Nets voxel cave mesh and collect foliage exclusion zones.
        let mut foliage_exclusions: Vec<(Vec2, f32)> = Vec::new();
        let mut voxel_entries: Vec<(Entity, VoxelTerrainComponent, Vec3)> = self
            .scene
            .world
            .query::<(Entity, &VoxelTerrainComponent, &GlobalTransform, Option<&Active>)>()
            .iter()
            .filter_map(|(e, vt, gt, active)| {
                if active.is_some_and(|a| !a.0) || !vt.visible {
                    None
                } else {
                    Some((e, vt.clone(), gt.0.w_axis.truncate()))
                }
            })
            .collect();
        voxel_entries.sort_by_key(|(e, _, _)| e.to_bits());

        if let Some((_, _vt, _pos)) = voxel_entries.first() {
            let volume = VoxelVolume::preset_stone_arch_cave();
            self.voxel_cave_mesh = Some(extract_surface_nets_mesh(&volume, 0.0));
            for (_, _, pos) in &voxel_entries {
                foliage_exclusions.push((Vec2::new(pos.x, pos.z), 8.2));
            }
        } else {
            self.voxel_cave_mesh = None;
        }

        // Keep campfire / FX clearings open when scattering trees.
        for (_, _emitter, gt, active) in self
            .scene
            .world
            .query::<(Entity, &ParticleEmitterComponent, &GlobalTransform, Option<&Active>)>()
            .iter()
        {
            if active.is_none_or(|a| a.0) {
                let p = gt.0.w_axis.truncate();
                foliage_exclusions.push((Vec2::new(p.x, p.z), 4.2));
            }
        }

        // 3. Scatter procedural foliage grouped by FoliageKind.
        self.foliage_batches.clear();
        self.foliage_instance_count = 0;
        if let Some(terrain) = &self.terrain {
            let tc_opt = self
                .scene
                .world
                .query::<(&TerrainComponent, Option<&Active>)>()
                .iter()
                .find(|(_, active)| active.is_none_or(|a| a.0))
                .map(|(tc, _)| tc.clone());
            if let Some(tc) = tc_opt {
                if tc.enable_foliage && tc.foliage_density > 0.0 {
                    let mut scattered = scatter_foliage(
                        terrain,
                        &self.foliage_palette,
                        &self.terrain_splines,
                        tc.foliage_density,
                        tc.foliage_seed,
                    );
                    if !foliage_exclusions.is_empty() {
                        scattered.retain(|inst| {
                            let xz = Vec2::new(inst.position.x, inst.position.z);
                            foliage_exclusions
                                .iter()
                                .all(|&(center, radius)| xz.distance(center) >= radius)
                        });
                    }
                    let mut by_kind: HashMap<FoliageKind, Vec<GpuFoliageInstance>> = HashMap::new();
                    for inst in &scattered {
                        if let Some(sp) = self.foliage_palette.get(inst.species_index as usize) {
                            by_kind.entry(sp.kind).or_default().push(inst.to_gpu());
                        }
                    }
                    self.foliage_instance_count = scattered.len();
                    for kind in FoliageKind::ALL {
                        if let Some(instances) = by_kind.remove(&kind) {
                            if !instances.is_empty() {
                                self.foliage_batches.push((kind, instances));
                            }
                        }
                    }
                }
            }
        }
        self.dynamic_meshes_dirty = true;
        self.foliage_batches_dirty = true;

        // 4. Configure async World Partition streaming if declared.
        let wp_opt = self
            .scene
            .world
            .query::<(Entity, &WorldPartitionComponent, Option<&Active>)>()
            .iter()
            .filter(|(_, wp, active)| wp.enabled && active.is_none_or(|a| a.0))
            .min_by_key(|(e, _, _)| e.to_bits())
            .map(|(_, wp, _)| *wp);
        if let Some(wp) = wp_opt {
            self.world_partition = Some(WorldPartitionGrid::new(WorldPartitionConfig {
                cell_size: wp.cell_size,
                load_radius: wp.load_radius,
                unload_radius: wp.unload_radius,
                max_concurrent_loads: 4,
            }));
            self.world_partition_enabled = true;
        } else {
            self.world_partition = None;
            self.world_partition_enabled = false;
            self.world_partition_stats = WorldPartitionStats::default();
        }

        // 5. Load prebaked NavMesh or bake fallback from the loaded terrain mesh.
        let has_nav_agents = self
            .scene
            .world
            .query::<(&NavAgentComponent, Option<&Active>)>()
            .iter()
            .any(|(na, active)| na.active && active.is_none_or(|a| a.0));
        if self.terrain.is_some() || has_nav_agents {
            let mut nav_loaded: Option<NavMesh> = None;
            let mut candidates: Vec<String> = Vec::new();
            if let Some(ref terrain_rel) = self.terrain_asset_path {
                let file_name = Path::new(terrain_rel)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("");
                if let Some(stem) = file_name.strip_suffix(".terrain.ron") {
                    candidates.push(format!("navmesh/{stem}.navmesh.ron"));
                }
            }
            candidates.push("navmesh/highland_valley.navmesh.ron".to_string());

            for cand in candidates {
                if self.assets.has_asset(&cand) {
                    match self
                        .assets
                        .read_to_string(&cand)
                        .map_err(|e| e.to_string())
                        .and_then(|text| ron::from_str::<NavMesh>(&text).map_err(|e| e.to_string()))
                    {
                        Ok(nav) => {
                            nav_loaded = Some(nav);
                            break;
                        }
                        Err(err) => {
                            let msg = format!("failed to load navmesh '{cand}': {err}");
                            self.logs.warn("ai", msg.clone());
                            tracing::warn!(target: "aether_runtime::ai", "{msg}");
                        }
                    }
                }
            }

            if nav_loaded.is_none() {
                if let Some(ref tm) = self.terrain_mesh {
                    let tris = showcase::mesh_triangles(tm);
                    nav_loaded = Some(bake_navmesh(&tris, &NavBuildConfig::default()));
                }
            }

            if let Some(nav) = nav_loaded {
                self.navmesh_debug_mesh = Some(nav.build_navmesh_debug_mesh(0.25));
                self.navmesh = Some(nav);
            } else {
                self.navmesh_debug_mesh = None;
                self.navmesh = None;
            }
            self.navmesh_overlay_dirty = true;
        }

        // 6. Load active Retained UI Canvas HUD document.
        let mut ui_entries: Vec<(i32, u64, String)> = self
            .scene
            .world
            .query::<(Entity, &UiCanvasComponent, Option<&Active>)>()
            .iter()
            .filter_map(|(e, ui, active)| {
                if !ui.enabled || ui.asset_path.trim().is_empty() || active.is_some_and(|a| !a.0) {
                    None
                } else {
                    Some((ui.sort_order, e.to_bits().get(), ui.asset_path.clone()))
                }
            })
            .collect();
        ui_entries.sort();
        if let Some((_, _, path)) = ui_entries.into_iter().next() {
            if self.ui_document.is_some() && self.ui_doc_path.as_deref() == Some(path.as_str()) {
                // Keep pre-populated in-memory HUD (e.g. StarterTemplate) without disk lookup.
            } else {
                match self
                    .assets
                    .read_to_string(&path)
                    .map_err(|e| e.to_string())
                    .and_then(|text| UiDocument::from_ron_string(&text).map_err(|e| e.to_string()))
                {
                    Ok(doc) => {
                        self.ui_document = Some(doc);
                        self.ui_doc_path = Some(path);
                    }
                    Err(err) => {
                        self.ui_document = None;
                        self.ui_doc_path = None;
                        let msg = format!("failed to load UI document '{path}': {err}");
                        self.logs.warn("ui", msg.clone());
                        tracing::warn!(target: "aether_runtime::ui", "{msg}");
                    }
                }
            }
        } else {
            self.ui_document = None;
            self.ui_doc_path = None;
        }
    }

    /// Steps async World Partition cell streaming around the active camera position.
    fn step_world_partition(&mut self) {
        if !self.world_partition_enabled {
            return;
        }
        let cam_pos = self.active_camera().position;
        let (Some(grid), Some(terrain)) = (self.world_partition.as_mut(), self.terrain.as_ref())
        else {
            return;
        };
        let _completed = grid.update_streaming(
            &[cam_pos],
            terrain,
            &self.foliage_palette,
            &self.terrain_splines,
            self.foliage_seed,
        );
        self.world_partition_stats = grid.stats();
    }

    /// Registers newly discovered `NavAgentComponent` entities with `CrowdManager`, BT, and FSM.
    fn sync_ai_agents(&mut self) {
        struct AgentEntry {
            entity: Entity,
            nav: NavAgentComponent,
            pos: Vec3,
            bt_path: Option<String>,
            fsm_path: Option<String>,
        }
        let mut agent_entries: Vec<AgentEntry> = self
            .scene
            .world
            .query::<(
                Entity,
                &NavAgentComponent,
                &Transform,
                Option<&BehaviorTreeRef>,
                Option<&FsmRef>,
                Option<&Active>,
            )>()
            .iter()
            .filter_map(|(e, na, tf, bt_ref, fsm_ref, active)| {
                if !na.active || active.is_some_and(|a| !a.0) {
                    return None;
                }
                let bt_path = bt_ref
                    .filter(|b| b.enabled && !b.path.trim().is_empty())
                    .map(|b| b.path.clone());
                let fsm_path = fsm_ref
                    .filter(|f| f.enabled && !f.path.trim().is_empty())
                    .map(|f| f.path.clone());
                Some(AgentEntry {
                    entity: e,
                    nav: *na,
                    pos: tf.position,
                    bt_path,
                    fsm_path,
                })
            })
            .collect();
        agent_entries.sort_by_key(|a| a.entity.to_bits());

        for AgentEntry {
            entity,
            nav: na,
            mut pos,
            bt_path,
            fsm_path,
        } in agent_entries
        {
            if self.ai_agents.contains_key(&entity) {
                continue;
            }
            if let Some(ref terrain) = self.terrain {
                pos.y = terrain.sample_height(pos.x, pos.z);
            }

            if let Some(ref path) = bt_path {
                if !self.behavior_trees.contains_key(path) && !self.failed_behavior_trees.contains(path)
                {
                    match self
                        .assets
                        .read_to_string(path)
                        .map_err(|e| e.to_string())
                        .and_then(|text| {
                            ron::from_str::<BehaviorTreeAsset>(&text).map_err(|e| e.to_string())
                        })
                    {
                        Ok(asset) => {
                            self.behavior_trees.insert(path.clone(), asset);
                        }
                        Err(err) => {
                            self.failed_behavior_trees.insert(path.clone());
                            let msg = format!("failed to load behavior tree '{path}': {err}");
                            self.logs.warn("ai", msg.clone());
                            tracing::warn!(target: "aether_runtime::ai", "{msg}");
                        }
                    }
                }
            }

            if let Some(ref path) = fsm_path {
                if !self.fsms.contains_key(path) && !self.failed_fsms.contains(path) {
                    match self
                        .assets
                        .read_to_string(path)
                        .map_err(|e| e.to_string())
                        .and_then(|text| ron::from_str::<FsmAsset>(&text).map_err(|e| e.to_string()))
                    {
                        Ok(asset) => {
                            self.fsms.insert(path.clone(), asset);
                        }
                        Err(err) => {
                            self.failed_fsms.insert(path.clone());
                            let msg = format!("failed to load FSM '{path}': {err}");
                            self.logs.warn("ai", msg.clone());
                            tracing::warn!(target: "aether_runtime::ai", "{msg}");
                        }
                    }
                }
            }

            let crowd_id = self
                .crowd
                .add_agent(pos, na.radius, na.max_speed, na.acceleration);
            let waypoints =
                build_patrol_waypoints(pos, self.terrain.as_ref(), self.terrain_splines.first());

            let mut blackboard = Blackboard::new();
            blackboard.set("alerted", BbValue::Bool(false));
            blackboard.set("heard_noise", BbValue::Bool(false));
            blackboard.set("patrol_active", BbValue::Bool(true));
            blackboard.set("target_pos", BbValue::Vec3(waypoints[0]));
            blackboard.set("patrol_points", BbValue::Waypoints(waypoints));

            let bt_instance = bt_path
                .as_deref()
                .filter(|p| self.behavior_trees.contains_key(*p))
                .map(|_| BtInstance::new());
            let (fsm_instance, last_fsm_state_name) = fsm_path
                .as_deref()
                .and_then(|p| self.fsms.get(p))
                .map(|fsm| {
                    let inst = FsmInstance::new(fsm);
                    let name = fsm
                        .state(inst.current_state)
                        .map(|s| s.name.to_ascii_uppercase())
                        .unwrap_or_else(|| "IDLE".to_string());
                    (Some(inst), name)
                })
                .unwrap_or((None, "IDLE".to_string()));

            if let Some(target) = na.target.map(Vec3::from_array) {
                blackboard.set("target_pos", BbValue::Vec3(target));
            }

            self.ai_agents.insert(
                entity,
                AiAgentState {
                    crowd_id,
                    bt_path,
                    bt_instance,
                    fsm_path,
                    fsm_instance,
                    blackboard,
                    last_target: None,
                    last_fsm_state_name,
                },
            );
        }
    }

    /// Ticks FSMs, Behavior Trees, and RVO crowd steering, writing grounded agent poses back to ECS.
    fn step_ai(&mut self, dt: f32) {
        if self.ai_agents.is_empty() {
            return;
        }
        let Some(navmesh) = self.navmesh.clone() else {
            return;
        };

        let mut entities: Vec<Entity> = self.ai_agents.keys().copied().collect();
        entities.sort_by_key(|e| e.to_bits());

        for entity in entities {
            let Some(mut state) = self.ai_agents.remove(&entity) else {
                continue;
            };
            let agent_pos = self
                .crowd
                .agent(state.crowd_id)
                .map(|a| a.position)
                .or_else(|| self.scene.world.get::<&Transform>(entity).ok().map(|t| t.position))
                .unwrap_or(Vec3::ZERO);

            let mut anim_override: Option<String> = None;

            if let (Some(path), Some(fsm_inst)) =
                (state.fsm_path.as_deref(), state.fsm_instance.as_mut())
            {
                if let Some(fsm) = self.fsms.get(path) {
                    if let Some((_prev, next)) = tick_fsm(fsm, fsm_inst, &state.blackboard, dt) {
                        if let Some(st) = fsm.state(next) {
                            state.last_fsm_state_name = st.name.to_ascii_uppercase();
                            if let Some(ref sig) = st.on_enter_signal {
                                let sender = self.scene.guid_of(entity);
                                self.signals.emit(sig.clone(), sender, SignalPayload::None);
                            }
                            if let Some(ref anim) = st.on_enter_anim {
                                anim_override = Some(anim.clone());
                            }
                        }
                    }
                }
            }

            let mut move_target: Option<Vec3> = None;
            if let (Some(path), Some(bt_inst)) =
                (state.bt_path.as_deref(), state.bt_instance.as_mut())
            {
                if let Some(bt) = self.behavior_trees.get(path) {
                    let (_status, cmds) =
                        tick_behavior_tree(bt, bt_inst, &mut state.blackboard, dt, agent_pos);
                    for cmd in cmds {
                        match cmd {
                            BtCommand::MoveTo(t) => move_target = Some(t),
                            BtCommand::SetAnim(a) => anim_override = Some(a),
                            BtCommand::EmitSignal(sig) => {
                                let sender = self.scene.guid_of(entity);
                                self.signals.emit(sig, sender, SignalPayload::None);
                            }
                            BtCommand::Log(msg) => {
                                self.logs.info("ai", msg);
                            }
                        }
                    }
                }
            }

            if let Some(target) = move_target {
                let is_moving = self
                    .crowd
                    .agent(state.crowd_id)
                    .is_some_and(|a| a.state == CrowdAgentState::Moving);
                let target_changed = state
                    .last_target
                    .is_none_or(|prev| prev.distance(target) > 0.25);
                if (target_changed || !is_moving)
                    && self
                        .crowd
                        .set_agent_target(state.crowd_id, target, &navmesh)
                {
                    state.last_target = Some(target);
                }
            }

            if let Some(clip_name) = anim_override {
                if let Ok(mut sm) = self.scene.world.get::<&mut SkinnedMesh>(entity) {
                    if sm.active_clip.as_deref() != Some(clip_name.as_str()) {
                        sm.active_clip = Some(clip_name);
                    }
                }
            }

            self.ai_agents.insert(entity, state);
        }

        self.crowd.step(dt, &navmesh);

        // Ground updated positions cleanly onto terrain heightfield and face velocity vector (-Z forward).
        let mut updates: Vec<(Entity, CrowdAgentId, Vec3, Vec3)> = Vec::new();
        for (&entity, state) in &self.ai_agents {
            if let Some(agent) = self.crowd.agent(state.crowd_id) {
                updates.push((entity, state.crowd_id, agent.position, agent.velocity));
            }
        }
        updates.sort_by_key(|(e, _, _, _)| e.to_bits());

        for (entity, crowd_id, mut pos, vel) in updates {
            if let Some(ref terrain) = self.terrain {
                pos.y = terrain.sample_height(pos.x, pos.z);
                if let Some(agent) = self.crowd.agent_mut(crowd_id) {
                    agent.position.y = pos.y;
                }
            }
            if let Ok(mut tf) = self.scene.world.get::<&mut Transform>(entity) {
                tf.position = pos;
                let vel_xz = Vec2::new(vel.x, vel.z);
                if vel_xz.length_squared() > 1e-3 {
                    let yaw = (-vel_xz.x).atan2(-vel_xz.y);
                    let target_rot = Quat::from_rotation_y(yaw);
                    tf.rotation = tf.rotation.slerp(target_rot, (dt * 8.0).clamp(0.0, 1.0));
                }
            }
        }
    }

    /// Refreshes HUD status labels with live WP/AI/Nav counts and uploads the UI draw list.
    fn sync_ui_overlay_into(&mut self, renderer: &mut ViewportRenderer) {
        if !self.show_ui_overlay {
            renderer.set_ui_draw_list(None);
            return;
        }
        let Some(ref mut doc) = self.ui_document else {
            renderer.set_ui_draw_list(None);
            return;
        };

        let wp = self.world_partition_stats;
        let nav_polys = self.navmesh.as_ref().map_or(0, |n| n.polygons.len());
        let primary_state = self
            .ai_agents
            .values()
            .map(|s| s.last_fsm_state_name.as_str())
            .min()
            .unwrap_or("IDLE");

        doc.set_label_text(
            "PartitionStatus",
            format!("CELLS: {} LOADED | {} PENDING", wp.loaded_cells, wp.loading_cells),
        );
        doc.set_label_text(
            "AiStatus",
            format!("AI: {} GUARDS [{}]", self.ai_agents.len(), primary_state),
        );
        doc.set_label_text(
            "NavStatus",
            format!(
                "NAV: {} POLYS | STREAM: {}",
                nav_polys,
                if self.world_partition_enabled {
                    "ON"
                } else {
                    "OFF"
                }
            ),
        );

        let (w, h) = renderer.size();
        let layout = compute_layout(doc, w as f32, h as f32);
        let draw_list = build_ui_draw_list(doc, &layout, &self.ui_interaction);
        renderer.set_ui_draw_list(Some(&draw_list));
    }

    fn load_and_compile_blueprint(
        &self,
        rel_or_abs: &str,
    ) -> std::result::Result<BlueprintProgram, String> {
        let content = self
            .assets
            .read_to_string(rel_or_abs)
            .map_err(|e| format!("I/O error: {e}"))?;
        let graph =
            BlueprintGraph::from_ron_string(&content).map_err(|e| format!("parse error: {e}"))?;
        compile_blueprint(&graph).map_err(|diags| {
            diags
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ")
        })
    }

    fn sorted_blueprint_entities(&self) -> Vec<Entity> {
        let mut entities: Vec<Entity> = self.blueprint_instances.keys().copied().collect();
        entities.sort_by_key(|e| e.to_bits());
        entities
    }

    fn sorted_rhai_entities(&self) -> Vec<Entity> {
        let mut entities: Vec<Entity> = self.rhai_bindings.keys().copied().collect();
        entities.sort_by_key(|e| e.to_bits());
        entities
    }

    fn sorted_wasm_entities(&self) -> Vec<(Entity, String, u64)> {
        let mut entities: Vec<(Entity, String, u64)> = self
            .scene
            .world
            .query::<(Entity, &WasmScriptRef, Option<&Active>)>()
            .iter()
            .filter_map(|(entity, ws, active)| {
                if !ws.enabled || ws.path.trim().is_empty() || active.is_some_and(|a| !a.0) {
                    return None;
                }
                Some((entity, ws.path.clone(), ws.fuel_budget))
            })
            .collect();
        entities.sort_by_key(|(e, _, _)| e.to_bits());
        entities
    }

    fn sorted_native_plugin_entities(&self) -> Vec<Entity> {
        let mut entities: Vec<Entity> = self
            .scene
            .world
            .query::<(Entity, &NativePluginRef, Option<&Active>)>()
            .iter()
            .filter_map(|(entity, np, active)| {
                if !np.enabled || active.is_some_and(|a| !a.0) {
                    return None;
                }
                Some(entity)
            })
            .collect();
        entities.sort_by_key(|e| e.to_bits());
        entities
    }

    fn fire_blueprint_event(&mut self, entity: Entity, event: &BpEvent) {
        let Some((path, mut instance)) = self.blueprint_instances.remove(&entity) else {
            return;
        };
        let Some(program) = self.blueprint_programs.get(&path) else {
            self.blueprint_instances.insert(entity, (path, instance));
            return;
        };
        let guid = self.scene.guid_of(entity).unwrap_or_default();
        let mut host = SceneScriptHost::new(
            &mut self.scene,
            &mut self.physics3d,
            &mut self.physics2d,
            &mut self.signals,
            &self.input,
            &self.logs,
            entity,
            guid,
            self.time.delta_secs.max(self.time.fixed_dt),
            self.time.elapsed_secs as f32,
        );
        if let Err(err) = self
            .blueprint_vm
            .execute_event(program, &mut instance, event, &mut host)
        {
            self.logs
                .error("blueprint", format!("{path} ({event:?}) failed: {err}"));
        }
        self.blueprint_instances.insert(entity, (path, instance));
    }

    fn sync_audio(&mut self, start_clips: bool) {
        // Update listener from first active AudioListenerTag, else primary camera.
        let listener_gt = self
            .scene
            .world
            .query::<(Entity, &GlobalTransform, &AudioListenerTag, Option<&Active>)>()
            .iter()
            .find(|(_, _, _, active)| active.is_none_or(|a| a.0))
            .map(|(_, gt, _, _)| *gt)
            .or_else(|| self.scene.primary_camera().map(|(_, gt, _)| gt));
        if let Some(gt) = listener_gt {
            let (_, rot, pos) = gt.0.to_scale_rotation_translation();
            let clean_rot = if rot.length_squared() > 1e-8 {
                rot.normalize()
            } else {
                Quat::IDENTITY
            };
            self.audio.update_listener(pos, clean_rot);
        }

        if start_clips {
            let to_start: Vec<(Entity, AudioSourceDesc, Vec3)> = self
                .scene
                .world
                .query::<(Entity, &AudioSourceDesc, &GlobalTransform, Option<&Active>)>()
                .iter()
                .filter_map(|(entity, src, gt, active)| {
                    if !src.play_on_start
                        || src.clip.trim().is_empty()
                        || active.is_some_and(|a| !a.0)
                        || self.started_audio.contains(&entity)
                    {
                        return None;
                    }
                    Some((entity, src.clone(), gt.0.w_axis.truncate()))
                })
                .collect();

            for (entity, src, pos) in to_start {
                let path = self.resolve_asset_path(&src.clip);
                let result = if src.spatial {
                    self.audio
                        .play_spatial_file(&path, pos, src.volume, src.looping)
                } else {
                    self.audio
                        .play_file(&path, AudioBus::Sfx, src.volume, src.looping)
                };
                match result {
                    Ok(id) => {
                        self.started_audio.insert(entity);
                        if src.spatial {
                            self.active_audio_emitters.insert(entity, id);
                        }
                    }
                    Err(err) => {
                        self.logs
                            .warn("audio", format!("failed to play {}: {err}", src.clip));
                    }
                }
            }
        }

        let emitter_updates: Vec<(SoundInstanceId, Vec3)> = self
            .active_audio_emitters
            .iter()
            .filter_map(|(&entity, &sound_id)| {
                self.scene
                    .world
                    .get::<&GlobalTransform>(entity)
                    .ok()
                    .map(|gt| (sound_id, gt.0.w_axis.truncate()))
            })
            .collect();
        for (sound_id, pos) in emitter_updates {
            self.audio.update_emitter(sound_id, pos);
        }
    }

    /// Resolves the active [`ViewportCamera`] from the highest-priority active `VirtualCamera`
    /// evaluated by [`VirtualCameraBrain`], falling back to the scene's primary camera or a
    /// sensible default perspective/orthographic camera.
    pub fn active_camera(&self) -> ViewportCamera {
        if let Some(pose) = self.active_vcam_pose {
            return ViewportCamera {
                position: pose.position,
                rotation: if pose.rotation.length_squared() > 1e-8 {
                    pose.rotation.normalize()
                } else {
                    Quat::IDENTITY
                },
                fov_y_deg: pose.fov_y_deg.clamp(1.0, 170.0),
                near: pose.near.max(0.001),
                far: pose.far.max(pose.near.max(0.001) + 0.01),
                ortho: false,
                ortho_size: 10.0,
            };
        }
        if let Some((_, gt, cam)) = self.scene.primary_camera() {
            ViewportCamera::from_transform_and_component(&gt, &cam)
        } else if self.mode_2d {
            ViewportCamera {
                position: Vec3::new(0.0, 0.0, 10.0),
                rotation: Quat::IDENTITY,
                fov_y_deg: 60.0,
                near: 0.1,
                far: 100.0,
                ortho: true,
                ortho_size: 10.0,
            }
        } else {
            ViewportCamera::from_look_at(
                Vec3::new(0.0, 5.2, 12.0),
                Vec3::new(0.0, 1.5, 0.0),
                Vec3::Y,
                46.0,
            )
        }
    }

    /// Builds [`RenderOptions`] matching the active scene mode (2D vs 3D), M3 render features,
    /// resolved `PostProcessVolume` settings, and CLI path/shading selections.
    pub fn render_options(&self) -> RenderOptions {
        let clear_color = if self.mode_2d {
            self.scene
                .primary_camera()
                .map(|(_, _, cam)| cam.clear_color)
                .or(Some([0.08, 0.10, 0.16, 1.0]))
        } else {
            None
        };
        let cam_pos = self.active_camera().position;
        let post = resolve_post_process(&self.scene, cam_pos);
        let dt = if self.time.delta_secs.is_finite() && self.time.delta_secs > 0.0 {
            self.time.delta_secs
        } else {
            self.time.fixed_dt
        };
        RenderOptions {
            show_grid: self.show_grid && !self.mode_2d,
            shading_mode: self.shading_mode,
            selected_entity: None,
            mode_2d: self.mode_2d,
            clear_color,
            enable_csm: true,
            enable_ibl: true,
            enable_ssao: true,
            enable_bloom: true,
            bloom_intensity: post.bloom_intensity,
            ssao_strength: post.ssao_strength,
            elapsed_time: self.time.elapsed_secs as f32,
            debug_cascades: false,
            render_path: self.render_path,
            enable_gi: true,
            gi_intensity: post.ssgi_intensity,
            enable_volumetric_fog: post.fog_enabled,
            enable_particles: true,
            enable_gpu_culling: true,
            post_process: post,
            delta_time: dt,
            show_navmesh: self.show_navmesh && !self.mode_2d,
            show_ui_overlay: self.show_ui_overlay,
        }
    }

    /// Renders the current scene state into `renderer`, registering any loaded `.matgraph.ron`
    /// shader graphs, `.fx.ron` particle systems, dynamic world meshes, foliage, NavMesh overlay,
    /// and retained UI HUD draw list before drawing.
    pub fn render_into(&mut self, renderer: &mut ViewportRenderer) -> RenderStats {
        if !self.world_synced {
            self.sync_world_assets();
        }

        if self.dynamic_meshes_dirty {
            match &self.terrain_mesh {
                Some(mesh) => renderer.register_dynamic_mesh("dynamic://terrain", mesh),
                None => renderer.remove_dynamic_mesh("dynamic://terrain"),
            }
            match &self.voxel_cave_mesh {
                Some(mesh) => renderer.register_dynamic_mesh("dynamic://voxel_cave", mesh),
                None => renderer.remove_dynamic_mesh("dynamic://voxel_cave"),
            }
            match &self.spline_road_mesh {
                Some(mesh) => renderer.register_dynamic_mesh("dynamic://spline_road", mesh),
                None => renderer.remove_dynamic_mesh("dynamic://spline_road"),
            }
            self.dynamic_meshes_dirty = false;
        }

        if self.foliage_batches_dirty {
            renderer.set_foliage_batches(&self.foliage_batches);
            self.foliage_batches_dirty = false;
        }

        if self.navmesh_overlay_dirty {
            renderer.set_navmesh_overlay(self.navmesh_debug_mesh.as_ref());
            self.navmesh_overlay_dirty = false;
        }

        self.sync_ui_overlay_into(renderer);

        self.sync_material_graphs();
        let mut graph_keys: Vec<String> = self.loaded_material_graphs.keys().cloned().collect();
        graph_keys.sort();
        for key in graph_keys {
            if self.failed_material_graphs.contains(&key) {
                continue;
            }
            if let Some(graph) = self.loaded_material_graphs.get(&key) {
                if let Err(err) = renderer.register_material_graph(&key, graph) {
                    self.failed_material_graphs.insert(key.clone());
                    let msg = format!("failed to compile material graph '{key}': {err}");
                    self.logs.warn("material", msg.clone());
                    tracing::warn!(target: "aether_runtime::material", "{msg}");
                }
            }
        }

        self.sync_fx_systems();
        let mut fx_keys: Vec<String> = self.loaded_fx_systems.keys().cloned().collect();
        fx_keys.sort();
        for key in fx_keys {
            if self.failed_fx_systems.contains(&key) {
                continue;
            }
            if let Some(asset) = self.loaded_fx_systems.get(&key) {
                renderer.register_fx_system(&key, asset);
            }
        }

        let camera = self.active_camera();
        let opts = self.render_options();
        self.profiler.begin_span("Render", SpanCategory::Render);
        let stats = renderer.render_scene(&self.scene, &mut self.assets, &camera, &opts);
        self.profiler.end_span();
        self.profiler.entity_count = self.scene.entity_count();
        self.profiler.draw_calls = stats.draw_calls;
        self.profiler.triangles = u64::from(stats.triangles);
        self.last_render_stats = stats;
        stats
    }

    /// Executes a deterministic headless simulation for `frames` fixed steps (`1.0 / 60.0`s),
    /// renders the final frame using `GpuContext::new_headless()` + `ViewportRenderer`, flushes
    /// GPU pass timings into the profiler and [`RenderStats`], and optionally writes a PNG
    /// screenshot to `screenshot`.
    pub fn run_headless(
        &mut self,
        frames: u32,
        width: u32,
        height: u32,
        screenshot: Option<&Path>,
    ) -> Result<RenderStats> {
        let ctx = GpuContext::new_headless().context("failed to initialize headless GPU context")?;
        let mut renderer = ViewportRenderer::new_headless(&ctx, width.max(1), height.max(1))
            .context("failed to create headless ViewportRenderer")?;

        self.start();
        let dt = self.time.fixed_dt;
        for _ in 0..frames {
            self.step_fixed(dt);
        }

        self.profiler.begin_frame();
        let mut stats = self.render_into(&mut renderer);
        renderer.flush_gpu_timings();
        let gpu_timings = renderer.last_gpu_timings().to_vec();
        let total_ms: f32 = gpu_timings.iter().map(|t| t.duration_ms).sum();
        stats.gpu_frame_us = (total_ms * 1000.0).round().max(0.0) as u32;
        stats.gpu_passes_timed = gpu_timings.len() as u32;
        stats.gpu_hardware_timestamps = gpu_timings.iter().any(|t| t.hardware_timestamp);
        self.profiler.record_gpu_timings(gpu_timings);
        self.profiler.end_frame();
        self.last_render_stats = stats;

        if let Some(out_path) = screenshot {
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .with_context(|| format!("failed to create {}", parent.display()))?;
                }
            }
            renderer
                .save_png(out_path)
                .with_context(|| format!("failed to save screenshot {}", out_path.display()))?;
            tracing::info!("Saved headless screenshot to {}", out_path.display());
        }

        Ok(stats)
    }
}

fn load_input_map(assets: &AssetServer) -> InputMap {
    const INPUT_REL: &str = "input/gameplay.input.ron";
    if assets.has_asset(INPUT_REL) {
        match assets.read_to_string(INPUT_REL) {
            Ok(text) => InputMap::from_ron_string(&text).unwrap_or_else(|err| {
                tracing::warn!("failed to parse {INPUT_REL}: {err}; using default input map");
                InputMap::preset_default_gameplay()
            }),
            Err(err) => {
                tracing::warn!("failed to read {INPUT_REL}: {err}; using default input map");
                InputMap::preset_default_gameplay()
            }
        }
    } else {
        InputMap::preset_default_gameplay()
    }
}

fn step_sequence_player(
    player: &mut SequencePlayer,
    dt: f32,
    seq: &SequenceAsset,
    looping: bool,
) -> (f32, f32) {
    if !player.playing || seq.duration <= 0.0 || !dt.is_finite() || dt <= 0.0 {
        return (player.current_time, player.current_time);
    }
    if seq.looping == looping {
        return player.step(dt, seq);
    }
    let prev = player.current_time;
    let next = prev + dt * player.speed;
    if looping {
        player.current_time = next.rem_euclid(seq.duration);
    } else if next >= seq.duration {
        player.current_time = seq.duration;
        player.playing = false;
    } else if next < 0.0 {
        player.current_time = 0.0;
        player.playing = false;
    } else {
        player.current_time = next;
    }
    (prev, player.current_time)
}

fn apply_sequence_sample(
    scene: &mut Scene,
    entity: Entity,
    property: TrackProperty,
    value: &KeyframeValue,
) {
    match (property, value) {
        (TrackProperty::Position, KeyframeValue::Vec3(v)) => {
            if let Ok(mut tf) = scene.world.get::<&mut Transform>(entity) {
                tf.position = *v;
            }
        }
        (TrackProperty::RotationEuler, KeyframeValue::Vec3(v)) => {
            if let Ok(mut tf) = scene.world.get::<&mut Transform>(entity) {
                tf.set_euler_degrees(*v);
            }
        }
        (TrackProperty::Scale, KeyframeValue::Vec3(v)) => {
            if let Ok(mut tf) = scene.world.get::<&mut Transform>(entity) {
                tf.scale = *v;
            }
        }
        (TrackProperty::BaseColor, KeyframeValue::Color(c)) => {
            if let Ok(mut mr) = scene.world.get::<&mut MeshRenderer>(entity) {
                mr.material.base_color = *c;
            }
        }
        (TrackProperty::EmissiveStrength, KeyframeValue::Float(v)) => {
            if let Ok(mut mr) = scene.world.get::<&mut MeshRenderer>(entity) {
                mr.material.emissive_strength = v.max(0.0);
            }
        }
        (TrackProperty::LightIntensity, KeyframeValue::Float(v)) => {
            if let Ok(mut light) = scene.world.get::<&mut LightComponent>(entity) {
                light.intensity = v.max(0.0);
            }
        }
        (TrackProperty::LightColor, KeyframeValue::Color(c)) => {
            if let Ok(mut light) = scene.world.get::<&mut LightComponent>(entity) {
                light.color = [c[0], c[1], c[2]];
            }
        }
        (TrackProperty::CameraFov, KeyframeValue::Float(v)) => {
            if let Ok(mut cam) = scene.world.get::<&mut CameraComponent>(entity) {
                if let CameraProjection::Perspective { fov_y_deg } = &mut cam.projection {
                    *fov_y_deg = v.clamp(1.0, 170.0);
                }
            }
        }
        _ => {}
    }
}

fn build_patrol_waypoints(
    start_pos: Vec3,
    terrain: Option<&TerrainAsset>,
    road: Option<&Spline3D>,
) -> Vec<Vec3> {
    let ground_y = |x: f32, z: f32| terrain.map_or(start_pos.y, |t| t.sample_height(x, z));

    if let Some(spline) = road {
        if spline.points.len() >= 2 {
            const ROAD_TS: [f32; 6] = [0.22, 0.34, 0.46, 0.58, 0.70, 0.80];
            let samples: Vec<Vec3> = ROAD_TS
                .iter()
                .map(|&t| {
                    let (p, _) = spline.evaluate(t);
                    Vec3::new(p.x, ground_y(p.x, p.z), p.z)
                })
                .collect();

            let mut best_idx = 0usize;
            let mut best_dist = f32::INFINITY;
            for (i, &p) in samples.iter().enumerate() {
                let d = Vec2::new(p.x - start_pos.x, p.z - start_pos.z).length_squared();
                if d < best_dist {
                    best_dist = d;
                    best_idx = i;
                }
            }

            // Bounce forward/back along the road so guards stay on walkable roadbeds without teleporting.
            let n = samples.len();
            let mut route = Vec::with_capacity(4);
            let dir = if best_idx + 1 < n { 1isize } else { -1isize };
            let mut idx = best_idx as isize;
            let mut step = dir;
            for _ in 0..4 {
                route.push(samples[idx as usize]);
                if idx + step < 0 || idx + step >= n as isize {
                    step = -step;
                }
                idx += step;
            }
            return route;
        }
    }

    let offsets = [
        Vec2::new(0.0, 0.0),
        Vec2::new(4.0, 0.0),
        Vec2::new(4.0, -4.0),
        Vec2::new(0.0, -4.0),
    ];
    offsets
        .iter()
        .map(|o| {
            let x = start_pos.x + o.x;
            let z = start_pos.z + o.y;
            Vec3::new(x, ground_y(x, z), z)
        })
        .collect()
}
