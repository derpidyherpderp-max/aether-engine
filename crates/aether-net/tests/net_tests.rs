//! Integration tests for `aether-net` covering framing, reliability, transport emulation,
//! replication, interpolation, RPC permissions, prediction, lag compensation, co-dev, and Multi-PIE.

use aether_core::EntityGuid;
use aether_net::{
    decode_packet, encode_packet, peer_color, simulate_kinematic_step, ChannelKind, CoDevOp,
    CoDevRole, CoDevSession, EntityDelta, EntityNetState, HitboxEntry, KinematicState,
    LagCompHitRequest, LagCompensator, MultiPieSession, NetEmulationConfig, NetError, NetMessage,
    NetSessionConfig, NetworkTopology, PeerId, PlayerInputCmd, PredictedEntityController,
    ReliabilityTracker, ReplicatedValue, ReplicationServer, RpcCall, RpcPermission, RpcReliability,
    RpcRouter, RpcTarget, ServerInputAck, SnapshotBuffer, TransportMode, UdpEndpoint,
    WorldHitboxFrame, WorldSnapshot, AETHNET_MAGIC, AETHNET_PROTOCOL_VERSION, CODEV_CHUNK_SIZE,
    PACKET_HEADER_SIZE,
};
use aether_scene::{
    MaterialData, MeshRenderer, MeshSource, Name, NetworkIdentity, PrimitiveKind, Scene, Transform,
};
use glam::{Quat, Vec3};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::time::{Duration, Instant};

#[test]
fn packet_codec_small_uncompressed_round_trip() {
    let msg = NetMessage::Heartbeat { sent_ms: 42_000 };
    let bytes = encode_packet(ChannelKind::Unreliable, 7, 5, 0b101, &msg).unwrap();
    let (header, decoded) = decode_packet(&bytes).unwrap();

    assert_eq!(header.magic, AETHNET_MAGIC);
    assert_eq!(header.version, AETHNET_PROTOCOL_VERSION);
    assert_eq!(header.channel, ChannelKind::Unreliable);
    assert_eq!(header.seq, 7);
    assert_eq!(header.ack, 5);
    assert_eq!(header.ack_bits, 0b101);
    assert!(!header.compressed);
    assert_eq!(header.payload_len as usize, bytes.len() - PACKET_HEADER_SIZE);

    match decoded {
        NetMessage::Heartbeat { sent_ms } => assert_eq!(sent_ms, 42_000),
        other => panic!("unexpected decoded message: {other:?}"),
    }
}

#[test]
fn packet_codec_large_lz4_compressed_round_trip() {
    let repeated = "AetherEngineReplicationPayload_".repeat(40);
    let msg = NetMessage::CoDevOp(aether_net::StampedCoDevOp {
        lamport: 99,
        peer_id: PeerId(3),
        op: CoDevOp::ChatMessage {
            text: repeated.clone(),
        },
    });
    let bytes = encode_packet(ChannelKind::ReliableOrdered, 12, 10, 0b11, &msg).unwrap();
    let (header, decoded) = decode_packet(&bytes).unwrap();

    assert!(header.compressed, "repetitive large payload should use LZ4");
    assert!(bytes.len() < repeated.len(), "LZ4 should shrink repetitive text");
    assert_eq!(header.channel, ChannelKind::ReliableOrdered);

    match decoded {
        NetMessage::CoDevOp(stamped) => {
            assert_eq!(stamped.lamport, 99);
            assert_eq!(stamped.peer_id, PeerId(3));
            match stamped.op {
                CoDevOp::ChatMessage { text } => assert_eq!(text, repeated),
                other => panic!("unexpected op: {other:?}"),
            }
        }
        other => panic!("unexpected message: {other:?}"),
    }
}

#[test]
fn packet_codec_rejects_bad_magic_and_short_packet() {
    let short_err = decode_packet(&[0u8; 4]).unwrap_err();
    assert!(matches!(short_err, NetError::InvalidPacket(_)));

    let msg = NetMessage::Heartbeat { sent_ms: 1 };
    let mut bytes = encode_packet(ChannelKind::Unreliable, 1, 0, 0, &msg).unwrap();
    bytes[0] = b'X';
    let magic_err = decode_packet(&bytes).unwrap_err();
    assert!(matches!(magic_err, NetError::InvalidPacket(_)));
}

#[test]
fn packet_codec_rejects_version_mismatch() {
    let msg = NetMessage::Heartbeat { sent_ms: 1 };
    let mut bytes = encode_packet(ChannelKind::Unreliable, 1, 0, 0, &msg).unwrap();
    let bad_ver = (AETHNET_PROTOCOL_VERSION + 1).to_le_bytes();
    bytes[4] = bad_ver[0];
    bytes[5] = bad_ver[1];

    let err = decode_packet(&bytes).unwrap_err();
    assert!(matches!(
        err,
        NetError::ProtocolVersionMismatch {
            expected: AETHNET_PROTOCOL_VERSION,
            actual,
        } if actual == AETHNET_PROTOCOL_VERSION + 1
    ));
}

#[test]
fn packet_codec_rejects_crc_mismatch() {
    let msg = NetMessage::Heartbeat { sent_ms: 1234 };
    let mut bytes = encode_packet(ChannelKind::Unreliable, 1, 0, 0, &msg).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x5A;

    let err = decode_packet(&bytes).unwrap_err();
    assert!(matches!(err, NetError::CrcMismatch { .. }));
}

#[test]
fn reliability_tracker_ack_bitmask_out_of_order_and_wrap() {
    let mut rx = ReliabilityTracker::new();
    assert!(rx.on_packet_received(1));
    assert!(!rx.on_packet_received(1)); // duplicate
    assert!(rx.on_packet_received(4)); // skips 2 and 3
    let (ack, bits) = rx.ack_header();
    assert_eq!(ack, 4);
    assert_eq!(bits, 0b100); // bit 2 => seq 1

    assert!(rx.on_packet_received(3)); // late arrival
    assert!(!rx.on_packet_received(3)); // duplicate late
    assert_eq!(rx.ack_header(), (4, 0b101));

    // Sequence wrap-around across u32::MAX -> 0 -> 1.
    let mut wrap_rx = ReliabilityTracker::new();
    assert!(wrap_rx.on_packet_received(u32::MAX - 1));
    assert!(wrap_rx.on_packet_received(1));
    assert_eq!(wrap_rx.ack_header(), (1, 0b100));
}

#[test]
fn reliability_tracker_rtt_ewma_and_retransmit_rto() {
    let addr: SocketAddr = "127.0.0.1:40000".parse().unwrap();
    let mut tx = ReliabilityTracker::new();
    let s1 = tx.next_seq();
    let s2 = tx.next_seq();
    tx.record_reliable_sent(s1, addr, vec![1, 2, 3], 100);
    tx.record_reliable_sent(s2, addr, vec![4, 5, 6], 100);
    assert_eq!(tx.pending_count(), 2);

    // Ack s1 at +40ms -> RTT initializes to 40.0.
    let acked = tx.on_ack_received(s1, 0, 140);
    assert_eq!(acked, vec![s1]);
    assert_eq!(tx.acked_count(), 1);
    assert!((tx.rtt_ms() - 40.0).abs() < 0.01);

    // Before RTO, s2 is not due.
    assert!(tx.collect_retransmits(200, 150).is_empty());
    // At +160ms (>= 150ms RTO), s2 retransmits.
    let due = tx.collect_retransmits(260, 150);
    assert_eq!(due.len(), 1);
    assert_eq!(due[0].0, s2);
    assert_eq!(tx.retransmitted_count(), 1);

    // Acking a retransmitted packet must not skew EWMA RTT (Karn's rule).
    tx.on_ack_received(s2, 0, 500);
    assert!((tx.rtt_ms() - 40.0).abs() < 0.01);
    assert_eq!(tx.pending_count(), 0);
}

#[test]
fn udp_endpoint_loopback_and_emulation_loss_delay() {
    let mut sender = UdpEndpoint::bind("127.0.0.1:0").unwrap();
    let mut receiver = UdpEndpoint::bind("127.0.0.1:0").unwrap();
    let dst = receiver.local_addr();

    sender.set_emulation(NetEmulationConfig {
        enabled: true,
        latency_ms: 50.0,
        jitter_ms: 0.0,
        packet_loss_pct: 0.0,
        duplicate_pct: 0.0,
    });
    sender.send_to(dst, b"delayed-hello".to_vec(), 100);
    sender.flush_outbound(120);
    assert!(receiver.poll_recv(120).is_empty());

    // Once simulated clock crosses 150 ms, packet flushes onto loopback socket.
    sender.flush_outbound(150);
    let mut got = Vec::new();
    let deadline = Instant::now() + Duration::from_millis(500);
    while got.is_empty() && Instant::now() < deadline {
        got = receiver.poll_recv(155);
        if got.is_empty() {
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].1, b"delayed-hello");

    // 100% loss drops deterministically and increments counter.
    sender.set_emulation(NetEmulationConfig {
        enabled: true,
        latency_ms: 0.0,
        jitter_ms: 0.0,
        packet_loss_pct: 100.0,
        duplicate_pct: 0.0,
    });
    for _ in 0..10 {
        sender.send_to(dst, b"drop".to_vec(), 200);
    }
    assert_eq!(sender.stats().packets_dropped_emu, 10);
    sender.update_rates(600);
    assert!(sender.stats().tx_bytes_per_sec > 0.0);
}

#[test]
fn net_session_config_ron_round_trip() {
    let mut cfg = NetSessionConfig::preset_default_multiplayer();
    cfg.transport = TransportMode::QuicDatagram;
    cfg.topology = NetworkTopology::ListenServer;
    cfg.max_peers = 8;
    cfg.emulation = NetEmulationConfig::broadband();

    let tmp_dir = std::env::temp_dir().join(format!("aether_net_cfg_{}", std::process::id()));
    let path = tmp_dir.join("session.net.ron");
    cfg.save_ron(&path).unwrap();
    let loaded = NetSessionConfig::load_ron(&path).unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert_eq!(loaded, cfg);
}

#[test]
fn replication_delta_compression_and_removal() {
    let mut server = ReplicationServer::new();
    let peer = PeerId(1);
    let g1 = EntityGuid::new();
    let g2 = EntityGuid::new();

    server.upsert_entity(EntityNetState {
        guid: g1,
        net_id: 1,
        owner_peer: peer,
        name: "Alpha".to_string(),
        position: Vec3::new(1.0, 0.0, 0.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        relevance_radius: 100.0,
        properties: BTreeMap::from([("hp".to_string(), ReplicatedValue::Int(100))]),
    });
    server.upsert_entity(EntityNetState {
        guid: g2,
        net_id: 2,
        owner_peer: PeerId::SERVER,
        name: "Beta".to_string(),
        position: Vec3::new(5.0, 0.0, 0.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        relevance_radius: 100.0,
        properties: BTreeMap::new(),
    });

    let t1 = server.commit_tick(16.0);
    let full = server.build_snapshot_for_peer(peer);
    assert!(full.base_tick.is_none());
    assert_eq!(full.deltas.len(), 2);

    // Ack tick 1, then move only g1 and change its hp; g2 must be omitted.
    server.ack_client_tick(peer, t1);
    server.upsert_entity(EntityNetState {
        guid: g1,
        net_id: 1,
        owner_peer: peer,
        name: "Alpha".to_string(),
        position: Vec3::new(2.0, 0.0, 0.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        relevance_radius: 100.0,
        properties: BTreeMap::from([("hp".to_string(), ReplicatedValue::Int(80))]),
    });
    let t2 = server.commit_tick(32.0);
    let delta = server.build_snapshot_for_peer(peer);
    assert_eq!(delta.base_tick, Some(t1));
    assert_eq!(delta.deltas.len(), 1);
    let d1 = &delta.deltas[0];
    assert_eq!(d1.guid, g1);
    assert_eq!(d1.position, Some(Vec3::new(2.0, 0.0, 0.0)));
    assert!(d1.rotation.is_none());
    assert!(d1.name.is_none());
    assert_eq!(d1.properties.get("hp"), Some(&ReplicatedValue::Int(80)));

    // Ack tick 2, remove g2, expect removed delta.
    server.ack_client_tick(peer, t2);
    server.remove_entity(g2);
    server.commit_tick(48.0);
    let rem = server.build_snapshot_for_peer(peer);
    assert_eq!(rem.deltas.len(), 1);
    assert_eq!(rem.deltas[0].guid, g2);
    assert!(rem.deltas[0].removed);
}

#[test]
fn replication_interest_radius_culling_and_reentry() {
    let mut server = ReplicationServer::new();
    let peer = PeerId(2);
    let near = EntityGuid::new();
    let far = EntityGuid::new();

    server.upsert_entity(EntityNetState {
        guid: near,
        net_id: 10,
        owner_peer: peer,
        name: "Near".to_string(),
        position: Vec3::new(2.0, 0.0, 0.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        relevance_radius: 15.0,
        properties: BTreeMap::new(),
    });
    server.upsert_entity(EntityNetState {
        guid: far,
        net_id: 11,
        owner_peer: PeerId::SERVER,
        name: "Far".to_string(),
        position: Vec3::new(80.0, 0.0, 0.0),
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        relevance_radius: 15.0,
        properties: BTreeMap::new(),
    });

    server.set_client_interest(peer, Vec3::ZERO);
    let t1 = server.commit_tick(0.0);
    let s1 = server.build_snapshot_for_peer(peer);
    assert_eq!(s1.deltas.len(), 1);
    assert_eq!(s1.deltas[0].guid, near);

    // Moving client interest near `far` removes `near` and sends full baseline for `far`.
    server.ack_client_tick(peer, t1);
    server.set_client_interest(peer, Vec3::new(80.0, 0.0, 0.0));
    server.commit_tick(50.0);
    let s2 = server.build_snapshot_for_peer(peer);
    assert_eq!(s2.deltas.len(), 2);
    let d_near = s2.deltas.iter().find(|d| d.guid == near).unwrap();
    let d_far = s2.deltas.iter().find(|d| d.guid == far).unwrap();
    assert!(d_near.removed);
    assert!(!d_far.removed);
    assert!(d_far.position.is_some());
    assert!(d_far.name.is_some());
}

#[test]
fn replication_scene_sync_and_apply_round_trip() {
    let mut server_scene = Scene::new("Server");
    let guid = EntityGuid::new();
    let e = server_scene.spawn_with_guid(guid, "Hero");
    server_scene
        .world
        .insert_one(e, Transform::from_position(Vec3::new(3.0, 1.0, -2.0)))
        .unwrap();
    server_scene
        .world
        .insert_one(
            e,
            NetworkIdentity {
                net_id: 42,
                owner_peer: 1,
                replicate_transform: true,
                relevance_radius: 200.0,
                ..NetworkIdentity::default()
            },
        )
        .unwrap();

    // Client scene has a different EntityGuid but matching net_id = 42.
    let mut client_scene = Scene::new("Client");
    let ce = client_scene.spawn_entity("OldName");
    client_scene
        .world
        .insert_one(
            ce,
            NetworkIdentity {
                net_id: 42,
                ..NetworkIdentity::default()
            },
        )
        .unwrap();

    let mut rep = ReplicationServer::new();
    rep.sync_from_scene(&server_scene);
    assert_eq!(rep.entity_count(), 1);
    rep.commit_tick(100.0);
    let snap = rep.build_snapshot_for_peer(PeerId(1));

    ReplicationServer::apply_snapshot_to_scene(&mut client_scene, &snap);
    let tr = client_scene.world.get::<&Transform>(ce).unwrap();
    let name = client_scene.world.get::<&Name>(ce).unwrap();
    assert_eq!(tr.position, Vec3::new(3.0, 1.0, -2.0));
    assert_eq!(name.0, "Hero");
}

#[test]
fn snapshot_buffer_lerp_slerp_and_bounded_extrapolation() {
    let guid = EntityGuid::new();
    let mut buf = SnapshotBuffer::new(100.0);

    let rot0 = Quat::IDENTITY;
    let rot1 = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);

    buf.push_snapshot(&WorldSnapshot {
        tick: 1,
        server_time_ms: 0.0,
        base_tick: None,
        deltas: vec![EntityDelta {
            guid,
            net_id: 1,
            owner_peer: PeerId(1),
            position: Some(Vec3::new(0.0, 0.0, 0.0)),
            rotation: Some(rot0),
            scale: Some(Vec3::ONE),
            name: Some("Mover".to_string()),
            properties: BTreeMap::new(),
            removed: false,
        }],
    });
    buf.push_snapshot(&WorldSnapshot {
        tick: 2,
        server_time_ms: 100.0,
        base_tick: Some(1),
        deltas: vec![EntityDelta {
            guid,
            net_id: 1,
            owner_peer: PeerId(1),
            position: Some(Vec3::new(10.0, 0.0, 0.0)),
            rotation: Some(rot1),
            scale: Some(Vec3::splat(2.0)),
            name: None,
            properties: BTreeMap::new(),
            removed: false,
        }],
    });
    assert_eq!(buf.latest_tick(), Some(2));

    // Render time 150ms - interp_delay 100ms = 50ms midpoint.
    let (pos, rot, scale) = buf.sample_entity(guid, 150.0).unwrap();
    assert!((pos - Vec3::new(5.0, 0.0, 0.0)).length() < 1e-3);
    assert!((rot.dot(Quat::from_rotation_y(std::f32::consts::FRAC_PI_4))).abs() > 0.999);
    assert!((scale - Vec3::splat(1.5)).length() < 1e-3);

    // Extrapolation at target 200ms (100ms past newest) -> pos.x = 20.0.
    let (ex_pos, _, _) = buf.sample_entity(guid, 300.0).unwrap();
    assert!((ex_pos.x - 20.0).abs() < 1e-2);

    // Bounded extrapolation caps at 150ms past newest -> pos.x = 25.0 even at render time 1000ms.
    let (capped_pos, _, _) = buf.sample_entity(guid, 1000.0).unwrap();
    assert!((capped_pos.x - 25.0).abs() < 1e-2);
}

#[test]
fn rpc_router_permissions_and_bounded_log() {
    let mut router = RpcRouter::new();
    router.register("Emote", RpcPermission::AnyClient);
    router.register("Fire", RpcPermission::OwnerOnly);
    router.register("Shutdown", RpcPermission::ServerOnly);

    let make_call = |id: u32, method: &str, sender: PeerId| RpcCall {
        rpc_id: id,
        method: method.to_string(),
        sender,
        target: RpcTarget::AllClients,
        reliability: RpcReliability::ReliableOrdered,
        args: vec![ReplicatedValue::String("hi".to_string())],
    };

    assert_eq!(
        router.validate_and_route(make_call(1, "Emote", PeerId(2)), false, None, 1).unwrap(),
        RpcTarget::AllClients
    );
    assert!(matches!(
        router.validate_and_route(make_call(2, "Fire", PeerId(2)), false, Some(PeerId(1)), 2),
        Err(NetError::UnauthorizedRpc { .. })
    ));
    assert!(router
        .validate_and_route(make_call(3, "Fire", PeerId(1)), false, Some(PeerId(1)), 3)
        .is_ok());
    assert!(matches!(
        router.validate_and_route(make_call(4, "Shutdown", PeerId(1)), false, None, 4),
        Err(NetError::UnauthorizedRpc { .. })
    ));
    assert!(router
        .validate_and_route(make_call(5, "Shutdown", PeerId::SERVER), true, None, 5)
        .is_ok());
    assert!(matches!(
        router.validate_and_route(make_call(6, "Missing", PeerId(1)), true, None, 6),
        Err(NetError::UnknownRpc(_))
    ));

    // Confirm outbound queue and bounded 64-entry log cap.
    router.queue_outbound(make_call(7, "Emote", PeerId(1)));
    assert_eq!(router.drain_outbound().len(), 1);
    assert!(router.drain_outbound().is_empty());

    for i in 10..100u32 {
        let _ = router.validate_and_route(make_call(i, "Emote", PeerId(1)), false, None, i);
    }
    assert_eq!(router.recent_log().len(), 64);
    assert_eq!(router.recent_log().last().unwrap().tick, 99);
}

#[test]
fn predicted_controller_exact_match_no_correction() {
    let mut ctrl = PredictedEntityController::new(KinematicState::default());
    let mut server = KinematicState::default();
    let mut last_cmd = None;

    for seq in 1..=10u32 {
        let cmd = PlayerInputCmd {
            seq,
            tick: seq,
            move_dir: Vec3::X,
            jump: seq == 2,
            sprint: true,
            yaw: 1.0,
            dt: 1.0 / 60.0,
        };
        ctrl.push_input(cmd);
        simulate_kinematic_step(&mut server, &cmd);
        last_cmd = Some(cmd);
    }

    let ack = ServerInputAck {
        peer_id: PeerId(1),
        last_processed_seq: last_cmd.unwrap().seq,
        server_tick: 10,
        state: server,
    };
    let report = ctrl.reconcile(&ack, 0.01);
    assert!(!report.corrected);
    assert_eq!(report.replayed_inputs, 0);
    assert!(report.error_m < 1e-5);
    assert_eq!(ctrl.pending_count(), 0);
    assert_eq!(ctrl.reconciliation_count(), 0);
}

#[test]
fn predicted_controller_mismatch_reconciliation_and_replay() {
    let mut ctrl = PredictedEntityController::new(KinematicState::default());
    let mut server = KinematicState::default();
    let mut cmds = Vec::new();

    for seq in 1..=8u32 {
        let cmd = PlayerInputCmd {
            seq,
            tick: seq,
            move_dir: Vec3::X,
            jump: false,
            sprint: false,
            yaw: 0.0,
            dt: 0.05,
        };
        ctrl.push_input(cmd);
        cmds.push(cmd);
    }

    // Server agrees through seq 4 except with a +2.0m knockback offset on Z.
    for cmd in &cmds[..4] {
        simulate_kinematic_step(&mut server, cmd);
    }
    server.position.z += 2.0;

    let report = ctrl.reconcile(
        &ServerInputAck {
            peer_id: PeerId(1),
            last_processed_seq: 4,
            server_tick: 4,
            state: server,
        },
        0.05,
    );
    assert!(report.corrected);
    assert!((report.error_m - 2.0).abs() < 1e-3);
    assert_eq!(report.replayed_inputs, 4);
    assert_eq!(ctrl.reconciliation_count(), 1);
    assert_eq!(ctrl.pending_count(), 4);

    // Expected final state is server state at seq 4 + remaining cmds 5..=8 replayed.
    let mut expected = server;
    for cmd in &cmds[4..] {
        simulate_kinematic_step(&mut expected, cmd);
    }
    assert!((ctrl.state().position - expected.position).length() < 1e-4);
}

#[test]
fn lag_compensator_rewinds_and_hits_moving_target() {
    let target = PeerId(2);
    let shooter = PeerId(1);
    let mut lag = LagCompensator::new(500.0);

    // Target moves along +X from x=0 at t=0ms to x=10 at t=100ms.
    lag.record_frame(WorldHitboxFrame {
        tick: 1,
        time_ms: 0.0,
        hitboxes: vec![HitboxEntry {
            peer_id: target,
            center: Vec3::new(0.0, 1.0, 0.0),
            half_extents: Vec3::new(0.5, 1.0, 0.5),
        }],
    });
    lag.record_frame(WorldHitboxFrame {
        tick: 2,
        time_ms: 100.0,
        hitboxes: vec![HitboxEntry {
            peer_id: target,
            center: Vec3::new(10.0, 1.0, 0.0),
            half_extents: Vec3::new(0.5, 1.0, 0.5),
        }],
    });

    // At t=50ms, interpolated center is (5.0, 1.0, 0.0).
    let req = LagCompHitRequest {
        request_id: 1,
        shooter,
        target,
        ray_origin: Vec3::new(5.0, 1.0, 10.0),
        ray_dir: Vec3::NEG_Z,
        max_dist: 30.0,
        client_view_time_ms: 50.0,
    };
    let hit = lag.evaluate_shot(&req, 200.0);
    assert!(hit.hit);
    assert!((hit.rewound_ms - 150.0).abs() < 1e-3);
    assert!((hit.hitbox_center_at_hit.unwrap() - Vec3::new(5.0, 1.0, 0.0)).length() < 1e-3);
    assert!(hit.hit_point.is_some());

    // Without rewind (client_view_time_ms == current server time 200ms), target is at x=10 -> miss!
    let live_miss = lag.evaluate_shot(
        &LagCompHitRequest {
            client_view_time_ms: 200.0,
            ..req
        },
        200.0,
    );
    assert!(!live_miss.hit);
}

#[test]
fn lag_compensator_clamps_max_rewind_anti_cheat() {
    let target = PeerId(2);
    let mut lag = LagCompensator::new(200.0);
    lag.record_frame(WorldHitboxFrame {
        tick: 1,
        time_ms: 0.0,
        hitboxes: vec![HitboxEntry {
            peer_id: target,
            center: Vec3::new(0.0, 1.0, 0.0),
            half_extents: Vec3::splat(0.5),
        }],
    });
    lag.record_frame(WorldHitboxFrame {
        tick: 2,
        time_ms: 1000.0,
        hitboxes: vec![HitboxEntry {
            peer_id: target,
            center: Vec3::new(10.0, 1.0, 0.0),
            half_extents: Vec3::splat(0.5),
        }],
    });

    // Cheating client requests 900ms rewind, clamped to 200ms (eval time 800ms -> x=8.0).
    let req = LagCompHitRequest {
        request_id: 9,
        shooter: PeerId(1),
        target,
        ray_origin: Vec3::new(0.0, 1.0, 10.0),
        ray_dir: Vec3::NEG_Z,
        max_dist: 30.0,
        client_view_time_ms: 100.0,
    };
    let res = lag.evaluate_shot(&req, 1000.0);
    assert!(!res.hit);
    assert!((res.rewound_ms - 200.0).abs() < 1e-3);
}

fn pump_codev(
    host: &mut CoDevSession,
    host_scene: &mut Scene,
    c1: &mut CoDevSession,
    c1_scene: &mut Scene,
    c2: &mut CoDevSession,
    c2_scene: &mut Scene,
    steps: usize,
) {
    for _ in 0..steps {
        host.poll(host_scene, 0.02);
        c1.poll(c1_scene, 0.02);
        c2.poll(c2_scene, 0.02);
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn codev_host_and_two_clients_chunked_late_join_scene_sync() {
    let mut host_scene = Scene::new("SharedWorld");
    // Spawn enough entities to exceed CODEV_CHUNK_SIZE (900 bytes) and exercise multi-chunk sync.
    let mut spawned_guids = Vec::new();
    for i in 0..16 {
        let g = EntityGuid::new();
        let e = host_scene.spawn_with_guid(g, format!("ArchPillar_{i:02}"));
        host_scene
            .world
            .insert_one(e, Transform::from_position(Vec3::new(i as f32 * 2.0, 0.0, 0.0)))
            .unwrap();
        host_scene
            .world
            .insert_one(
                e,
                MeshRenderer {
                    mesh: MeshSource::Primitive(PrimitiveKind::Cylinder),
                    material: MaterialData::default(),
                    ..MeshRenderer::default()
                },
            )
            .unwrap();
        spawned_guids.push(g);
    }

    let raw_scene_len = ron::to_string(&aether_scene::SerializedScene::from_scene(&host_scene))
        .unwrap()
        .len();
    assert!(raw_scene_len > CODEV_CHUNK_SIZE * 2, "test scene should span multiple chunks");

    let mut host = CoDevSession::host("127.0.0.1:0", "Alice").unwrap();
    assert_eq!(host.role(), CoDevRole::Host);
    let host_addr = host.local_addr().unwrap().to_string();

    let mut c1_scene = Scene::new("Empty1");
    let mut c2_scene = Scene::new("Empty2");
    let mut c1 = CoDevSession::join(&host_addr, "Bob").unwrap();
    let mut c2 = CoDevSession::join(&host_addr, "Carol").unwrap();

    pump_codev(&mut host, &mut host_scene, &mut c1, &mut c1_scene, &mut c2, &mut c2_scene, 25);

    assert_ne!(c1.local_peer_id(), PeerId::SERVER);
    assert_ne!(c2.local_peer_id(), PeerId::SERVER);
    assert_ne!(c1.local_peer_id(), c2.local_peer_id());
    assert_eq!(c1_scene.entity_count(), 16);
    assert_eq!(c2_scene.entity_count(), 16);
    assert_eq!(c1_scene.name, "SharedWorld");
    assert_eq!(c2_scene.name, "SharedWorld");
    assert!(c1_scene.entity_by_guid(spawned_guids[15]).is_some());
    assert_eq!(host.peers().len(), 2);

    c1.disconnect();
    c2.disconnect();
    host.disconnect();
    assert_eq!(host.role(), CoDevRole::Offline);
}

#[test]
fn codev_concurrent_lww_convergence_out_of_order() {
    let mut host_scene = Scene::new("Lww");
    let target_guid = EntityGuid::new();
    let e = host_scene.spawn_with_guid(target_guid, "Box");
    host_scene
        .world
        .insert_one(e, Transform::from_position(Vec3::ZERO))
        .unwrap();

    let mut host = CoDevSession::host("127.0.0.1:0", "Host").unwrap();
    let addr = host.local_addr().unwrap().to_string();
    let mut c1_scene = Scene::new("Lww1");
    let mut c2_scene = Scene::new("Lww2");
    let mut c1 = CoDevSession::join(&addr, "Bob").unwrap();
    let mut c2 = CoDevSession::join(&addr, "Carol").unwrap();
    pump_codev(&mut host, &mut host_scene, &mut c1, &mut c1_scene, &mut c2, &mut c2_scene, 20);

    // Delay c1 outbound so c2's op reaches host before c1's at identical Lamport clock!
    c1.set_emulation(NetEmulationConfig {
        enabled: true,
        latency_ms: 120.0,
        jitter_ms: 0.0,
        packet_loss_pct: 0.0,
        duplicate_pct: 0.0,
    });

    let p1 = c1.local_peer_id();
    let p2 = c2.local_peer_id();
    let pos1 = Vec3::new(-5.0, 1.0, 0.0);
    let pos2 = Vec3::new(9.0, 2.0, -1.0);
    let expected = if p1.0 > p2.0 { pos1 } else { pos2 };

    assert!(c1.apply_local_op(
        &mut c1_scene,
        CoDevOp::SetTransform {
            guid: target_guid,
            position: pos1,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        },
    ));
    assert!(c2.apply_local_op(
        &mut c2_scene,
        CoDevOp::SetTransform {
            guid: target_guid,
            position: pos2,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        },
    ));
    assert_eq!(c1.lamport(), c2.lamport());

    pump_codev(&mut host, &mut host_scene, &mut c1, &mut c1_scene, &mut c2, &mut c2_scene, 30);

    let host_pos = host_scene
        .world
        .get::<&Transform>(host_scene.entity_by_guid(target_guid).unwrap())
        .unwrap()
        .position;
    let c1_pos = c1_scene
        .world
        .get::<&Transform>(c1_scene.entity_by_guid(target_guid).unwrap())
        .unwrap()
        .position;
    let c2_pos = c2_scene
        .world
        .get::<&Transform>(c2_scene.entity_by_guid(target_guid).unwrap())
        .unwrap()
        .position;

    assert_eq!(host_pos, expected);
    assert_eq!(c1_pos, expected);
    assert_eq!(c2_pos, expected);
}

#[test]
fn codev_soft_locks_pings_presence_and_chat() {
    let mut host_scene = Scene::new("Collab");
    let shared_guid = EntityGuid::new();
    let e = host_scene.spawn_with_guid(shared_guid, "Sculpt");
    host_scene
        .world
        .insert_one(e, Transform::default())
        .unwrap();

    let mut host = CoDevSession::host("127.0.0.1:0", "Alice").unwrap();
    let addr = host.local_addr().unwrap().to_string();
    let mut c1_scene = Scene::new("C1");
    let mut c2_scene = Scene::new("C2");
    let mut c1 = CoDevSession::join(&addr, "Bob").unwrap();
    let mut c2 = CoDevSession::join(&addr, "Carol").unwrap();
    pump_codev(&mut host, &mut host_scene, &mut c1, &mut c1_scene, &mut c2, &mut c2_scene, 20);

    // Bob locks entity; Carol must observe lock and be blocked from mutating it.
    assert!(c1.lock_entity(&mut c1_scene, shared_guid));
    pump_codev(&mut host, &mut host_scene, &mut c1, &mut c1_scene, &mut c2, &mut c2_scene, 15);

    assert!(c2.is_locked_by_other(shared_guid));
    assert_eq!(c2.locked_by(shared_guid).unwrap().1, "Bob");
    assert!(!c2.apply_local_op(
        &mut c2_scene,
        CoDevOp::SetName {
            guid: shared_guid,
            name: "Hijacked".to_string(),
        },
    ));

    // Presence, pings, and chat replicate across peers.
    c1.broadcast_presence(Vec3::new(1.0, 2.0, 3.0), Vec3::ZERO, Some(shared_guid));
    assert!(c1.apply_local_op(
        &mut c1_scene,
        CoDevOp::PingWorld {
            position: Vec3::new(4.0, 0.0, 2.0),
            label: "Look here".to_string(),
            color: peer_color(c1.local_peer_id()),
        },
    ));
    assert!(c2.apply_local_op(
        &mut c2_scene,
        CoDevOp::ChatMessage {
            text: "Ready to review!".to_string(),
        },
    ));
    pump_codev(&mut host, &mut host_scene, &mut c1, &mut c1_scene, &mut c2, &mut c2_scene, 15);

    assert!(host.peers().iter().any(|p| p.camera_pos == Vec3::new(1.0, 2.0, 3.0)));
    assert_eq!(c2.pings().len(), 1);
    assert_eq!(c2.pings()[0].label, "Look here");
    assert_eq!(host.chat_log().len(), 1);
    assert_eq!(host.chat_log()[0].text, "Ready to review!");

    // Bob unlocks, then Carol can rename and recolor successfully.
    assert!(c1.unlock_entity(&mut c1_scene, shared_guid));
    pump_codev(&mut host, &mut host_scene, &mut c1, &mut c1_scene, &mut c2, &mut c2_scene, 15);
    assert!(!c2.is_locked_by_other(shared_guid));
    assert!(c2.apply_local_op(
        &mut c2_scene,
        CoDevOp::SetName {
            guid: shared_guid,
            name: "Sculpt_V2".to_string(),
        },
    ));
    pump_codev(&mut host, &mut host_scene, &mut c1, &mut c1_scene, &mut c2, &mut c2_scene, 15);

    let host_name = host_scene
        .world
        .get::<&Name>(host_scene.entity_by_guid(shared_guid).unwrap())
        .unwrap();
    assert_eq!(host_name.0, "Sculpt_V2");
}

#[test]
fn multi_pie_loopback_soak_with_latency_loss_prediction_and_lag_comp() {
    let emu = NetEmulationConfig {
        enabled: true,
        latency_ms: 80.0,
        jitter_ms: 12.0,
        packet_loss_pct: 3.0,
        duplicate_pct: 0.5,
    };
    let mut session = MultiPieSession::start(3, emu).unwrap();
    assert!(session.is_running());

    // Drive a 2.5-second soak at 60 Hz over real loopback UDP with WAN emulation.
    for frame in 0..150 {
        let dir = if frame < 60 {
            Vec3::X
        } else if frame < 110 {
            Vec3::Z
        } else {
            Vec3::NEG_X
        };
        let jump = frame == 20;
        let sprint = frame % 30 < 15;
        session.step(1.0 / 60.0, dir, jump, sprint);
        if frame == 50 {
            session.send_demo_rpc("Ping", vec![ReplicatedValue::Int(frame)]);
        }
    }

    assert!(session.server_tick() > 10);
    assert!(session.server_stats().packets_sent > 50);
    assert!(session.client_stats(0).unwrap().rtt_ms > 20.0);

    let peers = session.peers();
    assert_eq!(peers.len(), 3);
    // Client 0 moved under user input and bots orbited cleanly.
    assert!(peers[0].predicted_pos.length() > 1.0);
    assert!(peers[1].interpolated_pos.length() > 1.0);

    // Fire a lag-compensated shot at an orbiting target and confirm server rewind hits.
    let res = session
        .fire_lag_compensated_shot(0, 1)
        .expect("lag-comp response should return over loopback UDP");
    assert!(res.hit, "lag-compensated shot aimed at perceived position should hit");
    assert!(res.rewound_ms > 50.0);
    assert_eq!(session.lag_comp_shots(), 1);
    assert_eq!(session.lag_comp_hits(), 1);
    assert!(session.last_shot_ray().is_some());
    assert!(session.recent_rpcs().iter().any(|entry| entry.accepted && entry.call.method == "Ping"));
}

#[test]
fn multi_pie_prediction_disabled_and_lag_comp_disabled_toggle() {
    let mut session = MultiPieSession::start(2, NetEmulationConfig::broadband()).unwrap();
    session.set_prediction_enabled(false);
    assert!(!session.prediction_enabled());
    session.set_lag_comp_enabled(false);
    assert!(!session.lag_comp_enabled());

    for _ in 0..40 {
        session.step(1.0 / 60.0, Vec3::X, false, false);
    }
    assert!(session.total_reconciliations() > 0 || session.peers()[0].server_pos.x > 0.5);

    session.stop();
    assert!(!session.is_running());
}

#[test]
fn rfc4231_hmac_sha256_and_rfc8439_chacha20_vectors_match() {
    // RFC 4231 Test Case 2: key = "Jefe", data = "what do ya want for nothing?"
    let mac = aether_net::hmac_sha256(b"Jefe", b"what do ya want for nothing?");
    let expected_mac: [u8; 32] = [
        0x5b, 0xdc, 0xc1, 0x46, 0xbf, 0x60, 0x75, 0x4e,
        0x6a, 0x04, 0x24, 0x26, 0x08, 0x95, 0x75, 0xc7,
        0x5a, 0x00, 0x3f, 0x08, 0x9d, 0x27, 0x39, 0x83,
        0x9d, 0xec, 0x58, 0xb9, 0x64, 0xec, 0x38, 0x43,
    ];
    assert_eq!(mac, expected_mac);

    // RFC 8439 §2.4.2 Sunscreen encryption test vector.
    let key: [u8; 32] = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
        0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17,
        0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f,
    ];
    let nonce: [u8; 12] = [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x4a, 0x00, 0x00, 0x00, 0x00,
    ];
    let plaintext = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
    let mut buf = plaintext.to_vec();
    aether_net::chacha20_apply(&key, 1, &nonce, &mut buf);
    assert_eq!(
        &buf[0..16],
        &[
            0x6e, 0x2e, 0x35, 0x9a, 0x25, 0x68, 0xf9, 0x80,
            0x41, 0xba, 0x07, 0x28, 0xdd, 0x0d, 0x69, 0x81,
        ]
    );
    // Symmetric decrypt restores exact plaintext.
    aether_net::chacha20_apply(&key, 1, &nonce, &mut buf);
    assert_eq!(buf.as_slice(), plaintext.as_slice());
}

#[test]
fn auth_token_and_session_crypto_reject_tamper_expiry_and_replay() {
    let token = aether_net::AuthToken::issue("secret-123", "Alice", 1_000, 60, 77);
    assert!(token.verify("secret-123", 1_050));
    assert!(!token.verify("secret-123", 1_061), "expired token rejected");
    assert!(!token.verify("wrong-secret", 1_010), "wrong secret rejected");

    let mut tampered = token.clone();
    tampered.peer_name = "Mallory".to_string();
    assert!(!tampered.verify("secret-123", 1_010));

    let crypto = aether_net::SessionCrypto::from_shared_secret("aether-room-key");
    let mut replay = aether_net::ReplayWindow::new();
    let msg = b"replicating player transform";
    let env = crypto.encrypt_payload(10, msg);

    let (seq, dec) = crypto
        .decrypt_payload(&env, Some(&mut replay))
        .expect("decrypt fresh");
    assert_eq!(seq, 10);
    assert_eq!(dec, msg);
    assert!(crypto.decrypt_payload(&env, Some(&mut replay)).is_err(), "replay rejected");

    let mut bad = env.clone();
    let last = bad.len() - 1;
    bad[last] ^= 0xFF;
    assert!(crypto.decrypt_payload(&bad, None).is_err(), "tampered MAC rejected");

    // Backward-compatible RON deserialization without security field.
    let legacy_ron = "(transport: UdpReliable, topology: DedicatedServer)";
    let cfg: NetSessionConfig = ron::from_str(legacy_ron).expect("legacy net.ron parses");
    assert!(!cfg.security.enabled);
}

#[test]
fn stun_ipv4_ipv6_round_trip_and_loopback_udp_relay() {
    let tx_id: [u8; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let req = aether_net::build_stun_binding_request(tx_id);
    assert_eq!(req.len(), 20);
    assert_eq!(&req[8..20], &tx_id);

    let v4_addr: std::net::SocketAddr = "203.0.113.42:54321".parse().unwrap();
    let v4_resp = aether_net::build_stun_binding_response(tx_id, v4_addr);
    assert_eq!(aether_net::parse_stun_binding_response(&v4_resp, &tx_id).unwrap(), v4_addr);

    let v6_addr: std::net::SocketAddr = "[2001:db8::42]:40000".parse().unwrap();
    let v6_resp = aether_net::build_stun_binding_response(tx_id, v6_addr);
    assert_eq!(aether_net::parse_stun_binding_response(&v6_resp, &tx_id).unwrap(), v6_addr);

    // Real loopback UDP relay forwarding between Peer(1) and Peer(2).
    let mut relay = aether_net::UdpRelayServer::bind("127.0.0.1:0").expect("bind relay");
    let relay_addr = relay.local_addr();
    let sock_a = std::net::UdpSocket::bind("127.0.0.1:0").expect("bind peer A");
    let sock_b = std::net::UdpSocket::bind("127.0.0.1:0").expect("bind peer B");
    sock_a.set_nonblocking(true).unwrap();
    sock_b.set_nonblocking(true).unwrap();

    sock_a.send_to(&aether_net::encode_relay_register(PeerId(1)), relay_addr).unwrap();
    sock_b.send_to(&aether_net::encode_relay_register(PeerId(2)), relay_addr).unwrap();
    for _ in 0..10 {
        relay.poll();
        if relay.peer_count() == 2 {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(relay.peer_count(), 2);

    let fwd = aether_net::encode_relay_forward(PeerId(1), PeerId(2), b"hello relay");
    sock_a.send_to(&fwd, relay_addr).unwrap();
    let mut buf = [0u8; 256];
    let mut got = None;
    for _ in 0..20 {
        relay.poll();
        if let Ok((len, _)) = sock_b.recv_from(&mut buf) {
            got = Some(buf[..len].to_vec());
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    let received = got.expect("peer B should receive relayed datagram");
    let (from, to, payload) = aether_net::decode_relay_forward(&received).unwrap();
    assert_eq!(from, PeerId(1));
    assert_eq!(to, PeerId(2));
    assert_eq!(payload, b"hello relay");
    assert_eq!(relay.forwarded_packets(), 1);
}
