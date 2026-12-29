# Multiplayer Netcode & Live Concurrent Co-Dev Editing

[← Back to Documentation Portal](../index.html)

`crates/aether-net` is a pure-Rust networking and collaborative editing stack implementing binary `ANET` v1 UDP framing, LZ4 + CRC32 compression/integrity, wrap-safe ACK bitmasks with Karn-safe RTT estimation, delta replication with spatial interest culling, authority-checked RPCs, client-side prediction & reconciliation, 120-frame lag compensation, **Multi-Client PIE**, and **live Concurrent Co-Dev Editing**.

Open the Studio **Net & Co-Dev Lab** directly:

```bash
cargo run --release -p aether-editor -- \
  --scene examples/showcase/assets/scenes/demo_world.aether.ron \
  --focus-tab net
```

---

## 1. Wire Protocol (`ANET` v1 Framing — `src/protocol.rs`)

| Constant | Value | Purpose |
| :--- | :--- | :--- |
| `AETHNET_MAGIC` | `*b"ANET"` | 4-byte protocol magic header |
| `AETHNET_PROTOCOL_VERSION` | `1` (`u16`) | Rejects incompatible peers (`NetError::ProtocolVersionMismatch`) |
| `PACKET_HEADER_SIZE` | `28` bytes | Fixed little-endian packet header |
| `CODEV_CHUNK_SIZE` | `900` bytes | Scene-sync chunk payload sized safely below typical ~1200 B UDP MTU |

### Header Layout (`PacketHeader`)

`magic` (`[u8; 4]`) · `version` (`u16`) · `channel` (`ChannelKind`: `Unreliable`, `UnreliableSequenced`, `ReliableOrdered`) · `seq` (`u32`) · `ack` (`u32`) · `ack_bits` (`u32`) · `compressed` (`bool`) · `payload_len` (`u32`) · `crc32` (`u32`).

- **Automatic LZ4 + CRC32:** `encode_packet` serializes `NetMessage` via RON, applies `lz4_flex::block::compress_prepend_size` automatically when payload size exceeds **256 bytes** (only if compressed output is smaller), and computes `crc32fast` over the transmitted payload bytes.
- **Modes & Topologies:** `TransportMode` (`UdpReliable`, `QuicDatagram`, `WebTransport`) and `NetworkTopology` (`DedicatedServer`, `ListenServer`, `Client`, `PeerToPeerMesh`).
- **Special Peers:** `PeerId::SERVER = PeerId(0)`, `PeerId::BROADCAST = PeerId(u64::MAX)`.

### Reliability Tracker (`ReliabilityTracker`)

- Sequence generation with wrap-safe `seq_more_recent` comparison.
- **32-bit ACK bitmask** (`ack`, `ack_bits`) piggybacked on every outbound header.
- **Karn-safe EWMA RTT** (`rtt_ms()`) ignoring retransmitted samples so RTT estimates never skew.
- **RTO Retransmission:** `collect_retransmits(now_ms, rto_ms)` resends unacknowledged reliable packets automatically.

---

## 2. Non-Blocking UDP & Deterministic WAN Emulation (`src/transport.rs`)

`UdpEndpoint` wraps a non-blocking `std::net::UdpSocket` with a deterministic LCG PRNG fault-injection queue (`NetEmulationConfig`):

| Preset | Purpose |
| :--- | :--- |
| `NetEmulationConfig::lan()` | Low-latency LAN baseline |
| `NetEmulationConfig::broadband()` | Typical internet latency & mild jitter |
| `NetEmulationConfig::poor_wifi()` | Higher jitter and packet loss |
| `NetEmulationConfig::stress_test()` | Heavy latency, loss, and packet duplication |

Runtime telemetry is exposed via `NetStats` (`rtt_ms`, `tx_bytes_per_sec`, `rx_bytes_per_sec`, `packets_sent`, `packets_received`, `packets_dropped_emu`, `packets_retransmitted`, `active_peers`).

Session presets serialize as **`.net.ron`** (`NetSessionConfig::preset_default_multiplayer()`, e.g., `examples/showcase/assets/net/multiplayer_session.net.ron`, classified as `AssetKind::NetConfig`).

---

## 3. Delta Replication, Interest Culling & `SnapshotBuffer` (`src/replication.rs`)

Scene entities opt into replication via `crates/aether-scene` components:

- **`NetworkIdentity`:** `net_id`, `owner_peer`, `authority` (`NetworkAuthority::Server` / `ClientOwned` / `SharedCoDev`), `replicate_transform`, `relevance_radius`.
- **`NetworkSyncState`:** `interpolate`, `predict_local`, `send_rate_hz` (clamped `1..=120`).

### Server Side (`ReplicationServer`)

- Tracks authoritative `EntityNetState` values across a tick history ring and per-client `last_acked_tick`.
- `build_snapshot_for_peer(peer_id) -> WorldSnapshot` emits compact `EntityDelta` records (changed transform/name/properties or `removed: true`) filtered by per-peer **spatial interest radius** (handling both culling and re-entry cleanly).
- `sync_from_scene(&mut scene)` and `apply_snapshot_to_scene(&mut scene, &snap)` integrate directly with `aether_scene::Scene` (matching by `EntityGuid` or `net_id`).

### Client Side (`SnapshotBuffer`)

- Buffers incoming `WorldSnapshot` frames with configurable `interp_delay_ms` (default **`100.0 ms`**).
- `sample_entity(guid, render_time_ms)` smoothly interpolates using **`Vec3::lerp`** + **`Quat::slerp`**, with bounded extrapolation up to **`150.0 ms`** when packets arrive late.

---

## 4. Authority-Validated RPCs (`src/rpc.rs`)

- **Targets (`RpcTarget`):** `Server`, `AllClients`, `Client(PeerId)`, `Others`.
- **Reliability (`RpcReliability`):** `ReliableOrdered`, `Unreliable`.
- **Permissions (`RpcPermission`):** `AnyClient`, `OwnerOnly`, `ServerOnly`.
- `RpcRouter::validate_and_route(...)` rejects unauthorized callers (`NetError::UnauthorizedRpc`) or unregistered methods (`NetError::UnknownRpc`) and logs the last **64** calls in `RpcLogEntry` for Studio inspection.

---

## 5. Client-Side Prediction, Reconciliation & Lag Compensation (`src/prediction.rs`)

### Prediction & Reconciliation

- Shared deterministic physics step: `simulate_kinematic_step(state: &mut KinematicState, input: &PlayerInputCmd)`.
- `PredictedEntityController` buffers pending `PlayerInputCmd` commands, predicts locally, and on `ServerInputAck` calls `reconcile(ack, threshold_m) -> ReconciliationReport` — resetting to the authoritative state and **replaying unacknowledged inputs** when error exceeds the threshold.

### 120-Frame Server Lag Compensation (`LagCompensator`)

- Stores a **120-frame ring** of `WorldHitboxFrame` (`HitboxEntry` peer AABBs).
- Default anti-cheat rewind cap: `max_rewind_ms = 500.0`.
- `evaluate_shot(req: LagCompHitRequest, current_server_time_ms) -> LagCompHitResult` clamps rewind depth, linearly interpolates historical hitbox positions, and runs a slab ray–AABB intersection test.

---

## 6. Multi-Client PIE & Standalone Runtime CLI

Launch an embedded loopback UDP session (**1 Server + 2..=4 Clients**) directly inside Aether Studio (**Net & Co-Dev** tab or **Multiplayer & Co-Dev** layout), or headless/windowed via `aether-runtime`:

```bash
# Embedded Multi-Client PIE (2..=4 clients over loopback UDP with broadband emulation)
cargo run --release -p aether-runtime -- \
  --scene examples/showcase/assets/scenes/demo_world.aether.ron \
  --render-path deferred \
  --net-multi-pie 2

# Dedicated authoritative server
cargo run --release -p aether-runtime -- \
  --scene examples/showcase/assets/scenes/demo_world.aether.ron \
  --net-server 127.0.0.1:7777

# Connected runtime client
cargo run --release -p aether-runtime -- \
  --scene examples/showcase/assets/scenes/demo_world.aether.ron \
  --net-client 127.0.0.1:7777
```

`MultiPieSession` (`src/multi_pie.rs`) lets you toggle WAN emulation presets, enable/disable prediction and lag compensation live, inspect per-peer `MultiPiePeerSnapshot` radar positions (server vs predicted vs interpolated), trigger demo RPCs, and fire lag-compensated shots inspecting the rewound ghost hitbox.

---

## 7. Live Concurrent Co-Dev Editing (`src/codev.rs`)

Multiple designers and engineers can edit the same scene concurrently over UDP via `CoDevSession`:

- **Roles (`CoDevRole`):** `Offline`, `Host`, `Client` (`host(bind_addr, display_name)` / `join(server_addr, display_name)`).
- **Lamport LWW Conflict Resolution:** Every `CoDevOp` (`SpawnEntity`, `DeleteEntity`, `SetTransform`, `SetName`, `SetMaterialColor`, `LockEntity`, `UnlockEntity`, `PingWorld`, `ChatMessage`) is wrapped in `StampedCoDevOp { lamport, peer_id, op }`. Concurrent out-of-order edits converge identically across all peers using `(lamport, peer_id)` Last-Write-Wins ordering per `(EntityGuid, field)`.
- **Chunked 900 B Late-Join Scene Sync:** Full `.aether.ron` scenes are serialized, sliced into `CODEV_CHUNK_SIZE = 900` byte `CoDevSceneChunk` packets, and reassembled on late joiners so new teammates immediately sync the live scene safely below UDP MTU.
- **Soft Entity Locks:** `lock_entity` / `unlock_entity` prevent accidental concurrent overwrites; locked entities display collaborator dots/badges in the Studio Outliner.
- **Presence, 3D World Pings & Chat:** Broadcasts `PeerPresence` camera poses/selections, decaying `CoDevPing` pins directly inside the 3D Viewport, and `CoDevChatEntry` team messages.

### Try Co-Dev in 30 Seconds inside Aether Studio

1. Switch layout to **Multiplayer & Co-Dev** (or press `F1` → *Open Net & Co-Dev*).
2. Click **`+ Demo Co-Dev Peer`** to spawn a real loopback UDP teammate (`Alex`) who locks an entity, pings the 3D viewport, and sends chat messages.
3. Click **`Start Multi-Client PIE`**, drag the WAN latency/loss sliders, and click **`Fire Lag-Comp Shot`** to inspect the rewind ray and ghost hitbox on the radar.
