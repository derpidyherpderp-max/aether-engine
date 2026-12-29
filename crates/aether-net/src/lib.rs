//! Aether Engine multiplayer networking, delta replication, client prediction,
//! lag compensation, and concurrent collaborative editing (`Co-Dev`).

pub mod codev;
pub mod error;
pub mod multi_pie;
pub mod nat;
pub mod prediction;
pub mod protocol;
pub mod replication;
pub mod rpc;
pub mod security;
pub mod transport;

pub use codev::{
    peer_color, CoDevChatEntry, CoDevOp, CoDevPing, CoDevRole, CoDevSession, PeerPresence,
    StampedCoDevOp,
};
pub use error::NetError;
pub use multi_pie::{MultiPiePeerSnapshot, MultiPieSession};
pub use nat::{
    build_stun_binding_request, build_stun_binding_response, decode_relay_forward,
    encode_relay_forward, encode_relay_register, parse_stun_binding_response, HolePunchCoordinator,
    NatStatus, UdpRelayServer, RELAY_MAGIC, STUN_MAGIC_COOKIE,
};
pub use prediction::{
    simulate_kinematic_step, HitboxEntry, KinematicState, LagCompHitRequest, LagCompHitResult,
    LagCompensator, PlayerInputCmd, PredictedEntityController, ReconciliationReport,
    ServerInputAck, WorldHitboxFrame,
};
pub use protocol::{
    decode_packet, encode_packet, seq_more_recent, ChannelKind, NetMessage, NetworkTopology,
    PacketHeader, PeerId, ReliabilityTracker, TransportMode, AETHNET_MAGIC,
    AETHNET_PROTOCOL_VERSION, CODEV_CHUNK_SIZE, PACKET_HEADER_SIZE,
};
pub use replication::{
    EntityDelta, EntityNetState, ReplicatedValue, ReplicationServer, SnapshotBuffer, WorldSnapshot,
};
pub use rpc::{RpcCall, RpcLogEntry, RpcPermission, RpcReliability, RpcRouter, RpcTarget};
pub use security::{
    chacha20_apply, constant_time_eq, hmac_sha256, sha256, AuthToken, ReplayWindow, SessionCrypto,
    SessionSecurityConfig, AENC_HEADER_SIZE, AENC_MAGIC, AENC_TAG_SIZE,
};
pub use transport::{NetEmulationConfig, NetSessionConfig, NetStats, UdpEndpoint};
