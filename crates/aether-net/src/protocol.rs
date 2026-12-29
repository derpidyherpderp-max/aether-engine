//! Wire protocol framing, packet codec with LZ4 compression and CRC32, and reliability tracking.

use crate::codev::{PeerPresence, StampedCoDevOp};
use crate::error::NetError;
use crate::prediction::{LagCompHitRequest, LagCompHitResult, PlayerInputCmd, ServerInputAck};
use crate::replication::WorldSnapshot;
use crate::rpc::RpcCall;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::net::SocketAddr;

/// Four-byte magic prefix identifying Aether Engine network packets.
pub const AETHNET_MAGIC: [u8; 4] = *b"ANET";

/// Current wire protocol version.
pub const AETHNET_PROTOCOL_VERSION: u16 = 1;

/// Maximum raw byte size of each chunked `.aether.ron` scene transfer fragment.
pub const CODEV_CHUNK_SIZE: usize = 900;

/// Fixed little-endian header size in bytes.
pub const PACKET_HEADER_SIZE: usize = 28;

/// Payload size threshold above which LZ4 block compression is attempted.
const COMPRESSION_THRESHOLD_BYTES: usize = 256;

/// Maximum safety limit for pending retransmission attempts before dropping a dead packet.
const MAX_RETRANSMIT_ATTEMPTS: u32 = 64;

/// Underlying transport backend selection.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TransportMode {
    #[default]
    UdpReliable,
    QuicDatagram,
    WebTransport,
}

/// High-level networking topology for a session.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NetworkTopology {
    #[default]
    DedicatedServer,
    ListenServer,
    Client,
    PeerToPeerMesh,
}

/// Delivery guarantee channel for a framed packet.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChannelKind {
    #[default]
    Unreliable,
    UnreliableSequenced,
    ReliableOrdered,
}

impl ChannelKind {
    fn to_u8(self) -> u8 {
        match self {
            Self::Unreliable => 0,
            Self::UnreliableSequenced => 1,
            Self::ReliableOrdered => 2,
        }
    }

    fn from_u8(value: u8) -> Result<Self, NetError> {
        match value {
            0 => Ok(Self::Unreliable),
            1 => Ok(Self::UnreliableSequenced),
            2 => Ok(Self::ReliableOrdered),
            other => Err(NetError::InvalidPacket(format!(
                "unknown channel kind byte {other}"
            ))),
        }
    }
}

/// Unique identifier for a connected peer in a session.
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct PeerId(pub u64);

impl PeerId {
    /// Reserved identifier representing the authoritative server or co-dev host.
    pub const SERVER: PeerId = PeerId(0);

    /// Reserved sentinel identifier targeting every connected peer.
    pub const BROADCAST: PeerId = PeerId(u64::MAX);
}

impl fmt::Display for PeerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Peer({})", self.0)
    }
}

/// Fixed little-endian header prepended to every framed packet.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PacketHeader {
    pub magic: [u8; 4],
    pub version: u16,
    pub channel: ChannelKind,
    pub seq: u32,
    pub ack: u32,
    pub ack_bits: u32,
    pub compressed: bool,
    pub payload_len: u32,
    pub crc32: u32,
}

/// All protocol messages exchanged over the wire.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum NetMessage {
    HandshakeReq {
        client_name: String,
        protocol_version: u16,
    },
    HandshakeAck {
        peer_id: PeerId,
        accepted: bool,
        reason: String,
    },
    Heartbeat {
        sent_ms: u64,
    },
    HeartbeatAck {
        echoed_ms: u64,
    },
    Snapshot(WorldSnapshot),
    InputBatch {
        peer_id: PeerId,
        inputs: Vec<PlayerInputCmd>,
    },
    ServerInputAck(ServerInputAck),
    Rpc(RpcCall),
    LagCompHitReq(LagCompHitRequest),
    LagCompHitResp(LagCompHitResult),
    CoDevOp(StampedCoDevOp),
    CoDevPresence(PeerPresence),
    CoDevSceneChunk {
        transfer_id: u64,
        chunk_index: u16,
        total_chunks: u16,
        data: Vec<u8>,
    },
    Disconnect {
        peer_id: PeerId,
        reason: String,
    },
}

/// Serializes `msg` to RON, optionally compresses it with LZ4 when larger than 256 bytes,
/// computes a CRC32 checksum, and prepends a fixed little-endian [`PacketHeader`].
pub fn encode_packet(
    channel: ChannelKind,
    seq: u32,
    ack: u32,
    ack_bits: u32,
    msg: &NetMessage,
) -> Result<Vec<u8>, NetError> {
    let raw_ron = ron::to_string(msg).map_err(|e| NetError::Serialization(e.to_string()))?;
    let raw_bytes = raw_ron.as_bytes();

    let (compressed, payload) = if raw_bytes.len() > COMPRESSION_THRESHOLD_BYTES {
        let compressed_bytes = lz4_flex::block::compress_prepend_size(raw_bytes);
        if compressed_bytes.len() < raw_bytes.len() {
            (true, compressed_bytes)
        } else {
            (false, raw_bytes.to_vec())
        }
    } else {
        (false, raw_bytes.to_vec())
    };

    let payload_len = u32::try_from(payload.len())
        .map_err(|_| NetError::InvalidPacket("payload exceeds u32 length".to_string()))?;
    let crc32 = crc32fast::hash(&payload);

    let mut out = Vec::with_capacity(PACKET_HEADER_SIZE + payload.len());
    out.extend_from_slice(&AETHNET_MAGIC);
    out.extend_from_slice(&AETHNET_PROTOCOL_VERSION.to_le_bytes());
    out.push(channel.to_u8());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&ack.to_le_bytes());
    out.extend_from_slice(&ack_bits.to_le_bytes());
    out.push(u8::from(compressed));
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&crc32.to_le_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Validates framing, version, and CRC32, decompresses if needed, and decodes a [`NetMessage`].
pub fn decode_packet(bytes: &[u8]) -> Result<(PacketHeader, NetMessage), NetError> {
    if bytes.len() < PACKET_HEADER_SIZE {
        return Err(NetError::InvalidPacket(format!(
            "packet too short: {} bytes (minimum {PACKET_HEADER_SIZE})",
            bytes.len()
        )));
    }

    let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if magic != AETHNET_MAGIC {
        return Err(NetError::InvalidPacket(format!("bad magic: {magic:?}")));
    }

    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != AETHNET_PROTOCOL_VERSION {
        return Err(NetError::ProtocolVersionMismatch {
            expected: AETHNET_PROTOCOL_VERSION,
            actual: version,
        });
    }

    let channel = ChannelKind::from_u8(bytes[6])?;
    let seq = u32::from_le_bytes([bytes[7], bytes[8], bytes[9], bytes[10]]);
    let ack = u32::from_le_bytes([bytes[11], bytes[12], bytes[13], bytes[14]]);
    let ack_bits = u32::from_le_bytes([bytes[15], bytes[16], bytes[17], bytes[18]]);
    let compressed = match bytes[19] {
        0 => false,
        1 => true,
        other => {
            return Err(NetError::InvalidPacket(format!(
                "invalid compression flag byte {other}"
            )));
        }
    };
    let payload_len = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    let crc32 = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);

    let expected_total = PACKET_HEADER_SIZE
        .checked_add(payload_len as usize)
        .ok_or_else(|| NetError::InvalidPacket("payload length overflow".to_string()))?;
    if bytes.len() != expected_total {
        return Err(NetError::InvalidPacket(format!(
            "payload length mismatch: header declares {payload_len} bytes, packet has {}",
            bytes.len().saturating_sub(PACKET_HEADER_SIZE)
        )));
    }

    let payload = &bytes[PACKET_HEADER_SIZE..];
    let actual_crc = crc32fast::hash(payload);
    if actual_crc != crc32 {
        return Err(NetError::CrcMismatch {
            expected: crc32,
            actual: actual_crc,
        });
    }

    let raw_bytes = if compressed {
        lz4_flex::block::decompress_size_prepended(payload)
            .map_err(|e| NetError::Compression(e.to_string()))?
    } else {
        payload.to_vec()
    };

    let text = std::str::from_utf8(&raw_bytes)
        .map_err(|e| NetError::Serialization(format!("invalid UTF-8 payload: {e}")))?;
    let msg: NetMessage =
        ron::from_str(text).map_err(|e| NetError::Serialization(e.to_string()))?;

    let header = PacketHeader {
        magic,
        version,
        channel,
        seq,
        ack,
        ack_bits,
        compressed,
        payload_len,
        crc32,
    };
    Ok((header, msg))
}

/// Returns `true` when `a` is strictly newer than `b` in wrapping 32-bit sequence space.
#[inline]
pub fn seq_more_recent(a: u32, b: u32) -> bool {
    a != b && a.wrapping_sub(b) < (1u32 << 31)
}

#[derive(Clone, Debug)]
struct PendingReliablePacket {
    addr: SocketAddr,
    bytes: Vec<u8>,
    sent_ms: u64,
    last_sent_ms: u64,
    attempts: u32,
}

/// Tracks sequence numbers, 32-bit ACK bitmasks, EWMA RTT, and reliable packet retransmissions.
#[derive(Clone, Debug)]
pub struct ReliabilityTracker {
    next_seq: u32,
    remote_seq: u32,
    has_remote: bool,
    ack_bits: u32,
    rtt_ms: f32,
    pending: BTreeMap<u32, PendingReliablePacket>,
    acked_count: u64,
    retransmitted_count: u64,
}

impl Default for ReliabilityTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ReliabilityTracker {
    /// Creates a new tracker starting outbound sequence numbers at `1`.
    pub fn new() -> Self {
        Self {
            next_seq: 1,
            remote_seq: 0,
            has_remote: false,
            ack_bits: 0,
            rtt_ms: 0.0,
            pending: BTreeMap::new(),
            acked_count: 0,
            retransmitted_count: 0,
        }
    }

    /// Allocates and returns the next outbound packet sequence number.
    pub fn next_seq(&mut self) -> u32 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        seq
    }

    /// Returns the current `(ack, ack_bits)` pair to embed into outgoing packet headers.
    pub fn ack_header(&self) -> (u32, u32) {
        (self.remote_seq, self.ack_bits)
    }

    /// Records a newly received remote packet sequence number and updates the 32-bit ACK bitmask.
    ///
    /// Returns `true` if `seq` had not been seen before in the recent 33-packet window.
    pub fn on_packet_received(&mut self, seq: u32) -> bool {
        if !self.has_remote {
            self.has_remote = true;
            self.remote_seq = seq;
            self.ack_bits = 0;
            return true;
        }

        if seq == self.remote_seq {
            return false;
        }

        if seq_more_recent(seq, self.remote_seq) {
            let diff = seq.wrapping_sub(self.remote_seq);
            if diff >= 32 {
                self.ack_bits = 0;
            } else {
                self.ack_bits <<= diff;
            }
            if diff <= 32 {
                self.ack_bits |= 1u32 << (diff - 1);
            }
            self.remote_seq = seq;
            true
        } else {
            let diff = self.remote_seq.wrapping_sub(seq);
            if diff == 0 || diff > 32 {
                return false;
            }
            let mask = 1u32 << (diff - 1);
            let is_new = (self.ack_bits & mask) == 0;
            self.ack_bits |= mask;
            is_new
        }
    }

    /// Stores a serialized reliable packet so it can be retransmitted until acknowledged.
    pub fn record_reliable_sent(
        &mut self,
        seq: u32,
        addr: SocketAddr,
        bytes: Vec<u8>,
        now_ms: u64,
    ) {
        self.pending.insert(
            seq,
            PendingReliablePacket {
                addr,
                bytes,
                sent_ms: now_ms,
                last_sent_ms: now_ms,
                attempts: 1,
            },
        );
    }

    /// Processes an incoming `(ack, ack_bits)` mask, removing acknowledged reliable packets
    /// and updating the EWMA RTT estimate from un-retransmitted samples.
    pub fn on_ack_received(&mut self, ack: u32, ack_bits: u32, now_ms: u64) -> Vec<u32> {
        let mut acked = Vec::new();
        self.ack_single(ack, now_ms, &mut acked);
        for bit in 0..32u32 {
            if (ack_bits & (1u32 << bit)) != 0 {
                let seq = ack.wrapping_sub(bit + 1);
                self.ack_single(seq, now_ms, &mut acked);
            }
        }
        acked
    }

    fn ack_single(&mut self, seq: u32, now_ms: u64, acked: &mut Vec<u32>) {
        if let Some(entry) = self.pending.remove(&seq) {
            if entry.attempts == 1 {
                let sample = now_ms.saturating_sub(entry.sent_ms) as f32;
                self.note_rtt(sample);
            }
            self.acked_count += 1;
            acked.push(seq);
        }
    }

    /// Collects unacknowledged packets whose age since last send exceeds `rto_ms`.
    pub fn collect_retransmits(
        &mut self,
        now_ms: u64,
        rto_ms: u64,
    ) -> Vec<(u32, SocketAddr, Vec<u8>)> {
        let mut due = Vec::new();
        let mut expired = Vec::new();
        for (&seq, entry) in &mut self.pending {
            if now_ms.saturating_sub(entry.last_sent_ms) >= rto_ms {
                if entry.attempts >= MAX_RETRANSMIT_ATTEMPTS {
                    expired.push(seq);
                    continue;
                }
                entry.last_sent_ms = now_ms;
                entry.attempts += 1;
                self.retransmitted_count += 1;
                due.push((seq, entry.addr, entry.bytes.clone()));
            }
        }
        for seq in expired {
            tracing::warn!("dropping reliable packet seq={seq} after max retransmit attempts");
            self.pending.remove(&seq);
        }
        due
    }

    /// Updates the EWMA RTT estimate directly from an external heartbeat sample.
    pub fn note_rtt(&mut self, sample_ms: f32) {
        if !sample_ms.is_finite() || sample_ms < 0.0 {
            return;
        }
        if self.rtt_ms <= 0.0 {
            self.rtt_ms = sample_ms;
        } else {
            self.rtt_ms = self.rtt_ms * 0.875 + sample_ms * 0.125;
        }
    }

    /// Returns the smoothed round-trip time estimate in milliseconds.
    pub fn rtt_ms(&self) -> f32 {
        self.rtt_ms
    }

    /// Returns the total count of acknowledged reliable packets.
    pub fn acked_count(&self) -> u64 {
        self.acked_count
    }

    /// Returns the total count of packet retransmissions performed.
    pub fn retransmitted_count(&self) -> u64 {
        self.retransmitted_count
    }

    /// Returns the number of currently unacknowledged reliable packets.
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Drops all pending reliable packets addressed to `addr`.
    pub fn clear_peer(&mut self, addr: SocketAddr) {
        self.pending.retain(|_, entry| entry.addr != addr);
    }
}
