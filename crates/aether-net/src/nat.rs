//! Pure-Rust RFC 5389 STUN codec, NAT traversal coordination, and `ARLY` UDP relay server.

use std::collections::HashMap;
use std::io::ErrorKind;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, UdpSocket};

use crate::error::NetError;
use crate::protocol::PeerId;
use serde::{Deserialize, Serialize};

/// RFC 5389 STUN magic cookie constant.
pub const STUN_MAGIC_COOKIE: u32 = 0x2112_A442;
const STUN_BINDING_REQUEST: u16 = 0x0001;
const STUN_BINDING_SUCCESS: u16 = 0x0101;
const STUN_ATTR_MAPPED_ADDRESS: u16 = 0x0001;
const STUN_ATTR_XOR_MAPPED_ADDRESS: u16 = 0x0020;

/// Four-byte magic prefix for relayed peer datagrams (`ARLY`).
pub const RELAY_MAGIC: [u8; 4] = *b"ARLY";
const RELAY_REGISTER: u8 = 0x01;
const RELAY_FORWARD: u8 = 0x02;

/// Observed NAT connectivity state for a peer session.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum NatStatus {
    #[default]
    Unknown,
    OpenDirect(SocketAddr),
    HolePunched(SocketAddr),
    Relayed(SocketAddr),
}

/// Builds a 20-byte RFC 5389 STUN Binding Request.
pub fn build_stun_binding_request(tx_id: [u8; 12]) -> [u8; 20] {
    let mut pkt = [0u8; 20];
    pkt[0..2].copy_from_slice(&STUN_BINDING_REQUEST.to_be_bytes());
    pkt[2..4].copy_from_slice(&0u16.to_be_bytes());
    pkt[4..8].copy_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
    pkt[8..20].copy_from_slice(&tx_id);
    pkt
}

/// Builds an RFC 5389 STUN Binding Success Response carrying `XOR-MAPPED-ADDRESS`.
pub fn build_stun_binding_response(tx_id: [u8; 12], mapped: SocketAddr) -> Vec<u8> {
    let cookie_bytes = STUN_MAGIC_COOKIE.to_be_bytes();
    let xport = mapped.port() ^ ((STUN_MAGIC_COOKIE >> 16) as u16);

    let attr_val_len: u16 = match mapped.ip() {
        IpAddr::V4(_) => 8,
        IpAddr::V6(_) => 20,
    };
    let attr_total_len: u16 = 4 + attr_val_len;

    let mut out = Vec::with_capacity(20 + attr_total_len as usize);
    out.extend_from_slice(&STUN_BINDING_SUCCESS.to_be_bytes());
    out.extend_from_slice(&attr_total_len.to_be_bytes());
    out.extend_from_slice(&cookie_bytes);
    out.extend_from_slice(&tx_id);

    out.extend_from_slice(&STUN_ATTR_XOR_MAPPED_ADDRESS.to_be_bytes());
    out.extend_from_slice(&attr_val_len.to_be_bytes());
    out.push(0); // reserved

    match mapped.ip() {
        IpAddr::V4(v4) => {
            out.push(0x01); // IPv4 family
            out.extend_from_slice(&xport.to_be_bytes());
            let ip_bytes = v4.octets();
            for i in 0..4 {
                out.push(ip_bytes[i] ^ cookie_bytes[i]);
            }
        }
        IpAddr::V6(v6) => {
            out.push(0x02); // IPv6 family
            out.extend_from_slice(&xport.to_be_bytes());
            let ip_bytes = v6.octets();
            let mut xor_pad = [0u8; 16];
            xor_pad[0..4].copy_from_slice(&cookie_bytes);
            xor_pad[4..16].copy_from_slice(&tx_id);
            for i in 0..16 {
                out.push(ip_bytes[i] ^ xor_pad[i]);
            }
        }
    }
    out
}

/// Parses an RFC 5389 STUN Binding Success Response, preferring `XOR-MAPPED-ADDRESS` over `MAPPED-ADDRESS`.
pub fn parse_stun_binding_response(
    bytes: &[u8],
    expected_tx_id: &[u8; 12],
) -> Result<SocketAddr, NetError> {
    if bytes.len() < 20 {
        return Err(NetError::InvalidPacket("STUN response shorter than 20 bytes".to_string()));
    }
    let msg_type = u16::from_be_bytes([bytes[0], bytes[1]]);
    if msg_type != STUN_BINDING_SUCCESS {
        return Err(NetError::InvalidPacket(format!(
            "unexpected STUN message type 0x{msg_type:04x}"
        )));
    }
    let msg_len = u16::from_be_bytes([bytes[2], bytes[3]]) as usize;
    let cookie = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if cookie != STUN_MAGIC_COOKIE {
        return Err(NetError::InvalidPacket("invalid STUN magic cookie".to_string()));
    }
    if &bytes[8..20] != expected_tx_id {
        return Err(NetError::InvalidPacket("STUN transaction ID mismatch".to_string()));
    }
    let end = 20usize
        .checked_add(msg_len)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| NetError::InvalidPacket("STUN message length out of bounds".to_string()))?;

    let cookie_bytes = STUN_MAGIC_COOKIE.to_be_bytes();
    let mut mapped_fallback = None;
    let mut pos = 20usize;

    while pos + 4 <= end {
        let attr_type = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]);
        let attr_len = u16::from_be_bytes([bytes[pos + 2], bytes[pos + 3]]) as usize;
        pos += 4;
        if pos + attr_len > end {
            return Err(NetError::InvalidPacket("STUN attribute exceeds packet bounds".to_string()));
        }
        let val = &bytes[pos..pos + attr_len];
        let padded = (attr_len + 3) & !3;
        pos = (pos + padded).min(end);

        if attr_type == STUN_ATTR_XOR_MAPPED_ADDRESS {
            return decode_stun_addr(val, true, &cookie_bytes, expected_tx_id);
        } else if attr_type == STUN_ATTR_MAPPED_ADDRESS {
            mapped_fallback = Some(decode_stun_addr(val, false, &cookie_bytes, expected_tx_id)?);
        }
    }

    mapped_fallback
        .ok_or_else(|| NetError::InvalidPacket("STUN response missing mapped address".to_string()))
}

fn decode_stun_addr(
    val: &[u8],
    xored: bool,
    cookie_bytes: &[u8; 4],
    tx_id: &[u8; 12],
) -> Result<SocketAddr, NetError> {
    if val.len() < 4 {
        return Err(NetError::InvalidPacket("STUN address attribute too short".to_string()));
    }
    let family = val[1];
    let raw_port = u16::from_be_bytes([val[2], val[3]]);
    let port = if xored {
        raw_port ^ ((STUN_MAGIC_COOKIE >> 16) as u16)
    } else {
        raw_port
    };
    match family {
        0x01 if val.len() >= 8 => {
            let mut octets = [val[4], val[5], val[6], val[7]];
            if xored {
                for i in 0..4 {
                    octets[i] ^= cookie_bytes[i];
                }
            }
            Ok(SocketAddr::new(IpAddr::V4(Ipv4Addr::from(octets)), port))
        }
        0x02 if val.len() >= 20 => {
            let mut octets = [0u8; 16];
            octets.copy_from_slice(&val[4..20]);
            if xored {
                let mut xor_pad = [0u8; 16];
                xor_pad[0..4].copy_from_slice(cookie_bytes);
                xor_pad[4..16].copy_from_slice(tx_id);
                for i in 0..16 {
                    octets[i] ^= xor_pad[i];
                }
            }
            Ok(SocketAddr::new(IpAddr::V6(Ipv6Addr::from(octets)), port))
        }
        other => Err(NetError::InvalidPacket(format!(
            "unsupported STUN address family 0x{other:02x}"
        ))),
    }
}

/// Tracks peer NAT hole-punching candidates and retry cadence.
#[derive(Clone, Debug, Default)]
pub struct HolePunchCoordinator {
    pub local_public: Option<SocketAddr>,
    pub candidates: HashMap<PeerId, Vec<SocketAddr>>,
    pub attempts: HashMap<PeerId, u32>,
    pub statuses: HashMap<PeerId, NatStatus>,
}

impl HolePunchCoordinator {
    /// Creates an empty hole-punch coordinator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a remote peer's reflexive/local candidate endpoints.
    pub fn add_candidate(&mut self, peer: PeerId, addr: SocketAddr) {
        let list = self.candidates.entry(peer).or_default();
        if !list.contains(&addr) {
            list.push(addr);
        }
        self.statuses.entry(peer).or_insert(NatStatus::Unknown);
    }

    /// Records a punch attempt and returns candidate addresses to probe.
    pub fn next_punch_targets(&mut self, peer: PeerId, max_attempts: u32) -> Vec<SocketAddr> {
        let count = self.attempts.entry(peer).or_insert(0);
        if *count >= max_attempts {
            return Vec::new();
        }
        *count += 1;
        self.candidates.get(&peer).cloned().unwrap_or_default()
    }

    /// Marks direct connectivity established via hole punching.
    pub fn mark_punched(&mut self, peer: PeerId, addr: SocketAddr) {
        self.statuses.insert(peer, NatStatus::HolePunched(addr));
    }

    /// Falls back to relay connectivity for `peer`.
    pub fn mark_relayed(&mut self, peer: PeerId, relay_addr: SocketAddr) {
        self.statuses.insert(peer, NatStatus::Relayed(relay_addr));
    }
}

/// Encodes an `ARLY` peer registration packet for [`UdpRelayServer`].
pub fn encode_relay_register(peer_id: PeerId) -> Vec<u8> {
    let mut out = Vec::with_capacity(13);
    out.extend_from_slice(&RELAY_MAGIC);
    out.push(RELAY_REGISTER);
    out.extend_from_slice(&peer_id.0.to_le_bytes());
    out
}

/// Encodes an `ARLY` forwarded payload envelope targeting `target_peer`.
pub fn encode_relay_forward(from_peer: PeerId, target_peer: PeerId, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(21 + payload.len());
    out.extend_from_slice(&RELAY_MAGIC);
    out.push(RELAY_FORWARD);
    out.extend_from_slice(&from_peer.0.to_le_bytes());
    out.extend_from_slice(&target_peer.0.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

/// Decodes a relayed `ARLY` forwarded payload envelope into `(from_peer, target_peer, payload)`.
pub fn decode_relay_forward(bytes: &[u8]) -> Result<(PeerId, PeerId, &[u8]), NetError> {
    if bytes.len() < 21 || bytes[0..4] != RELAY_MAGIC || bytes[4] != RELAY_FORWARD {
        return Err(NetError::InvalidPacket("invalid ARLY forward packet".to_string()));
    }
    let from = u64::from_le_bytes([
        bytes[5], bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11], bytes[12],
    ]);
    let target = u64::from_le_bytes([
        bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18], bytes[19], bytes[20],
    ]);
    Ok((PeerId(from), PeerId(target), &bytes[21..]))
}

/// Non-blocking UDP relay server forwarding `ARLY` datagrams between registered peers
/// when symmetric NAT blocks direct hole punching.
pub struct UdpRelayServer {
    socket: UdpSocket,
    local_addr: SocketAddr,
    peers: HashMap<PeerId, SocketAddr>,
    recv_buf: Vec<u8>,
    forwarded_packets: u64,
}

impl UdpRelayServer {
    /// Binds a non-blocking UDP relay socket on `addr`.
    pub fn bind(addr: &str) -> Result<Self, NetError> {
        let socket = UdpSocket::bind(addr)?;
        socket.set_nonblocking(true)?;
        let local_addr = socket.local_addr()?;
        Ok(Self {
            socket,
            local_addr,
            peers: HashMap::new(),
            recv_buf: vec![0u8; 65_535],
            forwarded_packets: 0,
        })
    }

    /// Returns the relay server's local socket address.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Returns the number of registered peers.
    pub fn peer_count(&self) -> usize {
        self.peers.len()
    }

    /// Returns total datagrams forwarded.
    pub fn forwarded_packets(&self) -> u64 {
        self.forwarded_packets
    }

    /// Drains pending relay control and forward packets, returning the number forwarded this tick.
    pub fn poll(&mut self) -> usize {
        let mut forwarded = 0usize;
        loop {
            match self.socket.recv_from(&mut self.recv_buf) {
                Ok((len, src)) => {
                    if len < 5 || self.recv_buf[0..4] != RELAY_MAGIC {
                        continue;
                    }
                    match self.recv_buf[4] {
                        RELAY_REGISTER if len >= 13 => {
                            let mut id_bytes = [0u8; 8];
                            id_bytes.copy_from_slice(&self.recv_buf[5..13]);
                            self.peers.insert(PeerId(u64::from_le_bytes(id_bytes)), src);
                        }
                        RELAY_FORWARD if len >= 21 => {
                            let mut id_bytes = [0u8; 8];
                            id_bytes.copy_from_slice(&self.recv_buf[13..21]);
                            let target = PeerId(u64::from_le_bytes(id_bytes));
                            if let Some(&dest_addr) = self.peers.get(&target) {
                                if self.socket.send_to(&self.recv_buf[..len], dest_addr).is_ok() {
                                    self.forwarded_packets += 1;
                                    forwarded += 1;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                Err(err)
                    if err.kind() == ErrorKind::WouldBlock
                        || err.kind() == ErrorKind::Interrupted
                        || err.kind() == ErrorKind::ConnectionReset =>
                {
                    break;
                }
                Err(err) => {
                    tracing::warn!("relay recv_from error on {}: {err}", self.local_addr);
                    break;
                }
            }
        }
        forwarded
    }
}
