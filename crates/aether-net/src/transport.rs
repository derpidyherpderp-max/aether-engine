//! Non-blocking UDP transport, deterministic network emulation, stats, and session configuration.

use crate::error::NetError;
use crate::protocol::{NetworkTopology, TransportMode};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::ErrorKind;
use std::net::{SocketAddr, UdpSocket};
use std::path::Path;

/// Synthetic latency, jitter, packet loss, and duplication settings for testing under WAN conditions.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NetEmulationConfig {
    pub enabled: bool,
    pub latency_ms: f32,
    pub jitter_ms: f32,
    pub packet_loss_pct: f32,
    pub duplicate_pct: f32,
}

impl NetEmulationConfig {
    /// Clean local area network preset (2 ms latency, no loss).
    pub fn lan() -> Self {
        Self {
            enabled: true,
            latency_ms: 2.0,
            jitter_ms: 0.5,
            packet_loss_pct: 0.0,
            duplicate_pct: 0.0,
        }
    }

    /// Typical residential broadband preset (35 ms one-way latency, 0.5% loss).
    pub fn broadband() -> Self {
        Self {
            enabled: true,
            latency_ms: 35.0,
            jitter_ms: 8.0,
            packet_loss_pct: 0.5,
            duplicate_pct: 0.1,
        }
    }

    /// Degraded Wi-Fi preset (85 ms latency, 28 ms jitter, 3% loss).
    pub fn poor_wifi() -> Self {
        Self {
            enabled: true,
            latency_ms: 85.0,
            jitter_ms: 28.0,
            packet_loss_pct: 3.0,
            duplicate_pct: 1.0,
        }
    }

    /// Heavy WAN stress-test preset (150 ms latency, 45 ms jitter, 8% loss).
    pub fn stress_test() -> Self {
        Self {
            enabled: true,
            latency_ms: 150.0,
            jitter_ms: 45.0,
            packet_loss_pct: 8.0,
            duplicate_pct: 2.5,
        }
    }

    /// Returns a copy with latency, jitter, loss, and duplication scaled for symmetric
    /// bidirectional simulation so combined round-trip metrics approximate `self`.
    pub(crate) fn split_bidirectional(&self) -> Self {
        if !self.enabled {
            return *self;
        }
        Self {
            enabled: true,
            latency_ms: self.latency_ms * 0.5,
            jitter_ms: self.jitter_ms * 0.5,
            packet_loss_pct: self.packet_loss_pct * 0.5,
            duplicate_pct: self.duplicate_pct * 0.5,
        }
    }
}

/// Live telemetry counters for a network endpoint.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NetStats {
    pub rtt_ms: f32,
    pub tx_bytes_per_sec: f32,
    pub rx_bytes_per_sec: f32,
    pub packets_sent: u64,
    pub packets_received: u64,
    pub packets_dropped_emu: u64,
    pub packets_retransmitted: u64,
    pub active_peers: usize,
}

#[derive(Clone, Debug)]
struct DelayedOutbound {
    deliver_at_ms: u64,
    addr: SocketAddr,
    bytes: Vec<u8>,
}

/// Simple deterministic 64-bit LCG pseudo-random generator for reproducible emulation.
#[derive(Clone, Debug)]
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.state
    }

    /// Returns a value uniformly distributed in `[0.0, 1.0)`.
    fn next_unit_f32(&mut self) -> f32 {
        let top24 = (self.next_u64() >> 40) as u32;
        (top24 as f32) / ((1u32 << 24) as f32)
    }
}

/// Non-blocking UDP socket wrapped with deterministic WAN emulation and bandwidth telemetry.
pub struct UdpEndpoint {
    socket: UdpSocket,
    local_addr: SocketAddr,
    emulation: NetEmulationConfig,
    rng: DeterministicRng,
    outbound: Vec<DelayedOutbound>,
    stats: NetStats,
    window_start_ms: u64,
    window_tx_bytes: u64,
    window_rx_bytes: u64,
    recv_buf: Vec<u8>,
}

impl UdpEndpoint {
    /// Binds a non-blocking UDP socket to `addr`.
    pub fn bind(addr: &str) -> Result<Self, NetError> {
        let socket = UdpSocket::bind(addr)?;
        socket.set_nonblocking(true)?;
        let local_addr = socket.local_addr()?;
        let seed = 0xA37E_2026_u64 ^ u64::from(local_addr.port()).wrapping_mul(0x9E37_79B9);
        Ok(Self {
            socket,
            local_addr,
            emulation: NetEmulationConfig::default(),
            rng: DeterministicRng::new(seed),
            outbound: Vec::new(),
            stats: NetStats::default(),
            window_start_ms: 0,
            window_tx_bytes: 0,
            window_rx_bytes: 0,
            recv_buf: vec![0u8; 65_535],
        })
    }

    /// Returns the local bound socket address.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Replaces the endpoint's emulation parameters.
    pub fn set_emulation(&mut self, cfg: NetEmulationConfig) {
        self.emulation = cfg;
    }

    /// Returns the current emulation configuration.
    pub fn emulation(&self) -> NetEmulationConfig {
        self.emulation
    }

    /// Queues or immediately transmits `bytes` to `addr`, applying emulation when enabled.
    pub fn send_to(&mut self, addr: SocketAddr, bytes: Vec<u8>, now_ms: u64) {
        if !self.emulation.enabled {
            self.send_raw(addr, &bytes);
            return;
        }

        let loss_prob = (self.emulation.packet_loss_pct / 100.0).clamp(0.0, 1.0);
        if loss_prob > 0.0 && self.rng.next_unit_f32() < loss_prob {
            self.stats.packets_dropped_emu += 1;
            return;
        }

        let delay = self.sample_delay_ms();
        let deliver_at_ms = now_ms.saturating_add(delay);

        let dup_prob = (self.emulation.duplicate_pct / 100.0).clamp(0.0, 1.0);
        let duplicate = dup_prob > 0.0 && self.rng.next_unit_f32() < dup_prob;
        if duplicate {
            let extra = self.sample_delay_ms();
            self.outbound.push(DelayedOutbound {
                deliver_at_ms: now_ms.saturating_add(extra),
                addr,
                bytes: bytes.clone(),
            });
        }

        self.outbound.push(DelayedOutbound {
            deliver_at_ms,
            addr,
            bytes,
        });
    }

    /// Transmits all queued outbound packets whose scheduled delivery time has passed.
    pub fn flush_outbound(&mut self, now_ms: u64) {
        if self.outbound.is_empty() {
            return;
        }

        let mut remaining = Vec::new();
        let queued = std::mem::take(&mut self.outbound);
        for packet in queued {
            if now_ms >= packet.deliver_at_ms {
                self.send_raw(packet.addr, &packet.bytes);
            } else {
                remaining.push(packet);
            }
        }
        self.outbound = remaining;
    }

    /// Drains all currently readable UDP datagrams after flushing due outbound packets.
    pub fn poll_recv(&mut self, now_ms: u64) -> Vec<(SocketAddr, Vec<u8>)> {
        self.flush_outbound(now_ms);
        let mut received = Vec::new();
        loop {
            match self.socket.recv_from(&mut self.recv_buf) {
                Ok((len, src)) => {
                    self.stats.packets_received += 1;
                    self.window_rx_bytes += len as u64;
                    received.push((src, self.recv_buf[..len].to_vec()));
                }
                Err(err)
                    if err.kind() == ErrorKind::WouldBlock
                        || err.kind() == ErrorKind::Interrupted
                        || err.kind() == ErrorKind::ConnectionReset =>
                {
                    break;
                }
                Err(err) => {
                    tracing::warn!("udp recv_from error on {}: {err}", self.local_addr);
                    break;
                }
            }
        }
        received
    }

    /// Returns a snapshot of current endpoint statistics.
    pub fn stats(&self) -> NetStats {
        self.stats
    }

    /// Updates the smoothed RTT metric displayed in [`NetStats`].
    pub fn note_rtt(&mut self, rtt_ms: f32) {
        if !rtt_ms.is_finite() || rtt_ms < 0.0 {
            return;
        }
        if self.stats.rtt_ms <= 0.0 {
            self.stats.rtt_ms = rtt_ms;
        } else {
            self.stats.rtt_ms = self.stats.rtt_ms * 0.85 + rtt_ms * 0.15;
        }
    }

    /// Records the number of currently active remote peers.
    pub fn set_active_peers(&mut self, count: usize) {
        self.stats.active_peers = count;
    }

    /// Sets the cumulative retransmitted packet counter on stats telemetry.
    pub fn set_packets_retransmitted(&mut self, count: u64) {
        self.stats.packets_retransmitted = count;
    }

    /// Recomputes TX/RX byte-per-second rates over a rolling window.
    pub fn update_rates(&mut self, now_ms: u64) {
        let elapsed_ms = now_ms.saturating_sub(self.window_start_ms);
        if elapsed_ms >= 500 {
            let secs = elapsed_ms as f32 / 1000.0;
            let tx_rate = self.window_tx_bytes as f32 / secs;
            let rx_rate = self.window_rx_bytes as f32 / secs;
            self.stats.tx_bytes_per_sec = if self.stats.tx_bytes_per_sec <= 0.0 {
                tx_rate
            } else {
                self.stats.tx_bytes_per_sec * 0.5 + tx_rate * 0.5
            };
            self.stats.rx_bytes_per_sec = if self.stats.rx_bytes_per_sec <= 0.0 {
                rx_rate
            } else {
                self.stats.rx_bytes_per_sec * 0.5 + rx_rate * 0.5
            };
            self.window_tx_bytes = 0;
            self.window_rx_bytes = 0;
            self.window_start_ms = now_ms;
        } else if elapsed_ms > 0
            && (self.stats.tx_bytes_per_sec == 0.0 || self.stats.rx_bytes_per_sec == 0.0)
        {
            let secs = elapsed_ms as f32 / 1000.0;
            if self.window_tx_bytes > 0 && self.stats.tx_bytes_per_sec == 0.0 {
                self.stats.tx_bytes_per_sec = self.window_tx_bytes as f32 / secs;
            }
            if self.window_rx_bytes > 0 && self.stats.rx_bytes_per_sec == 0.0 {
                self.stats.rx_bytes_per_sec = self.window_rx_bytes as f32 / secs;
            }
        }
    }

    fn sample_delay_ms(&mut self) -> u64 {
        let base = self.emulation.latency_ms.max(0.0);
        let jitter = self.emulation.jitter_ms.max(0.0);
        let offset = (self.rng.next_unit_f32() * 2.0 - 1.0) * jitter;
        (base + offset).max(0.0).round() as u64
    }

    fn send_raw(&mut self, addr: SocketAddr, bytes: &[u8]) {
        match self.socket.send_to(bytes, addr) {
            Ok(sent) => {
                self.stats.packets_sent += 1;
                self.window_tx_bytes += sent as u64;
            }
            Err(err) if err.kind() == ErrorKind::WouldBlock => {
                tracing::debug!("udp socket would block sending to {addr}; deferring");
                self.outbound.push(DelayedOutbound {
                    deliver_at_ms: 0,
                    addr,
                    bytes: bytes.to_vec(),
                });
            }
            Err(err) => {
                tracing::warn!("udp send_to error to {addr}: {err}");
            }
        }
    }
}

/// RON-serializable configuration describing a multiplayer session (`.net.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NetSessionConfig {
    pub transport: TransportMode,
    pub topology: NetworkTopology,
    pub bind_addr: String,
    pub server_addr: String,
    pub max_peers: usize,
    pub tick_rate_hz: u32,
    pub snapshot_rate_hz: u32,
    pub interp_delay_ms: f64,
    pub max_rewind_ms: f64,
    pub enable_prediction: bool,
    pub enable_lag_compensation: bool,
    pub emulation: NetEmulationConfig,
    #[serde(default)]
    pub security: crate::security::SessionSecurityConfig,
}

impl Default for NetSessionConfig {
    fn default() -> Self {
        Self::preset_default_multiplayer()
    }
}

impl NetSessionConfig {
    /// Returns a sensible default configuration for dedicated/listen multiplayer sessions.
    pub fn preset_default_multiplayer() -> Self {
        Self {
            transport: TransportMode::UdpReliable,
            topology: NetworkTopology::DedicatedServer,
            bind_addr: "127.0.0.1:7777".to_string(),
            server_addr: "127.0.0.1:7777".to_string(),
            max_peers: 16,
            tick_rate_hz: 60,
            snapshot_rate_hz: 20,
            interp_delay_ms: 100.0,
            max_rewind_ms: 500.0,
            enable_prediction: true,
            enable_lag_compensation: true,
            emulation: NetEmulationConfig::default(),
            security: crate::security::SessionSecurityConfig::default(),
        }
    }

    /// Saves this configuration as a pretty-printed RON file.
    pub fn save_ron(&self, path: impl AsRef<Path>) -> Result<(), NetError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let pretty = ron::ser::PrettyConfig::new()
            .depth_limit(usize::MAX)
            .struct_names(false);
        let text = ron::ser::to_string_pretty(self, pretty)
            .map_err(|e| NetError::Serialization(e.to_string()))?;
        fs::write(path, text)?;
        Ok(())
    }

    /// Loads a [`NetSessionConfig`] from a `.net.ron` file on disk.
    pub fn load_ron(path: impl AsRef<Path>) -> Result<Self, NetError> {
        let text = fs::read_to_string(path)?;
        ron::from_str(&text).map_err(|e| NetError::Serialization(e.to_string()))
    }
}
