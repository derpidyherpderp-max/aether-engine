//! Pure-Rust WAN session security: SHA-256, HMAC-SHA256, RFC 8439 ChaCha20,
//! signed expiring auth tokens, sliding replay protection, and `AENC` AEAD-like framing.

use crate::error::NetError;
use serde::{Deserialize, Serialize};

/// Four-byte magic prefix for encrypted session envelopes.
pub const AENC_MAGIC: [u8; 4] = *b"AENC";
/// Header length: `magic (4) + seq (8)`.
pub const AENC_HEADER_SIZE: usize = 12;
/// Truncated HMAC-SHA256 authentication tag size in bytes.
pub const AENC_TAG_SIZE: usize = 16;

/// Session encryption and token-authentication configuration stored in `.net.ron`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SessionSecurityConfig {
    pub enabled: bool,
    pub require_auth_token: bool,
    pub shared_secret: String,
    pub token_ttl_secs: u64,
}

impl Default for SessionSecurityConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            require_auth_token: false,
            shared_secret: "aether-dev-shared-secret".to_string(),
            token_ttl_secs: 300,
        }
    }
}

/// Expiring HMAC-SHA256 authentication token issued to connecting peers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthToken {
    pub peer_name: String,
    pub expires_unix_s: u64,
    pub nonce: u64,
    pub mac: [u8; 32],
}

impl AuthToken {
    /// Issues a signed token valid until `now_unix_s + ttl_secs`.
    pub fn issue(
        secret: &str,
        peer_name: impl Into<String>,
        now_unix_s: u64,
        ttl_secs: u64,
        nonce: u64,
    ) -> Self {
        let peer_name = peer_name.into();
        let expires_unix_s = now_unix_s.saturating_add(ttl_secs);
        let mac = compute_token_mac(secret.as_bytes(), &peer_name, expires_unix_s, nonce);
        Self {
            peer_name,
            expires_unix_s,
            nonce,
            mac,
        }
    }

    /// Verifies token expiration and HMAC signature using constant-time equality.
    pub fn verify(&self, secret: &str, now_unix_s: u64) -> bool {
        if now_unix_s > self.expires_unix_s {
            return false;
        }
        let expected =
            compute_token_mac(secret.as_bytes(), &self.peer_name, self.expires_unix_s, self.nonce);
        constant_time_eq(&self.mac, &expected)
    }
}

fn compute_token_mac(secret: &[u8], peer_name: &str, expires_unix_s: u64, nonce: u64) -> [u8; 32] {
    let mut msg = Vec::with_capacity(peer_name.len() + 24);
    msg.extend_from_slice(b"AETHER_AUTH_V1|");
    msg.extend_from_slice(peer_name.as_bytes());
    msg.push(b'|');
    msg.extend_from_slice(&expires_unix_s.to_le_bytes());
    msg.extend_from_slice(&nonce.to_le_bytes());
    hmac_sha256(secret, &msg)
}

/// 64-bit sliding anti-replay window rejecting duplicate or overly stale sequence numbers.
#[derive(Clone, Debug, Default)]
pub struct ReplayWindow {
    highest: u64,
    bitmap: u64,
    initialized: bool,
}

impl ReplayWindow {
    /// Creates an empty replay window.
    pub fn new() -> Self {
        Self::default()
    }

    /// Checks and records `seq`, returning `true` if fresh and accepted or `false` if replayed/stale.
    pub fn check_and_record(&mut self, seq: u64) -> bool {
        if !self.initialized {
            self.initialized = true;
            self.highest = seq;
            self.bitmap = 1;
            return true;
        }

        if seq > self.highest {
            let shift = seq - self.highest;
            if shift >= 64 {
                self.bitmap = 1;
            } else {
                self.bitmap = (self.bitmap << shift) | 1;
            }
            self.highest = seq;
            true
        } else {
            let diff = self.highest - seq;
            if diff >= 64 {
                return false;
            }
            let mask = 1u64 << diff;
            if (self.bitmap & mask) != 0 {
                return false;
            }
            self.bitmap |= mask;
            true
        }
    }
}

/// Encrypt-then-MAC session envelope processor using ChaCha20 + HMAC-SHA256.
#[derive(Clone, Debug)]
pub struct SessionCrypto {
    enc_key: [u8; 32],
    mac_key: [u8; 32],
}

impl SessionCrypto {
    /// Derives independent encryption and authentication keys from `secret` via domain-separated SHA-256.
    pub fn from_shared_secret(secret: &str) -> Self {
        let mut enc_in = Vec::with_capacity(secret.len() + 12);
        enc_in.extend_from_slice(b"AETHER_ENC|");
        enc_in.extend_from_slice(secret.as_bytes());
        let enc_key = sha256(&enc_in);

        let mut mac_in = Vec::with_capacity(secret.len() + 12);
        mac_in.extend_from_slice(b"AETHER_MAC|");
        mac_in.extend_from_slice(secret.as_bytes());
        let mac_key = sha256(&mac_in);

        Self { enc_key, mac_key }
    }

    /// Encrypts `plaintext` with `seq` as the unique 96-bit ChaCha20 nonce prefix and appends a 16-byte MAC tag.
    pub fn encrypt_payload(&self, seq: u64, plaintext: &[u8]) -> Vec<u8> {
        let mut nonce = [0u8; 12];
        nonce[..8].copy_from_slice(&seq.to_le_bytes());

        let mut out = Vec::with_capacity(AENC_HEADER_SIZE + plaintext.len() + AENC_TAG_SIZE);
        out.extend_from_slice(&AENC_MAGIC);
        out.extend_from_slice(&seq.to_le_bytes());
        let mut ciphertext = plaintext.to_vec();
        chacha20_apply(&self.enc_key, 1, &nonce, &mut ciphertext);
        out.extend_from_slice(&ciphertext);

        let full_tag = hmac_sha256(&self.mac_key, &out);
        out.extend_from_slice(&full_tag[..AENC_TAG_SIZE]);
        out
    }

    /// Verifies the MAC tag, checks optional [`ReplayWindow`], and decrypts an `AENC` envelope.
    pub fn decrypt_payload(
        &self,
        packet: &[u8],
        replay: Option<&mut ReplayWindow>,
    ) -> Result<(u64, Vec<u8>), NetError> {
        if packet.len() < AENC_HEADER_SIZE + AENC_TAG_SIZE {
            return Err(NetError::InvalidPacket(format!(
                "encrypted packet too short: {} bytes",
                packet.len()
            )));
        }
        if packet[0..4] != AENC_MAGIC {
            return Err(NetError::InvalidPacket("bad encrypted packet magic".to_string()));
        }

        let body_end = packet.len() - AENC_TAG_SIZE;
        let body = &packet[..body_end];
        let tag = &packet[body_end..];
        let expected_full = hmac_sha256(&self.mac_key, body);
        if !constant_time_eq(tag, &expected_full[..AENC_TAG_SIZE]) {
            return Err(NetError::InvalidPacket(
                "encrypted packet MAC verification failed".to_string(),
            ));
        }

        let mut seq_bytes = [0u8; 8];
        seq_bytes.copy_from_slice(&packet[4..12]);
        let seq = u64::from_le_bytes(seq_bytes);

        if let Some(window) = replay {
            if !window.check_and_record(seq) {
                return Err(NetError::InvalidPacket(format!(
                    "replayed or stale encrypted packet seq={seq}"
                )));
            }
        }

        let mut nonce = [0u8; 12];
        nonce[..8].copy_from_slice(&seq_bytes);
        let mut plaintext = body[AENC_HEADER_SIZE..].to_vec();
        chacha20_apply(&self.enc_key, 1, &nonce, &mut plaintext);
        Ok((seq, plaintext))
    }
}

/// Constant-time byte-slice comparison to avoid timing side channels on MAC checks.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
    0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
    0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
    0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
    0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
    0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
    0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
    0xc671_78f2,
];

/// Pure-Rust FIPS 180-4 SHA-256 digest.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
        0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in padded.as_chunks::<64>().0 {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Pure-Rust RFC 2104 / RFC 4231 HMAC-SHA256 message authentication code.
pub fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let hashed = sha256(key);
        k_block[..32].copy_from_slice(&hashed);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }

    let mut inner = Vec::with_capacity(64 + message.len());
    for &b in &k_block {
        inner.push(b ^ 0x36);
    }
    inner.extend_from_slice(message);
    let inner_hash = sha256(&inner);

    let mut outer = [0u8; 96];
    for (i, &b) in k_block.iter().enumerate() {
        outer[i] = b ^ 0x5c;
    }
    outer[64..].copy_from_slice(&inner_hash);
    sha256(&outer)
}

#[inline]
fn quarter_round(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(16);

    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(12);

    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(8);

    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(7);
}

fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut initial = [0u32; 16];
    initial[0] = 0x6170_7865;
    initial[1] = 0x3320_646e;
    initial[2] = 0x7962_2d32;
    initial[3] = 0x6b20_6574;
    for i in 0..8 {
        initial[4 + i] = u32::from_le_bytes([
            key[i * 4],
            key[i * 4 + 1],
            key[i * 4 + 2],
            key[i * 4 + 3],
        ]);
    }
    initial[12] = counter;
    initial[13] = u32::from_le_bytes([nonce[0], nonce[1], nonce[2], nonce[3]]);
    initial[14] = u32::from_le_bytes([nonce[4], nonce[5], nonce[6], nonce[7]]);
    initial[15] = u32::from_le_bytes([nonce[8], nonce[9], nonce[10], nonce[11]]);

    let mut working = initial;
    for _ in 0..10 {
        quarter_round(&mut working, 0, 4, 8, 12);
        quarter_round(&mut working, 1, 5, 9, 13);
        quarter_round(&mut working, 2, 6, 10, 14);
        quarter_round(&mut working, 3, 7, 11, 15);
        quarter_round(&mut working, 0, 5, 10, 15);
        quarter_round(&mut working, 1, 6, 11, 12);
        quarter_round(&mut working, 2, 7, 8, 13);
        quarter_round(&mut working, 3, 4, 9, 14);
    }

    let mut out = [0u8; 64];
    for i in 0..16 {
        let word = working[i].wrapping_add(initial[i]);
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

/// Pure-Rust RFC 8439 ChaCha20 XOR stream cipher (encryption and decryption are symmetric).
pub fn chacha20_apply(key: &[u8; 32], initial_counter: u32, nonce: &[u8; 12], data: &mut [u8]) {
    let mut counter = initial_counter;
    for chunk in data.chunks_mut(64) {
        let keystream = chacha20_block(key, counter, nonce);
        for (byte, &ks) in chunk.iter_mut().zip(keystream.iter()) {
            *byte ^= ks;
        }
        counter = counter.wrapping_add(1);
    }
}
