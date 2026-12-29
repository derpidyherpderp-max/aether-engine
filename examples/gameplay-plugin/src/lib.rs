//! Sample hot-reloadable native Rust gameplay plugin demonstrating state preservation.

use aether_plugin::{export_aether_plugin, AetherGameplayPlugin, AetherVec3, PluginContext};
use std::f32::consts::TAU;

const STATE_MAGIC: [u8; 4] = *b"ADMP";
const STATE_LEN: usize = 20;
const MIN_ORBIT_RADIUS: f32 = 1.0;
const MAX_ORBIT_RADIUS: f32 = 5.0;

/// Stateful orbital demo plugin exported as a native Aether `cdylib`.
#[derive(Clone, Debug, PartialEq)]
pub struct AetherDemoPlugin {
    pub tick_count: u64,
    pub phase: f32,
    pub orbit_radius: f32,
}

impl Default for AetherDemoPlugin {
    fn default() -> Self {
        Self {
            tick_count: 0,
            phase: 0.0,
            orbit_radius: 2.5,
        }
    }
}

impl AetherGameplayPlugin for AetherDemoPlugin {
    fn name(&self) -> &str {
        "Aether Demo Orbital Plugin"
    }

    fn version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn author(&self) -> &str {
        "Aether Engine"
    }

    fn on_start(&mut self, ctx: &mut PluginContext<'_>) {
        ctx.log_info(&format!(
            "AetherDemoPlugin started (ticks={}, phase={:.2}, radius={:.2})",
            self.tick_count, self.phase, self.orbit_radius
        ));
    }

    fn on_update(&mut self, ctx: &mut PluginContext<'_>, dt: f32) {
        self.tick_count = self.tick_count.saturating_add(1);
        self.phase = (self.phase + dt * 1.5).rem_euclid(TAU);

        if ctx.is_key_down("space") {
            self.orbit_radius = (self.orbit_radius + dt * 0.75).min(MAX_ORBIT_RADIUS);
        } else if self.orbit_radius > 2.5 {
            self.orbit_radius = (self.orbit_radius - dt * 0.35).max(MIN_ORBIT_RADIUS);
        }

        let x = self.phase.cos() * self.orbit_radius;
        let y = 1.5 + 0.35 * (self.phase * 2.0).sin();
        let z = self.phase.sin() * self.orbit_radius;
        ctx.set_position(AetherVec3::new(x, y, z).into());
        ctx.rotate_euler_deg(AetherVec3::new(0.0, dt * 60.0, 0.0).into());

        if self.tick_count == 1 || self.tick_count.is_multiple_of(10) {
            ctx.emit_signal_f32("demo_plugin_phase", self.phase);
        }
    }

    fn serialize_state(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(STATE_LEN);
        bytes.extend_from_slice(&STATE_MAGIC);
        bytes.extend_from_slice(&self.tick_count.to_le_bytes());
        bytes.extend_from_slice(&self.phase.to_le_bytes());
        bytes.extend_from_slice(&self.orbit_radius.to_le_bytes());
        bytes
    }

    fn deserialize_state(&mut self, bytes: &[u8]) {
        if bytes.len() != STATE_LEN || bytes[0..4] != STATE_MAGIC {
            return;
        }
        let Ok(tick_bytes) = bytes[4..12].try_into() else {
            return;
        };
        let Ok(phase_bytes) = bytes[12..16].try_into() else {
            return;
        };
        let Ok(radius_bytes) = bytes[16..20].try_into() else {
            return;
        };
        let tick_count = u64::from_le_bytes(tick_bytes);
        let phase = f32::from_le_bytes(phase_bytes);
        let orbit_radius = f32::from_le_bytes(radius_bytes);

        if phase.is_finite() && orbit_radius.is_finite() {
            self.tick_count = tick_count;
            self.phase = phase.rem_euclid(TAU);
            self.orbit_radius = orbit_radius.clamp(MIN_ORBIT_RADIUS, MAX_ORBIT_RADIUS);
        }
    }
}

export_aether_plugin!(AetherDemoPlugin);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_round_trip_and_invalid_blob_handling() {
        let original = AetherDemoPlugin {
            tick_count: 42,
            phase: 1.75,
            orbit_radius: 3.25,
        };
        let bytes = original.serialize_state();
        assert_eq!(bytes.len(), STATE_LEN);

        let mut restored = AetherDemoPlugin::default();
        restored.deserialize_state(&bytes);
        assert_eq!(restored, original);

        // Corrupt magic or wrong length leaves state untouched.
        restored.deserialize_state(&[0u8; 4]);
        assert_eq!(restored, original);

        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        restored.deserialize_state(&bad_magic);
        assert_eq!(restored, original);

        // Non-finite floats are rejected safely.
        let mut nan_blob = bytes;
        nan_blob[12..16].copy_from_slice(&f32::NAN.to_le_bytes());
        restored.deserialize_state(&nan_blob);
        assert_eq!(restored, original);
    }
}
