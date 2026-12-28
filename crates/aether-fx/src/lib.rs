//! Aether FX — Niagara-inspired GPU compute particle system assets, GPU types, and reference sim.

pub mod cpu_sim;
pub mod gpu_types;
pub mod system;

pub use cpu_sim::{init_particles_cpu, step_particles_cpu};
pub use gpu_types::{GpuEmitterParams, GpuParticle};
pub use system::{
    EmitterShape, FxBlendMode, FxError, FxModule, FxSystemAsset, MAX_PARTICLES_PER_EMITTER,
};

#[cfg(test)]
mod tests {
    use std::mem::{offset_of, size_of};
    use std::time::{SystemTime, UNIX_EPOCH};

    use glam::Vec3;

    use super::*;

    fn assert_particle_finite(p: &GpuParticle) {
        for v in p
            .pos_age
            .iter()
            .chain(p.vel_life.iter())
            .chain(p.color.iter())
            .chain(p.size_seed.iter())
        {
            assert!(v.is_finite(), "non-finite value in particle: {p:?}");
        }
    }

    #[test]
    fn gpu_struct_sizes_and_offsets_match_wgsl() {
        assert_eq!(size_of::<GpuParticle>(), 64);
        assert_eq!(offset_of!(GpuParticle, pos_age), 0);
        assert_eq!(offset_of!(GpuParticle, vel_life), 16);
        assert_eq!(offset_of!(GpuParticle, color), 32);
        assert_eq!(offset_of!(GpuParticle, size_seed), 48);

        assert_eq!(size_of::<GpuEmitterParams>(), 256);
        assert_eq!(offset_of!(GpuEmitterParams, emitter_pos_dt), 0);
        assert_eq!(offset_of!(GpuEmitterParams, time_seed_max_shape), 16);
        assert_eq!(offset_of!(GpuEmitterParams, shape_params), 32);
        assert_eq!(offset_of!(GpuEmitterParams, vel_min_speed_min), 48);
        assert_eq!(offset_of!(GpuEmitterParams, vel_max_speed_max), 64);
        assert_eq!(offset_of!(GpuEmitterParams, gravity_drag), 80);
        assert_eq!(offset_of!(GpuEmitterParams, vortex_axis_strength), 96);
        assert_eq!(offset_of!(GpuEmitterParams, turbulence_size_range), 112);
        assert_eq!(offset_of!(GpuEmitterParams, life_range_size_curve), 128);
        assert_eq!(offset_of!(GpuEmitterParams, color_start), 144);
        assert_eq!(offset_of!(GpuEmitterParams, color_mid), 160);
        assert_eq!(offset_of!(GpuEmitterParams, color_end), 176);
        assert_eq!(offset_of!(GpuEmitterParams, spawn_emissive_blend), 192);
        assert_eq!(offset_of!(GpuEmitterParams, vortex_extra), 208);
        assert_eq!(offset_of!(GpuEmitterParams, _pad0), 224);
        assert_eq!(offset_of!(GpuEmitterParams, _pad1), 240);

        // Verify bytemuck Pod/Zeroable round-trip.
        let p = GpuParticle::default();
        let bytes = bytemuck::bytes_of(&p);
        assert_eq!(bytes.len(), 64);
        let decoded: &GpuParticle = bytemuck::from_bytes(bytes);
        assert_eq!(*decoded, p);
    }

    #[test]
    fn presets_lookup_compile_and_ron_round_trip() {
        assert_eq!(
            FxSystemAsset::preset_by_name("plasma_sparks"),
            Some(FxSystemAsset::preset_plasma_sparks())
        );
        assert_eq!(
            FxSystemAsset::preset_by_name("Plasma Sparks"),
            Some(FxSystemAsset::preset_plasma_sparks())
        );
        assert_eq!(
            FxSystemAsset::preset_by_name("ember-fountain"),
            Some(FxSystemAsset::preset_ember_fountain())
        );
        assert_eq!(
            FxSystemAsset::preset_by_name("MAGIC_AURA"),
            Some(FxSystemAsset::preset_magic_aura())
        );
        assert_eq!(FxSystemAsset::preset_by_name("nonexistent_fx"), None);

        let presets = [
            FxSystemAsset::preset_plasma_sparks(),
            FxSystemAsset::preset_ember_fountain(),
            FxSystemAsset::preset_magic_aura(),
        ];

        assert_eq!(presets[0].max_particles, 1024);
        assert_eq!(presets[0].shape, EmitterShape::Ring { radius: 0.85 });
        assert_eq!(presets[0].emissive_boost, 3.5);
        assert_eq!(presets[0].blend_mode, FxBlendMode::Additive);

        assert_eq!(presets[1].max_particles, 768);
        assert_eq!(
            presets[1].shape,
            EmitterShape::Cone {
                angle_deg: 24.0,
                radius: 0.35
            }
        );
        assert_eq!(presets[1].emissive_boost, 2.8);

        assert_eq!(presets[2].max_particles, 512);
        assert_eq!(presets[2].shape, EmitterShape::Ring { radius: 1.1 });
        assert_eq!(presets[2].emissive_boost, 2.4);

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time")
            .as_nanos();
        let temp_dir = std::env::temp_dir().join(format!("aether_fx_test_{unique}"));

        for (idx, preset) in presets.iter().enumerate() {
            let ron_text = preset.to_ron_string().expect("serialize RON");
            let from_str = FxSystemAsset::from_ron_string(&ron_text).expect("deserialize RON");
            assert_eq!(&from_str, preset);

            let path = temp_dir.join(format!("preset_{idx}.fx.ron"));
            preset.save_ron(&path).expect("save RON");
            let loaded = FxSystemAsset::load_ron(&path).expect("load RON");
            assert_eq!(&loaded, preset);

            let params = preset.compile_gpu_params(Vec3::new(1.0, 2.0, -3.0), 1.0 / 60.0, 0.5, 42, 1.25);
            assert_eq!(params.emitter_pos_dt[0..3], [1.0, 2.0, -3.0]);
            assert_eq!(params.time_seed_max_shape[1], 42.0);
            assert_eq!(params.time_seed_max_shape[2], preset.max_particles as f32);
            assert_eq!(params.time_seed_max_shape[3], preset.shape.kind_id());
            assert_eq!(params.spawn_emissive_blend[1], preset.emissive_boost);
            assert_eq!(params.vortex_extra[3], 1.25);
        }

        let _ = std::fs::remove_dir_all(temp_dir);
    }

    #[test]
    fn module_catalog_covers_all_variants() {
        let catalog = FxModule::catalog();
        assert_eq!(catalog.len(), 12);
        for module in &catalog {
            assert!(!module.title().is_empty());
        }
    }

    #[test]
    fn cpu_sim_spawns_ages_and_retires_non_looping_particles() {
        let asset = FxSystemAsset {
            name: "OneShot".to_string(),
            max_particles: 64,
            looping: false,
            blend_mode: FxBlendMode::AlphaBlend,
            shape: EmitterShape::Point,
            emissive_boost: 1.0,
            modules: vec![
                FxModule::SpawnBurst {
                    count: 64,
                    interval: 0.0,
                },
                FxModule::InitialLifetime { min: 0.5, max: 0.5 },
                FxModule::InitialSize { min: 0.2, max: 0.2 },
                FxModule::ColorOverLife {
                    start: [1.0, 0.0, 0.0, 1.0],
                    mid: [0.0, 1.0, 0.0, 0.5],
                    end: [0.0, 0.0, 1.0, 0.0],
                },
                FxModule::SizeOverLife {
                    start_scale: 1.0,
                    end_scale: 0.2,
                },
            ],
        };

        let mut particles = init_particles_cpu(asset.max_particles, 7);
        assert!(particles.iter().all(|p| !p.is_alive()));

        let dt = 0.05;
        let p0 = asset.compile_gpu_params(Vec3::ZERO, dt, dt, 7, 1.0);
        step_particles_cpu(&mut particles, &p0);
        let spawned = particles.iter().filter(|p| p.is_alive()).count();
        assert_eq!(spawned, 64);
        assert_eq!(particles[0].color, [1.0, 0.0, 0.0, 1.0]);
        assert!((particles[0].size_seed[0] - 0.2).abs() < 1e-5);

        // Advance to midpoint (t = 0.5).
        for step in 2..=6 {
            let params = asset.compile_gpu_params(Vec3::ZERO, dt, dt * step as f32, 7, 1.0);
            step_particles_cpu(&mut particles, &params);
        }
        assert!((particles[0].pos_age[3] - 0.25).abs() < 1e-5);
        assert!((particles[0].color[1] - 1.0).abs() < 1e-4);
        assert!((particles[0].size_seed[0] - 0.12).abs() < 1e-4);

        // Advance past lifetime (age >= 0.5): all particles retire and do not respawn.
        for step in 7..=15 {
            let params = asset.compile_gpu_params(Vec3::ZERO, dt, dt * step as f32, 7, 1.0);
            step_particles_cpu(&mut particles, &params);
        }
        assert_eq!(particles.iter().filter(|p| p.is_alive()).count(), 0);
        assert!(particles.iter().all(|p| p.pos_age[3] >= 0.5));
    }

    #[test]
    fn cpu_sim_gravity_and_vortex_forces() {
        let dt = 1.0 / 60.0;

        // Gravity test on a single live particle.
        let grav_asset = FxSystemAsset {
            name: "GravityOnly".to_string(),
            max_particles: 1,
            looping: false,
            blend_mode: FxBlendMode::Additive,
            shape: EmitterShape::Point,
            emissive_boost: 1.0,
            modules: vec![FxModule::Gravity {
                accel: Vec3::new(0.0, -9.81, 0.0),
            }],
        };
        let mut g_particles = vec![GpuParticle {
            pos_age: [0.0, 5.0, 0.0, 0.0],
            vel_life: [0.0, 0.0, 0.0, 2.0],
            color: [1.0; 4],
            size_seed: [0.1, 0.1, 0.5, 0.0],
        }];
        let g_params = grav_asset.compile_gpu_params(Vec3::ZERO, dt, dt, 1, 1.0);
        step_particles_cpu(&mut g_particles, &g_params);
        assert!(g_particles[0].vel_life[1] < -0.15);
        assert!(g_particles[0].pos_age[1] < 5.0);

        // Vortex test: particle on +X should swirl along -Z (Y cross X = -Z) and pull slightly inward.
        let vortex_asset = FxSystemAsset {
            name: "VortexOnly".to_string(),
            max_particles: 1,
            looping: false,
            blend_mode: FxBlendMode::Additive,
            shape: EmitterShape::Point,
            emissive_boost: 1.0,
            modules: vec![FxModule::VortexForce {
                axis: Vec3::Y,
                strength: 10.0,
                radius: 2.0,
            }],
        };
        let mut v_particles = vec![GpuParticle {
            pos_age: [1.0, 0.0, 0.0, 0.0],
            vel_life: [0.0, 0.0, 0.0, 2.0],
            color: [1.0; 4],
            size_seed: [0.1, 0.1, 0.5, 0.0],
        }];
        let v_params = vortex_asset.compile_gpu_params(Vec3::ZERO, dt, dt, 1, 1.0);
        step_particles_cpu(&mut v_particles, &v_params);
        assert!(
            v_particles[0].vel_life[2] < -0.05,
            "expected tangential swirl along -Z, got {:?}",
            v_particles[0].vel_life
        );
        assert!(
            v_particles[0].vel_life[0] < 0.0,
            "expected slight inward pull along -X, got {:?}",
            v_particles[0].vel_life
        );
    }

    #[test]
    fn cpu_sim_presets_deterministic_and_nan_safe() {
        let dt = 1.0 / 60.0;
        for preset in [
            FxSystemAsset::preset_plasma_sparks(),
            FxSystemAsset::preset_ember_fountain(),
            FxSystemAsset::preset_magic_aura(),
        ] {
            let mut a = init_particles_cpu(preset.max_particles, 99);
            let mut b = init_particles_cpu(preset.max_particles, 99);
            for frame in 1..=90 {
                let params =
                    preset.compile_gpu_params(Vec3::new(0.0, 0.5, 0.0), dt, frame as f32 * dt, 99, 1.0);
                step_particles_cpu(&mut a, &params);
                step_particles_cpu(&mut b, &params);
            }
            assert_eq!(a, b, "simulation must be deterministic for {}", preset.name);
            assert!(
                a.iter().any(GpuParticle::is_alive),
                "expected active particles for {}",
                preset.name
            );
            for p in &a {
                assert_particle_finite(p);
            }
        }

        // Inject NaNs/infinities in both params and particles and confirm zero NaNs escape.
        let mut nasty_asset = FxSystemAsset::preset_plasma_sparks();
        nasty_asset.emissive_boost = f32::NAN;
        nasty_asset.shape = EmitterShape::Sphere {
            radius: f32::INFINITY,
            shell_only: false,
        };
        nasty_asset.modules.push(FxModule::Gravity {
            accel: Vec3::splat(f32::NAN),
        });
        nasty_asset.modules.push(FxModule::VortexForce {
            axis: Vec3::ZERO,
            strength: f32::NEG_INFINITY,
            radius: 0.0,
        });
        let nasty_params = nasty_asset.compile_gpu_params(Vec3::splat(f32::NAN), f32::NAN, f32::INFINITY, u32::MAX, f32::NAN);
        let mut nasty_particles = vec![GpuParticle {
            pos_age: [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.1],
            vel_life: [f32::NAN, 0.0, 0.0, 1.0],
            color: [f32::NAN; 4],
            size_seed: [f32::NAN; 4],
        }];
        step_particles_cpu(&mut nasty_particles, &nasty_params);
        assert_particle_finite(&nasty_particles[0]);

        // Test clamping over MAX_PARTICLES_PER_EMITTER.
        assert_eq!(
            init_particles_cpu(MAX_PARTICLES_PER_EMITTER + 500, 1).len(),
            MAX_PARTICLES_PER_EMITTER as usize
        );
    }

    #[test]
    fn cpu_sim_all_emitter_shapes_stay_finite_and_in_bounds() {
        let shapes = [
            EmitterShape::Point,
            EmitterShape::Sphere {
                radius: 1.5,
                shell_only: true,
            },
            EmitterShape::Sphere {
                radius: 1.5,
                shell_only: false,
            },
            EmitterShape::Cone {
                angle_deg: 30.0,
                radius: 0.5,
            },
            EmitterShape::Box {
                half_extents: Vec3::new(1.0, 0.5, 2.0),
            },
            EmitterShape::Ring { radius: 1.2 },
        ];

        for shape in shapes {
            let asset = FxSystemAsset {
                name: shape.title().to_string(),
                max_particles: 32,
                looping: true,
                blend_mode: FxBlendMode::Additive,
                shape,
                emissive_boost: 1.0,
                modules: vec![
                    FxModule::SpawnBurst {
                        count: 32,
                        interval: 0.0,
                    },
                    FxModule::InitialLifetime { min: 1.0, max: 1.0 },
                ],
            };
            let mut particles = init_particles_cpu(32, 123);
            let params = asset.compile_gpu_params(Vec3::ZERO, 0.05, 0.05, 123, 1.0);
            step_particles_cpu(&mut particles, &params);
            for p in &particles {
                assert_particle_finite(p);
                let pos = Vec3::new(p.pos_age[0], p.pos_age[1], p.pos_age[2]);
                match shape {
                    EmitterShape::Point => assert_eq!(pos, Vec3::ZERO),
                    EmitterShape::Sphere {
                        radius,
                        shell_only: true,
                    } => assert!((pos.length() - radius).abs() < 1e-4),
                    EmitterShape::Sphere {
                        radius,
                        shell_only: false,
                    } => assert!(pos.length() <= radius + 1e-4),
                    EmitterShape::Cone { radius, .. } => {
                        assert!(pos.y.abs() < 1e-4);
                        assert!(Vec3::new(pos.x, 0.0, pos.z).length() <= radius + 1e-4);
                    }
                    EmitterShape::Box { half_extents } => {
                        assert!(pos.x.abs() <= half_extents.x + 1e-4);
                        assert!(pos.y.abs() <= half_extents.y + 1e-4);
                        assert!(pos.z.abs() <= half_extents.z + 1e-4);
                    }
                    EmitterShape::Ring { radius } => {
                        assert!(pos.y.abs() < 1e-4);
                        assert!((Vec3::new(pos.x, 0.0, pos.z).length() - radius).abs() < 1e-4);
                    }
                }
            }
        }
    }
}
