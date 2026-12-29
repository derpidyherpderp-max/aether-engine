//! Automated headless visual regression suite and image quality metrics.

use std::fs;
use std::path::{Path, PathBuf};

use aether_render::{RenderPath, ShadingMode};
use aether_templates::StarterTemplate;
use anyhow::{Context, Result};
use ron::ser::PrettyConfig;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::runner::{default_assets_root, GameRunner, RunnerConfig};
use crate::showcase::write_showcase_assets;

/// Minimum required Rec. 709 luminance standard deviation for a non-blank frame.
const MIN_LUMA_STDDEV: f32 = 5.0;
/// Minimum required quantized `(r>>4, g>>4, b>>4)` color buckets for a non-flat frame.
const MIN_COLOR_BUCKETS: usize = 16;
/// Maximum tolerated RGB RMSE against a reference PNG before flagging regression.
const MAX_REF_RMSE: f32 = 28.0;
/// Number of fixed 60 Hz simulation steps executed per visual regression case.
const CI_SIM_FRAMES: u32 = 5;
/// Finite PSNR value (dB) reported when compared images are bit-identical.
const IDENTICAL_PSNR_DB: f32 = 100.0;

/// Quantitative image metrics and pass/fail verdict for a single visual regression case.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisualCaseMetrics {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub mean_luma: f32,
    pub luma_stddev: f32,
    pub unique_color_buckets: usize,
    pub bright_ratio: f32,
    pub dark_ratio: f32,
    pub rmse_vs_ref: Option<f32>,
    pub psnr_db: Option<f32>,
    pub passed: bool,
    pub message: String,
}

/// Summary report written to `visual_regression_report.ron` after running the suite.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisualRegressionReport {
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub cases: Vec<VisualCaseMetrics>,
}

/// Computes luminance variance, quantized color coverage, brightness ratios, and optional
/// reference RMSE/PSNR metrics for an RGBA8 image buffer.
///
/// Fails cleanly if the image buffer length does not match `width * height * 4`, if luminance
/// stddev is below `5.0`, if quantized `(r>>4, g>>4, b>>4)` color bucket count is below `16`,
/// or if `reference_rgba` mismatches dimensions or exceeds RMSE `28.0`.
/// Bit-identical reference comparisons report `psnr_db = Some(100.0)` so RON output stays finite.
pub fn compute_image_metrics(
    rgba: &[u8],
    width: u32,
    height: u32,
    reference_rgba: Option<&[u8]>,
    name: &str,
) -> VisualCaseMetrics {
    let pixel_count = (width as usize).saturating_mul(height as usize);
    let expected_bytes = pixel_count.saturating_mul(4);

    if pixel_count == 0 || rgba.len() != expected_bytes {
        return VisualCaseMetrics {
            name: name.to_string(),
            width,
            height,
            mean_luma: 0.0,
            luma_stddev: 0.0,
            unique_color_buckets: 0,
            bright_ratio: 0.0,
            dark_ratio: 0.0,
            rmse_vs_ref: None,
            psnr_db: None,
            passed: false,
            message: format!(
                "invalid RGBA buffer length {} for {width}x{height} (expected {expected_bytes})",
                rgba.len()
            ),
        };
    }

    let mut luma_sum = 0.0_f64;
    let mut luma_sq_sum = 0.0_f64;
    let mut bright_count = 0usize;
    let mut dark_count = 0usize;
    let mut buckets = [false; 4096];
    let mut unique_color_buckets = 0usize;

    for px in rgba.as_chunks::<4>().0 {
        let r = px[0];
        let g = px[1];
        let b = px[2];
        let luma = 0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b);
        luma_sum += luma;
        luma_sq_sum += luma * luma;
        if luma > 180.0 {
            bright_count += 1;
        } else if luma < 35.0 {
            dark_count += 1;
        }
        let bucket_idx = (((r >> 4) as usize) << 8) | (((g >> 4) as usize) << 4) | ((b >> 4) as usize);
        if !buckets[bucket_idx] {
            buckets[bucket_idx] = true;
            unique_color_buckets += 1;
        }
    }

    let inv_n = 1.0 / pixel_count as f64;
    let mean_luma_f64 = luma_sum * inv_n;
    let variance = (luma_sq_sum * inv_n - mean_luma_f64 * mean_luma_f64).max(0.0);
    let mean_luma = mean_luma_f64 as f32;
    let luma_stddev = variance.sqrt() as f32;
    let bright_ratio = (bright_count as f64 * inv_n) as f32;
    let dark_ratio = (dark_count as f64 * inv_n) as f32;

    let mut failures = Vec::new();
    let mut rmse_vs_ref = None;
    let mut psnr_db = None;

    if let Some(ref_buf) = reference_rgba {
        if ref_buf.len() != rgba.len() {
            failures.push(format!(
                "reference buffer length {} != rendered {}",
                ref_buf.len(),
                rgba.len()
            ));
        } else {
            let mut sq_err_sum = 0.0_f64;
            for (px, rpx) in rgba
                .as_chunks::<4>()
                .0
                .iter()
                .zip(ref_buf.as_chunks::<4>().0.iter())
            {
                let dr = f64::from(px[0]) - f64::from(rpx[0]);
                let dg = f64::from(px[1]) - f64::from(rpx[1]);
                let db = f64::from(px[2]) - f64::from(rpx[2]);
                sq_err_sum += dr * dr + dg * dg + db * db;
            }
            let mse = sq_err_sum / (pixel_count * 3) as f64;
            let rmse = mse.sqrt() as f32;
            let psnr = if rmse <= 1e-6 {
                IDENTICAL_PSNR_DB
            } else {
                (20.0 * (255.0_f64 / mse.sqrt()).log10()) as f32
            };
            rmse_vs_ref = Some(rmse);
            psnr_db = Some(psnr);
            if rmse > MAX_REF_RMSE {
                failures.push(format!("reference RMSE {rmse:.2} > {MAX_REF_RMSE:.1}"));
            }
        }
    }

    if luma_stddev < MIN_LUMA_STDDEV {
        failures.push(format!(
            "low luminance stddev {luma_stddev:.2} < {MIN_LUMA_STDDEV:.1}"
        ));
    }
    if unique_color_buckets < MIN_COLOR_BUCKETS {
        failures.push(format!(
            "too few color buckets {unique_color_buckets} < {MIN_COLOR_BUCKETS}"
        ));
    }

    let passed = failures.is_empty();
    let message = if passed {
        match (rmse_vs_ref, psnr_db) {
            (Some(rmse), Some(psnr)) => format!("ok (rmse={rmse:.2}, psnr={psnr:.1}dB)"),
            _ => "ok".to_string(),
        }
    } else {
        failures.join("; ")
    };

    VisualCaseMetrics {
        name: name.to_string(),
        width,
        height,
        mean_luma,
        luma_stddev,
        unique_color_buckets,
        bright_ratio,
        dark_ratio,
        rmse_vs_ref,
        psnr_db,
        passed,
        message,
    }
}

struct TempShowcaseDir(Option<PathBuf>);

impl Drop for TempShowcaseDir {
    fn drop(&mut self) {
        if let Some(dir) = self.0.take() {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

fn resolve_showcase_assets() -> Result<(PathBuf, TempShowcaseDir)> {
    let cwd_default = default_assets_root();
    if cwd_default.join("scenes/demo_3d.aether.ron").is_file() {
        return Ok((cwd_default, TempShowcaseDir(None)));
    }
    let manifest_fallback = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/showcase/assets");
    if manifest_fallback.join("scenes/demo_3d.aether.ron").is_file() {
        return Ok((manifest_fallback, TempShowcaseDir(None)));
    }
    let tmp_dir = std::env::temp_dir().join(format!("aether_visual_showcase_{}", Uuid::new_v4()));
    write_showcase_assets(&tmp_dir)
        .with_context(|| format!("failed to stage fallback showcase assets at {}", tmp_dir.display()))?;
    Ok((tmp_dir.clone(), TempShowcaseDir(Some(tmp_dir))))
}

enum CaseSource {
    Showcase {
        scene_rel: &'static str,
        render_path: RenderPath,
        shading_mode: ShadingMode,
        show_ui_overlay: bool,
    },
    Starter(StarterTemplate),
}

struct RegressionCaseSpec {
    name: &'static str,
    source: CaseSource,
}

const REGRESSION_CASES: [RegressionCaseSpec; 8] = [
    RegressionCaseSpec {
        name: "demo_3d_deferred",
        source: CaseSource::Showcase {
            scene_rel: "scenes/demo_3d.aether.ron",
            render_path: RenderPath::Deferred,
            shading_mode: ShadingMode::Lit,
            show_ui_overlay: false,
        },
    },
    RegressionCaseSpec {
        name: "demo_3d_meshlets",
        source: CaseSource::Showcase {
            scene_rel: "scenes/demo_3d.aether.ron",
            render_path: RenderPath::Deferred,
            shading_mode: ShadingMode::Meshlets,
            show_ui_overlay: false,
        },
    },
    RegressionCaseSpec {
        name: "demo_2d",
        source: CaseSource::Showcase {
            scene_rel: "scenes/demo_2d.aether.ron",
            render_path: RenderPath::ForwardPlus,
            shading_mode: ShadingMode::Lit,
            show_ui_overlay: false,
        },
    },
    RegressionCaseSpec {
        name: "demo_world_deferred",
        source: CaseSource::Showcase {
            scene_rel: "scenes/demo_world.aether.ron",
            render_path: RenderPath::Deferred,
            shading_mode: ShadingMode::Lit,
            show_ui_overlay: true,
        },
    },
    RegressionCaseSpec {
        name: "starter_fps",
        source: CaseSource::Starter(StarterTemplate::FpsArena),
    },
    RegressionCaseSpec {
        name: "starter_third_person",
        source: CaseSource::Starter(StarterTemplate::ThirdPersonAction),
    },
    RegressionCaseSpec {
        name: "starter_platformer_2d",
        source: CaseSource::Starter(StarterTemplate::Platformer2D),
    },
    RegressionCaseSpec {
        name: "starter_top_down_rpg",
        source: CaseSource::Starter(StarterTemplate::TopDownRpg),
    },
];

/// Runs all 8 deterministic headless visual regression cases (5 fixed frames each), writes
/// `<out_dir>/<name>.png` and `<out_dir>/visual_regression_report.ron`, logs a concise summary
/// per case, and returns the aggregated [`VisualRegressionReport`].
pub fn run_visual_regression(
    out_dir: &Path,
    ref_dir: Option<&Path>,
    width: u32,
    height: u32,
) -> Result<VisualRegressionReport> {
    let width = width.max(1);
    let height = height.max(1);
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create visual regression dir {}", out_dir.display()))?;

    let (showcase_assets, _tmp_guard) = resolve_showcase_assets()?;
    let mut cases = Vec::with_capacity(REGRESSION_CASES.len());

    for spec in &REGRESSION_CASES {
        let mut runner = match &spec.source {
            CaseSource::Showcase {
                scene_rel,
                render_path,
                shading_mode,
                show_ui_overlay,
            } => {
                let cfg = RunnerConfig {
                    scene_path: Some(showcase_assets.join(scene_rel)),
                    assets_root: Some(showcase_assets.clone()),
                    width,
                    height,
                    show_ui_overlay: *show_ui_overlay,
                    render_path: *render_path,
                    shading_mode: *shading_mode,
                    ..Default::default()
                };
                GameRunner::from_config_headless(&cfg)
                    .with_context(|| format!("failed to initialize regression case '{}'", spec.name))?
            }
            CaseSource::Starter(template) => {
                GameRunner::from_starter_template(*template, 1.0 / 60.0, true)
            }
        };

        let out_png = out_dir.join(format!("{}.png", spec.name));
        let stats = runner
            .run_headless(CI_SIM_FRAMES, width, height, Some(&out_png))
            .with_context(|| format!("failed to render regression case '{}'", spec.name))?;

        let rendered = image::open(&out_png)
            .with_context(|| format!("failed to decode rendered PNG {}", out_png.display()))?
            .to_rgba8();
        let (rw, rh) = rendered.dimensions();

        let metrics = if let Some(rdir) = ref_dir {
            let ref_png = rdir.join(format!("{}.png", spec.name));
            if ref_png.is_file() {
                let ref_img = image::open(&ref_png)
                    .with_context(|| format!("failed to decode reference PNG {}", ref_png.display()))?
                    .to_rgba8();
                let (ref_w, ref_h) = ref_img.dimensions();
                if (ref_w, ref_h) != (rw, rh) {
                    let mut m = compute_image_metrics(rendered.as_raw(), rw, rh, None, spec.name);
                    m.passed = false;
                    m.message = format!(
                        "reference dimensions {ref_w}x{ref_h} != rendered {rw}x{rh}"
                    );
                    m
                } else {
                    compute_image_metrics(
                        rendered.as_raw(),
                        rw,
                        rh,
                        Some(ref_img.as_raw()),
                        spec.name,
                    )
                }
            } else {
                tracing::warn!(
                    "Visual regression reference PNG missing for '{}' at {}",
                    spec.name,
                    ref_png.display()
                );
                compute_image_metrics(rendered.as_raw(), rw, rh, None, spec.name)
            }
        } else {
            compute_image_metrics(rendered.as_raw(), rw, rh, None, spec.name)
        };

        let tag = if metrics.passed { "PASS" } else { "FAIL" };
        let rmse_label = metrics
            .rmse_vs_ref
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "n/a".to_string());
        if metrics.passed {
            tracing::info!(
                "[{tag}] {}: {}x{} luma={:.1} stddev={:.1} buckets={} bright={:.2} dark={:.2} rmse={} draws={} ui_quads={} ({})",
                metrics.name,
                metrics.width,
                metrics.height,
                metrics.mean_luma,
                metrics.luma_stddev,
                metrics.unique_color_buckets,
                metrics.bright_ratio,
                metrics.dark_ratio,
                rmse_label,
                stats.draw_calls,
                stats.ui_quads,
                metrics.message,
            );
        } else {
            tracing::warn!(
                "[{tag}] {}: {}x{} luma={:.1} stddev={:.1} buckets={} bright={:.2} dark={:.2} rmse={} draws={} ui_quads={} ({})",
                metrics.name,
                metrics.width,
                metrics.height,
                metrics.mean_luma,
                metrics.luma_stddev,
                metrics.unique_color_buckets,
                metrics.bright_ratio,
                metrics.dark_ratio,
                rmse_label,
                stats.draw_calls,
                stats.ui_quads,
                metrics.message,
            );
        }

        cases.push(metrics);
    }

    let total = cases.len();
    let passed = cases.iter().filter(|c| c.passed).count();
    let failed = total - passed;
    let report = VisualRegressionReport {
        total,
        passed,
        failed,
        cases,
    };

    let report_path = out_dir.join("visual_regression_report.ron");
    let cfg = PrettyConfig::new()
        .depth_limit(6)
        .compact_arrays(true)
        .enumerate_arrays(false);
    let ron_text = ron::ser::to_string_pretty(&report, cfg)
        .context("failed to serialize visual regression report")?;
    fs::write(&report_path, ron_text)
        .with_context(|| format!("failed to write {}", report_path.display()))?;
    tracing::info!(
        "Visual regression report saved to {} ({passed}/{total} passed, {failed} failed)",
        report_path.display()
    );

    Ok(report)
}
