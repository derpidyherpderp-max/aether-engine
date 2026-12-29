//! Genre-tailored Rhai gameplay scripts shipped with each starter template.

use crate::StarterTemplate;

/// Returns the starter `assets/scripts/gameplay.rhai` source for `template`.
pub fn template_script_source(template: StarterTemplate) -> &'static str {
    match template {
        StarterTemplate::FpsArena => {
            r#"// FPS Arena — hovering patrol & spin for floating crimson target drones.
fn on_start(ctx) {
    ctx.log("FPS Arena target drone online.");
}

fn on_update(ctx, dt) {
    let t = ctx.elapsed();
    let dx = cos(t * 1.15) * 1.6 * dt;
    let dy = sin(t * 2.1) * 0.65 * dt;
    ctx.translate(vec3(dx, dy, 0.0));
    ctx.rotate_y(dt * 42.0);
}
"#
        }
        StarterTemplate::ThirdPersonAction => {
            r#"// Third-Person Action — gentle floating bob and spin for relic/sentinel accents.
fn on_start(ctx) {
    ctx.log("Third-Person Action courtyard script ready.");
}

fn on_update(ctx, dt) {
    let t = ctx.elapsed();
    let dy = sin(t * 1.8) * 0.35 * dt;
    ctx.translate(vec3(0.0, dy, 0.0));
    ctx.rotate_y(dt * 30.0);
}
"#
        }
        StarterTemplate::Platformer2D => {
            r#"// 2D Platformer — horizontal patrol loop for the crimson enemy sprite.
fn on_start(ctx) {
    ctx.log("2D Platformer enemy patrol ready.");
}

fn on_update(ctx, dt) {
    let t = ctx.elapsed();
    let vx = cos(t * 1.35) * 2.1;
    ctx.translate(vec3(vx * dt, 0.0, 0.0));
}
"#
        }
        StarterTemplate::TopDownRpg => {
            r#"// Top-Down RPG — subtle idle bob for relic aura and guardian markers.
fn on_start(ctx) {
    ctx.log("Top-Down RPG ruins script ready.");
}

fn on_update(ctx, dt) {
    let t = ctx.elapsed();
    let dy = sin(t * 1.5) * 0.25 * dt;
    ctx.translate(vec3(0.0, dy, 0.0));
    ctx.rotate_y(dt * 24.0);
}
"#
        }
    }
}
