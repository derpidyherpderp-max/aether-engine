fn on_start(ctx) {
    ctx.log("Rhai orbit light ready!");
}

fn on_update(ctx, dt) {
    let t = ctx.elapsed();
    let radius = 4.8;
    let x = cos(t * 0.85) * radius;
    let z = sin(t * 0.85) * radius;
    let y = 3.2 + sin(t * 1.5) * 0.55;
    ctx.set_pos(vec3(x, y, z));
    ctx.rotate_y(dt * 35.0);
}
