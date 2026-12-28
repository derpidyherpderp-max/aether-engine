fn on_start(ctx) {
    ctx.log("2D beacon script ready!");
}

fn on_update(ctx, dt) {
    let t = ctx.elapsed();
    let x = cos(t * 1.35) * 2.1;
    let y = 1.9 + sin(t * 2.7) * 0.55;
    ctx.set_pos(vec3(x, y, 0.0));
    ctx.rotate_euler(vec3(0.0, 0.0, dt * 80.0));
}
