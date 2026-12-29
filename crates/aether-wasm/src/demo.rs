//! Built-in WAT demo modules for showcasing and testing the WASM script sandbox.

/// Returns a WAT module representing an orbital beacon entity.
///
/// The module exports `memory`, `on_start()`, and `on_update(param f32)`.
/// On startup it logs `"WASM orbital beacon started"`. On each update it orbits
/// smoothly around `(6.0, 5.5, -4.0)` using a range-reduced degree-7 Taylor
/// approximation for `sin`/`cos`, rotates around the Y axis, and periodically
/// emits a `"wasm_pulse"` float signal.
pub fn demo_orbital_beacon_wat() -> &'static str {
    r#"(module
  (import "aether" "elapsed_time" (func $elapsed_time (result f32)))
  (import "aether" "set_position" (func $set_position (param f32 f32 f32)))
  (import "aether" "rotate_euler" (func $rotate_euler (param f32 f32 f32)))
  (import "aether" "emit_signal_f32" (func $emit_signal_f32 (param i32 i32 f32)))
  (import "aether" "log_info" (func $log_info (param i32 i32)))

  (memory (export "memory") 1)
  (data (i32.const 0) "WASM orbital beacon started")
  (data (i32.const 64) "wasm_pulse")

  (global $phase (mut f32) (f32.const 0.0))
  (global $pulse_timer (mut f32) (f32.const 0.0))

  ;; Range-reduced degree-7 Taylor sine on [-pi/2, pi/2].
  (func $sin (param $x f32) (result f32)
    (local $r f32)
    (local $x2 f32)
    (local.set $r
      (f32.sub
        (local.get $x)
        (f32.mul
          (f32.nearest (f32.div (local.get $x) (f32.const 6.2831855)))
          (f32.const 6.2831855)
        )
      )
    )
    (if (f32.gt (local.get $r) (f32.const 1.5707964))
      (then
        (local.set $r (f32.sub (f32.const 3.1415927) (local.get $r)))
      )
      (else
        (if (f32.lt (local.get $r) (f32.const -1.5707964))
          (then
            (local.set $r (f32.sub (f32.const -3.1415927) (local.get $r)))
          )
        )
      )
    )
    (local.set $x2 (f32.mul (local.get $r) (local.get $r)))
    (f32.mul
      (local.get $r)
      (f32.add
        (f32.const 1.0)
        (f32.mul
          (local.get $x2)
          (f32.add
            (f32.const -0.16666667)
            (f32.mul
              (local.get $x2)
              (f32.add
                (f32.const 0.008333334)
                (f32.mul (local.get $x2) (f32.const -0.0001984127))
              )
            )
          )
        )
      )
    )
  )

  (func $cos (param $x f32) (result f32)
    (call $sin (f32.add (local.get $x) (f32.const 1.5707964)))
  )

  (func (export "on_start")
    (call $log_info (i32.const 0) (i32.const 27))
  )

  (func (export "on_update") (param $dt f32)
    (local $t f32)
    (local $angle f32)
    (local $x f32)
    (local $y f32)
    (local $z f32)
    (local $pulse f32)

    ;; Prefer host elapsed_time when advancing; fall back to local phase accumulator.
    (global.set $phase (f32.add (global.get $phase) (local.get $dt)))
    (local.set $t (call $elapsed_time))
    (if (f32.le (local.get $t) (f32.const 0.0))
      (then (local.set $t (global.get $phase)))
    )

    (local.set $angle (f32.mul (local.get $t) (f32.const 0.9)))
    (local.set $x
      (f32.add
        (f32.const 6.0)
        (f32.mul (call $cos (local.get $angle)) (f32.const 2.5))
      )
    )
    (local.set $y
      (f32.add
        (f32.const 5.5)
        (f32.mul (call $sin (f32.mul (local.get $t) (f32.const 1.8))) (f32.const 0.75))
      )
    )
    (local.set $z
      (f32.add
        (f32.const -4.0)
        (f32.mul (call $sin (local.get $angle)) (f32.const 2.5))
      )
    )

    (call $set_position (local.get $x) (local.get $y) (local.get $z))
    (call $rotate_euler
      (f32.const 0.0)
      (f32.mul (local.get $dt) (f32.const 45.0))
      (f32.const 0.0)
    )

    (global.set $pulse_timer (f32.add (global.get $pulse_timer) (local.get $dt)))
    (if (f32.ge (global.get $pulse_timer) (f32.const 0.25))
      (then
        (global.set $pulse_timer (f32.sub (global.get $pulse_timer) (f32.const 0.25)))
        (local.set $pulse
          (f32.add
            (f32.const 0.5)
            (f32.mul (call $sin (f32.mul (local.get $t) (f32.const 2.0))) (f32.const 0.5))
          )
        )
        (call $emit_signal_f32 (i32.const 64) (i32.const 10) (local.get $pulse))
      )
    )
  )
)
"#
}

/// Returns a WAT module whose `on_update(param f32)` loops forever to verify
/// fuel-exhaustion sandbox protection.
pub fn demo_infinite_loop_wat() -> &'static str {
    r#"(module
  (func (export "on_update") (param f32)
    (loop $spin
      (br $spin)
    )
  )
)
"#
}
