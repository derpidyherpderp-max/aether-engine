use crate::blueprint::compiler::{BlueprintProgram, BpEvent, BpOp, Reg};
use crate::host::{ScriptHost, ScriptValue};
use glam::Vec3;
use std::collections::HashMap;
use thiserror::Error;
use uuid::Uuid;

/// Per-entity runtime state for an executing Blueprint program.
#[derive(Clone, Debug, Default)]
pub struct BlueprintInstance {
    pub vars: HashMap<String, ScriptValue>,
    pub started: bool,
}

impl BlueprintInstance {
    pub fn new() -> Self {
        Self::default()
    }
}

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum RuntimeError {
    #[error("Blueprint execution exceeded step limit ({limit})")]
    StepLimitExceeded { limit: usize },
    #[error("Blueprint call stack exceeded depth limit ({limit})")]
    CallDepthExceeded { limit: usize },
    #[error("Invalid jump target {target} (program length {len})")]
    InvalidJumpTarget { target: usize, len: usize },
    #[error("Invalid register index {reg} (register count {count})")]
    InvalidRegister { reg: Reg, count: usize },
}

/// Sandboxed bytecode VM executing compiled [`BlueprintProgram`]s.
#[derive(Clone, Debug)]
pub struct BlueprintVm {
    pub max_steps: usize,
}

impl Default for BlueprintVm {
    fn default() -> Self {
        Self { max_steps: 10_000 }
    }
}

impl BlueprintVm {
    const MAX_CALL_DEPTH: usize = 256;

    pub fn new(max_steps: usize) -> Self {
        Self { max_steps }
    }

    pub fn execute_event(
        &self,
        program: &BlueprintProgram,
        instance: &mut BlueprintInstance,
        event: &BpEvent,
        host: &mut dyn ScriptHost,
    ) -> Result<usize, RuntimeError> {
        if matches!(event, BpEvent::OnStart) {
            instance.started = true;
        }

        let entry_pcs = program.entry_pcs(event);
        if entry_pcs.is_empty() {
            return Ok(0);
        }

        let mut regs = vec![ScriptValue::None; program.register_count];
        let mut call_stack = Vec::new();
        let mut steps = 0usize;

        for &entry_pc in entry_pcs {
            let mut pc = entry_pc;
            call_stack.clear();

            loop {
                if steps >= self.max_steps {
                    return Err(RuntimeError::StepLimitExceeded {
                        limit: self.max_steps,
                    });
                }
                let op = program
                    .ops
                    .get(pc)
                    .ok_or(RuntimeError::InvalidJumpTarget {
                        target: pc,
                        len: program.ops.len(),
                    })?;
                pc += 1;
                steps += 1;

                match op {
                    BpOp::LoadConst { dst, value } => {
                        set_reg(&mut regs, *dst, value.clone())?;
                    }
                    BpOp::Copy { dst, src } => {
                        let v = get_reg(&regs, *src)?.clone();
                        set_reg(&mut regs, *dst, v)?;
                    }
                    BpOp::GetVar { dst, name } => {
                        let v = instance
                            .vars
                            .get(name)
                            .cloned()
                            .unwrap_or(ScriptValue::None);
                        set_reg(&mut regs, *dst, v)?;
                    }
                    BpOp::SetVar { name, src } => {
                        let v = get_reg(&regs, *src)?.clone();
                        instance.vars.insert(name.clone(), v);
                    }
                    BpOp::GetElapsedTime { dst } => {
                        set_reg(&mut regs, *dst, ScriptValue::Float(host.elapsed_time()))?;
                    }
                    BpOp::GetDeltaTime { dst } | BpOp::LoadEventDelta { dst } => {
                        set_reg(&mut regs, *dst, ScriptValue::Float(host.delta_time()))?;
                    }
                    BpOp::LoadEventEntity { dst } => {
                        set_reg(&mut regs, *dst, ScriptValue::Entity(Uuid::nil()))?;
                    }
                    BpOp::LoadEventSignalValue { dst } => {
                        set_reg(&mut regs, *dst, ScriptValue::Float(0.0))?;
                    }
                    BpOp::GetPosition { dst } => {
                        set_reg(&mut regs, *dst, ScriptValue::Vec3(host.get_position()))?;
                    }
                    BpOp::GetInputKey { dst, key } => {
                        let k = get_reg(&regs, *key)?.to_string();
                        set_reg(&mut regs, *dst, ScriptValue::Bool(host.is_key_down(&k)))?;
                    }
                    BpOp::Add { dst, a, b } => {
                        let va = get_reg(&regs, *a)?.coerce_float();
                        let vb = get_reg(&regs, *b)?.coerce_float();
                        set_reg(&mut regs, *dst, ScriptValue::Float(va + vb))?;
                    }
                    BpOp::Sub { dst, a, b } => {
                        let va = get_reg(&regs, *a)?.coerce_float();
                        let vb = get_reg(&regs, *b)?.coerce_float();
                        set_reg(&mut regs, *dst, ScriptValue::Float(va - vb))?;
                    }
                    BpOp::Mul { dst, a, b } => {
                        let va = get_reg(&regs, *a)?.coerce_float();
                        let vb = get_reg(&regs, *b)?.coerce_float();
                        set_reg(&mut regs, *dst, ScriptValue::Float(va * vb))?;
                    }
                    BpOp::Div { dst, a, b } => {
                        let va = get_reg(&regs, *a)?.coerce_float();
                        let vb = get_reg(&regs, *b)?.coerce_float();
                        let res = if vb == 0.0 { 0.0 } else { va / vb };
                        set_reg(&mut regs, *dst, ScriptValue::Float(res))?;
                    }
                    BpOp::Sin { dst, x } => {
                        let vx = get_reg(&regs, *x)?.coerce_float();
                        set_reg(&mut regs, *dst, ScriptValue::Float(vx.sin()))?;
                    }
                    BpOp::Cos { dst, x } => {
                        let vx = get_reg(&regs, *x)?.coerce_float();
                        set_reg(&mut regs, *dst, ScriptValue::Float(vx.cos()))?;
                    }
                    BpOp::Lerp { dst, a, b, t } => {
                        let va = get_reg(&regs, *a)?.coerce_float();
                        let vb = get_reg(&regs, *b)?.coerce_float();
                        let vt = get_reg(&regs, *t)?.coerce_float();
                        set_reg(&mut regs, *dst, ScriptValue::Float(va + (vb - va) * vt))?;
                    }
                    BpOp::Clamp {
                        dst,
                        value,
                        min,
                        max,
                    } => {
                        let v = get_reg(&regs, *value)?.coerce_float();
                        let lo = get_reg(&regs, *min)?.coerce_float();
                        let hi = get_reg(&regs, *max)?.coerce_float();
                        let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
                        set_reg(&mut regs, *dst, ScriptValue::Float(v.clamp(lo, hi)))?;
                    }
                    BpOp::CompareGt { dst, a, b } => {
                        let va = get_reg(&regs, *a)?.coerce_float();
                        let vb = get_reg(&regs, *b)?.coerce_float();
                        set_reg(&mut regs, *dst, ScriptValue::Bool(va > vb))?;
                    }
                    BpOp::CompareLt { dst, a, b } => {
                        let va = get_reg(&regs, *a)?.coerce_float();
                        let vb = get_reg(&regs, *b)?.coerce_float();
                        set_reg(&mut regs, *dst, ScriptValue::Bool(va < vb))?;
                    }
                    BpOp::CompareEq { dst, a, b } => {
                        let va = get_reg(&regs, *a)?;
                        let vb = get_reg(&regs, *b)?;
                        let eq = match (va, vb) {
                            (ScriptValue::Float(x), ScriptValue::Int(y)) => *x == (*y as f32),
                            (ScriptValue::Int(x), ScriptValue::Float(y)) => (*x as f32) == *y,
                            _ => va == vb,
                        };
                        set_reg(&mut regs, *dst, ScriptValue::Bool(eq))?;
                    }
                    BpOp::Vec3Make { dst, x, y, z } => {
                        let vx = get_reg(&regs, *x)?.coerce_float();
                        let vy = get_reg(&regs, *y)?.coerce_float();
                        let vz = get_reg(&regs, *z)?.coerce_float();
                        set_reg(&mut regs, *dst, ScriptValue::Vec3(Vec3::new(vx, vy, vz)))?;
                    }
                    BpOp::Vec3Break { vec, x, y, z } => {
                        let v = get_reg(&regs, *vec)?.coerce_vec3();
                        set_reg(&mut regs, *x, ScriptValue::Float(v.x))?;
                        set_reg(&mut regs, *y, ScriptValue::Float(v.y))?;
                        set_reg(&mut regs, *z, ScriptValue::Float(v.z))?;
                    }
                    BpOp::Vec3Add { dst, a, b } => {
                        let va = get_reg(&regs, *a)?.coerce_vec3();
                        let vb = get_reg(&regs, *b)?.coerce_vec3();
                        set_reg(&mut regs, *dst, ScriptValue::Vec3(va + vb))?;
                    }
                    BpOp::Vec3Scale { dst, vec, scale } => {
                        let v = get_reg(&regs, *vec)?.coerce_vec3();
                        let s = get_reg(&regs, *scale)?.coerce_float();
                        set_reg(&mut regs, *dst, ScriptValue::Vec3(v * s))?;
                    }
                    BpOp::SetPosition { pos } => {
                        let v = get_reg(&regs, *pos)?.coerce_vec3();
                        host.set_position(v);
                    }
                    BpOp::TranslateEntity { delta } => {
                        let v = get_reg(&regs, *delta)?.coerce_vec3();
                        host.translate(v);
                    }
                    BpOp::RotateEntity { euler_deg } => {
                        let v = get_reg(&regs, *euler_deg)?.coerce_vec3();
                        host.rotate_euler_deg(v);
                    }
                    BpOp::SetScale { scale } => {
                        let v = get_reg(&regs, *scale)?.coerce_vec3();
                        host.set_scale(v);
                    }
                    BpOp::ApplyImpulse { impulse } => {
                        let v = get_reg(&regs, *impulse)?.coerce_vec3();
                        host.apply_impulse_3d(v);
                    }
                    BpOp::EmitSignal { name, value } => {
                        let n = get_reg(&regs, *name)?.to_string();
                        let v = get_reg(&regs, *value)?.clone();
                        host.emit_signal(&n, v);
                    }
                    BpOp::PrintLog { message } => {
                        let m = get_reg(&regs, *message)?.to_string();
                        host.log_info(&m);
                    }
                    BpOp::Jump { target } => {
                        pc = *target;
                    }
                    BpOp::JumpIfFalse { cond, target } => {
                        if !get_reg(&regs, *cond)?.coerce_bool() {
                            pc = *target;
                        }
                    }
                    BpOp::JumpIfGe { lhs, rhs, target } => {
                        let a = get_reg(&regs, *lhs)?.coerce_int();
                        let b = get_reg(&regs, *rhs)?.coerce_int();
                        if a >= b {
                            pc = *target;
                        }
                    }
                    BpOp::IncInt { reg } => {
                        let v = get_reg(&regs, *reg)?.coerce_int();
                        set_reg(&mut regs, *reg, ScriptValue::Int(v.wrapping_add(1)))?;
                    }
                    BpOp::CallSub { target } => {
                        if call_stack.len() >= Self::MAX_CALL_DEPTH {
                            return Err(RuntimeError::CallDepthExceeded {
                                limit: Self::MAX_CALL_DEPTH,
                            });
                        }
                        call_stack.push(pc);
                        pc = *target;
                    }
                    BpOp::Ret => {
                        if let Some(ret_pc) = call_stack.pop() {
                            pc = ret_pc;
                        } else {
                            break;
                        }
                    }
                }
            }
        }

        Ok(steps)
    }
}

fn get_reg(regs: &[ScriptValue], reg: Reg) -> Result<&ScriptValue, RuntimeError> {
    regs.get(reg as usize).ok_or(RuntimeError::InvalidRegister {
        reg,
        count: regs.len(),
    })
}

fn set_reg(regs: &mut [ScriptValue], reg: Reg, value: ScriptValue) -> Result<(), RuntimeError> {
    let count = regs.len();
    let slot = regs
        .get_mut(reg as usize)
        .ok_or(RuntimeError::InvalidRegister { reg, count })?;
    *slot = value;
    Ok(())
}
