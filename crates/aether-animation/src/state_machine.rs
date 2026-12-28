//! Animation state machine with 1D/2D blend trees, parameter conditions, and cross-fade transitions.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::clip::AnimationClip;
use crate::skeleton::{blend_pose_slices, blend_weighted_poses, JointPose, Skeleton};
use crate::{pretty_ron_config, AnimationError};

/// Single clip threshold inside a [`BlendTree1D`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlendEntry1D {
    pub threshold: f32,
    pub clip: String,
}

/// 1D linear blend tree driven by a float parameter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlendTree1D {
    pub param: String,
    pub entries: Vec<BlendEntry1D>,
}

/// Single clip coordinate inside a [`BlendTree2D`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlendEntry2D {
    pub pos: [f32; 2],
    pub clip: String,
}

/// 2D inverse-distance-weighted blend tree driven by two float parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlendTree2D {
    pub param_x: String,
    pub param_y: String,
    pub entries: Vec<BlendEntry2D>,
}

/// Evaluation source owned by an [`AnimState`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AnimSource {
    Clip(String),
    Blend1D(BlendTree1D),
    Blend2D(BlendTree2D),
}

/// Guard condition evaluated on an [`AnimTransition`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AnimCondition {
    FloatGreater(String, f32),
    FloatLess(String, f32),
    BoolEq(String, bool),
    Trigger(String),
}

/// Directed transition from one [`AnimState`] to another with cross-fade duration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnimTransition {
    pub to: String,
    pub duration: f32,
    pub conditions: Vec<AnimCondition>,
}

/// State node inside an [`AnimStateMachine`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnimState {
    pub name: String,
    pub source: AnimSource,
    pub speed: f32,
    pub transitions: Vec<AnimTransition>,
}

/// Runtime-only cross-fade transition snapshot.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ActiveTransition {
    pub from_state: String,
    pub to_state: String,
    pub source_poses: Vec<JointPose>,
    pub elapsed: f32,
    pub duration: f32,
}

/// Serializable skeletal animation state machine with runtime parameter evaluation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnimStateMachine {
    pub name: String,
    pub default_state: String,
    pub states: Vec<AnimState>,
    pub float_params: HashMap<String, f32>,
    pub bool_params: HashMap<String, bool>,
    #[serde(skip)]
    triggers: HashSet<String>,
    #[serde(skip)]
    pub current_state: String,
    #[serde(skip)]
    pub state_time: f32,
    #[serde(skip)]
    active_transition: Option<ActiveTransition>,
}

impl AnimStateMachine {
    /// Creates a new state machine initialized to `default_state`.
    pub fn new(
        name: impl Into<String>,
        default_state: impl Into<String>,
        states: Vec<AnimState>,
    ) -> Self {
        let mut sm = Self {
            name: name.into(),
            default_state: default_state.into(),
            states,
            float_params: HashMap::new(),
            bool_params: HashMap::new(),
            triggers: HashSet::new(),
            current_state: String::new(),
            state_time: 0.0,
            active_transition: None,
        };
        sm.reset_runtime();
        sm
    }

    /// Sets a float parameter used by blend trees and transition conditions.
    pub fn set_float(&mut self, name: impl Into<String>, value: f32) {
        self.float_params.insert(name.into(), value);
    }

    /// Sets a boolean parameter used by transition conditions.
    pub fn set_bool(&mut self, name: impl Into<String>, value: bool) {
        self.bool_params.insert(name.into(), value);
    }

    /// Arms a one-shot trigger consumed when a matching transition fires.
    pub fn fire_trigger(&mut self, name: impl Into<String>) {
        self.triggers.insert(name.into());
    }

    /// Returns the name of the currently active state.
    pub fn current_state_name(&self) -> &str {
        &self.current_state
    }

    /// Returns normalized transition progress in `[0, 1]`, or `None` when settled.
    pub fn transition_progress(&self) -> Option<f32> {
        self.active_transition.as_ref().map(|tr| {
            if tr.duration > 1e-6 {
                (tr.elapsed / tr.duration).clamp(0.0, 1.0)
            } else {
                1.0
            }
        })
    }

    /// Resets transient playback state back to `default_state` at time `0.0`.
    pub fn reset_runtime(&mut self) {
        if self.states.iter().any(|s| s.name == self.default_state) {
            self.current_state = self.default_state.clone();
        } else {
            self.current_state = self
                .states
                .first()
                .map(|s| s.name.clone())
                .unwrap_or_default();
        }
        self.state_time = 0.0;
        self.triggers.clear();
        self.active_transition = None;
    }

    /// Advances the state machine by `dt` seconds and returns blended local joint poses.
    pub fn step(
        &mut self,
        dt: f32,
        clips: &HashMap<String, AnimationClip>,
        skeleton: &Skeleton,
    ) -> Vec<JointPose> {
        if self.states.is_empty() {
            return skeleton.rest_poses();
        }
        if !self.states.iter().any(|s| s.name == self.current_state) {
            self.reset_runtime();
        }

        let dt = dt.max(0.0);
        let Some(state_idx) = self.states.iter().position(|s| s.name == self.current_state) else {
            return skeleton.rest_poses();
        };

        let speed = self.states[state_idx].speed;
        self.state_time += dt * speed;

        let current_poses = self.eval_source(&self.states[state_idx].source, clips, skeleton);
        let mut output = if let Some(tr) = self.active_transition.as_mut() {
            tr.elapsed += dt;
            let alpha = if tr.duration > 1e-6 {
                (tr.elapsed / tr.duration).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let blended = blend_pose_slices(&tr.source_poses, &current_poses, alpha);
            if tr.elapsed >= tr.duration {
                self.active_transition = None;
            }
            blended
        } else {
            current_poses
        };

        let fired = self.states[state_idx].transitions.iter().find(|tr| {
            tr.to != self.current_state
                && self.states.iter().any(|s| s.name == tr.to)
                && tr
                    .conditions
                    .iter()
                    .all(|cond| self.evaluate_condition(cond))
        });

        if let Some(tr) = fired.cloned() {
            for cond in &tr.conditions {
                if let AnimCondition::Trigger(name) = cond {
                    self.triggers.remove(name);
                }
            }

            let from_state = self.current_state.clone();
            self.current_state = tr.to.clone();
            self.state_time = 0.0;

            if tr.duration > 1e-6 {
                self.active_transition = Some(ActiveTransition {
                    from_state,
                    to_state: tr.to,
                    source_poses: output.clone(),
                    elapsed: 0.0,
                    duration: tr.duration,
                });
            } else {
                self.active_transition = None;
                if let Some(target_idx) = self.states.iter().position(|s| s.name == self.current_state)
                {
                    output = self.eval_source(&self.states[target_idx].source, clips, skeleton);
                }
            }
        }

        output
    }

    fn evaluate_condition(&self, cond: &AnimCondition) -> bool {
        match cond {
            AnimCondition::FloatGreater(name, threshold) => {
                self.float_params.get(name).copied().unwrap_or(0.0) > *threshold
            }
            AnimCondition::FloatLess(name, threshold) => {
                self.float_params.get(name).copied().unwrap_or(0.0) < *threshold
            }
            AnimCondition::BoolEq(name, expected) => {
                self.bool_params.get(name).copied().unwrap_or(false) == *expected
            }
            AnimCondition::Trigger(name) => self.triggers.contains(name),
        }
    }

    fn eval_source(
        &self,
        source: &AnimSource,
        clips: &HashMap<String, AnimationClip>,
        skeleton: &Skeleton,
    ) -> Vec<JointPose> {
        match source {
            AnimSource::Clip(clip_name) => self.sample_clip(clip_name, clips, skeleton),
            AnimSource::Blend1D(tree) => self.eval_blend_1d(tree, clips, skeleton),
            AnimSource::Blend2D(tree) => self.eval_blend_2d(tree, clips, skeleton),
        }
    }

    fn sample_clip(
        &self,
        clip_name: &str,
        clips: &HashMap<String, AnimationClip>,
        skeleton: &Skeleton,
    ) -> Vec<JointPose> {
        clips
            .get(clip_name)
            .map(|clip| clip.sample_poses(self.state_time, skeleton))
            .unwrap_or_else(|| skeleton.rest_poses())
    }

    fn eval_blend_1d(
        &self,
        tree: &BlendTree1D,
        clips: &HashMap<String, AnimationClip>,
        skeleton: &Skeleton,
    ) -> Vec<JointPose> {
        if tree.entries.is_empty() {
            return skeleton.rest_poses();
        }
        let mut sorted: Vec<&BlendEntry1D> = tree.entries.iter().collect();
        sorted.sort_by(|a, b| a.threshold.total_cmp(&b.threshold));

        let value = self.float_params.get(&tree.param).copied().unwrap_or(0.0);
        if sorted.len() == 1 || value <= sorted[0].threshold {
            return self.sample_clip(&sorted[0].clip, clips, skeleton);
        }
        let last = sorted[sorted.len() - 1];
        if value >= last.threshold {
            return self.sample_clip(&last.clip, clips, skeleton);
        }

        for pair in sorted.windows(2) {
            let (lo, hi) = (pair[0], pair[1]);
            if value >= lo.threshold && value <= hi.threshold {
                let span = hi.threshold - lo.threshold;
                let alpha = if span > 1e-6 {
                    ((value - lo.threshold) / span).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let poses_a = self.sample_clip(&lo.clip, clips, skeleton);
                let poses_b = self.sample_clip(&hi.clip, clips, skeleton);
                return blend_pose_slices(&poses_a, &poses_b, alpha);
            }
        }
        self.sample_clip(&last.clip, clips, skeleton)
    }

    fn eval_blend_2d(
        &self,
        tree: &BlendTree2D,
        clips: &HashMap<String, AnimationClip>,
        skeleton: &Skeleton,
    ) -> Vec<JointPose> {
        if tree.entries.is_empty() {
            return skeleton.rest_poses();
        }
        if tree.entries.len() == 1 {
            return self.sample_clip(&tree.entries[0].clip, clips, skeleton);
        }

        let px = self.float_params.get(&tree.param_x).copied().unwrap_or(0.0);
        let py = self.float_params.get(&tree.param_y).copied().unwrap_or(0.0);

        let mut weighted = Vec::with_capacity(tree.entries.len());
        for entry in &tree.entries {
            let dx = px - entry.pos[0];
            let dy = py - entry.pos[1];
            let dist_sq = dx * dx + dy * dy;
            if dist_sq < 1e-8 {
                return self.sample_clip(&entry.clip, clips, skeleton);
            }
            weighted.push((1.0 / dist_sq, self.sample_clip(&entry.clip, clips, skeleton)));
        }

        let fallback = skeleton.rest_poses();
        blend_weighted_poses(&weighted, &fallback)
    }

    /// Serializes this state machine to a pretty-printed RON string.
    pub fn to_ron_string(&self) -> Result<String, AnimationError> {
        Ok(ron::ser::to_string_pretty(self, pretty_ron_config())?)
    }

    /// Deserializes a state machine from RON and resets transient runtime fields.
    pub fn from_ron_string(s: &str) -> Result<Self, AnimationError> {
        let mut sm: Self = ron::from_str(s)?;
        sm.reset_runtime();
        Ok(sm)
    }

    /// Saves this state machine to a `.ron` file, creating parent directories if needed.
    pub fn save_ron(&self, path: impl AsRef<Path>) -> Result<(), AnimationError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, self.to_ron_string()?)?;
        Ok(())
    }

    /// Loads a state machine from a `.ron` file and resets transient runtime fields.
    pub fn load_ron(path: impl AsRef<Path>) -> Result<Self, AnimationError> {
        let text = fs::read_to_string(path)?;
        Self::from_ron_string(&text)
    }

    /// Built-in demo biped state machine (`Locomotion` 1D blend between `Idle`/`Walk`, plus `Wave`).
    ///
    /// Parameters:
    /// - `speed: f32` (`0.0` = `Idle`, `1.0` = `Walk`)
    /// - `wave: bool` (`true` transitions into `Wave`, `false` returns to `Locomotion`)
    pub fn demo_biped_state_machine() -> Self {
        let states = vec![
            AnimState {
                name: "Locomotion".to_string(),
                source: AnimSource::Blend1D(BlendTree1D {
                    param: "speed".to_string(),
                    entries: vec![
                        BlendEntry1D {
                            threshold: 0.0,
                            clip: "Idle".to_string(),
                        },
                        BlendEntry1D {
                            threshold: 1.0,
                            clip: "Walk".to_string(),
                        },
                    ],
                }),
                speed: 1.0,
                transitions: vec![AnimTransition {
                    to: "Wave".to_string(),
                    duration: 0.25,
                    conditions: vec![AnimCondition::BoolEq("wave".to_string(), true)],
                }],
            },
            AnimState {
                name: "Wave".to_string(),
                source: AnimSource::Clip("Wave".to_string()),
                speed: 1.0,
                transitions: vec![AnimTransition {
                    to: "Locomotion".to_string(),
                    duration: 0.25,
                    conditions: vec![AnimCondition::BoolEq("wave".to_string(), false)],
                }],
            },
        ];

        let mut sm = Self::new("DemoBipedAnimator", "Locomotion", states);
        sm.set_float("speed", 0.0);
        sm.set_bool("wave", false);
        sm
    }
}

#[cfg(test)]
mod tests {
    use glam::{Quat, Vec3};

    use super::*;
    use crate::clip::JointTrack;

    fn demo_clips() -> HashMap<String, AnimationClip> {
        let mut clips = HashMap::new();
        clips.insert("Idle".into(), AnimationClip::demo_biped_idle());
        clips.insert("Walk".into(), AnimationClip::demo_biped_walk());
        clips.insert("Wave".into(), AnimationClip::demo_biped_wave());
        clips
    }

    fn const_clip(name: &str, translation: Vec3, rotation: Quat) -> AnimationClip {
        AnimationClip {
            name: name.into(),
            duration: 1.0,
            looping: true,
            tracks: vec![JointTrack {
                joint_index: 0,
                times: vec![0.0],
                translations: vec![translation],
                rotations: vec![rotation],
                scales: vec![Vec3::ONE],
            }],
        }
    }

    #[test]
    fn blend_tree_1d_interpolates_between_thresholds() {
        let skel = Skeleton::demo_biped();
        let clips = demo_clips();
        let mut sm = AnimStateMachine::demo_biped_state_machine();

        sm.set_float("speed", 0.0);
        let idle_pose = sm.step(0.0, &clips, &skel);
        assert_eq!(idle_pose, clips["Idle"].sample_poses(0.0, &skel));

        sm.set_float("speed", 1.0);
        let walk_pose = sm.step(0.0, &clips, &skel);
        assert_eq!(walk_pose, clips["Walk"].sample_poses(0.0, &skel));

        sm.set_float("speed", 0.5);
        let mid_pose = sm.step(0.0, &clips, &skel);
        let expected_mid = JointPose::lerp(idle_pose[7], walk_pose[7], 0.5);
        assert!((mid_pose[7].rotation.dot(expected_mid.rotation)).abs() > 0.9999);
    }

    #[test]
    fn blend_tree_2d_exact_at_corners_and_balanced_at_center() {
        let skel = Skeleton::demo_biped();
        let mut clips = HashMap::new();
        clips.insert("A".into(), const_clip("A", Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY));
        clips.insert("B".into(), const_clip("B", Vec3::new(2.0, 0.0, 0.0), Quat::IDENTITY));
        clips.insert("C".into(), const_clip("C", Vec3::new(0.0, 2.0, 0.0), Quat::IDENTITY));
        clips.insert("D".into(), const_clip("D", Vec3::new(2.0, 2.0, 0.0), Quat::IDENTITY));

        let mut sm = AnimStateMachine::new(
            "Locomotion2D",
            "Grid",
            vec![AnimState {
                name: "Grid".into(),
                source: AnimSource::Blend2D(BlendTree2D {
                    param_x: "x".into(),
                    param_y: "y".into(),
                    entries: vec![
                        BlendEntry2D { pos: [0.0, 0.0], clip: "A".into() },
                        BlendEntry2D { pos: [1.0, 0.0], clip: "B".into() },
                        BlendEntry2D { pos: [0.0, 1.0], clip: "C".into() },
                        BlendEntry2D { pos: [1.0, 1.0], clip: "D".into() },
                    ],
                }),
                speed: 1.0,
                transitions: vec![],
            }],
        );

        sm.set_float("x", 1.0);
        sm.set_float("y", 0.0);
        assert!((sm.step(0.0, &clips, &skel)[0].translation - Vec3::new(2.0, 0.0, 0.0)).length() < 1e-5);

        sm.set_float("x", 0.5);
        sm.set_float("y", 0.5);
        assert!((sm.step(0.0, &clips, &skel)[0].translation - Vec3::new(1.0, 1.0, 0.0)).length() < 1e-5);
    }

    #[test]
    fn transitions_triggers_and_cross_fade_progress() {
        let skel = Skeleton::demo_biped();
        let clips = demo_clips();
        let mut sm = AnimStateMachine::demo_biped_state_machine();
        assert_eq!(sm.current_state_name(), "Locomotion");
        assert_eq!(sm.transition_progress(), None);

        sm.set_bool("wave", true);
        let _ = sm.step(0.05, &clips, &skel);
        assert_eq!(sm.current_state_name(), "Wave");
        assert_eq!(sm.transition_progress(), Some(0.0));

        let _ = sm.step(0.125, &clips, &skel);
        let progress = sm.transition_progress().expect("transition should be active");
        assert!((progress - 0.5).abs() < 1e-4);

        let _ = sm.step(0.2, &clips, &skel);
        assert_eq!(sm.transition_progress(), None);

        // Trigger test: consumed once transition fires.
        let mut trigger_sm = AnimStateMachine::new(
            "TriggerSM",
            "Idle",
            vec![
                AnimState {
                    name: "Idle".into(),
                    source: AnimSource::Clip("Idle".into()),
                    speed: 1.0,
                    transitions: vec![AnimTransition {
                        to: "Wave".into(),
                        duration: 0.0,
                        conditions: vec![
                            AnimCondition::FloatGreater("energy".into(), 0.5),
                            AnimCondition::Trigger("greet".into()),
                        ],
                    }],
                },
                AnimState {
                    name: "Wave".into(),
                    source: AnimSource::Clip("Wave".into()),
                    speed: 1.0,
                    transitions: vec![AnimTransition {
                        to: "Idle".into(),
                        duration: 0.0,
                        conditions: vec![AnimCondition::FloatLess("energy".into(), 0.2)],
                    }],
                },
            ],
        );
        trigger_sm.set_float("energy", 0.3);
        trigger_sm.fire_trigger("greet");
        let _ = trigger_sm.step(0.016, &clips, &skel);
        assert_eq!(trigger_sm.current_state_name(), "Idle");

        // Trigger stayed armed until all conditions passed.
        trigger_sm.set_float("energy", 0.8);
        let _ = trigger_sm.step(0.016, &clips, &skel);
        assert_eq!(trigger_sm.current_state_name(), "Wave");

        // Going back to Idle should not immediately re-fire Wave because trigger was consumed.
        trigger_sm.set_float("energy", 0.1);
        let _ = trigger_sm.step(0.016, &clips, &skel);
        assert_eq!(trigger_sm.current_state_name(), "Idle");
        trigger_sm.set_float("energy", 0.9);
        let _ = trigger_sm.step(0.016, &clips, &skel);
        assert_eq!(trigger_sm.current_state_name(), "Idle");
    }

    #[test]
    fn ron_round_trip_resets_runtime_state() {
        let skel = Skeleton::demo_biped();
        let clips = demo_clips();
        let mut sm = AnimStateMachine::demo_biped_state_machine();
        sm.set_float("speed", 0.7);
        sm.set_bool("wave", true);
        let _ = sm.step(0.1, &clips, &skel);
        assert_eq!(sm.current_state_name(), "Wave");

        let ron = sm.to_ron_string().expect("serialize");
        let loaded = AnimStateMachine::from_ron_string(&ron).expect("deserialize");
        assert_eq!(loaded.name, sm.name);
        assert_eq!(loaded.default_state, "Locomotion");
        assert_eq!(loaded.current_state_name(), "Locomotion");
        assert_eq!(loaded.state_time, 0.0);
        assert_eq!(loaded.transition_progress(), None);
        assert_eq!(loaded.float_params.get("speed").copied(), Some(0.7));
        assert_eq!(loaded.bool_params.get("wave").copied(), Some(true));
    }
}
