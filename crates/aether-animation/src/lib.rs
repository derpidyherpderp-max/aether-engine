//! Aether Engine skeletal animation, state machines, blend trees, and keyframe sequencer crate.

pub mod clip;
pub mod ik;
pub mod sequencer;
pub mod skeleton;
pub mod state_machine;

use ron::ser::PrettyConfig;
use thiserror::Error;

pub use clip::{AnimationClip, JointTrack};
pub use ik::{
    canonical_bone_name, retarget_clip, solve_fabrik_ik, solve_two_bone_ik, FabrikIkResult,
    RetargetMap, TwoBoneIkResult,
};
pub use sequencer::{
    EvaluatedSample, InterpMode, Keyframe, KeyframeValue, SequenceAsset, SequencePlayer,
    SequenceTrack, TrackProperty,
};
pub use skeleton::{Joint, JointPose, Skeleton, MAX_JOINTS};
pub use state_machine::{
    ActiveTransition, AnimCondition, AnimSource, AnimState, AnimStateMachine, AnimTransition,
    BlendEntry1D, BlendEntry2D, BlendTree1D, BlendTree2D,
};

/// Errors produced when saving or loading animation assets.
#[derive(Debug, Error)]
pub enum AnimationError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("RON serialize error: {0}")]
    RonSerialize(#[from] ron::Error),
    #[error("RON deserialize error: {0}")]
    RonDeserialize(#[from] ron::error::SpannedError),
}

pub(crate) fn pretty_ron_config() -> PrettyConfig {
    PrettyConfig::new()
        .depth_limit(4)
        .separate_tuple_members(true)
        .enumerate_arrays(false)
}
