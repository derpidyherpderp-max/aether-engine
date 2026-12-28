//! Aether Engine physics crate: unified rapier3d and rapier2d simulation, transform sync, collision signals, raycasting.

pub mod world2d;
pub mod world3d;

pub use world2d::{PhysicsWorld2D, RaycastHit2D};
pub use world3d::{PhysicsWorld3D, RaycastHit3D};
