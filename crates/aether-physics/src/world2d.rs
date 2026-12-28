//! 2D rigid-body physics world backed by `rapier2d`.

use aether_core::{EntityGuid, SignalBus, SignalPayload};
use aether_scene::{
    Active, BodyType, Collider2DDesc, Collider2DShape, RigidBody2DDesc, Scene, Transform,
};
use glam::{Quat, Vec2, Vec3};
use aether_core::hecs::Entity;
use rapier2d::parry::shape::SharedShape;
use rapier2d::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{self, Receiver, Sender};

const DEFAULT_GRAVITY_2D: Vec2 = Vec2::new(0.0, -9.81);
const MIN_EXTENT: f32 = 1e-4;
const POSE_EPSILON: f32 = 1e-6;

/// Result of a 2D raycast query against the physics world.
#[derive(Clone, Debug)]
pub struct RaycastHit2D {
    pub entity: Entity,
    pub guid: Option<EntityGuid>,
    pub point: Vec2,
    pub normal: Vec2,
    pub toi: f32,
}

#[derive(Clone, Debug)]
struct BodyEntry2D {
    body_handle: RigidBodyHandle,
    collider_handle: Option<ColliderHandle>,
    guid: Option<EntityGuid>,
    body_desc: Option<RigidBody2DDesc>,
    collider_desc: Option<Collider2DDesc>,
    last_scale: Vec2,
    last_static_pose: Option<(Vec2, f32)>,
}

/// Unified 2D physics simulation synchronized with an [`aether_scene::Scene`].
///
/// Maps `(Transform::position.x, Transform::position.y)` and Z-axis rotation cleanly to and from
/// Rapier 2D while leaving `Transform::position.z` intact for sprite sorting/depth layering.
pub struct PhysicsWorld2D {
    gravity: Vec2,
    integration_parameters: IntegrationParameters,
    physics_pipeline: PhysicsPipeline,
    islands: IslandManager,
    broad_phase: BroadPhaseBvh,
    narrow_phase: NarrowPhase,
    bodies: RigidBodySet,
    colliders: ColliderSet,
    impulse_joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    soft_bodies: SoftBodySet,
    ccd_solver: CCDSolver,
    collision_sender: Sender<CollisionEvent>,
    collision_receiver: Receiver<CollisionEvent>,
    contact_force_sender: Sender<ContactForceEvent>,
    contact_force_receiver: Receiver<ContactForceEvent>,
    soft_body_tear_sender: Sender<SoftBodyTearEvent>,
    soft_body_tear_receiver: Receiver<SoftBodyTearEvent>,
    entities: HashMap<Entity, BodyEntry2D>,
    collider_to_entity: HashMap<ColliderHandle, Entity>,
    removed_collider_guids: HashMap<ColliderHandle, EntityGuid>,
}

impl Default for PhysicsWorld2D {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicsWorld2D {
    /// Creates an empty 2D physics world with default gravity `(0.0, -9.81)`.
    pub fn new() -> Self {
        Self::with_gravity(DEFAULT_GRAVITY_2D)
    }

    /// Creates an empty 2D physics world with the specified gravity vector.
    pub fn with_gravity(gravity: Vec2) -> Self {
        let (collision_sender, collision_receiver) = mpsc::channel();
        let (contact_force_sender, contact_force_receiver) = mpsc::channel();
        let (soft_body_tear_sender, soft_body_tear_receiver) = mpsc::channel();
        Self {
            gravity,
            integration_parameters: IntegrationParameters::default(),
            physics_pipeline: PhysicsPipeline::new(),
            islands: IslandManager::new(),
            broad_phase: DefaultBroadPhase::default(),
            narrow_phase: NarrowPhase::new(),
            bodies: RigidBodySet::new(),
            colliders: ColliderSet::new(),
            impulse_joints: ImpulseJointSet::new(),
            multibody_joints: MultibodyJointSet::new(),
            soft_bodies: SoftBodySet::new(),
            ccd_solver: CCDSolver::new(),
            collision_sender,
            collision_receiver,
            contact_force_sender,
            contact_force_receiver,
            soft_body_tear_sender,
            soft_body_tear_receiver,
            entities: HashMap::new(),
            collider_to_entity: HashMap::new(),
            removed_collider_guids: HashMap::new(),
        }
    }

    /// Sets the gravity acceleration vector in m/s².
    pub fn set_gravity(&mut self, gravity: Vec2) {
        self.gravity = gravity;
    }

    /// Returns the current gravity acceleration vector in m/s².
    pub fn gravity(&self) -> Vec2 {
        self.gravity
    }

    /// Returns the number of live Rapier rigid bodies in this world.
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    /// Returns the number of live Rapier colliders in this world.
    pub fn collider_count(&self) -> usize {
        self.colliders.len()
    }

    /// Clears all bodies, colliders, joints, islands, and pending events while keeping gravity.
    pub fn reset(&mut self) {
        let gravity = self.gravity;
        *self = Self::with_gravity(gravity);
    }

    /// Synchronizes Rapier 2D rigid bodies and colliders with `scene`.
    ///
    /// Entities marked with `Active(false)` are excluded and removed if previously tracked.
    /// Entities with a [`Collider2DDesc`] but no [`RigidBody2DDesc`] are represented as fixed bodies.
    pub fn sync_from_scene(&mut self, scene: &Scene) {
        let mut seen = HashSet::new();
        let mut snapshots = Vec::new();

        for (entity, guid, active, transform, rb_desc, col_desc) in scene
            .world
            .query::<(
                Entity,
                Option<&EntityGuid>,
                Option<&Active>,
                Option<&Transform>,
                Option<&RigidBody2DDesc>,
                Option<&Collider2DDesc>,
            )>()
            .iter()
        {
            if active.is_some_and(|a| !a.0) {
                continue;
            }
            if rb_desc.is_none() && col_desc.is_none() {
                continue;
            }
            seen.insert(entity);
            snapshots.push((
                entity,
                guid.copied(),
                transform.copied().unwrap_or_default(),
                rb_desc.copied(),
                col_desc.copied(),
            ));
        }

        let to_remove: Vec<Entity> = self
            .entities
            .keys()
            .copied()
            .filter(|e| !seen.contains(e))
            .collect();
        for entity in to_remove {
            self.remove_entity(entity);
        }

        for (entity, guid, transform, rb_desc, col_desc) in snapshots {
            if self.entities.contains_key(&entity) {
                self.update_entity(entity, guid, transform, rb_desc, col_desc);
            } else {
                self.insert_entity(entity, guid, transform, rb_desc, col_desc);
            }
        }
    }

    /// Synchronizes from `scene`, advances simulation by `dt`, writes dynamic poses back to
    /// `Transform` (`x`, `y`, and Z-axis rotation), and emits `physics.collision_enter` /
    /// `physics.collision_exit` signals.
    pub fn step(&mut self, dt: f32, scene: &mut Scene, signals: &mut SignalBus) {
        self.sync_from_scene(scene);

        if !dt.is_finite() || dt <= 0.0 {
            return;
        }

        self.integration_parameters.dt = dt;
        let event_handler = ChannelEventCollector::new(
            self.collision_sender.clone(),
            self.contact_force_sender.clone(),
            self.soft_body_tear_sender.clone(),
        );

        self.physics_pipeline.step(
            to_rapier_vec2(self.gravity),
            &self.integration_parameters,
            &mut self.islands,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            &mut self.ccd_solver,
            &(),
            &event_handler,
        );

        while self.contact_force_receiver.try_recv().is_ok() {}
        while self.soft_body_tear_receiver.try_recv().is_ok() {}

        for (&entity, entry) in &self.entities {
            if let Some(rb) = self.bodies.get(entry.body_handle) {
                if rb.is_dynamic() {
                    let pose = rb.position();
                    let pos = from_rapier_vec2(pose.translation);
                    let angle = pose.rotation.angle();
                    if let Ok(mut transform) = scene.world.get::<&mut Transform>(entity) {
                        transform.position.x = pos.x;
                        transform.position.y = pos.y;
                        transform.rotation = Quat::from_rotation_z(angle);
                    }
                }
            }
        }

        while let Ok(event) = self.collision_receiver.try_recv() {
            let (signal_name, c1, c2) = match event {
                CollisionEvent::Started(c1, c2, _) => ("physics.collision_enter", c1, c2),
                CollisionEvent::Stopped(c1, c2, _) => ("physics.collision_exit", c1, c2),
            };
            let g1 = self.guid_for_collider(c1);
            let g2 = self.guid_for_collider(c2);
            if let (Some(guid1), Some(guid2)) = (g1, g2) {
                signals.emit(signal_name, Some(guid1), SignalPayload::Entity(guid2));
                signals.emit(signal_name, Some(guid2), SignalPayload::Entity(guid1));
            }
        }
        self.removed_collider_guids.clear();
    }

    /// Applies an instantaneous 2D linear impulse to a dynamic rigid body and wakes it.
    pub fn apply_impulse(&mut self, entity: Entity, impulse: Vec2) -> bool {
        let Some(entry) = self.entities.get(&entity) else {
            return false;
        };
        let Some(rb) = self.bodies.get_mut(entry.body_handle) else {
            return false;
        };
        if !rb.is_dynamic() {
            return false;
        }
        rb.apply_impulse(to_rapier_vec2(impulse), true);
        true
    }

    /// Sets the 2D linear velocity of a dynamic rigid body and wakes it.
    pub fn set_linear_velocity(&mut self, entity: Entity, vel: Vec2) -> bool {
        let Some(entry) = self.entities.get(&entity) else {
            return false;
        };
        let Some(rb) = self.bodies.get_mut(entry.body_handle) else {
            return false;
        };
        if !rb.is_dynamic() {
            return false;
        }
        rb.set_linvel(to_rapier_vec2(vel), true);
        true
    }

    /// Casts a 2D ray from `origin` along `dir` up to `max_dist` units and returns the closest hit.
    pub fn raycast_2d(&self, origin: Vec2, dir: Vec2, max_dist: f32) -> Option<RaycastHit2D> {
        if !origin.is_finite() || !dir.is_finite() || !max_dist.is_finite() || max_dist < 0.0 {
            return None;
        }
        let len = dir.length();
        if len <= 1e-6 {
            return None;
        }
        let unit_dir = dir / len;
        let ray = Ray::new(to_rapier_vec2(origin), to_rapier_vec2(unit_dir));
        let query_pipeline = self.broad_phase.as_query_pipeline(
            self.narrow_phase.query_dispatcher(),
            &self.bodies,
            &self.colliders,
            QueryFilter::default(),
        );
        let (handle, hit) = query_pipeline.cast_ray_and_get_normal(&ray, max_dist, true)?;
        let &entity = self.collider_to_entity.get(&handle)?;
        let guid = self.entities.get(&entity).and_then(|e| e.guid);
        let toi = hit.time_of_impact;
        Some(RaycastHit2D {
            entity,
            guid,
            point: origin + unit_dir * toi,
            normal: from_rapier_vec2(hit.normal),
            toi,
        })
    }

    /// Returns all entities whose 2D collider contains `point`.
    pub fn point_query_2d(&self, point: Vec2) -> Vec<Entity> {
        if !point.is_finite() {
            return Vec::new();
        }
        let query_pipeline = self.broad_phase.as_query_pipeline(
            self.narrow_phase.query_dispatcher(),
            &self.bodies,
            &self.colliders,
            QueryFilter::default(),
        );
        let mut results = Vec::new();
        let mut seen = HashSet::new();
        for (handle, _) in query_pipeline.intersect_point(to_rapier_vec2(point)) {
            if let Some(&entity) = self.collider_to_entity.get(&handle) {
                if seen.insert(entity) {
                    results.push(entity);
                }
            }
        }
        results
    }

    fn guid_for_collider(&self, handle: ColliderHandle) -> Option<EntityGuid> {
        if let Some(&entity) = self.collider_to_entity.get(&handle) {
            return self.entities.get(&entity).and_then(|e| e.guid);
        }
        self.removed_collider_guids.get(&handle).copied()
    }

    fn insert_entity(
        &mut self,
        entity: Entity,
        guid: Option<EntityGuid>,
        transform: Transform,
        rb_desc: Option<RigidBody2DDesc>,
        col_desc: Option<Collider2DDesc>,
    ) {
        let body_type = rb_desc.map_or(BodyType::Fixed, |d| d.body_type);
        let pos2 = Vec2::new(transform.position.x, transform.position.y);
        let angle = quat_z_angle(transform.rotation);
        let pose = Pose::new(to_rapier_vec2(pos2), angle);
        let mut builder = RigidBodyBuilder::new(to_rapier_body_type(body_type)).pose(pose);

        if let Some(desc) = rb_desc {
            builder = builder
                .linear_damping(desc.linear_damping.max(0.0))
                .angular_damping(desc.angular_damping.max(0.0))
                .gravity_scale(desc.gravity_scale);
            if desc.lock_rotation {
                builder = builder.lock_rotations();
            }
            if col_desc.is_none() && body_type == BodyType::Dynamic {
                builder = builder.additional_mass(desc.mass.max(MIN_EXTENT));
            }
        }

        let body_handle = self.bodies.insert(builder.build());
        let scale = safe_scale_2d(transform.scale);
        let collider_handle = col_desc.map(|desc| {
            let mass_override = rb_desc
                .filter(|r| r.body_type == BodyType::Dynamic)
                .map(|r| r.mass.max(MIN_EXTENT));
            let collider = build_collider_2d(desc, scale, mass_override);
            let handle =
                self.colliders
                    .insert_with_parent(collider, body_handle, &mut self.bodies);
            if let Some(co) = self.colliders.get(handle) {
                self.broad_phase
                    .set_aabb(&self.integration_parameters, handle, co.compute_aabb());
            }
            self.collider_to_entity.insert(handle, entity);
            handle
        });

        let last_static_pose = (body_type != BodyType::Dynamic).then_some((pos2, angle));
        self.entities.insert(
            entity,
            BodyEntry2D {
                body_handle,
                collider_handle,
                guid,
                body_desc: rb_desc,
                collider_desc: col_desc,
                last_scale: scale,
                last_static_pose,
            },
        );
    }

    fn update_entity(
        &mut self,
        entity: Entity,
        guid: Option<EntityGuid>,
        transform: Transform,
        rb_desc: Option<RigidBody2DDesc>,
        col_desc: Option<Collider2DDesc>,
    ) {
        let Some(mut entry) = self.entities.remove(&entity) else {
            return;
        };
        entry.guid = guid;

        let new_body_type = rb_desc.map_or(BodyType::Fixed, |d| d.body_type);
        let old_body_type = entry.body_desc.map_or(BodyType::Fixed, |d| d.body_type);
        let body_changed = entry.body_desc != rb_desc;

        if body_changed {
            if let Some(rb) = self.bodies.get_mut(entry.body_handle) {
                if old_body_type != new_body_type {
                    rb.set_body_type(to_rapier_body_type(new_body_type), true);
                }
                if let Some(desc) = rb_desc {
                    rb.set_linear_damping(desc.linear_damping.max(0.0));
                    rb.set_angular_damping(desc.angular_damping.max(0.0));
                    rb.set_gravity_scale(desc.gravity_scale, true);
                    rb.lock_rotations(desc.lock_rotation, true);
                    if col_desc.is_none() && new_body_type == BodyType::Dynamic {
                        rb.set_additional_mass(desc.mass.max(MIN_EXTENT), true);
                    } else {
                        rb.set_additional_mass(0.0, false);
                    }
                } else {
                    rb.set_linear_damping(0.0);
                    rb.set_angular_damping(0.0);
                    rb.set_gravity_scale(1.0, false);
                    rb.lock_rotations(false, false);
                    rb.set_additional_mass(0.0, false);
                }
            }
            entry.body_desc = rb_desc;
        }

        let pos2 = Vec2::new(transform.position.x, transform.position.y);
        let angle = quat_z_angle(transform.rotation);
        let pose = Pose::new(to_rapier_vec2(pos2), angle);
        match new_body_type {
            BodyType::KinematicPosition => {
                if let Some(rb) = self.bodies.get_mut(entry.body_handle) {
                    rb.set_next_kinematic_position(pose);
                }
                entry.last_static_pose = Some((pos2, angle));
            }
            BodyType::Fixed => {
                let moved = entry.last_static_pose.is_none_or(|(p, a)| {
                    p.distance_squared(pos2) > POSE_EPSILON * POSE_EPSILON
                        || angle_diff(a, angle).abs() > POSE_EPSILON
                });
                if moved {
                    if let Some(rb) = self.bodies.get_mut(entry.body_handle) {
                        rb.set_position(pose, false);
                    }
                    if let Some(co_handle) = entry.collider_handle {
                        if let Some(co) = self.colliders.get_mut(co_handle) {
                            co.set_position(pose);
                            let aabb = co.compute_aabb();
                            self.broad_phase
                                .set_aabb(&self.integration_parameters, co_handle, aabb);
                        }
                    }
                    entry.last_static_pose = Some((pos2, angle));
                }
            }
            BodyType::Dynamic => {
                entry.last_static_pose = None;
            }
        }

        let scale = safe_scale_2d(transform.scale);
        let scale_changed = (entry.last_scale - scale).length_squared() > POSE_EPSILON * POSE_EPSILON;
        let mass_override = rb_desc
            .filter(|r| r.body_type == BodyType::Dynamic)
            .map(|r| r.mass.max(MIN_EXTENT));

        match (entry.collider_handle, col_desc) {
            (Some(co_handle), None) => {
                if let Some(g) = entry.guid {
                    self.removed_collider_guids.insert(co_handle, g);
                }
                self.collider_to_entity.remove(&co_handle);
                self.colliders.remove(
                    co_handle,
                    &mut self.islands,
                    &mut self.bodies,
                    &mut self.soft_bodies,
                    true,
                );
                entry.collider_handle = None;
                entry.collider_desc = None;
                if new_body_type == BodyType::Dynamic {
                    if let Some(desc) = rb_desc {
                        if let Some(rb) = self.bodies.get_mut(entry.body_handle) {
                            rb.set_additional_mass(desc.mass.max(MIN_EXTENT), true);
                        }
                    }
                }
            }
            (None, Some(desc)) => {
                if let Some(rb) = self.bodies.get_mut(entry.body_handle) {
                    rb.set_additional_mass(0.0, false);
                }
                let collider = build_collider_2d(desc, scale, mass_override);
                let co_handle =
                    self.colliders
                        .insert_with_parent(collider, entry.body_handle, &mut self.bodies);
                if let Some(co) = self.colliders.get(co_handle) {
                    self.broad_phase.set_aabb(
                        &self.integration_parameters,
                        co_handle,
                        co.compute_aabb(),
                    );
                }
                self.collider_to_entity.insert(co_handle, entity);
                entry.collider_handle = Some(co_handle);
                entry.collider_desc = Some(desc);
                entry.last_scale = scale;
            }
            (Some(co_handle), Some(desc)) => {
                let shape_changed =
                    entry.collider_desc.is_none_or(|old| old.shape != desc.shape) || scale_changed;
                let props_changed = entry.collider_desc != Some(desc);
                if shape_changed || props_changed || body_changed {
                    if let Some(co) = self.colliders.get_mut(co_handle) {
                        if shape_changed {
                            co.set_shape(build_shape_2d(desc.shape, scale));
                        }
                        if props_changed {
                            co.set_restitution(desc.restitution);
                            co.set_friction(desc.friction);
                            co.set_sensor(desc.is_sensor);
                            co.set_active_events(ActiveEvents::COLLISION_EVENTS);
                        }
                        if let Some(mass) = mass_override {
                            co.set_mass(mass);
                        }
                        if shape_changed {
                            let aabb = co.compute_aabb();
                            self.broad_phase
                                .set_aabb(&self.integration_parameters, co_handle, aabb);
                        }
                    }
                    entry.collider_desc = Some(desc);
                    entry.last_scale = scale;
                }
            }
            (None, None) => {
                entry.last_scale = scale;
            }
        }

        self.entities.insert(entity, entry);
    }

    fn remove_entity(&mut self, entity: Entity) {
        let Some(entry) = self.entities.remove(&entity) else {
            return;
        };
        if let Some(co_handle) = entry.collider_handle {
            if let Some(g) = entry.guid {
                self.removed_collider_guids.insert(co_handle, g);
            }
            self.collider_to_entity.remove(&co_handle);
        }
        self.bodies.remove(
            entry.body_handle,
            &mut self.islands,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            true,
        );
    }
}

fn to_rapier_body_type(body_type: BodyType) -> RigidBodyType {
    match body_type {
        BodyType::Dynamic => RigidBodyType::Dynamic,
        BodyType::Fixed => RigidBodyType::Fixed,
        BodyType::KinematicPosition => RigidBodyType::KinematicPositionBased,
    }
}

fn to_rapier_vec2(v: Vec2) -> Vector {
    Vector::new(v.x, v.y)
}

fn from_rapier_vec2(v: Vector) -> Vec2 {
    Vec2::new(v.x, v.y)
}

fn quat_z_angle(q: Quat) -> f32 {
    let q = if q.is_finite() && q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    };
    let rotated_x = q * Vec3::X;
    rotated_x.y.atan2(rotated_x.x)
}

fn angle_diff(a: f32, b: f32) -> f32 {
    (b - a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

fn safe_scale_2d(scale: Vec3) -> Vec2 {
    let component = |v: f32| {
        if v.is_finite() {
            v.abs().max(MIN_EXTENT)
        } else {
            1.0
        }
    };
    Vec2::new(component(scale.x), component(scale.y))
}

fn build_shape_2d(shape: Collider2DShape, scale: Vec2) -> SharedShape {
    match shape {
        Collider2DShape::Cuboid(half_extents) => {
            let hx = (half_extents.x.abs() * scale.x).max(MIN_EXTENT);
            let hy = (half_extents.y.abs() * scale.y).max(MIN_EXTENT);
            SharedShape::cuboid(hx, hy)
        }
        Collider2DShape::Ball(radius) => {
            let max_s = scale.x.max(scale.y);
            SharedShape::ball((radius.abs() * max_s).max(MIN_EXTENT))
        }
    }
}

fn build_collider_2d(desc: Collider2DDesc, scale: Vec2, mass_override: Option<f32>) -> Collider {
    let mut builder = ColliderBuilder::new(build_shape_2d(desc.shape, scale))
        .restitution(desc.restitution)
        .friction(desc.friction)
        .sensor(desc.is_sensor)
        .active_events(ActiveEvents::COLLISION_EVENTS);
    if let Some(mass) = mass_override {
        builder = builder.mass(mass);
    }
    builder.build()
}
