//! 3D rigid-body physics world backed by `rapier3d`.

use aether_core::{EntityGuid, SignalBus, SignalPayload};
use aether_scene::{
    Active, BodyType, Collider3DDesc, Collider3DShape, RigidBody3DDesc, Scene, Transform,
};
use glam::{Quat, Vec3};
use aether_core::hecs::Entity;
use rapier3d::parry::shape::SharedShape;
use rapier3d::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{self, Receiver, Sender};

const DEFAULT_GRAVITY_3D: Vec3 = Vec3::new(0.0, -9.81, 0.0);
const MIN_EXTENT: f32 = 1e-4;
const POSE_EPSILON: f32 = 1e-6;

/// Result of a 3D raycast query against the physics world.
#[derive(Clone, Debug)]
pub struct RaycastHit3D {
    pub entity: Entity,
    pub guid: Option<EntityGuid>,
    pub point: Vec3,
    pub normal: Vec3,
    pub toi: f32,
}

#[derive(Clone, Debug)]
struct BodyEntry3D {
    body_handle: RigidBodyHandle,
    collider_handle: Option<ColliderHandle>,
    guid: Option<EntityGuid>,
    body_desc: Option<RigidBody3DDesc>,
    collider_desc: Option<Collider3DDesc>,
    last_scale: Vec3,
    last_static_pose: Option<(Vec3, Quat)>,
}

/// Unified 3D physics simulation synchronized with an [`aether_scene::Scene`].
pub struct PhysicsWorld3D {
    gravity: Vec3,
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
    entities: HashMap<Entity, BodyEntry3D>,
    collider_to_entity: HashMap<ColliderHandle, Entity>,
    removed_collider_guids: HashMap<ColliderHandle, EntityGuid>,
}

impl Default for PhysicsWorld3D {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicsWorld3D {
    /// Creates an empty 3D physics world with default gravity `(0.0, -9.81, 0.0)`.
    pub fn new() -> Self {
        Self::with_gravity(DEFAULT_GRAVITY_3D)
    }

    /// Creates an empty 3D physics world with the specified gravity vector.
    pub fn with_gravity(gravity: Vec3) -> Self {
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
    pub fn set_gravity(&mut self, gravity: Vec3) {
        self.gravity = gravity;
    }

    /// Returns the current gravity acceleration vector in m/s².
    pub fn gravity(&self) -> Vec3 {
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

    /// Synchronizes Rapier rigid bodies and colliders with `scene`.
    ///
    /// Entities marked with `Active(false)` are excluded and removed if previously tracked.
    /// Entities with a [`Collider3DDesc`] but no [`RigidBody3DDesc`] are represented as fixed bodies.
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
                Option<&RigidBody3DDesc>,
                Option<&Collider3DDesc>,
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

        // Remove entities that are no longer active, despawned, or lack physics descriptors.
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
    /// `Transform`, and emits `physics.collision_enter` / `physics.collision_exit` signals.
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
            to_rapier_vec3(self.gravity),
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

        // Drain unused auxiliary channels so they never grow unbounded.
        while self.contact_force_receiver.try_recv().is_ok() {}
        while self.soft_body_tear_receiver.try_recv().is_ok() {}

        // Write Dynamic body poses back to scene Transforms (Fixed/Kinematic remain untouched).
        for (&entity, entry) in &self.entities {
            if let Some(rb) = self.bodies.get(entry.body_handle) {
                if rb.is_dynamic() {
                    let pose = rb.position();
                    let pos = from_rapier_vec3(pose.translation);
                    let rot = from_rapier_rot3(pose.rotation);
                    if let Ok(mut transform) = scene.world.get::<&mut Transform>(entity) {
                        transform.position = pos;
                        transform.rotation = rot;
                    }
                }
            }
        }

        // Emit collision enter/exit signals on the SignalBus.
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

    /// Applies an instantaneous linear impulse to a dynamic rigid body and wakes it.
    pub fn apply_impulse(&mut self, entity: Entity, impulse: Vec3) -> bool {
        let Some(entry) = self.entities.get(&entity) else {
            return false;
        };
        let Some(rb) = self.bodies.get_mut(entry.body_handle) else {
            return false;
        };
        if !rb.is_dynamic() {
            return false;
        }
        rb.apply_impulse(to_rapier_vec3(impulse), true);
        true
    }

    /// Sets the linear velocity of a dynamic rigid body and wakes it.
    pub fn set_linear_velocity(&mut self, entity: Entity, vel: Vec3) -> bool {
        let Some(entry) = self.entities.get(&entity) else {
            return false;
        };
        let Some(rb) = self.bodies.get_mut(entry.body_handle) else {
            return false;
        };
        if !rb.is_dynamic() {
            return false;
        }
        rb.set_linvel(to_rapier_vec3(vel), true);
        true
    }

    /// Casts a ray from `origin` along `dir` up to `max_dist` world units and returns the closest hit.
    pub fn raycast(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<RaycastHit3D> {
        if !origin.is_finite() || !dir.is_finite() || !max_dist.is_finite() || max_dist < 0.0 {
            return None;
        }
        let len = dir.length();
        if len <= 1e-6 {
            return None;
        }
        let unit_dir = dir / len;
        let ray = Ray::new(to_rapier_vec3(origin), to_rapier_vec3(unit_dir));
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
        Some(RaycastHit3D {
            entity,
            guid,
            point: origin + unit_dir * toi,
            normal: from_rapier_vec3(hit.normal),
            toi,
        })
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
        rb_desc: Option<RigidBody3DDesc>,
        col_desc: Option<Collider3DDesc>,
    ) {
        let body_type = rb_desc.map_or(BodyType::Fixed, |d| d.body_type);
        let pose = to_rapier_pose3(transform.position, transform.rotation);
        let mut builder = RigidBodyBuilder::new(to_rapier_body_type(body_type)).pose(pose);

        if let Some(desc) = rb_desc {
            builder = builder
                .linear_damping(desc.linear_damping.max(0.0))
                .angular_damping(desc.angular_damping.max(0.0))
                .gravity_scale(desc.gravity_scale);
            if desc.lock_rotations {
                builder = builder.lock_rotations();
            }
            if col_desc.is_none() && body_type == BodyType::Dynamic {
                builder = builder.additional_mass(desc.mass.max(MIN_EXTENT));
            }
        }

        let body_handle = self.bodies.insert(builder.build());
        let scale = safe_scale_3d(transform.scale);
        let collider_handle = col_desc.map(|desc| {
            let mass_override = rb_desc
                .filter(|r| r.body_type == BodyType::Dynamic)
                .map(|r| r.mass.max(MIN_EXTENT));
            let collider = build_collider_3d(desc, scale, mass_override);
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

        let last_static_pose = (body_type != BodyType::Dynamic)
            .then_some((transform.position, sanitize_quat(transform.rotation)));
        self.entities.insert(
            entity,
            BodyEntry3D {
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
        rb_desc: Option<RigidBody3DDesc>,
        col_desc: Option<Collider3DDesc>,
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
                    rb.lock_rotations(desc.lock_rotations, true);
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

        // Sync kinematic position targets and moved static bodies from scene Transform.
        let clean_rot = sanitize_quat(transform.rotation);
        let pose = to_rapier_pose3(transform.position, clean_rot);
        match new_body_type {
            BodyType::KinematicPosition => {
                if let Some(rb) = self.bodies.get_mut(entry.body_handle) {
                    rb.set_next_kinematic_position(pose);
                }
                entry.last_static_pose = Some((transform.position, clean_rot));
            }
            BodyType::Fixed => {
                let moved = entry.last_static_pose.is_none_or(|(p, r)| {
                    p.distance_squared(transform.position) > POSE_EPSILON * POSE_EPSILON
                        || r.dot(clean_rot).abs() < 1.0 - POSE_EPSILON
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
                    entry.last_static_pose = Some((transform.position, clean_rot));
                }
            }
            BodyType::Dynamic => {
                entry.last_static_pose = None;
            }
        }

        // Sync collider creation, removal, or property/shape updates.
        let scale = safe_scale_3d(transform.scale);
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
                let collider = build_collider_3d(desc, scale, mass_override);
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
                            co.set_shape(build_shape_3d(desc.shape, scale));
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

fn to_rapier_vec3(v: Vec3) -> Vector {
    Vector::new(v.x, v.y, v.z)
}

fn from_rapier_vec3(v: Vector) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

fn sanitize_quat(q: Quat) -> Quat {
    if q.is_finite() && q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

fn to_rapier_pose3(position: Vec3, rotation: Quat) -> Pose {
    let q = sanitize_quat(rotation);
    Pose::from_parts(to_rapier_vec3(position), Rotation::from_xyzw(q.x, q.y, q.z, q.w))
}

fn from_rapier_rot3(r: Rotation) -> Quat {
    sanitize_quat(Quat::from_xyzw(r.x, r.y, r.z, r.w))
}

fn safe_scale_3d(scale: Vec3) -> Vec3 {
    let component = |v: f32| {
        if v.is_finite() {
            v.abs().max(MIN_EXTENT)
        } else {
            1.0
        }
    };
    Vec3::new(component(scale.x), component(scale.y), component(scale.z))
}

fn build_shape_3d(shape: Collider3DShape, scale: Vec3) -> SharedShape {
    match shape {
        Collider3DShape::Cuboid(half_extents) => {
            let hx = (half_extents.x.abs() * scale.x).max(MIN_EXTENT);
            let hy = (half_extents.y.abs() * scale.y).max(MIN_EXTENT);
            let hz = (half_extents.z.abs() * scale.z).max(MIN_EXTENT);
            SharedShape::cuboid(hx, hy, hz)
        }
        Collider3DShape::Ball(radius) => {
            let max_s = scale.x.max(scale.y).max(scale.z);
            SharedShape::ball((radius.abs() * max_s).max(MIN_EXTENT))
        }
        Collider3DShape::CapsuleY {
            half_height,
            radius,
        } => {
            let radial_scale = scale.x.max(scale.z);
            SharedShape::capsule_y(
                (half_height.abs() * scale.y).max(MIN_EXTENT),
                (radius.abs() * radial_scale).max(MIN_EXTENT),
            )
        }
    }
}

fn build_collider_3d(desc: Collider3DDesc, scale: Vec3, mass_override: Option<f32>) -> Collider {
    let mut builder = ColliderBuilder::new(build_shape_3d(desc.shape, scale))
        .restitution(desc.restitution)
        .friction(desc.friction)
        .sensor(desc.is_sensor)
        .active_events(ActiveEvents::COLLISION_EVENTS);
    if let Some(mass) = mass_override {
        builder = builder.mass(mass);
    }
    builder.build()
}
