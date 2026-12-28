//! Hierarchical ECS scene graph with cycle prevention, BFS transform propagation, and cloning.

use crate::components::{
    Active, CameraComponent, GlobalTransform, Hierarchy, LayerMask, Name, Transform,
};
use crate::serialization::clone_entity_subtree_components;
use aether_core::EntityGuid;
use glam::Mat4;
use hecs::{Entity, World};
use std::collections::{HashMap, HashSet, VecDeque};
use thiserror::Error;

/// Errors returned by scene hierarchy, lookup, serialization, and prefab operations.
#[derive(Debug, Error)]
pub enum SceneError {
    #[error("Entity {0:?} does not exist in the scene")]
    EntityNotFound(Entity),
    #[error("Entity GUID {0} does not exist in the scene")]
    GuidNotFound(EntityGuid),
    #[error("Entity {0:?} cannot be parented to itself")]
    SelfParent(Entity),
    #[error("Reparenting {child:?} under {parent:?} would create a hierarchy cycle")]
    CycleDetected { child: Entity, parent: Entity },
    #[error("Duplicate entity GUID {0}")]
    DuplicateGuid(EntityGuid),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("RON serialization error: {0}")]
    Serialize(String),
    #[error("RON deserialization error: {0}")]
    Deserialize(String),
    #[error("Invalid prefab: {0}")]
    PrefabInvalid(String),
}

/// Hierarchical ECS scene container tracking root entities and persistent GUID mappings.
pub struct Scene {
    pub name: String,
    pub world: World,
    guid_to_entity: HashMap<EntityGuid, Entity>,
    roots: Vec<Entity>,
}

impl Default for Scene {
    fn default() -> Self {
        Self::new("Untitled Scene")
    }
}

impl Scene {
    /// Creates an empty scene with the given name.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            world: World::new(),
            guid_to_entity: HashMap::new(),
            roots: Vec::new(),
        }
    }

    /// Spawns a new root entity with a generated [`EntityGuid`] and default core components.
    pub fn spawn_entity(&mut self, name: impl Into<String>) -> Entity {
        self.spawn_with_guid(EntityGuid::new(), name)
    }

    /// Spawns a new root entity with an explicit [`EntityGuid`] and default core components.
    pub fn spawn_with_guid(&mut self, guid: EntityGuid, name: impl Into<String>) -> Entity {
        if let Some(&existing) = self.guid_to_entity.get(&guid) {
            if self.is_alive(existing) {
                tracing::warn!(
                    "spawn_with_guid called with already-live GUID {guid}; updating lookup mapping"
                );
            }
        }
        let entity = self.world.spawn((
            guid,
            Name(name.into()),
            Active(true),
            LayerMask::default(),
            Transform::default(),
            GlobalTransform::default(),
            Hierarchy::default(),
        ));
        self.guid_to_entity.insert(guid, entity);
        self.roots.push(entity);
        entity
    }

    /// Despawns `entity` and all of its descendants, updating parent/root links and GUID map.
    pub fn despawn_recursive(&mut self, entity: Entity) {
        if !self.is_alive(entity) {
            return;
        }

        // Detach from parent or roots list.
        if let Some(parent) = self.parent_of(entity) {
            if let Ok(mut h) = self.world.get::<&mut Hierarchy>(parent) {
                h.children.retain(|&c| c != entity);
            }
        } else {
            self.roots.retain(|&r| r != entity);
        }

        // Collect entire subtree iteratively to avoid stack overflow on deep hierarchies.
        let mut queue = VecDeque::from([entity]);
        let mut visited = HashSet::new();
        while let Some(current) = queue.pop_front() {
            if !visited.insert(current) {
                continue;
            }
            for child in self.children_of(current) {
                queue.push_back(child);
            }
        }

        for target in visited {
            if let Some(guid) = self.guid_of(target) {
                if self.guid_to_entity.get(&guid) == Some(&target) {
                    self.guid_to_entity.remove(&guid);
                }
            }
            let _ = self.world.despawn(target);
        }
    }

    /// Sets `child`'s parent to `new_parent`, rejecting self-parenting and ancestor cycles.
    pub fn set_parent(
        &mut self,
        child: Entity,
        new_parent: Option<Entity>,
    ) -> Result<(), SceneError> {
        if !self.is_alive(child) {
            return Err(SceneError::EntityNotFound(child));
        }

        if let Some(parent) = new_parent {
            if !self.is_alive(parent) {
                return Err(SceneError::EntityNotFound(parent));
            }
            if parent == child {
                return Err(SceneError::SelfParent(child));
            }
            // Walk ancestor chain from `parent` upward to ensure `child` is not an ancestor.
            let mut cursor = Some(parent);
            let mut seen = HashSet::new();
            while let Some(node) = cursor {
                if node == child {
                    return Err(SceneError::CycleDetected { child, parent });
                }
                if !seen.insert(node) {
                    break;
                }
                cursor = self.parent_of(node);
            }
        }

        let old_parent = self.parent_of(child);
        if old_parent == new_parent {
            return Ok(());
        }

        // Detach from old parent or roots.
        if let Some(op) = old_parent {
            if let Ok(mut h) = self.world.get::<&mut Hierarchy>(op) {
                h.children.retain(|&c| c != child);
            }
        } else {
            self.roots.retain(|&r| r != child);
        }

        // Update child hierarchy link.
        let child_updated = match self.world.get::<&mut Hierarchy>(child) {
            Ok(mut h) => {
                h.parent = new_parent;
                true
            }
            Err(_) => false,
        };
        if !child_updated {
            let _ = self.world.insert_one(
                child,
                Hierarchy {
                    parent: new_parent,
                    children: Vec::new(),
                },
            );
        }

        // Attach to new parent or roots.
        if let Some(np) = new_parent {
            let parent_updated = match self.world.get::<&mut Hierarchy>(np) {
                Ok(mut h) => {
                    h.children.push(child);
                    true
                }
                Err(_) => false,
            };
            if !parent_updated {
                let _ = self.world.insert_one(
                    np,
                    Hierarchy {
                        parent: None,
                        children: vec![child],
                    },
                );
            }
        } else {
            self.roots.push(child);
        }

        Ok(())
    }

    /// Returns direct children of `entity` in sibling order.
    pub fn children_of(&self, entity: Entity) -> Vec<Entity> {
        self.world
            .get::<&Hierarchy>(entity)
            .map(|h| h.children.clone())
            .unwrap_or_default()
    }

    /// Returns the parent of `entity`, if any.
    pub fn parent_of(&self, entity: Entity) -> Option<Entity> {
        self.world.get::<&Hierarchy>(entity).ok().and_then(|h| h.parent)
    }

    /// Returns root entities in scene order.
    pub fn roots(&self) -> &[Entity] {
        &self.roots
    }

    /// Resolves a persistent [`EntityGuid`] to a live [`Entity`].
    pub fn entity_by_guid(&self, guid: EntityGuid) -> Option<Entity> {
        let entity = *self.guid_to_entity.get(&guid)?;
        self.is_alive(entity).then_some(entity)
    }

    /// Returns the persistent [`EntityGuid`] assigned to `entity`.
    pub fn guid_of(&self, entity: Entity) -> Option<EntityGuid> {
        self.world.get::<&EntityGuid>(entity).ok().map(|g| *g)
    }

    /// Returns all live entities in the world.
    pub fn all_entities(&self) -> Vec<Entity> {
        self.world.iter().map(|e| e.entity()).collect()
    }

    /// Returns the total number of live entities in the world.
    pub fn entity_count(&self) -> usize {
        self.world.len() as usize
    }

    /// Returns `true` if `entity` is currently alive in the world.
    pub fn is_alive(&self, entity: Entity) -> bool {
        self.world.contains(entity)
    }

    /// Recomputes every [`GlobalTransform`] using O(N) level-ordered BFS from the roots.
    pub fn propagate_transforms(&mut self) {
        let mut queue = VecDeque::with_capacity(self.entity_count());
        for &root in &self.roots {
            if self.is_alive(root) {
                queue.push_back((root, Mat4::IDENTITY));
            }
        }

        while let Some((entity, parent_world)) = queue.pop_front() {
            let local = self
                .world
                .get::<&Transform>(entity)
                .map(|t| t.local_matrix())
                .unwrap_or(Mat4::IDENTITY);
            let world_mat = parent_world * local;

            let gt_updated = match self.world.get::<&mut GlobalTransform>(entity) {
                Ok(mut gt) => {
                    gt.0 = world_mat;
                    true
                }
                Err(_) => false,
            };
            if !gt_updated {
                let _ = self.world.insert_one(entity, GlobalTransform(world_mat));
            }

            if let Ok(h) = self.world.get::<&Hierarchy>(entity) {
                for &child in &h.children {
                    if self.is_alive(child) {
                        queue.push_back((child, world_mat));
                    }
                }
            }
        }
    }

    /// Clones `entity` and its entire subtree with fresh GUIDs under the same parent.
    pub fn duplicate_subtree(&mut self, entity: Entity) -> Result<Entity, SceneError> {
        if !self.is_alive(entity) {
            return Err(SceneError::EntityNotFound(entity));
        }

        let original_parent = self.parent_of(entity);
        let cloned_root = clone_entity_subtree_components(self, entity, original_parent)?;
        self.propagate_transforms();
        Ok(cloned_root)
    }

    /// Finds the first entity with the exact given [`Name`].
    pub fn find_by_name(&self, name: &str) -> Option<Entity> {
        self.world
            .query::<(Entity, &Name)>()
            .iter()
            .find(|(_, n)| n.0 == name)
            .map(|(e, _)| e)
    }

    /// Returns the first active primary camera together with its world transform and settings.
    pub fn primary_camera(&self) -> Option<(Entity, GlobalTransform, CameraComponent)> {
        self.world
            .query::<(Entity, &GlobalTransform, &CameraComponent, Option<&Active>)>()
            .iter()
            .find(|(_, _, cam, active)| cam.is_primary && active.is_none_or(|a| a.0))
            .map(|(e, gt, cam, _)| (e, *gt, *cam))
    }
}
