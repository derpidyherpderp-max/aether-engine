//! Undo/redo command history for editor scene manipulation.

use crate::components::{Name, Transform};
use crate::scene::Scene;
use crate::serialization::SceneSnapshot;
use aether_core::EntityGuid;
use std::collections::VecDeque;

const DEFAULT_HISTORY_LIMIT: usize = 128;

/// Reversible editing operation targeting a [`Scene`] via persistent [`EntityGuid`]s.
#[derive(Clone, Debug)]
pub enum EditorCommand {
    SetTransform {
        entity: EntityGuid,
        before: Transform,
        after: Transform,
    },
    RenameEntity {
        entity: EntityGuid,
        before: String,
        after: String,
    },
    ReparentEntity {
        entity: EntityGuid,
        before: Option<EntityGuid>,
        after: Option<EntityGuid>,
    },
    Snapshot {
        label: String,
        before: SceneSnapshot,
        after: SceneSnapshot,
    },
}

impl EditorCommand {
    /// Human-readable label shown in the editor UI or Edit menu.
    pub fn label(&self) -> String {
        match self {
            Self::SetTransform { .. } => "Set Transform".to_string(),
            Self::RenameEntity { .. } => "Rename Entity".to_string(),
            Self::ReparentEntity { .. } => "Reparent Entity".to_string(),
            Self::Snapshot { label, .. } => label.clone(),
        }
    }

    fn apply(&self, scene: &mut Scene) {
        match self {
            Self::SetTransform { entity, after, .. } => {
                if let Some(e) = scene.entity_by_guid(*entity) {
                    let _ = scene.world.insert_one(e, *after);
                    scene.propagate_transforms();
                }
            }
            Self::RenameEntity { entity, after, .. } => {
                if let Some(e) = scene.entity_by_guid(*entity) {
                    let _ = scene.world.insert_one(e, Name(after.clone()));
                }
            }
            Self::ReparentEntity { entity, after, .. } => {
                if let Some(child) = scene.entity_by_guid(*entity) {
                    let parent = after.and_then(|g| scene.entity_by_guid(g));
                    let _ = scene.set_parent(child, parent);
                    scene.propagate_transforms();
                }
            }
            Self::Snapshot { after, .. } => {
                *scene = after.restore();
            }
        }
    }

    fn revert(&self, scene: &mut Scene) {
        match self {
            Self::SetTransform { entity, before, .. } => {
                if let Some(e) = scene.entity_by_guid(*entity) {
                    let _ = scene.world.insert_one(e, *before);
                    scene.propagate_transforms();
                }
            }
            Self::RenameEntity { entity, before, .. } => {
                if let Some(e) = scene.entity_by_guid(*entity) {
                    let _ = scene.world.insert_one(e, Name(before.clone()));
                }
            }
            Self::ReparentEntity { entity, before, .. } => {
                if let Some(child) = scene.entity_by_guid(*entity) {
                    let parent = before.and_then(|g| scene.entity_by_guid(g));
                    let _ = scene.set_parent(child, parent);
                    scene.propagate_transforms();
                }
            }
            Self::Snapshot { before, .. } => {
                *scene = before.restore();
            }
        }
    }
}

/// Bounded undo/redo stack for [`EditorCommand`] entries.
#[derive(Clone, Debug)]
pub struct CommandHistory {
    undo_stack: VecDeque<EditorCommand>,
    redo_stack: Vec<EditorCommand>,
    max_len: usize,
}

impl Default for CommandHistory {
    fn default() -> Self {
        Self::new(DEFAULT_HISTORY_LIMIT)
    }
}

impl CommandHistory {
    /// Creates an empty command history retaining at most `max_len` undo steps.
    pub fn new(max_len: usize) -> Self {
        Self {
            undo_stack: VecDeque::new(),
            redo_stack: Vec::new(),
            max_len,
        }
    }

    /// Records a newly executed command and clears the redo stack.
    pub fn push(&mut self, cmd: EditorCommand) {
        if self.max_len == 0 {
            return;
        }
        self.redo_stack.clear();
        while self.undo_stack.len() >= self.max_len {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(cmd);
    }

    /// Reverts the most recent command on `scene`, returning its label if one existed.
    pub fn undo(&mut self, scene: &mut Scene) -> Option<String> {
        let cmd = self.undo_stack.pop_back()?;
        let label = cmd.label();
        cmd.revert(scene);
        self.redo_stack.push(cmd);
        Some(label)
    }

    /// Re-applies the most recently undone command on `scene`, returning its label if one existed.
    pub fn redo(&mut self, scene: &mut Scene) -> Option<String> {
        let cmd = self.redo_stack.pop()?;
        let label = cmd.label();
        cmd.apply(scene);
        self.undo_stack.push_back(cmd);
        Some(label)
    }

    /// Returns `true` if there is at least one command to undo.
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// Returns `true` if there is at least one command to redo.
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Number of undo steps currently stored.
    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    /// Number of redo steps currently stored.
    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    /// Clears both undo and redo stacks.
    pub fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
    }
}
