//! Globally unique persistent entity identifiers.

use serde::{Deserialize, Serialize};
use std::fmt;
use uuid::Uuid;

/// Persistent UUID-backed identifier for entities across serialization, undo/redo, and signals.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct EntityGuid(pub Uuid);

impl EntityGuid {
    /// Generates a new random v4 GUID.
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }

    /// Returns the nil (all-zero) GUID.
    pub fn nil() -> Self {
        Self(Uuid::nil())
    }

    /// Wraps an existing [`Uuid`].
    pub fn from_uuid(uuid: Uuid) -> Self {
        Self(uuid)
    }

    /// Returns the inner [`Uuid`].
    pub fn as_uuid(self) -> Uuid {
        self.0
    }
}

impl fmt::Display for EntityGuid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<Uuid> for EntityGuid {
    fn from(uuid: Uuid) -> Self {
        Self(uuid)
    }
}

impl From<EntityGuid> for Uuid {
    fn from(guid: EntityGuid) -> Self {
        guid.0
    }
}
