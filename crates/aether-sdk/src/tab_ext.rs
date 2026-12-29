//! Custom editor tab extension traits and deferred editor commands.

use aether_core::hecs::Entity;
use aether_scene::Scene;
use glam::Vec3;

/// Deferred editor mutation or UI action emitted by an [`EditorTabExtension`].
#[derive(Clone, Debug, PartialEq)]
pub enum ExtensionCommand {
    /// Requests the editor to select the given entity.
    SelectEntity(Entity),
    /// Displays a transient toast notification.
    Toast(String),
    /// Writes an informational message to the editor console.
    LogInfo(String),
    /// Requests spawning an empty entity at a world-space position.
    SpawnEmpty { name: String, position: Vec3 },
}

/// Scene snapshot and command queue passed when rendering an [`EditorTabExtension`].
pub struct ExtensionUiContext<'a> {
    pub scene: &'a Scene,
    pub selected_entity: Option<Entity>,
    pub camera_pivot: Vec3,
    pub commands: &'a mut Vec<ExtensionCommand>,
}

/// Extension trait for custom dockable editor panels rendered with `egui`.
pub trait EditorTabExtension: Send {
    /// Stable unique identifier (e.g. `"aether.scene_stats"`).
    fn id(&self) -> &str;
    /// Dock tab title shown in the editor UI.
    fn title(&self) -> &str;
    /// Grouping category (e.g. `"Diagnostics"`).
    fn category(&self) -> &str;
    /// Short description shown in the extension manager UI.
    fn description(&self) -> &str;
    /// Renders the extension's panel UI and pushes any actions onto `ctx.commands`.
    fn render_ui(&mut self, ctx: &mut ExtensionUiContext<'_>, ui: &mut egui::Ui);
}
