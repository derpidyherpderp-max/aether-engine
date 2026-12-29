//! Viewport gizmo overlay extension traits and draw command buffers.

use aether_core::hecs::Entity;
use aether_scene::Scene;
use glam::{Quat, Vec3};

/// Engine-agnostic viewport overlay primitive emitted by [`ViewportGizmoExtension`]s.
#[derive(Clone, Debug, PartialEq)]
pub enum GizmoDrawCommand {
    /// World-space line segment.
    Line {
        start: Vec3,
        end: Vec3,
        color: [f32; 4],
        width: f32,
    },
    /// Oriented wireframe box centered at `center`.
    WireBox {
        center: Vec3,
        half_extents: Vec3,
        rotation: Quat,
        color: [f32; 4],
        width: f32,
    },
    /// Wireframe circle centered at `center` lying in the plane perpendicular to `normal`.
    WireCircle {
        center: Vec3,
        normal: Vec3,
        radius: f32,
        segments: u32,
        color: [f32; 4],
        width: f32,
    },
    /// Floating text label anchored at a world-space coordinate.
    Label {
        world_pos: Vec3,
        text: String,
        color: [f32; 4],
    },
}

/// Ordered buffer of [`GizmoDrawCommand`]s collected for a single viewport frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GizmoDrawList {
    commands: Vec<GizmoDrawCommand>,
}

impl GizmoDrawList {
    /// Creates an empty draw list.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a world-space line segment.
    pub fn push_line(&mut self, start: Vec3, end: Vec3, color: [f32; 4], width: f32) {
        self.commands.push(GizmoDrawCommand::Line {
            start,
            end,
            color,
            width,
        });
    }

    /// Appends an oriented wireframe box.
    pub fn push_wire_box(
        &mut self,
        center: Vec3,
        half_extents: Vec3,
        rotation: Quat,
        color: [f32; 4],
        width: f32,
    ) {
        self.commands.push(GizmoDrawCommand::WireBox {
            center,
            half_extents,
            rotation,
            color,
            width,
        });
    }

    /// Appends a wireframe circle with the given plane normal, radius, and segment count.
    pub fn push_wire_circle(
        &mut self,
        center: Vec3,
        normal: Vec3,
        radius: f32,
        segments: u32,
        color: [f32; 4],
        width: f32,
    ) {
        self.commands.push(GizmoDrawCommand::WireCircle {
            center,
            normal,
            radius,
            segments,
            color,
            width,
        });
    }

    /// Appends a world-anchored text label.
    pub fn push_label(&mut self, world_pos: Vec3, text: impl Into<String>, color: [f32; 4]) {
        self.commands.push(GizmoDrawCommand::Label {
            world_pos,
            text: text.into(),
            color,
        });
    }

    /// Returns all recorded draw commands in submission order.
    pub fn commands(&self) -> &[GizmoDrawCommand] {
        &self.commands
    }

    /// Returns `true` if no draw commands have been recorded.
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    /// Returns the number of recorded draw commands.
    pub fn len(&self) -> usize {
        self.commands.len()
    }

    /// Removes all recorded draw commands.
    pub fn clear(&mut self) {
        self.commands.clear();
    }
}

/// Read-only scene snapshot passed to viewport gizmo extensions each frame.
pub struct GizmoDrawContext<'a> {
    pub scene: &'a Scene,
    pub selected_entity: Option<Entity>,
    pub camera_pos: Vec3,
}

/// Extension trait for custom viewport debug overlays and selection gizmos.
pub trait ViewportGizmoExtension: Send {
    /// Stable unique identifier (e.g. `"aether.bounds_and_lights"`).
    fn id(&self) -> &str;
    /// Human-readable display name.
    fn name(&self) -> &str;
    /// Short description shown in the extension manager UI.
    fn description(&self) -> &str;
    /// Whether this overlay is enabled when first registered.
    fn enabled_by_default(&self) -> bool {
        true
    }
    /// Appends overlay primitives for the current frame into `out`.
    fn draw_overlay(&self, ctx: &GizmoDrawContext<'_>, out: &mut GizmoDrawList);
}
