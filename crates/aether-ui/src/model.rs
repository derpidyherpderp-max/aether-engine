//! Retained UI data model, styling, anchor presets, widgets, RON I/O, and HUD showcase preset.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use ron::ser::PrettyConfig;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors produced when loading, saving, or serializing retained UI documents.
#[derive(Debug, Error)]
pub enum UiError {
    #[error("UI I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("UI RON serialization error: {0}")]
    RonSerialize(#[from] ron::Error),
    #[error("UI RON deserialization error: {0}")]
    RonDeserialize(#[from] ron::error::SpannedError),
}

/// Stable identifier of a node inside a [`UiDocument`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct UiNodeId(pub u32);

/// How UI coordinates and widget sizes scale relative to the viewport resolution.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum UiScaleMode {
    ConstantPixelSize,
    ScaleWithScreenSize { reference: [f32; 2] },
}

impl Default for UiScaleMode {
    fn default() -> Self {
        Self::ScaleWithScreenSize {
            reference: [1280.0, 720.0],
        }
    }
}

/// Main-axis layout direction for flex containers.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FlexDirection {
    #[default]
    None,
    Row,
    Column,
}

/// Distribution of free space along a flex container's main axis.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum JustifyContent {
    #[default]
    Start,
    Center,
    End,
    SpaceBetween,
}

/// Alignment of children along a flex container's cross axis.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AlignItems {
    #[default]
    Start,
    Center,
    End,
    Stretch,
}

/// Horizontal text alignment inside labels and text-bearing controls.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TextAlign {
    #[default]
    Left,
    Center,
    Right,
}

/// Common Godot-style anchor configurations for positioning nodes inside a parent rect.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AnchorPreset {
    #[default]
    TopLeft,
    TopCenter,
    TopRight,
    CenterLeft,
    Center,
    CenterRight,
    BottomLeft,
    BottomCenter,
    BottomRight,
    FullRect,
}

impl AnchorPreset {
    /// All supported anchor presets in canonical display order.
    pub const ALL: [Self; 10] = [
        Self::TopLeft,
        Self::TopCenter,
        Self::TopRight,
        Self::CenterLeft,
        Self::Center,
        Self::CenterRight,
        Self::BottomLeft,
        Self::BottomCenter,
        Self::BottomRight,
        Self::FullRect,
    ];

    /// Human-readable name for editor inspectors and toolbars.
    pub const fn label(self) -> &'static str {
        match self {
            Self::TopLeft => "Top Left",
            Self::TopCenter => "Top Center",
            Self::TopRight => "Top Right",
            Self::CenterLeft => "Center Left",
            Self::Center => "Center",
            Self::CenterRight => "Center Right",
            Self::BottomLeft => "Bottom Left",
            Self::BottomCenter => "Bottom Center",
            Self::BottomRight => "Bottom Right",
            Self::FullRect => "Full Rect",
        }
    }
}

/// Layout, spacing, and visual styling properties for a [`UiNode`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiStyle {
    pub anchor_min: [f32; 2],
    pub anchor_max: [f32; 2],
    pub offset_min: [f32; 2],
    pub offset_max: [f32; 2],
    pub size: [f32; 2],
    /// Inner padding in `[left, top, right, bottom]` order.
    pub padding: [f32; 4],
    /// Outer margin in `[left, top, right, bottom]` order (used by flex containers).
    pub margin: [f32; 4],
    pub gap: f32,
    pub flex_direction: FlexDirection,
    pub justify: JustifyContent,
    pub align: AlignItems,
    pub bg_color: [f32; 4],
    pub border_color: [f32; 4],
    pub border_width: f32,
    pub corner_radius: f32,
    pub visible: bool,
    pub z_index: i32,
}

impl Default for UiStyle {
    fn default() -> Self {
        Self {
            anchor_min: [0.0, 0.0],
            anchor_max: [0.0, 0.0],
            offset_min: [0.0, 0.0],
            offset_max: [0.0, 0.0],
            size: [0.0, 0.0],
            padding: [0.0; 4],
            margin: [0.0; 4],
            gap: 0.0,
            flex_direction: FlexDirection::None,
            justify: JustifyContent::Start,
            align: AlignItems::Start,
            bg_color: [0.0; 4],
            border_color: [0.0; 4],
            border_width: 0.0,
            corner_radius: 0.0,
            visible: true,
            z_index: 0,
        }
    }
}

impl UiStyle {
    /// Applies a Godot-style anchor preset with the requested reference dimensions and margins.
    ///
    /// For point presets, `margin_xy` insets away from anchored edges (or shifts away from center).
    /// For [`AnchorPreset::FullRect`], `margin_xy` insets all four edges symmetrically.
    pub fn apply_anchor_preset(
        &mut self,
        preset: AnchorPreset,
        width: f32,
        height: f32,
        margin_xy: [f32; 2],
    ) {
        let [mx, my] = margin_xy;
        match preset {
            AnchorPreset::TopLeft => {
                self.anchor_min = [0.0, 0.0];
                self.anchor_max = [0.0, 0.0];
                self.offset_min = [mx, my];
                self.offset_max = [mx + width, my + height];
                self.size = [width, height];
            }
            AnchorPreset::TopCenter => {
                self.anchor_min = [0.5, 0.0];
                self.anchor_max = [0.5, 0.0];
                self.offset_min = [-width * 0.5 + mx, my];
                self.offset_max = [width * 0.5 + mx, my + height];
                self.size = [width, height];
            }
            AnchorPreset::TopRight => {
                self.anchor_min = [1.0, 0.0];
                self.anchor_max = [1.0, 0.0];
                self.offset_min = [-width - mx, my];
                self.offset_max = [-mx, my + height];
                self.size = [width, height];
            }
            AnchorPreset::CenterLeft => {
                self.anchor_min = [0.0, 0.5];
                self.anchor_max = [0.0, 0.5];
                self.offset_min = [mx, -height * 0.5 + my];
                self.offset_max = [mx + width, height * 0.5 + my];
                self.size = [width, height];
            }
            AnchorPreset::Center => {
                self.anchor_min = [0.5, 0.5];
                self.anchor_max = [0.5, 0.5];
                self.offset_min = [-width * 0.5 + mx, -height * 0.5 + my];
                self.offset_max = [width * 0.5 + mx, height * 0.5 + my];
                self.size = [width, height];
            }
            AnchorPreset::CenterRight => {
                self.anchor_min = [1.0, 0.5];
                self.anchor_max = [1.0, 0.5];
                self.offset_min = [-width - mx, -height * 0.5 + my];
                self.offset_max = [-mx, height * 0.5 + my];
                self.size = [width, height];
            }
            AnchorPreset::BottomLeft => {
                self.anchor_min = [0.0, 1.0];
                self.anchor_max = [0.0, 1.0];
                self.offset_min = [mx, -height - my];
                self.offset_max = [mx + width, -my];
                self.size = [width, height];
            }
            AnchorPreset::BottomCenter => {
                self.anchor_min = [0.5, 1.0];
                self.anchor_max = [0.5, 1.0];
                self.offset_min = [-width * 0.5 + mx, -height - my];
                self.offset_max = [width * 0.5 + mx, -my];
                self.size = [width, height];
            }
            AnchorPreset::BottomRight => {
                self.anchor_min = [1.0, 1.0];
                self.anchor_max = [1.0, 1.0];
                self.offset_min = [-width - mx, -height - my];
                self.offset_max = [-mx, -my];
                self.size = [width, height];
            }
            AnchorPreset::FullRect => {
                self.anchor_min = [0.0, 0.0];
                self.anchor_max = [1.0, 1.0];
                self.offset_min = [mx, my];
                self.offset_max = [-mx, -my];
                self.size = [0.0, 0.0];
            }
        }
    }
}

/// Widget payload attached to a [`UiNode`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum UiWidget {
    Panel,
    Label {
        text: String,
        color: [f32; 4],
        font_scale: f32,
        align: TextAlign,
    },
    Button {
        text: String,
        text_color: [f32; 4],
        font_scale: f32,
        signal: String,
        hover_color: [f32; 4],
        pressed_color: [f32; 4],
    },
    ProgressBar {
        value: f32,
        min: f32,
        max: f32,
        fill_color: [f32; 4],
        track_color: [f32; 4],
        label: String,
    },
    Slider {
        value: f32,
        min: f32,
        max: f32,
        fill_color: [f32; 4],
        handle_color: [f32; 4],
        signal: String,
    },
    CheckBox {
        checked: bool,
        label: String,
        check_color: [f32; 4],
        text_color: [f32; 4],
        signal: String,
    },
    Image {
        color: [f32; 4],
        uv_rect: [f32; 4],
    },
    Spacer {
        flex_grow: f32,
    },
}

/// Single node in a retained [`UiDocument`] hierarchy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiNode {
    pub id: UiNodeId,
    pub name: String,
    pub style: UiStyle,
    pub widget: UiWidget,
    pub children: Vec<UiNodeId>,
}

/// Serializable retained UI document containing a root node and node list.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiDocument {
    pub name: String,
    pub scale_mode: UiScaleMode,
    pub root: UiNodeId,
    pub nodes: Vec<UiNode>,
}

impl UiDocument {
    /// Creates an empty document with a transparent full-rect root panel node (`UiNodeId(0)`).
    pub fn new(name: impl Into<String>, scale_mode: UiScaleMode) -> Self {
        let mut root_style = UiStyle::default();
        root_style.apply_anchor_preset(AnchorPreset::FullRect, 0.0, 0.0, [0.0, 0.0]);
        let root = UiNodeId(0);
        Self {
            name: name.into(),
            scale_mode,
            root,
            nodes: vec![UiNode {
                id: root,
                name: "Root".to_string(),
                style: root_style,
                widget: UiWidget::Panel,
                children: Vec::new(),
            }],
        }
    }

    /// Serializes this UI document to a pretty-formatted RON string.
    pub fn to_ron_string(&self) -> Result<String, UiError> {
        let cfg = PrettyConfig::new().depth_limit(6).enumerate_arrays(false);
        Ok(ron::ser::to_string_pretty(self, cfg)?)
    }

    /// Deserializes a UI document from RON text.
    pub fn from_ron_string(source: &str) -> Result<Self, UiError> {
        Ok(ron::from_str(source)?)
    }

    /// Saves this UI document to disk in RON format, creating parent directories if needed.
    pub fn save_ron(&self, path: impl AsRef<Path>) -> Result<(), UiError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let text = self.to_ron_string()?;
        fs::write(path, text)?;
        Ok(())
    }

    /// Loads a UI document from a RON file on disk.
    pub fn load_ron(path: impl AsRef<Path>) -> Result<Self, UiError> {
        let text = fs::read_to_string(path)?;
        Self::from_ron_string(&text)
    }

    /// Returns a shared reference to the node with the given ID, if present.
    pub fn find_node(&self, id: UiNodeId) -> Option<&UiNode> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// Returns a mutable reference to the node with the given ID, if present.
    pub fn find_node_mut(&mut self, id: UiNodeId) -> Option<&mut UiNode> {
        self.nodes.iter_mut().find(|n| n.id == id)
    }

    /// Returns the first node whose `name` matches exactly.
    pub fn find_by_name(&self, name: &str) -> Option<&UiNode> {
        self.nodes.iter().find(|n| n.name == name)
    }

    /// Returns a mutable reference to the first node whose `name` matches exactly.
    pub fn find_by_name_mut(&mut self, name: &str) -> Option<&mut UiNode> {
        self.nodes.iter_mut().find(|n| n.name == name)
    }

    /// Appends a new node as a child of `parent` and returns its allocated [`UiNodeId`].
    pub fn add_node(
        &mut self,
        parent: UiNodeId,
        node_name: impl Into<String>,
        style: UiStyle,
        widget: UiWidget,
    ) -> UiNodeId {
        let next_id = self
            .nodes
            .iter()
            .map(|n| n.id.0)
            .max()
            .map_or(0, |m| m.saturating_add(1));
        let id = UiNodeId(next_id);
        self.nodes.push(UiNode {
            id,
            name: node_name.into(),
            style,
            widget,
            children: Vec::new(),
        });
        if let Some(parent_node) = self.find_node_mut(parent) {
            parent_node.children.push(id);
        }
        id
    }

    /// Removes a non-root node and all of its descendants from the document.
    ///
    /// Returns `false` if `id` is the root node or does not exist.
    pub fn remove_node(&mut self, id: UiNodeId) -> bool {
        if id == self.root || self.find_node(id).is_none() {
            return false;
        }
        let mut to_remove = HashSet::new();
        let mut stack = vec![id];
        while let Some(cur) = stack.pop() {
            if to_remove.insert(cur) {
                if let Some(node) = self.find_node(cur) {
                    stack.extend(node.children.iter().copied());
                }
            }
        }
        for node in &mut self.nodes {
            node.children.retain(|child| !to_remove.contains(child));
        }
        self.nodes.retain(|node| !to_remove.contains(&node.id));
        true
    }

    /// Updates the text of the first [`UiWidget::Label`] matching `name`.
    pub fn set_label_text(&mut self, name: &str, text: impl Into<String>) -> bool {
        let Some(node) = self.find_by_name_mut(name) else {
            return false;
        };
        if let UiWidget::Label { text: dst, .. } = &mut node.widget {
            *dst = text.into();
            true
        } else {
            false
        }
    }

    /// Updates and clamps the value of the first [`UiWidget::ProgressBar`] matching `name`.
    pub fn set_progress(&mut self, name: &str, value: f32) -> bool {
        let Some(node) = self.find_by_name_mut(name) else {
            return false;
        };
        if let UiWidget::ProgressBar {
            value: dst,
            min,
            max,
            ..
        } = &mut node.widget
        {
            let lo = min.min(*max);
            let hi = min.max(*max);
            *dst = value.clamp(lo, hi);
            true
        } else {
            false
        }
    }

    /// Builds a dark-glass AAA HUD showcase designed for a `1280×720` reference viewport.
    ///
    /// Includes:
    /// - Top-left Health & Stamina vitals card
    /// - Top-right World Partition & AI Guard status card
    /// - Bottom-center compact action hotbar with keycap badges
    pub fn preset_hud_showcase() -> Self {
        let mut doc = Self::new(
            "HUD Showcase",
            UiScaleMode::ScaleWithScreenSize {
                reference: [1280.0, 720.0],
            },
        );
        let root = doc.root;

        let panel_bg = [0.05, 0.08, 0.13, 0.78];
        let panel_border = [0.22, 0.62, 0.82, 0.50];
        let label_header = [0.56, 0.86, 0.98, 0.96];
        let label_primary = [0.90, 0.95, 0.99, 0.96];
        let label_muted = [0.64, 0.75, 0.86, 0.88];

        // 1. Top-left Vitals card (Health & Stamina)
        let mut vitals_style = UiStyle {
            bg_color: panel_bg,
            border_color: panel_border,
            border_width: 1.5,
            corner_radius: 10.0,
            padding: [16.0, 12.0, 16.0, 12.0],
            gap: 6.0,
            flex_direction: FlexDirection::Column,
            justify: JustifyContent::Start,
            align: AlignItems::Stretch,
            ..UiStyle::default()
        };
        vitals_style.apply_anchor_preset(AnchorPreset::TopLeft, 280.0, 126.0, [20.0, 20.0]);
        let vitals_card = doc.add_node(root, "VitalsPanel", vitals_style, UiWidget::Panel);

        doc.add_node(
            vitals_card,
            "VitalsHeader",
            UiStyle {
                size: [248.0, 14.0],
                ..UiStyle::default()
            },
            UiWidget::Label {
                text: "PLAYER VITALS".to_string(),
                color: label_header,
                font_scale: 1.0,
                align: TextAlign::Left,
            },
        );
        doc.add_node(
            vitals_card,
            "HealthLabel",
            UiStyle {
                size: [248.0, 12.0],
                ..UiStyle::default()
            },
            UiWidget::Label {
                text: "HP 86 / 100".to_string(),
                color: label_primary,
                font_scale: 1.0,
                align: TextAlign::Left,
            },
        );
        doc.add_node(
            vitals_card,
            "HealthBar",
            UiStyle {
                size: [248.0, 20.0],
                border_color: [0.24, 0.86, 0.58, 0.42],
                border_width: 1.0,
                corner_radius: 5.0,
                ..UiStyle::default()
            },
            UiWidget::ProgressBar {
                value: 86.0,
                min: 0.0,
                max: 100.0,
                fill_color: [0.16, 0.80, 0.52, 0.96],
                track_color: [0.10, 0.16, 0.22, 0.90],
                label: "86%".to_string(),
            },
        );
        doc.add_node(
            vitals_card,
            "StaminaLabel",
            UiStyle {
                size: [248.0, 12.0],
                ..UiStyle::default()
            },
            UiWidget::Label {
                text: "STAMINA".to_string(),
                color: label_muted,
                font_scale: 1.0,
                align: TextAlign::Left,
            },
        );
        doc.add_node(
            vitals_card,
            "StaminaBar",
            UiStyle {
                size: [248.0, 18.0],
                border_color: [0.18, 0.76, 0.98, 0.42],
                border_width: 1.0,
                corner_radius: 5.0,
                ..UiStyle::default()
            },
            UiWidget::ProgressBar {
                value: 72.0,
                min: 0.0,
                max: 100.0,
                fill_color: [0.14, 0.72, 0.96, 0.96],
                track_color: [0.10, 0.16, 0.22, 0.90],
                label: "72%".to_string(),
            },
        );

        // 2. Top-right World Partition & AI Guard status card
        let mut status_style = UiStyle {
            bg_color: panel_bg,
            border_color: [0.28, 0.50, 0.68, 0.50],
            border_width: 1.5,
            corner_radius: 10.0,
            padding: [16.0, 12.0, 16.0, 12.0],
            gap: 8.0,
            flex_direction: FlexDirection::Column,
            justify: JustifyContent::Start,
            align: AlignItems::Stretch,
            ..UiStyle::default()
        };
        status_style.apply_anchor_preset(AnchorPreset::TopRight, 304.0, 128.0, [20.0, 20.0]);
        let status_card = doc.add_node(root, "StatusPanel", status_style, UiWidget::Panel);

        doc.add_node(
            status_card,
            "StatusHeader",
            UiStyle {
                size: [272.0, 16.0],
                ..UiStyle::default()
            },
            UiWidget::Label {
                text: "WORLD / AI STATUS".to_string(),
                color: label_header,
                font_scale: 1.0,
                align: TextAlign::Left,
            },
        );
        doc.add_node(
            status_card,
            "PartitionStatus",
            UiStyle {
                size: [272.0, 16.0],
                ..UiStyle::default()
            },
            UiWidget::Label {
                text: "CELLS: 9 LOADED | 0 PENDING".to_string(),
                color: label_primary,
                font_scale: 1.0,
                align: TextAlign::Left,
            },
        );
        doc.add_node(
            status_card,
            "AiStatus",
            UiStyle {
                size: [272.0, 16.0],
                ..UiStyle::default()
            },
            UiWidget::Label {
                text: "AI GUARD: PATROL [WAYPOINT 2]".to_string(),
                color: [0.36, 0.92, 0.78, 0.96],
                font_scale: 1.0,
                align: TextAlign::Left,
            },
        );
        doc.add_node(
            status_card,
            "StatusDivider",
            UiStyle {
                size: [272.0, 1.0],
                bg_color: [0.24, 0.42, 0.58, 0.42],
                ..UiStyle::default()
            },
            UiWidget::Panel,
        );
        doc.add_node(
            status_card,
            "NavStatus",
            UiStyle {
                size: [272.0, 14.0],
                ..UiStyle::default()
            },
            UiWidget::Label {
                text: "NAVMESH: READY | STREAM: ON".to_string(),
                color: label_muted,
                font_scale: 1.0,
                align: TextAlign::Left,
            },
        );

        // 3. Bottom-center compact Action Hotbar
        let mut hotbar_style = UiStyle {
            bg_color: [0.05, 0.08, 0.13, 0.82],
            border_color: [0.22, 0.62, 0.82, 0.46],
            border_width: 1.5,
            corner_radius: 10.0,
            padding: [14.0, 10.0, 14.0, 10.0],
            gap: 14.0,
            flex_direction: FlexDirection::Row,
            justify: JustifyContent::Center,
            align: AlignItems::Center,
            ..UiStyle::default()
        };
        hotbar_style.apply_anchor_preset(AnchorPreset::BottomCenter, 652.0, 56.0, [0.0, 20.0]);
        let hotbar = doc.add_node(root, "ActionHotbar", hotbar_style, UiWidget::Panel);

        let badges = [
            ("ActionMove", "[WASD] Move", "action_move", 132.0),
            ("ActionJump", "[Space] Jump", "action_jump", 142.0),
            ("ActionInteract", "[E] Interact", "action_interact", 142.0),
            ("ActionSprint", "[Shift] Sprint", "action_sprint", 156.0),
        ];
        for (name, text, signal, width) in badges {
            doc.add_node(
                hotbar,
                name,
                UiStyle {
                    size: [width, 34.0],
                    bg_color: [0.10, 0.16, 0.24, 0.90],
                    border_color: [0.24, 0.72, 0.92, 0.45],
                    border_width: 1.0,
                    corner_radius: 6.0,
                    ..UiStyle::default()
                },
                UiWidget::Button {
                    text: text.to_string(),
                    text_color: [0.91, 0.96, 1.0, 1.0],
                    font_scale: 1.0,
                    signal: signal.to_string(),
                    hover_color: [0.16, 0.27, 0.39, 0.96],
                    pressed_color: [0.14, 0.56, 0.78, 0.98],
                },
            );
        }

        doc
    }
}
