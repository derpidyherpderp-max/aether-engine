//! Layout solver supporting screen scaling, Godot-style anchors/offsets, and nested flex containers.

use std::collections::{HashMap, HashSet};

use glam::Vec2;
use serde::{Deserialize, Serialize};

use crate::model::{
    AlignItems, FlexDirection, JustifyContent, UiDocument, UiNode, UiNodeId, UiScaleMode, UiStyle,
    UiWidget,
};

/// Axis-aligned rectangle in viewport pixel coordinates.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UiRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl UiRect {
    /// Creates a rectangle at `(x, y)` with extent `(w, h)`.
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    /// Right edge coordinate (`x + w`).
    pub fn right(&self) -> f32 {
        self.x + self.w
    }

    /// Bottom edge coordinate (`y + h`).
    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }

    /// Returns `true` when `(px, py)` lies inside or on the boundary of this rectangle.
    pub fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.right() && py >= self.y && py <= self.bottom()
    }
}

/// Resolved layout rectangles and draw order for a [`UiDocument`] at a concrete viewport size.
#[derive(Clone, Debug, Default)]
pub struct UiLayoutTree {
    pub viewport: [f32; 2],
    pub scale: f32,
    pub rects: HashMap<UiNodeId, UiRect>,
    pub draw_order: Vec<UiNodeId>,
}

struct DrawEntry {
    z_index: i32,
    seq: usize,
    id: UiNodeId,
}

/// Solves scaling, anchor/offset rectangles, flex containers, visibility, and z-order for `doc`.
pub fn compute_layout(doc: &UiDocument, viewport_w: f32, viewport_h: f32) -> UiLayoutTree {
    let vw = viewport_w.max(0.0);
    let vh = viewport_h.max(0.0);
    let scale = match doc.scale_mode {
        UiScaleMode::ConstantPixelSize => 1.0,
        UiScaleMode::ScaleWithScreenSize { reference } => {
            let rw = reference[0];
            let rh = reference[1];
            if rw > 0.0 && rh > 0.0 && vw > 0.0 && vh > 0.0 {
                (vw / rw).min(vh / rh)
            } else {
                1.0
            }
        }
    };

    let node_map: HashMap<UiNodeId, &UiNode> = doc.nodes.iter().map(|n| (n.id, n)).collect();
    let mut tree = UiLayoutTree {
        viewport: [vw, vh],
        scale,
        rects: HashMap::new(),
        draw_order: Vec::new(),
    };

    let Some(root) = node_map.get(&doc.root).copied() else {
        return tree;
    };
    if !root.style.visible {
        return tree;
    }

    let viewport_rect = UiRect::new(0.0, 0.0, vw, vh);
    let root_rect = resolve_anchored_rect(viewport_rect, &root.style, scale);

    let mut entries = Vec::with_capacity(doc.nodes.len());
    let mut active_path = HashSet::new();
    let mut seq = 0usize;

    layout_node(
        root,
        root_rect,
        root.style.z_index,
        true,
        scale,
        &node_map,
        &mut active_path,
        &mut tree.rects,
        &mut entries,
        &mut seq,
    );

    entries.sort_by_key(|entry| (entry.z_index, entry.seq));
    tree.draw_order = entries.into_iter().map(|e| e.id).collect();
    tree
}

fn resolve_axis(
    anchor_start: f32,
    anchor_end: f32,
    offset_min: f32,
    offset_max: f32,
    size: f32,
    is_point_anchor: bool,
) -> (f32, f32) {
    let start = anchor_start + offset_min;
    if is_point_anchor {
        let len = if size > 0.0 {
            size
        } else {
            (offset_max - offset_min).max(0.0)
        };
        (start, len)
    } else {
        let end = anchor_end + offset_max;
        (start, (end - start).max(0.0))
    }
}

fn resolve_anchored_rect(parent: UiRect, style: &UiStyle, scale: f32) -> UiRect {
    let parent_pos = Vec2::new(parent.x, parent.y);
    let parent_size = Vec2::new(parent.w, parent.h);
    let a_min_norm = Vec2::from_array(style.anchor_min);
    let a_max_norm = Vec2::from_array(style.anchor_max);
    let a_min = parent_pos + a_min_norm * parent_size;
    let a_max = parent_pos + a_max_norm * parent_size;
    let o_min = Vec2::from_array(style.offset_min) * scale;
    let o_max = Vec2::from_array(style.offset_max) * scale;
    let sz = Vec2::from_array(style.size) * scale;

    let (x, w) = resolve_axis(
        a_min.x,
        a_max.x,
        o_min.x,
        o_max.x,
        sz.x,
        (a_max_norm.x - a_min_norm.x).abs() < 1e-5,
    );
    let (y, h) = resolve_axis(
        a_min.y,
        a_max.y,
        o_min.y,
        o_max.y,
        sz.y,
        (a_max_norm.y - a_min_norm.y).abs() < 1e-5,
    );
    UiRect::new(x, y, w, h)
}

fn inset_rect(rect: UiRect, padding: [f32; 4], scale: f32) -> UiRect {
    let pl = padding[0] * scale;
    let pt = padding[1] * scale;
    let pr = padding[2] * scale;
    let pb = padding[3] * scale;
    UiRect::new(
        rect.x + pl,
        rect.y + pt,
        (rect.w - pl - pr).max(0.0),
        (rect.h - pt - pb).max(0.0),
    )
}

#[allow(clippy::too_many_arguments)]
fn layout_node(
    node: &UiNode,
    rect: UiRect,
    parent_z: i32,
    is_root: bool,
    scale: f32,
    node_map: &HashMap<UiNodeId, &UiNode>,
    active_path: &mut HashSet<UiNodeId>,
    rects: &mut HashMap<UiNodeId, UiRect>,
    entries: &mut Vec<DrawEntry>,
    seq: &mut usize,
) {
    if !node.style.visible || !active_path.insert(node.id) {
        return;
    }

    // Inherit parent z-index when a child leaves z_index at 0 so children never slip behind
    // an elevated parent card while still allowing explicit non-zero overrides.
    let effective_z = if is_root || node.style.z_index != 0 {
        node.style.z_index
    } else {
        parent_z
    };

    rects.insert(node.id, rect);
    entries.push(DrawEntry {
        z_index: effective_z,
        seq: *seq,
        id: node.id,
    });
    *seq += 1;

    let visible_children: Vec<&UiNode> = node
        .children
        .iter()
        .filter_map(|id| node_map.get(id).copied())
        .filter(|child| child.style.visible)
        .collect();

    if !visible_children.is_empty() {
        let inner = inset_rect(rect, node.style.padding, scale);
        match node.style.flex_direction {
            FlexDirection::None => {
                for child in visible_children {
                    let child_rect = resolve_anchored_rect(inner, &child.style, scale);
                    layout_node(
                        child,
                        child_rect,
                        effective_z,
                        false,
                        scale,
                        node_map,
                        active_path,
                        rects,
                        entries,
                        seq,
                    );
                }
            }
            FlexDirection::Row | FlexDirection::Column => {
                let child_rects = compute_flex_children(&node.style, inner, &visible_children, scale);
                for (child, child_rect) in visible_children.into_iter().zip(child_rects) {
                    layout_node(
                        child,
                        child_rect,
                        effective_z,
                        false,
                        scale,
                        node_map,
                        active_path,
                        rects,
                        entries,
                        seq,
                    );
                }
            }
        }
    }

    active_path.remove(&node.id);
}

fn compute_flex_children(
    container_style: &UiStyle,
    inner: UiRect,
    children: &[&UiNode],
    scale: f32,
) -> Vec<UiRect> {
    let is_row = matches!(container_style.flex_direction, FlexDirection::Row);
    let main_avail = if is_row { inner.w } else { inner.h };
    let cross_avail = if is_row { inner.h } else { inner.w };
    let gap = container_style.gap.max(0.0) * scale;
    let total_gaps = if children.len() > 1 {
        gap * (children.len() - 1) as f32
    } else {
        0.0
    };

    struct FlexItem {
        base_main: f32,
        base_cross: f32,
        main_margin_start: f32,
        main_margin_end: f32,
        cross_margin_start: f32,
        cross_margin_end: f32,
        flex_grow: f32,
    }

    let mut items = Vec::with_capacity(children.len());
    let mut fixed_sum = total_gaps;
    let mut grow_sum = 0.0f32;

    for child in children {
        let [ml, mt, mr, mb] = child.style.margin;
        let (main_ms, main_me, cross_ms, cross_me, base_main, base_cross) = if is_row {
            (
                ml * scale,
                mr * scale,
                mt * scale,
                mb * scale,
                child.style.size[0].max(0.0) * scale,
                child.style.size[1].max(0.0) * scale,
            )
        } else {
            (
                mt * scale,
                mb * scale,
                ml * scale,
                mr * scale,
                child.style.size[1].max(0.0) * scale,
                child.style.size[0].max(0.0) * scale,
            )
        };
        let flex_grow = match child.widget {
            UiWidget::Spacer { flex_grow } => flex_grow.max(0.0),
            _ => 0.0,
        };
        fixed_sum += base_main + main_ms + main_me;
        grow_sum += flex_grow;
        items.push(FlexItem {
            base_main,
            base_cross,
            main_margin_start: main_ms,
            main_margin_end: main_me,
            cross_margin_start: cross_ms,
            cross_margin_end: cross_me,
            flex_grow,
        });
    }

    let free_space = (main_avail - fixed_sum).max(0.0);
    let remaining_after_grow = if grow_sum > 0.0 { 0.0 } else { free_space };

    let (mut cursor, extra_gap) = match container_style.justify {
        JustifyContent::Start => (0.0, 0.0),
        JustifyContent::Center => (remaining_after_grow * 0.5, 0.0),
        JustifyContent::End => (remaining_after_grow, 0.0),
        JustifyContent::SpaceBetween => {
            if children.len() > 1 {
                (0.0, remaining_after_grow / (children.len() - 1) as f32)
            } else {
                (0.0, 0.0)
            }
        }
    };

    let mut out = Vec::with_capacity(children.len());
    for item in items {
        cursor += item.main_margin_start;
        let grow_extra = if grow_sum > 0.0 && item.flex_grow > 0.0 {
            free_space * (item.flex_grow / grow_sum)
        } else {
            0.0
        };
        let main_len = item.base_main + grow_extra;

        let avail_cross = (cross_avail - item.cross_margin_start - item.cross_margin_end).max(0.0);
        let (cross_off, cross_len) = match container_style.align {
            AlignItems::Start => (item.cross_margin_start, item.base_cross),
            AlignItems::Center => (
                item.cross_margin_start + (avail_cross - item.base_cross) * 0.5,
                item.base_cross,
            ),
            AlignItems::End => (
                item.cross_margin_start + (avail_cross - item.base_cross),
                item.base_cross,
            ),
            AlignItems::Stretch => (item.cross_margin_start, avail_cross),
        };

        let rect = if is_row {
            UiRect::new(
                inner.x + cursor,
                inner.y + cross_off,
                main_len,
                cross_len.max(0.0),
            )
        } else {
            UiRect::new(
                inner.x + cross_off,
                inner.y + cursor,
                cross_len.max(0.0),
                main_len,
            )
        };
        out.push(rect);
        cursor += main_len + item.main_margin_end + gap + extra_gap;
    }

    out
}
