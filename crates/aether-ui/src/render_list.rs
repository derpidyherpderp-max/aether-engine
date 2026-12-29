//! Generation of flat `Pod` GPU quad draw lists from retained UI trees and layout solutions.

use bytemuck::{Pod, Zeroable};

use crate::events::UiInteractionState;
use crate::font::{glyph_uv_rect, measure_text_width, FONT_GLYPH_SIZE};
use crate::layout::{UiLayoutTree, UiRect};
use crate::model::{TextAlign, UiDocument, UiWidget};

/// GPU-ready UI quad instance matching an 80-byte shader layout.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuUiQuad {
    /// Quad bounds in viewport pixels: `[x, y, w, h]`.
    pub rect: [f32; 4],
    /// Normalized texture coordinates: `[u0, v0, u1, v1]`.
    pub uv_rect: [f32; 4],
    /// Linear/sRGB RGBA fill or glyph tint color.
    pub color: [f32; 4],
    /// Border RGBA color (ignored for text quads).
    pub border_color: [f32; 4],
    /// Packed shader parameters: `[corner_radius, border_width, is_text_flag, 0.0]`.
    pub params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuUiQuad>() == 80);

/// Viewport-sized flat list of [`GpuUiQuad`] primitives emitted back-to-front.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UiDrawList {
    pub viewport: [f32; 2],
    pub quads: Vec<GpuUiQuad>,
}

fn push_rect_quad(
    quads: &mut Vec<GpuUiQuad>,
    rect: UiRect,
    uv_rect: [f32; 4],
    color: [f32; 4],
    border_color: [f32; 4],
    corner_radius: f32,
    border_width: f32,
) {
    if rect.w <= 0.0 || rect.h <= 0.0 {
        return;
    }
    let has_fill = color[3] > 0.0;
    let has_border = border_width > 0.0 && border_color[3] > 0.0;
    if !has_fill && !has_border {
        return;
    }
    quads.push(GpuUiQuad {
        rect: [rect.x, rect.y, rect.w, rect.h],
        uv_rect,
        color,
        border_color,
        params: [corner_radius.max(0.0), border_width.max(0.0), 0.0, 0.0],
    });
}

fn push_text_run(
    quads: &mut Vec<GpuUiQuad>,
    text: &str,
    start_x: f32,
    start_y: f32,
    effective_scale: f32,
    color: [f32; 4],
) {
    if color[3] <= 0.0 || effective_scale <= 0.0 || text.is_empty() {
        return;
    }
    let glyph_size = FONT_GLYPH_SIZE as f32 * effective_scale;
    let mut cursor_x = start_x;
    let mut cursor_y = start_y;

    for ch in text.chars() {
        if ch == '\n' {
            cursor_x = start_x;
            cursor_y += glyph_size * 1.25;
            continue;
        }
        if ch != ' ' {
            quads.push(GpuUiQuad {
                rect: [cursor_x, cursor_y, glyph_size, glyph_size],
                uv_rect: glyph_uv_rect(ch),
                color,
                border_color: [0.0; 4],
                params: [0.0, 0.0, 1.0, 0.0],
            });
        }
        cursor_x += glyph_size;
    }
}

fn push_aligned_text(
    quads: &mut Vec<GpuUiQuad>,
    text: &str,
    bounds: UiRect,
    align: TextAlign,
    effective_scale: f32,
    color: [f32; 4],
) {
    if text.is_empty() || bounds.w <= 0.0 || bounds.h <= 0.0 {
        return;
    }
    let text_w = measure_text_width(text, effective_scale);
    let line_count = text.lines().count().max(1) as f32;
    let glyph_h = FONT_GLYPH_SIZE as f32 * effective_scale;
    let total_h = glyph_h * (1.0 + (line_count - 1.0) * 1.25);

    let x = match align {
        TextAlign::Left => bounds.x,
        TextAlign::Center => bounds.x + (bounds.w - text_w) * 0.5,
        TextAlign::Right => bounds.right() - text_w,
    };
    let y = bounds.y + (bounds.h - total_h) * 0.5;
    push_text_run(quads, text, x, y, effective_scale, color);
}

fn brighten_color(color: [f32; 4], factor: f32) -> [f32; 4] {
    [
        (color[0] * factor).clamp(0.0, 1.0),
        (color[1] * factor).clamp(0.0, 1.0),
        (color[2] * factor).clamp(0.0, 1.0),
        color[3],
    ]
}

fn normalized_range(value: f32, min: f32, max: f32) -> f32 {
    let span = max - min;
    if span.abs() > 1e-6 {
        ((value - min) / span).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Converts a laid-out [`UiDocument`] into a flat, back-to-front [`UiDrawList`] of [`GpuUiQuad`]s.
pub fn build_ui_draw_list(
    doc: &UiDocument,
    layout: &UiLayoutTree,
    interaction: &UiInteractionState,
) -> UiDrawList {
    let scale = layout.scale.max(0.0001);
    let mut quads = Vec::with_capacity(layout.draw_order.len() * 2);

    for &node_id in &layout.draw_order {
        let Some(rect) = layout.rects.get(&node_id).copied() else {
            continue;
        };
        if rect.w <= 0.0 || rect.h <= 0.0 {
            continue;
        }
        let Some(node) = doc.find_node(node_id) else {
            continue;
        };
        if !node.style.visible {
            continue;
        }

        let style = &node.style;
        let corner = style.corner_radius * scale;
        let border_w = style.border_width * scale;
        let hovered = interaction.hovered == Some(node_id);
        let pressed = interaction.pressed == Some(node_id);

        match &node.widget {
            UiWidget::Panel => {
                push_rect_quad(
                    &mut quads,
                    rect,
                    [0.0, 0.0, 1.0, 1.0],
                    style.bg_color,
                    style.border_color,
                    corner,
                    border_w,
                );
            }
            UiWidget::Label {
                text,
                color,
                font_scale,
                align,
            } => {
                push_rect_quad(
                    &mut quads,
                    rect,
                    [0.0, 0.0, 1.0, 1.0],
                    style.bg_color,
                    style.border_color,
                    corner,
                    border_w,
                );
                let inner = UiRect::new(
                    rect.x + style.padding[0] * scale,
                    rect.y + style.padding[1] * scale,
                    (rect.w - (style.padding[0] + style.padding[2]) * scale).max(0.0),
                    (rect.h - (style.padding[1] + style.padding[3]) * scale).max(0.0),
                );
                let eff_scale = font_scale.max(0.1) * scale;
                push_aligned_text(&mut quads, text, inner, *align, eff_scale, *color);
            }
            UiWidget::Button {
                text,
                text_color,
                font_scale,
                hover_color,
                pressed_color,
                ..
            } => {
                let bg = if pressed {
                    *pressed_color
                } else if hovered {
                    *hover_color
                } else {
                    style.bg_color
                };
                let border = if pressed || hovered {
                    brighten_color(style.border_color, 1.25)
                } else {
                    style.border_color
                };
                push_rect_quad(
                    &mut quads,
                    rect,
                    [0.0, 0.0, 1.0, 1.0],
                    bg,
                    border,
                    corner,
                    border_w,
                );
                let eff_scale = font_scale.max(0.1) * scale;
                push_aligned_text(&mut quads, text, rect, TextAlign::Center, eff_scale, *text_color);
            }
            UiWidget::ProgressBar {
                value,
                min,
                max,
                fill_color,
                track_color,
                label,
            } => {
                let t = normalized_range(*value, *min, *max);
                push_rect_quad(
                    &mut quads,
                    rect,
                    [0.0, 0.0, 1.0, 1.0],
                    *track_color,
                    style.border_color,
                    corner,
                    border_w,
                );
                if t > 0.0 {
                    let inset = border_w.min(rect.h * 0.2);
                    let fill_rect = UiRect::new(
                        rect.x + inset,
                        rect.y + inset,
                        ((rect.w - inset * 2.0).max(0.0)) * t,
                        (rect.h - inset * 2.0).max(0.0),
                    );
                    push_rect_quad(
                        &mut quads,
                        fill_rect,
                        [0.0, 0.0, 1.0, 1.0],
                        *fill_color,
                        [0.0; 4],
                        (corner - inset).max(0.0),
                        0.0,
                    );
                }
                if !label.is_empty() {
                    let max_scale = (rect.h / (FONT_GLYPH_SIZE as f32 * 1.25)).max(0.1);
                    let eff_scale = scale.min(max_scale);
                    push_aligned_text(
                        &mut quads,
                        label,
                        rect,
                        TextAlign::Center,
                        eff_scale,
                        [0.96, 0.98, 1.0, 1.0],
                    );
                }
            }
            UiWidget::Slider {
                value,
                min,
                max,
                fill_color,
                handle_color,
                ..
            } => {
                push_rect_quad(
                    &mut quads,
                    rect,
                    [0.0, 0.0, 1.0, 1.0],
                    style.bg_color,
                    [0.0; 4],
                    corner,
                    0.0,
                );
                let t = normalized_range(*value, *min, *max);
                let track_h = (rect.h * 0.32).max(4.0 * scale).min(rect.h);
                let track_y = rect.y + (rect.h - track_h) * 0.5;
                let track_radius = track_h * 0.5;
                let track_rect = UiRect::new(rect.x, track_y, rect.w, track_h);
                push_rect_quad(
                    &mut quads,
                    track_rect,
                    [0.0, 0.0, 1.0, 1.0],
                    [0.12, 0.17, 0.24, 0.92],
                    style.border_color,
                    track_radius,
                    border_w,
                );
                if t > 0.0 {
                    let fill_rect = UiRect::new(rect.x, track_y, rect.w * t, track_h);
                    push_rect_quad(
                        &mut quads,
                        fill_rect,
                        [0.0, 0.0, 1.0, 1.0],
                        *fill_color,
                        [0.0; 4],
                        track_radius,
                        0.0,
                    );
                }
                let knob_h = rect.h.min(20.0 * scale).max(track_h);
                let knob_w = (knob_h * 0.65).max(8.0 * scale).min(rect.w);
                let knob_cx = (rect.x + rect.w * t)
                    .clamp(rect.x + knob_w * 0.5, rect.right() - knob_w * 0.5);
                let knob_rect = UiRect::new(
                    knob_cx - knob_w * 0.5,
                    rect.y + (rect.h - knob_h) * 0.5,
                    knob_w,
                    knob_h,
                );
                let knob_tint = if pressed {
                    brighten_color(*handle_color, 1.25)
                } else if hovered {
                    brighten_color(*handle_color, 1.12)
                } else {
                    *handle_color
                };
                push_rect_quad(
                    &mut quads,
                    knob_rect,
                    [0.0, 0.0, 1.0, 1.0],
                    knob_tint,
                    [0.08, 0.12, 0.18, 0.85],
                    knob_w * 0.35,
                    1.0 * scale,
                );
            }
            UiWidget::CheckBox {
                checked,
                label,
                check_color,
                text_color,
                ..
            } => {
                let box_size = (rect.h - 4.0 * scale).clamp(10.0 * scale, 22.0 * scale);
                let box_x = rect.x;
                let box_y = rect.y + (rect.h - box_size) * 0.5;
                let box_rect = UiRect::new(box_x, box_y, box_size, box_size);
                let box_bg = if style.bg_color[3] > 0.0 {
                    style.bg_color
                } else {
                    [0.09, 0.13, 0.20, 0.92]
                };
                let base_border = if style.border_color[3] > 0.0 {
                    style.border_color
                } else {
                    [0.35, 0.56, 0.72, 0.85]
                };
                let box_border = if pressed || hovered {
                    brighten_color(base_border, 1.25)
                } else {
                    base_border
                };
                push_rect_quad(
                    &mut quads,
                    box_rect,
                    [0.0, 0.0, 1.0, 1.0],
                    box_bg,
                    box_border,
                    corner.max(3.0 * scale),
                    border_w.max(1.0 * scale),
                );
                if *checked {
                    let inset = (box_size * 0.22).max(2.0 * scale);
                    let mark_rect = UiRect::new(
                        box_x + inset,
                        box_y + inset,
                        (box_size - inset * 2.0).max(0.0),
                        (box_size - inset * 2.0).max(0.0),
                    );
                    push_rect_quad(
                        &mut quads,
                        mark_rect,
                        [0.0, 0.0, 1.0, 1.0],
                        *check_color,
                        [0.0; 4],
                        2.0 * scale,
                        0.0,
                    );
                }
                if !label.is_empty() {
                    let text_x = box_x + box_size + 8.0 * scale;
                    let text_rect = UiRect::new(
                        text_x,
                        rect.y,
                        (rect.right() - text_x).max(0.0),
                        rect.h,
                    );
                    push_aligned_text(
                        &mut quads,
                        label,
                        text_rect,
                        TextAlign::Left,
                        scale,
                        *text_color,
                    );
                }
            }
            UiWidget::Image { color, uv_rect } => {
                push_rect_quad(
                    &mut quads,
                    rect,
                    *uv_rect,
                    *color,
                    style.border_color,
                    corner,
                    border_w,
                );
            }
            UiWidget::Spacer { .. } => {}
        }
    }

    UiDrawList {
        viewport: layout.viewport,
        quads,
    }
}
