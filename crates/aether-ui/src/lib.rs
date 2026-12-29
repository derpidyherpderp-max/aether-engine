//! Aether Engine retained UI framework crate: anchors, flex layout, bitmap font, events, GPU quads.

pub mod events;
pub mod font;
pub mod layout;
pub mod model;
pub mod render_list;

pub use events::{process_pointer_events, UiEvent, UiInteractionState};
pub use font::{
    generate_bitmap_font_atlas, glyph_uv_rect, measure_text_width, FONT_ATLAS_COLS,
    FONT_ATLAS_ROWS, FONT_FIRST_CHAR, FONT_GLYPH_SIZE, FONT_LAST_CHAR,
};
pub use layout::{compute_layout, UiLayoutTree, UiRect};
pub use model::{
    AlignItems, AnchorPreset, FlexDirection, JustifyContent, TextAlign, UiDocument, UiError,
    UiNode, UiNodeId, UiScaleMode, UiStyle, UiWidget,
};
pub use render_list::{build_ui_draw_list, GpuUiQuad, UiDrawList};

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-3
    }

    #[test]
    fn ron_round_trip_and_node_helpers() {
        let mut doc = UiDocument::preset_hud_showcase();
        assert!(doc.set_label_text("AiStatus", "AI GUARD: ALERT [TARGET]"));
        assert!(doc.set_progress("HealthBar", 125.0)); // clamped to 100.0
        assert!(!doc.set_label_text("HealthBar", "nope"));
        assert!(!doc.set_progress("AiStatus", 50.0));

        let bar = doc.find_by_name("HealthBar").expect("HealthBar exists");
        match &bar.widget {
            UiWidget::ProgressBar { value, .. } => assert!(approx_eq(*value, 100.0)),
            other => panic!("expected ProgressBar, got {other:?}"),
        }

        let ron = doc.to_ron_string().expect("serialize RON");
        let parsed = UiDocument::from_ron_string(&ron).expect("deserialize RON");
        assert_eq!(doc, parsed);

        let tmp = std::env::temp_dir().join(format!(
            "aether_ui_round_trip_{}.ui.ron",
            std::process::id()
        ));
        doc.save_ron(&tmp).expect("save RON");
        let loaded = UiDocument::load_ron(&tmp).expect("load RON");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(doc, loaded);
    }

    #[test]
    fn add_and_remove_node_cleans_descendants() {
        let mut doc = UiDocument::new("TreeTest", UiScaleMode::ConstantPixelSize);
        let root = doc.root;
        assert!(!doc.remove_node(root));

        let panel = doc.add_node(root, "Panel", UiStyle::default(), UiWidget::Panel);
        let child = doc.add_node(
            panel,
            "ChildLabel",
            UiStyle::default(),
            UiWidget::Label {
                text: "Hello".into(),
                color: [1.0; 4],
                font_scale: 1.0,
                align: TextAlign::Left,
            },
        );
        assert!(doc.find_node(child).is_some());
        assert!(doc.remove_node(panel));
        assert!(doc.find_node(panel).is_none());
        assert!(doc.find_node(child).is_none());
        assert!(doc.find_node(root).unwrap().children.is_empty());
    }

    #[test]
    fn anchor_presets_and_scale_with_screen_size() {
        assert_eq!(AnchorPreset::ALL.len(), 10);
        for preset in AnchorPreset::ALL {
            assert!(!preset.label().is_empty());
        }

        let mut doc = UiDocument::new(
            "Anchors",
            UiScaleMode::ScaleWithScreenSize {
                reference: [1280.0, 720.0],
            },
        );
        let root = doc.root;

        let mut tl_style = UiStyle::default();
        tl_style.apply_anchor_preset(AnchorPreset::TopLeft, 100.0, 40.0, [10.0, 20.0]);
        let tl = doc.add_node(root, "TL", tl_style, UiWidget::Panel);

        let mut br_style = UiStyle::default();
        br_style.apply_anchor_preset(AnchorPreset::BottomRight, 200.0, 50.0, [16.0, 12.0]);
        let br = doc.add_node(root, "BR", br_style, UiWidget::Panel);

        let mut full_style = UiStyle::default();
        full_style.apply_anchor_preset(AnchorPreset::FullRect, 0.0, 0.0, [8.0, 6.0]);
        let full = doc.add_node(root, "Full", full_style, UiWidget::Panel);

        let mut custom_stretch = UiStyle {
            anchor_min: [0.25, 0.5],
            anchor_max: [0.75, 0.75],
            offset_min: [10.0, -5.0],
            offset_max: [-10.0, 5.0],
            ..UiStyle::default()
        };
        custom_stretch.visible = true;
        let stretch = doc.add_node(root, "Stretch", custom_stretch, UiWidget::Panel);

        // 2x viewport scale (2560x1440)
        let layout = compute_layout(&doc, 2560.0, 1440.0);
        assert!(approx_eq(layout.scale, 2.0));

        let tl_r = layout.rects[&tl];
        assert!(approx_eq(tl_r.x, 20.0));
        assert!(approx_eq(tl_r.y, 40.0));
        assert!(approx_eq(tl_r.w, 200.0));
        assert!(approx_eq(tl_r.h, 80.0));

        let br_r = layout.rects[&br];
        assert!(approx_eq(br_r.right(), 2560.0 - 32.0));
        assert!(approx_eq(br_r.bottom(), 1440.0 - 24.0));
        assert!(approx_eq(br_r.w, 400.0));
        assert!(approx_eq(br_r.h, 100.0));

        let full_r = layout.rects[&full];
        assert!(approx_eq(full_r.x, 16.0));
        assert!(approx_eq(full_r.y, 12.0));
        assert!(approx_eq(full_r.right(), 2544.0));
        assert!(approx_eq(full_r.bottom(), 1428.0));

        let st_r = layout.rects[&stretch];
        assert!(approx_eq(st_r.x, 640.0 + 20.0));
        assert!(approx_eq(st_r.right(), 1920.0 - 20.0));
        assert!(approx_eq(st_r.y, 720.0 - 10.0));
        assert!(approx_eq(st_r.bottom(), 1080.0 + 10.0));
    }

    #[test]
    fn nested_flex_row_column_and_spacer_grow() {
        let mut doc = UiDocument::new("FlexTest", UiScaleMode::ConstantPixelSize);
        let root = doc.root;

        let mut outer_style = UiStyle {
            flex_direction: FlexDirection::Row,
            padding: [10.0, 10.0, 10.0, 10.0],
            gap: 10.0,
            align: AlignItems::Stretch,
            ..UiStyle::default()
        };
        outer_style.apply_anchor_preset(AnchorPreset::TopLeft, 400.0, 100.0, [0.0, 0.0]);
        let row = doc.add_node(root, "Row", outer_style, UiWidget::Panel);

        let a = doc.add_node(
            row,
            "A",
            UiStyle {
                size: [60.0, 20.0],
                ..UiStyle::default()
            },
            UiWidget::Panel,
        );
        let spacer = doc.add_node(
            row,
            "Spacer",
            UiStyle::default(),
            UiWidget::Spacer { flex_grow: 1.0 },
        );
        let b = doc.add_node(
            row,
            "B",
            UiStyle {
                size: [80.0, 20.0],
                flex_direction: FlexDirection::Column,
                padding: [4.0, 6.0, 4.0, 6.0],
                gap: 4.0,
                justify: JustifyContent::End,
                align: AlignItems::Center,
                ..UiStyle::default()
            },
            UiWidget::Panel,
        );
        let b_child = doc.add_node(
            b,
            "BChild",
            UiStyle {
                size: [40.0, 24.0],
                ..UiStyle::default()
            },
            UiWidget::Panel,
        );

        let layout = compute_layout(&doc, 800.0, 600.0);
        // Inner row width = 400 - 20 = 380. Gaps = 2 * 10 = 20. Fixed = 60 + 80 = 140. Spacer = 220.
        let ra = layout.rects[&a];
        let rs = layout.rects[&spacer];
        let rb = layout.rects[&b];
        assert!(approx_eq(ra.x, 10.0));
        assert!(approx_eq(ra.w, 60.0));
        assert!(approx_eq(ra.h, 80.0)); // stretched
        assert!(approx_eq(rs.x, 80.0));
        assert!(approx_eq(rs.w, 220.0));
        assert!(approx_eq(rb.x, 310.0));
        assert!(approx_eq(rb.w, 80.0));
        assert!(approx_eq(rb.h, 80.0));

        // Nested column inside B: inner height = 80 - 12 = 68, bottom-justified child height 24 -> y = 10 + 6 + (68 - 24) = 60
        let rbc = layout.rects[&b_child];
        assert!(approx_eq(rbc.x, 310.0 + 4.0 + (72.0 - 40.0) * 0.5));
        assert!(approx_eq(rbc.bottom(), rb.bottom() - 6.0));
    }

    #[test]
    fn visibility_and_z_index_draw_order() {
        let mut doc = UiDocument::new("ZOrder", UiScaleMode::ConstantPixelSize);
        let root = doc.root;

        let high = doc.add_node(
            root,
            "High",
            UiStyle {
                z_index: 10,
                size: [100.0, 100.0],
                ..UiStyle::default()
            },
            UiWidget::Panel,
        );
        let high_child = doc.add_node(
            high,
            "HighChild",
            UiStyle {
                size: [50.0, 50.0],
                ..UiStyle::default()
            },
            UiWidget::Panel,
        );
        let low = doc.add_node(
            root,
            "Low",
            UiStyle {
                z_index: 2,
                size: [100.0, 100.0],
                ..UiStyle::default()
            },
            UiWidget::Panel,
        );
        let hidden = doc.add_node(
            root,
            "Hidden",
            UiStyle {
                visible: false,
                size: [100.0, 100.0],
                ..UiStyle::default()
            },
            UiWidget::Panel,
        );
        let hidden_child = doc.add_node(hidden, "HiddenChild", UiStyle::default(), UiWidget::Panel);

        let layout = compute_layout(&doc, 640.0, 480.0);
        assert!(!layout.rects.contains_key(&hidden));
        assert!(!layout.rects.contains_key(&hidden_child));

        let pos = |id| {
            layout
                .draw_order
                .iter()
                .position(|&x| x == id)
                .expect("node in draw_order")
        };
        assert!(pos(low) < pos(high));
        assert!(pos(high) < pos(high_child));
    }

    #[test]
    fn pointer_events_button_slider_checkbox() {
        let mut doc = UiDocument::new("Events", UiScaleMode::ConstantPixelSize);
        let root = doc.root;

        let btn = doc.add_node(
            root,
            "Btn",
            UiStyle {
                offset_min: [20.0, 20.0],
                size: [120.0, 40.0],
                ..UiStyle::default()
            },
            UiWidget::Button {
                text: "Play".into(),
                text_color: [1.0; 4],
                font_scale: 1.0,
                signal: "play_pressed".into(),
                hover_color: [0.3, 0.3, 0.3, 1.0],
                pressed_color: [0.1, 0.5, 0.8, 1.0],
            },
        );
        let slider = doc.add_node(
            root,
            "VolSlider",
            UiStyle {
                offset_min: [20.0, 80.0],
                size: [200.0, 24.0],
                ..UiStyle::default()
            },
            UiWidget::Slider {
                value: 0.0,
                min: 0.0,
                max: 100.0,
                fill_color: [0.2, 0.8, 1.0, 1.0],
                handle_color: [1.0; 4],
                signal: "volume".into(),
            },
        );
        let check = doc.add_node(
            root,
            "MuteCheck",
            UiStyle {
                offset_min: [20.0, 120.0],
                size: [140.0, 24.0],
                ..UiStyle::default()
            },
            UiWidget::CheckBox {
                checked: false,
                label: "Mute".into(),
                check_color: [0.2, 0.9, 0.5, 1.0],
                text_color: [1.0; 4],
                signal: "mute".into(),
            },
        );

        let layout = compute_layout(&doc, 640.0, 480.0);
        let mut state = UiInteractionState::default();

        // Button hover -> press -> release emits Clicked.
        let ev = process_pointer_events(&mut doc, &layout, &mut state, [50.0, 40.0], false, false, false);
        assert!(ev.is_empty());
        assert_eq!(state.hovered, Some(btn));

        let ev = process_pointer_events(&mut doc, &layout, &mut state, [50.0, 40.0], true, true, false);
        assert!(ev.is_empty());
        assert_eq!(state.pressed, Some(btn));

        let ev = process_pointer_events(&mut doc, &layout, &mut state, [50.0, 40.0], false, false, true);
        assert_eq!(
            ev,
            vec![UiEvent::Clicked {
                node_id: btn,
                signal: "play_pressed".into()
            }]
        );
        assert_eq!(state.pressed, None);

        // Slider press at 25%, drag outside vertically to 75%.
        let ev = process_pointer_events(&mut doc, &layout, &mut state, [70.0, 92.0], true, true, false);
        assert_eq!(ev.len(), 1);
        match &ev[0] {
            UiEvent::ValueChanged { node_id, signal, value } => {
                assert_eq!(*node_id, slider);
                assert_eq!(signal, "volume");
                assert!(approx_eq(*value, 25.0));
            }
            other => panic!("unexpected event {other:?}"),
        }
        let ev = process_pointer_events(&mut doc, &layout, &mut state, [170.0, 300.0], true, false, false);
        assert_eq!(ev.len(), 1);
        match &ev[0] {
            UiEvent::ValueChanged { value, .. } => assert!(approx_eq(*value, 75.0)),
            other => panic!("unexpected event {other:?}"),
        }
        let _ = process_pointer_events(&mut doc, &layout, &mut state, [170.0, 300.0], false, false, true);

        // Checkbox click toggles false -> true.
        let _ = process_pointer_events(&mut doc, &layout, &mut state, [30.0, 132.0], true, true, false);
        let ev = process_pointer_events(&mut doc, &layout, &mut state, [30.0, 132.0], false, false, true);
        assert_eq!(
            ev,
            vec![UiEvent::Toggled {
                node_id: check,
                signal: "mute".into(),
                checked: true
            }]
        );
        match &doc.find_node(check).unwrap().widget {
            UiWidget::CheckBox { checked, .. } => assert!(*checked),
            other => panic!("expected CheckBox, got {other:?}"),
        }
    }

    #[test]
    fn bitmap_font_atlas_dimensions_and_glyph_coverage() {
        let (w, h, bytes) = generate_bitmap_font_atlas();
        assert_eq!((w, h), (128, 48));
        assert_eq!(bytes.len(), (w * h * 4) as usize);

        // All background pixels remain RGB=255 for clean filtering.
        assert!(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| px[0] == 255 && px[1] == 255 && px[2] == 255));

        for code in FONT_FIRST_CHAR..=FONT_LAST_CHAR {
            let ch = char::from_u32(code).unwrap();
            let uv = glyph_uv_rect(ch);
            assert!(uv[0] >= 0.0 && uv[2] <= 1.0 && uv[0] < uv[2]);
            assert!(uv[1] >= 0.0 && uv[3] <= 1.0 && uv[1] < uv[3]);

            let x0 = (uv[0] * w as f32).round() as u32;
            let y0 = (uv[1] * h as f32).round() as u32;
            let mut lit = 0u32;
            for gy in 0..FONT_GLYPH_SIZE {
                for gx in 0..FONT_GLYPH_SIZE {
                    let off = (((y0 + gy) * w + (x0 + gx)) * 4) as usize;
                    if bytes[off + 3] == 255 {
                        lit += 1;
                    }
                }
            }
            if ch == ' ' {
                assert_eq!(lit, 0, "space glyph should be empty");
            } else {
                assert!(lit > 0, "printable glyph {ch:?} ({code}) should have lit pixels");
            }
        }

        // Non-ASCII falls back to '?'
        assert_eq!(glyph_uv_rect('é'), glyph_uv_rect('?'));
        assert!(approx_eq(measure_text_width("WASD", 1.5), 4.0 * 8.0 * 1.5));
        assert!(approx_eq(measure_text_width("hi\nworld", 1.0), 5.0 * 8.0));
    }

    #[test]
    fn gpu_ui_quad_pod_layout_and_widget_draw_list() {
        assert_eq!(std::mem::size_of::<GpuUiQuad>(), 80);

        let mut doc = UiDocument::new("Widgets", UiScaleMode::ConstantPixelSize);
        let root = doc.root;
        doc.add_node(
            root,
            "Img",
            UiStyle {
                offset_min: [0.0, 0.0],
                size: [32.0, 32.0],
                ..UiStyle::default()
            },
            UiWidget::Image {
                color: [1.0, 0.5, 0.25, 1.0],
                uv_rect: [0.0, 0.0, 0.5, 0.5],
            },
        );
        doc.add_node(
            root,
            "Slider",
            UiStyle {
                offset_min: [40.0, 0.0],
                size: [100.0, 20.0],
                ..UiStyle::default()
            },
            UiWidget::Slider {
                value: 0.5,
                min: 0.0,
                max: 1.0,
                fill_color: [0.2, 0.8, 1.0, 1.0],
                handle_color: [1.0; 4],
                signal: "s".into(),
            },
        );
        doc.add_node(
            root,
            "Check",
            UiStyle {
                offset_min: [40.0, 30.0],
                size: [120.0, 20.0],
                ..UiStyle::default()
            },
            UiWidget::CheckBox {
                checked: true,
                label: "OK".into(),
                check_color: [0.1, 0.9, 0.5, 1.0],
                text_color: [1.0; 4],
                signal: "ok".into(),
            },
        );

        let layout = compute_layout(&doc, 320.0, 240.0);
        let draw = build_ui_draw_list(&doc, &layout, &UiInteractionState::default());
        assert_eq!(draw.viewport, [320.0, 240.0]);
        assert!(draw.quads.iter().any(|q| q.uv_rect == [0.0, 0.0, 0.5, 0.5]));
        let text_quads = draw.quads.iter().filter(|q| q.params[2] == 1.0).count();
        assert_eq!(text_quads, 2); // 'O', 'K'

        let bytes = bytemuck::cast_slice::<GpuUiQuad, u8>(&draw.quads);
        assert_eq!(bytes.len(), draw.quads.len() * 80);
    }

    #[test]
    fn hud_showcase_has_zero_overlap_and_text_fits_cards() {
        let doc = UiDocument::preset_hud_showcase();
        let layout = compute_layout(&doc, 1280.0, 720.0);
        assert!(approx_eq(layout.scale, 1.0));

        let vitals = doc.find_by_name("VitalsPanel").unwrap();
        let status = doc.find_by_name("StatusPanel").unwrap();
        let hotbar = doc.find_by_name("ActionHotbar").unwrap();
        let rv = layout.rects[&vitals.id];
        let rs = layout.rects[&status.id];
        let rh = layout.rects[&hotbar.id];

        // Cards stay well separated from one another and inside viewport bounds.
        assert!(rv.right() < rs.x);
        assert!(rv.bottom() < rh.y);
        assert!(rs.bottom() < rh.y);
        assert!(rh.bottom() <= 720.0);

        // Every label/button text fits inside its own node rectangle width.
        for node in &doc.nodes {
            let rect = layout.rects[&node.id];
            match &node.widget {
                UiWidget::Label {
                    text, font_scale, ..
                }
                | UiWidget::Button {
                    text, font_scale, ..
                } => {
                    let tw = measure_text_width(text, *font_scale * layout.scale);
                    assert!(
                        tw <= rect.w,
                        "node {} text {:?} ({tw}px) overflows rect width ({}px)",
                        node.name,
                        text,
                        rect.w
                    );
                }
                _ => {}
            }
        }

        // Hover tinting changes the button quad color.
        let action_move = doc.find_by_name("ActionMove").unwrap();
        let idle = build_ui_draw_list(&doc, &layout, &UiInteractionState::default());
        let hovered = build_ui_draw_list(
            &doc,
            &layout,
            &UiInteractionState {
                hovered: Some(action_move.id),
                pressed: None,
                focused: None,
            },
        );
        let pressed = build_ui_draw_list(
            &doc,
            &layout,
            &UiInteractionState {
                hovered: Some(action_move.id),
                pressed: Some(action_move.id),
                focused: Some(action_move.id),
            },
        );
        assert_ne!(idle.quads, hovered.quads);
        assert_ne!(hovered.quads, pressed.quads);
    }

    #[test]
    fn hud_showcase_children_stay_inside_parent_cards() {
        let doc = UiDocument::preset_hud_showcase();
        let layout = compute_layout(&doc, 1280.0, 720.0);
        for parent_name in ["VitalsPanel", "StatusPanel", "ActionHotbar"] {
            let parent = doc.find_by_name(parent_name).unwrap();
            let pr = layout.rects[&parent.id];
            let child_rects: Vec<UiRect> = parent
                .children
                .iter()
                .map(|cid| layout.rects[cid])
                .collect();
            for (i, cr) in child_rects.iter().enumerate() {
                assert!(
                    cr.x >= pr.x - 1e-3
                        && cr.y >= pr.y - 1e-3
                        && cr.right() <= pr.right() + 1e-3
                        && cr.bottom() <= pr.bottom() + 1e-3,
                    "child rect {cr:?} escapes {parent_name} {pr:?}"
                );
                for other in &child_rects[i + 1..] {
                    let overlaps_x = cr.x < other.right() - 1e-3 && other.x < cr.right() - 1e-3;
                    let overlaps_y = cr.y < other.bottom() - 1e-3 && other.y < cr.bottom() - 1e-3;
                    assert!(
                        !(overlaps_x && overlaps_y),
                        "children overlap inside {parent_name}: {cr:?} vs {other:?}"
                    );
                }
            }
        }
    }
}
