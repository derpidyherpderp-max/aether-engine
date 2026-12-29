//! Tailored retained HUD [`UiDocument`] builders designed for a `1280x720` reference viewport.

use aether_ui::{
    AlignItems, AnchorPreset, FlexDirection, JustifyContent, TextAlign, UiDocument, UiNodeId,
    UiScaleMode, UiStyle, UiWidget,
};

use crate::StarterTemplate;

const REF_VIEWPORT: [f32; 2] = [1280.0, 720.0];

fn new_hud_doc(name: &str) -> UiDocument {
    UiDocument::new(
        name,
        UiScaleMode::ScaleWithScreenSize {
            reference: REF_VIEWPORT,
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn add_card(
    doc: &mut UiDocument,
    parent: UiNodeId,
    name: &str,
    preset: AnchorPreset,
    width: f32,
    height: f32,
    margin_xy: [f32; 2],
    padding: [f32; 4],
    gap: f32,
    flex_direction: FlexDirection,
    bg_color: [f32; 4],
    border_color: [f32; 4],
) -> UiNodeId {
    let mut style = UiStyle {
        bg_color,
        border_color,
        border_width: 1.5,
        corner_radius: 8.0,
        padding,
        gap,
        flex_direction,
        justify: if matches!(flex_direction, FlexDirection::Row) {
            JustifyContent::Center
        } else {
            JustifyContent::Start
        },
        align: if matches!(flex_direction, FlexDirection::Row) {
            AlignItems::Center
        } else {
            AlignItems::Stretch
        },
        ..UiStyle::default()
    };
    style.apply_anchor_preset(preset, width, height, margin_xy);
    doc.add_node(parent, name, style, UiWidget::Panel)
}

#[allow(clippy::too_many_arguments)]
fn add_label(
    doc: &mut UiDocument,
    parent: UiNodeId,
    name: &str,
    text: &str,
    width: f32,
    height: f32,
    color: [f32; 4],
    align: TextAlign,
) {
    doc.add_node(
        parent,
        name,
        UiStyle {
            size: [width, height],
            ..UiStyle::default()
        },
        UiWidget::Label {
            text: text.to_string(),
            color,
            font_scale: 1.0,
            align,
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn add_progress_bar(
    doc: &mut UiDocument,
    parent: UiNodeId,
    name: &str,
    width: f32,
    height: f32,
    value: f32,
    fill_color: [f32; 4],
    track_color: [f32; 4],
    border_color: [f32; 4],
    label: &str,
) {
    doc.add_node(
        parent,
        name,
        UiStyle {
            size: [width, height],
            border_color,
            border_width: 1.0,
            corner_radius: 4.0,
            ..UiStyle::default()
        },
        UiWidget::ProgressBar {
            value,
            min: 0.0,
            max: 100.0,
            fill_color,
            track_color,
            label: label.to_string(),
        },
    );
}

fn add_hint_bar(
    doc: &mut UiDocument,
    root: UiNodeId,
    width: f32,
    hint: &str,
    bg_color: [f32; 4],
    border_color: [f32; 4],
    text_color: [f32; 4],
) {
    let bar = add_card(
        doc,
        root,
        "HintBar",
        AnchorPreset::BottomCenter,
        width,
        40.0,
        [0.0, 18.0],
        [14.0, 8.0, 14.0, 8.0],
        0.0,
        FlexDirection::Row,
        bg_color,
        border_color,
    );
    add_label(
        doc,
        bar,
        "HintLabel",
        hint,
        width - 28.0,
        20.0,
        text_color,
        TextAlign::Center,
    );
}

/// Builds a genre-tailored, non-overlapping HUD [`UiDocument`] scaled from `1280x720`.
///
/// Every card is sized with headroom above the embedded 8x8 bitmap font metrics (`8px * font_scale`)
/// so labels never clip or spill outside their parent card.
pub fn build_template_ui_document(template: StarterTemplate) -> UiDocument {
    match template {
        StarterTemplate::FpsArena => build_fps_hud(),
        StarterTemplate::ThirdPersonAction => build_third_person_hud(),
        StarterTemplate::Platformer2D => build_platformer_hud(),
        StarterTemplate::TopDownRpg => build_rpg_hud(),
    }
}

fn build_fps_hud() -> UiDocument {
    let mut doc = new_hud_doc("FPS Arena HUD");
    let root = doc.root;

    let bg = [0.04, 0.07, 0.12, 0.80];
    let cyan_border = [0.18, 0.82, 0.96, 0.62];
    let magenta_border = [0.88, 0.24, 0.68, 0.58];
    let text_hi = [0.92, 0.97, 1.0, 0.98];
    let text_cyan = [0.46, 0.92, 1.0, 0.96];

    let vitals = add_card(
        &mut doc,
        root,
        "VitalsPanel",
        AnchorPreset::TopLeft,
        228.0,
        78.0,
        [20.0, 20.0],
        [14.0, 10.0, 14.0, 10.0],
        8.0,
        FlexDirection::Column,
        bg,
        cyan_border,
    );
    add_label(
        &mut doc,
        vitals,
        "HealthLabel",
        "HP 100",
        200.0,
        16.0,
        text_hi,
        TextAlign::Left,
    );
    add_progress_bar(
        &mut doc,
        vitals,
        "HealthBar",
        200.0,
        22.0,
        100.0,
        [0.14, 0.86, 0.58, 0.96],
        [0.08, 0.14, 0.20, 0.92],
        [0.24, 0.92, 0.66, 0.45],
        "100%",
    );

    let ammo = add_card(
        &mut doc,
        root,
        "AmmoPanel",
        AnchorPreset::TopRight,
        228.0,
        78.0,
        [20.0, 20.0],
        [14.0, 10.0, 14.0, 10.0],
        8.0,
        FlexDirection::Column,
        bg,
        magenta_border,
    );
    add_label(
        &mut doc,
        ammo,
        "AmmoLabel",
        "AMMO 30/120",
        200.0,
        18.0,
        text_hi,
        TextAlign::Right,
    );
    add_label(
        &mut doc,
        ammo,
        "WeaponStatus",
        "PULSE RIFLE READY",
        200.0,
        16.0,
        text_cyan,
        TextAlign::Right,
    );

    // Compact center reticle (transparent container with crisp dot and 4 ticks).
    let mut reticle_style = UiStyle {
        flex_direction: FlexDirection::None,
        ..UiStyle::default()
    };
    reticle_style.apply_anchor_preset(AnchorPreset::Center, 28.0, 28.0, [0.0, 0.0]);
    let crosshair = doc.add_node(root, "Crosshair", reticle_style, UiWidget::Panel);

    let tick_color = [0.42, 0.96, 1.0, 0.92];
    let ticks = [
        ("CrosshairDot", AnchorPreset::Center, 4.0, 4.0),
        ("CrosshairTop", AnchorPreset::TopCenter, 2.0, 8.0),
        ("CrosshairBottom", AnchorPreset::BottomCenter, 2.0, 8.0),
        ("CrosshairLeft", AnchorPreset::CenterLeft, 8.0, 2.0),
        ("CrosshairRight", AnchorPreset::CenterRight, 8.0, 2.0),
    ];
    for (name, preset, w, h) in ticks {
        let mut s = UiStyle {
            bg_color: tick_color,
            corner_radius: 1.0,
            ..UiStyle::default()
        };
        s.apply_anchor_preset(preset, w, h, [0.0, 0.0]);
        doc.add_node(crosshair, name, s, UiWidget::Panel);
    }

    add_hint_bar(
        &mut doc,
        root,
        520.0,
        "WASD Move | LMB Fire | RMB Aim | R Reload | Space Jump",
        bg,
        cyan_border,
        text_hi,
    );

    doc
}

fn build_third_person_hud() -> UiDocument {
    let mut doc = new_hud_doc("Third-Person Action HUD");
    let root = doc.root;

    let bg = [0.08, 0.07, 0.06, 0.80];
    let gold_border = [0.92, 0.72, 0.28, 0.65];
    let text_hi = [0.98, 0.95, 0.88, 0.98];
    let text_gold = [1.0, 0.82, 0.34, 0.98];
    let text_muted = [0.80, 0.76, 0.68, 0.90];

    let vitals = add_card(
        &mut doc,
        root,
        "VitalsPanel",
        AnchorPreset::TopLeft,
        264.0,
        116.0,
        [20.0, 20.0],
        [14.0, 10.0, 14.0, 10.0],
        6.0,
        FlexDirection::Column,
        bg,
        gold_border,
    );
    add_label(
        &mut doc,
        vitals,
        "HealthLabel",
        "HP 92/100",
        236.0,
        16.0,
        text_hi,
        TextAlign::Left,
    );
    add_progress_bar(
        &mut doc,
        vitals,
        "HealthBar",
        236.0,
        20.0,
        92.0,
        [0.86, 0.24, 0.22, 0.96],
        [0.18, 0.10, 0.10, 0.92],
        [0.95, 0.42, 0.32, 0.45],
        "92%",
    );
    add_label(
        &mut doc,
        vitals,
        "StaminaLabel",
        "STAMINA",
        236.0,
        14.0,
        text_muted,
        TextAlign::Left,
    );
    add_progress_bar(
        &mut doc,
        vitals,
        "StaminaBar",
        236.0,
        18.0,
        78.0,
        [0.24, 0.82, 0.46, 0.96],
        [0.10, 0.16, 0.12, 0.92],
        [0.36, 0.92, 0.56, 0.45],
        "78%",
    );

    let combo = add_card(
        &mut doc,
        root,
        "ComboPanel",
        AnchorPreset::TopRight,
        208.0,
        72.0,
        [20.0, 20.0],
        [14.0, 10.0, 14.0, 10.0],
        6.0,
        FlexDirection::Column,
        bg,
        gold_border,
    );
    add_label(
        &mut doc,
        combo,
        "ComboLabel",
        "COMBO x3",
        180.0,
        20.0,
        text_gold,
        TextAlign::Right,
    );
    add_label(
        &mut doc,
        combo,
        "TargetLabel",
        "SENTINEL ACTIVE",
        180.0,
        16.0,
        text_muted,
        TextAlign::Right,
    );

    add_hint_bar(
        &mut doc,
        root,
        548.0,
        "WASD Move | LMB Attack | Shift Dodge | Tab Lock | Space Jump",
        bg,
        gold_border,
        text_hi,
    );

    doc
}

fn build_platformer_hud() -> UiDocument {
    let mut doc = new_hud_doc("2D Platformer HUD");
    let root = doc.root;

    let bg = [0.06, 0.14, 0.24, 0.82];
    let sky_border = [0.28, 0.86, 0.98, 0.72];
    let gold_text = [1.0, 0.86, 0.22, 0.98];
    let text_hi = [0.94, 0.98, 1.0, 0.98];

    let stats = add_card(
        &mut doc,
        root,
        "StatsPanel",
        AnchorPreset::TopLeft,
        216.0,
        76.0,
        [20.0, 20.0],
        [14.0, 10.0, 14.0, 10.0],
        8.0,
        FlexDirection::Column,
        bg,
        sky_border,
    );
    add_label(
        &mut doc,
        stats,
        "LivesLabel",
        "LIVES x3",
        188.0,
        18.0,
        text_hi,
        TextAlign::Left,
    );
    add_label(
        &mut doc,
        stats,
        "CoinsLabel",
        "COINS 00",
        188.0,
        18.0,
        gold_text,
        TextAlign::Left,
    );

    let stage = add_card(
        &mut doc,
        root,
        "StagePanel",
        AnchorPreset::TopRight,
        196.0,
        64.0,
        [20.0, 20.0],
        [14.0, 10.0, 14.0, 10.0],
        6.0,
        FlexDirection::Column,
        bg,
        sky_border,
    );
    add_label(
        &mut doc,
        stage,
        "StageLabel",
        "STAGE 1-1",
        168.0,
        18.0,
        text_hi,
        TextAlign::Right,
    );
    add_label(
        &mut doc,
        stage,
        "GoalLabel",
        "REACH FLAG",
        168.0,
        14.0,
        gold_text,
        TextAlign::Right,
    );

    add_hint_bar(
        &mut doc,
        root,
        440.0,
        "A/D Move | Space Jump | Shift Dash | E Use",
        bg,
        sky_border,
        text_hi,
    );

    doc
}

fn build_rpg_hud() -> UiDocument {
    let mut doc = new_hud_doc("Top-Down RPG HUD");
    let root = doc.root;

    let bg = [0.06, 0.08, 0.14, 0.84];
    let amber_border = [0.88, 0.64, 0.24, 0.62];
    let text_hi = [0.95, 0.94, 0.88, 0.98];
    let text_gold = [1.0, 0.82, 0.34, 0.98];
    let text_muted = [0.74, 0.80, 0.90, 0.90];

    let hero = add_card(
        &mut doc,
        root,
        "HeroPanel",
        AnchorPreset::TopLeft,
        264.0,
        122.0,
        [20.0, 20.0],
        [14.0, 10.0, 14.0, 10.0],
        6.0,
        FlexDirection::Column,
        bg,
        amber_border,
    );
    add_label(
        &mut doc,
        hero,
        "LevelLabel",
        "LVL 5 RANGER",
        236.0,
        16.0,
        text_gold,
        TextAlign::Left,
    );
    add_progress_bar(
        &mut doc,
        hero,
        "HealthBar",
        236.0,
        20.0,
        88.0,
        [0.18, 0.82, 0.46, 0.96],
        [0.10, 0.15, 0.14, 0.92],
        [0.30, 0.90, 0.56, 0.45],
        "HP 88/100",
    );
    add_progress_bar(
        &mut doc,
        hero,
        "ManaBar",
        236.0,
        20.0,
        64.0,
        [0.22, 0.54, 0.96, 0.96],
        [0.10, 0.12, 0.20, 0.92],
        [0.36, 0.68, 1.0, 0.45],
        "MP 64/100",
    );
    add_label(
        &mut doc,
        hero,
        "StatusLabel",
        "CAMPFIRE SAFE",
        236.0,
        14.0,
        text_muted,
        TextAlign::Left,
    );

    let quest = add_card(
        &mut doc,
        root,
        "QuestPanel",
        AnchorPreset::TopRight,
        244.0,
        72.0,
        [20.0, 20.0],
        [14.0, 10.0, 14.0, 10.0],
        6.0,
        FlexDirection::Column,
        bg,
        amber_border,
    );
    add_label(
        &mut doc,
        quest,
        "QuestLabel",
        "QUEST: Ruins",
        216.0,
        18.0,
        text_gold,
        TextAlign::Right,
    );
    add_label(
        &mut doc,
        quest,
        "ObjectiveLabel",
        "Open the gold chest",
        216.0,
        16.0,
        text_hi,
        TextAlign::Right,
    );

    add_hint_bar(
        &mut doc,
        root,
        460.0,
        "WASD Move | E Talk | Q Spell | I Bag | M Map",
        bg,
        amber_border,
        text_hi,
    );

    doc
}
