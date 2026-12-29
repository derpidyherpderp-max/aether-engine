//! AAA dark-slate editor palette, typography helpers, and `egui`/`egui_dock` styling.

use egui::{Color32, CornerRadius, Margin, Stroke, Style, Visuals};

// Core surface hierarchy
pub const BG_BASE: Color32 = Color32::from_rgb(0x11, 0x14, 0x1B);
pub const BG_PANEL: Color32 = Color32::from_rgb(0x1A, 0x1F, 0x2B);
pub const BG_CARD: Color32 = Color32::from_rgb(0x25, 0x2C, 0x3D);
pub const BG_CARD_HOVER: Color32 = Color32::from_rgb(0x2E, 0x37, 0x4C);
pub const BG_INPUT: Color32 = Color32::from_rgb(0x14, 0x18, 0x22);
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(0x2B, 0x33, 0x46);
pub const BORDER_STRONG: Color32 = Color32::from_rgb(0x3B, 0x46, 0x5E);

// Typography
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xE8, 0xEE, 0xF7);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x94, 0xA3, 0xB8);
pub const TEXT_DIM: Color32 = Color32::from_rgb(0x64, 0x74, 0x8B);

// Semantic accents
pub const ACCENT_CYAN: Color32 = Color32::from_rgb(0x38, 0xBD, 0xF8);
pub const ACCENT_CYAN_DIM: Color32 = Color32::from_rgb(0x16, 0x4E, 0x63);
pub const ACCENT_GREEN: Color32 = Color32::from_rgb(0x22, 0xC5, 0x5E);
pub const ACCENT_GREEN_DIM: Color32 = Color32::from_rgb(0x14, 0x3D, 0x25);
pub const ACCENT_AMBER: Color32 = Color32::from_rgb(0xF5, 0x9E, 0x0B);
pub const ACCENT_RED: Color32 = Color32::from_rgb(0xEF, 0x44, 0x44);
pub const ACCENT_VIOLET: Color32 = Color32::from_rgb(0xA7, 0x8B, 0xFA);
pub const ACCENT_MAGENTA: Color32 = Color32::from_rgb(0xE8, 0x79, 0xF9);
pub const ACCENT_TEAL: Color32 = Color32::from_rgb(0x2D, 0xD4, 0xBF);
pub const ACCENT_GOLD: Color32 = Color32::from_rgb(0xFB, 0xBF, 0x24);

// Axis colors (X/Y/Z)
pub const AXIS_X: Color32 = Color32::from_rgb(0xEF, 0x44, 0x44);
pub const AXIS_Y: Color32 = Color32::from_rgb(0x22, 0xC5, 0x5E);
pub const AXIS_Z: Color32 = Color32::from_rgb(0x3B, 0x82, 0xF6);

/// Installs the Aether Studio dark-slate theme and fallback Unicode symbol fonts onto `ctx`.
pub fn apply_theme(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    if let Ok(bytes) = std::fs::read("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf") {
        fonts.font_data.insert(
            "dejavu_sans".to_string(),
            std::sync::Arc::new(egui::FontData::from_owned(bytes)),
        );
        fonts
            .families
            .entry(egui::FontFamily::Proportional)
            .or_default()
            .push("dejavu_sans".to_string());
    }
    if let Ok(bytes) = std::fs::read("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf") {
        fonts.font_data.insert(
            "dejavu_mono".to_string(),
            std::sync::Arc::new(egui::FontData::from_owned(bytes)),
        );
        fonts
            .families
            .entry(egui::FontFamily::Monospace)
            .or_default()
            .push("dejavu_mono".to_string());
    }
    ctx.set_fonts(fonts);

    let mut visuals = Visuals::dark();
    visuals.dark_mode = true;
    visuals.panel_fill = BG_PANEL;
    visuals.window_fill = BG_PANEL;
    visuals.window_stroke = Stroke::new(1.0, BORDER_STRONG);
    visuals.window_corner_radius = CornerRadius::same(6);
    visuals.menu_corner_radius = CornerRadius::same(6);
    visuals.extreme_bg_color = BG_INPUT;
    visuals.text_edit_bg_color = Some(BG_INPUT);
    visuals.faint_bg_color = Color32::from_rgb(0x1F, 0x25, 0x33);
    visuals.override_text_color = None;
    visuals.weak_text_color = Some(TEXT_MUTED);
    visuals.hyperlink_color = ACCENT_CYAN;
    visuals.warn_fg_color = ACCENT_AMBER;
    visuals.error_fg_color = ACCENT_RED;

    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(0x38, 0xBD, 0xF8, 0x48);
    visuals.selection.stroke = Stroke::new(1.0, ACCENT_CYAN);

    // Non-interactive background labels/frames
    visuals.widgets.noninteractive.bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.weak_bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(4);

    // Inactive buttons / inputs
    visuals.widgets.inactive.bg_fill = BG_CARD;
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(0x20, 0x26, 0x36);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(4);
    visuals.widgets.inactive.expansion = 0.0;

    // Hovered controls
    visuals.widgets.hovered.bg_fill = BG_CARD_HOVER;
    visuals.widgets.hovered.weak_bg_fill = BG_CARD_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT_CYAN);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.2, Color32::WHITE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(4);
    visuals.widgets.hovered.expansion = 0.0;

    // Active / pressed controls
    visuals.widgets.active.bg_fill = ACCENT_CYAN_DIM;
    visuals.widgets.active.weak_bg_fill = ACCENT_CYAN_DIM;
    visuals.widgets.active.bg_stroke = Stroke::new(1.2, ACCENT_CYAN);
    visuals.widgets.active.fg_stroke = Stroke::new(1.4, Color32::WHITE);
    visuals.widgets.active.corner_radius = CornerRadius::same(4);
    visuals.widgets.active.expansion = 0.0;

    // Open combo boxes / menus
    visuals.widgets.open.bg_fill = BG_CARD_HOVER;
    visuals.widgets.open.weak_bg_fill = BG_CARD_HOVER;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, ACCENT_CYAN);
    visuals.widgets.open.fg_stroke = Stroke::new(1.2, Color32::WHITE);
    visuals.widgets.open.corner_radius = CornerRadius::same(4);

    ctx.set_visuals(visuals);

    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = egui::vec2(6.0, 4.0);
        style.spacing.button_padding = egui::vec2(7.0, 3.5);
        style.spacing.window_margin = Margin::same(8);
        style.spacing.menu_margin = Margin::same(6);
        style.spacing.indent = 14.0;
        style.spacing.interact_size = egui::vec2(40.0, 20.0);
        style.spacing.combo_height = 260.0;
        style.interaction.tooltip_delay = 0.25;
    });
}

/// Builds a matching `egui_dock::Style` aligned with the Aether dark-slate palette.
pub fn dock_style(style: &Style) -> egui_dock::Style {
    let mut ds = egui_dock::Style::from_egui(style);
    ds.dock_area_padding = Some(Margin::same(2));
    ds.main_surface_border_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    ds.main_surface_border_rounding = CornerRadius::same(4);

    ds.separator.width = 3.0;
    ds.separator.extra_interact_width = 5.0;
    ds.separator.color_idle = BG_BASE;
    ds.separator.color_hovered = ACCENT_CYAN;
    ds.separator.color_dragged = ACCENT_CYAN;

    ds.tab_bar.bg_fill = BG_BASE;
    ds.tab_bar.height = 25.0;
    ds.tab_bar.inner_margin = Margin::symmetric(4, 2);
    ds.tab_bar.hline_color = BORDER_SUBTLE;
    ds.tab_bar.corner_radius = CornerRadius::same(3);
    ds.tab_bar.show_scroll_bar_on_overflow = true;

    ds.tab.tab_body.bg_fill = BG_PANEL;
    ds.tab.tab_body.inner_margin = Margin::same(4);
    ds.tab.tab_body.stroke = Stroke::new(1.0, BORDER_SUBTLE);
    ds.tab.tab_body.corner_radius = CornerRadius::same(3);
    ds.tab.hline_below_active_tab_name = false;
    ds.tab.spacing = 1.0;

    let top_round = CornerRadius {
        nw: 4,
        ne: 4,
        sw: 0,
        se: 0,
    };

    ds.tab.active.bg_fill = BG_PANEL;
    ds.tab.active.text_color = TEXT_PRIMARY;
    ds.tab.active.outline_color = BORDER_SUBTLE;
    ds.tab.active.corner_radius = top_round;

    ds.tab.focused.bg_fill = BG_CARD;
    ds.tab.focused.text_color = ACCENT_CYAN;
    ds.tab.focused.outline_color = ACCENT_CYAN;
    ds.tab.focused.corner_radius = top_round;

    ds.tab.inactive.bg_fill = BG_BASE;
    ds.tab.inactive.text_color = TEXT_MUTED;
    ds.tab.inactive.outline_color = Color32::TRANSPARENT;
    ds.tab.inactive.corner_radius = top_round;

    ds.tab.hovered.bg_fill = BG_CARD;
    ds.tab.hovered.text_color = TEXT_PRIMARY;
    ds.tab.hovered.outline_color = BORDER_STRONG;
    ds.tab.hovered.corner_radius = top_round;

    ds.tab.active_with_kb_focus = ds.tab.active.clone();
    ds.tab.inactive_with_kb_focus = ds.tab.inactive.clone();
    ds.tab.focused_with_kb_focus = ds.tab.focused.clone();

    ds.overlay.selection_color = Color32::from_rgba_unmultiplied(0x38, 0xBD, 0xF8, 0x55);
    ds.overlay.selection_stroke_width = 2.0;
    ds
}

/// Framed card container for inspector sections and content cards.
pub fn card_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::symmetric(8, 6))
}

/// Subtle panel header container.
pub fn header_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(BG_BASE)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .inner_margin(Margin::symmetric(8, 4))
}

/// Renders a crisp colored pill badge.
pub fn badge(ui: &mut egui::Ui, text: &str, color: Color32) {
    let fill = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0x28);
    let stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0xA0));
    egui::Frame::NONE
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin::symmetric(5, 1))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(text).color(color).size(10.5).strong());
        });
}
