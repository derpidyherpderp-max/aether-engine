//! Dark-slate Aether Hub UI built with `egui 0.38`.

use std::path::PathBuf;

use aether_templates::{StarterTemplate, ENGINE_VERSION};
use egui::{
    Align, CentralPanel, Color32, CornerRadius, Frame, Layout, Margin, Panel, RichText,
    ScrollArea, Sense, Stroke, TextEdit, Ui, Vec2, Visuals,
};

use crate::registry::{spawn_engine_binary, EngineInstall, HubRegistry, ProjectEntry};

// Dark-slate Aether Studio palette
pub const BG_BASE: Color32 = Color32::from_rgb(0x11, 0x14, 0x1B);
pub const BG_PANEL: Color32 = Color32::from_rgb(0x1A, 0x1F, 0x2B);
pub const BG_CARD: Color32 = Color32::from_rgb(0x25, 0x2C, 0x3D);
pub const BG_CARD_HOVER: Color32 = Color32::from_rgb(0x2E, 0x37, 0x4C);
pub const BG_INPUT: Color32 = Color32::from_rgb(0x14, 0x18, 0x22);
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(0x2B, 0x33, 0x46);
pub const BORDER_STRONG: Color32 = Color32::from_rgb(0x3B, 0x46, 0x5E);

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xE8, 0xEE, 0xF7);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x94, 0xA3, 0xB8);
pub const TEXT_DIM: Color32 = Color32::from_rgb(0x64, 0x74, 0x8B);

pub const ACCENT_CYAN: Color32 = Color32::from_rgb(0x38, 0xBD, 0xF8);
pub const ACCENT_CYAN_DIM: Color32 = Color32::from_rgb(0x16, 0x4E, 0x63);
pub const ACCENT_GREEN: Color32 = Color32::from_rgb(0x22, 0xC5, 0x5E);
pub const ACCENT_AMBER: Color32 = Color32::from_rgb(0xF5, 0x9E, 0x0B);
pub const ACCENT_VIOLET: Color32 = Color32::from_rgb(0xA7, 0x8B, 0xFA);
pub const ACCENT_RED: Color32 = Color32::from_rgb(0xEF, 0x44, 0x44);

/// Top-level navigation sections in Aether Hub.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum HubSection {
    Projects,
    Templates,
    Installs,
}

impl HubSection {
    /// Parses a CLI section flag value (case-insensitive).
    pub fn from_cli_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "projects" | "project" | "recent" => Some(Self::Projects),
            "templates" | "template" | "kits" | "starter-kits" | "starter_kits" => {
                Some(Self::Templates)
            }
            "installs" | "install" | "versions" | "engines" => Some(Self::Installs),
            _ => None,
        }
    }

    /// Sidebar display title.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Projects => "Projects",
            Self::Templates => "Starter Kits",
            Self::Installs => "Installs",
        }
    }
}

/// Interactive state for the Aether Hub application.
pub struct HubApp {
    pub registry: HubRegistry,
    pub registry_path: PathBuf,
    pub section: HubSection,
    pub search: String,
    pub new_project_name: String,
    pub new_project_parent: String,
    pub install_version: String,
    pub install_label: String,
    pub install_root: String,
    pub status_msg: String,
    pub last_error: Option<String>,
    pub should_exit: bool,
}

impl HubApp {
    /// Creates a new [`HubApp`] loading `registry_path` or discovering workspace defaults.
    pub fn new(registry_path: PathBuf, section: HubSection) -> Self {
        let registry = HubRegistry::load_or_default(&registry_path);
        let new_project_parent = registry.default_projects_dir.to_string_lossy().into_owned();
        let status_msg = format!(
            "{} projects · {} engine installs",
            registry.projects.len(),
            registry.installs.len()
        );
        Self {
            registry,
            registry_path,
            section,
            search: String::new(),
            new_project_name: String::new(),
            new_project_parent,
            install_version: String::new(),
            install_label: String::new(),
            install_root: String::new(),
            status_msg,
            last_error: None,
            should_exit: false,
        }
    }

    fn persist_registry(&mut self) {
        if let Err(err) = self.registry.save(&self.registry_path) {
            self.last_error = Some(format!("Failed to save registry: {err}"));
        }
    }

    fn resolved_project_name(&self, template: StarterTemplate) -> String {
        let trimmed = self.new_project_name.trim();
        if trimmed.is_empty() {
            template.default_project_name().to_string()
        } else {
            trimmed.to_string()
        }
    }

    fn resolved_parent_dir(&self) -> PathBuf {
        let trimmed = self.new_project_parent.trim();
        if trimmed.is_empty() {
            self.registry.default_projects_dir.clone()
        } else {
            PathBuf::from(trimmed)
        }
    }

    fn launch_project(&mut self, index: usize, is_editor: bool) {
        let Some(install) = self.registry.default_install().cloned() else {
            self.last_error = Some(
                "No engine installation is registered. Add one under Installs first.".to_string(),
            );
            return;
        };
        let Some(project) = self.registry.projects.get(index).cloned() else {
            self.last_error = Some("Selected project no longer exists.".to_string());
            return;
        };

        let bin = if is_editor {
            &install.editor_bin
        } else {
            &install.runtime_bin
        };
        let role = if is_editor {
            "Aether Studio"
        } else {
            "Aether Runtime"
        };
        let scene_abs = project.entry_scene_abs();
        match spawn_engine_binary(bin, &scene_abs) {
            Ok(_child) => {
                if let Some(entry) = self.registry.projects.get_mut(index) {
                    entry.last_opened_label = if is_editor {
                        "Opened in Studio".to_string()
                    } else {
                        "Launched Runtime".to_string()
                    };
                }
                self.status_msg = format!("Launched '{}' in {role}", project.name);
                self.last_error = None;
                self.persist_registry();
            }
            Err(err) => {
                self.last_error = Some(format!("Could not launch {role}: {err}"));
            }
        }
    }

    fn create_from_template(&mut self, template: StarterTemplate, open_after: bool) {
        let name = self.resolved_project_name(template);
        let parent = self.resolved_parent_dir();
        match self
            .registry
            .create_project_from_template(template, &name, &parent)
        {
            Ok(entry) => {
                self.registry.default_projects_dir = parent;
                self.new_project_name.clear();
                self.status_msg = format!(
                    "Created '{}' from {} at {}",
                    entry.name,
                    template.title(),
                    entry.path.display()
                );
                self.last_error = None;
                self.persist_registry();
                self.section = HubSection::Projects;
                if open_after {
                    self.launch_project(0, true);
                }
            }
            Err(err) => {
                self.last_error = Some(format!("Failed to create project '{name}': {err}"));
            }
        }
    }

    fn register_install_from_form(&mut self) {
        let root_str = self.install_root.trim();
        if root_str.is_empty() {
            self.last_error = Some("Engine install root directory cannot be empty.".to_string());
            return;
        }
        let install = EngineInstall::from_root(
            self.install_version.clone(),
            self.install_label.clone(),
            PathBuf::from(root_str),
            self.registry.installs.is_empty(),
        );
        match self.registry.add_install(install) {
            Ok(()) => {
                let ver = self.install_version.trim().to_string();
                let lbl = self.install_label.trim().to_string();
                self.install_version.clear();
                self.install_label.clear();
                self.install_root.clear();
                self.status_msg = format!("Registered engine v{ver} ({lbl})");
                self.last_error = None;
                self.persist_registry();
            }
            Err(err) => {
                self.last_error = Some(format!("Could not register install: {err}"));
            }
        }
    }
}

/// Applies the Aether Studio dark-slate theme and fallback Unicode fonts to `ctx`.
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
    visuals.extreme_bg_color = BG_INPUT;
    visuals.text_edit_bg_color = Some(BG_INPUT);
    visuals.faint_bg_color = Color32::from_rgb(0x1F, 0x25, 0x33);
    visuals.weak_text_color = Some(TEXT_MUTED);
    visuals.hyperlink_color = ACCENT_CYAN;
    visuals.warn_fg_color = ACCENT_AMBER;
    visuals.error_fg_color = ACCENT_RED;
    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(0x38, 0xBD, 0xF8, 0x48);
    visuals.selection.stroke = Stroke::new(1.0, ACCENT_CYAN);

    visuals.widgets.noninteractive.bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.weak_bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(5);

    visuals.widgets.inactive.bg_fill = BG_CARD;
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(0x20, 0x26, 0x36);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(5);
    visuals.widgets.inactive.expansion = 0.0;

    visuals.widgets.hovered.bg_fill = BG_CARD_HOVER;
    visuals.widgets.hovered.weak_bg_fill = BG_CARD_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT_CYAN);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.2, Color32::WHITE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(5);
    visuals.widgets.hovered.expansion = 0.0;

    visuals.widgets.active.bg_fill = ACCENT_CYAN_DIM;
    visuals.widgets.active.weak_bg_fill = ACCENT_CYAN_DIM;
    visuals.widgets.active.bg_stroke = Stroke::new(1.2, ACCENT_CYAN);
    visuals.widgets.active.fg_stroke = Stroke::new(1.4, Color32::WHITE);
    visuals.widgets.active.corner_radius = CornerRadius::same(5);
    visuals.widgets.active.expansion = 0.0;

    ctx.set_visuals(visuals);
    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = egui::vec2(8.0, 6.0);
        style.spacing.button_padding = egui::vec2(10.0, 5.0);
        style.spacing.window_margin = Margin::same(10);
        style.spacing.interact_size = egui::vec2(40.0, 20.0);
    });
}

/// Draws the complete Aether Hub interface inside `ui`.
pub fn draw_hub_ui(app: &mut HubApp, ui: &mut Ui) {
    let sidebar_frame = Frame::NONE
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .inner_margin(Margin::symmetric(14, 16));

    Panel::left("aether_hub_sidebar")
        .exact_size(220.0)
        .resizable(false)
        .frame(sidebar_frame)
        .show(ui, |ui| {
            draw_sidebar(app, ui);
        });

    let main_frame = Frame::NONE
        .fill(BG_BASE)
        .inner_margin(Margin::symmetric(24, 20));

    CentralPanel::default().frame(main_frame).show(ui, |ui| {
        if let Some(err) = app.last_error.clone() {
            draw_banner(ui, &err, ACCENT_RED, || app.last_error = None);
            ui.add_space(10.0);
        }

        match app.section {
            HubSection::Projects => draw_projects_view(app, ui),
            HubSection::Templates => draw_templates_view(app, ui),
            HubSection::Installs => draw_installs_view(app, ui),
        }
    });
}

fn draw_sidebar(app: &mut HubApp, ui: &mut Ui) {
    ui.with_layout(Layout::top_down(Align::Min), |ui| {
        // Brand header
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("◆")
                    .color(ACCENT_CYAN)
                    .size(18.0)
                    .strong(),
            );
            ui.label(
                RichText::new("AETHER HUB")
                    .color(TEXT_PRIMARY)
                    .size(15.5)
                    .strong(),
            );
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            pill_badge(ui, &format!("v{ENGINE_VERSION}"), ACCENT_CYAN);
            ui.label(RichText::new("Launcher").color(TEXT_DIM).size(11.0));
        });

        ui.add_space(16.0);
        paint_divider(ui);
        ui.add_space(14.0);

        ui.label(
            RichText::new("WORKSPACE")
                .color(TEXT_DIM)
                .size(10.0)
                .strong(),
        );
        ui.add_space(6.0);

        let nav_items = [
            (HubSection::Projects, app.registry.projects.len()),
            (HubSection::Templates, StarterTemplate::ALL.len()),
            (HubSection::Installs, app.registry.installs.len()),
        ];

        for (section, count) in nav_items {
            let active = app.section == section;
            if sidebar_nav_button(ui, section.label(), count, active) {
                app.section = section;
            }
            ui.add_space(4.0);
        }

        // Push footer cards cleanly to the bottom in natural top-down order.
        let footer_est_h = 154.0;
        let spacer = (ui.available_height() - footer_est_h).max(16.0);
        ui.add_space(spacer);

        // Compact status summary card
        Frame::NONE
            .fill(BG_CARD)
            .stroke(Stroke::new(1.0, BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                if let Some(install) = app.registry.default_install() {
                    let (ed_ok, rt_ok) = install.binaries_present();
                    ui.label(
                        RichText::new(format!("Engine v{}", install.version))
                            .color(TEXT_PRIMARY)
                            .size(11.0)
                            .strong(),
                    );
                    ui.add_space(3.0);
                    ui.horizontal(|ui| {
                        led_dot(ui, ed_ok, "Studio");
                        ui.add_space(6.0);
                        led_dot(ui, rt_ok, "Runtime");
                    });
                } else {
                    ui.label(
                        RichText::new("No default engine")
                            .color(ACCENT_AMBER)
                            .size(11.0)
                            .strong(),
                    );
                }
                ui.add_space(3.0);
                ui.add(
                    egui::Label::new(
                        RichText::new(&app.status_msg)
                            .color(TEXT_MUTED)
                            .size(10.0),
                    )
                    .truncate(),
                );
            });

        ui.add_space(8.0);

        // Docs reference note
        Frame::NONE
            .fill(BG_BASE)
            .stroke(Stroke::new(1.0, BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(
                    RichText::new("OFFLINE DOCS")
                        .color(ACCENT_VIOLET)
                        .size(9.5)
                        .strong(),
                );
                ui.add_space(2.0);
                ui.label(
                    RichText::new("docs/index.html")
                        .color(TEXT_PRIMARY)
                        .size(11.0)
                        .monospace(),
                );
                ui.label(
                    RichText::new("Open portal for guides & CLI flags.")
                        .color(TEXT_MUTED)
                        .size(10.0),
                );
            });
    });
}

fn sidebar_nav_button(ui: &mut Ui, label: &str, count: usize, active: bool) -> bool {
    let desired = Vec2::new(ui.available_width(), 36.0);
    let (rect, response) = ui.allocate_exact_size(desired, Sense::click());
    let hovered = response.hovered();

    let bg = if active {
        Color32::from_rgba_unmultiplied(0x38, 0xBD, 0xF8, 0x22)
    } else if hovered {
        BG_CARD_HOVER
    } else {
        Color32::TRANSPARENT
    };
    let border = if active {
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(0x38, 0xBD, 0xF8, 0x80))
    } else {
        Stroke::NONE
    };
    let painter = ui.painter();
    painter.rect(rect, CornerRadius::same(6), bg, border, egui::StrokeKind::Inside);

    if active {
        let bar = egui::Rect::from_min_size(
            egui::pos2(rect.left() + 1.0, rect.top() + 7.0),
            Vec2::new(3.0, rect.height() - 14.0),
        );
        painter.rect_filled(bar, CornerRadius::same(2), ACCENT_CYAN);
    }

    let text_color = if active {
        TEXT_PRIMARY
    } else if hovered {
        Color32::WHITE
    } else {
        TEXT_MUTED
    };
    painter.text(
        egui::pos2(rect.left() + 14.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        egui::FontId::proportional(13.0),
        text_color,
    );

    let count_text = count.to_string();
    let count_color = if active { ACCENT_CYAN } else { TEXT_DIM };
    painter.text(
        egui::pos2(rect.right() - 12.0, rect.center().y),
        egui::Align2::RIGHT_CENTER,
        count_text,
        egui::FontId::monospace(11.0),
        count_color,
    );

    response.clicked()
}

fn draw_projects_view(app: &mut HubApp, ui: &mut Ui) {
    // Header
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Projects")
                        .color(TEXT_PRIMARY)
                        .size(22.0)
                        .strong(),
                );
                ui.add_space(6.0);
                pill_badge(
                    ui,
                    &format!("{} total", app.registry.projects.len()),
                    TEXT_MUTED,
                );
            });
            ui.label(
                RichText::new("Launch existing worlds in Aether Studio or play standalone builds.")
                    .color(TEXT_MUTED)
                    .size(12.5),
            );
        });

        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if accent_button(ui, "+ New Project", ACCENT_CYAN, true).clicked() {
                app.section = HubSection::Templates;
            }
        });
    });

    ui.add_space(16.0);

    // Search bar
    ui.horizontal(|ui| {
        let clear_w = if app.search.is_empty() { 0.0 } else { 70.0 };
        let search_w = (ui.available_width() - clear_w).max(160.0);
        ui.add(
            TextEdit::singleline(&mut app.search)
                .desired_width(search_w)
                .margin(Margin::symmetric(10, 7))
                .hint_text("Search projects by name, path, template, or engine version..."),
        );
        if !app.search.is_empty() && ui.button("Clear").clicked() {
            app.search.clear();
        }
    });

    ui.add_space(14.0);

    let filtered: Vec<(usize, ProjectEntry)> = app
        .registry
        .filtered_projects(&app.search)
        .into_iter()
        .map(|(i, p)| (i, p.clone()))
        .collect();

    if filtered.is_empty() {
        Frame::NONE
            .fill(BG_PANEL)
            .stroke(Stroke::new(1.0, BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(24, 36))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new("No matching projects")
                            .color(TEXT_PRIMARY)
                            .size(15.0)
                            .strong(),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new("Adjust your search filter or scaffold a starter kit.")
                            .color(TEXT_MUTED)
                            .size(12.5),
                    );
                    ui.add_space(12.0);
                    if accent_button(ui, "Browse Starter Kits", ACCENT_CYAN, true).clicked() {
                        app.section = HubSection::Templates;
                    }
                });
            });
        return;
    }

    let mut action: Option<ProjectAction> = None;

    ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            for (orig_idx, entry) in &filtered {
                let accent = template_color(entry.template);
                if let Some(act) = draw_project_card(ui, *orig_idx, entry, accent) {
                    action = Some(act);
                }
                ui.add_space(10.0);
            }
        });

    if let Some(act) = action {
        match act {
            ProjectAction::OpenStudio(idx) => app.launch_project(idx, true),
            ProjectAction::PlayRuntime(idx) => app.launch_project(idx, false),
            ProjectAction::TogglePin(idx) => {
                if let Ok(pinned) = app.registry.toggle_pin(idx) {
                    let name = app.registry.projects[idx].name.clone();
                    app.status_msg = if pinned {
                        format!("Pinned '{name}'")
                    } else {
                        format!("Unpinned '{name}'")
                    };
                    app.last_error = None;
                    app.persist_registry();
                }
            }
            ProjectAction::Remove(idx) => {
                if let Ok(removed) = app.registry.remove_project(idx) {
                    app.status_msg = format!("Removed '{}' from registry", removed.name);
                    app.last_error = None;
                    app.persist_registry();
                }
            }
        }
    }
}

enum ProjectAction {
    OpenStudio(usize),
    PlayRuntime(usize),
    TogglePin(usize),
    Remove(usize),
}

fn draw_project_card(
    ui: &mut Ui,
    orig_idx: usize,
    entry: &ProjectEntry,
    accent: Color32,
) -> Option<ProjectAction> {
    let mut action = None;
    let card_w = ui.available_width().max(480.0);
    let card_h = 104.0;
    let (rect, _resp) = ui.allocate_exact_size(Vec2::new(card_w, card_h), Sense::hover());

    let painter = ui.painter();
    painter.rect(
        rect,
        CornerRadius::same(8),
        BG_CARD,
        Stroke::new(1.0, BORDER_SUBTLE),
        egui::StrokeKind::Inside,
    );
    let stripe = egui::Rect::from_min_size(
        egui::pos2(rect.left() + 1.0, rect.top() + 8.0),
        Vec2::new(3.5, rect.height() - 16.0),
    );
    painter.rect_filled(stripe, CornerRadius::same(2), accent);

    let inner = rect.shrink2(Vec2::new(18.0, 12.0));
    let info_w = (inner.width() - 340.0).max(200.0);
    let info_rect = egui::Rect::from_min_size(inner.min, Vec2::new(info_w, inner.height()));
    let act_rect = egui::Rect::from_min_max(
        egui::pos2(info_rect.right() + 12.0, inner.top()),
        inner.max,
    );

    // Left info block with explicit top_down layout so text never wraps vertically
    let mut info_ui = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(info_rect)
            .layout(Layout::top_down(Align::Min)),
    );
    info_ui.set_width(info_w);

    info_ui.horizontal(|ui| {
        pill_badge(ui, template_badge(entry.template), accent);
        ui.label(
            RichText::new(&entry.name)
                .color(TEXT_PRIMARY)
                .size(16.0)
                .strong(),
        );
        if entry.pinned {
            pill_badge(ui, "★ PINNED", ACCENT_AMBER);
        }
    });
    info_ui.add_space(4.0);
    let path_str = entry.path.to_string_lossy();
    info_ui.add(
        egui::Label::new(
            RichText::new(path_str.as_ref())
                .color(TEXT_MUTED)
                .size(11.5)
                .monospace(),
        )
        .truncate(),
    );
    info_ui.add_space(6.0);
    info_ui.horizontal(|ui| {
        pill_badge(ui, &entry.entry_scene, TEXT_DIM);
        pill_badge(ui, &format!("v{}", entry.engine_version), ACCENT_CYAN);
        ui.label(
            RichText::new(&entry.last_opened_label)
                .color(TEXT_DIM)
                .size(11.0),
        );
    });

    // Right actions block
    let mut act_ui = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(act_rect)
            .layout(Layout::top_down(Align::Max)),
    );
    act_ui.add_space(10.0);
    act_ui.horizontal(|ui| {
        if accent_button(ui, "Open in Studio", ACCENT_CYAN, true).clicked() {
            action = Some(ProjectAction::OpenStudio(orig_idx));
        }
        if accent_button(ui, "Play Runtime", ACCENT_GREEN, false).clicked() {
            action = Some(ProjectAction::PlayRuntime(orig_idx));
        }
    });
    act_ui.add_space(4.0);
    act_ui.horizontal(|ui| {
        let pin_label = if entry.pinned { "Unpin" } else { "Pin" };
        let pin_color = if entry.pinned { ACCENT_AMBER } else { TEXT_MUTED };
        if accent_button(ui, pin_label, pin_color, false).clicked() {
            action = Some(ProjectAction::TogglePin(orig_idx));
        }
        if accent_button(ui, "Remove", ACCENT_RED, false).clicked() {
            action = Some(ProjectAction::Remove(orig_idx));
        }
    });

    action
}

fn draw_templates_view(app: &mut HubApp, ui: &mut Ui) {
    ui.label(
        RichText::new("Starter Kits")
            .color(TEXT_PRIMARY)
            .size(22.0)
            .strong(),
    );
    ui.label(
        RichText::new(
            "One-click scaffolding with scene, HUD, conflict-free InputMap, Rhai script & .meta GUIDs.",
        )
        .color(TEXT_MUTED)
        .size(12.5),
    );
    ui.add_space(12.0);

    // Compact project name & parent dir bar
    Frame::NONE
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(14, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            let total_w = ui.available_width();
            let name_w = 240.0;
            let parent_w = (total_w - name_w - 28.0).max(200.0);

            ui.horizontal(|ui| {
                ui.allocate_ui_with_layout(
                    Vec2::new(name_w, 46.0),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.set_width(name_w);
                        ui.label(
                            RichText::new("PROJECT NAME")
                                .color(TEXT_DIM)
                                .size(10.0)
                                .strong(),
                        );
                        ui.add(
                            TextEdit::singleline(&mut app.new_project_name)
                                .desired_width(name_w)
                                .margin(Margin::symmetric(8, 5))
                                .hint_text("Uses template default if blank"),
                        );
                    },
                );

                ui.add_space(12.0);

                ui.allocate_ui_with_layout(
                    Vec2::new(parent_w, 46.0),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.set_width(parent_w);
                        ui.label(
                            RichText::new("PARENT DIRECTORY")
                                .color(TEXT_DIM)
                                .size(10.0)
                                .strong(),
                        );
                        ui.add(
                            TextEdit::singleline(&mut app.new_project_parent)
                                .desired_width(parent_w)
                                .margin(Margin::symmetric(8, 5)),
                        );
                    },
                );
            });
        });

    ui.add_space(14.0);

    // 2×2 grid using explicit allocated card widths + Layout::top_down(Align::Min)
    let avail_w = ui.available_width().max(640.0);
    let gap = 14.0;
    let card_w = (avail_w - gap) * 0.5;
    let card_h = 282.0;

    let mut chosen: Option<(StarterTemplate, bool)> = None;

    ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            for row in StarterTemplate::ALL.chunks(2) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    for &template in row {
                        let preview_name = app.resolved_project_name(template);
                        if let Some(open_after) =
                            draw_template_card(ui, template, &preview_name, card_w, card_h)
                        {
                            chosen = Some((template, open_after));
                        }
                    }
                });
                ui.add_space(gap);
            }
        });

    if let Some((template, open_after)) = chosen {
        app.create_from_template(template, open_after);
    }
}

fn draw_template_card(
    ui: &mut Ui,
    template: StarterTemplate,
    preview_name: &str,
    card_w: f32,
    card_h: f32,
) -> Option<bool> {
    let accent = template_color(template);
    let mut clicked_open: Option<bool> = None;

    let (rect, _resp) = ui.allocate_exact_size(Vec2::new(card_w, card_h), Sense::hover());
    let painter = ui.painter();
    painter.rect(
        rect,
        CornerRadius::same(8),
        BG_CARD,
        Stroke::new(1.0, BORDER_SUBTLE),
        egui::StrokeKind::Inside,
    );
    // Crisp top accent bar
    let bar = egui::Rect::from_min_size(
        egui::pos2(rect.left() + 1.0, rect.top() + 1.0),
        Vec2::new(rect.width() - 2.0, 4.0),
    );
    painter.rect_filled(
        bar,
        CornerRadius {
            nw: 8,
            ne: 8,
            sw: 0,
            se: 0,
        },
        accent,
    );

    let inner_rect = egui::Rect::from_min_max(
        egui::pos2(rect.left() + 16.0, rect.top() + 15.0),
        egui::pos2(rect.right() - 16.0, rect.bottom() - 14.0),
    );
    let inner_w = inner_rect.width().max(200.0);
    let footer_h = 30.0;
    let body_rect = egui::Rect::from_min_max(
        inner_rect.min,
        egui::pos2(inner_rect.right(), inner_rect.bottom() - footer_h - 8.0),
    );
    let footer_rect = egui::Rect::from_min_max(
        egui::pos2(inner_rect.left(), inner_rect.bottom() - footer_h),
        inner_rect.max,
    );

    let mut card_ui = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(body_rect)
            .layout(Layout::top_down(Align::Min)),
    );
    card_ui.set_width(inner_w);

    // Genre badge + CLI id
    card_ui.horizontal(|ui| {
        pill_badge(ui, template_badge(template), accent);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(template.id())
                    .color(TEXT_DIM)
                    .size(11.0)
                    .monospace(),
            );
        });
    });

    card_ui.add_space(5.0);
    card_ui.label(
        RichText::new(template.title())
            .color(TEXT_PRIMARY)
            .size(16.5)
            .strong(),
    );
    card_ui.add_space(1.0);
    card_ui.add(
        egui::Label::new(
            RichText::new(template.tagline())
                .color(TEXT_MUTED)
                .size(11.5),
        )
        .truncate(),
    );

    card_ui.add_space(8.0);

    // Highlight pills — full-width single rows guarantee zero vertical wrapping
    let pill_bg = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 0x16);
    let pill_stroke = Stroke::new(
        1.0,
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 0x45),
    );
    card_ui.spacing_mut().item_spacing.y = 4.0;
    for item in template.highlights() {
        Frame::NONE
            .fill(pill_bg)
            .stroke(pill_stroke)
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::symmetric(8, 3))
            .show(&mut card_ui, |ui| {
                ui.set_width((inner_w - 18.0).max(160.0));
                ui.spacing_mut().interact_size.y = 15.0;
                ui.horizontal(|ui| {
                    ui.label(RichText::new("●").color(accent).size(8.0));
                    ui.add(
                        egui::Label::new(RichText::new(*item).color(TEXT_PRIMARY).size(11.0))
                            .truncate(),
                    );
                });
            });
    }

    // Bottom action strip placed inside its own disjoint rect
    let mut footer_ui = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(footer_rect)
            .layout(Layout::left_to_right(Align::Center)),
    );
    footer_ui.set_width(inner_w);
    if accent_button(&mut footer_ui, "Create Project", TEXT_PRIMARY, false).clicked() {
        clicked_open = Some(false);
    }
    if accent_button(&mut footer_ui, "Create & Open", accent, true).clicked() {
        clicked_open = Some(true);
    }
    footer_ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
        ui.add(
            egui::Label::new(
                RichText::new(format!("→ {preview_name}"))
                    .color(TEXT_DIM)
                    .size(10.5)
                    .monospace(),
            )
            .truncate(),
        );
    });

    clicked_open
}

fn draw_installs_view(app: &mut HubApp, ui: &mut Ui) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Engine Installs")
                .color(TEXT_PRIMARY)
                .size(22.0)
                .strong(),
        );
        ui.add_space(6.0);
        pill_badge(
            ui,
            &format!("{} registered", app.registry.installs.len()),
            TEXT_MUTED,
        );
    });
    ui.label(
        RichText::new(
            "Manage local Aether Engine builds used by Open in Studio and Play Runtime.",
        )
        .color(TEXT_MUTED)
        .size(12.5),
    );
    ui.add_space(16.0);

    let installs = app.registry.installs.clone();
    let mut set_default_idx: Option<usize> = None;

    ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if installs.is_empty() {
                Frame::NONE
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(20, 24))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            RichText::new("No engine installations registered yet.")
                                .color(TEXT_PRIMARY)
                                .size(14.0)
                                .strong(),
                        );
                        ui.label(
                            RichText::new(
                                "Build target/release or target/debug, or register a local folder below.",
                            )
                            .color(TEXT_MUTED)
                            .size(12.0),
                        );
                    });
                ui.add_space(14.0);
            } else {
                for (idx, install) in installs.iter().enumerate() {
                    if draw_install_card(ui, install) {
                        set_default_idx = Some(idx);
                    }
                    ui.add_space(10.0);
                }
                ui.add_space(8.0);
            }

            // Compact register local install form
            Frame::NONE
                .fill(BG_PANEL)
                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(16, 14))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new("Register Local Engine Install")
                            .color(TEXT_PRIMARY)
                            .size(15.0)
                            .strong(),
                    );
                    ui.label(
                        RichText::new(
                            "Point at a directory containing aether-editor / aether-runtime (or a workspace root).",
                        )
                        .color(TEXT_MUTED)
                        .size(11.5),
                    );
                    ui.add_space(10.0);

                    let total_w = ui.available_width();
                    let ver_w = 110.0;
                    let lbl_w = 190.0;
                    let btn_w = 148.0;
                    let root_w = (total_w - ver_w - lbl_w - btn_w - 36.0).max(180.0);

                    ui.horizontal(|ui| {
                        ui.allocate_ui_with_layout(
                            Vec2::new(ver_w, 46.0),
                            Layout::top_down(Align::Min),
                            |ui| {
                                ui.set_width(ver_w);
                                ui.label(RichText::new("VERSION").color(TEXT_DIM).size(10.0).strong());
                                ui.add(
                                    TextEdit::singleline(&mut app.install_version)
                                        .desired_width(ver_w)
                                        .margin(Margin::symmetric(8, 5))
                                        .hint_text("1.0.0"),
                                );
                            },
                        );
                        ui.allocate_ui_with_layout(
                            Vec2::new(lbl_w, 46.0),
                            Layout::top_down(Align::Min),
                            |ui| {
                                ui.set_width(lbl_w);
                                ui.label(RichText::new("LABEL").color(TEXT_DIM).size(10.0).strong());
                                ui.add(
                                    TextEdit::singleline(&mut app.install_label)
                                        .desired_width(lbl_w)
                                        .margin(Margin::symmetric(8, 5))
                                        .hint_text("Custom Release"),
                                );
                            },
                        );
                        ui.allocate_ui_with_layout(
                            Vec2::new(root_w, 46.0),
                            Layout::top_down(Align::Min),
                            |ui| {
                                ui.set_width(root_w);
                                ui.label(
                                    RichText::new("ROOT DIRECTORY")
                                        .color(TEXT_DIM)
                                        .size(10.0)
                                        .strong(),
                                );
                                ui.add(
                                    TextEdit::singleline(&mut app.install_root)
                                        .desired_width(root_w)
                                        .margin(Margin::symmetric(8, 5))
                                        .hint_text("/path/to/aether/bin"),
                                );
                            },
                        );
                        ui.vertical(|ui| {
                            ui.add_space(19.0);
                            if accent_button(ui, "Register Install", ACCENT_CYAN, true).clicked() {
                                app.register_install_from_form();
                            }
                        });
                    });
                });
        });

    if let Some(idx) = set_default_idx {
        if app.registry.set_default_install(idx).is_ok() {
            let ver = app.registry.installs[idx].version.clone();
            let lbl = app.registry.installs[idx].label.clone();
            app.status_msg = format!("Default engine set to v{ver} ({lbl})");
            app.last_error = None;
            app.persist_registry();
        }
    }
}

fn draw_install_card(ui: &mut Ui, install: &EngineInstall) -> bool {
    let mut make_default = false;
    let (editor_ok, runtime_ok) = install.binaries_present();
    let border_col = if install.is_default {
        Color32::from_rgba_unmultiplied(0x22, 0xC5, 0x5E, 0x90)
    } else {
        BORDER_SUBTLE
    };

    Frame::NONE
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0, border_col))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(16, 14))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                pill_badge(ui, &format!("v{}", install.version), ACCENT_CYAN);
                ui.label(
                    RichText::new(&install.label)
                        .color(TEXT_PRIMARY)
                        .size(16.0)
                        .strong(),
                );
                if install.is_default {
                    pill_badge(ui, "DEFAULT", ACCENT_GREEN);
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if install.is_default {
                        pill_badge(ui, "Active Default", ACCENT_GREEN);
                    } else if accent_button(ui, "Set Default", ACCENT_CYAN, false).clicked() {
                        make_default = true;
                    }
                });
            });

            ui.add_space(6.0);
            ui.label(
                RichText::new(install.root_dir.to_string_lossy().as_ref())
                    .color(TEXT_MUTED)
                    .size(11.5)
                    .monospace(),
            );
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                status_led_pill(
                    ui,
                    if editor_ok {
                        "Editor OK"
                    } else {
                        "Editor Missing"
                    },
                    editor_ok,
                );
                status_led_pill(
                    ui,
                    if runtime_ok {
                        "Runtime OK"
                    } else {
                        "Runtime Missing"
                    },
                    runtime_ok,
                );
            });
            ui.add_space(6.0);
            ui.label(
                RichText::new(format!("editor:  {}", install.editor_bin.display()))
                    .color(TEXT_DIM)
                    .size(10.5)
                    .monospace(),
            );
            ui.label(
                RichText::new(format!("runtime: {}", install.runtime_bin.display()))
                    .color(TEXT_DIM)
                    .size(10.5)
                    .monospace(),
            );
        });

    make_default
}

fn draw_banner(ui: &mut Ui, message: &str, color: Color32, on_dismiss: impl FnOnce()) {
    let fill = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0x22);
    let stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0x99));
    Frame::NONE
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(RichText::new(message).color(TEXT_PRIMARY).size(12.0));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.small_button("Dismiss").clicked() {
                        on_dismiss();
                    }
                });
            });
        });
}

fn pill_badge(ui: &mut Ui, text: &str, color: Color32) {
    let fill = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0x26);
    let stroke = Stroke::new(
        1.0,
        Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0x90),
    );
    Frame::NONE
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).color(color).size(10.5).strong());
        });
}

fn status_led_pill(ui: &mut Ui, text: &str, ok: bool) {
    let color = if ok { ACCENT_GREEN } else { ACCENT_AMBER };
    let fill = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0x20);
    let stroke = Stroke::new(
        1.0,
        Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0x80),
    );
    Frame::NONE
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("●").color(color).size(9.5));
                ui.label(RichText::new(text).color(color).size(11.0).strong());
            });
        });
}

fn led_dot(ui: &mut Ui, ok: bool, label: &str) {
    let color = if ok { ACCENT_GREEN } else { ACCENT_AMBER };
    ui.label(RichText::new("●").color(color).size(9.0));
    ui.label(RichText::new(label).color(TEXT_MUTED).size(10.5));
}

fn accent_button(ui: &mut Ui, text: &str, color: Color32, solid: bool) -> egui::Response {
    let (fill, text_color, stroke_col) = if solid {
        (
            Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0xE6),
            Color32::from_rgb(0x0B, 0x10, 0x17),
            color,
        )
    } else {
        (
            Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0x1E),
            if color == TEXT_PRIMARY {
                TEXT_PRIMARY
            } else {
                color
            },
            Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0x88),
        )
    };
    let btn = egui::Button::new(RichText::new(text).color(text_color).size(12.0).strong())
        .fill(fill)
        .stroke(Stroke::new(1.0, stroke_col))
        .corner_radius(CornerRadius::same(5))
        .min_size(Vec2::new(0.0, 28.0));
    ui.add(btn)
}

fn paint_divider(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::ZERO, BORDER_SUBTLE);
}

fn template_color(template: StarterTemplate) -> Color32 {
    match template {
        StarterTemplate::FpsArena => ACCENT_CYAN,
        StarterTemplate::ThirdPersonAction => ACCENT_AMBER,
        StarterTemplate::Platformer2D => ACCENT_GREEN,
        StarterTemplate::TopDownRpg => ACCENT_VIOLET,
    }
}

fn template_badge(template: StarterTemplate) -> &'static str {
    match template {
        StarterTemplate::FpsArena => "3D · FPS",
        StarterTemplate::ThirdPersonAction => "3D · ACTION",
        StarterTemplate::Platformer2D => "2D · PLATFORMER",
        StarterTemplate::TopDownRpg => "3D · RPG",
    }
}
