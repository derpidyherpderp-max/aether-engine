//! Root Aether Studio UI layout combining menu bar, PIE toolbar, and `egui_dock` workspace.

use egui::{CentralPanel, Margin, Panel, Stroke, Ui, WidgetText};
use egui_dock::{DockArea, TabViewer};

use crate::ai_panel;
use crate::audio_mixer_panel;
use crate::blueprint_panel;
use crate::console_panel;
use crate::content_panel;
use crate::dock::EditorTab;
use crate::export_panel;
use crate::extensions_panel;
use crate::fx_panel;
use crate::guide_window;
use crate::input_panel;
use crate::inspector_panel;
use crate::net_panel;
use crate::outliner_panel;
use crate::plugins_panel;
use crate::profiler_panel;
use crate::script_panel;
use crate::sequencer_panel;
use crate::shader_graph_panel;
use crate::state::EditorApp;
use crate::terrain_panel;
use crate::theme;
use crate::tilemap_panel;
use crate::toolbar;
use crate::ui_panel;
use crate::viewport_panel;

struct EditorTabViewer<'a> {
    app: &'a mut EditorApp,
}

impl TabViewer for EditorTabViewer<'_> {
    type Tab = EditorTab;

    fn id(&mut self, tab: &mut Self::Tab) -> egui::Id {
        egui::Id::unique(("aether_tab", *tab))
    }

    fn title(&mut self, tab: &mut Self::Tab) -> WidgetText {
        tab.title().into()
    }

    fn ui(&mut self, ui: &mut Ui, tab: &mut Self::Tab) {
        match *tab {
            EditorTab::Viewport => viewport_panel::show(self.app, ui),
            EditorTab::Outliner => outliner_panel::show(self.app, ui),
            EditorTab::Inspector => inspector_panel::show(self.app, ui),
            EditorTab::ShaderGraph => shader_graph_panel::show(self.app, ui),
            EditorTab::AetherFx => fx_panel::show(self.app, ui),
            EditorTab::Terrain => terrain_panel::show(self.app, ui),
            EditorTab::BehaviorTree => ai_panel::show(self.app, ui),
            EditorTab::UiDesigner => ui_panel::show(self.app, ui),
            EditorTab::InputMap => input_panel::show(self.app, ui),
            EditorTab::Blueprint => blueprint_panel::show(self.app, ui),
            EditorTab::Script => script_panel::show(self.app, ui),
            EditorTab::Sequencer => sequencer_panel::show(self.app, ui),
            EditorTab::Tilemap => tilemap_panel::show(self.app, ui),
            EditorTab::AudioMixer => audio_mixer_panel::show(self.app, ui),
            EditorTab::ContentBrowser => content_panel::show(self.app, ui),
            EditorTab::Console => console_panel::show(self.app, ui),
            EditorTab::Profiler => profiler_panel::show(self.app, ui),
            EditorTab::Export => export_panel::show(self.app, ui),
            EditorTab::Plugins => plugins_panel::show(self.app, ui),
            EditorTab::Multiplayer => net_panel::show(self.app, ui),
            EditorTab::Extensions => extensions_panel::show(self.app, ui),
        }
    }

    fn is_closeable(&self, tab: &Self::Tab) -> bool {
        !matches!(tab, EditorTab::Viewport)
    }

    fn scroll_bars(&self, tab: &Self::Tab) -> [bool; 2] {
        match tab {
            EditorTab::Viewport
            | EditorTab::ShaderGraph
            | EditorTab::AetherFx
            | EditorTab::Terrain
            | EditorTab::BehaviorTree
            | EditorTab::UiDesigner
            | EditorTab::InputMap
            | EditorTab::Blueprint
            | EditorTab::Script
            | EditorTab::Sequencer
            | EditorTab::Tilemap
            | EditorTab::AudioMixer
            | EditorTab::ContentBrowser
            | EditorTab::Console
            | EditorTab::Outliner
            | EditorTab::Inspector
            | EditorTab::Profiler
            | EditorTab::Export
            | EditorTab::Plugins
            | EditorTab::Multiplayer
            | EditorTab::Extensions => [false, false],
        }
    }
}

/// Renders one complete frame of the Aether Studio UI into `ui`.
pub fn draw_editor_ui(app: &mut EditorApp, ui: &mut Ui) {
    let ctx = ui.ctx().clone();
    app.handle_shortcuts(&ctx);

    let bar_frame = egui::Frame::NONE
        .fill(theme::BG_BASE)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .inner_margin(Margin::symmetric(8, 3));

    Panel::top("aether_menu_bar")
        .frame(bar_frame)
        .show(ui, |ui| {
            toolbar::show_menu_bar(app, ui);
        });

    let toolbar_frame = egui::Frame::NONE
        .fill(theme::BG_PANEL)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .inner_margin(Margin::symmetric(8, 4));

    Panel::top("aether_transport_toolbar")
        .frame(toolbar_frame)
        .show(ui, |ui| {
            toolbar::show_transport_toolbar(app, ui);
        });

    let dock_frame = egui::Frame::NONE
        .fill(theme::BG_BASE)
        .inner_margin(Margin::ZERO);

    CentralPanel::default()
        .frame(dock_frame)
        .show(ui, |ui| {
            let mut dock_state = std::mem::replace(
                &mut app.dock_state,
                egui_dock::DockState::new(Vec::new()),
            );
            let style = theme::dock_style(ui.style().as_ref());
            let mut viewer = EditorTabViewer { app };
            DockArea::new(&mut dock_state)
                .id(egui::Id::unique("aether_studio_dock"))
                .style(style)
                .show_add_buttons(false)
                .show_close_buttons(false)
                .show_leaf_close_all_buttons(false)
                .show_leaf_collapse_buttons(false)
                .show_inside(ui, &mut viewer);
            app.dock_state = dock_state;
        });

    guide_window::show(app, &ctx);
}
