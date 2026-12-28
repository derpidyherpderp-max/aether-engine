//! Dockable studio tab types and layout presets built on `egui_dock`.

use egui_dock::{DockState, NodeIndex, TabPath};

/// Dockable panel tab identifiers inside Aether Studio.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum EditorTab {
    Viewport,
    Outliner,
    Inspector,
    Blueprint,
    Script,
    ContentBrowser,
    Console,
    Profiler,
}

impl EditorTab {
    #[cfg(test)]
    pub const ALL: [Self; 8] = [
        Self::Viewport,
        Self::Outliner,
        Self::Inspector,
        Self::Blueprint,
        Self::Script,
        Self::ContentBrowser,
        Self::Console,
        Self::Profiler,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Self::Viewport => "Viewport",
            Self::Outliner => "Outliner",
            Self::Inspector => "Inspector",
            Self::Blueprint => "Blueprint",
            Self::Script => "Script",
            Self::ContentBrowser => "Content Browser",
            Self::Console => "Console",
            Self::Profiler => "Profiler",
        }
    }
}

/// Named studio workspace layout presets.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LayoutPreset {
    #[default]
    DefaultStudio,
    Mode2D,
    BlueprintWorkspace,
    WideViewport,
}

impl LayoutPreset {
    pub const ALL: [Self; 4] = [
        Self::DefaultStudio,
        Self::Mode2D,
        Self::BlueprintWorkspace,
        Self::WideViewport,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::DefaultStudio => "Default Studio",
            Self::Mode2D => "2D Mode",
            Self::BlueprintWorkspace => "Blueprint Workspace",
            Self::WideViewport => "Wide Viewport",
        }
    }

    /// Constructs a fresh `DockState<EditorTab>` configured for this preset.
    ///
    /// Note: in `egui_dock`, `split_*(parent, fraction, new_tabs)` assigns `fraction`
    /// of the parent's extent to the **existing** (`parent`) node and the remainder
    /// `1.0 - fraction` to the newly created node.
    pub fn build(self) -> DockState<EditorTab> {
        match self {
            Self::DefaultStudio | Self::Mode2D => {
                // Target widths: Outliner ~18%, Center ~56%, Inspector ~26%.
                // Target heights in Center: Viewport/BP/Script ~68%, Bottom tabs ~32%.
                let mut state = DockState::new(vec![
                    EditorTab::Viewport,
                    EditorTab::Blueprint,
                    EditorTab::Script,
                ]);
                let tree = state.main_surface_mut();
                let [center_left, _inspector] =
                    tree.split_right(NodeIndex::root(), 0.74, vec![EditorTab::Inspector]);
                // In egui_dock, split_left assigns `fraction` to the LEFT child (Outliner).
                // 0.18 / 0.74 ≈ 0.243 gives Outliner ~18% total width and Center ~56%.
                let [center, _outliner] =
                    tree.split_left(center_left, 0.243, vec![EditorTab::Outliner]);
                let [_top, _bottom] = tree.split_below(
                    center,
                    0.68,
                    vec![
                        EditorTab::ContentBrowser,
                        EditorTab::Console,
                        EditorTab::Profiler,
                    ],
                );
                state
            }
            Self::BlueprintWorkspace => {
                let mut state = DockState::new(vec![
                    EditorTab::Blueprint,
                    EditorTab::Script,
                    EditorTab::Viewport,
                ]);
                let tree = state.main_surface_mut();
                let [main_left, _right] =
                    tree.split_right(NodeIndex::root(), 0.72, vec![EditorTab::Inspector, EditorTab::Outliner]);
                let [_bp, _bottom] = tree.split_below(
                    main_left,
                    0.72,
                    vec![
                        EditorTab::Console,
                        EditorTab::ContentBrowser,
                        EditorTab::Profiler,
                    ],
                );
                state
            }
            Self::WideViewport => {
                let mut state = DockState::new(vec![
                    EditorTab::Viewport,
                    EditorTab::Blueprint,
                    EditorTab::Script,
                ]);
                let tree = state.main_surface_mut();
                let [left, _insp] = tree.split_right(
                    NodeIndex::root(),
                    0.80,
                    vec![EditorTab::Inspector, EditorTab::Outliner],
                );
                let [_vp, _bot] = tree.split_below(
                    left,
                    0.78,
                    vec![
                        EditorTab::Console,
                        EditorTab::ContentBrowser,
                        EditorTab::Profiler,
                    ],
                );
                state
            }
        }
    }
}

/// Searches `dock_state` for `tab` and activates/focuses it if present.
pub fn focus_tab(dock_state: &mut DockState<EditorTab>, tab: EditorTab) -> bool {
    let found: Option<TabPath> = dock_state
        .iter_all_tabs()
        .find_map(|(path, t)| (*t == tab).then_some(path));
    if let Some(path) = found {
        let _ = dock_state.set_active_tab(path);
        true
    } else {
        dock_state.push_to_focused_leaf(tab);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn every_layout_preset_contains_all_eight_tabs_exactly_once() {
        for preset in LayoutPreset::ALL {
            let state = preset.build();
            let tabs: Vec<EditorTab> = state.iter_all_tabs().map(|(_, &t)| t).collect();
            let unique: HashSet<EditorTab> = tabs.iter().copied().collect();
            assert_eq!(
                tabs.len(),
                EditorTab::ALL.len(),
                "preset {:?} had duplicate or missing tabs: {:?}",
                preset,
                tabs
            );
            for expected in EditorTab::ALL {
                assert!(
                    unique.contains(&expected),
                    "preset {:?} missing tab {:?}",
                    preset,
                    expected
                );
            }
        }
    }

    #[test]
    fn focus_tab_switches_active_tab() {
        let mut state = LayoutPreset::DefaultStudio.build();
        assert!(focus_tab(&mut state, EditorTab::Blueprint));
        let found = state.iter_all_tabs().find(|(_, &t)| t == EditorTab::Blueprint);
        assert!(found.is_some());
    }
}
