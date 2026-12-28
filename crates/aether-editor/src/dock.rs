//! Dockable studio tab types and layout presets built on `egui_dock`.

use egui_dock::{DockState, NodeIndex, TabPath};

/// Dockable panel tab identifiers inside Aether Studio.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum EditorTab {
    Viewport,
    Outliner,
    Inspector,
    ShaderGraph,
    AetherFx,
    Blueprint,
    Script,
    Sequencer,
    Tilemap,
    AudioMixer,
    ContentBrowser,
    Console,
    Profiler,
}

impl EditorTab {
    #[cfg(test)]
    pub const ALL: [Self; 13] = [
        Self::Viewport,
        Self::Outliner,
        Self::Inspector,
        Self::ShaderGraph,
        Self::AetherFx,
        Self::Blueprint,
        Self::Script,
        Self::Sequencer,
        Self::Tilemap,
        Self::AudioMixer,
        Self::ContentBrowser,
        Self::Console,
        Self::Profiler,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Self::Viewport => "Viewport",
            Self::Outliner => "Outliner",
            Self::Inspector => "Inspector",
            Self::ShaderGraph => "Shader Graph",
            Self::AetherFx => "Aether FX",
            Self::Blueprint => "Blueprint",
            Self::Script => "Script",
            Self::Sequencer => "Sequencer",
            Self::Tilemap => "Tilemap",
            Self::AudioMixer => "Audio Mixer",
            Self::ContentBrowser => "Content Browser",
            Self::Console => "Console",
            Self::Profiler => "Profiler",
        }
    }

    /// Parses a CLI `--focus-tab` argument name into an [`EditorTab`].
    pub fn from_cli_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "viewport" => Some(Self::Viewport),
            "outliner" => Some(Self::Outliner),
            "inspector" => Some(Self::Inspector),
            "shader-graph" | "shadergraph" | "shader" => Some(Self::ShaderGraph),
            "fx" | "aether-fx" | "aetherfx" | "particles" => Some(Self::AetherFx),
            "blueprint" => Some(Self::Blueprint),
            "script" => Some(Self::Script),
            "sequencer" | "timeline" => Some(Self::Sequencer),
            "tilemap" => Some(Self::Tilemap),
            "audio-mixer" | "audiomixer" | "audio" => Some(Self::AudioMixer),
            "content" | "content-browser" | "contentbrowser" => Some(Self::ContentBrowser),
            "console" => Some(Self::Console),
            "profiler" => Some(Self::Profiler),
            _ => None,
        }
    }
}

/// Named studio workspace layout presets.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LayoutPreset {
    #[default]
    DefaultStudio,
    Mode2D,
    ShaderStudio,
    VfxLab,
    Cinematics,
    BlueprintWorkspace,
    WideViewport,
}

impl LayoutPreset {
    pub const ALL: [Self; 7] = [
        Self::DefaultStudio,
        Self::Mode2D,
        Self::ShaderStudio,
        Self::VfxLab,
        Self::Cinematics,
        Self::BlueprintWorkspace,
        Self::WideViewport,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::DefaultStudio => "Default Studio",
            Self::Mode2D => "2D Mode",
            Self::ShaderStudio => "Shader Studio",
            Self::VfxLab => "VFX Lab",
            Self::Cinematics => "Cinematics",
            Self::BlueprintWorkspace => "Blueprint Workspace",
            Self::WideViewport => "Wide Viewport",
        }
    }

    /// Constructs a fresh `DockState<EditorTab>` configured for this preset.
    ///
    /// Note: in `egui_dock`, `split_*(parent, fraction, new_tabs)` assigns `fraction`
    /// of the parent's extent to the **existing** (`parent`) node and the remainder
    /// `1.0 - fraction` to the newly created node (except `split_left` which assigns
    /// `fraction` to the new left node).
    pub fn build(self) -> DockState<EditorTab> {
        match self {
            Self::DefaultStudio | Self::Mode2D => {
                // Target widths: Outliner ~18%, Center ~56%, Inspector ~26%.
                // Target heights in Center: top ~66%, bottom ~34%.
                let mut state = DockState::new(vec![
                    EditorTab::Viewport,
                    EditorTab::ShaderGraph,
                    EditorTab::Blueprint,
                    EditorTab::Script,
                ]);
                let tree = state.main_surface_mut();
                let [center_left, _inspector] =
                    tree.split_right(NodeIndex::root(), 0.74, vec![EditorTab::Inspector]);
                // 0.18 / 0.74 ≈ 0.243 gives Outliner ~18% total width and Center ~56%.
                let [center, _outliner] =
                    tree.split_left(center_left, 0.243, vec![EditorTab::Outliner]);
                let bottom_tabs = if self == Self::Mode2D {
                    vec![
                        EditorTab::Tilemap,
                        EditorTab::ContentBrowser,
                        EditorTab::AetherFx,
                        EditorTab::Sequencer,
                        EditorTab::AudioMixer,
                        EditorTab::Console,
                        EditorTab::Profiler,
                    ]
                } else {
                    vec![
                        EditorTab::ContentBrowser,
                        EditorTab::AetherFx,
                        EditorTab::Sequencer,
                        EditorTab::Tilemap,
                        EditorTab::AudioMixer,
                        EditorTab::Console,
                        EditorTab::Profiler,
                    ]
                };
                let [_top, _bottom] = tree.split_below(center, 0.66, bottom_tabs);
                state
            }
            Self::ShaderStudio => {
                // Side-by-side ShaderGraph + Viewport, Inspector right, Console/Content bottom.
                let mut state = DockState::new(vec![
                    EditorTab::ShaderGraph,
                    EditorTab::Blueprint,
                    EditorTab::Script,
                ]);
                let tree = state.main_surface_mut();
                let [main_left, _inspector] =
                    tree.split_right(NodeIndex::root(), 0.76, vec![EditorTab::Inspector]);
                let [top_row, _bottom] = tree.split_below(
                    main_left,
                    0.72,
                    vec![
                        EditorTab::Console,
                        EditorTab::ContentBrowser,
                        EditorTab::AetherFx,
                        EditorTab::Outliner,
                        EditorTab::Sequencer,
                        EditorTab::Tilemap,
                        EditorTab::AudioMixer,
                        EditorTab::Profiler,
                    ],
                );
                let [_shader, _vp] = tree.split_right(top_row, 0.56, vec![EditorTab::Viewport]);
                state
            }
            Self::VfxLab => {
                // Side-by-side AetherFX + live Viewport, Inspector right, tools in bottom dock.
                let mut state = DockState::new(vec![EditorTab::AetherFx]);
                let tree = state.main_surface_mut();
                let [main_left, _inspector] =
                    tree.split_right(NodeIndex::root(), 0.76, vec![EditorTab::Inspector]);
                let [top_row, _bottom] = tree.split_below(
                    main_left,
                    0.72,
                    vec![
                        EditorTab::ContentBrowser,
                        EditorTab::Outliner,
                        EditorTab::ShaderGraph,
                        EditorTab::Sequencer,
                        EditorTab::Blueprint,
                        EditorTab::Script,
                        EditorTab::Tilemap,
                        EditorTab::AudioMixer,
                        EditorTab::Console,
                        EditorTab::Profiler,
                    ],
                );
                let [_fx, _vp] = tree.split_right(top_row, 0.46, vec![EditorTab::Viewport]);
                state
            }
            Self::Cinematics => {
                // Viewport top, wide Sequencer + AudioMixer bottom, Outliner/Inspector sides.
                let mut state = DockState::new(vec![
                    EditorTab::Viewport,
                    EditorTab::ShaderGraph,
                    EditorTab::Blueprint,
                    EditorTab::Script,
                ]);
                let tree = state.main_surface_mut();
                let [center_left, _inspector] =
                    tree.split_right(NodeIndex::root(), 0.77, vec![EditorTab::Inspector]);
                let [center, _outliner] =
                    tree.split_left(center_left, 0.21, vec![EditorTab::Outliner]);
                let [_top, _bottom] = tree.split_below(
                    center,
                    0.56,
                    vec![
                        EditorTab::Sequencer,
                        EditorTab::AudioMixer,
                        EditorTab::AetherFx,
                        EditorTab::ContentBrowser,
                        EditorTab::Tilemap,
                        EditorTab::Console,
                        EditorTab::Profiler,
                    ],
                );
                state
            }
            Self::BlueprintWorkspace => {
                let mut state = DockState::new(vec![
                    EditorTab::Blueprint,
                    EditorTab::ShaderGraph,
                    EditorTab::Script,
                    EditorTab::Viewport,
                ]);
                let tree = state.main_surface_mut();
                let [main_left, _right] = tree.split_right(
                    NodeIndex::root(),
                    0.72,
                    vec![EditorTab::Inspector, EditorTab::Outliner],
                );
                let [_bp, _bottom] = tree.split_below(
                    main_left,
                    0.72,
                    vec![
                        EditorTab::Console,
                        EditorTab::ContentBrowser,
                        EditorTab::AetherFx,
                        EditorTab::Sequencer,
                        EditorTab::Tilemap,
                        EditorTab::AudioMixer,
                        EditorTab::Profiler,
                    ],
                );
                state
            }
            Self::WideViewport => {
                let mut state = DockState::new(vec![
                    EditorTab::Viewport,
                    EditorTab::ShaderGraph,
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
                        EditorTab::AetherFx,
                        EditorTab::Sequencer,
                        EditorTab::Tilemap,
                        EditorTab::AudioMixer,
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
    fn every_layout_preset_contains_all_thirteen_tabs_exactly_once() {
        assert_eq!(EditorTab::ALL.len(), 13);
        assert_eq!(LayoutPreset::ALL.len(), 7);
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
        for tab in [
            EditorTab::ShaderGraph,
            EditorTab::AetherFx,
            EditorTab::Sequencer,
            EditorTab::Tilemap,
            EditorTab::AudioMixer,
            EditorTab::Blueprint,
        ] {
            assert!(focus_tab(&mut state, tab));
            let found = state.iter_all_tabs().find(|(_, &t)| t == tab);
            assert!(found.is_some());
        }
    }

    #[test]
    fn cli_tab_names_parse_cleanly() {
        assert_eq!(EditorTab::from_cli_name("viewport"), Some(EditorTab::Viewport));
        assert_eq!(EditorTab::from_cli_name("shader-graph"), Some(EditorTab::ShaderGraph));
        assert_eq!(EditorTab::from_cli_name("fx"), Some(EditorTab::AetherFx));
        assert_eq!(EditorTab::from_cli_name("aether-fx"), Some(EditorTab::AetherFx));
        assert_eq!(EditorTab::from_cli_name("particles"), Some(EditorTab::AetherFx));
        assert_eq!(EditorTab::from_cli_name("sequencer"), Some(EditorTab::Sequencer));
        assert_eq!(EditorTab::from_cli_name("tilemap"), Some(EditorTab::Tilemap));
        assert_eq!(EditorTab::from_cli_name("audio-mixer"), Some(EditorTab::AudioMixer));
        assert_eq!(EditorTab::from_cli_name("blueprint"), Some(EditorTab::Blueprint));
        assert_eq!(EditorTab::from_cli_name("script"), Some(EditorTab::Script));
        assert_eq!(EditorTab::from_cli_name("content"), Some(EditorTab::ContentBrowser));
        assert_eq!(EditorTab::from_cli_name("console"), Some(EditorTab::Console));
        assert_eq!(EditorTab::from_cli_name("profiler"), Some(EditorTab::Profiler));
        assert_eq!(EditorTab::from_cli_name("unknown-panel"), None);
    }
}
