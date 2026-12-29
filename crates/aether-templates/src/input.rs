//! Tailored, conflict-free [`InputMap`] builders for each starter template.

use aether_core::{
    ActionKind, AxisDir, GamepadAxis, GamepadButton, InputActionDef, InputBinding, InputMap,
    KeyCode, MouseButton,
};

use crate::StarterTemplate;

fn left_stick_2d() -> InputBinding {
    InputBinding::Composite2D {
        up: Box::new(InputBinding::GamepadAxis {
            gamepad: 0,
            axis: GamepadAxis::LeftY,
            direction: AxisDir::Positive,
            deadzone: 0.15,
        }),
        down: Box::new(InputBinding::GamepadAxis {
            gamepad: 0,
            axis: GamepadAxis::LeftY,
            direction: AxisDir::Negative,
            deadzone: 0.15,
        }),
        left: Box::new(InputBinding::GamepadAxis {
            gamepad: 0,
            axis: GamepadAxis::LeftX,
            direction: AxisDir::Negative,
            deadzone: 0.15,
        }),
        right: Box::new(InputBinding::GamepadAxis {
            gamepad: 0,
            axis: GamepadAxis::LeftX,
            direction: AxisDir::Positive,
            deadzone: 0.15,
        }),
    }
}

fn right_stick_2d() -> InputBinding {
    InputBinding::Composite2D {
        up: Box::new(InputBinding::GamepadAxis {
            gamepad: 0,
            axis: GamepadAxis::RightY,
            direction: AxisDir::Positive,
            deadzone: 0.15,
        }),
        down: Box::new(InputBinding::GamepadAxis {
            gamepad: 0,
            axis: GamepadAxis::RightY,
            direction: AxisDir::Negative,
            deadzone: 0.15,
        }),
        left: Box::new(InputBinding::GamepadAxis {
            gamepad: 0,
            axis: GamepadAxis::RightX,
            direction: AxisDir::Negative,
            deadzone: 0.15,
        }),
        right: Box::new(InputBinding::GamepadAxis {
            gamepad: 0,
            axis: GamepadAxis::RightX,
            direction: AxisDir::Positive,
            deadzone: 0.15,
        }),
    }
}

fn wasd_and_arrows_move() -> InputActionDef {
    InputActionDef {
        name: "Move".to_string(),
        kind: ActionKind::Axis2D,
        bindings: vec![
            InputBinding::Composite2D {
                up: Box::new(InputBinding::Key(KeyCode::W)),
                down: Box::new(InputBinding::Key(KeyCode::S)),
                left: Box::new(InputBinding::Key(KeyCode::A)),
                right: Box::new(InputBinding::Key(KeyCode::D)),
            },
            InputBinding::Composite2D {
                up: Box::new(InputBinding::Key(KeyCode::Up)),
                down: Box::new(InputBinding::Key(KeyCode::Down)),
                left: Box::new(InputBinding::Key(KeyCode::Left)),
                right: Box::new(InputBinding::Key(KeyCode::Right)),
            },
            left_stick_2d(),
        ],
    }
}

fn key_and_pad(name: &str, key: KeyCode, button: GamepadButton) -> InputActionDef {
    InputActionDef {
        name: name.to_string(),
        kind: ActionKind::Digital,
        bindings: vec![
            InputBinding::Key(key),
            InputBinding::GamepadButton { gamepad: 0, button },
        ],
    }
}

/// Builds a genre-tailored, zero-conflict [`InputMap`] for `template`.
pub fn build_template_input_map(template: StarterTemplate) -> InputMap {
    match template {
        StarterTemplate::FpsArena => InputMap {
            name: "FPS Arena Controls".to_string(),
            actions: vec![
                wasd_and_arrows_move(),
                InputActionDef {
                    name: "Look".to_string(),
                    kind: ActionKind::Axis2D,
                    bindings: vec![right_stick_2d()],
                },
                InputActionDef {
                    name: "Fire".to_string(),
                    kind: ActionKind::Digital,
                    bindings: vec![
                        InputBinding::Mouse(MouseButton::Left),
                        InputBinding::GamepadAxis {
                            gamepad: 0,
                            axis: GamepadAxis::RightTrigger,
                            direction: AxisDir::Positive,
                            deadzone: 0.25,
                        },
                    ],
                },
                InputActionDef {
                    name: "Aim".to_string(),
                    kind: ActionKind::Digital,
                    bindings: vec![
                        InputBinding::Mouse(MouseButton::Right),
                        InputBinding::GamepadAxis {
                            gamepad: 0,
                            axis: GamepadAxis::LeftTrigger,
                            direction: AxisDir::Positive,
                            deadzone: 0.25,
                        },
                    ],
                },
                key_and_pad("Reload", KeyCode::R, GamepadButton::West),
                key_and_pad("Jump", KeyCode::Space, GamepadButton::South),
                key_and_pad("Crouch", KeyCode::LCtrl, GamepadButton::East),
            ],
        },
        StarterTemplate::ThirdPersonAction => InputMap {
            name: "Third-Person Action Controls".to_string(),
            actions: vec![
                wasd_and_arrows_move(),
                InputActionDef {
                    name: "Attack".to_string(),
                    kind: ActionKind::Digital,
                    bindings: vec![
                        InputBinding::Mouse(MouseButton::Left),
                        InputBinding::GamepadButton {
                            gamepad: 0,
                            button: GamepadButton::West,
                        },
                    ],
                },
                key_and_pad("Dodge", KeyCode::LShift, GamepadButton::East),
                InputActionDef {
                    name: "LockOn".to_string(),
                    kind: ActionKind::Digital,
                    bindings: vec![
                        InputBinding::Mouse(MouseButton::Middle),
                        InputBinding::Key(KeyCode::Tab),
                        InputBinding::GamepadButton {
                            gamepad: 0,
                            button: GamepadButton::RightThumb,
                        },
                    ],
                },
                key_and_pad("Jump", KeyCode::Space, GamepadButton::South),
            ],
        },
        StarterTemplate::Platformer2D => InputMap {
            name: "2D Platformer Controls".to_string(),
            actions: vec![
                InputActionDef {
                    name: "Move".to_string(),
                    kind: ActionKind::Axis1D,
                    bindings: vec![
                        InputBinding::Composite1D {
                            negative: Box::new(InputBinding::Key(KeyCode::A)),
                            positive: Box::new(InputBinding::Key(KeyCode::D)),
                        },
                        InputBinding::Composite1D {
                            negative: Box::new(InputBinding::Key(KeyCode::Left)),
                            positive: Box::new(InputBinding::Key(KeyCode::Right)),
                        },
                        InputBinding::Composite1D {
                            negative: Box::new(InputBinding::GamepadAxis {
                                gamepad: 0,
                                axis: GamepadAxis::LeftX,
                                direction: AxisDir::Negative,
                                deadzone: 0.15,
                            }),
                            positive: Box::new(InputBinding::GamepadAxis {
                                gamepad: 0,
                                axis: GamepadAxis::LeftX,
                                direction: AxisDir::Positive,
                                deadzone: 0.15,
                            }),
                        },
                    ],
                },
                InputActionDef {
                    name: "Jump".to_string(),
                    kind: ActionKind::Digital,
                    bindings: vec![
                        InputBinding::Key(KeyCode::Space),
                        InputBinding::Key(KeyCode::W),
                        InputBinding::Key(KeyCode::Up),
                        InputBinding::GamepadButton {
                            gamepad: 0,
                            button: GamepadButton::South,
                        },
                    ],
                },
                key_and_pad("Dash", KeyCode::LShift, GamepadButton::East),
                key_and_pad("Interact", KeyCode::E, GamepadButton::West),
            ],
        },
        StarterTemplate::TopDownRpg => InputMap {
            name: "Top-Down RPG Controls".to_string(),
            actions: vec![
                wasd_and_arrows_move(),
                key_and_pad("Interact", KeyCode::E, GamepadButton::South),
                InputActionDef {
                    name: "CastSpell".to_string(),
                    kind: ActionKind::Digital,
                    bindings: vec![
                        InputBinding::Mouse(MouseButton::Left),
                        InputBinding::Key(KeyCode::Q),
                        InputBinding::GamepadButton {
                            gamepad: 0,
                            button: GamepadButton::West,
                        },
                    ],
                },
                key_and_pad("Inventory", KeyCode::I, GamepadButton::North),
                key_and_pad("Map", KeyCode::M, GamepadButton::Back),
            ],
        },
    }
}
