use crate::render::Overlay;
use winit::keyboard::KeyCode;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Action {
    Exit,
    Pause,
    Warp(u32),
    Follow,
    Speed(f32),
    Show(Overlay),
}

pub(super) fn action(physical: Option<KeyCode>, character: &str, shift: bool) -> Option<Action> {
    let action = match physical {
        Some(KeyCode::Escape) => Action::Exit,
        Some(KeyCode::Space) => Action::Pause,
        Some(KeyCode::KeyP) => Action::Warp(if shift { 1000 } else { 100 }),
        Some(KeyCode::KeyF) => Action::Follow,
        Some(KeyCode::NumpadAdd) => Action::Speed(2.0),
        Some(KeyCode::NumpadSubtract) => Action::Speed(0.5),
        Some(KeyCode::F1) => Action::Show(Overlay::Velocity),
        Some(KeyCode::F2) => Action::Show(Overlay::Spin),
        Some(KeyCode::F3) => Action::Show(Overlay::Magnetic),
        _ => match character {
            "+" => Action::Speed(2.0),
            "-" => Action::Speed(0.5),
            _ => return None,
        },
    };
    Some(action)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn space_pauses_and_shift_p_increases_the_warp() {
        assert_eq!(action(Some(KeyCode::Space), " ", true), Some(Action::Pause));
        assert_eq!(action(Some(KeyCode::KeyP), "p", false), Some(Action::Warp(100)));
        assert_eq!(action(Some(KeyCode::KeyP), "P", true), Some(Action::Warp(1000)));
    }

    #[test]
    fn logical_plus_and_numpad_plus_share_the_speed_action() {
        assert_eq!(action(Some(KeyCode::Equal), "+", true), action(Some(KeyCode::NumpadAdd), "", false));
        assert_eq!(action(Some(KeyCode::Equal), "=", false), None);
    }
}
