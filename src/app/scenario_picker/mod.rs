mod form;
mod view;

use crate::scenario::{Kind, Scenario};
use minifb::{CursorStyle, Key, KeyRepeat, MouseButton, MouseMode, Window, WindowOptions};

use super::launch::Overrides;
use form::{Form, Tab};
use view::{Action, Screen, HEIGHT, WIDTH};

pub(super) struct Selection {
    pub scenario: &'static Scenario,
    pub values: Vec<f64>,
    pub overrides: Overrides,
    pub antipode: Option<f64>,
}

pub(super) fn choose(values: Vec<f64>, overrides: Overrides, antipode: Option<f64>) -> Result<Option<Selection>, minifb::Error> {
    let mut window = Window::new("Galaxy • Scenario setup", WIDTH, HEIGHT, WindowOptions::default())?;
    window.set_target_fps(60);
    let mut form = Form::new(values, overrides, antipode);
    let mut screen = Screen::new();
    let mut mouse_was_down = false;
    let mut dirty = true;

    while window.is_open() && !window.is_key_pressed(Key::Escape, KeyRepeat::No) {
        let pressed = window.get_keys_pressed(KeyRepeat::Yes);
        let shift = window.is_key_down(Key::LeftShift) || window.is_key_down(Key::RightShift);
        let ctrl = window.is_key_down(Key::LeftCtrl) || window.is_key_down(Key::RightCtrl);
        let mut start = window.is_key_pressed(Key::Enter, KeyRepeat::No)
            || window.is_key_pressed(Key::NumPadEnter, KeyRepeat::No);
        for key in pressed {
            dirty = true;
            form.status = None;
            match key {
                Key::Key1 if ctrl => form.set_tab(Tab::Scenario),
                Key::Key2 if ctrl => form.set_tab(Tab::Shared),
                Key::Key3 if ctrl => form.set_tab(Tab::Shortcuts),
                Key::Space if form.tab == Tab::Shared => form.toggle_closed(),
                Key::Tab => form.tab_focus(shift),
                Key::PageUp => form.turn_page(-1),
                Key::PageDown => form.turn_page(1),
                Key::Up | Key::Down if form.focus.is_none() => {
                    form.select_adjacent(if key == Key::Up { -1 } else { 1 });
                }
                _ => form.edit(key, ctrl),
            }
        }

        let mouse_down = window.get_mouse_down(MouseButton::Left);
        if let Some((x, y)) = window.get_mouse_pos(MouseMode::Discard) {
            let text_field = match screen.action(&form, x as usize, y as usize) {
                Some(Action::Focus(index, _)) => !matches!(form.field(index).spec.kind, Kind::Choice(_)),
                _ => false,
            };
            window.set_cursor_style(if text_field { CursorStyle::Ibeam } else { CursorStyle::Arrow });
            if mouse_down && !mouse_was_down {
                dirty = true;
                form.status = None;
                match screen.action(&form, x as usize, y as usize) {
                    Some(Action::Scenario(index)) => form.select(index),
                    Some(Action::Tab(tab)) => form.set_tab(tab),
                    Some(Action::Focus(index, cursor)) => form.focus_at(index, cursor),
                    Some(Action::Save) => form.save(),
                    Some(Action::Load) => form.load(),
                    Some(Action::Step(index, direction)) => form.step(index, direction),
                    Some(Action::Page(direction)) => form.turn_page(direction),
                    Some(Action::Reset) => form.reset(),
                    Some(Action::ToggleClosed) => form.toggle_closed(),
                    Some(Action::ToggleThermalSettling) => form.toggle_thermal_settling(),
                    Some(Action::Start) => start = true,
                    None => form.focus = None,
                }
            }
        }
        mouse_was_down = mouse_down;

        if start {
            if let Some(selection) = form.selection() {
                return Ok(Some(selection));
            }
            form.reveal_error();
            dirty = true;
        }
        if dirty {
            screen.draw(&form);
            dirty = false;
        }
        window.update_with_buffer(&screen.pixels, WIDTH, HEIGHT)?;
    }
    Ok(None)
}
