use super::launch::valid_star_lifetime;
use crate::scenario::{Scenario, AVAILABLE, DEFAULT};
use crate::simulation::DEFAULT_STAR_LIFETIME;
use ab_glyph::{point, Font, FontRef, ScaleFont};
use minifb::{Key, KeyRepeat, MouseButton, MouseMode, Window, WindowOptions};

const WIDTH: usize = 630;
const PADDING: usize = 16;
const ROW_HEIGHT: usize = 30;
const LIST_WIDTH: usize = 208;
const CONTROLS_LEFT: usize = PADDING + LIST_WIDTH + 24;
const CONTROL_ROW_HEIGHT: usize = 22;
const BUTTON_WIDTH: usize = 80;
const BUTTON_HEIGHT: usize = 32;
const LIST_BOTTOM: usize = PADDING + AVAILABLE.len() * ROW_HEIGHT;
const CONTROLS_BOTTOM: usize = PADDING + 29 + CONTROLS.len() * CONTROL_ROW_HEIGHT;
const LIFETIME_TOP: usize = LIST_BOTTOM + 32;
const LIFETIME_HEIGHT: usize = 30;
const FORM_BOTTOM: usize = LIFETIME_TOP + LIFETIME_HEIGHT + 22;
const MAX_LIFETIME_CHARS: usize = 16;
const BUTTON_TOP: usize = if FORM_BOTTOM > CONTROLS_BOTTOM {
    FORM_BOTTOM + PADDING
} else {
    CONTROLS_BOTTOM + PADDING
};
const BUTTON_LEFT: usize = WIDTH - PADDING - BUTTON_WIDTH;
const HEIGHT: usize = BUTTON_TOP + BUTTON_HEIGHT + PADDING;
const FONT: &[u8] = include_bytes!("../render/fonts/OpenSans-Semibold.ttf");

const CONTROLS: &[(&str, &str)] = &[
    ("Left mouse drag", "Rotate camera"),
    ("Mouse wheel", "Move camera in or out"),
    ("Arrow keys", "Pan camera sideways or vertically"),
    ("W / A / S / D", "Orbit up / left / down / right"),
    ("Q / E / Z / C", "Orbit diagonally"),
    ("F", "Toggle camera follow"),
    ("P", "Pause or resume"),
    ("+ / -", "Double or halve simulation speed"),
    ("Space", "Warp 100 physics steps"),
    ("Shift + Space", "Warp 1,000 physics steps"),
    ("F1", "Toggle velocity vectors"),
    ("F2", "Toggle spin vectors"),
    ("F3", "Toggle magnetic field lines"),
    ("Esc", "Exit"),
];

#[derive(Clone, PartialEq)]
struct LifetimeField {
    text: String,
    focused: bool,
    replace: bool,
}

impl LifetimeField {
    fn new(multiplier: f32) -> Self {
        let text = multiplier.to_string();
        let text = if text.len() <= MAX_LIFETIME_CHARS { text } else { format!("{multiplier:e}") };
        Self { text, focused: false, replace: false }
    }

    fn focus(&mut self) {
        self.focused = true;
        self.replace = true;
    }

    fn edit(&mut self, window: &Window) {
        if (window.is_key_down(Key::LeftCtrl) || window.is_key_down(Key::RightCtrl))
            && window.is_key_pressed(Key::A, KeyRepeat::No)
        {
            self.replace = true;
        }
        for key in window.get_keys_pressed(KeyRepeat::Yes) {
            if matches!(key, Key::Backspace | Key::Delete) {
                if self.replace {
                    self.text.clear();
                } else {
                    self.text.pop();
                }
                self.replace = false;
            } else if let Some(character) = numeric_character(key) {
                if self.replace {
                    self.text.clear();
                    self.replace = false;
                }
                if self.text.len() < MAX_LIFETIME_CHARS && (character != '.' || !self.text.contains('.')) {
                    self.text.push(character);
                }
            }
        }
    }

    fn seconds(&self) -> Option<f32> {
        let multiplier = self.text.parse::<f32>().ok()?;
        let seconds = DEFAULT_STAR_LIFETIME * multiplier;
        valid_star_lifetime(seconds).then_some(seconds)
    }
}

fn numeric_character(key: Key) -> Option<char> {
    let code = key as u8;
    for zero in [Key::Key0 as u8, Key::NumPad0 as u8] {
        if (zero..zero + 10).contains(&code) {
            return Some(char::from(b'0' + code - zero));
        }
    }
    matches!(key, Key::Period | Key::NumPadDot | Key::Comma).then_some('.')
}

pub(super) fn choose(
    star_lifetime: Option<f32>,
) -> Result<Option<(&'static Scenario, f32)>, minifb::Error> {
    let mut window = Window::new("Choose a scenario", WIDTH, HEIGHT, WindowOptions::default())?;
    window.set_target_fps(60);

    let font = FontRef::try_from_slice(FONT).expect("bundled Open Sans font");
    let mut pixels = vec![0; WIDTH * HEIGHT];
    let mut selected = AVAILABLE.iter().position(|scenario| scenario.id == DEFAULT.id)
        .expect("default scenario is in the catalog");
    let multiplier = star_lifetime.map_or(1.0, |seconds| seconds / DEFAULT_STAR_LIFETIME);
    let mut lifetime = LifetimeField::new(multiplier);
    let mut drawn = None;
    let mut mouse_was_down = false;

    while window.is_open() {
        if window.is_key_pressed(Key::Escape, KeyRepeat::No) {
            break;
        }
        if window.is_key_pressed(Key::Tab, KeyRepeat::No) {
            if lifetime.focused {
                lifetime.focused = false;
            } else {
                lifetime.focus();
            }
        }
        if lifetime.focused {
            lifetime.edit(&window);
        } else {
            if window.is_key_pressed(Key::Up, KeyRepeat::Yes) {
                selected = selected.saturating_sub(1);
            }
            if window.is_key_pressed(Key::Down, KeyRepeat::Yes) {
                selected = (selected + 1).min(AVAILABLE.len() - 1);
            }
        }
        let mut confirm = window.is_key_pressed(Key::Enter, KeyRepeat::No)
            || window.is_key_pressed(Key::NumPadEnter, KeyRepeat::No);

        let mouse_down = window.get_mouse_down(MouseButton::Left);
        if mouse_down && !mouse_was_down {
            if let Some((x, y)) = window.get_mouse_pos(MouseMode::Discard) {
                if (PADDING as f32..(PADDING + LIST_WIDTH) as f32).contains(&x)
                    && (PADDING as f32..LIST_BOTTOM as f32).contains(&y)
                {
                    selected = (y as usize - PADDING) / ROW_HEIGHT;
                    lifetime.focused = false;
                } else if (PADDING as f32..(PADDING + LIST_WIDTH) as f32).contains(&x)
                    && (LIFETIME_TOP as f32..(LIFETIME_TOP + LIFETIME_HEIGHT) as f32).contains(&y)
                {
                    lifetime.focus();
                } else if (BUTTON_LEFT as f32..(BUTTON_LEFT + BUTTON_WIDTH) as f32).contains(&x)
                    && (BUTTON_TOP as f32..(BUTTON_TOP + BUTTON_HEIGHT) as f32).contains(&y)
                {
                    confirm = true;
                }
            }
        }
        mouse_was_down = mouse_down;

        if confirm {
            if let Some(seconds) = lifetime.seconds() {
                return Ok(Some((AVAILABLE[selected], seconds)));
            }
            lifetime.focus();
        }
        if drawn.as_ref().is_none_or(|(index, field)| *index != selected || *field != lifetime) {
            draw(&mut pixels, &font, selected, &lifetime);
            drawn = Some((selected, lifetime.clone()));
        }
        window.update_with_buffer(&pixels, WIDTH, HEIGHT)?;
    }
    Ok(None)
}

fn draw(pixels: &mut [u32], font: &FontRef<'_>, selected: usize, lifetime: &LifetimeField) {
    pixels.fill(0x171c26);
    for (index, scenario) in AVAILABLE.iter().enumerate() {
        let top = PADDING + index * ROW_HEIGHT;
        let background = if index == selected { 0x294a75 } else { 0x222936 };
        fill_rect(pixels, PADDING, top, LIST_WIDTH, ROW_HEIGHT - 1, background);
        draw_text(pixels, font, PADDING + 12, top + 20, scenario.id);
    }
    draw_text(pixels, font, CONTROLS_LEFT, PADDING + 15, "Simulation controls");
    for (index, &(shortcut, action)) in CONTROLS.iter().enumerate() {
        let baseline = PADDING + 43 + index * CONTROL_ROW_HEIGHT;
        draw_text(pixels, font, CONTROLS_LEFT, baseline, shortcut);
        draw_text(pixels, font, CONTROLS_LEFT + 128, baseline, action);
    }

    let valid = lifetime.seconds().is_some();
    let border = if !valid { 0x974854 } else if lifetime.focused { 0x648fcb } else { 0x3c4659 };
    let field_color = if lifetime.focused && lifetime.replace { 0x294a75 } else { 0x222936 };
    draw_text(pixels, font, PADDING, LIFETIME_TOP - 8, "Star lifetime multiplier");
    fill_rect(pixels, PADDING, LIFETIME_TOP, LIST_WIDTH, LIFETIME_HEIGHT, border);
    fill_rect(pixels, PADDING + 1, LIFETIME_TOP + 1, LIST_WIDTH - 2, LIFETIME_HEIGHT - 2, field_color);
    draw_text(pixels, font, PADDING + 10, LIFETIME_TOP + 20, &lifetime.text);
    let hint = if valid { "Mass still sets the burn rate" } else { "Enter a positive multiplier" };
    draw_text(pixels, font, PADDING, FORM_BOTTOM - 4, hint);

    draw_text(pixels, font, PADDING, BUTTON_TOP + 21, "Up / Down to select    Tab to edit    Enter to open");
    let button_color = if valid { 0x315886 } else { 0x3c4659 };
    fill_rect(pixels, BUTTON_LEFT, BUTTON_TOP, BUTTON_WIDTH, BUTTON_HEIGHT, button_color);
    draw_text(pixels, font, BUTTON_LEFT + 30, BUTTON_TOP + 21, "OK");
}

fn fill_rect(pixels: &mut [u32], x: usize, y: usize, width: usize, height: usize, color: u32) {
    for row in pixels.chunks_exact_mut(WIDTH).skip(y).take(height) {
        row[x..x + width].fill(color);
    }
}

fn draw_text(pixels: &mut [u32], font: &FontRef<'_>, x: usize, baseline: usize, text: &str) {
    let font = font.as_scaled(20.0);
    let mut pen = x as f32;
    let mut previous = None;
    for character in text.chars() {
        let id = font.glyph_id(character);
        if let Some(previous) = previous {
            pen += font.kern(previous, id);
        }
        let glyph = id.with_scale_and_position(font.scale(), point(pen, baseline as f32));
        if let Some(outline) = font.outline_glyph(glyph) {
            let bounds = outline.px_bounds();
            outline.draw(|x, y, coverage| {
                let x = bounds.min.x as i32 + x as i32;
                let y = bounds.min.y as i32 + y as i32;
                if (0..WIDTH as i32).contains(&x) && (0..HEIGHT as i32).contains(&y) {
                    let pixel = &mut pixels[y as usize * WIDTH + x as usize];
                    let mut color = 0;
                    for shift in [0, 8, 16] {
                        let background = ((*pixel >> shift) & 255) as f32;
                        let value = background + (255.0 - background) * coverage;
                        color |= (value.round() as u32) << shift;
                    }
                    *pixel = color;
                }
            });
        }
        pen += font.h_advance(id);
        previous = Some(id);
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifetime_multiplier_scales_the_reference_lifetime() {
        assert_eq!(LifetimeField::new(1.0).seconds(), Some(DEFAULT_STAR_LIFETIME));
        assert_eq!(LifetimeField::new(0.5).seconds(), Some(DEFAULT_STAR_LIFETIME / 2.0));
        assert_eq!(LifetimeField::new(2.5).seconds(), Some(7200.0));
        assert_eq!(LifetimeField::new(0.0).seconds(), None);
        assert_eq!(LifetimeField::new(f32::MAX).seconds(), None);
    }
}
