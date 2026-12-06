use super::form::{Form, Tab};
use crate::scenario::{Kind, AVAILABLE};
use ab_glyph::{point, Font, FontRef, ScaleFont};

pub(super) const WIDTH: usize = 936;
pub(super) const HEIGHT: usize = 658;
const FONT: &[u8] = include_bytes!("../../render/fonts/OpenSans-Semibold.ttf");
const BACKGROUND: u32 = 0x0d1422;
const PANEL: u32 = 0x151f30;
const INPUT: u32 = 0x0e1828;
const BORDER: u32 = 0x31425a;
const TEXT: u32 = 0xeaf1fd;
const MUTED: u32 = 0xa2b2ca;
const ACCENT: u32 = 0x9dc5ff;
const ERROR: u32 = 0xffa9a5;
const HIGHLIGHT: u32 = 0x243d61;
const PRIMARY: u32 = 0x2857a0;
const LEFT: usize = 258;
const COLUMN_WIDTH: usize = 311;
const COLUMN_GAP: usize = 16;
const FORM_TOP: usize = 171;
const FIELD_HEIGHT: usize = 30;
const STEP_WIDTH: usize = 34;
const ROW: usize = 78;

const TABS: &[(Tab, &str, Rect)] = &[
    (Tab::Scenario, "Scenario", Rect(LEFT, 104, 116, 37)),
    (Tab::Shared, "Shared settings", Rect(LEFT + 124, 104, 142, 37)),
    (Tab::Shortcuts, "Keyboard shortcuts", Rect(LEFT + 274, 104, 165, 37)),
];
const SHORTCUTS: &[(&str, &str)] = &[
    ("Left mouse drag", "Rotate camera"),
    ("Mouse wheel", "Move or zoom while following"),
    ("Arrow keys", "Pan camera"),
    ("W / A / S / D", "Orbit up / left / down / right"),
    ("Q / E / Z / C", "Orbit diagonally"),
    ("Numpad 7–9 / 4 / 2 / 6 / 1 / 3", "Orbit in the matching directions"),
    ("Numpad 5 / 0", "Move forward / backward or zoom"),
    ("Shift + movement", "Move or orbit 3× faster"),
    ("F", "Toggle camera follow"),
    ("Space", "Pause or resume"),
    ("+ / -", "Double or halve simulation speed"),
    ("P", "Warp 100 physics steps"),
    ("Shift + P", "Warp 1,000 physics steps"),
    ("F1", "Toggle velocity vectors"),
    ("F2", "Toggle spin vectors"),
    ("F3", "Toggle magnetic field lines"),
    ("Esc", "Exit"),
];

const CLOSED: Rect = Rect(LEFT, 319, 230, 31);
const THERMAL_SETTLING: Rect = Rect(LEFT, 420, 230, 31);
const RESET: Rect = Rect(LEFT, 569, 128, 33);
const SAVE: Rect = Rect(398, 569, 96, 33);
const LOAD: Rect = Rect(502, 569, 96, 33);
const PREVIOUS: Rect = Rect(733, 569, 76, 33);
const NEXT: Rect = Rect(821, 569, 75, 33);
const START: Rect = Rect(766, 613, 130, 33);

#[derive(Clone, Copy)]
struct Rect(usize, usize, usize, usize);

impl Rect {
    fn contains(self, x: usize, y: usize) -> bool {
        let Self(left, top, width, height) = self;
        (left..left + width).contains(&x) && (top..top + height).contains(&y)
    }
}

fn scenario_rect(index: usize) -> Rect {
    Rect(26, 96 + index * 44, 196, 38)
}

fn field_rect(slot: usize) -> Rect {
    Rect(LEFT + slot % 2 * (COLUMN_WIDTH + COLUMN_GAP),
        FORM_TOP + slot / 2 * ROW + 9, COLUMN_WIDTH, FIELD_HEIGHT)
}

fn field_parts(Rect(x, y, w, h): Rect) -> (Rect, Rect, Rect) {
    (Rect(x, y, STEP_WIDTH, h),
     Rect(x + STEP_WIDTH, y, w - 2 * STEP_WIDTH, h),
     Rect(x + w - STEP_WIDTH, y, STEP_WIDTH, h))
}

pub(super) enum Action {
    Scenario(usize),
    Tab(Tab),
    Focus(usize, usize),
    Save,
    Load,
    Step(usize, isize),
    Page(isize),
    Reset,
    ToggleClosed,
    ToggleThermalSettling,
    Start,
}

pub(super) struct Screen {
    pub pixels: Vec<u32>,
    font: FontRef<'static>,
}

impl Screen {
    pub fn new() -> Self {
        Self {
            pixels: vec![0; WIDTH * HEIGHT],
            font: FontRef::try_from_slice(FONT).expect("bundled Open Sans font"),
        }
    }

    pub fn action(&self, form: &Form, x: usize, y: usize) -> Option<Action> {
        for index in 0..AVAILABLE.len() {
            if scenario_rect(index).contains(x, y) {
                return Some(Action::Scenario(index));
            }
        }
        for &(tab, _, rect) in TABS {
            if rect.contains(x, y) {
                return Some(Action::Tab(tab));
            }
        }
        if form.tab == Tab::Shared && CLOSED.contains(x, y) { return Some(Action::ToggleClosed); }
        if form.tab == Tab::Shared && form.closed && THERMAL_SETTLING.contains(x, y) {
            return Some(Action::ToggleThermalSettling);
        }
        for (slot, index) in form.visible().enumerate() {
            let (minus, value, plus) = field_parts(field_rect(slot));
            if minus.contains(x, y) { return Some(Action::Step(index, -1)); }
            if value.contains(x, y) {
                let field = form.field(index);
                let size = if self.measure(field.label_value(), 19.0) <= (value.2 - 22) as f32 { 19.0 } else { 14.0 };
                let offset = x.saturating_sub(value.0 + 10) as f32;
                let cursor = (0..=field.text.len()).min_by(|&a, &b| {
                    (self.measure(&field.text[..a], size) - offset).abs().total_cmp(&(self.measure(&field.text[..b], size) - offset).abs())
                }).unwrap_or(0);
                return Some(Action::Focus(index, cursor));
            }
            if plus.contains(x, y) { return Some(Action::Step(index, 1)); }
        }
        if SAVE.contains(x, y) && form.tab != Tab::Shortcuts { return Some(Action::Save); }
        if LOAD.contains(x, y) && form.tab != Tab::Shortcuts { return Some(Action::Load); }
        if START.contains(x, y) { return Some(Action::Start); }
        if RESET.contains(x, y) && form.tab != Tab::Shortcuts { return Some(Action::Reset); }
        if PREVIOUS.contains(x, y) && form.page > 0 { return Some(Action::Page(-1)); }
        if NEXT.contains(x, y) && form.page + 1 < form.page_count() { return Some(Action::Page(1)); }
        None
    }

    pub fn draw(&mut self, form: &Form) {
        self.pixels.fill(BACKGROUND);
        self.rect(Rect(16, 16, 216, HEIGHT - 32), PANEL);
        self.text(39, 51, "Galaxy", 29.0, TEXT);
        self.text(39, 80, "CHOOSE A SCENARIO", 14.0, MUTED);
        for (index, scenario) in AVAILABLE.iter().enumerate() {
            let rect = scenario_rect(index);
            if index == form.selected {
                self.rect(rect, HIGHLIGHT);
                self.rect(Rect(rect.0, rect.1, 3, rect.3), ACCENT);
            }
            self.text(40, rect.1 + 25, &scenario_title(scenario.id), 20.0,
                if index == form.selected { TEXT } else { MUTED });
        }
        self.text(39, 589, "Ctrl + 1 / 2 / 3   Switch tab", 16.0, MUTED);
        self.text(39, 610, "Up / Down   Choose scenario", 16.0, MUTED);
        self.text(39, 631, "Esc   Close setup", 16.0, MUTED);

        self.text(LEFT, 49, &scenario_title(form.scenario().id), 31.0, TEXT);
        self.wrapped(LEFT, 76, 638, form.scenario().description, 18.0);
        self.rect(Rect(LEFT, 141, 638, 1), BORDER);
        for &(tab, label, rect) in TABS {
            let active = tab == form.tab;
            if active {
                self.rect(rect, PANEL);
                self.rect(Rect(rect.0, rect.1 + rect.3 - 2, rect.2, 2), ACCENT);
            }
            self.text(rect.0 + 12, rect.1 + 24, label, 18.0, if active { ACCENT } else { MUTED });
        }

        match form.tab {
            Tab::Scenario | Tab::Shared => self.draw_fields(form),
            Tab::Shortcuts => self.draw_shortcuts(),
        }

        self.rect(Rect(LEFT, 605, 638, 1), BORDER);
        if let Some(status) = &form.status {
            self.text(LEFT, 636, status, 15.0, ACCENT);
        } else if let Some((_, _, label)) = form.error() {
            self.text(LEFT, 636, &format!("Check the value for {label}"), 17.0, ERROR);
        } else {
            self.text(LEFT, 636, "Tab to edit  ·  Page Up / Down to page  ·  Enter to start", 17.0, MUTED);
        }
        self.button(START, "Start simulation", if form.error().is_none() { PRIMARY } else { PANEL }, TEXT);
    }

    fn draw_fields(&mut self, form: &Form) {
        for (slot, index) in form.visible().enumerate() {
            let field = form.field(index);
            let rect = field_rect(slot);
            let (minus, value, plus) = field_parts(rect);
            let focus = form.focus.as_ref().filter(|focus| focus.index == index);
            let valid = field.value().is_some();
            let edge = if !valid { ERROR } else if focus.is_some() { ACCENT } else { BORDER };
            self.text(rect.0 + 1, rect.1 - 7, field.spec.label, 18.0, TEXT);
            self.rect(rect, edge);
            self.rect(Rect(minus.0 + 1, minus.1 + 1, minus.2 - 1, minus.3 - 2), PANEL);
            self.rect(Rect(value.0 + 1, value.1 + 1, value.2 - 2, value.3 - 2),
                if focus.is_some_and(|focus| focus.replace) { HIGHLIGHT } else { INPUT });
            self.rect(Rect(plus.0, plus.1 + 1, plus.2 - 1, plus.3 - 2), PANEL);
            self.center_text(minus, "−", 20.0, MUTED);
            self.center_text(plus, "+", 20.0, MUTED);

            let label = field.label_value();
            let size = if self.measure(label, 19.0) <= (value.2 - 22) as f32 { 19.0 } else { 14.0 };
            self.text(value.0 + 10, value.1 + 21, label, size, TEXT);
            if let Some(focus) = focus.filter(|_| !matches!(field.spec.kind, Kind::Choice(_))) {
                let offset = self.measure(&label[..focus.cursor], size) as usize;
                self.rect(Rect(value.0 + 11 + offset, value.1 + 5, 2, value.3 - 10), ACCENT);
            }
            let hint = match field.spec.kind {
                Kind::Choice(_) => "Use − / + to select".to_owned(),
                Kind::Count if field.spec.max.is_infinite() => format!("{:.0}+ · whole numbers · no upper limit", field.spec.min),
                Kind::Count => format!("{:.0}–{:.0} · whole numbers", field.spec.min, field.spec.max),
                Kind::Number => format!("{} to {}", compact(field.spec.min), compact(field.spec.max)),
            };
            self.text(rect.0 + 1, rect.1 + FIELD_HEIGHT + 17, &hint, 15.0, if valid { MUTED } else { ERROR });
        }
        self.button(RESET, "Reset defaults", PANEL, MUTED);
        self.button(SAVE, "Save", PANEL, TEXT);
        self.button(LOAD, "Load", PANEL, TEXT);
        if form.page_count() > 1 {
            let page = format!("Page {} of {}", form.page + 1, form.page_count());
            self.text(633, 592, &page, 16.0, MUTED);
            self.button(PREVIOUS, "Previous", PANEL, if form.page > 0 { TEXT } else { BORDER });
            self.button(NEXT, "Next", PANEL, if form.page + 1 < form.page_count() { TEXT } else { BORDER });
        }
        if form.tab == Tab::Shared {
            self.checkbox(CLOSED, "Closed universe", form.closed);
            if form.closed {
                self.wrapped(LEFT, 375, 620,
                    "Spherical space has no edge. A full great-circle trip is twice the distance to the antipode.", 18.0);
                self.checkbox(THERMAL_SETTLING, "Thermal settling", form.thermal_settling);
                self.wrapped(LEFT, 476, 620,
                    "Repeated impacts heat crowded gas and debris. As the material cools, bound particles can merge into larger clumps.", 18.0);
                return;
            }
            self.wrapped(LEFT, 359, 620,
                "The lifetime multiplier applies to all stars. Heavier stars still burn through their fuel more quickly.", 18.0);
            self.text(LEFT, 413, "Set magnetic strength to zero to turn off magnetic deflection.", 18.0, MUTED);
            self.wrapped(LEFT, 446, 620,
                "All objects beyond the deletion distance from the center of mass are removed. Editing the distance selects Custom distance.", 18.0);
            let note = format!("Scenario default: {} units. Choose Keep all to disable deletion.", form.scenario_radius());
            self.text(LEFT, 516, &note, 17.0, MUTED);
        }
    }

    fn checkbox(&mut self, rect: Rect, label: &str, checked: bool) {
        let square = Rect(rect.0 + 1, rect.1 + 6, 19, 19);
        self.rect(square, if checked { PRIMARY } else { BORDER });
        if checked {
            for offset in 0..4 {
                self.rect(Rect(square.0 + 4 + offset, square.1 + 8 + offset, 2, 2), TEXT);
            }
            for offset in 0..8 {
                self.rect(Rect(square.0 + 7 + offset, square.1 + 11 - offset, 2, 2), TEXT);
            }
        } else {
            self.rect(Rect(square.0 + 1, square.1 + 1, 17, 17), INPUT);
        }
        self.text(rect.0 + 28, rect.1 + 21, label, 18.0, TEXT);
    }

    fn draw_shortcuts(&mut self) {
        self.text(LEFT, 174, "During the simulation", 21.0, TEXT);
        for (index, &(key, action)) in SHORTCUTS.iter().enumerate() {
            let y = 191 + index * 23;
            if index % 2 == 0 { self.rect(Rect(LEFT, y, 638, 23), PANEL); }
            self.text(LEFT + 12, y + 19, key, 17.0, ACCENT);
            self.text(LEFT + 265, y + 19, action, 17.0, TEXT);
        }
    }

    fn rect(&mut self, Rect(x, y, width, height): Rect, color: u32) {
        for row in self.pixels.chunks_exact_mut(WIDTH).skip(y).take(height) {
            row[x..x + width].fill(color);
        }
    }

    fn button(&mut self, rect: Rect, text: &str, background: u32, color: u32) {
        self.rect(rect, background);
        self.center_text(rect, text, 17.0, color);
    }

    fn center_text(&mut self, Rect(x, y, width, height): Rect, text: &str, size: f32, color: u32) {
        let offset = width.saturating_sub(self.measure(text, size) as usize) / 2;
        self.text(x + offset, y + height / 2 + 5, text, size, color);
    }

    fn wrapped(&mut self, x: usize, mut y: usize, width: usize, text: &str, size: f32) {
        let mut line = String::new();
        for word in text.split_whitespace() {
            if !line.is_empty() && self.measure(&format!("{line} {word}"), size) > width as f32 {
                self.text(x, y, &line, size, MUTED);
                line.clear();
                y += 19;
            }
            if !line.is_empty() { line.push(' '); }
            line.push_str(word);
        }
        self.text(x, y, &line, size, MUTED);
    }

    fn measure(&self, text: &str, size: f32) -> f32 {
        let font = self.font.as_scaled(size);
        let mut previous = None;
        text.chars().map(|character| {
            let id = font.glyph_id(character);
            let kern = previous.map_or(0.0, |last| font.kern(last, id));
            previous = Some(id);
            kern + font.h_advance(id)
        }).sum()
    }

    fn text(&mut self, x: usize, baseline: usize, text: &str, size: f32, color: u32) {
        let font = self.font.as_scaled(size);
        let mut pen = x as f32;
        let mut previous = None;
        for character in text.chars() {
            let id = font.glyph_id(character);
            if let Some(last) = previous { pen += font.kern(last, id); }
            let glyph = id.with_scale_and_position(font.scale(), point(pen, baseline as f32));
            if let Some(outline) = font.outline_glyph(glyph) {
                let bounds = outline.px_bounds();
                outline.draw(|x, y, coverage| {
                    let x = bounds.min.x as i32 + x as i32;
                    let y = bounds.min.y as i32 + y as i32;
                    if (0..WIDTH as i32).contains(&x) && (0..HEIGHT as i32).contains(&y) {
                        let pixel = &mut self.pixels[y as usize * WIDTH + x as usize];
                        let mut result = 0;
                        for shift in [0, 8, 16] {
                            let back = ((*pixel >> shift) & 255) as f32;
                            let front = ((color >> shift) & 255) as f32;
                            result |= ((back + (front - back) * coverage).round() as u32) << shift;
                        }
                        *pixel = result;
                    }
                });
            }
            pen += font.h_advance(id);
            previous = Some(id);
        }
    }
}

fn compact(value: f64) -> String {
    if value != 0.0 && !(0.000_001..100_000_000.0).contains(&value.abs()) {
        format!("{value:.3e}")
    } else {
        value.to_string()
    }
}

fn scenario_title(id: &str) -> String {
    let mut title = id.replace('-', " ");
    title[0..1].make_ascii_uppercase();
    title
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::launch::Overrides;
    use crate::scenario::DEFAULT;

    #[test]
    fn geometry_checkbox_is_only_available_in_shared_settings() {
        let mut form = Form::new(DEFAULT.defaults(), Overrides {
            thermal_settling: false,
            star_retention: None, star_lifetime: None, magnetic_strength: None,
        }, None);
        let mut screen = Screen::new();
        let (x, y) = (CLOSED.0 + 2, CLOSED.1 + 7);
        assert!(!matches!(screen.action(&form, x, y), Some(Action::ToggleClosed)));
        form.set_tab(Tab::Shared);
        assert!(matches!(screen.action(&form, x, y), Some(Action::ToggleClosed)));
        let (tx, ty) = (THERMAL_SETTLING.0 + 2, THERMAL_SETTLING.1 + 7);
        assert!(screen.action(&form, tx, ty).is_none());
        screen.draw(&form);
        let unchecked = screen.pixels[y * WIDTH + x];
        form.toggle_closed();
        screen.draw(&form);
        assert_ne!(screen.pixels[y * WIDTH + x], unchecked);
        assert!(matches!(screen.action(&form, tx, ty), Some(Action::ToggleThermalSettling)));
        assert_eq!(form.selection().unwrap().antipode, Some(100.0));
    }
}
