use super::{Overrides, Selection};
use crate::{
    scenario::{Kind, Parameter, Scenario, AVAILABLE, DEFAULT},
    simulation::{StarRetention, DEFAULT_STAR_LIFETIME, MAX_STAR_LIFETIME},
    simulation_bounded::{valid_antipode, DEFAULT_ANTIPODE, MAX_ANTIPODE, MIN_ANTIPODE},
};
use minifb::Key;

pub(super) const PER_PAGE: usize = 10;
const LIFETIME: usize = 0;
const MAGNETIC: usize = 1;
const RETENTION: usize = 2;
const RADIUS: usize = 3;
const ANTIPODE: usize = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Tab {
    Scenario,
    Shared,
    Shortcuts,
}

pub(super) struct Field {
    pub spec: Parameter,
    pub text: String,
}

impl Field {
    fn new(spec: Parameter, value: f64) -> Self {
        let text = value.to_string();
        let text = if text.len() <= 24 { text } else { format!("{value:e}") };
        Self { spec, text }
    }

    pub fn value(&self) -> Option<f64> {
        self.text.parse().ok().filter(|&value| self.spec.accepts(value))
    }

    pub fn label_value(&self) -> &str {
        if let Kind::Choice(choices) = self.spec.kind {
            choices[self.value().unwrap_or(self.spec.default) as usize]
        } else {
            &self.text
        }
    }
}

pub(super) struct Focus {
    pub index: usize,
    pub cursor: usize,
    pub replace: bool,
}

pub(super) struct Form {
    pub selected: usize,
    pub tab: Tab,
    pub page: usize,
    pub focus: Option<Focus>,
    pub status: Option<String>,
    drafts: Vec<Vec<Field>>,
    shared: [Field; 4],
    pub closed: bool,
    pub thermal_settling: bool,
    antipode: Field,
}

impl Form {
    pub fn new(default_values: Vec<f64>, overrides: Overrides, antipode: Option<f64>) -> Self {
        let selected = AVAILABLE.iter().position(|s| s.id == DEFAULT.id).expect("default scenario in catalog");
        let mut drafts: Vec<_> = AVAILABLE.iter().map(|s| scenario_fields(s, &s.defaults())).collect();
        drafts[selected] = scenario_fields(DEFAULT, &default_values);

        let multiplier = overrides.star_lifetime.map_or(1.0, |seconds| {
            f64::from(seconds) / f64::from(DEFAULT_STAR_LIFETIME)
        });
        let (mode, radius) = match overrides.star_retention {
            None => (0.0, 100.0),
            Some(StarRetention::Radius(radius)) => (1.0, f64::from(radius)),
            Some(StarRetention::Unlimited) => (2.0, 100.0),
        };
        let shared = [
            Field::new(Parameter::number("Star lifetime multiplier", 1.0, 0.01_f64.min(multiplier),
                (10_000_f64).max(multiplier).min(f64::from(MAX_STAR_LIFETIME / DEFAULT_STAR_LIFETIME)), 0.25), multiplier),
            Field::new(Parameter::number("Magnetic strength", 1.0, 0.0, 8.0, 0.25),
                f64::from(overrides.magnetic_strength.unwrap_or(1.0))),
            Field::new(Parameter::choice("Distant-object removal", 0.0,
                &["Scenario default", "Custom distance", "Keep all"]), mode),
            Field::new(Parameter::number("Delete beyond (simulation units)", 100.0, 0.001_f64.min(radius),
                1e18_f64.max(radius), 10.0), radius),
        ];
        let closed = antipode.is_some();
        let antipode = antipode.unwrap_or_else(|| if valid_antipode(radius) { radius } else { DEFAULT_ANTIPODE });
        Self { selected, tab: Tab::Scenario, page: 0, focus: None, status: None, drafts, shared, closed, antipode: antipode_field(antipode),
            thermal_settling: overrides.thermal_settling }
    }

    pub fn toggle_closed(&mut self) {
        self.closed = !self.closed;
        self.focus = None;
    }

    pub fn toggle_thermal_settling(&mut self) {
        self.thermal_settling = !self.thermal_settling;
        self.focus = None;
    }

    pub fn scenario(&self) -> &'static Scenario {
        AVAILABLE[self.selected]
    }

    pub fn scenario_radius(&self) -> f32 {
        match self.scenario().retention() {
            StarRetention::Radius(radius) => radius,
            StarRetention::Unlimited => f32::INFINITY,
        }
    }

    fn field_count(&self) -> usize {
        match self.tab {
            Tab::Scenario => self.drafts[self.selected].len(),
            Tab::Shared if self.closed => ANTIPODE + 1,
            Tab::Shared => self.shared.len(),
            Tab::Shortcuts => 0,
        }
    }

    pub fn field(&self, index: usize) -> &Field {
        match self.tab {
            Tab::Scenario => &self.drafts[self.selected][index],
            Tab::Shared if self.closed && index == ANTIPODE => &self.antipode,
            Tab::Shared => &self.shared[index],
            Tab::Shortcuts => unreachable!("shortcuts has no inputs"),
        }
    }

    fn field_mut(&mut self, index: usize) -> &mut Field {
        match self.tab {
            Tab::Scenario => &mut self.drafts[self.selected][index],
            Tab::Shared if self.closed && index == ANTIPODE => &mut self.antipode,
            Tab::Shared => &mut self.shared[index],
            Tab::Shortcuts => unreachable!("shortcuts has no inputs"),
        }
    }

    fn sync_scenario_radius(&mut self) {
        if self.shared[RETENTION].value() == Some(0.0) {
            let radius = self.scenario_radius();
            self.shared[RADIUS].text = if radius.is_finite() { radius.to_string() } else { "100".into() };
        }
    }

    fn use_custom_radius(&mut self, index: usize) {
        if self.tab == Tab::Shared && !self.closed && index == RADIUS {
            self.shared[RETENTION].text = "1".into();
        }
    }

    pub fn page_count(&self) -> usize {
        self.field_count().div_ceil(PER_PAGE).max(1)
    }

    pub fn visible(&self) -> std::ops::Range<usize> {
        let start = self.page * PER_PAGE;
        start..(start + PER_PAGE).min(self.field_count())
    }

    pub fn select_adjacent(&mut self, delta: isize) {
        self.select(self.selected.saturating_add_signed(delta).min(AVAILABLE.len() - 1));
    }

    pub fn select(&mut self, index: usize) {
        self.selected = index;
        self.sync_scenario_radius();
        self.set_tab(Tab::Scenario);
    }

    pub fn set_tab(&mut self, tab: Tab) {
        self.tab = tab;
        self.page = 0;
        self.focus = None;
    }

    pub fn turn_page(&mut self, delta: isize) {
        self.page = self.page.saturating_add_signed(delta).min(self.page_count() - 1);
        self.focus = None;
    }

    pub fn reset(&mut self) {
        match self.tab {
            Tab::Scenario => {
                let scenario = self.scenario();
                self.drafts[self.selected] = scenario_fields(scenario, &scenario.defaults());
            }
            Tab::Shared => {
                self.closed = false;
                self.thermal_settling = false;
                self.antipode = antipode_field(DEFAULT_ANTIPODE);
                for field in &mut self.shared {
                    field.text = field.spec.default.to_string();
                }
                self.sync_scenario_radius();
            }
            Tab::Shortcuts => {}
        }
        self.focus = None;
    }

    pub fn focus(&mut self, index: usize) {
        let cursor = self.field(index).text.len();
        self.focus = Some(Focus { index, cursor, replace: true });
    }

    pub fn focus_at(&mut self, index: usize, cursor: usize) {
        self.focus = Some(Focus { index, cursor: cursor.min(self.field(index).text.len()), replace: false });
    }

    pub fn save(&mut self) {
        if self.error().is_some() {
            self.reveal_error();
            self.status = Some("Correct invalid values before saving".into());
            return;
        }
        let result = (|| -> Result<(), String> {
            let path = setup_path()?;
            let parent = path.parent().ok_or("Invalid setup path")?;
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            let data = self.encode_setup();
            std::fs::write(&path, data).map_err(|e| e.to_string())?;
            Ok(())
        })();
        self.status = Some(match result { Ok(()) => "Starting setup saved".into(), Err(e) => format!("Save failed: {e}") });
    }

    fn encode_setup(&self) -> String {
        let mut data = format!("galaxy-setup-v3\n{}\n", self.scenario().id);
        for field in &self.drafts[self.selected] { data.push_str(&format!("{}\t{}\n", field.spec.label, field.text)); }
        data.push_str("[shared]\n");
        for field in &self.shared {
            let value = if field.value().is_some() { field.text.clone() } else { field.spec.default.to_string() };
            data.push_str(&format!("{}\t{}\n", field.spec.label, value));
        }
        let antipode = self.antipode.value().unwrap_or(DEFAULT_ANTIPODE);
        data.push_str(&format!("Closed universe\t{}\n{}\t{antipode}\n", u8::from(self.closed), self.antipode.spec.label));
        data.push_str(&format!("Thermal settling\t{}\n", u8::from(self.thermal_settling)));
        data
    }

    fn decode_setup(&mut self, data: &str) -> Result<(), String> {
        let mut lines = data.lines();
        let version = match lines.next() {
            Some("galaxy-setup-v3") => 3,
            Some("galaxy-setup-v2") => 2,
            Some("galaxy-setup-v1") => 1,
            _ => return Err("Unsupported setup format".into()),
        };
        let id = lines.next().ok_or("Missing scenario")?;
        let index = AVAILABLE.iter().position(|s| s.id == id).ok_or("Unknown scenario")?;
        let mut fields = scenario_fields(AVAILABLE[index], &AVAILABLE[index].defaults());
        let mut shared = std::array::from_fn(|i| Field::new(self.shared[i].spec, self.shared[i].spec.default));
        for field in &mut fields { read_field(&mut lines, field)?; }
        if lines.next() != Some("[shared]") { return Err("Missing shared settings".into()); }
        for field in &mut shared { read_field(&mut lines, field)?; }
        let mut antipode = antipode_field(DEFAULT_ANTIPODE);
        let closed = if version >= 2 {
            let closed = match lines.next() {
                Some("Closed universe\t1") => true,
                Some("Closed universe\t0") => false,
                _ => return Err("Invalid closed universe setting".into()),
            };
            read_field(&mut lines, &mut antipode)?;
            closed
        } else {
            false
        };
        let thermal_settling = if version >= 3 {
            match lines.next() {
                Some("Thermal settling\t1") => true,
                Some("Thermal settling\t0") => false,
                _ => return Err("Invalid thermal settling setting".into()),
            }
        } else {
            false
        };
        if lines.next().is_some() { return Err("Unexpected extra settings".into()); }
        let values: Vec<_> = fields.iter().map(|f| f.value().unwrap()).collect();
        if let Some(error) = AVAILABLE[index].startup_error(&values) { return Err(error.into()); }
        self.selected = index;
        self.drafts[index] = fields;
        self.shared = shared;
        self.antipode = antipode;
        self.closed = closed;
        self.thermal_settling = thermal_settling;
        self.set_tab(Tab::Scenario);
        Ok(())
    }

    pub fn load(&mut self) {
        let result = setup_path().and_then(|path| std::fs::read_to_string(path).map_err(|e| e.to_string()))
            .and_then(|data| self.decode_setup(&data));
        match result {
            Ok(()) => {
                self.status = Some("Starting setup loaded".into());
            }
            Err(e) => self.status = Some(format!("Load failed: {e}")),
        }
    }

    pub fn tab_focus(&mut self, backwards: bool) {
        let visible = self.visible();
        if visible.is_empty() {
            return;
        }
        let next = match (self.focus.as_ref(), backwards) {
            (None, false) => Some(visible.start),
            (None, true) => Some(visible.end - 1),
            (Some(focus), false) if focus.index + 1 < visible.end => Some(focus.index + 1),
            (Some(focus), true) if focus.index > visible.start => Some(focus.index - 1),
            _ => None,
        };
        self.focus = None;
        if let Some(index) = next {
            self.focus(index);
        }
    }

    pub fn step(&mut self, index: usize, direction: isize) {
        self.use_custom_radius(index);
        let field = self.field_mut(index);
        let current = field.value().unwrap_or(field.spec.default);
        let delta = direction as f64 * field.spec.step;
        let rounded = ((current + delta) * 1e12).round() / 1e12;
        field.text = rounded.clamp(field.spec.min, field.spec.max).to_string();
        if self.tab == Tab::Shared && !self.closed && index == RETENTION {
            self.sync_scenario_radius();
        }
        self.focus(index);
    }

    pub fn edit(&mut self, key: Key, ctrl: bool) {
        let Some(mut focus) = self.focus.take() else { return };
        if numeric_character(key).is_some() || matches!(key, Key::Backspace | Key::Delete) {
            self.use_custom_radius(focus.index);
        }
        let field = self.field_mut(focus.index);
        if matches!(field.spec.kind, Kind::Choice(_)) {
            let index = focus.index;
            self.focus = Some(focus);
            match key {
                Key::Left | Key::Down => self.step(index, -1),
                Key::Right | Key::Up => self.step(index, 1),
                _ => {}
            }
            return;
        }
        if ctrl && key == Key::A {
            focus.replace = true;
        } else {
            edit_number(&mut field.text, &mut focus, key);
        }
        self.focus = Some(focus);
    }

    pub fn error(&self) -> Option<(Tab, usize, &'static str)> {
        if let Some(field) = self.drafts[self.selected].iter().position(|f| f.value().is_none()) {
            return Some((Tab::Scenario, field, self.drafts[self.selected][field].spec.label));
        }
        let shared_len = if self.shared[RETENTION].value() == Some(1.0) { 4 } else { 3 };
        let values: Vec<_> = self.drafts[self.selected].iter().map(|f| f.value().unwrap()).collect();
        if let Some(error) = self.scenario().startup_error(&values) {
            return Some((Tab::Scenario, 0, error));
        }
        let shared_len = if self.closed { ANTIPODE } else { shared_len };
        self.shared[..shared_len].iter().position(|f| f.value().is_none())
            .map(|field| (Tab::Shared, field, self.shared[field].spec.label))
            .or_else(|| (self.closed && self.antipode.value().is_none())
                .then_some((Tab::Shared, ANTIPODE, self.antipode.spec.label)))
    }

    pub fn reveal_error(&mut self) {
        if let Some((tab, index, _)) = self.error() {
            self.set_tab(tab);
            self.page = index / PER_PAGE;
            self.focus(index);
        }
    }

    pub fn selection(&self) -> Option<Selection> {
        if self.error().is_some() {
            return None;
        }
        let values = self.drafts[self.selected].iter().map(Field::value).collect::<Option<Vec<_>>>()?;
        let star_lifetime = self.shared[LIFETIME].value()? * f64::from(DEFAULT_STAR_LIFETIME);
        let magnetic_strength = self.shared[MAGNETIC].value()?;
        let (star_retention, antipode) = if self.closed {
            (None, Some(self.antipode.value()?))
        } else {
            let retention = match self.shared[RETENTION].value()? as usize {
                1 => Some(StarRetention::Radius(self.shared[RADIUS].value()? as f32)),
                2 => Some(StarRetention::Unlimited),
                _ => None,
            };
            (retention, None)
        };
        Some(Selection {
            scenario: self.scenario(),
            values,
            antipode,
            overrides: Overrides {
                star_retention,
                star_lifetime: Some(star_lifetime as f32),
                magnetic_strength: Some(magnetic_strength as f32),
                thermal_settling: self.closed && self.thermal_settling,
            },
        })
    }
}

fn antipode_field(value: f64) -> Field {
    Field::new(Parameter::number("Distance to antipode (simulation units)", DEFAULT_ANTIPODE, MIN_ANTIPODE, MAX_ANTIPODE, 1.0), value)
}

fn setup_path() -> Result<std::path::PathBuf, String> {
    let base = std::env::var_os("XDG_CONFIG_HOME").filter(|p| !p.is_empty()).map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|p| std::path::PathBuf::from(p).join(".config")))
        .ok_or("Cannot find configuration directory")?;
    Ok(base.join("galaxy-demo").join("starting-setup.txt"))
}

fn read_field<'a>(lines: &mut impl Iterator<Item = &'a str>, field: &mut Field) -> Result<(), String> {
    let (label, value) = lines.next().and_then(|line| line.split_once('\t')).ok_or("Missing setting")?;
    if label != field.spec.label { return Err(format!("Unexpected setting: {label}")); }
    field.text = value.to_owned();
    if field.value().is_none() { return Err(format!("Invalid value for {label}")); }
    Ok(())
}

fn scenario_fields(scenario: &Scenario, values: &[f64]) -> Vec<Field> {
    scenario.parameters.iter().zip(values).map(|(&spec, &value)| Field::new(spec, value)).collect()
}

fn edit_number(text: &mut String, focus: &mut Focus, key: Key) {
    match key {
        Key::Left | Key::Right | Key::Home | Key::End => {
            focus.cursor = match key {
                Key::Left if !focus.replace => focus.cursor.saturating_sub(1),
                Key::Right if !focus.replace => (focus.cursor + 1).min(text.len()),
                Key::Left | Key::Home => 0,
                _ => text.len(),
            };
            focus.replace = false;
        }
        Key::Backspace | Key::Delete if focus.replace => {
            text.clear();
            focus.cursor = 0;
            focus.replace = false;
        }
        Key::Backspace if focus.cursor > 0 => {
            focus.cursor -= 1;
            text.remove(focus.cursor);
        }
        Key::Delete if focus.cursor < text.len() => {
            text.remove(focus.cursor);
        }
        _ => {
            if let Some(character) = numeric_character(key) {
                if focus.replace {
                    text.clear();
                    focus.cursor = 0;
                    focus.replace = false;
                }
                if text.len() < 24 {
                    text.insert(focus.cursor, character);
                    focus.cursor += 1;
                }
            }
        }
    }
}

fn numeric_character(key: Key) -> Option<char> {
    let code = key as u8;
    for zero in [Key::Key0 as u8, Key::NumPad0 as u8] {
        if (zero..zero + 10).contains(&code) {
            return Some(char::from(b'0' + code - zero));
        }
    }
    match key {
        Key::Period | Key::NumPadDot | Key::Comma => Some('.'),
        Key::Minus | Key::NumPadMinus => Some('-'),
        Key::E => Some('e'),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn form() -> Form {
        Form::new(DEFAULT.defaults(), Overrides {
            star_retention: None,
            star_lifetime: Some(7200.0),
            magnetic_strength: None,
            thermal_settling: false,
        }, None)
    }

    #[test]
    fn checked_geometry_round_trips_without_overwriting_cartesian_distance() {
        let mut form = form();
        form.set_tab(Tab::Shared);
        form.step(RADIUS, 1);
        assert_eq!(form.selection().unwrap().overrides.star_retention, Some(StarRetention::Radius(110.0)));

        form.toggle_closed();
        form.toggle_thermal_settling();
        assert_eq!(form.field_count(), 3);
        form.field_mut(ANTIPODE).text = "40".into();
        let encoded = form.encode_setup();
        form.field_mut(ANTIPODE).text = "0".into();
        assert!(form.selection().is_none());
        assert!(form.decode_setup(&encoded.replace("\t40\n", "\tNaN\n")).is_err());
        assert!(form.selection().is_none());

        form.decode_setup(&encoded).unwrap();
        let selection = form.selection().unwrap();
        assert_eq!(selection.antipode, Some(40.0));
        assert!(selection.overrides.thermal_settling);
        assert_eq!(selection.overrides.star_retention, None);
        assert_eq!(selection.overrides.star_lifetime, Some(7200.0));
        form.toggle_closed();
        assert!(!form.selection().unwrap().overrides.thermal_settling);
        assert_eq!(form.selection().unwrap().overrides.star_retention, Some(StarRetention::Radius(110.0)));

        let v2 = encoded.split("Thermal settling\t").next().unwrap().replace("galaxy-setup-v3", "galaxy-setup-v2");
        form.decode_setup(&v2).unwrap();
        assert_eq!(form.selection().unwrap().antipode, Some(40.0));
        assert!(!form.selection().unwrap().overrides.thermal_settling);

        let old = encoded.split("Closed universe\t").next().unwrap().replace("galaxy-setup-v3", "galaxy-setup-v1");
        form.decode_setup(&old).unwrap();
        assert_eq!(form.selection().unwrap().antipode, None);
        assert_eq!(form.selection().unwrap().overrides.star_retention, Some(StarRetention::Radius(110.0)));
    }

    #[test]
    fn edits_stay_with_their_scenario_and_reach_the_initializer() {
        let mut form = form();
        form.step(0, 1);
        let ringmaker = AVAILABLE.iter().position(|s| s.id == "ringmaker").unwrap();
        form.select(ringmaker);
        let count = form.visible().find(|&index| form.field(index).spec.label == "Disc stars").unwrap();
        form.focus(count);
        for key in [Key::Key1, Key::Key0, Key::Key0, Key::Key0] {
            form.edit(key, false);
        }
        let selected = form.selection().unwrap();
        assert_eq!(selected.overrides.star_lifetime, Some(7200.0));
        let scene = selected.scenario.initial_scene(&selected.values).unwrap();
        assert_eq!(scene.bodies.len(), 1_000 + 768 + 1);
        form.select(0);
        assert_eq!(form.field(0).value(), Some(0.28));
        form.select(ringmaker);
        assert_eq!(form.field(count).value(), Some(1000.0));
        form.reset();
        assert_eq!(form.field(count).value(), Some(320_000.0));
    }

    #[test]
    fn global_deletion_distance_follows_defaults_and_keeps_custom_edits() {
        let mut form = form();
        form.set_tab(Tab::Shared);
        assert_eq!(form.field_count(), 4);
        assert_eq!(form.field(RADIUS).value(), Some(100.0));
        assert_eq!(form.selection().unwrap().overrides.star_retention, None);

        let triple = AVAILABLE.iter().position(|s| s.id == "triple-encounter").unwrap();
        form.select(triple);
        form.set_tab(Tab::Shared);
        assert_eq!(form.field(RADIUS).value(), Some(300.0));
        form.focus(RADIUS);
        form.edit(Key::Key3, false);
        assert_eq!(form.selection().unwrap().overrides.star_retention, Some(StarRetention::Radius(3.0)));
        form.select(0);
        form.set_tab(Tab::Shared);
        assert_eq!(form.field(RADIUS).value(), Some(3.0));

        form.focus(RADIUS);
        form.edit(Key::Key0, false);
        assert!(form.selection().is_none());
        form.step(RETENTION, 1);
        assert_eq!(form.selection().unwrap().overrides.star_retention, Some(StarRetention::Unlimited));
        form.reset();
        assert_eq!(form.field(RADIUS).value(), Some(100.0));
        assert_eq!(form.selection().unwrap().overrides.star_retention, None);
        form.step(RADIUS, 1);
        assert_eq!(form.selection().unwrap().overrides.star_retention, Some(StarRetention::Radius(110.0)));
    }

    #[test]
    fn cloud_count_is_unbounded_and_capacity_errors_keep_picker_open() {
        let mut form = form();
        let cloud = AVAILABLE.iter().position(|s| s.id == "hydrogen-cloud").unwrap();
        form.select(cloud);
        assert_eq!(form.field(0).spec.label, "Starting particles");
        assert!(form.field(0).spec.max.is_infinite());
        form.field_mut(0).text = "16000000".into();
        assert!(form.selection().is_some());
        form.field_mut(0).text = "16000001".into();
        assert_eq!(form.field(0).value(), Some(16_000_001.0));
        assert!(form.selection().is_none());
        assert!(form.error().unwrap().2.contains("GPU collision capacity"));
        form.field_mut(0).text = "12345".into();
        let selection = form.selection().unwrap();
        assert_eq!(selection.scenario.initial_scene(&selection.values).unwrap().bodies.len(), 12_345);
        form.reset();
        assert_eq!(form.field(0).value(), Some(844_000.0));
    }

    #[test]
    fn incomplete_and_out_of_range_inputs_reveal_their_page() {
        let mut form = form();
        form.turn_page(1);
        let index = form.visible().start;
        form.focus(index);
        form.edit(Key::Key9, false);
        form.turn_page(-1);
        assert!(form.selection().is_none());
        form.reveal_error();
        assert_eq!(form.page, 1);
        assert_eq!(form.focus.as_ref().unwrap().index, index);
        form.reset();
        assert!(form.selection().is_some());

        form.set_tab(Tab::Shared);
        form.focus(LIFETIME);
        form.edit(Key::Key0, false);
        assert!(form.selection().is_none());
        form.edit(Key::Period, false);
        form.edit(Key::Key5, false);
        assert_eq!(form.selection().unwrap().overrides.star_lifetime, Some(1440.0));
    }
}
