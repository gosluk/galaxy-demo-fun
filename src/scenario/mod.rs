mod active_galaxy;
mod base;
mod binaries;
mod black_holes;
mod discs;
mod hydrogen_cloud;
mod magnetar;
mod orbits;
mod parameters;
mod polar_encounter;
mod ringmaker;
mod sampling;
mod triple_encounter;

use crate::simulation::{InitialScene, StarRetention};

pub(crate) use parameters::{Kind, Parameter};

pub struct Scenario {
    pub id: &'static str,
    pub description: &'static str,
    pub options: &'static str,
    pub camera_distance: f32,
    pub(crate) parameters: &'static [Parameter],
    retention_radius: Option<f32>,
    build: fn(&[f64]) -> InitialScene,
}

impl Scenario {
    pub(crate) fn defaults(&self) -> Vec<f64> {
        self.parameters.iter().map(|parameter| parameter.default).collect()
    }

    pub(crate) fn retention(&self) -> StarRetention {
        self.retention_radius.map_or_else(StarRetention::default, StarRetention::Radius)
    }

    pub(crate) fn launch_values(&self, options: &[String]) -> Result<Vec<f64>, String> {
        let mut values = self.defaults();
        let mut seen = vec![false; values.len()];
        for option in options.chunks(2) {
            let flag = option[0].as_str();
            let index = self.parameters.iter().position(|parameter| parameter.flag == Some(flag))
                .ok_or_else(|| format!("Unknown {} scenario option {flag:?}", self.id))?;
            let value = option.get(1).ok_or_else(|| format!("{flag} requires a value"))?;
            if seen[index] {
                return Err(format!("{flag} can only be specified once"));
            }
            let parameter = self.parameters[index];
            values[index] = value.parse::<f64>().ok().filter(|&value| parameter.accepts(value))
                .ok_or_else(|| format!("{flag} requires a number between {} and {}", parameter.min, parameter.max))?;
            seen[index] = true;
        }
        Ok(values)
    }

    pub(crate) fn initial_scene(&self, values: &[f64]) -> Result<InitialScene, String> {
        if self.parameters.len() != values.len() {
            return Err(format!("Incorrect number of settings for {}", self.id));
        }
        for (parameter, &value) in self.parameters.iter().zip(values) {
            if !parameter.accepts(value) {
                return Err(format!("Invalid value for {} in {}", parameter.label, self.id));
            }
        }
        if let Some(error) = self.startup_error(values) {
            return Err(error.to_owned());
        }
        let mut scene = (self.build)(values);
        scene.star_retention = self.retention();
        Ok(scene)
    }

    pub(crate) fn startup_error(&self, values: &[f64]) -> Option<&'static str> {
        if self.id == hydrogen_cloud::SCENARIO.id {
            hydrogen_cloud::startup_error(values)
        } else {
            None
        }
    }
}

pub const DEFAULT: &Scenario = &base::SCENARIO;
pub const AVAILABLE: &[&Scenario] = &[
    DEFAULT,
    &polar_encounter::SCENARIO,
    &binaries::STAR_HOLE,
    &binaries::DOUBLE_HOLE,
    &active_galaxy::SCENARIO,
    &magnetar::SCENARIO,
    &hydrogen_cloud::SCENARIO,
    &ringmaker::SCENARIO,
    &triple_encounter::SCENARIO,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scenario_settings_validate_defaults_and_reject_invalid_values() {
        for scenario in AVAILABLE {
            let mut values = scenario.defaults();
            assert!(!values.is_empty(), "{}", scenario.id);
            assert!(scenario.parameters.iter().zip(&values).all(|(p, &v)| p.accepts(v)));
            values[0] = f64::NAN;
            assert!(scenario.initial_scene(&values).is_err(), "{}", scenario.id);
        }
        let values = DEFAULT.launch_values(&["--impact".into(), "0.6".into()]).unwrap();
        assert_eq!(values[0], 0.6);
        assert!(DEFAULT.launch_values(&["--stellar-mass-limit".into(), "31".into()]).is_err());
    }
}
