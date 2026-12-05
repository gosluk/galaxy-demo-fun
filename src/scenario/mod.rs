mod active_galaxy;
mod base;
mod binaries;
mod black_holes;
mod discs;
mod hydrogen_cloud;
mod magnetar;
mod orbits;
mod polar_encounter;
mod ringmaker;
mod sampling;
mod triple_encounter;

use crate::simulation::InitialScene;

pub struct Scenario {
    pub id: &'static str,
    pub description: &'static str,
    pub options: &'static str,
    pub camera_distance: f32,
    pub initialize: fn(&[String]) -> Result<InitialScene, String>,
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

fn require_no_options(id: &str, options: &[String]) -> Result<(), String> {
    if options.is_empty() {
        Ok(())
    } else {
        Err(format!("Scenario {id:?} takes no options. Usage: galaxy --scenario {id}"))
    }
}
