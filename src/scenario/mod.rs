mod base;
mod discs;

use crate::simulation::InitialScene;

pub struct Scenario {
    pub id: &'static str,
    pub description: &'static str,
    pub options: &'static str,
    pub initialize: fn(&[String]) -> Result<InitialScene, String>,
}

pub const DEFAULT: &Scenario = &base::SCENARIO;
pub const AVAILABLE: &[&Scenario] = &[DEFAULT];
