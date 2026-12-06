mod geometry;
mod field;
mod camera;
mod gpu;
mod matter;
mod magnetic;
mod display;
pub(crate) use camera::Camera;
pub(crate) use display::Running;
pub(crate) const BODY_SHADER: &str = include_str!("body.wgsl");
pub(crate) const VIEW_SHADER: &str = include_str!("view.wgsl");

pub(crate) const DEFAULT_ANTIPODE: f64 = 100.0;
pub(crate) const MIN_ANTIPODE: f64 = 0.01;
pub(crate) const MAX_ANTIPODE: f64 = 1e6;

pub(crate) fn valid_antipode(distance: f64) -> bool {
    (MIN_ANTIPODE..=MAX_ANTIPODE).contains(&distance)
}

mod physics;
mod tree;
pub(crate) use physics::Universe;

pub(crate) fn initialize(
    scene: &crate::simulation::InitialScene,
    antipode: f64,
    scenario: &crate::scenario::Scenario,
    values: &[f64],
    star_lifetime: Option<f32>,
    magnetic_strength: Option<f32>,
    thermal_settling: bool,
) -> Universe {
    let radius = antipode / std::f64::consts::PI;
    let reference_radius = f64::from(scene.reference_radius());
    let reference_mass = reference_radius * 4.24e-6 / f64::from(scene.horizon_radius(1.0));
    let mut matter = matter::Matter::new(
        reference_mass, reference_radius, f64::from(scene.capture_radius(1.0)),
        f64::from(star_lifetime.unwrap_or(crate::simulation::DEFAULT_STAR_LIFETIME)),
        f64::from(magnetic_strength.unwrap_or_else(|| scene.magnetic_strength())),
        scene.bodies.len(),
    );
    matter.merger_first = scenario.id == "base";
    matter.gas_settling = scenario.id == "hydrogen-cloud";
    matter.thermal_settling = thermal_settling;
    for (parameter, &value) in scenario.parameters.iter().zip(values) {
        match parameter.label {
            "Jet profile" => {
                matter.jet_profile = value as u32;
                matter.jet_rate = [0.30, 1.50, 7.20][value as usize];
            }
            "Stellar mass cap (reference masses)" => matter.stellar_mass_limit = value,
            _ => {}
        }
    }
    Universe::new(&scene.bodies, radius, matter)
}
