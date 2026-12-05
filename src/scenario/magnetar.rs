use std::f32::consts::TAU;

use super::{require_no_options, sampling::Random, Scenario};
use crate::simulation::{Body, InitialScene, NEUTRON};

pub(super) static SCENARIO: Scenario = Scenario {
    id: "magnetar-ejecta",
    description: "A magnetar bends three streams of freshly ionized stellar ejecta.",
    options: "",
    camera_distance: 0.95,
    initialize,
};

fn initialize(options: &[String]) -> Result<InitialScene, String> {
    require_no_options(SCENARIO.id, options)?;
    const PARTICLES: usize = 768;
    let reference_mass = 0.002;
    let mut scene = InitialScene::new(reference_mass, PARTICLES + 2);
    let mut random = Random::new(0xc593_acfe);
    let mut source = Body::new([0.0; 3], [0.0; 3], 1.7 * reference_mass);
    source.kind = NEUTRON;
    source.base_radius = scene.reference_radius() * 1.72e-5;
    source.velocity_radius[3] = -0.10 * scene.reference_radius();
    source.activity = 1.0;
    let spin = 0.8 * 0.4 * source.position_mass[3] * (source.position_mass[3] * source.base_radius).sqrt();
    source.spin = [0.14 * spin, 0.43 * spin, 0.89 * spin];
    scene.bodies.push(source);

    for i in 0..PARTICLES {
        let stream = i % 3;
        let along = random.unit();
        let angle = TAU * random.unit();
        let spread = 0.032 * random.unit().sqrt();
        let position = [
            -0.12 - 0.40 * along,
            (stream as f32 - 1.0) * 0.135 + 0.04 + spread * angle.cos(),
            spread * angle.sin(),
        ];
        let velocity = [0.095 + 0.033 * along, -0.006 + 0.011 * random.centered(), 0.007 * random.centered()];
        let mut parcel = Body::new(position, velocity, 0.000012 * reference_mass);
        scene.ignite(&mut parcel, 1.0);
        parcel.activity = -2.0; // Emitted star particle with full initial ionization.
        parcel.appearance = [1.0, 0.76, 0.46, 5.0 + 3.0 * random.unit()];
        scene.bodies.push(parcel);
    }

    let mut ordinary_star = Body::new([-0.39, -0.235, 0.07], [0.092, 0.0, 0.0], 0.12 * reference_mass);
    scene.ignite(&mut ordinary_star, 0.72);
    ordinary_star.appearance = [1.0, 0.95, 0.78, 8.0];
    scene.bodies.push(ordinary_star);
    scene.sky = random.sky(3000);
    Ok(scene)
}
