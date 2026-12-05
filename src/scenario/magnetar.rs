use std::f32::consts::TAU;

use super::{black_holes::spin_axis, parameters::scenario_parameters, sampling::Random, Parameter, Scenario};
use crate::simulation::{Body, InitialScene, NEUTRON};

pub(super) static SCENARIO: Scenario = Scenario {
    id: "magnetar-ejecta",
    description: "A magnetar bends three streams of freshly ionized stellar ejecta.",
    options: "",
    camera_distance: 0.95,
    parameters: PARAMETERS,
    retention_radius: None,
    build,
};

scenario_parameters! {
    mass: f32 = Parameter::number("Magnetar mass (reference masses)", 1.7, 0.6, 2.39, 0.05);
    spin: f32 = Parameter::number("Magnetar spin fraction", 0.8, 0.0, 1.0, 0.05);
    spin_yaw: f32 = Parameter::number("Spin axis azimuth (°)", 71.9657144, -180.0, 180.0, 5.0);
    spin_pitch: f32 = Parameter::number("Spin axis elevation (°)", 63.0644792, -90.0, 90.0, 5.0);
    particles: usize = Parameter::count("Ionized parcels", 768.0, 3.0, 6144.0, 96.0);
    parcel_mass: f32 = Parameter::number("Parcel mass (reference masses)", 0.000012, 0.000001, 0.0001, 0.000001);
    star_mass: f32 = Parameter::number("Comparison star (reference masses)", 0.12, 0.04, 0.2, 0.01);
    distance: f32 = Parameter::number("Near edge of streams", 0.12, 0.05, 0.4, 0.01);
    length: f32 = Parameter::number("Stream length", 0.40, 0.10, 0.8, 0.05);
    speed: f32 = Parameter::number("Minimum stream speed", 0.095, 0.02, 0.25, 0.005);
    spread: f32 = Parameter::number("Additional stream speed", 0.033, 0.0, 0.1, 0.005);
}

fn build(values: &[f64]) -> InitialScene {
    let s = Settings::read(values);
    let reference_mass = 0.002;
    let mut scene = InitialScene::new(reference_mass, s.particles + 2);
    let mut random = Random::new(0xc593_acfe);
    let mut source = Body::new([0.0; 3], [0.0; 3], s.mass * reference_mass);
    source.kind = NEUTRON;
    source.base_radius = scene.reference_radius() * 1.72e-5;
    source.velocity_radius[3] = -0.10 * scene.reference_radius();
    source.activity = 1.0;
    let spin = s.spin * 0.4 * source.position_mass[3] * (source.position_mass[3] * source.base_radius).sqrt();
    // Preserve the magnitude of the original seed vector after changing it to angles.
    source.spin = spin_axis(s.spin_yaw, s.spin_pitch).map(|axis| axis * spin * 0.998_298_5);
    scene.bodies.push(source);

    for i in 0..s.particles {
        let stream = i % 3;
        let along = random.unit();
        let angle = TAU * random.unit();
        let spread = 0.032 * random.unit().sqrt();
        let position = [
            -s.distance - s.length * along,
            (stream as f32 - 1.0) * 0.135 + 0.04 + spread * angle.cos(),
            spread * angle.sin(),
        ];
        let velocity = [s.speed + s.spread * along, -0.006 + 0.011 * random.centered(), 0.007 * random.centered()];
        let mut parcel = Body::new(position, velocity, s.parcel_mass * reference_mass);
        scene.ignite(&mut parcel, 1.0);
        parcel.activity = -2.0; // Emitted star particle with full initial ionization.
        parcel.appearance = [1.0, 0.76, 0.46, 5.0 + 3.0 * random.unit()];
        scene.bodies.push(parcel);
    }

    let mut ordinary_star = Body::new([-0.39, -0.235, 0.07], [0.092, 0.0, 0.0], s.star_mass * reference_mass);
    scene.ignite(&mut ordinary_star, 0.72);
    ordinary_star.appearance = [1.0, 0.95, 0.78, 8.0];
    scene.bodies.push(ordinary_star);
    scene.sky = random.sky(3000);
    scene
}
