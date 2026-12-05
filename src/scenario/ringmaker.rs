use super::{
    discs::{seed_discs, Progenitor, Rotation},
    orbits::{barycentric, State},
    parameters::scenario_parameters, Parameter, Scenario,
};
use crate::simulation::{Body, InitialScene};

pub(super) static SCENARIO: Scenario = Scenario {
    id: "ringmaker",
    description: "An invisible interloper punches through a face-on disc, sending a ripple outward.",
    options: "",
    camera_distance: 3.65,
    parameters: PARAMETERS,
    retention_radius: None,
    build,
};

scenario_parameters! {
    galaxy_mass: f32 = Parameter::number("Galaxy mass", 0.064, 0.025, 0.15, 0.005);
    intruder_mass: f32 = Parameter::number("Intruder mass", 0.034, 0.005, 0.10, 0.005);
    stars: usize = Parameter::count("Disc stars", 320_000.0, 1000.0, 950_000.0, 10_000.0);
    scale: f32 = Parameter::number("Disc scale", 0.45, 0.2, 0.9, 0.05);
    x: f32 = Parameter::number("Intruder relative position X", 0.12, -0.5, 0.5, 0.02);
    y: f32 = Parameter::number("Intruder relative position Y", -0.11, -0.5, 0.5, 0.02);
    z: f32 = Parameter::number("Intruder relative position Z", -1.45, -3.0, -0.5, 0.05);
    vx: f32 = Parameter::number("Intruder relative velocity X", 0.0, -0.15, 0.15, 0.01);
    vy: f32 = Parameter::number("Intruder relative velocity Y", 0.010, -0.15, 0.15, 0.01);
    vz: f32 = Parameter::number("Intruder relative velocity Z", 0.48, 0.32, 0.9, 0.02);
}

fn build(values: &[f64]) -> InitialScene {
    let s = Settings::read(values);
    // The fast, near-central passage perturbs many stellar orbits at once.
    let [galaxy, intruder] = barycentric(
        [s.galaxy_mass, s.intruder_mass],
        State {
            position: [s.x, s.y, s.z],
            velocity: [s.vx, s.vy, s.vz],
        },
    );
    let disc = Progenitor {
        mass: s.galaxy_mass,
        central: None,
        star_count: s.stars,
        halo_count: 768,
        halo_scale: 0.59,
        disc_scale: s.scale,
        tilt: 0.18,
        roll: -0.17,
        rotation: Rotation::Forward,
        tint: [0.84, 0.94, 1.0],
        center: galaxy.position,
        velocity: galaxy.velocity,
    };
    let mut scene = seed_discs(&[disc], 12_000, 0x72a1_d3c5, 0x6451_0a7e);
    scene.bodies.push(Body::new(
        intruder.position,
        intruder.velocity,
        s.intruder_mass,
    ));
    scene
}
