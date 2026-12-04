use super::{
    discs::{seed_discs, Progenitor, Rotation},
    orbits::{barycentric, State},
    require_no_options, Scenario,
};
use crate::simulation::{Body, InitialScene};

pub(super) static SCENARIO: Scenario = Scenario {
    id: "ringmaker",
    description: "An invisible interloper punches through a face-on disc, sending a ripple outward.",
    options: "",
    camera_distance: 3.65,
    initialize,
};

fn initialize(options: &[String]) -> Result<InitialScene, String> {
    require_no_options(SCENARIO.id, options)?;
    let galaxy_mass = 0.064;
    let intruder_mass = 0.034;
    // The fast, near-central passage perturbs many stellar orbits at once.
    let [galaxy, intruder] = barycentric(
        [galaxy_mass, intruder_mass],
        State {
            position: [0.12, -0.11, -1.45],
            velocity: [0.0, 0.010, 0.48],
        },
    );
    let disc = Progenitor {
        mass: galaxy_mass,
        central: None,
        star_count: 320_000,
        halo_count: 768,
        halo_scale: 0.59,
        disc_scale: 0.45,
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
        intruder_mass,
    ));
    Ok(scene)
}
