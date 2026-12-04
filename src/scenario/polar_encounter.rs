use super::{
    discs::{orient, seed_discs, Progenitor, Rotation},
    orbits::{barycentric, State},
    require_no_options, Scenario,
};
use crate::simulation::InitialScene;

pub(super) static SCENARIO: Scenario = Scenario {
    id: "polar-encounter",
    description: "A compact, fast-spinning dwarf slowly crosses a giant galaxy nearly pole-on.",
    options: "",
    camera_distance: 6.3,
    initialize,
};

fn initialize(options: &[String]) -> Result<InitialScene, String> {
    require_no_options(SCENARIO.id, options)?;
    let giant_mass = 0.12;
    let dwarf_mass = 0.006;
    let tilt = 0.82;
    let roll = 0.12;
    // In the giant's disc coordinates, the dwarf starts above the disc and
    // heads almost along its normal. A slight outward velocity
    // offsets the giant's inward pull during the approach.
    let [giant, dwarf] = barycentric(
        [giant_mass, dwarf_mass],
        State {
            position: orient([0.05, 0.075, 1.9], tilt, roll),
            velocity: orient([0.018, 0.003, -0.10], tilt, roll),
        },
    );
    let groups = [
        Progenitor {
            mass: giant_mass,
            central: None,
            star_count: 500_000,
            halo_count: 768,
            halo_scale: 1.14,
            disc_scale: 0.90,
            tilt,
            roll,
            rotation: Rotation::Forward,
            tint: [1.0, 0.85, 0.68],
            center: giant.position,
            velocity: giant.velocity,
        },
        Progenitor {
            mass: dwarf_mass,
            central: None,
            star_count: 25_000,
            halo_count: 160,
            halo_scale: 0.12,
            disc_scale: 0.10,
            tilt: tilt + 87.0_f32.to_radians(),
            roll,
            rotation: Rotation::Forward,
            tint: [0.62, 0.84, 1.0],
            center: dwarf.position,
            velocity: dwarf.velocity,
        },
    ];
    Ok(seed_discs(&groups, 12_000, 0x4b51_20d1, 0xb752_98e3))
}
