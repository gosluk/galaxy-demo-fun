use super::{
    black_holes::spinning_hole,
    discs::{orient, seed_discs, CentralMass, Progenitor, Rotation},
    orbits::{barycentric, State},
    require_no_options, Scenario,
};
use crate::simulation::InitialScene;

pub(super) static SCENARIO: Scenario = Scenario {
    id: "active-galaxy",
    description: "Two tilted, jetting galaxies on a close collision course.",
    options: "",
    camera_distance: 5.5,
    initialize,
};

fn initialize(options: &[String]) -> Result<InitialScene, String> {
    require_no_options(SCENARIO.id, options)?;
    let primary_mass = 0.075;
    let companion_mass = 0.066;
    let primary_hole_mass = 0.10;
    let companion_hole_mass = 0.090;
    // Keep captures local so later inflow leaves steps available for jets.
    let capture_radius = 0.006;
    // The transverse velocity lets the stellar discs interpenetrate while
    // giving the nuclei angular momentum for a close passage.
    let [primary, companion] = barycentric(
        [primary_mass + primary_hole_mass, companion_mass + companion_hole_mass],
        State {
            position: [2.85, 0.22, 0.43],
            velocity: [-0.21, 0.157, 0.089],
        },
    );
    let galaxies = [
        Progenitor {
            mass: primary_mass,
            central: Some(CentralMass {
                mass: primary_hole_mass,
                disc_inner_radius: 0.18,
            }),
            star_count: 240_000,
            halo_count: 640,
            halo_scale: 0.62,
            disc_scale: 0.48,
            tilt: 1.44,
            roll: -0.16,
            rotation: Rotation::Forward,
            tint: [0.78, 0.89, 1.0],
            center: primary.position,
            velocity: primary.velocity,
        },
        Progenitor {
            mass: companion_mass,
            central: Some(CentralMass {
                mass: companion_hole_mass,
                disc_inner_radius: 0.17,
            }),
            star_count: 210_000,
            halo_count: 600,
            halo_scale: 0.57,
            disc_scale: 0.44,
            tilt: 1.23,
            roll: 1.0,
            rotation: Rotation::Forward,
            tint: [1.0, 0.87, 0.75],
            center: companion.position,
            velocity: companion.velocity,
        },
    ];
    let mut scene = seed_discs(&galaxies, 12_000, 0x56a0_db91, 0x9ebb_23fe);
    scene.set_capture_radius_at_mass(primary_hole_mass, capture_radius);
    scene.use_galactic_jets();
    let nuclei = [(primary, primary_hole_mass), (companion, companion_hole_mass)];
    for (galaxy, (orbit, mass)) in galaxies.iter().zip(nuclei) {
        let axis = orient([0.0, 0.0, 1.0], galaxy.tilt, galaxy.roll);
        scene.bodies.push(spinning_hole(&scene, orbit, mass, axis));
    }
    Ok(scene)
}
