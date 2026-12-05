use super::{
    black_holes::{select_jets, spinning_hole, JET_PROFILES},
    discs::{orient, seed_discs, CentralMass, Progenitor, Rotation},
    orbits::{barycentric, State},
    parameters::scenario_parameters, Parameter, Scenario,
};
use crate::simulation::InitialScene;

pub(super) static SCENARIO: Scenario = Scenario {
    id: "active-galaxy",
    description: "Two tilted, jetting galaxies on a close collision course.",
    options: "",
    camera_distance: 5.5,
    parameters: PARAMETERS,
    retention_radius: None,
    build,
};

scenario_parameters! {
    primary_mass: f32 = Parameter::number("Primary galaxy mass", 0.075, 0.04, 0.15, 0.005);
    companion_mass: f32 = Parameter::number("Companion galaxy mass", 0.066, 0.04, 0.15, 0.005);
    primary_stars: usize = Parameter::count("Primary stars", 240_000.0, 1000.0, 450_000.0, 10000.0);
    companion_stars: usize = Parameter::count("Companion stars", 210_000.0, 1000.0, 450_000.0, 10000.0);
    primary_scale: f32 = Parameter::number("Primary disc scale", 0.48, 0.25, 0.85, 0.02);
    companion_scale: f32 = Parameter::number("Companion disc scale", 0.44, 0.25, 0.85, 0.02);
    primary_gap: f32 = Parameter::number("Primary inner disc radius", 0.18, 0.06, 0.35, 0.01);
    companion_gap: f32 = Parameter::number("Companion inner disc radius", 0.17, 0.06, 0.35, 0.01);
    primary_tilt: f32 = Parameter::number("Primary tilt (rad)", 1.44, -3.14, 3.14, 0.1);
    companion_tilt: f32 = Parameter::number("Companion tilt (rad)", 1.23, -3.14, 3.14, 0.1);
    primary_roll: f32 = Parameter::number("Primary roll (rad)", -0.16, -3.14, 3.14, 0.1);
    companion_roll: f32 = Parameter::number("Companion roll (rad)", 1.0, -3.14, 3.14, 0.1);
    x: f32 = Parameter::number("Relative position X", 2.85, 1.8, 5.0, 0.1);
    y: f32 = Parameter::number("Relative position Y", 0.22, -0.8, 0.8, 0.05);
    z: f32 = Parameter::number("Relative position Z", 0.43, -0.8, 0.8, 0.05);
    vx: f32 = Parameter::number("Relative velocity X", -0.21, -0.4, -0.2, 0.02);
    vy: f32 = Parameter::number("Relative velocity Y", 0.157, -0.22, 0.22, 0.02);
    vz: f32 = Parameter::number("Relative velocity Z", 0.089, -0.22, 0.22, 0.02);
    primary_hole_mass: f32 = Parameter::number("Primary black hole mass", 0.10, 0.05, 0.25, 0.01);
    companion_hole_mass: f32 = Parameter::number("Companion black hole mass", 0.09, 0.05, 0.25, 0.01);
    capture_radius: f32 = Parameter::number("Primary hole capture radius", 0.006, 0.0005, 0.01, 0.0005);
    jets: usize = Parameter::choice("Jet profile", 2.0, JET_PROFILES);
}

fn build(values: &[f64]) -> InitialScene {
    let s = Settings::read(values);
    let primary_mass = s.primary_mass;
    let companion_mass = s.companion_mass;
    let primary_hole_mass = s.primary_hole_mass;
    let companion_hole_mass = s.companion_hole_mass;
    // Keep captures local so later inflow leaves steps available for jets.
    let capture_radius = s.capture_radius;
    // The transverse velocity lets the stellar discs interpenetrate while
    // giving the nuclei angular momentum for a close passage.
    let [primary, companion] = barycentric(
        [primary_mass + primary_hole_mass, companion_mass + companion_hole_mass],
        State {
            position: [s.x, s.y, s.z],
            velocity: [s.vx, s.vy, s.vz],
        },
    );
    let galaxies = [
        Progenitor {
            mass: primary_mass,
            central: Some(CentralMass {
                mass: primary_hole_mass,
                disc_inner_radius: s.primary_gap,
            }),
            star_count: s.primary_stars,
            halo_count: 640,
            halo_scale: 0.62,
            disc_scale: s.primary_scale,
            tilt: s.primary_tilt,
            roll: s.primary_roll,
            rotation: Rotation::Forward,
            tint: [0.78, 0.89, 1.0],
            center: primary.position,
            velocity: primary.velocity,
        },
        Progenitor {
            mass: companion_mass,
            central: Some(CentralMass {
                mass: companion_hole_mass,
                disc_inner_radius: s.companion_gap,
            }),
            star_count: s.companion_stars,
            halo_count: 600,
            halo_scale: 0.57,
            disc_scale: s.companion_scale,
            tilt: s.companion_tilt,
            roll: s.companion_roll,
            rotation: Rotation::Forward,
            tint: [1.0, 0.87, 0.75],
            center: companion.position,
            velocity: companion.velocity,
        },
    ];
    let mut scene = seed_discs(&galaxies, 12_000, 0x56a0_db91, 0x9ebb_23fe);
    scene.set_capture_radius_at_mass(primary_hole_mass, capture_radius);
    select_jets(&mut scene, s.jets);
    let nuclei = [(primary, primary_hole_mass), (companion, companion_hole_mass)];
    for (galaxy, (orbit, mass)) in galaxies.iter().zip(nuclei) {
        let axis = orient([0.0, 0.0, 1.0], galaxy.tilt, galaxy.roll);
        scene.bodies.push(spinning_hole(&scene, orbit, mass, axis, 0.45));
    }
    scene
}
