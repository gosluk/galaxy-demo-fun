use super::{
    discs::{orient, seed_discs, Progenitor, Rotation},
    orbits::{barycentric, State},
    parameters::scenario_parameters, Parameter, Scenario,
};
use crate::simulation::InitialScene;

pub(super) static SCENARIO: Scenario = Scenario {
    id: "polar-encounter",
    description: "A compact, fast-spinning dwarf slowly crosses a giant galaxy nearly pole-on.",
    options: "",
    camera_distance: 6.3,
    parameters: PARAMETERS,
    retention_radius: None,
    build,
};

scenario_parameters! {
    giant_mass: f32 = Parameter::number("Giant mass", 0.12, 0.06, 0.24, 0.01);
    dwarf_mass: f32 = Parameter::number("Dwarf mass", 0.006, 0.002, 0.02, 0.001);
    giant_stars: usize = Parameter::count("Giant stars", 500_000.0, 1000.0, 850_000.0, 10_000.0);
    dwarf_stars: usize = Parameter::count("Dwarf stars", 25_000.0, 500.0, 100_000.0, 5000.0);
    giant_scale: f32 = Parameter::number("Giant disc scale", 0.90, 0.5, 1.4, 0.05);
    dwarf_scale: f32 = Parameter::number("Dwarf disc scale", 0.10, 0.04, 0.20, 0.01);
    disc_angle: f32 = Parameter::number("Angle between discs (°)", 87.0, 30.0, 150.0, 1.0);
    height: f32 = Parameter::number("Dwarf starting height", 1.9, 1.0, 4.0, 0.1);
    speed_x: f32 = Parameter::number("Relative speed X (giant frame)", 0.018, -0.04, 0.04, 0.005);
    speed_y: f32 = Parameter::number("Relative speed Y (giant frame)", 0.003, -0.04, 0.04, 0.005);
    speed_z: f32 = Parameter::number("Relative speed Z (giant frame)", -0.10, -0.22, -0.03, 0.01);
    giant_spin: f32 = Parameter::number("Giant disc rotation multiplier", 1.0, 0.5, 1.35, 0.05);
    dwarf_spin: f32 = Parameter::number("Dwarf disc rotation multiplier", 1.0, 0.5, 1.35, 0.05);
}

fn build(values: &[f64]) -> InitialScene {
    let s = Settings::read(values);
    let giant_mass = s.giant_mass;
    let dwarf_mass = s.dwarf_mass;
    let tilt = 0.82;
    let roll = 0.12;
    // In the giant's disc coordinates, the dwarf starts above the disc and
    // heads almost along its normal. A slight outward velocity
    // offsets the giant's inward pull during the approach.
    let [giant, dwarf] = barycentric(
        [giant_mass, dwarf_mass],
        State {
            position: orient([0.05, 0.075, s.height], tilt, roll),
            velocity: orient([s.speed_x, s.speed_y, s.speed_z], tilt, roll),
        },
    );
    let groups = [
        Progenitor {
            mass: giant_mass,
            central: None,
            star_count: s.giant_stars,
            halo_count: 768,
            halo_scale: 1.14,
            disc_scale: s.giant_scale,
            tilt,
            roll,
            rotation: Rotation::ForwardAt(s.giant_spin),
            tint: [1.0, 0.85, 0.68],
            center: giant.position,
            velocity: giant.velocity,
        },
        Progenitor {
            mass: dwarf_mass,
            central: None,
            star_count: s.dwarf_stars,
            halo_count: 160,
            halo_scale: 0.12,
            disc_scale: s.dwarf_scale,
            tilt: tilt + s.disc_angle.to_radians(),
            roll,
            rotation: Rotation::ForwardAt(s.dwarf_spin),
            tint: [0.62, 0.84, 1.0],
            center: dwarf.position,
            velocity: dwarf.velocity,
        },
    ];
    seed_discs(&groups, 12_000, 0x4b51_20d1, 0xb752_98e3)
}
