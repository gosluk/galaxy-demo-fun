use super::{
    discs::{seed_discs, Progenitor, Rotation},
    parameters::scenario_parameters, Parameter, Scenario,
};
use crate::simulation::InitialScene;

pub(super) static SCENARIO: Scenario = Scenario {
    id: "base",
    description: "Two rotating galaxies on a bound encounter.",
    options: "[--impact 0..1] (default: 0.23) [--stellar-mass-limit 20..30] (default: 20)",
    camera_distance: 3.65,
    parameters: PARAMETERS,
    retention_radius: None,
    build,
};

scenario_parameters! {
    impact: f32 = Parameter::number("Encounter impact", 0.23, 0.0, 1.0, 0.05).flag("--impact");
    mass_limit: f32 = Parameter::number("Stellar mass cap (reference masses)", 20.0, 20.0, 30.0, 1.0).flag("--stellar-mass-limit");
    stars: usize = Parameter::count("Total stars", 636_000.0, 2000.0, 950_000.0, 10_000.0);
    primary_mass: f32 = Parameter::number("Primary galaxy mass", 0.057, 0.045, 0.11, 0.005);
    secondary_mass: f32 = Parameter::number("Secondary galaxy mass", 0.03069231, 0.022, 0.08, 0.005);
    primary_scale: f32 = Parameter::number("Primary disc scale", 0.34, 0.16, 0.75, 0.02);
    secondary_scale: f32 = Parameter::number("Secondary disc scale", 0.24, 0.12, 0.55, 0.02);
    separation_x: f32 = Parameter::number("Separation X", 3.45, 2.5, 4.0, 0.1);
    separation_y: f32 = Parameter::number("Separation Y", -0.95, -1.5, 0.5, 0.1);
    separation_z: f32 = Parameter::number("Separation Z", 0.85, -0.5, 1.5, 0.1);
    primary_tilt: f32 = Parameter::number("Primary tilt (rad)", 0.94, -3.14, 3.14, 0.1);
    secondary_tilt: f32 = Parameter::number("Secondary tilt (rad)", 0.61, -3.14, 3.14, 0.1);
    primary_rotation: usize = Parameter::choice("Primary rotation", 0.0, &["Forward", "Reverse"]);
    secondary_rotation: usize = Parameter::choice("Secondary rotation", 0.0, &["Forward", "Reverse"]);
}

fn build(values: &[f64]) -> InitialScene {
    let s = Settings::read(values);
    // Equal and opposite bulk momenta. The initial relative velocity is
    // below the two-body escape speed throughout the supported range.
    let separation = [s.separation_x, s.separation_y, s.separation_z];
    let relative_velocity = [-0.080, 0.022 + 0.075 * s.impact, -0.020];
    let primary_mass = s.primary_mass;
    let secondary_mass = s.secondary_mass;
    let total_mass = primary_mass + secondary_mass;
    let secondary_fraction = secondary_mass / total_mass;
    let primary_fraction = primary_mass / total_mass;
    // Allocating stars by galaxy mass keeps the mean stellar masses equal.
    let secondary_stars = (s.stars as f32 * secondary_fraction).round() as usize;
    let groups = [
        Progenitor {
            mass: primary_mass,
            central: None,
            star_count: s.stars - secondary_stars,
            halo_count: 512,
            halo_scale: 0.41,
            disc_scale: s.primary_scale,
            tilt: s.primary_tilt,
            roll: 0.11,
            rotation: Rotation::from_choice(s.primary_rotation),
            tint: [1.0, 1.0, 0.91],
            center: separation.map(|axis| axis * -secondary_fraction),
            velocity: relative_velocity.map(|axis| axis * -secondary_fraction),
        },
        Progenitor {
            mass: secondary_mass,
            central: None,
            star_count: secondary_stars,
            halo_count: 384,
            halo_scale: 0.30,
            disc_scale: s.secondary_scale,
            tilt: s.secondary_tilt,
            roll: -0.39,
            rotation: Rotation::from_choice(s.secondary_rotation),
            tint: [0.79, 0.92, 1.0],
            center: separation.map(|axis| axis * primary_fraction),
            velocity: relative_velocity.map(|axis| axis * primary_fraction),
        },
    ];
    let mut scene = seed_discs(&groups, 12_000, 0x1995_cafe, 0x8f67_c244);
    scene.prefer_stellar_mergers(s.mass_limit);
    scene
}
