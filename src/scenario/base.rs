use super::{
    discs::{seed_discs, Progenitor, Rotation},
    Scenario,
};
use crate::simulation::InitialScene;

pub(super) static SCENARIO: Scenario = Scenario {
    id: "base",
    description: "Two rotating galaxies on a bound encounter.",
    options: "[--impact 0..1] (default: 0.23)",
    camera_distance: 3.65,
    initialize,
};

const STAR_COUNT: usize = 636_000;
const DEFAULT_IMPACT: f32 = 0.23;

fn initialize(options: &[String]) -> Result<InitialScene, String> {
    let impact = match options {
        [] => DEFAULT_IMPACT,
        [flag, value] if flag == "--impact" => value
            .parse::<f32>()
            .ok()
            .filter(|impact| (0.0..=1.0).contains(impact))
            .ok_or("--impact must be a number between 0 and 1")?,
        _ => return Err("Usage: galaxy [--scenario base] [--impact 0..1]".into()),
    };

    // Equal and opposite bulk momenta. The initial relative velocity is
    // below the two-body escape speed throughout the supported range.
    let separation = [3.45, -0.95, 0.85];
    let relative_velocity = [-0.080, 0.022 + 0.075 * impact, -0.020];
    let primary_mass = 0.057;
    let secondary_mass = primary_mass * 0.35 / 0.65;
    let total_mass = primary_mass + secondary_mass;
    // Allocating stars by galaxy mass keeps the mean stellar masses equal.
    let secondary_stars = (STAR_COUNT as f32 * (secondary_mass / total_mass)).round() as usize;
    let groups = [
        Progenitor {
            mass: primary_mass,
            central: None,
            star_count: STAR_COUNT - secondary_stars,
            halo_count: 512,
            halo_scale: 0.41,
            disc_scale: 0.34,
            tilt: 0.94,
            roll: 0.11,
            rotation: Rotation::Forward,
            tint: [1.0, 1.0, 0.91],
            center: separation.map(|axis| axis * -0.35),
            velocity: relative_velocity.map(|axis| axis * -0.35),
        },
        Progenitor {
            mass: secondary_mass,
            central: None,
            star_count: secondary_stars,
            halo_count: 384,
            halo_scale: 0.30,
            disc_scale: 0.24,
            tilt: 0.61,
            roll: -0.39,
            rotation: Rotation::Forward,
            tint: [0.79, 0.92, 1.0],
            center: separation.map(|axis| axis * 0.65),
            velocity: relative_velocity.map(|axis| axis * 0.65),
        },
    ];
    Ok(seed_discs(&groups, 12_000, 0x1995_cafe, 0x8f67_c244))
}
