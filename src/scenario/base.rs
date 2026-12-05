use super::{
    discs::{seed_discs, Progenitor, Rotation},
    Scenario,
};
use crate::simulation::InitialScene;

pub(super) static SCENARIO: Scenario = Scenario {
    id: "base",
    description: "Two rotating galaxies on a bound encounter.",
    options: "[--impact 0..1] (default: 0.23) [--stellar-mass-limit 20..30] (default: 20)",
    camera_distance: 3.65,
    initialize,
};

const STAR_COUNT: usize = 636_000;
const DEFAULT_IMPACT: f32 = 0.23;
const DEFAULT_STELLAR_MASS_LIMIT: f32 = 20.0;

fn initialize(options: &[String]) -> Result<InitialScene, String> {
    let mut impact = None;
    let mut mass_limit = None;
    for option in options.chunks(2) {
        let [flag, value] = option else { return Err(format!("{} requires a value", option[0])); };
        let (setting, range) = match flag.as_str() {
            "--impact" => (&mut impact, 0.0..=1.0),
            "--stellar-mass-limit" => (&mut mass_limit, 20.0..=30.0),
            _ => return Err(format!("Unknown base scenario option {flag:?}")),
        };
        if setting.is_some() { return Err(format!("{flag} can only be specified once")); }
        *setting = Some(value.parse::<f32>().ok().filter(|value| range.contains(value))
            .ok_or_else(|| format!("{flag} requires a number between {} and {}", range.start(), range.end()))?);
    }
    let impact = impact.unwrap_or(DEFAULT_IMPACT);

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
    let mut scene = seed_discs(&groups, 12_000, 0x1995_cafe, 0x8f67_c244);
    scene.prefer_stellar_mergers(mass_limit.unwrap_or(DEFAULT_STELLAR_MASS_LIMIT));
    Ok(scene)
}
