use super::{
    discs::{seed_discs, Progenitor, Rotation},
    orbits::{barycentric, State},
    parameters::scenario_parameters, Parameter, Scenario,
};
use crate::simulation::InitialScene;

pub(super) static SCENARIO: Scenario = Scenario {
    id: "triple-encounter",
    description: "Two counter-rotating galaxies collide before a distant giant arrives.",
    options: "",
    camera_distance: 4.8,
    parameters: PARAMETERS,
    retention_radius: Some(300.0),
    build,
};

scenario_parameters! {
    first_mass: f32 = Parameter::number("First galaxy mass", 0.036, 0.02, 0.08, 0.005);
    second_mass: f32 = Parameter::number("Second galaxy mass", 0.038, 0.02, 0.08, 0.005);
    first_stars: usize = Parameter::count("First galaxy stars", 138_000.0, 1000.0, 200_000.0, 5000.0);
    second_stars: usize = Parameter::count("Second galaxy stars", 146_000.0, 1000.0, 200_000.0, 5000.0);
    first_scale: f32 = Parameter::number("First disc scale", 0.37, 0.18, 0.65, 0.025);
    second_scale: f32 = Parameter::number("Second disc scale", 0.39, 0.18, 0.65, 0.025);
    first_tilt: f32 = Parameter::number("First tilt (rad)", -0.22, -3.14, 3.14, 0.1);
    second_tilt: f32 = Parameter::number("Second tilt (rad)", 1.23, -3.14, 3.14, 0.1);
    x: f32 = Parameter::number("Pair relative position X", 2.48, 1.5, 4.5, 0.1);
    y: f32 = Parameter::number("Pair relative position Y", -0.28, -0.7, 0.7, 0.05);
    z: f32 = Parameter::number("Pair relative position Z", 0.40, -0.7, 0.7, 0.05);
    vx: f32 = Parameter::number("Pair relative velocity X", -0.152, -0.3, -0.08, 0.02);
    vy: f32 = Parameter::number("Pair relative velocity Y", 0.052, -0.08, 0.08, 0.01);
    vz: f32 = Parameter::number("Pair relative velocity Z", -0.020, -0.08, 0.08, 0.01);
    giant_mass: f32 = Parameter::number("Distant giant mass", 0.12, 0.08, 0.25, 0.01);
    giant_stars: usize = Parameter::count("Distant giant stars", 460_000.0, 1000.0, 550_000.0, 10000.0);
    giant_scale: f32 = Parameter::number("Distant giant disc scale", 0.84, 0.4, 1.4, 0.025);
    giant_x: f32 = Parameter::number("Distant giant position X", 6.8, 3.0, 15.0, 0.5);
    giant_y: f32 = Parameter::number("Distant giant position Y", -1.8, -8.0, 8.0, 0.5);
    giant_z: f32 = Parameter::number("Distant giant position Z", 12.0, 6.0, 20.0, 0.5);
    giant_speed: f32 = Parameter::number("Distant giant approach speed", 0.035, 0.001, 0.12, 0.005);
    first_rotation: usize = Parameter::choice("First disc rotation", 0.0, &["Forward", "Reverse"]);
    second_rotation: usize = Parameter::choice("Second disc rotation", 1.0, &["Forward", "Reverse"]);
}

fn build(values: &[f64]) -> InitialScene {
    let s = Settings::read(values);
    let first_mass = s.first_mass;
    let second_mass = s.second_mass;
    let [first, second] = barycentric(
        [first_mass, second_mass],
        State {
            position: [s.x, s.y, s.z],
            velocity: [s.vx, s.vy, s.vz],
        },
    );
    let giant_start = [s.giant_x, s.giant_y, s.giant_z];
    let encounter = [0.70, -0.20, 0.10];
    // Give the distant giant a slow inward drift and let gravity pull it in.
    let direction: [f32; 3] = std::array::from_fn(|axis| encounter[axis] - giant_start[axis]);
    let distance = direction.iter().map(|component| component * component).sum::<f32>().sqrt();
    let giant_velocity = direction.map(|component| component * (s.giant_speed / distance));
    let galaxies = [
        Progenitor {
            mass: first_mass,
            central: None,
            star_count: s.first_stars,
            halo_count: 384,
            halo_scale: 0.54,
            disc_scale: s.first_scale,
            tilt: s.first_tilt,
            roll: -0.07,
            rotation: Rotation::from_choice(s.first_rotation),
            tint: [1.0, 0.92, 0.78],
            center: first.position,
            velocity: first.velocity,
        },
        Progenitor {
            mass: second_mass,
            central: None,
            star_count: s.second_stars,
            halo_count: 384,
            halo_scale: 0.56,
            disc_scale: s.second_scale,
            tilt: s.second_tilt,
            roll: 0.45,
            rotation: Rotation::from_choice(s.second_rotation),
            tint: [0.78, 0.89, 1.0],
            center: second.position,
            velocity: second.velocity,
        },
        Progenitor {
            mass: s.giant_mass,
            central: None,
            star_count: s.giant_stars,
            halo_count: 1_024,
            halo_scale: 1.15,
            disc_scale: s.giant_scale,
            tilt: 0.74,
            roll: -0.30,
            rotation: Rotation::Forward,
            tint: [1.0, 0.88, 0.84],
            center: giant_start,
            velocity: giant_velocity,
        },
    ];
    seed_discs(&galaxies, 12_000, 0xef82_9134, 0x32a7_42d7)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::{Body, StarRetention};

    fn projected_angular_momentum(group: &[Body]) -> f64 {
        let mut mass = 0.0;
        let mut position = [0.0; 2];
        let mut momentum = [0.0; 2];
        let mut angular = 0.0;
        for star in group.iter().filter(|body| body.velocity_radius[3] > 0.0) {
            let [x, y, _, m] = star.position_mass.map(f64::from);
            let [vx, vy, _, _] = star.velocity_radius.map(f64::from);
            mass += m;
            position[0] += m * x;
            position[1] += m * y;
            momentum[0] += m * vx;
            momentum[1] += m * vy;
            angular += m * (x * vy - y * vx);
        }
        angular - (position[0] * momentum[1] - position[1] * momentum[0]) / mass
    }

    #[test]
    fn close_discs_rotate_in_opposite_directions_in_the_starting_view() {
        let scene = SCENARIO.initial_scene(&SCENARIO.defaults()).unwrap();
        let (first, others) = scene.bodies.split_at(138_384);
        let second = &others[..146_384];
        assert!(projected_angular_momentum(first) > 0.0);
        assert!(projected_angular_momentum(second) < 0.0);
        assert_eq!(scene.star_retention, StarRetention::Radius(300.0));
    }
}
