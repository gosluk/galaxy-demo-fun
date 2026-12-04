use super::{
    discs::{seed_discs, Progenitor, Rotation},
    orbits::{barycentric, State},
    require_no_options, Scenario,
};
use crate::simulation::{InitialScene, StarRetention};

pub(super) static SCENARIO: Scenario = Scenario {
    id: "triple-encounter",
    description: "Two counter-rotating galaxies collide before a distant giant arrives.",
    options: "",
    camera_distance: 4.8,
    initialize,
};

fn initialize(options: &[String]) -> Result<InitialScene, String> {
    require_no_options(SCENARIO.id, options)?;
    let first_mass = 0.036;
    let second_mass = 0.038;
    let [first, second] = barycentric(
        [first_mass, second_mass],
        State {
            position: [2.48, -0.28, 0.40],
            velocity: [-0.152, 0.052, -0.020],
        },
    );
    let giant_start = [6.8, -1.8, 12.0];
    let encounter = [0.70, -0.20, 0.10];
    // Give the distant giant a slow inward drift and let gravity pull it in.
    let direction: [f32; 3] = std::array::from_fn(|axis| encounter[axis] - giant_start[axis]);
    let distance = direction.iter().map(|component| component * component).sum::<f32>().sqrt();
    let giant_velocity = direction.map(|component| component * (0.035 / distance));
    let galaxies = [
        Progenitor {
            mass: first_mass,
            central: None,
            star_count: 138_000,
            halo_count: 384,
            halo_scale: 0.54,
            disc_scale: 0.37,
            tilt: -0.22,
            roll: -0.07,
            rotation: Rotation::Forward,
            tint: [1.0, 0.92, 0.78],
            center: first.position,
            velocity: first.velocity,
        },
        Progenitor {
            mass: second_mass,
            central: None,
            star_count: 146_000,
            halo_count: 384,
            halo_scale: 0.56,
            disc_scale: 0.39,
            tilt: 1.23,
            roll: 0.45,
            rotation: Rotation::Reverse,
            tint: [0.78, 0.89, 1.0],
            center: second.position,
            velocity: second.velocity,
        },
        Progenitor {
            mass: 0.12,
            central: None,
            star_count: 460_000,
            halo_count: 1_024,
            halo_scale: 1.15,
            disc_scale: 0.84,
            tilt: 0.74,
            roll: -0.30,
            rotation: Rotation::Forward,
            tint: [1.0, 0.88, 0.84],
            center: giant_start,
            velocity: giant_velocity,
        },
    ];
    let mut scene = seed_discs(&galaxies, 12_000, 0xef82_9134, 0x32a7_42d7);
    scene.star_retention = StarRetention::Radius(300.0);
    Ok(scene)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::Body;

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
        let scene = initialize(&[]).unwrap();
        let (first, others) = scene.bodies.split_at(138_384);
        let second = &others[..146_384];
        assert!(projected_angular_momentum(first) > 0.0);
        assert!(projected_angular_momentum(second) < 0.0);
        assert_eq!(scene.star_retention, StarRetention::Radius(300.0));
    }
}
