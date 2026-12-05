use super::orbits::State;
use crate::simulation::{Body, InitialScene};

pub(super) fn spinning_hole(scene: &InitialScene, orbit: State, mass: f32, axis: [f32; 3]) -> Body {
    let radius = scene.capture_radius(mass);
    let mut hole = Body::new(orbit.position, orbit.velocity, mass);
    hole.velocity_radius[3] = -radius;
    hole.kind = crate::simulation::BLACK_HOLE;
    hole.base_radius = scene.horizon_radius(mass);
    // Built-in jetting systems start with a supply of magnetized plasma.
    hole.activity = 0.8;
    // Match black_hole_spin_limit so seeded holes have 45% of the spin limit.
    let magnitude = 0.45 * mass * (0.5 * mass * hole.base_radius).sqrt();
    let [x, y, z] = axis;
    let scale = magnitude / x.hypot(y).hypot(z);
    hole.spin = [x * scale, y * scale, z * scale];
    hole
}
