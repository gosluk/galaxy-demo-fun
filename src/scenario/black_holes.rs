use super::orbits::State;
use crate::simulation::{Body, InitialScene};

pub(super) fn spinning_hole(scene: &InitialScene, orbit: State, mass: f32, axis: [f32; 3]) -> Body {
    let radius = scene.capture_radius(mass);
    let mut hole = Body::new(orbit.position, orbit.velocity, mass);
    hole.velocity_radius[3] = -radius;
    let magnitude = 0.45 * (0.4 * mass * radius) * (mass / radius).sqrt();
    let [x, y, z] = axis;
    let scale = magnitude / x.hypot(y).hypot(z);
    hole.spin = [x * scale, y * scale, z * scale, 0.0];
    hole
}
