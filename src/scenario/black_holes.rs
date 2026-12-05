use super::orbits::State;
use crate::simulation::{Body, InitialScene};

pub(super) const JET_PROFILES: &[&str] = &["Standard", "Prominent", "Galactic"];

pub(super) fn select_jets(scene: &mut InitialScene, profile: usize) {
    match profile {
        1 => scene.use_prominent_jets(),
        2 => scene.use_galactic_jets(),
        _ => {}
    }
}

pub(super) fn spin_axis(azimuth: f32, elevation: f32) -> [f32; 3] {
    let (y, x) = azimuth.to_radians().sin_cos();
    let (z, plane) = elevation.to_radians().sin_cos();
    [x * plane, y * plane, z]
}

pub(super) fn spinning_hole(scene: &InitialScene, orbit: State, mass: f32, axis: [f32; 3], spin_fraction: f32) -> Body {
    let radius = scene.capture_radius(mass);
    let mut hole = Body::new(orbit.position, orbit.velocity, mass);
    hole.velocity_radius[3] = -radius;
    hole.kind = crate::simulation::BLACK_HOLE;
    hole.base_radius = scene.horizon_radius(mass);
    // Built-in jetting systems start with a supply of magnetized plasma.
    hole.activity = 0.8;
    let magnitude = spin_fraction * mass * (0.5 * mass * hole.base_radius).sqrt();
    let [x, y, z] = axis;
    let scale = magnitude / x.hypot(y).hypot(z);
    hole.spin = [x * scale, y * scale, z * scale];
    hole
}
