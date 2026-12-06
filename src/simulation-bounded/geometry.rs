use std::f64::consts::PI;

pub(super) type Vector = [f64; 4];

pub(super) fn dot(a: Vector, b: Vector) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(super) fn scale(a: Vector, factor: f64) -> Vector {
    a.map(|x| x * factor)
}

pub(super) fn add(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] + b[i])
}

pub(super) fn length(a: Vector) -> f64 {
    dot(a, a).sqrt()
}

pub(super) fn tangent(at: Vector, vector: Vector) -> Vector {
    add(vector, scale(at, -dot(at, vector)))
}

// Positions are unit vectors. Velocities and arc lengths use simulation units.
pub(super) const ORIGIN: Vector = [0.0, 0.0, 0.0, 1.0];

pub(super) fn drift(at: Vector, velocity: Vector, elapsed: f64, radius: f64) -> (Vector, Vector) {
    let speed = length(velocity);
    if speed == 0.0 {
        return (at, velocity);
    }
    let direction = scale(velocity, speed.recip());
    let (sin, cos) = (speed * elapsed / radius).sin_cos();
    let next = add(scale(at, cos), scale(direction, sin));
    let next = scale(next, length(next).recip());
    let transported = add(scale(at, -speed * sin), scale(velocity, cos));
    (next, tangent(next, transported))
}

// Parallel transport along the short geodesic. Call only for non-antipodal pairs.
pub(super) fn transport(from: Vector, to: Vector, vector: Vector) -> Vector {
    let correction = dot(to, vector) / (1.0 + dot(from, to));
    add(vector, scale(add(from, to), -correction))
}

// Move a tangent vector with the same great-circle rotation as the body.
// This also works for steps longer than the distance to the antipode.
pub(super) fn carry(at: Vector, velocity: Vector, vector: Vector, elapsed: f64, radius: f64) -> Vector {
    let speed = length(velocity);
    if speed == 0.0 { return vector; }
    let direction = scale(velocity, speed.recip());
    let along = dot(vector, direction);
    let (sin, cos) = (speed * elapsed / radius).sin_cos();
    add(vector, scale(add(scale(direction, cos - 1.0), scale(at, -sin)), along))
}

pub(super) fn seed(xyz: [f64; 3], velocity: [f64; 3], radius: f64) -> (Vector, Vector) {
    let [x, y, z] = xyz;
    let [vx, vy, vz] = velocity;
    let offset = [x, y, z, 0.0];
    let distance = length(offset);
    let initial_velocity = [vx, vy, vz, 0.0];
    if distance == 0.0 {
        return (ORIGIN, initial_velocity);
    }
    let direction = scale(offset, distance.recip());
    let (sin, cos) = (distance / radius).sin_cos();
    let at = add(scale(ORIGIN, cos), scale(direction, sin));
    let radial = dot(initial_velocity, direction);
    let transverse = add(initial_velocity, scale(direction, -radial));
    // Differential of the exponential map. Preserve radial motion and scale
    // transverse motion by the ratio of spherical to flat wavefront radius.
    let velocity = add(
        scale(transverse, sin / (distance / radius)),
        scale(add(scale(direction, cos), scale(ORIGIN, -sin)), radial),
    );
    (at, velocity)
}

pub(super) fn separation(at: Vector, other: Vector) -> (Vector, f64) {
    let direction = tangent(at, other);
    let angle = length(direction).atan2(dot(at, other));
    (direction, angle)
}

pub(super) fn pair_acceleration(at: Vector, other: Vector, mass: f64, radius: f64) -> Vector {
    let cosine = dot(at, other).clamp(-1.0, 1.0);
    let direction = add(other, scale(at, -cosine));
    let sine = length(direction);
    // Integrating a point source minus the uniform mean density over a
    // geodesic ball gives the enclosed mass fraction in the numerator.
    let coefficient = if cosine >= 0.0 {
        let enclosed = if sine < 0.05 { (2.0 / 3.0) * sine.powi(3) }
        else { sine.atan2(cosine) - sine * cosine };
        let fraction = 1.0 - enclosed / PI;
        let softened = ((radius * sine).powi(2) + (f64::from(crate::simulation::SOFTENING) * cosine).powi(2)).sqrt();
        mass * fraction * (radius / softened) / (softened * softened)
    } else {
        // Evaluate the ratio near the antipode by its series to avoid
        // cancellation in delta - sin(delta) cos(delta).
        let delta = sine.atan2(-cosine);
        let ratio = if delta < 0.01 {
            (2.0 / 3.0 + delta * delta / 5.0) / PI
        } else {
            (delta + sine * cosine) / (PI * sine.powi(3))
        };
        (mass / radius) / radius * ratio
    };
    scale(direction, coefficient)
}

pub(super) fn cross(q: Vector, a: Vector, b: Vector) -> Vector {
    // The 4D determinant gives the oriented 3D cross product in q's tangent space.
    let det = |i: usize, j: usize, k: usize| {
        q[i] * (a[j] * b[k] - a[k] * b[j]) - q[j] * (a[i] * b[k] - a[k] * b[i])
            + q[k] * (a[i] * b[j] - a[j] * b[i])
    };
    [det(1, 2, 3), -det(0, 2, 3), det(0, 1, 3), -det(0, 1, 2)]
}

// Build a deterministic right-handed pair in the tangent space.
pub(super) fn basis(at: Vector) -> (Vector, Vector) {
    let mut axes = [0, 1, 2, 3];
    axes.sort_by(|&a, &b| at[a].abs().total_cmp(&at[b].abs()));
    let mut x = [0.0; 4];
    let mut y = [0.0; 4];
    x[axes[0]] = 1.0;
    y[axes[1]] = 1.0;
    let x = tangent(at, x);
    let x = scale(x, length(x).recip());
    let y = tangent(x, tangent(at, y));
    (x, scale(y, length(y).recip()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_motion_crosses_antipode_and_completes_loop() {
        let radius = 2.0;
        let velocity = [0.5, 0.0, 0.0, 0.0];
        let elapsed = 2.0 * PI * radius / velocity[0];
        let mut at = ORIGIN;
        let mut moving = velocity;
        for step in 1..=256 {
            (at, moving) = drift(at, moving, elapsed / 256.0, radius);
            assert!((length(at) - 1.0).abs() < 1e-12);
            assert!(dot(at, moving).abs() < 1e-12);
            if step == 128 {
                assert!(length(add(at, ORIGIN)) < 1e-12);
            }
        }
        assert!(length(add(at, scale(ORIGIN, -1.0))) < 1e-12);
        assert!(length(add(moving, scale(velocity, -1.0))) < 1e-12);
    }

    #[test]
    fn seed_velocity_matches_mapped_displacement() {
        let (at, velocity) = seed([2.0, 1.0, 0.0], [0.3, 0.2, -0.1], 3.0);
        let dt = 1e-6;
        let (next, _) = seed([2.0 + 0.3 * dt, 1.0 + 0.2 * dt, -0.1 * dt], [0.0; 3], 3.0);
        let derivative = scale(add(next, scale(at, -1.0)), 3.0 / dt);
        assert!(length(add(derivative, scale(velocity, -1.0))) < 1e-6);
    }

    #[test]
    fn gravity_has_the_softened_flat_limit_and_no_antipodal_singularity() {
        let radius = 100_000.0;
        let (other, _) = seed([0.7, 0.0, 0.0], [0.0; 3], radius);
        let expected = 0.7 / (0.7_f64.powi(2) + f64::from(crate::simulation::SOFTENING).powi(2)).powf(1.5);
        assert!((pair_acceleration(ORIGIN, other, 1.0, radius)[0] - expected).abs() < 1e-8);
        assert!(length(pair_acceleration(ORIGIN, scale(ORIGIN, -1.0), 1.0, 1.0)) < 1e-14);
        for offset in [1e-9, 1e-5, 0.01] {
            let (near, _) = seed([PI - offset, 0.0, 0.0], [0.0; 3], 1.0);
            let force = pair_acceleration(ORIGIN, near, 1.0, 1.0);
            assert!(force[0] > 0.0 && force[0] < offset);
        }
    }

    #[test]
    fn compact_binary_tracks_flat_reference_over_an_orbit() {
        let radius = 1_000.0;
        let distance = 1.0;
        let speed = (0.5 * distance * pair_acceleration(
            ORIGIN, seed([distance, 0.0, 0.0], [0.0; 3], radius).0, 1.0, radius,
        )[0]).sqrt();
        let period = PI * distance / speed;
        let dt = period / 1024.0;
        let (mut a, mut va) = seed([-0.5, 0.0, 0.0], [0.0, -speed, 0.0], radius);
        let (mut b, mut vb) = seed([0.5, 0.0, 0.0], [0.0, speed, 0.0], radius);
        for _ in 0..1024 {
            va = add(va, scale(pair_acceleration(a, b, 1.0, radius), dt));
            vb = add(vb, scale(pair_acceleration(b, a, 1.0, radius), dt));
            (a, va) = drift(a, va, dt, radius);
            (b, vb) = drift(b, vb, dt, radius);
        }
        assert!((a[0] * radius + 0.5).abs() < 0.01);
        assert!((a[1] * radius).abs() < 0.01);
        assert!((separation(a, b).1 * radius - distance).abs() < 0.01);
    }
}
