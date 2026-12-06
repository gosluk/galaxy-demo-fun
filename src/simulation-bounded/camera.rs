use super::geometry::{add, dot, length, scale, seed, separation, tangent, Vector};

pub(crate) struct Camera {
    at: Vector,
    axes: [Vector; 3],
    radius: f64,
    distance: f64,
    pivot: Option<Vector>,
}

impl Camera {
    pub fn new(radius: f64, distance: f64) -> Self {
        let distance = distance.min(0.95 * std::f64::consts::PI * radius);
        let (at, forward) = seed([0.0, 0.0, -distance], [0.0, 0.0, 1.0], radius);
        Self { at, axes: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], forward], radius, distance, pivot: None }
    }

    pub fn turn(&mut self, right: f64, down: f64) {
        let angle = right.hypot(down);
        if angle > 0.0 {
            let [x, y, forward] = self.axes;
            let direction = scale(add(scale(x, right), scale(y, down)), angle.recip());
            for axis in &mut self.axes {
                *axis = rotate(*axis, forward, direction, angle);
            }
        }
    }

    pub fn translate(&mut self, right: f64, down: f64, forward: f64) {
        let distance = right.hypot(down).hypot(forward);
        if distance > 0.0 {
            let direction = scale(
                add(add(scale(self.axes[0], right), scale(self.axes[1], down)), scale(self.axes[2], forward)),
                distance.recip(),
            );
            self.rotate_frame(self.at, direction, distance / self.radius);
        }
    }

    pub fn orbit(&mut self, target: Vector, right: f64, down: f64) {
        let radial = tangent(target, self.at);
        if length(radial) < 1e-8 {
            return;
        }
        let radial = scale(radial, length(radial).recip());
        self.aim(target);
        let angle = right.hypot(down);
        if angle > 0.0 {
            let direction = add(scale(self.axes[0], right), scale(self.axes[1], down));
            let direction = tangent(radial, tangent(target, direction));
            if length(direction) > 1e-10 {
                self.rotate_frame(radial, scale(direction, length(direction).recip()), angle);
            }
        }
    }

    pub fn aim(&mut self, at: Vector) {
        let direction = tangent(self.at, at);
        let [right, down, forward] = self.axes.map(|axis| dot(axis, direction));
        let transverse = right.hypot(down);
        if transverse > 1e-9 {
            let angle = transverse.atan2(forward) / transverse;
            self.turn(right * angle, down * angle);
        } else if forward < -1e-9 {
            self.turn(std::f64::consts::PI, 0.0);
        }
    }

    pub fn view(&self) -> crate::camera::View {
        crate::camera::View {
            position: self.at.map(|x| x as f32),
            axes: self.axes.map(|axis| axis.map(|x| x as f32)),
        }
    }

    pub fn reset_orbit(&mut self) {
        self.pivot = None;
    }

    pub fn update(&mut self, dt: f64, fast_dt: f64, follow_scale: Option<f64>, focus: Option<Vector>,
        directions: Option<[f32; 2]>, movement: [f32; 3],
    ) {
        let [x, y, z] = movement.map(f64::from);
        let target = focus.unwrap_or(super::geometry::ORIGIN);
        if let Some([azimuth, elevation]) = directions {
            let pivot = if follow_scale.is_some() {
                target
            } else {
                *self.pivot.get_or_insert_with(|| {
                    super::geometry::drift(self.at, self.axes[2], 2.0_f64.min(2.9 * self.radius), self.radius).0
                })
            };
            let azimuth = f64::from(azimuth);
            let elevation = f64::from(elevation);
            let step = fast_dt * 0.85 / azimuth.hypot(elevation).max(1.0);
            self.orbit(pivot, azimuth * step, -elevation * step);
            if follow_scale.is_none() {
                let current = separation(self.at, pivot).1 * self.radius;
                let floor = 0.12_f64.min(0.25 * self.radius);
                let shift = z.max(-(2.9 * self.radius - current).max(0.0)).min((current - floor).max(0.0));
                self.translate(0.0, 0.0, shift);
            }
        } else if follow_scale.is_some() {
            self.aim(target);
        } else {
            self.translate(x, y, z);
        }
        if let Some(scale) = follow_scale {
            let current = separation(self.at, target).1 * self.radius;
            let floor = 0.12_f64.min(0.25 * self.radius).min(self.distance);
            let limit = 0.95 * std::f64::consts::PI * self.radius;
            let distance = (self.distance * scale).clamp(floor, limit);
            self.translate(0.0, 0.0, (current - distance) * (1.0 - (-6.0 * dt).exp()));
        }
    }

    fn rotate_frame(&mut self, from: Vector, toward: Vector, angle: f64) {
        self.at = rotate(self.at, from, toward, angle);
        for axis in &mut self.axes {
            *axis = rotate(*axis, from, toward, angle);
        }
        self.at = scale(self.at, length(self.at).recip());
        // Keep the transported frame orthonormal after long runs.
        for axis in 0..3 {
            let mut vector = tangent(self.at, self.axes[axis]);
            for previous in &self.axes[..axis] {
                vector = tangent(*previous, vector);
            }
            self.axes[axis] = scale(vector, length(vector).recip());
        }
    }
}

fn rotate(vector: Vector, from: Vector, toward: Vector, angle: f64) -> Vector {
    let (sin, cos) = angle.sin_cos();
    let a = dot(vector, from);
    let b = dot(vector, toward);
    add(vector, add(scale(from, a * (cos - 1.0) - b * sin), scale(toward, a * sin + b * (cos - 1.0))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation_bounded::geometry::ORIGIN;
    use std::f64::consts::PI;

    #[test]
    fn camera_transports_its_frame_through_a_full_loop() {
        let mut camera = Camera::new(2.0, 0.0);
        let axes = camera.axes;
        for _ in 0..128 {
            camera.translate(0.0, 0.0, 4.0 * PI / 256.0);
        }
        assert!(length(add(camera.at, ORIGIN)) < 1e-12);
        for _ in 0..128 {
            camera.translate(0.0, 0.0, 4.0 * PI / 256.0);
        }
        assert!(length(add(camera.at, scale(ORIGIN, -1.0))) < 1e-12);
        for (actual, expected) in camera.axes.into_iter().zip(axes) {
            assert!(length(add(actual, scale(expected, -1.0))) < 1e-12);
        }
    }

    #[test]
    fn orbit_preserves_distance_and_keeps_target_in_view() {
        let mut camera = Camera::new(5.0, 3.0);
        for _ in 0..50 {
            camera.orbit(ORIGIN, 0.14, -0.07);
            let (direction, angle) = separation(camera.at, ORIGIN);
            assert!((angle * camera.radius - 3.0).abs() < 1e-12);
            assert!(dot(camera.axes[2], scale(direction, length(direction).recip())) > 0.99999);
        }
    }
}
