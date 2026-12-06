use winit::{dpi::PhysicalPosition, event::MouseScrollDelta, keyboard::KeyCode};

mod follow;

pub use follow::{Framing, MassReadback};

const FOCAL_LENGTH: f32 = 580.0;
const FAST_MOVEMENT: f32 = 3.0;
const MANUAL_ORBIT_DISTANCE: f32 = 2.0;

pub struct View {
    pub position: [f32; 3],
    // World-space vectors for camera right, down, and forward, in this order.
    pub axes: [[f32; 3]; 3],
}

#[derive(Clone, Copy)]
pub struct Projection {
    pub viewport: [f32; 2],
    pub clip_per_unit: [f32; 2],
    pub sprite_scale: f32,
}

impl Projection {
    pub fn new(viewport: [f32; 2]) -> Self {
        let [width, height] = viewport;
        let sprite_scale = (width / 960.0).min(height / 640.0);
        let focal = 2.0 * FOCAL_LENGTH * sprite_scale;
        Self {
            viewport,
            clip_per_unit: [focal / width, focal / height],
            sprite_scale,
        }
    }
}

const ORBIT_DIRECTIONS: [(&str, i32, i32); 8] = [
    ("a", -1, 0),
    ("d", 1, 0),
    ("w", 0, 1),
    ("s", 0, -1),
    ("q", -1, 1),
    ("e", 1, 1),
    ("z", -1, -1),
    ("c", 1, -1),
];

pub struct Camera {
    axes: [[f32; 3]; 3],
    following: bool,
    position: [f32; 3],
    keys: [bool; 6],
    orbit_keys: [bool; ORBIT_DIRECTIONS.len()],
    numpad_orbit: [bool; ORBIT_DIRECTIONS.len()],
    orbit_center: [f32; 3],
    orbit_radius: Option<f32>,
    dragging: bool,
    previous: Option<PhysicalPosition<f64>>,
}

impl Camera {
    pub fn new(distance: f32) -> Self {
        Self {
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            following: false,
            position: [0.0, 0.0, -distance],
            keys: [false; 6],
            orbit_keys: [false; ORBIT_DIRECTIONS.len()],
            numpad_orbit: [false; ORBIT_DIRECTIONS.len()],
            orbit_center: [0.0; 3],
            orbit_radius: None,
            dragging: false,
            previous: None,
        }
    }

    pub fn view(&self) -> View {
        View { position: self.position, axes: self.axes }
    }

    pub fn tracking_mass(&self) -> bool {
        self.following
    }

    pub fn following(&self) -> bool {
        self.following
    }

    pub fn toggle_follow(&mut self) {
        self.following = !self.following;
        self.orbit_radius = None;
    }

    pub fn clear_held_input(&mut self) {
        self.set_dragging(false);
        self.keys.fill(false);
        self.stop_orbit();
    }

    pub fn set_dragging(&mut self, pressed: bool) {
        self.dragging = pressed;
        self.previous = None;
    }

    pub fn scroll(&mut self, delta: MouseScrollDelta, fast: bool) {
        let amount = match delta {
            MouseScrollDelta::LineDelta(_, y) => y,
            MouseScrollDelta::PixelDelta(pos) => (pos.y / 80.0) as f32,
        };
        if amount != 0.0 {
            self.following = false;
            self.stop_orbit();
            self.translate(0.0, 0.0, amount * 0.24 * if fast { FAST_MOVEMENT } else { 1.0 });
        }
    }

    fn turn(&mut self, horizontal: f32, vertical: f32) {
        let angle = horizontal.hypot(vertical);
        if angle == 0.0 { return; }

        // Rotate the whole camera frame in the plane of forward and the requested
        // direction. Carrying the frame through the poles keeps the view continuous.
        let [right, down, forward] = self.axes;
        let x = horizontal / angle;
        let y = vertical / angle;
        let tangent: [f32; 3] = std::array::from_fn(|i| x * right[i] + y * down[i]);
        let (sin, cos) = angle.sin_cos();
        let new_forward = unit(std::array::from_fn(|i| cos * forward[i] + sin * tangent[i]));
        let new_down = std::array::from_fn(|i| down[i] + y * ((cos - 1.0) * tangent[i] - sin * forward[i]));
        let new_right = unit(cross(new_down, new_forward));
        self.axes = [new_right, cross(new_forward, new_right), new_forward];
    }

    fn aim(&mut self, direction: [f32; 3]) {
        let [right, down, forward] = self.axes;
        let x = dot(direction, right);
        let y = dot(direction, down);
        let sideways = x.hypot(y);
        let along = dot(direction, forward);
        if sideways > 1e-6 {
            let scale = sideways.atan2(along) / sideways;
            self.turn(x * scale, y * scale);
        } else if along < 0.0 {
            self.turn(std::f32::consts::PI, 0.0);
        }
    }

    fn translate(&mut self, right: f32, down: f32, forward: f32) {
        for (axis, amount) in self.axes.iter().zip([right, down, forward]) {
            for (coordinate, component) in self.position.iter_mut().zip(axis) {
                *coordinate += amount * component;
            }
        }
    }

    fn ease_to(&mut self, target: [f32; 3], dt: f32) {
        let blend = 1.0 - (-6.0 * dt).exp();
        for (position, target) in self.position.iter_mut().zip(target) {
            *position += (target - *position) * blend;
        }
    }

    pub fn set_orbit_key(&mut self, key: &str, pressed: bool) {
        if let Some(index) = ORBIT_DIRECTIONS.iter().position(|&(letter, _, _)| key.eq_ignore_ascii_case(letter)) {
            self.orbit_keys[index] = pressed;
            if !self.orbiting() {
                self.orbit_radius = None;
            }
        }
    }

    pub fn set_numpad_key(&mut self, key: KeyCode, pressed: bool) {
        let index = match key {
            KeyCode::Numpad4 => Some(0), KeyCode::Numpad6 => Some(1),
            KeyCode::Numpad8 => Some(2), KeyCode::Numpad2 => Some(3),
            KeyCode::Numpad7 => Some(4), KeyCode::Numpad9 => Some(5),
            KeyCode::Numpad1 => Some(6), KeyCode::Numpad3 => Some(7),
            _ => None,
        };
        if let Some(index) = index {
            self.numpad_orbit[index] = pressed;
            if !self.orbiting() { self.orbit_radius = None; }
        }
        let movement = match key { KeyCode::Numpad5 => Some(4), KeyCode::Numpad0 => Some(5), _ => None };
        if let Some(index) = movement {
            self.keys[index] = pressed;
            if pressed { self.following = false; }
        }
    }

    pub fn set_arrow_key(&mut self, key: KeyCode, pressed: bool) {
        let index = match key {
            KeyCode::ArrowLeft => 0, KeyCode::ArrowRight => 1,
            KeyCode::ArrowUp => 2, KeyCode::ArrowDown => 3,
            _ => return,
        };
        self.keys[index] = pressed;
        if pressed {
            self.following = false;
            self.stop_orbit();
        }
    }

    fn orbiting(&self) -> bool {
        self.orbit_keys.iter().chain(&self.numpad_orbit).any(|&pressed| pressed)
    }

    fn stop_orbit(&mut self) {
        self.orbit_keys.fill(false);
        self.numpad_orbit.fill(false);
        self.orbit_radius = None;
    }

    fn orbit(&mut self, dt: f32, framing: Option<&Framing>, projection: Projection) {
        let radius = self.orbit_radius.unwrap_or_else(|| {
            if !self.following {
                self.orbit_center = std::array::from_fn(|i| self.position[i] + self.axes[2][i] * MANUAL_ORBIT_DISTANCE);
            }
            let direction: [f32; 3] = std::array::from_fn(|i| self.orbit_center[i] - self.position[i]);
            let [x, y, z] = direction;
            let distance = x.hypot(y).hypot(z);
            if distance > 1e-5 {
                self.aim(direction.map(|component| component / distance));
            }
            distance.max(0.12)
        });
        let (mut azimuth, mut elevation) = (0_i32, 0_i32);
        for ((&letter, &number), &(_, horizontal, vertical)) in self.orbit_keys.iter().zip(&self.numpad_orbit).zip(&ORBIT_DIRECTIONS) {
            let pressed = letter || number;
            if pressed {
                azimuth += horizontal;
                elevation += vertical;
            }
        }
        let azimuth = azimuth.signum() as f32;
        let elevation = elevation.signum() as f32;
        let step = 0.85 * dt / azimuth.hypot(elevation).max(1.0);
        self.turn(-azimuth * step, elevation * step);

        let axes = self.axes;
        let radius = match framing.filter(|_| self.following) {
            Some(frame) => radius + (frame.distance(axes, projection.clip_per_unit) - radius) * (1.0 - (-6.0 * dt).exp()),
            None => radius,
        };
        self.orbit_radius = Some(radius);
        self.position = std::array::from_fn(|i| self.orbit_center[i] - axes[2][i] * radius);
    }

    pub fn update(&mut self, dt: f32, framing: Option<&Framing>, projection: Projection, fast: bool) {
        if let Some(frame) = framing.filter(|_| self.following) {
            let blend = if self.orbit_radius.is_some() { 1.0 - (-8.0 * dt).exp() } else { 1.0 };
            for (center, target) in self.orbit_center.iter_mut().zip(frame.center) {
                *center += (target - *center) * blend;
            }
        }
        let movement_dt = dt * if fast { FAST_MOVEMENT } else { 1.0 };
        if self.orbiting() {
            self.orbit(movement_dt, framing, projection);
            self.advance_forward(movement_dt);
        } else if self.following {
            if let Some(frame) = framing {
                self.ease_to(frame.position(self.axes, projection.clip_per_unit), dt);
            }
        } else {
            self.advance(movement_dt);
        }
    }

    fn advance(&mut self, dt: f32) {
        let speed = dt * 0.7;
        let right = (self.keys[1] as i32 - self.keys[0] as i32) as f32 * speed;
        let down = (self.keys[3] as i32 - self.keys[2] as i32) as f32 * speed;
        self.translate(right, down, 0.0);
        self.advance_forward(dt);
    }

    fn advance_forward(&mut self, dt: f32) {
        let forward = (self.keys[4] as i32 - self.keys[5] as i32) as f32 * dt * 0.7;
        if let Some(radius) = self.orbit_radius {
            let next = (radius - forward).max(0.12);
            self.translate(0.0, 0.0, radius - next);
            self.orbit_radius = Some(next);
        } else {
            self.translate(0.0, 0.0, forward);
        }
    }

    pub fn move_pointer(&mut self, position: PhysicalPosition<f64>) {
        if !self.dragging { return; }
        if let Some(previous) = self.previous {
            self.turn((position.x - previous.x) as f32 * 0.003, (position.y - previous.y) as f32 * 0.003);
        }
        self.previous = Some(position);
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit(vector: [f32; 3]) -> [f32; 3] {
    let length = dot(vector, vector).sqrt();
    vector.map(|component| component / length)
}

#[cfg(test)]
mod input_tests {
    use super::*;

    #[test]
    fn numpad_orbit_matches_letters_and_independent_releases() {
        let mut camera = Camera::new(5.0);
        camera.set_orbit_key("q", true);
        camera.set_numpad_key(KeyCode::Numpad7, true);
        camera.set_orbit_key("q", false);
        assert!(camera.orbiting());
        assert!(camera.numpad_orbit[4]);
        camera.set_numpad_key(KeyCode::Numpad7, false);
        assert!(!camera.orbiting());
    }

    #[test]
    fn manual_orbit_uses_a_pivot_ahead_of_the_camera() {
        let projection = Projection::new([960.0, 640.0]);
        let mut camera = Camera::new(5.0);
        camera.set_numpad_key(KeyCode::Numpad6, true);
        camera.update(0.5, None, projection, false);
        assert!(!camera.tracking_mass());
        assert!((camera.orbit_center[2] + 3.0).abs() < 1e-5);
        assert!((camera.orbit_radius.unwrap() - MANUAL_ORBIT_DISTANCE).abs() < 1e-5);
        camera.toggle_follow();
        assert!(camera.tracking_mass());
        assert!(camera.orbit_radius.is_none());
    }

    #[test]
    fn shift_triples_keyboard_and_wheel_movement() {
        let projection = Projection::new([960.0, 640.0]);
        let mut normal = Camera::new(5.0);
        let mut fast = Camera::new(5.0);
        normal.set_numpad_key(KeyCode::Numpad5, true);
        fast.set_numpad_key(KeyCode::Numpad5, true);
        normal.update(1.0, None, projection, false);
        fast.update(1.0, None, projection, true);
        assert!(((fast.position[2] + 5.0) - 3.0 * (normal.position[2] + 5.0)).abs() < 1e-5);
        normal.scroll(MouseScrollDelta::LineDelta(0.0, 1.0), false);
        fast.scroll(MouseScrollDelta::LineDelta(0.0, 1.0), true);
        assert!(((fast.position[2] + 5.0) - 3.0 * (normal.position[2] + 5.0)).abs() < 1e-5);
    }

    #[test]
    fn numpad_forward_and_backward_move_camera() {
        let mut camera = Camera::new(5.0);
        camera.set_numpad_key(KeyCode::Numpad5, true);
        camera.advance(1.0);
        assert!(camera.position[2] > -5.0);
        camera.set_numpad_key(KeyCode::Numpad5, false);
        camera.set_numpad_key(KeyCode::Numpad0, true);
        camera.advance(1.0);
        assert!((camera.position[2] + 5.0).abs() < 1e-5);
    }
}
