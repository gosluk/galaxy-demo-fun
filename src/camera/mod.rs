use winit::{dpi::PhysicalPosition, event::MouseScrollDelta, keyboard::KeyCode};

mod follow;

pub use follow::{Framing, MassReadback};

const FOCAL_LENGTH: f32 = 580.0;
const FAST_MOVEMENT: f32 = 3.0;
const MANUAL_ORBIT_DISTANCE: f32 = 2.0;
const MIN_ORBIT_DISTANCE: f32 = 0.12;

pub struct View {
    pub position: [f32; 4],
    // World-space vectors for camera right, down, and forward, in this order.
    pub axes: [[f32; 4]; 3],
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

const ORBIT_DIRECTIONS: [(&str, KeyCode, i32, i32); 8] = [
    ("a", KeyCode::Numpad4, -1, 0),
    ("d", KeyCode::Numpad6, 1, 0),
    ("w", KeyCode::Numpad8, 0, 1),
    ("s", KeyCode::Numpad2, 0, -1),
    ("q", KeyCode::Numpad7, -1, 1),
    ("e", KeyCode::Numpad9, 1, 1),
    ("z", KeyCode::Numpad1, -1, -1),
    ("c", KeyCode::Numpad3, 1, -1),
];

pub struct Camera {
    curved: Option<crate::simulation_bounded::Camera>,
    axes: [[f32; 3]; 3],
    following: bool,
    follow_log_distance_scale: f32,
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
            curved: None,
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            following: false,
            follow_log_distance_scale: 0.0,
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

    pub fn new_closed(distance: f32, radius: f64) -> Self {
        let mut camera = Self::new(distance);
        camera.curved = Some(crate::simulation_bounded::Camera::new(radius, f64::from(distance)));
        camera
    }

    pub fn view(&self) -> View {
        if let Some(curved) = &self.curved { return curved.view(); }
        let pad = |[x, y, z]: [f32; 3]| [x, y, z, 0.0];
        View { position: pad(self.position), axes: self.axes.map(pad) }
    }

    fn reset_orbit(&mut self) {
        self.orbit_radius = None;
        if let Some(curved) = &mut self.curved { curved.reset_orbit(); }
    }

    pub fn tracking_mass(&self) -> bool {
        self.following
    }

    pub fn following(&self) -> bool {
        self.following
    }

    pub fn toggle_follow(&mut self) {
        self.following = !self.following;
        self.follow_log_distance_scale = 0.0;
        self.reset_orbit();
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
        let movement = amount * 0.24 * if fast { FAST_MOVEMENT } else { 1.0 };
        if self.following {
            self.zoom_follow(movement);
        } else if movement != 0.0 {
            self.stop_orbit();
            self.translate(0.0, 0.0, movement);
        }
    }

    fn zoom_follow(&mut self, movement: f32) {
        // Use a fraction of the framing distance so zoom feels the same at any scale.
        self.follow_log_distance_scale = (self.follow_log_distance_scale - 0.5 * movement).clamp(-3.0, 3.0);
    }

    fn turn(&mut self, horizontal: f32, vertical: f32) {
        if let Some(curved) = &mut self.curved {
            curved.turn(f64::from(horizontal), f64::from(vertical));
            return;
        }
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
        if let Some(curved) = &mut self.curved {
            curved.translate(f64::from(right), f64::from(down), f64::from(forward));
            return;
        }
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

    pub fn set_key(&mut self, physical: Option<KeyCode>, character: &str, pressed: bool) {
        if let Some(code) = physical {
            self.set_arrow_key(code, pressed);
            self.set_numpad_key(code, pressed);
        }
        self.set_orbit_key(character, pressed);
    }

    fn set_orbit_key(&mut self, key: &str, pressed: bool) {
        if let Some(index) = ORBIT_DIRECTIONS.iter().position(|&(letter, _, _, _)| key.eq_ignore_ascii_case(letter)) {
            self.orbit_keys[index] = pressed;
            if !self.orbiting() {
                self.reset_orbit();
            }
        }
    }

    fn set_numpad_key(&mut self, key: KeyCode, pressed: bool) {
        let index = ORBIT_DIRECTIONS.iter().position(|&(_, number, _, _)| number == key);
        if let Some(index) = index {
            self.numpad_orbit[index] = pressed;
            if !self.orbiting() { self.reset_orbit(); }
        }
        let movement = match key { KeyCode::Numpad5 => Some(4), KeyCode::Numpad0 => Some(5), _ => None };
        if let Some(index) = movement {
            self.keys[index] = pressed;
        }
    }

    fn set_arrow_key(&mut self, key: KeyCode, pressed: bool) {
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
        self.reset_orbit();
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
            distance.max(MIN_ORBIT_DISTANCE)
        });
        let [azimuth, elevation] = self.orbit_direction();
        let step = 0.85 * dt / azimuth.hypot(elevation).max(1.0);
        self.turn(-azimuth * step, elevation * step);

        let axes = self.axes;
        let radius = match framing.filter(|_| self.following) {
            Some(frame) => radius + (self.follow_distance(frame, projection) - radius) * (1.0 - (-6.0 * dt).exp()),
            None => radius,
        };
        self.orbit_radius = Some(radius);
        self.position = std::array::from_fn(|i| self.orbit_center[i] - axes[2][i] * radius);
    }

    fn orbit_direction(&self) -> [f32; 2] {
        let (mut azimuth, mut elevation) = (0_i32, 0_i32);
        for (index, &(_, _, horizontal, vertical)) in ORBIT_DIRECTIONS.iter().enumerate() {
            if self.orbit_keys[index] || self.numpad_orbit[index] {
                azimuth += horizontal;
                elevation += vertical;
            }
        }
        [azimuth.signum() as f32, elevation.signum() as f32]
    }

    fn movement(&self, dt: f32) -> [f32; 3] {
        let speed = dt * 0.7;
        [(self.keys[1] as i32 - self.keys[0] as i32) as f32 * speed,
         (self.keys[3] as i32 - self.keys[2] as i32) as f32 * speed,
         (self.keys[4] as i32 - self.keys[5] as i32) as f32 * speed]
    }

    fn follow_distance(&self, frame: &Framing, projection: Projection) -> f32 {
        (frame.distance(self.axes, projection.clip_per_unit) * self.follow_log_distance_scale.exp()).max(MIN_ORBIT_DISTANCE)
    }

    pub fn update(&mut self, dt: f32, framing: Option<&Framing>, projection: Projection, fast: bool, focus: Option<[f64; 4]>) {
        let movement_dt = dt * if fast { FAST_MOVEMENT } else { 1.0 };
        let movement = self.movement(movement_dt);
        if self.following {
            self.zoom_follow(movement[2]);
        }
        if self.curved.is_some() {
            let directions = self.orbiting().then(|| self.orbit_direction());
            let follow_scale = self.following.then(|| f64::from(self.follow_log_distance_scale.exp()));
            self.curved.as_mut().unwrap().update(f64::from(dt), f64::from(movement_dt),
                follow_scale, focus, directions, movement);
            return;
        }
        if let Some(frame) = framing.filter(|_| self.following) {
            let blend = if self.orbit_radius.is_some() { 1.0 - (-8.0 * dt).exp() } else { 1.0 };
            for (center, target) in self.orbit_center.iter_mut().zip(frame.center) {
                *center += (target - *center) * blend;
            }
        }
        if self.orbiting() {
            self.orbit(movement_dt, framing, projection);
            if !self.following {
                self.advance_forward(movement[2]);
            }
        } else if self.following {
            if let Some(frame) = framing {
                let distance = self.follow_distance(frame, projection);
                self.ease_to(std::array::from_fn(|i| frame.center[i] - self.axes[2][i] * distance), dt);
            }
        } else {
            self.advance(movement);
        }
    }

    fn advance(&mut self, [right, down, forward]: [f32; 3]) {
        self.translate(right, down, 0.0);
        self.advance_forward(forward);
    }

    fn advance_forward(&mut self, forward: f32) {
        if let Some(radius) = self.orbit_radius {
            let next = (radius - forward).max(MIN_ORBIT_DISTANCE);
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
    fn resize_keeps_the_same_horizontal_and_vertical_pixel_scale() {
        for viewport in [[960.0, 640.0], [1400.0, 500.0], [520.0, 840.0]] {
            let projection = Projection::new(viewport);
            let scales = std::array::from_fn::<_, 2, _>(|i| projection.clip_per_unit[i] * viewport[i]);
            assert!((scales[0] - scales[1]).abs() < 0.001);
        }
    }

    #[test]
    fn both_modes_use_the_same_motion_in_the_flat_limit() {
        let projection = Projection::new([960.0, 640.0]);
        let mut flat = Camera::new(5.0);
        let mut curved = Camera::new_closed(5.0, 10_000.0);
        let keys = [(KeyCode::Numpad5, ""), (KeyCode::Numpad7, "q")];
        for (key, text) in keys {
            for camera in [&mut flat, &mut curved] {
                camera.set_key(Some(key), text, true);
                camera.update(0.1, None, projection, true, None);
                camera.set_key(Some(key), text, false);
            }
        }
        let flat_view = flat.view();
        let curved_view = curved.view();
        for axis in 0..3 {
            assert!((flat_view.position[axis] - 10_000.0 * curved_view.position[axis]).abs() < 1e-4);
            assert!((flat_view.axes[2][axis] - curved_view.axes[2][axis]).abs() < 1e-4);
        }
    }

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
        camera.update(0.5, None, projection, false, None);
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
        normal.update(1.0, None, projection, false, None);
        fast.update(1.0, None, projection, true, None);
        assert!(((fast.position[2] + 5.0) - 3.0 * (normal.position[2] + 5.0)).abs() < 1e-5);
        normal.scroll(MouseScrollDelta::LineDelta(0.0, 1.0), false);
        fast.scroll(MouseScrollDelta::LineDelta(0.0, 1.0), true);
        assert!(((fast.position[2] + 5.0) - 3.0 * (normal.position[2] + 5.0)).abs() < 1e-5);
    }

    #[test]
    fn numpad_forward_and_backward_move_camera() {
        let mut camera = Camera::new(5.0);
        let projection = Projection::new([960.0, 640.0]);
        camera.set_numpad_key(KeyCode::Numpad5, true);
        camera.update(1.0, None, projection, false, None);
        assert!(camera.position[2] > -5.0);
        camera.set_numpad_key(KeyCode::Numpad5, false);
        camera.set_numpad_key(KeyCode::Numpad0, true);
        camera.update(1.0, None, projection, false, None);
        assert!((camera.position[2] + 5.0).abs() < 1e-5);
    }

    #[test]
    fn wheel_and_keypad_zoom_keep_follow_and_orbit_active_in_both_modes() {
        let projection = Projection::new([960.0, 640.0]);
        let origin = [0.0, 0.0, 0.0, 1.0];
        let radius = 5.0;
        let mut sample: crate::simulation::MassSample = bytemuck::Zeroable::zeroed();
        sample.position_mass = [0.0, 0.0, 0.0, 1.0];
        let framing = Framing::from_mass(&[sample]).unwrap();

        for mut camera in [Camera::new(3.0), Camera::new_closed(3.0, radius)] {
            let distance = |camera: &Camera| {
                let [x, y, z, w] = camera.view().position.map(f64::from);
                let transverse = x.hypot(y).hypot(z);
                if camera.curved.is_some() { radius * transverse.atan2(w) } else { transverse }
            };
            let settle = |camera: &mut Camera| {
                for _ in 0..8 {
                    camera.update(0.25, Some(&framing), projection, false, Some(origin));
                }
            };
            camera.toggle_follow();
            settle(&mut camera);
            let initial_distance = distance(&camera);

            camera.set_numpad_key(KeyCode::Numpad6, true);
            camera.scroll(MouseScrollDelta::LineDelta(0.0, 1.0), false);
            settle(&mut camera);
            let zoomed_distance = distance(&camera);
            assert!(zoomed_distance < initial_distance * 0.95);
            assert!(camera.orbiting());
            assert!(camera.tracking_mass());

            camera.set_numpad_key(KeyCode::Numpad6, false);
            settle(&mut camera);
            assert!((distance(&camera) - zoomed_distance).abs() < 1e-4);

            camera.scroll(MouseScrollDelta::PixelDelta(PhysicalPosition::new(0.0, -80.0)), false);
            settle(&mut camera);
            assert!((distance(&camera) - initial_distance).abs() < 1e-4);
            camera.set_numpad_key(KeyCode::Numpad5, true);
            camera.update(0.25, Some(&framing), projection, true, Some(origin));
            camera.set_numpad_key(KeyCode::Numpad5, false);
            settle(&mut camera);
            assert!(distance(&camera) < initial_distance * 0.85);
            camera.set_numpad_key(KeyCode::Numpad0, true);
            settle(&mut camera);
            camera.set_numpad_key(KeyCode::Numpad0, false);
            settle(&mut camera);
            assert!(distance(&camera) > initial_distance * 1.2);
            assert!(camera.following());

            camera.set_arrow_key(KeyCode::ArrowRight, true);
            assert!(!camera.following());
            camera.set_arrow_key(KeyCode::ArrowRight, false);
            camera.toggle_follow();
            settle(&mut camera);
            assert!((distance(&camera) - initial_distance).abs() < 1e-4);
        }
    }
}
