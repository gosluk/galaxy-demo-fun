use crate::{follow::Framing, galaxy::InitialScene};
use crate::gpu::Renderer;
use std::{error::Error, sync::Arc, time::Instant};
use winit::{
    dpi::{PhysicalPosition, PhysicalSize},
    event::{ElementState, Event, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{EventLoop, EventLoopWindowTarget},
    keyboard::{Key, KeyCode, PhysicalKey},
    window::{Fullscreen, Window, WindowBuilder},
};

const MAX_TIME_MULTIPLIER: f32 = (1_u32 << 16) as f32;
const MAX_CAMERA_PITCH: f32 = 1.55;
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

struct Camera {
    yaw: f32,
    pitch: f32,
    following: bool,
    position: [f32; 3],
    keys: [bool; 4],
    orbit_keys: [bool; ORBIT_DIRECTIONS.len()],
    orbit_center: [f32; 3],
    orbit_radius: Option<f32>,
    dragging: bool,
    previous: Option<PhysicalPosition<f64>>,
}

impl Camera {
    fn new() -> Self {
        Self {
            yaw: 0.0,
            pitch: 0.0,
            following: false,
            position: [0.0, 0.0, -3.65],
            keys: [false; 4],
            orbit_keys: [false; ORBIT_DIRECTIONS.len()],
            orbit_center: [0.0; 3],
            orbit_radius: None,
            dragging: false,
            previous: None,
        }
    }

    fn set_dragging(&mut self, pressed: bool) {
        self.dragging = pressed;
        self.previous = None;
    }

    fn scroll(&mut self, delta: MouseScrollDelta) {
        let amount = match delta {
            MouseScrollDelta::LineDelta(_, y) => y,
            MouseScrollDelta::PixelDelta(pos) => (pos.y / 80.0) as f32,
        };
        if amount != 0.0 {
            self.following = false;
            self.stop_orbit();
            self.translate(0.0, 0.0, amount * 0.24);
        }
    }

    fn axes(&self) -> [[f32; 3]; 3] {
        let (sin_yaw, cos_yaw) = self.yaw.sin_cos();
        let (sin_pitch, cos_pitch) = self.pitch.sin_cos();
        [
            [cos_yaw, 0.0, -sin_yaw],
            [-sin_yaw * sin_pitch, cos_pitch, -cos_yaw * sin_pitch],
            [sin_yaw * cos_pitch, sin_pitch, cos_yaw * cos_pitch],
        ]
    }

    fn translate(&mut self, right: f32, down: f32, forward: f32) {
        let axes = self.axes();
        for (axis, amount) in axes.iter().zip([right, down, forward]) {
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

    fn set_orbit_key(&mut self, key: &str, pressed: bool) {
        if let Some(index) = ORBIT_DIRECTIONS.iter().position(|&(letter, _, _)| key.eq_ignore_ascii_case(letter)) {
            self.orbit_keys[index] = pressed;
            if !self.orbiting() {
                self.orbit_radius = None;
            }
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
        self.orbit_keys.iter().any(|&pressed| pressed)
    }

    fn stop_orbit(&mut self) {
        self.orbit_keys.fill(false);
        self.orbit_radius = None;
    }

    fn orbit(&mut self, dt: f32, framing: Option<&Framing>, viewport: [f32; 2]) {
        let radius = self.orbit_radius.unwrap_or_else(|| {
            let [x, y, z] = std::array::from_fn(|i| self.orbit_center[i] - self.position[i]);
            let horizontal = x.hypot(z);
            let distance = horizontal.hypot(y);
            if distance > 1e-5 {
                if horizontal > 1e-5 {
                    self.yaw = x.atan2(z);
                }
                self.pitch = y.atan2(horizontal);
            }
            distance.max(0.12)
        });
        let (mut azimuth, mut elevation) = (0_i32, 0_i32);
        for (&pressed, &(_, horizontal, vertical)) in self.orbit_keys.iter().zip(&ORBIT_DIRECTIONS) {
            if pressed {
                azimuth += horizontal;
                elevation += vertical;
            }
        }
        let azimuth = azimuth.signum() as f32;
        let elevation = elevation.signum() as f32;
        let step = 0.85 * dt / azimuth.hypot(elevation).max(1.0);
        self.yaw = (self.yaw - azimuth * step).rem_euclid(std::f32::consts::TAU);
        self.pitch = (self.pitch + elevation * step).clamp(-MAX_CAMERA_PITCH, MAX_CAMERA_PITCH);

        let axes = self.axes();
        let radius = match framing.filter(|_| self.following) {
            Some(frame) => radius + (frame.distance(axes, viewport) - radius) * (1.0 - (-6.0 * dt).exp()),
            None => radius,
        };
        self.orbit_radius = Some(radius);
        self.position = std::array::from_fn(|i| self.orbit_center[i] - axes[2][i] * radius);
    }

    fn update(&mut self, dt: f32, framing: Option<&Framing>, viewport: [f32; 2]) {
        if let Some(frame) = framing {
            let blend = if self.orbit_radius.is_some() { 1.0 - (-8.0 * dt).exp() } else { 1.0 };
            for (center, target) in self.orbit_center.iter_mut().zip(frame.center) {
                *center += (target - *center) * blend;
            }
        }
        if self.orbiting() {
            self.orbit(dt, framing, viewport);
        } else if self.following {
            if let Some(frame) = framing {
                self.ease_to(frame.position(self.axes(), viewport), dt);
            }
        } else {
            self.advance(dt);
        }
    }

    fn advance(&mut self, dt: f32) {
        let speed = dt * 0.7;
        let right = (self.keys[1] as i32 - self.keys[0] as i32) as f32 * speed;
        let down = (self.keys[3] as i32 - self.keys[2] as i32) as f32 * speed;
        self.translate(right, down, 0.0);
    }

    fn move_pointer(&mut self, position: PhysicalPosition<f64>) {
        if !self.dragging { return; }
        if let Some(previous) = self.previous {
            self.yaw += (position.x - previous.x) as f32 * 0.003;
            self.pitch = (self.pitch + (position.y - previous.y) as f32 * 0.003)
                .clamp(-MAX_CAMERA_PITCH, MAX_CAMERA_PITCH);
        }
        self.previous = Some(position);
    }
}

struct App {
    window: Arc<Window>,
    renderer: Renderer,
    camera: Camera,
    started: Instant,
    last_frame: Instant,
    time_multiplier: f32,
}

impl App {
    fn new(event_loop: &EventLoop<()>, impact: f32) -> Result<Self, Box<dyn Error>> {
        let window = Arc::new(WindowBuilder::new()
            .with_title("GALAXY // GPU — drag to look, ESC to exit")
            .with_inner_size(PhysicalSize::new(960, 640))
            .with_fullscreen(Some(Fullscreen::Borderless(None)))
            .build(event_loop)?);
        let scene = InitialScene::new(impact);
        let renderer = pollster::block_on(Renderer::new(window.clone(), &scene))?;
        let now = Instant::now();
        Ok(Self { window, renderer, camera: Camera::new(), started: now, last_frame: now, time_multiplier: 1.0 })
    }

    fn handle_key(&mut self, event: winit::event::KeyEvent) {
        let pressed = event.state == ElementState::Pressed;
        if event.repeat { return; }
        if let PhysicalKey::Code(code) = event.physical_key {
            self.camera.set_arrow_key(code, pressed);
        }
        let character = match &event.logical_key {
            Key::Character(value) => value.as_str(),
            _ => "",
        };
        if !character.is_empty() {
            self.camera.set_orbit_key(character, pressed);
        }
        if !pressed { return; }
        if event.physical_key == PhysicalKey::Code(KeyCode::KeyF) {
            self.camera.following = !self.camera.following;
            return;
        }
        if character == "+" || event.physical_key == PhysicalKey::Code(KeyCode::NumpadAdd) {
            self.time_multiplier = (self.time_multiplier * 2.0).min(MAX_TIME_MULTIPLIER);
        } else if character == "-" || event.physical_key == PhysicalKey::Code(KeyCode::NumpadSubtract) {
            self.time_multiplier = (self.time_multiplier * 0.5).max(1.0);
        }
    }

    fn handle_window_event(&mut self, event: WindowEvent, target: &EventLoopWindowTarget<()>) {
        match event {
            WindowEvent::CloseRequested => target.exit(),
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && event.physical_key == PhysicalKey::Code(KeyCode::Escape) => target.exit(),
            WindowEvent::KeyboardInput { event, .. } => self.handle_key(event),
            WindowEvent::MouseWheel { delta, .. } => self.camera.scroll(delta),
            WindowEvent::Resized(size) => self.renderer.resize(size),
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => self.camera.set_dragging(state == ElementState::Pressed),
            WindowEvent::CursorMoved { position, .. } => self.camera.move_pointer(position),
            WindowEvent::Focused(false) => {
                self.camera.set_dragging(false);
                self.camera.keys = [false; 4];
                self.camera.stop_orbit();
            },
            WindowEvent::RedrawRequested => self.draw(target),
            _ => {}
        }
    }

    fn draw(&mut self, target: &EventLoopWindowTarget<()>) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32().min(0.05);
        self.last_frame = now;
        let time = now.duration_since(self.started).as_secs_f32();
        let tracking_mass = self.camera.following || self.camera.orbiting();
        let framing = if tracking_mass {
            self.renderer.follow_mass(time).and_then(Framing::from_mass)
        } else {
            None
        };
        self.camera.update(dt, framing.as_ref(), self.renderer.viewport());
        if let Err(err) = self.renderer.render(
            time,
            self.camera.yaw,
            self.camera.pitch,
            self.camera.position,
            self.time_multiplier,
            tracking_mass,
        ) {
            eprintln!("Rendering failed: {err}");
            target.exit();
        }
    }
}

pub fn run() -> Result<(), Box<dyn Error>> {
    let impact = encounter_impact()?;
    let event_loop = EventLoop::new()?;
    let mut app = App::new(&event_loop, impact)?;
    event_loop.run(move |event, target| match event {
        Event::WindowEvent { window_id, event } if window_id == app.window.id() => app.handle_window_event(event, target),
        Event::AboutToWait => app.window.request_redraw(),
        _ => {}
    })?;
    Ok(())
}

fn encounter_impact() -> Result<f32, Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    match (args.next().as_deref(), args.next(), args.next()) {
        (None, None, None) => Ok(0.23),
        (Some("--impact"), Some(value), None) => {
            let impact: f32 = value.parse()?;
            if (0.0..=1.0).contains(&impact) {
                Ok(impact)
            } else {
                Err("--impact must be between 0 and 1".into())
            }
        }
        _ => Err("Usage: galaxy [--impact 0..1]".into()),
    }
}
