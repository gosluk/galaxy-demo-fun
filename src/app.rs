use crate::galaxy::InitialScene;
use crate::gpu::Renderer;
use std::{error::Error, sync::Arc, time::Instant};
use winit::{
    dpi::{PhysicalPosition, PhysicalSize},
    event::{ElementState, Event, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{EventLoop, EventLoopWindowTarget},
    keyboard::{KeyCode, PhysicalKey},
    window::{Fullscreen, Window, WindowBuilder},
};

struct Camera {
    yaw: f32,
    pitch: f32,
    position: [f32; 3],
    keys: [bool; 4],
    dragging: bool,
    previous: Option<PhysicalPosition<f64>>,
}

impl Camera {
    fn new() -> Self {
        Self {
            yaw: 0.0,
            pitch: 0.0,
            position: [0.0, 0.0, -3.65],
            keys: [false; 4],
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
        self.translate(0.0, 0.0, amount * 0.24);
    }

    fn translate(&mut self, right: f32, down: f32, forward: f32) {
        // Convert movement in camera axes to a displacement in world coordinates.
        let (sin_yaw, cos_yaw) = self.yaw.sin_cos();
        let (sin_pitch, cos_pitch) = self.pitch.sin_cos();
        let horizontal_depth = forward * cos_pitch - down * sin_pitch;
        self.position[0] += right * cos_yaw + horizontal_depth * sin_yaw;
        self.position[1] += down * cos_pitch + forward * sin_pitch;
        self.position[2] += horizontal_depth * cos_yaw - right * sin_yaw;
    }

    fn set_key(&mut self, key: KeyCode, pressed: bool) {
        let index = match key {
            KeyCode::ArrowLeft => 0, KeyCode::ArrowRight => 1,
            KeyCode::ArrowUp => 2, KeyCode::ArrowDown => 3,
            _ => return,
        };
        self.keys[index] = pressed;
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
            self.pitch = (self.pitch + (position.y - previous.y) as f32 * 0.003).clamp(-1.3, 1.3);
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
        Ok(Self { window, renderer, camera: Camera::new(), started: Instant::now(), last_frame: Instant::now() })
    }

    fn handle_window_event(&mut self, event: WindowEvent, target: &EventLoopWindowTarget<()>) {
        match event {
            WindowEvent::CloseRequested => target.exit(),
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && event.physical_key == PhysicalKey::Code(KeyCode::Escape) => target.exit(),
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(key) = event.physical_key {
                    self.camera.set_key(key, event.state == ElementState::Pressed);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => self.camera.scroll(delta),
            WindowEvent::Resized(size) => self.renderer.resize(size),
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => self.camera.set_dragging(state == ElementState::Pressed),
            WindowEvent::CursorMoved { position, .. } => self.camera.move_pointer(position),
            WindowEvent::Focused(false) => {
                self.camera.set_dragging(false);
                self.camera.keys = [false; 4];
            },
            WindowEvent::RedrawRequested => self.draw(target),
            _ => {}
        }
    }

    fn draw(&mut self, target: &EventLoopWindowTarget<()>) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32().min(0.05);
        self.last_frame = now;
        self.camera.advance(dt);
        if let Err(err) = self.renderer.render(
            self.started.elapsed().as_secs_f32(),
            self.camera.yaw,
            self.camera.pitch,
            self.camera.position,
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
