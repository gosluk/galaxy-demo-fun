use crate::galaxy::Galaxy;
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
    zoom: f32,
    x: f32,
    y: f32,
    keys: [bool; 4],
    dragging: bool,
    previous: Option<PhysicalPosition<f64>>,
}

impl Camera {
    fn new() -> Self {
        Self { yaw: 0.0, pitch: 0.0, zoom: 1.0, x: 0.0, y: 0.0, keys: [false; 4], dragging: false, previous: None }
    }

    fn set_dragging(&mut self, pressed: bool) {
        self.dragging = pressed;
        self.previous = None;
    }

    fn scroll(&mut self, delta: MouseScrollDelta) {
        let amount = match delta {
            MouseScrollDelta::LineDelta(_, y) => y,
            MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) / 80.0,
        };
        self.zoom = (self.zoom * (amount * 0.12).exp()).clamp(0.25, 5.0);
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
        let speed = dt * 0.7 / self.zoom;
        self.x += (self.keys[1] as i32 - self.keys[0] as i32) as f32 * speed;
        self.y += (self.keys[3] as i32 - self.keys[2] as i32) as f32 * speed;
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
    fn new(event_loop: &EventLoop<()>) -> Result<Self, Box<dyn Error>> {
        let window = Arc::new(WindowBuilder::new()
            .with_title("GALAXY // GPU — drag to look, ESC to exit")
            .with_inner_size(PhysicalSize::new(960, 640))
            .with_fullscreen(Some(Fullscreen::Borderless(None)))
            .build(event_loop)?);
        let galaxy = Galaxy::new(960, 640);
        let renderer = pollster::block_on(Renderer::new(window.clone(), &galaxy))?;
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
        if let Err(err) = self.renderer.render(self.started.elapsed().as_secs_f32(), self.camera.yaw, self.camera.pitch, self.camera.zoom, [self.camera.x, self.camera.y]) {
            eprintln!("Rendering failed: {err}");
            target.exit();
        }
    }
}

pub fn run() -> Result<(), Box<dyn Error>> {
    let event_loop = EventLoop::new()?;
    let mut app = App::new(&event_loop)?;
    event_loop.run(move |event, target| match event {
        Event::WindowEvent { window_id, event } if window_id == app.window.id() => app.handle_window_event(event, target),
        Event::AboutToWait => app.window.request_redraw(),
        _ => {}
    })?;
    Ok(())
}
