use crate::{camera::{Camera, Framing}, render::Renderer, simulation::InitialScene};
use std::{error::Error, sync::Arc, time::Instant};
use winit::{
    dpi::PhysicalSize,
    event::{ElementState, Event, MouseButton, WindowEvent},
    event_loop::{EventLoop, EventLoopWindowTarget},
    keyboard::{Key, KeyCode, PhysicalKey},
    window::{Fullscreen, Window, WindowBuilder},
};

const MAX_TIME_MULTIPLIER: f32 = (1_u32 << 16) as f32;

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
            self.camera.toggle_follow();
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
                self.camera.clear_held_input();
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
        let tracking_mass = self.camera.tracking_mass();
        let framing = if tracking_mass {
            self.renderer.follow_mass(time).and_then(Framing::from_mass)
        } else {
            None
        };
        self.camera.update(dt, framing.as_ref(), self.renderer.projection());
        if let Err(err) = self.renderer.render(
            time,
            self.camera.view(),
            self.time_multiplier,
            tracking_mass,
            self.camera.following(),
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
