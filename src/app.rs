mod controls;
mod frame_pacing;
mod launch;
mod scenario_picker;

use crate::{camera::Camera, render::Renderer, simulation::{InitialScene, Playback}};
use controls::Action;
use frame_pacing::{FramePacing, GpuPacing};
use launch::Launch;
use std::{error::Error, sync::Arc, time::{Duration, Instant}};
use winit::{
    dpi::PhysicalSize,
    event::{ElementState, Event, MouseButton, WindowEvent},
    event_loop::{ControlFlow, EventLoop, EventLoopWindowTarget},
    keyboard::{Key, ModifiersState, PhysicalKey},
    window::{Window, WindowBuilder},
};

const MAX_TIME_MULTIPLIER: f32 = (1_u32 << 16) as f32;
const REDRAW_GRACE: Duration = Duration::from_millis(4);
const WARP_TITLE_INTERVAL: u32 = 10;
const WINDOW_TITLE: &str = "GALAXY // GPU — drag to look, ESC to exit";

struct App {
    window: Arc<Window>,
    title: &'static str,
    renderer: Renderer,
    camera: Camera,
    started: Instant,
    last_frame: Instant,
    last_tick: Instant,
    time_multiplier: f32,
    paused: bool,
    modifiers: ModifiersState,
    warp_steps: u32,
    warp_title_steps: u32,
    playback: Playback,
    pacing: FramePacing,
    gpu_pacing: GpuPacing,
    redraw_requested: Option<Instant>,
    drawable: bool,
    occluded: bool,
}

impl App {
    fn new(event_loop: &EventLoop<()>, scene: InitialScene, camera_distance: f32, closed: Option<crate::simulation_bounded::Universe>) -> Result<Self, Box<dyn Error>> {
        let (camera, title) = if let Some(geometry) = &closed {
            (Camera::new_closed(camera_distance, geometry.radius), "GALAXY // GPU — Closed universe")
        } else {
            (Camera::new(camera_distance), WINDOW_TITLE)
        };
        let window = Arc::new(WindowBuilder::new()
            .with_title(title)
            .with_inner_size(PhysicalSize::new(960, 640))
            .build(event_loop)?);
        let renderer = pollster::block_on(Renderer::new(window.clone(), &scene, closed))?;
        let refresh_hz = window.current_monitor().and_then(|monitor| monitor.refresh_rate_millihertz())
            .filter(|&rate| rate > 0).map_or(60.0, |rate| f64::from(rate) / 1000.0);
        let now = Instant::now();
        Ok(Self {
            window, title, renderer, camera, started: now, last_frame: now, last_tick: now,
            time_multiplier: 1.0, paused: false, playback: Playback::default(),
            modifiers: ModifiersState::empty(), warp_steps: 0, warp_title_steps: 0,
            pacing: FramePacing::new(Duration::from_secs_f64(refresh_hz.recip())),
            gpu_pacing: GpuPacing::Submitted(now),
            redraw_requested: None, drawable: true, occluded: false,
        })
    }

    fn handle_key(&mut self, event: winit::event::KeyEvent, target: &EventLoopWindowTarget<()>) {
        if event.repeat { return; }
        let pressed = event.state == ElementState::Pressed;
        let physical = match event.physical_key {
            PhysicalKey::Code(code) => Some(code),
            _ => None,
        };
        let character = match &event.logical_key {
            Key::Character(value) => value.as_str(),
            _ => "",
        };
        self.camera.set_key(physical, character, pressed);
        if !pressed { return; }

        match controls::action(physical, character, self.modifiers.shift_key()) {
            Some(Action::Exit) => target.exit(),
            Some(Action::Show(overlay)) => {
                self.renderer.toggle_object_overlay(overlay);
                self.pacing.redraw();
            }
            Some(Action::Warp(steps)) => {
                self.accrue_playback(Instant::now());
                self.warp_steps = self.warp_steps.saturating_add(steps);
                self.redraw_requested = None;
                self.update_window_title();
            }
            Some(Action::Pause) => {
                self.accrue_playback(Instant::now());
                self.paused = !self.paused;
                self.update_window_title();
                self.pacing.redraw();
            }
            Some(Action::Follow) => self.camera.toggle_follow(),
            Some(Action::Speed(factor)) => {
                let multiplier = (self.time_multiplier * factor).clamp(1.0, MAX_TIME_MULTIPLIER);
                if multiplier != self.time_multiplier {
                    self.accrue_playback(Instant::now());
                    self.time_multiplier = multiplier;
                    self.pacing.redraw();
                }
            }
            None => {}
        }
    }

    fn handle_window_event(&mut self, event: WindowEvent, target: &EventLoopWindowTarget<()>) {
        match event {
            WindowEvent::CloseRequested => target.exit(),
            WindowEvent::KeyboardInput { event, .. } => self.handle_key(event, target),
            WindowEvent::ModifiersChanged(modifiers) => self.modifiers = modifiers.state(),
            WindowEvent::MouseWheel { delta, .. } => self.camera.scroll(delta, self.modifiers.shift_key()),
            WindowEvent::Resized(size) => {
                self.drawable = size.width != 0 && size.height != 0;
                self.redraw_requested = None;
                self.renderer.resize(size);
                self.pacing.redraw();
            },
            WindowEvent::Occluded(occluded) => {
                self.occluded = occluded;
                self.redraw_requested = None;
                self.pacing.redraw();
            },
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => self.camera.set_dragging(state == ElementState::Pressed),
            WindowEvent::CursorMoved { position, .. } => self.camera.move_pointer(position),
            WindowEvent::Focused(false) => {
                self.camera.clear_held_input();
                self.modifiers = ModifiersState::empty();
            },
            WindowEvent::RedrawRequested => self.draw(target),
            _ => {}
        }
    }

    fn update_window_title(&mut self) {
        self.warp_title_steps = self.warp_steps;
        if self.warp_steps > 0 {
            let pause = if self.paused { " (paused)" } else { "" };
            self.window.set_title(&format!(
                "{} · Time warp · {} steps left{pause}", self.title, self.warp_steps,
            ));
        } else {
            if self.paused {
                self.window.set_title(&format!("{} · paused (Space to resume)", self.title));
            } else {
                self.window.set_title(self.title);
            }
        }
    }

    fn accrue_playback(&mut self, now: Instant) {
        let limited = self.warp_steps == 0 && !self.paused
            && self.playback.accrue(now - self.last_tick, self.time_multiplier);
        self.last_tick = now;
        self.renderer.update_limit((now - self.started).as_secs_f32(), limited);
    }

    fn frame_multiplier(&self) -> f32 {
        if self.paused { 1.0 } else { self.time_multiplier }
    }

    fn physics_ready(&mut self, target: &EventLoopWindowTarget<()>) -> bool {
        match self.renderer.gpu_idle() {
            Ok(idle) => idle,
            Err(error) => {
                eprintln!("Simulation failed: {error}");
                target.exit();
                false
            }
        }
    }

    fn tick(&mut self, target: &EventLoopWindowTarget<()>) {
        let now = Instant::now();
        self.accrue_playback(now);
        let idle = self.physics_ready(target);
        if let Some(wake) = self.gpu_pacing.wait_until(now, idle) {
            target.set_control_flow(ControlFlow::WaitUntil(wake));
            return;
        }

        if self.warp_steps == 0 && self.warp_title_steps > 0
            || self.warp_title_steps.saturating_sub(self.warp_steps) >= WARP_TITLE_INTERVAL
        {
            self.update_window_title();
        }

        let warping = self.warp_steps > 0;
        let can_draw = !warping && self.drawable && !self.occluded;
        let step_ready = !self.paused && self.playback.step_ready();
        if can_draw && self.pacing.draw_due(now, self.frame_multiplier(), step_ready) {
            let requested = *self.redraw_requested.get_or_insert_with(|| {
                self.window.request_redraw();
                now
            });
            // Give the redraw event a chance to arrive. If the compositor
            // defers it, keep stepping instead of waiting for a surface frame.
            if now - requested < REDRAW_GRACE {
                target.set_control_flow(ControlFlow::WaitUntil(requested + REDRAW_GRACE));
                return;
            }
        }

        if warping || step_ready {
            if let Err(error) = self.renderer.step((now - self.started).as_secs_f32(), self.camera.tracking_mass(), self.warp_steps <= 1) {
                eprintln!("Simulation failed: {error}");
                target.exit();
                return;
            }
            if warping {
                self.warp_steps -= 1;
                if self.warp_steps == 0 {
                    self.pacing.redraw();
                }
            } else {
                self.playback.take_step();
                self.pacing.stepped();
            }
            let wake = self.gpu_pacing.submitted(Instant::now());
            target.set_control_flow(ControlFlow::WaitUntil(wake));
            return;
        }

        let mut wake = (!self.paused).then(|| now + self.playback.until_step(self.time_multiplier));
        if can_draw {
            let next_draw = self.pacing.next_draw(now, self.frame_multiplier());
            if next_draw > now {
                wake = Some(wake.map_or(next_draw, |step| step.min(next_draw)));
            }
        }
        target.set_control_flow(wake.map_or(ControlFlow::Wait, ControlFlow::WaitUntil));
    }

    fn draw(&mut self, target: &EventLoopWindowTarget<()>) {
        self.redraw_requested = None;
        let now = Instant::now();
        if self.warp_steps > 0 || !self.drawable || self.occluded
            || !self.pacing.draw_due(now, self.frame_multiplier(), !self.paused && self.playback.step_ready())
        {
            return;
        }
        let idle = self.physics_ready(target);
        if self.gpu_pacing.wait_until(now, idle).is_some() { return; }
        let dt = now.duration_since(self.last_frame).as_secs_f32().min(0.25);
        self.last_frame = now;
        self.pacing.drew(now);
        let time = now.duration_since(self.started).as_secs_f32();
        let tracking_mass = self.camera.tracking_mass();
        let projection = self.renderer.projection();
        let focus = self.renderer.closed_focus();
        let framing = if tracking_mass {
            self.renderer.follow_framing(time)
        } else {
            None
        };
        self.camera.update(dt, framing, projection, self.modifiers.shift_key(), focus);
        if let Err(err) = self.renderer.render(
            &self.window,
            self.camera.view(),
            self.playback.prediction(),
            self.time_multiplier,
            self.camera.following(),
            self.paused,
            time,
        ) {
            eprintln!("Rendering failed: {err}");
            target.exit();
        } else {
            self.gpu_pacing = GpuPacing::Submitted(Instant::now());
        }
    }
}

pub fn run() -> Result<(), Box<dyn Error>> {
    let (scene, camera_distance, closed) = match Launch::parse(std::env::args().skip(1))? {
        Launch::Help => {
            launch::print_help();
            return Ok(());
        }
        Launch::ListScenarios => {
            launch::print_scenarios();
            return Ok(());
        }
        Launch::Run { scenario, options, star_retention, star_lifetime, magnetic_strength, antipode,
            thermal_settling, black_hole_bursts } => {
            let overrides = launch::Overrides { star_retention, star_lifetime, magnetic_strength, thermal_settling };
            let (scenario, values, overrides, antipode) = match scenario {
                Some(scenario) => (scenario, scenario.launch_values(&options)?, overrides, antipode),
                None => match scenario_picker::choose(crate::scenario::DEFAULT.launch_values(&options)?, overrides, antipode)? {
                    Some(selection) => (selection.scenario, selection.values, selection.overrides, selection.antipode),
                    None => return Ok(()),
                },
            };
            #[cfg(target_os = "linux")]
            lower_cpu_priority();
            let mut scene = scenario.initial_scene(&values)?;
            let closed = antipode.map(|distance| crate::simulation_bounded::initialize(
                &scene, distance, scenario, &values, overrides.star_lifetime, overrides.magnetic_strength, overrides.thermal_settling,
            ));
            if let Some(star_retention) = overrides.star_retention {
                scene.star_retention = star_retention;
            }
            if let Some(seconds) = overrides.star_lifetime {
                scene.set_star_lifetime(seconds);
            }
            if let Some(scale) = overrides.magnetic_strength {
                scene.set_magnetic_strength(scale);
            }
            if closed.is_none() && black_hole_bursts {
                scene.enable_black_hole_bursts();
            }
            (scene, scenario.camera_distance, closed)
        }
    };
    let event_loop = EventLoop::new()?;
    let mut app = App::new(&event_loop, scene, camera_distance, closed)?;
    event_loop.run(move |event, target| match event {
        Event::WindowEvent { window_id, event } if window_id == app.window.id() => app.handle_window_event(event, target),
        Event::AboutToWait => app.tick(target),
        _ => {}
    })?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn lower_cpu_priority() {
    const BACKGROUND_NICE: i32 = 10;
    // Set the launch thread before winit or the driver creates workers, which
    // inherit its nice value. Keep a lower priority inherited from the caller.
    let current = unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) };
    if current < BACKGROUND_NICE && unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, BACKGROUND_NICE) } != 0 {
        eprintln!("Could not lower CPU priority: {}", std::io::Error::last_os_error());
    } else {
        eprintln!("CPU scheduling: nice +{}", current.max(BACKGROUND_NICE));
    }
}
