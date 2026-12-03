use crate::galaxy::Galaxy;
use crate::gpu::Renderer;
use std::{sync::Arc, time::Instant};
use winit::{
    dpi::PhysicalSize,
    event::{ElementState, Event, MouseButton, WindowEvent},
    event_loop::EventLoop,
    keyboard::{KeyCode, PhysicalKey},
    window::{Fullscreen, WindowBuilder},
};

pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    let event_loop = EventLoop::new()?;
    let window = Arc::new(WindowBuilder::new()
        .with_title("GALAXY // GPU — drag to tilt, ESC to exit")
        .with_inner_size(PhysicalSize::new(960, 640))
        .with_fullscreen(Some(Fullscreen::Borderless(None)))
        .build(&event_loop)?);
    let galaxy = Galaxy::new(960, 640);
    let mut renderer = pollster::block_on(Renderer::new(window.clone(), &galaxy))?;
    let start = Instant::now();
    let mut tilt = 1.07_f32;
    let mut dragging = false;
    let mut previous_y: Option<f64> = None;
    event_loop.run(move |event, target| match event {
        Event::WindowEvent { window_id, event } if window_id == window.id() => match event {
            WindowEvent::CloseRequested => target.exit(),
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed && event.physical_key == PhysicalKey::Code(KeyCode::Escape) => target.exit(),
            WindowEvent::Resized(size) => renderer.resize(size),
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => {
                dragging = state == ElementState::Pressed;
                previous_y = None;
            }
            WindowEvent::CursorMoved { position, .. } => {
                if dragging {
                    if let Some(y) = previous_y {
                        tilt = (tilt + (position.y - y) as f32 * 0.005).clamp(0.0, std::f32::consts::FRAC_PI_2);
                    }
                    previous_y = Some(position.y);
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(err) = renderer.render(start.elapsed().as_secs_f32(), tilt) {
                    eprintln!("Rendering failed: {err}");
                    target.exit();
                }
            }
            _ => {}
        },
        Event::AboutToWait => window.request_redraw(),
        _ => {}
    })?;
    Ok(())
}
