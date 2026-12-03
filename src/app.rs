use crate::galaxy::Galaxy;
use crate::renderer::{Renderer, HEIGHT, WIDTH};
use minifb::{Key, MouseButton, MouseMode, ScaleMode, Window, WindowOptions};
use std::time::Instant;

pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut window = Window::new(
        "GALAXY // a little demoscene tribute — ESC to exit",
        WIDTH,
        HEIGHT,
        WindowOptions {
            resize: true,
            scale_mode: ScaleMode::AspectRatioStretch,
            ..WindowOptions::default()
        },
    )?;
    window.set_target_fps(60);

    let galaxy = Galaxy::new(WIDTH, HEIGHT);
    let mut renderer = Renderer::new();
    let start = Instant::now();
    let mut tilt = 1.07_f32;
    let mut previous_mouse_y: Option<f32> = None;
    while window.is_open() && !window.is_key_down(Key::Escape) {
        if window.get_mouse_down(MouseButton::Left) {
            if let Some((_, y)) = window.get_mouse_pos(MouseMode::Discard) {
                if let Some(previous_y) = previous_mouse_y {
                    tilt = (tilt + (y - previous_y) * 0.005).clamp(0.0, std::f32::consts::FRAC_PI_2);
                }
                previous_mouse_y = Some(y);
            } else {
                previous_mouse_y = None;
            }
        } else {
            previous_mouse_y = None;
        }
        renderer.render(&galaxy, start.elapsed().as_secs_f32(), tilt);
        window.update_with_buffer(renderer.buffer(), WIDTH, HEIGHT)?;
    }
    Ok(())
}
