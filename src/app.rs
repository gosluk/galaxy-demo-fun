use crate::galaxy::Galaxy;
use crate::renderer::{Renderer, HEIGHT, WIDTH};
use minifb::{Key, ScaleMode, Window, WindowOptions};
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
    while window.is_open() && !window.is_key_down(Key::Escape) {
        renderer.render(&galaxy, start.elapsed().as_secs_f32());
        window.update_with_buffer(renderer.buffer(), WIDTH, HEIGHT)?;
    }
    Ok(())
}
