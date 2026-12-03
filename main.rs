use minifb::{Key, ScaleMode, Window, WindowOptions};
use std::f32::consts::TAU;
use std::time::Instant;

const WIDTH: usize = 960;
const HEIGHT: usize = 640;

struct Star {
    radius: f32,
    angle: f32,
    height: f32,
    brightness: f32,
    tint: [f32; 3],
    phase: f32,
}

fn random(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*seed >> 32) as f32 / u32::MAX as f32
}

fn add_pixel(buffer: &mut [u32], x: i32, y: i32, color: [f32; 3], strength: f32) {
    if x < 0 || y < 0 || x >= WIDTH as i32 || y >= HEIGHT as i32 {
        return;
    }
    let pixel = &mut buffer[y as usize * WIDTH + x as usize];
    let r = ((*pixel >> 16) & 255) as f32 + color[0] * strength;
    let g = ((*pixel >> 8) & 255) as f32 + color[1] * strength;
    let b = (*pixel & 255) as f32 + color[2] * strength;
    *pixel = ((r.min(255.0) as u32) << 16)
        | ((g.min(255.0) as u32) << 8)
        | b.min(255.0) as u32;
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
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

    let mut seed = 0x1995_cafe_u64;
    let stars: Vec<Star> = (0..6500)
        .map(|_| {
            let radius = random(&mut seed).sqrt();
            let arm = (random(&mut seed) * 4.0).floor();
            let scatter = (random(&mut seed) - 0.5) * (0.30 + radius * 1.05);
            let tint = match (random(&mut seed) * 4.0) as u8 {
                0 => [110.0, 150.0, 255.0],
                1 => [180.0, 120.0, 255.0],
                2 => [110.0, 205.0, 255.0],
                _ => [255.0, 205.0, 155.0],
            };
            Star {
                radius,
                angle: arm * TAU / 4.0 + radius * 5.5 + scatter,
                height: (random(&mut seed) - 0.5) * (0.025 + (1.0 - radius) * 0.16),
                brightness: 0.2 + random(&mut seed) * 0.8,
                tint,
                phase: random(&mut seed) * TAU,
            }
        })
        .collect();
    let background: Vec<(usize, usize, f32)> = (0..450)
        .map(|_| {
            (
                (random(&mut seed) * (WIDTH - 1) as f32) as usize,
                (random(&mut seed) * (HEIGHT - 1) as f32) as usize,
                0.08 + random(&mut seed) * 0.32,
            )
        })
        .collect();
    let mut buffer = vec![0; WIDTH * HEIGHT];
    let start = Instant::now();
    while window.is_open() && !window.is_key_down(Key::Escape) {
        let t = start.elapsed().as_secs_f32();
        // A dark blue background with faint fixed stars provides depth.
        buffer.fill(0x020310);
        for &(x, y, brightness) in &background {
            add_pixel(&mut buffer, x as i32, y as i32, [120.0, 150.0, 220.0], brightness);
        }
        for star in &stars {
            let angle = star.angle + t * 0.17;
            let x = star.radius * angle.cos();
            let y = star.radius * angle.sin();
            // Tilt the galaxy disc and project it with a gentle perspective.
            let depth = y * 0.7 + star.height * 0.7;
            let vertical = y * 0.48 - star.height * 0.88;
            let perspective = 1.0 / (1.8 - depth * 0.4);
            let sx = (WIDTH as f32 * 0.5 + x * perspective * 700.0) as i32;
            let sy = (HEIGHT as f32 * 0.5 + vertical * perspective * 700.0) as i32;
            let twinkle = 0.8 + 0.2 * (t * 2.0 + star.phase).sin();
            let brightness = star.brightness * twinkle * (0.65 + (1.0 - star.radius) * 0.7);
            let tint = if star.radius < 0.13 { [255.0, 220.0, 185.0] } else { star.tint };
            add_pixel(&mut buffer, sx, sy, tint, brightness);
            if brightness > 0.55 {
                for (dx, dy, glow) in [(-1, 0, 0.18), (1, 0, 0.18), (0, -1, 0.18), (0, 1, 0.18)] {
                    add_pixel(&mut buffer, sx + dx, sy + dy, tint, brightness * glow);
                }
            }
        }
        window.update_with_buffer(&buffer, WIDTH, HEIGHT)?;
    }
    Ok(())
}
