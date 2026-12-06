use super::{
    camera::Camera,
    geometry::{add, length, scale, Vector, ORIGIN},
    physics::{Particle, Universe, DT},
};
use crate::simulation::BLACK_HOLE;
use minifb::{Key, KeyRepeat, MouseButton, MouseMode, Window, WindowOptions};
use std::{error::Error, sync::mpsc, time::Instant};

const WIDTH: usize = 960;
const HEIGHT: usize = 640;

pub(super) fn run(universe: Universe, distance: f64, scenario: &str, sky: Vec<[f32; 4]>) -> Result<(), Box<dyn Error>> {
    let title = format!("Galaxy · Closed universe · {scenario}");
    let mut window = Window::new(&title, WIDTH, HEIGHT, WindowOptions { resize: true, ..WindowOptions::default() })?;
    window.set_target_fps(60);
    let mut camera = Camera::new(universe.radius, distance);
    let mut particles = universe.particles.clone();
    let mut target = mass_direction(&particles).unwrap_or(ORIGIN);
    let (request, pending) = mpsc::sync_channel::<()>(1);
    let (completed, receive) = mpsc::sync_channel(1);
    eprintln!("{title}: {} bodies, antipode distance {:.4} units",
        particles.len(), universe.radius * std::f64::consts::PI);
    std::thread::Builder::new().name("closed-universe".into()).spawn(move || {
        let mut universe = universe;
        universe.start_gpu();
        while pending.recv().is_ok() {
            universe.step();
            if completed.send((universe.steps, universe.particles.clone(), mass_direction(&universe.particles))).is_err() {
                break;
            }
        }
    })?;

    let sky: Vec<_> = sky.into_iter().enumerate().map(|(index, star)| {
        let [x, y, z, brightness] = star.map(f64::from);
        let w = ((index as f64 * 0.6180339887498949).fract() - 0.5) * 1.9;
        let size = (1.0 - w * w).sqrt();
        let position = [size * x, size * y, size * z, w];
        (scale(position, length(position).recip()), (brightness * 45.0).clamp(8.0, 78.0) as u32)
    }).collect();
    let mut buffer = vec![0; WIDTH * HEIGHT];
    let mut last_frame = Instant::now();
    let mut title_at = last_frame;
    let mut steps = 0;
    let mut in_flight = false;
    let mut paused = false;
    let mut warp = 0_u32;
    let mut speed = 1.0_f64;
    let mut elapsed = 0.0_f64;
    let mut following = false;
    let mut last_pointer = None;
    while window.is_open() && !window.is_key_pressed(Key::Escape, KeyRepeat::No) {
        match receive.try_recv() {
            Ok((done, snapshot, center)) => {
                steps = done;
                in_flight = false;
                particles = snapshot;
                target = center.unwrap_or(target);
            }
            Err(mpsc::TryRecvError::Empty) => {}
            Err(mpsc::TryRecvError::Disconnected) => return Err("Closed universe simulation stopped".into()),
        }
        let now = Instant::now();
        let dt = (now - last_frame).as_secs_f64().min(0.25);
        last_frame = now;
        let shift = window.is_key_down(Key::LeftShift) || window.is_key_down(Key::RightShift);
        if window.is_key_pressed(Key::Space, KeyRepeat::No) { paused = !paused; }
        if window.is_key_pressed(Key::P, KeyRepeat::No) { warp = warp.saturating_add(if shift { 1000 } else { 100 }); }
        if window.is_key_pressed(Key::F, KeyRepeat::No) { following = !following; }
        if window.is_key_pressed(Key::Equal, KeyRepeat::No) || window.is_key_pressed(Key::NumPadPlus, KeyRepeat::No) {
            speed = (speed * 2.0).min(65536.0);
        }
        if window.is_key_pressed(Key::Minus, KeyRepeat::No) || window.is_key_pressed(Key::NumPadMinus, KeyRepeat::No) {
            speed = (speed * 0.5).max(1.0);
        }
        elapsed = if paused { 0.0 } else { (elapsed + dt * speed).min(2.0 * DT) };
        if !in_flight && (warp > 0 || elapsed >= DT) {
            request.send(())?;
            in_flight = true;
            if warp > 0 {
                warp -= 1;
            } else {
                elapsed -= DT;
            }
        }

        let movement = if shift { 3.0 * dt } else { dt };
        let axis = |positive, negative| (i32::from(window.is_key_down(positive)) - i32::from(window.is_key_down(negative))) as f64;
        let pan = axis(Key::Right, Key::Left);
        let tilt = axis(Key::Down, Key::Up);
        let travel = axis(Key::NumPad5, Key::NumPad0);
        let scroll = window.get_scroll_wheel().map_or(0.0, |(_, y)| f64::from(y));
        if pan != 0.0 || tilt != 0.0 || travel != 0.0 || scroll != 0.0 {
            following = false;
            camera.translate(pan * movement * 0.7, tilt * movement * 0.7,
                travel * movement * 0.7 + scroll * if shift { 0.72 } else { 0.24 });
        }

        let (orbit_right, orbit_down) = orbit_input(&window);
        if orbit_right != 0.0 || orbit_down != 0.0 {
            let rate = 0.85 * movement / orbit_right.hypot(orbit_down).max(1.0);
            camera.orbit(target, orbit_right * rate, orbit_down * rate);
        } else if following {
            camera.aim(target);
        }
        let pointer = if window.get_mouse_down(MouseButton::Left) { window.get_mouse_pos(MouseMode::Discard) } else { None };
        if let (Some((x, y)), Some((previous_x, previous_y))) = (pointer, last_pointer) {
            if x != previous_x || y != previous_y {
                following = false;
                camera.turn(f64::from(x - previous_x) * 0.003, f64::from(y - previous_y) * 0.003);
            }
        }
        last_pointer = pointer;
        if (now - title_at).as_millis() >= 250 {
            title_at = now;
            let mode = if warp > 0 { format!(" · warp {warp}") } else if paused { " · paused".into() } else { String::new() };
            window.set_title(&format!("{title} · {} bodies · step {steps} · {speed}×{mode}", particles.len()));
        }
        draw(&mut buffer, &particles, &sky, &camera);
        window.update_with_buffer(&buffer, WIDTH, HEIGHT)?;
    }
    Ok(())
}

fn orbit_input(window: &Window) -> (f64, f64) {
    let bindings = [
        (Key::Q, Key::NumPad7, -1, -1), (Key::W, Key::NumPad8, 0, -1), (Key::E, Key::NumPad9, 1, -1),
        (Key::A, Key::NumPad4, -1, 0), (Key::D, Key::NumPad6, 1, 0),
        (Key::Z, Key::NumPad1, -1, 1), (Key::S, Key::NumPad2, 0, 1), (Key::C, Key::NumPad3, 1, 1),
    ];
    let mut x = 0_i32;
    let mut y = 0_i32;
    for (letter, digit, right, down) in bindings {
        if window.is_key_down(letter) || window.is_key_down(digit) {
            x += right;
            y += down;
        }
    }
    (f64::from(x.signum()), f64::from(y.signum()))
}

fn mass_direction(particles: &[Particle]) -> Option<Vector> {
    let mut sum = [0.0; 4];
    let mut mass = 0.0;
    for p in particles {
        sum = add(sum, scale(p.source.at, p.source.mass));
        mass += p.source.mass;
    }
    let norm = length(sum);
    (norm > 0.25 * mass).then(|| scale(sum, norm.recip()))
}

fn draw(buffer: &mut [u32], particles: &[Particle], sky: &[(Vector, u32)], camera: &Camera) {
    buffer.fill(0x050811);
    for &(at, brightness) in sky {
        let Some(([x, y, z], _)) = camera.view(at) else { continue };
        let (x, y) = project(x, y, z);
        if (0..WIDTH as i32).contains(&x) && (0..HEIGHT as i32).contains(&y) {
            buffer[y as usize * WIDTH + x as usize] = ((brightness / 3) << 16) | ((brightness / 2) << 8) | brightness;
        }
    }
    for p in particles {
        if p.color == [0; 3] { continue; }
        let Some(([x, y, z], distance)) = camera.view(p.source.at) else { continue };
        let (x, y) = project(x, y, z);
        if !(-12..WIDTH as i32 + 12).contains(&x) || !(-12..HEIGHT as i32 + 12).contains(&y) {
            continue;
        }
        let radius = if p.kind == BLACK_HOLE { 4 } else { (580.0 * p.radius / distance).clamp(0.0, 12.0) as i32 };
        let brightness = (2.5 / distance).clamp(0.18, 1.0);
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                let r2 = dx * dx + dy * dy;
                if r2 > radius * radius || p.kind == BLACK_HOLE && r2 < (radius - 1).pow(2) { continue; }
                let px = x + dx;
                let py = y + dy;
                if (0..WIDTH as i32).contains(&px) && (0..HEIGHT as i32).contains(&py) {
                    let pixel = &mut buffer[py as usize * WIDTH + px as usize];
                    let mut color = 0;
                    for (channel, shift) in p.color.into_iter().zip([16, 8, 0]) {
                        let added = (f64::from(channel) * brightness) as u32;
                        color |= (((*pixel >> shift) & 255) + added).min(255) << shift;
                    }
                    *pixel = color;
                }
            }
        }
    }
}

fn project(x: f64, y: f64, z: f64) -> (i32, i32) {
    ((WIDTH as f64 * 0.5 + 580.0 * x / z).round() as i32,
     (HEIGHT as f64 * 0.5 + 580.0 * y / z).round() as i32)
}
