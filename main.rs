use std::f64::consts::TAU;
use std::io::{self, IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static RUNNING: AtomicBool = AtomicBool::new(true);

// Restore the terminal when Ctrl+C is pressed.
extern "C" fn stop(_: i32) {
    RUNNING.store(false, Ordering::Relaxed);
}

#[cfg(unix)]
unsafe extern "C" {
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
}

struct Screen;
impl Drop for Screen {
    fn drop(&mut self) {
        let _ = io::stdout().write_all(b"\x1b[0m\x1b[?25h\x1b[?1049l");
        let _ = io::stdout().flush();
    }
}

struct Star {
    radius: f64,
    angle: f64,
    height: f64,
    brightness: f64,
    color: u8,
}

// A fixed seed makes the galaxy stable between frames and runs.
fn random(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*seed >> 32) as f64 / u32::MAX as f64
}

fn size() -> (usize, usize) {
    let output = std::process::Command::new("stty").arg("size").output();
    if let Ok(output) = output {
        if let Ok(text) = String::from_utf8(output.stdout) {
            let mut values = text.split_whitespace().filter_map(|v| v.parse::<usize>().ok());
            if let (Some(rows), Some(cols)) = (values.next(), values.next()) {
                return (cols.clamp(20, 240), rows.clamp(10, 100));
            }
        }
    }
    (80, 24)
}

fn main() -> io::Result<()> {
    if !io::stdout().is_terminal() {
        eprintln!("Run this demo in a terminal that supports ANSI colors.");
        return Ok(());
    }
    #[cfg(unix)]
    unsafe { signal(2, stop); }

    let mut seed = 0x1995_cafe_u64;
    let stars: Vec<_> = (0..1600).map(|_| {
        let r = random(&mut seed).sqrt();
        let arm = (random(&mut seed) * 4.0).floor();
        Star {
            radius: r,
            angle: arm * TAU / 4.0 + r * 5.0 + (random(&mut seed) - 0.5) * (0.3 + r * 1.1),
            height: (random(&mut seed) - 0.5) * (0.05 + (1.0 - r) * 0.25),
            brightness: random(&mut seed),
            color: (random(&mut seed) * 4.0) as u8,
        }
    }).collect();

    let mut stdout = io::stdout().lock();
    write!(stdout, "\x1b[?1049h\x1b[?25l\x1b[2J")?;
    stdout.flush()?;
    let _screen = Screen;
    let start = Instant::now();
    let mut dimensions = size();
    let mut frame = 0_u64;
    while RUNNING.load(Ordering::Relaxed) {
        let frame_start = Instant::now();
        if frame % 30 == 0 { dimensions = size(); }
        let (width, height) = dimensions;
        let t = start.elapsed().as_secs_f64();
        let mut pixels = vec![(0_u8, ' '); width * height];
        for star in &stars {
            let a = star.angle + t * (0.18 + 0.12 * (1.0 - star.radius));
            let x = star.radius * a.cos();
            let y = star.radius * a.sin();
            // Tilt the disc towards the viewer and apply a little perspective.
            let depth = y * 0.55 + star.height * 0.84;
            let vertical = y * 0.48 - star.height * 0.88;
            let perspective = 1.0 / (1.7 - depth * 0.45);
            let scale = (height as f64 * 0.85).min(width as f64 * 0.37);
            let sx = width as f64 / 2.0 + x * perspective * scale * 2.0;
            let sy = height as f64 * 0.49 + vertical * perspective * scale;
            if sx < 0.0 || sy < 1.0 || sx >= width as f64 || sy >= (height - 2) as f64 { continue; }
            let twinkle = ((t * 2.0 + star.angle * 17.0).sin() + 1.0) * 0.5;
            let light = (star.brightness * 0.65 + twinkle * 0.2 + (1.0 - star.radius) * 0.35).clamp(0.0, 1.0);
            let level = (light * 5.0) as u8 + 1;
            let glyph = match level { 1 => '.', 2 => '·', 3 => '*', 4 => '✦', _ => '✷' };
            let index = sy as usize * width + sx as usize;
            let color = if star.radius < 0.18 { 3 } else { star.color };
            let value = level * 4 + color;
            if value > pixels[index].0 { pixels[index] = (value, glyph); }
        }
        let mut out = String::with_capacity(width * height * 3);
        out.push_str("\x1b[H");
        let mut last = 255;
        for row in 0..height {
            for col in 0..width {
                if row == height - 1 && col == width - 1 { break; }
                let (value, glyph) = pixels[row * width + col];
                if value != last {
                    if value == 0 { out.push_str("\x1b[0m"); }
                    else {
                        let level = value / 4;
                        let color = value % 4;
                        let (r, g, b) = match color {
                            0 => (55 + level * 25, 70 + level * 25, 130 + level * 20),
                            1 => (95 + level * 25, 55 + level * 20, 130 + level * 20),
                            2 => (55 + level * 25, 100 + level * 25, 140 + level * 18),
                            _ => (130 + level * 20, 95 + level * 25, 70 + level * 25),
                        };
                        use std::fmt::Write as _;
                        let _ = write!(out, "\x1b[38;2;{r};{g};{b}m");
                    }
                    last = value;
                }
                out.push(glyph);
            }
            if row < height - 1 { out.push_str("\r\n"); }
        }
        out.push_str("\x1b[0m\x1b[2;3H\x1b[38;2;130;120;190m G A L A X Y   / /   1 9 9 5 \x1b[0m");
        let footer = format!("\x1b[{};3H\x1b[38;2;110;100;145m[ CTRL+C TO EXIT ]\x1b[0m", height - 1);
        out.push_str(&footer);
        stdout.write_all(out.as_bytes())?;
        stdout.flush()?;
        frame += 1;
        thread::sleep(Duration::from_millis(33).saturating_sub(frame_start.elapsed()));
    }
    drop(stdout);
    Ok(())
}
