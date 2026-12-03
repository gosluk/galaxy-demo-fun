use crate::galaxy::Galaxy;

pub const WIDTH: usize = 960;
pub const HEIGHT: usize = 640;

pub struct Renderer {
    buffer: Vec<u32>,
    light: Vec<[f32; 3]>,
}

impl Renderer {
    pub fn new() -> Self {
        Self { buffer: vec![0; WIDTH * HEIGHT], light: vec![[0.0; 3]; WIDTH * HEIGHT] }
    }

    pub fn buffer(&self) -> &[u32] {
        &self.buffer
    }

    pub fn render(&mut self, galaxy: &Galaxy, time: f32, tilt: f32) {
        self.light.fill([0.002, 0.003, 0.012]);
        for star in &galaxy.background {
            self.draw_star(star.x as f32, star.y as f32, [120.0, 150.0, 220.0], star.brightness);
        }
        let (sin_tilt, cos_tilt) = tilt.sin_cos();
        // The galaxy gently rocks around X and Y, with a smaller Z rotation.
        let (sx_rot, cx_rot) = (0.08 * (time * 0.10).sin()).sin_cos();
        let (sy_rot, cy_rot) = (0.05 * (time * 0.10).cos()).sin_cos();
        let (sz_rot, cz_rot) = (0.025 * (time * 0.07).sin()).sin_cos();
        for star in &galaxy.stars {
            let (x, y, height) = star.position(time);
            // Broad overlapping clouds dim some stars and leave irregular clearings.
            let clouds = ((x * 8.0 + 1.2).sin() * (y * 9.0 - 0.4).cos()
                + 0.55 * (x * 15.0 + y * 11.0).sin()
                + 0.35 * (y * 19.0 - x * 5.0).cos()) * 0.5;
            let dust = 1.0 - 0.72 * (clouds + 0.15).max(0.0).min(1.0);
            let y1 = y * cx_rot - height * sx_rot;
            let z1 = y * sx_rot + height * cx_rot;
            let x2 = x * cy_rot + z1 * sy_rot;
            let height = -x * sy_rot + z1 * cy_rot;
            let x = x2 * cz_rot - y1 * sz_rot;
            let y = x2 * sz_rot + y1 * cz_rot;
            // Tilt the galaxy disc and project it with a gentle perspective.
            let depth = y * sin_tilt + height * cos_tilt;
            let vertical = y * cos_tilt - height * sin_tilt;
            let perspective = 1.0 / (1.8 - depth * 0.4);
            let sx = WIDTH as f32 * 0.5 + x * perspective * 700.0;
            let sy = HEIGHT as f32 * 0.5 + vertical * perspective * 700.0;
            let twinkle = 0.8 + 0.2 * (time * 2.0 + star.phase).sin();
            let brightness = star.brightness * twinkle * dust;
            self.draw_star(sx, sy, star.tint, brightness);
        }
        // Compress intense light before converting to display RGB, preserving color.
        for (pixel, light) in self.buffer.iter_mut().zip(&self.light) {
            let luminance = 0.2126 * light[0] + 0.7152 * light[1] + 0.0722 * light[2];
            let scale = 0.8 / (1.0 + luminance * 0.8);
            let channel = |v: f32| {
                let v = (v * scale).max(0.0);
                ((0.55 * v.sqrt() + 0.45 * v).min(1.0) * 255.0) as u32
            };
            *pixel = channel(light[0]) << 16 | channel(light[1]) << 8 | channel(light[2]);
        }
    }

    // Distribute the core between pixels for smooth movement, with a faint halo.
    fn draw_star(&mut self, x: f32, y: f32, color: [f32; 3], brightness: f32) {
        if x < -2.0 || y < -2.0 || x >= WIDTH as f32 + 1.0 || y >= HEIGHT as f32 + 1.0 {
            return;
        }
        let left = x.floor() as i32;
        let top = y.floor() as i32;
        let fx = x - left as f32;
        let fy = y - top as f32;
        for (dx, dy, weight) in [
            (0, 0, (1.0 - fx) * (1.0 - fy)),
            (1, 0, fx * (1.0 - fy)),
            (0, 1, (1.0 - fx) * fy),
            (1, 1, fx * fy),
        ] {
            self.add_pixel(left + dx, top + dy, color, brightness * weight * 0.85);
        }
        let cx = x.round() as i32;
        let cy = y.round() as i32;
        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            self.add_pixel(cx + dx, cy + dy, color, brightness * 0.07);
        }
        if brightness > 0.9 {
            for (dx, dy) in [(-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                self.add_pixel(cx + dx, cy + dy, color, brightness * 0.025);
            }
        }
    }

    fn add_pixel(&mut self, x: i32, y: i32, color: [f32; 3], strength: f32) {
        if x < 0 || y < 0 || x >= WIDTH as i32 || y >= HEIGHT as i32 {
            return;
        }
        let pixel = &mut self.light[y as usize * WIDTH + x as usize];
        let strength = strength / 255.0;
        pixel[0] += color[0] * strength;
        pixel[1] += color[1] * strength;
        pixel[2] += color[2] * strength;
    }
}
