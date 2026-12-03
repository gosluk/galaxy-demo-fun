use crate::galaxy::Galaxy;

pub const WIDTH: usize = 960;
pub const HEIGHT: usize = 640;

pub struct Renderer {
    buffer: Vec<u32>,
}

impl Renderer {
    pub fn new() -> Self {
        Self { buffer: vec![0; WIDTH * HEIGHT] }
    }

    pub fn buffer(&self) -> &[u32] {
        &self.buffer
    }

    pub fn render(&mut self, galaxy: &Galaxy, time: f32, tilt: f32) {
        self.buffer.fill(0x020310);
        for star in &galaxy.background {
            self.add_pixel(star.x as i32, star.y as i32, [120.0, 150.0, 220.0], star.brightness);
        }
        let (sin_tilt, cos_tilt) = tilt.sin_cos();
        // The galaxy gently rocks around X and Y, with a smaller Z rotation.
        let (sx_rot, cx_rot) = (0.08 * (time * 0.10).sin()).sin_cos();
        let (sy_rot, cy_rot) = (0.05 * (time * 0.10).cos()).sin_cos();
        let (sz_rot, cz_rot) = (0.025 * (time * 0.07).sin()).sin_cos();
        for star in &galaxy.stars {
            let (x, y, height) = star.position(time);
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
            let sx = (WIDTH as f32 * 0.5 + x * perspective * 700.0) as i32;
            let sy = (HEIGHT as f32 * 0.5 + vertical * perspective * 700.0) as i32;
            let twinkle = 0.8 + 0.2 * (time * 2.0 + star.phase).sin();
            let brightness = star.brightness * twinkle * (0.65 + (1.0 - star.radius) * 0.7);
            let core = (-star.radius * 6.0).exp();
            let tint = [
                star.tint[0] + (255.0 - star.tint[0]) * core,
                star.tint[1] + (220.0 - star.tint[1]) * core,
                star.tint[2] + (185.0 - star.tint[2]) * core,
            ];
            self.add_pixel(sx, sy, tint, brightness);
            if brightness > 0.55 {
                for (dx, dy, glow) in [(-1, 0, 0.18), (1, 0, 0.18), (0, -1, 0.18), (0, 1, 0.18)] {
                    self.add_pixel(sx + dx, sy + dy, tint, brightness * glow);
                }
            }
        }
    }

    fn add_pixel(&mut self, x: i32, y: i32, color: [f32; 3], strength: f32) {
        if x < 0 || y < 0 || x >= WIDTH as i32 || y >= HEIGHT as i32 {
            return;
        }
        let pixel = &mut self.buffer[y as usize * WIDTH + x as usize];
        let r = ((*pixel >> 16) & 255) as f32 + color[0] * strength;
        let g = ((*pixel >> 8) & 255) as f32 + color[1] * strength;
        let b = (*pixel & 255) as f32 + color[2] * strength;
        *pixel = ((r.min(255.0) as u32) << 16)
            | ((g.min(255.0) as u32) << 8)
            | b.min(255.0) as u32;
    }
}
