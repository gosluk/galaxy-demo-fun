use std::f32::consts::TAU;

pub struct Star {
    pub radius: f32,
    pub angle: f32,
    pub height: f32,
    pub brightness: f32,
    pub tint: [f32; 3],
    pub phase: f32,
    pub(crate) orbit_speed: f32,
    pub(crate) drift: f32,
    pub(crate) wobble_speed: f32,
    pub(crate) orbit_axis_sin: f32,
    pub(crate) orbit_axis_cos: f32,
    pub(crate) phase_sin: f32,
    pub(crate) orbit_flattening: f32,
}

pub struct BackgroundStar {
    pub x: usize,
    pub y: usize,
    pub brightness: f32,
}

pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 32) as f32 / u32::MAX as f32
    }
}

impl Star {
    pub fn random(random: &mut Random) -> Self {
        // Spread stars in every direction, with a modest concentration toward the center.
        let radius = random.next().powf(0.75);
        let angle = random.next() * TAU;
        let tint = match (random.next() * 4.0) as u8 {
            0 => [100.0, 150.0, 255.0],
            1 => [180.0, 165.0, 255.0],
            2 => [145.0, 195.0, 255.0],
            _ => [255.0, 195.0, 115.0],
        };
        let core = (-radius * 6.0).exp();
        let tint = [
            tint[0] + (255.0 - tint[0]) * core,
            tint[1] + (190.0 - tint[1]) * core,
            tint[2] + (115.0 - tint[2]) * core,
        ];
        let mut star = Self {
            radius,
            angle,
            // A soft, shallow bulge fades gradually into the outer disc.
            height: (random.next() + random.next() + random.next() - 1.5)
                * (0.025 + 0.09 * (-radius * 3.0).exp())
                * (radius / (radius + 0.05)),
            brightness: (0.08 + random.next().powf(1.8) * 1.35) * (0.65 + (1.0 - radius) * 0.7),
            tint,
            phase: random.next() * TAU,
            phase_sin: 0.0,
            // Angular speed decreases with distance; keep only a small variation.
            orbit_speed: (0.08 + 0.30 * (1.0 - radius)) * (0.95 + random.next() * 0.1),
            drift: (0.005 + random.next() * 0.02).min(radius * 0.3),
            wobble_speed: 0.2 + random.next() * 0.6,
            orbit_axis_sin: 0.0,
            orbit_axis_cos: random.next() * TAU,
            orbit_flattening: (0.03 + random.next() * 0.15) * (radius / (radius + 0.12)),
        };
        star.phase_sin = star.phase.sin();
        (star.orbit_axis_sin, star.orbit_axis_cos) = star.orbit_axis_cos.sin_cos();
        star
    }

    #[allow(dead_code)] // Retained for the CPU renderer.
    pub fn position(&self, time: f32) -> (f32, f32, f32) {
        let wobble = time * self.wobble_speed + self.phase;
        let radius = (self.radius + self.drift * (wobble.sin() - self.phase_sin)).max(0.0);
        let angle = self.angle + time * self.orbit_speed + 0.015 * wobble.sin();
        let height = self.height + self.drift * 0.4 * (wobble * 0.7).sin();
        let (sin_axis, cos_axis) = (self.orbit_axis_sin, self.orbit_axis_cos);
        let (sin_angle_abs, cos_angle_abs) = angle.sin_cos();
        let sin_angle = sin_angle_abs * cos_axis - cos_angle_abs * sin_axis;
        let cos_angle = cos_angle_abs * cos_axis + sin_angle_abs * sin_axis;
        let x = radius * cos_angle;
        let y = radius * (1.0 - self.orbit_flattening) * sin_angle;
        let x = x * cos_axis - y * sin_axis;
        let y = radius * cos_angle * sin_axis + y * cos_axis;
        // Overlapping waves at different angles break up the surface symmetry.
        let surface_warp = 0.025 * (x * 4.3 + y * 1.7 + 0.5 + time * 0.035).sin() * (y * 3.1 - x * 0.8).cos()
            + 0.014 * (x * 7.1 - y * 4.6 + 1.3 - time * 0.021).sin()
            + 0.009 * (y * 8.3 + x * 2.4 - 0.6 + time * 0.027).cos() * (x * 3.7 + y).sin();
        (x, y, height + surface_warp)
    }
}

impl BackgroundStar {
    pub fn random(random: &mut Random, width: usize, height: usize) -> Self {
        Self {
            x: (random.next() * (width - 1) as f32) as usize,
            y: (random.next() * (height - 1) as f32) as usize,
            brightness: 0.08 + random.next() * 0.32,
        }
    }
}
