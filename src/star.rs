use std::f32::consts::TAU;

pub struct Star {
    pub radius: f32,
    pub angle: f32,
    pub height: f32,
    pub brightness: f32,
    pub tint: [f32; 3],
    pub phase: f32,
    orbit_speed: f32,
    drift: f32,
    wobble_speed: f32,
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
        let radius = if random.next() < 0.28 {
            random.next().powf(1.4) * 0.38
        } else {
            random.next().sqrt()
        };
        let arm = (random.next() * 4.0).floor();
        let scatter = (random.next() - 0.5) * (0.30 + radius * 1.05);
        let tint = match (random.next() * 4.0) as u8 {
            0 => [110.0, 150.0, 255.0],
            1 => [180.0, 120.0, 255.0],
            2 => [110.0, 205.0, 255.0],
            _ => [255.0, 205.0, 155.0],
        };
        Self {
            radius,
            angle: arm * TAU / 4.0 + radius * 5.5 + scatter,
            // A Gaussian bulge tapers into a thin outer disc.
            height: (random.next() * 2.0 - 1.0)
                * (0.018 + 0.32 * (-(radius / 0.25).powi(2)).exp()),
            brightness: 0.2 + random.next() * 0.8,
            tint,
            phase: random.next() * TAU,
            orbit_speed: (0.10 + 0.14 / (0.35 + radius)) * (0.8 + random.next() * 0.4),
            drift: 0.005 + random.next() * 0.02,
            wobble_speed: 0.2 + random.next() * 0.6,
        }
    }

    pub fn position(&self, time: f32) -> (f32, f32, f32) {
        let wobble = time * self.wobble_speed + self.phase;
        let radius = (self.radius + self.drift * (wobble.sin() - self.phase.sin())).max(0.0);
        let angle = self.angle + time * self.orbit_speed + 0.12 * wobble.sin();
        let height = self.height + self.drift * 0.4 * (wobble * 0.7).sin();
        (radius * angle.cos(), radius * angle.sin(), height)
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
