use std::f32::consts::TAU;

pub struct Star {
    pub radius: f32,
    pub angle: f32,
    pub height: f32,
    pub brightness: f32,
    pub tint: [f32; 3],
    pub phase: f32,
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
        let radius = random.next().sqrt();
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
            height: (random.next() - 0.5) * (0.025 + (1.0 - radius) * 0.16),
            brightness: 0.2 + random.next() * 0.8,
            tint,
            phase: random.next() * TAU,
        }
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
