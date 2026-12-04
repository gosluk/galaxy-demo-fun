use std::f32::consts::TAU;

pub(super) struct Random(u64);

impl Random {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(super) fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 40) as f32 / 16_777_216.0
    }

    pub(super) fn centered(&mut self) -> f32 {
        self.unit() + self.unit() + self.unit() - 1.5
    }

    pub(super) fn direction(&mut self) -> [f32; 3] {
        let z = 2.0 * self.unit() - 1.0;
        let (sin, cos) = (TAU * self.unit()).sin_cos();
        let planar = (1.0 - z * z).sqrt();
        [planar * cos, planar * sin, z]
    }

    pub(super) fn sky(&mut self, count: usize) -> Vec<[f32; 4]> {
        (0..count)
            .map(|_| {
                let [x, y, z] = self.direction();
                [x, y, z, 0.08 + self.unit() * 0.32]
            })
            .collect()
    }
}
