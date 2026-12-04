// Initial conditions only. After startup all positions and velocities are in
// one shared space, and the simulation has no galaxy membership.
use std::f32::consts::TAU;

use super::{collisions::StellarRules, Body, SOFTENING};

const STAR_COUNT: usize = 636_000;

pub struct InitialScene {
    pub bodies: Vec<Body>,
    pub sky: Vec<[f32; 4]>,
    pub(super) stellar_rules: StellarRules,
}

struct Progenitor {
    mass: f32,
    halo_scale: f32,
    disc_scale: f32,
    tilt: f32,
    roll: f32,
    tint: [f32; 3],
    center: [f32; 3],
    velocity: [f32; 3],
}

impl InitialScene {
    pub fn new(impact: f32) -> Self {
        let mut random = Random(0x1995_cafe);
        let mut spin_random = Random(0x8f67_c244);
        // Equal and opposite bulk momenta. The initial relative velocity is
        // below the two-body escape speed throughout the supported range.
        let separation = [3.45, -0.95, 0.85];
        let relative_velocity = [-0.080, 0.022 + 0.075 * impact, -0.020];
        let primary = Progenitor {
            mass: 0.057, halo_scale: 0.41, disc_scale: 0.34, tilt: 0.94, roll: 0.11,
            tint: [1.0, 1.0, 0.91],
            center: scaled(separation, -0.35),
            velocity: scaled(relative_velocity, -0.35),
        };
        let secondary = Progenitor {
            mass: primary.mass * 0.35 / 0.65,
            halo_scale: 0.30, disc_scale: 0.24, tilt: 0.61, roll: -0.39,
            tint: [0.79, 0.92, 1.0],
            center: scaled(separation, 0.65),
            velocity: scaled(relative_velocity, 0.65),
        };
        // Both discs use the same stellar mass fraction, so allocating slots by
        // galaxy mass gives them the same mean stellar mass and radius distribution.
        let total_mass = primary.mass + secondary.mass;
        let secondary_stars = (STAR_COUNT as f32 * (secondary.mass / total_mass)).round() as usize;
        let primary_stars = STAR_COUNT - secondary_stars;
        let reference_mass = 0.2 * total_mass / STAR_COUNT as f32;
        let mut scene = Self {
            bodies: Vec::with_capacity(STAR_COUNT + 896),
            sky: Vec::new(),
            stellar_rules: StellarRules::new(reference_mass),
        };
        scene.seed(&primary, &mut random, &mut spin_random, 512, primary_stars);
        scene.seed(&secondary, &mut random, &mut spin_random, 384, secondary_stars);
        scene.sky.extend((0..12_000).map(|_| {
            let [x, y, z] = random.direction();
            [x, y, z, 0.08 + random.unit() * 0.32]
        }));
        scene
    }

    pub fn reference_radius(&self) -> f32 {
        self.stellar_rules.reference_radius
    }

    fn seed(
        &mut self, group: &Progenitor, random: &mut Random, spin_random: &mut Random, halo_count: usize, star_count: usize,
    ) {
        let start = self.bodies.len();
        self.bodies.extend(
            (0..halo_count).map(|_| group.halo_particle(random, 0.8 * group.mass / halo_count as f32)),
        );
        let first_star = self.bodies.len();
        let mut weights = 0.0_f64;
        for _ in 0..star_count {
            let mut star = group.disc_particle(random);
            let weight = 0.35 + 3.0 * random.unit().powi(3);
            star.position_mass[3] = weight;
            self.bodies.push(star);
            weights += f64::from(weight);
        }
        let mass_per_weight = (0.2 * f64::from(group.mass) / weights) as f32;
        for star in &mut self.bodies[first_star..] {
            star.position_mass[3] *= mass_per_weight;
            let mass = star.position_mass[3];
            let radius = self.stellar_rules.star_radius(mass);
            star.velocity_radius[3] = radius;
            // Seed between 5% and 65% of the rotation rate at a star's surface breakup speed.
            // The sphere inertia factor (2/5) matches moment_of_inertia in spin.wgsl.
            let spin = (0.05 + 0.60 * spin_random.unit()) * (0.4 * mass * radius) * (mass / radius).sqrt();
            let [x, y, z] = scaled(spin_random.direction(), spin);
            star.spin = [x, y, z, 0.0];
        }

        // Preserve the initial centers and bulk velocities of the two discs and haloes.
        let sample = &mut self.bodies[start..];
        let mut offset = [0.0_f64; 3];
        let mut drift = [0.0_f64; 3];
        for body in sample.iter() {
            let fraction = f64::from(body.position_mass[3]) / f64::from(group.mass);
            for axis in 0..3 {
                offset[axis] += fraction * f64::from(body.position_mass[axis] - group.center[axis]);
                drift[axis] += fraction * f64::from(body.velocity_radius[axis] - group.velocity[axis]);
            }
        }
        for body in sample {
            for axis in 0..3 {
                body.position_mass[axis] -= offset[axis] as f32;
                body.velocity_radius[axis] -= drift[axis] as f32;
            }
        }
    }
}

impl Progenitor {
    fn halo_particle(&self, random: &mut Random, mass: f32) -> Body {
        // Truncated Plummer halo. Draw speeds from its isotropic distribution.
        let u = (0.94 * random.unit()).powf(2.0 / 3.0);
        let radius = self.halo_scale * (u / (1.0 - u)).sqrt();
        let position = scaled(random.direction(), radius);
        let escape = (2.0 * self.mass / radius.hypot(self.halo_scale)).sqrt();
        let fraction = loop {
            let q = random.unit();
            if 0.1 * random.unit() < q * q * (1.0 - q * q).powf(3.5) {
                break q;
            }
        };
        let velocity = scaled(random.direction(), fraction * escape);
        Body::new(add(position, self.center), add(velocity, self.velocity), mass)
    }

    fn disc_particle(&self, random: &mut Random) -> Body {
        let radius = loop {
            let r = -self.disc_scale * (random.unit().max(1e-7) * random.unit().max(1e-7)).ln();
            if r < 4.8 * self.disc_scale { break r; }
        };
        let (sin, cos) = (TAU * random.unit()).sin_cos();
        let thickness = self.disc_scale * (0.10 + 0.12 * (-radius / self.disc_scale).exp());
        let z = thickness * random.centered();
        // Approximate circular speed in the combined halo and stellar disc.
        let halo = radius.hypot(self.halo_scale).hypot(SOFTENING);
        let disc = radius.hypot(self.disc_scale).hypot(SOFTENING);
        let omega = (self.mass * (0.8 / halo.powi(3) + 0.2 / disc.powi(3))).sqrt();
        let tangential = radius * omega * (1.0 + 0.07 * random.centered());
        let radial = 0.08 * radius * omega * random.centered();
        let velocity = [radial * cos - tangential * sin, radial * sin + tangential * cos, thickness * omega * random.centered()];
        let position = self.orient([radius * cos, radius * sin, z]);
        let mut star = Body::new(add(position, self.center), add(self.orient(velocity), self.velocity), 0.0);

        let warmth = (-radius / (0.85 * self.disc_scale)).exp();
        let variation = random.unit();
        let brightness = 0.5 * (0.05 + 1.28 * random.unit().powf(2.5));
        star.appearance = [
            self.tint[0] * (0.43 + 0.50 * warmth + 0.16 * variation),
            self.tint[1] * (0.53 + 0.22 * warmth + 0.14 * variation),
            self.tint[2] * (1.0 - 0.48 * warmth),
            brightness,
        ];
        star
    }

    fn orient(&self, [x, y, z]: [f32; 3]) -> [f32; 3] {
        let (sin, cos) = self.tilt.sin_cos();
        let (sin_roll, cos_roll) = self.roll.sin_cos();
        let vertical = y * cos - z * sin;
        [x * cos_roll - vertical * sin_roll, x * sin_roll + vertical * cos_roll, y * sin + z * cos]
    }
}

fn scaled(vector: [f32; 3], factor: f32) -> [f32; 3] {
    vector.map(|v| v * factor)
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

struct Random(u64);

impl Random {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 40) as f32 / 16_777_216.0
    }

    fn centered(&mut self) -> f32 {
        self.unit() + self.unit() + self.unit() - 1.5
    }

    fn direction(&mut self) -> [f32; 3] {
        let z = 2.0 * self.unit() - 1.0;
        let (sin, cos) = (TAU * self.unit()).sin_cos();
        let planar = (1.0 - z * z).sqrt();
        [planar * cos, planar * sin, z]
    }
}
