use super::{
    geometry::{add, carry, dot, drift, length, scale, separation, tangent, transport, Vector},
    physics::{Particle, DT},
    tree::{Source, Tree},
};
use crate::simulation::{BLACK_HOLE, BURNING, HYDROGEN_CLOUD, NEUTRON};

const EJECTA: usize = 8;
const MAX_JET_REACH: f64 = 0.4;

pub(super) struct Matter {
    reference_mass: f64,
    pub reference_radius: f64,
    capture_per_mass: f64,
    lifetime: f64,
    magnetic: f64,
    capacity: usize,
    pub jet_rate: f64,
    pub stellar_mass_limit: f64,
}

impl Matter {
    pub fn new(reference_mass: f64, reference_radius: f64, capture_per_mass: f64, lifetime: f64, magnetic: f64, count: usize) -> Self {
        Self { reference_mass, reference_radius, capture_per_mass, lifetime, magnetic, capacity: count + 4096.max(count / 16), jet_rate: 0.30, stellar_mass_limit: 20.0 }
    }

    pub fn absorb(&self, primary: &mut Particle, secondary: &mut Particle, radius: f64) {
        let (a, b) = (primary.source.mass, secondary.source.mass);
        let combined = a + b;
        let at = primary.source.at;
        let from = secondary.source.at;
        let secondary_velocity = transport(from, at, secondary.velocity);
        let relative = add(secondary_velocity, scale(primary.velocity, -1.0));
        let (direction, angle) = separation(at, from);
        let orbital = if length(direction) > 1e-14 {
            let lever = scale(direction, radius * angle / length(direction));
            scale(cross(at, lever, relative), a * b / combined)
        } else {
            [0.0; 4]
        };
        primary.velocity = tangent(at, scale(add(scale(primary.velocity, a),
            scale(secondary_velocity, b)), combined.recip()));
        primary.spin = tangent(at, add(add(primary.spin, transport(from, at, secondary.spin)), orbital));
        primary.hydrogen = (a * primary.hydrogen + b * secondary.hydrogen) / combined;
        primary.source.mass = combined;
        if primary.kind == BLACK_HOLE {
            primary.activity = (primary.activity + b / combined).min(1.0);
            primary.radius = self.capture_per_mass * combined;
        } else {
            primary.radius = self.gas_radius(combined);
            primary.activity = (a * primary.activity + b * secondary.activity) / combined;
        }
        secondary.source.mass = 0.0;
    }

    pub fn deflect(&self, particles: &mut [Particle], tree: &Tree, radius: f64) {
        if self.magnetic == 0.0 || !particles.iter().any(|p| p.kind == BLACK_HOLE || p.kind == NEUTRON) {
            return;
        }
        let reach = MAX_JET_REACH.min(radius * 0.5);
        // Read the same snapshot for every parcel so results are independent of iteration order.
        let sources: Vec<_> = particles.iter().enumerate().filter_map(|(i, p)| {
            let norm = length(p.spin);
            (matches!(p.kind, BLACK_HOLE | NEUTRON) && p.activity > 0.0 && norm > 0.0)
                .then(|| (i, p.source, p.velocity, scale(p.spin, norm.recip()), p.activity))
        }).collect();
        for (i, source, velocity, spin, activity) in sources {
            tree.candidates(source.at, reach / radius, |j| {
                if i == j { return; }
                let parcel = &mut particles[j];
                let charge = match parcel.kind {
                    HYDROGEN_CLOUD => parcel.activity,
                    BURNING => (-1.0 - parcel.activity).max(0.0),
                    _ => 0.0,
                };
                if charge <= 0.0 { return; }
                let q = parcel.source.at;
                let toward = tangent(q, source.at);
                let chord = length(add(q, scale(source.at, -1.0))) * radius;
                if chord >= reach || chord <= 1e-8 { return; }
                let radial = scale(toward, -length(toward).recip());
                let local_spin = transport(source.at, q, spin);
                let field = add(scale(radial, 3.0 * dot(local_spin, radial)), scale(local_spin, -1.0));
                let field_size = length(field);
                let axis = scale(field, field_size.recip());
                let source_velocity = transport(source.at, q, velocity);
                let relative = add(parcel.velocity, scale(source_velocity, -1.0));
                let rate = field_size * 0.002 * self.magnetic * charge * activity * source.mass
                    * (1.0 - chord / reach).powi(2) / (chord * chord + 0.0025).powf(1.5);
                let (sin, cos) = (rate * DT).min(0.25).sin_cos();
                let rotated = add(add(scale(relative, cos), scale(cross(q, axis, relative), sin)),
                    scale(axis, dot(axis, relative) * (1.0 - cos)));
                parcel.velocity = tangent(q, add(source_velocity, rotated));
            });
        }
    }

    pub fn evolve(&self, particles: &mut Vec<Particle>, radius: f64, step: u64) {
        let mut emitted = Vec::new();
        let capacity = self.capacity.saturating_sub(particles.len());
        for (index, p) in particles.iter_mut().enumerate() {
            match p.kind {
                BLACK_HOLE => {
                    p.activity = (p.activity - DT / 45.0).max(0.0);
                    if capacity.saturating_sub(emitted.len()) >= 2 {
                        self.jet(p, radius, step, index, &mut emitted);
                    }
                }
                BURNING if p.radius > 0.0 && p.activity >= 0.0 => {
                    let ratios = p.source.mass / self.reference_mass;
                    if ratios <= 0.20 { continue; }
                    let rate = 0.72 * ratios.min(self.stellar_mass_limit).powf(if ratios < 1.0 { 2.4 } else { 1.5 }) / self.lifetime;
                    p.hydrogen = (p.hydrogen - DT * rate).max(0.0);
                    let spent = (1.0 - p.hydrogen / 0.72).clamp(0.0, 1.0);
                    p.radius = p.base_radius * (1.0 + 1.6 * spent * spent);
                    if p.hydrogen == 0.0 && capacity.saturating_sub(emitted.len()) >= EJECTA {
                        self.explode(p, radius, &mut emitted);
                    }
                }
                BURNING if p.activity < 0.0 => p.activity = (p.activity + DT / 9.0).min(-1.0),
                HYDROGEN_CLOUD => {
                    p.activity = (p.activity - DT / 9.0).max(0.0);
                    let ratios = p.source.mass / self.reference_mass;
                    if ratios >= 0.20 && p.activity < 0.25 {
                        p.kind = BURNING;
                        p.activity = 0.0;
                        p.base_radius = self.reference_radius * ratios.min(self.stellar_mass_limit).powf(if ratios < 1.0 { 0.8 } else { 0.55 });
                        p.radius = p.base_radius;
                        p.color = [255, 153, 90];
                    }
                }
                _ => {}
            }
        }
        particles.extend(emitted);
    }

    fn jet(&self, p: &mut Particle, radius: f64, step: u64, index: usize, emitted: &mut Vec<Particle>) {
        let norm = length(p.spin);
        let mass = 0.05 * self.reference_mass;
        let draw = random_unit(step.wrapping_mul(0x9e3779b97f4a7c15) ^ index as u64);
        let rate = self.jet_rate * p.activity;
        if p.source.mass <= 4.0 * mass || norm <= 0.0 || draw >= 1.0 - (-DT * rate).exp() {
            return;
        }
        let speed = (2.0 * p.source.mass / p.radius.max(0.02)).sqrt();
        self.emit_pair(p, scale(p.spin, norm.recip()), mass, speed, radius, true, emitted);
        p.source.mass -= 2.0 * mass;
        p.radius = self.capture_per_mass * p.source.mass;
    }

    fn explode(&self, p: &mut Particle, radius: f64, emitted: &mut Vec<Particle>) {
        let initial = p.source.mass;
        let ejecta = initial * 0.48 / EJECTA as f64;
        let speed = (initial / p.radius.max(0.02)).sqrt() * 1.5;
        for axis in 0..4 {
            let mut basis = [0.0; 4];
            basis[axis] = 1.0;
            let direction = tangent(p.source.at, basis);
            let norm = length(direction);
            let direction = if norm > 1e-8 { scale(direction, norm.recip()) }
            else { tangent(p.source.at, [1.0, 1.0, 1.0, 1.0]) };
            self.emit_pair(p, scale(direction, length(direction).recip()), ejecta, speed, radius, false, emitted);
        }
        p.source.mass = initial * 0.52;
        p.spin = scale(p.spin, 0.52);
        p.kind = if p.source.mass >= 2.4 * self.reference_mass { BLACK_HOLE } else { NEUTRON };
        p.radius = if p.kind == BLACK_HOLE { self.capture_per_mass * p.source.mass } else { 0.10 * self.reference_radius };
        p.color = if p.kind == BLACK_HOLE { [181, 118, 255] } else { [109, 173, 255] };
        p.activity = 1.0;
    }

    fn emit_pair(&self, parent: &Particle, direction: Vector, mass: f64, speed: f64, radius: f64, jet: bool, output: &mut Vec<Particle>) {
        let body_radius = if jet { self.reference_radius * 0.05_f64.powf(0.8) } else { self.gas_radius(mass) };
        let offset = (parent.radius + body_radius) * 1.25;
        for sign in [-1.0, 1.0] {
            let direction = scale(direction, sign);
            let from = parent.source.at;
            let (at, _) = drift(from, direction, offset, radius);
            let velocity = add(parent.velocity, scale(direction, speed));
            output.push(Particle {
                source: Source { at, mass }, velocity: carry(from, direction, velocity, offset, radius),
                radius: body_radius, kind: if jet { BURNING } else { HYDROGEN_CLOUD },
                color: if jet { [255, 80, 40] } else { [109, 47, 33] },
                spin: [0.0; 4], hydrogen: 1.0, activity: if jet { -2.0 } else { 1.0 }, base_radius: body_radius,
            });
        }
    }

    fn gas_radius(&self, mass: f64) -> f64 {
        self.reference_radius * 2.8 * (mass / self.reference_mass).cbrt()
    }
}

fn random_unit(mut seed: u64) -> f64 {
    seed = (seed ^ (seed >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    seed = (seed ^ (seed >> 27)).wrapping_mul(0x94d049bb133111eb);
    ((seed ^ (seed >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
}

fn cross(q: Vector, a: Vector, b: Vector) -> Vector {
    // The 4D determinant gives the oriented 3D cross product in q's tangent space.
    let det = |i: usize, j: usize, k: usize| {
        q[i] * (a[j] * b[k] - a[k] * b[j]) - q[j] * (a[i] * b[k] - a[k] * b[i])
            + q[k] * (a[i] * b[j] - a[j] * b[i])
    };
    [det(1, 2, 3), -det(0, 2, 3), det(0, 1, 3), -det(0, 1, 2)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation_bounded::geometry::ORIGIN;

    fn star() -> Particle {
        Particle {
            source: Source { at: ORIGIN, mass: 5.0 }, velocity: [0.0; 4], radius: 0.001,
            kind: BURNING, color: [255; 3], spin: [0.0, 1.0, 0.0, 0.0],
            hydrogen: 1e-6, activity: 1.0, base_radius: 0.001,
        }
    }

    #[test]
    fn supernova_leaves_remnant_and_conserves_mass_in_tangent_ejecta() {
        let mut particles = vec![star()];
        Matter::new(1.0, 0.001, 0.0001, 10.0, 0.0, 1).evolve(&mut particles, 1.0, 7);
        assert_eq!(particles.len(), 9);
        assert_eq!(particles[0].kind, BLACK_HOLE);
        let mass: f64 = particles.iter().map(|p| p.source.mass).sum();
        assert!((mass - 5.0).abs() < 1e-12);
        assert!(particles[1..].iter().all(|p| p.kind == HYDROGEN_CLOUD && dot(p.source.at, p.velocity).abs() < 1e-12));
    }

    #[test]
    fn jets_take_mass_from_the_hole_and_launch_in_opposite_directions() {
        let mut hole = star();
        hole.kind = BLACK_HOLE;
        hole.activity = 1.0;
        let mut particles = vec![hole];
        Matter::new(1.0, 0.001, 0.0001, 10.0, 0.0, 1).evolve(&mut particles, 1.0, 0);
        assert_eq!(particles.len(), 3);
        assert_eq!(particles[0].kind, BLACK_HOLE);
        assert!((particles.iter().map(|p| p.source.mass).sum::<f64>() - 5.0).abs() < 1e-12);
        assert!(particles[1].source.at[1] < 0.0 && particles[2].source.at[1] > 0.0);
        assert!(particles[1].velocity[1] < 0.0 && particles[2].velocity[1] > 0.0);
    }

    #[test]
    fn magnetic_kick_deflects_only_ionized_parcels_and_preserves_speed() {
        let mut hole = star();
        hole.kind = BLACK_HOLE;
        hole.activity = 1.0;
        let mut plasma = star();
        let (at, velocity) = super::super::geometry::seed([0.1, 0.0, 0.0], [0.25, 0.0, 0.0], 1.0);
        plasma.source.at = at;
        plasma.velocity = velocity;
        plasma.kind = HYDROGEN_CLOUD;
        plasma.activity = 1.0;
        let mut neutral = plasma;
        neutral.activity = 0.0;
        let mut particles = [hole, plasma, neutral];
        let tree = Tree::new(&particles.map(|p| p.source));
        let matter = Matter::new(1.0, 0.001, 0.0001, 10.0, 1.0, 3);
        matter.deflect(&mut particles, &tree, 1.0);
        assert!(particles[1].velocity[2].abs() > 1e-4);
        assert!((length(particles[1].velocity) - length(velocity)).abs() < 1e-12);
        assert_eq!(particles[2].velocity, velocity);
    }

    #[test]
    fn local_cross_product_is_tangent_and_orthogonal() {
        let q = ORIGIN;
        let field = [0.0, 1.0, 0.0, 0.0];
        let velocity = [1.0, 0.0, 0.0, 0.0];
        assert_eq!(cross(q, field, velocity), [0.0, 0.0, -1.0, 0.0]);
    }
}
