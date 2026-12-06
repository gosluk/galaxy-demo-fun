use super::geometry::{add, carry, dot, drift, length, scale, seed, separation, tangent, transport, Vector, ORIGIN};
use super::tree::{Source, Tree};
#[cfg(test)]
use super::gpu::GpuSimulation;
use crate::simulation::{Body, BLACK_HOLE, BURNING, HYDROGEN_CLOUD};
use super::matter::Matter;

pub(super) const DT: f64 = 1.0 / 30.0;
pub(super) const OPENING: f64 = 0.55;

#[derive(Clone, Copy)]
pub(super) struct Particle {
    pub source: Source,
    pub velocity: Vector,
    pub radius: f64,
    pub kind: u32,
    pub appearance: [f32; 4],
    pub spin: Vector,
    pub hydrogen: f64,
    pub activity: f64,
    pub base_radius: f64,
    pub burst_pending: u32,
}

impl Particle {
    fn from_body(body: Body, radius: f64) -> Self {
        let [x, y, z, mass] = body.position_mass.map(f64::from);
        let [vx, vy, vz, contact] = body.velocity_radius.map(f64::from);
        let (at, velocity) = seed([x, y, z], [vx, vy, vz], radius);
        let [sx, sy, sz] = body.spin.map(f64::from);
        let spin = carry(ORIGIN, [x, y, z, 0.0], [sx, sy, sz, 0.0], 1.0, radius);
        Self {
            source: Source { at, mass }, velocity, radius: contact.abs(), kind: body.kind,
            appearance: body.appearance,
            spin, hydrogen: f64::from(body.hydrogen), activity: f64::from(body.activity),
            base_radius: f64::from(body.base_radius),
            burst_pending: body.burst_pending,
        }
    }

    fn drift(&mut self, dt: f64, radius: f64) {
        self.spin = carry(self.source.at, self.velocity, self.spin, dt, radius);
        (self.source.at, self.velocity) = drift(self.source.at, self.velocity, dt, radius);
    }
}

#[cfg(test)]
pub(super) struct Snapshot {
    pub particles: Vec<Particle>,
    pub target: Option<Vector>,
}

pub(super) fn focus(particles: &[Particle]) -> Option<Vector> {
    let mut sum = [0.0; 4];
    let mut mass = 0.0;
    for p in particles {
        sum = add(sum, scale(p.source.at, p.source.mass));
        mass += p.source.mass;
    }
    let norm = length(sum);
    (norm > 0.25 * mass).then(|| scale(sum, norm.recip()))
}

pub(crate) struct Universe {
    pub(super) particles: Vec<Particle>,
    pub radius: f64,
    pub(super) steps: u64,
    workers: usize,
    #[cfg(test)]
    gpu: Option<GpuSimulation>,
    pub(super) matter: Matter,
}

impl Universe {
    pub(super) fn new(bodies: &[Body], radius: f64, matter: Matter) -> Self {
        let particles = bodies.iter().copied().filter(|body| body.position_mass[3] > 0.0)
            .map(|body| Particle::from_body(body, radius)).collect();
        let workers = std::thread::available_parallelism().map_or(1, usize::from).min(12);
        Self { particles, radius, steps: 0, workers, #[cfg(test)] gpu: None, matter }
    }

    #[cfg(test)]
    fn start_gpu(&mut self) -> Result<(), String> {
        let mut gpu = pollster::block_on(GpuSimulation::new())?
            .ok_or("Closed universe needs a compute adapter with eight storage buffer bindings")?;
        gpu.seed(&self.particles, &self.matter)
            .ok_or("Closed universe could not allocate the scene on the compute adapter")?;
        self.particles = Vec::new();
        self.gpu = Some(gpu);
        Ok(())
    }

    #[cfg(test)]
    fn advance(&mut self, snapshot: bool) -> Result<Option<Snapshot>, String> {
        let particles = if let Some(gpu) = &mut self.gpu {
            gpu.advance(self.radius, OPENING, &self.matter, self.steps, snapshot)
                .ok_or("Closed universe compute failed while updating the scene")?
        } else {
            self.step_reference();
            snapshot.then(|| Snapshot { particles: self.particles.clone(), target: focus(&self.particles) })
        };
        self.steps += 1;
        Ok(particles)
    }

    pub(super) fn step_reference(&mut self) {
        let sources: Vec<_> = self.particles.iter().map(|particle| particle.source).collect();
        let mut tree = Tree::new(&sources);
        let radius = self.radius;
        let mesh = (sources.len() >= 4096).then(|| super::field::sample(
            &sources, self.particles.iter().map(|p| p.radius > 0.0 && matches!(p.kind, BURNING | HYDROGEN_CLOUD)),
            &tree, radius, OPENING,
        ));
        let chunk_size = self.particles.len().div_ceil(self.workers).max(2048);
        let apply = |start, particles: &mut [Particle]| {
            for (offset, particle) in particles.iter_mut().enumerate() {
                let index = start + offset;
                let acceleration = mesh.as_ref().and_then(|forces| forces[index])
                    .unwrap_or_else(|| tree.acceleration(index, &sources, radius, OPENING));
                let velocity = add(particle.velocity, scale(acceleration, DT));
                particle.velocity = tangent(particle.source.at, velocity);
            }
        };
        if self.particles.len() <= chunk_size {
            apply(0, &mut self.particles);
        } else {
            std::thread::scope(|scope| {
                for (chunk, particles) in self.particles.chunks_mut(chunk_size).enumerate() {
                    let apply = &apply;
                    scope.spawn(move || apply(chunk * chunk_size, particles));
                }
            });
        }
        self.matter.deflect(&mut self.particles, &tree, radius);
        let reaches: Vec<_> = self.particles.iter().map(|p| {
            if p.radius == 0.0 { 0.0 } else { (p.radius + length(p.velocity) * DT) / radius }
        }).collect();
        tree.set_reaches(&reaches);
        let mut events = Vec::new();
        for (i, a) in self.particles.iter().enumerate().filter(|(_, a)| a.radius > 0.0) {
            tree.candidates(a.source.at, reaches[i], |j| {
                let b = &self.particles[j];
                if j > i && b.radius > 0.0
                    && length(add(a.source.at, scale(b.source.at, -1.0))) <= reaches[i] + reaches[j]
                {
                    if let Some(time) = contact_time(*a, *b, radius) {
                        events.push((time, i, j));
                    }
                }
            });
        }
        events.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut processed = vec![false; self.particles.len()];
        for (time, i, j) in events {
            if processed[i] || processed[j] {
                continue;
            }
            let (left, right) = self.particles.split_at_mut(j);
            let (a, b) = (&mut left[i], &mut right[0]);
            a.drift(time, radius);
            b.drift(time, radius);
            if a.kind == BLACK_HOLE || b.kind == BLACK_HOLE || a.kind == HYDROGEN_CLOUD && b.kind == HYDROGEN_CLOUD {
                let (primary, secondary) = if b.kind == BLACK_HOLE && a.kind != BLACK_HOLE { (b, a) } else { (a, b) };
                self.matter.absorb(primary, secondary, radius);
                primary.drift(DT - time, radius);
            } else {
                bounce(a, b);
                a.drift(DT - time, radius);
                b.drift(DT - time, radius);
            }
            processed[i] = true;
            processed[j] = true;
        }
        for (particle, processed) in self.particles.iter_mut().zip(processed) {
            if !processed {
                particle.drift(DT, radius);
            }
        }
        self.particles.retain(|p| p.source.mass > 0.0);
        self.matter.evolve(&mut self.particles, radius, self.steps);
    }
}

fn contact_time(mut a: Particle, mut b: Particle, radius: f64) -> Option<f64> {
    let surface = a.radius + b.radius;
    let speed = length(a.velocity) + length(b.velocity);
    if speed == 0.0 || surface >= std::f64::consts::PI * radius {
        return None;
    }
    let mut time = 0.0;
    // The separation cannot close faster than the sum of the two speeds.
    for _ in 0..64 {
        let (_, angle) = separation(a.source.at, b.source.at);
        let gap = angle * radius - surface;
        if gap <= 1e-6 * surface {
            return contact_normal(a, b).filter(|&normal| approach(a, b, normal) < 0.0).map(|_| time);
        }
        let advance = gap / speed;
        time += advance;
        if time > DT {
            return None;
        }
        a.drift(advance, radius);
        b.drift(advance, radius);
    }
    None
}

fn contact_normal(a: Particle, b: Particle) -> Option<Vector> {
    let (direction, angle) = separation(a.source.at, b.source.at);
    let norm = length(direction);
    (norm > 1e-14 && angle < std::f64::consts::PI - 1e-6).then(|| scale(direction, norm.recip()))
}

fn approach(a: Particle, b: Particle, normal: Vector) -> f64 {
    dot(transport(b.source.at, a.source.at, b.velocity), normal) - dot(a.velocity, normal)
}

fn bounce(a: &mut Particle, b: &mut Particle) {
    let Some(normal_a) = contact_normal(*a, *b) else { return };
    let speed = approach(*a, *b, normal_a);
    if speed >= 0.0 {
        return;
    }
    let normal_b = transport(a.source.at, b.source.at, normal_a);
    let total = a.source.mass + b.source.mass;
    let exchange = 2.0 * speed;
    a.velocity = tangent(a.source.at, add(a.velocity, scale(normal_a, exchange * b.source.mass / total)));
    b.velocity = tangent(b.source.at, add(b.velocity, scale(normal_b, -exchange * a.source.mass / total)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swept_contacts_exchange_momentum_across_the_old_cutoff() {
        let radius = 1.0;
        let left = Body::new([3.12, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0);
        let right = Body::new([-3.12, 0.0, 0.0], [-1.0, 0.0, 0.0], 1.0);
        let mut a = Particle::from_body(left, radius);
        let mut b = Particle::from_body(right, radius);
        a.radius = 0.003;
        b.radius = 0.003;
        let time = contact_time(a, b, radius).unwrap();
        assert!((time - (2.0 * std::f64::consts::PI - 6.24 - 0.006) / 2.0).abs() < 1e-6);
        a.drift(time, radius);
        b.drift(time, radius);
        let normal = contact_normal(a, b).unwrap();
        bounce(&mut a, &mut b);
        assert!((approach(a, b, normal) - 2.0).abs() < 1e-10);
        assert!((length(a.velocity) - 1.0).abs() < 1e-10);
        assert!((length(b.velocity) - 1.0).abs() < 1e-10);
    }

    #[test]
    #[ignore = "manual timing of the default encounter on the available adapter"]
    fn benchmark_default_closed_scene() {
        let scenario = match std::env::var("GALAXY_CLOSED_BENCH_SCENARIO") {
            Ok(id) => crate::scenario::AVAILABLE.iter().copied().find(|scenario| scenario.id == id)
                .expect("unknown closed benchmark scenario"),
            Err(_) => crate::scenario::DEFAULT,
        };
        let values = scenario.defaults();
        let scene = scenario.initial_scene(&values).unwrap();
        let size = scene.bodies.len();
        let mut universe = crate::simulation_bounded::initialize(
            &scene, crate::simulation_bounded::DEFAULT_ANTIPODE, scenario, &values, None, None,
            std::env::var_os("GALAXY_CLOSED_BENCH_THERMAL").as_deref() == Some(std::ffi::OsStr::new("1")),
        );
        if std::env::var_os("GALAXY_CLOSED_CPU").as_deref() != Some(std::ffi::OsStr::new("1")) {
            universe.start_gpu().unwrap();
        }
        for step in 0..3 {
            let start = std::time::Instant::now();
            let live = if let Some(gpu) = &mut universe.gpu {
                gpu.step_for_display(universe.radius, OPENING, &universe.matter, step, true).unwrap();
                gpu.count() as usize
            } else {
                universe.step_reference();
                universe.steps += 1;
                assert!(universe.particles.iter().all(|b| b.source.at.iter().chain(&b.velocity).all(|x| x.is_finite())));
                universe.particles.len()
            };
            eprintln!("Closed universe ({}): {size} seeded bodies, step {} took {:.3}s ({live} live)",
                scenario.id, step + 1, start.elapsed().as_secs_f64());
            assert!(live > 0);
        }
    }

    #[test]
    fn evolution_keeps_all_particles_and_velocities_tangent() {
        let bodies = vec![
            Body::new([-0.6, 0.0, 0.0], [0.0, -0.8, 0.0], 0.5),
            Body::new([0.6, 0.0, 0.0], [0.0, 0.8, 0.0], 0.5),
        ];
        let mut universe = Universe::new(&bodies, 0.9, Matter::new(1.0, 0.02, 0.005, 2880.0, 0.0, 10));
        for _ in 0..400 {
            universe.advance(false).unwrap();
        }
        assert_eq!(universe.particles.len(), 2);
        for particle in universe.particles {
            assert!((length(particle.source.at) - 1.0).abs() < 1e-12);
            assert!(dot(particle.source.at, particle.velocity).abs() < 1e-12);
        }
    }
}
