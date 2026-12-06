use super::{
    geometry::{add, cross, dot, length, scale, separation, tangent, transport, Vector},
    physics::{Particle, DT},
    tree::Tree,
};
use crate::simulation::{BLACK_HOLE, BURNING, HYDROGEN_CLOUD, NEUTRON};

const REACH: f64 = 0.42;

pub(super) fn spin_limit(body: Particle, physical_radius: bool) -> f64 {
    let mass = body.source.mass;
    if body.kind == BLACK_HOLE {
        mass * (0.5 * mass * body.base_radius).sqrt()
    } else {
        let radius = if physical_radius || body.kind == NEUTRON { body.base_radius } else { body.radius };
        0.4 * mass * (mass * radius).sqrt()
    }
}

pub(super) fn limited(vector: Vector, limit: f64) -> Vector {
    let norm = length(vector);
    if norm > limit { scale(vector, limit / norm) } else { vector }
}

pub(super) fn spin_fraction(body: Particle) -> f64 {
    (length(body.spin) / spin_limit(body, true).max(1e-30)).min(1.0)
}

pub(super) fn spin_axis(body: Particle) -> Vector {
    let norm = length(body.spin);
    if norm > 1e-30 {
        scale(body.spin, norm.recip())
    } else {
        let (axis, _) = super::geometry::basis(body.source.at);
        axis
    }
}

pub(super) fn field_strength(body: Particle) -> f64 {
    match body.kind {
        NEUTRON => 12.0 * (0.45 + 0.55 * spin_fraction(body)) * (1.0 + 3.0 * body.activity),
        BLACK_HOLE => 10.0 * body.activity.max(0.0) * (0.25 + 0.75 * spin_fraction(body)),
        _ => 0.0,
    }
}

pub(super) fn twist(body: Particle) -> f64 {
    if body.kind == BLACK_HOLE { 0.65 * spin_fraction(body) } else { 0.0 }
}

pub(super) fn ionization(body: Particle) -> f64 {
    match body.kind {
        HYDROGEN_CLOUD => body.activity,
        BURNING => (-1.0 - body.activity).max(0.0),
        _ => 0.0,
    }
}

#[derive(Clone, Copy)]
struct Sample {
    field: Vector,
    strength: f64,
    velocity: Vector,
    axis: Vector,
    alignment: f64,
}

pub(super) fn deflect(particles: &mut [Particle], tree: &Tree, radius: f64, reference_mass: f64, magnetic: f64) {
    if magnetic <= 0.0 { return; }
    let reach = REACH.min(0.5 * radius);
    let sources = particles.iter().enumerate()
        .filter(|(_, p)| matches!(p.kind, BLACK_HOLE | NEUTRON) && field_strength(**p) > 0.0);
    let mut samples = std::collections::HashMap::<usize, Sample>::new();
    for (i, &source) in sources {
        let source_at = source.source.at;
        let spin = spin_axis(source);
        let hole = source.kind == BLACK_HOLE;
        let core: f64 = if hole { 0.14 } else { 0.095 };
        let strength = field_strength(source);
        let twist = twist(source);

        // Chord length is a lower bound on geodesic distance, so the box
        // query cannot discard an object that is within field range.
        tree.candidates(source_at, reach / radius, |j| {
            let parcel = particles[j];
            if i == j || ionization(parcel) <= 0.0 { return; }
            let q = parcel.source.at;
            let (toward, angle) = separation(q, source_at);
            let distance = angle * radius;
            if distance >= reach || distance <= 1e-12 { return; }
            let normal = scale(toward, -length(toward).recip());
            let axis = transport(source_at, q, spin);
            let dipole = add(scale(normal, 3.0 * dot(axis, normal)), scale(axis, -1.0));
            let shape = add(dipole, scale(cross(q, axis, normal), twist));
            let taper = 1.0 - (distance / REACH).powi(2);
            let field = scale(shape, strength * (core / core.hypot(distance)).powi(3) * taper * taper);
            let magnitude = length(field);
            if samples.get(&j).is_some_and(|s| s.strength >= magnitude) { return; }
            let velocity = transport(source_at, q, source.velocity);
            let outward = dot(normal, add(parcel.velocity, scale(velocity, -1.0))) > 0.0;
            let polar = ((dot(normal, axis).abs() - 0.80) / 0.17).clamp(0.0, 1.0);
            let alignment = if hole && outward { polar * polar * (3.0 - 2.0 * polar) } else { 0.0 };
            samples.insert(j, Sample { field, strength: magnitude, velocity, axis, alignment });
        });
    }
    for (index, sample) in samples {
        let body = &mut particles[index];
        let coupling = magnetic * ionization(*body) * (0.20 * reference_mass / body.source.mass).min(1.0);
        let relative = add(body.velocity, scale(sample.velocity, -1.0));
        let rotation = limited(scale(sample.field, 0.5 * DT * coupling), 0.30);
        let at = body.source.at;
        let midway = add(relative, cross(at, relative, rotation));
        let rotated = add(relative, cross(at, midway, scale(rotation, 2.0 / (1.0 + dot(rotation, rotation)))));
        let transverse = add(rotated, scale(sample.axis, -dot(rotated, sample.axis)));
        let damping = (0.9 * DT * sample.strength * coupling * sample.alignment).min(0.30);
        body.velocity = tangent(at, add(add(sample.velocity, rotated), scale(transverse, -damping)));
    }
}
