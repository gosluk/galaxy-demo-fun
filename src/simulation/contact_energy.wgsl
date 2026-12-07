// Internal energy of an encounter in its center-of-mass frame.
fn spin_energy(spin: vec3<f32>, inertia: f32) -> f32 {
    return 0.5 * dot(spin, spin / max(inertia, 1e-30));
}

fn incoming_energy(impact: Impact) -> f32 {
    return 0.5 * impact.orbital_energy_twice +
        spin_energy(impact.spins.first, impact.spins.inertia.x) +
        spin_energy(impact.spins.second, impact.spins.inertia.y);
}

fn inverse_softened_distance(distance: f32) -> f32 {
    return inverseSqrt(distance * distance + p.gravity_softening * p.gravity_softening);
}

fn softened_inverse_difference(before: f32, after: f32) -> f32 {
    let a = length(vec2(before, p.gravity_softening));
    let b = length(vec2(after, p.gravity_softening));
    return (after - before) * (after + before) / (a * b * (a + b));
}

fn separation_cost(impact: Impact, diameter: f32) -> f32 {
    // For equal-mass fragments the sum of mass products is at least m1*m2,
    // and every fragment pair is within the diameter at launch.
    return impact.masses.x * impact.masses.y *
        max(0.0, softened_inverse_difference(length(impact.separation), diameter));
}

fn reflect_at_contact(first: u32, second: u32, impact: Impact) {
    let fraction = impact.masses / (impact.masses.x + impact.masses.y);
    let outgoing = impact.relative - 2.0 * min(0.0, dot(impact.relative, impact.normal)) * impact.normal;
    let va = impact.velocity - fraction.y * outgoing;
    let vb = impact.velocity + fraction.x * outgoing;
    bodies[first].position_mass = vec4(impact.center - fraction.y * impact.separation + va * impact.remainder, impact.masses.x);
    bodies[second].position_mass = vec4(impact.center + fraction.x * impact.separation + vb * impact.remainder, impact.masses.y);
    bodies[first].velocity_radius = vec4(va, bodies[first].velocity_radius.w);
    bodies[second].velocity_radius = vec4(vb, bodies[second].velocity_radius.w);
}

struct FragmentInertia {
    diagonal: vec3<f32>,
    cross_terms: vec3<f32>,
}

fn add_lever(moment: FragmentInertia, lever: vec3<f32>) -> FragmentInertia {
    return FragmentInertia(moment.diagonal + vec3(dot(lever, lever)) - lever * lever,
        moment.cross_terms - lever.xxy * lever.yzz);
}

fn fragment_rotation(moment: FragmentInertia, inertia_scale: f32, angular: vec3<f32>) -> vec3<f32> {
    let d = moment.diagonal;
    let x = moment.cross_terms;
    let a = vec3(d.x, x.x, x.y);
    let b = vec3(x.x, d.y, x.z);
    let c = vec3(x.y, x.z, d.z);
    let determinant = dot(a, cross(b, c));
    // Intrinsic spin keeps the tensor invertible, including for collinear rays.
    // Returning zero on a failed solve lets the caller reject nonzero spin.
    if !(determinant > 0.0) { return vec3(0.0); }
    return vec3(dot(angular, cross(b, c)), dot(angular, cross(c, a)), dot(angular, cross(a, b))) /
        (determinant * inertia_scale);
}

fn settling_material(body: Body) -> bool {
    return body.kind == HYDROGEN_CLOUD || is_star_particle(body);
}

fn thermal_state(body: Body) -> vec2<f32> {
    if !settling_material(body) { return vec2(0.0); }
    let stored = unpack2x16float(body.burst_pending);
    return vec2(stored.x * stored.x * (p.reference_mass / p.reference_radius), stored.y);
}

fn pack_thermal(sample: vec2<f32>) -> u32 {
    let root = sqrt(clamp(sample.x * (p.reference_radius / p.reference_mass), 0.0, 65504.0));
    return pack2x16float(vec2(select(0.0, root, root >= 4e-6), select(0.0, min(4.0, sample.y), sample.y >= 0.01)));
}

fn mixed_heat(a: Body, b: Body) -> f32 {
    let m = a.position_mass.w + b.position_mass.w;
    return mix(thermal_state(a).x, thermal_state(b).x, b.position_mass.w / m);
}
