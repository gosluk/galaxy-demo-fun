const MAX_STELLAR_FRAGMENTS = 12u;

fn shed_stellar_debris(first: u32, second: u32, impact: Impact, survivor_mass: f32, mat: Material) {
    let total = impact.masses.x + impact.masses.y;
    let debris_mass = total - survivor_mass;
    let fractions = vec2(survivor_mass, debris_mass) / total;
    let debris = Material(BURNING, mat.hydrogen, true, mat.field_state);
    let survivor_radius = product_radius(survivor_mass, mat);
    let debris_radius = product_radius(debris_mass, debris);
    let distance = 1.10 * FLYBY_RANGE * (survivor_radius + debris_radius);
    let gap = impact.normal * distance;
    let reduced_mass = survivor_mass * fractions.y;
    // Launch beyond the immediate capture region with enough speed to escape the remnant.
    let radial_speed = max(1.25 * sqrt(2.0 * total / distance), 0.60 * length(impact.relative));
    let spin = limited_vector(impact.angular, breakup_angular_momentum(survivor_mass, survivor_radius));
    let excess = impact.angular - spin;
    let tangent = cross(excess, impact.normal) / (reduced_mass * distance);
    let outgoing = impact.normal * radial_speed + limited_vector(tangent, 0.5 * radial_speed);
    let debris_spin = excess - reduced_mass * cross(gap, outgoing);
    let survivor_velocity = impact.velocity - outgoing * fractions.y;
    let debris_velocity = impact.velocity + outgoing * fractions.x;
    let style = mix(bodies[first].appearance, bodies[second].appearance, impact.masses.y / total);
    bodies[first] = remnant(impact.center - gap * fractions.y + survivor_velocity * impact.remainder,
        survivor_velocity, survivor_mass, style, spin, mat);
    bodies[second] = remnant(impact.center + gap * fractions.x + debris_velocity * impact.remainder,
        debris_velocity, debris_mass, style, debris_spin, debris);
}

fn fragment_ray(i: u32, count: u32, axis: vec3<f32>, tangent: vec3<f32>, side: vec3<f32>, seed: u32) -> vec3<f32> {
    // A rotated Fibonacci sphere keeps the fragments spaced apart. A slight
    // radial jitter makes successive impacts look different even at low counts.
    if count == 2u { return select(-axis, axis, i == 1u); }
    let z = 1.0 - 2.0 * (f32(i) + 0.5) / f32(count);
    let angle = 2.3999632 * f32(i);
    let radial = sqrt(1.0 - z * z);
    let jitter = 0.90 + 0.20 * random_unit(seed);
    return jitter * (z * axis + radial * (cos(angle) * tangent + sin(angle) * side));
}

fn scatter_stars(first: u32, second: u32, impact: Impact, surface_escape: f32) {
    let a = bodies[first];
    let b = bodies[second];
    let total = impact.masses.x + impact.masses.y;
    let desired = clamp(u32(ceil(total / p.reference_mass)), 4u, MAX_STELLAR_FRAGMENTS);
    let affordable = clamp(u32(total / p.minimum_mass), 2u, desired);
    let claim = claim_product_slots(affordable - 2u);
    let count = 2u + claim.y;
    let mass = total / f32(count);
    let mat = merged_material(a, b);
    let radius = product_radius(mass, mat);
    let shell = max(2.0 * (impact.radii.x + impact.radii.y), 2.5 * radius * sqrt(f32(count)));
    let seed = (first * 0x9e3779b9u) ^ (second * 0x85ebca6bu) ^ counters.step_index;
    // A full body pool still gets two separating survivors along the impact normal.
    let axis = select(sphere_direction(seed), impact.normal, count == 2u);
    let helper = select(vec3(1., 0., 0.), vec3(0., 1., 0.), abs(axis.x) > 0.75);
    let basis = normalize(cross(axis, helper));
    let phase = 6.2831853 * random_unit(seed ^ 0x94d049bbu);
    let tangent = basis * cos(phase) + cross(axis, basis) * sin(phase);
    let side = cross(axis, tangent);

    var offsets: array<vec3<f32>, MAX_STELLAR_FRAGMENTS>;
    var spin_axes: array<vec3<f32>, MAX_STELLAR_FRAGMENTS>;
    var centroid = vec3(0.);
    var mean_spin_axis = vec3(0.);
    for (var i = 0u; i < count; i++) {
        let sample = seed ^ (i * 0xd1b54a35u);
        offsets[i] = shell * fragment_ray(i, count, axis, tangent, side, sample ^ 0x325daeb5u);
        spin_axes[i] = sphere_direction(sample ^ 0x7923bc5du);
        centroid += offsets[i];
        mean_spin_axis += spin_axes[i];
    }
    centroid /= f32(count);
    mean_spin_axis /= f32(count);
    let spin_axis = impact.angular / max(length(impact.angular), 1e-20);
    var spread_squared = 0.0;
    var inertia_about_spin = 0.0;
    for (var i = 0u; i < count; i++) {
        offsets[i] -= centroid;
        spread_squared += dot(offsets[i], offsets[i]);
        let lever = cross(spin_axis, offsets[i]);
        inertia_about_spin += mass * dot(lever, lever);
    }
    // Model energy released during breakup as a minimum outward kick. Even a
    // nearly stationary pair separates instead of immediately meeting again.
    let speed = max(max(0.025, surface_escape), sqrt(0.80 * impact.orbital_energy_twice / total));
    let expansion = speed * sqrt(f32(count) / spread_squared);
    let rotation = min(0.22 * expansion, 0.30 * length(impact.angular) / max(inertia_about_spin, 1e-30));
    let omega = spin_axis * rotation;
    var orbital = vec3(0.);
    for (var i = 0u; i < count; i++) {
        orbital += mass * cross(offsets[i], cross(omega, offsets[i]));
    }
    let shared_spin = (impact.angular - orbital) / f32(count);
    let spin_spread = max(1.4 * length(shared_spin), 0.30 * breakup_angular_momentum(mass, radius));
    let style = mix(a.appearance, b.appearance, impact.masses.y / total);
    for (var i = 0u; i < count; i++) {
        var slot = first;
        if i == 1u { slot = second; }
        if i >= 2u { slot = slots[claim.x + i - 2u].vacant; }
        let offset = offsets[i];
        let velocity = impact.velocity + expansion * offset + cross(omega, offset);
        let spin = shared_spin + spin_spread * (spin_axes[i] - mean_spin_axis);
        bodies[slot] = remnant(impact.center + offset + velocity * impact.remainder, velocity, mass, style, spin, mat);
    }
    // The caller counts the two reused slots and one resolved encounter.
    if claim.y > 0u {
        atomicAdd(&counters.stars, claim.y);
        if mat.particle { atomicAdd(&counters.star_particles, claim.y); }
    }
}
