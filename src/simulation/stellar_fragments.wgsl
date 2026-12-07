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
    let old_binding = impact.masses.x * impact.masses.y * inverse_softened_distance(length(impact.separation));
    let new_binding = survivor_mass * debris_mass * inverse_softened_distance(distance);
    let budget = incoming_energy(impact) + (new_binding - old_binding);
    if !(budget > 0.0) {
        reflect_at_contact(first, second, impact);
        return;
    }
    let spin = limited_vector(impact.angular, breakup_angular_momentum(survivor_mass, survivor_radius));
    let excess = impact.angular - spin;
    let tangent = cross(excess, impact.normal) / (reduced_mass * distance);
    let survivor_inertia = moment_of_inertia(survivor_mass, survivor_radius);
    let debris_inertia = moment_of_inertia(debris_mass, debris_radius);
    let tangent_share = (reduced_mass * distance * distance) /
        (debris_inertia + reduced_mass * distance * distance);
    let slide = tangent * tangent_share;
    let debris_spin = excess - reduced_mass * cross(gap, slide);
    let spent = 0.5 * reduced_mass * dot(slide, slide) +
        spin_energy(spin, survivor_inertia) + spin_energy(debris_spin, debris_inertia);
    if !(budget > spent) {
        reflect_at_contact(first, second, impact);
        return;
    }
    let radial_speed = sqrt(2.0 * (budget - spent) / reduced_mass);
    let outgoing = impact.normal * radial_speed + slide;
    let heat = pack_thermal(vec2(mixed_heat(bodies[first], bodies[second]), 0.0));
    let survivor_velocity = impact.velocity - outgoing * fractions.y;
    let debris_velocity = impact.velocity + outgoing * fractions.x;
    let style = mix(bodies[first].appearance, bodies[second].appearance, impact.masses.y / total);
    bodies[first] = remnant(impact.center - gap * fractions.y + survivor_velocity * impact.remainder,
        survivor_velocity, survivor_mass, style, spin, mat);
    bodies[second] = remnant(impact.center + gap * fractions.x + debris_velocity * impact.remainder,
        debris_velocity, debris_mass, style, debris_spin, debris);
    bodies[second].burst_pending = heat;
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

fn scatter_stars(first: u32, second: u32, impact: Impact) {
    while !try_scatter_stars(first, second, impact) {}
}

fn try_scatter_stars(first: u32, second: u32, impact: Impact) -> bool {
    let a = bodies[first];
    let b = bodies[second];
    let total = impact.masses.x + impact.masses.y;
    let desired = clamp(u32(ceil(total / p.reference_mass)), 4u, MAX_STELLAR_FRAGMENTS);
    let affordable = clamp(u32(total / p.minimum_mass), 2u, desired);
    let extra = min(affordable - 2u, available_product_slots());
    let count = 2u + extra;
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
    let inertia = moment_of_inertia(mass, radius);
    var moment = FragmentInertia(vec3(0.0), vec3(0.0));
    var spread_squared = 0.0;
    var reach = 0.0;
    var spin_spread_squared = 0.0;
    for (var i = 0u; i < count; i++) {
        offsets[i] -= centroid;
        spin_axes[i] -= mean_spin_axis;
        moment = add_lever(moment, offsets[i] / shell);
        spread_squared += dot(offsets[i], offsets[i]);
        reach = max(reach, length(offsets[i]));
        spin_spread_squared += dot(spin_axes[i], spin_axes[i]);
    }
    moment.diagonal += vec3(f32(count) * inertia / (mass * shell * shell));
    let omega = fragment_rotation(moment, mass * shell * shell, impact.angular);
    let budget = incoming_energy(impact) - separation_cost(impact, 2.0 * reach);
    let radial_energy = budget - 0.5 * dot(impact.angular, omega);
    if !(radial_energy > 0.0) || (any(impact.angular != vec3(0.0)) && all(omega == vec3(0.0))) {
        reflect_at_contact(first, second, impact);
        return true;
    }
    let first_free = claim_exact_product_slots(extra);
    if first_free == NO_CONTACT { return false; }
    // Zero-sum spin variation spends at most five percent of the radial budget.
    let variation = min(0.05 * radial_energy, spin_energy(vec3(0.30 * breakup_angular_momentum(mass, radius), 0.0, 0.0), inertia) * spin_spread_squared);
    let spin_spread = sqrt((2.0 * variation) * inertia / max(spin_spread_squared, 1e-20));
    let expansion = sqrt(2.0 * (radial_energy - variation) / (mass * spread_squared));
    let heat = pack_thermal(vec2(mixed_heat(a, b), 0.0));
    let style = mix(a.appearance, b.appearance, impact.masses.y / total);
    for (var i = 0u; i < count; i++) {
        var slot = first;
        if i == 1u { slot = second; }
        if i >= 2u { slot = slots[first_free + i - 2u].vacant; }
        let offset = offsets[i];
        let velocity = impact.velocity + expansion * offset + cross(omega, offset);
        let spin = inertia * omega + spin_spread * spin_axes[i];
        bodies[slot] = remnant(impact.center + offset + velocity * impact.remainder, velocity, mass, style, spin, mat);
        if settling_material(bodies[slot]) { bodies[slot].burst_pending = heat; }
    }
    // The caller counts the two reused slots and one resolved encounter.
    if extra > 0u {
        atomicAdd(&counters.stars, extra);
        if mat.particle { atomicAdd(&counters.star_particles, extra); }
    }
    return true;
}
