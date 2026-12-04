const JET_BASE_RATE = 0.002;
const JET_MAX_RATE = 18.0;
const JET_CONE_COSINE = 0.93969262; // 20-degree half-angle.

fn jet_chance(mass: f32) -> f32 {
    // Quadruple the rate per additional collapse mass. Cap it before exp2.
    let growth = 2.0 * (mass / p.collapse_mass - 1.0);
    let rate = JET_BASE_RATE * exp2(min(growth, log2(JET_MAX_RATE / JET_BASE_RATE)));
    return 1.0 - exp(-rate * p.dt);
}

fn jet_direction(axis: vec3<f32>, seed: u32) -> vec3<f32> {
    let pole = select(axis, -axis, random_unit(seed ^ 0xa511e9b3u) < 0.5);
    let helper = select(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), abs(axis.x) > 0.75);
    let tangent = normalize(cross(pole, helper));
    let bitangent = cross(pole, tangent);
    let azimuth = 6.2831853 * random_unit(seed ^ 0x63d83595u);
    // Sample solid angle with a bias toward the center of each cone.
    let cosine = mix(JET_CONE_COSINE, 1.0, sqrt(random_unit(seed ^ 0x9d2c5680u)));
    let sine = sqrt(max(0.0, 1.0 - cosine * cosine));
    return pole * cosine + (tangent * cos(azimuth) + bitangent * sin(azimuth)) * sine;
}

fn emit_jet(index: u32) {
    let hole = bodies[index];
    let mass = hole.position_mass.w;
    let seed = (index * 0x9e3779b9u) ^ (counters.step_index * 0xd1b54a35u);
    if random_unit(seed) >= jet_chance(mass) { return; }

    let spin = hole.spin.xyz;
    let spin_magnitude = length(spin);
    if spin_magnitude == 0.0 { return; }
    let requested = p.minimum_mass * mix(0.5, 1.0, random_unit(seed ^ 0xc2b2ae35u));
    let remaining = mass - min(requested, 0.01 * mass);
    let ejected = mass - remaining;
    if ejected <= 0.0 { return; }
    // The same atomic allocator serves fast star splits. Only slots vacant
    // in the path snapshot can be used, so no current contact owns the slot.
    let slot = take_vacant_slot();
    if slot == NO_CONTACT { return; }

    let direction = jet_direction(spin / spin_magnitude, seed);
    let hole_radius = abs(hole.velocity_radius.w);
    let star_radius = member_radius(ejected, false);
    let fraction = ejected / mass;
    let gap = direction * (1.10 * (hole_radius + star_radius));
    let escape_speed = sqrt(2.0 * mass / hole_radius);
    let launch = direction * escape_speed * mix(3.5, 7.5, random_unit(seed ^ 0x27d4eb2fu));
    let center = hole.position_mass.xyz;
    let velocity = hole.velocity_radius.xyz;
    // Recoil and offsets preserve the center of mass and linear momentum.
    // The relative launch is radial, so it contributes no orbital angular momentum.
    let hole_inertia = moment_of_inertia(mass, hole_radius);
    let star_inertia = moment_of_inertia(ejected, star_radius);
    let star_spin = spin * min(fraction, star_inertia / hole_inertia);
    let style = vec4(1.0, 0.52, 0.33, 2.2);
    bodies[index] = remnant(center - gap * fraction, velocity - launch * fraction,
        remaining, vec4(0.0), spin - star_spin, true);
    bodies[slot] = remnant(center + gap * (1.0 - fraction), velocity + launch * (1.0 - fraction),
        ejected, style, star_spin, false);
    atomicAdd(&counters.stars, 1u);
}
