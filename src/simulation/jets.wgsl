const JET_BASE_RATE = 0.002;
const JET_MAX_RATE = 18.0;
const JET_CONE_COSINE = 0.93969262; // 20-degree half-angle.
const JET_PROFILE_STANDARD = 0u;
const JET_PROFILE_PROMINENT = 1u;
const JET_PROFILE_GALACTIC = 2u;
const JET_PROMINENT_PACKETS = 5u;
const JET_GALACTIC_PACKETS = 24u;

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

fn emit_jets(index: u32) {
    let seed = (index * 0x9e3779b9u) ^ (counters.step_index * 0xd1b54a35u);
    var packets = 1u;
    switch p.jet_profile {
        case JET_PROFILE_PROMINENT: { packets = JET_PROMINENT_PACKETS; }
        case JET_PROFILE_GALACTIC: { packets = JET_GALACTIC_PACKETS; }
        default: {}
    }
    // Use independent draws and update the same hole after each ejection.
    for (var packet = 0u; packet < packets; packet++) {
        if p.black_hole_bursts != 0u &&
            (bodies[index].burst_pending != 0u || bodies[index].base_radius == hole_burst_radius()) { break; }
        emit_jet(index, seed ^ (packet * 0x94d049bbu));
    }
}

fn emit_jet(index: u32, seed: u32) {
    let hole = bodies[index];
    let mass = hole.position_mass.w;
    if random_unit(seed) >= jet_chance(mass) { return; }

    let spin = hole.spin.xyz;
    let spin_magnitude = length(spin);
    if spin_magnitude == 0.0 { return; }
    // One successful emission condenses directly into one hydrogen star.
    let next_lower_mass = bitcast<f32>(bitcast<u32>(mass) - 1u);
    // Compact binaries use a smaller fixed stellar mass to sustain both plumes.
    let star_mass = select(p.minimum_mass, 0.25 * p.minimum_mass, p.jet_profile == JET_PROFILE_PROMINENT);
    let packet_mass = max(star_mass, mass - next_lower_mass);
    let remaining = mass - min(packet_mass, 0.01 * mass);
    let ejected = mass - remaining;
    if ejected <= 0.0 { return; }
    // The same atomic allocator serves fast star splits. Only slots vacant
    // in the path snapshot can be used, so no current contact owns the slot.
    let slot = take_vacant_slot();
    if slot == NO_CONTACT { return; }

    let direction = jet_direction(spin / spin_magnitude, seed);
    let hole_radius = abs(hole.velocity_radius.w);
    let newborn = Material(BURNING, 1.0, true, 1.0);
    let star_radius = product_radius(ejected, newborn);
    let fraction = ejected / mass;
    let gap = direction * (1.10 * (hole_radius + star_radius));
    let speed_sample = random_unit(seed ^ 0x27d4eb2fu);
    var launch = direction * sqrt(2.0 * mass / hole_radius) * mix(3.5, 7.5, speed_sample);
    if p.jet_profile != JET_PROFILE_STANDARD {
        // A speed above the softened escape speed keeps the plume in view
        // longer while giving the exhaust enough energy to leave the hole.
        let softened_radius = length(vec2(hole_radius, p.gravity_softening));
        launch = direction * sqrt(2.0 * mass / softened_radius) * mix(1.16, 1.62, speed_sample);
    }
    let center = hole.position_mass.xyz;
    let velocity = hole.velocity_radius.xyz;
    // Recoil and offsets preserve the center of mass and linear momentum.
    // The relative launch is radial, so it contributes no orbital angular momentum.
    let hole_inertia = moment_of_inertia(mass, hole_radius);
    let star_inertia = moment_of_inertia(ejected, star_radius);
    let star_spin = spin * min(fraction, star_inertia / hole_inertia);
    let jet_brightness = select(10.0, 12.0, p.jet_profile == JET_PROFILE_GALACTIC);
    let style = vec4(1.0, 0.52, 0.33, select(jet_brightness, 2.2, p.jet_profile == JET_PROFILE_STANDARD));
    var remaining_hole = remnant(center - gap * fraction, velocity - launch * fraction,
        remaining, vec4(0.0), spin - star_spin, Material(BLACK_HOLE, 0.0, false, hole.activity));
    remaining_hole.burst_pending = select(0u, BURST_JUST_ARMED, crossed_burst_radius(hole.base_radius, remaining_hole.base_radius));
    bodies[index] = remaining_hole;
    bodies[slot] = remnant(center + gap * (1.0 - fraction), velocity + launch * (1.0 - fraction),
        ejected, style, star_spin, newborn);
    atomicAdd(&counters.stars, 1u);
    atomicAdd(&counters.star_particles, 1u);
}
