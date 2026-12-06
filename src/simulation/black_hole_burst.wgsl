const BURST_STARS = 4096u;
const BURST_JUST_ARMED = 1u;
const BURST_READY = 2u;
const EXTRA_BURST_SLOTS = BURST_STARS - 1u; // One daughter reuses the hole's slot.

fn hole_burst_radius() -> f32 {
    return physical_base(IGNITION_MASS_RATIO * p.reference_mass, BURNING);
}

fn crossed_burst_radius(previous: f32, current: f32) -> bool {
    if p.black_hole_bursts == 0u { return false; }
    let radius = hole_burst_radius();
    return min(previous, current) <= radius && max(previous, current) >= radius;
}

fn daughter_spin(i: u32, seed: u32, parent_spin: vec3<f32>) -> vec3<f32> {
    let magnitude = length(parent_spin);
    if magnitude == 0.0 { return vec3(0.0); }
    let sign = select(1.0, -1.0, (i & 1u) != 0u);
    let direction = sphere_direction(seed ^ 0x7923bc5du);
    if i < BURST_STARS - 2u { return direction * (sign * magnitude); }

    // All other spin pairs cancel. Two unit vectors at 60 degrees to the
    // parent's axis retain its total spin while also inheriting its magnitude.
    let axis = parent_spin / magnitude;
    let helper = select(vec3(1., 0., 0.), vec3(0., 1., 0.), abs(axis.x) > 0.75);
    let tangent = normalize(cross(axis, helper));
    let angle = 6.2831853 * random_unit(seed ^ 0xb534970fu);
    let side = tangent * cos(angle) + cross(axis, tangent) * sin(angle);
    return magnitude * (0.5 * axis + sign * 0.8660254 * side);
}

fn burst_hole(parent: u32, first_free: u32, lane: u32) {
    if lane == 0u { progenitor = bodies[parent]; }
    workgroupBarrier();
    let hole = progenitor;
    let mass = hole.position_mass.w / f32(BURST_STARS);
    let newborn = Material(BURNING, 1.0, true, 1.0);
    // Give the daughters room to separate, including in compact encounters.
    let shell = max(4.0 * hole.base_radius, 128.0 * product_radius(mass, newborn));
    let escape = sqrt(2.0 * hole.position_mass.w / length(vec2(shell, p.gravity_softening)));
    let event_seed = parent * 0x9e3779b9u ^ counters.step_index * 0x94d049bbu;
    for (var i = lane; i < BURST_STARS; i += 128u) {
        let seed = event_seed ^ ((i / 2u) * 0xd1b54a35u);
        let direction = sphere_direction(seed) * select(1.0, -1.0, (i & 1u) != 0u);
        let spread = 0.85 + 0.30 * random_unit(seed ^ 0x325daeb5u);
        let position = hole.position_mass.xyz + direction * (shell * spread);
        let velocity = hole.velocity_radius.xyz + direction * (1.5 * escape * spread);
        var slot = parent;
        if i != 0u { slot = slots[first_free + i - 1u].vacant; }
        bodies[slot] = remnant(position, velocity, mass, vec4(1., 0.9, 0.8, 1.),
            daughter_spin(i, seed, hole.spin), newborn);
    }
    if lane == 0u {
        atomicSub(&counters.black_holes, 1u);
        atomicAdd(&counters.stars, BURST_STARS);
        atomicAdd(&counters.star_particles, BURST_STARS);
        flash(hole.position_mass.xyz);
    }
    workgroupBarrier(); // All lanes finish reading this parent before the next event.
}
