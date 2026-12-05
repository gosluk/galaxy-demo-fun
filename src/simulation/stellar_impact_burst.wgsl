const STELLAR_IMPACT_FRAGMENTS = 2048u;

struct StellarBurst {
    center: vec3<f32>,
    velocity: vec3<f32>,
    axis: vec3<f32>,
    tangent: vec3<f32>,
    side: vec3<f32>,
    angular: vec3<f32>,
    style: vec4<f32>,
    mat: Material,
    shell: f32,
    speed: f32,
    mass: f32,
    remainder: f32,
    first: u32,
    second: u32,
    first_free: u32,
    count: u32,
    seed: u32,
}

fn prepare_stellar_burst(first: u32) -> StellarBurst {
    let second = atomicLoad(&choices[first].pair) & INDEX_MASK;
    let a = paths[first];
    let b = paths[second];
    let impact = impact_at(first, second, a, b, p.dt * candidate_time(a, b));
    let parent_a = bodies[first];
    let parent_b = bodies[second];
    let total = impact.masses.x + impact.masses.y;
    let claim = claim_product_slots(STELLAR_IMPACT_FRAGMENTS - 2u);
    let count = claim.y + 2u;
    let mass = total / f32(count);
    var mat = merged_material(parent_a, parent_b);
    // Fine debris keeps its fuel until absorbed by a burning star. If the
    // pool is crowded, larger surviving fragments keep the stellar lifecycle.
    mat.particle = mat.particle || mass <= 0.20 * p.reference_mass;
    let radius = product_radius(mass, mat);
    let shell = max(2.0 * (impact.radii.x + impact.radii.y), 6.0 * radius * sqrt(f32(count)));
    let escape = sqrt(2.0 * total / length(vec2(shell, p.gravity_softening)));
    let speed = max(max(0.025, 1.5 * escape), sqrt(0.80 * impact.orbital_energy_twice / total));
    let relative_squared = dot(impact.relative, impact.relative);
    let axis = select(impact.normal, impact.relative * inverseSqrt(max(relative_squared, 1e-20)),
        relative_squared > 1e-20);
    let helper = select(vec3(1., 0., 0.), vec3(0., 1., 0.), abs(axis.x) > 0.75);
    let basis = normalize(cross(axis, helper));
    let seed = (first * 0x9e3779b9u) ^ (second * 0x85ebca6bu) ^ counters.step_index;
    let phase = 6.2831853 * random_unit(seed);
    let tangent = basis * cos(phase) + cross(axis, basis) * sin(phase);
    let style = mix(parent_a.appearance, parent_b.appearance, impact.masses.y / total);
    // Contact resolution already counted the encounter and the two parent slots.
    let before = add_population(population(parent_a), population(parent_b));
    let after = Population(vec4(count, 0u, 0u, 0u), select(0u, count, mat.particle));
    change_population(before, after);
    return StellarBurst(impact.center, impact.velocity, axis, tangent, cross(axis, tangent),
        impact.angular, style, mat, shell, speed, mass, impact.remainder, first, second, claim.x, count, seed);
}

fn stellar_impact_ray(i: u32, paired: u32, burst: StellarBurst) -> vec3<f32> {
    if i >= paired {
        // With an odd number of slots left, three rays still sum to zero.
        // The axial ray balances two slower rays in the opposite cone.
        if i == paired { return 1.8 * burst.axis; }
        let lateral = select(-0.436, 0.436, i == paired + 1u);
        return -0.9 * burst.axis + lateral * burst.tangent;
    }
    if paired == 2u { return select(burst.axis, -burst.axis, i == 1u); }
    let pair = i / 2u;
    let axial = 1.0 - 0.13 * (f32(pair) + 0.5) / f32(paired / 2u);
    let angle = 2.3999632 * f32(pair);
    let radial = sqrt(1.0 - axial * axial);
    let ray = axial * burst.axis + radial * (cos(angle) * burst.tangent + sin(angle) * burst.side);
    return select(ray, -ray, i % 2u == 1u);
}

var<workgroup> impact_count: u32;
var<workgroup> stellar_burst: StellarBurst;

@compute @workgroup_size(128)
fn scatter_stellar_impacts(@builtin(workgroup_id) group: vec3<u32>,
                           @builtin(num_workgroups) groups: vec3<u32>,
                           @builtin(local_invocation_index) lane: u32) {
    if lane == 0u { impact_count = atomicLoad(&counters.stellar_impacts); }
    let events = workgroupUniformLoad(&impact_count);
    for (var e = group.x; e < events; e += groups.x) {
        if lane == 0u { stellar_burst = prepare_stellar_burst(slots[e].queued); }
        let burst = workgroupUniformLoad(&stellar_burst);
        let paired = burst.count - select(0u, 3u, burst.count % 2u == 1u);
        let shared_spin = burst.angular / f32(burst.count);
        let inertia = burst.mass * burst.shell * burst.shell;
        let omega = limited_vector(shared_spin / inertia, 0.08 * burst.speed / burst.shell);
        let spin_spread = 0.3 * breakup_angular_momentum(burst.mass, product_radius(burst.mass, burst.mat));
        for (var i = lane; i < burst.count; i += 128u) {
            let ray = stellar_impact_ray(i, paired, burst);
            let offset = burst.shell * ray;
            let turn = cross(omega, offset);
            let velocity = burst.velocity + burst.speed * ray + turn;
            var spin = shared_spin - burst.mass * cross(offset, turn);
            if i < paired {
                let spin_axis = sphere_direction(burst.seed ^ ((i / 2u) * 0xd1b54a35u));
                spin += spin_spread * select(spin_axis, -spin_axis, i % 2u == 1u);
            }
            var slot = burst.first;
            if i == 1u { slot = burst.second; }
            if i >= 2u { slot = slots[burst.first_free + i - 2u].vacant; }
            bodies[slot] = remnant(burst.center + offset + velocity * burst.remainder,
                velocity, burst.mass, burst.style, spin, burst.mat);
        }
    }
}
