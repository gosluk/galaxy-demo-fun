// Bulk composition only. For noncompact matter M_H = M*X and M_He = M*(1-X).
struct Material { kind: u32, hydrogen: f32, particle: bool, field_state: f32 }

const FRESH_HYDROGEN = 0.72;
const PARCELS_PER_BURST = 2048u;
const MIN_EJECTA_PARCELS = 2u;
const SUPERNOVA_CORE_FRACTION = 0.52;
const IGNITION_MASS_RATIO = 0.08;
const QUIET_FUSION_MASS_RATIO = 0.20;
const CLOUD_QUIET_IGNITION_MASS_RATIO = 0.15;
const CLOUD_FUSION_MASS_RATIO = 0.027;
const PRESSURE_COLLAPSE_THRESHOLD = 12.0;
const PRESSURE_COLLAPSE_MASS_FACTOR = 6.0;
const PRESSURE_COLLAPSE_PENDING = 1u;

fn material(body: Body) -> Material {
    if body.kind == BURNING {
        return Material(BURNING, body.hydrogen, is_star_particle(body), plasma_ionization(body));
    }
    return Material(body.kind, body.hydrogen, false, body.activity);
}

fn neutron_mass_limit() -> f32 {
    return select(2.4, 8.0, p.gas_settling != 0u) * p.reference_mass;
}

fn compact_product(mass: f32) -> Material {
    return Material(select(NEUTRON, BLACK_HOLE, mass >= neutron_mass_limit()), 0.0, false, 0.0);
}

fn pressure_collapse_pending(body: Body) -> bool {
    return body.kind == BURNING && body.activity > 0.0 && body.burst_pending == PRESSURE_COLLAPSE_PENDING;
}

fn physical_base(mass: f32, kind: u32) -> f32 {
    let m = mass / p.reference_mass;
    switch kind {
        case BLACK_HOLE: { return p.reference_radius * (4.24e-6 * m); }
        case NEUTRON: { return p.reference_radius * 1.72e-5; }
        case HYDROGEN_CLOUD: { return p.reference_radius * (2.8 * pow(m, 1.0 / 3.0)); }
        default: {
            let size = stellar_size_mass(mass) / p.reference_mass;
            return p.reference_radius * pow(size, select(0.55, 0.8, size < 1.0));
        }
    }
}

fn stellar_size_mass(mass: f32) -> f32 {
    return select(min(mass, p.stellar_mass_limit), mass, p.gas_settling != 0u);
}

fn expanded_radius(base: f32, hydrogen: f32) -> f32 {
    let spent = clamp(1.0 - hydrogen / FRESH_HYDROGEN, 0.0, 1.0);
    return base * (1.0 + 1.6 * spent * spent);
}

fn interaction_radius(mass: f32, mat: Material, base: f32) -> f32 {
    switch mat.kind {
        case BLACK_HOLE: { return -p.capture_radius_at_collapse * (mass / p.collapse_mass); }
        case NEUTRON: { return -max(base, 0.10 * p.reference_radius); }
        case BURNING: { return expanded_radius(base, mat.hydrogen); }
        default: { return base; }
    }
}

fn product_radius(mass: f32, mat: Material) -> f32 {
    return interaction_radius(mass, mat, physical_base(mass, mat.kind));
}

fn initial_activity(mass: f32, mat: Material) -> f32 {
    if mat.kind != BURNING { return mat.field_state; }
    if mat.particle { return -1.0 - mat.field_state; }
    let minimum = select(QUIET_FUSION_MASS_RATIO, CLOUD_FUSION_MASS_RATIO, p.gas_settling != 0u);
    if mass <= minimum * p.reference_mass { return 0.0; }
    // Keep this curve in sync with StellarRules::fuel_rate.
    let ratio = stellar_size_mass(mass) / p.reference_mass;
    let exponent = select(1.5, 2.4, ratio < 1.0);
    return FRESH_HYDROGEN * pow(ratio, exponent) / p.star_lifetime;
}

fn remnant(position: vec3<f32>, velocity: vec3<f32>, mass: f32, style: vec4<f32>, spin: vec3<f32>, mat: Material) -> Body {
    let base = physical_base(mass, mat.kind);
    let radius = interaction_radius(mass, mat, base);
    let arm_burst = p.black_hole_bursts != 0u && mat.kind == BLACK_HOLE && base >= hole_burst_radius();
    return Body(vec4(position, mass), vec4(velocity, radius), select(style, vec4(0.0), radius < 0.0),
        spin, select(0u, BURST_JUST_ARMED, arm_burst),
        mat.kind, mat.hydrogen, base, initial_activity(mass, mat));
}

@compute @workgroup_size(128)
fn burn_fuel(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let id = slot_index(invocation, groups);
    let i = id;
    // Birth slots were vacant in this step's snapshot. Start their clocks next step.
    if i >= p.capacity || paths[i].start_mass.w <= 0.0 { return; }
    if bodies[i].kind == BLACK_HOLE {
        // The field is supplied by surrounding plasma and disperses between captures.
        bodies[i].activity = max(0.0, bodies[i].activity - p.dt / 45.0);
        if p.black_hole_bursts == 0u {
            bodies[i].burst_pending = 0u;
            return;
        }
        // A triggering capture resolves as one hole for this step. An older
        // pending event survives further accretion even in a crowded core.
        if bodies[i].burst_pending == BURST_JUST_ARMED {
            bodies[i].burst_pending = BURST_READY;
        } else if bodies[i].burst_pending == BURST_READY || bodies[i].base_radius == hole_burst_radius() {
            bodies[i].burst_pending = BURST_READY;
            let e = atomicAdd(&counters.bursting_holes, 1u);
            slots[p.capacity - 1u - e].queued = i;
        }
        return;
    }
    if bodies[i].velocity_radius.w <= 0.0 { return; }
    if settling_material(bodies[i]) && bodies[i].burst_pending != 0u {
        let heat = thermal_state(bodies[i]);
        let cooling_time = mix(0.6, 0.14, smoothstep(1.5, 4.0, heat.y));
        bodies[i].burst_pending = pack_thermal(heat * exp(-p.dt / vec2(cooling_time, 1.8)));
    }
    if bodies[i].kind == HYDROGEN_CLOUD {
        let gas = bodies[i];
        let mass = gas.position_mass.w;
        let local = environment(i);
        var can_ignite = mass >= IGNITION_MASS_RATIO * p.reference_mass;
        if p.gas_settling != 0u {
            let chance = 1.0 - exp(-p.dt * local.x);
            let seed = (i * 0x9e3779b9u) ^ (counters.step_index * 0x85ebca6bu);
            let minimum = mix(CLOUD_QUIET_IGNITION_MASS_RATIO, CLOUD_FUSION_MASS_RATIO,
                pressure_support(local.y)) * p.reference_mass;
            can_ignite = mass > minimum &&
                gas.activity < 0.25 && random_unit(seed) < chance;
        }
        let heat_limit = 0.20 * mass * inverse_softened_distance(gas.velocity_radius.w) +
            pressure_heat_allowance(local.y);
        if can_ignite && thermal_state(gas).x <= heat_limit && mass <= pressure_mass_limit(local.y) {
            let star = remnant(gas.position_mass.xyz, gas.velocity_radius.xyz, mass,
                gas.appearance, gas.spin.xyz, Material(BURNING, gas.hydrogen, false, 0.0));
            if p.gas_settling == 0u || length(star.spin) <= breakup_angular_momentum(mass, star.velocity_radius.w) {
                bodies[i] = star;
                change_population(population(gas), population(star));
            }
        } else if gas.activity > 0.0 {
            bodies[i].activity = max(0.0, gas.activity - p.dt / 9.0);
        }
        return;
    }
    let rate = bodies[i].activity;
    if rate < -1.0 {
        bodies[i].activity = min(-1.0, rate + p.dt / 9.0);
        return;
    }
    if rate <= 0.0 { return; }
    var fuel = bodies[i].hydrogen;
    let mass = bodies[i].position_mass.w;
    let pressure_collapse = fuel > 0.0 && SUPERNOVA_CORE_FRACTION * mass >= neutron_mass_limit() &&
        (pressure_collapse_pending(bodies[i]) || (mass >= PRESSURE_COLLAPSE_MASS_FACTOR * p.stellar_mass_limit &&
            environment(i).y >= PRESSURE_COLLAPSE_THRESHOLD));
    if pressure_collapse || bodies[i].burst_pending != 0u {
        bodies[i].burst_pending = select(0u, PRESSURE_COLLAPSE_PENDING, pressure_collapse);
    }
    if fuel > 0.0 && !pressure_collapse {
        // Long lifetimes and small pressure-born stars need representable fuel decrements.
        var interval = p.burn_interval;
        if p.gas_settling != 0u && mass <= QUIET_FUSION_MASS_RATIO * p.reference_mass {
            interval = max(interval, u32(ceil(2e-7 / (p.dt * rate))));
        }
        if interval > 1u && counters.step_index % interval != 0u { return; }
        fuel = max(0.0, fuel - p.dt * f32(interval) * rate);
        bodies[i].hydrogen = fuel;
        bodies[i].velocity_radius.w = expanded_radius(bodies[i].base_radius, fuel);
    }
    if (fuel == 0.0 || pressure_collapse) && atomicLoad(&counters.allocated) < atomicLoad(&counters.free_count) {
        slots[atomicAdd(&counters.exhausted, 1u)].queued = i;
    }
}

fn sphere_direction(seed: u32) -> vec3<f32> {
    let z = 2.0 * random_unit(seed) - 1.0;
    let angle = 6.2831853 * random_unit(seed ^ 0x995c2a17u);
    let r = sqrt(max(0.0, 1.0 - z*z));
    return vec3(r * cos(angle), r * sin(angle), z);
}

// Antipodal pairs cancel their momenta. An odd final triple forms an equilateral fan.
fn ejecta_ray(i: u32, count: u32, seed: u32) -> vec4<f32> {
    if count % 2u == 1u && i >= count - 3u {
        let axis = sphere_direction(seed);
        let helper = select(vec3(1., 0., 0.), vec3(0., 1., 0.), abs(axis.x) > 0.75);
        let side = normalize(cross(axis, helper));
        let angle = 2.0943951 * f32(i - (count - 3u));
        return vec4(axis * cos(angle) + side * sin(angle), 1.0);
    }
    let pair = i / 2u;
    // Some rays seed knots for later accretion. Spread the rest over the shell
    // so a full burst does not spawn all of its gas in a few overlapping clumps.
    let knot = sphere_direction(seed ^ ((pair % 4u) * 0x63d83595u));
    let noise = seed ^ (pair * 0xd1b54a35u);
    let spread = sphere_direction(noise ^ 0x94d049bbu);
    let direction = select(spread, normalize(knot + 0.35 * spread), pair % 4u == 0u);
    return vec4(select(direction, -direction, i % 2u == 1u), 0.97 + 0.06 * random_unit(noise));
}

var<workgroup> progenitor: Body;
var<workgroup> burst_budget: vec4<u32>;

@compute @workgroup_size(128)
fn explode_stars(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
                 @builtin(local_invocation_index) lane: u32) {
    if lane == 0u {
        let free = atomicLoad(&counters.free_count);
        let used = min(product_slots(free), atomicLoad(&counters.allocated));
        let requested_holes = atomicLoad(&counters.bursting_holes);
        let holes = min(requested_holes, (free - used) / EXTRA_BURST_SLOTS);
        let available = select(0u, free - used - holes * EXTRA_BURST_SLOTS, holes == requested_holes);
        burst_budget = vec4(used, available, min(atomicLoad(&counters.exhausted), available / MIN_EJECTA_PARCELS), holes);
    }
    let budget = workgroupUniformLoad(&burst_budget);
    for (var e = group.x; e < budget.w; e += groups.x) {
        let parent = slots[p.capacity - 1u - e].queued;
        burst_hole(parent, budget.x + e * EXTRA_BURST_SLOTS, lane);
    }
    let used = budget.x + budget.w * EXTRA_BURST_SLOTS;
    let available = budget.y;
    let events = budget.z;
    // Every executing group uses the same immutable post-collision slot snapshot.
    for (var e = group.x; e < events; e += groups.x) {
        let share = available / events;
        let extra = available % events;
        let count = min(PARCELS_PER_BURST, share + u32(e < extra));
        let offset = used + e * min(share, PARCELS_PER_BURST) + select(min(e, extra), 0u, share >= PARCELS_PER_BURST);
        let parent = slots[e].queued;
        if lane == 0u { progenitor = bodies[parent]; }
        workgroupBarrier();
        let star = progenitor;
        let mass = star.position_mass.w;
        let core = SUPERNOVA_CORE_FRACTION * mass;
        let ejecta = mass - core;
        let parcel = ejecta / f32(count);
        let seed = (parent * 0x9e3779b9u) ^ counters.step_index;
        let size = max(32.0 * p.reference_radius, 3.0 * star.velocity_radius.w);
        // The collapse supplies the kick. Use the softened potential at launch
        // and the progenitor mass so the ejecta can escape the remnant.
        let speed = max(0.004, sqrt(2.0 * mass / length(vec2(size, p.gravity_softening))));
        let center = star.position_mass.xyz;
        let velocity = star.velocity_radius.xyz;
        var mat = compact_product(core);
        let core_radius = physical_base(core, mat.kind);
        var spin_limit = breakup_angular_momentum(core, core_radius);
        if mat.kind == BLACK_HOLE {
            spin_limit = black_hole_spin_limit(core, core_radius);
        }
        // The small core spins rapidly with the angular momentum it retains.
        // Preserve the parent axis and send angular momentum above the limit into ejecta.
        let core_spin = limited_vector(star.spin, spin_limit);
        let rotation = clamp(length(core_spin) / max(spin_limit, 1e-30), 0.0, 1.0);
        if mat.kind == BLACK_HOLE {
            // Ionized debris supplies the field. Rapid rotation amplifies it
            // before the supply disperses through the normal black-hole path.
            mat.field_state = (1.0 + rotation) * (1.0 - exp(-ejecta / p.reference_mass));
        } else {
            // Fast neutron stars are born with a magnetar-strength field.
            mat.field_state = rotation;
        }
        let parcel_spin = (star.spin - core_spin) / f32(count);
        if lane == 0u {
            // Paired rays and the optional final triple have zero net kick.
            bodies[parent] = remnant(center, velocity, core, vec4(0.), core_spin, mat);
            atomicSub(&counters.stars, 1u);
            if mat.kind == NEUTRON { atomicAdd(&counters.neutron_stars, 1u); }
            else { atomicAdd(&counters.black_holes, 1u); }
            atomicAdd(&counters.gas_clouds, count);
            supernova_flash(center, mat.kind == BLACK_HOLE && pressure_collapse_pending(star));
        }
        for (var i = lane; i < count; i += 128u) {
            let ray = ejecta_ray(i, count, seed);
            let displacement = ray.xyz * ray.w;
            let lever = size * displacement;
            var turn = vec3(0.);
            // Opposite rays can carry orbital angular momentum with zero
            // net kick. The lone parcel or last three rays remain radial.
            if i < count - select(0u, 3u, count % 2u == 1u) {
                turn = limited_vector(cross(parcel_spin, lever) / (parcel * dot(lever, lever)), 0.5 * speed);
            }
            let intrinsic = parcel_spin - parcel * cross(lever, turn);
            bodies[slots[offset + i].vacant] = remnant(center + lever,
                velocity + speed * displacement + turn, parcel, vec4(1., 0.42, 0.20, 1.),
                intrinsic, Material(HYDROGEN_CLOUD, 1.0, false, 1.0));
        }
        workgroupBarrier();
    }
}
