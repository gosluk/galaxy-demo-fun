struct Params {
    dt: f32,
    capacity: u32,
    bucket_mask: u32,
    spark_stride: u32,
    probe_count: u32,
    flashes_per_step: u32,
    flash_pages: u32,
    capture_radius_at_collapse: f32,
    reference_mass: f32,
    reference_radius: f32,
    collapse_mass: f32,
    minimum_mass: f32,
    jet_profile: u32,
    gravity_softening: f32,
    stellar_mass_limit: f32,
    star_lifetime: f32,
    burn_interval: u32,
    magnetic_strength: f32,
    gas_settling: u32,
    stellar_merger_first: u32,
    black_hole_bursts: u32,
}

struct Counters {
    tiers: atomic<u32>,
    free_count: atomic<u32>,
    allocated: atomic<u32>,
    flash_count: atomic<u32>,
    step_index: u32,
    stars: atomic<u32>,
    black_holes: atomic<u32>,
    resolved: atomic<u32>,
    neutron_stars: atomic<u32>,
    gas_clouds: atomic<u32>,
    star_particles: atomic<u32>,
    colliders: atomic<u32>,
    exhausted: atomic<u32>,
    bursting_holes: atomic<u32>,
    burst_reserve: u32,
    shockwave_cursor: atomic<u32>,
    shockwaves_this_step: atomic<u32>,
    stellar_impacts: atomic<u32>,
    merger_wave_cursor: atomic<u32>,
    merger_waves_this_step: atomic<u32>,
}

struct Impact {
    center: vec3<f32>,
    velocity: vec3<f32>,
    normal: vec3<f32>,
    separation: vec3<f32>,
    relative: vec3<f32>,
    angular: vec3<f32>,
    orbital_angular: vec3<f32>,
    spins: PairSpin,
    masses: vec2<f32>,
    radii: vec2<f32>,
    orbital_energy_twice: f32,
    remainder: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> paths: array<Motion>;
struct ContactChoice {
    rank: atomic<u32>,
    partner: atomic<u32>,
    gas_environment: u32,
}
@group(0) @binding(5) var<storage, read_write> choices: array<ContactChoice>;
// Direct impacts use the queue before burn_fuel reuses it for lifecycle events.
struct SlotLists { vacant: u32, queued: u32 }
@group(0) @binding(6) var<storage, read_write> slots: array<SlotLists>;
@group(0) @binding(7) var<storage, read_write> counters: Counters;
@group(0) @binding(8) var<storage, read_write> lights: array<vec4<f32>>;

const INDEX_MASK = (1u << INDEX_BITS) - 1u;
const NO_CONTACT = 0xffffffffu;
const FLYBY_BIT = 0x80000000u;
const CAPTURE_BIT = 0x40000000u;
const THERMAL_CAPTURE_BIT = 0x20000000u;
const SETTLING_RANGE = 1.25;
const RANK_MAX = 511.0;
const BASE_CELL = 0.008;
const FLYBY_RANGE = 2.5;
const FLYBY_STRENGTH = 0.12;
const NEAR_RADIUS = 0.0065;
const SPARK_TIME = 0.085;
const IMPACT_TIME = 0.22;
const SHOCKWAVES_PER_STEP = 4u;
const THIRD_STAR_CHANCE = 0.25;
const SHATTER_SPEED_RATIO = 2.0;
const SHATTER_DIRECTNESS = 0.85;
const FAST_CONTACT_RADIUS_FACTOR = 0.75;

// Solve for the first intersection of the two swept spheres, in [0, 1].
// A value above one means the paths never meet during this step.
fn contact_time(delta: vec3<f32>, sweep: vec3<f32>, radii: f32) -> f32 {
    let separation = dot(delta, delta) - radii * radii;
    if separation <= 0.0 { return 0.0; }
    let approach = dot(delta, sweep);
    if approach >= 0.0 { return 2.0; }
    let discriminant = approach * approach - dot(sweep, sweep) * separation;
    if discriminant < 0.0 { return 2.0; }
    return separation / (-approach + sqrt(discriminant));
}

fn candidate_time(a: Motion, b: Motion) -> f32 {
    return contact_time(
        b.start_mass.xyz - a.start_mass.xyz,
        p.dt * (b.velocity_radius.xyz - a.velocity_radius.xyz),
        abs(a.velocity_radius.w) + abs(b.velocity_radius.w),
    );
}

fn closest_approach(delta: vec3<f32>, sweep: vec3<f32>) -> f32 {
    let speed_squared = dot(sweep, sweep);
    if speed_squared <= 1e-20 { return 2.0; }
    return -dot(delta, sweep) / speed_squared;
}

fn accretion_time(a: Motion, b: Motion, delta: vec3<f32>, sweep: vec3<f32>, radii: f32) -> f32 {
    let light = min(a.start_mass.w, b.start_mass.w);
    let heavy = max(a.start_mass.w, b.start_mass.w);
    if light > min(1.01 * p.minimum_mass, 0.20 * heavy) { return 2.0; }

    // Capture a slow, nearby particle. Require an inward or comoving
    // trajectory so a departing jet is not captured by the hole that made it.
    let reach = 0.96 * FLYBY_RANGE * radii;
    let speed_sq = dot(sweep, sweep) / (p.dt * p.dt);
    let capture_speed_sq = 0.025 * 0.025 + 2.0 * heavy / reach;
    if speed_sq > capture_speed_sq || (dot(delta, sweep) > 0.0 && speed_sq > 1e-8) { return 2.0; }
    return contact_time(delta, sweep, reach);
}

fn pair_pressure(first: u32, second: u32) -> f32 {
    // Both parts of this contact must be inside the pressurized neighborhood.
    return min(environment(first).y, environment(second).y);
}

fn cooled_for_capture(a: Body, b: Body, speed2: f32, distance: f32, pressure: f32) -> bool {
    let binding = 2.0 * (a.position_mass.w + b.position_mass.w) * inverse_softened_distance(distance);
    let unconfined_heat = max(0.0, max(thermal_state(a).x, thermal_state(b).x) - pressure_heat_allowance(pressure));
    return speed2 + 4.0 * unconfined_heat <= 0.8 * binding;
}

fn pressure_assists_capture(a: Body, b: Body, pressure: f32) -> bool {
    return a.kind == HYDROGEN_CLOUD && b.kind == HYDROGEN_CLOUD && pressure >= PRESSURE_SUPPORT_SCALE;
}

fn thermal_capture_reach(a: Body, b: Body, radii: f32, pressure: f32) -> f32 {
    let factor = mix(SETTLING_RANGE, 0.96 * FLYBY_RANGE, pressure_support(pressure));
    return radii * select(SETTLING_RANGE, factor, pressure_assists_capture(a, b, pressure));
}

fn fast_surface_graze(total_mass: f32, radii: f32, speed_squared: f32, miss_squared: f32) -> bool {
    return p.stellar_merger_first != 0u &&
        speed_squared * radii > 2.0 * SHATTER_SPEED_RATIO * SHATTER_SPEED_RATIO * total_mass &&
        miss_squared > (FAST_CONTACT_RADIUS_FACTOR * FAST_CONTACT_RADIUS_FACTOR) * radii * radii;
}

fn interaction_rank(a: Motion, b: Motion, first: u32, second: u32) -> u32 {
    let delta = b.start_mass.xyz - a.start_mass.xyz;
    let sweep = p.dt * (b.velocity_radius.xyz - a.velocity_radius.xyz);
    let radii = abs(a.velocity_radius.w) + abs(b.velocity_radius.w);
    let limit = FLYBY_RANGE * radii;
    // Most pairs from the same grid cells are too far apart along at least one axis.
    if any(abs(delta + 0.5 * sweep) > vec3(limit) + 0.5 * abs(sweep)) { return NO_CONTACT; }
    let time = contact_time(delta, sweep, radii);
    if time <= 1.0 {
        var surface_pass = false;
        if p.stellar_merger_first != 0u && a.velocity_radius.w > 0.0 && b.velocity_radius.w > 0.0 {
            // Test the line's closest distance even if pericentre falls in the next step.
            let sweep_squared = dot(sweep, sweep);
            let line_area = cross(delta, sweep);
            let miss_squared = dot(line_area, line_area) / max(sweep_squared, 1e-30);
            surface_pass = fast_surface_graze(a.start_mass.w + b.start_mass.w, radii,
                sweep_squared / (p.dt * p.dt), miss_squared) &&
                bodies[first].kind == BURNING && bodies[second].kind == BURNING;
        }
        if !surface_pass { return u32(time * RANK_MAX); }
    }

    let capture = accretion_time(a, b, delta, sweep, radii);
    if capture <= 1.0 { return CAPTURE_BIT | u32(capture * RANK_MAX); }
    let max_thermal_reach = select(SETTLING_RANGE, 0.96 * FLYBY_RANGE, p.gas_settling != 0u) * radii;
    if dot(delta, sweep) <= 0.0 && contact_time(delta, sweep, max_thermal_reach) <= 1.0 {
        let a_body = bodies[first];
        let b_body = bodies[second];
        if settling_material(a_body) && settling_material(b_body) {
            let pressure = pair_pressure(first, second);
            let reach = thermal_capture_reach(a_body, b_body, radii, pressure);
            let settling = contact_time(delta, sweep, reach);
            if settling <= 1.0 && a.start_mass.w + b.start_mass.w <= pressure_mass_limit(pressure) &&
                (pressure_assists_capture(a_body, b_body, pressure) ||
                    max(thermal_state(a_body).y, thermal_state(b_body).y) >= 1.5) &&
                cooled_for_capture(a_body, b_body, dot(sweep, sweep) / (p.dt * p.dt), reach, pressure) {
                return CAPTURE_BIT | THERMAL_CAPTURE_BIT | u32(settling * RANK_MAX);
            }
        }
    }

    let closest = closest_approach(delta, sweep);
    if closest < 0.0 || closest >= 1.0 { return NO_CONTACT; }
    let miss = delta + sweep * closest;
    let miss_squared = dot(miss, miss);
    if miss_squared >= limit * limit { return NO_CONTACT; }
    // A real contact always wins. Among flybys, prefer the closest relative to body size.
    let rank = u32(miss_squared / (limit * limit) * (RANK_MAX - 1.0));
    return FLYBY_BIT | rank;
}

fn flash_with_stamp(position: vec3<f32>, stamp: f32) {
    let slot = atomicAdd(&counters.flash_count, 1u);
    if slot < p.flashes_per_step {
        let page = counters.step_index % p.flash_pages;
        let offset = p.probe_count + page * p.flashes_per_step;
        lights[offset + slot] = vec4(position, stamp);
    }
}

fn flash(position: vec3<f32>) {
    flash_with_stamp(position, 1.0);
}

fn supernova_flash(position: vec3<f32>, pressure_driven: bool) {
    flash_with_stamp(position, select(1.0, GREEN_FLASH_OFFSET + 1.0, pressure_driven));
    let first_wave = p.probe_count + p.flash_pages * p.flashes_per_step;
    let capacity = arrayLength(&lights) - CARTESIAN_MERGER_SLOTS - first_wave;
    let ordinal = atomicAdd(&counters.shockwaves_this_step, 1u);
    // Cap writes below ring capacity, so simultaneous explosions never write
    // the same slot. The oldest visual effect is replaced when the ring wraps.
    if ordinal >= min(SHOCKWAVES_PER_STEP, capacity) { return; }
    let slot = atomicAdd(&counters.shockwave_cursor, 1u) % capacity;
    let kind = select(SUPERNOVA_WAVE, PRESSURE_WAVE, pressure_driven);
    lights[first_wave + slot] = vec4(position, wave_stamp(kind, 1.0));
}

fn merger_wave(position: vec3<f32>, neutron_involved: bool) {
    let ordinal = atomicAdd(&counters.merger_waves_this_step, 1u);
    if ordinal >= SHOCKWAVES_PER_STEP { return; }
    let first_wave = arrayLength(&lights) - CARTESIAN_MERGER_SLOTS;
    let slot = atomicAdd(&counters.merger_wave_cursor, 1u) % CARTESIAN_MERGER_SLOTS;
    let kind = select(HOLE_MERGER_WAVE, NEUTRON_MERGER_WAVE, neutron_involved);
    lights[first_wave + slot] = vec4(position, wave_stamp(kind, 1.0));
}

fn contact_normal(delta: vec3<f32>, relative: vec3<f32>) -> vec3<f32> {
    if dot(delta, delta) > 1e-20 { return normalize(delta); }
    if dot(relative, relative) > 1e-20 { return -normalize(relative); }
    return vec3(1.0, 0.0, 0.0);
}

fn split_three(first: u32, second: u32, masses: vec3<f32>, mats: array<Material, 3>, impact: Impact) -> u32 {
    let style_a = bodies[first].appearance;
    let style_b = bodies[second].appearance;
    let mass = masses.x + masses.y + masses.z;
    let radii = abs(vec3(product_radius(masses.x, mats[0]),
        product_radius(masses.y, mats[1]), product_radius(masses.z, mats[2])));
    let spacing = 1.45 * max(radii.x, max(radii.y, radii.z));
    let normal = impact.normal;
    let plane_normal = cross(normal, impact.relative);
    let axis = select(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), abs(normal.x) > 0.75);
    var tangent = normalize(cross(normal, axis));
    if dot(plane_normal, plane_normal) > 1e-20 { tangent = normalize(cross(plane_normal, normal)); }

    // Expand and rotate a triangle around the center of mass. The rotation
    // and expansion velocities are perpendicular, so their budgets add.
    let offsets = array<vec3<f32>, 3>(-normal, normal, tangent);
    let offset_center = (masses.x * offsets[0] + masses.y * offsets[1] + masses.z * offsets[2]) / mass;
    let a = spacing * (offsets[0] - offset_center);
    let b = spacing * (offsets[1] - offset_center);
    let c = spacing * (offsets[2] - offset_center);
    let inertia = masses.x * dot(a, a) + masses.y * dot(b, b) + masses.z * dot(c, c);
    let moments = vec3(moment_of_inertia(masses.x, radii.x),
        moment_of_inertia(masses.y, radii.y), moment_of_inertia(masses.z, radii.z));
    let scale = mass * spacing * spacing;
    var tensor = FragmentInertia(vec3((moments.x + moments.y + moments.z) / scale), vec3(0.0));
    tensor = add_lever(tensor, sqrt(masses.x / mass) * a / spacing);
    tensor = add_lever(tensor, sqrt(masses.y / mass) * b / spacing);
    tensor = add_lever(tensor, sqrt(masses.z / mass) * c / spacing);
    let omega = fragment_rotation(tensor, scale, impact.angular);
    let binding = masses.x * masses.y * inverse_softened_distance(length(a - b)) +
        masses.x * masses.z * inverse_softened_distance(length(a - c)) +
        masses.y * masses.z * inverse_softened_distance(length(b - c));
    let old_binding = impact.masses.x * impact.masses.y * inverse_softened_distance(length(impact.separation));
    let radial = incoming_energy(impact) + (binding - old_binding) - 0.5 * dot(impact.angular, omega);
    if !(radial > 0.0) || (any(impact.angular != vec3(0.0)) && all(omega == vec3(0.0))) {
        return NO_CONTACT;
    }
    let third = take_vacant_slot();
    if third == NO_CONTACT { return NO_CONTACT; }
    let expansion = sqrt(2.0 * min(radial, 0.45 * impact.orbital_energy_twice) / inertia);
    let turn_a = cross(omega, a);
    let turn_b = cross(omega, b);
    let turn_c = cross(omega, c);
    let dissipated = max(0.0, radial - 0.5 * inertia * expansion * expansion) / mass;
    let heat = pack_thermal(vec2(mixed_heat(bodies[first], bodies[second]) + dissipated, 0.0));
    let va = impact.velocity + a * expansion + turn_a;
    let vb = impact.velocity + b * expansion + turn_b;
    let vc = impact.velocity + c * expansion + turn_c;
    bodies[first] = remnant(impact.center + a + va * impact.remainder, va, masses.x, style_a, omega * moments.x, mats[0]);
    bodies[second] = remnant(impact.center + b + vb * impact.remainder, vb, masses.y, style_b, omega * moments.y, mats[1]);
    bodies[third] = remnant(impact.center + c + vc * impact.remainder, vc, masses.z,
        mix(style_a, style_b, 0.5), omega * moments.z, mats[2]);
    if settling_material(bodies[first]) { bodies[first].burst_pending = heat; }
    if settling_material(bodies[second]) { bodies[second].burst_pending = heat; }
    if settling_material(bodies[third]) { bodies[third].burst_pending = heat; }
    return third;
}

// Each component is the mass sent to the other body.
fn rebound(first: u32, second: u32, impact: Impact, escape_speed: f32, exchange: vec2<f32>) {
    let transferred = exchange.y - exchange.x;
    let first_mass = impact.masses.x + transferred;
    let second_mass = impact.masses.y - transferred;
    let fractions = vec2(first_mass, second_mass) / (first_mass + second_mass);
    let reduced_mass = min(first_mass, second_mass) * max(fractions.x, fractions.y);
    let normal = impact.normal;
    let relative = impact.relative;
    let normal_speed = dot(relative, normal);
    let tangent = relative - normal * normal_speed;
    let max_speed_squared = impact.orbital_energy_twice / reduced_mass;
    let body_a = bodies[first];
    let body_b = bodies[second];
    let heat_a = thermal_state(body_a);
    let heat_b = thermal_state(body_b);
    let settling = settling_material(body_a) && settling_material(body_b);
    let restitution = select(0.82, mix(0.45, 0.15, min(max(heat_a.y, heat_b.y) / 3.0, 1.0)), settling);
    let rebound = min(max(-normal_speed * restitution, select(0.08 * escape_speed, 0.0, settling)), sqrt(max_speed_squared));
    let slide = tangent - 0.10 * surface_slip(impact.spins, impact.radii, normal, relative);
    let slide_squared = dot(slide, slide);
    let slide_budget = max(0.0, max_speed_squared - rebound * rebound);
    let outgoing = normal * rebound + slide * sqrt(min(1.0, slide_budget / max(slide_squared, 1e-20)));
    let va = impact.velocity - outgoing * fractions.y;
    let vb = impact.velocity + outgoing * fractions.x;
    let h_a = bodies[first].hydrogen;
    let h_b = bodies[second].hydrogen;
    var mat_a = material(bodies[first]);
    var mat_b = material(bodies[second]);
    mat_a.hydrogen = mix(h_a, h_b, exchange.y / first_mass);
    mat_b.hydrogen = mix(h_b, h_a, exchange.x / second_mass);
    let radius_a = abs(product_radius(first_mass, mat_a));
    let radius_b = abs(product_radius(second_mass, mat_b));
    let gap = normal * (1.02 * (radius_a + radius_b));
    let correction = impact.orbital_angular - reduced_mass * cross(gap, outgoing);
    let carried = impact.spins.second * (exchange.y / impact.masses.y) -
        impact.spins.first * (exchange.x / impact.masses.x);
    let inertia_a = moment_of_inertia(first_mass, radius_a);
    let inertia_b = moment_of_inertia(second_mass, radius_b);
    // Apply the orbital change to each spin directly. The large body's
    // angular momentum must not round away the smaller body's spin.
    let spin_share = vec2(inertia_a, inertia_b) / (inertia_a + inertia_b);
    let spin_a = impact.spins.first + carried + correction * spin_share.x;
    let spin_b = impact.spins.second - carried + correction * spin_share.y;
    let old_product = impact.masses.x * impact.masses.y;
    let new_product = first_mass * second_mass;
    let binding_cost = old_product * softened_inverse_difference(length(impact.separation), length(gap)) +
        (old_product - new_product) * inverse_softened_distance(length(gap));
    let spent = 0.5 * reduced_mass * dot(outgoing, outgoing) +
        spin_energy(spin_a, inertia_a) + spin_energy(spin_b, inertia_b) + binding_cost;
    let remaining = incoming_energy(impact) - spent;
    if remaining < 0.0 {
        reflect_at_contact(first, second, impact);
        return;
    }
    bodies[first] = remnant(impact.center - gap * fractions.y + va * impact.remainder, va,
        first_mass, bodies[first].appearance, spin_a, mat_a);
    bodies[second] = remnant(impact.center + gap * fractions.x + vb * impact.remainder, vb,
        second_mass, bodies[second].appearance, spin_b, mat_b);
    let heat = remaining / (first_mass + second_mass);
    if settling_material(bodies[first]) {
        bodies[first].burst_pending = pack_thermal(vec2(mix(heat_a.x, heat_b.x, exchange.y / first_mass) + heat, heat_a.y + 1.0));
    }
    if settling_material(bodies[second]) {
        bodies[second].burst_pending = pack_thermal(vec2(mix(heat_b.x, heat_a.x, exchange.x / second_mass) + heat, heat_b.y + 1.0));
    }
}

fn random_unit(seed: u32) -> f32 {
    var bits = seed;
    bits = (bits ^ (bits >> 16u)) * 0x7feb352du;
    bits = (bits ^ (bits >> 15u)) * 0x846ca68bu;
    bits ^= bits >> 16u;
    return f32(bits >> 8u) * (1.0 / 16777216.0);
}

fn third_star_roll(first: u32, second: u32) -> f32 {
    // Mix the ordered pair and step so repeated encounters get a fresh roll.
    return random_unit((first * 0x9e3779b9u) ^ (second * 0x85ebca6bu) ^ counters.step_index);
}

fn product_slots(free: u32) -> u32 {
    return free - min(free, counters.burst_reserve);
}

fn claim_product_slots(requested: u32) -> vec2<u32> {
    let first = atomicAdd(&counters.allocated, requested);
    let available = product_slots(atomicLoad(&counters.free_count));
    return vec2(first, min(requested, available - min(first, available)));
}

fn available_product_slots() -> u32 {
    let available = product_slots(atomicLoad(&counters.free_count));
    return available - min(available, atomicLoad(&counters.allocated));
}

fn claim_exact_product_slots(requested: u32) -> u32 {
    let available = product_slots(atomicLoad(&counters.free_count));
    var first = atomicLoad(&counters.allocated);
    if requested == 0u { return 0u; }
    while requested <= available - min(available, first) {
        let result = atomicCompareExchangeWeak(&counters.allocated, first, first + requested);
        if result.exchanged { return first; }
        first = result.old_value;
    }
    return NO_CONTACT;
}

fn take_vacant_slot() -> u32 {
    let claim = claim_product_slots(1u);
    if claim.y == 0u { return NO_CONTACT; }
    return slots[claim.x].vacant;
}

fn clear_body(index: u32) {
    bodies[index] = Body();
}

fn merge(first: u32, second: u32, survivor: Body) -> u32 {
    bodies[first] = survivor;
    clear_body(second);
    return NO_CONTACT;
}

fn impact_at(first: u32, second: u32, a: Motion, b: Motion, time: f32) -> Impact {
    let remainder = max(0.0, p.dt - time);
    let masses = vec2(a.start_mass.w, b.start_mass.w);
    let total = masses.x + masses.y;
    let fraction_b = masses.y / total;
    // Compute both weights directly to retain the lighter body's momentum.
    let velocity = a.velocity_radius.xyz * (masses.x / total) + b.velocity_radius.xyz * fraction_b;
    let center = mix(a.start_mass.xyz, b.start_mass.xyz, fraction_b) + velocity * time;
    let relative = b.velocity_radius.xyz - a.velocity_radius.xyz;
    let separation = b.start_mass.xyz - a.start_mass.xyz + relative * time;
    let reduced_mass = masses.x * fraction_b;
    // Measure orbital angular momentum in the pair's center of mass frame.
    let spin_a = bodies[first].spin.xyz;
    let spin_b = bodies[second].spin.xyz;
    let orbital_angular = reduced_mass * cross(separation, relative);
    let angular = spin_a + spin_b + orbital_angular;

    let radii = abs(vec2(a.velocity_radius.w, b.velocity_radius.w));
    let normal = contact_normal(separation, relative);
    let spins = PairSpin(spin_a, spin_b, vec2(moment_of_inertia(masses.x, radii.x), moment_of_inertia(masses.y, radii.y)));
    return Impact(center, velocity, normal, separation, relative, angular, orbital_angular, spins, masses, radii,
        reduced_mass * dot(relative, relative), remainder);
}

fn strip_stars(first: u32, second: u32, impact: Impact) -> u32 {
    let m = impact.masses;
    let stripped = min(0.28 * (m.x + m.y), 2.0 * (min(m.x, m.y) - p.minimum_mass));
    if stripped < p.minimum_mass { return NO_CONTACT; }
    let mass = vec3(m - 0.5 * stripped, stripped);
    if any(mass > vec3(p.stellar_mass_limit)) { return NO_CONTACT; }
    let a = material(bodies[first]);
    let b = material(bodies[second]);
    let fragment = Material(BURNING, 0.5 * (a.hydrogen + b.hydrogen), a.particle && b.particle,
        0.5 * (a.field_state + b.field_state));
    return split_three(first, second, mass, array(a, b, fragment), impact);
}

fn merged_material(a: Body, b: Body) -> Material {
    let total = a.position_mass.w + b.position_mass.w;
    if a.kind == BLACK_HOLE || b.kind == BLACK_HOLE {
        let stored_flux = max(select(0.0, a.activity, a.kind == BLACK_HOLE),
            select(0.0, b.activity, b.kind == BLACK_HOLE));
        let gas_mass = select(0.0, a.position_mass.w, a.kind == HYDROGEN_CLOUD) +
            select(0.0, b.position_mass.w, b.kind == HYDROGEN_CLOUD);
        // Ordinary accretion replenishes the field up to one. Keep any
        // stronger field inherited from a recent supernova until it decays.
        let flux = max(stored_flux, min(1.0, stored_flux + 0.5 * gas_mass / p.reference_mass));
        return Material(BLACK_HOLE, 0.0, false, flux);
    }
    if a.kind == NEUTRON || b.kind == NEUTRON {
        var product = compact_product(total);
        if a.kind == HYDROGEN_CLOUD || b.kind == HYDROGEN_CLOUD { product.kind = NEUTRON; }
        if product.kind == NEUTRON {
            product.field_state = max(select(0.0, a.activity, a.kind == NEUTRON),
                select(0.0, b.activity, b.kind == NEUTRON));
        }
        return product;
    }
    let fraction_b = b.position_mass.w / total;
    let h = mix(a.hydrogen, b.hydrogen, fraction_b);
    let ionization = mix(plasma_ionization(a), plasma_ionization(b), fraction_b);
    if a.kind == HYDROGEN_CLOUD && b.kind == HYDROGEN_CLOUD {
        return Material(HYDROGEN_CLOUD, h, false, ionization);
    }
    let burning_a = a.kind == BURNING && a.activity > 0.0;
    let burning_b = b.kind == BURNING && b.activity > 0.0;
    let particle = (is_star_particle(a) || is_star_particle(b)) && !burning_a && !burning_b;
    return Material(BURNING, h, particle, ionization);
}

fn coalesce(first: u32, second: u32, impact: Impact) -> u32 {
    let a = bodies[first];
    let b = bodies[second];
    let total = impact.masses.x + impact.masses.y;
    let style = mix(a.appearance, b.appearance, impact.masses.y / total);
    var survivor = remnant(impact.center + impact.velocity * impact.remainder,
        impact.velocity, total, style, impact.angular, merged_material(a, b));
    if survivor.velocity_radius.w > 0.0 {
        let radius = survivor.velocity_radius.w;
        // The disappeared pair potential becomes unresolved binding of the
        // merged body. The orbit and the original spins pay for the new spin.
        let remaining = incoming_energy(impact) - spin_energy(survivor.spin, moment_of_inertia(total, radius));
        let thermal = settling_material(survivor);
        if remaining < 0.0 || (thermal && length(survivor.spin) > breakup_angular_momentum(total, radius)) {
            reflect_at_contact(first, second, impact);
            return NO_CONTACT;
        }
        if thermal {
            survivor.burst_pending = pack_thermal(vec2(mixed_heat(a, b) + remaining / total,
                max(thermal_state(a).y, thermal_state(b).y)));
        }
    }
    if p.black_hole_bursts != 0u && (a.kind == BLACK_HOLE || b.kind == BLACK_HOLE) {
        let previous = max(select(0., a.base_radius, a.kind == BLACK_HOLE),
            select(0., b.base_radius, b.kind == BLACK_HOLE));
        let crossed = crossed_burst_radius(previous, survivor.base_radius);
        let pending_a = select(0u, a.burst_pending, a.kind == BLACK_HOLE);
        let pending_b = select(0u, b.burst_pending, b.kind == BLACK_HOLE);
        survivor.burst_pending = max(max(pending_a, pending_b), select(0u, BURST_JUST_ARMED, crossed));
    }
    if survivor.kind == BURNING && survivor.activity > 0.0 &&
        (pressure_collapse_pending(a) || pressure_collapse_pending(b)) {
        survivor.burst_pending = PRESSURE_COLLAPSE_PENDING;
    }
    if (a.kind == BLACK_HOLE || a.kind == NEUTRON) && (b.kind == BLACK_HOLE || b.kind == NEUTRON) {
        merger_wave(impact.center, a.kind == NEUTRON || b.kind == NEUTRON);
    }
    return merge(first, second, survivor);
}

fn disrupt_star_and_neutron(first: u32, second: u32, impact: Impact, severity: f32, escape_speed: f32) -> u32 {
    let a = bodies[first];
    let b = bodies[second];
    let neutron_first = a.kind == NEUTRON;
    let neutron_mass = select(b.position_mass.w, a.position_mass.w, neutron_first);
    let star_mass = select(a.position_mass.w, b.position_mass.w, neutron_first);
    // A heavier star in a particularly energetic impact can tear the compact
    // body in two. Otherwise the compact body strips the ordinary star.
    let tear_neutron = severity > 4.0 && star_mass > 1.5 * neutron_mass;
    let donor_first = neutron_first == tear_neutron;
    var donor = b;
    if donor_first { donor = a; }
    let stripped = 0.32 * donor.position_mass.w;
    let mass = vec3(impact.masses - select(vec2(0., stripped), vec2(stripped, 0.), donor_first), stripped);
    let third = split_three(first, second, mass, array(material(a), material(b), material(donor)), impact);
    if third == NO_CONTACT { rebound(first, second, impact, escape_speed, vec2(0.0)); }
    return third;
}

fn mutual_escape_squared(impact: Impact) -> f32 {
    return 2.0 * (impact.masses.x + impact.masses.y) / (impact.radii.x + impact.radii.y);
}

fn impact_directness(impact: Impact, speed_squared: f32) -> f32 {
    return clamp(-dot(impact.relative, impact.normal) * inverseSqrt(max(speed_squared, 1e-20)), 0.0, 1.0);
}

fn resolve_stars_with_mergers(first: u32, second: u32, impact: Impact, escape_speed: f32, bound: bool) -> u32 {
    let total = impact.masses.x + impact.masses.y;
    let speed_squared = dot(impact.relative, impact.relative);
    let directness = impact_directness(impact, speed_squared);
    let strong_hit = !bound && directness >= SHATTER_DIRECTNESS &&
        min(impact.masses.x, impact.masses.y) >= 0.20 * total;
    if bound || strong_hit {
        // A modest ejecta fraction lets a remnant lose its envelope or shed spin.
        let mat = merged_material(bodies[first], bodies[second]);
        let spin_limit = breakup_angular_momentum(total, product_radius(total, mat));
        let excess_spin = length(impact.angular) > spin_limit;
        if bound && total <= p.stellar_mass_limit && !excess_spin {
            return coalesce(first, second, impact);
        }
        let ejecta_fraction = select(0.02, 0.10, excess_spin || strong_hit);
        let survivor = min(total * (1.0 - ejecta_fraction), p.stellar_mass_limit);
        if survivor >= 0.80 * total {
            shed_stellar_debris(first, second, impact, survivor, mat);
            return NO_CONTACT;
        }
    }
    rebound_stars(first, second, impact, escape_speed, directness);
    return NO_CONTACT;
}

fn resolve_stars(first: u32, second: u32, impact: Impact, escape_speed: f32, bound: bool) -> u32 {
    let pressure = pair_pressure(first, second);
    let total = impact.masses.x + impact.masses.y;
    if bound && pressure >= PRESSURE_SUPPORT_SCALE && total <= pressure_mass_limit(pressure) {
        return coalesce(first, second, impact);
    }
    if p.stellar_merger_first != 0u {
        return resolve_stars_with_mergers(first, second, impact, escape_speed, bound);
    }
    let speed_squared = dot(impact.relative, impact.relative);
    let directness = impact_directness(impact, speed_squared);
    let donor = min(impact.masses.x, impact.masses.y);
    // Keep small-particle accretion and gentle light encounters available for
    // stellar growth. Massive pairs break up even when they meet slowly.
    if donor >= 0.20 * p.reference_mass && (total >= 4.0 * p.reference_mass || (!bound && directness >= 0.65)) {
        scatter_stars(first, second, impact);
        return NO_CONTACT;
    }
    if bound && total <= p.stellar_mass_limit { return coalesce(first, second, impact); }

    rebound_stars(first, second, impact, escape_speed, directness);
    return NO_CONTACT;
}

fn rebound_stars(first: u32, second: u32, impact: Impact, escape_speed: f32, directness: f32) {
    let over_limit = impact.masses.x + impact.masses.y > p.stellar_mass_limit;
    let donor = min(impact.masses.x, impact.masses.y);
    let transfer = max(0.0, min(donor - p.minimum_mass, donor * mix(0.04, 0.18, directness)));
    let room = max(vec2(0.0), vec2(p.stellar_mass_limit) - impact.masses);
    let requested = select(-transfer, transfer, impact.masses.x <= impact.masses.y);
    let net = clamp(requested, -room.x, room.y);
    // Even when neither star can grow, equal amounts can trade places along with their spin.
    let swap = select(0.0, 0.05 * donor, over_limit);
    rebound(first, second, impact, escape_speed, vec2(swap) + max(vec2(0.0), vec2(net, -net)));
}

fn resolve_gas_contact(first: u32, second: u32, impact: Impact, kind_a: u32, kind_b: u32) -> u32 {
    let total = impact.masses.x + impact.masses.y;
    let neutron = kind_a == NEUTRON || kind_b == NEUTRON;
    if (neutron && total < neutron_mass_limit()) ||
        (!neutron && total <= pressure_mass_limit(pair_pressure(first, second))) {
        return coalesce(first, second, impact);
    }
    rebound(first, second, impact, sqrt(mutual_escape_squared(impact)), vec2(0.0));
    return NO_CONTACT;
}

fn resolve_pair(first: u32, second: u32, impact: Impact, captured: bool) -> u32 {
    let kind_a = bodies[first].kind;
    let kind_b = bodies[second].kind;
    if kind_a == BLACK_HOLE || kind_b == BLACK_HOLE { return coalesce(first, second, impact); }
    let a = bodies[first];
    let b = bodies[second];
    if !captured && settling_material(a) && settling_material(b) &&
        max(thermal_state(a).y, thermal_state(b).y) >= 1.5 &&
        !cooled_for_capture(a, b, dot(impact.relative, impact.relative), impact.radii.x + impact.radii.y,
            pair_pressure(first, second)) {
        rebound(first, second, impact, sqrt(mutual_escape_squared(impact)), vec2(0.0));
        return NO_CONTACT;
    }
    if kind_a == HYDROGEN_CLOUD || kind_b == HYDROGEN_CLOUD {
        return resolve_gas_contact(first, second, impact, kind_a, kind_b);
    }
    if !captured { flash(impact.center); }
    let speed_squared = dot(impact.relative, impact.relative);
    let escape_squared = mutual_escape_squared(impact);
    if kind_a == NEUTRON && kind_b == NEUTRON { return coalesce(first, second, impact); }
    if kind_a == NEUTRON || kind_b == NEUTRON {
        if captured || (impact.masses.x + impact.masses.y >= neutron_mass_limit() && speed_squared <= escape_squared) {
            return coalesce(first, second, impact);
        }
        return disrupt_star_and_neutron(first, second, impact, speed_squared / escape_squared, sqrt(escape_squared));
    }
    let total = impact.masses.x + impact.masses.y;
    if !captured && total > pressure_mass_limit(pair_pressure(first, second)) && (p.stellar_merger_first == 0u ||
        (speed_squared >= SHATTER_SPEED_RATIO * SHATTER_SPEED_RATIO * escape_squared &&
            impact_directness(impact, speed_squared) >= SHATTER_DIRECTNESS &&
            min(impact.masses.x, impact.masses.y) >= 0.20 * total)) {
        // Keep both parents intact until the parallel burst pass reads them.
        slots[atomicAdd(&counters.stellar_impacts, 1u)].queued = first;
        return NO_CONTACT;
    }
    return resolve_stars(first, second, impact, sqrt(escape_squared), captured || speed_squared <= escape_squared);
}

struct Population {
    bodies: vec4<u32>,
    star_particles: u32,
}

fn population(body: Body) -> Population {
    if body.position_mass.w == 0.0 || body.velocity_radius.w == 0.0 { return Population(); }
    return Population(vec4(u32(body.kind == BURNING), u32(body.kind == BLACK_HOLE),
        u32(body.kind == NEUTRON), u32(body.kind == HYDROGEN_CLOUD)), u32(is_star_particle(body)));
}

fn add_population(a: Population, b: Population) -> Population {
    return Population(a.bodies + b.bodies, a.star_particles + b.star_particles);
}

fn change_population(before: Population, after: Population) {
    let change = after.bodies - before.bodies;
    if change.x != 0u { atomicAdd(&counters.stars, change.x); }
    if change.y != 0u { atomicAdd(&counters.black_holes, change.y); }
    if change.z != 0u { atomicAdd(&counters.neutron_stars, change.z); }
    if change.w != 0u { atomicAdd(&counters.gas_clouds, change.w); }
    if before.star_particles != after.star_particles {
        atomicAdd(&counters.star_particles, after.star_particles - before.star_particles);
    }
}

fn count_result(first: u32, second: u32, third: u32, before: Population) {
    var after = add_population(population(bodies[first]), population(bodies[second]));
    if third != NO_CONTACT { after = add_population(after, population(bodies[third])); }
    change_population(before, after);
    atomicAdd(&counters.resolved, 1u);
}

fn drift_body(index: u32, path: Motion, velocity: vec3<f32>, time: f32) {
    let position = path.start_mass.xyz + path.velocity_radius.xyz * time + velocity * (p.dt - time);
    bodies[index].position_mass = vec4(position, path.start_mass.w);
    bodies[index].velocity_radius = vec4(velocity, path.velocity_radius.w);
}

fn resolve_accretion(first: u32, second: u32, a: Motion, b: Motion, settling: bool) {
    let delta = b.start_mass.xyz - a.start_mass.xyz;
    let sweep = p.dt * (b.velocity_radius.xyz - a.velocity_radius.xyz);
    let radii = abs(a.velocity_radius.w) + abs(b.velocity_radius.w);
    var time = accretion_time(a, b, delta, sweep, radii) * p.dt;
    if settling {
        let reach = thermal_capture_reach(bodies[first], bodies[second], radii, pair_pressure(first, second));
        time = contact_time(delta, sweep, reach) * p.dt;
    }
    let before = add_population(population(bodies[first]), population(bodies[second]));
    let impact = impact_at(first, second, a, b, time);
    if settling {
        coalesce(first, second, impact);
        if bodies[second].position_mass.w == 0.0 {
            count_result(first, second, NO_CONTACT, before);
        } else {
            // A failed extended capture leaves the original trajectories intact.
            drift_body(first, a, a.velocity_radius.xyz, 0.0);
            drift_body(second, b, b.velocity_radius.xyz, 0.0);
        }
        return;
    }
    let third = resolve_pair(first, second, impact, true);
    count_result(first, second, third, before);
}

fn resolve_flyby(first: u32, second: u32, a: Motion, b: Motion) {
    let start = b.start_mass.xyz - a.start_mass.xyz;
    let relative = b.velocity_radius.xyz - a.velocity_radius.xyz;
    let sweep = p.dt * relative;
    let closest = closest_approach(start, sweep);
    let time = closest * p.dt;
    let separation = start + sweep * closest;
    let distance = length(separation);
    let normal = separation / distance;
    let radii = abs(vec2(a.velocity_radius.w, b.velocity_radius.w));
    let radii_sum = radii.x + radii.y;
    let masses = vec2(a.start_mass.w, b.start_mass.w);
    if distance < 1.20 * radii_sum && bodies[first].kind == BURNING && bodies[second].kind == BURNING {
        let speed_sq = dot(relative, relative);
        let escape_sq = 2.0 * (masses.x + masses.y) / distance;
        let impact = impact_at(first, second, a, b, time);
        let before = add_population(population(bodies[first]), population(bodies[second]));
        if speed_sq < 0.35 * escape_sq {
            let third = resolve_stars(first, second, impact, sqrt(escape_sq), true);
            count_result(first, second, third, before);
            flash(impact.center);
            return;
        }
        if speed_sq > escape_sq && !fast_surface_graze(masses.x + masses.y, radii_sum, speed_sq, distance * distance) &&
            third_star_roll(first, second) < THIRD_STAR_CHANCE {
            let third = strip_stars(first, second, impact);
            if third != NO_CONTACT {
                count_result(first, second, third, before);
                flash(impact.center);
                return;
            }
        }
    }
    let spins = PairSpin(bodies[first].spin.xyz, bodies[second].spin.xyz,
        vec2(moment_of_inertia(masses.x, radii.x), moment_of_inertia(masses.y, radii.y)));

    // Apply the impulse at a common point on the line between the bodies.
    // Both lever arms together span the separation, so the spin torques
    // cancel the change in orbital angular momentum.
    let arms = radii * (distance / radii_sum);
    let inverse_masses = 1.0 / masses;
    let inverse_effective_mass = inverse_masses.x + inverse_masses.y + dot(arms, arms / spins.inertia);
    let falloff = clamp((FLYBY_RANGE - distance / radii_sum) / (FLYBY_RANGE - 1.0), 0.0, 1.0);
    let coupling = FLYBY_STRENGTH * falloff * falloff / inverse_effective_mass;
    let proposed = -coupling * surface_slip(spins, arms, normal, relative);
    // Clipping surface speed is useful for stability, but heat must use the
    // actual rotational work. Keep only the dissipative part of the impulse.
    let rolling = arms.x * spins.first / max(spins.inertia.x, 1e-30) +
        arms.y * spins.second / max(spins.inertia.y, 1e-30);
    let linear_work = dot(proposed, relative - cross(rolling, normal));
    let quadratic_work = 0.5 * inverse_effective_mass * dot(proposed, proposed);
    let fraction = clamp(-linear_work / max(2.0 * quadratic_work, 1e-30), 0.0, 1.0);
    var impulse = fraction * proposed;
    let heat = max(0.0, -fraction * (linear_work + fraction * quadratic_work)) / (masses.x + masses.y);
    if heat > 0.0 {
        if settling_material(bodies[first]) {
            bodies[first].burst_pending = pack_thermal(thermal_state(bodies[first]) + vec2(heat, 0.0));
        }
        if settling_material(bodies[second]) {
            bodies[second].burst_pending = pack_thermal(thermal_state(bodies[second]) + vec2(heat, 0.0));
        }
    }
    if p.magnetic_strength > 0.0 && bodies[first].kind == BURNING && bodies[second].kind == BURNING {
        let shape = dipole_gradient(stellar_moment(bodies[first]), stellar_moment(bodies[second]), normal);
        let radius_ratio = radii_sum / distance;
        let falloff_fourth = radius_ratio * radius_ratio * radius_ratio * radius_ratio;
        let speed = min(0.02, 0.01 * p.magnetic_strength) * length(relative);
        impulse += shape * (speed * falloff_fourth * falloff / (inverse_masses.x + inverse_masses.y));
    }
    let torque = cross(normal, impulse);
    bodies[first].spin = spins.first - arms.x * torque;
    bodies[second].spin = spins.second - arms.y * torque;
    drift_body(first, a, a.velocity_radius.xyz - impulse * inverse_masses.x, time);
    drift_body(second, b, b.velocity_radius.xyz + impulse * inverse_masses.y, time);
}

@compute @workgroup_size(128)
fn resolve_contacts(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let id = slot_index(invocation, groups);
    let index = id;
    if index >= p.capacity { return; }
    let path = paths[index];
    if path.start_mass.w <= 0.0 {
        if path.start_mass.w < 0.0 {
            change_population(population(bodies[index]), Population());
            clear_body(index);
        }
        return;
    }

    let other = atomicLoad(&choices[index].partner);
    if other != NO_CONTACT {
        // The pair can be changed only by its lower-index member, and only
        // when both participants chose this same contact from the snapshot.
        if atomicLoad(&choices[other].partner) == index {
            if index < other {
                let choice = atomicLoad(&choices[index].rank);
                if (choice & FLYBY_BIT) != 0u {
                    resolve_flyby(index, other, path, paths[other]);
                } else if (choice & CAPTURE_BIT) != 0u {
                    resolve_accretion(index, other, path, paths[other], (choice & THERMAL_CAPTURE_BIT) != 0u);
                } else {
                    let before = add_population(population(bodies[index]), population(bodies[other]));
                    let impact = impact_at(index, other, path, paths[other], candidate_time(path, paths[other]) * p.dt);
                    let third = resolve_pair(index, other, impact, false);
                    count_result(index, other, third, before);
                }
            }
            return;
        }
    }
    drift_body(index, path, path.velocity_radius.xyz, 0.0);
    if path.velocity_radius.w < 0.0 && bodies[index].kind == BLACK_HOLE {
        emit_jets(index);
    }
}

fn near_miss(probe: Motion, probe_index: u32) -> vec4<f32> {
    let middle = midpoint(probe);
    let half = 0.5 * p.dt * abs(probe.velocity_radius.xyz);
    var tiers = atomicLoad(&counters.tiers);
    while tiers != 0u {
        let tier = firstTrailingBit(tiers);
        tiers &= tiers - 1u;
        let width = cell_width(tier);
        let reach = half + NEAR_RADIUS + 0.5 * width;
        let lo = grid_cell(middle - reach, width);
        let hi = grid_cell(middle + reach, width);
        if empty_neighborhood(lo, hi, tier) { continue; }
        for (var z = lo.z; z <= hi.z; z++) {
            for (var y = lo.y; y <= hi.y; y++) {
                for (var x = lo.x; x <= hi.x; x++) {
                    let cell = vec3(x, y, z);
                    let bucket = bucket_index(cell, tier);
                    let end = grid.buckets[bucket].end;
                    for (var entry = atomicLoad(&grid.buckets[bucket].start); entry < end; entry++) {
                        let candidate = entries[entry];
                        let other = candidate.tier_and_slot & INDEX_MASK;
                        if other == probe_index || (candidate.tier_and_slot >> INDEX_BITS) != tier || any(candidate.cell != cell) { continue; }
                        let path = paths[other];
                        if path.velocity_radius.w <= 0.0 { continue; }
                        let delta = path.start_mass.xyz - probe.start_mass.xyz;
                        if dot(delta, delta) <= NEAR_RADIUS * NEAR_RADIUS { continue; }
                        let sweep = (path.velocity_radius.xyz - probe.velocity_radius.xyz) * p.dt;
                        let time = contact_time(delta, sweep, NEAR_RADIUS);
                        if time <= 1.0 && candidate_time(probe, path) > 1.0 {
                            let position = 0.5 * (probe.start_mass.xyz + path.start_mass.xyz);
                            let drift = (probe.velocity_radius.xyz + path.velocity_radius.xyz) * (0.5 * time * p.dt);
                            return vec4(position + drift, 1.0);
                        }
                    }
                }
            }
        }
    }
    return vec4(0.0);
}

@compute @workgroup_size(128)
fn update_lights(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if index >= arrayLength(&lights) { return; }
    let light = lights[index];
    if light.w < 0.0 {
        lights[index].w = wave_stamp(wave_kind(light.w), wave_life(light.w) - p.dt / WAVE_TIME);
        return;
    }
    let probe_slot = index < p.probe_count;
    let duration = select(IMPACT_TIME, SPARK_TIME, probe_slot);
    let offset = select(0.0, GREEN_FLASH_OFFSET, light.w > GREEN_FLASH_OFFSET);
    let life = max(0.0, light.w - offset - p.dt / duration);
    lights[index] = vec4(light.xyz, select(0.0, offset + life, life > 0.0));
    if life > 0.0 || !probe_slot { return; }

    let probe_index = index * p.spark_stride;
    let probe = paths[probe_index];
    if probe.start_mass.w <= 0.0 || probe.velocity_radius.w <= 0.0 { return; }
    // Skip exceptionally long sweeps for this cosmetic effect.
    if length(probe.velocity_radius.xyz) * p.dt > 4.0 * NEAR_RADIUS { return; }
    lights[index] = near_miss(probe, probe_index);
}
