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
}

struct Link {
    cell: vec3<i32>,
    tier_and_next: u32,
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
}

struct Impact {
    center: vec3<f32>,
    velocity: vec3<f32>,
    normal: vec3<f32>,
    relative: vec3<f32>,
    angular: vec3<f32>,
    spins: PairSpin,
    masses: vec2<f32>,
    radii: vec2<f32>,
    orbital_energy_twice: f32,
    remainder: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read> paths: array<Motion>;
@group(0) @binding(3) var<storage, read_write> buckets: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> links: array<Link>;
@group(0) @binding(5) var<storage, read_write> choices: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> vacant: array<u32>;
@group(0) @binding(7) var<storage, read_write> counters: Counters;
@group(0) @binding(8) var<storage, read_write> lights: array<vec4<f32>>;

const INDEX_BITS = 20u;
const INDEX_MASK = (1u << INDEX_BITS) - 1u;
const NO_CONTACT = 0xffffffffu;
const FLYBY_BIT = 0x80000000u;
const RANK_MAX = 2047.0;
const BASE_CELL = 0.008;
const FLYBY_RANGE = 2.5;
const FLYBY_STRENGTH = 0.12;
const NEAR_RADIUS = 0.0065;
const SPARK_TIME = 0.085;
const IMPACT_TIME = 0.22;
const THIRD_STAR_CHANCE = 0.25;

var<workgroup> group_tiers: atomic<u32>;

fn cell_width(tier: u32) -> f32 {
    return BASE_CELL * exp2(f32(tier));
}

fn midpoint(path: Motion) -> vec3<f32> {
    return path.start_mass.xyz + 0.5 * p.dt * path.velocity_radius.xyz;
}

fn sweep_half_size(path: Motion) -> vec3<f32> {
    return FLYBY_RANGE * abs(path.velocity_radius.w) + 0.5 * p.dt * abs(path.velocity_radius.xyz);
}

fn grid_cell(point: vec3<f32>, width: f32) -> vec3<i32> {
    return vec3<i32>(clamp(floor(point / width), vec3(-1e9), vec3(1e9)));
}

fn hash_cell(cell: vec3<i32>, tier: u32) -> u32 {
    let key = bitcast<vec3<u32>>(cell);
    let mixed = (key.x * 73856093u) ^ (key.y * 19349663u) ^ (key.z * 83492791u) ^ (tier * 0x9e3779b9u);
    return (mixed ^ (mixed >> 16u)) & p.bucket_mask;
}

@compute @workgroup_size(1)
fn begin_step() {
    atomicStore(&counters.tiers, 0u);
    atomicStore(&counters.free_count, 0u);
    atomicStore(&counters.allocated, 0u);
    atomicStore(&counters.flash_count, 0u);
    counters.step_index += 1u;
}

fn insert_path(index: u32) -> u32 {
    if index >= p.capacity { return 0u; }
    atomicStore(&choices[index], NO_CONTACT);
    let path = paths[index];
    if path.start_mass.w <= 0.0 {
        // A star marked for removal still occupies its slot in this snapshot.
        if path.start_mass.w == 0.0 {
            vacant[atomicAdd(&counters.free_count, 1u)] = index;
        }
        return 0u;
    }
    if path.velocity_radius.w == 0.0 { return 0u; }

    let half = sweep_half_size(path);
    let extent = 2.0 * max(half.x, max(half.y, half.z));
    var tier = 0u;
    var width = BASE_CELL;
    while width < extent && tier < 31u {
        width *= 2.0;
        tier++;
    }
    let cell = grid_cell(midpoint(path), width);
    let previous = atomicExchange(&buckets[hash_cell(cell, tier)], index + 1u);
    links[index] = Link(cell, (tier << INDEX_BITS) | previous);
    return 1u << tier;
}

@compute @workgroup_size(128)
fn bin_paths(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if lane == 0u { atomicStore(&group_tiers, 0u); }
    workgroupBarrier();
    let tier = insert_path(id.x);
    if tier != 0u { atomicOr(&group_tiers, tier); }
    workgroupBarrier();
    if lane == 0u {
        let occupied_tiers = atomicLoad(&group_tiers);
        if occupied_tiers != 0u { atomicOr(&counters.tiers, occupied_tiers); }
    }
}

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

fn interaction_rank(a: Motion, b: Motion) -> u32 {
    let delta = b.start_mass.xyz - a.start_mass.xyz;
    let sweep = p.dt * (b.velocity_radius.xyz - a.velocity_radius.xyz);
    let radii = abs(a.velocity_radius.w) + abs(b.velocity_radius.w);
    let limit = FLYBY_RANGE * radii;
    // Most pairs from the same grid cells are too far apart along at least one axis.
    if any(abs(delta + 0.5 * sweep) > vec3(limit) + 0.5 * abs(sweep)) { return NO_CONTACT; }
    let time = contact_time(delta, sweep, radii);
    if time <= 1.0 { return u32(time * RANK_MAX) << INDEX_BITS; }

    let closest = closest_approach(delta, sweep);
    if closest < 0.0 || closest >= 1.0 { return NO_CONTACT; }
    let miss = delta + sweep * closest;
    let miss_squared = dot(miss, miss);
    if miss_squared >= limit * limit { return NO_CONTACT; }
    // A real contact always wins. Among flybys, prefer the closest relative to body size.
    let rank = u32(miss_squared / (limit * limit) * (RANK_MAX - 1.0));
    return FLYBY_BIT | (rank << INDEX_BITS);
}

@compute @workgroup_size(128)
fn find_contacts(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if index >= p.capacity { return; }
    let path = paths[index];
    if path.start_mass.w <= 0.0 || path.velocity_radius.w == 0.0 { return; }
    let own_tier = links[index].tier_and_next >> INDEX_BITS;
    let middle = midpoint(path);
    let half = sweep_half_size(path);
    var tiers = atomicLoad(&counters.tiers) & (0xffffffffu << own_tier);
    var best = NO_CONTACT;
    while tiers != 0u {
        let tier = firstTrailingBit(tiers);
        tiers &= tiers - 1u;
        let width = cell_width(tier);
        // Each potential partner's sweep fits inside one cell's width.
        let reach = half + 0.5 * width;
        let lo = grid_cell(middle - reach, width);
        let hi = grid_cell(middle + reach, width);
        for (var z = lo.z; z <= hi.z; z++) {
            for (var y = lo.y; y <= hi.y; y++) {
                for (var x = lo.x; x <= hi.x; x++) {
                    let cell = vec3(x, y, z);
                    var entry = atomicLoad(&buckets[hash_cell(cell, tier)]);
                    while entry != 0u {
                        let other = entry - 1u;
                        let link = links[other];
                        entry = link.tier_and_next & INDEX_MASK;
                        if (link.tier_and_next >> INDEX_BITS) != tier || any(link.cell != cell) { continue; }
                        // The smaller sweep tests unequal tiers. In a shared tier
                        // the lower slot index tests the pair.
                        if tier == own_tier && other <= index { continue; }
                        let rank = interaction_rank(path, paths[other]);
                        if rank != NO_CONTACT {
                            best = min(best, rank | other);
                            atomicMin(&choices[other], rank | index);
                        }
                    }
                }
            }
        }
    }
    if best != NO_CONTACT {
        atomicMin(&choices[index], best);
    }
}

fn member_radius(mass: f32, hole: bool) -> f32 {
    if hole {
        return -p.capture_radius_at_collapse * (mass / p.collapse_mass);
    }
    return p.reference_radius * pow(mass / p.reference_mass, 1.0 / 3.0);
}

fn remnant(position: vec3<f32>, velocity: vec3<f32>, mass: f32, style: vec4<f32>, spin: vec3<f32>, hole: bool) -> Body {
    let is_hole = hole || mass >= p.collapse_mass;
    return Body(
        vec4(position, mass),
        vec4(velocity, member_radius(mass, is_hole)),
        select(style, vec4(0.0), is_hole),
        vec4(spin, 0.0),
    );
}

fn flash(position: vec3<f32>) {
    let slot = atomicAdd(&counters.flash_count, 1u);
    if slot < p.flashes_per_step {
        let page = counters.step_index % p.flash_pages;
        let offset = p.probe_count + page * p.flashes_per_step;
        lights[offset + slot] = vec4(position, 1.0);
    }
}

fn contact_normal(delta: vec3<f32>, relative: vec3<f32>) -> vec3<f32> {
    if dot(delta, delta) > 1e-20 { return normalize(delta); }
    if dot(relative, relative) > 1e-20 { return -normalize(relative); }
    return vec3(1.0, 0.0, 0.0);
}

fn split_three(first: u32, second: u32, third: u32, masses: vec3<f32>, impact: Impact) {
    let style_a = bodies[first].appearance;
    let style_b = bodies[second].appearance;
    let mass = masses.x + masses.y + masses.z;
    let radii = abs(vec3(member_radius(masses.x, masses.x >= p.collapse_mass),
        member_radius(masses.y, masses.y >= p.collapse_mass), member_radius(masses.z, masses.z >= p.collapse_mass)));
    let spacing = 1.45 * max(radii.x, max(radii.y, radii.z));
    let normal = impact.normal;
    let sideways = impact.relative - normal * dot(impact.relative, normal);
    let axis = select(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), abs(normal.x) > 0.75);
    var tangent = normalize(cross(normal, axis));
    if dot(sideways, sideways) > 1e-20 { tangent = normalize(sideways); }

    // Expand and rotate a triangle around the center of mass. The rotation
    // and expansion velocities are perpendicular, so their budgets add.
    let offsets = array<vec3<f32>, 3>(-normal, normal, tangent);
    let offset_center = (masses.x * offsets[0] + masses.y * offsets[1] + masses.z * offsets[2]) / mass;
    let a = spacing * (offsets[0] - offset_center);
    let b = spacing * (offsets[1] - offset_center);
    let c = spacing * (offsets[2] - offset_center);
    let inertia = masses.x * dot(a, a) + masses.y * dot(b, b) + masses.z * dot(c, c);
    let expansion = sqrt(0.60 * impact.orbital_energy_twice / inertia);
    let omega = rotational_velocity(array<vec3<f32>, 3>(a, b, c), masses, impact.angular, 0.40 * impact.orbital_energy_twice);
    let turn_a = cross(omega, a);
    let turn_b = cross(omega, b);
    let turn_c = cross(omega, c);
    let orbital = masses.x * cross(a, turn_a) + masses.y * cross(b, turn_b) + masses.z * cross(c, turn_c);
    let spin = impact.angular - orbital;
    let moments = vec3(moment_of_inertia(masses.x, radii.x),
        moment_of_inertia(masses.y, radii.y), moment_of_inertia(masses.z, radii.z));
    let weights = moments / (moments.x + moments.y + moments.z);
    let spin_a = spin * weights.x;
    let spin_b = spin * weights.y;
    let va = impact.velocity + a * expansion + turn_a;
    let vb = impact.velocity + b * expansion + turn_b;
    let vc = impact.velocity + c * expansion + turn_c;
    bodies[first] = remnant(impact.center + a + va * impact.remainder, va, masses.x, style_a, spin_a, false);
    bodies[second] = remnant(impact.center + b + vb * impact.remainder, vb, masses.y, style_b, spin_b, false);
    bodies[third] = remnant(impact.center + c + vc * impact.remainder, vc, masses.z,
        mix(style_a, style_b, 0.5), spin - spin_a - spin_b, false);
}

fn exchange(first: u32, second: u32, impact: Impact, escape_speed: f32, directness: f32) {
    let a_donates = impact.masses.x <= impact.masses.y;
    let donor = min(impact.masses.x, impact.masses.y);
    let transfer = max(0.0, min(donor - p.minimum_mass, donor * mix(0.04, 0.18, directness)));
    let first_mass = impact.masses.x + select(transfer, -transfer, a_donates);
    let total = impact.masses.x + impact.masses.y;
    let second_mass = total - first_mass;
    let fraction = first_mass / total;
    let reduced_mass = second_mass * fraction;
    let normal = impact.normal;
    let relative = impact.relative;
    let normal_speed = dot(relative, normal);
    let tangent = relative - normal * normal_speed;
    let max_speed_squared = impact.orbital_energy_twice / reduced_mass;
    let rebound = min(max(-normal_speed * 0.55, 0.08 * escape_speed), sqrt(max_speed_squared));
    let slide = tangent - 0.15 * surface_slip(impact.spins, impact.radii, normal, relative);
    let slide_squared = dot(slide, slide);
    let slide_budget = max(0.0, max_speed_squared - rebound * rebound);
    let outgoing = normal * rebound + slide * sqrt(min(1.0, slide_budget / max(slide_squared, 1e-20)));
    let va = impact.velocity - outgoing * (1.0 - fraction);
    let vb = impact.velocity + outgoing * fraction;
    let radius_a = abs(member_radius(first_mass, first_mass >= p.collapse_mass));
    let radius_b = abs(member_radius(second_mass, second_mass >= p.collapse_mass));
    let gap = normal * (1.02 * (radius_a + radius_b));
    let spin = impact.angular - reduced_mass * cross(gap, outgoing);
    let carried = select(impact.spins.second, -impact.spins.first, a_donates) * (transfer / donor);
    let inertia_a = moment_of_inertia(first_mass, radius_a);
    let inertia_b = moment_of_inertia(second_mass, radius_b);
    let correction = spin - impact.spins.first - impact.spins.second;
    let spin_a = impact.spins.first + carried + correction * (inertia_a / (inertia_a + inertia_b));
    bodies[first] = remnant(impact.center - gap * (1.0 - fraction) + va * impact.remainder, va,
        first_mass, bodies[first].appearance, spin_a, false);
    bodies[second] = remnant(impact.center + gap * fraction + vb * impact.remainder, vb,
        second_mass, bodies[second].appearance, spin - spin_a, false);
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

fn take_vacant_slot() -> u32 {
    let slot = atomicAdd(&counters.allocated, 1u);
    if slot >= atomicLoad(&counters.free_count) { return NO_CONTACT; }
    return vacant[slot];
}

fn clear_body(index: u32) {
    bodies[index] = Body(vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0));
}

fn merge(first: u32, second: u32, survivor: Body) -> u32 {
    bodies[first] = survivor;
    clear_body(second);
    return NO_CONTACT;
}

fn resolve_pair(first: u32, second: u32, a: Motion, b: Motion) -> u32 {
    let time = candidate_time(a, b) * p.dt;
    let remainder = max(0.0, p.dt - time);
    let masses = vec2(a.start_mass.w, b.start_mass.w);
    let total = masses.x + masses.y;
    let fraction_b = masses.y / total;
    let velocity = mix(a.velocity_radius.xyz, b.velocity_radius.xyz, fraction_b);
    let center = mix(a.start_mass.xyz, b.start_mass.xyz, fraction_b) + velocity * time;
    let relative = b.velocity_radius.xyz - a.velocity_radius.xyz;
    let separation = b.start_mass.xyz - a.start_mass.xyz + relative * time;
    let reduced_mass = masses.x * fraction_b;
    // Measure orbital angular momentum in the pair's center of mass frame.
    let spin_a = bodies[first].spin.xyz;
    let spin_b = bodies[second].spin.xyz;
    let angular = spin_a + spin_b + reduced_mass * cross(separation, relative);

    let final_center = center + velocity * remainder;
    if min(a.velocity_radius.w, b.velocity_radius.w) < 0.0 {
        return merge(first, second, remnant(final_center, velocity, total, vec4(0.0), angular, true));
    }

    flash(center);
    let speed_squared = dot(relative, relative);
    let radii = vec2(a.velocity_radius.w, b.velocity_radius.w);
    let escape_squared = 2.0 * total / (radii.x + radii.y);
    if speed_squared <= escape_squared {
        let style = mix(bodies[first].appearance, bodies[second].appearance, fraction_b);
        return merge(first, second, remnant(final_center, velocity, total, style, angular, false));
    }
    let normal = contact_normal(separation, relative);
    let spins = PairSpin(spin_a, spin_b, vec2(moment_of_inertia(masses.x, radii.x), moment_of_inertia(masses.y, radii.y)));
    let impact = Impact(center, velocity, normal, relative, angular, spins, masses, radii, reduced_mass * speed_squared, remainder);
    let directness = clamp(-dot(relative, normal) * inverseSqrt(speed_squared), 0.0, 1.0);
    if directness >= 0.65 && third_star_roll(first, second) < THIRD_STAR_CHANCE {
        let third_mass = min(0.28 * total, 2.0 * (min(masses.x, masses.y) - p.minimum_mass));
        if third_mass >= p.minimum_mass {
            let third = take_vacant_slot();
            if third != NO_CONTACT {
                let first_mass = masses.x - 0.5 * third_mass;
                let products = vec3(first_mass, total - first_mass - third_mass, third_mass);
                split_three(first, second, third, products, impact);
                return third;
            }
        }
    }
    exchange(first, second, impact, sqrt(escape_squared), directness);
    return NO_CONTACT;
}

fn population(radius: f32) -> vec2<u32> {
    return vec2(u32(radius > 0.0), u32(radius < 0.0));
}

fn resolve_and_count(first: u32, second: u32, a: Motion, b: Motion) {
    let before = population(a.velocity_radius.w) + population(b.velocity_radius.w);
    let third = resolve_pair(first, second, a, b);
    var after = population(bodies[first].velocity_radius.w) + population(bodies[second].velocity_radius.w);
    if third != NO_CONTACT { after += population(bodies[third].velocity_radius.w); }
    // Unsigned subtraction and atomic addition wrap, so this also applies losses.
    let change = after - before;
    if change.x != 0u { atomicAdd(&counters.stars, change.x); }
    if change.y != 0u { atomicAdd(&counters.black_holes, change.y); }
    atomicAdd(&counters.resolved, 1u);
}

fn drift_body(index: u32, path: Motion, velocity: vec3<f32>, time: f32) {
    let position = path.start_mass.xyz + path.velocity_radius.xyz * time + velocity * (p.dt - time);
    bodies[index].position_mass = vec4(position, path.start_mass.w);
    bodies[index].velocity_radius = vec4(velocity, path.velocity_radius.w);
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
    let impulse = -coupling * surface_slip(spins, arms, normal, relative);
    let torque = cross(normal, impulse);
    bodies[first].spin = vec4(spins.first - arms.x * torque, 0.0);
    bodies[second].spin = vec4(spins.second - arms.y * torque, 0.0);
    drift_body(first, a, a.velocity_radius.xyz - impulse * inverse_masses.x, time);
    drift_body(second, b, b.velocity_radius.xyz + impulse * inverse_masses.y, time);
}

@compute @workgroup_size(128)
fn resolve_contacts(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if index >= p.capacity { return; }
    let path = paths[index];
    if path.start_mass.w <= 0.0 {
        if path.start_mass.w < 0.0 {
            clear_body(index);
            atomicSub(&counters.stars, 1u);
        }
        return;
    }

    let choice = atomicLoad(&choices[index]);
    if choice != NO_CONTACT {
        let other = choice & INDEX_MASK;
        let other_choice = atomicLoad(&choices[other]);
        // The pair can be changed only by its lower-index member, and only
        // when both participants chose this same contact from the snapshot.
        if other_choice != NO_CONTACT && (other_choice & INDEX_MASK) == index {
            if index < other {
                if (choice & FLYBY_BIT) != 0u {
                    resolve_flyby(index, other, path, paths[other]);
                } else {
                    resolve_and_count(index, other, path, paths[other]);
                }
            }
            return;
        }
    }
    drift_body(index, path, path.velocity_radius.xyz, 0.0);
    if path.velocity_radius.w < 0.0 {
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
        for (var z = lo.z; z <= hi.z; z++) {
            for (var y = lo.y; y <= hi.y; y++) {
                for (var x = lo.x; x <= hi.x; x++) {
                    let cell = vec3(x, y, z);
                    var entry = atomicLoad(&buckets[hash_cell(cell, tier)]);
                    while entry != 0u {
                        let other = entry - 1u;
                        let link = links[other];
                        entry = link.tier_and_next & INDEX_MASK;
                        if other == probe_index || (link.tier_and_next >> INDEX_BITS) != tier || any(link.cell != cell) { continue; }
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
    let probe_slot = index < p.probe_count;
    let duration = select(IMPACT_TIME, SPARK_TIME, probe_slot);
    let life = max(0.0, light.w - p.dt / duration);
    lights[index] = vec4(light.xyz, life);
    if life > 0.0 || !probe_slot { return; }

    let probe_index = index * p.spark_stride;
    let probe = paths[probe_index];
    if probe.start_mass.w <= 0.0 || probe.velocity_radius.w <= 0.0 { return; }
    // Skip exceptionally long sweeps for this cosmetic effect.
    if length(probe.velocity_radius.xyz) * p.dt > 4.0 * NEAR_RADIUS { return; }
    lights[index] = near_miss(probe, probe_index);
}
