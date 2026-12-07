// Shift the gas grid so parcels also meet across previous cell boundaries.
const GAS_CELL_WIDTH = 0.08;
const GAS_NEIGHBOR_SAMPLES = 12u;
const GAS_DENSITY_SCALE = 0.85;
const GAS_IGNITION_DENSITY = 0.70;
const GAS_STAR_EFFICIENCY = 0.16;
const GAS_DAMPING_RATE = 30.0;
const PRESSURE_SUPPORT_SCALE = 0.12;
const STELLAR_ENVIRONMENT_BIT = 1u << INDEX_BITS;
const GAS_BINDING_SCALE = GAS_DENSITY_SCALE * GAS_CELL_WIDTH * GAS_CELL_WIDTH;

fn gas_grid_offset() -> vec3<f32> {
    let seed = counters.step_index * 0x9e3779b9u;
    return vec3(random_unit(seed), random_unit(seed ^ 0x85ebca6bu),
        random_unit(seed ^ 0xc2b2ae35u)) * GAS_CELL_WIDTH;
}

fn pressure_path(i: u32) -> bool {
    return paths[i].start_mass.w > 0.0 && paths[i].velocity_radius.w > 0.0 &&
        (bodies[i].kind == HYDROGEN_CLOUD || bodies[i].kind == BURNING);
}

@compute @workgroup_size(128)
fn bin_gas(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let id = slot_index(invocation, groups);
    let i = id;
    if i >= p.capacity || !pressure_path(i) { return; }
    let cell = grid_cell(paths[i].start_mass.xyz + gas_grid_offset(), GAS_CELL_WIDTH);
    atomicAdd(&grid.buckets[bucket_index(cell, 0u)].start, 1u);
}

@compute @workgroup_size(128)
fn scatter_gas(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let id = slot_index(invocation, groups);
    let i = id;
    if i >= p.capacity || !pressure_path(i) { return; }
    let cell = grid_cell(paths[i].start_mass.xyz + gas_grid_offset(), GAS_CELL_WIDTH);
    let bucket = bucket_index(cell, 0u);
    let entry = atomicSub(&grid.buckets[bucket].start, 1u) - 1u;
    entries[entry] = GridEntry(cell, i | select(0u, STELLAR_ENVIRONMENT_BIT, bodies[i].kind == BURNING));
}

struct GasNeighborhood {
    collapse_rate: f32,
    pressure: f32,
    compressing: bool,
}

fn gas_neighborhood(cell: vec3<i32>, first: u32, count: u32, seed: u32, i: u32) -> GasNeighborhood {
    let sample_count = min(count, GAS_NEIGHBOR_SAMPLES);
    let offset = u32(random_unit(seed ^ 0x27d4eb2fu) * f32(count));
    let center = (vec3<f32>(cell) + 0.5) * GAS_CELL_WIDTH - gas_grid_offset();
    let bulk = paths[entries[first + offset % count].tier_and_slot & INDEX_MASK].velocity_radius.xyz;
    var mass = 0.0;
    var position_sum = vec3(0.0);
    var velocity_sum = vec3(0.0);
    var speed_sq_sum = 0.0;
    var convergence_sum = 0.0;
    var neighbors = 0u;
    var sampled_self = 0u;
    for (var sample = 0u; sample < sample_count; sample++) {
        let entry = entries[first + (offset + sample * count / sample_count) % count];
        if any(entry.cell != cell) { continue; }
        let neighbor = entry.tier_and_slot & INDEX_MASK;
        let path = paths[neighbor];
        let position = (path.start_mass.xyz - center) / GAS_CELL_WIDTH;
        let velocity = path.velocity_radius.xyz - bulk;
        let m = path.start_mass.w;
        mass += m;
        position_sum += m * position;
        velocity_sum += m * velocity;
        speed_sq_sum += m * dot(velocity, velocity);
        convergence_sum += m * dot(position, velocity);
        neighbors++;
        sampled_self += u32(neighbor == i);
    }
    if neighbors == 0u { return GasNeighborhood(0.0, 0.0, false); }
    let mean_velocity = velocity_sum / mass;
    let dispersion_squared = max(0.0, speed_sq_sum / mass - dot(mean_velocity, mean_velocity));
    let convergence = convergence_sum / mass - dot(position_sum / mass, mean_velocity);
    let compressing = neighbors >= 2u && convergence < -0.0003;
    if neighbors <= sampled_self { return GasNeighborhood(0.0, 0.0, compressing); }
    let own_mass = paths[i].start_mass.w;
    let sampled_neighbor_mass = max(0.0, mass - f32(sampled_self) * own_mass);
    let neighbor_mass = sampled_neighbor_mass * f32(count - 1u) / f32(sample_count - sampled_self);
    let volume = GAS_CELL_WIDTH * GAS_CELL_WIDTH * GAS_CELL_WIDTH;
    let density = (neighbor_mass + own_mass) / volume;
    let surrounding_density = neighbor_mass / (volume * GAS_DENSITY_SCALE);
    // Estimate the inward gravitational load below the softened gravity resolution
    // and the ram pressure of converging neighbors in the same units.
    let inward_speed = max(0.0, -convergence);
    let pressure = select(0.0, min(64.0, surrounding_density *
        (surrounding_density + inward_speed * inward_speed / GAS_BINDING_SCALE)), neighbors - sampled_self >= 2u);
    let confinement = pressure_support(pressure);
    let bound = dispersion_squared < (neighbor_mass + own_mass) / GAS_CELL_WIDTH;
    let rate = select(0.0, GAS_STAR_EFFICIENCY * sqrt(density) * (1.0 + 7.0 * confinement),
        bound && density >= mix(GAS_IGNITION_DENSITY, 0.08, confinement));
    return GasNeighborhood(rate, pressure, compressing);
}

fn environment(i: u32) -> vec2<f32> {
    if p.gas_settling == 0u { return vec2(0.0); }
    return unpack2x16float(choices[i].gas_environment);
}

fn pressure_support(pressure: f32) -> f32 {
    return pressure / (pressure + PRESSURE_SUPPORT_SCALE);
}

fn pressure_mass_limit(pressure: f32) -> f32 {
    return p.stellar_mass_limit * (1.0 + 7.0 * pressure_support(pressure));
}

fn pressure_heat_allowance(pressure: f32) -> f32 {
    return 0.5 * GAS_BINDING_SCALE * pressure;
}

fn dissipated_velocity(path: Motion, other: Motion) -> vec4<f32> {
    let separation = other.start_mass.xyz - path.start_mass.xyz;
    let distance_squared = dot(separation, separation);
    if distance_squared <= 1e-14 || distance_squared >= GAS_CELL_WIDTH * GAS_CELL_WIDTH {
        return vec4(path.velocity_radius.xyz, 0.0);
    }
    let normal = separation * inverseSqrt(distance_squared);
    let relative = other.velocity_radius.xyz - path.velocity_radius.xyz;
    let closing = max(0.0, -dot(relative, normal));
    let falloff = 1.0 - distance_squared / (GAS_CELL_WIDTH * GAS_CELL_WIDTH);
    let damping = (1.0 - exp(-GAS_DAMPING_RATE * p.dt)) * falloff;
    let mass_fraction = other.start_mass.w / (path.start_mass.w + other.start_mass.w);
    // Both partners evaluate a central impulse from the immutable paths.
    let own_fraction = path.start_mass.w / (path.start_mass.w + other.start_mass.w);
    let heat = 0.5 * own_fraction * mass_fraction * damping * (2.0 - damping) * closing * closing;
    return vec4(path.velocity_radius.xyz - damping * mass_fraction * closing * normal, heat);
}

@compute @workgroup_size(128)
fn sample_gas(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let id = slot_index(invocation, groups);
    if id >= atomicLoad(&counters.colliders) { return; }
    let entry = entries[id];
    let i = entry.tier_and_slot & INDEX_MASK;
    let bucket = bucket_index(entry.cell, 0u);
    let first = atomicLoad(&grid.buckets[bucket].start);
    let count = grid.buckets[bucket].end - first;
    let seed = bucket ^ (counters.step_index * 0x9e3779b9u);
    let neighborhood = gas_neighborhood(entry.cell, first, count, seed, i);
    choices[i].gas_environment = pack2x16float(vec2(neighborhood.collapse_rate, neighborhood.pressure));
    if (entry.tier_and_slot & STELLAR_ENVIRONMENT_BIT) != 0u { return; }

    let path = paths[i];
    var result = vec4(path.velocity_radius.xyz, 0.0);
    if neighborhood.compressing {
        // A cyclic shift varies the adjacent pairs and which odd slot is skipped.
        let offset = u32(random_unit(seed) * f32(count)) % count;
        let order = (id - first + offset) % count;
        let partner = order ^ 1u;
        if partner < count {
            let other = entries[first + (partner + count - offset) % count];
            if all(other.cell == entry.cell) && (other.tier_and_slot & STELLAR_ENVIRONMENT_BIT) == 0u {
                // Both members use the same central impulse, which damps only closing motion.
                result = dissipated_velocity(path, paths[other.tier_and_slot]);
            }
        }
    }
    bodies[i].velocity_radius = vec4(result.xyz, path.velocity_radius.w);
    if result.w > 0.0 {
        bodies[i].burst_pending = pack_thermal(thermal_state(bodies[i]) + vec2(result.w, 1.0));
    }
}

@compute @workgroup_size(128)
fn apply_gas(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let id = slot_index(invocation, groups);
    if id >= atomicLoad(&counters.colliders) { return; }
    let entry = entries[id].tier_and_slot;
    if (entry & STELLAR_ENVIRONMENT_BIT) != 0u { return; }
    let i = entry;
    paths[i].velocity_radius = bodies[i].velocity_radius;
}

@compute @workgroup_size(1)
fn reset_grid_count() {
    atomicStore(&counters.colliders, 0u);
}
