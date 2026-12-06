// Shift the gas grid so parcels also meet across previous cell boundaries.
const GAS_CELL_WIDTH = 0.08;
const GAS_NEIGHBOR_SAMPLES = 12u;
const GAS_STAR_DENSITY = 0.85;
const GAS_STAR_EFFICIENCY = 0.16;
const GAS_DAMPING_RATE = 30.0;

fn gas_grid_offset() -> vec3<f32> {
    let seed = counters.step_index * 0x9e3779b9u;
    return vec3(random_unit(seed), random_unit(seed ^ 0x85ebca6bu),
        random_unit(seed ^ 0xc2b2ae35u)) * GAS_CELL_WIDTH;
}

fn gas_path(i: u32) -> bool {
    return paths[i].start_mass.w > 0.0 && bodies[i].kind == HYDROGEN_CLOUD;
}

@compute @workgroup_size(128)
fn bin_gas(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let id = slot_index(invocation, groups);
    let i = id;
    if i >= p.capacity || !gas_path(i) { return; }
    let cell = grid_cell(paths[i].start_mass.xyz + gas_grid_offset(), GAS_CELL_WIDTH);
    atomicAdd(&grid.buckets[bucket_index(cell, 0u)].start, 1u);
}

@compute @workgroup_size(128)
fn scatter_gas(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let id = slot_index(invocation, groups);
    let i = id;
    if i >= p.capacity || !gas_path(i) { return; }
    let cell = grid_cell(paths[i].start_mass.xyz + gas_grid_offset(), GAS_CELL_WIDTH);
    let bucket = bucket_index(cell, 0u);
    let entry = atomicSub(&grid.buckets[bucket].start, 1u) - 1u;
    entries[entry] = GridEntry(cell, i);
}

struct GasNeighborhood {
    collapse_rate: f32,
    compressing: bool,
}

fn gas_neighborhood(cell: vec3<i32>, first: u32, count: u32, seed: u32) -> GasNeighborhood {
    let sample_count = min(count, GAS_NEIGHBOR_SAMPLES);
    let offset = u32(random_unit(seed ^ 0x27d4eb2fu) * f32(count));
    let center = (vec3<f32>(cell) + 0.5) * GAS_CELL_WIDTH - gas_grid_offset();
    var mass = 0.0;
    var position_sum = vec3(0.0);
    var velocity_sum = vec3(0.0);
    var speed_sq_sum = 0.0;
    var convergence_sum = 0.0;
    var neighbors = 0u;
    for (var sample = 0u; sample < sample_count; sample++) {
        let entry = entries[first + (offset + sample * count / sample_count) % count];
        if any(entry.cell != cell) { continue; }
        let path = paths[entry.tier_and_slot];
        let position = (path.start_mass.xyz - center) / GAS_CELL_WIDTH;
        let velocity = path.velocity_radius.xyz;
        let m = path.start_mass.w;
        mass += m;
        position_sum += m * position;
        velocity_sum += m * velocity;
        speed_sq_sum += m * dot(velocity, velocity);
        convergence_sum += m * dot(position, velocity);
        neighbors++;
    }
    if neighbors < 2u { return GasNeighborhood(0.0, false); }
    let mean_velocity = velocity_sum / mass;
    let dispersion_squared = max(0.0, speed_sq_sum / mass - dot(mean_velocity, mean_velocity));
    let convergence = convergence_sum / mass - dot(position_sum / mass, mean_velocity);
    let local_mass = mass * f32(count) / f32(sample_count);
    let density = local_mass / (GAS_CELL_WIDTH * GAS_CELL_WIDTH * GAS_CELL_WIDTH);
    // Approximate binding below the softened gravity resolution.
    let bound = dispersion_squared < local_mass / GAS_CELL_WIDTH;
    let rate = select(0.0, GAS_STAR_EFFICIENCY * sqrt(density), bound && density >= GAS_STAR_DENSITY);
    return GasNeighborhood(rate, convergence < -0.0003);
}

fn dissipated_velocity(path: Motion, other: Motion) -> vec3<f32> {
    let separation = other.start_mass.xyz - path.start_mass.xyz;
    let distance_squared = dot(separation, separation);
    if distance_squared <= 1e-14 || distance_squared >= GAS_CELL_WIDTH * GAS_CELL_WIDTH {
        return path.velocity_radius.xyz;
    }
    let normal = separation * inverseSqrt(distance_squared);
    let relative = other.velocity_radius.xyz - path.velocity_radius.xyz;
    let closing = max(0.0, -dot(relative, normal));
    let falloff = 1.0 - distance_squared / (GAS_CELL_WIDTH * GAS_CELL_WIDTH);
    let damping = (1.0 - exp(-GAS_DAMPING_RATE * p.dt)) * falloff;
    let mass_fraction = other.start_mass.w / (path.start_mass.w + other.start_mass.w);
    // Both partners evaluate a central impulse from the immutable paths.
    return path.velocity_radius.xyz - damping * mass_fraction * closing * normal;
}

@compute @workgroup_size(128)
fn sample_gas(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let id = slot_index(invocation, groups);
    if id >= atomicLoad(&counters.colliders) { return; }
    let entry = entries[id];
    let i = entry.tier_and_slot;
    let bucket = bucket_index(entry.cell, 0u);
    let first = atomicLoad(&grid.buckets[bucket].start);
    let count = grid.buckets[bucket].end - first;
    let seed = bucket ^ (counters.step_index * 0x9e3779b9u);
    let neighborhood = gas_neighborhood(entry.cell, first, count, seed);
    choices[i].collapse_rate = neighborhood.collapse_rate;

    let path = paths[i];
    var velocity = path.velocity_radius.xyz;
    if neighborhood.compressing {
        // A cyclic shift varies the adjacent pairs and which odd slot is skipped.
        let offset = u32(random_unit(seed) * f32(count)) % count;
        let order = (id - first + offset) % count;
        let partner = order ^ 1u;
        if partner < count {
            let other = entries[first + (partner + count - offset) % count];
            if all(other.cell == entry.cell) {
                velocity = dissipated_velocity(path, paths[other.tier_and_slot]);
            }
        }
    }
    bodies[i].velocity_radius = vec4(velocity, path.velocity_radius.w);
}

@compute @workgroup_size(128)
fn apply_gas(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let id = slot_index(invocation, groups);
    if id >= atomicLoad(&counters.colliders) { return; }
    let i = entries[id].tier_and_slot;
    paths[i].velocity_radius = bodies[i].velocity_radius;
}

@compute @workgroup_size(1)
fn reset_grid_count() {
    atomicStore(&counters.colliders, 0u);
}
