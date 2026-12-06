// Stable stream compaction. A block covers four consecutive bodies per lane.
// Range counts and prefixes reuse the spatial build scratch after evolution.
const COMPACT_BLOCK = 256u;
// Slot indices fit below this bit (even a 4 GiB binding holds fewer than
// 2^31 ClosedBody records). Mark blocks that can copy without a local scan.
const DENSE_BLOCK = 0x80000000u;

fn output_count() -> u32 {
    return params.count + atomicLoad(&counters.added);
}

fn live(body: ClosedBody) -> bool {
    return body.material.x > 0.0;
}

fn valid(body: ClosedBody) -> bool {
    return all(abs(body.at) <= vec4(HUGE)) && all(abs(body.velocity) <= vec4(HUGE))
        && all(abs(body.spin) <= vec4(HUGE)) && all(abs(body.material) <= vec4(HUGE))
        && all(abs(vec3(body.state.activity, body.state.kind, body.state.burst_pending)) <= vec3(HUGE));
}

var<workgroup> ranks: array<u32, 64>;
var<workgroup> moments: array<vec4<f32>, 64>;
var<workgroup> masses: array<f32, 64>;
var<workgroup> populations: array<vec4<u32>, 64>;
var<workgroup> debris: array<u32, 64>;

fn moment_address(block: u32) -> u32 {
    let span = COMPACT_BLOCK * PREFIX_TILE;
    let max_tiles = (params.nodes.z + span - 1u) / span;
    return params.nodes.z + max_tiles + 5u * block;
}

fn store_moment(block: u32, moment: vec4<f32>, mass: f32) {
    let address = moment_address(block);
    for (var axis = 0u; axis < 4u; axis++) {
        atomicStore(&scratch[address + axis], bitcast<u32>(moment[axis]));
    }
    atomicStore(&scratch[address + 4u], bitcast<u32>(mass));
}

fn load_moment(block: u32) -> vec4<f32> {
    let address = moment_address(block);
    return bitcast<vec4<f32>>(vec4(atomicLoad(&scratch[address]), atomicLoad(&scratch[address + 1u]),
        atomicLoad(&scratch[address + 2u]), atomicLoad(&scratch[address + 3u])));
}

fn load_mass(block: u32) -> f32 {
    return bitcast<f32>(atomicLoad(&scratch[moment_address(block) + 4u]));
}

@compute @workgroup_size(64)
fn count_live(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) lane: u32) {
    let block = group_index(group, groups);
    let first = block * COMPACT_BLOCK;
    let end = output_count();
    let start = first + lane * 4u;
    var count = 0u;
    var moment = vec4(0.0);
    var mass = 0.0;
    let display = params.profiles.w != 0u;
    var population = vec4(0u);
    var particles = 0u;
    for (var i = start; i < min(start + 4u, end); i++) {
        let body = output[i];
        if live(body) {
            count++;
            if !valid(body) { atomicStore(&counters.invalid, 1u); }
            if display {
                moment += body.at * body.material.x;
                mass += body.material.x;
                if body.material.y > 0.0 {
                    population[u32(body.state.kind)] += 1u;
                    if body.state.kind == STAR && body.state.activity < 0.0 { particles++; }
                }
            }
        } else if body.material.x != 0.0 {
            atomicStore(&counters.invalid, 1u);
        }
    }
    ranks[lane] = count;
    if display {
        moments[lane] = moment;
        masses[lane] = mass;
        populations[lane] = population;
        debris[lane] = particles;
    }
    for (var width = 32u; width > 0u; width >>= 1u) {
        workgroupBarrier();
        if lane < width {
            ranks[lane] += ranks[lane + width];
            if display {
                moments[lane] += moments[lane + width];
                masses[lane] += masses[lane + width];
                populations[lane] += populations[lane + width];
                debris[lane] += debris[lane + width];
            }
        }
    }
    if lane == 0u {
        atomicStore(&scratch[block], ranks[0]);
        if display {
            store_moment(block, moments[0], masses[0]);
            let kinds = populations[0];
            if kinds.x != 0u { atomicAdd(&counters.star_count, kinds.x); }
            if kinds.y != 0u { atomicAdd(&counters.hole_count, kinds.y); }
            if kinds.z != 0u { atomicAdd(&counters.neutron_count, kinds.z); }
            if kinds.w != 0u { atomicAdd(&counters.gas_count, kinds.w); }
            if debris[0] != 0u { atomicAdd(&counters.particle_count, debris[0]); }
        }
    }
}

@compute @workgroup_size(64)
fn compact_prefix(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = slot(id, groups);
    let end = output_count();
    let blocks = (end + COMPACT_BLOCK - 1u) / COMPACT_BLOCK;
    let first = i * PREFIX_TILE;
    if first >= blocks { return; }
    var prefix = 0u;
    var moment = vec4(0.0);
    var mass = 0.0;
    let display = params.profiles.w != 0u;
    for (var block = first; block < min(first + PREFIX_TILE, blocks); block++) {
        let count = atomicLoad(&scratch[block]);
        let block_len = min(COMPACT_BLOCK, end - block * COMPACT_BLOCK);
        atomicStore(&scratch[block], prefix | select(0u, DENSE_BLOCK, count == block_len));
        prefix += count;
        if display {
            moment += load_moment(block);
            mass += load_mass(block);
        }
    }
    atomicStore(&scratch[params.nodes.z + i], prefix);
    if display { store_moment(first, moment, mass); }
}

@compute @workgroup_size(1)
fn compact_offsets() {
    let span = COMPACT_BLOCK * PREFIX_TILE;
    let tiles = (output_count() + span - 1u) / span;
    var prefix = 0u;
    var moment = vec4(0.0);
    var mass = 0.0;
    let display = params.profiles.w != 0u;
    for (var i = 0u; i < tiles; i++) {
        let address = params.nodes.z + i;
        let count = atomicLoad(&scratch[address]);
        atomicStore(&scratch[address], prefix);
        prefix += count;
        if display {
            moment += load_moment(i * PREFIX_TILE);
            mass += load_mass(i * PREFIX_TILE);
        }
    }
    atomicStore(&counters.live_count, prefix);
    if display && length(moment) > 0.25 * mass {
        counters.focus = normalize(moment);
    }
}

var<workgroup> write_range: vec2<u32>;

@compute @workgroup_size(64)
fn write_live(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) lane: u32) {
    let block = group_index(group, groups);
    let first = block * COMPACT_BLOCK;
    if lane == 0u {
        let end = output_count();
        var prefix = 0u;
        if first < end {
            let tile_start = atomicLoad(&scratch[params.nodes.z + block / PREFIX_TILE]);
            prefix = atomicLoad(&scratch[block]) + tile_start;
        }
        write_range = vec2(end, prefix);
    }
    let range = workgroupUniformLoad(&write_range);
    let end = range.x;
    if first >= end { return; }
    let destination_start = range.y & ~DENSE_BLOCK;
    let start = first + lane * 4u;
    let stop = min(start + 4u, end);
    if (range.y & DENSE_BLOCK) != 0u {
        for (var i = start; i < stop; i++) {
            bodies[destination_start + i - first] = output[i];
        }
        return;
    }
    var count = 0u;
    var mask = 0u;
    for (var i = start; i < stop; i++) {
        if live(output[i]) {
            count++;
            mask |= 1u << (i - start);
        }
    }
    ranks[lane] = count;
    workgroupBarrier();
    for (var span = 1u; span < 64u; span <<= 1u) {
        let previous = ranks[max(lane, span) - span];
        workgroupBarrier();
        if lane >= span { ranks[lane] += previous; }
        workgroupBarrier();
    }
    var destination = destination_start + ranks[lane] - count;
    for (var i = 0u; i < 4u; i++) {
        if (mask & (1u << i)) != 0u {
            bodies[destination] = output[start + i];
            destination++;
        }
    }
}
