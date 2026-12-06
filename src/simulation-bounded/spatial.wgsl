// Build a linear BVH from the four embedding coordinates. Radix blocks and
// prefix tiles have 128 elements. Tree leaves contain up to 16 sorted slots.
const LEAF_SIZE = 16u;
const RADIX_BLOCK = 128u;
const PREFIX_TILE = 128u;
const HUGE = 3.402823e38;

fn group_index(group: vec3<u32>, groups: vec3<u32>) -> u32 {
    return group.x + groups.x * group.y;
}

fn escape(index: u32) -> u32 {
    // Climb above trailing right-child bits, then go to the right sibling.
    let next = (index >> firstTrailingBit(~index)) + 1u;
    return select(next, params.nodes.x, countOneBits(index) == firstTrailingBit(~index));
}

@compute @workgroup_size(64)
fn seed_bounds(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = slot(id, groups);
    let first = i * LEAF_SIZE;
    if first >= params.count { return; }
    var low = vec4(HUGE);
    var high = vec4(-HUGE);
    for (var j = first; j < min(params.count, first + LEAF_SIZE); j++) {
        let body = bodies[j];
        low = min(low, body.at);
        high = max(high, body.at);
        order[j] = j;
    }
    nodes[params.spatial.x + i].low = low;
    nodes[params.spatial.x + i].high = high;
}

var<workgroup> low_bounds: array<vec4<f32>, 64>;
var<workgroup> high_bounds: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn scene_bounds(@builtin(local_invocation_index) lane: u32) {
    let leaf_count = (params.count + LEAF_SIZE - 1u) / LEAF_SIZE;
    var low = vec4(HUGE);
    var high = vec4(-HUGE);
    for (var i = lane; i < leaf_count; i += 64u) {
        let leaf = nodes[params.spatial.x + i];
        low = min(low, leaf.low);
        high = max(high, leaf.high);
    }
    low_bounds[lane] = low;
    high_bounds[lane] = high;
    for (var width = 32u; width > 0u; width >>= 1u) {
        workgroupBarrier();
        if lane < width {
            low_bounds[lane] = min(low_bounds[lane], low_bounds[lane + width]);
            high_bounds[lane] = max(high_bounds[lane], high_bounds[lane + width]);
        }
    }
    if lane == 0u {
        nodes[1].low = low_bounds[0];
        nodes[1].high = high_bounds[0];
    }
}

fn spread_bits(value: vec4<u32>) -> vec4<u32> {
    var bits = value;
    bits = (bits | (bits << vec4(12u))) & vec4(0x000f000fu);
    bits = (bits | (bits << vec4(6u))) & vec4(0x03030303u);
    return (bits | (bits << vec4(3u))) & vec4(0x11111111u);
}

@compute @workgroup_size(64)
fn morton_keys(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = slot(id, groups);
    if i >= params.count { return; }
    let root = nodes[1];
    let fraction = clamp((bodies[i].at - root.low) / max(root.high - root.low, vec4(1e-20)), vec4(0.0), vec4(1.0));
    let key = spread_bits(vec4<u32>(255.0 * fraction));
    atomicStore(&scratch[i], key.x | (key.y << 1u) | (key.z << 2u) | (key.w << 3u));
}

fn histogram(digit: u32, block: u32) -> u32 {
    return params.nodes.z + digit * params.spatial.y + block;
}

fn tile(digit: u32, index: u32) -> u32 {
    return params.nodes.z + 16u * params.spatial.y + digit * params.spatial.z + index;
}

fn digit_of(body: u32) -> u32 {
    return (atomicLoad(&scratch[body]) >> (4u * params.stage.x)) & 15u;
}

fn radix_input() -> u32 {
    return (params.stage.x & 1u) * params.nodes.z;
}

var<workgroup> counts: array<atomic<u32>, 16>;

@compute @workgroup_size(128)
fn radix_count(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) lane: u32) {
    let block = group_index(group, groups);
    if block >= params.spatial.y { return; }
    if lane < 16u { atomicStore(&counts[lane], 0u); }
    workgroupBarrier();
    let i = block * RADIX_BLOCK + lane;
    if i < params.count {
        let digit = digit_of(order[radix_input() + i]);
        atomicAdd(&counts[digit], 1u);
    }
    workgroupBarrier();
    if lane < 16u { atomicStore(&scratch[histogram(lane, block)], atomicLoad(&counts[lane])); }
}

@compute @workgroup_size(64)
fn radix_prefix(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = slot(id, groups);
    if i >= 16u * params.spatial.z { return; }
    let digit = i % 16u;
    let index = i / 16u;
    let first = index * PREFIX_TILE;
    var prefix = 0u;
    for (var block = first; block < min(params.spatial.y, first + PREFIX_TILE); block++) {
        let address = histogram(digit, block);
        let count = atomicLoad(&scratch[address]);
        atomicStore(&scratch[address], prefix);
        prefix += count;
    }
    atomicStore(&scratch[tile(digit, index)], prefix);
}

@compute @workgroup_size(16)
fn radix_offsets(@builtin(local_invocation_index) digit: u32) {
    var total = 0u;
    for (var index = 0u; index < params.spatial.z; index++) {
        total += atomicLoad(&scratch[tile(digit, index)]);
    }
    atomicStore(&counts[digit], total);
    workgroupBarrier();
    var prefix = 0u;
    for (var previous = 0u; previous < digit; previous++) {
        prefix += atomicLoad(&counts[previous]);
    }
    for (var index = 0u; index < params.spatial.z; index++) {
        let address = tile(digit, index);
        let count = atomicLoad(&scratch[address]);
        atomicStore(&scratch[address], prefix);
        prefix += count;
    }
}

var<workgroup> digit_masks: array<atomic<u32>, 64>;

@compute @workgroup_size(128)
fn radix_scatter(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) lane: u32) {
    let block = group_index(group, groups);
    if block >= params.spatial.y { return; }
    if lane < 64u { atomicStore(&digit_masks[lane], 0u); }
    workgroupBarrier();
    let i = block * RADIX_BLOCK + lane;
    var index = 0u;
    var digit = 0u;
    let word = lane / 32u;
    let bit = 1u << (lane % 32u);
    if i < params.count {
        index = order[radix_input() + i];
        digit = digit_of(index);
        atomicOr(&digit_masks[4u * digit + word], bit);
    }
    workgroupBarrier();
    if i < params.count {
        let masks = 4u * digit;
        var rank = countOneBits(atomicLoad(&digit_masks[masks + word]) & (bit - 1u));
        for (var previous = 0u; previous < word; previous++) {
            rank += countOneBits(atomicLoad(&digit_masks[masks + previous]));
        }
        let offset = atomicLoad(&scratch[histogram(digit, block)])
            + atomicLoad(&scratch[tile(digit, block / PREFIX_TILE)]);
        order[params.nodes.z - radix_input() + offset + rank] = index;
    }
}

fn node_properties(low: vec4<f32>, high: vec4<f32>, moment: vec4<f32>, mass: f32) -> vec4<f32> {
    if mass == 0.0 { return vec4(0.0); }
    let norm = length(moment);
    let inverse = select(0.0, 1.0 / max(norm, 1e-30), norm > 0.5 * mass);
    return vec4(mass, length(high - low), 0.0, inverse);
}

@compute @workgroup_size(64)
fn write_leaves(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let leaf = slot(id, groups);
    if leaf >= params.spatial.x { return; }
    let index = params.spatial.x + leaf;
    let first = leaf * LEAF_SIZE;
    let last = min(params.count, first + LEAF_SIZE);
    var mass = 0.0;
    var moment = vec4(0.0);
    var low = vec4(HUGE);
    var high = vec4(-HUGE);
    for (var i = first; i < last; i++) {
        let j = order[i];
        let body = bodies[j];
        mass += body.material.x;
        moment += body.at * body.material.x;
        low = min(low, body.at);
        high = max(high, body.at);
        // Leaf queries revisit these sources many times. Store them in Morton
        // order in fields the mesh does not use. Drift overwrites them later.
        output[i].at = body.at;
        output[i].material.x = body.material.x;
        if params.rules.y > 0.0 && (body.state.kind == NEUTRON || body.state.kind == HOLE && body.state.activity > 0.0) {
            let source = atomicAdd(&counters.magnetic_count, 1u);
            order[params.nodes.z + source] = j;
        }
    }
    nodes[index] = Node(low, high, moment, vec4(first, last, escape(index), 0u),
        node_properties(low, high, moment, mass));
}

@compute @workgroup_size(64)
fn join_nodes(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = slot(id, groups);
    let level = params.stage.y;
    if i >= level { return; }
    let index = level + i;
    let a = nodes[2u * index];
    let b = nodes[2u * index + 1u];
    let low = min(a.low, b.low);
    let high = max(a.high, b.high);
    let moment = a.moment + b.moment;
    let mass = a.properties.x + b.properties.x;
    nodes[index] = Node(low, high, moment, vec4(0u, 0u, escape(index), 0u),
        node_properties(low, high, moment, mass));
}

@compute @workgroup_size(64)
fn leaf_sweeps(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = slot(id, groups);
    if i >= params.spatial.x { return; }
    let index = params.spatial.x + i;
    let range = nodes[index].indices;
    var low = vec4(HUGE);
    var high = vec4(-HUGE);
    for (var k = range.x; k < range.y; k++) {
        let j = order[k];
        let radius = bodies[j].material.y;
        var reach = 0.0;
        if radius > 0.0 {
            let velocity = kicks[j];
            let sweep = swept_bounds(bodies[j].at, radius, velocity);
            low = min(low, sweep.low);
            high = max(high, sweep.high);
            reach = contact_reach(radius, velocity);
        }
        // Gravity has finished consuming the mesh lookup in this slot.
        order[2u * params.nodes.z + j] = bitcast<u32>(reach);
    }
    nodes[index].low = low;
    nodes[index].high = high;
}

@compute @workgroup_size(64)
fn join_sweeps(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = slot(id, groups);
    let level = params.stage.y;
    if i >= level { return; }
    let index = level + i;
    nodes[index].low = min(nodes[2u * index].low, nodes[2u * index + 1u].low);
    nodes[index].high = max(nodes[2u * index].high, nodes[2u * index + 1u].high);
}
