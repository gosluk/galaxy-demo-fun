// Count live bodies per leaf and remember each body's unique place in that leaf.
@compute @workgroup_size(128)
fn bin_mass(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let id = slot_index(invocation, groups);
    if id >= p.body_count { return; }
    let body = bodies[id].position_mass;
    if body.w <= 0.0 {
        paths[id] = Motion(vec4(0.0), vec4(0.0));
        return;
    }
    let leaf = leaf_index(body.xyz);
    leaf_slots[id] = vec2(leaf, atomicAdd(&bins.counts[leaf], 1u));
    if p.magnetic_strength > 0.0 && bodies[id].velocity_radius.w < 0.0 {
        bin_magnetic_source(id, bodies[id]);
    }
}

var<workgroup> group_count: atomic<u32>;
var<workgroup> group_start: u32;

@compute @workgroup_size(128)
fn allocate_leaves(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let count = atomicLoad(&bins.counts[id.x]);
    var offset = 0u;
    if count > 0u { offset = atomicAdd(&group_count, count); }
    workgroupBarrier();
    if lane == 0u {
        let total = atomicLoad(&group_count);
        if total > 0u { group_start = atomicAdd(&bins.live, total); }
    }
    workgroupBarrier();
    tree[level.x + id.x].leaf_start = group_start + offset;
}

@compute @workgroup_size(128)
fn order_bodies(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let id = slot_index(invocation, groups);
    if id >= p.body_count || bodies[id].position_mass.w <= 0.0 { return; }
    let slot = leaf_slots[id];
    body_order[tree[level.x + slot.x].leaf_start + slot.y] = id;
}

fn body_moment(slot: u32) -> vec4<f32> {
    let source = bodies[body_order[slot]].position_mass;
    return vec4(source.xyz * source.w, source.w);
}

var<workgroup> moments: array<vec4<f32>, 128>;

// Cache sums for aligned blocks. Leaf ranges can start and end inside a block.
@compute @workgroup_size(128)
fn sum_blocks(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let id = slot_index(invocation, groups);
    var value = vec4(0.0);
    if id < atomicLoad(&bins.live) { value = body_moment(id); }
    moments[lane] = value;
    for (var stride = MOMENT_BLOCK / 2u; stride > 0u; stride /= 2u) {
        workgroupBarrier();
        if lane % MOMENT_BLOCK < stride { moments[lane] += moments[lane + stride]; }
    }
    if lane % MOMENT_BLOCK == 0u && id < p.body_count {
        block_moments[id / MOMENT_BLOCK] = moments[lane];
    }
}

@compute @workgroup_size(128)
fn write_leaves(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = level.x + id.x;
    let start = tree[index].leaf_start;
    let end = start + atomicLoad(&bins.counts[id.x]);
    var slot = start;
    var sum = vec4(0.0);
    while slot < end && slot % MOMENT_BLOCK != 0u {
        sum += body_moment(slot);
        slot++;
    }
    while slot + MOMENT_BLOCK <= end {
        sum += block_moments[slot / MOMENT_BLOCK];
        slot += MOMENT_BLOCK;
    }
    while slot < end {
        sum += body_moment(slot);
        slot++;
    }
    var center = vec3(0.0);
    if sum.w > 0.0 { center = sum.xyz / sum.w; }
    tree[index] = Node(vec4(center, sum.w), 0.0, 0u, start);
}

@compute @workgroup_size(128)
fn reduce_level(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= level.y { return; }
    let index = level.x + id.x;
    let first = 8u * index + 1u;
    var sum = vec4(0.0);
    var children = 0u;
    for (var lane = 0u; lane < 8u; lane++) {
        let child = tree[first + lane].position_mass;
        sum += vec4(child.xyz * child.w, child.w);
        children |= u32(child.w > 0.0) << lane;
    }
    var result = Node(vec4(0.0), 0.0, children, 0u);
    if sum.w > 0.0 {
        let center = sum.xyz / sum.w;
        var bound = 0.0;
        var occupied = children;
        while occupied != 0u {
            let child = tree[first + firstTrailingBit(occupied)];
            bound = max(bound, distance(child.position_mass.xyz, center) + child.radius);
            occupied &= occupied - 1u;
        }
        result.position_mass = vec4(center, sum.w);
        result.radius = bound;
    }
    tree[index] = result;
}
