struct GridEntry {
    cell: vec3<i32>,
    tier_and_slot: u32,
}

struct Bucket {
    start: atomic<u32>,
    end: u32,
}

// Hash collisions can add occupancy bits. Fine cell checks decide every encounter.
struct Grid {
    coarse: array<atomic<u32>, 65536>,
    buckets: array<Bucket>,
}
@group(0) @binding(3) var<storage, read_write> grid: Grid;
@group(0) @binding(4) var<storage, read_write> entries: array<GridEntry>;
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

fn cell_hash(cell: vec3<i32>, tier: u32) -> u32 {
    let key = bitcast<vec3<u32>>(cell);
    let mixed = (key.x * 73856093u) ^ (key.y * 19349663u) ^ (key.z * 83492791u) ^ (tier * 0x9e3779b9u);
    return mixed ^ (mixed >> 16u);
}

@compute @workgroup_size(1)
fn begin_step() {
    // Allow vacancies to accumulate across steps for an exact-size burst.
    let free = atomicLoad(&counters.free_count);
    let used = min(product_slots(free), atomicLoad(&counters.allocated));
    let deferred = atomicLoad(&counters.bursting_holes) > (free - used) / EXTRA_BURST_SLOTS;
    counters.burst_reserve = select(0u, EXTRA_BURST_SLOTS, deferred);
    atomicStore(&counters.tiers, 0u);
    atomicStore(&counters.free_count, 0u);
    atomicStore(&counters.allocated, 0u);
    atomicStore(&counters.flash_count, 0u);
    atomicStore(&counters.shockwaves_this_step, 0u);
    atomicStore(&counters.merger_waves_this_step, 0u);
    atomicStore(&counters.colliders, 0u);
    atomicStore(&counters.exhausted, 0u);
    atomicStore(&counters.stellar_impacts, 0u);
    atomicStore(&counters.bursting_holes, 0u);
    counters.step_index += 1u;
}

fn coarse_bucket(cell: vec3<i32>, tier: u32) -> u32 {
    return cell_hash(cell, tier) & 65535u;
}

fn mark_neighborhood(cell: vec3<i32>, tier: u32) {
    // All finer swept half-extents fit in half this tier's width. Two cells
    // also cover an eligible near-miss probe at every tier above zero.
    let lo = (cell - vec3(2)) >> vec3(3u);
    let hi = (cell + vec3(2)) >> vec3(3u);
    let bit = 1u << tier;
    for (var z = lo.z; z <= hi.z; z++) {
        for (var y = lo.y; y <= hi.y; y++) {
            for (var x = lo.x; x <= hi.x; x++) {
                atomicOr(&grid.coarse[coarse_bucket(vec3(x, y, z), tier)], bit);
            }
        }
    }
}

fn empty_neighborhood(lo: vec3<i32>, hi: vec3<i32>, tier: u32) -> bool {
    let span = hi - lo;
    if tier == 0u || any(span > vec3(4)) { return false; }
    // Every candidate cell is within the two-cell padding of this midpoint.
    // Wider searches (including exceptionally long sweeps) use the fine grid.
    let tile = (lo + span / 2) >> vec3(3u);
    return (atomicLoad(&grid.coarse[coarse_bucket(tile, tier)]) & (1u << tier)) == 0u;
}

fn path_tier(path: Motion) -> u32 {
    let half = sweep_half_size(path);
    let extent = 2.0 * max(half.x, max(half.y, half.z));
    var tier = 0u;
    var width = BASE_CELL;
    while width < extent && tier < 31u {
        width *= 2.0;
        tier++;
    }
    return tier;
}

fn bucket_index(cell: vec3<i32>, tier: u32) -> u32 {
    // Preserve the order of cells within each 4x4x4 tile.
    let local = bitcast<vec3<u32>>(cell) & vec3(3u);
    let block = cell_hash(cell >> vec3(2u), tier);
    return ((block << 6u) | (local.x + 4u * local.y + 16u * local.z)) & p.bucket_mask;
}

fn insert_path(index: u32) -> u32 {
    if index >= p.capacity { return 0u; }
    atomicStore(&choices[index].rank, NO_CONTACT);
    atomicStore(&choices[index].partner, NO_CONTACT);
    let path = paths[index];
    if path.start_mass.w <= 0.0 {
        // A star marked for removal still occupies its slot in this snapshot.
        if path.start_mass.w == 0.0 {
            slots[atomicAdd(&counters.free_count, 1u)].vacant = index;
        }
        return 0u;
    }
    if path.velocity_radius.w == 0.0 { return 0u; }

    let tier = path_tier(path);
    let cell = grid_cell(midpoint(path), cell_width(tier));
    if tier > 0u { mark_neighborhood(cell, tier); }
    atomicAdd(&grid.buckets[bucket_index(cell, tier)].start, 1u);
    return 1u << tier;
}

@compute @workgroup_size(128)
fn bin_paths(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let id = slot_index(invocation, groups);
    if lane == 0u { atomicStore(&group_tiers, 0u); }
    workgroupBarrier();
    let tier = insert_path(id);
    if tier != 0u { atomicOr(&group_tiers, tier); }
    workgroupBarrier();
    if lane == 0u {
        let occupied_tiers = atomicLoad(&group_tiers);
        if occupied_tiers != 0u { atomicOr(&counters.tiers, occupied_tiers); }
    }
}

var<workgroup> bucket_total: atomic<u32>;
var<workgroup> bucket_start: u32;

// Reserve one contiguous range per occupied bucket. Each workgroup claims its
// combined range with one global atomic addition. Scatter fills from the end.
@compute @workgroup_size(128)
fn allocate_buckets(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let id = slot_index(invocation, groups);
    var count = 0u;
    var offset = 0u;
    if id <= p.bucket_mask {
        count = atomicLoad(&grid.buckets[id].start);
        if count > 0u { offset = atomicAdd(&bucket_total, count); }
    }
    workgroupBarrier();
    if lane == 0u {
        let total = atomicLoad(&bucket_total);
        if total > 0u { bucket_start = atomicAdd(&counters.colliders, total); }
    }
    workgroupBarrier();
    if count > 0u {
        let end = bucket_start + offset + count;
        atomicStore(&grid.buckets[id].start, end);
        grid.buckets[id].end = end;
    }
}

@compute @workgroup_size(128)
fn scatter_paths(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let id = slot_index(invocation, groups);
    if id >= p.capacity { return; }
    let path = paths[id];
    if path.start_mass.w <= 0.0 || path.velocity_radius.w == 0.0 { return; }
    let tier = path_tier(path);
    let cell = grid_cell(midpoint(path), cell_width(tier));
    let bucket = bucket_index(cell, tier);
    let entry = atomicSub(&grid.buckets[bucket].start, 1u) - 1u;
    entries[entry] = GridEntry(cell, (tier << INDEX_BITS) | id);
}

// First reduce the rank, then break ties by partner slot using the finalized ranks.
// Separate dispatches keep both reductions independent of GPU execution order.
fn find_contacts(entry_index: u32, choose_partner: bool) {
    if entry_index >= atomicLoad(&counters.colliders) { return; }
    let own = entries[entry_index].tier_and_slot;
    let index = own & INDEX_MASK;
    var chosen_rank = NO_CONTACT;
    if choose_partner { chosen_rank = atomicLoad(&choices[index].rank); }
    let own_tier = own >> INDEX_BITS;
    let path = paths[index];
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
                        if (candidate.tier_and_slot >> INDEX_BITS) != tier || any(candidate.cell != cell) { continue; }
                        // The smaller sweep tests unequal tiers. In a shared tier
                        // the lower slot index tests the pair.
                        if tier == own_tier && other <= index { continue; }
                        let rank = interaction_rank(path, paths[other], index, other);
                        if rank == NO_CONTACT { continue; }
                        if choose_partner {
                            if rank == chosen_rank { best = min(best, other); }
                            if rank == atomicLoad(&choices[other].rank) {
                                atomicMin(&choices[other].partner, index);
                            }
                        } else {
                            best = min(best, rank);
                            atomicMin(&choices[other].rank, rank);
                        }
                    }
                }
            }
        }
    }
    if best != NO_CONTACT {
        if choose_partner {
            atomicMin(&choices[index].partner, best);
        } else {
            atomicMin(&choices[index].rank, best);
        }
    }
}

@compute @workgroup_size(128)
fn rank_contacts(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    find_contacts(slot_index(id, groups), false);
}

@compute @workgroup_size(128)
fn choose_contacts(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    find_contacts(slot_index(id, groups), true);
}
