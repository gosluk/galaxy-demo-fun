struct Params {
    dt: f32,
    body_count: u32,
    field_size: u32,
    leaf_resolution: u32,
    cell_size: f32,
    softening_squared: f32,
    star_retention_radius_squared: f32,
    magnetic_strength: f32,
    reference_mass: f32,
}

struct Bins {
    live: atomic<u32>,
    magnetic_active: atomic<u32>,
    magnetic_sources: array<atomic<u32>, MAGNETIC_SOURCE_SLOTS>,
    counts: array<atomic<u32>>,
}

struct Node {
    position_mass: vec4<f32>,
    radius: f32,
    children: u32,
    leaf_start: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<uniform> level: vec4<u32>;
@group(0) @binding(2) var<storage, read> bodies: array<Body>;
@group(0) @binding(3) var<storage, read_write> paths: array<Motion>;
@group(0) @binding(4) var<storage, read_write> bins: Bins;
@group(0) @binding(5) var<storage, read_write> tree: array<Node>;
@group(0) @binding(6) var<storage, read_write> field: array<vec4<f32>>;

@group(0) @binding(7) var<storage, read_write> body_order: array<u32>;
@group(0) @binding(8) var<storage, read_write> leaf_slots: array<vec2<u32>>;
@group(0) @binding(9) var<storage, read_write> block_moments: array<vec4<f32>>;

const MOMENT_BLOCK = 32u;
const OPENING_RATIO_SQUARED = 0.36;

fn spread_bits(value: u32) -> u32 {
    let a = (value | (value << 8u)) & 0x0000f00fu;
    let b = (a | (a << 4u)) & 0x000c30c3u;
    return (b | (b << 2u)) & 0x00249249u;
}

fn leaf_index(position: vec3<f32>) -> u32 {
    // A fine mesh in the core with progressively wider cells in the outskirts.
    // The tree stores world-space moments even outside the acceleration grid.
    let mapped = 0.5 + 0.5 * position / (abs(position) + 4.8);
    let cell = min(vec3<u32>(mapped * f32(p.leaf_resolution)), vec3(p.leaf_resolution - 1u));
    return spread_bits(cell.x) | (spread_bits(cell.y) << 1u) | (spread_bits(cell.z) << 2u);
}

// Evaluate a sibling group together, leaving only opened branches on the stack.
fn branch_force(root_index: u32, position: vec3<f32>) -> vec3<f32> {
    let root = tree[root_index];
    let root_delta = root.position_mass.xyz - position;
    let root_dist = dot(root_delta, root_delta);
    if root.radius * root.radius <= OPENING_RATIO_SQUARED * root_dist {
        let inv = inverseSqrt(root_dist + p.softening_squared);
        return root_delta * (root.position_mass.w * inv * inv * inv);
    }
    var force = vec3(0.0);
    var node = root_index;
    var top = 0u;
    // Each deferred branch occupies one entry at its parent's depth.
    var siblings: array<u32, 8>;
    loop {
        let first = node * 8u + 1u;
        var opened = 0u;
        for (var lane = 0u; lane < 8u; lane++) {
            let child = tree[first + lane];
            let delta = child.position_mass.xyz - position;
            let dist = dot(delta, delta);
            let open = child.radius * child.radius > OPENING_RATIO_SQUARED * dist;
            let inv = inverseSqrt(dist + p.softening_squared);
            force += delta * (select(child.position_mass.w, 0.0, open) * inv * inv * inv);
            opened |= u32(open) << lane;
        }
        if opened != 0u {
            let next = firstTrailingBit(opened);
            opened &= opened - 1u;
            if opened != 0u {
                siblings[top] = (node << 8u) | opened;
                top++;
            }
            node = first + next;
        } else {
            if top == 0u { break; }
            let pending = siblings[top - 1u];
            let mask = pending & 255u;
            let remaining = mask & (mask - 1u);
            if remaining == 0u { top--; }
            else { siblings[top - 1u] = (pending & ~255u) | remaining; }
            node = (pending >> 8u) * 8u + 1u + firstTrailingBit(mask);
        }
    }
    return force;
}

// Open the body's own branch at every level. All sibling subtrees use the
// ordinary opening criterion. Only the body's own leaf needs mass subtraction.
fn self_excluded_force(position: vec3<f32>, own_mass: f32) -> vec3<f32> {
    let leaf = leaf_index(position);
    var shift = 3u * firstLeadingBit(p.leaf_resolution);
    var force = vec3(0.0);
    var node = 0u;
    while shift != 0u {
        shift -= 3u;
        let own_lane = (leaf >> shift) & 7u;
        let first = 8u * node + 1u;
        var siblings = tree[node].children & ~(1u << own_lane);
        while siblings != 0u {
            force += branch_force(first + firstTrailingBit(siblings), position);
            siblings &= siblings - 1u;
        }
        node = first + own_lane;
    }
    let source = tree[node].position_mass;
    let mass = source.w - own_mass;
    if mass > own_mass * 1e-6 {
        let center = source.xyz + (source.xyz - position) * (own_mass / mass);
        let delta = center - position;
        let inv = inverseSqrt(dot(delta, delta) + p.softening_squared);
        force += delta * (mass * inv * inv * inv);
    }
    return force;
}

fn grid_origin() -> f32 {
    return -0.5 * f32(p.field_size - 1u) * p.cell_size;
}

fn grid_index(coord: vec3<u32>) -> u32 {
    return coord.x + p.field_size * (coord.y + p.field_size * coord.z);
}

@compute @workgroup_size(128)
fn sample_field(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = p.field_size;
    if id.x >= n * n * n { return; }
    let coord = vec3(id.x % n, (id.x / n) % n, id.x / (n * n));
    let position = vec3<f32>(coord) * p.cell_size + grid_origin();
    field[id.x] = vec4(branch_force(0u, position), 0.0);
}

fn interpolate_force(position: vec3<f32>) -> vec3<f32> {
    let coord = (position - grid_origin()) / p.cell_size;
    let last = f32(p.field_size - 1u);
    let edge = min(min(coord.x, coord.y), min(coord.z, last - max(max(coord.x, coord.y), coord.z)));
    if edge <= 0.0 { return branch_force(0u, position); }

    let cell = vec3<u32>(floor(coord));
    let t = fract(coord);
    let a = mix(field[grid_index(cell)].xyz, field[grid_index(cell + vec3(1u, 0u, 0u))].xyz, t.x);
    let b = mix(field[grid_index(cell + vec3(0u, 1u, 0u))].xyz, field[grid_index(cell + vec3(1u, 1u, 0u))].xyz, t.x);
    let c = mix(field[grid_index(cell + vec3(0u, 0u, 1u))].xyz, field[grid_index(cell + vec3(1u, 0u, 1u))].xyz, t.x);
    let d = mix(field[grid_index(cell + vec3(0u, 1u, 1u))].xyz, field[grid_index(cell + vec3(1u, 1u, 1u))].xyz, t.x);
    let interpolated = mix(mix(a, b, t.y), mix(c, d, t.y), t.z);
    if edge < 1.0 {
        return mix(branch_force(0u, position), interpolated, smoothstep(0.0, 1.0, edge));
    }
    return interpolated;
}

@compute @workgroup_size(128)
fn kick(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let id = slot_index(invocation, groups);
    if id >= atomicLoad(&bins.live) { return; }
    let index = body_order[id];
    let body = bodies[index];
    let offset = body.position_mass.xyz - tree[0].position_mass.xyz;
    if dot(offset, offset) > p.star_retention_radius_squared {
        paths[index] = Motion(vec4(body.position_mass.xyz, -body.position_mass.w), body.velocity_radius);
        return;
    }
    var acceleration: vec3<f32>;
    if body.velocity_radius.w <= 0.0 {
        acceleration = self_excluded_force(body.position_mass.xyz, body.position_mass.w);
    } else {
        acceleration = interpolate_force(body.position_mass.xyz);
    }
    var velocity = body.velocity_radius.xyz + p.dt * acceleration;
    if p.magnetic_strength > 0.0 && body.velocity_radius.w > 0.0 &&
        plasma_ionization(body) > 0.0 && atomicLoad(&bins.magnetic_active) != 0u {
        velocity = magnetic_kick(body, velocity);
    }
    let next_offset = body.position_mass.xyz + p.dt * velocity - tree[0].position_mass.xyz;
    if dot(next_offset, next_offset) > p.star_retention_radius_squared {
        paths[index] = Motion(vec4(body.position_mass.xyz, -body.position_mass.w), body.velocity_radius);
        return;
    }
    paths[index] = Motion(body.position_mass, vec4(velocity, body.velocity_radius.w));
}
