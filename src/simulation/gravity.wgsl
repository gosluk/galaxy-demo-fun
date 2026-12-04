struct Params {
    dt: f32,
    body_count: u32,
    field_size: u32,
    leaf_resolution: u32,
    cell_size: f32,
    softening_squared: f32,
}

struct Bins {
    sums: array<atomic<u32>>,
}

struct Node {
    position_mass: vec4<f32>,
    bound: vec4<f32>,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<uniform> level: vec4<u32>;
@group(0) @binding(2) var<storage, read> bodies: array<Body>;
@group(0) @binding(3) var<storage, read_write> paths: array<Motion>;
@group(0) @binding(4) var<storage, read_write> bins: Bins;
@group(0) @binding(5) var<storage, read_write> tree: array<Node>;
@group(0) @binding(6) var<storage, read_write> field: array<vec4<f32>>;

fn spread_bits(value: u32) -> u32 {
    let a = (value | (value << 8u)) & 0x0000f00fu;
    let b = (a | (a << 4u)) & 0x000c30c3u;
    return (b | (b << 2u)) & 0x00249249u;
}

fn leaf_index(position: vec3<f32>) -> u32 {
    // A fine mesh in the core with progressively wider cells in the outskirts.
    // Even escaped bodies keep their world-space mass and position moments.
    let mapped = 0.5 + 0.5 * position / (abs(position) + 4.8);
    let cell = min(vec3<u32>(mapped * f32(p.leaf_resolution)), vec3(p.leaf_resolution - 1u));
    return spread_bits(cell.x) | (spread_bits(cell.y) << 1u) | (spread_bits(cell.z) << 2u);
}

fn add_moment(index: u32, value: f32) {
    var bits = atomicLoad(&bins.sums[index]);
    loop {
        let next = bitcast<u32>(bitcast<f32>(bits) + value);
        let attempt = atomicCompareExchangeWeak(&bins.sums[index], bits, next);
        if attempt.exchanged { break; }
        bits = attempt.old_value;
    }
}

@compute @workgroup_size(128)
fn bin_mass(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= p.body_count { return; }
    let body = bodies[id.x].position_mass;
    if body.w <= 0.0 { return; }
    let bin = leaf_index(body.xyz) * 4u;
    let moments = body.xyz * body.w;
    add_moment(bin, moments.x);
    add_moment(bin + 1u, moments.y);
    add_moment(bin + 2u, moments.z);
    add_moment(bin + 3u, body.w);
}

@compute @workgroup_size(128)
fn write_leaves(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= level.y { return; }
    let bin = id.x * 4u;
    let mass = bitcast<f32>(atomicLoad(&bins.sums[bin + 3u]));
    var center = vec3(0.0);
    if mass > 0.0 {
        center = vec3(
            bitcast<f32>(atomicLoad(&bins.sums[bin])),
            bitcast<f32>(atomicLoad(&bins.sums[bin + 1u])),
            bitcast<f32>(atomicLoad(&bins.sums[bin + 2u])),
        ) / mass;
    }
    tree[level.x + id.x] = Node(vec4(center, mass), vec4(0.0));
}

@compute @workgroup_size(128)
fn reduce_level(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= level.y { return; }
    let index = level.x + id.x;
    let first = 8u * index + 1u;
    var sum = vec4(0.0);
    for (var i = first; i < first + 8u; i++) {
        let child = tree[i].position_mass;
        sum += vec4(child.xyz * child.w, child.w);
    }
    var result = Node(vec4(0.0), vec4(0.0));
    if sum.w > 0.0 {
        let center = sum.xyz / sum.w;
        var bound = 0.0;
        for (var i = first; i < first + 8u; i++) {
            let child = tree[i];
            if child.position_mass.w > 0.0 {
                bound = max(bound, distance(child.position_mass.xyz, center) + child.bound.x);
            }
        }
        result = Node(vec4(center, sum.w), vec4(bound, 0.0, 0.0, 0.0));
    }
    tree[index] = result;
}

fn tree_force(position: vec3<f32>, own_mass: f32) -> vec3<f32> {
    let leaf_depth = firstLeadingBit(p.leaf_resolution);
    var own_leaf = 0u;
    if own_mass > 0.0 {
        own_leaf = leaf_index(position);
    }

    var force = vec3(0.0);
    var index = 0u;
    loop {
        let node = tree[index];
        var source = node.position_mass;
        if own_mass > 0.0 && source.w > 0.0 {
            let depth = firstLeadingBit(7u * index + 1u) / 3u;
            let level_start = ((1u << (depth * 3u)) - 1u) / 7u;
            let own_node = level_start + (own_leaf >> ((leaf_depth - depth) * 3u));
            if index == own_node {
                if depth < leaf_depth {
                    // Open the body's own branch before using any centers of mass.
                    index = 8u * index + 1u;
                    continue;
                }
                let mass = source.w - own_mass;
                source = vec4(0.0);
                if mass > own_mass * 1e-6 {
                    source = vec4(node.position_mass.xyz
                        + (node.position_mass.xyz - position) * (own_mass / mass), mass);
                }
            }
        }
        if source.w > 0.0 {
            let delta = source.xyz - position;
            let distance_squared = dot(delta, delta);
            // Use a tile's center of mass only when its extent is small
            // compared with its distance from the point being evaluated.
            if node.bound.x * node.bound.x > 0.36 * distance_squared {
                index = 8u * index + 1u;
                continue;
            }
            let inv = inverseSqrt(distance_squared + p.softening_squared);
            force += delta * (source.w * inv * inv * inv);
        }
        // Continue with the next sibling, climbing past completed branches.
        while index != 0u && index % 8u == 0u {
            index = (index - 1u) / 8u;
        }
        if index == 0u { break; }
        index++;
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
    field[id.x] = vec4(tree_force(position, 0.0), 0.0);
}

fn interpolate_force(position: vec3<f32>) -> vec3<f32> {
    let coord = (position - grid_origin()) / p.cell_size;
    let last = f32(p.field_size - 1u);
    let edge = min(min(coord.x, coord.y), min(coord.z, last - max(max(coord.x, coord.y), coord.z)));
    if edge <= 0.0 { return tree_force(position, 0.0); }

    let cell = vec3<u32>(floor(coord));
    let t = fract(coord);
    let a = mix(field[grid_index(cell)].xyz, field[grid_index(cell + vec3(1u, 0u, 0u))].xyz, t.x);
    let b = mix(field[grid_index(cell + vec3(0u, 1u, 0u))].xyz, field[grid_index(cell + vec3(1u, 1u, 0u))].xyz, t.x);
    let c = mix(field[grid_index(cell + vec3(0u, 0u, 1u))].xyz, field[grid_index(cell + vec3(1u, 0u, 1u))].xyz, t.x);
    let d = mix(field[grid_index(cell + vec3(0u, 1u, 1u))].xyz, field[grid_index(cell + vec3(1u, 1u, 1u))].xyz, t.x);
    let interpolated = mix(mix(a, b, t.y), mix(c, d, t.y), t.z);
    if edge < 1.0 {
        return mix(tree_force(position, 0.0), interpolated, smoothstep(0.0, 1.0, edge));
    }
    return interpolated;
}

@compute @workgroup_size(128)
fn kick(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= p.body_count { return; }
    let body = bodies[id.x];
    var velocity = body.velocity_radius.xyz;
    if body.position_mass.w > 0.0 {
        var acceleration: vec3<f32>;
        if body.velocity_radius.w <= 0.0 {
            // A massive point source can pick up a self-force from interpolation.
            acceleration = tree_force(body.position_mass.xyz, body.position_mass.w);
        } else {
            acceleration = interpolate_force(body.position_mass.xyz);
        }
        velocity += p.dt * acceleration;
    }
    paths[id.x] = Motion(body.position_mass, vec4(velocity, body.velocity_radius.w));
}
