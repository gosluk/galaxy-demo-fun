// Host layouts are mirrored by Params and StepOutput in gpu.rs.
struct Params {
    radius: f32,
    opening: f32,
    softening: f32,
    count: u32,
    // Node limit, light record offset in scratch, body capacity, step index.
    nodes: vec4<u32>,
    // Leaf base, radix blocks, prefix tiles, mesh hash slots.
    spatial: vec4<u32>,
    // Radix digit or tree level, depending on the pipeline.
    stage: vec4<u32>,
    // Reference mass, reference radius, capture radius per mass, stellar cap.
    matter: vec4<f32>,
    // Lifetime, magnetic strength, timestep, thermal settling enabled.
    rules: vec4<f32>,
    // Jet profile, merger-first profile, gas settling, display snapshot.
    profiles: vec4<u32>,
}
struct Counters {
    added: atomic<u32>,
    magnetic_count: atomic<u32>,
    dense_cells: atomic<u32>,
    live_count: atomic<u32>,
    invalid: atomic<u32>,
    contact_count: atomic<u32>,
    // Padding to match the vec4 alignment in the readback header.
    focus: vec4<f32>,
    star_count: atomic<u32>,
    hole_count: atomic<u32>,
    resolved_count: atomic<u32>,
    neutron_count: atomic<u32>,
    gas_count: atomic<u32>,
    particle_count: atomic<u32>,
}
struct Choice {
    partner: u32,
    category: u32,
    time: f32,
    // Flyby ranking score during selection, then the local crowding flag.
    separation: f32,
    gas_rate: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> bodies: array<ClosedBody>;
@group(0) @binding(2) var<storage, read_write> nodes: array<Node>;
@group(0) @binding(3) var<storage, read_write> order: array<u32>;
@group(0) @binding(4) var<storage, read_write> kicks: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> choices: array<Choice>;
@group(0) @binding(6) var<storage, read_write> output: array<ClosedBody>;
@group(0) @binding(7) var<storage, read_write> counters: Counters;
@group(0) @binding(8) var<storage, read_write> scratch: array<atomic<u32>>;

const STAR = 0.0;
const HOLE = 1.0;
const NEUTRON = 2.0;
const GAS = 3.0;
const EMPTY = 0xffffffffu;

fn slot(id: vec3<u32>, groups: vec3<u32>) -> u32 {
    return id.x + id.y * groups.x * 64u;
}

fn tangent(at: vec4<f32>, vector: vec4<f32>) -> vec4<f32> {
    return vector - at * dot(at, vector);
}

fn unit(vector: vec4<f32>) -> vec4<f32> {
    return vector * inverseSqrt(max(dot(vector, vector), 1e-30));
}

fn carry(at: vec4<f32>, direction: vec4<f32>, vector: vec4<f32>, sn: f32, cs: f32) -> vec4<f32> {
    return vector + dot(vector, direction) * ((cs - 1.0) * direction - sn * at);
}

fn drift(body: ClosedBody, time: f32) -> ClosedBody {
    var result = body;
    let speed = length(body.velocity);
    if speed > 0.0 {
        let angle = speed * time / params.radius;
        let direction = body.velocity / speed;
        let sn = sin(angle);
        let cs = cos(angle);
        result.at = unit(cs * body.at + sn * direction);
        result.velocity = tangent(result.at, cs * body.velocity - (sn * speed) * body.at);
        result.spin = tangent(result.at, carry(body.at, direction, body.spin, sn, cs));
    }
    return result;
}

fn place(body: ClosedBody, offset: vec4<f32>) -> ClosedBody {
    var result = body;
    let distance = length(offset);
    if distance > 0.0 {
        let angle = distance / params.radius;
        let direction = offset / distance;
        let sn = sin(angle);
        let cs = cos(angle);
        result.at = unit(cs * body.at + sn * direction);
        result.velocity = tangent(result.at, carry(body.at, direction, body.velocity, sn, cs));
        result.spin = tangent(result.at, carry(body.at, direction, body.spin, sn, cs));
    }
    return result;
}

fn transport(origin: vec4<f32>, to: vec4<f32>, vector: vec4<f32>) -> vec4<f32> {
    return tangent(to, vector - (origin + to) * (dot(to, vector) / max(1.0 + dot(origin, to), 1e-7)));
}

fn cross4(q: vec4<f32>, a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4(dot(q.yzw, cross(a.yzw, b.yzw)), -dot(q.xzw, cross(a.xzw, b.xzw)),
        dot(q.xyw, cross(a.xyw, b.xyw)), -dot(q.xyz, cross(a.xyz, b.xyz)));
}

fn relative_at(at: vec4<f32>, other: vec4<f32>) -> vec4<f32> {
    // Differences preserve the small components even when dot(at, other)
    // rounds to one at the largest supported curvature radii.
    return tangent(at, other - at);
}

fn arc(at: vec4<f32>, other: vec4<f32>) -> f32 {
    return params.radius * atan2(length(relative_at(at, other)), clamp(dot(at, other), -1.0, 1.0));
}

fn limit(vector: vec4<f32>, bound: f32) -> vec4<f32> {
    return vector * min(1.0, bound / max(length(vector), 1e-30));
}

fn perpendicular(at: vec4<f32>, axis: vec4<f32>) -> vec4<f32> {
    var best = vec4(0.0);
    for (var i = 0u; i < 4u; i++) {
        var vector = vec4(0.0);
        vector[i] = 1.0;
        vector = tangent(axis, tangent(at, vector));
        if dot(vector, vector) > dot(best, best) { best = vector; }
    }
    return unit(best);
}

fn spin_limit(body: ClosedBody) -> f32 {
    let mass = body.material.x;
    return select(0.4 * mass * sqrt(mass * body.material.z),
        mass * sqrt(0.5 * mass * body.material.z), body.state.kind == HOLE);
}

fn spin_fraction(body: ClosedBody) -> f32 {
    return min(1.0, length(body.spin) / max(spin_limit(body), 1e-30));
}

fn spin_axis(body: ClosedBody) -> vec4<f32> {
    if length(body.spin) > 1e-25 { return unit(body.spin); }
    return perpendicular(body.at, vec4(0.0));
}

fn compact_strength(body: ClosedBody) -> f32 {
    if body.state.kind == NEUTRON {
        return 12.0 * (0.45 + 0.55 * spin_fraction(body)) * (1.0 + 3.0 * body.state.activity);
    }
    return 10.0 * max(0.0, body.state.activity) * (0.25 + 0.75 * spin_fraction(body));
}

fn ionization(body: ClosedBody) -> f32 {
    if body.state.kind == GAS { return body.state.activity; }
    if body.state.kind == STAR { return max(0.0, -body.state.activity - 1.0); }
    return 0.0;
}

fn magnetic_kick(body: ClosedBody, velocity: vec4<f32>) -> vec4<f32> {
    let charge = params.rules.y * ionization(body) * min(1.0, 0.20 * params.matter.x / body.material.x);
    if charge <= 0.0 { return velocity; }
    let reach = min(0.42, 0.5 * params.radius);
    var best = 0.0;
    var field = vec4(0.0);
    var frame = vec4(0.0);
    var axis = vec4(0.0);
    var alignment = 0.0;
    let count = atomicLoad(&counters.magnetic_count);
    for (var k = 0u; k < count; k++) {
        let source = bodies[order[params.nodes.z + k]];
        let chord = (body.at - source.at) * params.radius;
        if dot(chord, chord) >= reach * reach { continue; }
        let distance = arc(body.at, source.at);
        if distance <= 1e-10 || distance >= reach { continue; }
        let normal = -unit(relative_at(body.at, source.at));
        let local_axis = transport(source.at, body.at, spin_axis(source));
        let hole = source.state.kind == HOLE;
        let twist = select(0.0, 0.65 * spin_fraction(source), hole);
        let shape = normal * (3.0 * dot(local_axis, normal)) - local_axis
            + twist * cross4(body.at, local_axis, normal);
        let core = select(0.095, 0.14, hole);
        let softened = core * inverseSqrt(distance * distance + core * core);
        let falloff = 1.0 - (distance * distance) / (0.42 * 0.42);
        let sample = shape * (compact_strength(source) * softened * softened * softened * falloff * falloff);
        let size = dot(sample, sample);
        if size > best {
            best = size;
            field = sample;
            frame = transport(source.at, body.at, source.velocity);
            axis = local_axis;
            alignment = 0.0;
            if hole && dot(normal, velocity - frame) > 0.0 {
                alignment = smoothstep(0.80, 0.97, abs(dot(normal, axis)));
            }
        }
    }
    let t = limit(field * (0.5 * params.rules.z * charge), 0.30);
    let relative = velocity - frame;
    let midway = relative + cross4(body.at, relative, t);
    let rotated = relative + cross4(body.at, midway, t * (2.0 / (1.0 + dot(t, t))));
    let damping = min(0.30, 0.9 * params.rules.z * sqrt(best) * charge * alignment);
    return frame + rotated - damping * (rotated - axis * dot(rotated, axis));
}

@compute @workgroup_size(64)
fn force_probe(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = slot(id, groups);
    if i < params.count { kicks[i] = tree_force(i, bodies[i].at); }
}

@compute @workgroup_size(64)
fn kick(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let rank = slot(id, groups);
    if rank >= params.count { return; }
    let i = order[rank];
    let body = bodies[i];
    let velocity = body.velocity + params.rules.z * mesh_force(i, body.at);
    let kicked = tangent(body.at, magnetic_kick(body, velocity));
    kicks[i] = kicked;
}

fn path(i: u32) -> ClosedBody {
    var body = bodies[i];
    body.velocity = kicks[i];
    return body;
}

