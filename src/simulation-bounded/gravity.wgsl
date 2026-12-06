struct Node {
    low: vec4<f32>,
    high: vec4<f32>,
    center: vec4<f32>,
    indices: vec4<u32>,
    properties: vec4<f32>,
}
struct Source {
    at: vec4<f32>,
    mass: vec4<f32>,
}
struct Params {
    radius: f32,
    opening: f32,
    softening: f32,
    count: u32,
    nodes: vec4<u32>,
}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> sources: array<Source>;
@group(0) @binding(2) var<storage, read> nodes: array<Node>;
@group(0) @binding(3) var<storage, read> order: array<u32>;
@group(0) @binding(4) var<storage, read_write> acceleration: array<vec4<f32>>;

const PI: f32 = 3.141592653589793;

fn pair_force(at: vec4<f32>, other: vec4<f32>, mass: f32) -> vec4<f32> {
    let cosine = clamp(dot(at, other), -1.0, 1.0);
    // Use small differences near either pole to avoid losing local precision
    // in the embedding component that is close to one.
    let delta = other - select(-at, at, cosine >= 0.0);
    let direction = delta - at * dot(at, delta);
    let sine = length(direction);
    let radius = params.radius;
    if cosine >= 0.0 {
        var enclosed = (2.0 / 3.0) * sine * sine * sine;
        if sine >= 0.05 {
            enclosed = atan2(sine, cosine) - sine * cosine;
        }
        let fraction = 1.0 - enclosed / PI;
        let softened = length(vec2(radius * sine, params.softening * cosine));
        return direction * (mass * fraction * (radius / softened) / (softened * softened));
    }
    let antipode = atan2(sine, -cosine);
    var ratio = (2.0 / 3.0 + antipode * antipode / 5.0) / PI;
    if antipode >= 0.05 {
        ratio = (antipode + sine * cosine) / (PI * sine * sine * sine);
    }
    return direction * ((mass / radius) / radius * ratio);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if index >= params.count { return; }
    let at = sources[index].at;
    var total = vec4(0.0);
    var cursor = 0u;
    while cursor < params.nodes.x {
        let node = nodes[cursor];
        if node.indices.w == 1u {
            for (var i = node.indices.x; i < node.indices.y; i++) {
                let j = order[i];
                if j != index {
                    let source = sources[j];
                    total += pair_force(at, source.at, source.mass.x);
                }
            }
            cursor += 1u;
        } else {
            let offset = at - clamp(at, node.low, node.high);
            let distance = dot(offset, offset);
            let softening = min(0.15, params.softening / params.radius);
            let smoothing = select(0.0, softening * softening, distance < 0.1);
            let diameter = node.properties.y;
            if node.properties.x > 0.0 && distance > 0.0 &&
                diameter * diameter < params.opening * params.opening * (distance + smoothing) {
                total += pair_force(at, node.center, node.properties.x);
                cursor = node.indices.z;
            } else {
                cursor += 1u;
            }
        }
    }
    acceleration[index] = total;
}
