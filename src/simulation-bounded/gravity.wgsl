struct Node {
    low: vec4<f32>,
    high: vec4<f32>,
    moment: vec4<f32>,
    indices: vec4<u32>,
    properties: vec4<f32>,
}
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
        let softened = vec2(radius * sine, params.softening * cosine);
        let inverse = inverseSqrt(dot(softened, softened));
        return direction * (mass * fraction * (radius * inverse) * (inverse * inverse));
    }
    let antipode = atan2(sine, -cosine);
    var ratio = (2.0 / 3.0 + antipode * antipode / 5.0) / PI;
    if antipode >= 0.05 {
        ratio = (antipode + sine * cosine) / (PI * sine * sine * sine);
    }
    return direction * ((mass / radius) / radius * ratio);
}

fn tree_force(index: u32, at: vec4<f32>) -> vec4<f32> {
    var total = vec4(0.0);
    let softening = min(0.15, params.softening / params.radius);
    let opening = params.opening * params.opening;
    var cursor = 1u;
    while cursor < params.nodes.x {
        let node = nodes[cursor];
        let skip = node.indices.z;
        if node.properties.x == 0.0 { cursor = skip; continue; }
        let offset = at - clamp(at, node.low, node.high);
        let distance = dot(offset, offset);
        let smoothing = select(0.0, softening * softening, distance < 0.1);
        let diameter = node.properties.y;
        if node.properties.w > 0.0 && distance > 0.0 &&
            diameter * diameter < opening * (distance + smoothing) {
            total += pair_force(at, node.moment * node.properties.w, node.properties.x);
            cursor = skip;
        } else if cursor >= params.spatial.x {
            for (var i = node.indices.x; i < node.indices.y; i++) {
                let j = order[i];
                if j != index {
                    total += pair_force(at, output[i].at, output[i].material.x);
                }
            }
            cursor = skip;
        } else {
            cursor *= 2u;
        }
    }
    return total;
}
