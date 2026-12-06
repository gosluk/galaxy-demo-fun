fn crossed(previous: f32, next: f32) -> bool {
    let threshold = stellar_radius(0.08 * params.matter.x);
    return min(previous, next) <= threshold && max(previous, next) >= threshold;
}

fn reserve(count: u32) -> u32 {
    loop {
        let used = atomicLoad(&counters.added);
        if used + count > params.nodes.z - params.count { return EMPTY; }
        let allocated = atomicCompareExchangeWeak(&counters.added, used, used + count);
        if allocated.exchanged { return params.count + used; }
    }
    return EMPTY;
}

fn random(seed: u32) -> f32 {
    var n = seed ^ (seed >> 16u);
    n *= 0x7feb352du;
    n ^= n >> 15u;
    n *= 0x846ca68bu;
    n ^= n >> 16u;
    return f32(n >> 8u) / 16777216.0;
}

fn random_axis(at: vec4<f32>, seed: u32) -> vec4<f32> {
    let z = 2.0 * random(seed) - 1.0;
    let az = 2.0 * PI * random(seed ^ 0x995c2a17u);
    let first = perpendicular(at, vec4(0.0));
    let second = perpendicular(at, first);
    let last = cross4(at, first, second);
    return z * first + sqrt(max(0.0, 1.0 - z * z)) * (cos(az) * second + sin(az) * last);
}

fn ejected(parent: ClosedBody, kind: f32, mass: f32, hydrogen: f32, activity: f32, style: vec4<f32>) -> ClosedBody {
    var child = parent;
    child.material.x = mass;
    child.material.w = hydrogen;
    child.state = ClosedState(activity, kind, pack_style(style), 0u);
    return resize(child);
}

fn jet(hole: ClosedBody, seed: u32) -> ClosedBody {
    let mass = hole.material.x;
    let spin = length(hole.spin);
    let growth = min(2.0 * (mass / (20.0 * params.matter.x) - 1.0), log2(18.0 / 0.002));
    let chance = 1.0 - exp(-params.rules.z * 0.002 * exp2(growth));
    if random(seed) >= chance || spin <= 1e-30 { return hole; }
    let mass_target = select(0.13, 0.25 * 0.13, params.profiles.x == 1u) * params.matter.x;
    let remaining = mass - min(0.01 * mass, max(mass_target, mass * 6e-8));
    let emitted = mass - remaining;
    if emitted <= 0.0 { return hole; }
    let index = reserve(1u);
    if index == EMPTY { return hole; }

    let pole = select(hole.spin / spin, -hole.spin / spin, random(seed ^ 0xa511e9b3u) < 0.5);
    let tangent = perpendicular(hole.at, pole);
    let bitangent = cross4(hole.at, pole, tangent);
    let azimuth = 2.0 * PI * random(seed ^ 0x63d83595u);
    let cosine = mix(0.93969262, 1.0, sqrt(random(seed ^ 0x9d2c5680u)));
    let ray = unit(pole * cosine + sqrt(max(0.0, 1.0 - cosine * cosine))
        * (cos(azimuth) * tangent + sin(azimuth) * bitangent));
    var child = ejected(hole, STAR, emitted, 1.0, -2.0, vec4(1.0, 0.52, 0.33, select(2.2, select(10.0, 12.0, params.profiles.x == 2u), params.profiles.x != 0u)));
    let fraction = emitted / mass;
    let gap = ray * (1.10 * (hole.material.y + child.material.y));
    let sample = random(seed ^ 0x27d4eb2fu);
    let softened = length(vec2(hole.material.y, params.softening));
    let speed = select(sqrt(2.0 * mass / max(softened, 1e-10)) * mix(1.16, 1.62, sample),
        sqrt(2.0 * mass / max(hole.material.y, 1e-10)) * mix(3.5, 7.5, sample), params.profiles.x == 0u);
    let launch = speed * ray;
    child.spin = hole.spin * min(fraction, inertia(child) / inertia(hole));
    child.velocity += launch * (1.0 - fraction);
    output[index] = place(child, gap * (1.0 - fraction));
    var parent = hole;
    parent.material.x = remaining;
    parent = resize(parent);
    parent.spin -= child.spin;
    parent.velocity -= launch * fraction;
    parent.state.auxiliary = select(0u, 1u, crossed(hole.material.z, parent.material.z));
    return place(parent, -gap * fraction);
}

fn supernova(star: ClosedBody, seed: u32) -> ClosedBody {
    // Allocate paired ejecta. A crowded simulation can use fewer parcels.
    var count = min(2048u, params.nodes.z - params.count - atomicLoad(&counters.added));
    count = count & ~1u;
    var first = EMPTY;
    while count >= 2u {
        first = reserve(count);
        if first != EMPTY { break; }
        count = (count / 2u) & ~1u;
    }
    if first == EMPTY { return star; }
    supernova_light(star.at, seed);

    let mass = star.material.x;
    let core = mass * 0.52;
    let ejecta = mass - core;
    let parcel = ejecta / f32(count);
    let shell = max(32.0 * params.matter.y, 3.0 * star.material.y);
    let speed = max(0.004, sqrt(2.0 * mass / length(vec2(shell, params.softening))));
    let kind = compact_kind(core);
    let field = select(0.0, 1.0 - exp(-ejecta / params.matter.x), kind == HOLE);
    var remnant = ejected(star, kind, core, 0.0, field, vec4(0.0));
    remnant.spin = limit(star.spin, spin_limit(remnant));
    let parcel_spin = (star.spin - remnant.spin) / f32(count);

    for (var i = 0u; i < count; i++) {
        let mix_seed = seed ^ ((i / 2u) * 0xd1b54a35u);
        let direction = random_axis(star.at, mix_seed) * select(1.0, -1.0, (i & 1u) == 1u);
        let spread = 0.97 + 0.06 * random(mix_seed ^ 0x94d049bbu);
        let lever = direction * (shell * spread);
        let turn = limit(cross4(star.at, parcel_spin, lever) / max(1e-30, parcel * dot(lever, lever)), 0.5 * speed);
        var gas = ejected(star, GAS, parcel, 1.0, 1.0, vec4(1.0, 0.45, 0.22, 1.0));
        gas.spin = parcel_spin - parcel * cross4(star.at, lever, turn);
        gas.velocity += speed * spread * direction + turn;
        output[first + i] = place(gas, lever);
    }
    return remnant;
}

fn horizon_burst(hole: ClosedBody, seed: u32) -> ClosedBody {
    let count = 4096u;
    let first = reserve(count - 1u);
    if first == EMPTY { return hole; }
    impact_flash(hole.at, seed);
    let mass = hole.material.x / f32(count);
    var child = ejected(hole, STAR, mass, 1.0, -2.0, vec4(1.0, 0.9, 0.8, 6.0));
    let shell = max(4.0 * hole.material.z, 128.0 * child.material.y);
    let speed = 1.5 * sqrt(2.0 * hole.material.x / length(vec2(shell, params.softening)));
    let spin = length(hole.spin);
    let axis = spin_axis(hole);
    let axis_side = perpendicular(hole.at, axis);
    var representative = child;
    for (var i = 0u; i < count; i++) {
        let hash = seed ^ ((i / 2u) * 0xd1b54a35u);
        let sign = select(1.0, -1.0, (i & 1u) != 0u);
        let direction = sign * random_axis(hole.at, hash);
        let spread = 0.85 + 0.30 * random(hash ^ 0x325daeb5u);
        child.spin = spin * sign * random_axis(hole.at, hash ^ 0x7923bc5du);
        if i >= count - 2u {
            child.spin = spin * (0.5 * axis + sign * 0.8660254 * axis_side);
        }
        child.velocity = hole.velocity + speed * spread * direction;
        let daughter = place(child, direction * (shell * spread));
        if i == 0u { representative = daughter; } else { output[first + i - 1u] = daughter; }
    }
    return representative;
}

@compute @workgroup_size(64)
fn evolve(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = slot(id, groups);
    if i >= params.count { return; }
    var body = output[i];
    if body.material.x <= 0.0 || body.material.y <= 0.0 { return; }
    let dt = params.rules.z;
    let seed = i * 0x9e3779b9u ^ params.nodes.w * 0xd1b54a35u;
    if params.rules.w != 0.0 && settling_material(body) && body.state.auxiliary != 0u {
        let heat = thermal_state(body);
        // Repeated contacts approximate a denser, more efficiently radiating
        // parcel. The independent collision history still decays gradually.
        let cooling_time = mix(0.6, 0.14, smoothstep(1.5, 4.0, heat.y));
        body.state.auxiliary = pack_thermal(heat * exp(-dt / vec2(cooling_time, 1.8)));
    }
    if body.state.kind == HOLE {
        body.state.activity = max(0.0, body.state.activity - dt / 45.0);
        if body.state.auxiliary == 1u {
            body.state.auxiliary = 2u;
        } else if body.state.auxiliary == 2u || body.material.z == stellar_radius(0.08 * params.matter.x) {
            body = horizon_burst(body, seed);
        } else {
            var packets = 1u;
            if params.profiles.x == 1u { packets = 5u; }
            if params.profiles.x == 2u { packets = 24u; }
            for (var packet = 0u; packet < packets; packet++) {
                body = jet(body, seed ^ (packet * 0x94d049bbu));
                if body.state.auxiliary != 0u { break; }
            }
        }
    } else if body.state.kind == GAS {
        body.state.activity = max(0.0, body.state.activity - dt / 9.0);
        // Gas settling uses the local converging-neighbor rate measured by choose.
        let condition = body.material.x > 0.20 * params.matter.x && body.state.activity < 0.25;
        let collapse = choices[i].gas_rate;
        let can_form = select(body.material.x >= 0.08 * params.matter.x,
            condition && random(seed) < 1.0 - exp(-dt * collapse), params.profiles.z != 0u);
        let cooled = params.rules.w == 0.0 || thermal_state(body).x <= 0.1 * binding_speed2(body.material.x, body.material.y);
        if can_form && cooled && body.material.x <= params.matter.w {
            body = ejected(body, STAR, body.material.x, body.material.w, 0.0, unpack_style(body.state.style));
        }
    } else if body.state.kind == STAR {
        if body.state.activity < 0.0 {
            body.state.activity = min(-1.0, body.state.activity + dt / 9.0);
        } else if body.material.x > 0.20 * params.matter.x {
            let ratio = min(body.material.x, params.matter.w) / params.matter.x;
            let rate = 0.72 * pow(ratio, select(1.5, 2.4, ratio < 1.0)) / params.rules.x;
            // Batch losses that would individually round away in f32.
            let interval = u32(clamp(ceil(1e-7 / max(1e-20, dt * rate)), 1.0, 65536.0));
            if params.nodes.w % interval == interval - 1u {
                body.material.w = max(0.0, body.material.w - dt * f32(interval) * rate);
                body = resize(body);
            } else if body.material.w != 0.0 {
                return;
            }
            if body.material.w == 0.0 { body = supernova(body, seed); }
        } else {
            return;
        }
    } else {
        return;
    }
    output[i] = body;
}
