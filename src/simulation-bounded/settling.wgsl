const SETTLING_RANGE = 1.25;

fn settling_material(body: ClosedBody) -> bool {
    return body.state.kind == GAS || (body.state.kind == STAR && body.state.activity < 0.0);
}

// Store the square root of normalized specific heat to preserve small
// values in half precision. Contact history is a decaying count.
fn thermal_state(body: ClosedBody) -> vec2<f32> {
    let stored = unpack2x16float(body.state.auxiliary);
    return vec2(stored.x * stored.x * (params.matter.x / params.matter.y), stored.y);
}

fn pack_thermal(sample: vec2<f32>) -> u32 {
    let root = sqrt(clamp(sample.x * (params.matter.y / params.matter.x), 0.0, 65504.0));
    return pack2x16float(vec2(select(0.0, root, root >= 4e-6), select(0.0, min(4.0, sample.y), sample.y >= 0.01)));
}

fn binding_speed2(mass: f32, separation: f32) -> f32 {
    return 2.0 * mass / max(length(vec2(separation, params.softening)), 1e-10);
}

fn cooled_for_capture(heat_a: f32, heat_b: f32, speed2: f32, mass: f32, distance: f32) -> bool {
    // Leave a binding margin for unresolved thermal motion.
    return speed2 + 4.0 * max(heat_a, heat_b) <= 0.8 * binding_speed2(mass, distance);
}

fn rotational_energy(spin: vec4<f32>, moment: f32) -> f32 {
    return 0.5 * dot(spin, spin) / moment;
}

fn settle_contact(a0: ClosedBody, b0: ClosedBody, normal: vec4<f32>, distance: f32,
    time_left: f32, crowded: bool, capture: bool) -> Pair {
    // Both bodies are already in the center-of-mass tangent frame.
    var a = a0;
    var b = b0;
    let mass = a.material.x + b.material.x;
    let share = b.material.x / mass;
    let reduced = a.material.x * share;
    let velocity = mix(a.velocity, b.velocity, share);
    let relative = b.velocity - a.velocity;
    let speed2 = dot(relative, relative);
    let along = dot(relative, normal);
    let radii = a.material.y + b.material.y;
    let heat_a = thermal_state(a);
    let heat_b = thermal_state(b);
    let initial_heat = mix(heat_a.x, heat_b.x, share);
    let history = max(heat_a.y, heat_b.y);
    let orbital = reduced * distance * cross4(a.at, normal, relative);
    let ia = inertia(a);
    let ib = inertia(b);
    let rotation = rotational_energy(a.spin, ia) + rotational_energy(b.spin, ib);
    let incoming = 0.5 * reduced * speed2;
    if mass <= params.matter.w && cooled_for_capture(heat_a.x, heat_b.x, speed2, mass, max(distance, radii)) {
        var product = merge(a, b, a.at, velocity, a.spin + b.spin + orbital);
        if a.state.kind == GAS && b.state.kind == GAS {
            product.state.kind = GAS;
            product.state.activity = mix(a.state.activity, b.state.activity, share);
            product.state.style = a.state.style;
            product = resize(product);
        }
        let remaining = incoming + rotation - rotational_energy(product.spin, inertia(product));
        if remaining >= 0.0 && length(product.spin) <= spin_limit(product) {
            product.state.auxiliary = pack_thermal(vec2(initial_heat + remaining / mass, history));
            b.material.x = 0.0;
            return Pair(drift(product, time_left), b);
        }
    }

    let gap = max(distance, 1.002 * radii);
    var axis = normal;
    if dot(normal, normal) <= 0.5 { axis = perpendicular(a.at, vec4(0.0)); }
    if capture {
        // An extended encounter must earn a merger. If the spin or energy
        // budget rules it out, carry both trajectories through the encounter.
        return Pair(drift(place(a, -distance * share * axis), time_left),
            drift(place(b, distance * (1.0 - share) * axis), time_left));
    }
    let restitution = mix(0.45, 0.15, min(history / 3.0, 1.0));
    let radial = max(along, -restitution * along) * axis;
    let lateral = (relative - along * normal) * (distance / gap);
    var outgoing = radial + lateral;
    var final_rotation = rotation;
    // Transfer a small part of the orbital angular momentum to spin
    // only when the lost motion can pay the rotational energy cost.
    let slip = 0.08 * lateral;
    let torque = reduced * gap * cross4(a.at, axis, slip);
    let spin_a = a.spin + (ia / (ia + ib)) * torque;
    let spin_b = b.spin + (ib / (ia + ib)) * torque;
    let spun_energy = rotational_energy(spin_a, ia) + rotational_energy(spin_b, ib);
    let slowed = outgoing - slip;
    if spun_energy + 0.5 * reduced * dot(slowed, slowed) <= incoming + rotation
        && length(spin_a) <= spin_limit(a) && length(spin_b) <= spin_limit(b) {
        a.spin = spin_a;
        b.spin = spin_b;
        outgoing = slowed;
        final_rotation = spun_energy;
    }
    let dissipation = max(0.0, incoming - 0.5 * reduced * dot(outgoing, outgoing) + rotation - final_rotation) / mass;
    let contact = select(0.0, 1.0, crowded && along < 0.0);
    a.state.auxiliary = pack_thermal(heat_a + vec2(dissipation, contact));
    b.state.auxiliary = pack_thermal(heat_b + vec2(dissipation, contact));
    a.velocity = velocity - share * outgoing;
    b.velocity = velocity + (1.0 - share) * outgoing;
    return Pair(drift(place(a, -gap * share * axis), time_left),
        drift(place(b, gap * (1.0 - share) * axis), time_left));
}
