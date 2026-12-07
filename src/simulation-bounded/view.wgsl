@group(0) @binding(2) var<storage, read> display_bodies: array<ClosedBody>;

fn render_tangent(at: vec4<f32>, v: vec4<f32>) -> vec4<f32> {
    return v - at * dot(at, v);
}

fn display_body(index: u32) -> DisplayBody {
    let closed = display_bodies[index];
    let kind = u32(closed.state.kind);
    let contact = select(closed.material.y, -closed.material.y, kind == BLACK_HOLE || kind == NEUTRON);
    var at = closed.at;
    var v = closed.velocity;
    var spin = closed.spin;
    let speed = length(v);
    if speed > 0.0 && p.prediction != 0.0 {
        let direction = v / speed;
        let angle = speed * p.prediction / p.universe_radius;
        let s = sin(angle);
        let c = cos(angle);
        let carried = c * direction - s * at;
        spin += dot(spin, direction) * (carried - direction);
        v = speed * carried;
        at = normalize(c * at + s * direction);
    }
    // The common stellar and magnetic appearance helpers only need the spin
    // magnitude. The actual tangent direction is kept in the display record.
    let material = Body(vec4(0.0, 0.0, 0.0, closed.material.x), vec4(0.0, 0.0, 0.0, contact),
        unpack_style(closed.state.style), vec3(length(spin), 0.0, 0.0), closed.state.auxiliary,
        kind, closed.material.w, closed.material.z, closed.state.activity);
    return DisplayBody(at, v, spin, material);
}

fn direction_view(direction: vec4<f32>) -> vec3<f32> {
    return vec3(dot(direction, p.right), dot(direction, p.down), dot(direction, p.forward));
}

fn body_view(at: vec4<f32>) -> vec3<f32> {
    let cosine = clamp(dot(p.camera, at), -1.0, 1.0);
    // Subtract the nearer pole to retain small angular differences in f32.
    let direction = render_tangent(p.camera, at - select(-p.camera, p.camera, cosine >= 0.0));
    let sine = length(direction);
    if sine <= 1e-12 { return vec3(0.0); }
    let distance = p.universe_radius * atan2(sine, cosine);
    return direction_view(direction) * (distance / sine);
}

fn sky_view(direction: vec3<f32>) -> vec3<f32> {
    // Move the fixed sky directions with the quaternion frame of the 3-sphere.
    // This stays continuous through both poles.
    let tangent = vec4(p.camera.w * direction + cross(p.camera.xyz, direction), -dot(p.camera.xyz, direction));
    return direction_view(tangent);
}

fn glyph_view(at: vec4<f32>, start: vec3<f32>, offset: vec4<f32>) -> vec3<f32> {
    let distance = length(offset);
    if distance <= 1e-12 { return start; }
    let angle = distance / p.universe_radius;
    return body_view(normalize(cos(angle) * at + sin(angle) * offset / distance));
}

fn glyph_axis(display: DisplayBody) -> vec4<f32> {
    let magnitude = length(display.spin);
    if magnitude > 1e-30 { return display.spin / magnitude; }
    let across = render_tangent(display.at, vec4(0.0, 1.0, 0.0, 0.0));
    if dot(across, across) > 1e-8 { return normalize(across); }
    return normalize(render_tangent(display.at, vec4(1.0, 0.0, 0.0, 0.0)));
}

fn glyph_cross(at: vec4<f32>, a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4(dot(at.yzw, cross(a.yzw, b.yzw)), -dot(at.xzw, cross(a.xzw, b.xzw)),
        dot(at.xyw, cross(a.xyw, b.xyw)), -dot(at.xyz, cross(a.xyz, b.xyz)));
}

fn dipole_side(at: vec4<f32>, axis: vec4<f32>) -> vec4<f32> {
    let look = render_tangent(at, p.camera);
    let side = glyph_cross(at, look, axis);
    if dot(side, side) > 1e-16 { return normalize(side); }
    let right = render_tangent(axis, render_tangent(at, p.right));
    if dot(right, right) > 1e-8 { return normalize(right); }
    return normalize(render_tangent(axis, render_tangent(at, p.down)));
}

@group(0) @binding(3) var<storage, read> lights: array<u32>;

fn light_view(index: u32) -> vec4<f32> {
    // The closed solver's light buffer keeps the event's position and step.
    let address = p.light_base + 5u * index;
    let stamp = lights[address];
    if stamp == 0u { return vec4(0.0); }
    let age = f32(p.step - stamp) / 30.0;
    let first_wave = p.probe_count + 16u * 32u;
    let wave = index >= first_wave;
    let duration = select(select(0.22, 0.085, index < p.probe_count), WAVE_TIME, wave);
    let life = max(0.0, 1.0 - age / duration);
    if life == 0.0 { return vec4(0.0); }
    let at = bitcast<vec4<f32>>(vec4(lights[address + 1u], lights[address + 2u], lights[address + 3u], lights[address + 4u]));
    var encoded_life = life;
    if wave {
        let first_merger = first_wave + CLOSED_SHOCK_SLOTS;
        var kind = SUPERNOVA_WAVE;
        if index >= first_merger {
            kind = HOLE_MERGER_WAVE + (index - first_merger) / CLOSED_MERGER_CLASS_SLOTS;
        }
        encoded_life = wave_stamp(kind, life);
    }
    return vec4(body_view(at), encoded_life);
}
