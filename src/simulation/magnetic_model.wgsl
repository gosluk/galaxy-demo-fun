// Spin sets the field axis and enhances a bounded, kind-specific field.
fn spin_fraction(body: Body, radius: f32) -> f32 {
    let breakup = breakup_angular_momentum(body.position_mass.w, radius);
    return min(1.0, length(body.spin) / max(breakup, 1e-30));
}

fn spin_axis(body: Body) -> vec3<f32> {
    let magnitude = length(body.spin);
    if magnitude <= 1e-30 { return vec3(0.0, 1.0, 0.0); }
    return body.spin / magnitude;
}

fn stellar_moment(body: Body) -> vec3<f32> {
    return spin_axis(body) * spin_fraction(body, body.base_radius);
}

fn black_hole_spin_fraction(body: Body) -> f32 {
    let limit = black_hole_spin_limit(body.position_mass.w, body.base_radius);
    return min(1.0, length(body.spin) / max(limit, 1e-30));
}

fn compact_field_strength(body: Body) -> f32 {
    if body.kind == NEUTRON {
        let rotation = spin_fraction(body, body.base_radius);
        return 12.0 * (0.45 + 0.55 * rotation) * (1.0 + 3.0 * body.activity);
    }
    if body.kind == BLACK_HOLE && body.activity > 0.0 {
        let rotation = black_hole_spin_fraction(body);
        return 10.0 * body.activity * (0.25 + 0.75 * rotation);
    }
    return 0.0;
}

fn black_hole_field_twist(body: Body) -> f32 {
    return 0.65 * black_hole_spin_fraction(body);
}

fn dipole_field(axis: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    return 3.0 * dot(axis, normal) * normal - axis;
}

fn dipole_gradient(a: vec3<f32>, b: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let a_along = dot(a, normal);
    let b_along = dot(b, normal);
    return a_along * b + b_along * a + (dot(a, b) - 5.0 * a_along * b_along) * normal;
}
