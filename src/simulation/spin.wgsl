struct PairSpin {
    first: vec3<f32>,
    second: vec3<f32>,
    inertia: vec2<f32>,
}

fn moment_of_inertia(mass: f32, radius: f32) -> f32 {
    // Effective solid sphere inertia, using the capture radius for a black hole.
    return 0.4 * mass * radius * radius;
}

fn surface_slip(spin: PairSpin, arms: vec2<f32>, normal: vec3<f32>, relative: vec3<f32>) -> vec3<f32> {
    let rolling = spin.first * (arms.x / spin.inertia.x) + spin.second * (arms.y / spin.inertia.y);
    return relative - normal * dot(relative, normal) - cross(rolling, normal);
}

fn rotational_velocity(
    offsets: array<vec3<f32>, 3>, masses: vec3<f32>, angular: vec3<f32>, orbital_budget_twice: f32,
) -> vec3<f32> {
    let magnitude = length(angular);
    if magnitude == 0.0 { return vec3(0.0); }
    let axis = angular / magnitude;
    let a = cross(axis, offsets[0]);
    let b = cross(axis, offsets[1]);
    let c = cross(axis, offsets[2]);
    let inertia = dot(masses, vec3(dot(a, a), dot(b, b), dot(c, c)));
    let rate = min(0.4 * magnitude / inertia, sqrt(orbital_budget_twice / inertia));
    return axis * rate;
}
