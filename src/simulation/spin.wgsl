struct PairSpin {
    first: vec3<f32>,
    second: vec3<f32>,
    inertia: vec2<f32>,
}

fn moment_of_inertia(mass: f32, radius: f32) -> f32 {
    // Effective solid sphere inertia, using the capture radius for a black hole.
    return 0.4 * mass * radius * radius;
}

fn limited_vector(vector: vec3<f32>, limit: f32) -> vec3<f32> {
    let magnitude = length(vector);
    if magnitude <= limit { return vector; }
    return vector * (limit / magnitude);
}

fn breakup_angular_momentum(mass: f32, radius: f32) -> f32 {
    return 0.4 * mass * sqrt(mass * radius);
}

fn black_hole_spin_limit(mass: f32, horizon: f32) -> f32 {
    // Kerr angular-momentum limit in the model units (G = 1), expressed
    // using the nonrotating horizon R = 2M/c².
    return mass * sqrt(0.5 * mass * horizon);
}

fn surface_motion(spin: vec3<f32>, arm: f32, inertia: f32, speed_limit: f32) -> vec3<f32> {
    // Limit the effective contact speed before dividing by a tiny inertia.
    // Keep the stored angular momentum for the conservation calculation.
    let inertia_per_arm = max(inertia / arm, 1e-30);
    return limited_vector(spin, speed_limit * inertia_per_arm) / inertia_per_arm;
}

fn surface_slip(spin: PairSpin, arms: vec2<f32>, normal: vec3<f32>, relative: vec3<f32>) -> vec3<f32> {
    let speed_limit = max(0.004, 2.0 * length(relative));
    let rolling = surface_motion(spin.first, arms.x, spin.inertia.x, speed_limit)
        + surface_motion(spin.second, arms.y, spin.inertia.y, speed_limit);
    return relative - normal * dot(relative, normal) - cross(rolling, normal);
}

fn rotational_velocity(
    offsets: array<vec3<f32>, 3>, masses: vec3<f32>, angular: vec3<f32>, orbital_budget_twice: f32,
) -> vec3<f32> {
    let magnitude = length(angular);
    if magnitude == 0.0 || orbital_budget_twice <= 0.0 { return vec3(0.0); }
    let axis = angular / magnitude;
    let a = cross(axis, offsets[0]);
    let b = cross(axis, offsets[1]);
    let c = cross(axis, offsets[2]);
    let inertia = dot(masses, vec3(dot(a, a), dot(b, b), dot(c, c)));
    if inertia <= 0.0 { return vec3(0.0); }
    let rate = min(0.4 * magnitude / inertia, sqrt(orbital_budget_twice / inertia));
    return axis * rate;
}
