fn ripple_radius(life: f32) -> f32 {
    let age = 1.0 - life;
    return LOCAL_EFFECT_RADIUS * (0.016 + age * (0.20 + 0.784 * age));
}

@vertex
fn ripple_vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) index: u32) -> VertexOut {
    let light = light_view(index);
    if light.w >= 0.0 { return hidden(); }
    let life = wave_life(light.w);
    return wave_vertex(vertex, light.xyz, ripple_radius(life), life, wave_kind(light.w));
}

fn band(distance: f32, center: f32, aa: f32) -> f32 {
    return 1.0 - smoothstep(0.01, 0.027 + aa, abs(distance - center));
}

@fragment
fn ripple_fs(in: VertexOut) -> @location(0) vec4<f32> {
    let ray = normalize(vec3(in.uv, 1.0));
    let radius = ripple_radius(in.life);
    let miss = length(cross(in.color, ray)) / radius;
    // Screen-space derivatives point away from the projected source and
    // account for aspect ratio and perspective at the rim.
    let gradient = vec2(dpdx(miss), dpdy(miss));
    let aa = min(0.04, 0.5 * (abs(gradient.x) + abs(gradient.y)));
    let far_hit = dot(in.color, ray) + radius * sqrt(max(0.0, 1.0 - miss * miss));
    if miss >= 1.0 || far_hit * ray.z <= BODY_NEAR_PLANE { return vec4(0.0); }

    let leading = band(miss, 0.94, aa);
    let middle = band(miss, 0.835, aa);
    let trailing = band(miss, 0.73, aa);
    let strength = in.life * smoothstep(0.0, 0.10, 1.0 - in.life);
    let direction = gradient * inverseSqrt(max(dot(gradient, gradient), 1e-12));
    let offset = 9.0 * direction * strength * (leading - 0.75 * middle + 0.35 * trailing);
    let glow = 0.24 * strength * (leading + 0.46 * middle + 0.23 * trailing);
    let neutron = in.kind == NEUTRON_MERGER_WAVE;
    // RG stores signed displacement in pixels. B and A accumulate each tint.
    return vec4(offset, select(glow, 0.0, neutron), select(0.0, glow, neutron));
}
