// Visual radius only; ejecta and remnant physics use separate simulation rules.
// Keep the expanding shell compact so explosions do not wash across the scene.
const SUPERNOVA_VISUAL_SCALE: f32 = 0.25;

fn shockwave_radius(life: f32, pressure_driven: bool) -> f32 {
    let age = 1.0 - life;
    if pressure_driven { return LOCAL_EFFECT_RADIUS * (0.006 + age * (0.24 + 0.754 * age)); }
    return SUPERNOVA_VISUAL_SCALE * (0.025 + age * (8.0 + 56.0 * age));
}

fn wave_vertex(vertex: u32, center: vec3<f32>, radius: f32, life: f32, kind: u32) -> VertexOut {
    if center.z + radius <= BODY_NEAR_PLANE { return hidden(); }

    var lo = vec2(-1.0);
    var hi = vec2(1.0);
    if center.z - radius > BODY_NEAR_PLANE {
        let screen_center = center.xy / center.z;
        // Conservative projected box. Near-plane crossings instead use the
        // viewport so the shell still renders when the camera is inside it.
        let extent = radius * (vec2(1.0) + abs(screen_center)) / (center.z - radius);
        lo = max(lo, (screen_center - extent) * p.clip_per_unit);
        hi = min(hi, (screen_center + extent) * p.clip_per_unit);
        if any(lo >= hi) { return hidden(); }
    }
    let corner = vec2(f32(vertex & 1u), f32(vertex >> 1u));
    let clip = mix(lo, hi, corner);
    return VertexOut(vec4(clip.x, -clip.y, 0.0, 1.0),
        clip / p.clip_per_unit, center, kind, life);
}

fn visible_chord(midpoint: f32, half_length: f32, near: f32) -> f32 {
    return max(0.0, midpoint + half_length - max(near, midpoint - half_length));
}

fn shockwave_opacity(view_plane: vec2<f32>, center: vec3<f32>, life: f32, pressure_driven: bool) -> f32 {
    let ray = normalize(vec3(view_plane, 1.0));
    let radius = shockwave_radius(life, pressure_driven);
    let perpendicular = cross(center, ray);
    let miss_sq = dot(perpendicular, perpendicular);
    if miss_sq >= radius * radius { return 0.0; }

    // Subtract the hollow interior from the ray's path through the sphere.
    // The longer path at grazing angles naturally gives a brighter rim.
    let inner_radius = 0.975 * radius;
    let midpoint = dot(center, ray);
    let near = BODY_NEAR_PLANE / ray.z;
    let outer = visible_chord(midpoint, sqrt(radius * radius - miss_sq), near);
    let inner = visible_chord(midpoint, sqrt(max(0.0, inner_radius * inner_radius - miss_sq)), near);
    let opacity = clamp(2.2 * (outer - inner) / radius, 0.0, 1.0);
    return opacity * life * life;
}
