@group(0) @binding(2) var<storage, read> display_bodies: array<Body>;

fn display_body(index: u32) -> DisplayBody {
    let body = display_bodies[index];
    let at = body.position_mass.xyz + body.velocity_radius.xyz * p.prediction;
    return DisplayBody(vec4(at, 0.0), vec4(body.velocity_radius.xyz, 0.0), vec4(body.spin, 0.0), body);
}

fn body_view(at: vec4<f32>) -> vec3<f32> {
    return world_to_view(at.xyz - p.camera.xyz);
}

fn sky_view(direction: vec3<f32>) -> vec3<f32> {
    return world_to_view(direction);
}

fn glyph_view(at: vec4<f32>, start: vec3<f32>, offset: vec4<f32>) -> vec3<f32> {
    return start + world_to_view(offset.xyz);
}

fn glyph_axis(display: DisplayBody) -> vec4<f32> {
    let magnitude = length(display.spin);
    if magnitude <= 1e-30 { return vec4(0.0, 1.0, 0.0, 0.0); }
    return display.spin / magnitude;
}

fn glyph_cross(at: vec4<f32>, a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4(cross(a.xyz, b.xyz), 0.0);
}

fn dipole_side(at: vec4<f32>, axis: vec4<f32>) -> vec4<f32> {
    let across = cross(p.forward.xyz, axis.xyz);
    return vec4(normalize(select(p.right.xyz, across, dot(across, across) > 1e-8)), 0.0);
}

@group(0) @binding(3) var<storage, read> lights: array<vec4<f32>>;

fn light_view(index: u32) -> vec4<f32> {
    let light = lights[index];
    return vec4(world_to_view(light.xyz - p.camera.xyz), light.w);
}
