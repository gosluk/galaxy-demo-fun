struct Params {
    right: vec4<f32>,
    down: vec4<f32>,
    forward: vec4<f32>,
    camera: vec4<f32>,
    viewport: vec2<f32>,
    clip_per_unit: vec2<f32>,
    prediction: f32,
    sprite_scale: f32,
    body_count: u32,
    sky_count: u32,
    inverse_reference_radius: f32,
    probe_count: u32,
    magnetic_strength: f32,
    universe_radius: f32,
    light_base: u32,
    step: u32,
}
@group(0) @binding(0) var<uniform> p: Params;

const BODY_NEAR_PLANE = 0.05;

fn world_to_view(offset: vec3<f32>) -> vec3<f32> {
    return vec3(dot(offset, p.right.xyz), dot(offset, p.down.xyz), dot(offset, p.forward.xyz));
}

struct DisplayBody {
    at: vec4<f32>,
    velocity: vec4<f32>,
    spin: vec4<f32>,
    material: Body,
}
