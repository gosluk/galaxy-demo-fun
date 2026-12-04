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
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> sky: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bodies: array<Body>;
@group(0) @binding(3) var<storage, read> lights: array<vec4<f32>>;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec3<f32>,
}

fn hidden() -> VertexOut {
    return VertexOut(vec4(2.0, 2.0, 0.0, 1.0), vec2(0.0), vec3(0.0));
}

@vertex
fn vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> VertexOut {
    var corners = array<vec2<f32>, 6>(
        vec2(-1., -1.), vec2(1., -1.), vec2(-1., 1.),
        vec2(-1., 1.), vec2(1., -1.), vec2(1., 1.),
    );
    let first_light = p.body_count + p.sky_count;
    let background = instance >= p.body_count && instance < first_light;
    var scene: vec3<f32>;
    var color: vec3<f32>;
    var size: f32;
    if instance >= first_light {
        let light = lights[instance - first_light];
        if light.w <= 0.0 { return hidden(); }
        scene = light.xyz - p.camera.xyz;
        color = vec3(2.2, 1.7, 1.05) * min(1.0, light.w * 12.0);
        size = 2.2 * p.sprite_scale;
    } else if background {
        let style = sky[instance - p.body_count];
        // Background stars represent directions at infinity.
        scene = style.xyz;
        color = vec3(0.47, 0.59, 0.86) * style.w;
        size = 1.5;
    } else {
        let body = bodies[instance];
        // A glowing object needs positive mass and a positive stellar radius.
        if body.position_mass.w <= 0.0 || body.velocity_radius.w <= 0.0 { return hidden(); }
        scene = body.position_mass.xyz + body.velocity_radius.xyz * p.prediction - p.camera.xyz;
        let style = body.appearance;
        let visual_scale = clamp(sqrt(body.velocity_radius.w * p.inverse_reference_radius), 0.75, 1.4);
        color = style.xyz * style.w;
        size = select(1.5, 2.4, style.w > 0.45) * p.sprite_scale * visual_scale;
    }

    let camera_xy = vec2(dot(scene, p.right.xyz), dot(scene, p.down.xyz));
    let camera_z = dot(scene, p.forward.xyz);
    if camera_z <= select(0.05, 0.0, background) {
        return hidden();
    }
    let corner = corners[vertex];
    let projected = camera_xy * p.clip_per_unit;
    let extent = 2.0 * size / p.viewport;
    if any(abs(projected) > (vec2(1.0) + extent) * camera_z) {
        return hidden();
    }
    let clip = (projected / camera_z + corner * extent) * vec2(1.0, -1.0);
    return VertexOut(vec4(clip, 0.0, 1.0), corner, color);
}

@fragment
fn fs(in: VertexOut) -> @location(0) vec4<f32> {
    let glow = max(0.0, 1.0 - length(in.uv));
    return vec4(in.color * glow * glow * 0.85, 1.0);
}
