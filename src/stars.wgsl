struct Params {
    yaw: f32,
    pitch: f32,
    prediction: f32,
    star_count: u32,
    viewport: vec2<f32>,
    camera: vec4<f32>,
}
struct Particle {
    position_mass: vec4<f32>,
    velocity: vec4<f32>,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> appearance: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> particles: array<Particle>;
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
    let appearance_count = arrayLength(&appearance);
    let background = instance >= p.star_count && instance < appearance_count;
    let scale = min(p.viewport.x / 960.0, p.viewport.y / 640.0);
    var scene: vec3<f32>;
    var color: vec3<f32>;
    var size: f32;
    if instance >= appearance_count {
        let light = lights[instance - appearance_count];
        if light.w <= 0.0 { return hidden(); }
        scene = light.xyz - p.camera.xyz;
        color = vec3(2.2, 1.7, 1.05) * min(1.0, light.w * 12.0);
        size = 2.2 * scale;
    } else if background {
        let style = appearance[instance];
        // Background stars represent directions at infinity.
        scene = style.xyz;
        color = vec3(0.47, 0.59, 0.86) * style.w;
        size = 1.5;
    } else {
        let style = appearance[instance];
        let particle = particles[instance];
        scene = particle.position_mass.xyz + particle.velocity.xyz * p.prediction - p.camera.xyz;
        color = style.xyz * style.w;
        size = select(1.5, 2.4, style.w > 0.45) * scale;
    }

    let cx = scene.x * cos(p.yaw) - scene.z * sin(p.yaw);
    let cz = scene.x * sin(p.yaw) + scene.z * cos(p.yaw);
    let cy = scene.y * cos(p.pitch) - cz * sin(p.pitch);
    let camera_z = scene.y * sin(p.pitch) + cz * cos(p.pitch);
    if camera_z <= select(0.05, 0.0, background) {
        return hidden();
    }
    let corner = corners[vertex];
    let projected = vec2(cx, cy) * (1160.0 * scale / p.viewport);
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
