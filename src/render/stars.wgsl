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
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> sky: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bodies: array<Body>;
@group(0) @binding(3) var<storage, read> lights: array<vec4<f32>>;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) color: vec3<f32>,
    @location(2) @interpolate(flat) kind: u32,
    @location(3) @interpolate(flat) life: f32,
}

const STAR = 0u;
const SKY = 1u;
const SPARK = 2u;
const IMPACT = 3u;
const HOLE = 4u;
const GAS = 5u;

fn hidden() -> VertexOut {
    return VertexOut(vec4(2.0, 2.0, 0.0, 1.0), vec2(0.0), vec3(0.0), STAR, 0.0);
}

fn stellar_color(heat: f32) -> vec3<f32> {
    let red = vec3(1.0, 0.022, 0.009);
    let orange = vec3(1.0, 0.20, 0.025);
    let gold = vec3(1.0, 0.60, 0.25);
    let warm = mix(red, orange, smoothstep(0.04, 0.44, heat));
    let hot = mix(warm, gold, smoothstep(0.36, 0.69, heat));
    return mix(hot, vec3(1.0), smoothstep(0.74, 0.98, heat));
}

@vertex
fn vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> VertexOut {
    let first_light = p.body_count + p.sky_count;
    let background = instance >= p.body_count && instance < first_light;
    var scene: vec3<f32>;
    var color: vec3<f32>;
    var size: f32;
    var kind = STAR;
    var life = 0.0;
    var world_radius = 0.0;
    if instance >= first_light {
        let index = instance - first_light;
        let light = lights[index];
        if light.w <= 0.0 { return hidden(); }
        scene = light.xyz - p.camera.xyz;
        life = light.w;
        if index < p.probe_count {
            kind = SPARK;
            color = vec3(1.0, 0.67, 0.31) * (0.65 * life);
            size = 2.2;
        } else {
            kind = IMPACT;
            color = vec3(1.0, 0.73, 0.025);
            size = mix(14.0, 9.0, life);
        }
    } else if background {
        kind = SKY;
        let style = sky[instance - p.body_count];
        // Background stars represent directions at infinity.
        scene = style.xyz;
        color = vec3(0.38, 0.55, 1.0) * (0.42 * style.w);
        size = 1.5;
    } else {
        let body = bodies[instance];
        let radius = body.velocity_radius.w * p.inverse_reference_radius;
        if body.position_mass.w <= 0.0 || radius == 0.0 { return hidden(); }
        scene = body.position_mass.xyz + body.velocity_radius.xyz * p.prediction - p.camera.xyz;
        world_radius = abs(body.velocity_radius.w);
        if body.kind == NEUTRON {
            color = vec3(0.04, 0.30, 1.0);
            world_radius = body.base_radius;
            size = 1.4;
        } else if radius < 0.0 {
            kind = HOLE;
            color = vec3(0.48, 0.10, 1.0);
            world_radius = body.base_radius;
            size = 5.5;
        } else if body.kind == HYDROGEN_CLOUD {
            kind = GAS;
            color = vec3(0.21, 0.046, 0.032);
            size = 0.85;
        } else {
            // The largest seeded stars approach white. Use the current radius
            // so a merge or mass exchange also changes color.
            let heat = clamp((radius - 0.57) / 0.91, 0.0, 1.0);
            let style = body.appearance;
            let tint = mix(vec3(1.0), style.xyz, 0.48 * heat * (1.0 - heat));
            let luminosity = mix(0.075, 1.25, heat * heat * sqrt(heat)) * (0.34 + 1.55 * style.w);
            color = stellar_color(heat) * tint * luminosity;
            size = clamp(0.65 + 0.40 * sqrt(radius), 0.75, 2.8);
            if style.w > 4.0 { size = max(size, 1.35); }
        }
    }

    let camera_xy = vec2(dot(scene, p.right.xyz), dot(scene, p.down.xyz));
    let camera_z = dot(scene, p.forward.xyz);
    if camera_z <= select(0.05, 0.0, background) {
        return hidden();
    }
    if kind == STAR {
        color *= clamp(3.7 / camera_z, 0.18, 1.7);
    }
    let corner = 2.0 * vec2(f32(vertex & 1u), f32(vertex >> 1u)) - vec2(1.0);
    let projected = camera_xy * p.clip_per_unit;
    let scale = select(max(0.70, p.sprite_scale), 1.0, background);
    let projected_radius = world_radius * (0.5 * p.viewport.y * p.clip_per_unit.y) / camera_z;
    let extent = 2.0 * max(size * scale, projected_radius) / p.viewport;
    if any(abs(projected) > (vec2(1.0) + extent) * camera_z) {
        return hidden();
    }
    let clip = (projected / camera_z + corner * extent) * vec2(1.0, -1.0);
    return VertexOut(vec4(clip, 0.0, 1.0), corner, color, kind, life);
}

fn impact_light(uv: vec2<f32>, radius: f32, life: f32, yellow: vec3<f32>) -> vec3<f32> {
    let radius_squared = radius * radius;
    let age = 1.0 - life;
    let onset = life * life;
    let core = exp2(-70.0 * radius_squared) * (5.0 * onset);
    let halo = exp2(-9.0 * radius_squared) * (0.85 * life);
    let streak = min(abs(uv.x), abs(uv.y));
    let rays = exp2(-1700.0 * streak * streak - 9.0 * radius_squared) * (1.3 * onset);
    let side = dot(uv, vec2(0.60, -0.80));
    let wave = radius - mix(0.16, 0.79, age) * (1.0 + 0.08 * side);
    let ring = exp2(-250.0 * wave * wave) * (2.8 * age * life) * (0.85 + 0.35 * side);
    return mix(yellow, vec3(1.0, 0.91, 0.38), 0.23) * core
        + yellow * (halo + rays + ring);
}

@fragment
fn fs(in: VertexOut) -> @location(0) vec4<f32> {
    let radius_squared = dot(in.uv, in.uv);
    let edge = 1.0 - smoothstep(0.55, 1.0, radius_squared);
    var radiance: vec3<f32>;
    switch in.kind {
        case IMPACT: {
            radiance = impact_light(in.uv, sqrt(radius_squared), in.life, in.color);
        }
        case HOLE: {
            let r = sqrt(radius_squared);
            let rim = 1.0 - smoothstep(0.07, 0.20, abs(r - 0.70));
            radiance = in.color * (1.6 * rim);
        }
        case STAR, GAS: {
            // Limit antialiasing to the silhouette of the photosphere.
            let r = sqrt(radius_squared);
            let aa = clamp(fwidth(r), 0.015, 0.4);
            return vec4(in.color * (1.0 - smoothstep(1.0 - aa, 1.0, r)), 1.0);
        }
        default: {
            radiance = in.color * exp2(-4.0 * radius_squared);
        }
    }
    return vec4(radiance * edge, 1.0);
}
