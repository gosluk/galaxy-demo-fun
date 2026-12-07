@group(0) @binding(1) var<storage, read> sky: array<vec4<f32>>;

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
const SHOCKWAVE = 6u;
const GREEN_SHOCKWAVE = 7u;
const GREEN_IMPACT = 8u;

fn hidden() -> VertexOut {
    return VertexOut(vec4(2.0, 2.0, 0.0, 1.0), vec2(0.0), vec3(0.0), STAR, 0.0);
}

fn particle_color(body: Body) -> vec3<f32> {
    // The low half of the thermal word stores the square root of specific
    // heat in reference binding units. Use it to show more detail at low heat.
    let heat_root = unpack2x16float(body.burst_pending).x;
    let warmth = smoothstep(0.0, 0.05, heat_root);
    return mix(vec3(0.21, 0.008, 0.002), vec3(0.72, 0.63, 0.015), warmth);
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
        let light = light_view(index);
        if light.w == 0.0 { return hidden(); }
        if light.w < 0.0 {
            let wave_lifetime = wave_life(light.w);
            let green = wave_kind(light.w) == PRESSURE_WAVE;
            let effect = select(SHOCKWAVE, GREEN_SHOCKWAVE, green);
            return wave_vertex(vertex, light.xyz, shockwave_radius(wave_lifetime, green), wave_lifetime, effect);
        }
        scene = light.xyz;
        life = light.w;
        if index < p.probe_count {
            kind = SPARK;
            color = vec3(1.0, 0.67, 0.31) * (0.65 * life);
            size = 2.2;
        } else {
            let green = life > GREEN_FLASH_OFFSET;
            life -= select(0.0, GREEN_FLASH_OFFSET, green);
            kind = select(IMPACT, GREEN_IMPACT, green);
            color = select(vec3(1.0, 0.73, 0.025), vec3(0.06, 1.0, 0.16), green);
            size = mix(14.0, 9.0, life);
        }
    } else if background {
        kind = SKY;
        let style = sky[instance - p.body_count];
        // Background stars represent directions at infinity.
        scene = sky_view(style.xyz);
        color = vec3(0.42 * style.w);
        size = 1.5;
    } else {
        let display = display_body(instance);
        let body = display.material;
        let radius = body.velocity_radius.w * p.inverse_reference_radius;
        if body.position_mass.w <= 0.0 || radius == 0.0 { return hidden(); }
        scene = body_view(display.at);
        world_radius = abs(body.velocity_radius.w);
        if body.kind == NEUTRON {
            color = select(vec3(0.04, 0.30, 1.0), vec3(0.006, 0.03, 0.38), body.activity >= 0.5);
            world_radius = body.base_radius;
            size = 1.4;
        } else if radius < 0.0 {
            kind = HOLE;
            color = vec3(0.48, 0.10, 1.0);
            world_radius = body.base_radius;
            size = 5.5;
        } else if body.kind == HYDROGEN_CLOUD || is_star_particle(body) {
            kind = GAS;
            color = particle_color(body);
            size = select(0.85, 1.35, is_star_particle(body) && body.appearance.w > 4.0);
        } else {
            // Radius and seeded brightness vary the intensity of the white disc.
            let size_fraction = clamp((radius - 0.57) / 0.91, 0.0, 1.0);
            let style = body.appearance;
            let luminosity = mix(0.075, 1.25, size_fraction * size_fraction * sqrt(size_fraction)) * (0.34 + 1.55 * style.w);
            color = vec3(luminosity);
            size = clamp(0.65 + 0.40 * sqrt(radius), 0.75, 2.8);
            if style.w > 4.0 { size = max(size, 1.35); }
        }
    }

    let view = scene;
    let camera_z = view.z;
    if camera_z <= select(BODY_NEAR_PLANE, 0.0, background) {
        return hidden();
    }
    if kind == STAR {
        color *= clamp(3.7 / camera_z, 0.18, 1.7);
    }
    let corner = 2.0 * vec2(f32(vertex & 1u), f32(vertex >> 1u)) - vec2(1.0);
    let projected = view.xy * p.clip_per_unit;
    let scale = select(max(0.70, p.sprite_scale), 1.0, background);
    let pixels_per_unit = (0.5 * p.viewport.y * p.clip_per_unit.y) / camera_z;
    var pixel_radius = max(size * scale, world_radius * pixels_per_unit);
    if kind == GREEN_IMPACT { pixel_radius = min(pixel_radius, LOCAL_EFFECT_RADIUS * pixels_per_unit); }
    let extent = 2.0 * pixel_radius / p.viewport;
    if any(abs(projected) > (vec2(1.0) + extent) * camera_z) {
        return hidden();
    }
    let clip = (projected / camera_z + corner * extent) * vec2(1.0, -1.0);
    return VertexOut(vec4(clip, 0.0, 1.0), corner, color, kind, life);
}

fn impact_light(uv: vec2<f32>, radius: f32, life: f32, tint: vec3<f32>, core_tint: vec3<f32>) -> vec3<f32> {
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
    return mix(tint, core_tint, 0.23) * core + tint * (halo + rays + ring);
}

@fragment
fn fs(in: VertexOut) -> @location(0) vec4<f32> {
    if in.kind == SHOCKWAVE || in.kind == GREEN_SHOCKWAVE {
        // In this path uv is the view ray on the projection plane and color
        // carries the view-space center instead of a sprite tint.
        let green = in.kind == GREEN_SHOCKWAVE;
        let tint = select(vec3(0.28, 0.58, 1.0), vec3(0.07, 1.0, 0.22), green);
        return vec4(tint * shockwave_opacity(in.uv, in.color, in.life, green), 1.0);
    }
    let radius_squared = dot(in.uv, in.uv);
    let edge = 1.0 - smoothstep(0.55, 1.0, radius_squared);
    var radiance: vec3<f32>;
    switch in.kind {
        case IMPACT, GREEN_IMPACT: {
            let core_tint = select(vec3(1.0, 0.91, 0.38), vec3(0.52, 1.0, 0.62), in.kind == GREEN_IMPACT);
            radiance = impact_light(in.uv, sqrt(radius_squared), in.life, in.color, core_tint);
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
