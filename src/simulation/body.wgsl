// Shared by gravity, collisions, and rendering. See Body in simulation/mod.rs.
struct Body {
    position_mass: vec4<f32>,
    velocity_radius: vec4<f32>,
    appearance: vec4<f32>,
    spin: vec3<f32>,
    burst_pending: u32, // Zero, BURST_JUST_ARMED, or BURST_READY.
    kind: u32,
    hydrogen: f32,
    base_radius: f32,
    activity: f32, // Fuel rate, plasma ionization, or compact field state. See stellar.wgsl.
}

const BURNING = 0u;
const BLACK_HOLE = 1u;
const NEUTRON = 2u;
const HYDROGEN_CLOUD = 3u;

fn is_star_particle(body: Body) -> bool {
    return body.kind == BURNING && body.activity < 0.0;
}

fn plasma_ionization(body: Body) -> f32 {
    if body.kind == HYDROGEN_CLOUD { return body.activity; }
    if body.kind == BURNING { return max(0.0, -body.activity - 1.0); }
    return 0.0;
}

struct Motion {
    // Positive mass is live, zero is vacant, and negative marks a star to remove.
    start_mass: vec4<f32>,
    velocity_radius: vec4<f32>,
}
