// Shared by gravity, collisions, and rendering. See Body in simulation/mod.rs.
struct Body {
    position_mass: vec4<f32>,
    velocity_radius: vec4<f32>,
    appearance: vec4<f32>,
    spin: vec3<f32>,
    burst_pending: u32, // Black-hole burst state, or packed specific heat and contact history for gas and debris.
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
    // Positive mass is live, zero is vacant, and negative marks an object to remove.
    start_mass: vec4<f32>,
    velocity_radius: vec4<f32>,
}
// Large slot and bucket sweeps can span several rows of workgroups.
fn slot_index(id: vec3<u32>, groups: vec3<u32>) -> u32 {
    return id.x + id.y * groups.x * 128u;
}
