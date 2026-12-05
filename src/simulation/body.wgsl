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
    burn_rate: f32, // Hydrogen per simulated second. Negative marks an emitted particle.
}

const BURNING = 0u;
const BLACK_HOLE = 1u;
const NEUTRON = 2u;
const HYDROGEN_CLOUD = 3u;

struct Motion {
    // Positive mass is live, zero is vacant, and negative marks a star to remove.
    start_mass: vec4<f32>,
    velocity_radius: vec4<f32>,
}
