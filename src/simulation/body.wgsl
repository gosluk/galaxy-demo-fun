// Shared by gravity, collisions, and rendering. See Body in simulation/mod.rs.
struct Body {
    position_mass: vec4<f32>,
    velocity_radius: vec4<f32>,
    appearance: vec4<f32>,
    spin: vec4<f32>,
}

struct Motion {
    // Positive mass is live, zero is vacant, and negative marks a star to remove.
    start_mass: vec4<f32>,
    velocity_radius: vec4<f32>,
}
