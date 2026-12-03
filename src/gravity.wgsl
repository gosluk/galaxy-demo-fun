struct Particle { position: vec4<f32>, velocity: vec4<f32> };
struct Step { dt: f32, count: u32, encounter: f32, pad: u32 };
@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<uniform> step: Step;

// Softening keeps the central acceleration finite. Velocity Verlet limits
// long-term energy drift compared with a single Euler step.
fn acceleration(p: vec3<f32>, gravity: f32) -> vec3<f32> {
    let r2 = dot(p, p) + 0.18 * 0.18;
    return -0.015 * gravity * p * inverseSqrt(r2) / r2;
}
// Each system follows its prescribed center. The difference between the
// other galaxy's pull on a star and on its center gives the tidal force.
fn total_acceleration(p: vec3<f32>, own_mass: f32, progress: f32) -> vec3<f32> {
    let is_secondary = own_mass < 0.8;
    let direction = select(1.0, -1.0, is_secondary);
    let separation = vec3(2.6, 1.4, 0.5) * (1.0 - progress) * direction;
    let other_mass = select(0.55, 1.0, is_secondary);
    let tidal = acceleration(p - separation, other_mass) - acceleration(-separation, other_mass);
    return acceleration(p, own_mass) + tidal;
}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= step.count { return; }
    var s = particles[id.x];
    if s.position.w == 0.0 { return; }
    let a = total_acceleration(s.position.xyz, s.velocity.w, step.encounter);
    let next = s.position.xyz + s.velocity.xyz * step.dt + 0.5 * a * step.dt * step.dt;
    let next_a = total_acceleration(next, s.velocity.w, step.encounter);
    s.velocity = vec4(s.velocity.xyz + 0.5 * (a + next_a) * step.dt, s.velocity.w);
    s.position = vec4(next, select(1.0, 0.0, dot(next, next) > 100000000.0));
    particles[id.x] = s;
}
