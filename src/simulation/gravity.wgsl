struct Particle {
    position_mass: vec4<f32>,
    velocity: vec4<f32>,
}

struct Simulation {
    dt: f32,
    mass_count: u32,
    star_count: u32,
    grid_size: u32,
    cell_size: f32,
    softening_squared: f32,
    pad1: f32,
    pad2: f32,
}

@group(0) @binding(0) var<uniform> sim: Simulation;
@group(0) @binding(1) var<storage, read> mass: array<Particle>;
@group(0) @binding(2) var<storage, read_write> next_mass: array<Particle>;
@group(0) @binding(3) var<storage, read_write> field: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> stars: array<Particle>;

fn gravity(position: vec3<f32>) -> vec3<f32> {
    var force = vec3(0.0);
    for (var i = 0u; i < sim.mass_count; i++) {
        let source = mass[i].position_mass;
        let delta = source.xyz - position;
        let inv_r = inverseSqrt(dot(delta, delta) + sim.softening_squared);
        force += delta * (source.w * inv_r * inv_r * inv_r);
    }
    return force;
}

// Kick then drift using half-step velocities. The first kick uses half a step
// to convert the initial full-step velocity to the staggered representation.
fn advance(p: Particle, acceleration: vec3<f32>) -> Particle {
    let kick = select(0.5, 1.0, p.velocity.w > 0.0);
    let v = p.velocity.xyz + acceleration * (sim.dt * kick);
    return Particle(vec4(p.position_mass.xyz + v * sim.dt, p.position_mass.w), vec4(v, 1.0));
}

fn grid_origin() -> f32 {
    return -0.5 * f32(sim.grid_size - 1u) * sim.cell_size;
}

fn grid_index(p: vec3<u32>) -> u32 {
    return p.x + sim.grid_size * (p.y + sim.grid_size * p.z);
}

@compute @workgroup_size(128)
fn update_mass(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= sim.mass_count { return; }
    let p = mass[id.x];
    // The self term is zero because the displacement is zero.
    next_mass[id.x] = advance(p, gravity(p.position_mass.xyz));
}

@compute @workgroup_size(128)
fn sample_field(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = sim.grid_size;
    if id.x >= n * n * n { return; }
    let coord = vec3<u32>(id.x % n, (id.x / n) % n, id.x / (n * n));
    let position = vec3<f32>(coord) * sim.cell_size + vec3(grid_origin());
    field[id.x] = vec4(gravity(position), 0.0);
}

fn interpolate_force(position: vec3<f32>) -> vec3<f32> {
    let coord = (position - vec3(grid_origin())) / sim.cell_size;
    let last = f32(sim.grid_size - 1u);
    let edge = min(min(coord.x, coord.y), min(coord.z, last - max(max(coord.x, coord.y), coord.z)));
    // Escaping stars continue to move under the same masses outside the grid.
    if edge <= 0.0 { return gravity(position); }

    let cell = vec3<u32>(floor(coord));
    let t = fract(coord);
    let a = mix(field[grid_index(cell)].xyz, field[grid_index(cell + vec3<u32>(1, 0, 0))].xyz, t.x);
    let b = mix(field[grid_index(cell + vec3<u32>(0, 1, 0))].xyz, field[grid_index(cell + vec3<u32>(1, 1, 0))].xyz, t.x);
    let c = mix(field[grid_index(cell + vec3<u32>(0, 0, 1))].xyz, field[grid_index(cell + vec3<u32>(1, 0, 1))].xyz, t.x);
    let d = mix(field[grid_index(cell + vec3<u32>(0, 1, 1))].xyz, field[grid_index(cell + vec3<u32>(1, 1, 1))].xyz, t.x);
    let interpolated = mix(mix(a, b, t.y), mix(c, d, t.y), t.z);
    if edge < 1.0 {
        return mix(gravity(position), interpolated, smoothstep(0.0, 1.0, edge));
    }
    return interpolated;
}

@compute @workgroup_size(128)
fn update_stars(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= sim.star_count { return; }
    let p = stars[id.x];
    stars[id.x] = advance(p, interpolate_force(p.position_mass.xyz));
}
