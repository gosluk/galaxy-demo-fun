struct Particle {
    position_mass: vec4<f32>,
    velocity: vec4<f32>,
}

struct Params {
    star_count: u32,
    bucket_mask: u32,
    partner_stride: u32,
    probe_stride: u32,
    dt: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> stars: array<Particle>;
@group(0) @binding(2) var<storage, read_write> buckets: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> lights: array<vec4<f32>>;

const ENCOUNTER_RADIUS = 0.0065;
const FLASH_TIME = 0.085;

fn cell(position: vec3<f32>) -> vec3<i32> {
    return vec3<i32>(floor(position / ENCOUNTER_RADIUS));
}

fn bucket(coord: vec3<i32>) -> u32 {
    let bits = bitcast<vec3<u32>>(coord);
    return ((bits.x * 73856093u) ^ (bits.y * 19349663u) ^ (bits.z * 83492791u)) & p.bucket_mask;
}

@compute @workgroup_size(128)
fn bin_stars(@builtin(global_invocation_id) id: vec3<u32>) {
    // Use a distinct subset for partners so probes never match themselves.
    let index = id.x * p.partner_stride + 1u;
    if index >= p.star_count { return; }
    let position = stars[index].position_mass.xyz;
    atomicMax(&buckets[bucket(cell(position))], index + 1u);
}

@compute @workgroup_size(128)
fn detect_encounters(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x * p.probe_stride;
    if index >= p.star_count { return; }

    let light = lights[id.x];
    let remaining = max(0.0, light.w - p.dt);
    lights[id.x] = vec4(light.xyz, remaining);
    if remaining > 0.0 { return; }

    let star = stars[index];
    let position = star.position_mass.xyz;
    let origin = cell(position);
    let threshold = ENCOUNTER_RADIUS * ENCOUNTER_RADIUS;
    for (var z = -1; z <= 1; z++) {
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let key = bucket(origin + vec3(x, y, z));
                let encoded = atomicLoad(&buckets[key]);
                if encoded == 0u { continue; }
                let other = stars[encoded - 1u];
                let delta = other.position_mass.xyz - position;
                // Check real distance to reject hash collisions. Flash only as
                // the pair enters the radius, rather than on every nearby step.
                let previous = delta - (other.velocity.xyz - star.velocity.xyz) * p.dt;
                if dot(delta, delta) < threshold && dot(previous, previous) >= threshold {
                    lights[id.x] = vec4(position + 0.5 * delta, FLASH_TIME);
                    return;
                }
            }
        }
    }
}
