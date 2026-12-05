const MAGNETIC_BUCKETS = 16384u;
const MAGNETIC_WAYS = 4u;
const MAGNETIC_SOURCE_SLOTS = MAGNETIC_BUCKETS * MAGNETIC_WAYS;
const MAGNETIC_INDEX_BITS = 20u;
const MAGNETIC_INDEX_MASK = (1u << MAGNETIC_INDEX_BITS) - 1u;
const MAGNETIC_REACH = 0.42;

fn magnetic_cell(position: vec3<f32>) -> vec3<i32> {
    return vec3<i32>(floor(position / MAGNETIC_REACH));
}

fn magnetic_bucket(cell: vec3<i32>) -> u32 {
    let bits = bitcast<vec3<u32>>(cell);
    var hash = bits.x * 0x9e3779b9u ^ bits.y * 0x85ebca6bu ^ bits.z * 0xc2b2ae35u;
    hash = (hash ^ (hash >> 16u)) * 0x7feb352du;
    return ((hash ^ (hash >> 15u)) & (MAGNETIC_BUCKETS - 1u)) * MAGNETIC_WAYS;
}

fn bin_magnetic_source(index: u32, body: Body) {
    let strength = compact_field_strength(body);
    if strength <= 0.0 { return; }
    let bucket = magnetic_bucket(magnetic_cell(body.position_mass.xyz));
    let rank = u32(clamp(strength * 64.0, 1.0, 4095.0));
    var key = (rank << MAGNETIC_INDEX_BITS) | (MAGNETIC_INDEX_MASK - index);
    // Keep the four strongest sources so a dense core has bounded query cost.
    for (var lane = 0u; lane < MAGNETIC_WAYS; lane++) {
        let previous = atomicMax(&bins.magnetic_sources[bucket + lane], key);
        if previous == 0u {
            if lane == 0u { atomicStore(&bins.magnetic_active, 1u); }
            break;
        }
        key = min(previous, key);
    }
}

fn sample_compact_field(source: Body, offset: vec3<f32>, distance_sq: f32) -> vec3<f32> {
    let axis = spin_axis(source);
    let normal = offset * inverseSqrt(max(distance_sq, 1e-16));
    var shape = dipole_field(axis, normal);
    let black_hole = source.kind == BLACK_HOLE;
    if black_hole {
        let twist = 0.65 * spin_fraction(source, abs(source.velocity_radius.w));
        shape += twist * cross(axis, normal);
    }
    let core = select(0.095, 0.14, black_hole);
    let softened = core * inverseSqrt(distance_sq + core * core);
    let taper = 1.0 - distance_sq / (MAGNETIC_REACH * MAGNETIC_REACH);
    return shape * (compact_field_strength(source) * softened * softened * softened * taper * taper);
}

fn magnetic_kick(body: Body, velocity: vec3<f32>) -> vec3<f32> {
    let position = body.position_mass.xyz;
    let cell = magnetic_cell(position);
    var field = vec3(0.0);
    var frame_velocity = vec3(0.0);
    var jet_axis = vec3(0.0);
    var jet_alignment = 0.0;
    var best = 0.0;
    for (var z = -1; z <= 1; z++) {
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let neighbor = cell + vec3(x, y, z);
                let bucket = magnetic_bucket(neighbor);
                for (var lane = 0u; lane < MAGNETIC_WAYS; lane++) {
                    let key = atomicLoad(&bins.magnetic_sources[bucket + lane]);
                    if key == 0u { break; }
                    let source = bodies[MAGNETIC_INDEX_MASK - (key & MAGNETIC_INDEX_MASK)];
                    let offset = position - source.position_mass.xyz;
                    let distance_sq = dot(offset, offset);
                    if distance_sq >= MAGNETIC_REACH * MAGNETIC_REACH ||
                        any(magnetic_cell(source.position_mass.xyz) != neighbor) { continue; }
                    let sample = sample_compact_field(source, offset, distance_sq);
                    let magnitude = dot(sample, sample);
                    if magnitude > best {
                        field = sample;
                        frame_velocity = source.velocity_radius.xyz;
                        best = magnitude;
                        jet_alignment = 0.0;
                        if source.kind == BLACK_HOLE && dot(offset, velocity - frame_velocity) > 0.0 {
                            jet_axis = spin_axis(source);
                            let polar = abs(dot(offset, jet_axis)) * inverseSqrt(max(distance_sq, 1e-16));
                            jet_alignment = smoothstep(0.80, 0.97, polar);
                        }
                    }
                }
            }
        }
    }
    if best == 0.0 { return velocity; }

    // Test parcels couple most strongly when freshly ionized and below stellar mass.
    let mass_weight = min(1.0, (0.20 * p.reference_mass) / body.position_mass.w);
    let coupling = p.magnetic_strength * mass_weight * plasma_ionization(body);
    let rotation = limited_vector(field * (0.5 * p.dt * coupling), 0.30);
    let relative = velocity - frame_velocity;
    // Boris rotation preserves speed in the source frame, including for a strong field.
    let tangent = relative + cross(relative, rotation);
    let rotated = relative + cross(tangent, rotation * (2.0 / (1.0 + dot(rotation, rotation))));
    if jet_alignment > 0.0 {
        // Approximate collimation by the surrounding plasma. This dissipates only
        // transverse motion of outgoing, ionized material near the polar jet.
        let perpendicular = rotated - jet_axis * dot(rotated, jet_axis);
        let damping = min(0.30, 0.9 * p.dt * sqrt(best) * coupling * jet_alignment);
        return frame_velocity + rotated - damping * perpendicular;
    }
    return frame_velocity + rotated;
}
