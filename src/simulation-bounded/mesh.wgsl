// The dominant embedding coordinate selects one of the eight cube faces.
// Hash entries hold a representative body, so probing tests the full key.
fn mesh_position(at: vec4<f32>) -> vec4<f32> {
    var axis = 0u;
    for (var i = 1u; i < 4u; i++) {
        if abs(at[i]) >= abs(at[axis]) { axis = i; }
    }
    var chart = vec3(0.0);
    for (var i = 0u; i < 3u; i++) {
        chart[i] = at[select(i, i + 1u, i >= axis)];
    }
    let spacing = min(0.12 / params.radius, 0.1);
    let face = 2u * axis + u32(at[axis] < 0.0);
    return vec4(chart / (spacing * abs(at[axis])), f32(face));
}

fn mesh_hash(key: vec4<i32>) -> u32 {
    let bits = bitcast<vec4<u32>>(key);
    let mixed = bits.x * 0x9e3779b9u ^ bits.y * 0x85ebca6bu ^ bits.z * 0xc2b2ae35u ^ bits.w * 0x27d4eb2fu;
    return mixed ^ (mixed >> 16u);
}

fn occupy(entry: u32, value: u32) -> u32 {
    var occupant = atomicLoad(&scratch[entry]);
    while occupant == 0u {
        let claim = atomicCompareExchangeWeak(&scratch[entry], 0u, value);
        occupant = select(claim.old_value, value, claim.exchanged);
    }
    return occupant;
}

@compute @workgroup_size(64)
fn clear_mesh(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = slot(id, groups);
    if i >= params.spatial.w { return; }
    atomicStore(&scratch[3u * i], 0u);
    atomicStore(&scratch[3u * i + 1u], 0u);
    atomicStore(&scratch[3u * params.spatial.w + i], 0u);
}

@compute @workgroup_size(64)
fn bin_mesh(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = slot(id, groups);
    if i >= params.count { return; }
    let body = bodies[i];
    let address = 2u * params.nodes.z + i;
    order[address] = EMPTY;
    if body.material.y <= 0.0 || (body.state.kind != STAR && body.state.kind != GAS) { return; }
    let local = mesh_position(body.at);
    let key = vec4<i32>(floor(local));
    let hash = mesh_hash(key);
    let mask = params.spatial.w - 1u;
    for (var probe = 0u; probe < 24u; probe++) {
        let entry = 3u * ((hash + probe) & mask);
        let representative = occupy(entry, i + 1u);
        if representative == i + 1u || all(key == vec4<i32>(floor(mesh_position(bodies[representative - 1u].at)))) {
            atomicAdd(&scratch[entry + 1u], 1u);
            order[address] = entry;
            return;
        }
    }
    // An overfull hash never aliases another cell. This body uses the BVH.
}

@compute @workgroup_size(64)
fn gather_mesh(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = slot(id, groups);
    if i >= params.spatial.w { return; }
    let entry = 3u * i;
    if atomicLoad(&scratch[entry + 1u]) < 32u { return; }
    let index = atomicAdd(&counters.dense_cells, 1u);
    order[3u * params.nodes.z + index] = entry;
    atomicStore(&scratch[entry + 2u], index * 8u);
}

fn corner_key(i: u32) -> vec4<i32> {
    let entry = order[3u * params.nodes.z + i / 8u];
    let representative = atomicLoad(&scratch[entry]) - 1u;
    let key = vec4<i32>(floor(mesh_position(bodies[representative].at)));
    let corner = i % 8u;
    let offset = vec3<i32>(vec3(corner, corner >> 1u, corner >> 2u) & vec3(1u));
    return key + vec4(offset, 0);
}

@compute @workgroup_size(64)
fn index_corners(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = slot(id, groups);
    if i / 8u >= atomicLoad(&counters.dense_cells) { return; }
    let key = corner_key(i);
    let hash = mesh_hash(key);
    let slots = params.spatial.w;
    for (var probe = 0u; probe < 24u; probe++) {
        let entry = 3u * slots + ((hash + probe) & (slots - 1u));
        let representative = occupy(entry, i + 1u);
        if representative == i + 1u || all(key == corner_key(representative - 1u)) {
            output[i].state.style = representative - 1u;
            return;
        }
    }
    // An overfull corner table still computes every requested value.
    output[i].state.style = i;
}

@compute @workgroup_size(64)
fn sample_gravity(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = slot(id, groups);
    if i / 8u >= atomicLoad(&counters.dense_cells) || output[i].state.style != i { return; }
    let key = corner_key(i);
    let axis = u32(key.w) / 2u;
    let chart = vec3<f32>(key.xyz) * min(0.12 / params.radius, 0.1);
    var raw = vec4(0.0);
    raw[axis] = select(1.0, -1.0, u32(key.w) % 2u == 1u);
    for (var c = 0u; c < 3u; c++) {
        raw[select(c, c + 1u, c >= axis)] = chart[c];
    }
    output[i].velocity = tree_force(EMPTY, normalize(raw));
}

fn mesh_force(i: u32, at: vec4<f32>) -> vec4<f32> {
    if params.spatial.w > 0u {
        let entry = order[2u * params.nodes.z + i];
        if entry != EMPTY && atomicLoad(&scratch[entry + 1u]) >= 32u {
            let first = atomicLoad(&scratch[entry + 2u]);
            let fraction = fract(mesh_position(at).xyz);
            var result = vec4(0.0);
            for (var corner = 0u; corner < 8u; corner++) {
                let mask = (vec3(corner, corner >> 1u, corner >> 2u) & vec3(1u)) == vec3(1u);
                let weight = select(1.0 - fraction, fraction, mask);
                let sample = output[first + corner].state.style;
                result += output[sample].velocity * (weight.x * weight.y * weight.z);
            }
            return tangent(at, result);
        }
    }
    return tree_force(i, at);
}
