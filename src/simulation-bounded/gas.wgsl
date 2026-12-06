const GAS_WIDTH = 0.08;

@compute @workgroup_size(64)
fn sample_gas(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let rank = slot(id, groups);
    if rank >= params.count { return; }
    let i = order[rank];
    let parcel = path(i);
    choices[i].gas_rate = 0.0;
    output[i].velocity = parcel.velocity;
    if parcel.state.kind != GAS { return; }

    // The tree sorts spatially adjacent bodies. Sample a bounded moving
    // neighborhood and compare velocities in the same tangent space.
    let phase = params.nodes.w & 1u;
    let partner_rank = ((rank + phase) ^ 1u) - phase;
    let first = max(rank, 6u) - 6u;
    let last = min(params.count, first + 13u);
    let reach = min(GAS_WIDTH, 0.5 * params.radius);
    var mass = parcel.material.x;
    var speed_sum = vec4(0.0);
    var speed2 = 0.0;
    var neighbors = 0u;

    for (var k = first; k < last; k++) {
        let other = path(order[k]);
        if k == rank || other.state.kind != GAS { continue; }
        let distance = arc(parcel.at, other.at);
        if distance >= reach || distance <= 1e-10 { continue; }
        let relative = transport(other.at, parcel.at, other.velocity) - parcel.velocity;
        let m = other.material.x;
        mass += m;
        speed_sum += m * relative;
        speed2 += m * dot(relative, relative);
        neighbors++;
    }
    if neighbors < 2u { return; }
    let mean = speed_sum / mass;
    let dispersion = max(0.0, speed2 / mass - dot(mean, mean));
    let volume = reach * reach * reach;
    let density = mass / volume;
    if dispersion < mass / reach && density >= 0.85 {
        choices[i].gas_rate = 0.16 * sqrt(density);
    }
    if partner_rank >= params.count { return; }
    let other = path(order[partner_rank]);
    if other.state.kind != GAS { return; }
    let distance = arc(parcel.at, other.at);
    if distance >= reach || distance <= 1e-10 { return; }
    let normal = unit(relative_at(parcel.at, other.at));
    let relative = transport(other.at, parcel.at, other.velocity) - parcel.velocity;
    let closing = max(0.0, -dot(relative, normal));
    let falloff = 1.0 - (distance / reach) * (distance / reach);
    let rate = 1.0 - exp(-30.0 * params.rules.z);
    // Each pair uses the same positions and pre-damping velocities.
    output[i].velocity -= normal * (rate * falloff * closing * other.material.x / (parcel.material.x + other.material.x));
}

@compute @workgroup_size(64)
fn apply_gas(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = slot(id, groups);
    if i < params.count {
        let velocity = output[i].velocity;
        kicks[i] = velocity;
    }
}
