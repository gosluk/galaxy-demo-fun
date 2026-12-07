const HIT = 0u;
const CAPTURE = 1u;
const SETTLING_CAPTURE = 2u;
const FLYBY = 3u;
const FLYBY_RANGE = 2.5;
const CORE_MASS = 2.4;

struct Sweep {
    low: vec4<f32>,
    high: vec4<f32>,
}

fn swept_bounds(at: vec4<f32>, radius: f32, velocity: vec4<f32>) -> Sweep {
    let dt = params.rules.z;
    let end = at + velocity * dt / params.radius;
    // Match the curvature margin in candidate(). The extra padding covers
    // rounding in embedding coordinates, including near either pole.
    let error = 0.5 * dot(velocity, velocity) * dt * dt / params.radius;
    let padding = (FLYBY_RANGE * radius + error) / params.radius + 2e-7;
    return Sweep(min(at, end) - padding, max(at, end) + padding);
}

fn contact_reach(radius: f32, velocity: vec4<f32>) -> f32 {
    return (FLYBY_RANGE * radius + length(velocity) * params.rules.z) / params.radius;
}

// Sweep the short geodesic paths. Evaluate local linear closest approach
// first, with a curvature margin, before the more expensive arc comparisons.
fn hit_time(a: ClosedBody, b: ClosedBody, surface: f32) -> f32 {
    if surface >= PI * params.radius { return 2.0; }
    let max_speed = length(a.velocity) + length(b.velocity);
    var time = 0.0;
    for (var i = 0u; i < 40u; i++) {
        let pa = drift(a, time);
        let pb = drift(b, time);
        let gap = arc(pa.at, pb.at) - surface;
        if gap <= max(1e-8, 2e-4 * surface) { return time; }
        if max_speed <= 0.0 { return 2.0; }
        time += gap / max_speed;
        if time > params.rules.z { return 2.0; }
    }
    return 2.0;
}

fn candidate(first: ClosedBody, second: ClosedBody, i: u32, j: u32) -> Choice {
    var a = first;
    var b = second;
    if j < i {
        a = second;
        b = first;
    }
    let dt = params.rules.z;
    let radii = a.material.y + b.material.y;
    let start = (b.at - a.at) * params.radius;
    let sweep = (b.velocity - a.velocity) * dt;
    let speed_a2 = dot(a.velocity, a.velocity);
    let speed_b2 = dot(b.velocity, b.velocity);
    let error = 0.5 * (speed_a2 + speed_b2) * dt * dt / params.radius;
    let t = clamp(-dot(start, sweep) / max(dot(sweep, sweep), 1e-30), 0.0, 1.0);
    let distance = length(start + sweep * t);
    let extended = FLYBY_RANGE * radii;
    if distance > extended + error { return Choice(EMPTY, FLYBY + 1u, 0.0, 0.0, 0.0); }
    let relative = transport(b.at, a.at, b.velocity) - a.velocity;
    let speed2 = dot(relative, relative);
    let escape = 2.0 * (a.material.x + b.material.x) / radii;
    let graze = params.profiles.y != 0u && a.state.kind == STAR && b.state.kind == STAR
        && speed2 >= 4.0 * escape && distance - error > 0.75 * radii;
    if !graze && distance <= radii + error {
        let time = hit_time(a, b, radii);
        if time <= dt { return Choice(j, HIT, time, 0.0, 0.0); }
    }
    let light = min(a.material.x, b.material.x);
    let heavy = max(a.material.x, b.material.x);
    let capture_radius = 0.96 * extended;
    if light <= min(1.01 * 0.13 * params.matter.x, 0.20 * heavy)
        && speed2 <= 0.025 * 0.025 + 2.0 * heavy / capture_radius
        && (dot(relative_at(a.at, b.at), relative) <= 0.0 || speed2 <= 1e-8) {
        let time = hit_time(a, b, capture_radius);
        if time <= dt { return Choice(j, CAPTURE, time, 0.0, 0.0); }
    }
    if params.rules.w != 0.0 && settling_material(a) && settling_material(b) {
        let reach = SETTLING_RANGE * radii;
        if distance <= reach + error && light + heavy <= params.matter.w
            && dot(relative_at(a.at, b.at), relative) <= 0.0 {
            let heat_a = thermal_state(a);
            let heat_b = thermal_state(b);
            if max(heat_a.y, heat_b.y) >= 1.5 && cooled_for_capture(heat_a.x, heat_b.x, speed2, light + heavy, reach) {
                let time = hit_time(a, b, reach);
                if time <= dt { return Choice(j, SETTLING_CAPTURE, time, 0.0, 0.0); }
            }
        }
    }
    if t > 0.0 && t < 1.0 {
        let miss = arc(drift(a, t * dt).at, drift(b, t * dt).at);
        if miss > 1e-10 && miss < extended { return Choice(j, FLYBY, t * dt, miss / extended, 0.0); }
    }
    return Choice(EMPTY, FLYBY + 1u, 0.0, 0.0, 0.0);
}

@compute @workgroup_size(64)
fn choose(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let rank = slot(id, groups);
    if rank >= params.count { return; }
    let i = order[rank];
    let a = path(i);
    var best = Choice(EMPTY, FLYBY + 1u, 0.0, 0.0, 0.0);
    var neighbors = 0u;
    let sample_crowd = params.rules.w != 0.0 && settling_material(a);
    if a.material.y > 0.0 {
        let reach = contact_reach(a.material.y, a.velocity);
        let sweep = swept_bounds(a.at, a.material.y, a.velocity);
        var cursor = 1u;
        while cursor < params.nodes.x {
            let node = nodes[cursor];
            if any(sweep.low > node.high) || any(sweep.high < node.low) {
                cursor = node.indices.z;
                continue;
            }
            if cursor >= params.spatial.x {
                for (var k = node.indices.x; k < node.indices.y; k++) {
                    let j = order[k];
                    if j == i { continue; }
                    let other_reach = bitcast<f32>(order[2u * params.nodes.z + j]);
                    if other_reach == 0.0 { continue; }
                    let offset = a.at - bodies[j].at;
                    let bound = reach + other_reach + 2e-7;
                    if dot(offset, offset) > bound * bound { continue; }
                    let b = path(j);
                    if sample_crowd && neighbors < 2u && settling_material(b) {
                        let nearby = 1.6 * (a.material.y + b.material.y) / params.radius;
                        if dot(offset, offset) < nearby * nearby { neighbors++; }
                    }
                    let pair = candidate(a, b, i, j);
                    if pair.partner == EMPTY { continue; }
                    let rank = select(pair.time, pair.separation, pair.category == FLYBY);
                    let best_rank = select(best.time, best.separation, best.category == FLYBY);
                    if pair.category < best.category || (pair.category == best.category
                        && (rank < best_rank || (rank == best_rank && j < best.partner))) { best = pair; }
                }
                cursor = node.indices.z;
            } else {
                cursor *= 2u;
            }
        }
    }
    if params.profiles.z != 0u { best.gas_rate = choices[i].gas_rate; }
    best.separation = select(0.0, 1.0, neighbors >= 2u);
    choices[i] = best;
}

fn stellar_radius(mass: f32) -> f32 {
    let ratio = min(mass, params.matter.w) / params.matter.x;
    return params.matter.y * pow(max(ratio, 1e-15), select(0.55, 0.8, ratio < 1.0));
}

fn resize(body: ClosedBody) -> ClosedBody {
    var changed = body;
    let mass = body.material.x;
    if body.state.kind == HOLE {
        changed.material.z = params.matter.y * 4.24e-6 * mass / params.matter.x;
        changed.material.y = params.matter.z * mass;
    } else if body.state.kind == NEUTRON {
        changed.material.z = params.matter.y * 1.72e-5;
        changed.material.y = max(changed.material.z, 0.10 * params.matter.y);
    } else if body.state.kind == GAS {
        changed.material.z = params.matter.y * 2.8 * pow(mass / params.matter.x, 1.0 / 3.0);
        changed.material.y = changed.material.z;
    } else {
        let spent = clamp(1.0 - body.material.w / 0.72, 0.0, 1.0);
        changed.material.z = stellar_radius(mass);
        changed.material.y = changed.material.z * (1.0 + 1.6 * spent * spent);
    }
    return changed;
}

fn compact_kind(mass: f32) -> f32 {
    return select(NEUTRON, HOLE, mass >= CORE_MASS * params.matter.x);
}

fn merge_allowed(a: ClosedBody, b: ClosedBody, relative2: f32, escape: f32, captured: bool) -> bool {
    let ka = a.state.kind;
    let kb = b.state.kind;
    let mass = a.material.x + b.material.x;
    if ka == HOLE || kb == HOLE || (ka == NEUTRON && kb == NEUTRON) { return true; }
    if ka == GAS || kb == GAS {
        return select(mass <= params.matter.w, mass < CORE_MASS * params.matter.x, ka == NEUTRON || kb == NEUTRON);
    }
    if ka == NEUTRON || kb == NEUTRON {
        return captured || (mass >= CORE_MASS * params.matter.x && relative2 <= escape);
    }
    let donor = min(a.material.x, b.material.x);
    let breakup = params.profiles.y == 0u && donor >= 0.20 * params.matter.x && mass >= 4.0 * params.matter.x;
    return mass <= params.matter.w && (captured || relative2 <= escape) && !breakup;
}

fn merge(a: ClosedBody, b: ClosedBody, center: vec4<f32>, velocity: vec4<f32>, spin: vec4<f32>) -> ClosedBody {
    let mass = a.material.x + b.material.x;
    let frac = b.material.x / mass;
    var joined = a;
    joined.at = center;
    joined.velocity = velocity;
    joined.spin = spin;
    joined.material.x = mass;
    joined.material.w = mix(a.material.w, b.material.w, frac);
    let ka = a.state.kind;
    let kb = b.state.kind;
    if ka == HOLE || kb == HOLE {
        let supply = max(select(0.0, a.state.activity, ka == HOLE), select(0.0, b.state.activity, kb == HOLE));
        let gas = select(0.0, a.material.x, ka == GAS) + select(0.0, b.material.x, kb == GAS);
        joined.state.activity = min(1.0, supply + 0.5 * gas / params.matter.x);
        joined.state.kind = HOLE;
        joined.material.w = 0.0;
    } else if ka == NEUTRON || kb == NEUTRON {
        joined.state.kind = select(compact_kind(mass), NEUTRON, ka == GAS || kb == GAS);
        joined.state.activity = max(select(0.0, a.state.activity, ka == NEUTRON), select(0.0, b.state.activity, kb == NEUTRON));
        joined.material.w = 0.0;
    } else {
        let ion = mix(ionization(a), ionization(b), frac);
        let gas = ka == GAS && kb == GAS && (params.profiles.z != 0u || mass < 0.08 * params.matter.x);
        joined.state.kind = select(STAR, GAS, gas);
        let nonburning = (a.state.activity < 0.0 || b.state.activity < 0.0)
            && !(ka == STAR && a.state.activity >= 0.0 && a.material.x > 0.20 * params.matter.x)
            && !(kb == STAR && b.state.activity >= 0.0 && b.material.x > 0.20 * params.matter.x);
        joined.state.activity = select(select(0.0, -1.0 - ion, nonburning), ion, gas);
        if !gas && ka == GAS && kb == GAS { joined.state.style = pack_style(vec4(1.0, 0.6, 0.35, 1.0)); }
    }
    joined = resize(joined);
    joined.state.auxiliary = 0u;
    if joined.state.kind == HOLE && (ka == HOLE || kb == HOLE) {
        let previous = max(select(0.0, a.material.z, ka == HOLE), select(0.0, b.material.z, kb == HOLE));
        let pending = max(select(0u, a.state.auxiliary, ka == HOLE), select(0u, b.state.auxiliary, kb == HOLE));
        joined.state.auxiliary = max(pending, select(0u, 1u, crossed(previous, joined.material.z)));
    }
    return joined;
}

fn stellar_moment(body: ClosedBody, at: vec4<f32>) -> vec4<f32> {
    return unit(at) * spin_fraction(body);
}

fn dipole_gradient(a: vec4<f32>, b: vec4<f32>, normal: vec4<f32>) -> vec4<f32> {
    let a_along = dot(a, normal);
    let b_along = dot(b, normal);
    return a_along * b + b_along * a + (dot(a, b) - 5.0 * a_along * b_along) * normal;
}

fn inertia(body: ClosedBody) -> f32 {
    return max(1e-30, 0.4 * body.material.x * body.material.y * body.material.y);
}

struct Pair { a: ClosedBody, b: ClosedBody };

fn redistribute_pair(a0: ClosedBody, b0: ClosedBody, center: vec4<f32>, axis: vec4<f32>, velocity: vec4<f32>,
    angular: vec4<f32>, survivor_mass: f32, speed: f32, remaining: f32) -> Pair {
    var a = a0;
    var b = b0;
    let mass = a.material.x + b.material.x;
    a.at = center;
    b.at = center;
    a.material.x = survivor_mass;
    b.material.x = mass - survivor_mass;
    let fraction = b.material.x / mass;
    a.spin = angular * (1.0 - fraction);
    b.spin = angular * fraction;
    a.velocity = velocity - speed * fraction * axis;
    b.velocity = velocity + speed * (1.0 - fraction) * axis;
    a = resize(a);
    b = resize(b);
    let gap = 1.25 * (a.material.y + b.material.y);
    return Pair(drift(place(a, -gap * fraction * axis), remaining),
        drift(place(b, gap * (1.0 - fraction) * axis), remaining));
}

const SPRAY_OUTER = 1.35;

struct SpraySample {
    lever: vec4<f32>,
    speed: f32,
}

fn spray_sample(at: vec4<f32>, impact: vec4<f32>, stretch: vec4<f32>, flatten: vec4<f32>,
    shell: f32, count: u32, seed: u32, index: u32) -> SpraySample {
    let hash = seed ^ (index * 0xd1b54a35u);
    var ray = random_axis(at, hash);
    if count == 2u && dot(impact, impact) > 0.5 {
        ray = unit(impact + 0.4 * ray);
    }
    ray = unit(ray + dot(ray, stretch) * stretch - dot(ray, flatten) * flatten);
    let inner = 0.75;
    let outer = SPRAY_OUTER;
    let volume = mix(inner * inner * inner, outer * outer * outer, random(hash ^ 0x94d049bbu));
    return SpraySample(shell * pow(volume, 1.0 / 3.0) * ray, mix(0.88, 1.24, random(hash ^ 0x325daeb5u)));
}

// Upper bound on the work to pull the parents apart. Use the potential at
// the cloud's diameter as the reference, so every new internal pair has
// non-positive potential. This avoids a quadratic sum over fragment pairs.
fn breakup_separation_budget(a: ClosedBody, b: ClosedBody, diameter: f32) -> f32 {
    let radius = params.radius;
    let softening = params.softening;
    let near_min = min(radius, softening);
    var force_bound = radius / (near_min * near_min * near_min);
    if radius >= 2.0 * softening {
        // Maximize R sin(angle) / (epsilon² + (R²-epsilon²) sin²(angle))^(3/2).
        force_bound = 0.385 / (softening * softening * sqrt(1.0 - (softening / radius) * (softening / radius)));
    }
    let far_bound = 1.0 / (radius * radius);
    let gap = arc(a.at, b.at);
    let near_end = min(diameter, 0.5 * PI * radius);
    let near_span = max(0.0, near_end - gap);
    let far_span = max(0.0, diameter - max(near_end, gap));
    return a.material.x * b.material.x * (force_bound * near_span + far_bound * far_span);
}

fn scatter_stars(a: ClosedBody, b: ClosedBody, progenitor: ClosedBody, normal: vec4<f32>, axis: vec4<f32>,
    va: vec4<f32>, vb: vec4<f32>, energy: f32, remaining: f32, requested: u32, seed: u32) -> Pair {
    let extra = min(requested - 2u, params.nodes.z - params.count - atomicLoad(&counters.added)) & ~1u;
    let count = extra + 2u;
    let mass = progenitor.material.x;
    let fraction = b.material.x / mass;
    let at = progenitor.at;
    let velocity = progenitor.velocity;
    let angular = progenitor.spin;
    let incoming = 0.5 * energy + rotational_energy(a.spin, inertia(a)) + rotational_energy(b.spin, inertia(b));

    // If the spray cannot be paid for, reflect only closing normal motion.
    // The parents stay at their contact positions, preserving their pair
    // potential, spin, and angular momentum about the contact center.
    let normal_speed = min(0.0, dot(vb - va, normal));
    var parent_a = a;
    var parent_b = b;
    parent_a.velocity = transport(at, a.at, va + (2.0 * fraction * normal_speed) * normal);
    parent_b.velocity = transport(at, b.at, vb - (2.0 * (1.0 - fraction) * normal_speed) * normal);

    var fragment = progenitor;
    fragment.material.x = mass / f32(count);
    let is_debris = progenitor.state.activity < 0.0 || fragment.material.x <= 0.20 * params.matter.x;
    fragment.state.activity = select(0.0, -1.0 - mix(ionization(a), ionization(b), fraction), is_debris);
    fragment.state.style = pack_style(mix(unpack_style(a.state.style), unpack_style(b.state.style), fraction));
    if is_debris && params.rules.w != 0.0 {
        let heat = mix(thermal_state(a).x, thermal_state(b).x, fraction);
        fragment.state.auxiliary = pack_thermal(vec2(heat, 0.0));
    }
    fragment = resize(fragment);
    let radii = a.material.y + b.material.y;
    let shell = min(0.6 * params.radius, max(2.0 * radii, 6.0 * fragment.material.y * sqrt(f32(count))));
    let budget = incoming - breakup_separation_budget(a, b, 2.0 * SPRAY_OUTER * shell);
    if budget <= 0.0 {
        return Pair(drift(parent_a, remaining), drift(parent_b, remaining));
    }
    let speed = sqrt(2.0 * budget / mass);
    let stretch = unit(velocity) * sqrt(0.8 * smoothstep(0.0, max(1e-10, 0.25 * speed), length(velocity)));
    let flatten = unit(angular) * sqrt(0.35 * spin_fraction(progenitor));

    // Solve for the common angular velocity that minimizes the combined spin
    // and orbital kinetic energy at fixed total angular momentum. Normalize
    // the inertia tensor by mass * shell² to keep it well scaled.
    let intrinsic = inertia(fragment) / (fragment.material.x * shell * shell);
    let moment_scale = mass * shell * shell;
    var omega = vec4(0.0);
    var mean_speed2 = 0.0;
    if count == 2u {
        let sample = spray_sample(at, axis, stretch, flatten, shell, count, seed, 0u);
        let ray = unit(sample.lever);
        let parallel = dot(angular, ray) * ray;
        let orbital = dot(sample.lever, sample.lever) / (shell * shell);
        omega = (parallel / intrinsic + (angular - parallel) / (intrinsic + orbital)) / moment_scale;
        mean_speed2 = sample.speed * sample.speed;
    } else {
        let x = perpendicular(at, vec4(0.0));
        let y = perpendicular(at, x);
        let z = cross4(at, x, y);
        var diagonal = vec3(0.0);
        var off_diagonal = vec3(0.0);
        for (var i = 0u; i < count / 2u; i++) {
            let sample = spray_sample(at, axis, stretch, flatten, shell, count, seed, i);
            let lever = vec3(dot(x, sample.lever), dot(y, sample.lever), dot(z, sample.lever)) / shell;
            diagonal += vec3(dot(lever, lever)) - lever * lever;
            off_diagonal -= lever.xxy * lever.yzz;
            mean_speed2 += sample.speed * sample.speed;
        }
        let average = 2.0 / f32(count);
        diagonal = diagonal * average + vec3(intrinsic);
        off_diagonal *= average;
        mean_speed2 *= average;
        let col_x = vec3(diagonal.x, off_diagonal.x, off_diagonal.y);
        let col_y = vec3(off_diagonal.x, diagonal.y, off_diagonal.z);
        let col_z = vec3(off_diagonal.y, off_diagonal.z, diagonal.z);
        let determinant = dot(col_x, cross(col_y, col_z));
        if determinant <= 1e-8 {
            return Pair(drift(parent_a, remaining), drift(parent_b, remaining));
        }
        let momentum = vec3(dot(x, angular), dot(y, angular), dot(z, angular));
        let solved = vec3(dot(momentum, cross(col_y, col_z)), dot(momentum, cross(col_z, col_x)),
            dot(momentum, cross(col_x, col_y))) / (determinant * moment_scale);
        omega = x * solved.x + y * solved.y + z * solved.z;
    }

    let radial_energy = budget - 0.5 * dot(angular, omega);
    if !(radial_energy > 0.0) {
        return Pair(drift(parent_a, remaining), drift(parent_b, remaining));
    }
    // Claim slots only after the energy check succeeds. A competing burst
    // may claim them first, in which case the parents keep their slots.
    let first = reserve(extra);
    if first == EMPTY {
        return Pair(drift(parent_a, remaining), drift(parent_b, remaining));
    }

    let radial_speed = sqrt(2.0 * radial_energy / (mass * mean_speed2));
    fragment.spin = inertia(fragment) * omega;
    var pair = Pair(fragment, fragment);
    for (var i = 0u; i < count; i += 2u) {
        let sample = spray_sample(at, axis, stretch, flatten, shell, count, seed, i / 2u);
        let launch = (radial_speed * sample.speed) * unit(sample.lever) + cross4(at, omega, sample.lever);
        fragment.velocity = velocity + launch;
        let positive = drift(place(fragment, sample.lever), remaining);
        fragment.velocity = velocity - launch;
        let negative = drift(place(fragment, -sample.lever), remaining);
        if i == 0u {
            pair = Pair(positive, negative);
        } else {
            output[first + i - 2u] = positive;
            output[first + i - 1u] = negative;
        }
    }
    return pair;
}

fn strip_mixed(a0: ClosedBody, b0: ClosedBody, center: vec4<f32>, normal: vec4<f32>, velocity: vec4<f32>, angular: vec4<f32>,
    speed: f32, remaining: f32, donor_a: bool, index: u32) -> Pair {
    var a = a0;
    var b = b0;
    var fragment = b;
    if donor_a { fragment = a; }
    fragment.material.x *= 0.32;
    if donor_a { a.material.x -= fragment.material.x; }
    else { b.material.x -= fragment.material.x; }
    a = resize(a);
    b = resize(b);
    fragment = resize(fragment);
    let shell = 2.5 * (a.material.y + b.material.y + fragment.material.y);
    let mass = a.material.x + b.material.x + fragment.material.x;
    let side = perpendicular(center, normal);
    let raw_a = -normal;
    let raw_b = normal;
    let raw_c = side;
    let mean = (raw_a * a.material.x + raw_b * b.material.x + raw_c * fragment.material.x) / mass;
    a.at = center;
    b.at = center;
    fragment.at = center;
    a.velocity = velocity + speed * (raw_a - mean);
    b.velocity = velocity + speed * (raw_b - mean);
    fragment.velocity = velocity + speed * (raw_c - mean);
    a.spin = angular * (a.material.x / mass);
    b.spin = angular * (b.material.x / mass);
    fragment.spin = angular * (fragment.material.x / mass);
    output[index] = drift(place(fragment, shell * (raw_c - mean)), remaining);
    return Pair(drift(place(a, shell * (raw_a - mean)), remaining), drift(place(b, shell * (raw_b - mean)), remaining));
}

fn collide(a0: ClosedBody, b0: ClosedBody, encounter: Choice, seed: u32, crowded: bool) -> Pair {
    var a = drift(a0, encounter.time);
    var b = drift(b0, encounter.time);
    let m1 = a.material.x;
    let m2 = b.material.x;
    let mass = m1 + m2;
    let fraction = m2 / mass;
    let distance = arc(a.at, b.at);
    let outward = relative_at(a.at, b.at);
    let toward = select(unit(tangent(a.at, a.velocity - transport(b.at, a.at, b.velocity))), unit(outward), length(outward) > 1e-12);
    let center = place(a, toward * (distance * fraction)).at;
    let normal = transport(a.at, center, toward);
    let va = transport(a.at, center, a.velocity);
    let vb = transport(b.at, center, b.velocity);
    let sa = transport(a.at, center, a.spin);
    let sb = transport(b.at, center, b.spin);
    let relative = vb - va;
    let velocity = mix(va, vb, fraction);
    let orbital = (m1 * fraction * distance) * cross4(center, normal, relative);
    let radii = a.material.y + b.material.y;
    let escape = 2.0 * mass / max(radii, 1e-10);
    let v2 = dot(relative, relative);
    let speed = sqrt(v2);
    let normal_speed = dot(relative, normal);
    let directness = max(0.0, -normal_speed / max(speed, 1e-20));
    let remainder = params.rules.z - encounter.time;
    let thermal_pair = params.rules.w != 0.0 && settling_material(a) && settling_material(b);
    let settling_capture = encounter.category == SETTLING_CAPTURE;
    let has_history = a.state.auxiliary != 0u || b.state.auxiliary != 0u;
    let settling_rebound = thermal_pair && encounter.category == HIT && (crowded || has_history) && v2 <= 4.0 * escape;
    let gentle = v2 < 0.35 * escape && distance <= 1.2 * radii && a.state.kind == STAR && b.state.kind == STAR;
    let flyby = encounter.category == FLYBY && !gentle;
    if !settling_capture && !(settling_rebound && has_history) && !flyby && merge_allowed(a, b, v2, escape, encounter.category != HIT) {
        let product = merge(a, b, center, velocity, sa + sb + orbital);
        if params.profiles.y == 0u || a.state.kind != STAR || b.state.kind != STAR || length(product.spin) <= spin_limit(product) {
            let ka = a.state.kind;
            let kb = b.state.kind;
            if (ka == HOLE || ka == NEUTRON) && (kb == HOLE || kb == NEUTRON) {
                merger_light(center, seed, ka == NEUTRON || kb == NEUTRON);
            }
            b.material.x = 0.0;
            return Pair(drift(product, remainder), b);
        }
    }
    if settling_capture || settling_rebound {
        if settling_capture && !crowded {
            return Pair(drift(a, remainder), drift(b, remainder));
        }
        a.at = center;
        b.at = center;
        a.velocity = va;
        b.velocity = vb;
        a.spin = sa;
        b.spin = sb;
        return settle_contact(a, b, normal, distance, remainder, crowded, settling_capture);
    }
    if !flyby && a.state.kind == STAR && b.state.kind == STAR {
        let donor = min(m1, m2);
        let comparable = donor >= 0.20 * mass;
        let base = params.profiles.y != 0u;
        let energy = m1 * fraction * v2;
        let angular = sa + sb + orbital;
        var product = merge(a, b, center, velocity, angular);
        let axis = select(normal, unit(relative), speed > 1e-12);
        let burst = encounter.category == HIT && mass > params.matter.w &&
            (!base || (v2 >= 4.0 * escape && directness >= 0.85 && comparable));
        if burst {
            return scatter_stars(a, b, product, normal, axis, va, vb, energy, remainder, 2048u, seed);
        }
        let bound = v2 <= escape || encounter.category == CAPTURE;
        if !base && donor >= 0.20 * params.matter.x && (mass >= 4.0 * params.matter.x || (!bound && directness >= 0.65)) {
            return scatter_stars(a, b, product, normal, axis, va, vb, energy, remainder, 12u, seed);
        }
        if base && (bound || (directness >= 0.85 && comparable)) {
            let shed = select(0.02, 0.10, !bound || length(angular) > spin_limit(product));
            let survivor = min(mass * (1.0 - shed), params.matter.w);
            if survivor >= 0.80 * mass {
                var debris = product;
                debris.state.activity = -1.0;
                return redistribute_pair(product, debris, center, normal, velocity, angular,
                    survivor, max(0.004, 1.1 * sqrt(escape)), remainder);
            }
        }
    }
    if flyby && a.state.kind == STAR && b.state.kind == STAR && distance < 1.2 * radii
        && distance >= 0.75 * radii && v2 > escape && random(seed) < 0.25
        && !(params.profiles.y != 0u && v2 >= 4.0 * escape) {
        let index = reserve(1u);
        if index != EMPTY {
            return strip_mixed(a, b, center, normal, velocity, sa + sb + orbital,
                max(0.004, 0.45 * speed), remainder, m1 < m2, index);
        }
    }
    if !flyby && ((a.state.kind == NEUTRON && b.state.kind == STAR) || (b.state.kind == NEUTRON && a.state.kind == STAR))
        && params.count + atomicLoad(&counters.added) < params.nodes.z {
        let neutron_first = a.state.kind == NEUTRON;
        let neutron_mass = select(m2, m1, neutron_first);
        let star_mass = mass - neutron_mass;
        let tear_neutron = v2 > 4.0 * escape && star_mass > 1.5 * neutron_mass;
        let index = reserve(1u);
        if index != EMPTY {
            return strip_mixed(a, b, center, normal, velocity, sa + sb + orbital,
                max(0.004, 0.55 * speed), remainder, neutron_first == tear_neutron, index);
        }
    }
    let ia = inertia(a);
    let ib = inertia(b);
    let arm = max(distance, radii) * vec2(a.material.y, b.material.y) / radii;
    let rolling = limit(sa * (arm.x / ia), max(0.004, 2.0 * speed))
        + limit(sb * (arm.y / ib), max(0.004, 2.0 * speed));
    let lateral = relative - normal_speed * normal;
    let slip = lateral - cross4(center, rolling, normal);
    if flyby {
        let falloff = clamp((FLYBY_RANGE - distance / radii) / (FLYBY_RANGE - 1.0), 0.0, 1.0);
        let inverse_mass = 1.0 / m1 + 1.0 / m2;
        let effective = inverse_mass + arm.x * arm.x / ia + arm.y * arm.y / ib;
        var impulse = -0.12 * falloff * falloff * slip / effective;
        if a.state.kind == STAR && b.state.kind == STAR {
            let gradient = dipole_gradient(stellar_moment(a, sa), stellar_moment(b, sb), normal);
            let coupling = min(0.02, 0.01 * params.rules.y) * speed;
            let ratio = radii / max(distance, radii);
            impulse += gradient * (coupling * ratio * ratio * ratio * ratio * falloff / inverse_mass);
        }
        let torque = cross4(center, normal, impulse);
        a.velocity = transport(center, a.at, va - impulse / m1);
        b.velocity = transport(center, b.at, vb + impulse / m2);
        a.spin = transport(center, a.at, sa - arm.x * torque);
        b.spin = transport(center, b.at, sb - arm.y * torque);
        return Pair(drift(a, remainder), drift(b, remainder));
    }

    var exchange = vec2(0.0);
    if a.state.kind == STAR && b.state.kind == STAR {
        let donor = min(m1, m2);
        let amount = max(0.0, min(donor - 0.13 * params.matter.x, donor * mix(0.04, 0.18, directness)));
        let room = max(vec2(0.0), params.matter.w - vec2(m1, m2));
        let net = clamp(select(-amount, amount, m1 <= m2), -room.x, room.y);
        let swap = select(0.0, 0.05 * donor, mass > params.matter.w);
        exchange = vec2(swap) + max(vec2(0.0), vec2(net, -net));
    }
    a.material.x = m1 - exchange.x + exchange.y;
    b.material.x = m2 - exchange.y + exchange.x;
    let h = a.material.w;
    a.material.w = mix(h, b.material.w, exchange.y / a.material.x);
    b.material.w = mix(b.material.w, h, exchange.x / b.material.x);
    a = resize(a);
    b = resize(b);
    let share = b.material.x / mass;
    let reduced = a.material.x * share;
    let max_speed2 = v2 * (m1 * fraction / reduced);
    let rebound = min(max(-normal_speed * 0.82, 0.08 * sqrt(escape)), sqrt(max_speed2));
    let slide = lateral - 0.10 * slip;
    let speed_budget = max(0.0, max_speed2 - rebound * rebound);
    let outgoing = normal * rebound + limit(slide, sqrt(speed_budget));
    let gap = 1.02 * (a.material.y + b.material.y);
    let correction = orbital - reduced * gap * cross4(center, normal, outgoing);
    let carry_spin = sb * (exchange.y / m2) - sa * (exchange.x / m1);
    let spin_share = inertia(a) / (inertia(a) + inertia(b));
    a.at = center;
    b.at = center;
    a.velocity = velocity - outgoing * share;
    b.velocity = velocity + outgoing * (1.0 - share);
    a.spin = sa + carry_spin + spin_share * correction;
    b.spin = sb - carry_spin + (1.0 - spin_share) * correction;
    return Pair(drift(place(a, -normal * (gap * share)), remainder),
        drift(place(b, normal * (gap * (1.0 - share))), remainder));
}

@compute @workgroup_size(64)
fn drift_paths(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let rank = slot(id, groups);
    if rank >= params.count { return; }
    let i = order[rank];
    let partner = choices[i].partner;
    if partner == EMPTY || choices[partner].partner != i {
        output[i] = drift(path(i), params.rules.z);
    } else if i < partner {
        let work = atomicAdd(&counters.contact_count, 1u);
        // The magnetic list has finished serving the kick pass.
        order[params.nodes.z + work] = i;
    }
}

@compute @workgroup_size(64)
fn resolve(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let rank = slot(id, groups);
    if rank >= atomicLoad(&counters.contact_count) { return; }
    let i = order[params.nodes.z + rank];
    let partner = choices[i].partner;
    let choice = choices[i];
    let a = path(i);
    let b = path(partner);
    let seed = i * 0x9e3779b9u ^ partner ^ params.nodes.w;
    let crowded = params.rules.w != 0.0 && max(choice.separation, choices[partner].separation) > 0.0;
    let pair = collide(a, b, choice, seed, crowded);
    if choice.category != FLYBY && (choice.category != SETTLING_CAPTURE || pair.b.material.x == 0.0) {
        atomicAdd(&counters.resolved_count, 1u);
    }
    if a.state.kind != HOLE && b.state.kind != HOLE {
        let center = unit(drift(a, choice.time).at + drift(b, choice.time).at);
        if choice.category == FLYBY { spark(center, seed); }
        if choice.category == HIT { impact_flash(center, seed); }
    }
    output[i] = pair.a;
    output[partner] = pair.b;
}
