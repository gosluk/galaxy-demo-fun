use super::*;
use crate::{scenario::AVAILABLE, simulation::Simulation};

fn parcel(rules: StellarRules, x: f32, vx: f32, ratio: f32) -> Body {
    let mut gas = Body::new([x, 0.0, 0.0], [vx, 0.01, 0.0], ratio * rules.reference_mass);
    gas.kind = HYDROGEN_CLOUD;
    gas.hydrogen = 1.0;
    gas.base_radius = rules.reference_radius * (2.8 * ratio.cbrt());
    gas.velocity_radius[3] = gas.base_radius;
    gas
}

#[test]
fn hot_cartesian_gas_cools_before_star_formation() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let mut gas = parcel(rules, 0., 0., 0.30);
    gas.burst_pending = 0x3400; // Half-float 0.25, the square root of normalized heat.
    let (hot, _) = step(&device, &queue, &[gas], rules, 0);
    assert_eq!(hot[0].kind, HYDROGEN_CLOUD);
    assert!((0 < hot[0].burst_pending) && hot[0].burst_pending < gas.burst_pending);
    gas.burst_pending = 0;
    let (cold, _) = step(&device, &queue, &[gas], rules, 0);
    assert_eq!(cold[0].kind, BURNING);
}

fn surrounding_stars(rules: StellarRules, mass_ratio: f32) -> [Body; 4] {
    // Inside one pressure cell, beyond the target's interaction radius.
    std::array::from_fn(|i| {
        let mut body = star(rules, 0.004 + 0.006 * i as f32, 0.010, 0., mass_ratio);
        body.velocity_radius[1] = 0.01;
        body
    })
}

#[test]
fn pressure_ignites_hot_gas_below_the_quiet_mass_threshold() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules { gas_settling: true, ..StellarRules::new(2e-5) };
    let mut gas = parcel(rules, 0.010, 0., 0.03);
    gas.position_mass[1] = 0.004;
    gas.burst_pending = 0x2c00;
    // Use the same deterministic ignition roll on each test run.
    let slot = 17;
    let mut crowded = vec![Body::zeroed(); slot];
    crowded.push(gas);
    let (quiet, _) = step(&device, &queue, &crowded, rules, 0);
    assert_eq!(quiet[slot].kind, HYDROGEN_CLOUD);

    let surrounding = surrounding_stars(rules, 20.0);
    crowded.extend(surrounding);
    let (formed, _) = step(&device, &queue, &crowded, rules, 0);
    assert_conserved(&crowded, &formed, surrounding.len() + 1, rules.reference_mass);
    assert_eq!(formed[slot].kind, BURNING);
    assert!(formed[slot].activity > 0.0);
    assert!((formed[slot].activity / rules.fuel_rate(gas.position_mass[3]) - 1.0).abs() < 1e-5);
}

#[test]
fn pressure_allows_stars_to_grow_past_the_quiet_mass_limit() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules { gas_settling: true, ..StellarRules::new(2e-5) };
    let mut primary = star(rules, 0.01, 0.004, 0., 19.0);
    primary.velocity_radius[1] = 0.01;
    let mut gas = parcel(rules, 0.0101, 0., 15.0);
    gas.position_mass[1] = 0.004;
    let pair = [primary, gas];
    let (quiet, _) = step(&device, &queue, &pair, rules, 1);
    assert_conserved(&pair, &quiet, 2, rules.reference_mass);

    let mut crowded = pair.to_vec();
    crowded.extend(surrounding_stars(rules, 16.0));
    let (grown, _) = step(&device, &queue, &crowded, rules, 1);
    assert_conserved(&crowded, &grown, crowded.len() - 1, rules.reference_mass);
    assert_eq!(grown[0].kind, BURNING);
    let expected_radius = rules.reference_radius * 34.0_f32.powf(0.55);
    assert!((grown[0].base_radius / expected_radius - 1.0).abs() < 1e-5);
}

#[test]
fn pressure_captures_slow_gas_beyond_contact_without_a_contact_history() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules { gas_settling: true, ..StellarRules::new(2e-5) };
    let mut a = parcel(rules, 0.010, 0.00001, 0.12);
    a.position_mass[1] = 0.004;
    let mut b = a;
    b.velocity_radius[0] = -a.velocity_radius[0];
    b.position_mass[0] += 3.5 * a.base_radius;
    let mut input = vec![a, b];
    let (quiet, _) = step(&device, &queue, &input, rules, 0);
    assert_conserved(&input, &quiet, 2, rules.reference_mass);

    input.extend(surrounding_stars(rules, 16.0));
    let (captured, _) = step(&device, &queue, &input, rules, 1);
    assert_conserved(&input, &captured, input.len() - 1, rules.reference_mass);

    input[0].velocity_radius[0] = 0.014;
    input[1].velocity_radius[0] = -0.014;
    // Keep the hot, unbound approach outside physical contact this step.
    input[1].position_mass[0] += 0.001;
    let (unbound, _) = step(&device, &queue, &input, rules, 0);
    assert_conserved(&input, &unbound, input.len(), rules.reference_mass);
}

#[test]
fn an_overmassive_star_with_fuel_collapses_only_under_high_pressure() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules { gas_settling: true, ..StellarRules::new(2e-5) };
    let mut progenitor = star(rules, 0.010, 0.004, 0., 124.0);
    progenitor.velocity_radius[1] = 0.01;
    let mut isolated = vec![progenitor, Body::zeroed(), Body::zeroed()];
    let (quiet, _) = step(&device, &queue, &isolated, rules, 0);
    assert_eq!(quiet[0].kind, BURNING);
    assert!(quiet[0].hydrogen > 0.0);

    isolated.extend(surrounding_stars(rules, 16.0));
    let (moderate, _) = step(&device, &queue, &isolated, rules, 0);
    assert_eq!(moderate[0].kind, BURNING);

    isolated.truncate(3);
    isolated.extend(surrounding_stars(rules, 32.0));
    isolated[0] = star(rules, 0.010, 0.004, 0., 84.0);
    isolated[0].velocity_radius[1] = 0.01;
    let (lighter, _) = step(&device, &queue, &isolated, rules, 0);
    assert_eq!(lighter[0].kind, BURNING);

    isolated[0] = progenitor;
    let (collapsed, lights) = step(&device, &queue, &isolated, rules, 0);
    assert_conserved(&isolated, &collapsed, 7, rules.reference_mass);
    assert_eq!(collapsed[0].kind, BLACK_HOLE);
    assert!(collapsed[0].velocity_radius[3] < 0.0);
    assert_eq!(collapsed[1].kind, HYDROGEN_CLOUD);
    assert_eq!(lights.iter().filter(|light| light[3] != 0.0).map(|light| light[3]).collect::<Vec<_>>(), [3.0, -3.0]);

    // With no vacancies, defer the collapse and launch it after the crowd disperses.
    let full = [progenitor, isolated[3], isolated[4], isolated[5], isolated[6]];
    let (waiting, lights) = step(&device, &queue, &full, rules, 0);
    assert_eq!(waiting[0].kind, BURNING);
    assert_ne!(waiting[0].burst_pending, 0);
    assert!(lights.iter().all(|light| light[3] == 0.0));
    let (collapsed, lights) = step(&device, &queue, &[waiting[0], Body::zeroed(), Body::zeroed()], rules, 0);
    assert_eq!(collapsed[0].kind, BLACK_HOLE);
    assert_eq!(lights.iter().filter(|light| light[3] != 0.0).map(|light| light[3]).collect::<Vec<_>>(), [3.0, -3.0]);
}

#[test]
fn exhausted_cloud_stars_require_heavier_cores_to_form_black_holes() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules { gas_settling: true, ..StellarRules::new(2e-5) };
    let mut progenitor = star(rules, 0., 0., 0., 12.0);
    progenitor.hydrogen = 0.0;
    let mut input = [progenitor, Body::zeroed(), Body::zeroed()];
    let (output, _) = step(&device, &queue, &input, rules, 0);
    assert_conserved(&input, &output, 3, rules.reference_mass);
    assert_eq!(output[0].kind, NEUTRON);

    let (output, _) = step(&device, &queue, &input, StellarRules { gas_settling: false, ..rules }, 0);
    assert_eq!(output[0].kind, BLACK_HOLE);

    input[0] = star(rules, 0., 0., 0., 16.0);
    input[0].hydrogen = 0.0;
    let (output, lights) = step(&device, &queue, &input, rules, 0);
    assert_conserved(&input, &output, 3, rules.reference_mass);
    assert_eq!(output[0].kind, BLACK_HOLE);
    assert_eq!(lights.iter().filter(|light| light[3] != 0.0).map(|light| light[3]).collect::<Vec<_>>(), [1.0, -1.0]);
}

#[test]
fn thermal_capture_requires_cool_bound_material_with_contact_history() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules { gas_settling: true, ..StellarRules::new(2.7e-8) };
    let mut a = parcel(rules, 0., 0.00001, 0.25);
    let mut b = parcel(rules, 0., -0.00001, 0.25);
    b.position_mass[0] = 1.15 * (a.base_radius + b.base_radius);
    let (without_history, _) = step(&device, &queue, &[a, b], rules, 0);
    assert_conserved(&[a, b], &without_history, 2, rules.reference_mass);
    a.burst_pending = 0x4000_3400; // Recent contacts, but too much heat to bind.
    let (hot, _) = step(&device, &queue, &[a, b], rules, 0);
    assert_conserved(&[a, b], &hot, 2, rules.reference_mass);
    a.burst_pending = 0x4000_0000;
    let (cooled, _) = step(&device, &queue, &[a, b], rules, 1);
    assert_conserved(&[a, b], &cooled, 1, rules.reference_mass);
    assert_eq!(cooled[0].kind, HYDROGEN_CLOUD);
}

#[test]
fn settling_gas_dissipates_motion_and_keeps_sparse_mergers_gaseous() {
    let Some((device, queue)) = gpu() else { return; };
    let mut rules = StellarRules::new(2.7e-8);
    rules.gas_settling = true;
    let mut input = Vec::new();
    for i in 0..12 {
        let center = i as f32 * 0.1875;
        input.extend([parcel(rules, center - 0.005, 0.08, 0.02), parcel(rules, center + 0.005, -0.08, 0.03)]);
    }
    let (output, _) = step(&device, &queue, &input, rules, 0);
    assert_conserved(&input, &output, input.len(), rules.reference_mass);
    let lost = kinetic_energy(&input, false) - kinetic_energy(&output, false);
    assert!(lost > 0.04 * kinetic_energy(&input, false));
    // Values are normal half floats at this scale. Decode the heat before comparing.
    let stored: f64 = output.iter().filter(|body| body.burst_pending != 0).map(|body| {
        let root = body.burst_pending & 0xffff;
        let value = (1. + f64::from(root & 1023) / 1024.) * 2_f64.powi((root >> 10) as i32 - 15);
        value.powi(2) * f64::from(rules.reference_mass / rules.reference_radius) * f64::from(body.position_mass[3])
    }).sum();
    let cooled = lost * (-1_f64 / (30. * 0.6)).exp();
    assert!((stored - cooled).abs() < 0.005 * cooled, "{stored} != {cooled}");

    let isolated = [parcel(rules, 0.0, 0.0, 0.14), parcel(rules, 0.0001, 0.0, 0.14)];
    let (merged, _) = step(&device, &queue, &isolated, rules, 1);
    assert_conserved(&isolated, &merged, 1, rules.reference_mass);
    assert_eq!(merged[0].kind, HYDROGEN_CLOUD);
}

fn cloud_shape(bodies: &[Body], kind: u32, inner_radius: f64) -> Option<(f64, f64, f64)> {
    let axis = [0.28, 0.92, 0.274_226_2];
    let mass: f64 = bodies.iter().map(|b| f64::from(b.position_mass[3])).sum();
    let center: [f64; 3] = std::array::from_fn(|i| bodies.iter().map(|b|
        f64::from(b.position_mass[i]) * f64::from(b.position_mass[3])).sum::<f64>() / mass);
    let velocity: [f64; 3] = std::array::from_fn(|i| bodies.iter().map(|b|
        f64::from(b.velocity_radius[i]) * f64::from(b.position_mass[3])).sum::<f64>() / mass);
    let mut vertical = 0.0;
    let mut radial = 0.0;
    let mut rotation = 0.0;
    let mut speed = 0.0;
    let mut prograde_mass = 0.0;
    let mut selected = 0.0;
    for b in bodies.iter().filter(|b| b.kind == kind && b.position_mass[3] > 0.0) {
        let r: [f64; 3] = std::array::from_fn(|i| f64::from(b.position_mass[i]) - center[i]);
        let v: [f64; 3] = std::array::from_fn(|i| f64::from(b.velocity_radius[i]) - velocity[i]);
        let distance_sq = r.iter().map(|x| x * x).sum::<f64>();
        if distance_sq > 1.0 || distance_sq < inner_radius * inner_radius { continue; }
        let height_sq = r.iter().zip(axis).map(|(x, a)| x * a).sum::<f64>().powi(2);
        let radius_sq = (distance_sq - height_sq).max(0.0);
        let m = f64::from(b.position_mass[3]);
        let tangent = [axis[1] * r[2] - axis[2] * r[1], axis[2] * r[0] - axis[0] * r[2],
            axis[0] * r[1] - axis[1] * r[0]];
        vertical += m * height_sq;
        radial += m * radius_sq;
        if radius_sq > 1e-12 {
            let tangential_speed = v.iter().zip(tangent).map(|(x, t)| x * t).sum::<f64>() / radius_sq.sqrt();
            rotation += m * tangential_speed;
            if tangential_speed > 0.0 { prograde_mass += m; }
        }
        speed += m * v.iter().map(|x| x * x).sum::<f64>();
        selected += m;
    }
    (radial > 0.0 && speed > 0.0).then(|| (
        (2.0 * vertical / radial).sqrt(), rotation / (selected * speed).sqrt(), prograde_mass / selected,
    ))
}

#[test]
fn seeded_hydrogen_cloud_forms_burning_stars() {
    verify_seeded_cloud_ignition(Some(65_536.0));
}

#[test]
#[ignore = "steps the full 844,000-particle scenario"]
fn default_hydrogen_cloud_forms_burning_stars() {
    verify_seeded_cloud_ignition(None);
}

fn verify_seeded_cloud_ignition(particles: Option<f64>) {
    let Some((device, queue)) = gpu() else { return; };
    let scenario = AVAILABLE.iter().find(|scenario| scenario.id == "hydrogen-cloud").unwrap();
    let mut values = scenario.defaults();
    if let Some(count) = particles { values[0] = count; }
    let scene = scenario.initial_scene(&values).unwrap();
    let initial = CollisionStats::initial(&scene.bodies);
    let sim = Simulation::new(&device, &queue, &scene, initial);
    let stats_out = readback_buffer(&device, std::mem::size_of::<CollisionStats>() as u64);
    let bodies_out = readback_buffer(&device, sim.bodies.size());
    for batch in 1..=16 {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for _ in 0..8 {
            sim.step(&mut encoder);
        }
        sim.copy_collision_stats(&mut encoder, &stats_out);
        encoder.copy_buffer_to_buffer(&sim.bodies, 0, &bodies_out, 0, sim.bodies.size());
        submit_and_wait(&device, &queue, encoder);
        let stats = readback::<CollisionStats>(&device, &stats_out)[0];
        stats_out.unmap();
        let burning = readback::<Body>(&device, &bodies_out).iter()
            .filter(|body| body.kind == BURNING && body.activity > 0.0).count();
        bodies_out.unmap();
        eprintln!("cloud step {}: {burning} burning stars, {} neutron stars, {} black holes, {} gas parcels",
            batch * 8, stats.neutron_stars, stats.black_holes, stats.gas_clouds);
        if burning > 0 {
            assert_eq!(stats.black_holes, 0, "a black hole preceded the first wave of stars");
            return;
        }
    }
    panic!("The seeded cloud did not form a burning star");
}

#[test]
#[ignore = "runs hundreds of GPU physics steps"]
fn cold_cloud_forms_stars_from_gas() {
    let Some((device, queue)) = gpu() else {
        eprintln!("Skipping cloud scenario GPU test without a graphics adapter");
        return;
    };
    let scenario = AVAILABLE.iter().find(|scenario| scenario.id == "hydrogen-cloud").unwrap();
    let scene = scenario.initial_scene(&scenario.defaults()).unwrap();
    let initial = CollisionStats::initial(&scene.bodies);
    assert_eq!(initial.stars, 0);
    assert_eq!(initial.gas_clouds, 844_000);
    let initial_shape = cloud_shape(&scene.bodies, HYDROGEN_CLOUD, 0.0).unwrap();
    eprintln!("initial gas shape and rotation: {initial_shape:.3?}");

    let sim = Simulation::new(&device, &queue, &scene, initial);
    let stats_out = readback_buffer(&device, std::mem::size_of::<CollisionStats>() as u64);
    let bodies_out = readback_buffer(&device, sim.bodies.size());
    let mut settled = false;
    for batch in 1..=30 {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for _ in 0..24 {
            sim.step(&mut encoder);
        }
        sim.copy_collision_stats(&mut encoder, &stats_out);
        encoder.copy_buffer_to_buffer(&sim.bodies, 0, &bodies_out, 0, sim.bodies.size());
        submit_and_wait(&device, &queue, encoder);
        let stats = readback::<CollisionStats>(&device, &stats_out)[0];
        stats_out.unmap();
        let bodies = readback::<Body>(&device, &bodies_out);
        bodies_out.unmap();
        let gas = cloud_shape(&bodies, HYDROGEN_CLOUD, 0.0);
        let stars = cloud_shape(&bodies, BURNING, 0.0);
        let outer_stars = cloud_shape(&bodies, BURNING, 0.12);
        eprintln!("step {}: {} stars, {} neutron stars, {} black holes, {} gas, gas {gas:.3?}, stars {stars:.3?}, outer stars {outer_stars:.3?}",
            batch * 24, stats.stars - stats.star_particles, stats.neutron_stars, stats.black_holes, stats.gas_clouds);
        // Check that the cloud flattens while it is still predominantly gas.
        settled |= stats.gas_clouds > initial.gas_clouds * 99 / 100 &&
            gas.is_some_and(|g| g.0 < 0.65 * initial_shape.0 && g.1 > 0.6);
        if batch == 30 && settled && stats.stars - stats.star_particles > 100 &&
            outer_stars.is_some_and(|s| s.0 < 0.50 && s.2 > 0.70) { return; }
    }
    panic!("Gas and newly formed stars did not settle into a rotating disk");
}
