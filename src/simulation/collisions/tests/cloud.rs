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
    assert!(kinetic_energy(&output, false) < 0.96 * kinetic_energy(&input, false));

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
        queue.submit([encoder.finish()]);
        let stats = readback::<CollisionStats>(&device, &stats_out)[0];
        stats_out.unmap();
        let bodies = readback::<Body>(&device, &bodies_out);
        bodies_out.unmap();
        let gas = cloud_shape(&bodies, HYDROGEN_CLOUD, 0.0);
        let stars = cloud_shape(&bodies, BURNING, 0.0);
        let outer_stars = cloud_shape(&bodies, BURNING, 0.12);
        eprintln!("step {}: {} stars, {} gas, gas {gas:.3?}, stars {stars:.3?}, outer stars {outer_stars:.3?}",
            batch * 24, stats.stars, stats.gas_clouds);
        settled |= stats.stars < 100 && gas.is_some_and(|g| g.0 < 0.65 * initial_shape.0 && g.1 > 0.6);
        if batch == 30 && settled && stats.stars > 100 && outer_stars.is_some_and(|s| s.0 < 0.50 && s.2 > 0.70) { return; }
    }
    panic!("Gas and newly formed stars did not settle into a rotating disk");
}
