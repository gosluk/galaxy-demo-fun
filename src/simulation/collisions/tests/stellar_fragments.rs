use super::*;
use crate::simulation::{InitialScene, Simulation};

fn heavy_pair(rules: StellarRules, x: f32) -> [Body; 2] {
    let mut first = star(rules, x - 0.0004, 0., 0.001, 12.);
    let mut second = star(rules, x + 0.0004, 0., -0.001, 8.);
    rules.ignite(&mut first, 0.48);
    rules.ignite(&mut second, 0.72);
    first.spin = [3e-11, -1e-11, 2e-11];
    second.spin = [-2e-11, 0., 1e-11];
    [first, second]
}

#[test]
fn cartesian_breakups_budget_pair_gravity_and_spin() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let energy = |bodies: &[Body], rewind: bool| {
        let live: Vec<_> = bodies.iter().filter(|body| body.position_mass[3] > 0.).collect();
        let mut potential = 0.;
        for (i, a) in live.iter().enumerate() {
            for b in &live[i + 1..] {
                let distance_squared: f64 = (0..3).map(|axis| {
                    let delta = f64::from(a.position_mass[axis]) - f64::from(b.position_mass[axis]);
                    let sweep = (f64::from(a.velocity_radius[axis]) - f64::from(b.velocity_radius[axis])) / 30.;
                    (delta - if rewind { sweep } else { 0. }).powi(2)
                }).sum();
                let softening = f64::from(crate::simulation::SOFTENING);
                potential -= f64::from(a.position_mass[3]) * f64::from(b.position_mass[3]) /
                    (distance_squared + softening.powi(2)).sqrt();
            }
        }
        kinetic_energy(bodies, true) + potential
    };
    for (mass_ratio, expected_fragments) in [(10., 12), (12., 2048)] {
        for (speed, expected) in [(0., 2), (0.001, expected_fragments), (0.12, expected_fragments)] {
            let mut input = vec![Body::zeroed(); 2048];
            input[0] = star(rules, -0.0004, 0., speed, mass_ratio);
            input[1] = star(rules, 0.0004, 0., -speed, mass_ratio);
            for parent in &mut input[..2] { parent.velocity_radius[1] = 0.; }
            // Initial overlap makes the impact time zero.
            let (out, _) = step(&device, &queue, &input, rules, 1);
            assert_conserved(&input, &out, expected, rules.reference_mass);
            let before = energy(&input, false);
            let launch = energy(&out, true);
            assert!(launch <= before + before.abs() * 2e-5 + 1e-18, "{mass_ratio}, {speed}: {before} -> {launch}");
        }
    }
}

#[test]
fn simultaneous_stellar_breakups_share_a_partly_full_pool() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let mut input = [heavy_pair(rules, -0.04), heavy_pair(rules, 0.04)].concat();
    input.resize(9, Body::zeroed());
    let (out, lights) = step(&device, &queue, &input, rules, 2);
    assert_conserved(&input, &out, 9, rules.reference_mass);
    assert_eq!(lights.iter().filter(|l| l[3] > 0.0).count(), 2);
    for sign in [-1., 1.] {
        let fragments: Vec<_> = out.iter().filter(|b| b.position_mass[0] * sign > 0.).collect();
        assert!(fragments.len() >= 2);
        let total: f32 = fragments.iter().map(|b| b.position_mass[3] / rules.reference_mass).sum();
        assert!((total - 20.).abs() < 1e-5);
        assert!(fragments.iter().all(|b| b.kind == BURNING && (b.hydrogen - 0.576).abs() < 0.0005));
    }
}

#[test]
fn massive_stellar_collision_scatters_in_three_dimensions_and_stays_dispersed() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let pair = heavy_pair(rules, 0.);
    let mut input = pair.to_vec();
    input.resize(16, Body::zeroed());
    let (burst, _) = step(&device, &queue, &input, rules, 1);
    assert_conserved(&input, &burst, 12, rules.reference_mass);
    let fragments: Vec<_> = burst.iter().filter(|b| b.position_mass[3] > 0.).collect();
    assert!(fragments.iter().all(|b| b.kind == BURNING && b.position_mass[3] < pair[1].position_mass[3]));
    for axis in 0..3 {
        let drift = if axis == 1 { 0.003 } else { 0. };
        assert!(fragments.iter().any(|b| b.velocity_radius[axis] > drift + 0.01));
        assert!(fragments.iter().any(|b| b.velocity_radius[axis] < drift - 0.01));
    }
    assert!(fragments.iter().skip(1).any(|b| {
        let a = fragments[0].spin;
        let b = b.spin;
        let dot: f32 = a.iter().zip(b).map(|(a, b)| a * b).sum();
        let length = |v: [f32; 3]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        dot.abs() < 0.8 * length(a) * length(b)
    }));
    for (i, a) in fragments.iter().enumerate() {
        for b in &fragments[i + 1..] {
            let distance_squared: f32 = (0..3).map(|axis| (a.position_mass[axis] - b.position_mass[axis]).powi(2)).sum();
            assert!(distance_squared > (a.velocity_radius[3] + b.velocity_radius[3]).powi(2));
        }
    }

    let mut scene = InitialScene::new(rules.reference_mass, 3);
    scene.bodies.extend(pair);
    scene.bodies.push(Body::new([0.; 3], [0.; 3], 0.01));
    let sim = Simulation::new(&device, &queue, &scene, CollisionStats::initial(&scene.bodies));
    let body_out = readback_buffer(&device, sim.bodies.size());
    let stats_out = readback_buffer(&device, std::mem::size_of::<CollisionStats>() as u64);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    for _ in 0..30 { sim.step(&mut encoder); }
    sim.copy_collision_stats(&mut encoder, &stats_out);
    encoder.copy_buffer_to_buffer(&sim.bodies, 0, &body_out, 0, body_out.size());
    queue.submit([encoder.finish()]);
    assert_eq!(readback::<CollisionStats>(&device, &stats_out),
        [CollisionStats { stars: 12, resolved: 1, ..Default::default() }]);
    for body in readback::<Body>(&device, &body_out).iter().filter(|b| b.velocity_radius[3] > 0.) {
        let radius_sq: f32 = body.position_mass[..3].iter().map(|x| x * x).sum();
        assert!(radius_sq > 0.02_f32.powi(2), "fragment stayed in the cluster: {body:?}");
    }
}

#[test]
fn direct_stellar_hits_over_the_limit_launch_2048_particles_along_the_impact() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let mut pair = heavy_pair(rules, 0.);
    // The existing helper's combined mass is exactly the limit.
    let mut input = pair.to_vec();
    input.resize(2048, Body::zeroed());
    let (regular, _) = step(&device, &queue, &input, rules, 1);
    assert_conserved(&input, &regular, 12, rules.reference_mass);

    pair[0].position_mass[3] = 13. * rules.reference_mass;
    rules.ignite(&mut pair[0], 0.48);
    // Make the center-to-center normal oblique to the relative velocity.
    pair[0].position_mass[1] = -0.00008;
    pair[1].position_mass[1] = 0.00008;
    pair[0].velocity_radius[0] = 0.04;
    pair[1].velocity_radius[0] = -0.04;
    // Keep the spin modest so the launch velocities trace the two cones.
    for star in &mut pair {
        star.spin.iter_mut().for_each(|component| *component *= 0.02);
    }
    input[..2].copy_from_slice(&pair);
    let (burst, lights) = step(&device, &queue, &input, rules, 1);
    assert_conserved(&input, &burst, 2048, rules.reference_mass);
    assert_eq!(lights.iter().filter(|light| light[3] > 0.).count(), 1);
    let fraction = 8. / 21.;
    let drift = pair[0].velocity_radius[0] * (1. - fraction) + pair[1].velocity_radius[0] * fraction;
    let hydrogen = pair[0].hydrogen * (1. - fraction) + pair[1].hydrogen * fraction;
    let mut left = 0;
    let mut right = 0;
    for body in &burst {
        assert_eq!(body.kind, BURNING);
        assert!(body.activity <= -1.);
        assert!((body.hydrogen - hydrogen).abs() < 1e-6);
        let axial = body.velocity_radius[0] - drift;
        let lateral = (body.velocity_radius[1] - 0.003).hypot(body.velocity_radius[2]);
        assert!(lateral < 0.70 * axial.abs(), "particle escaped the impact cone: {body:?}");
        left += usize::from(axial < 0.);
        right += usize::from(axial > 0.);
    }
    assert_eq!((left, right), (1024, 1024));
}

#[test]
fn over_limit_bursts_use_available_slots_and_leave_near_captures_alone() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let primary = star(rules, 0., 0., 0., 20.);
    let mut tiny = star(rules, 0., 0., 0., 0.04);
    tiny.position_mass[0] = 1.8 * (primary.velocity_radius[3] + tiny.velocity_radius[3]);
    let mut input = vec![primary, tiny, Body::zeroed(), Body::zeroed(), Body::zeroed()];
    let (capture, _) = step(&device, &queue, &input, rules, 1);
    assert_conserved(&input, &capture, 2, rules.reference_mass);

    input[1].position_mass[0] *= 0.4;
    input[1].velocity_radius[0] = -0.02;
    let (burst, _) = step(&device, &queue, &input, rules, 1);
    assert_conserved(&input, &burst, 5, rules.reference_mass);
    assert!(burst.iter().all(|b| b.kind == BURNING && b.position_mass[3] < rules.stellar_mass_limit));
}

#[test]
fn base_stars_merge_or_shed_debris_until_a_severe_over_limit_impact() {
    let Some((device, queue)) = gpu() else { return; };
    let mut rules = StellarRules::new(2.7e-8);
    rules.stellar_merger_first = true;
    let mut pair = heavy_pair(rules, 0.);
    pair.iter_mut().for_each(|body| body.spin = [0.; 3]);

    let (merged, _) = step(&device, &queue, &pair, rules, 1);
    assert_conserved(&pair, &merged, 1, rules.reference_mass);
    assert_eq!(merged[0].kind, BURNING);
    let after_burn = 0.576 - rules.fuel_rate(merged[0].position_mass[3]) / 30.0;
    assert!((merged[0].hydrogen - after_burn).abs() < 1e-6);

    let mut spinning = pair;
    spinning[0].spin = [0., 0., 1e-11];
    let (shed, _) = step(&device, &queue, &spinning, rules, 1);
    assert_conserved(&spinning, &shed, 2, rules.reference_mass);
    assert!(shed[0].activity > 0. && shed[1].activity <= -1.);
    let radius = shed[0].velocity_radius[3];
    let mass = shed[0].position_mass[3];
    let breakup = 0.4 * mass * (mass * radius).sqrt();
    assert!(shed[0].spin[2] <= 1.001 * breakup && shed[1].spin[2] > 0.);

    pair[0].position_mass[3] = 13. * rules.reference_mass;
    rules.ignite(&mut pair[0], 0.48);
    // A bound encounter can still carry enough energy to shed this envelope.
    pair[0].velocity_radius[0] = 0.01;
    pair[1].velocity_radius[0] = -0.01;
    let mut input = pair.to_vec();
    input.resize(2048, Body::zeroed());
    let (shed, _) = step(&device, &queue, &input, rules, 1);
    assert_conserved(&input, &shed, 2, rules.reference_mass);
    assert_eq!(shed[0].position_mass[3], rules.stellar_mass_limit);
    assert!(shed[1].activity <= -1.);
    assert!(shed[0].velocity_radius[0] < shed[1].velocity_radius[0]);

    let mut higher_limit = rules;
    higher_limit.stellar_mass_limit = 30. * rules.reference_mass;
    let (merged, _) = step(&device, &queue, &input, higher_limit, 1);
    assert_conserved(&input, &merged, 1, rules.reference_mass);
    assert!(merged[0].position_mass[3] > rules.stellar_mass_limit);

    input[0].velocity_radius[0] = 0.022;
    input[1].velocity_radius[0] = -0.022;
    let (moderate, _) = step(&device, &queue, &input, rules, 1);
    assert_conserved(&input, &moderate, 2, rules.reference_mass);
    assert!(moderate[0].activity > 0. && moderate[1].activity <= -1.);

    input[0].velocity_radius[0] = 0.11;
    input[1].velocity_radius[0] = -0.11;
    let (burst, _) = step(&device, &queue, &input, rules, 1);
    assert_conserved(&input, &burst, 2048, rules.reference_mass);
    assert!(burst.iter().all(|body| body.activity <= -1.));
}

#[test]
fn base_fast_grazes_exchange_spin_without_a_collision() {
    let Some((device, queue)) = gpu() else { return; };
    let mut rules = StellarRules::new(2.7e-8);
    let primary = star(rules, 0., 0., 0., 1.);
    let passer = star(rules, -0.001, 1.8 * primary.base_radius, 0.10, 1.);
    let input = [primary, passer];
    let (rebound, _) = step(&device, &queue, &input, rules, 1);
    assert_conserved(&input, &rebound, 2, rules.reference_mass);

    rules.stellar_merger_first = true;
    let (flyby, _) = step(&device, &queue, &input, rules, 0);
    assert_conserved(&input, &flyby, 2, rules.reference_mass);
    assert_eq!(flyby[0].position_mass[3], primary.position_mass[3]);
    assert_eq!(flyby[1].position_mass[3], passer.position_mass[3]);
    assert!(flyby[1].position_mass[0] > flyby[0].position_mass[0]);
    assert_ne!(flyby[0].spin, primary.spin);
}

#[test]
#[ignore = "manual late base comparison on the target GPU"]
fn compare_base_collision_profiles() {
    use std::time::Duration;

    let (device, queue) = gpu().expect("GPU required for the base comparison");
    let scenario = crate::scenario::DEFAULT;
    let mut scene = scenario.initial_scene(&scenario.defaults()).unwrap();
    scene.stellar_rules.stellar_merger_first = false;
    let stats_out = readback_buffer(&device, std::mem::size_of::<CollisionStats>() as u64);
    let advance = |sim: &Simulation, steps: u32| {
        for batch in (0..steps).step_by(24) {
            let mut encoder = device.create_command_encoder(&Default::default());
            for _ in 0..(steps - batch).min(24) { sim.step(&mut encoder); }
            sim.copy_collision_stats(&mut encoder, &stats_out);
            queue.submit([encoder.finish()]);
            device.poll(wgpu::Maintain::Wait);
            std::thread::sleep(Duration::from_millis(12));
        }
        let result = readback::<CollisionStats>(&device, &stats_out)[0];
        stats_out.unmap();
        result
    };
    let snapshot = |sim: &Simulation| {
        let output = readback_buffer(&device, sim.bodies.size());
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&sim.bodies, 0, &output, 0, output.size());
        queue.submit([encoder.finish()]);
        readback::<Body>(&device, &output)
    };

    let original = Simulation::new(&device, &queue, &scene, CollisionStats::initial(&scene.bodies));
    let mut previous = 0;
    for step in (120..=1080).step_by(120) {
        let stats = advance(&original, 120);
        eprintln!("original at {step} steps: {} collisions in last 120 steps, {} stars, {} particles",
            stats.resolved.wrapping_sub(previous), stats.stars - stats.star_particles,
            stats.star_particles + stats.gas_clouds);
        previous = stats.resolved;
    }
    let input = snapshot(&original);
    drop(original);
    let initial = CollisionStats::initial(&input);
    for cap in [None, Some(20.0), Some(30.0)] {
        if let Some(limit) = cap { scene.prefer_stellar_mergers(limit); }
        let sim = Simulation::from_body_slots(&device, &queue, &scene, initial, &input);
        let mut previous = 0;
        for window in 1..=6 {
            let stats = advance(&sim, 120);
            eprintln!("cap {cap:?}, window {window}: {} collisions in 120 steps, {} stars, {} particles",
                stats.resolved.wrapping_sub(previous), stats.stars - stats.star_particles,
                stats.star_particles + stats.gas_clouds);
            previous = stats.resolved;
        }
        let current = snapshot(&sim);
        let core = current.iter().filter(|body| {
            body.kind == BURNING && body.position_mass[3] > 0. && body.activity >= 0. &&
                body.position_mass[..3].iter().map(|x| x * x).sum::<f32>() < 0.15_f32.powi(2)
        });
        let (count, speed_squared) = core.fold((0, 0.0), |(count, speed_sq), body|
            (count + 1, speed_sq + body.velocity_radius[..3].iter().map(|v| v * v).sum::<f32>()));
        eprintln!("cap {cap:?}: {count} stars inside radius 0.15, RMS speed {:.4}",
            (speed_squared / count.max(1) as f32).sqrt());
    }
}
