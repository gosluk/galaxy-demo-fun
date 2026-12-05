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
    pair[0].position_mass[1] = -0.00025;
    pair[1].position_mass[1] = 0.00025;
    pair[0].velocity_radius[0] = 0.04;
    pair[1].velocity_radius[0] = -0.04;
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
    let (burst, _) = step(&device, &queue, &input, rules, 1);
    assert_conserved(&input, &burst, 5, rules.reference_mass);
    assert!(burst.iter().all(|b| b.kind == BURNING && b.position_mass[3] < rules.stellar_mass_limit));
}
