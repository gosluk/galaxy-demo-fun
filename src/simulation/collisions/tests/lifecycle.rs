use super::*;

fn near_burst_hole(rules: StellarRules, offset_in_reference_masses: f32) -> Body {
    let threshold_mass = 0.08_f32.powf(0.8) / 4.24e-6;
    let mass = (threshold_mass + offset_in_reference_masses) * rules.reference_mass;
    let mut hole = black_hole(rules, 0., 0., mass / rules.collapse_mass);
    hole.base_radius = rules.reference_radius * (4.24e-6 * (hole.position_mass[3] / rules.reference_mass));
    hole
}

#[test]
fn growing_horizon_waits_for_all_4096_stars_and_preserves_randomized_spin() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    // The surviving slot originally belongs to the star, not the hole.
    let incoming = star(rules, 0.001, 0., 0.02, 1.);
    let mut hole = near_burst_hole(rules, -0.5);
    hole.velocity_radius[..3].copy_from_slice(&[0.01, -0.03, 0.02]);
    let mut pair = vec![incoming, hole];
    pair.resize(4095, Body::zeroed());
    let (merged, _) = step(&device, &queue, &pair, rules, 1);
    assert_eq!(merged[0].kind, BLACK_HOLE);
    assert_ne!(merged[0].burst_pending, 0);
    let (mut waiting, _) = step(&device, &queue, &merged, rules, 0);
    assert!(waiting[1..].iter().all(|b| b.position_mass[3] == 0.));
    assert_eq!(waiting[0].position_mass[3], merged[0].position_mass[3]);
    let parent = waiting[0];
    waiting.push(Body::zeroed()); // Exactly 4,095 vacancies, plus the parent's slot.
    let (stars, flashes) = step(&device, &queue, &waiting, rules, 0);
    assert!(flashes.iter().any(|f| f[3] > 0.));
    let norm = |v: [f64; 3]| v.into_iter().map(|x| x*x).sum::<f64>().sqrt();
    let parent_spin = parent.spin.map(f64::from);
    let spin_length = norm(parent_spin);
    let mut total_spin = [0.; 3];
    let mut net_launch = [0.; 3];
    let mut directions = [[0usize; 8]; 2];
    let mut alignment = 0.;
    for star in &stars {
        assert_eq!((star.kind, star.hydrogen, star.burst_pending), (BURNING, 1., 0));
        assert!(star.burn_rate > 0. && star.velocity_radius[3] > 0.);
        assert_eq!(star.position_mass[3], parent.position_mass[3] / 4096.);
        let launch = std::array::from_fn(|j| f64::from(star.velocity_radius[j] - parent.velocity_radius[j]));
        let spin = star.spin.map(f64::from);
        assert!((norm(spin) / spin_length - 1.).abs() < 2e-5);
        let mut outward = 0.;
        let mut cosine = 0.;
        for j in 0..3 {
            let center = parent.position_mass[j] + parent.velocity_radius[j] / 30.;
            outward += f64::from(star.position_mass[j] - center) * launch[j];
            net_launch[j] += launch[j];
            total_spin[j] += spin[j];
            cosine += launch[j] * spin[j];
        }
        assert!(outward > 0.);
        alignment += (cosine / (norm(launch) * spin_length)).powi(2);
        for (bins, v) in directions.iter_mut().zip([launch, spin]) {
            let octant = usize::from(v[0] > 0.) + 2 * usize::from(v[1] > 0.) + 4 * usize::from(v[2] > 0.);
            bins[octant] += 1;
        }
    }
    assert!(directions.iter().flatten().all(|&count| (380..640).contains(&count)));
    assert!((0.29..0.37).contains(&(alignment / 4096.)), "spin axes should be independent of launch axes");
    assert!(norm(net_launch) / 4096. < 1e-7);
    assert!(norm(std::array::from_fn(|j| total_spin[j] - parent_spin[j])) < spin_length * 2e-5);
}

#[test]
fn jet_mass_loss_can_cross_the_horizon_threshold() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let mut input = vec![Body::zeroed(); 4100];
    input[4] = near_burst_hole(rules, 0.05); // Slot 4 emits on this seeded step.
    let (after, _) = step(&device, &queue, &input, rules, 0);
    assert!(after[4].kind == BLACK_HOLE && after[4].burst_pending != 0);
    assert!(after[4].position_mass[3] < input[4].position_mass[3]);
    // Leave the emitted jet star in flight, and exercise zero spin on the burst.
    let mut ready = after;
    ready[4].spin = [0.; 3];
    let (out, _) = step(&device, &queue, &ready, rules, 0);
    let stats = CollisionStats::initial(&out);
    assert_eq!((stats.black_holes, stats.stars), (0, 4097));
    assert_eq!(out.iter().filter(|b| b.position_mass[3] > 0. && b.spin == [0.; 3]).count(), 4096);
}

#[test]
fn pending_holes_and_supernovae_share_vacancies_without_partial_hole_bursts() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    for (spare, bursts, gas) in [(4094, 0, 0), (4099, 1, 0), (8193, 2, 3)] {
        let mut input = vec![near_burst_hole(rules, 1.); 2];
        for (i, hole) in input.iter_mut().enumerate() {
            hole.position_mass[0] = 2. * (1. - 2. * i as f32);
            hole.burst_pending = 2; // Both events are ready at the beginning of this step.
        }
        input.push(dying(rules, 0., 1.));
        input.resize(3 + spare, Body::zeroed());
        let (out, _) = step(&device, &queue, &input, rules, 0);
        let stats = CollisionStats::initial(&out);
        assert_eq!(stats.black_holes, 2 - bursts);
        assert_eq!(stats.stars, bursts * 4096 + u32::from(gas == 0));
        assert_eq!(stats.gas_clouds, gas);
        assert_eq!(stats.neutron_stars, u32::from(gas > 0));
    }
}

fn dying(rules: StellarRules, x: f32, mass: f32) -> Body {
    let mut body = star(rules, x, 0.0, 0.0, mass);
    rules.ignite(&mut body, 1e-9);
    body
}

fn neutron(rules: StellarRules, mass: f32) -> Body {
    let mut body = Body::new([0.; 3], [0.; 3], mass * rules.reference_mass);
    body.kind = NEUTRON;
    body.base_radius = 1.72e-5 * rules.reference_radius;
    body.velocity_radius[3] = -0.10 * rules.reference_radius;
    body
}

#[test]
fn fuel_changes_radius_and_bursts_share_space_without_losing_mass() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let mut aged = star(rules, 0.0, 0.0, 0.0, 1.0);
    rules.ignite(&mut aged, 0.36);
    let (burned, _) = step(&device, &queue, &[aged], rules, 0);
    assert!(burned[0].hydrogen < aged.hydrogen && burned[0].hydrogen > 0.0);
    assert!(burned[0].velocity_radius[3] > aged.velocity_radius[3]);
    assert_eq!(burned[0].position_mass[3], aged.position_mass[3]);

    for spare in [0, 1, 5, 4096] {
        let mut stars = vec![dying(rules, -0.05, 1.0), dying(rules, 0.05, 10.0)];
        stars.resize(2 + spare, Body::zeroed());
        let (out, _) = step(&device, &queue, &stars, rules, 0);
        assert_conserved(&stars, &out, 2 + spare, rules.reference_mass);
        assert!(out[2..].iter().all(|b| b.kind == HYDROGEN_CLOUD && b.hydrogen == 1.0));
        if spare >= 2 {
            assert_eq!((out[0].kind, out[1].kind), (NEUTRON, BLACK_HOLE));
            assert!(out[..2].iter().all(|b| b.base_radius < 0.001 * rules.reference_radius));
            for (parent, negative) in [(0, true), (1, false)] {
                let count = out[2..].iter().filter(|b| (b.position_mass[0] < 0.0) == negative).count();
                assert!((spare/2..=spare.div_ceil(2)).contains(&count), "parent {parent}, {count} parcels");
            }
        } else {
            assert_eq!(out[..2].iter().filter(|b| b.kind == BURNING && b.hydrogen == 0.).count(), 2 - spare);
        }
    }
}

#[test]
fn ejecta_recombine_and_the_next_generation_burns() {
    use crate::simulation::{InitialScene, Simulation};
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let mut scene = InitialScene::new(rules.reference_mass, 1);
    scene.bodies.push(dying(rules, 0., 3.2));
    let sim = Simulation::new(&device, &queue, &scene, CollisionStats::initial(&scene.bodies));
    let result = readback_buffer(&device, sim.bodies.size());
    for _ in 0..8 {
        let mut encoder = device.create_command_encoder(&Default::default());
        for _ in 0..24 { sim.step(&mut encoder); }
        queue.submit([encoder.finish()]);
        device.poll(wgpu::Maintain::Wait);
    }
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&sim.bodies, 0, &result, 0, sim.bodies.size());
    queue.submit([encoder.finish()]);
    let out = readback::<Body>(&device, &result);
    assert_eq!(out[0].kind, NEUTRON);
    assert!(out.iter().any(|b| b.kind == BURNING && b.hydrogen > 0.98 && b.hydrogen < 1.0 && b.burn_rate > 0.0),
        "expected at least one newly ignited, hydrogen-burning star");
    let total: f64 = out.iter().map(|b| f64::from(b.position_mass[3])).sum();
    assert!((total / f64::from(scene.bodies[0].position_mass[3]) - 1.0).abs() < 2e-5);
}

#[test]
fn neutron_mergers_and_disruptions_preserve_product_types_and_momentum() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    for (other_mass, kind) in [(0.7, NEUTRON), (1.6, BLACK_HOLE)] {
        let input = [neutron(rules, 1.0), neutron(rules, other_mass), Body::zeroed()];
        let (out, _) = step(&device, &queue, &input, rules, 1);
        assert_conserved(&input, &out, 1, rules.reference_mass);
        assert_eq!(out[0].kind, kind);
    }
    for (mass, torn) in [(1.0, BURNING), (2.0, NEUTRON)] {
        let mut incoming = star(rules, 0.01, 0., -0.6, mass);
        rules.ignite(&mut incoming, 0.48);
        for pair in [[incoming, neutron(rules, 1.)], [neutron(rules, 1.), incoming]] {
            let input = [pair[0], Body::zeroed(), pair[1]];
            let (out, _) = step(&device, &queue, &input, rules, 1);
            assert_conserved(&input, &out, 3, rules.reference_mass);
            assert_eq!([out[0].kind, out[1].kind, out[2].kind], [pair[0].kind, torn, pair[1].kind]);
            let hydrogen: f32 = out.iter().map(|b| b.position_mass[3] * b.hydrogen).sum();
            assert!((hydrogen / incoming.position_mass[3] - 0.48).abs() < 0.001);
        }
    }
    let slow = [neutron(rules, 1.), star(rules, 0., 0., 0., 1.)];
    let (full, _) = step(&device, &queue, &slow, rules, 1);
    assert_conserved(&slow, &full, 2, rules.reference_mass);
    assert_eq!([full[0].kind, full[1].kind], [NEUTRON, BURNING]);
    let room = [slow[0], slow[1], Body::zeroed()];
    let (stripped, _) = step(&device, &queue, &room, rules, 1);
    assert_eq!([stripped[0].kind, stripped[1].kind, stripped[2].kind], [NEUTRON, BURNING, BURNING]);
    let capture = [slow[0], black_hole(rules, 0., 0., 1.), Body::zeroed()];
    let (out, _) = step(&device, &queue, &capture, rules, 1);
    assert_conserved(&capture, &out, 1, rules.reference_mass);
    assert_eq!(out[0].kind, BLACK_HOLE);
}

#[test]
fn close_stellar_flybys_can_capture_or_strip_while_distant_passes_do_neither() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    for (speed, gap, survivors, collisions) in [(0.006, 2.2, 1, 1), (0.6, 2.2, 3, 1), (0.6, 3.0, 2, 0)] {
        let a = star(rules, 0., 0., 0., 1.);
        let b = star(rules, speed / 60., gap * rules.reference_radius, -speed, 1.);
        let input = [Body::zeroed(), a, b];
        let (out, _) = step(&device, &queue, &input, rules, collisions);
        assert_conserved(&input, &out, survivors, rules.reference_mass);
    }
}
