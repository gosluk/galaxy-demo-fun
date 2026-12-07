use super::*;

fn near_burst_hole(rules: StellarRules, offset_in_reference_masses: f32) -> Body {
    let threshold_mass = 0.08_f32.powf(0.8) / 4.24e-6;
    let mass = (threshold_mass + offset_in_reference_masses) * rules.reference_mass;
    let mut hole = black_hole(rules, 0., 0., mass / rules.collapse_mass);
    hole.base_radius = rules.reference_radius * (4.24e-6 * (hole.position_mass[3] / rules.reference_mass));
    hole
}

#[test]
fn growing_hole_keeps_accreting_past_the_burst_threshold_by_default() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let mut hole = near_burst_hole(rules, -0.5);
    hole.spin = [0.; 3];
    let mut input = vec![Body::zeroed(); 4097];
    for _ in 0..2 {
        let mut incoming = star(rules, hole.position_mass[0] + 0.001, 0., 0., 1.);
        incoming.velocity_radius[..3].fill(0.);
        input[0] = hole;
        input[1] = incoming;
        let (next, _) = step(&device, &queue, &input, rules, 1);
        assert_eq!(next[0].kind, BLACK_HOLE);
        assert_eq!(next[0].position_mass[3], hole.position_mass[3] + incoming.position_mass[3]);
        assert!(next[0].base_radius > hole.base_radius);
        assert!(next[0].velocity_radius[3] < hole.velocity_radius[3]);
        assert_eq!(next[0].burst_pending, 0);
        assert!(next[1..].iter().all(|body| body.position_mass[3] == 0.));
        hole = next[0];
    }
    // A body snapshot made with bursts enabled can already carry a ready event.
    hole.burst_pending = 2;
    input[0] = hole;
    input[1] = Body::zeroed();
    let (next, _) = step(&device, &queue, &input, rules, 0);
    assert_eq!(next[0].kind, BLACK_HOLE);
    assert_eq!(next[0].position_mass[3], hole.position_mass[3]);
    assert_eq!(next[0].burst_pending, 0);
    assert!(next[1..].iter().all(|body| body.position_mass[3] == 0.));
}

#[test]
fn growing_horizon_waits_for_all_4096_stars_and_preserves_randomized_spin() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules { black_hole_bursts: true, ..StellarRules::new(2.7e-8) };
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
        assert!(star.activity < 0. && star.velocity_radius[3] > 0.);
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
    let rules = StellarRules { black_hole_bursts: true, ..StellarRules::new(2.7e-8) };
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
    let rules = StellarRules { black_hole_bursts: true, ..StellarRules::new(2.7e-8) };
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

#[test]
fn lifetime_override_rescales_seeded_stars_by_mass_without_resetting_their_fuel() {
    use crate::simulation::InitialScene;

    let rules = StellarRules::new(2.7e-8);
    let mut scene = InitialScene::new(rules.reference_mass, 4);
    scene.bodies.extend([0.20, 0.25, 1.0, 8.0].map(|mass| star(rules, 0., 0., 0., mass)));
    let original = scene.bodies.clone();
    assert_eq!(original[0].activity, 0.);
    assert!(original[1].activity < original[2].activity / 25.);
    assert!(original[2].activity < original[3].activity);
    assert!((INITIAL_HYDROGEN / original[2].activity - DEFAULT_STAR_LIFETIME).abs() < 0.001);

    scene.set_star_lifetime(DEFAULT_STAR_LIFETIME * 2.);
    for (before, after) in original.iter().zip(&scene.bodies) {
        assert_eq!(after.hydrogen, before.hydrogen);
        assert_eq!(after.velocity_radius, before.velocity_radius);
        assert_eq!(after.activity, before.activity * 0.5);
    }
}

#[test]
fn gpu_uses_the_lifetime_for_new_stars_and_keeps_particles_out_of_supernovae() {
    let Some((device, queue)) = gpu() else { return; };
    let mut rules = StellarRules::new(2.7e-8);
    rules.star_lifetime = 1440.;
    let mut cloud = star(rules, 0., 0., 0., 2.);
    cloud.kind = HYDROGEN_CLOUD;
    cloud.activity = 0.;
    cloud.hydrogen = 1.;
    let mut small = dying(rules, 1., 0.1);
    small.hydrogen = 0.;
    let mut particle = dying(rules, 2., 6.);
    particle.activity = -1.;
    let input = [cloud, small, particle, dying(rules, 3., 2.), Body::zeroed(), Body::zeroed()];
    let (out, _) = step(&device, &queue, &input, rules, 0);
    assert_eq!((out[0].kind, out[1].kind, out[2].kind, out[3].kind), (BURNING, BURNING, BURNING, NEUTRON));
    assert!((out[0].activity / rules.fuel_rate(cloud.position_mass[3]) - 1.).abs() < 1e-6);
    assert_eq!((out[1].hydrogen, out[2].hydrogen), (small.hydrogen, particle.hydrogen));

    let mut other = particle;
    other.position_mass[0] += 0.0001;
    let (merged, _) = step(&device, &queue, &[particle, other, Body::zeroed()], rules, 1);
    assert_eq!(merged[0].kind, BURNING);
    assert!(merged[0].activity < 0.);
    assert_eq!(merged[0].hydrogen, particle.hydrogen);
}

#[test]
fn long_lifetimes_accumulate_fuel_burn_across_steps() {
    use crate::simulation::{InitialScene, Simulation};

    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let mut scene = InitialScene::new(rules.reference_mass, 1);
    scene.bodies.push(star(rules, 0., 0., 0., 0.25));
    let lifetime_steps = 3;
    scene.set_star_lifetime(DEFAULT_STAR_LIFETIME * lifetime_steps as f32);
    let sim = Simulation::new(&device, &queue, &scene, CollisionStats::initial(&scene.bodies));
    let body_size = std::mem::size_of::<Body>() as u64;
    let checkpoints = readback_buffer(&device, 2 * body_size);
    let mut encoder = device.create_command_encoder(&Default::default());
    sim.step(&mut encoder);
    encoder.copy_buffer_to_buffer(&sim.bodies, 0, &checkpoints, 0, body_size);
    for _ in 1..lifetime_steps {
        sim.step(&mut encoder);
    }
    encoder.copy_buffer_to_buffer(&sim.bodies, 0, &checkpoints, body_size, body_size);
    queue.submit([encoder.finish()]);

    let samples = readback::<Body>(&device, &checkpoints);
    let original = scene.bodies[0];
    let expected = original.hydrogen - crate::simulation::DT as f32 * lifetime_steps as f32 * original.activity;
    assert_eq!(samples[0].hydrogen, original.hydrogen);
    assert!(samples[1].hydrogen < original.hydrogen);
    assert!((samples[1].hydrogen - expected).abs() < f32::EPSILON);
}

fn neutron(rules: StellarRules, mass: f32) -> Body {
    let mut body = Body::new([0.; 3], [0.; 3], mass * rules.reference_mass);
    body.kind = NEUTRON;
    body.base_radius = 1.72e-5 * rules.reference_radius;
    body.velocity_radius[3] = -0.10 * rules.reference_radius;
    body
}

#[test]
fn compact_mergers_emit_one_ripple_using_the_incoming_kinds() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let hole = black_hole(rules, 0.0, 0.0, 1.0);
    let neutron = neutron(rules, 1.5);
    for (first, mut second, expected) in [(hole, hole, -5.0), (neutron, neutron, -7.0),
        (neutron, hole, -7.0), (hole, neutron, -7.0), (hole, star(rules, 0., 0., 0., 1.), 0.0)] {
        second.position_mass[0] = 0.25 * first.velocity_radius[3].abs();
        let mass = first.position_mass[3] + second.position_mass[3];
        let center = second.position_mass[0] * second.position_mass[3] / mass;
        let (out, lights) = step(&device, &queue, &[first, second], rules, 1);
        assert_conserved(&[first, second], &out, 1, rules.reference_mass);
        let waves: Vec<_> = lights.iter().filter(|light| light[3] < 0.0).collect();
        if expected == 0.0 {
            assert!(waves.is_empty());
        } else {
            assert_eq!(waves.len(), 1);
            assert_eq!(waves[0][3], expected);
            assert!((waves[0][0] - center).abs() < 1e-8);
        }
    }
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

    for spare in [0, 1, 2, 3, 5, 4096] {
        let mut stars = vec![dying(rules, -0.05, 1.0), dying(rules, 0.05, 10.0)];
        stars.resize(2 + spare, Body::zeroed());
        let (out, _) = step(&device, &queue, &stars, rules, 0);
        let used = if spare >= 2 { spare } else { 0 };
        assert_conserved(&stars, &out, 2 + used, rules.reference_mass);
        assert!(out[2..2 + used].iter().all(|b| b.kind == HYDROGEN_CLOUD && b.hydrogen == 1.0));
        if spare >= 4 {
            assert_eq!((out[0].kind, out[1].kind), (NEUTRON, BLACK_HOLE));
            assert!(out[..2].iter().all(|b| b.base_radius < 0.001 * rules.reference_radius));
            for (parent, negative) in [(0, true), (1, false)] {
                let count = out[2..].iter().filter(|b| (b.position_mass[0] < 0.0) == negative).count();
                assert!((spare/2..=spare.div_ceil(2)).contains(&count), "parent {parent}, {count} parcels");
            }
        } else {
            assert_eq!(out[..2].iter().filter(|b| b.kind == BURNING && b.hydrogen == 0.).count(), 2 - usize::from(spare >= 2));
        }
    }
}

#[test]
fn ejecta_recombine_and_the_next_generation_burns() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let mut input = vec![dying(rules, 0., 4.)];
    input.resize(27, Body::zeroed());
    let (out, _) = step(&device, &queue, &input, rules, 0);
    assert_conserved(&input, &out, 27, rules.reference_mass);
    assert_eq!(out[0].kind, NEUTRON);

    // Arrange successive contacts between actual ejecta parcels. Which
    // knots meet after a free explosion depends on GPU slot ordering.
    let bring_to_rest = |mut cloud: Body, x: f32| {
        assert_eq!((cloud.kind, cloud.hydrogen), (HYDROGEN_CLOUD, 1.0));
        cloud.position_mass[..3].copy_from_slice(&[x, 0., 0.]);
        cloud.velocity_radius[..3].fill(0.);
        cloud
    };
    let clouds = [bring_to_rest(out[1], 0.), bring_to_rest(out[2], 0.0001)];
    let (condensed, _) = step(&device, &queue, &clouds, rules, 1);
    assert_conserved(&clouds, &condensed, 1, rules.reference_mass);
    let young = condensed[0];
    assert_eq!((young.kind, young.hydrogen, young.activity), (BURNING, 1.0, 0.0));

    let accreting = [young, bring_to_rest(out[3], 0.0001)];
    let (ignited, _) = step(&device, &queue, &accreting, rules, 1);
    assert_conserved(&accreting, &ignited, 1, rules.reference_mass);
    let star = ignited[0];
    assert_eq!(star.kind, BURNING);
    assert!(star.hydrogen > 0.98 && star.hydrogen < 1.0 && star.activity > 0.0);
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
    let heavy_star = star(rules, 0.0001, 0., 0., 1.6);
    let compact = neutron(rules, 1.);
    for pair in [[compact, heavy_star], [heavy_star, compact]] {
        let (out, _) = step(&device, &queue, &pair, rules, 1);
        assert_conserved(&pair, &out, 1, rules.reference_mass);
        assert_eq!(out[0].kind, BLACK_HOLE);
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
fn gentle_light_mergers_still_form_stars_but_massive_contacts_break_up() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let make_pair = |mass: f32| {
        let mut a = star(rules, 0., 0., 0.004, mass);
        let mut b = star(rules, 0.0004, 0., 0., mass);
        rules.ignite(&mut a, 0.48);
        rules.ignite(&mut b, 0.72);
        a.spin[0] = 1e-11;
        [a, b]
    };
    let legal = make_pair(1.);
    let (out, _) = step(&device, &queue, &legal, rules, 1);
    assert_conserved(&legal, &out, 1, rules.reference_mass);
    assert_eq!(out[0].kind, BURNING);
    assert_eq!(out[0].position_mass[3], 2. * rules.reference_mass);

    for mass in [3., 11., 20.] {
        let mut pair = make_pair(mass);
        pair[0].velocity_radius[0] = 0.04;
        pair[1].velocity_radius[0] = -0.04;
        let (out, _) = step(&device, &queue, &pair, rules, 1);
        assert_conserved(&pair, &out, 2, rules.reference_mass);
        assert!(out.iter().all(|b| b.kind == BURNING && b.position_mass[3] <= rules.stellar_mass_limit));
        let fuel = 0.60 - rules.fuel_rate(mass * rules.reference_mass) / 30.;
        assert!(out.iter().all(|b| (b.hydrogen - fuel).abs() < 1e-6));
        assert!(out[0].velocity_radius[0] < -0.02 && out[1].velocity_radius[0] > 0.02);
    }
}

#[test]
fn fast_hits_and_stellar_captures_obey_the_size_limit() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let primary = star(rules, 0., 0., 0., 19.98);
    let fast = star(rules, 0.01, 0., -0.6, 0.7);
    let mut tiny = star(rules, 0., 0., 0., 0.04);
    tiny.position_mass[0] = 1.8 * (primary.velocity_radius[3] + tiny.velocity_radius[3]);
    let a = star(rules, 0., 0., 0., 11.);
    let b = star(rules, 0.00025, 2.2 * a.velocity_radius[3], -0.015, 11.);
    for pair in [[fast, primary], [primary, tiny], [a, b]] {
        let (out, _) = step(&device, &queue, &pair, rules, 1);
        assert_conserved(&pair, &out, 2, rules.reference_mass);
        assert!(out.iter().all(|b| b.kind == BURNING && b.position_mass[3] <= rules.stellar_mass_limit + 1e-12));
    }
}

#[test]
fn gas_ignites_as_a_star_only_within_the_size_limit_and_cannot_collapse_a_neutron_star() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let gas = |mass: f32| {
        let mut cloud = star(rules, 0., 0., 0., mass);
        cloud.kind = HYDROGEN_CLOUD;
        cloud.hydrogen = 1.;
        cloud
    };
    for (mass, kind) in [(20., BURNING), (24., HYDROGEN_CLOUD)] {
        let (out, _) = step(&device, &queue, &[gas(mass)], rules, 0);
        assert_eq!(out[0].kind, kind);
    }
    for (mass, survivors) in [(2.3, 1), (2.36, 2)] {
        let pair = [neutron(rules, mass), gas(0.06)];
        let (out, _) = step(&device, &queue, &pair, rules, 1);
        assert_conserved(&pair, &out, survivors, rules.reference_mass);
        assert_eq!(out[0].kind, NEUTRON);
        assert_eq!(CollisionStats::initial(&out).black_holes, 0);
    }
}

#[test]
fn close_stellar_flybys_can_capture_or_strip_while_distant_passes_do_neither() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    for (speed, gap, survivors, collisions) in [(0.006, 2.2, 1, 1), (0.6, 2.2, 3, 1), (0.6, 3.0, 2, 0)] {
        let mut a = star(rules, 0., 0., 0., 1.);
        if survivors == 1 {
            // Counter-rotation leaves enough energy to carry the merged spin.
            a.spin[2] = -0.125 * a.position_mass[3] * gap * rules.reference_radius * speed;
        }
        let b = star(rules, speed / 60., gap * rules.reference_radius, -speed, 1.);
        let input = [Body::zeroed(), a, b];
        let (out, _) = step(&device, &queue, &input, rules, collisions);
        assert_conserved(&input, &out, survivors, rules.reference_mass);
    }
}
