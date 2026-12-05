use super::*;

#[test]
fn tiny_slow_passers_are_absorbed_and_fast_or_departing_ones_escape() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let mut absorber = star(rules, 0., 0., 0., 1.);
    absorber.velocity_radius[1] = 0.;
    for (distance, speed, is_captured) in [
        (1.8, -0.010, true),
        (1.8, 0., true),
        (2.6, 0., false),
        (1.8, 0.010, false),
        (1.8, -0.090, false),
    ] {
        let mut tiny = star(rules, 0., 0., speed, 0.025);
        let radii = absorber.velocity_radius[3] + tiny.velocity_radius[3];
        tiny.position_mass[0] = distance * radii;
        // The centerline miss is outside physical contact.
        if speed < 0.0 {
            tiny.position_mass[0] = 0.0003;
            tiny.position_mass[1] = distance * radii;
        }
        tiny.velocity_radius[1] = 0.;
        let input = [tiny, absorber];
        let (out, _) = step(&device, &queue, &input, rules, u32::from(is_captured));
        assert_conserved(&input, &out, 2 - usize::from(is_captured), rules.reference_mass);
    }
}

#[test]
fn collapse_sends_excess_angular_momentum_into_ejecta() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let mut parent = star(rules, 0.04, -0.05, 0.12, 2.);
    rules.ignite(&mut parent, 0.);
    parent.spin[2] = 0.10 * parent.position_mass[3] * parent.velocity_radius[3];
    for parcels in [1, 3, 17, 2048] {
        let mut input = vec![parent];
        input.resize(1 + parcels, Body::zeroed());
        let (out, _) = step(&device, &queue, &input, rules, 0);
        assert_conserved(&input, &out, 1 + parcels, rules.reference_mass);
        let core = out[0];
        assert_eq!(core.kind, NEUTRON);
        let mass = core.position_mass[3];
        let limit = 0.4 * mass * (mass * core.base_radius).sqrt();
        assert!(core.spin[2] > 0. && core.spin[2] <= 1.00001 * limit);
        assert!(core.spin[2] < 0.01 * parent.spin[2]);
        if parcels > 3 {
            let center = [0.04 + 0.12 / 30., -0.05 + 0.003 / 30.];
            let orbital: f32 = out[1..].iter().map(|b| {
                b.position_mass[3] * ((b.position_mass[0] - center[0]) * (b.velocity_radius[1] - 0.003)
                    - (b.position_mass[1] - center[1]) * (b.velocity_radius[0] - 0.12))
            }).sum();
            assert!(orbital > 0.02 * parent.spin[2], "{parcels} parcels carried {orbital} in their orbits");
        }
    }
}

#[test]
fn high_spin_flybys_and_unequal_rebounds_keep_finite_motion() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let mut neutron = star(rules, 0., 0., 0., 1.);
    neutron.kind = NEUTRON;
    neutron.velocity_radius = [0., 0., 0., -0.1 * rules.reference_radius];
    neutron.base_radius = 1.72e-5 * rules.reference_radius;
    neutron.spin[2] = 0.001;

    let mut passer = star(rules, 0.002, 0.00024, -0.12, 1.);
    passer.velocity_radius[1] = 0.;
    let input = [neutron, passer];
    let (out, _) = step(&device, &queue, &input, rules, 0);
    assert_conserved(&input, &out, 2, rules.reference_mass);
    let delta = (out[1].velocity_radius[0] - passer.velocity_radius[0]).hypot(out[1].velocity_radius[1]);
    assert!(delta > 0. && delta < 0.12, "flyby kick {delta}");

    // With no room to split and a mass ratio below f32 epsilon, obtaining
    // the lighter mass by subtraction would erase it and produce NaN speeds.
    let mut tiny = star(rules, 0.004, 0., -0.35, 1e-9);
    tiny.velocity_radius[1] = 0.;
    tiny.spin[0] = 1e-26;
    let (bounced, _) = step(&device, &queue, &[neutron, tiny], rules, 1);
    assert_eq!(bounced[1].position_mass[3], tiny.position_mass[3]);
    assert_eq!(bounced[1].spin[0], tiny.spin[0]);
    assert!(bounced[1].velocity_radius[0] > 0.20);
    assert!(bounced.iter().all(|b| b.position_mass.iter().chain(&b.velocity_radius).chain(&b.spin).all(|x| x.is_finite())));
}
