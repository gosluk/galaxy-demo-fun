use super::*;
use crate::{scenario::AVAILABLE, simulation::{gravity::Gravity, InitialScene, Simulation, DT}};

fn kick(
    device: &wgpu::Device, queue: &wgpu::Queue, input: &[Body], rules: StellarRules,
) -> Vec<[[f32; 4]; 2]> {
    let bodies = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Magnetic fixture"),
        contents: bytemuck::cast_slice(input),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let motion = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Magnetic fixture sweeps"),
        size: input.len() as u64 * 32,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let gravity = Gravity::new(device, &bodies, &motion, input.len() as u32, DT as f32, Default::default(),
        rules.magnetism());
    let output = readback_buffer(device, motion.size());
    let mut encoder = device.create_command_encoder(&Default::default());
    gravity.rebuild(&mut encoder);
    gravity.drift(&mut encoder);
    encoder.copy_buffer_to_buffer(&motion, 0, &output, 0, motion.size());
    queue.submit([encoder.finish()]);
    readback(device, &output)
}

fn norm(v: [f32; 3]) -> f32 {
    v[0].hypot(v[1]).hypot(v[2])
}

fn difference(a: [f32; 4], b: [f32; 4]) -> f32 {
    norm(std::array::from_fn(|axis| a[axis] - b[axis]))
}

#[test]
fn compact_fields_deflect_plasma_without_adding_speed() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(0.002);
    let mut magnetar = Body::new([0.41, 0., 0.], [0.03, 0., 0.], 1.7 * rules.reference_mass);
    magnetar.kind = NEUTRON;
    magnetar.base_radius = rules.reference_radius * 1.72e-5;
    magnetar.velocity_radius[3] = -rules.reference_radius * 0.10;
    magnetar.spin[2] = 1e-7;
    magnetar.activity = 1.0;
    let mut quiet = black_hole(rules, 3., 0., 1.);
    quiet.velocity_radius[3] = -0.01;
    let mut active = quiet;
    active.position_mass[0] = 6.;
    active.activity = 0.85;
    let mut ordinary_neutron = magnetar;
    ordinary_neutron.activity = 0.;
    ordinary_neutron.position_mass[0] = 9.41;
    let mut opposite_spin = magnetar;
    opposite_spin.spin[2] = -magnetar.spin[2];
    opposite_spin.position_mass[0] = 12.41;
    let tracer = |x, y, activity| {
        let mut body = star(rules, x, y, -0.125, 0.01);
        body.activity = activity;
        body
    };
    let input = [magnetar, quiet, active, ordinary_neutron, opposite_spin,
        tracer(0.52, 0.02, -2.), tracer(0.52, -0.02, -1.), tracer(0.94, 0., -2.),
        tracer(3.11, 0.02, -2.), tracer(6.11, 0.02, -2.),
        tracer(9.52, 0.02, -2.), tracer(12.52, 0.02, -2.)];
    let off = kick(&device, &queue, &input, StellarRules { magnetic_strength: 0., ..rules });
    let on = kick(&device, &queue, &input, rules);
    let change = |i: usize| difference(on[i][1], off[i][1]);
    assert!(change(5) > 0.015);
    assert!(change(10) > 0.001 && change(10) < 0.5 * change(5));
    assert!(change(9) > 0.001, "active black hole deflection {}", change(9));
    assert!((on[5][1][1] - off[5][1][1]) * (on[11][1][1] - off[11][1][1]) < 0.);
    for index in [6, 7, 8] {
        assert_eq!(on[index], off[index]);
    }
    for (target, source) in [(5, 0), (9, 2), (10, 3), (11, 4)] {
        let before = difference(off[target][1], input[source].velocity_radius);
        let after = difference(on[target][1], input[source].velocity_radius);
        assert!((before - after).abs() < 2e-7);
    }
}

#[test]
fn faster_supernova_remnants_deflect_ionized_ejecta_more_strongly() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let mut input = vec![Body::zeroed(); 12];
    for (i, mass_ratio) in [2., 2., 8., 8.].into_iter().enumerate() {
        let mut parent = star(rules, 2. * i as f32, 0., 0., mass_ratio);
        rules.ignite(&mut parent, 0.);
        let core = 0.52 * parent.position_mass[3];
        let limit = if mass_ratio < 4. {
            0.4 * core * (core * rules.reference_radius * 1.72e-5).sqrt()
        } else {
            let horizon = rules.reference_radius * 4.24e-6 * (core / rules.reference_mass);
            core * (0.5 * core * horizon).sqrt()
        };
        parent.spin[2] = if i % 2 == 0 { 0.1 * limit } else { 2. * limit };
        input[i] = parent;
    }
    let (out, _) = step(&device, &queue, &input, rules, 0);
    let [slow_neutron, fast_neutron, slow_hole, fast_hole, ..] = out.as_slice() else { unreachable!() };
    assert_eq!([slow_neutron.kind, fast_neutron.kind, slow_hole.kind, fast_hole.kind],
        [NEUTRON, NEUTRON, BLACK_HOLE, BLACK_HOLE]);
    let mut sources = out[..4].to_vec();
    for body in &out[..4] {
        let mut tracer = star(rules, body.position_mass[0] + 0.15, 0., -0.125, 0.01);
        tracer.activity = -2.;
        sources.push(tracer);
    }
    let off = kick(&device, &queue, &sources, StellarRules { magnetic_strength: 0., ..rules });
    let on = kick(&device, &queue, &sources, rules);
    let change = |i: usize| difference(on[i][1], off[i][1]);
    for (slow, fast) in [(4, 5), (6, 7)] {
        assert!(change(slow) > 0. && change(fast) > 2. * change(slow), "deflection {} vs {}", change(fast), change(slow));
    }
}

#[test]
fn active_hole_collimates_outgoing_plasma_near_its_pole() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(0.002);
    let mut hole = black_hole(rules, 0., 0., 1.);
    hole.activity = 1.;
    hole.spin = [0., 0., 1e-6];
    let mut jet = star(rules, 0.01, 0., 0.4, 0.01);
    jet.position_mass[2] = 0.08;
    jet.velocity_radius[2] = 3.0;
    jet.activity = -2.;
    let input = [hole, jet];
    let off = kick(&device, &queue, &input, StellarRules { magnetic_strength: 0., ..rules })[1][1];
    let on = kick(&device, &queue, &input, rules)[1][1];
    assert!(on[0].hypot(on[1]) < off[0].hypot(off[1]));
    assert!((on[2] - off[2]).abs() < 0.05);
}

#[test]
fn flyby_dipoles_exchange_momentum_and_gas_supplies_black_hole_flux() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let mut a = star(rules, 0., 0., 0., 1.);
    let mut b = star(rules, 0.003, 0.00052, -0.18, 1.);
    let spin = 0.4 * a.position_mass[3] * (a.position_mass[3] * a.base_radius).sqrt();
    a.spin[2] = spin;
    b.spin[2] = spin;
    let (off, _) = step(&device, &queue, &[a, b], StellarRules { magnetic_strength: 0., ..rules }, 0);
    let (on, _) = step(&device, &queue, &[a, b], rules, 0);
    assert!(difference(off[0].velocity_radius, on[0].velocity_radius) > 1e-5);
    assert_conserved(&[a, b], &on, 2, rules.reference_mass);

    let hole = black_hole(rules, 0., 0., 1.);
    let mut cloud = star(rules, 0.0001, 0., 0., 0.3);
    cloud.kind = HYDROGEN_CLOUD;
    cloud.activity = 1.;
    let (fed, _) = step(&device, &queue, &[hole, cloud], rules, 1);
    assert_eq!(fed[0].kind, BLACK_HOLE);
    assert!(fed[0].activity > 0.14);
    let (later, _) = step(&device, &queue, &fed, rules, 0);
    assert!(later[0].activity < fed[0].activity && later[0].activity > 0.);
}

fn scene(id: &str, strength: f32) -> InitialScene {
    let scenario = AVAILABLE.iter().find(|scenario| scenario.id == id).unwrap();
    let mut scene = scenario.initial_scene(&scenario.defaults()).unwrap();
    scene.set_magnetic_strength(strength);
    scene
}

fn advance(device: &wgpu::Device, queue: &wgpu::Queue, sim: &Simulation, steps: u32) {
    let mut encoder = device.create_command_encoder(&Default::default());
    for _ in 0..steps {
        sim.step(&mut encoder);
    }
    queue.submit([encoder.finish()]);
    device.poll(wgpu::Maintain::Wait);
}

fn snapshot(device: &wgpu::Device, queue: &wgpu::Queue, sim: &Simulation, count: usize) -> Vec<Body> {
    let size = (count * std::mem::size_of::<Body>()) as u64;
    let output = readback_buffer(device, size);
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&sim.bodies, 0, &output, 0, size);
    queue.submit([encoder.finish()]);
    readback(device, &output)
}

#[test]
fn magnetar_scene_separates_ionized_trajectories_from_the_neutral_flyby() {
    let Some((device, queue)) = gpu() else { return; };
    let results = [0., 1.].map(|strength| {
        let scene = scene("magnetar-ejecta", strength);
        let sim = Simulation::new(&device, &queue, &scene, CollisionStats::initial(&scene.bodies));
        for _ in 0..4 {
            advance(&device, &queue, &sim, 24);
        }
        snapshot(&device, &queue, &sim, scene.bodies.len())
    });
    let [off, on] = results;
    let shift = |i: usize| difference(on[i].position_mass, off[i].position_mass);
    let mean_shift = (1..on.len() - 1).map(shift).sum::<f32>() / (on.len() - 2) as f32;
    assert!(mean_shift > 0.025, "mean plasma displacement {mean_shift}");
    assert!(shift(on.len() - 1) < 0.01);
    assert!(on.iter().all(|b| b.position_mass.iter().chain(&b.velocity_radius).all(|v| v.is_finite())));
    assert!(on[1].activity > -2.0 && on[1].activity < -1.0);
    let near_source = |bodies: &[Body]| bodies[1..bodies.len() - 1].iter().filter(|body|
        body.position_mass[3] > 0. && difference(body.position_mass, bodies[0].position_mass) < 0.08
    ).count();
    eprintln!("magnetar mean displacement {mean_shift:.4}, nearby parcels off/on {}/{} after 3.2 simulated seconds",
        near_source(&off), near_source(&on));
}

#[test]
#[ignore = "manual magnetic A/B comparison on the target GPU"]
fn compare_magnetic_scenarios() {
    use std::time::Instant;

    let Some((device, queue)) = gpu() else { panic!("An adapter is required for profiling"); };
    for id in ["base", "star-hole-binary"] {
        let runs = [0., 1.].map(|strength| {
            let scene = scene(id, strength);
            let sim = Simulation::new(&device, &queue, &scene, CollisionStats::initial(&scene.bodies));
            (scene, sim)
        });
        for (_, sim) in &runs {
            advance(&device, &queue, sim, 16);
        }
        let mut timings = [Vec::new(), Vec::new()];
        for trial in 0..6 {
            for i in [trial % 2, 1 - trial % 2] {
                let start = Instant::now();
                advance(&device, &queue, &runs[i].1, 24);
                timings[i].push(start.elapsed().as_secs_f64() * 1000.0 / 24.0);
            }
        }
        for samples in &mut timings {
            samples.sort_by(f64::total_cmp);
        }
        eprintln!("{id} median ms per completed step off/on: {:.3}/{:.3}", timings[0][3], timings[1][3]);
        let [off, on] = runs.each_ref().map(|(scene, sim)| {
            let count = if id == "base" { scene.bodies.len() } else { sim.capacity as usize };
            snapshot(&device, &queue, sim, count)
        });
        if id == "base" {
            let bulk = |bodies: &[Body]| {
                let mut moments = [0.0; 3];
                for body in bodies.iter().filter(|body| body.kind == BURNING && body.position_mass[3] > 0.) {
                    let mass = f64::from(body.position_mass[3]);
                    moments[0] += mass;
                    moments[1] += mass * f64::from(difference(body.position_mass, [0.; 4])).powi(2);
                    moments[2] += mass * f64::from(difference(body.velocity_radius, [0.; 4])).powi(2);
                }
                ((moments[1] / moments[0]).sqrt(), (moments[2] / moments[0]).sqrt())
            };
            eprintln!("base off/on (stellar RMS radius, RMS speed) at 160 steps: {:?}/{:?}", bulk(&off), bulk(&on));
        } else {
            let plume = |bodies: &[Body]| {
                let axis = [0.16, 0.97, 0.14].map(|x| x / norm([0.16, 0.97, 0.14]));
                let hole = bodies[0];
                let mut widths = Vec::new();
                for body in bodies.iter().filter(|b| b.kind == BURNING && b.activity < 0.) {
                    let d: [f32; 3] = std::array::from_fn(|i| body.position_mass[i] - hole.position_mass[i]);
                    let axial = d.iter().zip(axis).map(|(x, a)| x * a).sum::<f32>();
                    if axial.abs() > 0.15 && axial.abs() < 1.2 {
                        widths.push(norm(std::array::from_fn(|i| d[i] - axial * axis[i])) / axial.abs());
                    }
                }
                let width = widths.iter().sum::<f32>() / widths.len().max(1) as f32;
                (width, widths.len(), hole.position_mass[3])
            };
            eprintln!("binary off/on (plume width ratio, samples, hole mass): {:?}/{:?}", plume(&off), plume(&on));
        }
    }
}
