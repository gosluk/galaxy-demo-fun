use super::*;
use crate::simulation::Body;
use bytemuck::{Pod, Zeroable};

mod cloud;
mod lifecycle;
mod magnetic;
mod motion;
mod stellar_fragments;

fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(async {
        let adapter = wgpu::Instance::default().request_adapter(&wgpu::RequestAdapterOptions::default()).await?;
        Some(adapter.request_device(&wgpu::DeviceDescriptor::default(), None).await.unwrap())
    })
}

fn step(
    device: &wgpu::Device, queue: &wgpu::Queue, input: &[Body], rules: StellarRules, resolved: u32,
) -> (Vec<Body>, Vec<[f32; 4]>) {
    let paths: Vec<_> = input.iter().map(|body| [body.position_mass, body.velocity_radius]).collect();
    let upload = |label, contents, extra| device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label), contents, usage: wgpu::BufferUsages::STORAGE | extra,
    });
    let motion = upload("Test paths", bytemuck::cast_slice(&paths), wgpu::BufferUsages::empty());
    let bodies = upload("Test bodies", bytemuck::cast_slice(input), wgpu::BufferUsages::COPY_SRC);
    let collisions = Collisions::new(
        device, &bodies, &motion, input.len() as u32, CollisionStats::initial(input), rules, 1.0 / 30.0,
    );
    let body_out = readback_buffer(device, bodies.size());
    let light_out = readback_buffer(device, collisions.lights.size());
    let stats_out = readback_buffer(device, std::mem::size_of::<CollisionStats>() as u64);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    collisions.step(&mut encoder);
    encoder.copy_buffer_to_buffer(&bodies, 0, &body_out, 0, bodies.size());
    encoder.copy_buffer_to_buffer(&collisions.lights, 0, &light_out, 0, light_out.size());
    collisions.copy_stats(&mut encoder, &stats_out);
    queue.submit([encoder.finish()]);
    let results = readback::<Body>(device, &body_out);
    let mut expected = CollisionStats::initial(&results);
    expected.resolved = resolved;
    assert_eq!(readback::<CollisionStats>(device, &stats_out), [expected]);
    (results, readback(device, &light_out))
}

fn readback_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Test results"), size, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}

fn submit_and_wait(device: &wgpu::Device, queue: &wgpu::Queue, encoder: wgpu::CommandEncoder) {
    let (done, completed) = std::sync::mpsc::channel();
    queue.submit([encoder.finish()]);
    queue.on_submitted_work_done(move || { let _ = done.send(()); });
    // A large software Vulkan batch can exceed the blocking poll's fence timeout.
    loop {
        device.poll(wgpu::Maintain::Poll);
        match completed.recv_timeout(std::time::Duration::from_millis(10)) {
            Ok(()) => return,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(err) => panic!("Physics submission did not complete: {err}"),
        }
    }
}

fn readback<T: Pod>(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<T> {
    let slice = buffer.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| sender.send(result).unwrap());
    device.poll(wgpu::Maintain::Wait);
    receiver.recv().unwrap().unwrap();
    let data = slice.get_mapped_range();
    bytemuck::cast_slice(&data).to_vec()
}

fn star(rules: StellarRules, x: f32, y: f32, vx: f32, mass_ratio: f32) -> Body {
    let mass = mass_ratio * rules.reference_mass;
    let mut body = Body::new([x, y, 0.0], [vx, 0.003, 0.0], mass);
    rules.ignite(&mut body, INITIAL_HYDROGEN);
    body.appearance = [0.7, 0.8, 1.0, 0.4];
    body
}

fn black_hole(rules: StellarRules, x: f32, y: f32, mass_ratio: f32) -> Body {
    let mass = mass_ratio * rules.collapse_mass;
    let radius = mass_ratio * rules.capture_radius_at_collapse;
    let mut body = Body::new([x, y, 0.0], [0.0; 3], mass);
    body.velocity_radius[3] = -radius;
    body.kind = BLACK_HOLE;
    let spin = 0.4 * mass * radius * 0.04;
    body.spin = [0.36 * spin, -0.48 * spin, 0.80 * spin];
    body
}

fn assert_conserved(before: &[Body], after: &[Body], expected_live: usize, reference_mass: f32) {
    let totals = |bodies: &[Body]| {
        let mut result = [0.0_f64; 7];
        for body in bodies {
            let mass = f64::from(body.position_mass[3]) / f64::from(reference_mass);
            let position = body.position_mass.map(f64::from);
            let velocity = body.velocity_radius.map(f64::from);
            result[0] += mass;
            for axis in 0..3 {
                let j = (axis + 1) % 3;
                let k = (axis + 2) % 3;
                result[axis + 1] += mass * velocity[axis];
                result[axis + 4] += mass * (position[j] * velocity[k] - position[k] * velocity[j])
                    + f64::from(body.spin[axis]) / f64::from(reference_mass);
            }
        }
        result
    };
    assert_eq!(after.iter().filter(|p| p.position_mass[3] > 0.0).count(), expected_live, "{after:?}");
    for (i, (a, b)) in totals(before).into_iter().zip(totals(after)).enumerate() {
        let tolerance = if i < 4 { 1e-5 } else { 3e-9_f64.max(a.abs() * 2e-7) };
        assert!((a - b).abs() < tolerance, "conserved component {i} differs: {a} and {b}");
    }
}

fn kinetic_energy(bodies: &[Body], include_spin: bool) -> f64 {
    bodies.iter().filter(|body| body.position_mass[3] > 0.0).map(|body| {
        let mass = f64::from(body.position_mass[3]);
        let radius = f64::from(body.velocity_radius[3]);
        let translation = body.velocity_radius[..3].iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() * mass;
        let rotation = if include_spin {
            body.spin[..3].iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / (0.4 * mass * radius * radius)
        } else {
            0.0
        };
        0.5 * (translation + rotation)
    }).sum()
}

#[test]
fn gpu_resolves_swept_collisions_and_conserves_mass_and_both_momenta() {
    let Some((device, queue)) = gpu() else {
        eprintln!("Skipping stellar collisions GPU test without a graphics adapter");
        return;
    };
    let rules = StellarRules::new(2.7e-8);
    let new_star = |x, y, vx, ratio| {
        let mut body = star(rules, x, y, vx, ratio);
        let scale = body.position_mass[3] * body.velocity_radius[3];
        body.spin = [0.006 * scale, -0.004 * scale, 0.008 * scale];
        body
    };

    let slow = [new_star(-0.0003, 0.00010, 0.008, 1.0), new_star(0.0003, 0.0, -0.004, 1.0)];
    let (merged, light) = step(&device, &queue, &slow, rules, 1);
    assert_conserved(&slow, &merged, 1, rules.reference_mass);
    assert!(merged[0].velocity_radius[3] > slow[0].velocity_radius[3]);
    assert_eq!(merged[1].spin, [0.0; 3]);
    assert_eq!(light.iter().filter(|l| l[3] > 0.0).count(), 1);

    let fast = [new_star(0.0, 0.0, 0.0, 1.0), new_star(0.01, 0.0, -0.6, 1.0),
        Body::zeroed(), Body::zeroed()];
    let (split, light) = step(&device, &queue, &fast, rules, 1);
    assert_conserved(&fast, &split, 4, rules.reference_mass);
    assert!(split.iter().all(|b| b.kind == BURNING && b.position_mass[3] < fast[0].position_mass[3]));
    assert_eq!(light.iter().filter(|l| l[3] > 0.0).count(), 1);
    let halo = Body::new([1.0, 0.0, 0.0], [0.0; 3], rules.reference_mass);
    let no_vacancy = [halo, fast[0], fast[1]];
    let (full, _) = step(&device, &queue, &no_vacancy, rules, 1);
    assert_conserved(&no_vacancy, &full, 3, rules.reference_mass);
    assert!(full[1].velocity_radius[0] < full[2].velocity_radius[0]);

    let grazing = [new_star(-0.003, 0.00030, 0.24, 1.0), new_star(0.0, 0.0, 0.0, 1.25), Body::zeroed()];
    let (exchange, _) = step(&device, &queue, &grazing, rules, 1);
    assert_conserved(&grazing, &exchange, 2, rules.reference_mass);
    assert!(exchange[0].position_mass[3] < grazing[0].position_mass[3]);
    assert!(exchange[1].position_mass[3] > grazing[1].position_mass[3]);

    let hole = black_hole(rules, 0., 0., 1.1);
    // This off-center pass only captures the star with the larger radius.
    for mut intruder in [new_star(0.01, hole.position_mass[1] + 0.00030, -0.60, 1.0), hole] {
        intruder.position_mass[0] = 0.01;
        intruder.velocity_radius[0] = -0.60;
        let capture = [hole, intruder, Body::zeroed()];
        let (captured, light) = step(&device, &queue, &capture, rules, 1);
        assert_conserved(&capture, &captured, 1, rules.reference_mass);
        assert_eq!((captured[0].kind, captured[0].appearance), (BLACK_HOLE, [0.0; 4]));
        assert!(captured[0].velocity_radius[3] < hole.velocity_radius[3]);
        let events: Vec<_> = light.iter().filter(|l| l[3] != 0.0).map(|l| l[3]).collect();
        if intruder.kind == BLACK_HOLE {
            assert_eq!(events, [-5.0]);
        } else {
            assert!(events.is_empty());
        }
    }

    let contested = [
        new_star(0.0, 0.0, 0.0, 1.0), new_star(-0.00028, 0.0, 0.0, 1.0),
        new_star(0.00028, 0.0, 0.0, 1.0),
    ];
    let (single_claim, _) = step(&device, &queue, &contested, rules, 1);
    assert_conserved(&contested, &single_claim, 2, rules.reference_mass);
    assert_eq!(single_claim[1].position_mass[3], 0.0);
    assert_eq!(single_claim[2].position_mass[3], contested[2].position_mass[3]);

    let near = [new_star(0.0, 0.0, 0.0, 1.0), new_star(0.007, 0.0, -0.1, 1.0)];
    let (passed, light) = step(&device, &queue, &near, rules, 0);
    assert_conserved(&near, &passed, 2, rules.reference_mass);
    assert!(light[0][3] > 0.0);
}

#[test]
fn swept_grid_finds_contacts_across_tiers_tiles_and_workgroups() {
    let Some((device, queue)) = gpu() else { return; };
    let rules = StellarRules::new(2.7e-8);
    let mut input = Vec::new();
    let mut hits = 0;
    for i in 0..257 {
        // Place independent encounters on both sides of signed grid boundaries.
        let x = (i % 17 - 8) as f32 * 0.512;
        let y = (i / 17 - 8) as f32 * 0.512;
        let sweep = 0.006 * (1 << (i % 6)) as f32;
        let miss = i % 7 == 0;
        let mut moving = star(rules, x - sweep * 0.75, y, sweep * 30.0, 1.0);
        moving.velocity_radius[1] = 0.0;
        let mut hole = black_hole(rules, x, y + if miss { 0.01 } else { 0.0 }, 1.0);
        hole.spin = [0.0; 3];
        let pair = if i % 2 == 0 { [hole, moving] } else { [moving, hole] };
        input.extend([pair[0], Body::zeroed(), pair[1]]);
        hits += u32::from(!miss);
    }
    let (result, _) = step(&device, &queue, &input, rules, hits);
    for (i, group) in result.chunks_exact(3).enumerate() {
        assert_eq!(group[1].position_mass[3], 0.0);
        if i % 7 == 0 {
            assert_eq!(group[0].position_mass[3], input[3 * i].position_mass[3]);
            assert_eq!(group[2].position_mass[3], input[3 * i + 2].position_mass[3]);
        } else {
            assert_eq!(group[0].position_mass[3], rules.collapse_mass + rules.reference_mass);
            assert!(group[0].velocity_radius[3] < 0.0);
            assert_eq!(group[2].position_mass[3], 0.0);
        }
    }
}

#[test]
fn gpu_spin_changes_stellar_fragment_trajectories_with_and_without_extra_slots() {
    let Some((device, queue)) = gpu() else {
        eprintln!("Skipping spin collision GPU test without a graphics adapter");
        return;
    };
    let rules = StellarRules::new(2.7e-8);
    let a = star(rules, 0.0, 0.0, 0.0, 1.0);
    let b = star(rules, 0.01, 0.0, -0.6, 1.0);
    let run = |direction: f32, vacant: usize| {
        let mut a = a;
        a.spin[2] = direction * 0.02 * a.position_mass[3] * a.velocity_radius[3];
        let mut input = vec![a, b];
        input.resize(2 + vacant, Body::zeroed());
        let (output, _) = step(&device, &queue, &input, rules, 1);
        assert_conserved(&input, &output, input.len(), rules.reference_mass);
        assert!(kinetic_energy(&output, true) <= kinetic_energy(&input, true) * 1.00001);
        output
    };
    for vacant in [0, 2] {
        run(0.0, vacant);
        let forward = run(1.0, vacant);
        let reverse = run(-1.0, vacant);
        // Both rotating cases spend energy on spin, so their radial speeds
        // can differ from the zero-spin case in the same direction.
        let sideways = forward.iter().zip(&reverse).map(|(a, b)| {
            (a.velocity_radius[1] - b.velocity_radius[1]).abs()
        }).fold(0.0_f32, f32::max);
        assert!(sideways > 1e-5);
    }
}

#[test]
fn gpu_black_hole_spin_deflects_a_flyby_and_collision_takes_priority() {
    let Some((device, queue)) = gpu() else {
        eprintln!("Skipping spin flyby GPU test without a graphics adapter");
        return;
    };
    let rules = StellarRules::new(2.7e-8);
    let mass = rules.collapse_mass;
    let radius = rules.capture_radius_at_collapse;
    let mut hole = Body::new([0.0; 3], [0.0; 3], mass);
    hole.velocity_radius[3] = -radius;
    hole.kind = BLACK_HOLE;
    let mut passer = star(rules, 0.003, 0.00056, -0.12, 1.0);
    passer.velocity_radius[1] = 0.0;
    let mut deflections = [0.0; 3];
    for (i, direction) in [-1.0, 0.0, 1.0].into_iter().enumerate() {
        hole.spin[0] = direction * 0.4 * mass * radius * 0.04;
        let input = [hole, passer];
        let (output, lights) = step(&device, &queue, &input, rules, 0);
        assert_conserved(&input, &output, 2, rules.reference_mass);
        assert!(kinetic_energy(&output, true) < kinetic_energy(&input, true));
        assert!(lights.iter().all(|l| l[3] == 0.0));
        deflections[i] = output[1].velocity_radius[2];
    }
    assert_eq!(deflections[1], 0.0);
    assert!(deflections[2].abs() > 1e-5);
    assert!((deflections[0] + deflections[2]).abs() < 1e-7);

    let mut incoming = passer;
    incoming.position_mass[1] = 0.0;
    let (output, _) = step(&device, &queue, &[hole, passer, incoming], rules, 1);
    assert_eq!(output[1].velocity_radius, passer.velocity_radius);
    assert_eq!(output[2].position_mass[3], 0.0);
}

#[test]
fn gpu_black_hole_contacts_only_merge_even_at_jetting_masses() {
    let Some((device, queue)) = gpu() else {
        eprintln!("Skipping black-hole merger GPU test without a graphics adapter");
        return;
    };
    let rules = StellarRules::new(2.7e-8);
    let hole = black_hole(rules, 0.0, 0.0, 9.0);
    for mut intruder in [star(rules, 0.02, 0.0, -1.0, 1.0), black_hole(rules, 0.02, 0.0, 9.0)] {
        intruder.velocity_radius[0] = -1.0;
        intruder.velocity_radius[1] = 0.0;
        for pair in [[hole, intruder], [intruder, hole]] {
            // Both occupied slots would pass the jet roll if they were free to emit.
            let mut input = [Body::zeroed(); 6];
            input[4..].copy_from_slice(&pair);
            let (output, lights) = step(&device, &queue, &input, rules, 1);
            assert_conserved(&input, &output, 1, rules.reference_mass);
            assert!(output[4].velocity_radius[3] < 0.0);
            assert_eq!(lights.iter().filter(|light| light[3] == -5.0).count(), usize::from(intruder.kind == BLACK_HOLE));
            assert!(lights.iter().all(|light| light[3] == 0.0 || light[3] == -5.0));
        }
    }
}

#[test]
fn gpu_jets_grow_with_mass_and_eject_tiny_stars_along_both_poles() {
    let Some((device, queue)) = gpu() else {
        eprintln!("Skipping black-hole jet GPU test without a graphics adapter");
        return;
    };
    let rules = StellarRules::new(2.7e-8);
    const PER_GROUP: usize = 256;
    const HOLES: usize = 4 * PER_GROUP;
    let mut input: Vec<_> = (0..HOLES).map(|index| {
        let group = index / PER_GROUP;
        let x = (index % 32) as f32 * 0.025 - 0.4;
        let y = (index / 32) as f32 * 0.025 - 0.4;
        let mut hole = black_hole(rules, x, y, [1.0, 6.0, 9.0, 9.0][group]);
        if group == 3 { hole.spin = [0.0; 3]; }
        hole
    }).collect();
    input.resize(HOLES + PER_GROUP, Body::zeroed());
    let (output, lights) = step(&device, &queue, &input, rules, 0);
    assert!(lights.iter().all(|light| light[3] == 0.0));

    let mut counts = [0; 4];
    let mut poles = [0; 2];
    let mut emitted = [false; HOLES];
    for star in output[HOLES..].iter().filter(|star| star.position_mass[3] > 0.0) {
        let index = input[..HOLES].iter().position(|hole| {
            (0..2).all(|axis| (star.position_mass[axis] - hole.position_mass[axis]).abs() < 0.01)
        }).unwrap();
        assert!(!emitted[index]);
        emitted[index] = true;
        counts[index / PER_GROUP] += 1;
        let before = input[index];
        let hole = output[index];
        let mass = star.position_mass[3];
        assert!(star.velocity_radius[3] > 0.0 && hole.velocity_radius[3] < 0.0);
        assert_eq!(mass, before.position_mass[3] - hole.position_mass[3]);
        assert!((mass / rules.minimum_mass - 1.0).abs() < 0.001);
        assert_eq!((star.kind, star.hydrogen), (BURNING, 1.0));
        assert!(star.activity < 0.0);
        assert!(mass < 0.01 * before.position_mass[3]);
        assert_conserved(&[before], &[hole, *star], 2, rules.reference_mass);

        let gap: [f32; 3] = std::array::from_fn(|i| star.position_mass[i] - hole.position_mass[i]);
        let separation = gap.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(separation > star.velocity_radius[3] - hole.velocity_radius[3]);
        let relative: [f32; 3] = std::array::from_fn(|i| star.velocity_radius[i] - hole.velocity_radius[i]);
        let speed = relative.iter().map(|v| v * v).sum::<f32>().sqrt();
        let cosine = relative.iter().zip([0.36, -0.48, 0.80]).map(|(v, axis)| v * axis).sum::<f32>() / speed;
        assert!(cosine.abs() >= 20.0_f32.to_radians().cos());
        poles[usize::from(cosine > 0.0)] += 1;
        for i in 0..3 {
            assert!((gap[i] / separation - relative[i] / speed).abs() < 5e-5);
            let inertia_ratio = mass / before.position_mass[3] * (star.velocity_radius[3] / before.velocity_radius[3]).powi(2);
            let expected_spin = before.spin[i] * inertia_ratio;
            assert!((star.spin[i] - expected_spin).abs() < expected_spin.abs() * 1e-5);
        }
    }
    assert!(counts[0] <= 1 && (4..40).contains(&counts[1]) && (75..155).contains(&counts[2]), "{counts:?}");
    assert_eq!(counts[3], 0);
    assert!(poles.into_iter().all(|count| count > 20));

    let (full, _) = step(&device, &queue, &input[..HOLES], rules, 0);
    assert_eq!(bytemuck::cast_slice::<_, f32>(&full), bytemuck::cast_slice::<_, f32>(&input[..HOLES]));
}

#[test]
fn gpu_binary_scenarios_keep_their_companions_and_feed_the_jets() {
    let Some((device, queue)) = gpu() else {
        eprintln!("Skipping binary scenario GPU test without a graphics adapter");
        return;
    };
    use crate::{scenario::AVAILABLE, simulation::Simulation};

    for (id, expected_holes) in [("star-hole-binary", 1), ("double-hole-binary", 2)] {
        let scenario = AVAILABLE.iter().find(|scenario| scenario.id == id).unwrap();
        let scene = scenario.initial_scene(&scenario.defaults()).unwrap();
        let initial = CollisionStats::initial(&scene.bodies);
        assert_eq!(initial.black_holes, expected_holes);
        assert_eq!(initial.stars + initial.black_holes, 2);

        let sim = Simulation::new(&device, &queue, &scene, initial);
        let body_out = readback_buffer(&device, 2 * std::mem::size_of::<Body>() as u64);
        let stats_out = readback_buffer(&device, std::mem::size_of::<CollisionStats>() as u64);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for _ in 0..24 {
            sim.step(&mut encoder);
        }
        encoder.copy_buffer_to_buffer(&sim.bodies, 0, &body_out, 0, body_out.size());
        sim.copy_collision_stats(&mut encoder, &stats_out);
        queue.submit([encoder.finish()]);

        let stats = readback::<CollisionStats>(&device, &stats_out)[0];
        assert_eq!(stats.black_holes, expected_holes, "{id}");
        assert!(stats.stars >= initial.stars + 24 * expected_holes, "{id}: {stats:?}");
        let bodies = readback::<Body>(&device, &body_out);
        for (before, after) in scene.bodies.iter().zip(&bodies) {
            assert_eq!(
                after.velocity_radius[3].is_sign_negative(),
                before.velocity_radius[3].is_sign_negative(),
            );
            assert!(after.position_mass[3] > 0.99 * before.position_mass[3], "{id}");
            if before.velocity_radius[3] < 0.0 {
                assert!(after.position_mass[3] < before.position_mass[3], "{id}");
            }
        }
        let separation = |pair: &[Body]| {
            let [dx, dy, dz] = std::array::from_fn(|axis| {
                pair[1].position_mass[axis] - pair[0].position_mass[axis]
            });
            dx.hypot(dy).hypot(dz)
        };
        let initial_distance = separation(&scene.bodies);
        assert!((0.85..1.15).contains(&(separation(&bodies) / initial_distance)), "{id}");
        assert!((bodies[1].position_mass[1] - bodies[0].position_mass[1]).abs() > 0.25, "{id}");
    }
}

#[test]
fn gpu_active_galaxies_approach_and_both_launch_dense_jets() {
    let Some((device, queue)) = gpu() else {
        eprintln!("Skipping active galaxy GPU test without a graphics adapter");
        return;
    };
    use crate::{scenario::AVAILABLE, simulation::Simulation};

    let scenario = AVAILABLE.iter().find(|scenario| scenario.id == "active-galaxy").unwrap();
    let scene = scenario.initial_scene(&scenario.defaults()).unwrap();
    let initial = CollisionStats::initial(&scene.bodies);
    assert_eq!(initial.stars, 450_000);
    assert_eq!(initial.black_holes, 2);
    let first_nucleus = scene.bodies.len() - 2;
    let nuclei = &scene.bodies[first_nucleus..];
    let diffuse_mass = scene.bodies[..first_nucleus]
        .iter()
        .map(|body| f64::from(body.position_mass[3]))
        .sum::<f64>();
    let nucleus_mass: f64 = nuclei.iter().map(|body| f64::from(body.position_mass[3])).sum();
    assert!(nucleus_mass > diffuse_mass);

    let dot = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    let [first_spin, second_spin] = [nuclei[0].spin, nuclei[1].spin];
    let axis_cosine = dot(first_spin, second_spin)
        / (dot(first_spin, first_spin) * dot(second_spin, second_spin)).sqrt();
    assert!(axis_cosine.abs() < 0.6);
    let distance_squared = |a: &Body, b: &Body| {
        (0..3).map(|axis| (a.position_mass[axis] - b.position_mass[axis]).powi(2)).sum::<f32>()
    };

    let sim = Simulation::new(&device, &queue, &scene, initial);
    let nucleus_offset = first_nucleus as u64 * std::mem::size_of::<Body>() as u64;
    let output = readback_buffer(&device, sim.bodies.size() - nucleus_offset);
    let stats_out = readback_buffer(&device, std::mem::size_of::<CollisionStats>() as u64);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    for _ in 0..24 {
        sim.step(&mut encoder);
    }
    encoder.copy_buffer_to_buffer(&sim.bodies, nucleus_offset, &output, 0, output.size());
    sim.copy_collision_stats(&mut encoder, &stats_out);
    submit_and_wait(&device, &queue, encoder);

    assert_eq!(readback::<CollisionStats>(&device, &stats_out)[0].black_holes, 2);
    let bodies = readback::<Body>(&device, &output);
    let (current_nuclei, spare_slots) = bodies.split_at(2);
    assert!(distance_squared(&current_nuclei[0], &current_nuclei[1])
        < distance_squared(&nuclei[0], &nuclei[1]));
    for (current, initial) in current_nuclei.iter().zip(nuclei) {
        assert!(current.velocity_radius[3] < 0.0);
        assert!(current.position_mass[3] < initial.position_mass[3]);
    }
    let mut poles = [[0; 2]; 2];
    for star in spare_slots {
        if star.velocity_radius[3] <= 0.0 || star.appearance[3] < 10.0 { continue; }
        let index = usize::from(distance_squared(star, &current_nuclei[1])
            < distance_squared(star, &current_nuclei[0]));
        let nucleus = &current_nuclei[index];
        let axial_offset = (0..3)
            .map(|axis| (star.position_mass[axis] - nucleus.position_mass[axis]) * nucleus.spin[axis])
            .sum::<f32>();
        poles[index][usize::from(axial_offset > 0.0)] += 1;
    }
    assert!(poles.into_iter().flatten().all(|count| count >= 60), "{poles:?}");
}

#[test]
fn gravity_and_camera_include_halo_black_holes_and_distant_stars() {
    let Some((device, queue)) = gpu() else {
        eprintln!("Skipping gravity GPU test without a graphics adapter");
        return;
    };
    use crate::simulation::{gravity::Gravity, MassSample};

    let rules = StellarRules::new(2.7e-8);
    let halo = Body::new([4.6, 0.0, 0.0], [0.0; 3], 0.05);
    let mut hole = Body::new([5.4, 0.0, 0.0], [0.0; 3], 0.01);
    hole.velocity_radius[3] = -0.00005;
    let mut star = star(rules, 7.0, 0.0, 0.0, 1.0);
    star.velocity_radius[1] = 0.0;
    let initial = [halo, hole, star, Body::zeroed()];
    let bodies = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Gravity test bodies"),
        contents: bytemuck::cast_slice(&initial),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let motion = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Gravity test paths"), size: 32 * initial.len() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
    });
    let dt = 1.0 / 30.0;
    let gravity = Gravity::new(&device, &bodies, &motion, initial.len() as u32, dt, Default::default(), Default::default());
    let sample = readback_buffer(&device, gravity.camera_mass_size());
    let paths = readback_buffer(&device, motion.size());
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    gravity.rebuild(&mut encoder);
    gravity.drift(&mut encoder);
    gravity.copy_camera_mass(&mut encoder, &sample);
    encoder.copy_buffer_to_buffer(&motion, 0, &paths, 0, motion.size());
    queue.submit([encoder.finish()]);

    let samples = readback::<MassSample>(&device, &sample);
    let total_mass: f32 = samples.iter().map(|m| m.position_mass[3]).sum();
    assert!((total_mass - 0.060000027).abs() < 1e-8);
    assert!(samples.iter().any(|m| m.position_mass == hole.position_mass));
    assert!(samples.iter().any(|m| m.position_mass == star.position_mass));
    let swept = readback::<[[f32; 4]; 2]>(&device, &paths);
    assert!(swept[0][1][0] > 0.0, "halo should accelerate toward the black hole");
    assert!(swept[1][1][0] < 0.0, "black hole should accelerate toward the halo");
    assert!(swept[2][1][0] < 0.0, "distant star should accelerate toward the encounter");
    paths.unmap();

    // A black hole between mesh points must not accelerate under its own field.
    hole.position_mass[0] = 0.11;
    let mut isolated = [Body::zeroed(); 4];
    isolated[1] = hole;
    queue.write_buffer(&bodies, 0, bytemuck::cast_slice(&isolated));
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    gravity.rebuild(&mut encoder);
    gravity.drift(&mut encoder);
    encoder.copy_buffer_to_buffer(&motion, 0, &paths, 0, motion.size());
    queue.submit([encoder.finish()]);
    let swept = readback::<[[f32; 4]; 2]>(&device, &paths);
    assert_eq!(swept[1][1], hole.velocity_radius);
    assert_eq!(swept[0], [[0.0; 4]; 2]);
    assert_eq!(swept[2], [[0.0; 4]; 2]);
}

#[test]
fn escaped_stars_leave_the_simulation_and_population_counts() {
    let Some((device, queue)) = gpu() else {
        eprintln!("Skipping star removal GPU test without a graphics adapter");
        return;
    };
    use crate::simulation::{InitialScene, MassSample, Simulation, StarRetention};

    let rules = StellarRules::new(2.7e-8);
    let core = Body::new([124.0, 0.0, 0.0], [0.0; 3], 0.05);
    let inside = star(rules, 124.0, 39.8, 0.0, 1.0);
    let outside = star(rules, 124.0, 40.2, 0.0, 1.0);
    // These overlap, but they are outside the cutoff from the moving system's center.
    let near_origin = star(rules, 2.0, 0.0, 0.0, 1.0);
    let mut hole = black_hole(rules, 124.0, -114.0, 1.0);
    hole.spin = [0.0; 3];
    let mut scene = InitialScene {
        bodies: vec![core, inside, outside, near_origin, near_origin, hole],
        sky: Vec::new(),
        star_retention: StarRetention::Radius(40.0),
        stellar_rules: rules,
    };
    let sim = Simulation::new(&device, &queue, &scene, CollisionStats::initial(&scene.bodies));
    let body_out = readback_buffer(&device, std::mem::size_of_val(scene.bodies.as_slice()) as u64);
    let stats_out = readback_buffer(&device, std::mem::size_of::<CollisionStats>() as u64);
    let mass_out = readback_buffer(&device, sim.camera_mass_size());

    for _ in 0..2 {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        sim.step(&mut encoder);
        sim.copy_collision_stats(&mut encoder, &stats_out);
        sim.copy_camera_mass(&mut encoder, &mass_out);
        encoder.copy_buffer_to_buffer(&sim.bodies, 0, &body_out, 0, body_out.size());
        queue.submit([encoder.finish()]);

        let bodies = readback::<Body>(&device, &body_out);
        assert_eq!(bodies[0].position_mass[3], core.position_mass[3]);
        assert_eq!(bodies[1].position_mass[3], inside.position_mass[3]);
        assert_eq!(bytemuck::cast_slice::<_, u8>(&bodies[2..5]), &[0; 3 * std::mem::size_of::<Body>()]);
        assert_eq!(bodies[5].position_mass[3], hole.position_mass[3]);
        assert_eq!(readback::<CollisionStats>(&device, &stats_out),
            [CollisionStats { stars: 1, black_holes: 1, ..Default::default() }]);
        let remaining: f64 = readback::<MassSample>(&device, &mass_out).iter()
            .map(|sample| f64::from(sample.position_mass[3])).sum();
        let expected: f64 = [core, inside, hole].iter().map(|body| f64::from(body.position_mass[3])).sum();
        assert!((remaining - expected).abs() < 1e-8);
        body_out.unmap();
        stats_out.unmap();
        mass_out.unmap();
    }

    scene.star_retention = StarRetention::Unlimited;
    let sim = Simulation::new(&device, &queue, &scene, CollisionStats::initial(&scene.bodies));
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    sim.step(&mut encoder);
    encoder.copy_buffer_to_buffer(&sim.bodies, 0, &body_out, 0, body_out.size());
    queue.submit([encoder.finish()]);
    let bodies = readback::<Body>(&device, &body_out);
    assert_eq!(bodies[2].position_mass[3], outside.position_mass[3]);
    assert!(bodies[3..5].iter().any(|body| body.position_mass[3] > 0.0));
}

#[test]
fn gravity_combines_dense_leaves_and_rebuilds_after_bodies_move() {
    let Some((device, queue)) = gpu() else {
        eprintln!("Skipping gravity GPU test without a graphics adapter");
        return;
    };
    use crate::simulation::{gravity::Gravity, MassSample, SOFTENING};

    const SOURCES: usize = 2048;
    let source_mass = 1.0 / 4_194_304.0;
    let target_mass = 1.0 / 4096.0;
    let target = [0.34, 0.34, 0.11];
    let mut input = vec![Body::new(target, [0.0; 3], target_mass); SOURCES + 1];
    input[0].velocity_radius[3] = -0.0002; // Use the tree and exclude the target's own mass.
    let bodies = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Dense gravity fixture"), size: std::mem::size_of_val(input.as_slice()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let motion = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Dense gravity paths"), size: input.len() as u64 * 32,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
    });
    let dt = 1.0 / 30.0;
    let gravity = Gravity::new(&device, &bodies, &motion, input.len() as u32, dt, Default::default(), Default::default());
    let path = readback_buffer(&device, 32);
    let mass_samples = readback_buffer(&device, gravity.camera_mass_size());

    // Move the entire cluster between branches and reuse the same GPU buffers.
    for axis in 0..2 {
        for (i, body) in input[1..].iter_mut().enumerate() {
            let mut position = target;
            position[axis] = if i % 2 == 0 { -0.34 } else { -0.36 };
            *body = Body::new(position, [0.0; 3], source_mass);
        }
        queue.write_buffer(&bodies, 0, bytemuck::cast_slice(&input));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        gravity.rebuild(&mut encoder);
        gravity.drift(&mut encoder);
        gravity.copy_camera_mass(&mut encoder, &mass_samples);
        encoder.copy_buffer_to_buffer(&motion, 0, &path, 0, 32);
        queue.submit([encoder.finish()]);

        let total = SOURCES as f32 * source_mass;
        let samples = readback::<MassSample>(&device, &mass_samples);
        assert_eq!(samples.iter().map(|sample| sample.position_mass[3]).sum::<f32>(), total + target_mass);
        let delta = -0.35 - target[axis];
        let expected = dt * delta * total / (delta * delta + SOFTENING * SOFTENING).powf(1.5);
        let velocity = readback::<[[f32; 4]; 2]>(&device, &path)[0][1];
        for (i, component) in velocity[..3].iter().enumerate() {
            let expected = if i == axis { expected } else { 0.0 };
            assert!((component - expected).abs() < 1e-8, "axis {i}: {component} vs {expected}");
        }
        path.unmap();
        mass_samples.unmap();
    }
}
