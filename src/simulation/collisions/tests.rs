use super::*;
use crate::simulation::Body;
use bytemuck::{Pod, Zeroable};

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
    body.velocity_radius[3] = rules.star_radius(mass);
    body.appearance = [0.7, 0.8, 1.0, 0.4];
    body
}

fn assert_conserved(before: &[Body], after: &[Body], expected_live: usize, reference_mass: f32) {
    let totals = |bodies: &[Body]| {
        let mut result = [0.0_f64; 4];
        for body in bodies {
            let mass = f64::from(body.position_mass[3]) / f64::from(reference_mass);
            result[0] += mass;
            for axis in 0..3 {
                result[axis + 1] += mass * f64::from(body.velocity_radius[axis]);
            }
        }
        result
    };
    assert_eq!(after.iter().filter(|p| p.position_mass[3] > 0.0).count(), expected_live, "{after:?}");
    for (a, b) in totals(before).into_iter().zip(totals(after)) {
        assert!((a - b).abs() < 1e-5, "totals differ: {a} and {b}");
    }
}

#[test]
fn gpu_resolves_swept_collisions_and_conserves_mass_and_momentum() {
    let Some((device, queue)) = gpu() else {
        eprintln!("Skipping stellar collisions GPU test without a graphics adapter");
        return;
    };
    let rules = StellarRules::new(2.7e-8);
    let new_star = |x, y, vx, ratio| star(rules, x, y, vx, ratio);

    let slow = [new_star(-0.0003, 0.0, 0.008, 1.0), new_star(0.0003, 0.0, -0.004, 1.0)];
    let (merged, light) = step(&device, &queue, &slow, rules, 1);
    assert_conserved(&slow, &merged, 1, rules.reference_mass);
    assert!(merged[0].velocity_radius[3] > slow[0].velocity_radius[3]);
    assert_eq!(light.iter().filter(|l| l[3] > 0.0).count(), 1);

    let fast = [new_star(0.0, 0.0, 0.0, 1.0), new_star(0.01, 0.0, -0.6, 1.0), Body::zeroed()];
    // The first step rejects a split for slots 0 and 1 and accepts it for slots 1 and 2.
    let (no_split, _) = step(&device, &queue, &fast, rules, 1);
    assert_conserved(&fast, &no_split, 2, rules.reference_mass);
    assert!(no_split[0].position_mass[3] < fast[0].position_mass[3]);
    let eligible = [fast[2], fast[0], fast[1]];
    let (split, _) = step(&device, &queue, &eligible, rules, 1);
    assert_conserved(&eligible, &split, 3, rules.reference_mass);
    for a in 0..3 {
        assert!(split[a].velocity_radius[3] > 0.0);
        for b in a + 1..3 {
            let d2: f32 = (0..3).map(|i| (split[a].position_mass[i] - split[b].position_mass[i]).powi(2)).sum();
            let r = split[a].velocity_radius[3] + split[b].velocity_radius[3];
            assert!(d2 > r * r, "spawned overlapping stars");
        }
    }
    let halo = Body::new([1.0, 0.0, 0.0], [0.0; 3], rules.reference_mass);
    let no_vacancy = [halo, fast[0], fast[1]];
    let (full, _) = step(&device, &queue, &no_vacancy, rules, 1);
    assert_conserved(&no_vacancy, &full, 3, rules.reference_mass);
    assert!(full[1].position_mass[3] < no_vacancy[1].position_mass[3]);

    let grazing = [new_star(-0.003, 0.00030, 0.24, 1.0), new_star(0.0, 0.0, 0.0, 1.25), Body::zeroed()];
    let (exchange, _) = step(&device, &queue, &grazing, rules, 1);
    assert_conserved(&grazing, &exchange, 2, rules.reference_mass);
    assert!(exchange[0].position_mass[3] < grazing[0].position_mass[3]);
    assert!(exchange[1].position_mass[3] > grazing[1].position_mass[3]);

    let below_collapse = [new_star(0.0, 0.0, 0.0, 7.5), new_star(0.0004, 0.0, 0.0, 7.5)];
    let (still_a_star, _) = step(&device, &queue, &below_collapse, rules, 1);
    assert_conserved(&below_collapse, &still_a_star, 1, rules.reference_mass);
    assert!(still_a_star[0].velocity_radius[3] > 0.0);

    let heavy = [new_star(0.0, 0.0, 0.0, 11.0), new_star(0.0004, 0.0, 0.0, 11.0)];
    let (collapsed, _) = step(&device, &queue, &heavy, rules, 1);
    assert_conserved(&heavy, &collapsed, 1, rules.reference_mass);
    let hole = collapsed[0];
    let expected_radius = -1.35 * rules.reference_radius * (22.0 / 20.0);
    assert!((hole.velocity_radius[3] - expected_radius).abs() < 1e-9);
    assert_eq!(hole.appearance, [0.0; 4]);
    // This off-center pass only captures the star with the larger radius.
    for mut intruder in [new_star(0.01, hole.position_mass[1] + 0.00030, -0.60, 1.0), hole] {
        intruder.position_mass[0] = 0.01;
        intruder.velocity_radius[0] = -0.60;
        let capture = [hole, intruder, Body::zeroed()];
        let (captured, light) = step(&device, &queue, &capture, rules, 1);
        assert_conserved(&capture, &captured, 1, rules.reference_mass);
        assert!(captured[0].velocity_radius[3] < hole.velocity_radius[3]);
        assert!(light.iter().all(|l| l[3] == 0.0));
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
fn gravity_and_camera_include_halo_black_holes_and_distant_stars() {
    let Some((device, queue)) = gpu() else {
        eprintln!("Skipping gravity GPU test without a graphics adapter");
        return;
    };
    use crate::simulation::{gravity::Gravity, MassSample};

    let rules = StellarRules::new(2.7e-8);
    let halo = Body::new([-0.6, 0.0, 0.0], [0.0; 3], 0.05);
    let mut hole = Body::new([0.0; 3], [0.0; 3], 0.01);
    hole.velocity_radius[3] = -0.00005;
    let mut star = star(rules, 64.0, 0.0, 0.0, 1.0);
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
    let gravity = Gravity::new(&device, &bodies, &motion, initial.len() as u32, dt);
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
}
