use super::*;
use crate::{scenario::AVAILABLE, simulation::Simulation};

#[test]
#[ignore = "runs hundreds of GPU physics steps"]
fn cold_cloud_forms_stars_from_gas() {
    let Some((device, queue)) = gpu() else {
        eprintln!("Skipping cloud scenario GPU test without a graphics adapter");
        return;
    };
    let scenario = AVAILABLE.iter().find(|scenario| scenario.id == "hydrogen-cloud").unwrap();
    let scene = (scenario.initialize)(&[]).unwrap();
    let initial = CollisionStats::initial(&scene.bodies);
    assert_eq!(initial.stars, 0);
    assert_eq!(initial.gas_clouds, 300_000);

    let sim = Simulation::new(&device, &queue, &scene, initial);
    let stats_out = readback_buffer(&device, std::mem::size_of::<CollisionStats>() as u64);
    for batch in 1..=25 {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for _ in 0..24 {
            sim.step(&mut encoder);
        }
        sim.copy_collision_stats(&mut encoder, &stats_out);
        queue.submit([encoder.finish()]);
        let stats = readback::<CollisionStats>(&device, &stats_out)[0];
        stats_out.unmap();
        if stats.stars > 0 {
            eprintln!("{} stars after {} physics steps", stats.stars, batch * 24);
            assert!(stats.gas_clouds < initial.gas_clouds);
            return;
        }
    }
    panic!("No stars condensed within 600 physics steps");
}
