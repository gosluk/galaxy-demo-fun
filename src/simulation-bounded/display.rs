use super::{
    geometry::Vector,
    gpu::{GpuBody, GpuSimulation, LIGHT_SLOTS, MERGER_SLOTS, SPARK_SLOTS},
    physics::{focus, Particle, Universe, OPENING},
};
use crate::simulation::{CollisionStats, BLACK_HOLE, BURNING, HYDROGEN_CLOUD, NEUTRON};
use std::sync::{mpsc, Arc};

#[derive(Clone, Copy)]
pub(crate) struct Status {
    pub count: u32,
    pub focus: Option<[f64; 4]>,
    pub stats: CollisionStats,
    pub step: u32,
}

pub(crate) struct Running {
    pub bodies: Arc<wgpu::Buffer>,
    pub radius: f32,
    lights: Option<(Arc<wgpu::Buffer>, u32)>,
    pub status: Status,
    request: mpsc::Sender<bool>,
    complete: mpsc::Receiver<Result<Status, String>>,
    pending: bool,
}

impl Running {
    pub async fn new(
        mut universe: Universe,
        initial_stats: CollisionStats,
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let radius = universe.radius as f32;
        let status = Status {
            count: universe.particles.len() as u32,
            focus: focus(&universe.particles),
            stats: initial_stats,
            step: 0,
        };
        let cpu_reference = std::env::var_os("GALAXY_CLOSED_CPU").as_deref() == Some(std::ffi::OsStr::new("1"));
        if cpu_reference && universe.matter.thermal_settling {
            return Err("Thermal settling requires the closed-universe GPU solver. Unset GALAXY_CLOSED_CPU to use it.".into());
        }
        let (bodies, mut gpu) = if cpu_reference {
            eprintln!("Closed universe: CPU reference selected");
            let size = (universe.matter.capacity.max(1) * std::mem::size_of::<GpuBody>()) as u64;
            let limits = device.limits();
            if size > limits.max_buffer_size.min(u64::from(limits.max_storage_buffer_binding_size)) {
                return Err("The closed universe display buffer exceeds the adapter's limits".into());
            }
            let buffer = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Closed universe reference bodies"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            upload(&queue, &buffer, &universe.particles);
            (buffer, None)
        } else {
            let mut gpu = GpuSimulation::on_device(device, queue.clone()).await?;
            gpu.seed(&universe.particles, &universe.matter)
                .ok_or("Closed universe could not allocate the scene on the graphics adapter")?;
            universe.particles = Vec::new();
            (gpu.bodies(), Some(gpu))
        };
        let lights = gpu.as_ref().map(GpuSimulation::lights);
        let output = bodies.clone();
        let (request, work) = mpsc::channel();
        let (finished, complete) = mpsc::channel();
        std::thread::Builder::new().name("closed-universe".into()).spawn(move || {
            let mut status = status;
            while let Ok(display) = work.recv() {
                let result = if let Some(gpu) = &mut gpu {
                    gpu.step_for_display(universe.radius, OPENING, &universe.matter, universe.steps, display)
                        .ok_or_else(|| "Closed universe compute failed while updating the scene".to_string())
                        .map(|_| {
                            status.count = gpu.count();
                            status.stats = gpu.stats;
                            status.focus = gpu.focus.or(status.focus);
                        })
                } else {
                    universe.step_reference();
                    if display {
                        upload(&queue, &output, &universe.particles);
                        status.count = universe.particles.len() as u32;
                        status.focus = focus(&universe.particles).or(status.focus);
                        status.stats = reference_stats(&universe.particles, status.stats.resolved);
                    }
                    Ok(())
                };
                universe.steps += 1;
                status.step = universe.steps as u32;
                let failed = result.is_err();
                if finished.send(result.map(|()| status)).is_err() || failed { break; }
            }
        })?;
        Ok(Self { bodies, radius, lights, status, request, complete, pending: false })
    }

    pub fn start_step(&mut self, display: bool) -> Result<(), String> {
        self.request.send(display).map_err(|_| "Closed universe worker stopped")?;
        self.pending = true;
        Ok(())
    }

    pub fn poll(&mut self) -> Result<bool, String> {
        if !self.pending { return Ok(true); }
        match self.complete.try_recv() {
            Ok(status) => {
                self.pending = false;
                self.status = status?;
                Ok(true)
            }
            Err(mpsc::TryRecvError::Empty) => Ok(false),
            Err(mpsc::TryRecvError::Disconnected) => Err("Closed universe worker stopped".into()),
        }
    }

    pub fn lights(&self) -> Option<(&wgpu::Buffer, u32, u32, u32, u32)> {
        self.lights.as_ref().map(|(buffer, base)| (buffer.as_ref(), *base, LIGHT_SLOTS, SPARK_SLOTS, MERGER_SLOTS))
    }

    pub fn focus(&self) -> Option<Vector> {
        self.status.focus
    }
}

fn upload(queue: &wgpu::Queue, buffer: &wgpu::Buffer, particles: &[Particle]) {
    if particles.is_empty() { return; }
    let bodies: Vec<_> = particles.iter().copied().map(GpuBody::from).collect();
    queue.write_buffer(buffer, 0, bytemuck::cast_slice(&bodies));
}

fn reference_stats(particles: &[Particle], resolved: u32) -> CollisionStats {
    let mut stats = CollisionStats { resolved, ..CollisionStats::default() };
    for p in particles.iter().filter(|p| p.radius > 0.0) {
        match p.kind {
            BURNING => {
                stats.stars += 1;
                stats.star_particles += u32::from(p.activity < 0.0);
            }
            BLACK_HOLE => stats.black_holes += 1,
            NEUTRON => stats.neutron_stars += 1,
            HYDROGEN_CLOUD => stats.gas_clouds += 1,
            _ => {}
        }
    }
    stats
}
