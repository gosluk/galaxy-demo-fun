use wgpu::util::DeviceExt;

mod galaxy;
mod sparks;

pub use galaxy::InitialScene;
use sparks::Sparks;

const DT: f64 = 1.0 / 30.0;
const PLAYBACK_RATE: f64 = 0.48;
const MAX_STEP_BUDGET: u32 = 512;
const GRID_SIZE: u32 = 33;
const WORKGROUP: u32 = 128;
pub const SOFTENING: f32 = 0.22;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Particle {
    pub position_mass: [f32; 4],
    pub velocity: [f32; 4],
}

impl Particle {
    pub fn new([x, y, z]: [f32; 3], [vx, vy, vz]: [f32; 3], mass: f32) -> Self {
        Self { position_mass: [x, y, z, mass], velocity: [vx, vy, vz, 0.0] }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SimulationParams {
    dt: f32,
    mass_count: u32,
    star_count: u32,
    grid_size: u32,
    cell_size: f32,
    softening_squared: f32,
    pad: [f32; 2],
}

pub struct Simulation {
    pub stars: wgpu::Buffer,
    sparks: Sparks,
    mass_pipeline: wgpu::ComputePipeline,
    field_pipeline: wgpu::ComputePipeline,
    star_pipeline: wgpu::ComputePipeline,
    groups: [wgpu::BindGroup; 2],
    mass: [wgpu::Buffer; 2],
    mass_count: u32,
    star_count: u32,
    mass_read: usize,
    last_time: Option<f32>,
    remainder: f64,
    step_budget: u32,
}

impl Simulation {
    pub fn new(device: &wgpu::Device, scene: &InitialScene) -> Self {
        let mass_count = scene.mass.len() as u32;
        let star_count = scene.stars.len() as u32;
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Gravity parameters"),
            contents: bytemuck::bytes_of(&SimulationParams {
                dt: DT as f32, mass_count, star_count, grid_size: GRID_SIZE, cell_size: 0.30,
                softening_squared: SOFTENING * SOFTENING, pad: [0.0; 2],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let particle_buffer = |label, particles: &[Particle], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(particles),
                usage: wgpu::BufferUsages::STORAGE | usage,
            })
        };
        let mass = [
            particle_buffer("Live mass A", &scene.mass, wgpu::BufferUsages::COPY_SRC),
            particle_buffer("Live mass B", &scene.mass, wgpu::BufferUsages::COPY_SRC),
        ];
        let stars = particle_buffer("Stellar tracers", &scene.stars, wgpu::BufferUsages::COPY_SRC);
        let field = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Sampled gravitational acceleration"),
            size: u64::from(GRID_SIZE.pow(3)) * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bindings = [
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Storage { read_only: false },
        ];
        let entries = std::array::from_fn::<_, 5, _>(|binding| wgpu::BindGroupLayoutEntry {
            binding: binding as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            count: None,
            ty: wgpu::BindingType::Buffer {
                ty: bindings[binding],
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Gravity buffers"),
            entries: &entries,
        });
        let groups = [0, 1].map(|read| {
            let buffers = [&params, &mass[read], &mass[1 - read], &field, &stars];
            let entries = std::array::from_fn::<_, 5, _>(|binding| wgpu::BindGroupEntry {
                binding: binding as u32, resource: buffers[binding].as_entire_binding(),
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Gravity inputs"), layout: &layout, entries: &entries,
            })
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Self-gravity"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gravity.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Gravity pipeline layout"), bind_group_layouts: &[&layout], push_constant_ranges: &[],
        });
        let pipeline = |entry_point| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry_point), layout: Some(&pipeline_layout), module: &shader, entry_point,
        });
        let sparks = Sparks::new(device, &stars, star_count, DT as f32);
        Self {
            stars, sparks, mass_pipeline: pipeline("update_mass"), field_pipeline: pipeline("sample_field"),
            star_pipeline: pipeline("update_stars"), groups, mass, mass_count, star_count,
            mass_read: 0, last_time: None, remainder: 0.0, step_budget: 2,
        }
    }

    pub fn spark_lights(&self) -> (&wgpu::Buffer, u32) {
        (&self.sparks.lights, self.sparks.count)
    }

    pub fn current_mass(&self) -> &wgpu::Buffer {
        &self.mass[self.mass_read]
    }

    pub fn advance(&mut self, encoder: &mut wgpu::CommandEncoder, time: f32, multiplier: f32) -> (f32, bool) {
        let elapsed = self.last_time.replace(time).map_or(0.0, |previous| (time - previous).max(0.0));
        let requested = f64::from(elapsed) * PLAYBACK_RATE * f64::from(multiplier);
        if elapsed > 0.040 {
            self.step_budget = (self.step_budget * 3 / 4).max(2);
        } else if elapsed < 0.024 && requested > f64::from(self.step_budget) * DT {
            self.step_budget = (self.step_budget + 1).min(MAX_STEP_BUDGET);
        }
        // Keep the physics step fixed and discard excess catch-up time if the
        // adapter cannot sustain the requested speed.
        let budget = f64::from(self.step_budget) * DT;
        let limited = requested > budget;
        self.remainder += requested.min(budget);
        while self.remainder >= DT {
            self.step(encoder);
            self.remainder -= DT;
        }
        // Advance the displayed position smoothly between fixed physics steps.
        (self.remainder as f32, limited)
    }

    fn step(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Self-gravity step"), timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.groups[self.mass_read], &[]);
        pass.set_pipeline(&self.mass_pipeline);
        pass.dispatch_workgroups(self.mass_count.div_ceil(WORKGROUP), 1, 1);
        pass.set_pipeline(&self.field_pipeline);
        pass.dispatch_workgroups(GRID_SIZE.pow(3).div_ceil(WORKGROUP), 1, 1);
        pass.set_pipeline(&self.star_pipeline);
        pass.dispatch_workgroups(self.star_count.div_ceil(WORKGROUP), 1, 1);
        drop(pass);
        self.sparks.step(encoder);
        self.mass_read = 1 - self.mass_read;
    }
}
