mod collisions;
mod galaxy;
mod gravity;

use collisions::Collisions;
use gravity::Gravity;
use wgpu::util::DeviceExt;

pub use galaxy::InitialScene;
pub use collisions::CollisionStats;

const DT: f64 = 1.0 / 30.0;
const PLAYBACK_RATE: f64 = 0.48;
const MAX_STEP_BUDGET: u32 = 512;
const WORKGROUP: u32 = 128;
const SOFTENING: f32 = 0.22;
const SPARE_BODIES: usize = 32_768;
const BODY_SHADER: &str = include_str!("body.wgsl");

// A positive radius marks a star, a negative radius marks a black hole, and
// zero marks collisionless halo mass. Zero mass marks an unoccupied slot.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Body {
    pub position_mass: [f32; 4],
    pub velocity_radius: [f32; 4],
    pub appearance: [f32; 4],
}

impl Body {
    fn new([x, y, z]: [f32; 3], [vx, vy, vz]: [f32; 3], mass: f32) -> Self {
        Self {
            position_mass: [x, y, z, mass],
            velocity_radius: [vx, vy, vz, 0.0],
            appearance: [0.0; 4],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MassSample {
    pub position_mass: [f32; 4],
    bound: [f32; 4],
}

pub struct Simulation {
    pub bodies: wgpu::Buffer,
    pub capacity: u32,
    gravity: Gravity,
    collisions: Collisions,
    last_time: Option<f32>,
    remainder: f64,
    step_budget: u32,
}

impl Simulation {
    pub fn new(device: &wgpu::Device, scene: &InitialScene, initial_stats: CollisionStats) -> Self {
        let mut initial = scene.bodies.clone();
        initial.resize(initial.len() + SPARE_BODIES, bytemuck::Zeroable::zeroed());
        let capacity = initial.len() as u32;
        let bodies = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Live stars, black holes and halo"),
            contents: bytemuck::cast_slice(&initial),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let motion = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Swept body paths"), size: u64::from(capacity) * 32,
            usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false,
        });
        let gravity = Gravity::new(device, &bodies, &motion, capacity, DT as f32);
        let collisions = Collisions::new(
            device, &bodies, &motion, capacity, initial_stats, scene.stellar_rules, DT as f32,
        );
        Self { bodies, capacity, gravity, collisions, last_time: None, remainder: 0.0, step_budget: 2 }
    }

    pub fn spark_lights(&self) -> (&wgpu::Buffer, u32) {
        (&self.collisions.lights, self.collisions.light_count)
    }

    pub fn camera_mass_size(&self) -> u64 {
        self.gravity.camera_mass_size()
    }

    pub fn copy_camera_mass(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::Buffer) {
        self.gravity.copy_camera_mass(encoder, target);
    }

    pub fn copy_collision_stats(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::Buffer) {
        self.collisions.copy_stats(encoder, target);
    }

    pub fn advance(&mut self, encoder: &mut wgpu::CommandEncoder, time: f32, multiplier: f32) -> (f32, bool) {
        if self.last_time.is_none() {
            self.gravity.rebuild(encoder);
        }
        let elapsed = self.last_time.replace(time).map_or(0.0, |previous| (time - previous).max(0.0));
        let requested = f64::from(elapsed) * PLAYBACK_RATE * f64::from(multiplier);
        if elapsed > 0.040 {
            self.step_budget = (self.step_budget * 3 / 4).max(2);
        } else if elapsed < 0.024 && requested > f64::from(self.step_budget) * DT {
            self.step_budget = (self.step_budget + 1).min(MAX_STEP_BUDGET);
        }
        // Keep the physics step fixed when the adapter cannot catch up.
        let budget = f64::from(self.step_budget) * DT;
        let limited = requested > budget;
        self.remainder += requested.min(budget);
        while self.remainder >= DT {
            self.gravity.drift(encoder);
            self.collisions.step(encoder);
            self.gravity.rebuild(encoder);
            self.remainder -= DT;
        }
        (self.remainder as f32, limited)
    }
}

pub(crate) fn body_shader(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(format!("{BODY_SHADER}\n{source}").into()),
    })
}
