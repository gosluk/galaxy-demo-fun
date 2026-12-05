mod collisions;
mod gravity;
mod playback;

use collisions::{Collisions, JetProfile, StellarRules};
use gravity::Gravity;
use wgpu::util::DeviceExt;

pub use collisions::CollisionStats;
pub use playback::Playback;

const DT: f64 = 1.0 / 30.0;
const WORKGROUP: u32 = 128;
pub(crate) const SOFTENING: f32 = 0.22;
const SPARE_BODIES: usize = 32_768;
const GALACTIC_JET_SPARE_BODIES: usize = 98_304;
const BODY_SHADER: &str = include_str!("body.wgsl");

// A positive radius marks a star, a negative radius marks a black hole, and
// zero marks collisionless halo mass. Zero mass marks an unoccupied slot.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Body {
    pub position_mass: [f32; 4],
    pub velocity_radius: [f32; 4],
    pub appearance: [f32; 4],
    pub spin: [f32; 4], // Intrinsic angular momentum in world coordinates; w is padding.
}

impl Body {
    pub(crate) fn new([x, y, z]: [f32; 3], [vx, vy, vz]: [f32; 3], mass: f32) -> Self {
        Self {
            position_mass: [x, y, z, mass],
            velocity_radius: [vx, vy, vz, 0.0],
            appearance: [0.0; 4],
            spin: [0.0; 4],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StarRetention {
    Radius(f32),
    Unlimited,
}

impl Default for StarRetention {
    fn default() -> Self {
        Self::Radius(100.0)
    }
}

impl StarRetention {
    fn radius_squared(self) -> f32 {
        match self {
            Self::Radius(radius) => radius * radius,
            Self::Unlimited => f32::INFINITY,
        }
    }
}

pub struct InitialScene {
    pub bodies: Vec<Body>,
    pub sky: Vec<[f32; 4]>,
    pub star_retention: StarRetention,
    stellar_rules: StellarRules,
}

impl InitialScene {
    pub fn new(reference_mass: f32, body_capacity: usize) -> Self {
        Self {
            bodies: Vec::with_capacity(body_capacity),
            sky: Vec::new(),
            star_retention: StarRetention::default(),
            stellar_rules: StellarRules::new(reference_mass),
        }
    }

    pub fn star_radius(&self, mass: f32) -> f32 {
        self.stellar_rules.star_radius(mass)
    }

    pub fn capture_radius(&self, mass: f32) -> f32 {
        self.stellar_rules.capture_radius(mass)
    }

    pub fn set_capture_radius_at_mass(&mut self, mass: f32, radius: f32) {
        self.stellar_rules.capture_radius_at_collapse = radius * (self.stellar_rules.collapse_mass / mass);
    }

    pub fn use_prominent_jets(&mut self) {
        self.stellar_rules.jet_profile = JetProfile::Prominent;
    }

    pub fn use_galactic_jets(&mut self) {
        self.stellar_rules.jet_profile = JetProfile::Galactic;
    }

    pub fn reference_radius(&self) -> f32 {
        self.stellar_rules.reference_radius
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MassSample {
    pub position_mass: [f32; 4],
    radius: f32,
    children: u32,
    leaf_start: u32,
    pad: u32,
}

pub struct Simulation {
    pub bodies: wgpu::Buffer,
    pub capacity: u32,
    gravity: Gravity,
    collisions: Collisions,
}

impl Simulation {
    pub fn new(
        device: &wgpu::Device, queue: &wgpu::Queue, scene: &InitialScene, initial_stats: CollisionStats,
    ) -> Self {
        let mut initial = scene.bodies.clone();
        let spare_bodies = match scene.stellar_rules.jet_profile {
            JetProfile::Galactic => GALACTIC_JET_SPARE_BODIES,
            _ => SPARE_BODIES,
        };
        initial.resize(initial.len() + spare_bodies, bytemuck::Zeroable::zeroed());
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
        let gravity = Gravity::new(device, &bodies, &motion, capacity, DT as f32, scene.star_retention);
        let collisions = Collisions::new(
            device, &bodies, &motion, capacity, initial_stats, scene.stellar_rules, DT as f32,
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Initialize gravity"),
        });
        gravity.rebuild(&mut encoder);
        queue.submit([encoder.finish()]);
        Self { bodies, capacity, gravity, collisions }
    }

    pub fn transient_lights(&self) -> (&wgpu::Buffer, u32, u32) {
        (&self.collisions.lights, self.collisions.light_count, self.collisions.probe_count)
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

    pub fn step(&self, encoder: &mut wgpu::CommandEncoder) {
        self.gravity.drift(encoder);
        self.collisions.step(encoder);
        self.gravity.rebuild(encoder);
    }
}

pub(crate) fn body_shader(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(format!("{BODY_SHADER}\n{source}").into()),
    })
}
