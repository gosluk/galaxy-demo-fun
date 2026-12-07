mod collisions;
mod gravity;
mod magnetic;
mod playback;

use collisions::{Collisions, JetProfile, StellarRules};
use gravity::Gravity;
use wgpu::util::DeviceExt;

pub use collisions::CollisionStats;
pub use playback::Playback;

const DT: f64 = 1.0 / 30.0;
const WORKGROUP: u32 = 128;
const DISPATCH_ROW_GROUPS: u32 = 32_768;
pub(crate) const SOFTENING: f32 = 0.22;
const SPARE_BODIES: usize = 32_768;
const COLLISION_INDEX_BITS: u32 = 24;
const BODY_SLOT_LIMIT: usize = 1 << COLLISION_INDEX_BITS;
pub(crate) const MAX_CLOUD_PARTICLES: usize = 16_000_000;
pub(crate) const LEGACY_CLOUD_LIMIT: usize = (1 << 21) - SPARE_BODIES - 1;
const GALACTIC_JET_SPARE_BODIES: usize = 98_304;
const BODY_SHADER: &str = include_str!("body.wgsl");
pub(crate) const SPIN_SHADER: &str = include_str!("spin.wgsl");
pub(crate) const MAGNETIC_SHADER: &str = include_str!("magnetic_model.wgsl");

fn dispatch_slots(pass: &mut wgpu::ComputePass<'_>, groups: u32) {
    pass.dispatch_workgroups(groups.min(DISPATCH_ROW_GROUPS), groups.div_ceil(DISPATCH_ROW_GROUPS), 1);
}

// Matches body.wgsl. Signed interaction radii distinguish compact bodies from
// stars/clouds. A zero radius is collisionless, a zero mass is vacant.
pub(crate) const BURNING: u32 = 0;
pub(crate) const BLACK_HOLE: u32 = 1;
pub(crate) const NEUTRON: u32 = 2;
pub(crate) const HYDROGEN_CLOUD: u32 = 3;
pub(crate) const INITIAL_HYDROGEN: f32 = 0.72;
pub(crate) const DEFAULT_STAR_LIFETIME: f32 = 2880.0;
// Slow burn updates fit within the collision pass's u32 step counter.
pub(crate) const MAX_STAR_LIFETIME: f32 = DEFAULT_STAR_LIFETIME * (1u32 << 30) as f32;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Body {
    pub position_mass: [f32; 4],
    pub velocity_radius: [f32; 4],
    pub appearance: [f32; 4],
    pub spin: [f32; 3], // Intrinsic angular momentum in world coordinates.
    pub burst_pending: u32, // Pending compact events, or packed heat and contact history for gas and debris.
    pub kind: u32,
    pub hydrogen: f32, // Mass fraction. In ordinary matter helium is its complement.
    pub base_radius: f32, // Fresh stellar radius or physical compact radius.
    pub activity: f32, // Fuel burn, plasma ionization, or compact field state, depending on kind.
}

impl Body {
    pub(crate) fn new([x, y, z]: [f32; 3], [vx, vy, vz]: [f32; 3], mass: f32) -> Self {
        Self {
            position_mass: [x, y, z, mass],
            velocity_radius: [vx, vy, vz, 0.0],
            appearance: [0.0; 4],
            spin: [0.0; 3], burst_pending: 0,
            kind: BURNING, hydrogen: 0.0, base_radius: 0.0, activity: 0.0,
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

    pub(crate) fn body_slot_count(&self) -> usize {
        let spare_bodies = match self.stellar_rules.jet_profile {
            JetProfile::Galactic => GALACTIC_JET_SPARE_BODIES,
            _ => SPARE_BODIES,
        };
        self.bodies.len() + spare_bodies
    }

    pub fn ignite(&self, star: &mut Body, hydrogen: f32) {
        self.stellar_rules.ignite(star, hydrogen);
    }

    pub fn set_star_lifetime(&mut self, seconds: f32) {
        self.stellar_rules.star_lifetime = seconds;
        for star in self.bodies.iter_mut().filter(|body| body.kind == BURNING && body.activity > 0.0) {
            star.activity = self.stellar_rules.fuel_rate(star.position_mass[3]);
        }
    }

    pub fn set_magnetic_strength(&mut self, scale: f32) {
        self.stellar_rules.magnetic_strength = scale;
    }

    pub(crate) fn magnetic_strength(&self) -> f32 {
        self.stellar_rules.magnetic_strength
    }

    pub fn horizon_radius(&self, mass: f32) -> f32 {
        self.reference_radius() * 4.24e-6 * (mass / self.stellar_rules.reference_mass)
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

    pub(crate) fn enable_black_hole_bursts(&mut self) {
        self.stellar_rules.black_hole_bursts = true;
    }

    pub(crate) fn enable_gas_settling(&mut self) {
        self.stellar_rules.gas_settling = true;
    }

    pub(crate) fn prefer_stellar_mergers(&mut self, mass_limit_ratio: f32) {
        self.stellar_rules.stellar_merger_first = true;
        self.stellar_rules.stellar_mass_limit = mass_limit_ratio * self.stellar_rules.reference_mass;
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
    pub(crate) fn body_buffer_size(slots: usize) -> u64 {
        slots as u64 * std::mem::size_of::<Body>() as u64
    }

    pub(crate) fn estimated_gpu_bytes(slots: usize) -> u64 {
        Self::body_buffer_size(slots)
            // Motion, grid entries, contact choices, vacant slots, and gravity order/leaf/moments.
            + slots as u64 * (32 + 16 + 12 + 8 + 4 + 8 + 1)
            + slots.next_power_of_two() as u64 * 8
            // Allow a second body-sized buffer for startup upload staging.
            + Self::body_buffer_size(slots)
            // Fixed simulation tables, render targets, and allocator overhead.
            + (256 << 20)
    }

    pub fn new(
        device: &wgpu::Device, queue: &wgpu::Queue, scene: &InitialScene, initial_stats: CollisionStats,
    ) -> Self {
        let mut initial = scene.bodies.clone();
        initial.resize(scene.body_slot_count(), bytemuck::Zeroable::zeroed());
        Self::from_body_slots(device, queue, scene, initial_stats, &initial)
    }

    fn from_body_slots(
        device: &wgpu::Device, queue: &wgpu::Queue, scene: &InitialScene,
        initial_stats: CollisionStats, initial: &[Body],
    ) -> Self {
        let capacity = initial.len() as u32;
        let bodies = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Live stars, black holes and halo"),
            contents: bytemuck::cast_slice(initial),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let motion = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Swept body paths"), size: u64::from(capacity) * 32,
            usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false,
        });
        let gravity = Gravity::new(device, &bodies, &motion, capacity, DT as f32, scene.star_retention,
            scene.stellar_rules.magnetism());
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

    pub fn transient_lights(&self) -> (&wgpu::Buffer, u32, u32, u32) {
        (&self.collisions.lights, self.collisions.light_count, self.collisions.probe_count, collisions::MERGER_SLOTS)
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

pub(crate) fn body_shader(device: &wgpu::Device, label: &str, modules: &[&str]) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl([&[BODY_SHADER], modules].concat().join("\n").into()),
    })
}

#[cfg(test)]
mod retention_tests {
    use super::*;

    fn read<'a>(device: &wgpu::Device, buffer: &'a wgpu::Buffer) -> wgpu::BufferView<'a> {
        let slice = buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| sender.send(result).unwrap());
        device.poll(wgpu::Maintain::Wait);
        receiver.recv().unwrap().unwrap();
        slice.get_mapped_range()
    }

    #[test]
    fn boundary_removes_every_body_kind_and_updates_population() {
        let Some((device, queue)) = pollster::block_on(async {
            let adapter = wgpu::Instance::default().request_adapter(&wgpu::RequestAdapterOptions::default()).await?;
            adapter.request_device(&wgpu::DeviceDescriptor::default(), None).await.ok()
        }) else { return; };
        let mut scene = InitialScene::new(2.7e-8, 13);
        scene.star_retention = StarRetention::Radius(1.0);
        let mut center = Body::new([0.0; 3], [0.0; 3], 1.0e-7);
        scene.ignite(&mut center, INITIAL_HYDROGEN);
        scene.bodies.push(center);
        // Include gas, a star particle, an ordinary star, both compact types,
        // and a collisionless halo body. Each appears outside and crossing the border.
        for (kind, radius, activity, axis, sign) in [
            (HYDROGEN_CLOUD, 0.0001, 0.0, 0, 1.0),
            (BURNING, 0.0001, -1.0, 0, -1.0),
            (BURNING, 0.0001, 1.0, 1, 1.0),
            (NEUTRON, -0.0001, 0.0, 1, -1.0),
            (BLACK_HOLE, -0.0001, 0.0, 2, 1.0),
            (BURNING, 0.0, 0.0, 2, -1.0),
        ] {
            for (distance, speed) in [(2.0, 0.0), (0.99, 1.0)] {
                let mut position = [0.0; 3];
                let mut velocity = [0.0; 3];
                position[axis] = sign * distance;
                velocity[axis] = sign * speed;
                let mut body = Body::new(position, velocity, 1.0e-11);
                body.kind = kind;
                body.velocity_radius[3] = radius;
                body.activity = activity;
                scene.bodies.push(body);
            }
        }
        let stats = CollisionStats::initial(&scene.bodies);
        let simulation = Simulation::from_body_slots(&device, &queue, &scene, stats, &scene.bodies);
        let body_out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Boundary test bodies"), size: simulation.bodies.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let stats_out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Boundary test population"), size: std::mem::size_of::<CollisionStats>() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        simulation.step(&mut encoder);
        encoder.copy_buffer_to_buffer(&simulation.bodies, 0, &body_out, 0, simulation.bodies.size());
        simulation.copy_collision_stats(&mut encoder, &stats_out);
        queue.submit([encoder.finish()]);

        let body_bytes = read(&device, &body_out);
        let bodies: &[Body] = bytemuck::cast_slice(&body_bytes);
        assert!(bodies[0].position_mass[3] > 0.0);
        assert!(bodies[1..].iter().all(|body| body.position_mass[3] == 0.0));
        drop(body_bytes);
        let count_bytes = read(&device, &stats_out);
        let counts: &[CollisionStats] = bytemuck::cast_slice(&count_bytes);
        assert_eq!(counts, &[CollisionStats { stars: 1, ..CollisionStats::default() }]);
    }
}
