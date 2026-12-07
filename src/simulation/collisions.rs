use wgpu::util::DeviceExt;

use super::{body_shader, Body, BLACK_HOLE, BURNING, DEFAULT_STAR_LIFETIME, HYDROGEN_CLOUD, INITIAL_HYDROGEN, NEUTRON, SOFTENING, WORKGROUP};
use super::magnetic::MagneticSettings;

const SPARK_STRIDE: u32 = 1024;
const FLASHES_PER_STEP: u32 = 512;
// Keep each page alive for the full 0.22 s impact effect at 30 physics steps/s.
const FLASH_PAGES: u32 = 8;
const SHOCKWAVE_SLOTS: u32 = 16;
// Matches CARTESIAN_MERGER_SLOTS in render/effects.wgsl.
pub(super) const MERGER_SLOTS: u32 = 16;
// Matches the fixed prefix of Grid in collision_grid.wgsl.
const COARSE_BUCKETS: u32 = 65_536;
const STATS_OFFSET: u64 = 20;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CollisionStats {
    pub stars: u32,
    pub black_holes: u32,
    pub resolved: u32,
    pub neutron_stars: u32,
    pub gas_clouds: u32,
    pub star_particles: u32,
}

impl CollisionStats {
    pub fn initial(bodies: &[Body]) -> Self {
        let mut stats = Self::default();
        for body in bodies.iter().filter(|body| body.position_mass[3] > 0.0) {
            if body.velocity_radius[3] == 0.0 { continue; }
            match body.kind {
                BURNING => {
                    stats.stars += 1;
                    stats.star_particles += u32::from(body.activity < 0.0);
                }
                BLACK_HOLE => stats.black_holes += 1,
                NEUTRON => stats.neutron_stars += 1,
                HYDROGEN_CLOUD => stats.gas_clouds += 1,
                _ => unreachable!("unknown stellar material"),
            }
        }
        stats
    }
}

#[derive(Clone, Copy)]
#[repr(u32)]
pub(super) enum JetProfile {
    Standard = 0,
    Prominent = 1,
    Galactic = 2,
}

#[derive(Clone, Copy)]
pub(super) struct StellarRules {
    pub reference_mass: f32,
    pub reference_radius: f32,
    pub stellar_mass_limit: f32,
    pub star_lifetime: f32,
    pub magnetic_strength: f32,
    // Reference point for black-hole capture radii and jet rates.
    pub collapse_mass: f32,
    pub capture_radius_at_collapse: f32,
    pub minimum_mass: f32,
    pub jet_profile: JetProfile,
    pub gas_settling: bool,
    pub stellar_merger_first: bool,
    pub black_hole_bursts: bool,
}

impl StellarRules {
    pub(super) fn new(reference_mass: f32) -> Self {
        let reference_radius = 0.00016;
        Self {
            reference_mass,
            reference_radius,
            stellar_mass_limit: 20.0 * reference_mass,
            star_lifetime: DEFAULT_STAR_LIFETIME,
            magnetic_strength: 1.0,
            collapse_mass: 20.0 * reference_mass,
            capture_radius_at_collapse: 1.35 * reference_radius,
            minimum_mass: 0.13 * reference_mass,
            jet_profile: JetProfile::Standard,
            gas_settling: false,
            stellar_merger_first: false,
            black_hole_bursts: false,
        }
    }

    pub(super) fn ignite(self, star: &mut Body, hydrogen: f32) {
        let ratio = star.position_mass[3] / self.reference_mass;
        let size_ratio = if self.gas_settling { ratio } else { ratio.min(self.stellar_mass_limit / self.reference_mass) };
        star.base_radius = self.reference_radius * size_ratio.powf(if size_ratio < 1.0 { 0.8 } else { 0.55 });
        star.kind = BURNING;
        star.hydrogen = hydrogen;
        star.activity = self.fuel_rate(star.position_mass[3]);
        let spent = (1.0 - hydrogen / INITIAL_HYDROGEN).clamp(0.0, 1.0);
        star.velocity_radius[3] = star.base_radius * (1.0 + 1.6 * spent * spent);
    }

    pub(super) fn fuel_rate(self, mass: f32) -> f32 {
        // Keep this curve in sync with stellar.wgsl.
        let minimum = if self.gas_settling { 0.027 } else { 0.20 };
        if mass <= minimum * self.reference_mass {
            return 0.0;
        }
        let burning_mass = if self.gas_settling { mass } else { mass.min(self.stellar_mass_limit) };
        let ratio = burning_mass / self.reference_mass;
        let exponent = if ratio < 1.0 { 2.4 } else { 1.5 };
        INITIAL_HYDROGEN * ratio.powf(exponent) / self.star_lifetime
    }

    pub(super) fn capture_radius(self, mass: f32) -> f32 {
        self.capture_radius_at_collapse * (mass / self.collapse_mass)
    }

    pub(super) fn magnetism(self) -> MagneticSettings {
        MagneticSettings { strength: self.magnetic_strength, reference_mass: self.reference_mass }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    dt: f32,
    capacity: u32,
    bucket_mask: u32,
    spark_stride: u32,
    probe_count: u32,
    flashes_per_step: u32,
    flash_pages: u32,
    capture_radius_at_collapse: f32,
    reference_mass: f32,
    reference_radius: f32,
    collapse_mass: f32,
    minimum_mass: f32,
    jet_profile: u32,
    gravity_softening: f32,
    stellar_mass_limit: f32,
    star_lifetime: f32,
    burn_interval: u32,
    magnetic_strength: f32,
    gas_settling: u32,
    stellar_merger_first: u32,
    black_hole_bursts: u32,
}

struct GasPasses {
    bin: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    sample: wgpu::ComputePipeline,
    apply: wgpu::ComputePipeline,
    reset_grid_count: wgpu::ComputePipeline,
}

pub(super) struct Collisions {
    pub lights: wgpu::Buffer,
    pub light_count: u32,
    pub probe_count: u32,
    counters: wgpu::Buffer,
    buckets: wgpu::Buffer,
    group: wgpu::BindGroup,
    begin: wgpu::ComputePipeline,
    gas: Option<GasPasses>,
    bin: wgpu::ComputePipeline,
    allocate: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    bucket_groups: u32,
    rank: wgpu::ComputePipeline,
    choose: wgpu::ComputePipeline,
    resolve: wgpu::ComputePipeline,
    fragment: wgpu::ComputePipeline,
    burn: wgpu::ComputePipeline,
    explode: wgpu::ComputePipeline,
    sparks: wgpu::ComputePipeline,
    body_groups: u32,
}

impl Collisions {
    pub(super) fn new(
        device: &wgpu::Device,
        bodies: &wgpu::Buffer,
        motion: &wgpu::Buffer,
        capacity: u32,
        initial_stats: CollisionStats,
        rules: StellarRules,
        dt: f32,
    ) -> Self {
        assert!((capacity as usize) < super::BODY_SLOT_LIMIT, "Body slots exceed packed collision capacity");
        let bucket_count = capacity.next_power_of_two();
        let probe_count = capacity.div_ceil(SPARK_STRIDE);
        let light_count = probe_count + FLASHES_PER_STEP * FLASH_PAGES + SHOCKWAVE_SLOTS + MERGER_SLOTS;
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Collision parameters"),
            contents: bytemuck::bytes_of(&Params {
                dt, capacity, bucket_mask: bucket_count - 1, spark_stride: SPARK_STRIDE,
                probe_count, flashes_per_step: FLASHES_PER_STEP, flash_pages: FLASH_PAGES,
                capture_radius_at_collapse: rules.capture_radius_at_collapse,
                reference_mass: rules.reference_mass, reference_radius: rules.reference_radius,
                collapse_mass: rules.collapse_mass, minimum_mass: rules.minimum_mass,
                jet_profile: rules.jet_profile as u32, gravity_softening: SOFTENING,
                stellar_mass_limit: rules.stellar_mass_limit,
                star_lifetime: rules.star_lifetime,
                burn_interval: (rules.star_lifetime / DEFAULT_STAR_LIFETIME).ceil().max(1.0) as u32,
                magnetic_strength: rules.magnetic_strength,
                gas_settling: u32::from(rules.gas_settling),
                stellar_merger_first: u32::from(rules.stellar_merger_first),
                black_hole_bursts: u32::from(rules.black_hole_bursts),
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let storage = |label, size, extra| device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label), size, usage: wgpu::BufferUsages::STORAGE | extra, mapped_at_creation: false,
        });
        let counters = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Collision counters and live populations"),
            contents: bytemuck::cast_slice(&[
                0, 0, 0, 0, 0, initial_stats.stars, initial_stats.black_holes, initial_stats.resolved,
                initial_stats.neutron_stars, initial_stats.gas_clouds, initial_stats.star_particles, 0, 0, 0, 0, 0, 0, 0,
                0, 0,
            ]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let buckets = storage(
            "Coarse occupancy and swept collision buckets", u64::from(COARSE_BUCKETS) * 4 + u64::from(bucket_count) * 8,
            wgpu::BufferUsages::COPY_DST,
        );
        let entries = storage("Collision grid entries", u64::from(capacity) * 16, wgpu::BufferUsages::empty());
        let choices = storage("Contact choice and gas environment", u64::from(capacity) * 12, wgpu::BufferUsages::empty());
        let vacant = storage("Vacant and exhausted body slot lists", u64::from(capacity) * 8, wgpu::BufferUsages::empty());
        let lights = storage("Transient lights and waves", u64::from(light_count) * 16, wgpu::BufferUsages::COPY_SRC);
        let buffers = [&params, bodies, motion, &buckets, &entries, &choices, &vacant, &counters, &lights];
        let entries = std::array::from_fn::<_, 9, _>(|index| wgpu::BindGroupLayoutEntry {
            binding: index as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if index == 0 { wgpu::BufferBindingType::Uniform } else { wgpu::BufferBindingType::Storage { read_only: false } },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("Collision inputs"), entries: &entries });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Collision buffers"), layout: &layout,
            entries: &std::array::from_fn::<_, 9, _>(|index| wgpu::BindGroupEntry {
                binding: index as u32, resource: buffers[index].as_entire_binding(),
            }),
        });
        let index_bits = format!("const INDEX_BITS = {}u;", super::COLLISION_INDEX_BITS);
        let module = body_shader(
            device, "Stellar collisions and jets", &[
                &index_bits, super::SPIN_SHADER, super::MAGNETIC_SHADER, include_str!("../render/effects.wgsl"), include_str!("collisions.wgsl"),
                include_str!("contact_energy.wgsl"), include_str!("stellar_fragments.wgsl"), include_str!("stellar_impact_burst.wgsl"),
                include_str!("collision_grid.wgsl"), include_str!("gas_settling.wgsl"), include_str!("jets.wgsl"),
                include_str!("stellar.wgsl"), include_str!("black_hole_burst.wgsl"),
            ],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Collision pipeline layout"), bind_group_layouts: &[&layout], push_constant_ranges: &[],
        });
        let pipeline = |entry_point| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry_point), layout: Some(&pipeline_layout), module: &module, entry_point,
        });
        Self {
            lights, light_count, probe_count, counters, buckets, group, body_groups: capacity.div_ceil(WORKGROUP),
            allocate: pipeline("allocate_buckets"), scatter: pipeline("scatter_paths"),
            bucket_groups: bucket_count.div_ceil(WORKGROUP),
            gas: rules.gas_settling.then(|| GasPasses {
                bin: pipeline("bin_gas"),
                scatter: pipeline("scatter_gas"),
                sample: pipeline("sample_gas"),
                apply: pipeline("apply_gas"),
                reset_grid_count: pipeline("reset_grid_count"),
            }),
            begin: pipeline("begin_step"), bin: pipeline("bin_paths"),
            rank: pipeline("rank_contacts"), choose: pipeline("choose_contacts"),
            resolve: pipeline("resolve_contacts"), sparks: pipeline("update_lights"),
            fragment: pipeline("scatter_stellar_impacts"),
            burn: pipeline("burn_fuel"), explode: pipeline("explode_stars"),
        }
    }

    pub(super) fn copy_stats(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::Buffer) {
        encoder.copy_buffer_to_buffer(
            &self.counters, STATS_OFFSET, target, 0, std::mem::size_of::<CollisionStats>() as u64,
        );
    }

    pub(super) fn step(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.buckets, 0, None);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Sweep, resolve and light contacts, and emit jets"), timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.group, &[]);
        pass.set_pipeline(&self.begin);
        pass.dispatch_workgroups(1, 1, 1);
        if let Some(gas) = &self.gas {
            for (pipeline, groups) in [
                (&gas.bin, self.body_groups),
                (&self.allocate, self.bucket_groups),
                (&gas.scatter, self.body_groups),
                (&gas.sample, self.body_groups),
                (&gas.apply, self.body_groups),
                (&gas.reset_grid_count, 1),
            ] {
                pass.set_pipeline(pipeline);
                super::dispatch_slots(&mut pass, groups);
            }
            drop(pass);
            encoder.clear_buffer(&self.buckets, 0, None);
            pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Resolve contacts after gas settling"), timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.group, &[]);
        }
        pass.set_pipeline(&self.bin);
        super::dispatch_slots(&mut pass, self.body_groups);
        pass.set_pipeline(&self.allocate);
        super::dispatch_slots(&mut pass, self.bucket_groups);
        pass.set_pipeline(&self.scatter);
        super::dispatch_slots(&mut pass, self.body_groups);
        pass.set_pipeline(&self.rank);
        super::dispatch_slots(&mut pass, self.body_groups);
        pass.set_pipeline(&self.choose);
        super::dispatch_slots(&mut pass, self.body_groups);
        pass.set_pipeline(&self.sparks);
        pass.dispatch_workgroups(self.light_count.div_ceil(WORKGROUP), 1, 1);
        pass.set_pipeline(&self.resolve);
        super::dispatch_slots(&mut pass, self.body_groups);
        pass.set_pipeline(&self.fragment);
        pass.dispatch_workgroups(self.body_groups.min(128), 1, 1);
        pass.set_pipeline(&self.burn);
        super::dispatch_slots(&mut pass, self.body_groups);
        pass.set_pipeline(&self.explode);
        pass.dispatch_workgroups(self.body_groups.min(128), 1, 1);
    }
}

#[cfg(test)]
mod tests;
