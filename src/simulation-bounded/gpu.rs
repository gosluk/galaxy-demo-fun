use super::{
    matter::Matter,
    physics::{Particle, DT},
};
use std::sync::Arc;
use wgpu::BufferUsages as Usage;
use crate::simulation::CollisionStats;
#[cfg(test)]
use super::{geometry::{length, Vector}, physics::Snapshot, tree::{Source, Tree}};
#[cfg(test)]
use crate::simulation::{BLACK_HOLE, BURNING, HYDROGEN_CLOUD, NEUTRON};

const WORKGROUP: u32 = 64;
const LEAF: u32 = 16;
const BLOCK: u32 = 128;
const TILE: u32 = 128;
const COMPACT_BLOCK: u32 = 256;
pub(super) const SPARK_SLOTS: u32 = 24 * 12;
// Matches two color rings in render/effects.wgsl.
pub(super) const MERGER_SLOTS: u32 = 2 * 2 * 64;
pub(super) const LIGHT_SLOTS: u32 = SPARK_SLOTS + 16 * 32 + 4 * 128 + MERGER_SLOTS;
const COUNTER_BYTES: u64 = std::mem::size_of::<StepOutput>() as u64;
const SHADER: &str = concat!(
    include_str!("../render/effects.wgsl"), "\n",
    include_str!("body.wgsl"), "\n",
    include_str!("gravity.wgsl"), "\n",
    include_str!("state.wgsl"), "\n",
    include_str!("settling.wgsl"), "\n",
    include_str!("contacts.wgsl"), "\n",
    include_str!("lifecycle.wgsl"), "\n",
    include_str!("gas.wgsl"), "\n",
    include_str!("spatial.wgsl"), "\n",
    include_str!("mesh.wgsl"), "\n",
    include_str!("compact.wgsl"), "\n",
    include_str!("lights.wgsl"),
);

pub(super) struct GpuSimulation {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    layout: wgpu::BindGroupLayout,
    pipelines: std::collections::HashMap<&'static str, wgpu::ComputePipeline>,
    stride: u32,
    buffers: Option<Buffers>,
    count: u32,
    pub stats: CollisionStats,
    pub focus: Option<[f64; 4]>,
}

struct Buffers {
    capacity: u32,
    params: wgpu::Buffer,
    bodies: Arc<wgpu::Buffer>,
    #[cfg(test)]
    kicks: wgpu::Buffer,
    #[cfg(test)]
    output: wgpu::Buffer,
    counters: wgpu::Buffer,
    staging: wgpu::Buffer,
    scratch: Arc<wgpu::Buffer>,
    light_base: u32,
    bind: wgpu::BindGroup,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    radius: f32,
    opening: f32,
    softening: f32,
    count: u32,
    nodes: [u32; 4],
    spatial: [u32; 4],
    stage: [u32; 4],
    matter: [f32; 4],
    rules: [f32; 4],
    profiles: [u32; 4],
}

// Match the storage layout of Counters, including the alignment before focus.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StepOutput {
    added: u32,
    magnetic_count: u32,
    dense_cells: u32,
    live_count: u32,
    invalid: u32,
    contact_count: u32,
    padding: [u32; 2],
    focus: [f32; 4],
    stats: CollisionStats,
    stats_padding: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct GpuBody {
    at: [f32; 4],
    velocity: [f32; 4],
    spin: [f32; 4],
    material: [f32; 4],
    state: GpuState,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuState {
    activity: f32,
    kind: f32,
    style: u32,
    auxiliary: u32,
}

impl From<Particle> for GpuBody {
    fn from(p: Particle) -> Self {
        let style = u32::from_le_bytes(std::array::from_fn(|i| {
            (p.appearance[i] * if i == 3 { 16.0 } else { 255.0 }).round() as u8
        }));
        Self {
            at: p.source.at.map(|x| x as f32),
            velocity: p.velocity.map(|x| x as f32),
            spin: p.spin.map(|x| x as f32),
            material: [p.source.mass, p.radius, p.base_radius, p.hydrogen].map(|x| x as f32),
            state: GpuState { activity: p.activity as f32, kind: p.kind as f32, style, auxiliary: p.burst_pending },
        }
    }
}

#[cfg(test)]
impl GpuBody {
    fn particle(self) -> Particle {
        let [mass, radius, base_radius, hydrogen] = self.material.map(f64::from);
        let rgba = self.state.style.to_le_bytes();
        Particle {
            source: Source { at: self.at.map(f64::from), mass },
            velocity: self.velocity.map(f64::from),
            spin: self.spin.map(f64::from),
            radius, base_radius, hydrogen,
            kind: self.state.kind as u32,
            activity: f64::from(self.state.activity),
            appearance: std::array::from_fn(|i| f32::from(rgba[i]) / if i == 3 { 16.0 } else { 255.0 }),
            burst_pending: if self.state.kind as u32 == BLACK_HOLE { self.state.auxiliary } else { 0 },
        }
    }
}


impl GpuSimulation {
    #[cfg(test)]
    pub async fn new() -> Result<Option<Self>, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::util::backend_bits_from_env().unwrap_or(wgpu::Backends::PRIMARY),
            ..Default::default()
        });
        let Some(adapter) = wgpu::util::initialize_adapter_from_env_or_default(&instance, None).await else {
            return Ok(None);
        };
        let available = adapter.limits();
        if available.max_storage_buffers_per_shader_stage < 8 {
            return Ok(None);
        }
        let info = adapter.get_info();
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: available.max_storage_buffer_binding_size,
            max_buffer_size: available.max_buffer_size,
            max_storage_buffers_per_shader_stage: 8,
            ..wgpu::Limits::downlevel_defaults()
        };
        let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Closed universe compute"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
        }, None).await.map_err(|error| error.to_string())?;
        eprintln!("Closed universe compute adapter: {} ({:?}, {:?})", info.name, info.backend, info.device_type);
        Self::on_device(Arc::new(device), Arc::new(queue)).await.map(Some)
    }

    pub async fn on_device(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Result<Self, String> {
        let stride = (std::mem::size_of::<Params>() as u32).next_multiple_of(device.limits().min_uniform_buffer_offset_alignment);
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Closed universe physics"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let bindings: Vec<_> = (0..9).map(|binding| {
            let ty = if binding == 0 { wgpu::BufferBindingType::Uniform }
                else { wgpu::BufferBindingType::Storage { read_only: false } };
            wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: binding == 0,
                    min_binding_size: (binding == 0).then(|| std::num::NonZeroU64::new(std::mem::size_of::<Params>() as u64).unwrap()),
                },
                count: None,
            }
        }).collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Closed universe physics layout"), entries: &bindings,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Closed universe compute layout"), bind_group_layouts: &[&layout], push_constant_ranges: &[],
        });
        let entries = [
            "seed_bounds", "scene_bounds", "morton_keys", "radix_count", "radix_prefix",
            "radix_offsets", "radix_scatter", "write_leaves", "join_nodes",
            "clear_mesh", "bin_mesh", "gather_mesh", "index_corners", "sample_gravity", "kick",
            "sample_gas", "apply_gas", "leaf_sweeps", "join_sweeps", "choose", "drift_paths", "resolve", "evolve",
            "count_live", "compact_prefix", "compact_offsets", "write_live",
        ];
        let pipelines = entries.into_iter().chain(cfg!(test).then_some("force_probe")).map(|entry| {
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry), layout: Some(&pipeline_layout), module: &shader, entry_point: entry,
            });
            (entry, pipeline)
        }).collect();
        if let Some(error) = device.pop_error_scope().await {
            return Err(error.to_string());
        }
        Ok(Self {
            device, queue, layout, pipelines, stride, buffers: None, count: 0,
            stats: CollisionStats::default(), focus: None,
        })
    }

    pub fn bodies(&self) -> Arc<wgpu::Buffer> {
        self.buffers.as_ref().unwrap().bodies.clone()
    }

    pub fn lights(&self) -> (Arc<wgpu::Buffer>, u32) {
        let buffers = self.buffers.as_ref().unwrap();
        (buffers.scratch.clone(), buffers.light_base)
    }

    pub fn count(&self) -> u32 {
        self.count
    }

    pub fn seed(&mut self, particles: &[Particle], matter: &Matter) -> Option<()> {
        let body_size = std::mem::size_of::<GpuBody>() as u64;
        let limits = self.device.limits();
        let max_bytes = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let max_bodies = (max_bytes / body_size) as usize;
        let capacity = matter.capacity.min(max_bodies).max(1);
        if particles.len() > capacity { return None; }
        if self.buffers.as_ref().is_none_or(|b| b.capacity != capacity as u32) {
            self.buffers = Some(self.allocate(capacity as u32)?);
        }
        if !particles.is_empty() {
            let input: Vec<_> = particles.iter().copied().map(GpuBody::from).collect();
            self.queue.write_buffer(&self.buffers.as_ref()?.bodies, 0, bytemuck::cast_slice(&input));
        }
        self.count = particles.len() as u32;
        Some(())
    }

    fn settings(&self, buffers: &Buffers, radius: f64, opening: f64, matter: &Matter, step: u64, mesh: bool, snapshot: bool) -> Params {
        let count = self.count;
        let leaves = count.div_ceil(LEAF).next_power_of_two();
        let blocks = count.div_ceil(BLOCK);
        let tiles = blocks.div_ceil(TILE);
        let mesh_slots = if mesh && count >= 4096 { mesh_slots(count) } else { 0 };
        let params = Params {
            radius: radius as f32, opening: opening as f32, softening: crate::simulation::SOFTENING,
            count,
            nodes: [2 * leaves, buffers.light_base, buffers.capacity, step as u32],
            spatial: [leaves, blocks, tiles, mesh_slots],
            stage: [0; 4],
            matter: [matter.reference_mass, matter.reference_radius, matter.capture_per_mass, matter.stellar_mass_limit * matter.reference_mass].map(|v| v as f32),
            rules: [matter.lifetime as f32, matter.magnetic as f32, DT as f32, if matter.thermal_settling { 1.0 } else { 0.0 }],
            profiles: [matter.jet_profile, u32::from(matter.merger_first), u32::from(matter.gas_settling), u32::from(snapshot)],
        };
        let last = uniform_last(leaves);
        let mut uniforms = vec![0; (self.stride * (last + 1)) as usize];
        for i in 0..=last {
            let mut record = params;
            record.stage = [i, 1 << i, 0, 0];
            let start = (self.stride * i) as usize;
            uniforms[start..start + std::mem::size_of::<Params>()].copy_from_slice(bytemuck::bytes_of(&record));
        }
        self.queue.write_buffer(&buffers.params, 0, &uniforms);
        params
    }

    #[cfg(test)]
    pub fn advance(&mut self, radius: f64, opening: f64, matter: &Matter, step: u64, snapshot: bool) -> Option<Option<Snapshot>> {
        let particles = self.advance_with(radius, opening, matter, step, snapshot, snapshot, |read, live| {
            let bodies = bytemuck::cast_slice::<u8, GpuBody>(read);
            bodies[..live].iter().copied().map(GpuBody::particle).collect()
        })?;
        Some(snapshot.then(|| Snapshot { particles, target: self.focus }))
    }

    pub fn step_for_display(&mut self, radius: f64, opening: f64, matter: &Matter, step: u64, telemetry: bool) -> Option<()> {
        self.advance_with(radius, opening, matter, step, false, telemetry, |_, _| ())
    }

    fn advance_with<T: Default>(
        &mut self, radius: f64, opening: f64, matter: &Matter, step: u64, snapshot: bool, telemetry: bool,
        decode: impl FnOnce(&[u8], usize) -> T,
    ) -> Option<T> {
        if self.count == 0 { return Some(T::default()); }
        let buffers = self.buffers.as_ref()?;
        let params = self.settings(buffers, radius, opening, matter, step, true, telemetry);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&buffers.counters, 0, None);
        self.build_tree(&mut encoder, buffers, &params);
        let count = params.count;
        let leaves = params.spatial[0];
        let mesh = params.spatial[3];
        let body_groups = count.div_ceil(WORKGROUP);
        if mesh > 0 {
            self.dispatch(&mut encoder, buffers, "clear_mesh", mesh.div_ceil(WORKGROUP), 0);
            self.dispatch(&mut encoder, buffers, "bin_mesh", body_groups, 0);
            self.dispatch(&mut encoder, buffers, "gather_mesh", mesh.div_ceil(WORKGROUP), 0);
            let corner_groups = (count / 4).div_ceil(WORKGROUP);
            self.dispatch(&mut encoder, buffers, "index_corners", corner_groups, 0);
            self.dispatch(&mut encoder, buffers, "sample_gravity", corner_groups, 0);
        }
        self.dispatch(&mut encoder, buffers, "kick", body_groups, 0);
        if matter.gas_settling {
            for entry in ["sample_gas", "apply_gas"] {
                self.dispatch(&mut encoder, buffers, entry, body_groups, 0);
            }
        }
        self.dispatch(&mut encoder, buffers, "leaf_sweeps", leaves.div_ceil(WORKGROUP), 0);
        self.reduce_tree(&mut encoder, buffers, "join_sweeps", leaves);
        for entry in ["choose", "drift_paths"] {
            self.dispatch(&mut encoder, buffers, entry, body_groups, 0);
        }
        // Mutually chosen contacts are disjoint pairs of resident bodies.
        if count >= 2 {
            self.dispatch(&mut encoder, buffers, "resolve", (count / 2).div_ceil(WORKGROUP), 0);
        }
        self.dispatch(&mut encoder, buffers, "evolve", body_groups, 0);

        self.compact(&mut encoder, buffers);

        encoder.copy_buffer_to_buffer(&buffers.counters, 0, &buffers.staging, 0, COUNTER_BYTES);
        let bytes = if snapshot {
            let bytes = u64::from(buffers.capacity) * std::mem::size_of::<GpuBody>() as u64;
            encoder.copy_buffer_to_buffer(&buffers.bodies, 0, &buffers.staging, COUNTER_BYTES, bytes);
            COUNTER_BYTES + bytes
        } else {
            COUNTER_BYTES
        };
        let (status, decoded) = self.readback(encoder, buffers, bytes, |read| {
            let counters = bytemuck::from_bytes::<StepOutput>(&read[..COUNTER_BYTES as usize]);
            let live = counters.live_count;
            if counters.invalid != 0 || live > buffers.capacity { return None; }
            let decoded = if snapshot { decode(&read[COUNTER_BYTES as usize..], live as usize) }
                else { T::default() };
            Some((*counters, decoded))
        }).flatten()?;
        self.count = status.live_count;
        if telemetry {
            let total = self.stats.resolved;
            self.stats = status.stats;
            self.stats.resolved = total.wrapping_add(status.stats.resolved);
            let focus = status.focus.map(f64::from);
            self.focus = (focus != [0.0; 4]).then_some(focus);
        } else {
            self.stats.resolved = self.stats.resolved.wrapping_add(status.stats.resolved);
        }
        Some(decoded)
    }

    fn compact(&self, encoder: &mut wgpu::CommandEncoder, buffers: &Buffers) {
        let groups = buffers.capacity.div_ceil(COMPACT_BLOCK);
        self.dispatch(encoder, buffers, "count_live", groups, 0);
        self.dispatch(encoder, buffers, "compact_prefix", groups.div_ceil(TILE * WORKGROUP), 0);
        self.dispatch(encoder, buffers, "compact_offsets", 1, 0);
        self.dispatch(encoder, buffers, "write_live", groups, 0);
    }

    fn build_tree(&self, encoder: &mut wgpu::CommandEncoder, buffers: &Buffers, params: &Params) {
        let [leaves, blocks, tiles, _] = params.spatial;
        let leaf_groups = leaves.div_ceil(WORKGROUP);
        self.dispatch(encoder, buffers, "seed_bounds", leaf_groups, 0);
        if leaves > 1 {
            self.dispatch(encoder, buffers, "scene_bounds", 1, 0);
            self.dispatch(encoder, buffers, "morton_keys", params.count.div_ceil(WORKGROUP), 0);
            for digit in 0..8 {
                self.dispatch(encoder, buffers, "radix_count", blocks, digit);
                self.dispatch(encoder, buffers, "radix_prefix", (16 * tiles).div_ceil(WORKGROUP), digit);
                self.dispatch(encoder, buffers, "radix_offsets", 1, digit);
                self.dispatch(encoder, buffers, "radix_scatter", blocks, digit);
            }
        }
        self.dispatch(encoder, buffers, "write_leaves", leaf_groups, 0);
        self.reduce_tree(encoder, buffers, "join_nodes", leaves);
    }

    fn reduce_tree(&self, encoder: &mut wgpu::CommandEncoder, buffers: &Buffers, entry: &str, leaves: u32) {
        for level in (0..leaves.ilog2()).rev() {
            self.dispatch(encoder, buffers, entry, (1_u32 << level).div_ceil(WORKGROUP), level);
        }
    }

    fn dispatch(&self, encoder: &mut wgpu::CommandEncoder, buffers: &Buffers, entry: &str, groups: u32, uniform: u32) {
        let x = groups.min(self.device.limits().max_compute_workgroups_per_dimension);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipelines[entry]);
        pass.set_bind_group(0, &buffers.bind, &[uniform * self.stride]);
        pass.dispatch_workgroups(x, groups.div_ceil(x), 1);
    }

    fn readback<T>(&self, encoder: wgpu::CommandEncoder, buffers: &Buffers, bytes: u64, interpret: impl FnOnce(&[u8]) -> T) -> Option<T> {
        self.queue.submit([encoder.finish()]);
        let slice = buffers.staging.slice(..bytes);
        let (waiting, mapped) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| { let _ = waiting.send(result); });
        self.device.poll(wgpu::Maintain::Wait);
        mapped.recv().ok()?.ok()?;
        let range = slice.get_mapped_range();
        let result = interpret(&range);
        drop(range);
        buffers.staging.unmap();
        Some(result)
    }

    fn allocate(&self, capacity: u32) -> Option<Buffers> {
        let leaves = capacity.div_ceil(LEAF).next_power_of_two();
        let body_bytes = u64::from(capacity) * std::mem::size_of::<GpuBody>() as u64;
        let node_bytes = u64::from(2 * leaves) * 80;
        let blocks = capacity.div_ceil(BLOCK);
        let compact_blocks = capacity.div_ceil(COMPACT_BLOCK);
        let scratch_slots = (capacity + 16 * (blocks + blocks.div_ceil(TILE)))
            .max(4 * mesh_slots(capacity))
            .max(capacity + compact_blocks.div_ceil(TILE) + 5 * compact_blocks);
        let storage = [body_bytes, node_bytes, u64::from(3 * capacity + capacity / 32) * 4,
            u64::from(capacity) * 16, u64::from(capacity) * 20, body_bytes, COUNTER_BYTES, u64::from(scratch_slots + 5 * LIGHT_SLOTS) * 4];
        let limits = self.device.limits();
        if storage.into_iter().any(|bytes| bytes > u64::from(limits.max_storage_buffer_binding_size) || bytes > limits.max_buffer_size)
            || (cfg!(test) && body_bytes + COUNTER_BYTES > limits.max_buffer_size) {
            return None;
        }
        let create = |label, size, usage| self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label), size, usage, mapped_at_creation: false,
        });
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let params = create("Spherical parameters", u64::from(self.stride * (uniform_last(leaves) + 1)), Usage::COPY_DST | Usage::UNIFORM);
        let bodies = Arc::new(create("Spherical resident bodies", storage[0], Usage::COPY_DST | Usage::COPY_SRC | Usage::STORAGE));
        let nodes = create("Spherical hierarchy", storage[1], Usage::STORAGE);
        let order = create("Spherical slot indices", storage[2], Usage::STORAGE);
        let kicks = create("Spherical kicks", storage[3], Usage::COPY_SRC | Usage::STORAGE);
        let choices = create("Spherical contact choices", storage[4], Usage::STORAGE);
        let output_usage = if cfg!(test) { Usage::STORAGE | Usage::COPY_DST } else { Usage::STORAGE };
        let output = create("Spherical step outputs", storage[5], output_usage);
        let counters = create("Spherical counters", storage[6], Usage::COPY_SRC | Usage::COPY_DST | Usage::STORAGE);
        let scratch_usage = if cfg!(test) { Usage::STORAGE | Usage::COPY_SRC } else { Usage::STORAGE };
        let scratch = Arc::new(create("Spherical spatial scratch and transient lights", storage[7], scratch_usage));
        let staging_size = if cfg!(test) { body_bytes + COUNTER_BYTES } else { COUNTER_BYTES };
        let staging = create("Spherical readback", staging_size, Usage::COPY_DST | Usage::MAP_READ);
        let entries = [&params, bodies.as_ref(), &nodes, &order, &kicks, &choices, &output, &counters, scratch.as_ref()].into_iter().enumerate()
            .map(|(i, buffer)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: if i == 0 {
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer, offset: 0, size: std::num::NonZeroU64::new(std::mem::size_of::<Params>() as u64),
                    })
                } else { buffer.as_entire_binding() },
            }).collect::<Vec<_>>();
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Spherical compute bindings"), layout: &self.layout, entries: &entries,
        });
        if pollster::block_on(self.device.pop_error_scope()).is_some() { return None; }
        Some(Buffers { capacity, params, bodies, #[cfg(test)] kicks, #[cfg(test)] output, counters, staging, scratch, light_base: scratch_slots, bind })
    }

    #[cfg(test)]
    fn step(&mut self, particles: &[Particle], radius: f64, opening: f64, matter: &Matter, step: u64) -> Option<Vec<Particle>> {
        self.seed(particles, matter)?;
        self.advance(radius, opening, matter, step, true).flatten().map(|snapshot| snapshot.particles)
    }

    #[cfg(test)]
    fn accelerations(&mut self, particles: &[Particle], radius: f64, opening: f64, matter: &Matter) -> Option<Vec<Vector>> {
        self.seed(particles, matter)?;
        let buffers = self.buffers.as_ref()?;
        let params = self.settings(buffers, radius, opening, matter, 0, false, false);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&buffers.counters, 0, None);
        self.build_tree(&mut encoder, buffers, &params);
        self.dispatch(&mut encoder, buffers, "force_probe", params.count.div_ceil(WORKGROUP), 0);
        let bytes = u64::from(params.count) * 16;
        encoder.copy_buffer_to_buffer(&buffers.kicks, 0, &buffers.staging, 0, bytes);
        self.readback(encoder, buffers, bytes, |read| {
            bytemuck::cast_slice::<u8, [f32; 4]>(read).iter().map(|v| v.map(f64::from)).collect()
        })
    }
}

fn mesh_slots(count: u32) -> u32 {
    (count / 4).max(256).next_power_of_two()
}

fn uniform_last(leaves: u32) -> u32 {
    leaves.ilog2().max(7)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation_bounded::geometry::{add, dot, scale, seed, ORIGIN};

    fn body(source: Source, velocity: Vector, kind: u32, radius: f64) -> Particle {
        Particle {
            source, velocity, kind, radius, base_radius: radius, appearance: [1.0; 4],
            spin: [0.0; 4], hydrogen: 0.72, activity: 0.0, burst_pending: 0,
        }
    }

    fn sources(particles: &[Particle]) -> Vec<Source> {
        particles.iter().map(|p| p.source).collect()
    }

    fn matter(count: usize) -> Matter {
        Matter::new(1.0, 0.001, 0.001, 2880.0, 1.0, count)
    }

    fn light_records(gpu: &GpuSimulation, stamp: u32) -> Vec<(usize, [u32; 4])> {
        let buffers = gpu.buffers.as_ref().unwrap();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let bytes = u64::from(5 * LIGHT_SLOTS) * 4;
        encoder.copy_buffer_to_buffer(&buffers.scratch, u64::from(buffers.light_base) * 4, &buffers.staging, 0, bytes);
        gpu.readback(encoder, buffers, bytes, |read| {
            let words: &[u32] = bytemuck::cast_slice(read);
            words.chunks_exact(5).enumerate().filter(|(_, record)| record[0] == stamp)
                .map(|(index, record)| (index, record[1..].try_into().unwrap())).collect()
        }).unwrap()
    }

    #[test]
    fn compute_matches_cpu_forces_near_and_far() {
        let Some(mut gpu) = pollster::block_on(GpuSimulation::new()).unwrap() else { return };
        for radius in [1.0, 31.0, 100_000.0] {
            let particles: Vec<_> = (0..300).map(|i| {
                let t = i as f64 * 0.137;
                let at = seed([3.0 * t.cos(), t.sin(), 0.2 * (t * 7.0).sin()], [0.0; 3], radius).0;
                body(Source { at, mass: 1.0 / 300.0 }, [0.0; 4], BURNING, 0.0)
            }).collect();
            let sources = sources(&particles);
            let tree = Tree::new(&sources);
            let forces = gpu.accelerations(&particles, radius, 0.0, &matter(300)).unwrap();
            let approximate = gpu.accelerations(&particles, radius, 0.55, &matter(300)).unwrap();
            let mut error = 0.0;
            let mut force = 0.0;
            for (i, (exact, approximate)) in forces.into_iter().zip(approximate).enumerate() {
                let reference = tree.acceleration(i, &sources, radius, 0.0);
                assert!(length(add(reference, scale(exact, -1.0))) < 0.0003, "body {i} at radius {radius}");
                error += length(add(reference, scale(approximate, -1.0))).powi(2);
                force += length(reference).powi(2);
            }
            assert!(error < 0.06_f64.powi(2) * force, "relative RMS error at radius {radius}: {}", (error / force).sqrt());
        }
    }

    #[test]
    fn compute_transports_free_motion_and_resolves_compact_contacts() {
        let Some(mut gpu) = pollster::block_on(GpuSimulation::new()).unwrap() else { return };
        let radius = 0.8;
        let mut start = body(Source { at: ORIGIN, mass: 1.0 }, [0.5, 0.0, 0.0, 0.0], BURNING, 0.0);
        start.spin = [0.0, 0.01, 0.0, 0.0];
        let rules = matter(1);
        gpu.seed(&[start], &rules).unwrap();
        for step in 0..11 {
            assert!(gpu.advance(radius, 0.55, &rules, step, false).unwrap().is_none());
        }
        let snapshot = gpu.advance(radius, 0.55, &rules, 11, true).unwrap().unwrap();
        let bodies = snapshot.particles;
        assert!(length(add(snapshot.target.unwrap(), scale(bodies[0].source.at, -1.0))) < 1e-7);
        let expected = seed([0.5 * DT * 12.0, 0.0, 0.0], [0.5, 0.0, 0.0], radius);
        assert!(length(add(bodies[0].source.at, scale(expected.0, -1.0))) < 2e-6);
        assert!(dot(bodies[0].source.at, bodies[0].velocity).abs() < 1e-7);
        assert!(length(add(bodies[0].spin, scale(start.spin, -1.0))) < 1e-7);

        let pair: Vec<_> = [(3.12, 1.0), (-3.12, -1.0)].into_iter().map(|(x, v)| {
            let (at, velocity) = seed([x, 0.0, 0.0], [v, 0.0, 0.0], 1.0);
            body(Source { at, mass: 1.5 }, velocity, NEUTRON, 0.003)
        }).collect();
        let result = gpu.step(&pair, 1.0, 0.55, &matter(2), 5).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].kind, BLACK_HOLE);
        assert!((result[0].source.mass - 3.0).abs() < 1e-6);
        assert!(length(add(result[0].source.at, ORIGIN)) < 1e-5);
    }

    #[test]
    fn gpu_dipole_kick_preserves_speed_in_the_neutron_star_frame() {
        let Some(mut gpu) = pollster::block_on(GpuSimulation::new()).unwrap() else { return };
        let radius = 8.0;
        let mut source = body(Source { at: ORIGIN, mass: 0.0001 }, [0.0; 4], NEUTRON, 0.001);
        source.spin[1] = 0.0001;
        let (at, v) = seed([0.11, 0.0, 0.0], [0.25, 0.0, 0.0], radius);
        let mut light = body(Source { at, mass: 0.001 }, v, HYDROGEN_CLOUD, 1e-6);
        light.activity = 1.0;
        let bodies = [source, light];
        let mut on = matter(2);
        on.stellar_mass_limit = 0.001;
        let mut off = matter(2);
        off.magnetic = 0.0;
        off.stellar_mass_limit = on.stellar_mass_limit;
        let neutral = gpu.step(&bodies, radius, 0.55, &off, 0).unwrap();
        let charged = gpu.step(&bodies, radius, 0.55, &on, 0).unwrap();
        assert!(charged[1].velocity[2].abs() > 1e-3);
        assert!(neutral[1].velocity[2].abs() < 1e-8);
        assert!((length(charged[1].velocity) - length(neutral[1].velocity)).abs() < 5e-7);
    }

    #[test]
    fn swept_hierarchy_keeps_fast_contacts_between_leaves() {
        let Some(mut gpu) = pollster::block_on(GpuSimulation::new()).unwrap() else { return };
        let rules = matter(64);
        for radius in [0.3, 100_000.0] {
            let mut particles: Vec<_> = (0..62).map(|i| {
                let at = seed([0.003 * (i as f64 - 30.5), 0.0, 0.0], [0.0; 3], radius).0;
                body(Source { at, mass: 1e-10 }, [0.0; 4], BURNING, 0.0)
            }).collect();
            for side in [-1.0, 1.0] {
                let (at, velocity) = seed([0.13 * side, 0.0, 0.0], [-5.0 * side, 0.0, 0.0], radius);
                particles.push(body(Source { at, mass: 1e-6 }, velocity, NEUTRON, 0.008));
            }
            let resolved_before = gpu.stats.resolved;
            let result = gpu.step(&particles, radius, 0.55, &rules, 0).unwrap();
            assert_eq!(result.len(), 63, "sphere radius {radius}");
            assert!((result[62].source.mass - 2e-6).abs() < 1e-12);
            assert_eq!(gpu.stats.resolved - resolved_before, 1);
        }
    }

    #[test]
    fn gpu_over_limit_impact_spreads_ejecta_and_preserves_parent_properties() {
        use crate::simulation_bounded::geometry::{cross, drift, length, separation, transport};

        let Some(mut gpu) = pollster::block_on(GpuSimulation::new()).unwrap() else { return };
        let radius = 10.0;
        let stars: Vec<_> = [-1.0, 1.0].into_iter().map(|side| {
            // An already touching, head-on pair centered on ORIGIN, spinning
            // about z and moving along y. The collision resolves at time zero.
            let (at, v) = seed([side * 0.05, 0.0, 0.0], [-side * 8.0, 3.5, 0.0], radius);
            let mut star = body(Source { at, mass: 1.0 }, v, BURNING, 0.06);
            star.spin = [0.0, 0.0, 0.06, 0.0];
            star.hydrogen = 0.45 + 0.20 * side;
            star.activity = if side < 0.0 { -1.8 } else { 0.0 };
            star.appearance = if side < 0.0 { [1.0, 0.0, 0.0, 2.0] } else { [0.0, 0.0, 1.0, 4.0] };
            star
        }).collect();
        let mut rules = matter(2);
        rules.stellar_mass_limit = 1.5;
        rules.merger_first = true;
        let forces = gpu.accelerations(&stars, radius, 0.55, &rules).unwrap();
        let velocities: Vec<_> = stars.iter().zip(forces)
            .map(|(star, force)| transport(star.source.at, ORIGIN, add(star.velocity, scale(force, DT))))
            .collect();
        let parent_momentum = add(velocities[0], velocities[1]);
        let bulk = scale(parent_momentum, 0.5);
        let mechanical_energy = |p: &Particle, velocity: Vector| {
            let inertia = 0.4 * p.source.mass * p.radius * p.radius;
            0.5 * (p.source.mass * dot(velocity, velocity) + dot(p.spin, p.spin) / inertia)
        };
        let incoming: f64 = stars.iter().zip(velocities).map(|(p, v)| mechanical_energy(p, v)).sum();
        let result = gpu.step(&stars, radius, 0.55, &rules, 6).unwrap();
        assert_eq!(result.len(), 2048);
        let mut momentum = [0.0; 4];
        let mut angular = [0.0; 4];
        let mut orbital = [0.0; 4];
        let mut mean_square_direction = [0.0; 3];
        let mut radius_range = [f64::INFINITY, 0.0_f64];
        let mut speed_range = [f64::INFINITY, 0.0_f64];
        let mut outgoing = 0.0;
        for fragment in &result {
            let mass = fragment.source.mass;
            assert_eq!(mass, 2.0 / 2048.0);
            assert_eq!(fragment.kind, BURNING);
            assert!((fragment.hydrogen - 0.45).abs() < 1e-6);
            assert!((fragment.activity + 1.4).abs() < DT / 9.0 + 1e-6);
            let [red, green, blue, brightness] = fragment.appearance;
            assert!((red - 0.5).abs() < 0.003 && green == 0.0 && (blue - 0.5).abs() < 0.003);
            assert_eq!(brightness, 3.0);
            let base = rules.reference_radius * mass.powf(0.8);
            assert!((fragment.base_radius / base - 1.0).abs() < 1e-5);
            assert!(fragment.radius > fragment.base_radius);
            assert!(dot(fragment.source.at, fragment.velocity).abs() < 1e-6);
            assert!(dot(fragment.source.at, fragment.spin).abs() < 1e-8);
            outgoing += mechanical_energy(fragment, fragment.velocity);

            let (at, velocity) = drift(fragment.source.at, fragment.velocity, -DT, radius);
            let velocity = transport(at, ORIGIN, velocity);
            let spin = transport(at, ORIGIN, transport(fragment.source.at, at, fragment.spin));
            let (direction, angle) = separation(ORIGIN, at);
            let ray = scale(direction, length(direction).recip());
            let distance = angle * radius;
            let relative = add(velocity, scale(bulk, -1.0));
            let radial_speed = dot(relative, ray);
            let turn = scale(cross(ORIGIN, scale(ray, distance), relative), mass);
            momentum = add(momentum, scale(velocity, mass));
            orbital = add(orbital, turn);
            angular = add(angular, add(spin, turn));
            for i in 0..3 {
                mean_square_direction[i] += ray[i] * ray[i] / result.len() as f64;
            }
            radius_range = [radius_range[0].min(distance), radius_range[1].max(distance)];
            speed_range = [speed_range[0].min(radial_speed), speed_range[1].max(radial_speed)];
        }
        let [x, y, z] = mean_square_direction;
        assert!(y > 1.4 * x && x > 1.4 * z, "{mean_square_direction:?}");
        assert!(x > 0.18 && z > 0.08, "{mean_square_direction:?}");
        assert!(radius_range[1] > 1.6 * radius_range[0]);
        assert!(speed_range[1] > 1.3 * speed_range[0]);
        assert!(orbital[2] > 0.03, "{orbital:?}");
        assert!(length(add(momentum, scale(parent_momentum, -1.0))) < 1e-5, "{momentum:?}");
        assert!(length(add(angular, [0.0, 0.0, -0.12, 0.0])) < 1e-5, "{angular:?}");
        assert!(outgoing <= incoming, "{incoming} -> {outgoing}");

        // With no pair of vacant slots, the two parent slots still carry the
        // entire spray budget. Fragments above the fusion threshold can burn.
        rules.capacity = 3;
        let limited = gpu.step(&stars, radius, 0.55, &rules, 6).unwrap();
        assert_eq!(limited.len(), 2);
        assert!(limited.iter().all(|p| p.source.mass == 1.0 && p.activity == 0.0));
        assert!(limited.iter().all(|p| (p.hydrogen - 0.45).abs() < 1e-5));

        rules.capacity = 9;
        rules.thermal_settling = true;
        gpu.seed(&stars, &rules).unwrap();
        let mut debris = [GpuBody::from(stars[0]), GpuBody::from(stars[1])];
        debris[1].state.activity = -1.4;
        // Half floats (normalized heat root, contact history): (0.25, 2), (0.5, 3).
        debris[0].state.auxiliary = 0x4000_3400;
        debris[1].state.auxiliary = 0x4200_3800;
        gpu.queue.write_buffer(&gpu.buffers.as_ref().unwrap().bodies, 0, bytemuck::cast_slice(&debris));
        let heated = gpu.advance_with(radius, 0.55, &rules, 6, true, true, |read, live| {
            bytemuck::cast_slice::<u8, GpuBody>(read)[..live].to_vec()
        }).unwrap();
        assert_eq!(heated.len(), 8);
        for fragment in &heated {
            assert_eq!(fragment.material[0], 0.25);
            assert!((fragment.state.activity + 1.6).abs() < DT as f32 / 9.0 + 1e-6);
            // sqrt(mean(0.25², 0.5²)), with one cooling step for the two parent slots.
            assert!((0x3610..=0x3660).contains(&fragment.state.auxiliary));
        }
    }

    #[test]
    fn gpu_breakup_does_not_create_mechanical_energy_in_an_isolated_pair() {
        use crate::simulation_bounded::geometry::{drift, length, pair_acceleration, separation};

        let Some(mut gpu) = pollster::block_on(GpuSimulation::new()).unwrap() else { return };
        let radius = 10.0;
        let initial_gap = 0.10;
        let mut rules = matter(2);
        rules.stellar_mass_limit = 1.5;
        rules.capacity = 2;
        for speed in [0.0, 8.0] {
            let stars: Vec<_> = [-1.0, 1.0].into_iter().map(|side| {
                let (at, velocity) = seed([0.5 * initial_gap * side, 0.0, 0.0], [-speed * side, 0.0, 0.0], radius);
                body(Source { at, mass: 1.0 }, velocity, BURNING, 0.06)
            }).collect();
            let forces = gpu.accelerations(&stars, radius, 0.55, &rules).unwrap();
            let incoming: f64 = stars.iter().zip(forces).map(|(star, force)| {
                let kicked = add(star.velocity, scale(force, DT));
                0.5 * dot(kicked, kicked)
            }).sum();
            let result = gpu.step(&stars, radius, 0.55, &rules, 6).unwrap();
            assert_eq!(result.len(), 2);
            assert!(result.iter().all(|p| p.source.mass == 1.0 && length(p.spin) < 1e-7));
            let a = drift(result[0].source.at, result[0].velocity, -DT, radius).0;
            let b = drift(result[1].source.at, result[1].velocity, -DT, radius).0;
            let launch_gap = radius * separation(a, b).1;
            let outgoing: f64 = result.iter().map(|p| 0.5 * dot(p.velocity, p.velocity)).sum();
            // Integrate the implemented force with a fine midpoint rule to
            // measure potential work independently of the shader's bound.
            let dx = (launch_gap - initial_gap) / 4096.0;
            let work: f64 = (0..4096).map(|i| {
                let gap = initial_gap + (f64::from(i) + 0.5) * dx;
                let other = seed([gap, 0.0, 0.0], [0.0; 3], radius).0;
                length(pair_acceleration(ORIGIN, other, 1.0, radius)) * dx
            }).sum();
            assert!(outgoing + work <= incoming + 1e-5, "{speed}: {incoming} -> {}", outgoing + work);
            if speed == 0.0 {
                assert!((launch_gap - initial_gap).abs() < 1e-6);
                assert!((outgoing + work - incoming).abs() < 1e-6);
                assert!(result[0].velocity[0] < 0.0 && result[1].velocity[0] > 0.0);
            } else {
                assert!(launch_gap > 2.0 * initial_gap);
            }
        }
    }

    #[test]
    fn dense_gpu_mesh_preserves_tangent_motion() {
        let Some(mut gpu) = pollster::block_on(GpuSimulation::new()).unwrap() else { return };
        let radius = 10.0;
        let particles: Vec<_> = (0..4096).map(|i| {
            let x = 0.08 + (i % 11) as f64 * 0.009;
            let (at, velocity) = seed([x, 0.03 + (i / 11) as f64 * 1e-5, 0.02], [0.0; 3], radius);
            // Radius is nonzero to use the mesh, but collisions are outside
            // the test because this checks only the kick pass against its reference.
            body(Source { at, mass: 1e-5 }, velocity, BURNING, 1e-9)
        }).chain([body(Source { at: seed([0.34, 0.03, 0.02], [0.0; 3], radius).0, mass: 0.2 },
            [0.0; 4], BURNING, 0.0)]).collect();
        let mut direct = particles.clone();
        direct.iter_mut().for_each(|p| p.radius = 0.0);
        let mesh = gpu.step(&particles, radius, 0.55, &matter(4096), 1).unwrap();
        let exact = gpu.step(&direct, radius, 0.55, &matter(4096), 1).unwrap();
        for (&p, &reference) in mesh.iter().zip(&exact).step_by(37) {
            assert!(dot(p.source.at, p.velocity).abs() < 1e-7);
            assert!(length(add(p.velocity, scale(reference.velocity, -1.0))) < 0.2 * length(reference.velocity) + 2e-6);
        }
    }

    #[test]
    fn gpu_gas_settling_damps_closing_speed() {
        let Some(mut gpu) = pollster::block_on(GpuSimulation::new()).unwrap() else { return };
        let radius = 8.0;
        let particles: Vec<_> = [
            ([-0.017, 0.0, 0.0], [0.1, 0.0, 0.0]),
            ([0.017, 0.0, 0.0], [-0.1, 0.0, 0.0]),
            ([0.0, 0.025, 0.0], [0.0, 0.0, 0.0]),
        ].into_iter().map(|(xyz, vel)| {
            let (at, velocity) = seed(xyz, vel, radius);
            body(Source { at, mass: 0.0003 }, velocity, HYDROGEN_CLOUD, 0.001)
        }).collect();
        let mut rules = matter(3);
        let undamped = gpu.step(&particles, radius, 0.55, &rules, 0).unwrap();
        rules.gas_settling = true;
        let damped = gpu.step(&particles, radius, 0.55, &rules, 0).unwrap();
        assert_eq!(damped.len(), 3);
        assert!(damped[0].velocity[0] < 0.75 * undamped[0].velocity[0]);
        assert!((damped[0].velocity[0] + damped[1].velocity[0]).abs() < 1e-7);
    }

    const SETTLING_TEST_RADIUS: f64 = 8.0;
    const SETTLING_TEST_MASS: f64 = 0.01;
    const SETTLING_REFERENCE_RADIUS: f64 = 0.015;

    fn settling_gas(xyz: [f64; 3], motion: [f64; 3]) -> Particle {
        let (at, velocity) = seed(xyz, motion, SETTLING_TEST_RADIUS);
        body(Source { at, mass: SETTLING_TEST_MASS }, velocity, HYDROGEN_CLOUD,
            2.8 * SETTLING_REFERENCE_RADIUS * SETTLING_TEST_MASS.cbrt())
    }

    fn settling_rules(count: usize) -> Matter {
        let mut rules = matter(count);
        rules.reference_radius = SETTLING_REFERENCE_RADIUS;
        rules.thermal_settling = true;
        rules
    }

    fn settling_snapshot(gpu: &mut GpuSimulation, rules: &Matter, step: u64) -> Vec<GpuBody> {
        gpu.advance_with(SETTLING_TEST_RADIUS, 0.55, rules, step, true, true, |read, live| {
            bytemuck::cast_slice::<u8, GpuBody>(read)[..live].to_vec()
        }).unwrap()
    }

    #[test]
    fn gpu_thermal_contacts_heat_and_settle_a_crowded_core() {
        let Some(mut gpu) = pollster::block_on(GpuSimulation::new()).unwrap() else { return };
        let mut particles = vec![
            settling_gas([-0.0093, 0.0, 0.0], [0.83, 0.0, 0.0]),
            settling_gas([0.0093, 0.0, 0.0], [-0.83, 0.0, 0.0]),
            settling_gas([0.032, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ];
        for parcel in &mut particles {
            parcel.kind = BURNING;
            parcel.activity = -1.0;
        }
        // A smooth central potential keeps rebounding parcels in the core.
        particles.push(body(Source { at: ORIGIN, mass: 1.2 }, [0.0; 4], BURNING, 0.0));
        let rules = settling_rules(particles.len());
        gpu.seed(&particles, &rules).unwrap();
        let first = settling_snapshot(&mut gpu, &rules, 0);
        assert_eq!(first.len(), 4);
        for parcel in &first[..2] {
            assert_ne!(parcel.state.auxiliary & 0xffff, 0, "impact generated heat");
            assert_ne!(parcel.state.auxiliary >> 16, 0, "impact recorded crowding");
            assert!(length(parcel.particle().spin) < 1e-12, "head-on impacts generate heat without torque");
            assert!(parcel.velocity[0].abs() < 0.5, "rebound was damped");
        }
        let mut settled = false;
        let mut saw_repeated_contacts = false;
        for step in 1..150 {
            let parcels = settling_snapshot(&mut gpu, &rules, step);
            saw_repeated_contacts |= parcels.iter().any(|body| body.state.auxiliary >> 16 > 0x3e00);
            let has_clump = parcels.iter().any(|body| body.state.activity < 0.0 && body.material[0] > 0.015);
            let mass: f64 = parcels.iter().map(|body| f64::from(body.material[0])).sum();
            assert!((mass - 1.23).abs() < 1e-7);
            if has_clump {
                settled = true;
                break;
            }
        }
        assert!(saw_repeated_contacts, "core accumulated multiple contacts before settling");
        assert!(settled, "the bound core produces a heavier debris parcel");
    }

    #[test]
    fn gpu_thermal_capture_checks_binding_heat_crowding_and_spin() {
        use crate::simulation_bounded::geometry::{cross, transport};

        let Some(mut gpu) = pollster::block_on(GpuSimulation::new()).unwrap() else { return };
        let particles = [
            settling_gas([-0.0107, 0.0, 0.0], [0.025, -0.004, 0.0]),
            settling_gas([0.0107, 0.0, 0.0], [-0.025, 0.004, 0.0]),
            settling_gas([0.0, 0.022, 0.0], [0.0; 3]),
        ];
        let mut rules = settling_rules(particles.len());
        for (history_and_heat, nearby, high_speed, high_spin, expected) in [
            (0x4000_0000, true, false, false, 2),
            (0, true, false, false, 3),
            (0x4000_3000, true, false, false, 3),
            (0x4000_0000, false, false, false, 2),
            (0x4000_0000, true, true, false, 3),
            (0x4000_0000, true, false, true, 3),
        ] {
            let count = if nearby { 3 } else { 2 };
            let mut input = particles;
            if high_speed {
                input[0].velocity = scale(input[0].velocity, 60.0);
                input[1].velocity = scale(input[1].velocity, 60.0);
                for parcel in &mut input[..2] {
                    parcel.kind = BURNING;
                    parcel.activity = -1.0;
                }
            }
            if high_spin {
                input[0].spin[2] = 0.001;
                input[1].spin[2] = 0.001;
            }
            gpu.seed(&input[..count], &rules).unwrap();
            let mut resident: Vec<_> = input[..count].iter().copied().map(GpuBody::from).collect();
            resident[0].state.auxiliary = history_and_heat;
            gpu.queue.write_buffer(&gpu.bodies(), 0, bytemuck::cast_slice(&resident));
            let output = settling_snapshot(&mut gpu, &rules, 0);
            assert_eq!(output.len(), expected, "heat/history {history_and_heat:#x}, nearby {nearby}, high speed {high_speed}, high spin {high_spin}");
            if count == 3 && expected == 2 {
                let remnant = output[0].particle();
                assert!((remnant.source.mass - 0.02).abs() < 1e-8);
                let frame = |p: Particle| transport(p.source.at, ORIGIN, p.velocity);
                let relative = add(frame(input[1]), scale(frame(input[0]), -1.0));
                let angular = scale(cross(ORIGIN, [1.0, 0.0, 0.0, 0.0], relative), 0.005 * 0.0214);
                let spin = transport(remnant.source.at, ORIGIN, remnant.spin);
                assert!(length(add(spin, scale(angular, -1.0))) < 1e-8);
            }
            if high_speed {
                assert!(output[0].velocity[0] < -1.0 && output[1].velocity[0] > 1.0);
            }
        }
        rules.thermal_settling = false;
        assert_eq!(gpu.step(&particles, SETTLING_TEST_RADIUS, 0.55, &rules, 0).unwrap().len(), 3);
    }

    #[test]
    fn gpu_jet_emission_recoils_and_keeps_mass_and_tangent_velocity() {
        use crate::simulation_bounded::geometry::transport;

        let Some(mut gpu) = pollster::block_on(GpuSimulation::new()).unwrap() else { return };
        let mut hole = body(Source { at: ORIGIN, mass: 25.0 }, [0.0; 4], BLACK_HOLE, 0.025);
        hole.base_radius = 25.0 * 4.24e-6 * 0.001;
        hole.spin[1] = 0.01;
        hole.activity = 0.8;
        let result = gpu.step(&[hole], 10.0, 0.55, &matter(1), 0).unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].kind, BLACK_HOLE);
        assert_eq!(result[1].kind, BURNING);
        assert!(result[1].activity < -1.0 && result[1].hydrogen == 1.0);
        assert!((result[0].source.mass + result[1].source.mass - 25.0).abs() < 1e-6);
        let momentum = result.iter().fold([0.0; 4], |sum, p| {
            add(sum, scale(transport(p.source.at, ORIGIN, p.velocity), p.source.mass))
        });
        assert!(length(momentum) < 2e-5);
        assert!((result[1].velocity[1] / length(result[1].velocity)).abs() > 0.93);
    }

    #[test]
    fn gpu_pending_hole_releases_the_full_horizon_burst() {
        let Some(mut gpu) = pollster::block_on(GpuSimulation::new()).unwrap() else { return };
        let mut hole = body(Source { at: ORIGIN, mass: 5.0 }, [0.0; 4], BLACK_HOLE, 0.001);
        hole.burst_pending = 2;
        hole.spin[1] = 1e-4;
        let result = gpu.step(&[hole], 10.0, 0.55, &matter(1), 3).unwrap();
        assert_eq!(result.len(), 4096);
        assert!(result.iter().all(|p| p.kind == BURNING && p.activity < -1.0));
        assert!((result.iter().map(|p| p.source.mass).sum::<f64>() - 5.0).abs() < 1e-6);
    }

    #[test]
    fn gpu_compaction_keeps_slot_order_across_prefix_tiles() {
        use bytemuck::Zeroable;

        let Some(mut gpu) = pollster::block_on(GpuSimulation::new()).unwrap() else { return };
        let count = COMPACT_BLOCK * TILE + COMPACT_BLOCK + 9;
        let input = body(Source { at: ORIGIN, mass: 1.0 }, [0.0; 4], BURNING, 0.0);
        let rules = matter(count as usize);
        gpu.seed(&vec![input; count as usize], &rules).unwrap();
        let buffers = gpu.buffers.as_ref().unwrap();
        gpu.settings(buffers, 1.0, 0.55, &rules, 0, false, true);
        let mut with_holes = vec![GpuBody::from(input); count as usize];
        let mut expected = Vec::new();
        for (i, body) in with_holes.iter_mut().enumerate() {
            if i / COMPACT_BLOCK as usize % 2 == 0 && i % 7 < 2 {
                *body = GpuBody::zeroed();
            } else {
                body.state.style = i as u32;
                expected.push(i as u32);
            }
        }
        gpu.queue.write_buffer(&buffers.output, 0, bytemuck::cast_slice(&with_holes));
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&buffers.counters, 0, None);
        gpu.compact(&mut encoder, buffers);
        let bytes = u64::from(count) * std::mem::size_of::<GpuBody>() as u64;
        encoder.copy_buffer_to_buffer(&buffers.counters, 0, &buffers.staging, 0, COUNTER_BYTES);
        encoder.copy_buffer_to_buffer(&buffers.bodies, 0, &buffers.staging, COUNTER_BYTES, bytes);
        gpu.readback(encoder, buffers, COUNTER_BYTES + bytes, |read| {
            let counters = bytemuck::from_bytes::<StepOutput>(&read[..COUNTER_BYTES as usize]);
            assert_eq!(counters.invalid, 0);
            assert_eq!(counters.live_count as usize, expected.len());
            assert_eq!(counters.focus, ORIGIN.map(|x| x as f32));
            let bodies: &[GpuBody] = bytemuck::cast_slice(&read[COUNTER_BYTES as usize..]);
            assert!(bodies.iter().zip(expected).all(|(body, slot)| body.state.style == slot));
        }).unwrap();
    }

    #[test]
    fn compute_supernova_emits_mass_conserving_ejecta() {
        let Some(mut gpu) = pollster::block_on(GpuSimulation::new()).unwrap() else { return };
        let mut star = body(Source { at: ORIGIN, mass: 5.0 }, [0.0; 4], BURNING, 0.001);
        star.hydrogen = 1e-8;
        let result = gpu.step(&[star], 10.0, 0.55, &matter(1), 5).unwrap();
        assert_eq!(result.len(), 2049);
        assert_eq!(result[0].kind, BLACK_HOLE);
        assert!(result[1..].iter().all(|p| p.kind == HYDROGEN_CLOUD));
        assert!((result.iter().map(|p| p.source.mass).sum::<f64>() - 5.0).abs() < 1e-5);
        assert_eq!(gpu.stats.black_holes, 1);
        assert_eq!(gpu.stats.gas_clouds, 2048);

        let lights = light_records(&gpu, 6);
        let shock_start = SPARK_SLOTS + 16 * 32;
        assert_eq!(lights.len(), 2);
        assert!((SPARK_SLOTS..shock_start).contains(&(lights[0].0 as u32)));
        assert!((shock_start..LIGHT_SLOTS - MERGER_SLOTS).contains(&(lights[1].0 as u32)));
        for (_, at) in lights {
            assert_eq!(at, ORIGIN.map(|x| (x as f32).to_bits()));
        }
    }

    #[test]
    fn gpu_compact_mergers_record_one_ripple_in_the_expected_color_ring() {
        let Some(mut gpu) = pollster::block_on(GpuSimulation::new()).unwrap() else { return };
        let merger_start = (LIGHT_SLOTS - MERGER_SLOTS) as usize;
        let neutron_start = merger_start + MERGER_SLOTS as usize / 2;
        let mut rules = matter(2);
        rules.jet_rate = 0.0;
        for (step, (ka, kb)) in [(BLACK_HOLE, BLACK_HOLE), (NEUTRON, NEUTRON), (BLACK_HOLE, NEUTRON),
            (NEUTRON, BLACK_HOLE), (BLACK_HOLE, BURNING)].into_iter().enumerate() {
            let radius = 2.0;
            let pair = [(-0.001, ka), (0.001, kb)].map(|(x, kind)| {
                let (at, velocity) = seed([x, 0.0, 0.0], [0.0; 3], radius);
                body(Source { at, mass: 1.5 }, velocity, kind, 0.003)
            });
            let merged = gpu.step(&pair, radius, 0.55, &rules, step as u64).unwrap();
            assert_eq!(merged.len(), 1);
            let waves: Vec<_> = light_records(&gpu, step as u32 + 1).into_iter()
                .filter(|(index, _)| *index >= merger_start).collect();
            if kb == BURNING {
                assert!(waves.is_empty());
            } else {
                assert_eq!(waves.len(), 1);
                let (index, at) = waves[0];
                assert_eq!(index >= neutron_start, ka == NEUTRON || kb == NEUTRON);
                assert!(length(add(at.map(|x| f64::from(f32::from_bits(x))), scale(ORIGIN, -1.0))) < 1e-6);
            }
        }
    }
}
