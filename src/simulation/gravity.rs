use std::num::NonZeroU64;
use wgpu::util::DeviceExt;

use super::{body_shader, MassSample, StarRetention, SOFTENING, WORKGROUP};
use super::magnetic::{MagneticSettings, SOURCE_SLOTS};

const TREE_DEPTH: u32 = 6;
const FOLLOW_DEPTH: u32 = 5;
const FIELD_SIZE: u32 = 33;
const FIELD_CELL: f32 = 0.30;
// Keep the partial-sum allocation in sync with MOMENT_BLOCK in gravity.wgsl.
const MOMENT_BLOCK: u32 = 32;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    dt: f32,
    body_count: u32,
    field_size: u32,
    leaf_resolution: u32,
    cell_size: f32,
    softening_squared: f32,
    star_retention_radius_squared: f32,
    magnetic_strength: f32,
    reference_mass: f32,
}

pub(super) struct Gravity {
    bins: wgpu::Buffer,
    tree: wgpu::Buffer,
    group: wgpu::BindGroup,
    bin: wgpu::ComputePipeline,
    allocate: wgpu::ComputePipeline,
    order: wgpu::ComputePipeline,
    blocks: wgpu::ComputePipeline,
    leaves: wgpu::ComputePipeline,
    reduce: wgpu::ComputePipeline,
    field: wgpu::ComputePipeline,
    kick: wgpu::ComputePipeline,
    level_stride: u32,
    body_groups: u32,
}

const fn level_count(depth: u32) -> u32 {
    1 << (depth * 3)
}

const fn level_start(depth: u32) -> u32 {
    (level_count(depth) - 1) / 7
}

impl Gravity {
    pub(super) fn new(
        device: &wgpu::Device, bodies: &wgpu::Buffer, motion: &wgpu::Buffer, count: u32, dt: f32,
        star_retention: StarRetention,
        magnetism: MagneticSettings,
    ) -> Self {
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Gravity parameters"),
            contents: bytemuck::bytes_of(&Params {
                dt, body_count: count, field_size: FIELD_SIZE, leaf_resolution: 1 << TREE_DEPTH,
                cell_size: FIELD_CELL, softening_squared: SOFTENING * SOFTENING,
                star_retention_radius_squared: star_retention.radius_squared(),
                magnetic_strength: magnetism.strength, reference_mass: magnetism.reference_mass,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let level_stride = device.limits().min_uniform_buffer_offset_alignment;
        let mut levels = vec![0_u8; ((TREE_DEPTH + 1) * level_stride) as usize];
        for depth in 0..=TREE_DEPTH {
            let block = [level_start(depth), level_count(depth), 0, 0];
            let offset = (depth * level_stride) as usize;
            levels[offset..offset + 16].copy_from_slice(bytemuck::cast_slice(&block));
        }
        let levels = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Gravity tree levels"), contents: &levels, usage: wgpu::BufferUsages::UNIFORM,
        });
        let storage = |label, size, extra| device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label), size, usage: wgpu::BufferUsages::STORAGE | extra, mapped_at_creation: false,
        });
        let bins = storage(
            "Gravity leaf counts and compact magnetic sources", u64::from(level_count(TREE_DEPTH) + 2 + SOURCE_SLOTS) * 4,
            wgpu::BufferUsages::COPY_DST,
        );
        let body_order = storage("Bodies ordered by gravity leaf", u64::from(count) * 4, wgpu::BufferUsages::empty());
        let leaf_slots = storage("Body leaf and offset", u64::from(count) * 8, wgpu::BufferUsages::empty());
        let block_moments = storage("Partial gravity moments", u64::from(count.div_ceil(MOMENT_BLOCK)) * 16, wgpu::BufferUsages::empty());
        let tree = storage(
            "Gravity tree", u64::from(level_start(TREE_DEPTH + 1)) * std::mem::size_of::<MassSample>() as u64,
            wgpu::BufferUsages::COPY_SRC,
        );
        let acceleration = storage("Sampled accelerations", u64::from(FIELD_SIZE.pow(3)) * 16, wgpu::BufferUsages::empty());
        let storage_type = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let types = [
            wgpu::BufferBindingType::Uniform, wgpu::BufferBindingType::Uniform,
            storage_type(true), storage_type(false), storage_type(false), storage_type(false), storage_type(false),
            storage_type(false), storage_type(false), storage_type(false),
        ];
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Gravity inputs"),
            entries: &std::array::from_fn::<_, 10, _>(|index| wgpu::BindGroupLayoutEntry {
                binding: index as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: types[index], has_dynamic_offset: index == 1, min_binding_size: None },
                count: None,
            }),
        });
        let resources = [
            params.as_entire_binding(),
            wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &levels, offset: 0, size: NonZeroU64::new(16) }),
            bodies.as_entire_binding(), motion.as_entire_binding(), bins.as_entire_binding(),
            tree.as_entire_binding(), acceleration.as_entire_binding(),
            body_order.as_entire_binding(), leaf_slots.as_entire_binding(), block_moments.as_entire_binding(),
        ];
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Gravity buffers"), layout: &layout,
            entries: &resources.into_iter().enumerate().map(|(binding, resource)| {
                wgpu::BindGroupEntry { binding: binding as u32, resource }
            }).collect::<Vec<_>>(),
        });
        let module = body_shader(device, "Mass tree and acceleration mesh", concat!(
            include_str!("spin.wgsl"), "\n", include_str!("magnetic_model.wgsl"), "\n",
            include_str!("gravity.wgsl"), "\n", include_str!("magnetic_grid.wgsl"), "\n", include_str!("mass_tree.wgsl"),
        ));
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Gravity pipeline layout"), bind_group_layouts: &[&layout], push_constant_ranges: &[],
        });
        let pipeline = |entry_point| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry_point), layout: Some(&pipeline_layout), module: &module, entry_point,
        });
        Self {
            bins, tree, group, level_stride, body_groups: count.div_ceil(WORKGROUP),
            bin: pipeline("bin_mass"), allocate: pipeline("allocate_leaves"), order: pipeline("order_bodies"),
            blocks: pipeline("sum_blocks"), leaves: pipeline("write_leaves"), reduce: pipeline("reduce_level"),
            field: pipeline("sample_field"), kick: pipeline("kick"),
        }
    }

    pub(super) fn rebuild(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.bins, 0, None);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Rebuild gravity tree and acceleration mesh"), timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.group, &[TREE_DEPTH * self.level_stride]);
        pass.set_pipeline(&self.bin);
        pass.dispatch_workgroups(self.body_groups, 1, 1);
        pass.set_pipeline(&self.allocate);
        pass.dispatch_workgroups(level_count(TREE_DEPTH).div_ceil(WORKGROUP), 1, 1);
        pass.set_pipeline(&self.order);
        pass.dispatch_workgroups(self.body_groups, 1, 1);
        pass.set_pipeline(&self.blocks);
        pass.dispatch_workgroups(self.body_groups, 1, 1);
        pass.set_pipeline(&self.leaves);
        pass.dispatch_workgroups(level_count(TREE_DEPTH).div_ceil(WORKGROUP), 1, 1);
        pass.set_pipeline(&self.reduce);
        for depth in (0..TREE_DEPTH).rev() {
            pass.set_bind_group(0, &self.group, &[depth * self.level_stride]);
            pass.dispatch_workgroups(level_count(depth).div_ceil(WORKGROUP), 1, 1);
        }
        pass.set_pipeline(&self.field);
        pass.dispatch_workgroups(FIELD_SIZE.pow(3).div_ceil(WORKGROUP), 1, 1);
    }

    pub(super) fn drift(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Prepare body sweeps"), timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.group, &[0]);
        pass.set_pipeline(&self.kick);
        pass.dispatch_workgroups(self.body_groups, 1, 1);
    }

    pub(super) fn camera_mass_size(&self) -> u64 {
        u64::from(level_count(FOLLOW_DEPTH)) * std::mem::size_of::<MassSample>() as u64
    }

    pub(super) fn copy_camera_mass(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::Buffer) {
        let offset = u64::from(level_start(FOLLOW_DEPTH)) * std::mem::size_of::<MassSample>() as u64;
        encoder.copy_buffer_to_buffer(&self.tree, offset, target, 0, self.camera_mass_size());
    }
}
