use super::{geometry::Vector, tree::{GpuNode, Source, Tree}};
use wgpu::BufferUsages as Usage;

pub(super) struct GravityGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    buffers: Option<Buffers>,
}

struct Buffers {
    count: usize,
    node_count: usize,
    params: wgpu::Buffer,
    sources: wgpu::Buffer,
    nodes: wgpu::Buffer,
    order: wgpu::Buffer,
    output: wgpu::Buffer,
    staging: wgpu::Buffer,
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
}

impl GravityGpu {
    pub async fn new(allow_software: bool) -> Option<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::util::backend_bits_from_env().unwrap_or(wgpu::Backends::PRIMARY),
            ..Default::default()
        });
        let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }).await?;
        let info = adapter.get_info();
        if !allow_software && info.device_type == wgpu::DeviceType::Cpu {
            return None;
        }
        let available = adapter.limits();
        let baseline = wgpu::Limits::downlevel_defaults();
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: available.max_storage_buffer_binding_size,
            max_buffer_size: available.max_buffer_size,
            ..baseline
        };
        let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Closed universe gravity"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
        }, None).await.ok()?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Spherical gravity"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gravity.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Spherical gravity"),
            layout: None,
            module: &shader,
            entry_point: "main",
        });
        if let Some(error) = device.pop_error_scope().await {
            eprintln!("Closed universe GPU unavailable: {error}");
            return None;
        }
        eprintln!("Closed universe gravity adapter: {} ({:?})", info.name, info.backend);
        Some(Self { device, queue, pipeline, buffers: None })
    }

    pub fn accelerations(&mut self, sources: &[Source], tree: &Tree, radius: f64, opening: f64) -> Option<Vec<Vector>> {
        if sources.is_empty() { return Some(Vec::new()); }
        let (nodes, order) = tree.gpu_data();
        if self.buffers.as_ref().is_none_or(|b| b.count < sources.len() || b.node_count < nodes.len()) {
            self.buffers = None;
            self.buffers = self.allocate(sources.len().next_power_of_two(), nodes.len().next_power_of_two())
                .or_else(|| self.allocate(sources.len(), nodes.len()));
        }
        let buffers = self.buffers.as_ref()?;
        let params = Params {
            radius: radius as f32, opening: opening as f32, softening: crate::simulation::SOFTENING,
            count: sources.len() as u32, nodes: [nodes.len() as u32, 0, 0, 0],
        };
        let packed: Vec<_> = sources.iter().map(|s| [s.at.map(|x| x as f32), [s.mass as f32, 0.0, 0.0, 0.0]]).collect();
        self.queue.write_buffer(&buffers.params, 0, bytemuck::bytes_of(&params));
        self.queue.write_buffer(&buffers.sources, 0, bytemuck::cast_slice(&packed));
        self.queue.write_buffer(&buffers.nodes, 0, bytemuck::cast_slice(&nodes));
        self.queue.write_buffer(&buffers.order, 0, bytemuck::cast_slice(&order));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let groups = params.count.div_ceil(64);
        let x = groups.min(self.device.limits().max_compute_workgroups_per_dimension);
        let y = groups.div_ceil(x);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &buffers.bind, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        let bytes = (sources.len() * 16) as u64;
        encoder.copy_buffer_to_buffer(&buffers.output, 0, &buffers.staging, 0, bytes);
        self.queue.submit([encoder.finish()]);
        let slice = buffers.staging.slice(..bytes);
        let (waiting, mapped) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| { let _ = waiting.send(result); });
        self.device.poll(wgpu::Maintain::Wait);
        mapped.recv().ok()?.ok()?;
        let range = slice.get_mapped_range();
        let output: Vec<_> = bytemuck::cast_slice::<u8, [f32; 4]>(&range)
            .iter().map(|v| v.map(f64::from)).collect();
        drop(range);
        buffers.staging.unmap();
        output.iter().flatten().all(|v| v.is_finite()).then_some(output)
    }

    fn allocate(&self, count: usize, node_count: usize) -> Option<Buffers> {
        let size = |n, element| (n * element) as u64;
        let source_size = size(count, 32);
        let node_size = size(node_count, std::mem::size_of::<GpuNode>());
        let output_size = size(count, 16);
        let limits = self.device.limits();
        let max = limits.max_buffer_size.min(u64::from(limits.max_storage_buffer_binding_size));
        if count == 0 || source_size.max(node_size) > max {
            return None;
        }
        let create = |label, size, usage| self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label), size, usage, mapped_at_creation: false,
        });
        let upload = Usage::COPY_DST | Usage::STORAGE;
        let params = create("Closed gravity parameters", 32, Usage::COPY_DST | Usage::UNIFORM);
        let sources = create("Closed gravity sources", source_size, upload);
        let nodes = create("Closed gravity hierarchy", node_size, upload);
        let order = create("Closed gravity order", size(count, 4), upload);
        let output = create("Closed gravity acceleration", output_size, Usage::COPY_SRC | Usage::STORAGE);
        let staging = create("Closed gravity readback", output_size, Usage::COPY_DST | Usage::MAP_READ);
        let entries = [&params, &sources, &nodes, &order, &output].into_iter().enumerate()
            .map(|(i, buffer)| wgpu::BindGroupEntry { binding: i as u32, resource: buffer.as_entire_binding() }).collect::<Vec<_>>();
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Closed gravity bindings"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Some(Buffers { count, node_count, params, sources, nodes, order, output, staging, bind })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation_bounded::geometry::{add, length, scale, seed};

    #[test]
    fn compute_matches_cpu_forces_near_and_far() {
        let Some(mut gpu) = pollster::block_on(GravityGpu::new(true)) else {
            // A missing adapter is optional. A present adapter with invalid
            // shaders fails pipeline creation in the test on the next assertion.
            let instance = wgpu::Instance::default();
            assert!(pollster::block_on(instance.request_adapter(&Default::default())).is_none());
            return;
        };
        for radius in [1.0, 31.0, 100_000.0] {
            let sources: Vec<_> = (0..300).map(|i| {
                let t = i as f64 * 0.137;
                let at = seed([3.0 * t.cos(), t.sin(), 0.2 * (t * 7.0).sin()], [0.0; 3], radius).0;
                Source { at, mass: 1.0 / 300.0 }
            }).collect();
            let tree = Tree::new(&sources);
            let forces = gpu.accelerations(&sources, &tree, radius, 0.55).unwrap();
            for (i, result) in forces.into_iter().enumerate() {
                let reference = tree.acceleration(i, &sources, radius, 0.55);
                assert!(length(add(reference, scale(result, -1.0))) < 0.0003, "body {i} at radius {radius}");
            }
        }
    }
}
