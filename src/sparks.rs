use wgpu::util::DeviceExt;

const BUCKETS: u32 = 1 << 18;
const PARTNER_STRIDE: u32 = 8;
// Check a sparse set of probes to keep sparks distinct in dense cores.
const PROBE_STRIDE: u32 = 1024;
const WORKGROUP: u32 = 128;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    star_count: u32,
    bucket_mask: u32,
    partner_stride: u32,
    probe_stride: u32,
    dt: f32,
    pad: [f32; 3],
}

pub struct Sparks {
    pub lights: wgpu::Buffer,
    pub count: u32,
    buckets: wgpu::Buffer,
    group: wgpu::BindGroup,
    bin: wgpu::ComputePipeline,
    detect: wgpu::ComputePipeline,
    partner_count: u32,
}

impl Sparks {
    pub fn new(device: &wgpu::Device, stars: &wgpu::Buffer, star_count: u32, dt: f32) -> Self {
        let count = star_count.div_ceil(PROBE_STRIDE);
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Spark parameters"),
            contents: bytemuck::bytes_of(&Params {
                star_count,
                bucket_mask: BUCKETS - 1,
                partner_stride: PARTNER_STRIDE,
                probe_stride: PROBE_STRIDE,
                dt,
                pad: [0.0; 3],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let buckets = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Spark neighbor buckets"),
            size: u64::from(BUCKETS) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lights = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Transient encounter lights"),
            size: u64::from(count.max(1)) * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let buffers = [&params, stars, &buckets, &lights];
        let types = [
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Storage { read_only: false },
        ];
        let entries = std::array::from_fn::<_, 4, _>(|binding| wgpu::BindGroupLayoutEntry {
            binding: binding as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: types[binding], has_dynamic_offset: false, min_binding_size: None,
            },
            count: None,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Spark inputs"), entries: &entries,
        });
        let entries = std::array::from_fn::<_, 4, _>(|binding| wgpu::BindGroupEntry {
            binding: binding as u32, resource: buffers[binding].as_entire_binding(),
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Spark buffers"), layout: &layout, entries: &entries,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Close encounters"),
            source: wgpu::ShaderSource::Wgsl(include_str!("sparks.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Close encounter layout"), bind_group_layouts: &[&layout], push_constant_ranges: &[],
        });
        let pipeline = |entry_point| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry_point), layout: Some(&pipeline_layout), module: &shader, entry_point,
        });
        Self {
            lights, count, buckets, group,
            bin: pipeline("bin_stars"),
            detect: pipeline("detect_encounters"),
            partner_count: star_count.div_ceil(PARTNER_STRIDE),
        }
    }

    pub fn step(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.buckets, 0, None);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Close encounters"), timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.group, &[]);
        pass.set_pipeline(&self.bin);
        pass.dispatch_workgroups(self.partner_count.div_ceil(WORKGROUP), 1, 1);
        pass.set_pipeline(&self.detect);
        pass.dispatch_workgroups(self.count.div_ceil(WORKGROUP), 1, 1);
    }
}
