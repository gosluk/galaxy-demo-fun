use crate::galaxy::Galaxy;
use std::{error::Error, sync::Arc};
use wgpu::util::DeviceExt;
use winit::{dpi::PhysicalSize, window::Window};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuStar { a: [f32; 4], b: [f32; 4], c: [f32; 4], d: [f32; 4] }
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params { time: f32, yaw: f32, width: f32, height: f32, pitch: f32, encounter: f32, zoom: f32, pad: f32, camera: [f32; 2], pad2: [f32; 2] }
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Particle { position: [f32; 4], velocity: [f32; 4] }
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Step { dt: f32, count: u32, encounter: f32, pad: u32 }

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    star_pipeline: wgpu::RenderPipeline,
    gravity_pipeline: wgpu::ComputePipeline,
    gravity_group: wgpu::BindGroup,
    step_buffer: wgpu::Buffer,
    star_count: u32,
    last_time: Option<f32>,
    simulation_time: f32,
    tone_pipeline: wgpu::RenderPipeline,
    stars_group: wgpu::BindGroup,
    tone_layout: wgpu::BindGroupLayout,
    tone_group: wgpu::BindGroup,
    light: wgpu::TextureView,
    params: wgpu::Buffer,
    count: u32,
}

impl Renderer {
    pub async fn new(window: Arc<Window>, galaxy: &Galaxy) -> Result<Self, Box<dyn Error>> {
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window.clone())?;
        let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface), force_fallback_adapter: false,
        }).await.ok_or("No compatible graphics adapter found")?;
        let info = adapter.get_info();
        eprintln!("Graphics adapter: {} ({:?}, {:?})", info.name, info.backend, info.device_type);
        let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Galaxy device"), required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
        }, None).await?;
        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats.iter().copied().find(|f| f.is_srgb()).ok_or("An sRGB surface is required")?;
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT, format,
            width: size.width.max(1), height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo, alpha_mode: caps.alpha_modes[0],
            view_formats: vec![], desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);
        let particles: Vec<Particle> = galaxy.stars.iter().map(|s| (s, false)).chain(galaxy.distant_stars.iter().map(|s| (s, true))).map(|(s, distant)| {
            let (x, y, _) = s.position(0.0);
            // The visual surface warp is applied by the vertex shader.
            let z = (s.height + s.drift * 0.4 * (s.phase * 0.7).sin()) * if distant { 0.7 } else { 1.0 };
            let gravity = if distant { 0.55 } else { 1.0 };
            let r2 = x*x + y*y;
            let omega = (0.015 * gravity / (r2 + z*z + 0.18_f32.powi(2)).powf(1.5)).sqrt();
            // Randomize radial and vertical orbital phases to avoid a synchronized
            // collapse and rebound when the simulation starts.
            let tangential = 1.0 + 0.06 * s.phase.cos();
            let radial = 0.10 * s.phase.sin();
            let vertical = 0.7 * z * omega * (s.phase * 2.3).sin();
            Particle {
                position: [x, y, z, 1.0],
                velocity: [omega * (-y * tangential + x * radial), omega * (x * tangential + y * radial), vertical, gravity],
            }
        }).collect();
        let particle_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Star positions and velocities"), contents: bytemuck::cast_slice(&particles), usage: wgpu::BufferUsages::STORAGE,
        });
        let step_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Gravity step"), contents: bytemuck::bytes_of(&Step { dt: 0.0, count: particles.len() as u32, encounter: 0.0, pad: 0 }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let gravity_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("Gravity inputs"), entries: &[
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
        ] });
        let gravity_group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("Gravity inputs"), layout: &gravity_layout, entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: particle_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: step_buffer.as_entire_binding() },
        ] });
        let gravity_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("Gravity"), source: wgpu::ShaderSource::Wgsl(include_str!("gravity.wgsl").into()) });
        let gravity_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("Gravity"), bind_group_layouts: &[&gravity_layout], push_constant_ranges: &[] });
        let gravity_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("Gravity"), layout: Some(&gravity_pipeline_layout), module: &gravity_shader, entry_point: "main" });
        let mut stars: Vec<GpuStar> = galaxy.stars.iter().map(|s| (s, 0.0)).chain(galaxy.distant_stars.iter().map(|s| (s, 1.0))).map(|(s, distant)| GpuStar {
            a: [s.radius, s.angle, s.height, s.brightness],
            b: [s.tint[0], s.tint[1], s.orbit_speed, s.phase],
            c: [s.drift, s.wobble_speed, s.tint[2], s.phase_sin],
            d: [s.orbit_axis_sin, s.orbit_axis_cos, s.orbit_flattening, distant],
        }).collect();
        stars.extend(galaxy.background.iter().map(|s| GpuStar {
            a: [-1.0, s.x as f32 / 960.0, s.y as f32 / 640.0, s.brightness],
            b: [0.0; 4], c: [0.0; 4], d: [0.0; 4],
        }));
        let star_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Star data"), contents: bytemuck::cast_slice(&stars), usage: wgpu::BufferUsages::STORAGE,
        });
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Animation parameters"), contents: bytemuck::bytes_of(&Params { time: 0.0, yaw: 0.0, width: config.width as f32, height: config.height as f32, pitch: 0.0, encounter: 0.0, zoom: 1.0, pad: 0.0, camera: [0.0; 2], pad2: [0.0; 2] }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let stars_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Star inputs"), entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let stars_group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &stars_layout, entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: star_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: particle_buffer.as_entire_binding() },
        ] });
        let tone_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("Tone mapping input"), entries: &[
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
        ] });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("Stars"), source: wgpu::ShaderSource::Wgsl(include_str!("stars.wgsl").into()) });
        let tone_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("Tone mapping"), source: wgpu::ShaderSource::Wgsl(include_str!("tonemap.wgsl").into()) });
        let star_pipeline = Self::pipeline(&device, &shader, &stars_layout, wgpu::TextureFormat::Rgba16Float, Some(wgpu::BlendState { color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add }, alpha: wgpu::BlendComponent::REPLACE }));
        let tone_pipeline = Self::pipeline(&device, &tone_shader, &tone_layout, format, None);
        let (light, tone_group) = Self::light_target(&device, &config, &tone_layout);
        Ok(Self { surface, device, queue, config, star_pipeline, gravity_pipeline, gravity_group, step_buffer, star_count: particles.len() as u32, last_time: None, simulation_time: 0.0, tone_pipeline, stars_group, tone_layout, tone_group, light, params, count: stars.len() as u32 })
    }
    fn pipeline(device: &wgpu::Device, shader: &wgpu::ShaderModule, layout: &wgpu::BindGroupLayout, format: wgpu::TextureFormat, blend: Option<wgpu::BlendState>) -> wgpu::RenderPipeline {
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[layout], push_constant_ranges: &[] });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None, layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module: shader, entry_point: "vs", buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: shader, entry_point: "fs", targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })] }),
            primitive: wgpu::PrimitiveState::default(), depth_stencil: None, multisample: wgpu::MultisampleState::default(), multiview: None,
        })
    }
    fn light_target(device: &wgpu::Device, config: &wgpu::SurfaceConfiguration, layout: &wgpu::BindGroupLayout) -> (wgpu::TextureView, wgpu::BindGroup) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("HDR starlight"), size: wgpu::Extent3d { width: config.width, height: config.height, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }] });
        (view, group)
    }
    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 { return; }
        self.config.width = size.width; self.config.height = size.height;
        self.surface.configure(&self.device, &self.config);
        (self.light, self.tone_group) = Self::light_target(&self.device, &self.config, &self.tone_layout);
    }
    pub fn render(&mut self, time: f32, yaw: f32, pitch: f32, zoom: f32, camera: [f32; 2]) -> Result<(), Box<dyn Error>> {
        let output = match self.surface.get_current_texture() {
            Ok(output) => output,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => { self.surface.configure(&self.device, &self.config); return Ok(()); }
            Err(wgpu::SurfaceError::Timeout) => return Ok(()),
            Err(e) => return Err(e.into()),
        };
        let dt = self.last_time.map_or(0.0, |previous| (time - previous).clamp(0.0, 0.05));
        self.last_time = Some(time);
        self.simulation_time += dt;
        let encounter = (self.simulation_time / 180.0).min(1.0);
        self.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&Params { time, yaw, width: self.config.width as f32, height: self.config.height as f32, pitch, encounter, zoom, pad: 0.0, camera, pad2: [0.0; 2] }));
        self.queue.write_buffer(&self.step_buffer, 0, bytemuck::bytes_of(&Step { dt, count: self.star_count, encounter, pad: 0 }));
        let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("Central gravity"), timestamp_writes: None });
            pass.set_pipeline(&self.gravity_pipeline);
            pass.set_bind_group(0, &self.gravity_group, &[]);
            pass.dispatch_workgroups((self.star_count + 127) / 128, 1, 1);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("Stars"), color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &self.light, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } })], depth_stencil_attachment: None, occlusion_query_set: None, timestamp_writes: None });
            pass.set_pipeline(&self.star_pipeline); pass.set_bind_group(0, &self.stars_group, &[]); pass.draw(0..6, 0..self.count);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("Tone mapping"), color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })], depth_stencil_attachment: None, occlusion_query_set: None, timestamp_writes: None });
            pass.set_pipeline(&self.tone_pipeline); pass.set_bind_group(0, &self.tone_group, &[]); pass.draw(0..3, 0..1);
        }
        self.queue.submit(Some(encoder.finish())); output.present(); Ok(())
    }
}
