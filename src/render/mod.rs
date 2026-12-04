mod hud;
mod telemetry;

use crate::{
    camera::{Framing, MassReadback, Projection, View},
    simulation::{body_shader, CollisionStats, InitialScene, Simulation},
};
use hud::{Hud, LimitCaption};
use std::{error::Error, sync::Arc};
use telemetry::Telemetry;
use wgpu::util::DeviceExt;
use winit::{dpi::PhysicalSize, window::Window};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    right: [f32; 4],
    down: [f32; 4],
    forward: [f32; 4],
    camera: [f32; 4],
    viewport: [f32; 2],
    clip_per_unit: [f32; 2],
    prediction: f32,
    sprite_scale: f32,
    body_count: u32,
    sky_count: u32,
    inverse_reference_radius: f32,
    pad: [f32; 3],
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    star_pipeline: wgpu::RenderPipeline,
    simulation: Simulation,
    follow: MassReadback,
    sky_count: u32,
    inverse_reference_radius: f32,
    tone_pipeline: wgpu::RenderPipeline,
    stars_group: wgpu::BindGroup,
    tone_layout: wgpu::BindGroupLayout,
    tone_group: wgpu::BindGroup,
    light: wgpu::TextureView,
    params: wgpu::Buffer,
    hud: Hud,
    telemetry: Telemetry,
    limit_caption: LimitCaption,
    count: u32,
}

impl Renderer {
    pub async fn new(window: Arc<Window>, scene: &InitialScene) -> Result<Self, Box<dyn Error>> {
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
        let initial_stats = CollisionStats::initial(&scene.bodies);
        let simulation = Simulation::new(&device, &queue, scene, initial_stats);
        let telemetry = Telemetry::new(&device, initial_stats);
        let follow = MassReadback::new(&device, simulation.camera_mass_size());
        let sky_count = scene.sky.len() as u32;
        let inverse_reference_radius = scene.reference_radius().recip();
        let star_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Sky directions and brightness"),
            contents: bytemuck::cast_slice(&scene.sky),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Camera parameters"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stars_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Star inputs"), entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let (spark_lights, spark_count) = simulation.spark_lights();
        let stars_group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &stars_layout, entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: star_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: simulation.bodies.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: spark_lights.as_entire_binding() },
        ] });
        let hud = Hud::new(&device);
        let tone_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("Tone mapping input"), entries: &[
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
        ] });
        let shader = body_shader(&device, "Stars", include_str!("stars.wgsl"));
        let tone_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("Tone mapping"), source: wgpu::ShaderSource::Wgsl(include_str!("tonemap.wgsl").into()) });
        let star_pipeline = Self::pipeline(&device, &shader, &stars_layout, wgpu::TextureFormat::Rgba16Float, Some(wgpu::BlendState { color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add }, alpha: wgpu::BlendComponent::REPLACE }));
        let tone_pipeline = Self::pipeline(&device, &tone_shader, &tone_layout, format, None);
        let (light, tone_group) = Self::light_target(&device, &config, &tone_layout, &hud.view);
        let count = simulation.capacity + sky_count + spark_count;
        Ok(Self {
            surface, device, queue, config, star_pipeline, simulation, follow, sky_count, inverse_reference_radius,
            tone_pipeline, stars_group, tone_layout, tone_group, light, params, hud, telemetry,
            count, limit_caption: LimitCaption::default(),
        })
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
    fn light_target(device: &wgpu::Device, config: &wgpu::SurfaceConfiguration, layout: &wgpu::BindGroupLayout, hud: &wgpu::TextureView) -> (wgpu::TextureView, wgpu::BindGroup) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("HDR starlight"), size: wgpu::Extent3d { width: config.width, height: config.height, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout, entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(hud) },
            ],
        });
        (view, group)
    }
    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 { return; }
        self.config.width = size.width; self.config.height = size.height;
        self.surface.configure(&self.device, &self.config);
        (self.light, self.tone_group) = Self::light_target(&self.device, &self.config, &self.tone_layout, &self.hud.view);
    }

    pub fn projection(&self) -> Projection {
        Projection::new([self.config.width as f32, self.config.height as f32])
    }

    pub fn follow_framing(&mut self, time: f32) -> Option<&Framing> {
        self.follow.latest(time)
    }

    pub fn gpu_idle(&self) -> bool {
        self.device.poll(wgpu::Maintain::Poll).is_queue_empty()
    }

    pub fn update_limit(&mut self, time: f32, limited: bool) {
        self.limit_caption.update(time, limited);
    }

    pub fn step(&mut self, time: f32, tracking_mass: bool) {
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Fixed physics step"),
        });
        self.simulation.step(&mut encoder);
        self.telemetry.latest();
        let stats_requested = if let Some(target) = self.telemetry.target_if_due(time) {
            self.simulation.copy_collision_stats(&mut encoder, target);
            true
        } else {
            false
        };
        if tracking_mass {
            self.follow.latest(time);
        }
        let sample_requested = tracking_mass && self.follow.copy_if_due(time, |target| {
            self.simulation.copy_camera_mass(&mut encoder, target);
        });
        self.queue.submit([encoder.finish()]);
        if sample_requested {
            self.follow.map(time);
        }
        if stats_requested {
            self.telemetry.map(time);
        }
    }

    pub fn render(
        &mut self, window: &Window, camera: View,
        prediction: f32, multiplier: f32, following: bool,
    ) -> Result<(), wgpu::SurfaceError> {
        let output = match self.surface.get_current_texture() {
            Ok(output) => output,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.config);
                return Ok(());
            }
            Err(wgpu::SurfaceError::Timeout) => return Ok(()),
            Err(error) => return Err(error),
        };
        let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Display frame"),
        });
        let (stats, recent_collisions) = self.telemetry.latest();
        let projection = self.projection();
        let pad_vec = |[x, y, z]: [f32; 3]| [x, y, z, 0.0];
        let [right, down, forward] = camera.axes.map(pad_vec);
        let params = Params {
            right, down, forward, camera: pad_vec(camera.position),
            viewport: projection.viewport,
            clip_per_unit: projection.clip_per_unit,
            prediction,
            sprite_scale: projection.sprite_scale,
            body_count: self.simulation.capacity,
            sky_count: self.sky_count,
            inverse_reference_radius: self.inverse_reference_radius,
            pad: [0.0; 3],
        };
        self.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        self.hud.update(
            &self.queue, [self.config.width, self.config.height], multiplier, self.limit_caption.visible(), following,
            stats, recent_collisions,
        );
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("Stars"), color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &self.light, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } })], depth_stencil_attachment: None, occlusion_query_set: None, timestamp_writes: None });
            pass.set_pipeline(&self.star_pipeline); pass.set_bind_group(0, &self.stars_group, &[]); pass.draw(0..6, 0..self.count);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("Tone mapping"), color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })], depth_stencil_attachment: None, occlusion_query_set: None, timestamp_writes: None });
            pass.set_pipeline(&self.tone_pipeline); pass.set_bind_group(0, &self.tone_group, &[]); pass.draw(0..3, 0..1);
        }
        self.queue.submit(Some(encoder.finish()));
        window.pre_present_notify();
        output.present();
        Ok(())
    }
}
