mod device;
mod hud;
mod object_overlays;
mod post;
mod telemetry;

use crate::{
    camera::{Framing, MassReadback, Projection, View},
    simulation::{body_shader, CollisionStats, InitialScene, Simulation},
};
use hud::{Hud, LimitCaption};
use object_overlays::ObjectOverlays;
use post::{PostProcess, HDR_FORMAT};
use std::{error::Error, sync::Arc};
use telemetry::Telemetry;
use wgpu::util::DeviceExt;
use winit::{dpi::PhysicalSize, window::Window};

const CAMERA_SHADER: &str = include_str!("camera.wgsl");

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
    probe_count: u32,
    magnetic_strength: f32,
    pad: f32,
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    star_pipeline: wgpu::RenderPipeline,
    object_overlays: ObjectOverlays,
    magnetic_strength: f32,
    simulation: Simulation,
    follow: MassReadback,
    sky_count: u32,
    inverse_reference_radius: f32,
    probe_count: u32,
    stars_group: wgpu::BindGroup,
    post: PostProcess,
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
        let mut limits = wgpu::Limits::default();
        let body_bytes = scene.body_buffer_size();
        let supported = adapter.limits();
        let available_bytes = supported.max_buffer_size.min(u64::from(supported.max_storage_buffer_binding_size));
        if body_bytes > available_bytes {
            return Err(format!(
                "This scene needs a {body_bytes}-byte GPU body buffer including spare slots, but {} supports at most {available_bytes} bytes per storage binding. Reduce the starting particle count or choose another GPU.",
                info.name,
            ).into());
        }
        limits.max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size.max(body_bytes as u32);
        let (device, queue) = device::request(&adapter, &wgpu::DeviceDescriptor {
            label: Some("Galaxy device"), required_features: wgpu::Features::empty(),
            required_limits: limits,
        }).await?;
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
        // A scene without a sky still needs a nonempty storage binding.
        let sky = if scene.sky.is_empty() { &[[0.0; 4]][..] } else { scene.sky.as_slice() };
        let star_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Sky directions and brightness"),
            contents: bytemuck::cast_slice(sky),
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
        let (lights, light_count, probe_count) = simulation.transient_lights();
        let stars_group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &stars_layout, entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: star_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: simulation.bodies.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: lights.as_entire_binding() },
        ] });
        let hud = Hud::new(&device);
        let shader = body_shader(&device, "Stars", &[CAMERA_SHADER, include_str!("stars.wgsl"), include_str!("shockwave.wgsl")]);
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        let star_pipeline = pipeline(
            &device, &shader, &stars_layout, HDR_FORMAT, Some(additive), "fs",
            wgpu::PrimitiveTopology::TriangleStrip,
        );
        let object_overlays = ObjectOverlays::new(&device, &params, &simulation.bodies);
        let post = PostProcess::new(&device, &config, &hud.view);
        let count = simulation.capacity + sky_count + light_count;
        Ok(Self {
            surface, device, queue, config, star_pipeline, simulation, follow, sky_count, inverse_reference_radius,
            probe_count, stars_group, post, params, hud, telemetry,
            count, limit_caption: LimitCaption::default(),
            object_overlays, magnetic_strength: scene.magnetic_strength(),
        })
    }
    pub fn toggle_object_overlay(&mut self, key: winit::keyboard::KeyCode) -> bool {
        self.object_overlays.toggle(key)
    }

    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 { return; }
        self.config.width = size.width; self.config.height = size.height;
        self.surface.configure(&self.device, &self.config);
        self.post.resize(&self.device, &self.config, &self.hud.view);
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
            probe_count: self.probe_count,
            magnetic_strength: self.magnetic_strength,
            pad: 0.0,
        };
        self.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        self.hud.update(
            &self.queue, [self.config.width, self.config.height], multiplier, self.limit_caption.visible(), following,
            stats, recent_collisions,
        );
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("Stars"), color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: self.post.scene(), resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } })], depth_stencil_attachment: None, occlusion_query_set: None, timestamp_writes: None });
            pass.set_pipeline(&self.star_pipeline);
            pass.set_bind_group(0, &self.stars_group, &[]);
            pass.draw(0..4, 0..self.count);
            self.object_overlays.draw(&mut pass, self.simulation.capacity);
        }
        self.post.render(&mut encoder, &view);
        self.queue.submit(Some(encoder.finish()));
        window.pre_present_notify();
        output.present();
        Ok(())
    }
}

fn pipeline(
    device: &wgpu::Device, shader: &wgpu::ShaderModule, layout: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat, blend: Option<wgpu::BlendState>, fragment_entry: &str,
    topology: wgpu::PrimitiveTopology,
) -> wgpu::RenderPipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None, bind_group_layouts: &[layout], push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fragment_entry),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState { module: shader, entry_point: "vs", buffers: &[] },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: fragment_entry,
            targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
        }),
        primitive: wgpu::PrimitiveState { topology, ..Default::default() },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
    })
}
