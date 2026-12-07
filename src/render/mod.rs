mod device;
mod hud;
mod object_overlays;
mod post;
mod telemetry;

use crate::{
    camera::{Framing, MassReadback, Projection, View},
    simulation::{body_shader, CollisionStats, InitialScene, Simulation},
    simulation_bounded::{self, Running, Universe},
};
use hud::{Hud, LimitCaption};
use object_overlays::ObjectOverlays;
pub(crate) use object_overlays::Overlay;
use post::{PostProcess, HDR_FORMAT};
use std::{error::Error, sync::Arc};
use telemetry::Telemetry;
use wgpu::util::DeviceExt;
use winit::{dpi::PhysicalSize, window::Window};

const CAMERA_SHADER: &str = include_str!("camera.wgsl");
const EFFECTS_SHADER: &str = include_str!("effects.wgsl");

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
    universe_radius: f32,
    light_base: u32,
    step: u32,
    padding: [u32; 2],
}

enum Scene {
    Cartesian { simulation: Simulation, follow: MassReadback },
    Closed(Running),
}

impl Scene {
    fn body_count(&self) -> u32 {
        match self {
            Self::Cartesian { simulation, .. } => simulation.capacity,
            Self::Closed(simulation) => simulation.status.count,
        }
    }
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    config: wgpu::SurfaceConfiguration,
    star_pipeline: wgpu::RenderPipeline,
    ripple_pipeline: wgpu::RenderPipeline,
    object_overlays: ObjectOverlays,
    magnetic_strength: f32,
    scene: Scene,
    sky_count: u32,
    inverse_reference_radius: f32,
    probe_count: u32,
    stars_group: wgpu::BindGroup,
    post: PostProcess,
    params: wgpu::Buffer,
    hud: Hud,
    telemetry: Telemetry,
    limit_caption: LimitCaption,
    light_count: u32,
    merger_count: u32,
    light_base: u32,
}

impl Renderer {
    pub async fn new(window: Arc<Window>, scene: &InitialScene, closed: Option<Universe>) -> Result<Self, Box<dyn Error>> {
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window.clone())?;
        let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface), force_fallback_adapter: false,
        }).await.ok_or("No compatible graphics adapter found")?;
        let info = adapter.get_info();
        eprintln!("Graphics adapter: {} ({:?}, {:?})", info.name, info.backend, info.device_type);
        let limits = if closed.is_some() {
            let available = adapter.limits();
            if available.max_storage_buffers_per_shader_stage < 8 {
                return Err("Closed universe needs a graphics adapter with eight storage bindings".into());
            }
            wgpu::Limits {
                max_storage_buffer_binding_size: available.max_storage_buffer_binding_size,
                max_buffer_size: available.max_buffer_size,
                max_storage_buffers_per_shader_stage: 8,
                ..wgpu::Limits::default()
            }
        } else {
            device::scene_limits(&adapter, scene)?
        };
        let (device, queue) = device::request(&adapter, &wgpu::DeviceDescriptor {
            label: Some("Galaxy device"), required_features: wgpu::Features::empty(),
            required_limits: limits,
        }).await?;
        let device = Arc::new(device);
        let queue = Arc::new(queue);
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
        let simulation = match closed {
            Some(universe) => Scene::Closed(Running::new(universe, initial_stats, device.clone(), queue.clone()).await?),
            None => {
                let simulation = Simulation::new(&device, &queue, scene, initial_stats);
                let follow = MassReadback::new(&device, simulation.camera_mass_size());
                Scene::Cartesian { simulation, follow }
            }
        };
        let telemetry = Telemetry::new(&device, initial_stats);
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
        let empty_lights = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Empty transient lights"),
            contents: bytemuck::bytes_of(&[0.0_f32; 4]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let (bodies, lights, light_base, light_count, probe_count, merger_count, geometry): (_, _, _, _, _, _, &[&str]) = match &simulation {
            Scene::Cartesian { simulation: sim, .. } => {
                let (lights, light_count, probe_count, merger_count) = sim.transient_lights();
                (&sim.bodies, lights, 0, light_count, probe_count, merger_count, &[include_str!("cartesian_view.wgsl")])
            }
            Scene::Closed(sim) => {
                let (lights, base, count, probes, mergers) = sim.lights().unwrap_or((&empty_lights, 0, 0, 0, 0));
                (sim.bodies.as_ref(), lights, base, count, probes, mergers, &[simulation_bounded::BODY_SHADER, simulation_bounded::VIEW_SHADER])
            }
        };
        let stars_group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &stars_layout, entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: star_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: bodies.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: lights.as_entire_binding() },
        ] });
        let hud = Hud::new(&device);
        let mut modules = vec![CAMERA_SHADER, EFFECTS_SHADER, include_str!("stars.wgsl"),
            include_str!("shockwave.wgsl"), include_str!("merger_ripple.wgsl")];
        modules.extend_from_slice(geometry);
        let shader = body_shader(&device, "Stars", &modules);
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        let star_pipeline = pipeline(
            &device, &shader, &stars_layout, HDR_FORMAT, Some(additive), ("vs", "fs"),
            wgpu::PrimitiveTopology::TriangleStrip,
        );
        let ripple_pipeline = pipeline(
            &device, &shader, &stars_layout, HDR_FORMAT, Some(wgpu::BlendState { alpha: additive.color, ..additive }),
            ("ripple_vs", "ripple_fs"),
            wgpu::PrimitiveTopology::TriangleStrip,
        );
        let object_overlays = ObjectOverlays::new(&device, &params, bodies, geometry);
        let post = PostProcess::new(&device, &config, &hud.view);
        Ok(Self {
            surface, device, queue, config, star_pipeline, ripple_pipeline, scene: simulation, sky_count, inverse_reference_radius,
            probe_count, stars_group, post, params, hud, telemetry,
            light_count, merger_count, light_base, limit_caption: LimitCaption::default(),
            object_overlays, magnetic_strength: scene.magnetic_strength(),
        })
    }
    pub fn toggle_object_overlay(&mut self, overlay: Overlay) {
        self.object_overlays.toggle(overlay);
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
        match &mut self.scene {
            Scene::Cartesian { follow, .. } => follow.latest(time),
            Scene::Closed(_) => None,
        }
    }

    pub fn closed_focus(&self) -> Option<[f64; 4]> {
        match &self.scene {
            Scene::Closed(sim) => sim.focus(),
            Scene::Cartesian { .. } => None,
        }
    }

    pub fn gpu_idle(&mut self) -> Result<bool, String> {
        let rendering_idle = self.device.poll(wgpu::Maintain::Poll).is_queue_empty();
        if let Scene::Closed(simulation) = &mut self.scene {
            return Ok(simulation.poll()? && rendering_idle);
        }
        Ok(rendering_idle)
    }

    pub fn update_limit(&mut self, time: f32, limited: bool) {
        self.limit_caption.update(time, limited);
    }

    pub fn step(&mut self, time: f32, tracking_mass: bool, display: bool) -> Result<(), String> {
        let (simulation, follow) = match &mut self.scene {
            Scene::Cartesian { simulation, follow } => (simulation, follow),
            Scene::Closed(simulation) => return simulation.start_step(display),
        };
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Fixed physics step"),
        });
        simulation.step(&mut encoder);
        self.telemetry.latest();
        let stats_requested = if let Some(target) = self.telemetry.target_if_due(time) {
            simulation.copy_collision_stats(&mut encoder, target);
            true
        } else {
            false
        };
        if tracking_mass {
            follow.latest(time);
        }
        let sample_requested = tracking_mass && follow.copy_if_due(time, |target| {
            simulation.copy_camera_mass(&mut encoder, target);
        });
        self.queue.submit([encoder.finish()]);
        if sample_requested { follow.map(time); }
        if stats_requested { self.telemetry.map(time); }
        Ok(())
    }

    pub fn render(
        &mut self, window: &Window, camera: View,
        prediction: f32, multiplier: f32, following: bool, paused: bool, time: f32,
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
        let (universe_radius, step) = match &self.scene {
            Scene::Closed(simulation) => {
                self.telemetry.record_if_due(time, simulation.status.stats);
                (simulation.radius, simulation.status.step)
            }
            Scene::Cartesian { .. } => (0.0, 0),
        };
        let (stats, recent_collisions) = self.telemetry.latest();
        let projection = self.projection();
        let [right, down, forward] = camera.axes;
        let body_count = self.scene.body_count();
        let params = Params {
            right, down, forward, camera: camera.position,
            viewport: projection.viewport,
            clip_per_unit: projection.clip_per_unit,
            prediction,
            sprite_scale: projection.sprite_scale,
            body_count,
            sky_count: self.sky_count,
            inverse_reference_radius: self.inverse_reference_radius,
            probe_count: self.probe_count,
            magnetic_strength: self.magnetic_strength,
            universe_radius,
            light_base: self.light_base,
            step,
            padding: [0; 2],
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
            pass.draw(0..4, 0..body_count + self.sky_count + self.light_count - self.merger_count);
            self.object_overlays.draw(&mut pass, body_count);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Compact merger ripples"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: self.post.ripples(), resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None,
            });
            pass.set_pipeline(&self.ripple_pipeline);
            pass.set_bind_group(0, &self.stars_group, &[]);
            pass.draw(0..4, self.light_count - self.merger_count..self.light_count);
        }
        self.post.render(&mut encoder, &view);
        let follow_to_map = match &mut self.scene {
            Scene::Cartesian { simulation, follow } if following && paused => {
                follow.copy_if_due(time, |target| simulation.copy_camera_mass(&mut encoder, target))
                    .then_some(follow)
            }
            _ => None,
        };
        self.queue.submit(Some(encoder.finish()));
        if let Some(follow) = follow_to_map {
            follow.map(time);
        }
        window.pre_present_notify();
        output.present();
        Ok(())
    }
}

fn pipeline(
    device: &wgpu::Device, shader: &wgpu::ShaderModule, layout: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat, blend: Option<wgpu::BlendState>, (vertex_entry, fragment_entry): (&str, &str),
    topology: wgpu::PrimitiveTopology,
) -> wgpu::RenderPipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None, bind_group_layouts: &[layout], push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fragment_entry),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState { module: shader, entry_point: vertex_entry, buffers: &[] },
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
