use super::pipeline;

pub(super) const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const BLOOM_DOWNSCALE: u32 = 4;

pub(super) struct PostProcess {
    extract: wgpu::RenderPipeline,
    blur_x: wgpu::RenderPipeline,
    blur_y: wgpu::RenderPipeline,
    tone: wgpu::RenderPipeline,
    bloom_layout: wgpu::BindGroupLayout,
    tone_layout: wgpu::BindGroupLayout,
    filter: wgpu::Sampler,
    targets: Targets,
}

struct Targets {
    scene: wgpu::TextureView,
    bloom: wgpu::TextureView,
    scratch: wgpu::TextureView,
    extract_group: wgpu::BindGroup,
    blur_x_group: wgpu::BindGroup,
    blur_y_group: wgpu::BindGroup,
    tone_group: wgpu::BindGroup,
}

impl PostProcess {
    pub(super) fn new(
        device: &wgpu::Device, config: &wgpu::SurfaceConfiguration, hud: &wgpu::TextureView,
    ) -> Self {
        let bloom_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Bloom input"),
            entries: &[texture(0, true), sampler(1)],
        });
        let tone_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Tone mapping inputs"),
            entries: &[texture(0, false), texture(1, false), texture(2, true), sampler(3)],
        });
        let bloom_shader = device.create_shader_module(wgpu::include_wgsl!("bloom.wgsl"));
        let tone_shader = device.create_shader_module(wgpu::include_wgsl!("tonemap.wgsl"));
        let topology = wgpu::PrimitiveTopology::TriangleList;
        let bloom_pipeline = |fragment| pipeline(device, &bloom_shader, &bloom_layout, HDR_FORMAT, None, fragment, topology);
        let filter = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Linear bloom filter"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let targets = Targets::new(device, config, hud, &filter, &bloom_layout, &tone_layout);
        Self {
            extract: bloom_pipeline("extract"),
            blur_x: bloom_pipeline("blur_x"),
            blur_y: bloom_pipeline("blur_y"),
            tone: pipeline(device, &tone_shader, &tone_layout, config.format, None, "fs", topology),
            bloom_layout,
            tone_layout,
            filter,
            targets,
        }
    }

    pub(super) fn resize(
        &mut self, device: &wgpu::Device, config: &wgpu::SurfaceConfiguration, hud: &wgpu::TextureView,
    ) {
        self.targets = Targets::new(device, config, hud, &self.filter, &self.bloom_layout, &self.tone_layout);
    }

    pub(super) fn scene(&self) -> &wgpu::TextureView {
        &self.targets.scene
    }

    pub(super) fn render(&self, encoder: &mut wgpu::CommandEncoder, output: &wgpu::TextureView) {
        let targets = &self.targets;
        draw(encoder, "Extract bright light", &targets.bloom, &self.extract, &targets.extract_group);
        draw(encoder, "Bloom horizontal blur", &targets.scratch, &self.blur_x, &targets.blur_x_group);
        draw(encoder, "Bloom vertical blur", &targets.bloom, &self.blur_y, &targets.blur_y_group);
        draw(encoder, "Tone mapping and HUD", output, &self.tone, &targets.tone_group);
    }
}

impl Targets {
    fn new(
        device: &wgpu::Device, config: &wgpu::SurfaceConfiguration, hud: &wgpu::TextureView,
        filter: &wgpu::Sampler, bloom_layout: &wgpu::BindGroupLayout, tone_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let scene = target(device, "HDR starlight", config.width, config.height);
        let width = config.width.div_ceil(BLOOM_DOWNSCALE);
        let height = config.height.div_ceil(BLOOM_DOWNSCALE);
        let bloom = target(device, "Bloom light", width, height);
        let scratch = target(device, "Bloom blur scratch", width, height);
        let bloom_group = |label, source| device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: bloom_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(source) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(filter) },
            ],
        });
        let tone_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Tone mapping inputs"),
            layout: tone_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&scene) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(hud) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&bloom) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(filter) },
            ],
        });
        Self {
            extract_group: bloom_group("Bloom extraction input", &scene),
            blur_x_group: bloom_group("Horizontal blur input", &bloom),
            blur_y_group: bloom_group("Vertical blur input", &scratch),
            scene,
            bloom,
            scratch,
            tone_group,
        }
    }
}

fn texture(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn target(device: &wgpu::Device, label: &str, width: u32, height: u32) -> wgpu::TextureView {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    }).create_view(&wgpu::TextureViewDescriptor::default())
}

fn draw(
    encoder: &mut wgpu::CommandEncoder, label: &str, target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline, inputs: &wgpu::BindGroup,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        occlusion_query_set: None,
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, inputs, &[]);
    pass.draw(0..3, 0..1);
}
