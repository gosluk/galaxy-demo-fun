use super::pipeline;

pub(super) const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

pub(super) struct PostProcess {
    tone: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    scene: wgpu::TextureView,
    ripples: wgpu::TextureView,
    inputs: wgpu::BindGroup,
}

impl PostProcess {
    pub(super) fn new(
        device: &wgpu::Device, config: &wgpu::SurfaceConfiguration, hud: &wgpu::TextureView,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Tone mapping inputs"), entries: &[texture(0), texture(1), texture(2)],
        });
        let shader = device.create_shader_module(wgpu::include_wgsl!("tonemap.wgsl"));
        let tone = pipeline(device, &shader, &layout, config.format, None, ("vs", "fs"), wgpu::PrimitiveTopology::TriangleList);
        let (scene, ripples, inputs) = Self::targets(device, config, hud, &layout);
        Self { tone, layout, scene, ripples, inputs }
    }

    fn targets(device: &wgpu::Device, config: &wgpu::SurfaceConfiguration, hud: &wgpu::TextureView,
        layout: &wgpu::BindGroupLayout) -> (wgpu::TextureView, wgpu::TextureView, wgpu::BindGroup) {
        let scene = target(device, "HDR starlight", config.width, config.height);
        let ripples = target(device, "Merger displacement and tint", config.width, config.height);
        let inputs = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Scene, HUD and merger ripples"), layout, entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&scene) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(hud) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&ripples) },
            ],
        });
        (scene, ripples, inputs)
    }

    pub(super) fn resize(
        &mut self, device: &wgpu::Device, config: &wgpu::SurfaceConfiguration, hud: &wgpu::TextureView,
    ) {
        (self.scene, self.ripples, self.inputs) = Self::targets(device, config, hud, &self.layout);
    }

    pub(super) fn scene(&self) -> &wgpu::TextureView { &self.scene }

    pub(super) fn ripples(&self) -> &wgpu::TextureView { &self.ripples }

    pub(super) fn render(&self, encoder: &mut wgpu::CommandEncoder, output: &wgpu::TextureView) {
        draw(encoder, "Tone mapping and HUD", output, &self.tone, &self.inputs);
    }
}

fn texture(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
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
