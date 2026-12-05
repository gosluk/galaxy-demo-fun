use super::{pipeline, CAMERA_SHADER, HDR_FORMAT};
use crate::simulation::{body_shader, MAGNETIC_SHADER, SPIN_SHADER};
use std::ops::Range;
use winit::keyboard::KeyCode;

// These vertex ranges select procedural glyphs in object_overlays.wgsl.
const VELOCITY: Range<u32> = 0..6;
const SPIN: Range<u32> = 6..12;
const MAGNETIC: Range<u32> = 12..44;

pub(super) struct ObjectOverlays {
    pipeline: wgpu::RenderPipeline,
    group: wgpu::BindGroup,
    velocity: bool,
    spin: bool,
    magnetic: bool,
}

impl ObjectOverlays {
    pub(super) fn new(device: &wgpu::Device, camera: &wgpu::Buffer, bodies: &wgpu::Buffer) -> Self {
        let input = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Object overlay inputs"),
            entries: &[
                input(0, wgpu::BufferBindingType::Uniform),
                input(1, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Object overlay buffers"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: camera.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: bodies.as_entire_binding() },
            ],
        });
        let shader = body_shader(device, "Object overlays", &[
            CAMERA_SHADER, SPIN_SHADER, MAGNETIC_SHADER, include_str!("object_overlays.wgsl"),
        ]);
        let pipeline = pipeline(
            device, &shader, &layout, HDR_FORMAT, Some(wgpu::BlendState::ALPHA_BLENDING),
            "fs", wgpu::PrimitiveTopology::LineList,
        );
        Self { pipeline, group, velocity: false, spin: false, magnetic: false }
    }

    pub(super) fn toggle(&mut self, key: KeyCode) -> bool {
        let enabled = match key {
            KeyCode::F1 => &mut self.velocity,
            KeyCode::F2 => &mut self.spin,
            KeyCode::F3 => &mut self.magnetic,
            _ => return false,
        };
        *enabled = !*enabled;
        true
    }

    pub(super) fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, capacity: u32) {
        if !self.velocity && !self.spin && !self.magnetic {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        for (enabled, vertices) in [(self.velocity, VELOCITY), (self.spin, SPIN), (self.magnetic, MAGNETIC)] {
            if enabled {
                pass.draw(vertices, 0..capacity);
            }
        }
    }
}
