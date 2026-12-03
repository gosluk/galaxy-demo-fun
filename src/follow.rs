use std::sync::mpsc::{self, Receiver};

use crate::simulation::Particle;

const SAMPLE_INTERVAL: f32 = 0.10;

pub struct MassReadback {
    buffer: wgpu::Buffer,
    pending: Option<Receiver<Result<(), wgpu::BufferAsyncError>>>,
    last_request: f32,
    sample_time: f32,
    sample: Vec<Particle>,
}

impl MassReadback {
    pub fn new(device: &wgpu::Device, initial: &[Particle]) -> Self {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Follow camera mass sample"),
            size: std::mem::size_of_val(initial) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self {
            buffer, pending: None, last_request: -SAMPLE_INTERVAL,
            sample_time: 0.0, sample: initial.to_vec(),
        }
    }

    pub fn latest(&mut self, device: &wgpu::Device, time: f32) -> Option<&[Particle]> {
        if let Some(pending) = &self.pending {
            device.poll(wgpu::Maintain::Poll);
            match pending.try_recv() {
                Ok(Ok(())) => {
                    let mapped = self.buffer.slice(..).get_mapped_range();
                    self.sample.copy_from_slice(bytemuck::cast_slice(&mapped));
                    drop(mapped);
                    self.buffer.unmap();
                    self.sample_time = self.last_request;
                    self.pending = None;
                }
                Ok(Err(_)) | Err(mpsc::TryRecvError::Disconnected) => self.pending = None,
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        (time - self.sample_time <= 0.35).then_some(&self.sample)
    }

    pub fn copy_if_due(&self, encoder: &mut wgpu::CommandEncoder, mass: &wgpu::Buffer, time: f32) -> bool {
        if self.pending.is_some() || time - self.last_request < SAMPLE_INTERVAL {
            return false;
        }
        encoder.copy_buffer_to_buffer(mass, 0, &self.buffer, 0, self.buffer.size());
        true
    }

    pub fn map(&mut self, time: f32) {
        let (sender, receiver) = mpsc::channel();
        self.buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.pending = Some(receiver);
        self.last_request = time;
    }
}

pub struct Framing {
    pub center: [f32; 3],
    inliers: Vec<[f32; 4]>,
}

impl Framing {
    pub fn from_mass(particles: &[Particle]) -> Option<Self> {
        let mass: Vec<_> = particles.iter().map(|p| p.position_mass)
            .filter(|p| p[3] > 0.0 && p.iter().all(|v| v.is_finite()))
            .collect();
        if mass.is_empty() {
            return None;
        }

        // Use a weighted median to select the main body before taking its center
        // of mass. A very distant particle cannot move the selection itself.
        let median = std::array::from_fn(|axis| {
            percentile(mass.iter().map(|p| (p[axis], p[3])), 0.50)
        });
        let cutoff = percentile(mass.iter().map(|p| (radius_squared(*p, median), p[3])), 0.96);
        let inliers: Vec<_> = mass.into_iter()
            .filter(|p| radius_squared(*p, median) <= cutoff)
            .collect();
        let weight: f32 = inliers.iter().map(|p| p[3]).sum();
        let center = std::array::from_fn::<_, 3, _>(|axis|
            inliers.iter().map(|p| p[axis] * p[3]).sum::<f32>() / weight
        );
        Some(Self { center, inliers })
    }

    pub fn distance(&self, axes: [[f32; 3]; 3], viewport: [f32; 2]) -> f32 {
        let [right, down, forward] = axes;
        let [width, height] = viewport;
        let focal = 1160.0 * (width / 960.0).min(height / 640.0);
        self.inliers.iter().map(|p| {
            let offset = std::array::from_fn(|i| p[i] - self.center[i]);
            let horizontal = dot(offset, right).abs() * focal / (width * 0.83);
            let vertical = dot(offset, down).abs() * focal / (height * 0.83);
            horizontal.max(vertical).max(0.12) - dot(offset, forward)
        }).fold(0.85_f32, f32::max)
    }

    pub fn position(&self, axes: [[f32; 3]; 3], viewport: [f32; 2]) -> [f32; 3] {
        let distance = self.distance(axes, viewport);
        std::array::from_fn(|i| self.center[i] - axes[2][i] * distance)
    }
}

fn percentile(values: impl Iterator<Item = (f32, f32)>, fraction: f32) -> f32 {
    let mut values: Vec<_> = values.collect();
    values.sort_unstable_by(|(a, _), (b, _)| a.total_cmp(b));
    let target = fraction * values.iter().map(|(_, w)| w).sum::<f32>();
    let mut accumulated = 0.0;
    for (value, weight) in &values {
        accumulated += weight;
        if accumulated >= target {
            return *value;
        }
    }
    values[values.len() - 1].0
}

fn radius_squared(p: [f32; 4], center: [f32; 3]) -> f32 {
    (0..3).map(|i| (p[i] - center[i]).powi(2)).sum()
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
