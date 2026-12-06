use crate::simulation::CollisionStats;
use std::{collections::VecDeque, sync::mpsc};

const SAMPLE_INTERVAL: f32 = 0.1;

struct RecentCollisions {
    samples: VecDeque<(f32, u32)>,
}

impl RecentCollisions {
    fn new() -> Self {
        Self { samples: VecDeque::from([(0.0, 0)]) }
    }

    fn record(&mut self, time: f32, total: u32) -> u32 {
        self.samples.push_back((time, total));
        // Retain the last sample at or before the start of the trailing second.
        while self.samples.get(1).is_some_and(|sample| sample.0 <= time - 1.0) {
            self.samples.pop_front();
        }
        total.wrapping_sub(self.samples[0].1)
    }
}

pub(super) struct Telemetry {
    buffer: wgpu::Buffer,
    pending: Option<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    requested_at: f32,
    stats: CollisionStats,
    history: RecentCollisions,
    recent: u32,
}

impl Telemetry {
    pub fn new(device: &wgpu::Device, stats: CollisionStats) -> Self {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("HUD statistics readback"),
            size: std::mem::size_of::<CollisionStats>() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self {
            buffer, pending: None, requested_at: -SAMPLE_INTERVAL, stats,
            history: RecentCollisions::new(), recent: 0,
        }
    }

    pub fn latest(&mut self) -> (CollisionStats, u32) {
        if let Some(pending) = &self.pending {
            match pending.try_recv() {
                Ok(Ok(())) => {
                    let data = self.buffer.slice(..).get_mapped_range();
                    self.stats = bytemuck::pod_read_unaligned(&data);
                    drop(data);
                    self.buffer.unmap();
                    self.recent = self.history.record(self.requested_at, self.stats.resolved);
                    self.pending = None;
                }
                Ok(Err(_)) | Err(mpsc::TryRecvError::Disconnected) => self.pending = None,
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        (self.stats, self.recent)
    }

    pub fn record_if_due(&mut self, time: f32, stats: CollisionStats) {
        if time - self.requested_at >= SAMPLE_INTERVAL {
            self.requested_at = time;
            self.stats = stats;
            self.recent = self.history.record(time, stats.resolved);
        }
    }

    pub fn target_if_due(&self, time: f32) -> Option<&wgpu::Buffer> {
        (self.pending.is_none() && time - self.requested_at >= SAMPLE_INTERVAL).then_some(&self.buffer)
    }

    pub fn map(&mut self, time: f32) {
        let (sender, receiver) = mpsc::channel();
        self.buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.pending = Some(receiver);
        self.requested_at = time;
    }
}

#[cfg(test)]
mod tests {
    use super::RecentCollisions;

    #[test]
    fn collisions_age_out_of_the_trailing_second() {
        let mut history = RecentCollisions::new();
        assert_eq!(history.record(0.25, 2), 2);
        assert_eq!(history.record(0.75, 5), 5);
        assert_eq!(history.record(1.25, 6), 4);
        assert_eq!(history.record(1.75, 6), 1);
        assert_eq!(history.record(2.25, 6), 0);
    }
}
