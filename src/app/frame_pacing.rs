use std::time::{Duration, Instant};

const MAX_FRAME_GAP: Duration = Duration::from_millis(400);
const GPU_POLL_INTERVAL: Duration = Duration::from_millis(1);
const MIN_GPU_GAP: Duration = Duration::from_millis(2);
const MAX_GPU_GAP: Duration = Duration::from_millis(16);

pub(super) enum GpuPacing {
    Ready,
    Submitted(Instant),
    YieldUntil(Instant),
}

impl GpuPacing {
    pub fn wait_until(&mut self, now: Instant, idle: bool) -> Option<Instant> {
        if !idle { return Some(now + GPU_POLL_INTERVAL); }
        if let Self::Submitted(submitted) = *self {
            // Count the gap from observed completion, even when running flat out.
            let gap = (now.saturating_duration_since(submitted) / 4).clamp(MIN_GPU_GAP, MAX_GPU_GAP);
            *self = Self::YieldUntil(now + gap);
        }
        if let Self::YieldUntil(deadline) = *self {
            if now < deadline { return Some(deadline); }
        }
        *self = Self::Ready;
        None
    }

    pub fn submitted(&mut self, now: Instant) -> Instant {
        *self = Self::Submitted(now);
        now + GPU_POLL_INTERVAL
    }
}

pub(super) struct FramePacing {
    refresh: Duration,
    last_draw: Option<Instant>,
    steps_since_draw: u32,
}

impl FramePacing {
    pub fn new(refresh: Duration) -> Self {
        Self { refresh, last_draw: None, steps_since_draw: 0 }
    }

    pub fn next_draw(&self, now: Instant, multiplier: f32) -> Instant {
        let interval = self.refresh.mul_f64(f64::from(multiplier.sqrt().min(4.0)));
        self.last_draw.map_or(now, |last| last + interval)
    }

    pub fn draw_due(&self, now: Instant, multiplier: f32, step_ready: bool) -> bool {
        let Some(last) = self.last_draw else { return true; };
        let steps_per_frame = 1 + multiplier.log2().min(3.0) as u32;
        now >= self.next_draw(now, multiplier)
            && (!step_ready || self.steps_since_draw >= steps_per_frame || now - last >= MAX_FRAME_GAP)
    }

    pub fn stepped(&mut self) {
        self.steps_since_draw = self.steps_since_draw.saturating_add(1);
    }

    pub fn drew(&mut self, now: Instant) {
        self.last_draw = Some(now);
        self.steps_since_draw = 0;
    }

    pub fn redraw(&mut self) {
        self.last_draw = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_gap_starts_after_work_finishes() {
        let now = Instant::now();
        let mut gpu = GpuPacing::Submitted(now);
        let done = now + Duration::from_millis(20);
        assert_eq!(gpu.wait_until(now, false), Some(now + GPU_POLL_INTERVAL));
        let next = done + Duration::from_millis(5);
        assert_eq!(gpu.wait_until(done, true), Some(next));
        assert_eq!(gpu.wait_until(next - GPU_POLL_INTERVAL, true), Some(next));
        assert_eq!(gpu.wait_until(next, true), None);
        gpu = GpuPacing::Submitted(next);
        assert_eq!(gpu.wait_until(next, true), Some(next + MIN_GPU_GAP));
    }

    #[test]
    fn fast_forward_skips_draws_to_run_ready_steps() {
        let start = Instant::now();
        let mut pacing = FramePacing::new(Duration::from_millis(16));
        pacing.drew(start);
        let due = start + Duration::from_millis(64);
        pacing.stepped();
        assert!(pacing.draw_due(due, 1.0, true));
        assert!(!pacing.draw_due(due, 16.0, true));
        assert!(pacing.draw_due(due, 16.0, false));
        assert!(pacing.draw_due(start + MAX_FRAME_GAP, 16.0, true));
        for _ in 0..3 {
            pacing.stepped();
        }
        assert!(pacing.draw_due(due, 16.0, true));
        pacing.drew(due);
        assert!(!pacing.draw_due(due + Duration::from_millis(16), 16.0, false));
    }
}
