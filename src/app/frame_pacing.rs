use std::time::{Duration, Instant};

const MAX_FRAME_GAP: Duration = Duration::from_millis(400);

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
