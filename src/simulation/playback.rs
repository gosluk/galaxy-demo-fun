use std::time::Duration;

use super::DT;

const PLAYBACK_RATE: f64 = 0.48;
const MAX_BACKLOG: f64 = 2.0 * DT;

#[derive(Default)]
pub struct Playback {
    credit: f64,
}

impl Playback {
    pub fn accrue(&mut self, elapsed: Duration, multiplier: f32) -> bool {
        let requested = self.credit + elapsed.as_secs_f64() * PLAYBACK_RATE * f64::from(multiplier);
        // Keep enough work ready to use the GPU when it frees up, while
        // bounding the catch-up after a stall or a very high speed request.
        self.credit = requested.min(MAX_BACKLOG);
        requested > MAX_BACKLOG
    }

    pub fn step_ready(&self) -> bool {
        self.credit >= DT
    }

    pub fn take_step(&mut self) {
        debug_assert!(self.step_ready());
        self.credit -= DT;
    }

    pub fn until_step(&self, multiplier: f32) -> Duration {
        let seconds = (DT - self.credit).max(0.0) / (PLAYBACK_RATE * f64::from(multiplier));
        Duration::from_secs_f64(seconds)
    }

    pub fn prediction(&self) -> f32 {
        self.credit.min(DT) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faster_playback_earns_more_steps_without_needing_a_draw() {
        let mut playback = Playback::default();
        let elapsed = Duration::from_millis(20);
        assert!(!playback.accrue(elapsed, 1.0));
        assert!(!playback.step_ready());
        assert!(!playback.accrue(elapsed, 4.0));
        assert!(playback.step_ready());
        playback.take_step();
        assert!(!playback.step_ready());
        assert!(playback.prediction() > 0.0);
    }

    #[test]
    fn saturation_discards_only_excess_credit_and_bounds_prediction() {
        let mut playback = Playback::default();
        assert!(playback.accrue(Duration::from_secs(1), 65536.0));
        assert_eq!(playback.prediction(), DT as f32);
        for _ in 0..2 {
            assert!(playback.step_ready());
            playback.take_step();
        }
        assert!(!playback.step_ready());
        assert_eq!(playback.until_step(1.0), Duration::from_secs_f64(DT / PLAYBACK_RATE));
    }
}
