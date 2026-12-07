// Each negative lifetime occupies one of four separated ranges. Zero is vacant.
const SUPERNOVA_WAVE = 0u;
const PRESSURE_WAVE = 1u;
const HOLE_MERGER_WAVE = 2u;
const NEUTRON_MERGER_WAVE = 3u;
const WAVE_TIME = 1.4;
const LOCAL_EFFECT_RADIUS = 1.0;
const GREEN_FLASH_OFFSET = 2.0;

const CARTESIAN_MERGER_SLOTS = 16u;
const CLOSED_SHOCK_SLOTS = 4u * 128u;
const CLOSED_MERGERS_PER_STEP = 2u;
const CLOSED_MERGER_STEPS = 64u;
const CLOSED_MERGER_CLASS_SLOTS = CLOSED_MERGERS_PER_STEP * CLOSED_MERGER_STEPS;

fn wave_kind(encoded: f32) -> u32 {
    return u32(-encoded * 0.5);
}

fn wave_life(encoded: f32) -> f32 {
    return -encoded - f32(wave_kind(encoded) * 2u);
}

fn wave_stamp(kind: u32, life: f32) -> f32 {
    return select(0.0, -(f32(kind * 2u) + life), life > 0.0);
}
