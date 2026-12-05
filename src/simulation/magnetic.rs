// Four ranked candidates per hash bucket. Match magnetic_grid.wgsl.
pub(super) const SOURCE_SLOTS: u32 = 16_384 * 4;

#[derive(Clone, Copy, Default)]
pub(super) struct MagneticSettings {
    pub strength: f32,
    pub reference_mass: f32,
}
