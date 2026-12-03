#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Hud {
    glyphs: [[u32; 4]; 4],
    viewport: [u32; 2],
    length: u32,
    pad: u32,
}

impl Hud {
    pub fn new(viewport: [u32; 2], multiplier: f32, limited: bool) -> Self {
        let label = format!("{multiplier}x{}", if limited { " LIMIT" } else { "" });
        let mut glyphs = [[0; 4]; 4];
        for (i, glyph) in label.bytes().take(16).enumerate() {
            glyphs[i / 4][i % 4] = bitmap(glyph);
        }
        Self { glyphs, viewport, length: label.len().min(16) as u32, pad: 0 }
    }
}

// Five rows of three pixels, ordered from top left.
fn bitmap(glyph: u8) -> u32 {
    match glyph {
        b'0' => 0b111_101_101_101_111,
        b'1' => 0b010_110_010_010_111,
        b'2' => 0b111_001_111_100_111,
        b'3' => 0b111_001_111_001_111,
        b'4' => 0b101_101_111_001_001,
        b'5' => 0b111_100_111_001_111,
        b'6' => 0b111_100_111_101_111,
        b'7' => 0b111_001_010_010_010,
        b'8' => 0b111_101_111_101_111,
        b'9' => 0b111_101_111_001_111,
        b'.' => 0b000_000_000_000_010,
        b'x' => 0b000_101_010_101_000,
        b'L' => 0b100_100_100_100_111,
        b'I' => 0b111_010_010_010_111,
        b'M' => 0b101_111_111_101_101,
        b'T' => 0b111_010_010_010_010,
        _ => 0,
    }
}
