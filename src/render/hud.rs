#[derive(Default)]
pub struct LimitCaption {
    last_hit: Option<f32>,
    visible: bool,
}

impl LimitCaption {
    pub fn update(&mut self, time: f32, limited: bool) -> bool {
        let recently_limited = self.last_hit.is_some_and(|hit| time - hit < 0.8);
        if limited {
            // Require two nearby hits to ignore an isolated slow frame.
            self.visible |= recently_limited;
            self.last_hit = Some(time);
        } else if !recently_limited {
            self.visible = false;
        }
        self.visible
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Hud {
    glyphs: [[u32; 4]; 5],
    viewport: [u32; 2],
    length: u32,
    pad: u32,
}

impl Hud {
    pub fn new(viewport: [u32; 2], multiplier: f32, limited: bool, following: bool) -> Self {
        let follow = if following { "FOLLOW" } else { "" };
        let limit = if limited { "LIMIT" } else { "" };
        // Leave a slot for each caption so showing one never shifts the others.
        let label = format!("{follow:6} {limit:5} {:>6}", format_args!("{multiplier}x"));
        let mut glyphs = [[0; 4]; 5];
        for (i, glyph) in label.bytes().take(20).enumerate() {
            glyphs[i / 4][i % 4] = bitmap(glyph);
        }
        Self { glyphs, viewport, length: label.len().min(20) as u32, pad: 0 }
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
        b'F' => 0b111_100_110_100_100,
        b'O' => 0b111_101_101_101_111,
        b'W' => 0b101_101_111_111_101,
        b'I' => 0b111_010_010_010_111,
        b'M' => 0b101_111_111_101_101,
        b'T' => 0b111_010_010_010_010,
        _ => 0,
    }
}
