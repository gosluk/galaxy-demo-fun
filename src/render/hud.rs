use crate::simulation::CollisionStats;
use ab_glyph::{point, Font, FontRef, Glyph, ScaleFont};

const WIDTH: u32 = 384;
const HEIGHT: u32 = 288;
const FONT: &[u8] = include_bytes!("fonts/OpenSans-Semibold.ttf");

#[derive(Default)]
pub struct LimitCaption {
    last_hit: Option<f32>,
    visible: bool,
}

impl LimitCaption {
    pub fn update(&mut self, time: f32, limited: bool) {
        let recently_limited = self.last_hit.is_some_and(|hit| time - hit < 0.8);
        if limited {
            // Require two nearby hits to ignore an isolated catch-up spike.
            self.visible |= recently_limited;
            self.last_hit = Some(time);
        } else if !recently_limited {
            self.visible = false;
        }
    }

    pub fn visible(&self) -> bool {
        self.visible
    }
}

#[derive(PartialEq)]
struct Caption {
    viewport: [u32; 2],
    multiplier: f32,
    limited: bool,
    following: bool,
    stars: u32,
    black_holes: u32,
    neutron_stars: u32,
    particles: u32,
    recent_collisions: u32,
}

pub(super) struct Hud {
    pub view: wgpu::TextureView,
    texture: wgpu::Texture,
    font: FontRef<'static>,
    pixels: Vec<u8>,
    last: Option<Caption>,
}

impl Hud {
    pub fn new(device: &wgpu::Device) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("HUD text and panel masks"),
            size: wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg8Unorm,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        Self {
            view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
            texture,
            font: FontRef::try_from_slice(FONT).expect("bundled Open Sans font"),
            pixels: vec![0; (WIDTH * HEIGHT * 2) as usize],
            last: None,
        }
    }

    pub fn update(
        &mut self, queue: &wgpu::Queue, viewport: [u32; 2], multiplier: f32,
        limited: bool, following: bool, stats: CollisionStats, recent_collisions: u32,
    ) {
        let caption = Caption {
            viewport, multiplier, limited, following,
            stars: stats.stars - stats.star_particles,
            black_holes: stats.black_holes,
            neutron_stars: stats.neutron_stars,
            particles: stats.star_particles + stats.gas_clouds,
            recent_collisions,
        };
        if self.last.as_ref() == Some(&caption) { return; }
        self.rasterize(&caption);
        queue.write_texture(
            self.texture.as_image_copy(),
            &self.pixels,
            wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(WIDTH * 2), rows_per_image: None },
            self.texture.size(),
        );
        self.last = Some(caption);
    }

    fn rasterize(&mut self, caption: &Caption) {
        let [width, height] = caption.viewport;
        let scale = (height as f32 / 1080.0).clamp(0.85, 1.6).min(width as f32 / 400.0);
        let em = scale * self.font.height_unscaled() / self.font.units_per_em().unwrap();
        let heading = self.font.as_scaled(20.0 * em);
        let detail = self.font.as_scaled(17.0 * em);
        let mut rows = vec![TextRun::new(&heading, &format!("{}x", caption.multiplier))];
        if caption.limited { rows.push(TextRun::new(&detail, "LIMIT")); }
        if caption.following { rows.push(TextRun::new(&detail, "FOLLOW")); }
        rows.extend([
            TextRun::new(&detail, &format!("{} Stars", caption.stars)),
            TextRun::new(&detail, &format!("{} Neutron Stars", caption.neutron_stars)),
            TextRun::new(&detail, &format!("{} Black Holes", caption.black_holes)),
            TextRun::new(&detail, &format!("{} Particles", caption.particles)),
            TextRun::new(&detail, &format!("{} Collisions 1s ago", caption.recent_collisions)),
        ]);

        let padding = (8.0 * scale).ceil();
        let top = (padding + heading.ascent()).ceil();
        let line_height = (18.5 * scale).ceil();
        let text_width = rows.iter().map(|row| row.width).fold(0.0, f32::max);
        let panel_width = (text_width + 2.0 * padding).ceil();
        let panel_height = (top + (rows.len() - 1) as f32 * line_height - detail.descent() + padding).ceil();

        self.pixels.fill(0);
        // The panel is aligned to the texture's right edge. R holds glyph coverage and G the panel mask.
        for y in 0..(panel_height as u32).min(HEIGHT) {
            for x in WIDTH.saturating_sub(panel_width as u32)..WIDTH {
                self.pixels[((y * WIDTH + x) * 2 + 1) as usize] = 255;
            }
        }
        let right = WIDTH as f32 - padding;
        for (index, row) in rows.into_iter().enumerate() {
            row.draw(&self.font, &mut self.pixels, right, top + index as f32 * line_height);
        }
    }
}

struct TextRun {
    glyphs: Vec<Glyph>,
    width: f32,
}

impl TextRun {
    fn new<F: Font>(font: &impl ScaleFont<F>, text: &str) -> Self {
        let mut glyphs: Vec<Glyph> = Vec::with_capacity(text.len());
        let mut width = 0.0;
        for character in text.chars() {
            let id = font.glyph_id(character);
            if let Some(previous) = glyphs.last() {
                width += font.kern(previous.id, id);
            }
            glyphs.push(id.with_scale_and_position(font.scale(), point(width, 0.0)));
            width += font.h_advance(id);
        }
        Self { glyphs, width }
    }

    fn draw(self, font: &FontRef<'static>, pixels: &mut [u8], right: f32, baseline: f32) {
        for mut glyph in self.glyphs {
            glyph.position.x += right - self.width;
            glyph.position.y = baseline;
            let Some(outline) = font.outline_glyph(glyph) else { continue; };
            let bounds = outline.px_bounds();
            outline.draw(|x, y, coverage| {
                let x = bounds.min.x as i32 + x as i32;
                let y = bounds.min.y as i32 + y as i32;
                if (0..WIDTH as i32).contains(&x) && (0..HEIGHT as i32).contains(&y) {
                    let value = &mut pixels[((y as u32 * WIDTH + x as u32) * 2) as usize];
                    *value = (*value).max((255.0 * coverage).round() as u8);
                }
            });
        }
    }
}
