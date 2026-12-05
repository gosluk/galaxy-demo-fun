use crate::simulation::CollisionStats;
use ab_glyph::{point, Font, FontRef, Glyph, ScaleFont};

const WIDTH: u32 = 768;
const HEIGHT: u32 = 160;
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
            stars: stats.stars, black_holes: stats.black_holes, neutron_stars: stats.neutron_stars, recent_collisions,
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
        let heading = self.font.as_scaled(22.0 * em);
        let detail = self.font.as_scaled(19.0 * em);
        let speed = TextRun::new(&heading, &format!("{}x", caption.multiplier));
        let limit = TextRun::new(&heading, "LIMIT");
        let follow = TextRun::new(&heading, "FOLLOW");
        let population = TextRun::new(&detail, &format!(
            "{} Stars, {} Neutron Stars, {} Black Holes", caption.stars, caption.neutron_stars, caption.black_holes,
        ));
        let collisions = TextRun::new(&detail, &format!("{} Collisions 1s ago", caption.recent_collisions));

        let padding = (8.0 * scale).ceil();
        let gap = 10.0 * scale;
        let speed_slot = TextRun::new(&heading, "65536x").width;
        let heading_width = follow.width + gap + limit.width + gap + speed_slot.max(speed.width);
        let panel_width = (heading_width.max(population.width).max(collisions.width) + 2.0 * padding).ceil();
        let top = (padding + heading.ascent()).ceil();
        let middle = (top + 26.0 * scale).round();
        let bottom = (middle + 24.0 * scale).round();
        let panel_height = (bottom - detail.descent() + padding).ceil();

        self.pixels.fill(0);
        // The panel is aligned to the texture's right edge. R holds glyph coverage and G the panel mask.
        for y in 0..(panel_height as u32).min(HEIGHT) {
            for x in WIDTH.saturating_sub(panel_width as u32)..WIDTH {
                self.pixels[((y * WIDTH + x) * 2 + 1) as usize] = 255;
            }
        }
        let right = WIDTH as f32 - padding;
        let limit_right = right - speed_slot.max(speed.width) - gap;
        let follow_right = limit_right - limit.width - gap;
        speed.draw(&self.font, &mut self.pixels, right, top);
        if caption.limited {
            limit.draw(&self.font, &mut self.pixels, limit_right, top);
        }
        if caption.following {
            follow.draw(&self.font, &mut self.pixels, follow_right, top);
        }
        population.draw(&self.font, &mut self.pixels, right, middle);
        collisions.draw(&self.font, &mut self.pixels, right, bottom);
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
