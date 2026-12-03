@group(0) @binding(0) var light: texture_2d<f32>;

struct Hud {
    glyphs: array<vec4<u32>, 4>,
    viewport: vec2<u32>,
    count: u32,
}
@group(0) @binding(1) var<uniform> hud: Hud;

fn overlay(pixel: vec2<u32>, scene: vec3<f32>) -> vec3<f32> {
    let scale = clamp(hud.viewport.y / 360u, 2u, 6u);
    let margin = 4u * scale;
    let padding = 2u * scale;
    let width = (hud.count * 4u - 1u) * scale + 2u * padding;
    let height = 5u * scale + 2u * padding;
    if hud.viewport.x < width + margin || pixel.y < margin || pixel.y >= margin + height {
        return scene;
    }
    let left = hud.viewport.x - width - margin;
    if pixel.x < left || pixel.x >= left + width { return scene; }

    let background = scene * 0.24;
    let local = vec2<i32>(pixel) - vec2<i32>(i32(left + padding), i32(margin + padding));
    if any(local < vec2(0)) { return background; }
    let coord = vec2<u32>(local) / scale;
    let index = coord.x / 4u;
    let column = coord.x % 4u;
    if index >= hud.count || column >= 3u || coord.y >= 5u { return background; }
    let glyph = hud.glyphs[index / 4u][index % 4u];
    let bit = 14u - (coord.y * 3u + column);
    return select(background, vec3(0.72, 0.89, 1.0), ((glyph >> bit) & 1u) != 0u);
}

struct Out { @builtin(position) position: vec4<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
    var p = array<vec2<f32>, 3>(vec2(-1.,-1.), vec2(3.,-1.), vec2(-1.,3.));
    var out: Out; out.position = vec4(p[i], 0., 1.); return out;
}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let v = textureLoad(light, vec2<i32>(pos.xy), 0).rgb + vec3(0.002, 0.003, 0.012);
    let lum = dot(v, vec3(0.2126, 0.7152, 0.0722));
    let mapped = v * (0.8 / (1.0 + lum * 0.8));
    let srgb = overlay(vec2<u32>(pos.xy), clamp(0.55*sqrt(mapped) + 0.45*mapped, vec3(0.), vec3(1.)));
    // The output surface is sRGB, so convert our display values to linear first.
    let linear = select(srgb / 12.92, pow((srgb + 0.055) / 1.055, vec3(2.4)), srgb > vec3(0.04045));
    return vec4(linear, 1.0);
}
