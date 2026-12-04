@group(0) @binding(0) var light: texture_2d<f32>;
@group(0) @binding(1) var hud_mask: texture_2d<f32>;

fn overlay(pixel: vec2<i32>, scene: vec3<f32>) -> vec3<f32> {
    let margin = 12;
    let mask_size = vec2<i32>(textureDimensions(hud_mask));
    let left = i32(textureDimensions(light).x) - margin - mask_size.x;
    let local = pixel - vec2(left, margin);
    if any(local < vec2(0)) || any(local >= mask_size) { return scene; }

    let mask = textureLoad(hud_mask, local, 0).rg;
    let background = scene * (1.0 - 0.76 * mask.g);
    return mix(background, vec3(0.72, 0.89, 1.0), mask.r);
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
    let srgb = overlay(vec2<i32>(pos.xy), clamp(0.55*sqrt(mapped) + 0.45*mapped, vec3(0.), vec3(1.)));
    // The output surface is sRGB, so convert our display values to linear first.
    let linear = select(srgb / 12.92, pow((srgb + 0.055) / 1.055, vec3(2.4)), srgb > vec3(0.04045));
    return vec4(linear, 1.0);
}
