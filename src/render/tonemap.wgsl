@group(0) @binding(0) var light: texture_2d<f32>;
@group(0) @binding(1) var hud_mask: texture_2d<f32>;
@group(0) @binding(2) var ripples: texture_2d<f32>;

fn sample_scene(pixel: vec2<i32>, offset: vec2<f32>) -> vec3<f32> {
    if all(offset == vec2(0.0)) { return textureLoad(light, pixel, 0).rgb; }
    let last = vec2<i32>(textureDimensions(light)) - 1;
    let position = clamp(vec2<f32>(pixel) + clamp(offset, vec2(-12.0), vec2(12.0)), vec2(0.0), vec2<f32>(last));
    let lo = vec2<i32>(position);
    let hi = min(lo + 1, last);
    let part = fract(position);
    let a = mix(textureLoad(light, lo, 0).rgb, textureLoad(light, vec2(hi.x, lo.y), 0).rgb, part.x);
    let b = mix(textureLoad(light, vec2(lo.x, hi.y), 0).rgb, textureLoad(light, hi, 0).rgb, part.x);
    return mix(a, b, part.y);
}

fn overlay(pixel: vec2<i32>, scene: vec3<f32>) -> vec3<f32> {
    let margin = 12;
    let mask_size = vec2<i32>(textureDimensions(hud_mask));
    let left = i32(textureDimensions(light).x) - margin - mask_size.x;
    let local = pixel - vec2(left, margin);
    if any(local < vec2(0)) || any(local >= mask_size) { return scene; }

    let mask = textureLoad(hud_mask, local, 0).rg;
    let background = scene * (1.0 - 0.76 * mask.g);
    return mix(background, vec3(0.48, 0.77, 1.0), mask.r);
}

struct Out { @builtin(position) position: vec4<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
    var p = array<vec2<f32>, 3>(vec2(-1.,-1.), vec2(3.,-1.), vec2(-1.,3.));
    var out: Out; out.position = vec4(p[i], 0., 1.); return out;
}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(pos.xy);
    let ripple = textureLoad(ripples, pixel, 0);
    let scene = sample_scene(pixel, ripple.xy) +
        vec3(0.57, 0.085, 1.0) * min(ripple.z, 0.8) + vec3(0.29, 0.25, 1.0) * min(ripple.w, 0.8);
    let exposed = 1.25 * scene + vec3(0.0008, 0.0011, 0.0025);
    // Compress channels together to preserve color in bright cores and flashes.
    let peak = max(exposed.r, max(exposed.g, exposed.b));
    let mapped = exposed / (1.0 + peak);
    // The sRGB surface converts the composited linear values on store.
    return vec4(overlay(pixel, mapped), 1.0);
}
