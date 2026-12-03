@group(0) @binding(0) var light: texture_2d<f32>;
struct Out { @builtin(position) position: vec4<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
    var p = array<vec2<f32>, 3>(vec2(-1.,-1.), vec2(3.,-1.), vec2(-1.,3.));
    var out: Out; out.position = vec4(p[i], 0., 1.); return out;
}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let v = textureLoad(light, vec2<i32>(pos.xy), 0).rgb + vec3(0.002, 0.003, 0.012);
    let lum = dot(v, vec3(0.2126, 0.7152, 0.0722));
    let mapped = v * (0.8 / (1.0 + lum * 0.8));
    let srgb = clamp(0.55*sqrt(mapped) + 0.45*mapped, vec3(0.), vec3(1.));
    // The output surface is sRGB, so convert our display values to linear first.
    let linear = select(srgb / 12.92, pow((srgb + 0.055) / 1.055, vec3(2.4)), srgb > vec3(0.04045));
    return vec4(linear, 1.0);
}
