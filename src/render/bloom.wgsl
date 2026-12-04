@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var linear_sampler: sampler;

struct Screen {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs(@builtin(vertex_index) index: u32) -> Screen {
    let uv = vec2(f32((index << 1u) & 2u), f32(index & 2u));
    return Screen(vec4(uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0), uv);
}

fn bright_sample(uv: vec2<f32>) -> vec3<f32> {
    let light = textureSampleLevel(source, linear_sampler, uv, 0.0).rgb;
    let peak = max(light.r, max(light.g, light.b));
    return light * smoothstep(0.12, 0.85, peak);
}

@fragment
fn extract(in: Screen) -> @location(0) vec4<f32> {
    // Four bilinear taps cover the source pixels of a quarter-resolution texel.
    let texel = 1.0 / vec2<f32>(textureDimensions(source));
    let light = bright_sample(in.uv + texel * vec2(-1.0, -1.0))
        + bright_sample(in.uv + texel * vec2(1.0, -1.0))
        + bright_sample(in.uv + texel * vec2(-1.0, 1.0))
        + bright_sample(in.uv + texel * vec2(1.0, 1.0));
    return vec4(0.25 * light, 1.0);
}

fn blur(uv: vec2<f32>, axis: vec2<f32>) -> vec4<f32> {
    let step = axis / vec2<f32>(textureDimensions(source));
    let near = step * (24.0 / 17.0);
    let far = step * 3.2;
    // Bilinear filtering combines the nine weights in five texture reads.
    let center = textureSampleLevel(source, linear_sampler, uv, 0.0).rgb;
    let inner = textureSampleLevel(source, linear_sampler, uv + near, 0.0).rgb
        + textureSampleLevel(source, linear_sampler, uv - near, 0.0).rgb;
    let outer = textureSampleLevel(source, linear_sampler, uv + far, 0.0).rgb
        + textureSampleLevel(source, linear_sampler, uv - far, 0.0).rgb;
    return vec4((13.0 * center + 17.0 * inner + 5.0 * outer) / 57.0, 1.0);
}

@fragment
fn blur_x(in: Screen) -> @location(0) vec4<f32> {
    return blur(in.uv, vec2(1.0, 0.0));
}

@fragment
fn blur_y(in: Screen) -> @location(0) vec4<f32> {
    return blur(in.uv, vec2(0.0, 1.0));
}
