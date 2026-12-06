// Mirrored by GpuBody and GpuState in gpu.rs. Rendering reads the same slots.
struct ClosedState {
    activity: f32,
    kind: f32,
    style: u32,
    // Black-hole burst state, or packed heat and contact history for gas/ejecta.
    auxiliary: u32,
}
struct ClosedBody {
    at: vec4<f32>,
    velocity: vec4<f32>,
    spin: vec4<f32>,
    // Mass, contact radius, base (physical) radius, hydrogen fraction.
    material: vec4<f32>,
    state: ClosedState,
}

fn pack_style(style: vec4<f32>) -> u32 {
    let bytes = vec4<u32>(round(clamp(style * vec4(255.0, 255.0, 255.0, 16.0), vec4(0.0), vec4(255.0))));
    return bytes.x | bytes.y << 8u | bytes.z << 16u | bytes.w << 24u;
}

fn unpack_style(style: u32) -> vec4<f32> {
    let bytes = vec4(style, style >> 8u, style >> 16u, style >> 24u) & vec4(255u);
    return vec4<f32>(bytes) / vec4(255.0, 255.0, 255.0, 16.0);
}
