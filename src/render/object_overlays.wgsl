@group(0) @binding(1) var<storage, read> overlay_bodies: array<Body>;

struct OverlayVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) color: vec4<f32>,
}

const HIDDEN_OVERLAY = OverlayVertex(vec4(2.0, 2.0, 0.0, 1.0), vec4(0.0));
// Each vertex range in object_overlays.rs starts at the previous glyph's end.
const SPIN_START = 6u;
const MAGNETIC_START = 12u;
const DIPOLE_SEGMENTS = 8u;
const VELOCITY_LOOKAHEAD = 0.15; // Simulated seconds, independent of playback speed.

fn overlay_point(view: vec3<f32>) -> vec4<f32> {
    return vec4(view.xy * p.clip_per_unit * vec2(1.0, -1.0), view.z - BODY_NEAR_PLANE, view.z);
}

fn vector_arrow(
    vertex: u32, start: vec3<f32>, displacement: vec3<f32>, color: vec4<f32>,
) -> OverlayVertex {
    let tail = overlay_point(start);
    let tip = overlay_point(start + displacement);
    if vertex == 0u { return OverlayVertex(tail, color); }
    if vertex == 1u { return OverlayVertex(tip, color); }
    // Let the GPU clip the shaft crossing the near plane. Its tip is offscreen.
    if tip.w <= BODY_NEAR_PLANE { return HIDDEN_OVERLAY; }
    if (vertex & 1u) == 0u { return OverlayVertex(tip, color); }

    let tip_ndc = tip.xy / tip.w;
    let shaft = (tip_ndc - tail.xy / tail.w) * (0.5 * p.viewport);
    let screen_length = length(shaft);
    if screen_length < 0.5 { return OverlayVertex(tip, color); }
    let axis = shaft / screen_length;
    let side = select(-1.0, 1.0, vertex == 3u);
    let head = min(4.0, 0.33 * screen_length);
    let wing = head * (-axis + 0.55 * side * vec2(-axis.y, axis.x));
    return OverlayVertex(vec4((tip_ndc + 2.0 * wing / p.viewport) * tip.w, tip.zw), color);
}

fn spin_arrow(vertex: u32, body: Body, start: vec3<f32>) -> OverlayVertex {
    let magnitude = length(body.spin);
    if magnitude <= 1e-30 { return HIDDEN_OVERLAY; }
    var radius = abs(body.velocity_radius.w);
    if body.kind == NEUTRON { radius = body.base_radius; }
    var breakup = breakup_angular_momentum(body.position_mass.w, radius);
    if body.kind == BLACK_HOLE { breakup = black_hole_spin_limit(body.position_mass.w, body.base_radius); }
    let strength = log2(1.0 + magnitude / max(breakup, 1e-30));
    let arm = 0.09 * strength / (1.0 + strength);
    return vector_arrow(
        vertex, start, world_to_view(body.spin * (arm / magnitude)), vec4(1.0, 0.43, 0.055, 0.70),
    );
}

fn magnetic_loop(vertex: u32, body: Body, start: vec3<f32>) -> OverlayVertex {
    if p.magnetic_strength <= 0.0 || body.velocity_radius.w == 0.0 { return HIDDEN_OVERLAY; }

    var strength = compact_field_strength(body);
    if body.kind == BURNING { strength = spin_fraction(body, body.base_radius); }
    if strength <= 0.0 { return HIDDEN_OVERLAY; }

    let scaled = log2(1.0 + strength * p.magnetic_strength);
    let visibility = scaled / (1.0 + scaled);
    let radius = 0.24 * visibility;
    let axis = world_to_view(spin_axis(body));
    // Rotate the meridian about the dipole axis so the lobes face the viewer.
    let across = cross(vec3(0.0, 0.0, 1.0), axis);
    let side = normalize(select(vec3(1.0, 0.0, 0.0), across, dot(across, across) > 1e-8));
    let lobe = select(-1.0, 1.0, vertex < 2u * DIPOLE_SEGMENTS);
    let point = (vertex / 2u) % DIPOLE_SEGMENTS + (vertex & 1u);
    var offset = vec3(0.0);
    if point > 0u && point < DIPOLE_SEGMENTS {
        let theta = 3.14159265 * f32(point) / f32(DIPOLE_SEGMENTS);
        let sine = sin(theta);
        var meridian = side;
        if body.kind == BLACK_HOLE {
            let twist = black_hole_field_twist(body) * cos(theta);
            meridian = cos(twist) * side + sin(twist) * cross(axis, side);
        }
        // Dipole field lines follow r = max_r * sin(theta)^2.
        offset = radius * sine * sine * (cos(theta) * axis + lobe * sine * meridian);
    }
    return OverlayVertex(overlay_point(start + offset), vec4(0.91, 0.18, 1.0, 0.70 * visibility));
}

@vertex
fn vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> OverlayVertex {
    let body = overlay_bodies[instance];
    if body.position_mass.w <= 0.0 { return HIDDEN_OVERLAY; }
    let start = world_to_view(predicted_body_offset(body));
    if start.z <= BODY_NEAR_PLANE { return HIDDEN_OVERLAY; }
    if vertex < SPIN_START {
        let velocity = body.velocity_radius.xyz;
        if all(velocity == vec3(0.0)) { return HIDDEN_OVERLAY; }
        // The dark-matter halo also moves, so draw its arrows faintly.
        let opacity = select(0.12, 0.60, body.velocity_radius.w != 0.0);
        return vector_arrow(
            vertex, start, world_to_view(velocity * VELOCITY_LOOKAHEAD), vec4(0.04, 0.95, 0.83, opacity),
        );
    }
    if vertex < MAGNETIC_START { return spin_arrow(vertex - SPIN_START, body, start); }
    return magnetic_loop(vertex - MAGNETIC_START, body, start);
}

@fragment
fn fs(in: OverlayVertex) -> @location(0) vec4<f32> {
    return in.color;
}
