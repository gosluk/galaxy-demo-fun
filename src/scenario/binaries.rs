use super::{
    orbits::{barycentric, State},
    require_no_options,
    sampling::Random,
    Scenario,
};
use crate::simulation::{Body, InitialScene, SOFTENING};

pub(super) static STAR_HOLE: Scenario = Scenario {
    id: "star-hole-binary",
    description: "A massive white star orbits a jetting supermassive black hole.",
    options: "",
    camera_distance: 2.9,
    initialize: star_hole,
};

pub(super) static DOUBLE_HOLE: Scenario = Scenario {
    id: "double-hole-binary",
    description: "Two supermassive black holes orbit each other and fire jets along different axes.",
    options: "",
    camera_distance: 3.0,
    initialize: double_hole,
};

fn star_hole(options: &[String]) -> Result<InitialScene, String> {
    require_no_options(STAR_HOLE.id, options)?;
    let hole_mass = 1.0;
    let star_mass = 0.044;
    let [hole_orbit, star_orbit] = circular_orbit([hole_mass, star_mass], 1.25);
    let mut scene = jet_scene(0xf5d3_f282);
    let hole = spinning_hole(&scene, hole_orbit, hole_mass, [0.16, 0.97, 0.14]);
    let mut star = Body::new(star_orbit.position, star_orbit.velocity, star_mass);
    let radius = scene.star_radius(star_mass);
    star.velocity_radius[3] = radius;
    star.appearance = [1.0, 0.98, 0.92, 4.0];
    star.spin[2] = 0.25 * (0.4 * star_mass * radius) * (star_mass / radius).sqrt();
    scene.bodies.extend([hole, star]);
    Ok(scene)
}

fn double_hole(options: &[String]) -> Result<InitialScene, String> {
    require_no_options(DOUBLE_HOLE.id, options)?;
    let first_mass = 0.88;
    let second_mass = 0.64;
    let [first, second] = circular_orbit([first_mass, second_mass], 1.45);
    let mut scene = jet_scene(0x7cf7_b49a);
    let first = spinning_hole(&scene, first, first_mass, [-0.22, 0.96, 0.14]);
    let second = spinning_hole(&scene, second, second_mass, [0.66, 0.71, -0.23]);
    scene.bodies.extend([first, second]);
    Ok(scene)
}

fn jet_scene(seed: u64) -> InitialScene {
    let mut scene = InitialScene::new(0.0025, 2);
    scene.use_prominent_jets();
    scene.sky = Random::new(seed).sky(12_000);
    scene
}

fn spinning_hole(scene: &InitialScene, orbit: State, mass: f32, axis: [f32; 3]) -> Body {
    let radius = scene.capture_radius(mass);
    let mut hole = Body::new(orbit.position, orbit.velocity, mass);
    hole.velocity_radius[3] = -radius;
    let magnitude = 0.45 * (0.4 * mass * radius) * (mass / radius).sqrt();
    let [x, y, z] = axis;
    let scale = magnitude / x.hypot(y).hypot(z);
    hole.spin = [x * scale, y * scale, z * scale, 0.0];
    hole
}

fn circular_orbit(masses: [f32; 2], separation: f32) -> [State; 2] {
    // Relative speed in the softened gravity law used by gravity.wgsl.
    let omega = ((masses[0] + masses[1]) / separation.hypot(SOFTENING).powi(3)).sqrt();
    let speed = separation * omega;
    let (sin, cos) = 0.38_f32.sin_cos();
    barycentric(
        masses,
        State {
            position: [separation, 0.0, 0.0],
            velocity: [0.0, cos * speed, sin * speed],
        },
    )
}
