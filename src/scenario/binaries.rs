use super::{
    black_holes::{select_jets, spin_axis, spinning_hole, JET_PROFILES},
    orbits::{barycentric, State},
    parameters::scenario_parameters,
    sampling::Random,
    Parameter, Scenario,
};
use crate::simulation::{Body, InitialScene, SOFTENING};

pub(super) static STAR_HOLE: Scenario = Scenario {
    id: "star-hole-binary",
    description: "A massive white star orbits a jetting supermassive black hole.",
    options: "",
    camera_distance: 2.9,
    parameters: star_settings::PARAMETERS,
    retention_radius: None,
    build: star_hole,
};

pub(super) static DOUBLE_HOLE: Scenario = Scenario {
    id: "double-hole-binary",
    description: "Two supermassive black holes orbit each other and fire jets along different axes.",
    options: "",
    camera_distance: 3.0,
    parameters: double_settings::PARAMETERS,
    retention_radius: None,
    build: double_hole,
};

mod star_settings {
    use super::{scenario_parameters, Parameter, JET_PROFILES};

    scenario_parameters! {
    hole_mass: f32 = Parameter::number("Black hole mass", 1.0, 0.15, 2.0, 0.05);
        star_mass: f32 = Parameter::number("Star mass", 0.044, 0.0025, 0.05, 0.0025);
        separation: f32 = Parameter::number("Orbital separation", 1.25, 0.4, 3.0, 0.05);
        hole_spin: f32 = Parameter::number("Black hole spin fraction", 0.45, 0.0, 1.0, 0.05);
        star_spin: f32 = Parameter::number("Star breakup spin fraction", 0.25, 0.0, 1.0, 0.05);
        hole_yaw: f32 = Parameter::number("Jet axis azimuth (°)", 80.6334900, -180.0, 180.0, 5.0);
        hole_pitch: f32 = Parameter::number("Jet axis elevation (°)", 8.1047474, -90.0, 90.0, 5.0);
        jets: usize = Parameter::choice("Jet profile", 1.0, JET_PROFILES);
    }
}

mod double_settings {
    use super::{scenario_parameters, Parameter, JET_PROFILES};

    scenario_parameters! {
    first_mass: f32 = Parameter::number("First black hole mass", 0.88, 0.15, 2.0, 0.05);
        second_mass: f32 = Parameter::number("Second black hole mass", 0.64, 0.15, 2.0, 0.05);
        separation: f32 = Parameter::number("Orbital separation", 1.45, 0.4, 3.0, 0.05);
        first_spin: f32 = Parameter::number("First spin fraction", 0.45, 0.0, 1.0, 0.05);
        second_spin: f32 = Parameter::number("Second spin fraction", 0.45, 0.0, 1.0, 0.05);
        first_yaw: f32 = Parameter::number("First jet axis azimuth (°)", 102.9074087, -180.0, 180.0, 5.0);
        first_pitch: f32 = Parameter::number("First jet axis elevation (°)", 8.0903061, -90.0, 90.0, 5.0);
        second_yaw: f32 = Parameter::number("Second jet axis azimuth (°)", 47.0901592, -180.0, 180.0, 5.0);
        second_pitch: f32 = Parameter::number("Second jet axis elevation (°)", -13.3474587, -90.0, 90.0, 5.0);
        jets: usize = Parameter::choice("Jet profile", 1.0, JET_PROFILES);
    }
}

fn star_hole(values: &[f64]) -> InitialScene {
    let s = star_settings::Settings::read(values);
    let hole_mass = s.hole_mass;
    let star_mass = s.star_mass;
    let [hole_orbit, star_orbit] = circular_orbit([hole_mass, star_mass], s.separation);
    let mut scene = jet_scene(0xf5d3_f282, s.jets);
    let axis = spin_axis(s.hole_yaw, s.hole_pitch);
    let hole = spinning_hole(&scene, hole_orbit, hole_mass, axis, s.hole_spin);
    let mut star = Body::new(star_orbit.position, star_orbit.velocity, star_mass);
    scene.ignite(&mut star, crate::simulation::INITIAL_HYDROGEN);
    let radius = star.velocity_radius[3];
    star.appearance = [1.0, 0.98, 0.92, 4.0];
    star.spin[2] = s.star_spin * (0.4 * star_mass * radius) * (star_mass / radius).sqrt();
    scene.bodies.extend([hole, star]);
    scene
}

fn double_hole(values: &[f64]) -> InitialScene {
    let s = double_settings::Settings::read(values);
    let [first, second] = circular_orbit([s.first_mass, s.second_mass], s.separation);
    let mut scene = jet_scene(0x7cf7_b49a, s.jets);
    let first_axis = spin_axis(s.first_yaw, s.first_pitch);
    let second_axis = spin_axis(s.second_yaw, s.second_pitch);
    let first = spinning_hole(&scene, first, s.first_mass, first_axis, s.first_spin);
    let second = spinning_hole(&scene, second, s.second_mass, second_axis, s.second_spin);
    scene.bodies.extend([first, second]);
    scene
}

fn jet_scene(seed: u64, profile: usize) -> InitialScene {
    let mut scene = InitialScene::new(0.0025, 2);
    select_jets(&mut scene, profile);
    scene.sky = Random::new(seed).sky(12_000);
    scene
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
