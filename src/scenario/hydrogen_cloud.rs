use super::{black_holes::spin_axis, parameters::scenario_parameters, sampling::Random, Parameter, Scenario};
use crate::simulation::{Body, InitialScene, HYDROGEN_CLOUD};

pub(super) static SCENARIO: Scenario = Scenario {
    id: "hydrogen-cloud",
    description: "A rotating hydrogen cloud cools as it collapses and forms stars in dense pockets of gas.",
    options: "",
    camera_distance: 4.2,
    parameters: PARAMETERS,
    retention_radius: None,
    build,
};

scenario_parameters! {
    diffuse: usize = Parameter::count("Diffuse gas parcels", 524_000.0, 1000.0, 550_000.0, 10_000.0);
    knots: usize = Parameter::count("Number of dense knots", 32.0, 0.0, 40.0, 1.0);
    per_knot: usize = Parameter::count("Gas parcels per knot", 10_000.0, 100.0, 10_000.0, 500.0);
    mass: f32 = Parameter::number("Expected total cloud mass", 0.32768, 0.05, 0.60, 0.01);
    parcel_ratio: f32 = Parameter::number("Mean parcel mass (reference masses)", 0.02, 0.01, 0.04, 0.002);
    extent: f32 = Parameter::number("Initial cloud radius", 1.6, 1.0, 3.0, 0.1);
    rotation: f32 = Parameter::number("Rotation fraction", 0.75, 0.0, 1.0, 0.05);
    axis_yaw: f32 = Parameter::number("Rotation axis azimuth (°)", 73.0724869, -180.0, 180.0, 5.0);
    axis_pitch: f32 = Parameter::number("Rotation axis elevation (°)", 15.9159060, -90.0, 90.0, 5.0);
    core: f32 = Parameter::number("Rotation core scale", 0.65, 0.2, 1.5, 0.05);
    settling: usize = Parameter::choice("Gas settling", 1.0, &["Off", "On"]);
}

fn build(values: &[f64]) -> InitialScene {
    let s = Settings::read(values);
    let count = s.knots * s.per_knot + s.diffuse;
    let reference_mass = s.mass / (count as f32 * s.parcel_ratio);
    let mut scene = InitialScene::new(reference_mass, count);
    if s.settling != 0 {
        scene.enable_gas_settling();
    }
    let mut random = Random::new(0xa31c_7256);
    let reference_radius = scene.reference_radius();

    for _ in 0..s.diffuse {
        let radius = s.extent * random.unit().cbrt();
        let [x, y, z] = random.direction().map(|axis| axis * radius);
        let speed = 0.004 + 0.008 * random.unit();
        let velocity = random.direction().map(|axis| axis * speed);
        scene.bodies.push(parcel(&mut random, reference_mass, reference_radius, s.parcel_ratio, [x, 0.72 * y, z], velocity));
    }

    // Loose density knots give the cloud several places to collapse.
    for _ in 0..s.knots {
        let distance = (0.35 + random.unit().cbrt()) * (s.extent / 1.6);
        let [x, y, z] = random.direction().map(|axis| axis * distance);
        let center = [x, 0.72 * y, z];
        let drift_speed = 0.010 + 0.008 * random.unit();
        let drift = random.direction().map(|axis| axis * drift_speed);
        let extent = (0.08 + 0.09 * random.unit()) * (s.extent / 1.6);
        for _ in 0..s.per_knot {
            let radius = extent * random.unit().cbrt();
            let offset = random.direction();
            let position = std::array::from_fn(|axis| center[axis] + offset[axis] * radius);
            let motion = random.direction();
            let speed = 0.0008 + 0.0012 * random.unit();
            let velocity = std::array::from_fn(|axis| drift[axis] + motion[axis] * speed);
            scene.bodies.push(parcel(&mut random, reference_mass, reference_radius, s.parcel_ratio, position, velocity));
        }
    }
    let axis = spin_axis(s.axis_yaw, s.axis_pitch);
    for parcel in &mut scene.bodies {
        add_cloud_rotation(parcel, &s, axis);
    }
    scene.sky = random.sky(6000);
    scene
}

fn add_cloud_rotation(parcel: &mut Body, settings: &Settings, [a, b, c]: [f32; 3]) {
    let [x, y, z, _] = parcel.position_mass;
    let radius = (x * x + y * y + z * z).sqrt();
    let omega = settings.rotation * (settings.mass / radius.hypot(settings.core).powi(3)).sqrt();
    let tangent = [b * z - c * y, c * x - a * z, a * y - b * x];
    for (velocity, direction) in parcel.velocity_radius.iter_mut().zip(tangent) {
        *velocity += omega * direction;
    }
}

fn parcel(random: &mut Random, reference_mass: f32, reference_radius: f32, mean_ratio: f32, position: [f32; 3], velocity: [f32; 3]) -> Body {
    let mass_ratio = mean_ratio + 0.016 * (random.unit() - 0.5);
    let mass = mass_ratio * reference_mass;
    // Match the collision shader's radius for hydrogen clouds.
    let radius = reference_radius * (2.8 * mass_ratio.cbrt());
    let breakup_spin = 0.4 * mass * (mass * radius).sqrt();
    let angular_momentum = breakup_spin * (0.01 + 0.04 * random.unit());
    let mut body = Body::new(position, velocity, mass);
    body.kind = HYDROGEN_CLOUD;
    body.hydrogen = 1.0;
    body.base_radius = radius;
    body.velocity_radius[3] = radius;
    body.spin = random.direction().map(|axis| axis * angular_momentum);
    body.appearance = [1.0, 0.86, 0.74, 1.5 + 1.5 * random.unit()];
    body
}
