use super::{require_no_options, sampling::Random, Scenario};
use crate::simulation::{Body, InitialScene, HYDROGEN_CLOUD};

pub(super) static SCENARIO: Scenario = Scenario {
    id: "hydrogen-cloud",
    description: "A rotating hydrogen cloud cools as it collapses and forms stars in dense pockets of gas.",
    options: "",
    camera_distance: 4.2,
    initialize,
};

const KNOTS: usize = 32;
const PARCELS_PER_KNOT: usize = 10_000;
const DIFFUSE_PARCELS: usize = 524_000;
const PARCEL_COUNT: usize = KNOTS * PARCELS_PER_KNOT + DIFFUSE_PARCELS;
const MEAN_PARCEL_MASS_RATIO: f32 = 0.02;
const EXPECTED_CLOUD_MASS: f32 = 0.32768;
const ROTATION_AXIS: [f32; 3] = [0.28, 0.92, 0.274_226_2];
const ROTATION_FRACTION: f32 = 0.75;
const ROTATION_CORE: f32 = 0.65;
const REFERENCE_MASS: f32 = EXPECTED_CLOUD_MASS / (PARCEL_COUNT as f32 * MEAN_PARCEL_MASS_RATIO);

fn initialize(options: &[String]) -> Result<InitialScene, String> {
    require_no_options(SCENARIO.id, options)?;
    let mut scene = InitialScene::new(REFERENCE_MASS, PARCEL_COUNT);
    scene.enable_gas_settling();
    let mut random = Random::new(0xa31c_7256);
    let reference_radius = scene.reference_radius();

    for _ in 0..DIFFUSE_PARCELS {
        let radius = 1.6 * random.unit().cbrt();
        let [x, y, z] = random.direction().map(|axis| axis * radius);
        let speed = 0.004 + 0.008 * random.unit();
        let velocity = random.direction().map(|axis| axis * speed);
        scene.bodies.push(parcel(&mut random, reference_radius, [x, 0.72 * y, z], velocity));
    }

    // Loose density knots give the cloud several places to collapse.
    for _ in 0..KNOTS {
        let distance = 0.35 + 1.0 * random.unit().cbrt();
        let [x, y, z] = random.direction().map(|axis| axis * distance);
        let center = [x, 0.72 * y, z];
        let drift_speed = 0.010 + 0.008 * random.unit();
        let drift = random.direction().map(|axis| axis * drift_speed);
        let extent = 0.08 + 0.09 * random.unit();
        for _ in 0..PARCELS_PER_KNOT {
            let radius = extent * random.unit().cbrt();
            let offset = random.direction();
            let position = std::array::from_fn(|axis| center[axis] + offset[axis] * radius);
            let motion = random.direction();
            let speed = 0.0008 + 0.0012 * random.unit();
            let velocity = std::array::from_fn(|axis| drift[axis] + motion[axis] * speed);
            scene.bodies.push(parcel(&mut random, reference_radius, position, velocity));
        }
    }
    for parcel in &mut scene.bodies {
        add_cloud_rotation(parcel);
    }
    scene.sky = random.sky(6000);
    Ok(scene)
}

fn add_cloud_rotation(parcel: &mut Body) {
    let [x, y, z, _] = parcel.position_mass;
    let radius = (x * x + y * y + z * z).sqrt();
    let omega = ROTATION_FRACTION * (EXPECTED_CLOUD_MASS / radius.hypot(ROTATION_CORE).powi(3)).sqrt();
    let [a, b, c] = ROTATION_AXIS;
    let tangent = [b * z - c * y, c * x - a * z, a * y - b * x];
    for (velocity, direction) in parcel.velocity_radius.iter_mut().zip(tangent) {
        *velocity += omega * direction;
    }
}

fn parcel(random: &mut Random, reference_radius: f32, position: [f32; 3], velocity: [f32; 3]) -> Body {
    let mass_ratio = MEAN_PARCEL_MASS_RATIO + 0.016 * (random.unit() - 0.5);
    let mass = mass_ratio * REFERENCE_MASS;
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
