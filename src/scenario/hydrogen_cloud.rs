use super::{black_holes::spin_axis, parameters::scenario_parameters, sampling::Random, Parameter, Scenario};
use crate::simulation::{Body, InitialScene, HYDROGEN_CLOUD};

pub(super) static SCENARIO: Scenario = Scenario {
    id: "hydrogen-cloud",
    description: "A rotating hydrogen cloud cools as it collapses and forms stars in dense pockets of gas.",
    options: "[--particles <count>] (default: 844000)",
    camera_distance: 4.2,
    parameters: PARAMETERS,
    retention_radius: None,
    build,
};

scenario_parameters! {
    particles: usize = Parameter::unbounded_count("Starting particles", 844_000.0, 1.0, 10_000.0).flag("--particles");
    mass: f32 = Parameter::number("Expected total cloud mass", 0.32768, 0.05, 0.60, 0.01);
    parcel_ratio: f32 = Parameter::number("Mean parcel mass (reference masses)", 0.02, 0.01, 0.04, 0.002);
    extent: f32 = Parameter::number("Initial cloud radius", 1.6, 1.0, 3.0, 0.1);
    rotation: f32 = Parameter::number("Rotation fraction", 0.75, 0.0, 1.0, 0.05);
    axis_yaw: f32 = Parameter::number("Rotation axis azimuth (°)", 73.0724869, -180.0, 180.0, 5.0);
    axis_pitch: f32 = Parameter::number("Rotation axis elevation (°)", 15.9159060, -90.0, 90.0, 5.0);
    core: f32 = Parameter::number("Rotation core scale", 0.65, 0.2, 1.5, 0.05);
    settling: usize = Parameter::choice("Gas settling", 1.0, &["Off", "On"]);
}

// Preserve the original diffuse/dense mix without overflowing large counts.
fn distribution(count: usize) -> (usize, usize, usize) {
    let dense = count / 211 * 80 + count % 211 * 80 / 211;
    (count - dense, dense, dense.min(32))
}

pub(super) fn startup_error(values: &[f64]) -> Option<&'static str> {
    // Input has no configured maximum; packed GPU collision indices do.
    // Check before allocating or sampling an unsupported cloud.
    (values[0] >= crate::simulation::INITIAL_BODY_SLOT_LIMIT as f64)
        .then_some("Starting particles exceeds GPU collision capacity")
}

fn build(values: &[f64]) -> InitialScene {
    let s = Settings::read(values);
    let count = s.particles;
    let (diffuse, dense, knots) = distribution(count);
    let reference_mass = s.mass / (count as f32 * s.parcel_ratio);
    let mut scene = InitialScene::new(reference_mass, count);
    if s.settling != 0 {
        scene.enable_gas_settling();
    }
    let mut random = Random::new(0xa31c_7256);
    let reference_radius = scene.reference_radius();

    for _ in 0..diffuse {
        let radius = s.extent * random.unit().cbrt();
        let [x, y, z] = random.direction().map(|axis| axis * radius);
        let speed = 0.004 + 0.008 * random.unit();
        let velocity = random.direction().map(|axis| axis * speed);
        scene.bodies.push(parcel(&mut random, reference_mass, reference_radius, s.parcel_ratio, [x, 0.72 * y, z], velocity));
    }

    // Loose density knots give the cloud several places to collapse.
    for knot in 0..knots {
        let distance = (0.35 + random.unit().cbrt()) * (s.extent / 1.6);
        let [x, y, z] = random.direction().map(|axis| axis * distance);
        let center = [x, 0.72 * y, z];
        let drift_speed = 0.010 + 0.008 * random.unit();
        let drift = random.direction().map(|axis| axis * drift_speed);
        let extent = (0.08 + 0.09 * random.unit()) * (s.extent / 1.6);
        let per_knot = dense / knots + usize::from(knot < dense % knots);
        for _ in 0..per_knot {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starting_count_derives_exact_populations_and_balances_knots() {
        assert_eq!(distribution(844_000), (524_000, 320_000, 32));
        for count in [1, 2, 3, 97, 1_003, 12_345, usize::MAX] {
            let (diffuse, dense, knots) = distribution(count);
            assert_eq!(diffuse + dense, count);
            assert!(knots <= 32 && knots <= dense);
            if knots != 0 {
                let populations: Vec<_> = (0..knots)
                    .map(|knot| dense / knots + usize::from(knot < dense % knots)).collect();
                assert_eq!(populations.iter().sum::<usize>(), dense);
                assert!(populations.iter().max().unwrap() - populations.iter().min().unwrap() <= 1);
            }
        }
        for count in [1, 2, 97, 1_003] {
            let mut values = SCENARIO.defaults();
            values[0] = count as f64;
            let scene = SCENARIO.initial_scene(&values).unwrap();
            assert_eq!(scene.bodies.len(), count);
            assert!(scene.bodies.iter().all(|b| b.kind == HYDROGEN_CLOUD
                && b.position_mass.iter().all(|x| x.is_finite())
                && b.velocity_radius.iter().all(|x| x.is_finite())));
        }
    }

    #[test]
    fn unbounded_input_validates_numbers_and_rejects_unsupported_launches_safely() {
        let spec = PARAMETERS[0];
        assert!(spec.accepts(10_000_000.0));
        for value in [0.0, -1.0, 1.5, f64::INFINITY, f64::NAN, usize::MAX as f64] {
            assert!(!spec.accepts(value));
        }
        let mut values = SCENARIO.launch_values(&["--particles".into(), "2000000".into()]).unwrap();
        assert_eq!(values[0], 2_000_000.0);
        assert!(startup_error(&values).is_none());
        for count in [crate::simulation::INITIAL_BODY_SLOT_LIMIT - 1, crate::simulation::INITIAL_BODY_SLOT_LIMIT] {
            values[0] = count as f64;
            assert_eq!(startup_error(&values).is_some(), count == crate::simulation::INITIAL_BODY_SLOT_LIMIT);
        }
        values[0] = 10_000_000.0;
        assert!(SCENARIO.initial_scene(&values).err().unwrap().contains("GPU collision capacity"));
    }
}
