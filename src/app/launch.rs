use crate::simulation_bounded::{valid_antipode, DEFAULT_ANTIPODE};
use crate::scenario::{Scenario, AVAILABLE, DEFAULT};
use crate::simulation::{StarRetention, DEFAULT_STAR_LIFETIME, MAX_STAR_LIFETIME};

#[derive(Clone, Copy)]
pub(super) struct Overrides {
    pub star_retention: Option<StarRetention>,
    pub star_lifetime: Option<f32>,
    pub magnetic_strength: Option<f32>,
    pub thermal_settling: bool,
}

pub(super) enum Launch {
    Help,
    ListScenarios,
    Run {
        scenario: Option<&'static Scenario>,
        antipode: Option<f64>,
        options: Vec<String>,
        star_retention: Option<StarRetention>,
        star_lifetime: Option<f32>,
        magnetic_strength: Option<f32>,
        thermal_settling: bool,
        black_hole_bursts: bool,
    },
}

impl Launch {
    pub(super) fn parse(args: impl IntoIterator<Item = String>) -> Result<Self, String> {
        let mut args = args.into_iter();
        let first = args.next();
        if let Some(command @ ("--help" | "-h" | "--list-scenarios")) = first.as_deref() {
            if args.next().is_some() {
                return Err(format!("{command} must be used on its own"));
            }
            return Ok(if command == "--list-scenarios" {
                Self::ListScenarios
            } else {
                Self::Help
            });
        }

        let mut scenario = None;
        let mut closed = false;
        let mut thermal_settling = false;
        let mut black_hole_bursts = false;
        let mut antipode = None;
        let mut options = Vec::new();
        let mut star_retention = None;
        let mut star_lifetime = None;
        let mut magnetic_strength = None;
        let mut args = first.into_iter().chain(args);
        while let Some(arg) = args.next() {
            if arg == "--scenario" {
                if scenario.is_some() {
                    return Err("--scenario can only be specified once".into());
                }
                let id = args
                    .next()
                    .filter(|id| !id.starts_with('-'))
                    .ok_or("--scenario requires a name")?;
                scenario = Some(
                    AVAILABLE
                        .iter()
                        .copied()
                        .find(|scenario| scenario.id == id)
                        .ok_or_else(|| {
                            format!("Unknown scenario {id:?}. Run galaxy --list-scenarios to see available scenarios.")
                        })?,
                );
            } else if arg == "--closed-universe" {
                if closed {
                    return Err("--closed-universe can only be specified once".into());
                }
                closed = true;
            } else if arg == "--thermal-settling" {
                if thermal_settling {
                    return Err("--thermal-settling can only be specified once".into());
                }
                thermal_settling = true;
            } else if arg == "--black-hole-bursts" {
                if black_hole_bursts {
                    return Err("--black-hole-bursts can only be specified once".into());
                }
                black_hole_bursts = true;
            } else if arg == "--antipode-distance" {
                if antipode.is_some() {
                    return Err("--antipode-distance can only be specified once".into());
                }
                antipode = Some(args.next().and_then(|value| value.parse::<f64>().ok())
                    .filter(|&distance| valid_antipode(distance))
                    .ok_or("--antipode-distance requires a distance from 0.01 to 1000000")?);
            } else if arg == "--retention-radius" {
                if star_retention.is_some() {
                    return Err("--retention-radius can only be specified once".into());
                }
                let value = args.next().ok_or("--retention-radius requires a distance or off")?;
                star_retention = Some(parse_retention_radius(&value)?);
            } else if arg == "--star-lifetime" {
                if star_lifetime.is_some() {
                    return Err("--star-lifetime can only be specified once".into());
                }
                let value = args.next().ok_or("--star-lifetime requires simulated seconds")?;
                star_lifetime = Some(parse_star_lifetime(&value)?);
            } else if arg == "--magnetic-strength" {
                if magnetic_strength.is_some() {
                    return Err("--magnetic-strength can only be specified once".into());
                }
                let value = args.next().ok_or("--magnetic-strength requires a number from 0 to 8")?;
                magnetic_strength = Some(value.parse::<f32>().ok()
                    .filter(|scale| (0.0..=8.0).contains(scale))
                    .ok_or("--magnetic-strength requires a number from 0 to 8")?);
            } else {
                options.push(arg);
            }
        }

        if !closed && antipode.is_some() {
            return Err("--antipode-distance requires --closed-universe".into());
        }
        if !closed && thermal_settling {
            return Err("--thermal-settling requires --closed-universe".into());
        }
        if closed && black_hole_bursts {
            return Err("--black-hole-bursts is a Cartesian option".into());
        }
        let antipode = closed.then(|| antipode.unwrap_or_else(|| match star_retention {
            Some(StarRetention::Radius(radius)) if valid_antipode(f64::from(radius)) => f64::from(radius),
            _ => DEFAULT_ANTIPODE,
        }));
        Ok(Self::Run {
            scenario,
            antipode,
            options,
            star_retention,
            star_lifetime,
            magnetic_strength,
            thermal_settling,
            black_hole_bursts,
        })
    }
}

fn parse_retention_radius(value: &str) -> Result<StarRetention, String> {
    if value == "off" {
        return Ok(StarRetention::Unlimited);
    }
    value.parse::<f32>().ok().filter(|&radius| {
        let squared = radius * radius;
        radius > 0.0 && squared > 0.0 && squared.is_finite()
    })
    .map(StarRetention::Radius)
    .ok_or_else(|| "--retention-radius must be a positive distance in simulation units, or off".into())
}

pub(super) fn valid_star_lifetime(seconds: f32) -> bool {
    seconds > 0.0 && seconds <= MAX_STAR_LIFETIME && (100.0 / seconds).is_finite()
}

fn parse_star_lifetime(value: &str) -> Result<f32, String> {
    value.parse::<f32>().ok().filter(|&seconds| valid_star_lifetime(seconds))
        .ok_or_else(|| "--star-lifetime requires a positive number of simulated seconds within the supported numeric range".into())
}

pub(super) fn print_help() {
    println!("Usage: galaxy [--scenario <name>] [--retention-radius <units|off>] [--star-lifetime <seconds>]");
    println!("              [--magnetic-strength <0..8>] [--black-hole-bursts] [scenario options]");
    println!("              [--closed-universe [--antipode-distance <units>] [--thermal-settling]]");
    println!("       galaxy --list-scenarios");
    println!("       galaxy --help");
    println!("\nOmit --scenario to choose a scenario in the startup window.");
    println!("--retention-radius overrides the scenario's object-removal distance from the center of mass.");
    println!("--closed-universe selects spherical space. The antipode distance defaults to 100 units or the supplied retention distance if in range.");
    println!("--thermal-settling lets repeatedly colliding gas and debris cool and merge in the closed GPU engine.");
    println!("--star-lifetime sets how many simulated seconds a fresh reference-mass star lives (default {DEFAULT_STAR_LIFETIME}).");
    println!("--magnetic-strength scales magnetic deflection (default 1, use 0 to disable).");
    println!("--black-hole-bursts enables the artificial horizon-size burst in Cartesian runs (off by default).");
    println!("\nScenario options:");
    for scenario in AVAILABLE {
        if !scenario.options.is_empty() {
            println!("  {}  {}", scenario.id, scenario.options);
        }
    }
}

pub(super) fn print_scenarios() {
    for scenario in AVAILABLE {
        let default = if scenario.id == DEFAULT.id {
            " (default)"
        } else {
            ""
        };
        println!("{}{}  {}", scenario.id, default, scenario.description);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Launch, String> {
        Launch::parse(args.iter().map(|arg| (*arg).to_owned()))
    }

    #[test]
    fn closed_universe_is_explicit_and_validates_size() {
        for (args, expected) in [
            (&[][..], None),
            (&["--closed-universe"][..], Some(100.0)),
            (&["--closed-universe", "--retention-radius", "40"][..], Some(40.0)),
            (&["--closed-universe", "--retention-radius", "off", "--antipode-distance", "12.5"][..], Some(12.5)),
        ] {
            let Launch::Run { antipode, .. } = parse(args).unwrap() else { panic!("expected run"); };
            assert_eq!(antipode, expected);
        }
        assert!(parse(&["--antipode-distance", "40"]).is_err());
        assert!(parse(&["--closed-universe", "--closed-universe"]).is_err());
        for distance in ["0", "NaN", "inf", "1000001", "-10"] {
            assert!(parse(&["--closed-universe", "--antipode-distance", distance]).is_err());
        }
    }

    #[test]
    fn implicit_and_explicit_base_preserve_encounter_options() {
        let cases: &[(&[&str], Option<&str>)] = &[
            (&["--impact", "0.85"], None),
            (&["--scenario", "base", "--impact", "0.85"], Some("base")),
            (&["--impact", "0.85", "--scenario", "base"], Some("base")),
        ];
        for (args, selected) in cases {
            let Launch::Run { scenario, options, star_retention, star_lifetime, .. } = parse(args).unwrap() else {
                panic!("Expected a scenario launch");
            };
            assert_eq!(scenario.map(|scenario| scenario.id), *selected);
            assert_eq!(options, ["--impact", "0.85"]);
            assert_eq!(star_retention, None);
            assert_eq!(star_lifetime, None);
        }
    }

    #[test]
    fn thermal_settling_is_an_explicit_closed_option() {
        assert!(parse(&["--thermal-settling"]).is_err());
        assert!(parse(&["--closed-universe", "--thermal-settling", "--thermal-settling"]).is_err());
        for (args, expected) in [
            (&["--closed-universe"][..], false),
            (&["--thermal-settling", "--closed-universe"][..], true),
        ] {
            assert!(matches!(parse(args), Ok(Launch::Run { thermal_settling, .. }) if thermal_settling == expected));
        }
    }

    #[test]
    fn black_hole_bursts_are_an_explicit_cartesian_option() {
        assert!(matches!(parse(&[]), Ok(Launch::Run { black_hole_bursts: false, .. })));
        assert!(matches!(parse(&["--scenario", "base", "--black-hole-bursts"]),
            Ok(Launch::Run { black_hole_bursts: true, options, .. }) if options.is_empty()));
        assert!(parse(&["--black-hole-bursts", "--closed-universe"]).is_err());
        assert!(parse(&["--black-hole-bursts", "--black-hole-bursts"]).is_err());
    }

    #[test]
    fn rejects_unknown_missing_and_repeated_scenarios() {
        assert!(parse(&["--scenario", "unknown"]).is_err());
        assert!(parse(&["--scenario"]).is_err());
        assert!(parse(&["--scenario", "--impact", "0.85"]).is_err());
        assert!(parse(&["--scenario", "base", "--scenario", "base"]).is_err());
    }

    #[test]
    fn parses_retention_override_without_consuming_scenario_options() {
        for (value, expected) in [("240.5", StarRetention::Radius(240.5)), ("off", StarRetention::Unlimited)] {
            let args = ["--impact", "0.85", "--retention-radius", value, "--scenario", "base"];
            let Launch::Run { options, star_retention, .. } = parse(&args).unwrap() else {
                panic!("Expected a scenario launch");
            };
            assert_eq!(options, ["--impact", "0.85"]);
            assert_eq!(star_retention, Some(expected));
        }
    }

    #[test]
    fn rejects_invalid_retention_overrides() {
        for value in ["0", "-1", "NaN", "inf", "1e30", "1e-30"] {
            assert!(parse(&["--retention-radius", value]).is_err(), "{value}");
        }
        assert!(parse(&["--retention-radius"]).is_err());
        assert!(parse(&["--retention-radius", "off", "--retention-radius", "100"]).is_err());
    }

    #[test]
    fn parses_star_lifetime_as_a_global_option() {
        let args = ["--star-lifetime", "7200.5", "--scenario", "base", "--impact", "0.85", "--retention-radius", "off"];
        let Launch::Run { options, star_lifetime, star_retention, .. } = parse(&args).unwrap() else {
            panic!("Expected a scenario launch");
        };
        assert_eq!(star_lifetime, Some(7200.5));
        assert_eq!(star_retention, Some(StarRetention::Unlimited));
        assert_eq!(options, ["--impact", "0.85"]);
        for value in ["0", "-1", "NaN", "inf", "1e-40", "1e20"] {
            assert!(parse(&["--star-lifetime", value]).is_err(), "{value}");
        }
        assert!(parse(&["--star-lifetime"]).is_err());
        assert!(parse(&["--star-lifetime", "720", "--star-lifetime", "1440"]).is_err());
    }

    #[test]
    fn parses_magnetic_strength_for_any_scenario() {
        let args = ["--magnetic-strength", "0", "--scenario", "magnetar-ejecta"];
        let Launch::Run { scenario, options, magnetic_strength, .. } = parse(&args).unwrap() else {
            panic!("Expected a scenario launch");
        };
        assert_eq!(scenario.unwrap().id, "magnetar-ejecta");
        assert_eq!(magnetic_strength, Some(0.0));
        assert!(options.is_empty());
        for value in ["-1", "8.1", "NaN", "inf"] {
            assert!(parse(&["--magnetic-strength", value]).is_err(), "{value}");
        }
        assert!(parse(&["--magnetic-strength"]).is_err());
        assert!(parse(&["--magnetic-strength", "0", "--magnetic-strength", "1"]).is_err());
    }
}
