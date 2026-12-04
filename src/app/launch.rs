use crate::scenario::{Scenario, AVAILABLE, DEFAULT};

pub(super) enum Launch {
    Help,
    ListScenarios,
    Run {
        scenario: &'static Scenario,
        options: Vec<String>,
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
        let mut options = Vec::new();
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
            } else {
                options.push(arg);
            }
        }

        Ok(Self::Run {
            scenario: scenario.unwrap_or(DEFAULT),
            options,
        })
    }
}

pub(super) fn print_help() {
    println!("Usage: galaxy [--scenario <name>] [scenario options]");
    println!("       galaxy --list-scenarios");
    println!("       galaxy --help");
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
    fn implicit_and_explicit_base_preserve_encounter_options() {
        let cases: &[&[&str]] = &[
            &["--impact", "0.85"],
            &["--scenario", "base", "--impact", "0.85"],
            &["--impact", "0.85", "--scenario", "base"],
        ];
        for args in cases {
            let Launch::Run { scenario, options } = parse(args).unwrap() else {
                panic!("Expected a scenario launch");
            };
            assert_eq!(scenario.id, "base");
            assert_eq!(options, ["--impact", "0.85"]);
        }
    }

    #[test]
    fn rejects_unknown_missing_and_repeated_scenarios() {
        assert!(parse(&["--scenario", "unknown"]).is_err());
        assert!(parse(&["--scenario"]).is_err());
        assert!(parse(&["--scenario", "--impact", "0.85"]).is_err());
        assert!(parse(&["--scenario", "base", "--scenario", "base"]).is_err());
    }
}
