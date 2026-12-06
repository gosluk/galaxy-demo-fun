mod app;
mod camera;
mod render;
mod scenario;
mod simulation;
#[path = "simulation-bounded/mod.rs"]
mod simulation_bounded;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    app::run()
}
