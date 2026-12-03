mod app;
mod follow;
mod galaxy;
mod gpu;
mod hud;
mod simulation;
mod sparks;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    app::run()
}
