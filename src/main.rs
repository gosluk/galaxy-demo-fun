mod app;
mod galaxy;
mod gpu;
mod simulation;
mod sparks;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    app::run()
}
