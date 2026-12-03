mod app;
mod galaxy;
mod gpu;
mod simulation;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    app::run()
}
