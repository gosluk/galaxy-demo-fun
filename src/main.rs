mod app;
mod camera;
mod render;
mod scenario;
mod simulation;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    app::run()
}
