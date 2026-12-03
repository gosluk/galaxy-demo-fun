mod app;
mod camera;
mod render;
mod simulation;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    app::run()
}
