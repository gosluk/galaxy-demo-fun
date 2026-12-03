mod app;
mod galaxy;
mod renderer;
mod star;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    app::run()
}
