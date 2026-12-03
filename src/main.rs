mod app;
mod galaxy;
mod gpu;
mod star;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    app::run()
}
