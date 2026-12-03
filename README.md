# Galaxy

A 1990s-inspired rotating galaxy rendered with wgpu. Star motion uses a softened central-gravity simulation on the selected graphics adapter. The distant galaxy approaches over roughly three minutes of simulation time, and stars feel an approximate tidal pull from the other galaxy. The galaxy centers follow a prescribed path; star-to-star gravity is not simulated. Stars are only removed at an extremely large distance. Rendering uses a separate tone-mapping pass.

Run with Cargo:

```sh
cargo run --release
```

The demo opens in borderless fullscreen. Hold the left mouse button and drag in any direction to rotate the camera. Use the mouse wheel to zoom and hold the arrow keys to move the camera. Press Escape or close the window to exit. The application prints the selected adapter at startup; a software adapter such as llvmpipe will be slower than a hardware GPU. On Linux, a working Vulkan graphics driver and a graphical desktop are needed.
