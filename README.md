# Galaxy

A 1990s-inspired rotating galaxy rendered with wgpu. Star motion uses a softened central-gravity simulation on the selected graphics adapter. Stars beyond the escape distance disappear; star-to-star gravity is not simulated. Rendering uses a separate tone-mapping pass.

Run with Cargo:

```sh
cargo run --release
```

The demo opens in borderless fullscreen. Hold the left mouse button and drag in any direction to rotate the camera. Press Escape or close the window to exit. The application prints the selected adapter at startup; a software adapter such as llvmpipe will be slower than a hardware GPU. On Linux, a working Vulkan graphics driver and a graphical desktop are needed.
