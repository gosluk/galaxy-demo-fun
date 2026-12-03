# Galaxy

A 1990s-inspired rotating galaxy rendered with wgpu. Star animation and rendering run on the selected graphics adapter, followed by a tone-mapping pass.

Run with Cargo:

```sh
cargo run --release
```

Hold the left mouse button and drag up or down to tilt the camera. Press Escape or close the window to exit. The application prints the selected adapter at startup; a software adapter such as llvmpipe will be slower than a hardware GPU. On Linux, a working Vulkan graphics driver and a graphical desktop are needed.
