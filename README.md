# Galaxy

A demoscene-style galaxy encounter rendered with wgpu. Two rotating stellar discs and their dark matter haloes start on a bound orbit. After initialization, both groups evolve in a shared gravitational field.

```sh
cargo run --release
cargo run --release -- --impact 0.85
```

The default encounter uses an impact setting of 0.23. Values from 0 to 1 change the initial sideways velocity, from nearly head-on to a more glancing encounter. The setting affects the initial orbit only.

The demo opens in borderless fullscreen. Left-drag to rotate the camera, scroll to move forward or backward, hold the arrow keys to move sideways or vertically, and press Escape to exit. The app prints the graphics adapter at startup. Software Vulkan can make simulation time pass more slowly than wall-clock time.

The GPU advances 1,216 mutually gravitating mass particles representing the discs and haloes. A sampled force grid lets another 636,000 visible stars trace that evolving field. Outside the grid, the stars use the direct force from the mass particles and remain in the simulation. Stars can mix, drift away, or stay bound to a surviving core. A sample of close passes between stars produces brief visual sparks. There is no preselected merger outcome. This is a coarse collisionless model with approximate starting conditions. It represents stellar gravity collectively and omits gas and star formation.
