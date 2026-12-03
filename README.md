# Galaxy

A demoscene-style galaxy encounter rendered with wgpu. Two rotating stellar discs and their dark matter haloes start on a bound orbit. After initialization, both groups evolve in a shared gravitational field.

```sh
cargo run --release
cargo run --release -- --impact 0.85
```

The default encounter uses an impact setting of 0.23. Values from 0 to 1 change the initial sideways velocity, from nearly head-on to a more glancing encounter. The setting affects the initial orbit only.

The demo opens in borderless fullscreen. Left-drag to rotate the camera, scroll to move forward or backward, hold the arrow keys to move sideways or vertically, and press Escape to exit. The app prints the graphics adapter at startup. Software Vulkan can make simulation time pass more slowly than wall-clock time.

Hold `A` or `D` to orbit the center of mass left or right, and `W` or `S` to orbit above or below. `Q` and `E` orbit up-left and up-right. `Z` and `C` orbit down-left and down-right. The camera points toward the center as it orbits.

Press `+` to double simulation speed and `-` to halve it. The multiplier in the top right ranges from 1× to 2¹⁶× (65,536×) and starts at 1×. `LIMIT` appears when the graphics adapter falls behind the requested speed.

Press `F` to follow and frame the main mass automatically. The top-right display shows `FOLLOW` while the mode is active. Distant outliers are excluded from framing. Scroll or press an arrow key to return to manual movement, and press `F` to follow again.

The GPU advances 1,216 mutually gravitating mass particles representing the discs and haloes. A sampled force grid lets another 636,000 visible stars trace that evolving field. Outside the grid, the stars use the direct force from the mass particles and remain in the simulation. Stars can mix, drift away, or stay bound to a surviving core. A sample of close passes between stars produces brief visual sparks. There is no preselected merger outcome. This is a coarse collisionless model with approximate starting conditions. It represents stellar gravity collectively and omits gas and star formation.

For repository structure and editing guidance, see the [code map](CODE_MAP.md).
