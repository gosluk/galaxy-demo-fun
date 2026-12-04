# Galaxy

A galaxy simulation rendered with wgpu. The default scenario, `base`, starts two rotating stellar discs and their dark matter haloes on a bound orbit. After initialization, both groups evolve in a shared gravitational field.

![alt text](image.png)

```sh
cargo run --release
cargo run --release -- --list-scenarios
cargo run --release -- --scenario base --impact 0.85
```

Choose a scenario at launch with `--scenario <name>`. With no selection, the app loads `base`. Run `--list-scenarios` to see available scenarios or `--help` for their launch options.

The `base` encounter uses an impact setting of 0.23 by default. Values from 0 to 1 change the initial sideways velocity, from nearly head-on to a more glancing encounter. The setting affects the initial orbit only. `--impact` can also be used on its own to configure the default scenario.

| Scenario | Starting setup |
| --- | --- |
| `base` | Two galaxies on a bound orbit with an adjustable impact angle. |
| `polar-encounter` | A giant disc and a dwarf with one-twentieth its mass. The compact dwarf spins several times faster and approaches almost perpendicular to the giant's disc. |
| `star-hole-binary` | A massive white star in a close orbit with a supermassive black hole that ejects two bright plumes. |
| `double-hole-binary` | Two orbiting supermassive black holes with different spin axes and two plumes each. |
| `active-galaxy` | Two mid-sized galaxies with 450,000 stars between them make a grazing encounter. Each has an enormous central black hole with two dense red jets along its own disc axis. |
| `ringmaker` | A fast, invisible interloper passes through a face-on disc near its center, disturbing the stellar orbits and driving an outward ripple. |
| `triple-encounter` | Two mid-sized discs collide at a steep angle while rotating in opposite directions. A much larger galaxy approaches from the distance for a second encounter. |

The demo opens in a resizable 960 × 640 window. Left-drag to rotate the camera, scroll to move forward or backward, hold the arrow keys to move sideways or vertically, and press Escape to exit. The app prints the graphics adapter at startup. Software Vulkan can make simulation time pass more slowly than wall-clock time.

Hold `A` or `D` to orbit the center of mass left or right, and `W` or `S` to orbit above or below. `Q` and `E` orbit up-left and up-right. `Z` and `C` orbit down-left and down-right. All eight directions can make continuous full loops while the camera points toward the center.

Press `+` to double simulation speed and `-` to halve it. The multiplier in the top right ranges from 1× to 2¹⁶× (65,536×) and starts at 1×. Fast-forward draws fewer frames and uses the freed GPU time for extra physics steps. Physics still runs at a fixed timestep. `LIMIT` appears when the GPU falls behind the requested speed.

Press `P` to pause or resume the simulation. You can still move the camera while paused, and the window title shows the pause state.

Below the multiplier, the display shows the live star and black-hole counts and the approximate number of resolved collisions over the past wall-clock second.

Press `F` to follow and frame the main mass automatically. The top-right display shows `FOLLOW` while the mode is active. Distant outliers are excluded from framing. Scroll or press an arrow key to return to manual movement, and press `F` to follow again.

The `base` scenario starts with 636,000 stars and both diffuse haloes. Stars and black holes have mass, a collision radius, and internal spin. Slow hits merge. Fast hits normally exchange mass, with a 25% chance of making a third star on direct hits that have enough material and a free slot. The products preserve mass, linear momentum, and the total of spin and orbital angular momentum. Spin also nudges bodies sideways on very close flybys through a simplified, short range interaction.

A star that reaches 20 times the initial mean stellar mass becomes a black hole, shown as a hollow violet ring. Its capture radius starts at 1.35 times the reference stellar radius and grows in direct proportion to its mass. Any contact involving a black hole always leaves one black hole, regardless of impact speed.

Spinning black holes can independently eject tiny red stars in narrow cones around either spin pole. A newly formed black hole rarely emits. The rate quadruples for each additional collapse mass up to a simulation cap. The binary scenarios use more frequent, brighter ejecta that stay visible longer. `active-galaxy` uses a higher-density jet profile and an extra reserve of particle slots. Each ejection removes a small amount of mass and spin from the black hole and gives it a slight recoil.

Stars disappear beyond the scenario's retention radius from the current center of mass. The default is 100 simulation units, and `triple-encounter` uses 300. Use `--retention-radius 500` to set a different distance or `--retention-radius off` to disable star removal. The cutoff includes stars ejected by jets and leaves black holes and dark matter in the simulation.

Ordinary stars gradate from deep red through orange and gold to white as their radius increases. Their light accumulates with a soft bloom on bright regions. Near passes can make small sparks, and direct star–star collisions produce bright yellow flashes with expanding rings. Galaxies evolve in shared space, so stars can mix, escape, or remain bound to a surviving core.

For repository structure and editing guidance, see the [code map](CODE_MAP.md).
