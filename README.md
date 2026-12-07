# Galaxy

A galaxy simulation rendered with wgpu. The default scenario, `base`, starts two rotating stellar discs and their dark matter haloes on a bound orbit. After initialization, both groups evolve in a shared gravitational field.

![alt text](docs/image.png)
![alt text](docs/image-1.png)

## Simulation modes

The simulation offers two modes. Choose one in **Shared settings** before starting.

- **Classic Cartesian** is the default. Bodies move through flat 3D space. With **Delete beyond** enabled, the simulation removes bodies that pass the selected distance from the system’s center of mass.
- **Closed universe** uses a finite 3-sphere with no edge. Follow a locally straight path far enough and you return to your starting point.

![Cartesian space with a deletion limit and a great-circle path through the antipode in a closed universe](docs/universe-geometries.svg)

![Perspective view of the Cartesian deletion sphere and a great circle wrapping around a sphere surface](docs/universe-geometries-3d.svg)

*The globe’s two-dimensional surface is a visual analogy for the simulation’s three-dimensional closed space.*

Check **Closed universe** in **Shared settings** before starting. The **Distance to antipode** field sets the farthest possible distance between two points. A setting of 100 units gives a straight loop of 200 units. The checkbox and distance are saved with the setup.

```sh
cargo run --release --locked -- --scenario magnetar-ejecta --closed-universe --antipode-distance 6
```

The closed engine maps each scenario onto a fixed 3-sphere. Very small universes can fold the initial scene around the antipode and change its starting geometry. WGSL computes gravity, movement, magnetic forces, swept encounters, gas settling, stellar evolution, and jets. Velocities and spins travel along geodesics, and close encounters are resolved in a local tangent frame. The gas neighborhood sampling and collision outcomes are adapted to curved space.

In **Shared settings**, enable **Thermal settling** after checking **Closed universe**. Gas and non-burning debris that repeatedly rebound in a crowd lose relative motion. Some off-center impacts transfer angular momentum into spin, and the remaining lost energy becomes heat that radiates away. Cool, bound particles can then merge within a slightly larger capture radius. The option is off by default, is saved with the setup, and can also be enabled with `--closed-universe --thermal-settling`.

The selected wgpu compute adapter also builds the spatial hierarchy and gravity mesh, finds magnetic sources, and compacts the body list for the next step. The simulation keeps body state on the adapter after startup. The closed and Cartesian modes share the resizable GPU renderer, HUD, and controls. The renderer draws directly from the GPU body buffer with a spherical camera projection for the closed universe. Software Vulkan runs the same shaders on the CPU. Set `GALAXY_CLOSED_CPU=1` to use the separate CPU reference implementation.

Press **F1** for cyan velocity arrows, **F2** for amber spin arrows, and **F3** for purple magnetic field lines. The same overlays trace the curved motion and field geometry in closed mode. **F** follows the main mass concentration.

## Getting started

```sh
cargo run --release
cargo run --release -- --list-scenarios
cargo run --release -- --scenario base --impact 0.85
cargo run --release -- --scenario base --star-lifetime 7200
```

Choose a scenario at launch with `--scenario <name>`. Without that flag, the startup window opens with `base` preselected. Select a scenario to see its settings. Use **Previous / Next** or **Page Up / Page Down** for additional pages. Click a value or press **Tab** to edit, or use **− / +** for bounded adjustments and choices. Edits stay with their scenario while the picker is open. **Reset defaults** restores the active scenario or the shared settings, depending on the tab. **Save** stores the selected scenario and shared starting settings in `~/.config/galaxy-demo/starting-setup.txt` (or under `$XDG_CONFIG_HOME`); **Load** restores that setup after validation. Saving replaces the previous saved setup.

The **Shared settings** tab has star lifetime, magnetic strength, and distant-object removal. **Delete beyond (simulation units)** is always visible; editing it selects **Custom distance** and overrides the deletion distance for any scenario. Particles, stars, neutron stars, black holes, and dark matter farther than this distance from the system's center of mass are removed. **Scenario default** uses the selected scenario's normal distance (shown in the field), and **Keep all** disables deletion. Custom distances must be positive, within the displayed numeric range. A lifetime multiplier of 2 gives twice the usual lifetime for each star's mass and fuel. **Keyboard shortcuts** lists the controls for the simulation. Click **Start simulation** or press **Enter** to launch, or press **Escape** to exit the picker. If a value is incomplete or out of range, the picker opens the page with the field to correct. Launch flags prefill their corresponding settings when the picker is open. Run `--list-scenarios` or `--help` for command-line options.

The `base` encounter uses an impact setting of 0.23 by default. Values from 0 to 1 change the initial sideways velocity, from nearly head-on to a more glancing encounter. The setting affects the initial orbit only. If you pass `--impact` without `--scenario`, choose `base` in the picker to use it.

Use `--scenario base --stellar-mass-limit 30` to try larger merger remnants. The argument is in reference stellar masses and accepts values from 20 to 30. The default is 20.

| Scenario | Starting setup |
| --- | --- |
| `base` | Two galaxies on a bound orbit with an adjustable impact angle. |
| `polar-encounter` | A giant disc and a dwarf with one-twentieth its mass. The compact dwarf spins several times faster and approaches almost perpendicular to the giant's disc. |
| `star-hole-binary` | A massive white star in a close orbit with a supermassive black hole that ejects two bright plumes. |
| `double-hole-binary` | Two orbiting supermassive black holes with different spin axes and two plumes each. |
| `active-galaxy` | Two mid-sized galaxies with 450,000 stars between them make a grazing encounter. Each has an enormous central black hole with two dense red jets along its own disc axis. |
| `magnetar-ejecta` | Three streams of ionized stellar ejecta pass a rapidly spinning magnetar alongside a neutral star. |
| `hydrogen-cloud` | 844,000 hydrogen parcels in a slowly rotating cloud. Converging gas loses energy and dense, bound gas gradually forms stars. |
| `ringmaker` | A fast, invisible interloper passes through a face-on disc near its center, disturbing the stellar orbits and driving an outward ripple. |
| `triple-encounter` | Two mid-sized discs collide at a steep angle while rotating in opposite directions. A much larger galaxy approaches from the distance for a second encounter. |

For `hydrogen-cloud`, **Starting particles** is the exact initial hydrogen parcel count (default 844,000). The initializer derives the diffuse population and up to 32 evenly populated density knots, preserving the original 524:320 diffuse-to-dense ratio. Cloud mass and mean parcel mass determine the reference stellar mass automatically. Try `--scenario hydrogen-cloud --particles 10000000`. The hard cap is 16,000,000. When Linux Vulkan reports a live VRAM budget, startup checks buffer sizes and the estimated peak allocation, leaving 1 GiB of that budget free. If the requested count is too high, startup reports the maximum for that adapter and budget. Adapters without a readable VRAM budget keep the previous cap of 2,064,383 or their smaller buffer limit.

The demo opens in a resizable 960 × 640 window. Left-drag to rotate the camera, scroll to move forward or backward, hold the arrow keys to move sideways or vertically, and press Escape to exit. The app prints the graphics adapter at startup. Software Vulkan can make simulation time pass more slowly than wall-clock time.

On Linux, the demo starts at CPU nice +10 and uses Vulkan's low-priority GPU queue when the driver supports it. Startup logs report the active settings. The demo gives the GPU a 2–16 ms idle gap between submissions, including during fast-forward and when a driver uses its default queue priority.

Hold `A` or `D` to orbit left or right, and `W` or `S` to orbit above or below. `Q` and `E` orbit up-left and up-right. `Z` and `C` orbit down-left and down-right. All eight directions make continuous full loops around a point in front of the camera. The numeric keypad has the matching layout: `7 8 9`, `4 6`, and `1 2 3`. With `F` active, these keys orbit the tracked center of mass instead. Hold keypad `5` or `0` to move forward or backward. Hold `Shift` to move or orbit three times faster, including with the arrow keys or mouse wheel.

Press `+` to double simulation speed and `-` to halve it. The multiplier in the top right ranges from 1× to 2¹⁶× (65,536×) and starts at 1×. Fast-forward draws fewer frames and uses the freed GPU time for extra physics steps. Physics still runs at a fixed timestep. `LIMIT` appears when the GPU falls behind the requested speed.

Press `Space` to pause or resume the simulation. You can still move the camera while paused, and the window title shows the pause state.

Press `P` to warp ahead by 100 physics steps or `Shift+P` for 1,000. The title bar counts down the remaining steps while the scene stays frozen. Each press adds to any queued steps, and the pause state and playback speed are preserved.

Below the multiplier, the display lists stars, neutron stars, black holes, particles, and collisions over the past wall-clock second in one column. The particles line counts hydrogen gas parcels and nonburning star particles, including jet and impact ejecta.

Gas and nonburning ejecta shade from red through orange to yellow as their stored temperature increases. Stars are white, neutron stars are blue, magnetars are dark blue, and black holes have violet rings.

Press `F` to follow and frame the main mass automatically. The top-right display shows `FOLLOW` while the mode is active. Distant outliers are excluded from framing. Use the mouse wheel or keypad `5` and `0` to zoom while following. Hold `Shift` to zoom three times faster. Press `F` again or use an arrow key to return to manual movement.

The three per-object overlays start off and can be toggled independently.

| Key | Overlay |
| --- | --- |
| `F1` | Cyan velocity arrows. Each shaft shows how far the body would move in 0.15 simulated seconds at its current velocity. Dark matter arrows are faint. |
| `F2` | Amber spin arrows. Each points along the body's spin axis and grows with angular momentum relative to its reference spin limit, using a compressed scale. |
| `F3` | Violet dipole loops. Their size and brightness show relative magnetic strength. They include the modeled twist around active black holes and follow `--magnetic-strength`. |

## The stellar cycle

This is a toy galaxy designed to recycle material. A star tracks its total mass and hydrogen mass fraction `X`. Its hydrogen mass is `M × X` and helium accounts for the rest. Fusion turns hydrogen into helium at fixed total mass. Seeded discs contain a range of stellar ages.

The scenario's reference mass and radius play the roles of one solar mass and radius. For a fresh star of relative mass `m`, the radius scales as `m^0.8` below one and `m^0.55` above one. The quiet stellar growth limit is 20 reference masses, or about 5.2 reference radii before aging. As hydrogen runs out, the star swells to 2.6 times its fresh radius.

Use `--star-lifetime <seconds>` with any scenario to set the lifetime of a fresh reference-mass star starting at 72% hydrogen. The default is 2,880 simulated seconds. For more massive stars, lifetime scales as `m^-1.5`. Below one reference mass it scales as `m^-2.4`, giving a quarter-mass star nearly 28 times the reference lifetime. Remaining fuel determines how much of that lifetime is left. The setting applies to both seeded stars and stars formed during simulation.

Outside the gas-settling cloud, ordinary stars at or below 0.20 reference masses retain their fuel until they gain enough mass to burn. Hydrogen star particles emitted by jets or a black-hole burst retain their fuel even after merging with gas or other particles. If an ordinary burning star absorbs them, their hydrogen contributes to its fuel.

At exhaustion the core keeps 52% of the star’s mass and ejects 48% as up to 2,048 ionized hydrogen parcels. Balanced ejection leaves the core on the parent’s trajectory. A core at or above 2.4 reference masses becomes a black hole under standard rules, or 8 reference masses with Cartesian gas settling enabled. Lighter cores become neutron stars. The core contracts and can rotate rapidly, retaining the parent’s angular momentum up to the model’s compact-object spin limit. The ejecta carry the rest in their motion and spin. Ionized ejecta supply a strong initial magnetic field around a newborn spinning black hole. The field fades as the plasma disperses. The pure-hydrogen ejecta and accelerated lifetimes are deliberate simplifications for the simulation.

A fully resolved explosion releases 2,048 gravitating gas parcels. Simultaneous explosions share the available GPU body slots. Under pressure, fewer, heavier parcels carry the same mass. An exhausted star keeps its mass and retries if the pool is full. Touching gas parcels stick, and a cloud that collects 0.08 reference masses condenses into a star. It begins burning above 0.20 reference masses. Gravity and encounters determine how much gas gathers, escapes, or feeds a compact remnant.

## Encounters and jets

| Encounter | Outcome |
| --- | --- |
| Two ordinary stars in `base` | Gentle, bound contacts can merge up to the stellar mass limit. A fast direct hit between comparable stars or an encounter with excess mass or spin can leave a remnant and one non-burning debris particle. Above the mass limit, a near-head-on hit between comparable stars at twice their mutual escape speed or more can produce the 2,048-particle burst. At these speeds, glancing passes outside 75% of the combined radius only exchange momentum and spin. |
| Two ordinary stars in other scenarios | Direct hits above the combined mass limit of 20 reference masses launch up to 2,048 particles. For other encounters, a direct high-speed hit or an encounter of at least four combined reference masses breaks the pair into smaller stars when each partner has at least 0.20 reference masses. Gentle light encounters can merge, and a pass within 1.2 combined radii can lead to tidal capture or stripping. Grazing hits can exchange mass and spin. |
| A neutron star and a burning star | At or above the compact collapse mass of 2.4 reference masses (8 with Cartesian gas settling), a contact at or below their mutual escape speed merges into a black hole. Other direct impacts can strip a piece off the ordinary star. A star over 1.5 times the neutron star's mass can split the neutron star in two if the impact speed exceeds twice the mutual escape speed. The fragments retain their parent's composition or compact identity. If a disruption has no spare slot, the pair rebounds. |
| Two neutron stars | They merge into one neutron star below the compact collapse mass, or one black hole at or above it. |
| Gas and a star or neutron star | Gas can accrete up to the ordinary star's size limit or below the neutron star's collapse threshold. Above those limits the bodies separate and retain their mass. |
| Any contact with a black hole | A single black hole takes the combined mass and angular momentum. A subsequent jet is a separate event. |

Compact mergers send a ripple through the rendered starfield. These ripples, supernova shockwaves and pressure-collapse shockwaves all expand to about 16 simulation units. Two black holes produce violet ripples. If either body is a neutron star, the ripples are blue-violet.

Nearby bodies can absorb a slow incoming or comoving particle from up to 2.4 combined interaction radii if it is at most 20% of the absorber's mass and roughly 0.13 reference masses or less. This models accretion of small ejecta and gas. Mergers carry the incoming orbital angular momentum into the survivor's spin.

In Cartesian runs, gas and non-burning debris store heat from damped motion and impacts. Heat radiates away, and recent contacts can help cool, gravitationally bound parcels merge just outside their combined radii. With **Gas settling** on in the hydrogen cloud, the simulation estimates local pressure from the mass of surrounding gas and stars and how strongly they converge. Pressure helps bound gas clumps merge and can lower the ignition mass from 0.15 toward 0.027 reference masses. Denser pockets allow hotter gas to ignite and can raise the stellar growth limit from 20 to nearly 160 reference masses. Early collapse can form a black hole from stars at six times the quiet mass limit (120 reference masses by default) when local pressure reaches 12 on the simulation’s normalized scale. A pressure-triggered collapse produces a green flash and shockwave.

Stellar breakups flash yellow and launch up to 12 stars in different directions. The fragments conserve the pair’s mass and momentum, mix its fuel, and share angular momentum between spin and orbital motion. The launch budget pays for separating the fragments against softened gravity and for their rotation. If the pair cannot afford that cost, it rebounds at contact.

An over-limit stellar impact sends fragments into two opposing cones aligned with the stars’ relative velocity. For a stationary overlap, the line between their centers sets the axis. When GPU body slots are scarce, fewer fragments carry the same mass, fuel and momentum.

Spinning black holes emit small, already-bound hydrogen stars in two 20° cones around the spin axis. Each successful draw produces one star of fixed target mass for the jet profile. The hole supplies the mass and spin and recoils. Larger holes emit more often. The binary and active-galaxy scenarios retain their prominent plumes.

Cartesian runs let black holes grow through the old burst threshold by default. Pass `--black-hole-bursts` to enable the artificial size-triggered burst. With the option enabled, when the physical horizon grows or shrinks through the radius of a newly condensed star at 0.08 reference masses (about 0.133 reference stellar radii), the entire hole becomes **4,096 hydrogen star particles**. Each takes 1/4,096 of its mass and inherits its full spin magnitude. Their launch directions and spin axes are randomized separately over the sphere. Pairing the directions preserves the moving center of mass and total spin. A waiting hole pauses its jets until 4,095 additional body slots are available. The giant nuclei seeded above the threshold continue their evolution until they cross it.

Ordinary stars render as crisp discs from red through white, and neutron stars render as solid blue discs. Their projected physical radius takes over as you move close enough to resolve them. Unresolved stars keep a small screen footprint. Hollow violet rings mark black holes. The model uses a neutron-star radius of about 12 km and a black-hole horizon of about 2.95 km per solar mass in relative units. The markers and the effective radii used to detect compact encounters are enlarged at galaxy scale. Near misses spark, stellar impacts flash yellow, and supernovae add a fast, translucent spherical shockwave. [Compact-object size comparison (NASA-hosted workshop)](https://assets.science.nasa.gov/content/dam/science/astro/programs/physics-of-the-cosmos/events/2025/fourth-tdamm-workshop/presentations/oct-27/TDAMM-Dave-Russell.pdf#page=9)

All bodies, including particles, stars, neutron stars, black holes, and collisionless dark matter, disappear outside the scenario's retention radius from the current center of mass. The default is 100 simulation units, and `triple-encounter` uses 300. Use `--retention-radius 500` to set another distance or `--retention-radius off` to keep distant objects.

## Magnetic encounters

```sh
cargo run --release -- --scenario magnetar-ejecta
cargo run --release -- --scenario magnetar-ejecta --magnetic-strength 0
```

`--magnetic-strength` applies to any scenario. It defaults to 1, accepts values from 0 to 8, and switches off trajectory changes at 0. At the default strength, stellar dipoles give close flybys a small, spin-dependent impulse. In Cartesian supernovae, collapse spins up the compact remnant while excess angular momentum goes into the ejecta. Rapidly rotating newborn neutron stars can reach the same magnetic boost as the magnetar scenario. Rapidly rotating newborn black holes can start with up to twice the plasma field supply, which disperses over time. Gravity dominates the bulk stellar orbits. [NASA on magnetars](https://www.nasa.gov/universe/nasas-nicer-telescope-sees-hot-spots-merge-on-a-magnetar/)

Fresh supernova gas, jet particles, and black-hole burst particles respond to the local compact-object field. The effect is strongest for low-mass ejecta and fades as they cool over nine simulated seconds. The model treats them as test particles in the source's frame and uses a softened dipole with a gameplay-scale reach. An active black hole's field draws on recently swallowed gas and fades as that supply disperses. The built-in jetting binaries and nuclei start with a plasma supply. Near their poles, coupling to the surrounding plasma also damps transverse motion in outgoing jets. [Event Horizon Telescope observations of M87](https://eventhorizontelescope.org/blog/astronomers-image-magnetic-fields-edge-m87s-black-hole)

For repository structure and editing guidance, see the [code map](CODE_MAP.md).
