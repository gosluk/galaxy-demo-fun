# Galaxy demo code map

Start here to find where a change belongs. [README.md](README.md) describes how to run the demo and use its controls. [AGENTS.md](AGENTS.md) describes how to maintain this map.

## Where to make a change

| Change | Start here | Check alongside it |
| --- | --- | --- |
| Window, keyboard bindings, speed range, or `--impact` parsing | [app.rs](src/app.rs), `App::handle_key`, `App::handle_window_event`, and `encounter_impact` | [camera module](src/camera/mod.rs) for what camera commands do. [README.md](README.md) for user-facing controls. |
| Manual camera movement, orbit, or field of view | [camera module](src/camera/mod.rs), `Camera`, `View`, and `Projection` | [follow.rs](src/camera/follow.rs) uses the same projection for framing. [render module](src/render/mod.rs) sends it to [stars.wgsl](src/render/stars.wgsl). |
| Follow target, outliers, or automatic framing | [follow.rs](src/camera/follow.rs), `Framing::from_mass`, `distance`, and `position` | `Camera::update` in [camera module](src/camera/mod.rs) applies easing. `MassReadback` derives framing once per completed asynchronous copy. |
| Number, shape, or colors of galaxies or stars | [galaxy.rs](src/simulation/galaxy.rs), `InitialScene::new`, `Progenitor::disc_particle`, and `halo_particle` | Starting star masses and colors are seeded here. [stars.wgsl](src/render/stars.wgsl) scales the glow separately from the collision radius. |
| Simulation speed, skipped frames, or gravity performance | [app.rs](src/app.rs), `App::tick`, [frame_pacing.rs](src/app/frame_pacing.rs), and [playback.rs](src/simulation/playback.rs) | [render module](src/render/mod.rs) submits each `Simulation::step` separately from draws. [gravity.wgsl](src/simulation/gravity.wgsl) builds and samples the mass tree. `LIMIT` reflects playback credit lost when the GPU falls behind. |
| Stellar radii, collapse, mass transfer, and collision outcomes | [collisions.rs](src/simulation/collisions.rs), `StellarRules`, and [collisions.wgsl](src/simulation/collisions.wgsl), `resolve_pair` | `StellarRules` sets the collapse mass and starting capture radius. `THIRD_STAR_CHANCE` controls the third-star roll for fast direct hits and uses the pair's slots and physics step as its seed. [collisions/tests.rs](src/simulation/collisions/tests.rs) runs headless GPU regression checks. |
| Initial spin, angular momentum transfer, or flyby strength | [galaxy.rs](src/simulation/galaxy.rs), `InitialScene::seed`; [spin.wgsl](src/simulation/spin.wgsl); [collisions.wgsl](src/simulation/collisions.wgsl), `resolve_pair`, `resolve_flyby`, `FLYBY_RANGE`, and `FLYBY_STRENGTH` | Spin seeding uses its own random stream. Match the inertia factor in the seed code and shader. Flybys extend the collision sweep and share its pair selection. |
| Spark density, trigger distance, lifetime, or brightness | [collisions.rs](src/simulation/collisions.rs) sets the sample rate. [collisions.wgsl](src/simulation/collisions.wgsl) detects near passes and emits and ages impact flashes. | [stars.wgsl](src/render/stars.wgsl) draws lights and skips black holes. |
| GPU initialization, window surface, or render pass order | [render module](src/render/mod.rs), `Renderer::new`, `resize`, and `render` | Modifying a shader binding also requires checking the host layout and bind group. |
| Tone mapping or status overlay | [tonemap.wgsl](src/render/tonemap.wgsl); [hud.rs](src/render/hud.rs), `Hud::rasterize` and `LimitCaption` | The render module holds `LIMIT` across intermittent slow frames. `FOLLOW` reflects automatic camera mode. [telemetry.rs](src/render/telemetry.rs) reads population counters and derives the recent collision count. |

## Startup and frame flow

[main.rs](src/main.rs) calls `app::run`. The app parses launch options, creates a resizable 960 × 640 winit window, seeds `InitialScene`, and passes it to `Renderer::new`. The initial galaxies are sampling recipes. After upload, their stars and halo particles evolve in shared world coordinates without galaxy membership or a scripted path.

```mermaid
flowchart TD
    A["App::tick<br/>Accrue playback time and poll GPU"] --> B{"GPU idle and draw due?"}
    B -- "Request redraw" --> C["App::draw<br/>Update camera, render and present"]
    B -- "GPU idle and step ready" --> D["Renderer::step<br/>Run one fixed physics step"]
    D --> E["Copy due HUD counts and follow mass, submit, then map asynchronously"]
    E -. "Later frames consume completed samples" .-> C
    B -- "GPU busy or neither due" --> F["Wait for a deadline or window event"]
```

Physics runs at a fixed timestep. `Gravity` bins all live mass into leaves of a space-partitioning tree. The leaves store mass and world-space position moments, then reduce into parent nodes. Tree queries build an acceleration grid around the encounter. Stars interpolate inside the grid and use the tree directly outside it, with a blend near the edge. Black holes and halo particles query the tree directly and exclude their own mass.

Each step kicks velocities from that field, snapshots the swept paths, and bins them in successively wider grids by swept size. The collision pass checks sphere contacts along each path and ranks the earliest contact ahead of any flyby. A pair resolves once when both participants select it, with the lower slot owning both writes. Resolution writes survivors and third bodies into the live buffer and applies their population changes to the HUD counters, then gravity rebuilds from that state for the next step. Fast direct hits can produce a third body when the roll passes, both stars can spare enough mass, and a reserve or previously vacated slot is free. Other fast star collisions use mass exchange. Distant bodies remain in the tree and in collision detection.

Mergers store the incoming spin and orbital angular momentum as remnant spin. Mass exchange and splits use spin to redirect the products within the incoming orbital energy budget, then store the angular momentum left over from the products' orbits as spin. Flybys apply a distance weighted tangential impulse at closest approach, with equal and opposite linear impulses and compensating spin torques. This is a short range approximation and uses the black hole's capture radius as its effective size. Flybys do not count as resolved collisions.

`Playback` scales elapsed wall time by the base playback rate and requested multiplier. It retains up to two steps of credit and caps visual prediction at one step. The event loop keeps at most one GPU submission in flight. `FramePacing` spaces out draws at higher speeds and lets ready steps take priority between draws. Skipping a draw leaves the physics timestep and collision resolution intact. If the compositor defers a redraw request, ready physics steps resume after a short grace period.

## Data contracts to keep in sync

- **Bodies and paths.** `simulation::Body` is four four-float vectors (64 bytes). [body.wgsl](src/simulation/body.wgsl) is prepended to the gravity, collision, and star shaders. `position_mass.w` holds mass, with zero for vacant slots. `velocity_radius.w` is positive for stars, negative for black holes, and zero for collisionless halo mass. `spin.xyz` stores intrinsic angular momentum in world coordinates and is zero for the halo and vacant slots. `Motion` contains the start position, mass, kicked velocity, and signed radius (32 bytes). The selected pair's resolver reads spin from the live bodies before either body is changed.
- **Contact ranking.** A contact choice packs the flyby flag, an 11-bit rank, and a 20-bit body slot. Hit ranks quantize time. Flyby ranks quantize closest separation relative to the range for that pair.
- **Mass tree.** WGSL `Node` and Rust `MassSample` are 32-byte records. A node stores its center and total mass plus its bounding radius. The tree is stored in breadth-first order with eight children per internal node. Camera readback uses one level of the tree and includes black-hole mass.
- **Instance order.** The renderer draws body slots, then the independent sky sphere, then the transient lights. Each body stores its own color and brightness. Light entries store world position and remaining lifetime. The light buffer has a sparse range for close passes and rotating pages for star–star impacts.
- **Camera coordinates.** `Camera::view` supplies world-space right, down, and forward vectors. `Camera::turn` rotates this frame in the direction of input. Holding any orbit key follows a great circle around the tracked center and carries the frame through both poles. Mouse drag also turns in the camera's local frame. `Projection::new` supplies the viewport and perspective factors used by follow framing and rendering. The shader subtracts camera position from stars and sparks. Sky directions respond only to camera orientation. Follow fitting trims far-out mass from the camera calculation.
- **Uniforms and dispatch.** `render::Params` pairs with `stars.wgsl::Params`, `simulation::gravity::Params` with `gravity.wgsl::Params`, and `simulation::collisions::Params` with `collisions.wgsl::Params`. Keep field order, padding, and binding indices compatible. The compute dispatch divisors in Rust must match the shader workgroup sizes.
- **HUD texture.** `Hud` rasterizes the bundled Open Sans Semibold with `ab_glyph` when the text or viewport changes. The right-aligned `Rg8Unorm` texture stores glyph coverage in red and panel coverage in green. `tonemap.wgsl::overlay` composites both on the scene.
- **GPU readback.** `Renderer` copies a tree level for camera framing and a separate 12-byte `CollisionStats` sample for the HUD after physics steps, then starts mapping only after submission. The collision sample holds live star and black-hole counts and a wrapping cumulative resolved-pair count. `Telemetry` samples at most ten times per wall-clock second and uses the difference from the sample at or before one second earlier. Keep rendering independent of readback completion.

## Verification

Run `cargo build --release --locked`. Run `cargo test --release --locked` for collision outcomes, angular momentum conservation, and spin dependent deflection. For shader, binding, or camera projection changes, also launch with `cargo run --release --locked` to exercise pipeline creation and draw calls. Check the affected inputs in the window. The app logs its adapter at startup. A software Vulkan run exercises the shaders but does not establish hardware performance.
