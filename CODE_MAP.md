# Galaxy demo code map

Start here to find where a change belongs. [README.md](README.md) describes how to run the demo and use its controls. [AGENTS.md](AGENTS.md) describes how to maintain this map.

## Where to make a change

| Change | Start here | Check alongside it |
| --- | --- | --- |
| Window, keyboard bindings, speed range, or `--impact` parsing | [app.rs](src/app.rs), `App::handle_key`, `App::handle_window_event`, and `encounter_impact` | [camera module](src/camera/mod.rs) for what camera commands do. [README.md](README.md) for user-facing controls. |
| Manual camera movement, orbit, or field of view | [camera module](src/camera/mod.rs), `Camera`, `View`, and `Projection` | [follow.rs](src/camera/follow.rs) uses the same projection for framing. [render module](src/render/mod.rs) sends it to [stars.wgsl](src/render/stars.wgsl). |
| Follow target, outliers, or automatic framing | [follow.rs](src/camera/follow.rs), `Framing::from_mass`, `distance`, and `position` | `Camera::update` in [camera module](src/camera/mod.rs) applies easing. `MassReadback` handles asynchronous copies. |
| Number, shape, or colors of galaxies or stars | [galaxy.rs](src/simulation/galaxy.rs), `InitialScene::new`, `Progenitor::disc_particle`, and `halo_particle` | Initial conditions only. Star glow size is a rendering setting in [stars.wgsl](src/render/stars.wgsl). |
| Simulation speed, integration, or gravity performance | [simulation module](src/simulation/mod.rs), `Simulation::advance` and `step`; [gravity.wgsl](src/simulation/gravity.wgsl) | [app.rs](src/app.rs) owns the requested speed range. `LIMIT` reflects the step budget. |
| Spark density, trigger distance, lifetime, or brightness | [sparks.rs](src/simulation/sparks.rs) sets the sample rates; [sparks.wgsl](src/simulation/sparks.wgsl) finds encounters and ages lights | [stars.wgsl](src/render/stars.wgsl) draws spark color, size, and fade from the remaining lifetime. |
| GPU initialization, window surface, or render pass order | [render module](src/render/mod.rs), `Renderer::new`, `resize`, and `render` | Modifying a shader binding also requires checking the host layout and bind group. |
| Tone mapping or status overlay | [tonemap.wgsl](src/render/tonemap.wgsl); [hud.rs](src/render/hud.rs), `Hud::new`, `LimitCaption`, and the glyph table | The render module holds `LIMIT` across intermittent slow frames. `FOLLOW` reflects the automatic camera mode, independently of manual orbit tracking. |

## Startup and frame flow

[main.rs](src/main.rs) calls `app::run`. The app parses launch options, creates the winit window, seeds `InitialScene`, and passes it to `Renderer::new`. The initial galaxies are sampling recipes. After upload, their stars and mass particles evolve in shared world coordinates without galaxy membership or a scripted path.

```mermaid
flowchart TD
    A["App::draw<br/>Time and input state"] --> B["Camera::update<br/>Uses latest completed mass sample when tracking"]
    B --> C["Renderer::render<br/>Acquire surface frame"]
    C --> D["Simulation::advance<br/>Zero or more fixed physics steps"]
    D --> E["Copy current mass if tracking and sample is due"]
    E --> F["Draw stars, sky and sparks into HDR texture"]
    F --> G["Tone map, draw HUD and submit"]
    G --> H["Start asynchronous mass mapping if requested<br/>Present surface frame"]
    H -. "Later frames consume completed samples" .-> B
```

Each physics step reads the current live mass buffer, writes the next mass state into the alternate buffer, samples the old mass state onto the acceleration grid, advances the tracers, and updates sparks from the new tracer positions. It then switches the active mass buffer. Tracers use interpolated grid forces inside the grid and direct gravity outside it, with a blend at the boundary.

`Simulation::advance` scales elapsed wall time by the base playback rate and the requested multiplier. It keeps the integration timestep fixed, discards catch-up time beyond its adaptive step budget, and returns the leftover time for visual position prediction.

## Data contracts to keep in sync

- **Particles.** `simulation::Particle` is two `[f32; 4]` values (32 bytes), mirrored by `Particle` in `gravity.wgsl`, `stars.wgsl`, and `sparks.wgsl`. `position_mass.w` is mass. `velocity.w` marks whether the first half kick has happened. The live mass particles source gravity. The visible tracers have zero mass and no physical radius. Spark proximity does not change motion.
- **Instance order.** `InitialScene::appearance` starts with one color and brightness entry per tracer, in the same order as `InitialScene::stars`. Remaining entries are sky directions and brightness. The renderer appends spark instances after that range. Spark entries store a world position and remaining lifetime in `Sparks::lights`, exposed to the renderer by `Simulation::spark_lights`.
- **Camera coordinates.** `Camera::view` supplies world-space right, down, and forward vectors. `Projection::new` supplies the viewport and perspective factors used by follow framing and rendering. The shader subtracts camera position from tracers and sparks. Sky directions respond only to camera orientation. Follow fitting trims far-out mass from the camera calculation.
- **Uniforms and dispatch.** `render::Params` pairs with `stars.wgsl::Params`, `SimulationParams` with `gravity.wgsl::Simulation`, `simulation::sparks::Params` with `sparks.wgsl::Params`, and `render::hud::Hud` with `tonemap.wgsl::Hud`. Keep field order, padding, and binding indices compatible. The compute dispatch divisors in Rust must match the shader workgroup sizes.
- **GPU readback.** `Renderer` copies the active mass buffer after physics steps, then starts mapping only after submission. `App` consumes a completed, recent sample on a later frame. Keep rendering independent of readback completion.

## Verification

Run `cargo build --release --locked`. For shader, binding, or camera projection changes, also launch with `cargo run --release --locked` to exercise pipeline creation and draw calls. Check the affected inputs in the fullscreen window. The app logs its adapter at startup. A software Vulkan run exercises the shaders but does not establish hardware performance.
