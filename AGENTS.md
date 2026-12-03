# Working in this repository

- Read [CODE_MAP.md](CODE_MAP.md) before editing. Use the change guide there to find the owner of the behavior and any paired Rust or WGSL code.
- Review and update [CODE_MAP.md](CODE_MAP.md) in the same patch after every change. Revise any affected file or symbol references, flows, settings, data contracts, or verification steps. When the existing map still describes the result, leave its text in place and mention that you checked it. Keep the map focused on current behavior.
- Run `cargo build --release --locked` for Rust or shader changes. Launch the release binary after changing WGSL, bind groups, buffer layouts, or renderer startup so wgpu validates the pipelines at runtime.
- Leave changes uncommitted unless the user requests a commit.
