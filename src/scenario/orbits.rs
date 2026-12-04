#[derive(Clone, Copy)]
pub(super) struct State {
    pub position: [f32; 3],
    pub velocity: [f32; 3],
}

// The relative state points from the first body (or group) to the second.
pub(super) fn barycentric([first, second]: [f32; 2], relative: State) -> [State; 2] {
    let total = first + second;
    [-second / total, first / total].map(|fraction| State {
        position: relative.position.map(|value| value * fraction),
        velocity: relative.velocity.map(|value| value * fraction),
    })
}
