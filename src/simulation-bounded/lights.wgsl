// Scratch tail shared with the renderer. Each record stores a step stamp and
// a unit position. Each effect has a separate ring of per-step pages.
const SPARKS_PER_STEP = 24u;
const SPARK_STEPS = 12u;
const IMPACTS_PER_STEP = 16u;
const IMPACT_STEPS = 32u;
const SHOCKS_PER_STEP = 4u;
const SHOCK_STEPS = 128u;
const SPARK_SLOTS = SPARKS_PER_STEP * SPARK_STEPS;
const IMPACT_SLOTS = IMPACTS_PER_STEP * IMPACT_STEPS;

fn write_light(at: vec4<f32>, seed: u32, first: u32, per_step: u32, pages: u32) -> bool {
    let step = params.nodes.w;
    let slot_index = first + (step % pages) * per_step + seed % per_step;
    let address = params.nodes.y + slot_index * 5u;
    // Only one event writes any slot in this step. Drawing starts after the
    // complete compute submission, so it sees the associated position.
    let stamp = step + 1u;
    if atomicExchange(&scratch[address], stamp) == stamp { return false; }
    for (var axis = 0u; axis < 4u; axis++) {
        atomicStore(&scratch[address + 1u + axis], bitcast<u32>(at[axis]));
    }
    return true;
}

fn spark(at: vec4<f32>, seed: u32) {
    if random(seed) < 0.04 { write_light(at, seed, 0u, SPARKS_PER_STEP, SPARK_STEPS); }
}

fn impact_flash(at: vec4<f32>, seed: u32) {
    write_light(at, seed, SPARK_SLOTS, IMPACTS_PER_STEP, IMPACT_STEPS);
}

fn supernova_light(at: vec4<f32>, seed: u32) {
    impact_flash(at, seed);
    write_light(at, seed, SPARK_SLOTS + IMPACT_SLOTS, SHOCKS_PER_STEP, SHOCK_STEPS);
}

fn merger_light(at: vec4<f32>, seed: u32, neutron_involved: bool) {
    let first = SPARK_SLOTS + IMPACT_SLOTS + CLOSED_SHOCK_SLOTS + u32(neutron_involved) * CLOSED_MERGER_CLASS_SLOTS;
    // Try the other entry in this step's page if two encounters picked the same slot.
    if !write_light(at, seed, first, CLOSED_MERGERS_PER_STEP, CLOSED_MERGER_STEPS) {
        write_light(at, seed ^ 1u, first, CLOSED_MERGERS_PER_STEP, CLOSED_MERGER_STEPS);
    }
}
