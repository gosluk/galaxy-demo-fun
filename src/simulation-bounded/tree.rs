use super::geometry::{add, length, pair_acceleration, scale, Vector};

const LEAF: usize = 12;

#[derive(Clone, Copy)]
pub(super) struct Source {
    pub at: Vector,
    pub mass: f64,
}

struct Node {
    low: Vector,
    high: Vector,
    center: Source,
    diameter: f64,
    start: usize,
    end: usize,
    next: usize,
    reach: f64,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct GpuNode {
    low: [f32; 4],
    high: [f32; 4],
    center: [f32; 4],
    range: [u32; 4],
    properties: [f32; 4],
}

pub(super) struct Tree {
    nodes: Vec<Node>,
    order: Vec<usize>,
}

impl Tree {
    pub fn new(sources: &[Source]) -> Self {
        let mut tree = Self { nodes: Vec::new(), order: (0..sources.len()).collect() };
        if !sources.is_empty() {
            build(&mut tree.nodes, &mut tree.order, sources, 0);
        }
        tree
    }

    pub fn acceleration(&self, index: usize, sources: &[Source], radius: f64, opening: f64) -> Vector {
        let at = sources[index].at;
        let softening_squared = (f64::from(crate::simulation::SOFTENING) / radius).min(0.15).powi(2);
        let opening_squared = opening * opening;
        let mut sum = [0.0; 4];
        let mut cursor = 0;
        while let Some(node) = self.nodes.get(cursor) {
            if node.next == cursor + 1 {
                for &other in &self.order[node.start..node.end] {
                    if index != other {
                        let source = sources[other];
                        sum = add(sum, pair_acceleration(at, source.at, source.mass, radius));
                    }
                }
                cursor += 1;
            } else {
                let distance = distance_squared(at, node);
                // Nearby nodes smaller than the softening length can also
                // be grouped. A node containing the query must be opened.
                let smooth = if distance < 0.1 { softening_squared } else { 0.0 };
                if node.center.mass > 0.0 && distance > 0.0
                    && node.diameter * node.diameter < opening_squared * (distance + smooth)
                {
                    sum = add(sum, pair_acceleration(at, node.center.at, node.center.mass, radius));
                    cursor = node.next;
                } else {
                    cursor += 1;
                }
            }
        }
        sum
    }

    pub fn gpu_data(&self) -> (Vec<GpuNode>, Vec<u32>) {
        let nodes = self.nodes.iter().enumerate().map(|(i, node)| GpuNode {
            low: node.low.map(|x| x as f32),
            high: node.high.map(|x| x as f32),
            center: node.center.at.map(|x| x as f32),
            range: [node.start as u32, node.end as u32, node.next as u32, u32::from(node.next == i + 1)],
            properties: [node.center.mass as f32, node.diameter as f32, 0.0, 0.0],
        }).collect();
        (nodes, self.order.iter().map(|&i| i as u32).collect())
    }

    pub fn set_reaches(&mut self, reaches: &[f64]) {
        for index in (0..self.nodes.len()).rev() {
            let node = &self.nodes[index];
            self.nodes[index].reach = if node.next == index + 1 {
                self.order[node.start..node.end].iter().map(|&i| reaches[i]).fold(0.0, f64::max)
            } else {
                let left = index + 1;
                self.nodes[left].reach.max(self.nodes[self.nodes[left].next].reach)
            };
        }
    }

    pub fn candidates(&self, at: Vector, reach: f64, mut visit: impl FnMut(usize)) {
        let mut cursor = 0;
        while let Some(node) = self.nodes.get(cursor) {
            if distance_squared(at, node) > (reach + node.reach).powi(2) {
                cursor = node.next;
                continue;
            }
            if node.next == cursor + 1 {
                for &other in &self.order[node.start..node.end] {
                    visit(other);
                }
            }
            cursor += 1;
        }
    }
}

fn distance_squared(at: Vector, node: &Node) -> f64 {
    at.into_iter().enumerate()
        .map(|(i, x)| (x - x.clamp(node.low[i], node.high[i])).powi(2))
        .sum()
}

fn build(nodes: &mut Vec<Node>, indices: &mut [usize], sources: &[Source], start: usize) {
    let mut low = [f64::INFINITY; 4];
    let mut high = [f64::NEG_INFINITY; 4];
    let mut mass = 0.0;
    let mut moment = [0.0; 4];
    for &index in indices.iter() {
        let source = sources[index];
        for axis in 0..4 {
            low[axis] = low[axis].min(source.at[axis]);
            high[axis] = high[axis].max(source.at[axis]);
            moment[axis] += source.at[axis] * source.mass;
        }
        mass += source.mass;
    }
    let norm = length(moment);
    // A broad node with a near-zero moment has no useful center.
    let center = if norm > 0.5 * mass {
        Source { at: scale(moment, norm.recip()), mass }
    } else {
        Source { at: [0.0; 4], mass: 0.0 }
    };
    let span = add(high, scale(low, -1.0));
    let index = nodes.len();
    nodes.push(Node { low, high, center, diameter: length(span), start, end: start + indices.len(), next: 0, reach: 0.0 });
    if indices.len() > LEAF {
        let axis = (0..4).max_by(|&a, &b| span[a].total_cmp(&span[b])).unwrap();
        let middle = indices.len() / 2;
        indices.select_nth_unstable_by(middle, |&a, &b| sources[a].at[axis].total_cmp(&sources[b].at[axis]));
        let (left, right) = indices.split_at_mut(middle);
        build(nodes, left, sources, start);
        build(nodes, right, sources, start + middle);
    }
    nodes[index].next = nodes.len();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation_bounded::geometry::seed;

    #[test]
    fn hierarchy_matches_direct_forces_across_the_sphere() {
        let radius = 1.0;
        let sources: Vec<_> = (0..600).map(|i| {
            let t = i as f64 * 0.173;
            let at = seed([3.1 * t.cos(), t.sin(), 0.3 * (t * 7.1).sin()], [0.0; 3], radius).0;
            Source { at, mass: 1.0 / 600.0 }
        }).collect();
        let tree = Tree::new(&sources);
        for (i, source) in sources.iter().enumerate().step_by(7) {
            let direct = sources.iter().enumerate().filter(|(j, _)| i != *j)
                .fold([0.0; 4], |sum, (_, other)| add(sum, pair_acceleration(source.at, other.at, other.mass, radius)));
            assert!(length(add(direct, scale(tree.acceleration(i, &sources, radius, 0.0), -1.0))) < 1e-12);
            assert!(length(add(direct, scale(tree.acceleration(i, &sources, radius, 0.45), -1.0))) < 0.015);
        }
    }

    #[test]
    fn softened_dense_nodes_keep_direct_force_accuracy() {
        let radius = 100.0;
        let sources: Vec<_> = (0..800).map(|i| {
            let t = i as f64 * 0.213;
            let at = seed([0.025 * t.cos(), 0.03 * t.sin(), 0.01 * (t * 5.1).sin()], [0.0; 3], radius).0;
            Source { at, mass: 1.0 / 800.0 }
        }).collect();
        let tree = Tree::new(&sources);
        for (i, source) in sources.iter().enumerate().step_by(11) {
            let direct = sources.iter().enumerate().filter(|(j, _)| i != *j)
                .fold([0.0; 4], |sum, (_, other)| add(sum, pair_acceleration(source.at, other.at, other.mass, radius)));
            let approximate = tree.acceleration(i, &sources, radius, 0.55);
            assert!(length(add(direct, scale(approximate, -1.0))) < 0.03 * length(direct));
        }
    }

    #[test]
    fn broad_phase_covers_large_reaches_and_neighbors_near_antipode() {
        let mut sources: Vec<_> = (0..100).map(|i| Source {
            at: seed([0.06 * i as f64, 0.0, 0.0], [0.0; 3], 1.0).0, mass: 1.0,
        }).collect();
        sources[99].at = seed([-3.133, 0.0, 0.0], [0.0; 3], 1.0).0;
        let mut reaches = vec![0.04; sources.len()];
        reaches[0] = 2.0;
        let mut tree = Tree::new(&sources);
        tree.set_reaches(&reaches);
        let mut got = Vec::new();
        tree.candidates(sources[52].at, reaches[52], |i| got.push(i));
        assert!(got.contains(&99) && got.contains(&0) && got.len() < sources.len());
        for i in 0..sources.len() {
            if length(add(sources[52].at, scale(sources[i].at, -1.0))) <= reaches[52] + reaches[i] {
                assert!(got.contains(&i));
            }
        }
    }
}
