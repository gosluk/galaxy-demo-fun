// Sparse interpolation on the eight faces of a 4D cube projected onto S³.
use super::{geometry::{add, length, scale, tangent, Vector}, tree::{Source, Tree}};
use std::collections::HashMap;

const CELL_SIZE: f64 = 0.12;
const MIN_DENSE_COUNT: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Cell {
    face: u8,
    index: [i32; 3],
}

fn cell(at: Vector, spacing: f64) -> (Cell, [f64; 3]) {
    let axis = (0..4).max_by(|&a, &b| at[a].abs().total_cmp(&at[b].abs())).unwrap();
    let major = at[axis];
    let chart: [f64; 3] = std::array::from_fn(|i| at[if i < axis { i } else { i + 1 }] / (major.abs() * spacing));
    let index = chart.map(|x| x.floor() as i32);
    let offset = std::array::from_fn(|i| chart[i] - f64::from(index[i]));
    (Cell { face: 2 * axis as u8 + u8::from(major < 0.0), index }, offset)
}

impl Cell {
    fn corner(self, corner: usize) -> Self {
        Self { index: std::array::from_fn(|axis| self.index[axis] + ((corner >> axis) & 1) as i32), ..self }
    }

    fn position(self, spacing: f64) -> Vector {
        let axis = (self.face / 2) as usize;
        let sign = if self.face % 2 == 0 { 1.0 } else { -1.0 };
        let raw = std::array::from_fn(|i| {
            if i == axis { sign }
            else { f64::from(self.index[if i < axis { i } else { i - 1 }]) * spacing }
        });
        scale(raw, length(raw).recip())
    }
}

pub(super) fn sample(
    sources: &[Source], ordinary: impl Iterator<Item = bool>, tree: &Tree, radius: f64, opening: f64,
) -> Vec<Option<Vector>> {
    let spacing = (CELL_SIZE / radius).min(0.1);
    let mut occupancy = HashMap::<Cell, usize>::new();
    let locations: Vec<_> = sources.iter().zip(ordinary).map(|(source, ordinary)| {
        if !ordinary { return None; }
        let (cell, offset) = cell(source.at, spacing);
        *occupancy.entry(cell).or_default() += 1;
        Some((cell, offset))
    }).collect();
    let mut corners = HashMap::new();
    sources.iter().zip(locations).map(|(source, location)| {
        let (cell, offset) = location?;
        if occupancy[&cell] < MIN_DENSE_COUNT { return None; }
        let mut result = [0.0; 4];
        for i in 0..8 {
            let corner = cell.corner(i);
            let value = *corners.entry(corner).or_insert_with(|| {
                tree.field(corner.position(spacing), None, sources, radius, opening)
            });
            let weight = offset.iter().enumerate()
                .map(|(axis, &fraction)| if (i >> axis) & 1 == 1 { fraction } else { 1.0 - fraction })
                .product();
            result = add(result, scale(value, weight));
        }
        Some(tangent(source.at, result))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation_bounded::geometry::{dot, seed};

    #[test]
    fn dense_mesh_agrees_with_tree_and_skips_compacts() {
        let radius = 10.0;
        let sources: Vec<_> = (0..400).map(|i| Source {
            at: seed([0.02 + (i % 11) as f64 * 0.003, 0.03, 0.02], [0.0; 3], radius).0,
            mass: 0.001,
        }).chain([Source { at: seed([0.2, 0.03, 0.02], [0.0; 3], radius).0, mass: 1.0 }]).collect();
        let tree = Tree::new(&sources);
        let mesh = sample(&sources, (0..sources.len()).map(|i| i < 400), &tree, radius, 0.55);
        assert!(mesh[400].is_none());
        for (i, sample) in mesh.into_iter().take(400).enumerate() {
            let result = sample.unwrap();
            let direct = tree.acceleration(i, &sources, radius, 0.0);
            assert!(length(add(result, scale(direct, -1.0))) < 0.18 * length(direct));
            assert!(dot(result, sources[i].at).abs() < 1e-12);
        }
    }
}
