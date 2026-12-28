// SPDX-License-Identifier: GPL-3.0-or-later

//! Random starting densities that belong to the molecule, not to how it was written down.
//!
//! The search for the lowest SCF state starts over from scrambled densities. Noise laid over the
//! density matrix as it stands is another noise when the atoms are listed in another order or the
//! molecule is turned, and once in thirty times that led a radical with many states into a different
//! one. So the noise is drawn in an order of the atoms and along axes that follow from the distances
//! between them, and carried over from there.

use crate::basis::Basis;
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::system::Molecule;

/// Distances (Bohr) and sums over them closer than this are the same.
const SAME: f64 = 1.0e-7;
/// An atom this close (Bohr) to a line or a plane is on it.
const FLAT: f64 = 1.0e-4;

/// The orders in which three p orbitals can be filled.
pub(crate) const TURNS: usize = 6;
const ORDERS: [[usize; 3]; TURNS] = [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
    [0, 2, 1],
    [2, 1, 0],
    [1, 0, 2],
];

/// The order and the axes that the noise is drawn in.
pub(crate) struct Scrambler {
    /// First orbital and number of orbitals of each atom.
    blocks: Vec<(usize, usize)>,
    /// Its electrons when it is neutral.
    valence: Vec<f64>,
    axes: [Vec3; 3],
}

/// Those of `among` for which `key` is smallest.
fn smallest(among: Vec<usize>, key: impl Fn(usize) -> f64) -> Vec<usize> {
    let least = among.iter().fold(f64::INFINITY, |m, &i| m.min(key(i)));
    let mut out = among;
    out.retain(|&i| key(i) <= least + SAME * least.abs().max(1.0));
    out
}

impl Scrambler {
    /// Where atoms are alike by symmetry any of them will do.
    pub fn new(molecule: &Molecule, basis: &Basis) -> Self {
        let n = molecule.atoms.len();
        let block = |i: usize| (basis.atom_offset[i], basis.atom_norb[i]);
        let lab = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let between = |i: usize, j: usize| {
            let d = molecule.atoms[j].position - molecule.atoms[i].position;
            match &molecule.cell {
                Some(cell) => cell.minimum_image(d),
                None => d,
            }
        };
        let surroundings: Vec<f64> = (0..n)
            .map(|i| {
                let from =
                    |j: usize| f64::from(molecule.atoms[j].z) / (1.0 + between(i, j).norm2());
                (0..n).map(from).sum()
            })
            .collect();
        let Some(&first) = smallest((0..n).collect(), |i| surroundings[i]).first() else {
            return Self {
                valence: Vec::new(),
                blocks: Vec::new(),
                axes: lab,
            };
        };
        let from_first: Vec<Vec3> = (0..n).map(|i| between(first, i)).collect();
        let choose = |among: Vec<usize>| {
            let left = smallest(among, |i| surroundings[i]);
            smallest(left, |i| from_first[i].norm())
        };
        // Where the atoms leave a direction open, one of the lattice settles it.
        let mut repeats: Vec<Vec3> = molecule.cell.iter().fold(Vec::new(), |mut out, c| {
            out.extend((0..3).filter(|&k| c.periodic[k]).map(|k| c.cell.col[k]));
            out
        });
        repeats.sort_by(|a, b| a.norm().total_cmp(&b.norm()));
        let mut axes = lab;
        let second = choose((0..n).filter(|&i| i != first).collect());
        let second = second.first().map(|&i| from_first[i]);
        if let Some(second) = second.or(repeats.first().copied()) {
            let e1 = second.normalized();
            let beside = |v: Vec3| v - e1 * v.dot(e1);
            let off_line = (0..n)
                .filter(|&i| beside(from_first[i]).norm() > FLAT)
                .collect();
            let third = smallest(choose(off_line), |i| (from_first[i] - second).norm());
            let third = third.first().map(|&i| from_first[i]);
            let across = repeats.iter().copied().find(|v| beside(*v).norm() > FLAT);
            let e2 = match third.or(across) {
                Some(v) => beside(v).normalized(),
                // On a line nothing tells one side from another.
                None => {
                    let least = lab
                        .into_iter()
                        .min_by(|a, b| a.dot(e1).abs().total_cmp(&b.dot(e1).abs()));
                    beside(least.unwrap_or(lab[0])).normalized()
                }
            };
            let e3 = e1.cross(e2);
            // A mirror image is the same molecule.
            let above = |i: usize| from_first[i].dot(e3);
            let off_plane = (0..n).filter(|&i| above(i).abs() > FLAT).collect();
            let side = smallest(choose(off_plane), |i| (from_first[i] - second).norm());
            let sign = side.first().map_or(1.0, |&i| above(i).signum());
            axes = [e1, e2, e3 * sign];
        }
        let place =
            |i: usize| axes.map(|e| (from_first[i].dot(e) / FLAT + 0.271_828).floor() as i64);
        let electrons = |&i: &usize| crate::data_tables::core_charge(molecule.atoms[i].z);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_cached_key(|&i| place(i));
        Self {
            blocks: order.iter().map(|&i| block(i)).collect(),
            valence: order.iter().map(electrons).collect(),
            axes,
        }
    }

    /// The densities with a fixed pseudo-random symmetric matrix added, or taken from the second
    /// one. An asymmetric start reaches states that keeping to the symmetry of the atoms hides.
    pub fn scrambled(&self, densities: &[Matrix], seed: u64, amplitude: f64) -> Vec<Matrix> {
        let noise = self.noise(densities[0].rows, seed, amplitude, true);
        let mut out = densities.to_vec();
        for (channel, p) in out.iter_mut().enumerate() {
            let sign = if channel == 0 { 1.0 } else { -1.0 };
            for (v, e) in p.as_mut_slice().iter_mut().zip(noise.as_slice()) {
                *v += sign * e;
            }
        }
        out
    }

    /// The density of separate atoms whose p orbitals are filled one after the other, not evenly: the
    /// `k`-th way to do so.
    ///
    /// A chain of equal atoms has bands of σ and π symmetry, and which of them are full makes for
    /// different states. An even start breaks no symmetry and has them all partly filled.
    pub fn atoms_filled_in_turn(&self, n: usize, k: usize) -> Matrix {
        let mut out = Matrix::zeros(n, n);
        for (which, &(at, m)) in self.blocks.iter().enumerate() {
            // Every atom alike in the first six, one the other way round than the next after that.
            let turn = ORDERS[(k + (k / TURNS) * which) % TURNS];
            let mut left = self.valence[which];
            let mut take = || {
                let filled = left.clamp(0.0, 2.0);
                left -= filled;
                filled
            };
            out[(at, at)] = take();
            if m < 4 {
                continue;
            }
            for axis in turn {
                let (e, filled) = (self.axes[axis].to_array(), take());
                for i in 0..3 {
                    for j in 0..3 {
                        out[(at + 1 + i, at + 1 + j)] += filled * e[i] * e[j];
                    }
                }
            }
        }
        out
    }

    /// Noise for the density between one cell and another, which is no symmetric matrix.
    pub fn between_cells(&self, n: usize, seed: u64, amplitude: f64) -> Matrix {
        self.noise(n, !seed, amplitude, false)
    }

    fn noise(&self, n: usize, seed: u64, amplitude: f64, symmetric: bool) -> Matrix {
        let mut state =
            0x2545_F491_4F6C_DD1D_u64.wrapping_add(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let orbitals: Vec<usize> = self.blocks.iter().flat_map(|&(at, m)| at..at + m).collect();
        let mut noise = Matrix::zeros(n, n);
        for (k, &i) in orbitals.iter().enumerate() {
            let last = if symmetric { k + 1 } else { orbitals.len() };
            for &j in &orbitals[..last] {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let r = (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                noise[(i, j)] = amplitude * r;
                if symmetric {
                    noise[(j, i)] = amplitude * r;
                }
            }
        }
        // The p orbitals so far lie along `axes`: `T N Tᵀ`.
        for _ in 0..2 {
            for &(at, m) in &self.blocks {
                if m < 4 {
                    continue;
                }
                for j in 0..n {
                    let along = [1, 2, 3].map(|k| noise[(at + k, j)]);
                    let turned =
                        self.axes[0] * along[0] + self.axes[1] * along[1] + self.axes[2] * along[2];
                    for (k, v) in turned.to_array().into_iter().enumerate() {
                        noise[(at + 1 + k, j)] = v;
                    }
                }
            }
            noise = noise.transpose();
        }
        noise
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Mat3;
    use crate::params::Am1Parameters;
    use crate::system::Atom;

    /// The noise of a molecule listed in another order, turned, mirrored and moved is its noise, so
    /// treated.
    #[test]
    fn the_noise_goes_with_the_molecule() {
        let atoms = [
            (8, [0.265, 1.0315, 1.2283]),
            (6, [1.5975, 0.1963, 0.9123]),
            (7, [0.0, 0.0, 0.0]),
            (1, [0.9781, -2.0786, 1.8427]),
            (8, [1.8769, 1.4519, 0.3676]),
        ]
        .map(|(z, x)| Atom {
            z,
            position: Vec3::new(x[0], x[1], x[2]) * 1.9,
        });
        let (c, s) = (0.6, 0.8);
        let turn = Mat3::from_columns(
            Vec3::new(c, s, 0.0),
            Vec3::new(-s * c, c * c, s),
            Vec3::new(s * s, -c * s, c),
        );
        let order = [3, 0, 4, 2, 1];
        let params = Am1Parameters::standard().unwrap();
        for mirror in [1.0, -1.0] {
            let here = Molecule::new(atoms.to_vec());
            let there = Molecule::new(
                order
                    .iter()
                    .map(|&i| Atom {
                        z: atoms[i].z,
                        position: (turn.mul_vec(atoms[i].position) + Vec3::new(3.0, 1.0, -2.0))
                            * mirror,
                    })
                    .collect(),
            );
            let (a, b) = (
                Basis::build(&here, &params).unwrap(),
                Basis::build(&there, &params).unwrap(),
            );
            let p = Scrambler::new(&here, &a).noise(a.nao, 3, 1.0, true);
            let q = Scrambler::new(&there, &b).noise(b.nao, 3, 1.0, true);
            let turned = |i: usize, k: usize| -> [f64; 4] {
                if k == 0 {
                    return [1.0, 0.0, 0.0, 0.0];
                }
                // The `k`-th component of the turned orbital in terms of those of atom `i`.
                debug_assert!(atoms[i].z > 1);
                let row = [0, 1, 2].map(|x| mirror * turn.col[x].get(k - 1));
                [0.0, row[0], row[1], row[2]]
            };
            for (ia, &i) in order.iter().enumerate() {
                for (ja, &j) in order.iter().enumerate() {
                    for k in 0..b.atom_norb[ia] {
                        for l in 0..b.atom_norb[ja] {
                            let (u, v) = (turned(i, k), turned(j, l));
                            let mut expected = 0.0;
                            for m in 0..a.atom_norb[i] {
                                for o in 0..a.atom_norb[j] {
                                    expected += u[m]
                                        * v[o]
                                        * p[(a.atom_offset[i] + m, a.atom_offset[j] + o)];
                                }
                            }
                            let got = q[(b.atom_offset[ia] + k, b.atom_offset[ja] + l)];
                            assert!((got - expected).abs() < 1.0e-9, "{got} {expected}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_line_an_atom_and_a_symmetric_molecule_have_axes() {
        let params = Am1Parameters::standard().unwrap();
        let at = |z, x: f64, y: f64| Atom {
            z,
            position: Vec3::new(x, y, 0.0),
        };
        for atoms in [
            vec![at(8, 1.0, 2.0)],
            vec![at(6, 0.0, 0.0), at(8, 2.0, 1.0), at(8, -2.0, -1.0)],
            vec![
                at(6, 2.0, 0.0),
                at(6, 0.0, 2.0),
                at(6, -2.0, 0.0),
                at(6, 0.0, -2.0),
            ],
        ] {
            let molecule = Molecule::new(atoms);
            let basis = Basis::build(&molecule, &params).unwrap();
            let s = Scrambler::new(&molecule, &basis);
            for i in 0..3 {
                for j in 0..3 {
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!((s.axes[i].dot(s.axes[j]) - expected).abs() < 1.0e-12);
                }
            }
            assert_eq!(s.blocks.len(), molecule.atoms.len());
        }
    }
}
