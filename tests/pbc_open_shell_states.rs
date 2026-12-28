// SPDX-License-Identifier: GPL-3.0-or-later

//! Radicals beside an ion under a cell. The hole of a π radical turns there for a few meV, and what
//! moves an electron from the ion to it is an excitation by itself, with the smallest gap of all.

use am1_rs::math::Vec3;
use am1_rs::pbc::{pbc_energy_and_gradient, run_pbc_scf, KMesh, PbcOptions};
use am1_rs::{Am1Error, Am1Parameters, Atom, Lattice, Molecule};

const ANG: f64 = am1_rs::constants::ANGSTROM_TO_BOHR;

fn system(
    atoms: &[(u8, [f64; 3])],
    cell: [[f64; 3]; 3],
    periodic: [bool; 3],
    axes: [usize; 3],
) -> Molecule {
    let v = |x: [f64; 3]| Vec3::new(x[axes[0]], x[axes[1]], x[axes[2]]) * ANG;
    let atoms = atoms.iter().map(|&(z, x)| Atom { z, position: v(x) });
    let cell = Lattice::from_vectors(v(cell[0]), v(cell[1]), v(cell[2]), periodic).unwrap();
    Molecule::new(atoms.collect()).with_cell(cell)
}

fn radical_anion(kmesh: [usize; 3], max_iter: usize) -> PbcOptions {
    PbcOptions {
        kmesh: KMesh::MonkhorstPack(kmesh),
        charge: -1.0,
        multiplicity: 2,
        max_scf: max_iter,
        smearing_ev: 0.0,
        ..PbcOptions::default()
    }
}

/// The stability analysis settled on three charge transfers and stopped, with a negative curvature
/// still ahead. Which of two states 4 meV apart came out depended on the axes, and both were
/// reported as stable.
#[test]
fn the_state_does_not_depend_on_the_axes() {
    let params = Am1Parameters::standard().unwrap();
    let atoms = [
        (17, [-4.82, 12.93, 3.17]),
        (8, [0.01, 0.69, 0.65]),
        (1, [0.12, 0.89, -0.29]),
    ];
    let cell = [[1.57, 6.85, -3.05], [0.89, 1.29, 4.42], [-7.42, 4.32, 1.92]];
    let options = radical_anion([1, 3, 1], 300);
    let mut found = Vec::new();
    for axes in [[0, 1, 2], [1, 2, 0], [2, 0, 1], [1, 0, 2]] {
        let m = system(&atoms, cell, [false, true, false], axes);
        let (r, g) = pbc_energy_and_gradient(&m, &params, &options).unwrap();
        assert_eq!(r.stable, Some(true));
        found.push((r.total_ev, g.gradient[1].norm()));
    }
    for f in &found {
        assert!((f.0 - found[0].0).abs() < 1.0e-6, "{found:?}");
        assert!((f.1 - found[0].1).abs() < 1.0e-4, "{found:?}");
    }
    assert!(found[0].0 < -706.794, "{found:?}");
}

/// Two charged layers far apart, close to a metal: the SCF does not settle, and the search for other
/// states went on from the last density of a minimization, which has no bands, with an index error.
#[test]
fn one_that_does_not_converge_says_so() {
    let params = Am1Parameters::standard().unwrap();
    let atoms = [
        (8, [0.0, 0.0, 0.0]),
        (1, [0.91, 0.0, 0.34]),
        (8, [3.81, -3.92, -9.27]),
        (1, [3.75, -3.01, -8.92]),
    ];
    let cell = [
        [2.4, -2.41, 4.83],
        [-3.37, 7.52, 10.44],
        [-4.75, -1.9, 2.23],
    ];
    let m = system(&atoms, cell, [true, false, true], [0, 1, 2]);
    for max_iter in [40, 100, 150] {
        match run_pbc_scf(&m, &params, &radical_anion([1, 3, 1], max_iter)) {
            Ok(r) => assert!(r.converged || r.iterations <= max_iter),
            Err(e) => assert!(matches!(e, Am1Error::ScfNotConverged { .. }), "{e}"),
        }
    }
}
