// SPDX-License-Identifier: GPL-3.0-or-later

//! Smearing must not leave the SCF in a state above the one that it finds without.
//!
//! `F = E − T S` of the lowest state falls with the temperature, `dF/dT = −S`. These chains have a
//! gap that closes on the way from the first guess, and until 1.0.0 the SCF settled in the metallic
//! state it met there, up to 0.6 eV too high, from some temperature on.

use am1_rs::math::Vec3;
use am1_rs::pbc::{run_pbc_scf, KMesh, PbcOptions};
use am1_rs::{Am1Parameters, Atom, Lattice, Molecule};

const ANG: f64 = am1_rs::constants::ANGSTROM_TO_BOHR;

/// `F` in eV at rising temperatures for a chain of `z` at `places`, repeating every `repeat` Å.
fn free_energies(z: u8, places: &[[f64; 3]], repeat: f64, k: usize) -> Vec<(f64, f64)> {
    let params = Am1Parameters::standard().unwrap();
    let v = |x: [f64; 3]| Vec3::new(x[0], x[1], x[2]) * ANG;
    let cell = Lattice::from_vectors(
        v([repeat, 0.0, 0.0]),
        v([0.0, 30.0, 0.0]),
        v([0.0, 0.0, 30.0]),
        [true, false, false],
    )
    .unwrap();
    let atom = |x: &[f64; 3]| Atom { z, position: v(*x) };
    let chain = Molecule::new(places.iter().map(atom).collect()).with_cell(cell);
    let at = |kt: f64| {
        let options = PbcOptions {
            kmesh: KMesh::MonkhorstPack([k, 1, 1]),
            smearing_ev: kt,
            ..PbcOptions::default()
        };
        let r = run_pbc_scf(&chain, &params, &options).unwrap();
        assert!(r.converged, "{z} every {repeat} at {kt} eV");
        (kt, r.free_energy_ev())
    };
    [0.0, 0.02, 0.05, 0.1, 0.2, 0.4].map(at).to_vec()
}

fn check(z: u8, places: &[[f64; 3]], repeat: f64, k: usize) -> f64 {
    let found = free_energies(z, places, repeat, k);
    for pair in found.windows(2) {
        assert!(
            pair[1].1 < pair[0].1 + 1.0e-4,
            "{z} every {repeat}, {k} k points: {found:?}"
        );
    }
    found[0].1
}

#[test]
fn the_free_energy_never_rises_with_the_temperature() {
    for (z, second, repeat, k) in [
        (6, [1.3, 0.0, 0.0], 2.6, 8),
        (13, [2.6, 0.0, 0.2], 5.2, 6),
        (14, [2.2, 0.0, 0.3], 4.4, 6),
        (5, [1.6, 0.0, 0.2], 3.2, 6),
    ] {
        check(z, &[[0.0; 3], second], repeat, k);
    }
}

/// Here the search over a metal's states stopped at one 1.8, 1.2 and 0.2 eV above the lowest.
#[test]
fn a_metallic_state_is_not_taken_for_the_lowest() {
    for (z, places, repeat, k, known) in [
        (6, vec![[0.0; 3]], 1.42, 4, -125.0873),
        (14, vec![[0.0; 3]], 2.276, 4, -81.2287),
        (16, vec![[0.0; 3], [2.325, 0.0, 0.0]], 4.65, 6, -385.8106),
        // Bands of σ and π symmetry mix in the lowest state of this one,
        (14, vec![[0.0; 3]], 2.57, 4, -80.2897),
        // and here every k point has whole bands, but not the same number of them.
        (6, vec![[0.0; 3]], 1.623, 6, -123.2139),
    ] {
        let lowest = check(z, &places, repeat, k);
        assert!(lowest < known + 1.0e-3, "{z}: {lowest}, not {known}");
    }
}

/// With smearing this layer of germanium settled at once in an insulating state 0.03 eV above the one
/// found without, and was not looked at any further.
#[test]
fn a_wide_gap_with_smearing_is_compared_with_the_state_without() {
    let params = Am1Parameters::standard().unwrap();
    let (a, wide) = (3.65 * ANG, 20.0 * ANG);
    let atom = |x: f64| Atom {
        z: 32,
        position: Vec3::new(x, x, 0.0),
    };
    let net = Molecule::new(vec![atom(0.0), atom(0.5 * a)]).with_cell(
        Lattice::from_vectors(
            Vec3::new(a, 0.0, 0.0),
            Vec3::new(0.0, a, 0.0),
            Vec3::new(0.0, 0.0, wide),
            [true, true, false],
        )
        .unwrap(),
    );
    let free = |kt: f64| {
        let options = PbcOptions {
            kmesh: KMesh::MonkhorstPack([4, 4, 1]),
            smearing_ev: kt,
            ..PbcOptions::default()
        };
        let r = run_pbc_scf(&net, &params, &options).unwrap();
        r.free_energy_ev()
    };
    let (without, with) = (free(0.0), free(0.05));
    assert!(with < without + 1.0e-4, "{with} above {without}");
}

/// Silicene is the same sheet whichever lattice vectors it is written with. With two of the three it
/// stayed at the saddle point between its two buckled states, whose wells are narrow.
#[test]
fn a_sheet_has_one_energy_in_any_choice_of_its_lattice_vectors() {
    let params = Am1Parameters::standard().unwrap();
    let (bond, buckle) = (2.28_f64, 0.45);
    let a = (3.0 * (bond * bond - buckle * buckle)).sqrt();
    let h = 0.5 * 3.0_f64.sqrt() * a;
    let v = |x: [f64; 3]| Vec3::new(x[0], x[1], x[2]) * ANG;
    let atom = |x: [f64; 3]| Atom {
        z: 14,
        position: v(x),
    };
    let sheet = Molecule::new(vec![
        atom([0.0; 3]),
        atom([0.0, a / 3.0_f64.sqrt(), buckle]),
    ]);
    let options = PbcOptions {
        kmesh: KMesh::MonkhorstPack([3, 3, 1]),
        ..PbcOptions::default()
    };
    for second in [[-0.5 * a, h, 0.0], [0.5 * a, h, 0.0]] {
        let cell = [v([a, 0.0, 0.0]), v(second), v([0.0, 0.0, 20.0])];
        for [x, y] in [[0, 1], [1, 0]] {
            let cell =
                Lattice::from_vectors(cell[x], cell[y], cell[2], [true, true, false]).unwrap();
            let r = run_pbc_scf(&sheet.clone().with_cell(cell), &params, &options).unwrap();
            assert!((r.total_ev + 165.320277).abs() < 1.0e-5, "{}", r.total_ev);
            assert_eq!(r.stable, Some(true));
        }
    }
}

/// 160 orbitals times k points still get the long search. The short one ends 1.7 eV higher.
#[test]
fn a_small_cell_is_searched_for_long_enough() {
    let params = Am1Parameters::standard().unwrap();
    let v = |x: [f64; 3]| Vec3::new(x[0], x[1], x[2]) * ANG;
    let chain = [
        [-0.011099, 0.052499, 0.048123],
        [2.731517, 0.536354, 0.024648],
        [5.237818, 0.009778, 0.107804],
        [7.816933, 0.460453, 0.019419],
        [10.660009, -0.062653, -0.023682],
        [13.212702, 0.689945, -0.048169],
    ];
    let cell = Lattice::from_vectors(
        v([15.84, 0.0, 0.0]),
        v([0.0, 25.0, 0.0]),
        v([0.0, 0.0, 25.0]),
        [true, false, false],
    );
    let atom = |x: [f64; 3]| Atom {
        z: 32,
        position: v(x),
    };
    let chain = Molecule::new(chain.map(atom).to_vec()).with_cell(cell.unwrap());
    let options = PbcOptions {
        kmesh: KMesh::MonkhorstPack([10, 1, 1]),
        smearing_ev: 0.1,
        ..PbcOptions::default()
    };
    let r = run_pbc_scf(&chain, &params, &options).unwrap();
    assert!(r.free_energy_ev() < -486.43, "{}", r.free_energy_ev());
}
