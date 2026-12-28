// SPDX-License-Identifier: GPL-3.0-or-later

//! Zincblende and sheet compounds: large charges, small cells, and symmetry that says what the
//! answer has to be. Each of these came out wrong in 0.2.3 through what lies beyond the pair list.

use am1_rs::lattice::Lattice;
use am1_rs::math::Vec3;
use am1_rs::pbc::{
    frequencies_dfpt, pbc_energy_and_gradient, ForceConstants, KMesh, KPoint, PbcOptions,
};
use am1_rs::{Am1Options, Am1Parameters, Atom, Molecule};

const ANG: f64 = am1_rs::constants::ANGSTROM_TO_BOHR;

fn zincblende(z: [u8; 2], a: f64, shift: Vec3) -> Molecule {
    let h = 0.5 * a * ANG;
    let cell = Lattice::from_vectors(
        Vec3::new(0.0, h, h),
        Vec3::new(h, 0.0, h),
        Vec3::new(h, h, 0.0),
        [true; 3],
    )
    .unwrap();
    let second = Vec3::new(0.5 * h, 0.5 * h, 0.5 * h) + shift;
    let atom = |z, position| Atom { z, position };
    Molecule::new(vec![atom(z[0], Vec3::zero()), atom(z[1], second)]).with_cell(cell)
}

fn sheet() -> Molecule {
    let a = 2.504 * ANG;
    let y = 0.5 * 3.0_f64.sqrt() * a;
    let cell = Lattice::from_vectors(
        Vec3::new(a, 0.0, 0.0),
        Vec3::new(-0.5 * a, y, 0.0),
        Vec3::new(0.0, 0.0, 20.0 * ANG),
        [true, true, false],
    )
    .unwrap();
    let atom = |z, position| Atom { z, position };
    let nitrogen = Vec3::new(0.0, 2.0 / 3.0 * y, 0.0);
    Molecule::new(vec![atom(5, Vec3::zero()), atom(7, nitrogen)]).with_cell(cell)
}

/// Exchange within half the repeat of the density, the same distance for a mesh and its supercell.
fn options(mesh: [usize; 3], exchange_cutoff: f64) -> PbcOptions {
    PbcOptions {
        kmesh: KMesh::MonkhorstPack(mesh),
        fold_time_reversal: false,
        exchange_cutoff: Some(exchange_cutoff),
        e_tol: 1.0e-11,
        p_tol: 1.0e-10,
        ..PbcOptions::default()
    }
}

/// Every site is tetrahedral, so no atom feels a force, whichever of its four equally near images
/// the other one is. 0.2.3 gave 0.03 eV/Å, with the sign depending on the choice.
#[test]
fn a_tetrahedral_site_feels_no_force() {
    let params = Am1Parameters::standard().unwrap();
    for e in [0.0, 1.0e-6, -1.0e-6] {
        let crystal = zincblende([13, 15], 5.4635, Vec3::new(e, e, e));
        let (_, r) = pbc_energy_and_gradient(&crystal, &params, &options([2; 3], 6.0)).unwrap();
        let largest = r.gradient.iter().map(|g| g.norm()).fold(0.0, f64::max) * ANG;
        assert!(largest < 1.5e-3, "{largest} eV/Å at an offset of {e}");
    }
}

/// The same frequencies from the response at `q` and from a supercell. 0.2.3 put a constant into the
/// response that belongs to `q = 0` alone; the optical branches were 50 cm⁻¹ off.
#[test]
fn a_zone_boundary_phonon_is_that_of_the_supercell() {
    let params = Am1Parameters::standard().unwrap();
    let q = KPoint {
        fractional: [0.5, 0.0, 0.0],
        weight: 1.0,
    };
    for (name, crystal, mesh, exchange) in [
        (
            "BN",
            zincblende([5, 7], 3.615, Vec3::zero()),
            [2, 2, 2],
            4.5,
        ),
        ("BN sheet", sheet(), [4, 4, 1], 7.5),
    ] {
        let response = options(mesh, exchange);
        let supercell = Am1Options {
            exchange_cutoff: Some(exchange),
            realspace_cutoff: response.realspace_cutoff,
            e_tol: 1.0e-11,
            p_tol: 1.0e-10,
            ..Am1Options::default()
        };
        let here = frequencies_dfpt(&crystal, &params, &response, q).unwrap();
        let there = ForceConstants::from_supercell(&crystal, &params, &supercell, mesh)
            .unwrap()
            .frequencies(q)
            .unwrap();
        for (x, y) in here.iter().zip(&there) {
            assert!((x - y).abs() < 1.0, "{name}: {here:?} against {there:?}");
        }
    }
}

/// Two hydrogen fluorides in a long, dense cell, as they pass the distance at which the image list
/// used to grow: the energy fell by 10 meV there.
#[test]
fn the_energy_has_no_step_where_atoms_drift_apart() {
    let params = Am1Parameters::standard().unwrap();
    let cell = Lattice::from_vectors(
        Vec3::new(24.0 * ANG, 0.0, 0.0),
        Vec3::new(0.0, 3.0 * ANG, 0.0),
        Vec3::new(0.0, 0.0, 3.0 * ANG),
        [true; 3],
    )
    .unwrap();
    let bond = 0.93 * ANG;
    let energy = |x: f64| {
        let at = |z, x| Atom {
            z,
            position: Vec3::new(x, 0.0, 0.0),
        };
        let atoms = vec![at(9, 0.0), at(1, bond), at(9, x), at(1, x + bond)];
        let crystal = Molecule::new(atoms).with_cell(cell);
        let (scf, _) =
            pbc_energy_and_gradient(&crystal, &params, &options([1, 3, 3], 8.5)).unwrap();
        scf.total_ev
    };
    let edge = 20.0 - bond;
    let step = energy(edge + 2.0e-6) - energy(edge - 2.0e-6);
    assert!(step.abs() < 5.0e-5, "{step} eV");
}

fn water_crystal() -> Molecule {
    // Tilted, so that nothing is symmetric by accident.
    let turn = |x: f64, y: f64, z: f64| {
        let (s, c) = 0.7_f64.sin_cos();
        let (x, y) = (c * x - s * y, s * x + c * y);
        let (s, c) = 0.4_f64.sin_cos();
        Vec3::new(x, c * y - s * z, s * y + c * z) * ANG
    };
    let cell = Lattice::from_vectors(
        turn(4.6, 0.0, 0.0),
        turn(1.1, 4.7, 0.0),
        turn(-0.6, 0.8, 4.9),
        [true; 3],
    )
    .unwrap();
    let atom = |z, position| Atom { z, position };
    Molecule::new(vec![
        atom(8, turn(0.0, 0.0, 0.0)),
        atom(1, turn(0.96, 0.0, 0.0)),
        atom(1, turn(-0.24, 0.93, 0.0)),
    ])
    .with_cell(cell)
}

/// A rotation of the whole crystal costs nothing, so the stress has no antisymmetric part. The
/// off-diagonal elements were wrong by five per cent.
#[test]
fn the_stress_is_symmetric() {
    let params = Am1Parameters::standard().unwrap();
    let (_, g) = pbc_energy_and_gradient(&water_crystal(), &params, &options([2; 3], 8.0)).unwrap();
    let s = g.stress;
    let mut largest = 0.0_f64;
    for i in 0..3 {
        for j in 0..i {
            let (a, b) = (s.col[i].get(j), s.col[j].get(i));
            largest = largest.max(a.abs());
            assert!((a - b).abs() < 1.0e-10, "[{i}][{j}]: {a:e} and {b:e}");
        }
    }
    assert!(largest > 1.0e-6);
}

/// A reciprocal lattice vector is `q = 0`.
#[test]
fn a_reciprocal_lattice_vector_is_gamma() {
    let params = Am1Parameters::standard().unwrap();
    let at = |x: f64| {
        let q = KPoint {
            fractional: [x, 0.0, 0.0],
            weight: 1.0,
        };
        frequencies_dfpt(&water_crystal(), &params, &options([2; 3], 8.0), q).unwrap()
    };
    for (a, b) in at(0.0).iter().zip(at(1.0)) {
        // Three of them are zero, and the square root makes much of what is left of them.
        assert!(
            (a - b).abs() < 1.0e-3 || (a * a - b * b).abs() < 1.0e-2,
            "{a} and {b}"
        );
    }
}
