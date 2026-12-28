// SPDX-License-Identifier: GPL-3.0-or-later

//! Polarizability and Born charges of a crystal, against references that know nothing of `k`.
//!
//! Through 0.2.3 the position operator stopped at the cell boundary, so both depended on which
//! image of an atom was listed, and were right for none of them.

use am1_rs::constants::{ANGSTROM_TO_BOHR as A, AU_DIPOLE_TO_DEBYE, HARTREE_TO_EV};
use am1_rs::lattice::{ImageOffset, Lattice};
use am1_rs::pbc::phonon::ForceConstants;
use am1_rs::pbc::{
    born_charges, dielectric_tensor, dynamical_matrix_dfpt, pbc_energy_and_gradient, pbc_hessian,
    polarizability, KMesh, KPoint, PbcOptions,
};
use am1_rs::{run_am1, Am1Options, Am1Parameters, Atom, Molecule, Vec3};

fn atom(z: u8, r: [f64; 3]) -> Atom {
    Atom {
        z,
        position: Vec3::new(r[0], r[1], r[2]) * A,
    }
}

const HF_STEP: f64 = 2.6;

/// One HF per cell, with the hydrogen listed `shift` cells along.
fn hf_chain(shift: i32) -> Molecule {
    let cell = Lattice::from_vectors(
        Vec3::new(HF_STEP * A, 0.0, 0.0),
        Vec3::new(0.0, 40.0, 0.0),
        Vec3::new(0.0, 0.0, 40.0),
        [true, false, false],
    )
    .unwrap();
    let mut m = Molecule::new(vec![atom(9, [0.0; 3]), atom(1, [0.85, 0.35, 0.0])]).with_cell(cell);
    m.atoms[1].position += cell.translation(ImageOffset { n: [shift, 0, 0] });
    m
}

fn chain_options(k: usize) -> PbcOptions {
    PbcOptions {
        kmesh: KMesh::MonkhorstPack([k, 1, 1]),
        fold_time_reversal: false,
        e_tol: 1.0e-10,
        p_tol: 1.0e-9,
        ..PbcOptions::default()
    }
}

/// `∂p_x/∂E_x` of a finite molecule, by differences in the field, Bohr³.
fn finite_polarizability(m: &Molecule, params: &Am1Parameters) -> f64 {
    let h = 1.0e-3 * HARTREE_TO_EV;
    let dipole = |f: f64| {
        let options = Am1Options {
            electric_field: Some(Vec3::new(f, 0.0, 0.0)),
            e_tol: 1.0e-10,
            p_tol: 1.0e-9,
            ..Am1Options::default()
        };
        run_am1(m, params, &options).unwrap().dipole_debye.x
    };
    (dipole(h) - dipole(-h)) / AU_DIPOLE_TO_DEBYE / 2.0e-3
}

#[test]
fn a_chain_has_the_polarizability_its_oligomers_grow_by() {
    let params = Am1Parameters::standard().unwrap();
    let oligomer = |n: usize| {
        let mut atoms = Vec::new();
        for i in 0..n {
            for a in hf_chain(0).atoms {
                atoms.push(Atom {
                    z: a.z,
                    position: a.position + Vec3::new(HF_STEP * A * i as f64, 0.0, 0.0),
                });
            }
        }
        finite_polarizability(&Molecule::new(atoms), &params)
    };
    let per_unit = oligomer(9) - oligomer(8);
    for shift in [-1, 0, 1, 3] {
        let alpha = polarizability(&hf_chain(shift), &params, &chain_options(12)).unwrap();
        assert!(
            (alpha[0][0] - per_unit).abs() < 0.02,
            "hydrogen listed {shift} cells along: {} against {per_unit}",
            alpha[0][0]
        );
    }
}

/// Covalent, where the charge that crosses the boundary runs through a bond.
#[test]
fn polyethylene_has_the_polarizability_its_oligomers_grow_by() {
    let params = Am1Parameters::standard().unwrap();
    let step = 2.54;
    let unit = [
        (6, [0.0, 0.42, 0.0]),
        (1, [0.0, 1.06, 0.89]),
        (1, [0.0, 1.06, -0.89]),
        (6, [0.5 * step, -0.42, 0.0]),
        (1, [0.5 * step, -1.06, 0.89]),
        (1, [0.5 * step, -1.06, -0.89]),
    ];
    let oligomer = |n: usize| {
        let mut atoms = vec![atom(1, [-0.9, -0.2, 0.0])];
        for i in 0..n {
            atoms.extend(
                unit.iter()
                    .map(|(z, r)| atom(*z, [r[0] + step * i as f64, r[1], r[2]])),
            );
        }
        atoms.push(atom(1, [step * n as f64 - 0.37, 0.2, 0.0]));
        finite_polarizability(&Molecule::new(atoms), &params)
    };
    let per_unit = oligomer(8) - oligomer(7);
    let cell = Lattice::from_vectors(
        Vec3::new(step * A, 0.0, 0.0),
        Vec3::new(0.0, 40.0, 0.0),
        Vec3::new(0.0, 0.0, 40.0),
        [true, false, false],
    )
    .unwrap();
    let chain = Molecule::new(unit.iter().map(|(z, r)| atom(*z, *r)).collect()).with_cell(cell);
    let alpha = polarizability(&chain, &params, &chain_options(12)).unwrap()[0][0];
    eprintln!("    chain {alpha:.4}, oligomers {per_unit:.4} Bohr^3");
    assert!((alpha - per_unit).abs() < 0.01 * per_unit);
}

/// `Z*` is also `∂F/∂E`, and for the middle of a long chain that is a molecular calculation.
#[test]
fn the_born_charge_is_what_a_field_pulls_on_in_the_middle_of_a_long_chain() {
    let params = Am1Parameters::standard().unwrap();
    let n = 13;
    let mut atoms = Vec::new();
    for i in 0..n {
        for a in hf_chain(0).atoms {
            atoms.push(Atom {
                z: a.z,
                position: a.position + Vec3::new(HF_STEP * A * i as f64, 0.0, 0.0),
            });
        }
    }
    let m = Molecule::new(atoms);
    let h = 1.0e-3 * HARTREE_TO_EV;
    let gradient = |f: f64| {
        let options = Am1Options {
            electric_field: Some(Vec3::new(f, 0.0, 0.0)),
            e_tol: 1.0e-10,
            p_tol: 1.0e-9,
            ..Am1Options::default()
        };
        am1_rs::gradient::closed_form_gradient(&m, &params, &options)
            .unwrap()
            .gradient
    };
    let (plus, minus) = (gradient(h), gradient(-h));
    let middle = n - 1;
    let expected: Vec<f64> = (middle..middle + 2)
        .map(|i| -(plus[i].x - minus[i].x) / (2.0 * h))
        .collect();
    for shift in [-1, 0, 2] {
        let z = born_charges(&hf_chain(shift), &params, &chain_options(12)).unwrap();
        for (z, e) in z.iter().zip(&expected) {
            assert!((z[0][0] - e).abs() < 0.01, "{} against {e}", z[0][0]);
        }
        for a in 0..3 {
            for b in 0..3 {
                assert!((z[0][a][b] + z[1][a][b]).abs() < 1.0e-6);
            }
        }
    }
}

/// Zincblende boron nitride, where the CPHF iteration used to run away and `Z*(B)` was +0.62.
#[test]
fn an_ionic_covalent_crystal_has_an_isotropic_response() {
    let params = Am1Parameters::standard().unwrap();
    let a = 3.615;
    let cell = Lattice::from_vectors(
        Vec3::new(0.0, 0.5, 0.5) * a * A,
        Vec3::new(0.5, 0.0, 0.5) * a * A,
        Vec3::new(0.5, 0.5, 0.0) * a * A,
        [true; 3],
    )
    .unwrap();
    let q = 0.25 * a;
    let m = Molecule::new(vec![atom(5, [0.0; 3]), atom(7, [q, q, q])]).with_cell(cell);
    let mut o = chain_options(1);
    o.kmesh = KMesh::MonkhorstPack([4; 3]);
    // The pair list is a sphere about one member of each pair, which is not a symmetry of the
    // crystal; what it leaves in the off-diagonals falls as the square of the cutoff (7.4e-5 e
    // at 40 Bohr, 2.4e-5 at 70).
    o.realspace_cutoff = 40.0;
    let z = born_charges(&m, &params, &o).unwrap();
    let (_, eps) = dielectric_tensor(&m, &params, &o).unwrap();
    for tensor in [z[0], z[1], eps] {
        for i in 0..3 {
            for j in 0..3 {
                let want = if i == j { tensor[0][0] } else { 0.0 };
                assert!(
                    (tensor[i][j] - want).abs() < 2.0e-4 * tensor[0][0].abs(),
                    "{tensor:?}"
                );
            }
        }
    }
    assert!((z[0][0][0] + z[1][0][0]).abs() < 1.0e-6);
    eprintln!("    Z*(B) = {:+.4}, eps = {:.4}", z[0][0][0], eps[0][0]);
    assert!((1.0..6.0).contains(&z[0][0][0].abs()) && eps[0][0] > 1.5);
}

/// The LO–TO term against `D(q → 0)` from the linear response, which never sees `Z*` or `ε`.
#[test]
fn the_non_analytic_term_is_the_limit_of_the_linear_response() {
    let params = Am1Parameters::standard().unwrap();
    let cell = Lattice::from_vectors(
        Vec3::new(4.6 * A, 0.0, 0.0),
        Vec3::new(0.0, 4.8 * A, 0.0),
        Vec3::new(0.0, 0.0, 5.0 * A),
        [true; 3],
    )
    .unwrap();
    let m = Molecule::new(vec![atom(9, [0.0; 3]), atom(1, [0.7, 0.45, 0.35])]).with_cell(cell);
    let mut o = chain_options(1);
    o.kmesh = KMesh::MonkhorstPack([3; 3]);
    o.p_tol = 1.0e-10;
    o.e_tol = 1.0e-11;
    let born = born_charges(&m, &params, &o).unwrap();
    let (_, eps) = dielectric_tensor(&m, &params, &o).unwrap();
    let fc = ForceConstants::from_supercell(
        &m,
        &params,
        &Am1Options {
            check_stability: false,
            ..Am1Options::default()
        },
        [1; 3],
    )
    .unwrap();
    let gamma = KPoint {
        fractional: [0.0; 3],
        weight: 1.0,
    };
    let at = |q: [f64; 3]| {
        let q = KPoint {
            fractional: q,
            weight: 1.0,
        };
        dynamical_matrix_dfpt(&m, &params, &o, q).unwrap()
    };
    let zero = at([0.0; 3]);
    for direction in [[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]] {
        let h = 1.0e-3;
        // Fractional components of a Cartesian direction, for an orthorhombic cell.
        let lengths = [4.6, 4.8, 5.0];
        let near = at(std::array::from_fn(|i| h * direction[i] * lengths[i] / 4.6));
        let d = Vec3::new(direction[0], direction[1], direction[2]);
        let with = fc
            .dynamical_matrix_with_lo_to(gamma, d, &born, &eps, cell.volume())
            .unwrap();
        let without = fc.dynamical_matrix(gamma);
        let (mut worst, mut scale) = (0.0_f64, 0.0_f64);
        for i in 0..6 {
            for j in 0..6 {
                let limit = near.get(i, j).0 - zero.get(i, j).0;
                let term = with.get(i, j).0 - without.get(i, j).0;
                worst = worst.max((limit - term).abs());
                scale = scale.max(term.abs());
            }
        }
        eprintln!("    along {direction:?}: term {scale:.4e}, difference {worst:.1e}");
        assert!(scale > 1.0e-3 && worst < 0.01 * scale);
    }
}

/// `D(q)` of a supercell is exact where the supercell represents `q`, and the term must leave it.
#[test]
fn the_non_analytic_term_vanishes_at_the_other_commensurate_points() {
    let params = Am1Parameters::standard().unwrap();
    let cell = Lattice::cubic(4.6 * A).unwrap();
    let m = Molecule::new(vec![atom(9, [0.0; 3]), atom(1, [5.3, 0.45, 0.35])]).with_cell(cell);
    let options = Am1Options::default();
    let fc = ForceConstants::from_supercell(&m, &params, &options, [2, 2, 2]).unwrap();
    let z = |v: f64| [[v, 0.0, 0.0], [0.0, v, 0.0], [0.0, 0.0, v]];
    for q in fc.commensurate_q() {
        let d = Vec3::new(0.3, 0.4, 0.5);
        let with = fc
            .dynamical_matrix_with_lo_to(q, d, &[z(-0.5), z(0.5)], &z(1.5), cell.volume())
            .unwrap();
        let without = fc.dynamical_matrix(q);
        let worst = (0..36)
            .map(|k| (with.get(k / 6, k % 6).0 - without.get(k / 6, k % 6).0).abs())
            .fold(0.0, f64::max);
        let gamma = q.fractional == [0.0; 3];
        assert!((worst > 1.0e-3) == gamma, "{:?}: {worst}", q.fractional);
        assert!(gamma || worst < 1.0e-12);
    }
}

/// A field normal to a chain is in the Hamiltonian, so it is in the second derivative.
#[test]
fn the_second_derivative_follows_an_external_field() {
    let params = Am1Parameters::standard().unwrap();
    let m = hf_chain(0);
    let mut o = chain_options(4);
    o.electric_field = Some(Vec3::new(0.0, 0.3, 0.0));
    let dfpt = am1_rs::pbc::force_constants_at_q(
        &m,
        &params,
        &o,
        KPoint {
            fractional: [0.0; 3],
            weight: 1.0,
        },
    )
    .unwrap();
    let hessian = pbc_hessian(&m, &params, &o).unwrap();
    let h = 1.0e-3;
    for column in 0..6 {
        let at = |x: f64| {
            let mut p = m.clone();
            let mut r = p.atoms[column / 3].position.to_array();
            r[column % 3] += x;
            p.atoms[column / 3].position = Vec3::new(r[0], r[1], r[2]);
            pbc_energy_and_gradient(&p, &params, &o).unwrap().1.gradient
        };
        let (plus, minus) = (at(h), at(-h));
        for row in 0..6 {
            let g = |v: &[Vec3]| v[row / 3].to_array()[row % 3];
            let fd = (g(&plus) - g(&minus)) / (2.0 * h);
            let (a, b) = (hessian[(row, column)], dfpt.get(row, column).0);
            assert!((a - fd).abs() < 1.0e-4, "[{row},{column}] {a} against {fd}");
            assert!((b - fd).abs() < 1.0e-4, "[{row},{column}] {b} against {fd}");
        }
    }
}
