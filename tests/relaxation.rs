// SPDX-License-Identifier: GPL-3.0-or-later

//! What a geometry optimization has to survive, molecular and periodic.

use am1_rs::constants::ANGSTROM_TO_BOHR as A;
use am1_rs::lattice::Lattice;
use am1_rs::optimizer::{Lbfgs, Termination};
use am1_rs::pbc::{optimize_periodic, pbc_energy_and_gradient, KMesh, PbcOptOptions, PbcOptions};
use am1_rs::{optimize, Am1Options, Am1Parameters, Atom, Molecule, OptOptions, Vec3};

fn atom(z: u8, r: Vec3) -> Atom {
    Atom { z, position: r * A }
}

fn water() -> Vec<Atom> {
    vec![
        atom(8, Vec3::new(0.1, 0.2, 0.3)),
        atom(1, Vec3::new(0.95, 0.35, 0.25)),
        atom(1, Vec3::new(-0.2, 1.1, 0.45)),
    ]
}

/// H₂ molecules in a row, with the row along `axis` listed as lattice vector `slot`.
fn h2_chain(axis: Vec3, slot: usize) -> Molecule {
    let u = axis.normalized();
    let v = u.cross(Vec3::new(0.3, -0.5, 0.8)).normalized();
    let w = u.cross(v);
    let mut vectors = [v * 30.0, w * 30.0, v * 30.0];
    vectors[(slot + 1) % 3] = v * 30.0;
    vectors[(slot + 2) % 3] = w * 30.0;
    vectors[slot] = u * 2.4 * A;
    let mut periodic = [false; 3];
    periodic[slot] = true;
    Molecule::new(vec![atom(1, Vec3::zero()), atom(1, u * 0.8)])
        .with_cell(Lattice::from_vectors(vectors[0], vectors[1], vectors[2], periodic).unwrap())
}

#[test]
fn a_chain_relaxes_to_one_length_however_it_is_laid_out() {
    let params = Am1Parameters::standard().unwrap();
    let mut found = Vec::new();
    for (axis, slot) in [
        (Vec3::new(1.0, 0.0, 0.0), 0),
        (Vec3::new(1.0, 0.0, 0.0), 2),
        (Vec3::new(1.0, 1.0, 0.0), 1),
    ] {
        let m = h2_chain(axis, slot);
        let mut mesh = [1; 3];
        mesh[slot] = 6;
        let o = PbcOptions {
            kmesh: KMesh::MonkhorstPack(mesh),
            ..PbcOptions::default()
        };
        let opt = PbcOptOptions {
            relax_cell: true,
            ..PbcOptOptions::default()
        };
        let r = optimize_periodic(&m, &params, &o, &opt).unwrap();
        assert!(r.converged, "{}", r.termination);
        assert_eq!(r.trajectory.len(), r.iterations + 1);
        let cell = r.molecule.cell.unwrap();
        for i in (0..3).filter(|i| *i != slot) {
            let moved = (cell.cell.col[i] - m.cell.unwrap().cell.col[i]).norm();
            assert!(moved < 1.0e-9, "the vacuum was strained by {moved}");
        }
        // The answer is one that a separate calculation on it repeats.
        let (scf, g) = pbc_energy_and_gradient(&r.molecule, &params, &o).unwrap();
        assert!((scf.total_ev - r.scf.total_ev).abs() < 1.0e-7);
        assert!(g.max_gradient < 1.1 * opt.gtol);
        found.push((cell.measure(), r.scf.total_ev));
    }
    for (length, energy) in &found {
        assert!((length - found[0].0).abs() < 0.01, "{found:?}");
        assert!((energy - found[0].1).abs() < 1.0e-5, "{found:?}");
    }
    // It has to have moved: it starts at 4.54 Bohr.
    assert!(found[0].0 > 4.8, "{found:?}");
}

/// Two steps of this used to turn the cell inside out, and the third never returned.
#[test]
fn a_cell_under_pressure_shrinks_and_does_not_turn_inside_out() {
    let params = Am1Parameters::standard().unwrap();
    let m = Molecule::new(water()).with_cell(Lattice::cubic(5.0 * A).unwrap());
    let mut last = f64::INFINITY;
    let o = PbcOptions {
        kmesh: KMesh::MonkhorstPack([2; 3]),
        ..PbcOptions::default()
    };
    let r = optimize_periodic(
        &m,
        &params,
        &o,
        &PbcOptOptions {
            relax_cell: true,
            pressure: 1.0e-3,
            max_iter: 12,
            ..PbcOptOptions::default()
        },
    )
    .unwrap();
    for step in &r.trajectory {
        let volume = step.cell.cell.determinant();
        assert!(volume > 0.2 * (5.0 * A).powi(3), "volume {volume}");
        let enthalpy = step.energy_ev + 1.0e-3 * volume;
        assert!(enthalpy < last + 1.0e-4);
        last = enthalpy;
    }
    assert!(r.molecule.cell.unwrap().measure() < 0.999 * (5.0 * A).powi(3));
}

/// Forces are derivatives of the free energy, so that is what the line search must lower.
#[test]
fn a_smeared_chain_relaxes() {
    let params = Am1Parameters::standard().unwrap();
    let cell = Lattice::from_vectors(
        Vec3::new(30.0, 0.0, 0.0),
        Vec3::new(0.0, 30.0, 0.0),
        Vec3::new(0.0, 0.0, 3.5 * A),
        [false, false, true],
    )
    .unwrap();
    let m = Molecule::new(vec![
        atom(1, Vec3::zero()),
        atom(1, Vec3::new(0.0, 0.0, 0.9)),
    ])
    .with_cell(cell);
    for kt in [1.5, 3.0] {
        let o = PbcOptions {
            kmesh: KMesh::MonkhorstPack([1, 1, 4]),
            smearing_ev: kt,
            ..PbcOptions::default()
        };
        let r = optimize_periodic(&m, &params, &o, &PbcOptOptions::default()).unwrap();
        assert!(r.converged, "kT = {kt}: {}", r.termination);
    }
}

#[test]
fn an_unconverged_scf_is_not_a_relaxed_structure() {
    let params = Am1Parameters::standard().unwrap();
    let m = Molecule::new(water()).with_cell(Lattice::cubic(6.0 * A).unwrap());
    let o = PbcOptions {
        kmesh: KMesh::MonkhorstPack([2; 3]),
        max_scf: 3,
        ..PbcOptions::default()
    };
    let error = optimize_periodic(&m, &params, &o, &PbcOptOptions::default()).unwrap_err();
    assert!(error.to_string().contains("converge"), "{error}");
}

#[test]
fn steps_and_reasons_are_reported_as_they_are() {
    let params = Am1Parameters::standard().unwrap();
    let options = Am1Options::default();
    let m = Molecule::new(water());
    let r = optimize(&m, &params, &options, &OptOptions::default()).unwrap();
    assert_eq!(r.termination, Termination::Converged);
    assert_eq!(r.trajectory.len(), r.iterations + 1);

    // Nothing left to do is no steps, not one.
    let again = optimize(&r.molecule, &params, &options, &OptOptions::default()).unwrap();
    assert!(again.converged && again.iterations == 0);

    let short = OptOptions {
        max_iter: 2,
        ..OptOptions::default()
    };
    let r = optimize(&m, &params, &options, &short).unwrap();
    assert_eq!(r.termination, Termination::IterationLimit);
    assert!(!r.converged && r.iterations == 2);
}

#[test]
fn an_ion_in_a_field_has_no_geometry_to_find() {
    let params = Am1Parameters::standard().unwrap();
    let mut m = Molecule::new(water());
    m.atoms.push(atom(1, Vec3::new(0.0, 0.2, -0.7)));
    let options = Am1Options {
        charge: 1.0,
        electric_field: Some(Vec3::new(0.1, 0.0, 0.0)),
        ..Am1Options::default()
    };
    let error = optimize(&m, &params, &options, &OptOptions::default()).unwrap_err();
    assert!(error.to_string().contains("field"), "{error}");
}

/// Far apart, where a first quasi-Newton step used to be several Bohr long.
#[test]
fn no_atom_moves_further_than_the_step_limit() {
    let params = Am1Parameters::standard().unwrap();
    let m = Molecule::new(vec![
        atom(1, Vec3::zero()),
        atom(1, Vec3::new(1.9, 0.0, 0.0)),
    ]);
    let r = optimize(&m, &params, &Am1Options::default(), &OptOptions::default()).unwrap();
    assert!(r.converged);
    for pair in r.trajectory.windows(2) {
        for (a, b) in pair[0].positions.iter().zip(&pair[1].positions) {
            assert!((*a - *b).norm() < 0.5 + 1.0e-9);
        }
    }
}

/// Curvature is a ratio: a soft variable near its minimum has tiny pairs and they still count.
#[test]
fn a_small_curvature_pair_is_kept() {
    let mut memory = Lbfgs::new(4);
    // `g = k x` with `k = 1e-4`, at `x = 1e-5`: `s·y` is far below 1e-10.
    memory.push(vec![1.0e-6], vec![1.0e-10]);
    let d = memory.direction(&[1.0e-9], 1.0e-9);
    assert!((d[0] + 1.0e-5).abs() < 1.0e-12, "{d:?}");
}

fn water_chain() -> Molecule {
    let cell = Lattice::from_vectors(
        Vec3::new(20.0 * A, 0.0, 0.0),
        Vec3::new(0.0, 20.0 * A, 0.0),
        Vec3::new(0.6 * A, 0.8 * A, 4.9 * A),
        [false, false, true],
    )
    .unwrap();
    Molecule::new(water()).with_cell(cell)
}

/// The exchange cutoff a mesh supports shrinks with the cell. Held for the whole relaxation, as it
/// was through 0.2.3, it counts exchange twice once the cell is smaller: this chain fell through
/// fifteen electron volts of binding that is not there and came back "converged" above its start.
#[test]
fn a_shrinking_cell_stays_on_the_energy_of_its_mesh() {
    let params = Am1Parameters::standard().unwrap();
    let m = water_chain();
    let o = PbcOptions {
        kmesh: KMesh::MonkhorstPack([1, 1, 4]),
        ..PbcOptions::default()
    };
    let opt = PbcOptOptions {
        relax_cell: true,
        ..PbcOptOptions::default()
    };
    let r = optimize_periodic(&m, &params, &o, &opt).unwrap();
    assert!(r.converged, "{}", r.termination);
    assert_eq!(r.trajectory.len(), r.iterations + 1);
    let start = r.trajectory[0].energy_ev;
    for step in &r.trajectory {
        assert!(step.energy_ev > start - 2.0, "{} eV", step.energy_ev);
    }
    assert!(r.scf.total_ev < start - 0.2);
    let (scf, _) = pbc_energy_and_gradient(&r.molecule, &params, &o).unwrap();
    assert!((scf.total_ev - r.scf.total_ev).abs() < 1.0e-7);

    // Stopped on the way, the energy is still that of the structure.
    let opt = PbcOptOptions {
        max_iter: 40,
        ..opt
    };
    let r = optimize_periodic(&m, &params, &o, &opt).unwrap();
    assert_eq!(r.termination, Termination::IterationLimit);
    assert_eq!(r.iterations, 40);
    let (scf, _) = pbc_energy_and_gradient(&r.molecule, &params, &o).unwrap();
    assert!((scf.total_ev - r.scf.total_ev).abs() < 1.0e-6);
}

/// A cell that ends up too small for its mesh used to lose the whole run to an error.
#[test]
fn a_cell_that_outgrows_its_mesh_keeps_the_last_good_structure() {
    let params = Am1Parameters::standard().unwrap();
    let m = water_chain();
    let o = PbcOptions {
        kmesh: KMesh::MonkhorstPack([1, 1, 1]),
        ..PbcOptions::default()
    };
    let opt = PbcOptOptions {
        relax_cell: true,
        ..PbcOptOptions::default()
    };
    let r = optimize_periodic(&m, &params, &o, &opt).unwrap();
    let Termination::Calculation(why) = &r.termination else {
        panic!("{}", r.termination);
    };
    assert!(why.contains("too coarse"), "{why}");
    assert!(!r.converged);
    assert_eq!(r.trajectory.len(), r.iterations + 1);
    let (scf, _) = pbc_energy_and_gradient(&r.molecule, &params, &o).unwrap();
    assert!((scf.total_ev - r.scf.total_ev).abs() < 1.0e-6);
    assert!(r.scf.total_ev < r.trajectory[0].energy_ev);
}
