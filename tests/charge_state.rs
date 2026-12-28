// SPDX-License-Identifier: GPL-3.0-or-later

//! The charge and the multiplicity can be given on the `Molecule` or in the options, and mean the
//! same wherever they are given. The molecule's used to be read by nothing.

use am1_rs::pbc::{pbc_hessian, run_pbc_scf, KMesh, PbcOptions};
use am1_rs::{
    analytic_hessian, optimize, run_am1, run_divide_conquer, Am1Options, Am1Parameters, DcOptions,
    Lattice, Molecule, OptOptions, Vec3,
};

const WATER: &str = "3\n\nO 0 0 0\nH 0.9584 0 0\nH -0.24 0.9278 0\n";

fn chain() -> Molecule {
    let side = |x, y, z| Vec3::new(x, y, z);
    Molecule::from_xyz_str(WATER, 0.0).unwrap().with_cell(
        Lattice::from_vectors(
            side(9.0, 0.0, 0.0),
            side(0.0, 40.0, 0.0),
            side(0.0, 0.0, 40.0),
            [true, false, false],
        )
        .unwrap(),
    )
}

#[test]
fn on_the_molecule_or_in_the_options() {
    let p = Am1Parameters::standard().unwrap();
    let water = Molecule::from_xyz_str(WATER, 0.0).unwrap();
    let cation = water.clone().with_charge(1.0).with_multiplicity(2);
    let plain = Am1Options::default();
    let given = Am1Options {
        charge: 1.0,
        multiplicity: 2,
        ..plain.clone()
    };
    let same = |a: f64, b: f64, what: &str| assert!((a - b).abs() < 1e-7, "{what}: {a} {b}");

    let energy = run_am1(&water, &p, &given).unwrap().total_ev;
    same(
        energy,
        run_am1(&cation, &p, &plain).unwrap().total_ev,
        "scf",
    );
    same(
        energy,
        run_am1(&cation, &p, &given).unwrap().total_ev,
        "both",
    );
    assert!((energy - run_am1(&water, &p, &plain).unwrap().total_ev).abs() > 1.0);

    let dc = |m, o| {
        run_divide_conquer(m, &p, o, &DcOptions::default())
            .unwrap()
            .total_ev
    };
    same(
        dc(&water, &given),
        dc(&cation, &plain),
        "divide and conquer",
    );

    let h = |m, o| analytic_hessian(m, &p, o, 1e-3).unwrap();
    let (a, b) = (h(&water, &given), h(&cation, &plain));
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((x - y).abs() < 1e-5, "Hessian: {x} {y}");
    }

    let kmesh = KMesh::MonkhorstPack([3, 1, 1]);
    let plain = PbcOptions {
        kmesh,
        smearing_ev: 0.0,
        ..PbcOptions::default()
    };
    let doubly = PbcOptions {
        charge: 2.0,
        ..plain.clone()
    };
    let ion = chain().with_charge(2.0);
    let e = |m: &Molecule, o| run_pbc_scf(m, &p, o).unwrap().total_ev;
    same(e(&chain(), &doubly), e(&ion, &plain), "cell");
    let (a, b) = (
        pbc_hessian(&chain(), &p, &doubly).unwrap(),
        pbc_hessian(&ion, &p, &plain).unwrap(),
    );
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((x - y).abs() < 1e-5, "cell Hessian: {x} {y}");
    }
}

#[test]
fn two_different_ones_are_an_error() {
    let p = Am1Parameters::standard().unwrap();
    let ion = Molecule::from_xyz_str(WATER, 1.0).unwrap();
    let options = Am1Options {
        charge: -1.0,
        ..Am1Options::default()
    };
    assert!(run_am1(&ion, &p, &options).is_err());
    let options = PbcOptions {
        charge: -2.0,
        ..PbcOptions::default()
    };
    assert!(run_pbc_scf(&chain().with_charge(2.0), &p, &options).is_err());
}

/// The charge that makes a molecule run away in a field counts wherever it is given.
#[test]
fn an_ion_in_a_field_has_no_geometry() {
    let p = Am1Parameters::standard().unwrap();
    let cation = Molecule::from_xyz_str("1\n\nH 0 0 0\n", 1.0).unwrap();
    let options = Am1Options {
        electric_field: Some(Vec3::new(0.0, 0.0, 0.1)),
        ..Am1Options::default()
    };
    assert!(optimize(&cation, &p, &options, &OptOptions::default()).is_err());
}
