// SPDX-License-Identifier: GPL-3.0-or-later

//! Which motions of a molecule are not vibrations.

use am1_rs::constants::{ANGSTROM_TO_BOHR as A, HARTREE_TO_EV};
use am1_rs::{
    analytic_hessian, optimize, vibrational_analysis, Am1Options, Am1Parameters, Atom, Molecule,
    OptOptions, Vec3,
};

fn molecule(atoms: &[(u8, [f64; 3])]) -> Molecule {
    let atom = |(z, r): &(u8, [f64; 3])| Atom {
        z: *z,
        position: Vec3::new(r[0], r[1], r[2]) * A,
    };
    Molecule::new(atoms.iter().map(atom).collect())
}

/// The coordinates as a file with `digits` decimals would give them back, in a general
/// orientation.
fn filed(m: &Molecule, digits: i32) -> Molecule {
    let (s, c) = 0.7_f64.sin_cos();
    let (t, d) = 1.1_f64.sin_cos();
    let scale = 10f64.powi(digits);
    let round = |x: f64| (x / A * scale).round() / scale * A;
    let mut out = m.clone();
    for a in &mut out.atoms {
        let r = a.position;
        let r = Vec3::new(c * r.x - s * r.y, s * r.x + c * r.y, r.z);
        let r = Vec3::new(r.x, d * r.y - t * r.z, t * r.y + d * r.z);
        a.position = Vec3::new(round(r.x), round(r.y), round(r.z));
    }
    out
}

/// Optimized from a bent start and written to a file, as anyone would do it. A linear molecule of
/// `N` atoms has `3N − 5` vibrations, its bends in pairs. Through 0.2.3 this lost one bend of each
/// and made up a frequency in between.
#[test]
fn a_linear_molecule_keeps_both_of_every_bend() {
    let params = Am1Parameters::standard().unwrap();
    let options = Am1Options::default();
    let tight = OptOptions {
        gtol: 1.0e-4,
        ..OptOptions::default()
    };
    for (name, start, pairs) in [
        (
            "CO2",
            vec![
                (8, [-1.19, 0.02, 0.03]),
                (6, [0.0; 3]),
                (8, [1.18, 0.0, 0.01]),
            ],
            1,
        ),
        (
            "HCN",
            vec![
                (1, [-1.06, 0.03, 0.0]),
                (6, [0.0; 3]),
                (7, [1.16, 0.02, 0.02]),
            ],
            1,
        ),
        (
            "C2H2",
            vec![
                (1, [-1.66, 0.05, 0.0]),
                (6, [-0.6, 0.0, 0.0]),
                (6, [0.6, 0.02, 0.0]),
                (1, [1.65, 0.0, 0.06]),
            ],
            2,
        ),
    ] {
        let r = optimize(&molecule(&start), &params, &options, &tight).unwrap();
        assert!(r.converged, "{name}");
        let n = 3 * start.len() - 5;
        for digits in [3, 5, 8] {
            let m = filed(&r.molecule, digits);
            let v = vibrational_analysis(&m, &params, &options, 1.0e-3).unwrap();
            assert_eq!(v.rigid_body_count, 5, "{name}");
            assert_eq!(v.frequencies_cm.len(), n, "{name}");
            for p in 0..pairs {
                let (a, b) = (v.frequencies_cm[2 * p], v.frequencies_cm[2 * p + 1]);
                assert!((a - b).abs() < 6.0, "{name}, {digits} digits: {a} and {b}");
                assert!(a > 300.0, "{name}: {a}");
            }
        }
    }
}

#[test]
fn a_bent_molecule_and_an_atom_are_not_linear() {
    let params = Am1Parameters::standard().unwrap();
    let options = Am1Options::default();
    let water = molecule(&[
        (8, [0.0; 3]),
        (1, [0.96, 0.0, 0.0]),
        (1, [-0.24, 0.93, 0.0]),
    ]);
    let v = vibrational_analysis(&water, &params, &options, 1.0e-3).unwrap();
    assert_eq!((v.rigid_body_count, v.frequencies_cm.len()), (6, 3));
    let atom = molecule(&[(10 - 1, [0.0; 3])]);
    let options = Am1Options {
        charge: -1.0,
        ..options
    };
    let v = vibrational_analysis(&atom, &params, &options, 1.0e-3).unwrap();
    assert_eq!((v.rigid_body_count, v.frequencies_cm.len()), (3, 0));
}

/// In a field a molecule swings about its orientation, and that is a vibration.
#[test]
fn a_field_leaves_only_the_rotation_about_itself() {
    let params = Am1Parameters::standard().unwrap();
    let options = Am1Options {
        electric_field: Some(Vec3::new(0.02 * HARTREE_TO_EV, 0.0, 0.0)),
        ..Am1Options::default()
    };
    let start = molecule(&[
        (8, [0.0; 3]),
        (1, [0.6, 0.75, 0.0]),
        (1, [0.6, -0.75, 0.05]),
    ]);
    let tight = OptOptions {
        gtol: 1.0e-5,
        ..OptOptions::default()
    };
    let r = optimize(&start, &params, &options, &tight).unwrap();
    assert!(r.converged);
    let v = vibrational_analysis(&r.molecule, &params, &options, 1.0e-3).unwrap();
    assert_eq!((v.rigid_body_count, v.frequencies_cm.len()), (4, 5));
    for f in &v.rigid_body_frequencies_cm {
        assert!(f.abs() < 5.0, "{:?}", v.rigid_body_frequencies_cm);
    }
    // Two librations, then the three it has without a field.
    assert!(v.frequencies_cm[0] > 100.0 && v.frequencies_cm[1] < 900.0);
    assert!(v.frequencies_cm[2] > 1500.0, "{:?}", v.frequencies_cm);
}

#[test]
fn a_hessian_of_another_energy_is_refused() {
    let params = Am1Parameters::standard().unwrap();
    let water = molecule(&[
        (8, [0.0; 3]),
        (1, [0.96, 0.0, 0.0]),
        (1, [-0.24, 0.93, 0.0]),
    ]);
    let screened = Am1Options {
        multipole_cutoff: Some(12.0),
        ..Am1Options::default()
    };
    assert!(analytic_hessian(&water, &params, &screened, 1.0e-3).is_err());
    let radical = Am1Options {
        charge: 1.0,
        multiplicity: 2,
        exchange_cutoff: Some(4.0),
        ..Am1Options::default()
    };
    assert!(analytic_hessian(&water, &params, &radical, 1.0e-3).is_err());
    let loose = Am1Options {
        cphf_tol: f64::NAN,
        ..Am1Options::default()
    };
    assert!(analytic_hessian(&water, &params, &loose, 1.0e-3).is_err());
}
