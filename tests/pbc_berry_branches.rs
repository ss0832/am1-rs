// SPDX-License-Identifier: GPL-3.0-or-later

//! Berry-phase polarization: which branch the strings are on, and what has no phase at all.

use am1_rs::lattice::Lattice;
use am1_rs::math::Vec3;
use am1_rs::pbc::berry::{berry_polarization, BerryPolarization};
use am1_rs::pbc::finite_field::{run_finite_field, FiniteFieldOptions};
use am1_rs::pbc::kpoints::{KMesh, KPoint};
use am1_rs::pbc::scf::PbcOptions;
use am1_rs::system::{Atom, Molecule};
use am1_rs::Am1Parameters;

const A: f64 = 1.0 / 0.529_177_210_9;

fn crystal(edge: f64, atoms: &[(u8, [f64; 3])]) -> Molecule {
    let atoms = atoms
        .iter()
        .map(|&(z, f)| Atom {
            z,
            position: Vec3::new(f[0], f[1], f[2]) * (edge * A),
        })
        .collect();
    Molecule::new(atoms).with_cell(Lattice::cubic(edge * A).unwrap())
}

fn options(mesh: [usize; 3]) -> PbcOptions {
    PbcOptions {
        kmesh: KMesh::MonkhorstPack(mesh),
        smearing_ev: 0.0,
        realspace_cutoff: 25.0,
        exchange_cutoff: Some(12.0),
        ..PbcOptions::default()
    }
}

fn hf(shift: f64) -> Molecule {
    crystal(
        2.6,
        &[(9, [shift, 0.2, 0.1]), (1, [shift + 0.85, 0.55, 0.3])],
    )
}

#[test]
fn a_crystal_with_inversion_has_a_phase_of_zero_or_one_half() {
    // Averaging the raw arguments of strings at ±1/2 gave 1/4 and 1/6 here, by rounding noise.
    let params = Am1Parameters::standard().unwrap();
    let m = crystal(3.0, &[(1, [0.37, 0.45, 0.5]), (1, [0.63, 0.55, 0.5])]);
    for n in [2, 3] {
        let p = berry_polarization(&m, &params, &options([n; 3]), 6).unwrap();
        for phase in p.phase {
            let off = (2.0 * phase - (2.0 * phase).round()).abs();
            assert!(off < 1.0e-6, "mesh {n}: {:?}", p.phase);
        }
    }
}

#[test]
fn moving_a_neutral_crystal_leaves_its_polarization_alone() {
    // At a shift of 0.270 the strings straddled the branch cut and the answer jumped by 5/8 of a
    // quantum, which no reduction modulo a quantum removes.
    let params = Am1Parameters::standard().unwrap();
    let at = |s: f64| berry_polarization(&hf(s), &params, &options([1, 4, 4]), 8).unwrap();
    let first: BerryPolarization = at(0.255);
    for s in [0.262, 0.268, 0.270, 0.272, 0.276, 0.31, 0.77] {
        let d = first.difference(&at(s));
        let quantum = first.quantum[0].norm();
        assert!(d.norm() < 2.0e-4 * quantum, "{s}: {d:?}");
    }
}

#[test]
fn the_enthalpy_is_continuous_where_the_strings_straddle_the_cut() {
    let params = Am1Parameters::standard().unwrap();
    let ff = FiniteFieldOptions::default();
    let field = Vec3::new(1.0e-3, 0.0, 0.0);
    let at = |s: f64| {
        let r = run_finite_field(&hf(s), &params, &options([4, 3, 3]), field, &ff).unwrap();
        (r.scf.total_ev, r.polarization)
    };
    let (a, b) = (at(0.262), at(0.270));
    assert!((a.0 - b.0).abs() < 1.0e-4, "{} {}", a.0, b.0);
    let volume = (2.6 * A).powi(3);
    let turns = (b.1.x - a.1.x) * volume / (2.6 * A);
    assert!((turns - turns.round()).abs() < 1.0e-3, "{turns}");
}

#[test]
fn a_metal_has_no_polarization() {
    let params = Am1Parameters::standard().unwrap();
    let be = crystal(2.2, &[(4, [0.0; 3])]);
    // The bands touch at some samplings. Others miss the crossing and find a gap, or a state that
    // opens one; the strings then disagree by half a turn. Both are refused, with this end:
    for n in [4, 5, 6] {
        let o = PbcOptions {
            kmesh: KMesh::MonkhorstPack([n; 3]),
            ..PbcOptions::default()
        };
        let e = berry_polarization(&be, &params, &o, n)
            .unwrap_err()
            .to_string();
        assert!(e.ends_with("has no polarization"), "{n}: {e}");
    }
}

#[test]
fn a_sampling_that_would_not_be_used_is_refused() {
    let params = Am1Parameters::standard().unwrap();
    let m = hf(0.1);
    let list = PbcOptions {
        kpoints: Some(vec![KPoint {
            fractional: [0.0; 3],
            weight: 1.0,
        }]),
        ..options([1; 3])
    };
    assert!(berry_polarization(&m, &params, &list, 4).is_err());
    let field = Vec3::new(1.0e-3, 0.0, 0.0);
    let ff = FiniteFieldOptions::default();
    for kmesh in [
        KMesh::MonkhorstPackShifted([4, 3, 3]),
        KMesh::MonkhorstPack([4, 0, 3]),
    ] {
        let o = PbcOptions {
            kmesh,
            ..options([1; 3])
        };
        assert!(run_finite_field(&m, &params, &o, field, &ff).is_err());
    }
    // A shifted transverse mesh is honoured: it samples other strings, so another number at a
    // coarse mesh and the same one at a fine mesh.
    let o = |kmesh| PbcOptions {
        kmesh,
        ..options([1; 3])
    };
    let plain = |n| berry_polarization(&m, &params, &o(KMesh::MonkhorstPack([n; 3])), 6).unwrap();
    let moved =
        |n| berry_polarization(&m, &params, &o(KMesh::MonkhorstPackShifted([n; 3])), 6).unwrap();
    let coarse = plain(4).difference(&moved(4)).norm();
    let fine = plain(6).difference(&moved(6)).norm();
    assert!(fine < coarse && coarse > 0.0, "{coarse} {fine}");
}

#[test]
fn a_field_that_is_not_a_number_is_an_error() {
    // Reported as converged after one iteration, with an enthalpy of NaN.
    let params = Am1Parameters::standard().unwrap();
    let m = hf(0.1);
    let ff = FiniteFieldOptions::default();
    for x in [f64::NAN, f64::INFINITY] {
        let field = Vec3::new(x, 0.0, 0.0);
        assert!(run_finite_field(&m, &params, &options([4, 3, 3]), field, &ff).is_err());
    }
    let field = Vec3::new(1.0e-3, 0.0, 0.0);
    for bad in [
        FiniteFieldOptions { mixing: 0.0, ..ff },
        FiniteFieldOptions {
            tol: f64::NAN,
            ..ff
        },
        FiniteFieldOptions { max_iter: 0, ..ff },
    ] {
        assert!(run_finite_field(&m, &params, &options([4, 3, 3]), field, &bad).is_err());
    }
}

#[test]
fn a_charged_cell_says_its_polarization_has_no_origin() {
    let params = Am1Parameters::standard().unwrap();
    let m = crystal(
        5.0,
        &[
            (8, [0.0; 3]),
            (1, [0.19, 0.0, 0.0]),
            (1, [-0.045, 0.187, 0.0]),
        ],
    );
    let p = |charge| {
        let o = PbcOptions {
            charge,
            ..options([2; 3])
        };
        berry_polarization(&m, &params, &o, 4).unwrap()
    };
    assert!(p(0.0).charged_cell_warning.is_none());
    assert!(p(2.0).charged_cell_warning.is_some());
}

/// Smearing that fills part of the empty bands leaves no filled manifold to take the phase of, and
/// the phase was that of the lowest bands all the same. And a string is not kept in memory.
#[test]
fn a_phase_needs_full_bands_and_a_sensible_string() {
    let params = Am1Parameters::standard().unwrap();
    let ang = am1_rs::constants::ANGSTROM_TO_BOHR;
    let atom = |z, x: [f64; 3]| Atom {
        z,
        position: Vec3::new(x[0], x[1], x[2]) * ang,
    };
    let water = Molecule::new(vec![
        atom(8, [0.0, 0.0, 0.0]),
        atom(1, [0.8, 0.55, 0.1]),
        atom(1, [-0.7, 0.5, 0.35]),
    ])
    .with_cell(Lattice::cubic(4.4 * ang).unwrap());
    let options = |smearing_ev| PbcOptions {
        kmesh: KMesh::MonkhorstPack([2, 2, 2]),
        smearing_ev,
        ..PbcOptions::default()
    };
    assert!(berry_polarization(&water, &params, &options(0.0), 6).is_ok());
    assert!(berry_polarization(&water, &params, &options(0.2), 6).is_ok());
    let error = berry_polarization(&water, &params, &options(2.0), 6).unwrap_err();
    assert!(error.to_string().contains("integer occupations"), "{error}");
    for strings in [10_usize.pow(13), usize::MAX] {
        let error = berry_polarization(&water, &params, &options(0.0), strings).unwrap_err();
        assert!(error.to_string().contains("too many"), "{error}");
    }
}
