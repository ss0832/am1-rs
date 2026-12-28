// SPDX-License-Identifier: GPL-3.0-or-later

//! The response has to be that of the k points asked for, however they are named, and of the crystal
//! or layer alone, whatever its cell looks like.
//!
//! Until 1.0.0 `DfptOptions` could name another mesh than `PbcOptions`: the response then ran on it
//! with the exchange cutoff of the first, and an explicit list in `PbcOptions` was ignored. And the
//! wave vector of a slab had a part along the normal if the vacuum vector was tilted, which moved
//! frequencies by up to 100 cm⁻¹.

use am1_rs::pbc::kpoints::{KMesh, KPoint};
use am1_rs::pbc::{force_constants_at_q_with, frequencies_dfpt_with, DfptOptions, PbcOptions};
use am1_rs::{system::Atom, Am1Parameters, Lattice, Molecule, Vec3};

const A: f64 = 1.0 / 0.529_177_210_903;

fn hydrogen_fluoride(vectors: [[f64; 3]; 3], periodic: [bool; 3]) -> Molecule {
    let v = |x: [f64; 3]| Vec3::new(x[0], x[1], x[2]) * A;
    let atom = |z, x| Atom { z, position: v(x) };
    let [a, b, c] = vectors.map(v);
    Molecule::new(vec![atom(9, [0.1, 0.2, 0.3]), atom(1, [0.9, 0.5, 0.5])])
        .with_cell(Lattice::from_vectors(a, b, c, periodic).unwrap())
}

fn options(kmesh: KMesh) -> PbcOptions {
    PbcOptions {
        kmesh,
        fold_time_reversal: false,
        smearing_ev: 0.0,
        e_tol: 1e-10,
        p_tol: 1e-9,
        ..PbcOptions::default()
    }
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0, |m, (x, y)| f64::max(m, (x - y).abs()))
}

#[test]
fn every_way_of_naming_a_mesh_gives_the_same_phonons() {
    let long = [[2.9, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
    let chain = hydrogen_fluoride(long, [true, false, false]);
    let params = Am1Parameters::standard().unwrap();
    let q = KPoint {
        fractional: [0.2, 0.0, 0.0],
        weight: 1.0,
    };
    let mesh = |n: usize| KMesh::MonkhorstPack([n, 1, 1]);
    let run =
        |o: &PbcOptions, d: &DfptOptions| frequencies_dfpt_with(&chain, &params, o, d, q).unwrap();
    let by_default = DfptOptions::default();
    let six = run(&options(mesh(6)), &by_default);
    let three = run(&options(mesh(3)), &by_default);
    assert!(largest_difference(&six, &three) > 1.0, "{six:?} {three:?}");

    let cell = chain.cell.unwrap();
    let points = |n: usize, fold: bool| Some(mesh(n).resolve(&cell, fold).unwrap());
    let named = |n: usize| DfptOptions {
        kmesh: Some(mesh(n)),
        ..DfptOptions::default()
    };
    let listed = |n: usize| DfptOptions {
        kpoints: points(n, false),
        ..DfptOptions::default()
    };
    let with_list = |n: usize, fold: bool| PbcOptions {
        kpoints: points(n, fold),
        ..options(mesh(2))
    };
    for (what, found, wanted) in [
        (
            "a finer response mesh",
            run(&options(mesh(3)), &named(6)),
            &six,
        ),
        ("from Gamma", run(&options(KMesh::Gamma), &named(6)), &six),
        (
            "a coarser response mesh",
            run(&options(mesh(6)), &named(3)),
            &three,
        ),
        (
            "a list for the response",
            run(&options(mesh(3)), &listed(6)),
            &six,
        ),
        (
            "a list in the options",
            run(&with_list(6, false), &by_default),
            &six,
        ),
        (
            "a folded list in the options",
            run(&with_list(6, true), &by_default),
            &six,
        ),
        (
            "a mesh over a list",
            run(&with_list(6, false), &named(3)),
            &three,
        ),
    ] {
        let off = largest_difference(&found, wanted);
        assert!(off < 1.0e-3, "{what}: {found:?} against {wanted:?}");
    }
    let used = force_constants_at_q_with(&chain, &params, &with_list(6, true), &by_default, q);
    assert_eq!(used.unwrap().k_points.len(), 6);
}

#[test]
fn the_vacuum_vector_of_a_slab_does_not_matter() {
    let params = Am1Parameters::standard().unwrap();
    let phonons = |vacuum: [f64; 3], q: [f64; 3]| {
        let cell = [[2.9, 0.0, 0.0], [0.3, 2.8, 0.0], vacuum];
        let layer = hydrogen_fluoride(cell, [true, true, false]);
        let o = options(KMesh::MonkhorstPack([4, 3, 1]));
        let q = KPoint {
            fractional: q,
            weight: 1.0,
        };
        frequencies_dfpt_with(&layer, &params, &o, &DfptOptions::default(), q).unwrap()
    };
    let upright = phonons([0.0, 0.0, 9.7], [0.2, 0.0, 0.0]);
    for vacuum in [[0.2, 0.4, 9.7], [20.0, 3.0, 9.7]] {
        for q in [[0.2, 0.0, 0.0], [1.2, 0.0, 0.0], [-0.8, 1.0, 0.0]] {
            let tilted = phonons(vacuum, q);
            let off = largest_difference(&upright, &tilted);
            assert!(
                off < 0.01,
                "{vacuum:?} {q:?}: {tilted:?} against {upright:?}"
            );
        }
    }
}

/// A band that crosses the Fermi level between the k points can leave every occupation whole: the
/// points hold different numbers of electrons then. Filling `k` and `k + q` from one pool moved
/// electrons between them, and frequencies came back for a metal.
#[test]
fn a_metal_with_whole_occupations_is_still_a_metal() {
    let params = Am1Parameters::standard().unwrap();
    let layer = |z, a: Vec3, b: Vec3, periodic| {
        let c = Vec3::new(0.0, 0.0, 12.0);
        let cell = Lattice::from_vectors(a * A, b * A, c * A, periodic).unwrap();
        let atom = Atom {
            z,
            position: Vec3::zero(),
        };
        Molecule::new(vec![atom]).with_cell(cell)
    };
    let zinc = layer(
        30,
        Vec3::new(2.4, 0.0, 0.0),
        Vec3::new(-1.2, 2.0784, 0.0),
        [true, true, false],
    );
    let carbon = layer(
        6,
        Vec3::new(1.3, 0.0, 0.0),
        Vec3::new(0.0, 12.0, 0.0),
        [true, false, false],
    );
    for (molecule, mesh, q) in [
        (&zinc, [3, 3, 1], [0.05, 0.0, 0.0]),
        (&zinc, [3, 3, 1], [0.115, 0.02, 0.0]),
        (&carbon, [5, 1, 1], [0.08, 0.0, 0.0]),
        (&carbon, [7, 1, 1], [0.08, 0.0, 0.0]),
    ] {
        let options = PbcOptions {
            kmesh: KMesh::MonkhorstPack(mesh),
            fold_time_reversal: false,
            smearing_ev: 0.0,
            ..PbcOptions::default()
        };
        let q = KPoint {
            fractional: q,
            weight: 1.0,
        };
        let r = force_constants_at_q_with(molecule, &params, &options, &DfptOptions::default(), q);
        assert!(r.is_err(), "{mesh:?} {q:?}");
    }
}

#[test]
fn controls_that_make_no_sense_are_refused() {
    let params = Am1Parameters::standard().unwrap();
    let h2 = Molecule::new(vec![
        Atom {
            z: 1,
            position: Vec3::zero(),
        },
        Atom {
            z: 1,
            position: Vec3::new(0.0, 0.0, 1.4),
        },
    ])
    .with_cell(Lattice::cubic(10.0).unwrap());
    let options = PbcOptions {
        kmesh: KMesh::MonkhorstPack([2, 2, 2]),
        fold_time_reversal: false,
        ..PbcOptions::default()
    };
    let usual = DfptOptions::default;
    let at = |x: f64, d: DfptOptions| {
        let q = KPoint {
            fractional: [x, 0.0, 0.0],
            weight: 1.0,
        };
        force_constants_at_q_with(&h2, &params, &options, &d, q).is_ok()
    };
    assert!(at(0.25, usual()));
    for x in [1.0e16, f64::NAN, f64::INFINITY] {
        assert!(!at(x, usual()), "q = {x}");
    }
    for bad in [0.0, -1.0, f64::NAN] {
        let cpscf_tol = bad;
        assert!(
            !at(
                0.25,
                DfptOptions {
                    cpscf_tol,
                    ..usual()
                }
            ),
            "{bad}"
        );
        let cpscf_mixing = bad;
        assert!(
            !at(
                0.25,
                DfptOptions {
                    cpscf_mixing,
                    ..usual()
                }
            ),
            "{bad}"
        );
    }
}

/// Between 1e-9 and 1e-6 from Γ the response of a crystal did not converge. The frequencies there are
/// those of the limit along that direction, with the longitudinal mode apart from the transverse ones.
#[test]
fn a_q_next_to_gamma_gives_the_limit() {
    let params = Am1Parameters::standard().unwrap();
    let v = |x: f64, y: f64, z: f64| Vec3::new(x, y, z) * am1_rs::constants::ANGSTROM_TO_BOHR;
    let atom = |z, x| am1_rs::Atom {
        z,
        position: v(x, 0.0, 0.0),
    };
    let cell = Lattice::from_vectors(
        v(4.0, 0.0, 0.0),
        v(0.0, 4.0, 0.0),
        v(0.0, 0.0, 3.2),
        [true; 3],
    );
    let hf = Molecule::new(vec![atom(9, 0.0), atom(1, 0.93)]).with_cell(cell.unwrap());
    let options = PbcOptions {
        kmesh: KMesh::MonkhorstPack([2, 2, 2]),
        fold_time_reversal: false,
        ..PbcOptions::default()
    };
    let stretch = |x: f64| {
        let q = KPoint {
            fractional: [x, 0.0, 0.0],
            weight: 1.0,
        };
        let f = am1_rs::pbc::frequencies_dfpt(&hf, &params, &options, q).unwrap();
        f[5]
    };
    let limit = stretch(1.0e-4);
    for x in [3.0e-7, 1.0e-7, 1.0e-8, 1.0 + 1.0e-7] {
        assert!((stretch(x) - limit).abs() < 0.05, "{x}");
    }
    assert!((stretch(0.0) - limit).abs() > 1.0);
}
