// SPDX-License-Identifier: GPL-3.0-or-later

//! What the description of a crystal must not change.
//!
//! A structure file may list any periodic image of each atom, in any cell of the lattice. Through
//! 0.2.3 the answer depended on it: by 0.03 eV for a water crystal, and by a whole missing bond
//! in a cell longer than the cutoff. And at Γ the exchange was summed over copies of the same
//! density-matrix element, 138 eV of it for one water in a 6 Å cube, with nothing reported.

use am1_rs::constants::ANGSTROM_TO_BOHR as A;
use am1_rs::lattice::{ImageOffset, Lattice};
use am1_rs::pbc::{
    force_constants_at_q_with, pbc_energy_and_gradient, run_pbc_scf, DfptOptions, KMesh, KPoint,
    PbcOptions,
};
use am1_rs::{
    analytic_hessian, run_am1, Am1Error, Am1Options, Am1Parameters, Atom, Molecule, Vec3,
};

const WATER: [(u8, [f64; 3]); 3] = [
    (8, [0.0, 0.0, 0.0]),
    (1, [0.76, 0.0, 0.59]),
    (1, [-0.76, 0.05, 0.57]),
];

/// Two differently oriented waters in an oblique cell with `dims` periodic directions.
fn waters(dims: usize) -> Molecule {
    let mut atoms = Vec::new();
    for (shift, flip) in [([0.3, 0.2, 0.1], 1.0), ([3.1, 2.8, 2.6], -1.0)] {
        for (z, r) in WATER {
            atoms.push(Atom {
                z,
                position: Vec3::new(
                    shift[0] + r[2],
                    shift[1] + flip * r[0],
                    shift[2] + flip * r[1],
                ) * A,
            });
        }
    }
    let cell = Lattice::from_vectors(
        Vec3::new(6.0, 0.0, 0.0) * A,
        Vec3::new(0.7, 5.8, 0.0) * A,
        Vec3::new(0.0, 0.0, 6.2) * A + Vec3::new(0.4, 0.3, 0.0) * if dims == 3 { A } else { 0.0 },
        [true, dims > 1, dims > 2],
    )
    .unwrap();
    Molecule::new(atoms).with_cell(cell)
}

/// The same crystal with every atom listed in another cell.
fn scattered(m: &Molecule) -> Molecule {
    let cell = m.cell.unwrap();
    let mut out = m.clone();
    for (i, a) in out.atoms.iter_mut().enumerate() {
        let i = i as i32;
        let mut n = [(i * 7) % 5 - 2, (i * 3) % 4 - 1, (i * 5) % 3 - 1];
        for (n, periodic) in n.iter_mut().zip(cell.periodic) {
            *n *= i32::from(periodic);
        }
        a.position += cell.translation(ImageOffset { n });
    }
    out
}

fn options(dims: usize) -> PbcOptions {
    let n = |d: usize| if d <= dims { 2 } else { 1 };
    PbcOptions {
        kmesh: KMesh::MonkhorstPack([n(1), n(2), n(3)]),
        fold_time_reversal: false,
        e_tol: 1.0e-10,
        p_tol: 1.0e-9,
        ..PbcOptions::default()
    }
}

#[test]
fn the_image_an_atom_is_listed_in_does_not_matter() {
    let params = Am1Parameters::standard().unwrap();
    for dims in 1..=3 {
        let m = waters(dims);
        let s = scattered(&m);
        let (e, g) = pbc_energy_and_gradient(&m, &params, &options(dims)).unwrap();
        let (f, h) = pbc_energy_and_gradient(&s, &params, &options(dims)).unwrap();
        assert!((e.total_ev - f.total_ev).abs() < 1.0e-8, "{dims}D energy");
        for (a, b) in g.gradient.iter().zip(&h.gradient) {
            assert!((*a - *b).norm() < 1.0e-7, "{dims}D forces");
        }
        for (a, b) in g.stress.col.iter().zip(&h.stress.col) {
            assert!((*a - *b).norm() < 1.0e-9, "{dims}D stress");
        }
        let gamma = |m: &Molecule| {
            run_am1(m, &params, &Am1Options::default())
                .unwrap()
                .total_ev
        };
        assert!((gamma(&m) - gamma(&s)).abs() < 1.0e-7, "{dims}D at Γ");
    }
}

/// `C(q)` carries a phase per atom, and it has to be the one of the structure that was passed in.
#[test]
fn the_phonon_phase_follows_the_images_given() {
    let params = Am1Parameters::standard().unwrap();
    let m = waters(1);
    let s = scattered(&m);
    let q = KPoint {
        fractional: [0.3, 0.0, 0.0],
        weight: 1.0,
    };
    let run = |m: &Molecule| {
        force_constants_at_q_with(m, &params, &options(1), &DfptOptions::default(), q)
            .unwrap()
            .force_constants
    };
    let (c, d) = (run(&m), run(&s));
    let cell = m.cell.unwrap();
    for i in 0..c.n {
        for j in 0..c.n {
            let shift = |k: usize| {
                let r = s.atoms[k / 3].position - m.atoms[k / 3].position;
                (r.x / cell.cell.col[0].norm()).round()
            };
            let theta = std::f64::consts::TAU * q.fractional[0] * (shift(j) - shift(i));
            let (sin, cos) = theta.sin_cos();
            // The atom that moved by `S` is `S` cells closer: `C_ij → e^{iq(S_i − S_j)}`…
            let (re, im) = c.get(i, j);
            let (x, y) = (re * cos + im * sin, im * cos - re * sin);
            let (u, v) = d.get(i, j);
            assert!((x - u).abs() + (y - v).abs() < 1.0e-6, "[{i},{j}]");
        }
    }
}

/// One molecule per cell at Γ, with nothing but the defaults: the lattice energy of water is a
/// fraction of an eV at every density, and vanishes as the cell grows.
#[test]
fn default_options_are_usable_at_gamma() {
    let params = Am1Parameters::standard().unwrap();
    let atoms: Vec<Atom> = WATER
        .iter()
        .map(|(z, r)| Atom {
            z: *z,
            position: Vec3::new(r[0], r[1], r[2]) * A,
        })
        .collect();
    let options = Am1Options::default();
    let isolated = run_am1(&Molecule::new(atoms.clone()), &params, &options)
        .unwrap()
        .total_ev;
    for (edge, bound) in [
        (4.0, 1.0),
        (5.0, 0.2),
        (6.0, 0.05),
        (8.0, 0.02),
        (12.0, 0.005),
    ] {
        let m = Molecule::new(atoms.clone()).with_cell(Lattice::cubic(edge * A).unwrap());
        let d = run_am1(&m, &params, &options).unwrap().total_ev - isolated;
        assert!(d.abs() < bound, "{edge} Å: {d} eV from the free molecule");
    }
}

#[test]
fn a_mesh_that_cuts_through_a_bond_is_refused() {
    let params = Am1Parameters::standard().unwrap();
    let a = 3.567;
    let diamond = Molecule::new(vec![
        Atom {
            z: 6,
            position: Vec3::zero(),
        },
        Atom {
            z: 6,
            position: Vec3::new(0.25, 0.25, 0.25) * a * A,
        },
    ])
    .with_cell(
        Lattice::from_vectors(
            Vec3::new(0.0, 0.5, 0.5) * a * A,
            Vec3::new(0.5, 0.0, 0.5) * a * A,
            Vec3::new(0.5, 0.5, 0.0) * a * A,
            [true; 3],
        )
        .unwrap(),
    );
    let error = run_am1(&diamond, &params, &Am1Options::default()).unwrap_err();
    assert!(
        matches!(&error, Am1Error::InvalidInput(m) if m.contains("k-point")),
        "{error}"
    );
    let energy = |n: usize| {
        let o = PbcOptions {
            kmesh: KMesh::MonkhorstPack([n; 3]),
            ..PbcOptions::default()
        };
        run_pbc_scf(&diamond, &params, &o).unwrap().total_ev / 2.0
    };
    // Per atom, and converging with the mesh rather than running away with it.
    let (e4, e6) = (energy(4), energy(6));
    assert!((e4 - e6).abs() < 0.5, "{e4} {e6}");
    assert!((-131.0..-125.0).contains(&e6), "{e6} eV per atom");
}

/// The bond across the edge of the cell belongs to a translation that is longer than it, and in a cell
/// of more than 9 Bohr that one was not looked at: 1.3 eV too low, without a word.
#[test]
fn a_bond_to_the_next_cell_is_not_cut_either() {
    let params = Am1Parameters::standard().unwrap();
    // CH2S2 units joined by S-S bonds of 2.05 angstrom.
    let (length, across, inside, cs) = (4.90_f64, 2.05_f64, 2.90_f64, 1.82_f64);
    let cos = (inside * inside + length * length - across * across) / (2.0 * inside * length);
    let sin = (1.0 - cos * cos).sqrt();
    let height = (cs * cs - 0.25 * inside * inside).sqrt();
    let c = [
        0.5 * inside * cos - height * sin,
        0.5 * inside * sin + height * cos,
    ];
    let h = |side: f64| [c[0] - 0.55 * sin, c[1] + 0.55 * cos, 0.95 * side];
    let chain: Vec<Atom> = [
        (16, [0.0; 3]),
        (16, [inside * cos, inside * sin, 0.0]),
        (6, [c[0], c[1], 0.0]),
        (1, h(1.0)),
        (1, h(-1.0)),
    ]
    .iter()
    .map(|&(z, x)| Atom {
        z,
        position: Vec3::new(x[0], x[1], x[2]) * A,
    })
    .collect();
    let cell = Lattice::from_vectors(
        Vec3::new(length, 0.0, 0.0) * A,
        Vec3::new(0.0, 30.0, 0.0) * A,
        Vec3::new(0.0, 0.0, 30.0) * A,
        [true, false, false],
    );
    let chain = Molecule::new(chain).with_cell(cell.unwrap());
    let at = |n: usize| {
        let options = PbcOptions {
            kmesh: KMesh::MonkhorstPack([n, 1, 1]),
            ..PbcOptions::default()
        };
        run_pbc_scf(&chain, &params, &options).map(|r| r.total_ev)
    };
    let error = at(1).unwrap_err().to_string();
    assert!(error.contains("2.05 angstrom"), "{error}");
    let (two, eight) = (at(2).unwrap(), at(8).unwrap());
    assert!((two - eight).abs() < 0.1, "{two} {eight}");
}

/// `alpha` lies between `b` and `c`, `beta` between `a` and `c`, `gamma` between `a` and `b`.
#[test]
fn the_angles_of_a_cell_are_where_crystallography_has_them() {
    let given = [80.0, 95.0, 110.0];
    let [alpha, beta, gamma] = given;
    let cell = Lattice::from_lengths_angles(5.0, 6.0, 7.0, alpha, beta, gamma, [true; 3]).unwrap();
    let v = cell.cell.col;
    let between = |x: Vec3, y: Vec3| (x.dot(y) / (x.norm() * y.norm())).acos().to_degrees();
    let found = [
        between(v[1], v[2]),
        between(v[0], v[2]),
        between(v[0], v[1]),
    ];
    for (found, given) in found.iter().zip(given) {
        assert!((found - given).abs() < 1.0e-9, "{found} {given}");
    }
    assert!(
        (v[0].norm() - 5.0).abs() + (v[1].norm() - 6.0).abs() + (v[2].norm() - 7.0).abs() < 1e-12
    );
}

#[test]
fn the_same_atom_on_two_faces_is_an_error() {
    let params = Am1Parameters::standard().unwrap();
    let mut m = waters(3);
    let twin = m.atoms[0].clone();
    m.atoms.push(Atom {
        position: twin.position + m.cell.unwrap().cell.col[1],
        ..twin
    });
    for message in [
        run_am1(&m, &params, &Am1Options::default())
            .unwrap_err()
            .to_string(),
        run_pbc_scf(&m, &params, &options(3))
            .unwrap_err()
            .to_string(),
    ] {
        assert!(message.contains("listed twice"), "{message}");
    }
}

/// The Γ Hessian against differences of the gradient, for scattered images in every dimension:
/// the dipole sums have to be in the response as well as in the energy.
#[test]
fn the_second_derivative_carries_the_dipole_sums() {
    let params = Am1Parameters::standard().unwrap();
    for dims in 1..=3 {
        let m = scattered(&waters(dims));
        let o = PbcOptions {
            kmesh: KMesh::Gamma,
            ..options(dims)
        };
        let hessian = am1_rs::pbc::pbc_hessian(&m, &params, &o).unwrap();
        let molecular = analytic_hessian(
            &m,
            &params,
            &Am1Options {
                realspace_cutoff: o.realspace_cutoff,
                exchange_cutoff: o.exchange_cutoff,
                e_tol: 1.0e-10,
                p_tol: 1.0e-9,
                ..Am1Options::default()
            },
            1.0e-3,
        )
        .unwrap();
        let h = 2.0e-3;
        for (atom, axis) in [(0, 0), (1, 1), (3, 2)] {
            let at = |x: f64| {
                let mut p = m.clone();
                let mut r = p.atoms[atom].position.to_array();
                r[axis] += x;
                p.atoms[atom].position = Vec3::new(r[0], r[1], r[2]);
                pbc_energy_and_gradient(&p, &params, &o).unwrap().1.gradient
            };
            let (plus, minus) = (at(h), at(-h));
            for (b, (p, q)) in plus.iter().zip(&minus).enumerate() {
                for (k, (p, q)) in p.to_array().iter().zip(q.to_array()).enumerate() {
                    let fd = (p - q) / (2.0 * h);
                    let (row, column) = (3 * atom + axis, 3 * b + k);
                    for (name, value) in [
                        ("pbc_hessian", hessian[(row, column)]),
                        ("analytic_hessian", molecular[(row, column)]),
                    ] {
                        assert!(
                            (value - fd).abs() < 1.0e-4,
                            "{dims}D {name}[{row},{column}] {value} against {fd}"
                        );
                    }
                }
            }
        }
    }
}

/// How far `E(after) − E(before)` is from the work of the forces, eV, when the atoms of `molecule`
/// from the `from`-th to the `to`-th move by `along` (Å) times `start`, then by `step` more.
fn energy_step(
    molecule: &Molecule,
    moving: std::ops::Range<usize>,
    along: Vec3,
    (start, step): (f64, f64),
    kmesh: KMesh,
) -> f64 {
    let params = Am1Parameters::standard().unwrap();
    let options = PbcOptions {
        kmesh,
        e_tol: 1.0e-10,
        p_tol: 1.0e-8,
        ..PbcOptions::default()
    };
    let at = |s: f64| {
        let mut m = molecule.clone();
        for a in &mut m.atoms[moving.clone()] {
            a.position += along * (s * A);
        }
        let (r, g) = pbc_energy_and_gradient(&m, &params, &options).unwrap();
        let slope: f64 = moving.clone().map(|i| g.gradient[i].dot(along)).sum();
        (r.free_energy_ev(), slope * A)
    };
    let (before, after) = (at(start), at(start + step));
    after.0 - before.0 - 0.5 * step * (before.1 + after.1)
}

/// Where another image of an atom becomes the nearest, and where the automatic cutoff goes up, the
/// images in the pair list change. The energy stepped by 0.25 and 0.87 meV, and relaxations stopped
/// there with a force of 0.06 eV/Å left.
#[test]
fn the_energy_does_not_step_where_the_list_of_images_changes() {
    let atom = |z, x: [f64; 3]| Atom {
        z,
        position: Vec3::new(x[0], x[1], x[2]) * A,
    };
    let along_x = |r: f64| Vec3::new(r * A, 0.0, 0.0);
    let chain = Molecule::new(vec![
        atom(9, [0.00251, -0.00264, 0.01281]),
        atom(1, [0.3521, 0.60929, 0.45723]),
        atom(9, [3.02608, 0.01894, -0.01407]),
        atom(1, [3.32469, 0.60753, 0.45083]),
        atom(9, [5.9535, -0.00438, -0.02492]),
        atom(1, [6.33535, 0.60911, 0.44367]),
        atom(9, [9.00823, 0.02085, -0.00257]),
        atom(1, [9.37733, 0.6067, 0.45703]),
    ])
    .with_cell(
        Lattice::from_vectors(
            along_x(12.0),
            Vec3::new(0.0, 3.0 * A, 0.0),
            Vec3::new(0.0, 0.0, 3.0 * A),
            [true; 3],
        )
        .unwrap(),
    );
    let x = Vec3::new(1.0, 0.0, 0.0);
    let mesh = KMesh::MonkhorstPack([1, 3, 3]);
    let step = energy_step(&chain, 0..2, x, (0.0045, 0.003), mesh);
    assert!(step.abs() < 1.0e-5, "another image: {step:e} eV");

    let layers = (0..4).flat_map(|i| {
        let z = 2.8 * i as f64;
        [atom(9, [0.0, 0.0, z]), atom(1, [0.35, 0.62, 0.45 + z])]
    });
    let slab = Molecule::new(layers.collect()).with_cell(
        Lattice::from_vectors(
            along_x(3.0),
            Vec3::new(0.0, 3.0 * A, 0.0),
            Vec3::new(0.0, 0.0, 30.0 * A),
            [true, true, false],
        )
        .unwrap(),
    );
    let z = Vec3::new(0.0, 0.0, 1.0);
    let mesh = KMesh::MonkhorstPack([3, 3, 1]);
    let step = energy_step(&slab, 6..8, z, (1.7094, 4.0e-4), mesh);
    assert!(step.abs() < 5.0e-5, "a longer cutoff: {step:e} eV");
}

/// Graphene with a phonon that leads from a point of the mesh to the corner of the zone, where two
/// bands touch: rounding made one of them full and the other empty, and frequencies came back.
#[test]
fn bands_that_touch_have_no_response() {
    let a = 2.46 * A;
    let h = 0.75_f64.sqrt();
    let cell = Lattice::from_vectors(
        Vec3::new(a, 0.0, 0.0),
        Vec3::new(-0.5 * a, h * a, 0.0),
        Vec3::new(0.0, 0.0, 40.0),
        [true, true, false],
    )
    .unwrap();
    let carbon = |y| Atom {
        z: 6,
        position: Vec3::new(0.0, y, 0.0),
    };
    let graphene = Molecule::new(vec![carbon(0.0), carbon(a / 3.0_f64.sqrt())]).with_cell(cell);
    let params = Am1Parameters::standard().unwrap();
    let options = PbcOptions {
        kmesh: KMesh::MonkhorstPack([4, 4, 1]),
        fold_time_reversal: false,
        smearing_ev: 0.0,
        ..PbcOptions::default()
    };
    let at = |x: f64| {
        let q = KPoint {
            fractional: [x, x, 0.0],
            weight: 1.0,
        };
        force_constants_at_q_with(&graphene, &params, &options, &DfptOptions::default(), q)
    };
    let error = at(1.0 / 12.0).unwrap_err().to_string();
    assert!(error.contains("touches"), "{error}");
    assert!(at(0.25).is_ok());
}

#[test]
fn a_structure_out_of_this_world_is_refused_at_once() {
    let params = Am1Parameters::standard().unwrap();
    let q = KPoint {
        fractional: [0.0; 3],
        weight: 1.0,
    };
    let refused = |m: &Molecule, o: &PbcOptions| {
        assert!(matches!(
            run_pbc_scf(m, &params, o),
            Err(Am1Error::InvalidInput(_))
        ));
        let r = force_constants_at_q_with(m, &params, o, &DfptOptions::default(), q);
        assert!(matches!(r, Err(Am1Error::InvalidInput(_))));
    };
    let usual = options(3);
    let mut empty = waters(3);
    empty.atoms.clear();
    refused(&empty, &usual);
    let mut far = waters(3);
    far.atoms[2].position.x += 1.0e14;
    refused(&far, &usual);
    let huge = PbcOptions {
        kmesh: KMesh::MonkhorstPack([usize::MAX / 2; 3]),
        ..usual.clone()
    };
    refused(&waters(3), &huge);
    let wide = PbcOptions {
        realspace_cutoff: 1.0e9,
        ..usual.clone()
    };
    refused(&waters(3), &wide);
}

#[test]
fn a_bond_is_not_cut_by_the_exchange_cutoff_either() {
    let params = Am1Parameters::standard().unwrap();
    let with = |exchange_cutoff, limit_exchange_to_mesh| PbcOptions {
        exchange_cutoff,
        limit_exchange_to_mesh,
        ..options(3)
    };
    let error = run_pbc_scf(&waters(3), &params, &with(Some(2.0), true)).unwrap_err();
    assert!(error.to_string().contains("exchange_cutoff"), "{error}");
    assert!(run_pbc_scf(&waters(3), &params, &with(Some(8.0), true)).is_ok());
    assert!(run_pbc_scf(&waters(3), &params, &with(Some(2.0), false)).is_ok());
}

/// The mesh named by the error for one that is too coarse has to be fine enough, in a skewed cell
/// too, where the shortest repeat is none of the vectors.
#[test]
fn the_mesh_that_is_asked_for_is_accepted() {
    let params = Am1Parameters::standard().unwrap();
    let cell = Lattice::from_vectors(
        Vec3::new(3.6, 0.0, 0.0) * A,
        Vec3::new(3.3, 2.1, 0.0) * A,
        Vec3::new(0.5, 0.4, 5.5) * A,
        [true; 3],
    )
    .unwrap();
    let mut m = waters(3);
    m.atoms.truncate(3);
    let m = m.with_cell(cell);
    let with = |n: [usize; 3]| PbcOptions {
        kmesh: KMesh::MonkhorstPack(n),
        ..PbcOptions::default()
    };
    let refused = run_pbc_scf(&m, &params, &with([1; 3])).map(|r| r.total_ev);
    let error = refused.unwrap_err().to_string();
    let asked = error.split("at least ").nth(1).unwrap();
    let asked: Vec<usize> = asked
        .split(" k-points")
        .next()
        .unwrap()
        .split(" x ")
        .map(|n| n.parse().unwrap())
        .collect();
    assert_ne!(asked, [1, 1, 1], "{error}");
    run_pbc_scf(&m, &params, &with([asked[0], asked[1], asked[2]])).unwrap();
}

#[test]
fn an_angle_of_a_cell_is_between_0_and_180_degrees() {
    let of = |x: [f64; 3]| Lattice::from_lengths_angles(9.0, 9.0, 9.0, x[0], x[1], x[2], [true; 3]);
    assert!(of([80.0, 95.0, 120.0]).is_ok());
    for bad in [
        [90.0, 90.0, 200.0],
        [-90.0, 90.0, 90.0],
        [90.0, 270.0, 90.0],
        [90.0, 90.0, 0.0],
    ] {
        assert!(of(bad).is_err(), "{bad:?}");
    }
}
