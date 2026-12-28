// SPDX-License-Identifier: GPL-3.0-or-later

//! Divide-and-conquer: which state it finds, how its partition behaves, and what it refuses.

use am1_rs::divide_conquer::{
    divide_conquer_gradient, optimize_divide_conquer, partition_atoms, run_divide_conquer,
    DcOptions,
};
use am1_rs::fermi::Filling;
use am1_rs::math::{Mat3, Vec3};
use am1_rs::optimizer::OptOptions;
use am1_rs::system::{Atom, Molecule};
use am1_rs::{run_am1, Am1Options, Am1Parameters, Lattice};

fn params() -> Am1Parameters {
    Am1Parameters::standard().unwrap()
}

fn molecule(xyz: &str) -> Molecule {
    let n = xyz.lines().count();
    Molecule::from_xyz_str(&format!("{n}\n\n{xyz}\n"), 0.0).unwrap()
}

/// `n` waters in a row, 3 Å apart, each turned a little further than the last.
fn waters(n: usize) -> Vec<Atom> {
    let mut atoms = Vec::new();
    let a = 1.0 / 0.529_177_210_9;
    for i in 0..n {
        let (s, c) = (0.7 * i as f64).sin_cos();
        let at = Vec3::new(3.0 * i as f64 * a, 0.0, 0.0);
        for (z, x, y) in [(8u8, 0.0, 0.0), (1, 0.76, 0.59), (1, -0.76, 0.59)] {
            let r = Vec3::new(0.35 * y, c * x - s * y, s * x + c * y);
            atoms.push(Atom {
                z,
                position: at + r * a,
            });
        }
    }
    atoms
}

/// The all-trans polyene C_nH_{n+2}, planar, with ideal bonds.
fn polyene(n: usize) -> Molecule {
    let a = 1.0 / 0.529_177_210_9;
    let mut atoms = Vec::new();
    let half = 60.0_f64.to_radians();
    let mut x = 0.0;
    let carbon: Vec<(f64, f64)> = (0..n)
        .map(|i| {
            if i > 0 {
                x += if i % 2 == 1 { 1.34 } else { 1.45 } * half.sin();
            }
            (x, if i % 2 == 0 { 0.0 } else { 0.7 })
        })
        .collect();
    for (i, &(x, y)) in carbon.iter().enumerate() {
        let out = if i % 2 == 0 { -1.1 } else { 1.1 };
        atoms.push((6u8, x, y));
        atoms.push((1u8, x, y + out));
    }
    let (first, last) = (carbon[0], carbon[n - 1]);
    let up = |i: usize| if i % 2 == 0 { 1.0 } else { -1.0 };
    atoms.push((1, first.0 - 1.1 * half.sin(), first.1 + 0.55 * up(0)));
    atoms.push((1, last.0 + 1.1 * half.sin(), last.1 + 0.55 * up(n - 1)));
    Molecule::new(
        atoms
            .into_iter()
            .map(|(z, x, y)| Atom {
                z,
                position: Vec3::new(x, y, 0.0) * a,
            })
            .collect(),
    )
}

#[test]
fn a_buffer_over_the_whole_radical_gives_the_state_of_the_full_scf() {
    // These came out 1.7 to 4.7 eV too high: the symmetric guess half-fills a degenerate pair of
    // levels and nothing broke the symmetry. CN did not converge at all.
    let cases = [
        ("O 0 0 0\nH 0 0 0.97", 2),
        ("N 0 0 0\nO 0 0 1.15", 2),
        ("C 0 0 0\nH 0 0 1.12", 2),
        ("C 0 0 0\nC 0 0 1.2\nH 0 0 -1.06", 2),
        ("S 0 0 0\nH 0 0 1.34", 2),
        ("Cl 0 0 0\nO 0 0 1.6", 2),
        ("C 0 0 0\nN 0 0 1.17", 2),
        ("F 0 0 0", 2),
        ("Cl 0 0 0", 2),
        ("O 0 0 0", 3),
        ("C 0 0 0", 3),
        ("O 0 0 0\nO 0 0 1.2", 3),
    ];
    let params = params();
    let dc = DcOptions {
        buffer_radius: 100.0,
        ..DcOptions::default()
    };
    for (xyz, multiplicity) in cases {
        let m = molecule(xyz);
        let options = Am1Options {
            multiplicity,
            ..Am1Options::default()
        };
        let full = run_am1(&m, &params, &options).unwrap();
        let divided = run_divide_conquer(&m, &params, &options, &dc).unwrap();
        assert!(divided.converged, "{xyz:?}");
        let d = divided.total_ev - full.total_ev;
        assert!(d.abs() < 1.0e-4, "{xyz:?}: {d} eV from the full SCF");
        assert!(divided.small_gap_warning.is_none(), "{xyz:?}");
    }
}

#[test]
fn radicals_far_apart_are_in_their_ground_states() {
    // Every subsystem had all the atoms, but not the blocks between the far ones, so the full SCF
    // was not asked; and the search stopped as soon as three starts agreed. The first came out 18,
    // the second 141 kcal/mol too high, the last 229, and the others did not converge.
    let cases = [
        ("O 0 0 0\nH 0 0 30", 2, false),
        ("O 0 0 0\nH 0 0 -.95\nO 0 0 6\nH .96 0 6", 3, false),
        ("O 0 0 0\nH 0 0 -.95\nO 0 0 5\nH .96 0 5", 3, false),
        ("O 0 0 0\nO 0 0 8\nH .96 0 8\nH -.24 .93 8", 1, false),
        (
            "Cl 0 0 0\nO 0 0 7\nH .96 0 7\nH -.24 .93 7\nCl 0 1 14",
            3,
            false,
        ),
        ("O 0 0 0\nH 0 0 -.95\nO 0 0 8\nH .96 0 8", 1, true),
    ];
    let params = params();
    for (xyz, multiplicity, unrestricted) in cases {
        let m = molecule(xyz);
        let options = Am1Options {
            multiplicity,
            reference: if unrestricted {
                am1_rs::scf::ScfReference::Unrestricted
            } else {
                Am1Options::default().reference
            },
            ..Am1Options::default()
        };
        let full = run_am1(&m, &params, &options).unwrap();
        for core_size in [2, 12] {
            let dc = DcOptions {
                core_size,
                ..DcOptions::default()
            };
            let divided = run_divide_conquer(&m, &params, &options, &dc).unwrap();
            assert!(divided.converged, "{xyz:?}");
            let d = divided.total_ev - full.total_ev;
            assert!(d.abs() < 1.0e-4, "{xyz:?}: {d} eV from the full SCF");
        }
    }
}

#[test]
fn a_radical_in_a_system_that_is_divided_finds_the_same_state() {
    // A hydroxyl radical at the end of a row of waters. The subsystems are smaller than the
    // system, and that is too large for the full SCF to be asked, so here the search has to find
    // the state.
    let mut atoms = waters(28);
    atoms.pop();
    let m = Molecule::new(atoms);
    let params = params();
    let options = Am1Options {
        multiplicity: 2,
        ..Am1Options::default()
    };
    let dc = DcOptions {
        core_size: 3,
        buffer_radius: 12.0,
        ..DcOptions::default()
    };
    let full = run_am1(&m, &params, &options).unwrap();
    let divided = run_divide_conquer(&m, &params, &options, &dc).unwrap();
    assert!(divided.converged);
    assert!(divided.subsystems > 3 && divided.largest_subsystem_aos < divided.density.rows);
    let d = divided.total_ev - full.total_ev;
    assert!(d.abs() < 2.0e-3, "{d} eV");
    let unsearched = DcOptions {
        search_states: false,
        ..dc
    };
    let first = run_divide_conquer(&m, &params, &options, &unsearched).unwrap();
    assert!(first.total_ev > divided.total_ev - 1.0e-6);
}

#[test]
fn atoms_level_with_each_other_are_not_dealt_out_by_rounding() {
    let m = polyene(8);
    let cores = partition_atoms(&m, 6);
    for seed in 0..20u32 {
        let mut moved = m.clone();
        for (i, a) in moved.atoms.iter_mut().enumerate() {
            let noise = |k: u32| 1.0e-9 * f64::sin(f64::from(seed * 31 + 7 * i as u32 + k));
            a.position += Vec3::new(noise(1), noise(2), noise(3));
        }
        assert_eq!(partition_atoms(&moved, 6), cores, "seed {seed}");
    }
    // The order of the atoms in the file does not matter either.
    let n = m.atoms.len();
    let mut reversed = m.clone();
    reversed.atoms.reverse();
    let back: Vec<Vec<usize>> = partition_atoms(&reversed, 6)
        .into_iter()
        .map(|c| c.into_iter().map(|i| n - 1 - i).collect())
        .collect();
    let sorted = |cores: &[Vec<usize>]| {
        let mut out: Vec<Vec<usize>> = cores.to_vec();
        out.iter_mut().for_each(|c| c.sort_unstable());
        out
    };
    assert_eq!(sorted(&back), sorted(&cores));
}

#[test]
fn a_planar_molecule_relaxes_with_the_default_settings() {
    // Stopped after one step with 0.9 eV/Bohr left, because moving the atoms by a rounding error
    // changed the cores.
    let params = params();
    let options = Am1Options::default();
    for (n, core_size) in [(8, 6), (12, 12)] {
        let dc = DcOptions {
            core_size,
            ..DcOptions::default()
        };
        let opt = OptOptions {
            gtol: 1.0e-3,
            ..OptOptions::default()
        };
        let res = optimize_divide_conquer(&polyene(n), &params, &options, &dc, &opt).unwrap();
        assert!(res.converged, "C{n}: {:?}", res.termination);
        // Converged on the surface a fresh calculation sees, too.
        let again = run_divide_conquer(&res.molecule, &params, &options, &dc).unwrap();
        assert!((again.total_ev - res.dc.total_ev).abs() < 1.0e-5);
        let g = divide_conquer_gradient(&res.molecule, &params, &options, &again).unwrap();
        let worst = g
            .iter()
            .flat_map(|v| v.to_array())
            .fold(0.0, |a: f64, b| a.max(b.abs()));
        assert!(worst < 1.1e-3, "C{n}: {worst}");
    }
}

#[test]
fn an_unconverged_scf_does_not_count_as_a_relaxed_structure() {
    let m = Molecule::new(waters(2));
    let dc = DcOptions {
        max_scf: 3,
        ..DcOptions::default()
    };
    let r = optimize_divide_conquer(
        &m,
        &params(),
        &Am1Options::default(),
        &dc,
        &OptOptions::default(),
    );
    assert!(r.is_err());
}

#[test]
fn the_gap_is_that_of_the_cores() {
    // 81 atoms of water reported 0.25 eV and a warning about metals: the levels of the bonds cut
    // at the edge of the buffers.
    let mut atoms = Vec::new();
    for row in 0..5 {
        for mut a in waters(5) {
            a.position += Vec3::new(0.0, 6.0 * f64::from(row), 1.5 * f64::from(row));
            atoms.push(a);
        }
    }
    let m = Molecule::new(atoms);
    let params = params();
    let options = Am1Options::default();
    let full = run_am1(&m, &params, &options).unwrap();
    let gap = full.lumo_ev.unwrap() - full.homo_ev.unwrap();
    let dc = run_divide_conquer(&m, &params, &options, &DcOptions::default()).unwrap();
    assert!(dc.subsystems > 1);
    assert!(
        (dc.homo_lumo_gap_ev - gap).abs() < 1.5,
        "{} against {gap}",
        dc.homo_lumo_gap_ev
    );
    assert!(dc.small_gap_warning.is_none());

    // Nothing above the only electron: no gap, and nothing to warn about.
    let doublet = Am1Options {
        multiplicity: 2,
        ..Am1Options::default()
    };
    let h = run_divide_conquer(
        &molecule("H 0 0 0"),
        &params,
        &doublet,
        &DcOptions::default(),
    );
    let h = h.unwrap();
    assert!(h.homo_lumo_gap_ev.is_infinite() && h.small_gap_warning.is_none());
}

#[test]
fn settings_that_mean_nothing_are_refused() {
    // Each of these ran, "converged", and returned an energy; NaN gave that of no electrons.
    let m = Molecule::new(waters(2));
    let params = params();
    let dc = DcOptions::default;
    let bad = [
        DcOptions {
            buffer_radius: f64::NAN,
            ..dc()
        },
        DcOptions {
            buffer_radius: 0.0,
            ..dc()
        },
        DcOptions {
            core_size: 0,
            ..dc()
        },
        DcOptions {
            filling: Filling::Fermi { kt: f64::INFINITY },
            ..dc()
        },
        DcOptions {
            filling: Filling::Fermi { kt: f64::NAN },
            ..dc()
        },
        DcOptions {
            filling: Filling::Fermi { kt: -0.1 },
            ..dc()
        },
        DcOptions {
            mixing: 0.0,
            ..dc()
        },
        DcOptions {
            mixing: f64::NAN,
            ..dc()
        },
        DcOptions { max_scf: 0, ..dc() },
        DcOptions {
            e_tol: f64::NAN,
            ..dc()
        },
        DcOptions { p_tol: 0.0, ..dc() },
    ];
    for options in bad {
        let r = run_divide_conquer(&m, &params, &Am1Options::default(), &options);
        assert!(r.is_err(), "{options:?}");
    }
    for charge in [f64::NAN, 0.5, 100.0] {
        let options = Am1Options {
            charge,
            ..Am1Options::default()
        };
        assert!(
            run_divide_conquer(&m, &params, &options, &dc()).is_err(),
            "{charge}"
        );
    }
    // Infinity is every atom in every buffer.
    let all = DcOptions {
        buffer_radius: f64::INFINITY,
        ..dc()
    };
    assert!(
        run_divide_conquer(&m, &params, &Am1Options::default(), &all)
            .unwrap()
            .converged
    );
}

#[test]
fn the_force_is_the_derivative_of_the_free_energy() {
    // With kT = 1 eV and a conjugated system the entropy moves with the atoms, which tells E − TS
    // from E.
    let mut m = polyene(10);
    for (i, a) in m.atoms.iter_mut().enumerate() {
        a.position += Vec3::new(0.05, -0.04, 0.03) * f64::sin(1.7 * i as f64);
    }
    let params = params();
    let options = Am1Options::default();
    let dc = DcOptions {
        buffer_radius: 100.0,
        filling: Filling::Fermi { kt: 1.0 },
        e_tol: 1.0e-10,
        p_tol: 1.0e-9,
        ..DcOptions::default()
    };
    let at = |m: &Molecule| run_divide_conquer(m, &params, &options, &dc).unwrap();
    let here = at(&m);
    assert!(here.entropy_ev > 1.0e-2, "{}", here.entropy_ev);
    let g = divide_conquer_gradient(&m, &params, &options, &here).unwrap();
    let h = 1.0e-3;
    let mut apart = 0.0_f64;
    for atom in [0, 4, 7] {
        let shifted = |d: f64| {
            let mut m = m.clone();
            m.atoms[atom].position.x += d;
            at(&m)
        };
        let (p, q) = (shifted(h), shifted(-h));
        let free = (p.free_energy_ev() - q.free_energy_ev()) / (2.0 * h);
        let bare = (p.total_ev - q.total_ev) / (2.0 * h);
        assert!((free - g[atom].x).abs() < 1.0e-5, "{free} {}", g[atom].x);
        apart = apart.max((bare - g[atom].x).abs());
    }
    assert!(
        apart > 1.0e-3,
        "the case does not tell the two apart: {apart}"
    );
}

fn periodic_waters(periodic: [bool; 3]) -> Molecule {
    let mut m = Molecule::new(waters(3));
    let l = 9.0 / 0.529_177_210_9;
    let edges = [
        Vec3::new(l, 0.0, 0.0),
        Vec3::new(0.8, l, 0.0),
        Vec3::new(0.0, -0.5, l),
    ];
    let cell = Mat3::from_columns(edges[0], edges[1], edges[2]);
    m.cell = Some(Lattice::new(cell, periodic).unwrap());
    m
}

#[test]
fn far_pairs_of_a_cell_are_not_cut_to_point_charges() {
    // Only the nearest image was put back, so 3 waters in a 9 Å cube were off by up to 0.5 eV,
    // either way, with forces wrong by 0.2 eV/Å.
    let params = params();
    for periodic in [[true; 3], [true, true, false], [true, false, false]] {
        let m = periodic_waters(periodic);
        let options = Am1Options {
            multipole_cutoff: Some(24.0),
            ..Am1Options::default()
        };
        let refused = |r: am1_rs::Result<()>| r.unwrap_err().to_string().contains("molecules");
        assert!(refused(run_am1(&m, &params, &options).map(|_| ())));
        let dc = DcOptions::default();
        assert!(refused(
            run_divide_conquer(&m, &params, &options, &dc).map(|_| ())
        ));
    }
}
