// SPDX-License-Identifier: GPL-3.0-or-later

//! **The SCF finds the ground state, not whichever stationary point it meets first.**
//!
//! Through 0.2.3 the molecular SCF reported any self-consistent density as converged. For the
//! molecules below, at textbook geometries and with default options, that was an excited state
//! 23 to 224 kcal/mol too high. The reference heats of formation are MOPAC 23.2.6's; many more
//! states are compared in `tests/mopac_points.rs`.

use am1_rs::scf::{run_am1, Am1Options, Am1Result, ScfAccelerator, ScfReference};
use am1_rs::{Am1Parameters, Molecule, NddoMethod};

fn solve(xyz: &str, options: &Am1Options) -> Am1Result {
    let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
    run_am1(&mol, &Am1Parameters::standard().unwrap(), options).unwrap()
}

const PYRROLE: &str = "10\nC4H4NH\nH 0.000000 0.000000 2.129296\nN 0.000000 0.000000 1.118684\nC 0.000000 1.124516 0.333565\nC 0.000000 -1.124516 0.333565\nC 0.000000 0.708407 -0.983807\nC 0.000000 -0.708407 -0.983807\nH 0.000000 2.112872 0.770496\nH 0.000000 -2.112872 0.770496\nH 0.000000 1.357252 -1.849085\nH 0.000000 -1.357252 -1.849085\n";
const C2F4: &str = "6\nC2F4\nC 0.000000 0.000000 0.663230\nC 0.000000 0.000000 -0.663230\nF 0.000000 1.112665 1.385652\nF 0.000000 -1.112665 1.385652\nF 0.000000 1.112665 -1.385652\nF 0.000000 -1.112665 -1.385652\n";
const C2CL4: &str = "6\nC2Cl4\nC 0.000000 0.000000 0.675402\nC 0.000000 0.000000 -0.675402\nCl 0.000000 1.448939 1.589701\nCl 0.000000 -1.448939 1.589701\nCl 0.000000 -1.448939 -1.589701\nCl 0.000000 1.448939 -1.589701\n";
const FURAN: &str = "9\nC4H4O\nO 0.000000 0.000000 1.163339\nC 0.000000 1.094700 0.348039\nC 0.000000 -1.094700 0.348039\nC 0.000000 0.713200 -0.962161\nC 0.000000 -0.713200 -0.962161\nH 0.000000 2.049359 0.851113\nH 0.000000 -2.049359 0.851113\nH 0.000000 1.370828 -1.819738\nH 0.000000 -1.370828 -1.819738\n";
const THIOPHENE: &str = "9\nC4H4S\nS 0.000000 0.000000 1.189753\nC 0.000000 1.233876 -0.001474\nC 0.000000 -1.233876 -0.001474\nC 0.000000 0.709173 -1.272322\nC 0.000000 -0.709173 -1.272322\nH 0.000000 2.275343 0.291984\nH 0.000000 -2.275343 0.291984\nH 0.000000 1.321934 -2.167231\nH 0.000000 -1.321934 -2.167231\n";
const DISILANE: &str = "8\nSi2H6\nSi 0.000000 0.000000 1.167683\nSi 0.000000 0.000000 -1.167683\nH 0.000000 1.393286 1.686020\nH -1.206621 -0.696643 1.686020\nH 1.206621 -0.696643 1.686020\nH 0.000000 -1.393286 -1.686020\nH -1.206621 0.696643 -1.686020\nH 1.206621 0.696643 -1.686020\n";

#[test]
fn closed_shell_molecules_reach_their_ground_state() {
    for (name, xyz, reference) in [
        ("pyrrole", PYRROLE, 42.195),
        ("C2F4", C2F4, -170.548),
        ("C2Cl4", C2CL4, -11.639),
    ] {
        for accelerator in [
            ScfAccelerator::None,
            ScfAccelerator::Cdiis,
            ScfAccelerator::AdiisCdiis,
        ] {
            let r = solve(
                xyz,
                &Am1Options {
                    accelerator,
                    ..Am1Options::default()
                },
            );
            assert!(
                (r.heat_of_formation_kcal - reference).abs() < 0.002,
                "{name} with {accelerator:?}: {:.2} kcal/mol, reference {reference}",
                r.heat_of_formation_kcal
            );
            assert_eq!(r.stable, Some(true));
        }
    }
}

#[test]
fn an_unrestricted_singlet_never_lies_above_the_restricted_one() {
    for xyz in [FURAN, THIOPHENE, DISILANE, PYRROLE] {
        let rhf = solve(xyz, &Am1Options::default());
        let uhf = solve(
            xyz,
            &Am1Options {
                reference: ScfReference::Unrestricted,
                ..Am1Options::default()
            },
        );
        assert!(
            uhf.total_ev <= rhf.total_ev + 1.0e-6,
            "UHF {} above RHF {}",
            uhf.total_ev,
            rhf.total_ev
        );
    }
}

fn planar_methyl(r: f64) -> String {
    let (c, s) = (0.5 * r, 0.75_f64.sqrt() * r);
    format!(
        "4\nCH3\nC 0 0 0\nH {r} 0 0\nH {} {s} 0\nH {} {} 0\n",
        -c, -c, -s
    )
}

/// The heat of formation used to jump from 30 to 150 kcal/mol between r = 1.09 and 1.10 Å.
#[test]
fn the_methyl_radical_stays_on_one_surface() {
    let doublet = Am1Options {
        multiplicity: 2,
        ..Am1Options::default()
    };
    for method in [NddoMethod::Am1, NddoMethod::Rm1] {
        let params = Am1Parameters::for_method(method).unwrap();
        let energy = |r: f64| {
            let mol = Molecule::from_xyz_str(&planar_methyl(r), 0.0).unwrap();
            run_am1(&mol, &params, &doublet).unwrap().total_ev
        };
        let step = 0.02;
        let curve: Vec<f64> = (0..18).map(|i| energy(0.98 + step * i as f64)).collect();
        for w in curve.windows(3) {
            let curvature = (w[0] - 2.0 * w[1] + w[2]) / (step * step);
            assert!(
                (5.0..300.0).contains(&curvature),
                "{method:?}: the potential curve is not smooth, curvature {curvature} eV/Å²"
            );
        }
    }
}

/// Two geometries 0.0003 Å apart, 112 kcal/mol apart in 0.2.3.
#[test]
fn a_tiny_displacement_does_not_change_the_state_of_ethyl() {
    let a = "7\n\nC -.0188 -.6835 0\nC .0259 .7762 0\nH 1.0303 -1.0893 0\n\
             H -.5335 -1.0883 .9089\nH -.5335 -1.0883 -.9089\nH .0867 1.3370 .9319\n\
             H .0867 1.3370 -.9319\n";
    let b = "7\n\nC -.0188 -.6833 0\nC .0260 .7759 0\nH 1.0302 -1.0893 0\n\
             H -.5335 -1.0883 .9088\nH -.5335 -1.0883 -.9088\nH .0866 1.3370 .9320\n\
             H .0866 1.3370 -.9320\n";
    let doublet = Am1Options {
        multiplicity: 2,
        ..Am1Options::default()
    };
    let (ea, eb) = (solve(a, &doublet), solve(b, &doublet));
    assert!((ea.heat_of_formation_kcal - 15.568).abs() < 0.002);
    assert!((ea.heat_of_formation_kcal - eb.heat_of_formation_kcal).abs() < 0.01);
}

/// Separated fragments: aufbau hops between two determinants that each commute with their own
/// Fock matrix. H₂ used to come back as H⁺…H⁻, HCl not at all.
#[test]
fn stretched_bonds_converge_to_the_right_limit() {
    let uhf = Am1Options {
        reference: ScfReference::Unrestricted,
        ..Am1Options::default()
    };
    let atom = solve(
        "1\n\nH 0 0 0\n",
        &Am1Options {
            multiplicity: 2,
            ..Am1Options::default()
        },
    );
    let r = solve("2\n\nH 0 0 0\nH 0 0 20\n", &Am1Options::default());
    assert!(
        r.charges.iter().all(|q| q.abs() < 1.0e-6),
        "{:?}",
        r.charges
    );
    let broken = solve("2\n\nH 0 0 0\nH 0 0 20\n", &uhf);
    assert!((broken.total_ev - 2.0 * atom.total_ev).abs() < 1.0e-6);
    for xyz in ["2\n\nH 0 0 0\nCl 0 0 3.5\n", "2\n\nH 0 0 0\nF 0 0 3.0\n"] {
        assert_eq!(solve(xyz, &uhf).stable, Some(true));
    }
}

/// `exp(+x)` in the overlap kernels overflowed a few hundred ångström out, and the NaN came back
/// as "SCF diverged".
#[test]
fn fragments_far_apart_are_just_far_apart() {
    let water = "O 0 0 0\nH .9584 0 0\nH -.24 .9278 0\n";
    let one = solve(&format!("3\n\n{water}"), &Am1Options::default());
    for d in [100.0, 400.0, 1.0e4] {
        let two = solve(
            &format!(
                "6\n\n{water}O {d} 0 0\nH {} 0 0\nH {} .9278 0\n",
                d + 0.9584,
                d - 0.24
            ),
            &Am1Options::default(),
        );
        assert!(
            (two.total_ev - 2.0 * one.total_ev).abs() < 1.0e-4,
            "{d} Å apart: {}",
            two.total_ev - 2.0 * one.total_ev
        );
    }
}

#[test]
fn impossible_electron_counts_are_errors_not_panics_or_numbers() {
    let params = Am1Parameters::standard().unwrap();
    let water = Molecule::from_xyz_str("3\n\nO 0 0 0\nH .9584 0 0\nH -.24 .9278 0\n", 0.0).unwrap();
    for (charge, multiplicity) in [
        (f64::NAN, 1),
        (f64::INFINITY, 1),
        (0.5, 1),
        (-6.0, 1),
        (-1.0e300, 1),
        (9.0, 1),
        (0.0, 0),
        (0.0, 7),
        (0.0, usize::MAX),
        (-4.0, 3),
    ] {
        let options = Am1Options {
            charge,
            multiplicity,
            ..Am1Options::default()
        };
        assert!(
            run_am1(&water, &params, &options).is_err(),
            "charge {charge}, multiplicity {multiplicity} was accepted"
        );
    }
}

/// The charge and multiplicity a `Molecule` carries used to be ignored.
#[test]
fn the_molecule_and_the_options_agree_on_the_charge() {
    let params = Am1Parameters::standard().unwrap();
    let hydronium = "4\n\nO 0 0 0\nH .96 0 .2\nH -.48 .83 .2\nH -.48 -.83 .2\n";
    let by_molecule = run_am1(
        &Molecule::from_xyz_str(hydronium, 1.0).unwrap(),
        &params,
        &Am1Options::default(),
    )
    .unwrap();
    let charged = Am1Options {
        charge: 1.0,
        ..Am1Options::default()
    };
    let neutral = Molecule::from_xyz_str(hydronium, 0.0).unwrap();
    let by_options = run_am1(&neutral, &params, &charged).unwrap();
    assert_eq!(by_molecule.total_ev, by_options.total_ev);
    assert!((by_molecule.charges.iter().sum::<f64>() - 1.0).abs() < 1.0e-9);
    assert!(run_am1(&neutral.with_charge(-1.0), &params, &charged).is_err());
}

/// Boron's core–core Gaussians were missing from the parameter table, which put BF₃ 100 kcal/mol
/// too low and its bonds 0.06 Å too short.
#[test]
fn boron_carries_its_core_core_gaussians() {
    let params = Am1Parameters::standard().unwrap();
    let b = params.element(5).unwrap();
    assert_eq!(
        b.gauss,
        vec![
            (0.182613, 6.0, 0.727592),
            (0.118587, 6.0, 1.466639),
            (-0.073280, 5.0, 1.570975)
        ]
    );
}

#[test]
fn a_damaged_parameter_table_is_an_error() {
    let table = include_str!("../src/data/am1_parameters.csv");
    assert!(Am1Parameters::from_csv(table).is_ok());
    let row = table
        .lines()
        .find(|l| l.contains(", C,") || l.contains("  C,"))
        .unwrap();
    for bad in [
        row.replacen("-52.0", "-52.x", 1),
        row.rsplit_once(',').unwrap().0.to_string(),
        row.replacen('6', "600", 1),
    ] {
        assert_ne!(bad, row);
        assert!(
            Am1Parameters::from_csv(&table.replace(row, &bad)).is_err(),
            "accepted: {bad}"
        );
    }
}

const PYRIDINE: &[(u8, [f64; 3])] = &[
    (7, [0.0, 0.0, 1.4247]),
    (6, [0.0, 0.0, -1.3862]),
    (6, [0.0, 1.1443, 0.7203]),
    (6, [0.0, -1.1443, 0.7203]),
    (6, [0.0, -1.1964, -0.6729]),
    (6, [0.0, 1.1964, -0.6729]),
    (1, [0.0, 0.0, -2.4731]),
    (1, [0.0, 2.0607, 1.3075]),
    (1, [0.0, -2.0607, 1.3075]),
    (1, [0.0, -2.1553, -1.1831]),
    (1, [0.0, 2.1553, -1.1831]),
];
const DIMETHYL_BERYLLIUM: &[(u8, [f64; 3])] = &[
    (4, [0.0, 0.0, 0.0]),
    (6, [0.0, 0.0, 1.72]),
    (6, [0.0, 0.0, -1.72]),
    (1, [1.03, 0.0, 2.08]),
    (1, [-0.515, 0.892, 2.08]),
    (1, [-0.515, -0.892, 2.08]),
    (1, [0.984, 0.3044, -2.08]),
    (1, [-0.7556, 0.7, -2.08]),
    (1, [-0.2284, -1.0044, -2.08]),
];

/// Thiophene and 2-butyne, every atom some 0.2 Å off.
const BENT_THIOPHENE: [(u8, [f64; 3]); 9] = [
    (16, [-0.384769, 0.148057, 1.661823]),
    (6, [-0.128365, 1.528283, -0.231369]),
    (6, [0.189127, -1.286682, 0.395573]),
    (6, [0.099454, 0.653652, -1.422636]),
    (6, [0.152159, -0.879044, -1.431705]),
    (1, [-0.369478, 1.832944, 0.362759]),
    (1, [0.027112, -1.943466, 0.461737]),
    (1, [-0.165331, 1.111459, -2.072641]),
    (1, [0.114332, -1.299271, -2.016329]),
];
const BENT_BUTYNE: [(u8, [f64; 3]); 10] = [
    (6, [-0.273872, 0.061494, 1.931260]),
    (6, [-0.022197, -0.394026, 0.845763]),
    (6, [0.090871, 0.183105, -0.723470]),
    (6, [-0.012940, 0.002783, -1.917481]),
    (1, [0.066124, 0.844285, 3.077314]),
    (1, [-0.665754, -0.142925, 2.503237]),
    (1, [0.957053, -0.693099, 2.226207]),
    (1, [-0.013097, 0.799608, -2.173431]),
    (1, [1.033459, -0.484782, -2.220902]),
    (1, [-0.905588, -0.857730, -2.261681]),
];

/// The same molecule turned, and with its atoms in another order.
fn placed(atoms: &[(u8, [f64; 3])], turn: usize) -> Molecule {
    use am1_rs::math::Vec3;
    let (sa, ca) = (1.3 * turn as f64).sin_cos();
    let (sb, cb) = (0.7 * turn as f64).sin_cos();
    let n = atoms.len();
    let stride = [1, n - 1][turn % 2];
    let turned = |&(z, [x, y, zz]): &(u8, [f64; 3])| {
        let (x, y) = (ca * x - sa * y, sa * x + ca * y);
        let (y, zz) = (cb * y - sb * zz, sb * y + cb * zz);
        am1_rs::system::Atom {
            z,
            position: Vec3::new(x, y, zz) * (1.0 / 0.529_177_210_9),
        }
    };
    Molecule::new((0..n).map(|k| turned(&atoms[(k * stride) % n])).collect())
}

/// Which state came out was decided by random starts whose noise belonged to the atomic orbitals in
/// their order, so that BeC was 58 kcal/mol higher than CBe.
#[test]
fn the_state_does_not_depend_on_the_order_of_the_atoms_or_the_axes() {
    let diatomic = |a, b, r| vec![(a, [0.0, 0.0, 0.0]), (b, [0.0, 0.0, r])];
    for (name, method, atoms, charge, multiplicity, reference) in [
        // MOPAC 23.2.6.
        ("BeC", NddoMethod::Am1, diatomic(4, 6, 1.9), 0.0, 1, 192.950),
        (
            "Si2",
            NddoMethod::Am1,
            diatomic(14, 14, 2.4),
            0.0,
            3,
            119.63,
        ),
        // The same: 249.63 is what MOPAC gives, 1.6 above.
        (
            "pyridine+",
            NddoMethod::Rm1,
            PYRIDINE.to_vec(),
            1.0,
            2,
            248.04,
        ),
        // MOPAC: 118.73. This one was also called stable at 110.01.
        (
            "Be(CH3)2",
            NddoMethod::Am1,
            DIMETHYL_BERYLLIUM.to_vec(),
            0.0,
            3,
            88.218,
        ),
        // MOPAC: 531.585, which is what this gave in half of the orientations.
        (
            "thiophene-",
            NddoMethod::Am1,
            BENT_THIOPHENE.to_vec(),
            -1.0,
            2,
            519.779,
        ),
        // MOPAC, and 3 above that here.
        (
            "2-butyne-",
            NddoMethod::Rm1,
            BENT_BUTYNE.to_vec(),
            -1.0,
            2,
            412.745,
        ),
    ] {
        let params = Am1Parameters::for_method(method).unwrap();
        for turn in 0..8 {
            let options = Am1Options {
                charge,
                multiplicity,
                ..Am1Options::default()
            };
            let r = run_am1(&placed(&atoms, turn), &params, &options).unwrap();
            assert!(
                (r.heat_of_formation_kcal - reference).abs() < 0.01,
                "{name}, way {turn}: {:.3} kcal/mol, not {reference}",
                r.heat_of_formation_kcal
            );
            assert_eq!(r.stable, Some(true), "{name}");
        }
    }
}

/// Clusters with many states a few kcal/mol apart. The search started from noise laid over the atoms
/// as they were listed, and what it ended in went with the order: 510.1 to 515.4 for the first one,
/// 687.9 to 694.0 for the second, for which MOPAC gives 512.369 and 695.018.
#[test]
fn many_states_come_out_as_one_in_any_order() {
    let first = [
        (8, [0.265, 1.0315, 1.2283]),
        (6, [1.5975, 0.1963, 0.9123]),
        (7, [0.0, 0.0, 0.0]),
        (1, [0.9781, -2.0786, 1.8427]),
        (8, [1.8769, 1.4519, 0.3676]),
        (6, [1.4442, -0.9598, 1.8222]),
    ];
    let second = [
        (7, [0.0491, -1.3564, -0.3508]),
        (8, [0.6139, -1.1789, 1.5601]),
        (1, [0.4257, -0.4759, 0.1358]),
        (1, [0.0, 0.0, 0.0]),
        (6, [0.9329, 0.6626, 0.2845]),
        (1, [0.7564, -0.4615, 0.6959]),
        (6, [0.9711, 1.4062, -1.2937]),
    ];
    let params = Am1Parameters::standard().unwrap();
    for (atoms, charge, multiplicity, reference) in [
        (first.to_vec(), 1.0, 2, 510.099),
        (second.to_vec(), 0.0, 3, 687.876),
    ] {
        for turn in 0..8 {
            let options = Am1Options {
                charge,
                multiplicity,
                ..Am1Options::default()
            };
            let r = run_am1(&placed(&atoms, turn), &params, &options).unwrap();
            let found = r.heat_of_formation_kcal;
            assert!((found - reference).abs() < 0.01, "way {turn}: {found}");
        }
    }
}

/// A relaxation follows the state it starts in, and ends in the lowest one of the last geometry.
#[test]
fn a_radical_relaxes_to_its_lowest_state() {
    let params = Am1Parameters::standard().unwrap();
    let options = Am1Options {
        charge: -1.0,
        multiplicity: 2,
        ..Am1Options::default()
    };
    let start = placed(&BENT_THIOPHENE, 0);
    let r = am1_rs::optimize(&start, &params, &options, &Default::default()).unwrap();
    assert!(r.converged, "{:?}", r.termination);
    assert_eq!(r.trajectory.len(), r.iterations + 1);
    let last = r.trajectory.last().unwrap();
    assert!((last.energy_ev - r.scf.total_ev).abs() < 1.0e-9);
    let afresh = run_am1(&r.molecule, &params, &options).unwrap();
    let above = r.scf.total_ev - afresh.total_ev;
    assert!(above.abs() < 1.0e-5, "{above} eV above the lowest state");
}

/// The search over electronic states goes on for a long time after the SCF has converged, and has to
/// notice that nobody is waiting any more. It took up to half a minute.
#[test]
fn the_search_for_a_lower_state_can_be_stopped() {
    use am1_rs::interrupt::Token;
    use am1_rs::{Am1Error, Atom, Vec3};
    use std::time::{Duration, Instant};
    let (a, half) = (1.40, 0.70 * 3.0_f64.sqrt());
    let mut carbon = Vec::new();
    for i in 0..=6 {
        let x = 2.0 * half * i as f64;
        carbon.extend([[x, 0.5 * a], [x, -0.5 * a]]);
        if i < 6 {
            carbon.extend([[x + half, a], [x + half, -a]]);
        }
    }
    let atom = |z, p: [f64; 2]| Atom {
        z,
        position: Vec3::new(p[0], p[1], 0.0) * am1_rs::constants::ANGSTROM_TO_BOHR,
    };
    let mut hexacene = Molecule::new(carbon.iter().map(|p| atom(6, *p)).collect());
    for p in &carbon {
        let away: Vec<[f64; 2]> = carbon
            .iter()
            .map(|q| [p[0] - q[0], p[1] - q[1]])
            .filter(|d| (0.1..1.6).contains(&d[0].hypot(d[1])))
            .collect();
        if let [d, e] = away[..] {
            let out = [d[0] + e[0], d[1] + e[1]];
            let r = 1.09 / out[0].hypot(out[1]);
            hexacene
                .atoms
                .push(atom(1, [p[0] + r * out[0], p[1] + r * out[1]]));
        }
    }
    assert_eq!(hexacene.atoms.len(), 42);
    let options = Am1Options {
        charge: 1.0,
        multiplicity: 2,
        ..Am1Options::default()
    };
    let params = Am1Parameters::standard().unwrap();
    for wait in [500, 2000] {
        let token = Token::new();
        let (result, late) = std::thread::scope(|s| {
            let run = s.spawn(|| token.scope(|| run_am1(&hexacene, &params, &options)));
            std::thread::sleep(Duration::from_millis(wait));
            token.stop();
            let start = Instant::now();
            (run.join().unwrap(), start.elapsed())
        });
        // It may have been done by then, on a fast machine.
        assert!(matches!(result, Ok(_) | Err(Am1Error::Interrupted)));
        assert!(late < Duration::from_secs(5), "{late:?} after {wait} ms");
    }
}

/// Two atoms with an odd electron have a dozen states each. These were found 26, 28 and 19 kcal/mol too
/// high, one of them above MOPAC's: the lowest is only reached from atoms with full and empty p
/// orbitals, or from close to the guess, or by moving an electron in a state that is not the lowest.
#[test]
fn diatomic_radicals_reach_their_lowest_state() {
    for (name, xyz, known) in [
        ("SiP", "2\n\nSi 0 0 0\nP 0 0 2.507\n", 102.4425),
        ("NSi", "2\n\nN 0 0 0\nSi 0 0 2.093\n", 130.7401),
        ("PGe", "2\n\nP 0 0 0\nGe 0 0 2.6105\n", 104.2304),
    ] {
        let options = Am1Options {
            multiplicity: 2,
            ..Am1Options::default()
        };
        let heat = solve(xyz, &options).heat_of_formation_kcal;
        assert!(heat < known + 1.0e-3, "{name}: {heat}, not {known}");
    }
}

/// The first density has the electrons of the neutral atoms, and with a few of them gone its energy is
/// so low that A-DIIS kept returning to it: the same density twice, which passed for convergence with
/// a commutator of 2 eV. The heats are MOPAC 23.2.6's.
#[test]
fn a_highly_charged_cation_is_self_consistent() {
    for (name, xyz, charge, mopac) in [
        ("SbF 2+", "2\n\nSb 0 0 0\nF 0.1 0.2 2.5\n", 2.0, 591.471),
        ("BC 3+", "2\n\nB 0 0 0\nC 0.1 0.2 2.5\n", 3.0, 1320.549),
        ("CH 3+", "2\n\nC 0 0 0\nH 0 0 1.12\n", 3.0, 1538.790),
        ("BH 2+", "2\n\nB 0 0 0\nH 0 0 3.0\n", 2.0, 674.096),
    ] {
        let options = Am1Options {
            charge,
            ..Am1Options::default()
        };
        let r = solve(xyz, &options);
        assert!(
            (r.heat_of_formation_kcal - mopac).abs() < 2.0e-3,
            "{name}: {}, MOPAC {mopac}",
            r.heat_of_formation_kcal
        );
        // Orbitals of its own Fock matrix, which is what the commutator says.
        assert!(r.converged && r.stable == Some(true), "{name}");
    }
}

/// The state below a saddle point was looked for no closer to it than 0.25 radians, which is past the
/// well for beryllium oxide: the saddle was reported, 14 kcal/mol too high at 1.62 angstrom.
#[test]
fn a_narrow_well_is_not_stepped_over() {
    for (r, known) in [(1.45, 32.730), (1.60, 46.384), (1.62, 48.552)] {
        let xyz = format!("2\n\nBe 0 0 0\nO 0 0 {r}\n");
        let found = solve(&xyz, &Am1Options::default());
        let heat = found.heat_of_formation_kcal;
        assert!(heat < known + 2.0e-3, "{r}: {heat}, not {known}");
        assert_eq!(found.stable, Some(true), "{r}");
    }
}
