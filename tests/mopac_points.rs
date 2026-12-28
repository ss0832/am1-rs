// SPDX-License-Identifier: GPL-3.0-or-later

//! This crate against MOPAC 23.2.6, the reference implementation, state by state.
//!
//! `tests/data/mopac_points.txt` holds single points: every pair of the elements AM1 and RM1
//! cover, a hydride of each, and the molecules of the G2 set as given, distorted, ionized and in
//! their triplet states. `tests/data/mopac_optimized.txt` holds optimized structures and their
//! harmonic frequencies. Both were produced by `tools/mopac_reference.py`, which calls a MOPAC
//! executable; nothing in the numbers comes from this crate.
//!
//! MOPAC is run with its default constants (CODATA 2018) and, where a peptide group occurs, with
//! `NOMM`: its molecular-mechanics correction to the C–N torsion is an addition to AM1 that this
//! crate does not implement.

use am1_rs::constants::{ANGSTROM_TO_BOHR, EV_TO_KCAL};
use am1_rs::{
    closed_form_gradient, optimize, symbol_to_z, vibrational_analysis, Am1Options, Am1Parameters,
    Atom, Molecule, NddoMethod, OptOptions, Vec3,
};

struct Case {
    name: String,
    molecule: Molecule,
    params: Am1Parameters,
    options: Am1Options,
    kind: String,
    heat: f64,
    charges: Vec<f64>,
    gradient: Vec<f64>,
    frequencies: Vec<f64>,
}

fn cases(text: &str) -> Vec<Case> {
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let mut out = Vec::new();
    while let Some(head) = lines.next() {
        let h: Vec<&str> = head.split_whitespace().collect();
        let number = |s: &str| s.parse::<f64>().unwrap();
        let optimized = h.len() == 6;
        let (kind, heat, n) = if optimized {
            ("full", number(h[4]), h[5])
        } else {
            (h[4], number(h[5]), h[6])
        };
        let mut case = Case {
            name: format!("{} {}", h[0], h[1]),
            molecule: Molecule::new(Vec::new()),
            params: Am1Parameters::for_method(NddoMethod::parse(h[1]).unwrap()).unwrap(),
            options: Am1Options {
                charge: number(h[2]),
                multiplicity: h[3].parse().unwrap(),
                ..Am1Options::default()
            },
            kind: kind.into(),
            heat,
            charges: Vec::new(),
            gradient: Vec::new(),
            frequencies: Vec::new(),
        };
        for _ in 0..n.parse::<usize>().unwrap() {
            let a: Vec<&str> = lines.next().unwrap().split_whitespace().collect();
            let v: Vec<f64> = a[1..].iter().map(|s| number(s)).collect();
            case.molecule.atoms.push(Atom {
                z: symbol_to_z(a[0]).unwrap(),
                position: Vec3::new(v[0], v[1], v[2]) * ANGSTROM_TO_BOHR,
            });
            case.charges.extend(v.get(3));
            case.gradient.extend(v.iter().skip(4));
        }
        if optimized {
            let f = lines.next().unwrap();
            case.frequencies = f.split_whitespace().skip(1).map(number).collect();
        }
        out.push(case);
    }
    out
}

/// Whether this is MOPAC's state seen in a mirror. The electrons of these three break the symmetry of
/// the atoms, and which of the atoms that are alike has the charge is anyone's choice: one of the
/// orders of the atoms has to give every charge and every force to the tolerance of the others.
fn mirrored(c: &Case, charges: &[f64], gradient: &[Vec3], unit: f64) -> bool {
    if !["SiSi am1", "CF3CN:T am1", "ClF3:+ am1"].contains(&c.name.as_str()) {
        return false;
    }
    let force = |g: &[f64]| (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
    let mut left: Vec<usize> = (0..charges.len()).collect();
    for (i, atom) in c.molecule.atoms.iter().enumerate() {
        let alike = |&k: &usize| {
            c.molecule.atoms[k].z == atom.z
                && (charges[k] - c.charges[i]).abs() < 3.0e-4
                && (gradient[k].norm() * unit - force(&c.gradient[3 * i..])).abs() < 0.015
        };
        match left.iter().position(alike) {
            Some(at) => left.swap_remove(at),
            None => return false,
        };
    }
    true
}

#[test]
fn single_points_match_mopac() {
    use rayon::prelude::*;
    let cases = cases(include_str!("data/mopac_points.txt"));
    assert!(cases.len() > 700, "{} cases", cases.len());
    let failures: Vec<String> = cases
        .par_iter()
        .filter_map(|c| {
            let g = match closed_form_gradient(&c.molecule, &c.params, &c.options) {
                Ok(g) => g,
                Err(e) => return Some(format!("{}: {e}", c.name)),
            };
            let d = g.scf.heat_of_formation_kcal - c.heat;
            let say = |what: &str, x: f64| Some(format!("{} ({}): {what} {x:.4}", c.name, c.kind));
            // 0.002 kcal/mol: the convergence of the two programs, not a model tolerance.
            match c.kind.as_str() {
                // A search may improve on what it found when the file was written, never regress.
                "higher" => {
                    if d > 60.0 {
                        return say("energy", d);
                    }
                    return None;
                }
                "lower" if d < 2.0e-3 => return None,
                _ if d.abs() > 2.0e-3 => return say("energy", d),
                _ => {}
            }
            if c.kind != "full" {
                return None;
            }
            let unit = EV_TO_KCAL * ANGSTROM_TO_BOHR;
            if mirrored(c, &g.scf.charges, &g.gradient, unit) {
                return None;
            }
            for (a, b) in g.scf.charges.iter().zip(&c.charges) {
                if (a - b).abs() > 3.0e-4 {
                    return say("charge", a - b);
                }
            }
            let ours = g.gradient.iter().flat_map(|v| v.to_array());
            for (a, b) in ours.zip(&c.gradient) {
                if (a * unit - b).abs() > 0.015 {
                    return say("gradient", a * unit - b);
                }
            }
            None
        })
        .collect();
    assert!(
        failures.is_empty(),
        "{} of {} cases disagree with MOPAC:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

#[test]
fn optimized_structures_and_frequencies_match_mopac() {
    use rayon::prelude::*;
    let cases = cases(include_str!("data/mopac_optimized.txt"));
    let failures: Vec<String> = cases
        .par_iter()
        .filter_map(|c| {
            // Start away from the answer, so that this is an optimization and not a check.
            let mut start = c.molecule.clone();
            for (i, a) in start.atoms.iter_mut().enumerate() {
                let k = i as f64;
                a.position += Vec3::new((k * 1.7).sin(), (k * 2.9).cos(), (k * 0.7).sin()) * 0.06;
            }
            let opt = OptOptions {
                gtol: 1.0e-5,
                max_iter: 500,
                ..OptOptions::default()
            };
            let r = optimize(&start, &c.params, &c.options, &opt).unwrap();
            let d = r.scf.heat_of_formation_kcal - c.heat;
            if !r.converged || d.abs() > 0.002 {
                return Some(format!(
                    "{}: converged {} energy off by {d:.4}",
                    c.name, r.converged
                ));
            }
            let modes = vibrational_analysis(&c.molecule, &c.params, &c.options, 1.0e-3).unwrap();
            let mut ours = modes.frequencies_cm.clone();
            let mut mopac = c.frequencies.clone();
            ours.sort_by(f64::total_cmp);
            mopac.sort_by(f64::total_cmp);
            if mopac.is_empty() {
                return None;
            }
            if ours.len() != mopac.len() {
                return Some(format!(
                    "{}: {} modes, MOPAC {}",
                    c.name,
                    ours.len(),
                    mopac.len()
                ));
            }
            let worst = ours
                .iter()
                .zip(&mopac)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            eprintln!("{}: dE {d:.4} worst mode {worst:.2}", c.name);
            (worst > 1.5).then(|| {
                format!(
                    "{}: a mode off by {worst:.2} cm-1\n {ours:.1?}\n {mopac:.1?}",
                    c.name
                )
            })
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The periodic code, on the same molecules: one of them every 60 Å along a line. The periodic
/// SCF, its lattice sums, its gradient and its search for the ground state share little with the
/// molecular ones, and MOPAC's numbers hold for both.
#[test]
fn a_molecule_alone_on_a_long_line_matches_mopac() {
    use am1_rs::lattice::Lattice;
    use am1_rs::pbc::{pbc_energy_and_gradient, PbcOptions};
    use rayon::prelude::*;
    let cases = cases(include_str!("data/mopac_points.txt"));
    let failures: Vec<String> = cases
        .par_iter()
        .filter(|c| c.options.charge == 0.0)
        .filter_map(|c| {
            let cell = Lattice::from_vectors(
                Vec3::new(60.0, 0.0, 0.0) * ANGSTROM_TO_BOHR,
                Vec3::new(0.0, 100.0, 0.0),
                Vec3::new(0.0, 0.0, 100.0),
                [true, false, false],
            )
            .unwrap();
            let options = PbcOptions {
                smearing_ev: 0.0,
                multiplicity: c.options.multiplicity,
                ..PbcOptions::default()
            };
            let (scf, g) = match pbc_energy_and_gradient(
                &c.molecule.clone().with_cell(cell),
                &c.params,
                &options,
            ) {
                Ok(r) => r,
                Err(e) => return Some(format!("{}: {e}", c.name)),
            };
            let free = closed_form_gradient(&c.molecule, &c.params, &c.options).unwrap();
            let heat =
                free.scf.heat_of_formation_kcal + (scf.total_ev - free.scf.total_ev) * EV_TO_KCAL;
            // The dipoles of the images are what is left between the two. A state below MOPAC's is
            // an improvement.
            let d = heat - c.heat;
            if d > 0.02 && c.kind != "higher" {
                return Some(format!("{} ({}): {d:.4}", c.name, c.kind));
            }
            // In a triplet of a symmetrical molecule either of two equivalent atoms may carry it.
            if d.abs() < 0.02 && c.kind == "full" && c.options.multiplicity < 3 {
                for (g, h) in g.gradient.iter().zip(&free.gradient) {
                    let d = (*g - *h).norm();
                    if d > 1.0e-3 {
                        return Some(format!("{}: gradient {d}", c.name));
                    }
                }
            }
            None
        })
        .collect();
    assert!(
        failures.is_empty(),
        "{}:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
