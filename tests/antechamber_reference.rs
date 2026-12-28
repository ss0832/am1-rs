// SPDX-License-Identifier: GPL-3.0-or-later

//! What AM1-BCC adds to the AM1 charges, against antechamber itself. See the head of
//! `data/antechamber_reference.txt` for how the numbers were made.

use am1_rs::math::Vec3;
use am1_rs::system::{Atom, Molecule};
use am1_rs::{am1_bcc_charges, Am1Options, Am1Parameters};

const A: f64 = 1.0 / 0.529_177_210_9;

/// The formal charges of the Lewis structure have to add up to the charge of the molecule.
fn formal_charges_off(
    name: &str,
    molecule: &Molecule,
    charge: f64,
    r: &am1_rs::BccResult,
) -> Option<String> {
    let mut bonds = vec![0i32; molecule.atoms.len()];
    let mut neighbours = bonds.clone();
    for ((i, j, _), &order) in r.bonds.iter().zip(&r.lewis_orders) {
        for a in [*i, *j] {
            bonds[a] += i32::from(order);
            neighbours[a] += 1;
        }
    }
    let mut sum = 0;
    for (a, atom) in molecule.atoms.iter().enumerate() {
        sum += match (atom.z, bonds[a]) {
            (1, n) => n - 1,
            (5, 4) => -1,
            (6, n @ 3..) => n - 4,
            (7, n) => n - 3,
            (8, n) => n - 2,
            (14, n) => n - 4,
            (15, 2 | 6) | (16, 1) => -1,
            (15, 4) | (16, 3) => 1,
            (9 | 17 | 35 | 53, 0) => -1,
            _ => 0,
        };
    }
    let warned = r.warnings.iter().any(|w| w.contains("with charge"));
    // Its types are those of O⁻-S-O⁻, and that is said although it is drawn O=S=O.
    let expected = name == "so2";
    (sum != charge as i32 || warned != expected)
        .then(|| format!("{name}: formal charges add up to {sum}, not {charge}; {warned}"))
}

#[test]
fn corrections_are_those_of_antechamber() {
    let params = Am1Parameters::standard().unwrap();
    let mut lines = include_str!("data/antechamber_reference.txt")
        .lines()
        .filter(|l| !l.starts_with('#'));
    let (mut single, mut several, mut wrong) = (0, 0, Vec::new());
    while let Some(head) = lines.next() {
        let head: Vec<&str> = head.split_whitespace().collect();
        let (name, charge) = (head[1], head[2].parse::<f64>().unwrap());
        let mut molecule = Molecule::new(Vec::new());
        let (mut types, mut want) = (Vec::new(), Vec::new());
        for _ in 0..head[3].parse::<usize>().unwrap() {
            let f: Vec<&str> = lines.next().unwrap().split_whitespace().collect();
            let x = |k: usize| f[k].parse::<f64>().unwrap();
            molecule.atoms.push(Atom {
                z: f[0].parse().unwrap(),
                position: Vec3::new(x(1), x(2), x(3)) * A,
            });
            types.push(f[4]);
            want.push((5..f.len()).map(x).collect::<Vec<f64>>());
        }
        let options = Am1Options {
            charge,
            ..Default::default()
        };
        let r = am1_bcc_charges(&molecule, &params, &options).unwrap();
        wrong.extend(formal_charges_off(name, &molecule, charge, &r));
        for (i, want) in want.iter().enumerate() {
            let got = r.charges[i] - r.mulliken[i];
            // Of several equally good structures antechamber takes the one it meets first, and we
            // their mean, which lies between them.
            let low = want.iter().copied().fold(f64::INFINITY, f64::min);
            let high = want.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if got < low - 1.5e-3 || got > high + 1.5e-3 {
                wrong.push(format!("{name} atom {i}: {got:.4}, not {want:?}"));
            }
            if types[i] != "-" && types[i] != r.atom_types[i] {
                wrong.push(format!(
                    "{name} atom {i}: type {}, not {}",
                    r.atom_types[i], types[i]
                ));
            }
        }
        if want[0].len() == 1 {
            single += 1;
        } else {
            several += 1;
        }
    }
    eprintln!("{single} molecules with one result, {several} with several");
    assert!(single > 250 && several > 30);
    assert!(wrong.is_empty(), "{}\n{}", wrong.len(), wrong.join("\n"));
}
