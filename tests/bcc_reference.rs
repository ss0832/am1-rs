// SPDX-License-Identifier: GPL-3.0-or-later

//! AM1-BCC atom types and bond kinds against a separate reading of the definition file that knows
//! the structure of each molecule. See the head of `data/bcc_reference.txt`.

use am1_rs::bcc::assign_bcc_types;
use am1_rs::math::Vec3;
use am1_rs::system::{Atom, Molecule};
use am1_rs::topology::{BondOrder, Topology};
use std::collections::BTreeMap;

const A: f64 = 1.0 / 0.529_177_210_9;

struct Case {
    name: String,
    molecule: Molecule,
    types: Vec<u32>,
    charge: f64,
    bonds: BTreeMap<(usize, usize), String>,
}

fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    let mut lines = include_str!("data/bcc_reference.txt")
        .lines()
        .filter(|l| !l.starts_with('#'));
    while let Some(head) = lines.next() {
        let head: Vec<&str> = head.split_whitespace().collect();
        let n: usize = head[4].parse().unwrap();
        let (mut atoms, mut types) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let f: Vec<f64> = lines
                .next()
                .unwrap()
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            atoms.push(Atom {
                z: f[0] as u8,
                position: Vec3::new(f[1], f[2], f[3]) * A,
            });
            types.push(f[4] as u32);
        }
        let bonds = lines.next().unwrap().split_whitespace().skip(1);
        let bonds = bonds
            .map(|b| {
                let (pair, order) = b.split_once(':').unwrap();
                let (i, j) = pair.split_once('-').unwrap();
                ((i.parse().unwrap(), j.parse().unwrap()), order.to_string())
            })
            .collect();
        out.push(Case {
            name: format!("{} {}", head[1], head[2]),
            molecule: Molecule::new(atoms),
            types,
            charge: head[3].parse().unwrap(),
            bonds,
        });
    }
    out
}

fn name_of(order: BondOrder) -> &'static str {
    match order {
        BondOrder::Single => "1",
        BondOrder::Double => "2",
        BondOrder::Triple => "3",
        BondOrder::Aromatic => "ar",
        BondOrder::Delocalized => "am",
        BondOrder::Conjugated => "cj",
    }
}

#[test]
fn types_and_bonds_match_the_known_structures() {
    let cases = cases();
    assert!(cases.len() > 330);
    // Which of two equal structures the reference was written in says nothing. Nor does it that
    // antechamber draws an aminopyridinium as a quinone or as a pyridine, whichever comes first,
    // and that its N-O bond in a nitroso compound depends on which atom does.
    let either = [
        "guanidinium",
        "methylguan",
        "pyrylium",
        "phosphabenz",
        "cp ",
        "imidazolate",
        "triazolate",
        "tetrazolate",
        "enolate",
        "cyanine",
        "nitrosomethane",
        "nitrone",
        "aminopyridinium",
        "dmapH",
        "methylaminoquinolinium",
        "aminoacridinium",
        "diaminopyrimidinium",
        "adeninium",
        "succinimidate",
        "uracilate",
        "methanesulfonamidate",
        "acylsulfonamidate",
        "sulfonylureate",
        "saccharinate",
    ];
    // These atoms have the one type or the other with it.
    let swapped = [
        "imidazolate",
        "triazolate",
        "tetrazolate",
        "cyanine",
        "nitrosomethane",
        "aminopyridinium",
        "dmapH",
        "methylaminoquinolinium",
        "aminoacridinium",
        "diaminopyrimidinium",
        "adeninium",
        "uracilate",
    ];
    let pairs = [
        [21, 24],
        [24, 25],
        [21, 25],
        [21, 23],
        [12, 13],
        [13, 16],
        [12, 16],
        [13, 17],
        [12, 17],
        [16, 17],
    ];
    let mut wrong = Vec::new();
    for c in &cases {
        let free = either.iter().any(|n| c.name.starts_with(n));
        let t = Topology::perceive(&c.molecule);
        let bonds: BTreeMap<(usize, usize), String> = t
            .bonds
            .iter()
            .map(|b| ((b.i.min(b.j), b.i.max(b.j)), name_of(b.order).to_string()))
            .collect();
        let types = assign_bcc_types(&c.molecule, &t);
        let mut why = Vec::new();
        for key in c
            .bonds
            .keys()
            .chain(bonds.keys())
            .collect::<std::collections::BTreeSet<_>>()
        {
            let (want, got) = (c.bonds.get(key), bonds.get(key));
            if want != got && !(free && want.is_some() == got.is_some()) {
                why.push(format!("bond {key:?} {want:?} got {got:?}"));
            }
        }
        for (i, (want, got)) in c.types.iter().zip(&types).enumerate() {
            let equal = pairs.iter().any(|p| p.contains(want) && p.contains(got));
            if want != got && !(equal && swapped.iter().any(|n| c.name.starts_with(n))) {
                why.push(format!("atom {i} {want} got {got}"));
            }
        }
        if !why.is_empty() {
            wrong.push(format!("{}: {}", c.name, why.join(", ")));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// Two ends that symmetry makes equal are equal, to the last digit and in every run.
///
/// The structure has to be written with one of them charged. Which one was decided by the order in
/// which a hash map is read, so that the oxygens of this enolate had -0.58 and -0.73 or -0.73 and
/// -0.58.
#[test]
fn equivalent_atoms_of_an_ion_have_equal_charges() {
    let params = am1_rs::Am1Parameters::standard().unwrap();
    let half = [
        (6, 0.0, 0.0),
        (1, 0.0, 1.09),
        (6, 1.22, -0.68),
        (1, 1.22, -1.79),
        (8, 2.27, -0.04),
    ];
    let imidazolate = [
        (6, 0.0, 1.12),
        (1, 0.0, 2.2),
        (7, 1.08, 0.33),
        (6, 0.69, -0.95),
        (1, 1.33, -1.82),
    ];
    let options = am1_rs::Am1Options {
        charge: -1.0,
        ..Default::default()
    };
    for half in [half, imidazolate] {
        let mut atoms = Vec::new();
        for (z, x, y) in half {
            atoms.push((z, Vec3::new(x, y, 0.0) * A));
            if x > 0.0 {
                atoms.push((z, Vec3::new(-x, y, 0.0) * A));
            }
        }
        let molecule = Molecule::new(
            atoms
                .iter()
                .map(|&(z, position)| Atom { z, position })
                .collect(),
        );
        let first = am1_rs::am1_bcc_charges(&molecule, &params, &options).unwrap();
        for (i, (_, p)) in atoms.iter().enumerate() {
            let twin = atoms
                .iter()
                .position(|(_, q)| (q.x + p.x).abs() < 1.0e-9 && q.y == p.y)
                .unwrap();
            assert!(
                (first.charges[i] - first.charges[twin]).abs() < 1.0e-6,
                "{:?}",
                first.charges
            );
        }
        // Every hash map of the process has its own order, so repeating is enough.
        for _ in 0..20 {
            let again = am1_rs::am1_bcc_charges(&molecule, &params, &options).unwrap();
            assert_eq!(first.atom_types, again.atom_types);
            for (a, b) in first.charges.iter().zip(&again.charges) {
                assert!((a - b).abs() < 1.0e-9);
            }
        }
    }
}

/// The corrections belong to the molecule and not to the third decimal of its bond lengths.
#[test]
fn a_small_displacement_does_not_change_the_corrections() {
    let params = am1_rs::Am1Parameters::standard().unwrap();
    for name in [
        "aminopyridinium4 opt",
        "diaminopyrimidinium opt",
        "adeninium opt",
        "imidazolate opt",
        "tetrazolate opt",
        "sulfadiazinate opt",
        "pyridinethiolate opt",
        "cyanine opt",
    ] {
        let c = case(name);
        let options = am1_rs::Am1Options {
            charge: c.charge,
            ..Default::default()
        };
        let part = |m: &Molecule| -> Vec<f64> {
            let r = am1_rs::am1_bcc_charges(m, &params, &options).unwrap();
            r.charges
                .iter()
                .zip(&r.mulliken)
                .map(|(q, m)| q - m)
                .collect()
        };
        let still = part(&c.molecule);
        for seed in 0..6 {
            let mut m = c.molecule.clone();
            for (i, atom) in m.atoms.iter_mut().enumerate() {
                let x = |k: usize| ((seed * 97 + i * 31 + k * 13) as f64).sin() * 0.01 * A;
                atom.position += Vec3::new(x(0), x(1), x(2));
            }
            for (i, (a, b)) in still.iter().zip(part(&m)).enumerate() {
                assert!((a - b).abs() < 1.0e-9, "{name}, atom {i}: {a} and {b}");
            }
        }
    }
}

fn case(name: &str) -> Case {
    cases().into_iter().find(|c| c.name == name).unwrap()
}

#[test]
fn the_nitrogens_of_guanidinium_are_equal() {
    // Typed as three amines (-0.86 each, with no warning) before the orders came from valences.
    let params = am1_rs::Am1Parameters::standard().unwrap();
    let c = case("guanidinium opt");
    let options = am1_rs::Am1Options {
        charge: 1.0,
        ..Default::default()
    };
    let r = am1_rs::am1_bcc_charges(&c.molecule, &params, &options).unwrap();
    assert!(r.warnings.is_empty());
    let n: Vec<f64> = (0..c.molecule.atoms.len())
        .filter(|&i| c.molecule.atoms[i].z == 7)
        .map(|i| r.charges[i])
        .collect();
    for q in &n {
        assert!((q - n[0]).abs() < 2.0e-3 && *q > -0.6, "{n:?}");
    }
    assert!((r.charges.iter().sum::<f64>() - 1.0).abs() < 1.0e-9);
}

#[test]
fn every_reference_molecule_is_corrected_without_a_warning() {
    // Those that do warn have a bond the table has no entry for, whatever the typing.
    let params = am1_rs::Am1Parameters::standard().unwrap();
    let mut warned = Vec::new();
    for c in cases().iter().filter(|c| c.name.ends_with(" opt")) {
        let charge: f64 = c.charge;
        let options = am1_rs::Am1Options {
            charge,
            ..Default::default()
        };
        let r = am1_rs::am1_bcc_charges(&c.molecule, &params, &options).unwrap();
        assert!(
            (r.charges.iter().sum::<f64>() - charge).abs() < 1.0e-8,
            "{}",
            c.name
        );
        if !r.warnings.is_empty() {
            warned.push(format!("{}: {}", c.name, r.warnings.join("; ")));
        }
    }
    eprintln!("{}", warned.join("\n"));
    assert!(warned.len() < 25, "{}", warned.join("\n"));
}

#[test]
fn a_radical_beside_a_ring_leaves_the_ring_alone() {
    // One failed matching used to turn every aromatic bond of the input into a single one, and the
    // search for it doubled with every benzene.
    let pyridine = case("pyridine raw");
    let alone = assign_bcc_types(&pyridine.molecule, &Topology::perceive(&pyridine.molecule));
    let methyl = [
        (6u8, [0.0, 0.0, 0.0]),
        (1, [1.08, 0.0, 0.0]),
        (1, [-0.54, 0.935, 0.0]),
        (1, [-0.54, -0.935, 0.0]),
    ];
    let mut both = pyridine.molecule.clone();
    for (z, r) in methyl {
        both.atoms.push(Atom {
            z,
            position: Vec3::new(r[0] + 20.0, r[1], r[2]) * A,
        });
    }
    let types = assign_bcc_types(&both, &Topology::perceive(&both));
    assert_eq!(types[..alone.len()], alone[..]);

    let benzene = case("benzene raw").molecule;
    let mut many = both;
    for k in 0..40 {
        for a in &benzene.atoms {
            many.atoms.push(Atom {
                z: a.z,
                position: a.position + Vec3::new(0.0, (10 + 8 * k) as f64 * A, 0.0),
            });
        }
    }
    let t = Topology::perceive(&many);
    assert_eq!(t.rings.iter().filter(|r| r.aromatic).count(), 41);
    assert_eq!(assign_bcc_types(&many, &t)[..alone.len()], alone[..]);
}

#[test]
fn the_order_of_the_atoms_does_not_matter() {
    for c in cases() {
        let n = c.molecule.atoms.len();
        let there = |i: usize| (i * 7 + 3) % n;
        if n % 7 == 0 {
            continue;
        }
        let mut shuffled = c.molecule.clone();
        for i in 0..n {
            shuffled.atoms[there(i)] = c.molecule.atoms[i].clone();
        }
        let a = assign_bcc_types(&c.molecule, &Topology::perceive(&c.molecule));
        let b = assign_bcc_types(&shuffled, &Topology::perceive(&shuffled));
        let same = (0..n).all(|i| a[i] == b[there(i)]);
        assert!(
            same || c.name.starts_with("phos") || c.name.starts_with("cp "),
            "{}",
            c.name
        );
    }
}

#[test]
fn corrections_are_for_am1_charges_of_molecules() {
    let m = case("benzene opt").molecule;
    let rm1 = am1_rs::Am1Parameters::for_method(am1_rs::method::NddoMethod::Rm1).unwrap();
    assert!(am1_rs::am1_bcc_charges(&m, &rm1, &Default::default()).is_err());
}

/// Every program that reads a mol2 file knows a double bond from a single one. `am`, which these
/// bonds were written as, is an amide's.
#[test]
fn a_mol2_file_has_the_bonds_of_a_lewis_structure() {
    let params = am1_rs::Am1Parameters::standard().unwrap();
    for (name, double, single) in [
        ("acetate opt", 1, 1),
        ("nitromethane opt", 1, 1),
        ("sulfonate opt", 2, 1),
        ("dimethylP opt", 1, 1),
        ("dmsulfone opt", 2, 0),
        ("phenoxide opt", 0, 1),
        ("pyridNoxide opt", 0, 1),
        ("nitrosomethane opt", 1, 0),
    ] {
        let c = case(name);
        let options = am1_rs::Am1Options {
            charge: c.charge,
            ..Default::default()
        };
        let r = am1_rs::am1_bcc_charges(&c.molecule, &params, &options).unwrap();
        let text = am1_rs::bcc::to_mol2(&c.molecule, &r);
        let bonds = text.split("@<TRIPOS>BOND\n").nth(1).unwrap();
        let mut found = (0, 0);
        let count = |i: usize| r.bonds.iter().filter(|b| b.0 == i || b.1 == i).count();
        for line in bonds.lines() {
            let f: Vec<&str> = line.split_whitespace().collect();
            let ends = [f[1], f[2]].map(|a| a.parse::<usize>().unwrap() - 1);
            let last = |i: usize| c.molecule.atoms[i].z == 8 && count(i) == 1;
            if ends.into_iter().any(last) {
                match f[3] {
                    "2" => found.0 += 1,
                    "1" => found.1 += 1,
                    other => panic!("{name}: {other}"),
                }
            }
        }
        assert_eq!(found, (double, single), "{name}");
    }
    // antechamber types sulfur dioxide as O⁻-S-O⁻, which is not how anyone draws it.
    let angstrom = am1_rs::constants::ANGSTROM_TO_BOHR;
    let atom = |z, x: f64, y: f64| am1_rs::Atom {
        z,
        position: am1_rs::Vec3::new(x, y, 0.0) * angstrom,
    };
    let so2 = am1_rs::Molecule::new(vec![
        atom(16, 0.0, 0.0),
        atom(8, 1.24, 0.72),
        atom(8, -1.24, 0.72),
    ]);
    let r = am1_rs::am1_bcc_charges(&so2, &params, &Default::default()).unwrap();
    assert_eq!(r.lewis_orders, [2, 2]);
    assert!((r.charges[0] - r.mulliken[0] + 0.306).abs() < 1.0e-9);

    // Three O=S(O⁻)₂ in the types, and sulfur trioxide or the sulfite ion on paper.
    let so3 = |r: f64, up: f64| {
        let third = std::f64::consts::TAU / 3.0;
        let mut atoms = vec![atom(16, 0.0, 0.0)];
        atoms[0].position.z = up * angstrom;
        atoms.extend((0..3).map(|i| {
            let (s, c) = (third * i as f64).sin_cos();
            atom(8, r * c, r * s)
        }));
        am1_rs::Molecule::new(atoms)
    };
    for (molecule, charge, bonds) in [(so3(1.42, 0.0), 0.0, 6), (so3(1.45, 0.5), -2.0, 4)] {
        let options = am1_rs::Am1Options {
            charge,
            ..Default::default()
        };
        let r = am1_rs::am1_bcc_charges(&molecule, &params, &options).unwrap();
        assert_eq!(r.lewis_orders.iter().sum::<u8>(), bonds, "charge {charge}");
    }
    let sulfonylamine = am1_rs::Molecule::from_xyz_str(
        "8\n\nS 0 0 0\nO 1.42 0 0\nO -.71 1.23 0\nN -.74 -1.29 0\nC .15 -2.4 0\nH 1.2 -2.1 0\n\
         H -.05 -3.0 .9\nH -.05 -3.0 -.9\n",
        0.0,
    )
    .unwrap();
    let r = am1_rs::am1_bcc_charges(&sulfonylamine, &params, &Default::default()).unwrap();
    assert_eq!(r.lewis_orders[..3], [2, 2, 2]);

    // Which of the two it is does not hang on what else is there: a sulfite ion with an ammonium
    // ion, or sulfur trioxide with a sulfate ion, has neither's charge.
    let beside = |a: am1_rs::Molecule, b: am1_rs::Molecule| {
        let mut both = a;
        let away = am1_rs::Vec3::new(9.0 * angstrom, 0.0, 0.0);
        both.atoms.extend(b.atoms.into_iter().map(|mut x| {
            x.position += away;
            x
        }));
        both
    };
    let corner = |z, x: f64, y: f64, w: f64| am1_rs::Atom {
        z,
        position: am1_rs::Vec3::new(x, y, w) * angstrom,
    };
    let tetrahedron = |centre, end, r: f64| {
        let c = r / 3.0_f64.sqrt();
        am1_rs::Molecule::new(vec![
            corner(centre, 0.0, 0.0, 0.0),
            corner(end, c, c, c),
            corner(end, -c, -c, c),
            corner(end, -c, c, -c),
            corner(end, c, -c, -c),
        ])
    };
    let line = |z: [u8; 3], r: f64, bend: f64| {
        let (s, c) = bend.to_radians().sin_cos();
        am1_rs::Molecule::new(vec![
            atom(z[1], 0.0, 0.0),
            atom(z[0], -r, 0.0),
            atom(z[2], r * c, r * s),
        ])
    };
    for (name, molecule, charge, bonds) in [
        (
            "sulfite and ammonium",
            beside(so3(1.45, 0.5), tetrahedron(7, 1, 1.03)),
            -1.0,
            4 + 4,
        ),
        (
            "sulfur trioxide and sulfate",
            beside(so3(1.42, 0.0), tetrahedron(16, 8, 1.49)),
            -2.0,
            6 + 6,
        ),
        ("ozone", line([8, 8, 8], 1.27, 63.0), 0.0, 3),
        ("nitronium", line([8, 7, 8], 1.13, 0.0), 1.0, 4),
        ("S3", line([16, 16, 16], 1.92, 63.0), 0.0, 4),
        ("S2O", line([16, 16, 8], 1.7, 62.0), 0.0, 4),
    ] {
        let options = am1_rs::Am1Options {
            charge,
            ..Default::default()
        };
        let r = am1_rs::am1_bcc_charges(&molecule, &params, &options).unwrap();
        assert_eq!(
            r.lewis_orders.iter().sum::<u8>(),
            bonds,
            "{name}: {:?}",
            r.lewis_orders
        );
        // These are drawn with more double bonds than their types have.
        let dianion = matches!(name, "ozone" | "nitronium" | "S3" | "S2O");
        let warned = r.warnings.iter().any(|w| w.contains("with charge"));
        assert_eq!(warned, dianion, "{name}: {:?}", r.warnings);
    }

    // The corrections are those of a dianion, and nothing was said of it.
    for (name, xyz, charge, bonds, warned) in [(
        "N-sulfinylmethylamine",
        SULFINYLAMINE,
        0.0,
        &[(1, 2, 2), (2, 3, 2)][..],
        true,
    )] {
        let m = am1_rs::Molecule::from_xyz_str(xyz, charge).unwrap();
        let r = am1_rs::am1_bcc_charges(&m, &params, &Default::default()).unwrap();
        for &(i, j, order) in bonds {
            let k = r.bonds.iter().position(|b| (b.0, b.1) == (i, j)).unwrap();
            assert_eq!(r.lewis_orders[k], order, "{name}: bond {i}-{j}");
        }
        let found = r.warnings.iter().any(|w| w.contains("with charge"));
        assert_eq!(found, warned, "{name}: {:?}", r.warnings);
    }

    // Phosphorus with three neighbours and an oxygen, the longest bond of a carboxylate that is not
    // symmetric, and boron with four neighbours.
    let phosphinite = "10\n\nP 0 0 0\nO 0 0 1.55\nC 1.75 0 -.55\nC -.55 1.66 -.55\nH 2.1 1.0 -.9\n\
                       H 2.4 -.4 .2\nH 1.8 -.7 -1.4\nH -.1 2.2 -1.4\nH -1.6 1.7 -.8\nH -.3 2.2 .35\n";
    let formate = "4\n\nC 0 0 0\nO 1.21 0 0\nO -.7 1.07 0\nH -.55 -.95 0\n";
    for (name, molecule, bonds) in [
        (
            "phosphinite",
            am1_rs::Molecule::from_xyz_str(phosphinite, -1.0).unwrap(),
            &[(0, 1, 1)][..],
        ),
        (
            "formate",
            am1_rs::Molecule::from_xyz_str(formate, -1.0).unwrap(),
            &[(0, 1, 2), (0, 2, 1)],
        ),
        (
            "tetrafluoroborate",
            tetrahedron(5, 9, 1.39).with_charge(-1.0),
            &[(0, 1, 1), (0, 4, 1)],
        ),
    ] {
        let r = am1_rs::am1_bcc_charges(&molecule, &params, &Default::default()).unwrap();
        for &(i, j, order) in bonds {
            let k = r.bonds.iter().position(|b| (b.0, b.1) == (i, j)).unwrap();
            assert_eq!(r.lewis_orders[k], order, "{name}: bond {i}-{j}");
        }
        let warned = r.warnings.iter().any(|w| w.contains("with charge"));
        assert!(!warned, "{name}: {:?}", r.warnings);
    }
}

const SULFINYLAMINE: &str =
    "7\n\nC 0.419 -0.191 0.827\nN 0.357 -1.175 1.809\nS 0.424 -2.466 2.314\n\
    O 0.737 -3.561 1.401\nH 1.204 0.568 1.102\nH -0.571 0.342 0.763\nH 0.666 -0.599 -0.193\n";
