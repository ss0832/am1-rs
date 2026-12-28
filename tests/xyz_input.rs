// SPDX-License-Identifier: GPL-3.0-or-later

//! Structure input: what is read is what was written, and what cannot be read is an error.
//!
//! Every case here produced a number in 0.2.3, or aborted the process: a crystal with a damaged
//! `Lattice=` ran as a molecule, a masses column was read as x coordinates, and an atom count
//! was an allocation request.

use am1_rs::lattice::Lattice;
use am1_rs::math::Vec3;
use am1_rs::system::symbol_to_z;
use am1_rs::Molecule;

fn read(text: &str) -> Result<Molecule, String> {
    Molecule::from_xyz_str(text, 0.0).map_err(|e| e.to_string())
}

#[test]
fn a_cell_that_cannot_be_read_is_an_error() {
    for comment in [
        "Lattice=\"5 0 0 0 5 0 0 0 5",
        "Lattice=\"5 0 0 0 5 0 0 0 nan\"",
        "Lattice=\"5 0 0 0 5 0 0 0 inf\"",
        "Lattice=\"5 0 0 0 5 0 0 0 5\" pbc=\"yes yes no\"",
        "Lattice=\"5 0 0 0 5 0 0 0 5\" pbc=\"T T",
        "Lattice=\"5 0 0 0 5 0 0 0 0\"",
        "Properties=species:S:1:pos:R",
        "Properties=species:S:1:forces:R:3",
    ] {
        assert!(
            read(&format!("1\n{comment}\nH 0 0 0\n")).is_err(),
            "accepted {comment}"
        );
    }
}

#[test]
fn the_spellings_other_programs_write_are_all_read() {
    for comment in [
        "Lattice=\"5 0 0 0 6 0 0 0 7\" pbc=\"T F T\"",
        "lattice = \"5 0 0 0 6 0 0 0 7\" PBC = \"T F T\"",
        "energy=-1.5 Lattice='5 0 0 0 6 0 0 0 7' pbc='1 0 1' note",
        "İstanbul Lattice=\"5,0,0,0,6,0,0,0,7\" pbc=[true,false,true]",
    ] {
        let m = read(&format!("1\n{comment}\nH 0 0 0\n")).unwrap();
        let cell = m.cell.unwrap_or_else(|| panic!("no cell from {comment}"));
        assert_eq!(cell.periodic, [true, false, true], "{comment}");
        assert!((cell.volume() - 210.0 / am1_rs::constants::AM1_A0.powi(3)).abs() < 1.0e-6);
    }
    // Text that only resembles a field is a comment.
    assert!(read("1\nSuperLattice=\"1 2\" E = mc2\nH 0 0 0\n")
        .unwrap()
        .cell
        .is_none());
}

#[test]
fn the_properties_field_decides_the_columns() {
    let m = read("1\nProperties=mass:R:1:species:S:1:forces:R:3:pos:R:3\n1.008 H 9 9 9 1 2 3\n");
    let p = m.unwrap().atoms[0].position * am1_rs::constants::AM1_A0;
    assert!((p - Vec3::new(1.0, 2.0, 3.0)).norm() < 1.0e-12);
}

#[test]
fn a_false_atom_count_neither_aborts_nor_drops_atoms() {
    for text in [
        "99999999999999999\n\nH 0 0 0\n",
        "18446744073709551615\n\nH 0 0 0\n",
        "2\n\nH 0 0 0\n",
        "1\n\nH 0 0 0\nH 0 0 .74\n",
        "-1\n\nH 0 0 0\n",
        "",
    ] {
        assert!(read(text).is_err(), "accepted {text:?}");
    }
    // A trajectory: the first frame.
    let frames = "1\na\nH 0 0 0\n1\nb\nH 0 0 1\n";
    assert_eq!(read(frames).unwrap().len(), 1);
    assert!(Molecule::more_xyz_frames(frames));
    for one in [
        "1\na\nH 0 0 0\n",
        "1\na\nH 0 0 0\n\n",
        "1\na\nH 0 0 0\nmade by hand\n",
        "",
    ] {
        assert!(!Molecule::more_xyz_frames(one), "{one:?}");
    }
}

#[test]
fn coordinates_and_symbols_have_to_make_sense() {
    for line in ["H nan 0 0", "H inf 0 0", "Xx 0 0 0", "H 0 0", "0 0 0 0"] {
        assert!(read(&format!("1\n\n{line}\n")).is_err(), "accepted {line}");
    }
    assert_eq!(symbol_to_z(""), None);
    assert_eq!(symbol_to_z("cL"), Some(17));
}

#[test]
fn a_byte_order_mark_and_an_odd_comment_do_not_matter() {
    assert_eq!(read("\u{feff}1\n\nH 0 0 0\n").unwrap().len(), 1);
    let path = std::env::temp_dir().join(format!("am1-rs-latin1-{}.xyz", std::process::id()));
    std::fs::write(&path, b"1\nM\xfcller\nH 0 0 0\n").unwrap();
    let m = Molecule::from_xyz_file(&path, 0.0);
    std::fs::remove_file(&path).unwrap();
    assert_eq!(m.unwrap().len(), 1);
}

#[test]
fn a_written_structure_reads_back_unchanged() {
    let cell = Lattice::from_vectors(
        Vec3::new(7.0, 0.1, 0.0),
        Vec3::new(2.0, 6.5, 0.0),
        Vec3::new(0.0, 0.0, 28.0),
        [true, true, false],
    )
    .unwrap();
    let m = read("2\n\nO 0.1 -20.25 3\nH 1 2 -3.0000001\n")
        .unwrap()
        .with_cell(cell);
    let text = m.to_xyz_string("step 3 E=-1.2 \"quoted\"\nLattice=oops");
    let back = read(&text).unwrap();
    assert_eq!(back.cell.unwrap().periodic, cell.periodic);
    for (a, b) in m.atoms.iter().zip(&back.atoms) {
        assert_eq!(a.z, b.z);
        assert!((a.position - b.position).norm() < 1.0e-9);
    }
    for (got, want) in back.cell.unwrap().cell.col.iter().zip(&cell.cell.col) {
        assert!((*got - *want).norm() < 1.0e-9);
    }
}

/// The ±1 stencil missed the nearest image in cells like these; `docs/theory.md` relies on it.
#[test]
fn the_minimum_image_is_minimal_in_any_cell() {
    let mut state = 7_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    for trial in 0..300 {
        let skew = 1.0 + (trial % 4) as f64 * 8.0;
        let mut v = || Vec3::new(next() * skew, next() * skew, next() * skew);
        let (a, b, c) = (
            v() + Vec3::new(4.0, 0.0, 0.0),
            v() + Vec3::new(0.0, 4.0, 0.0),
            v() + Vec3::new(0.0, 0.0, 4.0),
        );
        let periodic = [trial % 3 != 1, true, trial % 5 != 0];
        let Ok(cell) = Lattice::from_vectors(a, b, c, periodic) else {
            continue;
        };
        if (0..3).any(|i| cell.plane_height(i) < 0.5) {
            continue;
        }
        let d = v() * 9.0;
        let (m, offset) = cell.minimum_image_with_offset(d);
        assert!((d - cell.translation(offset) - m).norm() < 1.0e-9);
        // Against every translation that could possibly do better.
        for o in cell.image_offsets(d.norm() + m.norm()) {
            assert!((d - cell.translation(o)).norm() >= m.norm() - 1.0e-9);
        }
        // Idempotent, so that reducing twice is reducing once.
        assert!(cell.minimum_image_with_offset(m).1.is_origin());
    }
    let cell = Lattice::cubic(3.0).unwrap();
    assert_eq!(
        cell.wrap_frac(Vec3::new(-1.0e-17, 1.0, -0.25)).to_array(),
        [0.0, 0.0, 0.75]
    );
}

/// ASE writes `Atoms.info` into the comment line. A cation read back as the neutral molecule is a
/// different calculation.
#[test]
fn the_charge_in_a_file_can_be_read_and_is_written() {
    let read =
        |comment: &str| Molecule::xyz_charge_and_multiplicity(&format!("1\n{comment}\nH 0 0 0\n"));
    let ase = "Properties=species:S:1:pos:R:3 charge=1 multiplicity=2 pbc=\"F F F\"";
    assert_eq!(read(ase).unwrap(), (Some(1.0), Some(2)));
    assert_eq!(read("a comment").unwrap(), (None, None));
    assert_eq!(read("Charge=-1.0").unwrap(), (Some(-1.0), None));
    for bad in [
        "charge=one",
        "charge=nan",
        "multiplicity=0",
        "multiplicity=1.5",
    ] {
        assert!(read(bad).is_err(), "{bad}");
    }
    let mut m = Molecule::from_xyz_str("1\n\nH 0 0 0\n", 1.0).unwrap();
    let state =
        |m: &Molecule| Molecule::xyz_charge_and_multiplicity(&m.to_xyz_string("x")).unwrap();
    assert_eq!(state(&m), (Some(1.0), None));
    m.charge = 0.0;
    m.multiplicity = 2;
    assert_eq!(state(&m), (None, Some(2)));
}

#[test]
fn a_cell_lost_in_the_comment_line_is_an_error() {
    let read = |comment: &str| Molecule::from_xyz_str(&format!("1\n{comment}\nH 0 0 0\n"), 0.0);
    for lost in [
        "title=\"water box Lattice=\"8 0 0 0 8 0 0 0 8\"",
        "name='tis Lattice=\"8 0 0 0 8 0 0 0 8\"",
        "note=\"was Lattice = '8 0 0 0 8 0 0 0 8'\"",
        "pbc=\"T T T\"",
        "pbc=\"F F T\" step=3",
    ] {
        assert!(read(lost).is_err(), "{lost}");
    }
    for fine in [
        "pbc=\"F F F\"",
        "the lattice of 5'-AMP",
        "name='tis",
        "E=-1.2",
    ] {
        assert!(read(fine).unwrap().cell.is_none(), "{fine}");
    }
    let empty = Lattice::from_vectors(
        Vec3::new(4.0, 0.0, 0.0),
        Vec3::zero(),
        Vec3::new(0.0, 0.0, 9.0),
        [true, false, false],
    );
    let why = empty.unwrap_err().to_string();
    assert!(why.contains("cell vector b has no length"), "{why}");
}
