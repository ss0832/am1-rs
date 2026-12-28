// SPDX-License-Identifier: GPL-3.0-or-later

//! The command line, from its arguments to its exit status. `am1_rs_cli` and the `am1-rs` command
//! of the Python package are both this.

use am1_rs::{Am1Options, Am1Parameters, Molecule};
use std::path::{Path, PathBuf};

const WATER: &str = "3\nwater\nO 0 0 0\nH 0.9584 0 0\nH -0.24 0.9278 0\n";
const CHAIN: &str = "2\nLattice=\"60 0 0 0 60 0 0 0 3\" pbc=\"F F T\"\nH 0 0 0\nH 0 0 0.6766\n";

/// A directory of its own for each test, removed afterwards.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("am1-rs-cli-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("water.xyz"), WATER).unwrap();
        std::fs::write(dir.join("chain.xyz"), CHAIN).unwrap();
        Self(dir)
    }

    /// Run a command line in which `@name` is a file of this directory.
    fn run(&self, line: &str) -> (i32, String, String) {
        let args: Vec<String> = line
            .split_whitespace()
            .map(|a| match a.strip_prefix('@') {
                Some(name) => self.0.join(name).to_str().unwrap().to_string(),
                None => a.to_string(),
            })
            .collect();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let status = am1_rs::cli::run("am1-rs", &args, &mut out, &mut err);
        let text = |v| String::from_utf8(v).unwrap();
        let (out, err) = (text(out), text(err));
        assert!(out.is_ascii() && err.is_ascii(), "{line}");
        (status, out, err)
    }

    fn ok(&self, line: &str) -> String {
        let (status, out, err) = self.run(line);
        assert_eq!((status, err.as_str()), (0, ""), "{line}");
        out
    }

    /// The error of a command line that has to fail, without having printed a result.
    fn refused(&self, line: &str) -> String {
        let (status, out, err) = self.run(line);
        assert_eq!((status, out.as_str()), (1, ""), "{line}");
        assert!(err.starts_with("error: "), "{line}: {err}");
        err
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The first number after `label` on its line.
fn value(out: &str, label: &str) -> f64 {
    let line = out
        .lines()
        .find(|l| l.contains(label))
        .unwrap_or_else(|| panic!("{label}\n{out}"));
    let rest = &line[line.find(label).unwrap() + label.len()..];
    rest.split_whitespace()
        .find_map(|w| w.parse().ok())
        .unwrap_or_else(|| panic!("{line}"))
}

fn atoms_of(path: &Path) -> Molecule {
    Molecule::from_xyz_file(path, 0.0).unwrap()
}

#[test]
fn the_numbers_are_the_library_s() {
    let dir = Dir::new("numbers");
    let params = Am1Parameters::standard().unwrap();
    let r = am1_rs::run_am1(
        &atoms_of(&dir.path("water.xyz")),
        &params,
        &Am1Options::default(),
    );
    let r = r.unwrap();
    let out = dir.ok("energy @water.xyz");
    let hartree = am1_rs::constants::EV_TO_HARTREE;
    assert!((value(&out, "total energy      :") - r.total_ev * hartree).abs() < 1e-8);
    // MOPAC 23.2.6: -59.22603 kcal/mol.
    assert!(out.contains("(-59.226033 kcal/mol)"), "{out}");
    // The option reaches the calculation, and in the unit it is given in.
    let field = dir.ok("energy @water.xyz --field 0.005 0.002 0");
    let options = Am1Options {
        electric_field: Some(am1_rs::Vec3::new(0.005, 0.002, 0.0) * (1.0 / hartree)),
        ..Am1Options::default()
    };
    let with = am1_rs::run_am1(&atoms_of(&dir.path("water.xyz")), &params, &options).unwrap();
    assert!((value(&field, "total energy      :") - with.total_ev * hartree).abs() < 1e-8);
    assert_ne!(field, out);
}

#[test]
fn an_option_that_would_do_nothing_is_refused() {
    let dir = Dir::new("unused");
    for (line, says) in [
        ("energy @water.xyz --kpts 2 2 2", "--kpts"),
        ("energy @water.xyz --smearing 0.1", "--smearing"),
        ("energy @water.xyz --relax-cell", "--relax-cell"),
        ("energy @water.xyz --opt-output x", "optimize"),
        ("energy @water.xyz --exchange-cutoff 5", "--exchange-cutoff"),
        (
            "energy @water.xyz --dc --exchange-cutoff 5",
            "periodic cell",
        ),
        ("frequencies @water.xyz --dc", "--dc"),
        ("phonons @chain.xyz --kpts 1 1 4", "--kpts"),
        ("phonons @chain.xyz --qpath-points 5", "--qpath"),
        (
            "phonons @chain.xyz --qpath 0 0 0 0 0 0.5 --qpoints 0 0 0",
            "not both",
        ),
        ("optimize @chain.xyz --pressure 0.1", "--relax-cell"),
        (
            "charges @water.xyz --mulliken --mol2-output x",
            "--mulliken",
        ),
        ("charges @water.xyz --method rm1", "AM1-BCC"),
        ("charges @water.xyz --field 0 0 0.01", "--field"),
        ("energy @chain.xyz --mulliken", "charges"),
        ("energy @water.xyz --pbc x", "no cell"),
        (
            "molden @water.xyz --molden-basis sto --molden-primitives 3",
            "--molden-primitives",
        ),
        ("energy @water.xyz --rhf --uhf", "--rhf and --uhf"),
        (
            "energy @water.xyz --uhf --reference rhf",
            "--reference and --uhf",
        ),
    ] {
        let err = dir.refused(line);
        assert!(err.contains(says), "{line}: {err}");
    }
}

#[test]
fn what_a_structure_cannot_do_is_refused() {
    let dir = Dir::new("structures");
    for mode in ["charges", "orbitals", "ir", "molden"] {
        let err = dir.refused(&format!("{mode} @chain.xyz"));
        assert!(err.contains("molecular only"), "{err}");
        // The way out it names.
        dir.ok(&format!("{mode} @chain.xyz --no-pbc"));
    }
    assert!(dir
        .refused("phonons @water.xyz")
        .contains("need a periodic cell"));
    for line in [
        "energy @chain.xyz --rhf --multiplicity 3",
        "energy @water.xyz --rhf --multiplicity 3",
        "energy @water.xyz --multiplicity 2",
        "energy @nothing.xyz",
        "energy",
        "",
        "walk @water.xyz",
        "energy --rhf",
    ] {
        dir.refused(line);
    }
}

#[test]
fn an_scf_that_does_not_converge_is_an_error_everywhere() {
    let dir = Dir::new("unconverged");
    for line in [
        "energy @water.xyz",
        "gradient @water.xyz",
        "energy @chain.xyz",
        "gradient @chain.xyz",
        "energy @water.xyz --dc",
        "gradient @water.xyz --dc",
    ] {
        let err = dir.refused(&format!("{line} --max-scf 1"));
        assert!(err.contains("not converge"), "{line}: {err}");
    }
}

#[test]
fn an_unfinished_optimization_has_a_status_of_its_own() {
    let dir = Dir::new("optimize");
    for (structure, extra) in [
        ("water", ""),
        ("water", " --dc"),
        ("chain", " --kpts 1 1 4"),
    ] {
        let line = format!("optimize @{structure}.xyz --opt-output @out.xyz{extra}");
        let (status, out, err) = dir.run(&format!("{line} --max-steps 1"));
        assert_eq!(status, 2, "{line}: {err}");
        assert!(
            out.contains("did NOT converge") && err.starts_with("warning: "),
            "{out}{err}"
        );
        // The geometry it got to is written all the same.
        let half_way = atoms_of(&dir.path("out.xyz"));

        assert!(dir.ok(&line).starts_with("optimization converged in"));
        let relaxed = atoms_of(&dir.path("out.xyz"));
        assert_ne!(relaxed.atoms[1].position, half_way.atoms[1].position);
        // With its cell, or it could not be read back as what it is.
        let start = atoms_of(&dir.path(&format!("{structure}.xyz")));
        assert_eq!(
            relaxed.cell.map(|c| (c.cell, c.periodic)),
            start.cell.map(|c| (c.cell, c.periodic))
        );
        let again = dir.ok(&line.replace(&format!("@{structure}.xyz"), "@out.xyz"));
        assert!(value(&again, "optimization converged in") <= 1.0, "{again}");
    }
}

#[test]
fn an_output_that_cannot_be_written_is_found_out_first() {
    let dir = Dir::new("outputs");
    for line in [
        "optimize @water.xyz --opt-output @no/such/dir.xyz",
        "molden @water.xyz --molden-output @no/such/dir.molden",
        "charges @water.xyz --mol2-output @no/such/dir.mol2",
    ] {
        assert!(dir.refused(line).contains("cannot write"), "{line}");
    }
    // Trying it does not leave an empty file behind, nor touch one that is there.
    std::fs::write(dir.path("kept"), "kept").unwrap();
    dir.refused("optimize @water.xyz --opt-output @new --max-scf 1");
    dir.refused("optimize @water.xyz --opt-output @kept --max-scf 1");
    assert!(!dir.path("new").exists());
    assert_eq!(std::fs::read_to_string(dir.path("kept")).unwrap(), "kept");
}

/// Writes that fail as `kind` says.
struct Broken(std::io::ErrorKind);

impl std::io::Write for Broken {
    fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
        Err(self.0.into())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Err(self.0.into())
    }
}

#[test]
fn a_reader_that_left_is_not_an_error_and_a_full_disk_is() {
    let dir = Dir::new("broken");
    let args = [
        "energy".to_string(),
        dir.path("water.xyz").to_str().unwrap().to_string(),
    ];
    let mut err = Vec::new();
    let mut closed = Broken(std::io::ErrorKind::BrokenPipe);
    assert_eq!(am1_rs::cli::run("am1-rs", &args, &mut closed, &mut err), 0);
    assert!(err.is_empty());
    let mut full = Broken(std::io::ErrorKind::StorageFull);
    assert_eq!(am1_rs::cli::run("am1-rs", &args, &mut full, &mut err), 1);
    assert!(String::from_utf8(err)
        .unwrap()
        .contains("cannot write the output"));
}

#[test]
fn the_cell_can_be_given_and_dropped() {
    let dir = Dir::new("cells");
    // The same chain as the file's, from the command line.
    let file = dir.ok("energy @chain.xyz --kpts 1 1 4");
    let flags = dir.ok("energy @chain.xyz --cell 60 60 3 --pbc z --kpts 1 1 4");
    assert_eq!(file, flags);
    let flags = dir.ok("energy @chain.xyz --cell 60 60 3 --no-pbc --pbc-z --kpts 1 1 4");
    assert_eq!(file, flags);
    let molecule = dir.ok("energy @chain.xyz --no-pbc");
    assert!(molecule.contains("dipole") && !file.contains("dipole"));
    assert!(dir
        .refused("energy @chain.xyz --cell 60 60")
        .contains("--cell"));
}

#[test]
fn frequencies_of_a_cell_are_those_of_its_k_mesh() {
    let dir = Dir::new("frequencies");
    let numbers = |out: &str| -> Vec<f64> {
        out.lines()
            .filter_map(|l| {
                let mut w = l.split_whitespace();
                w.next()?.parse::<usize>().ok()?;
                w.next()?.parse().ok()
            })
            .collect()
    };
    let one = numbers(&dir.ok("frequencies @chain.xyz"));
    let four = numbers(&dir.ok("frequencies @chain.xyz --kpts 1 1 4"));
    assert_eq!((one.len(), four.len()), (6, 6));
    assert!((one[5] - four[5]).abs() > 1.0, "{one:?} {four:?}");
    // Γ of a 4-fold supercell samples the same four points.
    let out = dir.ok("phonons @chain.xyz --supercell 1 1 4 --qpoints 0 0 0");
    let line = out.lines().find(|l| l.contains("q =")).unwrap();
    let phonons: Vec<f64> = line[line.find(')').unwrap() + 1..]
        .split_whitespace()
        .map(|w| w.parse().unwrap())
        .collect();
    for (a, b) in four.iter().zip(&phonons) {
        assert!((a - b).abs() < 2.0, "{four:?} {phonons:?}");
    }
}

#[test]
fn the_wavefunction_goes_where_it_is_told() {
    let dir = Dir::new("molden");
    let text = dir.ok("molden @water.xyz");
    dir.ok("molden @water.xyz --molden-output @w.molden");
    assert_eq!(std::fs::read_to_string(dir.path("w.molden")).unwrap(), text);
    let sections = |t: &str| {
        t.lines()
            .filter(|l| l.starts_with('['))
            .map(String::from)
            .collect()
    };
    let (gto, sto): (Vec<String>, Vec<String>) = (
        sections(&text),
        sections(&dir.ok("molden @water.xyz --molden-basis sto")),
    );
    assert!(
        gto.contains(&"[GTO]".into()) && !gto.contains(&"[STO]".into()),
        "{gto:?}"
    );
    assert!(
        sto.contains(&"[STO]".into()) && !sto.contains(&"[GTO]".into()),
        "{sto:?}"
    );
}

#[test]
fn an_open_shell_orbital_holds_one_electron() {
    let dir = Dir::new("orbitals");
    let out = dir.ok("orbitals @water.xyz --charge 1 --multiplicity 2");
    assert!(out.contains("beta channel, 3 occupied"), "{out}");
    assert!(!out.contains("2.0"), "{out}");
    assert!(dir.ok("orbitals @water.xyz").contains("2.0"));
}

/// The forces under smearing are the derivative of `E - TS`, so that has to be in the report too.
#[test]
fn smearing_prints_the_energy_its_forces_belong_to() {
    let dir = Dir::new("smearing");
    let line = "energy @chain.xyz --kpts 4 1 1 --smearing";
    let cold = dir.ok(&format!("{line} 0.001"));
    assert!(!cold.contains("free energy"), "{cold}");
    let hot = dir.ok(&format!("{line} 2.0"));
    let (total, free, ts) = (
        value(&hot, "total energy      :"),
        value(&hot, "free energy E - TS:"),
        value(&hot, "T S             :"),
    );
    assert!(ts > 0.0 && (total - free - ts).abs() < 2.0e-8, "{hot}");
}

/// A trajectory is not refused, but nor is it a single structure.
#[test]
fn more_than_one_structure_in_the_file_is_pointed_out() {
    let dir = Dir::new("frames");
    let alone = dir.ok("energy @water.xyz");
    let moved = WATER.replace("0.9", "0.95");
    std::fs::write(
        dir.path("two.xyz"),
        format!("{}\n{moved}", WATER.trim_end()),
    )
    .unwrap();
    let (status, out, err) = dir.run("energy @two.xyz");
    assert_eq!((status, out), (0, alone));
    assert!(err.starts_with("warning: ") && err.contains("more than one structure"));
}

#[test]
fn the_charge_of_the_file_is_used_unless_another_is_given() {
    let dir = Dir::new("charge");
    let ion = WATER.replace("water", "charge=1 multiplicity=2 pbc=\"F F F\"");
    std::fs::write(dir.path("ion.xyz"), ion).unwrap();
    let (status, out, err) = dir.run("energy @ion.xyz");
    assert_eq!(status, 0);
    assert!(
        err.contains("charge +1") && err.contains("multiplicity 2"),
        "{err}"
    );
    let asked = dir.ok("energy @water.xyz --charge 1 --multiplicity 2");
    let label = "total energy";
    assert_eq!(value(&out, label), value(&asked, label));
    let neutral = dir.ok("energy @ion.xyz --charge 0 --multiplicity 1");
    assert_eq!(
        value(&neutral, label),
        value(&dir.ok("energy @water.xyz"), label)
    );
    // And comes back out with the relaxed structure.
    let (status, _, _) = dir.run("optimize @ion.xyz --opt-output @out.xyz");
    assert_eq!(status, 0);
    let text = std::fs::read_to_string(dir.path("out.xyz")).unwrap();
    let state = Molecule::xyz_charge_and_multiplicity(&text).unwrap();
    assert_eq!(state, (Some(1.0), Some(2)));
}

#[test]
fn axes_that_are_named_are_used_and_none_takes_them_back() {
    let dir = Dir::new("axes");
    for empty in [",", "+"] {
        assert!(dir
            .refused(&format!("energy @water.xyz --cell 8 --pbc {empty}"))
            .contains("no axis"));
    }
    let molecule = dir.ok("energy @water.xyz");
    let none = dir.ok("energy @water.xyz --cell 8 --pbc x --pbc none");
    assert_eq!(molecule, none);
}

#[test]
fn a_charged_cell_is_pointed_out_in_every_mode() {
    let dir = Dir::new("charged");
    let cell = "@water.xyz --cell 6 6 20 --pbc xy --charge 1 --multiplicity 2";
    for line in ["energy", "energy --dc", "gradient --dc"] {
        let (mode, dc) = line.split_once(' ').unwrap_or((line, ""));
        let (status, _, err) = dir.run(&format!("{mode} {cell} {dc}"));
        assert_eq!(status, 0, "{line}: {err}");
        assert!(err.contains("net charge of +1"), "{line}: {err}");
    }
}

#[test]
fn a_file_that_is_not_utf8_is_read_like_any_other() {
    let dir = Dir::new("latin1");
    let frame = [b"3\ncaf\xe9\n".as_slice(), &WATER.as_bytes()[8..]].concat();
    std::fs::write(dir.path("two.xyz"), [frame.clone(), frame].concat()).unwrap();
    let (status, _, err) = dir.run("energy @two.xyz");
    assert_eq!(status, 0);
    assert!(err.contains("more than one structure"), "{err}");
}

#[cfg(unix)]
#[test]
fn a_link_to_a_file_that_is_not_there_yet_is_written_through() {
    let dir = Dir::new("link");
    let (link, target) = (dir.path("link.mol2"), dir.path("target.mol2"));
    std::os::unix::fs::symlink(&target, &link).unwrap();
    dir.ok("charges @water.xyz --mol2-output @link.mol2");
    assert!(std::fs::symlink_metadata(&link).unwrap().is_symlink());
    assert!(std::fs::read_to_string(&target)
        .unwrap()
        .contains("@<TRIPOS>"));
}

/// Angstrom and Hartree on the command line, Bohr and electronvolts in the library.
#[test]
fn every_option_arrives_in_the_unit_it_is_given_in() {
    use am1_rs::divide_conquer::{run_divide_conquer, DcOptions};
    use am1_rs::pbc::optimizer::{optimize_periodic, PbcOptOptions};
    use am1_rs::pbc::{run_pbc_scf, KMesh, PbcOptions};
    let dir = Dir::new("units");
    let params = Am1Parameters::standard().unwrap();
    let (hartree, a) = (
        am1_rs::constants::EV_TO_HARTREE,
        am1_rs::constants::ANGSTROM_TO_BOHR,
    );
    let total = |out: &str| value(out, "total energy      :");
    let polar = "3\nLattice=\"3.2 0 0 0 30 0 0 0 30\" pbc=\"T F F\"\nO 0 0 0\nH 0.9584 0 0\nH -0.24 0.9278 0\n";
    std::fs::write(dir.path("polar.xyz"), polar).unwrap();
    let chain = atoms_of(&dir.path("polar.xyz"));
    let at = |realspace: f64, exchange: Option<f64>| PbcOptions {
        kmesh: KMesh::MonkhorstPack([6, 1, 1]),
        realspace_cutoff: realspace,
        exchange_cutoff: exchange.or(PbcOptions::default().exchange_cutoff),
        ..PbcOptions::default()
    };
    let default = PbcOptions::default().realspace_cutoff;
    let line = "energy @polar.xyz --kpts 6 1 1";
    for (option, options) in [
        ("--exchange-cutoff 5", at(default, Some(5.0 * a))),
        ("--realspace-cutoff 37", at(37.0 * a, None)),
    ] {
        let out = total(&dir.ok(&format!("{line} {option}")));
        let scf = run_pbc_scf(&chain, &params, &options).unwrap();
        assert!((out - scf.total_ev * hartree).abs() < 1.0e-8, "{option}");
        assert!((out - total(&dir.ok(line))).abs() > 1.0e-8, "{option}");
    }
    // Hartree per Bohr for a chain.
    let relax = "optimize @chain.xyz --kpts 1 1 4 --relax-cell";
    let pressed = dir.ok(&format!("{relax} --pressure 0.002"));
    let options = PbcOptions {
        kmesh: KMesh::MonkhorstPack([1, 1, 4]),
        ..PbcOptions::default()
    };
    let opt = PbcOptOptions {
        relax_cell: true,
        pressure: 0.002 / hartree,
        ..PbcOptOptions::default()
    };
    let h2 = atoms_of(&dir.path("chain.xyz"));
    let r = optimize_periodic(&h2, &params, &options, &opt).unwrap();
    assert!((total(&pressed) - r.scf.total_ev * hartree).abs() < 1.0e-7);
    assert!((total(&pressed) - total(&dir.ok(relax))).abs() > 1.0e-6);
    // Two waters and a buffer that takes in a part of the other one.
    let mut two = String::from("6\n\n");
    for x in [0.0, 2.9] {
        two += &format!("O {x} 0 0\nH {} 0 0\nH {} 0.9278 0\n", x + 0.9584, x - 0.24);
    }
    std::fs::write(dir.path("two.xyz"), two).unwrap();
    let dc = DcOptions {
        core_size: 3,
        buffer_radius: 2.5 * a,
        ..DcOptions::default()
    };
    let two = atoms_of(&dir.path("two.xyz"));
    let r = run_divide_conquer(&two, &params, &Am1Options::default(), &dc).unwrap();
    let out = total(&dir.ok("energy @two.xyz --dc-core 3 --dc-buffer 2.5"));
    assert!((out - r.total_ev * hartree).abs() < 1.0e-8);
    assert!((out - total(&dir.ok("energy @two.xyz --dc-core 3"))).abs() > 1.0e-8);
}

#[test]
fn the_largest_force_is_one_of_those_printed() {
    let dir = Dir::new("force");
    let out = dir.ok("gradient @water.xyz");
    let forces = out.split("forces (Hartree/Bohr):").nth(1).unwrap();
    let mut largest = 0.0_f64;
    for line in forces.lines().filter(|l| !l.contains("max")) {
        for x in line
            .split_whitespace()
            .filter_map(|w| w.parse::<f64>().ok())
        {
            if x.fract() != 0.0 {
                largest = largest.max(x.abs());
            }
        }
    }
    let said = value(&out, "max |grad| =");
    assert!(largest > 0.0 && (said - largest).abs() < 1.0e-6, "{out}");
}

/// The command line can stand in for a field of the file that is wrong or missing, and says which fields
/// it leaves aside.
#[test]
fn the_command_line_goes_before_the_file() {
    let dir = Dir::new("before");
    let write = |name: &str, comment: &str| {
        std::fs::write(dir.path(name), WATER.replace("water", comment)).unwrap();
    };
    write("lost.xyz", "pbc=\"T T T\"");
    let whole = dir.ok("energy @water.xyz --cell 8");
    assert!(dir.refused("energy @lost.xyz").contains("no Lattice="));
    assert_eq!(dir.ok("energy @lost.xyz --cell 8"), whole);
    assert_eq!(
        dir.ok("energy @lost.xyz --no-pbc"),
        dir.ok("energy @water.xyz")
    );

    write("odd.xyz", "charge=none");
    assert!(dir.refused("energy @odd.xyz").contains("charge="));
    assert_eq!(
        dir.ok("energy @odd.xyz --charge 0"),
        dir.ok("energy @water.xyz")
    );

    write("info.xyz", "method=rm1 reference=uhf field=\"0 0 0.5\"");
    let (status, out, err) = dir.run("energy @info.xyz");
    assert_eq!(
        (status, out.as_str()),
        (0, dir.ok("energy @water.xyz").as_str())
    );
    for key in ["method=", "reference=", "field="] {
        assert!(err.contains(key), "{err}");
    }
    let (_, _, err) = dir.run("energy @info.xyz --method am1 --rhf");
    assert!(err.contains("field=") && !err.contains("method=") && !err.contains("reference="));
}
