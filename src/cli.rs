// SPDX-License-Identifier: GPL-3.0-or-later

//! The command line, once.
//!
//! `am1_rs_cli` (the binary cargo builds) and `am1-rs` (what `pip install` puts on the path) are
//! both [`run`]: the binary hands it the process's arguments and streams, the Python entry point
//! hands it `sys.argv` through the extension module. There used to be two hand-written front ends
//! kept in step by a test, and they differed in what they silently ignored.
//!
//! Output is in atomic units (Hartree, Bohr) throughout, forces included; heats of formation are
//! also given in kcal/mol. Everything printed is ASCII, because a console in a `cp932` or `C`
//! locale cannot show anything else.
//!
//! # Exit status
//!
//! | status | meaning |
//! |---|---|
//! | 0 | the calculation finished |
//! | 1 | it did not run, or an SCF did not converge; the reason is on standard error |
//! | 2 | a geometry optimization stopped before it converged; its last geometry is written |
//!
//! # Options that do nothing are refused
//!
//! `OPTIONS` says for every option which modes and which kinds of structure it applies to. One
//! that would have no effect on the run asked for is an error, because the output gives no other
//! sign of it: `--kpts` on `phonons` used to print the Γ frequencies.

use crate::bcc::{am1_bcc_charges, to_mol2};
use crate::constants::{
    ANGSTROM_TO_BOHR, AU_DIPOLE_TO_DEBYE, BOHR_TO_ANGSTROM, EV_TO_HARTREE, HARTREE_TO_EV,
    KCAL_TO_EV,
};
use crate::divide_conquer::{
    divide_conquer_gradient, optimize_divide_conquer, run_divide_conquer, DcOptions, DcResult,
};
use crate::error::Am1Error;
use crate::fermi::Filling;
use crate::gradient::closed_form_gradient;
use crate::gto::{DEFAULT_NGAUSS, MAX_NGAUSS};
use crate::lattice::Lattice;
use crate::math::Vec3;
use crate::method::NddoMethod;
use crate::molden::{MoldenBasis, MoldenOptions};
use crate::optimizer::{optimize, OptOptions, Termination};
use crate::params::Am1Parameters;
use crate::pbc::optimizer::{optimize_periodic, PbcOptOptions};
use crate::pbc::phonon::ForceConstants;
use crate::pbc::{pbc_energy_and_gradient, run_pbc_scf, KMesh, KPoint, PbcOptions, PbcResult};
use crate::scf::{run_am1, Am1Options, ScfReference};
use crate::system::{z_to_symbol, Molecule};
use std::io::Write;

/// Why a run ended early.
enum Failure {
    /// Said on standard error, with status 1.
    Message(String),
    /// Writing the output failed. A closed pipe (`am1-rs ... | head`) is not worth a word.
    Output(std::io::Error),
}

impl From<Am1Error> for Failure {
    fn from(e: Am1Error) -> Self {
        Self::Message(e.to_string())
    }
}

impl From<std::io::Error> for Failure {
    fn from(e: std::io::Error) -> Self {
        Self::Output(e)
    }
}

impl From<String> for Failure {
    fn from(e: String) -> Self {
        Self::Message(e)
    }
}

type Outcome<T> = std::result::Result<T, Failure>;

/// Run the command line `args` (without the program's name) and return the exit status.
pub fn run(program: &str, args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let done = execute(program, args, out, err).and_then(|status| {
        out.flush()?;
        Ok(status)
    });
    let message = match done {
        Ok(status) => return status,
        Err(Failure::Output(e)) if e.kind() == std::io::ErrorKind::BrokenPipe => return 0,
        Err(Failure::Output(e)) => format!("cannot write the output: {e}"),
        Err(Failure::Message(m)) => m,
    };
    // What was printed before the failure comes first. Neither stream may be there to write to.
    let _ = out.flush();
    let _ = writeln!(err, "error: {message}");
    1
}

/// What a calculation runs on, as far as options are concerned.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Molecule,
    Cell,
    /// Divide-and-conquer, with a cell or without.
    Divided,
}

const MODES: [(&str, &str); 9] = [
    (
        "energy",
        "single point: heat of formation, charges, dipole, HOMO/LUMO",
    ),
    (
        "gradient",
        "energy + forces (Hartree/Bohr), and stress under a cell",
    ),
    (
        "optimize",
        "L-BFGS geometry optimization (periodic when a cell is given)",
    ),
    (
        "frequencies",
        "harmonic vibrational frequencies (cm^-1); phonons at q=0 under a cell",
    ),
    (
        "phonons",
        "phonon frequencies from a supercell (needs a cell)",
    ),
    (
        "charges",
        "AM1-BCC partial charges for AMBER (--mulliken for raw charges)",
    ),
    (
        "orbitals",
        "orbital energies, occupations and optionally MO coefficients",
    ),
    (
        "ir",
        "infrared spectrum: atomic polar tensor and km/mol intensities",
    ),
    (
        "molden",
        "wavefunction in Molden format (stdout, or --molden-output)",
    ),
];

/// One option: its name, what follows it, and where it means something.
struct Opt {
    flag: &'static str,
    values: &'static str,
    /// Modes it applies to; empty for all.
    modes: &'static [&'static str],
    kinds: &'static [Kind],
    help: &'static str,
}

const ANY: &[Kind] = &[Kind::Molecule, Kind::Cell, Kind::Divided];
const CELL: &[Kind] = &[Kind::Cell];
const MOLECULE: &[Kind] = &[Kind::Molecule];
const DIVIDED: &[Kind] = &[Kind::Divided];
const POINT: &[&str] = &["energy", "gradient", "optimize"];

macro_rules! options {
    ($($flag:literal $values:literal $modes:expr, $kinds:expr, $help:literal;)*) => {
        &[$(Opt { flag: $flag, values: $values, modes: $modes, kinds: $kinds, help: $help }),*]
    };
}

/// Every option there is. `kinds` empty: decided elsewhere, never refused by the table.
const OPTIONS: &[Opt] = options! {
    "--method" "M" &[], ANY, "NDDO parameterization: am1|rm1 (default am1)";
    "--charge" "Q" &[], ANY, "total charge, per cell if there is one (default: charge= of the file, else 0)";
    "--multiplicity" "M" &[], ANY, "spin multiplicity 2S+1 (default: multiplicity= of the file, else 1; above 1 is unrestricted)";
    "--reference" "REF" &[], ANY, "SCF reference: auto|rhf|uhf (default auto)";
    "--rhf" "" &[], ANY, "the same as --reference rhf";
    "--uhf" "" &[], ANY, "the same as --reference uhf";
    "--field" "FX FY FZ" &[], ANY, "uniform electric field, atomic units (Hartree per e*Bohr)";
    "--max-scf" "N" &[], ANY, "SCF iteration limit";
    "--opt-output" "FILE" &["optimize"], ANY, "write the geometry (extended XYZ, with the cell)";
    "--max-steps" "N" &["optimize"], ANY, "limit on the optimization steps (default 200)";
    "--mol2-output" "FILE" &["charges"], MOLECULE, "write the AM1-BCC charges as a mol2 file";
    "--mulliken" "" &["charges"], MOLECULE, "raw Mulliken charges instead of AM1-BCC";
    "--molden-output" "FILE" &["molden"], MOLECULE, "write to a file instead of standard output";
    "--molden-basis" "B" &["molden"], MOLECULE, "basis section: gto|sto (default gto)";
    "--molden-primitives" "N" &["molden"], MOLECULE, "Gaussians per shell for gto (default 6, max 10)";
    "--molden-orthogonal" "" &["molden"], MOLECULE, "raw NDDO coefficients instead of S^-1/2 C";
    "--orbital-coefficients" "" &["orbitals"], MOLECULE, "also print the MO coefficient matrix";
    "--cell" "..." &[], &[], "1, 3, 6 or 9 numbers: a | a b c | a b c alpha beta gamma | ax ay az bx by bz cx cy cz (Angstrom, degrees)";
    "--pbc" "AXES" &[], &[], "periodic axes: x, y, z, xy, xyz, none (combinations allowed)";
    "--pbc-x" "" &[], &[], "make x periodic; --pbc-x, --pbc-y and --pbc-z add up";
    "--pbc-y" "" &[], &[], "make y periodic";
    "--pbc-z" "" &[], &[], "make z periodic";
    "--no-pbc" "" &[], &[], "drop the cell and run what is in it as a molecule";
    "--kpts" "NX NY NZ" &["energy", "gradient", "optimize", "frequencies"], CELL, "Monkhorst-Pack k-mesh (default 1 1 1)";
    "--smearing" "EV" POINT, &[Kind::Cell, Kind::Divided], "Fermi-Dirac electronic temperature (default 0; 0.05 with --dc)";
    "--realspace-cutoff" "R" &[], &[Kind::Cell, Kind::Divided], "reach of the lattice sums, Angstrom (default 21.17)";
    "--exchange-cutoff" "R" &[], &[Kind::Cell, Kind::Divided], "reach of the exchange, Angstrom (default 10.58, less for a small cell)";
    "--supercell" "NX NY NZ" &["phonons"], CELL, "supercell for the force constants (default 2 along each periodic axis)";
    "--qpoints" "QX QY QZ .." &["phonons"], CELL, "q points, fractional, three numbers each";
    "--qpath" "QX QY QZ .." &["phonons"], CELL, "corners of a straight-line q path, fractional";
    "--qpath-points" "N" &["phonons"], CELL, "points per segment of --qpath (default 20)";
    "--relax-cell" "" &["optimize"], CELL, "relax the lattice against the stress too";
    "--pressure" "P" &["optimize"], CELL, "target pressure with --relax-cell, Hartree/Bohr^d (default 0)";
    "--dc" "" POINT, DIVIDED, "linear-scaling divide-and-conquer SCF instead of the full one";
    "--dc-core" "N" POINT, DIVIDED, "target atoms per core region (default 12; implies --dc)";
    "--dc-buffer" "R" POINT, DIVIDED, "buffer radius, Angstrom (default 5.82; implies --dc)";
};

fn usage(program: &str) -> String {
    let mut s = format!(
        "{program} {} - AM1/RM1 semiempirical calculations\n\nUSAGE:\n  {program} <mode> \
         <file.xyz> [options]\n  {program} --help | --version\n\nMODES:\n",
        env!("CARGO_PKG_VERSION")
    );
    for (mode, what) in MODES {
        s += &format!("  {mode:<11} {what}\n");
    }
    s += "\nOPTIONS:\n";
    for o in OPTIONS {
        if o.flag == "--cell" {
            s +=
                "\nPERIODIC OPTIONS (a cell also comes from a Lattice=\"...\" XYZ comment line):\n";
        }
        if o.flag == "--dc" {
            s += "\nDIVIDE-AND-CONQUER (energy, gradient and optimize modes):\n";
        }
        s += &format!("  {:<23} {}\n", format!("{} {}", o.flag, o.values), o.help);
    }
    s += "\nEXIT STATUS:\n  0 finished; 1 failed or SCF not converged; 2 geometry optimization \
          not converged\n  (its last geometry is written).\n";
    s
}

/// Everything the command line says.
struct Cli {
    mode: String,
    path: String,
    method: NddoMethod,
    charge: f64,
    multiplicity: usize,
    reference: ScfReference,
    field: Option<Vec3>,
    max_scf: Option<usize>,
    opt_output: Option<String>,
    max_steps: Option<usize>,
    mol2_output: Option<String>,
    mulliken: bool,
    molden_output: Option<String>,
    molden_slater: bool,
    molden_primitives: usize,
    molden_orthogonal: bool,
    orbital_coefficients: bool,
    cell: Option<Lattice>,
    pbc: Option<[bool; 3]>,
    kpts: [usize; 3],
    smearing: Option<f64>,
    realspace_cutoff: Option<f64>,
    exchange_cutoff: Option<f64>,
    supercell: Option<[usize; 3]>,
    qpoints: Option<Vec<[f64; 3]>>,
    qpath: Option<Vec<[f64; 3]>>,
    qpath_points: Option<usize>,
    relax_cell: bool,
    pressure: Option<f64>,
    dc: bool,
    dc_core: Option<usize>,
    dc_buffer: Option<f64>,
    /// The options given, for [`Cli::refuse_unused`].
    given: Vec<&'static Opt>,
}

/// The arguments still to be read.
struct Args<'a> {
    rest: &'a [String],
}

impl Args<'_> {
    fn next(&mut self, flag: &str) -> Outcome<String> {
        match self.rest.split_first() {
            // A value that is itself an option means that the value was left out.
            Some((v, rest)) if !v.is_empty() && !v.starts_with("--") => {
                self.rest = rest;
                Ok(v.clone())
            }
            _ => Err(format!("{flag} needs an argument").into()),
        }
    }

    fn number(&mut self, flag: &str) -> Outcome<f64> {
        let s = self.next(flag)?;
        match s.parse::<f64>() {
            Ok(v) if v.is_finite() => Ok(v),
            _ => Err(format!("invalid value for {flag}: {s}").into()),
        }
    }

    fn positive(&mut self, flag: &str) -> Outcome<f64> {
        let v = self.number(flag)?;
        if v > 0.0 {
            Ok(v)
        } else {
            Err(format!("{flag} must be positive, got {v}").into())
        }
    }

    /// A whole number, at least 1.
    fn count(&mut self, flag: &str) -> Outcome<usize> {
        let s = self.next(flag)?;
        match s.parse::<usize>() {
            Ok(v) if v >= 1 => Ok(v),
            _ => Err(
                format!("invalid value for {flag}: {s} (expected a whole number, 1 or more)")
                    .into(),
            ),
        }
    }

    fn counts(&mut self, flag: &str) -> Outcome<[usize; 3]> {
        Ok([self.count(flag)?, self.count(flag)?, self.count(flag)?])
    }

    /// Numbers up to the next option.
    fn numbers(&mut self, flag: &str) -> Outcome<Vec<f64>> {
        let mut values = Vec::new();
        while self.rest.first().is_some_and(|s| !s.starts_with("--")) {
            values.push(self.number(flag)?);
        }
        Ok(values)
    }

    fn triples(&mut self, flag: &str) -> Outcome<Vec<[f64; 3]>> {
        let values = self.numbers(flag)?;
        if values.is_empty() || values.len() % 3 != 0 {
            return Err(format!(
                "{flag} takes a multiple of three numbers (x y z per point, fractional), got {}",
                values.len()
            )
            .into());
        }
        Ok(values.chunks(3).map(|c| [c[0], c[1], c[2]]).collect())
    }
}

fn parse(args: &[String]) -> Outcome<Cli> {
    let [mode, path, rest @ ..] = args else {
        return Err("a mode and an XYZ file are needed; try --help"
            .to_string()
            .into());
    };
    if !MODES.iter().any(|(m, _)| m == mode) {
        return Err(format!("unknown mode: {mode}; try --help").into());
    }
    if path.starts_with("--") {
        return Err(format!("the XYZ file comes before the options, not {path}").into());
    }
    let mut cli = Cli {
        mode: mode.clone(),
        path: path.clone(),
        method: NddoMethod::default(),
        charge: 0.0,
        multiplicity: 1,
        reference: ScfReference::Auto,
        field: None,
        max_scf: None,
        opt_output: None,
        max_steps: None,
        mol2_output: None,
        mulliken: false,
        molden_output: None,
        molden_slater: false,
        molden_primitives: DEFAULT_NGAUSS,
        molden_orthogonal: false,
        orbital_coefficients: false,
        cell: None,
        pbc: None,
        kpts: [1, 1, 1],
        smearing: None,
        realspace_cutoff: None,
        exchange_cutoff: None,
        supercell: None,
        qpoints: None,
        qpath: None,
        qpath_points: None,
        relax_cell: false,
        pressure: None,
        dc: false,
        dc_core: None,
        dc_buffer: None,
        given: Vec::new(),
    };
    let mut a = Args { rest };
    while let Some((flag, rest)) = a.rest.split_first() {
        a.rest = rest;
        // Two spellings with a short or an older form.
        let flag = match flag.as_str() {
            "--ref" => "--reference",
            "--spin-multiplicity" => "--multiplicity",
            other => other,
        };
        let Some(option) = OPTIONS.iter().find(|o| o.flag == flag) else {
            return Err(format!("unknown option: {flag}; try --help").into());
        };
        cli.given.push(option);
        match flag {
            "--method" => cli.method = NddoMethod::parse(&a.next(flag)?)?,
            "--charge" => cli.charge = a.number(flag)?,
            "--multiplicity" => cli.multiplicity = a.count(flag)?,
            "--reference" => {
                let s = a.next(flag)?;
                cli.reference = match s.trim().to_ascii_lowercase().as_str() {
                    "auto" => ScfReference::Auto,
                    "rhf" | "r" | "restricted" => ScfReference::Restricted,
                    "uhf" | "u" | "unrestricted" => ScfReference::Unrestricted,
                    _ => {
                        return Err(format!(
                            "invalid value for --reference: {s} (expected auto|rhf|uhf)"
                        )
                        .into())
                    }
                };
            }
            "--rhf" => cli.reference = ScfReference::Restricted,
            "--uhf" => cli.reference = ScfReference::Unrestricted,
            "--field" => {
                let f = Vec3::new(a.number(flag)?, a.number(flag)?, a.number(flag)?);
                cli.field = Some(f * HARTREE_TO_EV);
            }
            "--max-scf" => cli.max_scf = Some(a.count(flag)?),
            "--opt-output" => cli.opt_output = Some(a.next(flag)?),
            "--max-steps" => cli.max_steps = Some(a.count(flag)?),
            "--mol2-output" => cli.mol2_output = Some(a.next(flag)?),
            "--mulliken" => cli.mulliken = true,
            "--molden-output" => cli.molden_output = Some(a.next(flag)?),
            "--molden-basis" => {
                let s = a.next(flag)?;
                cli.molden_slater = match s.trim().to_ascii_lowercase().as_str() {
                    "gto" | "gaussian" => false,
                    "sto" | "slater" => true,
                    _ => {
                        return Err(format!(
                            "invalid value for --molden-basis: {s} (expected gto|sto)"
                        )
                        .into())
                    }
                };
            }
            "--molden-primitives" => {
                cli.molden_primitives = a.count(flag)?;
                if cli.molden_primitives > MAX_NGAUSS {
                    return Err(format!("{flag} must be between 1 and {MAX_NGAUSS}").into());
                }
            }
            "--molden-orthogonal" => cli.molden_orthogonal = true,
            "--orbital-coefficients" => cli.orbital_coefficients = true,
            "--cell" => cli.cell = Some(cell_from(&a.numbers(flag)?)?),
            "--pbc" => {
                cli.pbc = Some(match parse_pbc(&a.next(flag)?)? {
                    // `none` takes back what came before it, like --no-pbc.
                    [false, false, false] => [false; 3],
                    axes => merge_pbc(cli.pbc, axes),
                })
            }
            "--pbc-x" => cli.pbc = Some(merge_pbc(cli.pbc, [true, false, false])),
            "--pbc-y" => cli.pbc = Some(merge_pbc(cli.pbc, [false, true, false])),
            "--pbc-z" => cli.pbc = Some(merge_pbc(cli.pbc, [false, false, true])),
            "--no-pbc" => cli.pbc = Some([false, false, false]),
            "--kpts" => cli.kpts = a.counts(flag)?,
            "--smearing" => {
                let kt = a.number(flag)?;
                if kt < 0.0 {
                    return Err(format!("{flag} cannot be negative, got {kt}").into());
                }
                cli.smearing = Some(kt);
            }
            "--realspace-cutoff" => cli.realspace_cutoff = Some(a.positive(flag)?),
            "--exchange-cutoff" => cli.exchange_cutoff = Some(a.positive(flag)?),
            "--supercell" => cli.supercell = Some(a.counts(flag)?),
            "--qpoints" => cli.qpoints = Some(a.triples(flag)?),
            "--qpath" => cli.qpath = Some(a.triples(flag)?),
            "--qpath-points" => cli.qpath_points = Some(a.count(flag)?),
            "--relax-cell" => cli.relax_cell = true,
            "--pressure" => cli.pressure = Some(a.number(flag)?),
            "--dc" => cli.dc = true,
            "--dc-core" => {
                cli.dc = true;
                cli.dc_core = Some(a.count(flag)?);
            }
            "--dc-buffer" => {
                cli.dc = true;
                cli.dc_buffer = Some(a.positive(flag)?);
            }
            _ => return Err(format!("{flag} is listed but not read").into()),
        }
    }
    Ok(cli)
}

impl Cli {
    /// Refuse an option that would not change this run.
    fn refuse_unused(&self, kind: Kind) -> Outcome<()> {
        for o in &self.given {
            if !o.modes.is_empty() && !o.modes.contains(&self.mode.as_str()) {
                return Err(format!(
                    "{} has no effect in `{}` mode; it applies to {}",
                    o.flag,
                    self.mode,
                    o.modes.join(", ")
                )
                .into());
            }
            if !o.kinds.is_empty() && !o.kinds.contains(&kind) {
                let what = match kind {
                    Kind::Molecule => "a molecule",
                    Kind::Cell => "a periodic cell",
                    Kind::Divided => "divide-and-conquer",
                };
                return Err(format!("{} does not apply to {what}", o.flag).into());
            }
        }
        let needs = |given: bool, flag: &str, other: &str| match given {
            true => Err(Failure::from(format!(
                "{flag} does nothing without {other}"
            ))),
            false => Ok(()),
        };
        needs(
            self.pressure.is_some() && !self.relax_cell,
            "--pressure",
            "--relax-cell",
        )?;
        needs(
            self.qpath_points.is_some() && self.qpath.is_none(),
            "--qpath-points",
            "--qpath",
        )?;
        if self.qpath.is_some() && self.qpoints.is_some() {
            return Err("give --qpoints or --qpath, not both".to_string().into());
        }
        if self.mulliken && self.mol2_output.is_some() {
            return Err(
                "--mol2-output writes AM1-BCC charges; it does not go with --mulliken"
                    .to_string()
                    .into(),
            );
        }
        let given = |flag: &str| self.given.iter().any(|o| o.flag == flag);
        if self.molden_slater && given("--molden-primitives") {
            return Err(
                "--molden-primitives fits Gaussians to the orbitals; --molden-basis sto writes \
                 them as they are"
                    .to_string()
                    .into(),
            );
        }
        let references = ["--reference", "--rhf", "--uhf"];
        let references: Vec<&str> = references.into_iter().filter(|f| given(f)).collect();
        if references.len() > 1 {
            return Err(format!("give one of {}, not both", references.join(" and ")).into());
        }
        if self.mode == "charges" && !self.mulliken && self.field.is_some() {
            return Err(
                "AM1-BCC charges are those of the free molecule; --field needs --mulliken"
                    .to_string()
                    .into(),
            );
        }
        Ok(())
    }

    /// The path belongs in the message, and most of the errors do not know it.
    fn about_the_file(&self, e: Am1Error) -> Failure {
        Failure::Message(format!("{}: {e}", self.path))
    }

    /// Take the charge and the multiplicity of the file for what the command line does not say.
    fn state_from(&mut self, text: &str, err: &mut dyn Write) -> Outcome<()> {
        let given = |flag: &str| self.given.iter().any(|o| o.flag == flag);
        // What the command line says is not read here, so that it can also stand in for a field that
        // makes no sense.
        let mut charge = None;
        if !given("--charge") {
            charge = Molecule::xyz_charge(text).map_err(|e| self.about_the_file(e))?;
        }
        let mut multiplicity = None;
        if !given("--multiplicity") {
            multiplicity = Molecule::xyz_multiplicity(text).map_err(|e| self.about_the_file(e))?;
        }
        if let Some(q) = charge.filter(|q| *q != 0.0) {
            self.charge = q;
            writeln!(err, "note: charge {q:+} from {}", self.path)?;
        }
        if let Some(m) = multiplicity.filter(|m| *m != 1) {
            self.multiplicity = m;
            writeln!(err, "note: multiplicity {m} from {}", self.path)?;
        }
        // The other settings that the ASE calculator takes from `atoms.info`, which is what ASE writes
        // to the comment line.
        for (key, flags) in [
            ("method", &["--method"][..]),
            ("reference", &["--reference", "--rhf", "--uhf"]),
            ("field", &["--field"]),
        ] {
            let there = Molecule::xyz_field(text, key).ok().flatten().is_some();
            if there && !flags.iter().any(|f| given(f)) {
                writeln!(
                    err,
                    "note: {key}= in {} is not applied; {} sets it",
                    self.path, flags[0]
                )?;
            }
        }
        Ok(())
    }

    /// The structure, with the cell and the periodic axes of the command line put on it.
    fn molecule(&self, text: &str) -> Outcome<Molecule> {
        // With a cell of its own, or word that there is none, the command line needs none in the file.
        let elsewhere = self.cell.is_some() || self.pbc == Some([false; 3]);
        let mut molecule = Molecule::from_xyz_comment(text, self.charge, elsewhere)
            .map_err(|e| self.about_the_file(e))?;
        molecule.multiplicity = self.multiplicity;
        if let Some(cell) = self.cell {
            molecule.cell = Some(cell);
        }
        if let Some(pbc) = self.pbc {
            match molecule.cell {
                Some(old) => {
                    let [a, b, c] = old.cell.col;
                    molecule.cell = Some(Lattice::from_vectors(a, b, c, pbc)?);
                }
                None if pbc.contains(&true) => {
                    return Err(
                        "--pbc asks for a periodic direction but there is no cell; give \
                                one with --cell or a Lattice=\"...\" comment line in the XYZ file"
                            .to_string()
                            .into(),
                    )
                }
                None => {}
            }
        }
        if molecule.cell.is_some_and(|c| c.n_periodic() == 0) {
            molecule.cell = None;
        }
        if molecule.atoms.is_empty() {
            return Err(format!("{}: there are no atoms in it", self.path).into());
        }
        Ok(molecule)
    }

    fn cutoffs(&self, periodic: bool) -> (f64, Option<f64>) {
        let default = PbcOptions::default();
        let in_bohr = |r: Option<f64>| r.map(|r| r * ANGSTROM_TO_BOHR);
        (
            in_bohr(self.realspace_cutoff).unwrap_or(default.realspace_cutoff),
            // Untapered, the exchange over the images of a cell diverges.
            in_bohr(self.exchange_cutoff).or(if periodic {
                default.exchange_cutoff
            } else {
                None
            }),
        )
    }

    /// Options of the Γ-point code: a molecule, a supercell or divide-and-conquer.
    fn scf_options(&self, periodic: bool) -> Am1Options {
        let (realspace_cutoff, exchange_cutoff) = self.cutoffs(periodic);
        let default = Am1Options::default();
        Am1Options {
            charge: self.charge,
            multiplicity: self.multiplicity,
            reference: self.reference,
            electric_field: self.field,
            max_scf: self.max_scf.unwrap_or(default.max_scf),
            realspace_cutoff,
            exchange_cutoff,
            ..default
        }
    }

    fn pbc_options(&self) -> Outcome<PbcOptions> {
        if self.reference == ScfReference::Restricted && self.multiplicity > 1 {
            return Err(format!(
                "a restricted reference has no unpaired electrons, and multiplicity {} has",
                self.multiplicity
            )
            .into());
        }
        let (realspace_cutoff, exchange_cutoff) = self.cutoffs(true);
        let default = PbcOptions::default();
        Ok(PbcOptions {
            kmesh: KMesh::MonkhorstPack(self.kpts),
            charge: self.charge,
            multiplicity: self.multiplicity,
            unrestricted: self.reference == ScfReference::Unrestricted,
            smearing_ev: self.smearing.unwrap_or(0.0),
            electric_field: self.field,
            max_scf: self.max_scf.unwrap_or(default.max_scf),
            realspace_cutoff,
            exchange_cutoff,
            ..default
        })
    }

    /// `--dc-buffer` is in ångström like every length on this command line, and
    /// [`DcOptions::buffer_radius`] in Bohr.
    fn dc_options(&self) -> DcOptions {
        let default = DcOptions::default();
        DcOptions {
            core_size: self.dc_core.unwrap_or(default.core_size),
            buffer_radius: self
                .dc_buffer
                .map_or(default.buffer_radius, |r| r * ANGSTROM_TO_BOHR),
            filling: match self.smearing {
                Some(kt) if kt > 0.0 => Filling::Fermi { kt },
                Some(_) => Filling::Aufbau,
                None => default.filling,
            },
            max_scf: self.max_scf.unwrap_or(default.max_scf),
            ..default
        }
    }

    /// Kinds of output files, tried before the calculation: finding out afterwards that the
    /// directory does not exist loses the calculation.
    fn check_outputs(&self) -> Outcome<()> {
        let outputs = [&self.opt_output, &self.mol2_output, &self.molden_output];
        for path in outputs.into_iter().flatten() {
            // A link to a file that is not there yet is something, and stays.
            let new = std::fs::symlink_metadata(path).is_err();
            std::fs::OpenOptions::new()
                .append(true)
                .create(true)
                .open(path)
                .map_err(|e| Failure::Message(format!("cannot write {path}: {e}")))?;
            if new {
                let _ = std::fs::remove_file(path);
            }
        }
        Ok(())
    }
}

fn write_file(path: &str, text: &str) -> Outcome<()> {
    std::fs::write(path, text).map_err(|e| Failure::Message(format!("cannot write {path}: {e}")))
}

fn execute(
    program: &str,
    args: &[String],
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Outcome<i32> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        out.write_all(usage(program).as_bytes())?;
        return Ok(0);
    }
    if args.iter().any(|a| a == "-V" || a == "--version") {
        writeln!(out, "{program} {}", env!("CARGO_PKG_VERSION"))?;
        return Ok(0);
    }
    if args.is_empty() {
        return Err("a mode and an XYZ file are needed; try --help"
            .to_string()
            .into());
    }
    let mut cli = parse(args)?;
    // Before the file is read: no structure makes these right.
    if cli.dc && !POINT.contains(&cli.mode.as_str()) {
        return Err(format!(
            "--dc has no effect in `{}` mode; it applies to energy, gradient and optimize. (There \
             is no divide-and-conquer second derivative: the Hessian needs the coupled response \
             of the whole system, which is what the partition does not have.)",
            cli.mode
        )
        .into());
    }
    // Lossy: an accented name in the comment is no reason to refuse the structure below it.
    let bytes = std::fs::read(&cli.path).map_err(|e| cli.about_the_file(e.into()))?;
    let text = String::from_utf8_lossy(&bytes);
    cli.state_from(&text, err)?;
    let molecule = cli.molecule(&text)?;
    let periodic = molecule.cell.is_some();
    let kind = match (cli.dc, periodic) {
        (true, _) => Kind::Divided,
        (_, true) => Kind::Cell,
        _ => Kind::Molecule,
    };
    let molecular_only = ["charges", "orbitals", "ir", "molden"];
    if periodic && molecular_only.contains(&cli.mode.as_str()) {
        return Err(format!(
            "`{}` is molecular only and the structure has a periodic cell; remove the cell \
             (--no-pbc) to run it on the contents of one cell",
            cli.mode
        )
        .into());
    }
    if !periodic && cli.mode == "phonons" {
        return Err(
            "phonons need a periodic cell; give one with --cell or a Lattice=\"...\" \
                    comment line, or use `frequencies` for a molecule"
                .to_string()
                .into(),
        );
    }
    cli.refuse_unused(kind)?;
    if cli.dc && !periodic && (cli.realspace_cutoff.is_some() || cli.exchange_cutoff.is_some()) {
        return Err(
            "--realspace-cutoff and --exchange-cutoff need a periodic cell"
                .to_string()
                .into(),
        );
    }
    cli.check_outputs()?;
    if Molecule::more_xyz_frames(&text) {
        writeln!(
            err,
            "warning: {} holds more than one structure; this is for the first",
            cli.path
        )?;
    }

    let params = Am1Parameters::for_method(cli.method)?;
    let status = match cli.mode.as_str() {
        "energy" => energy(&cli, kind, &molecule, &params, out, err)?,
        "gradient" => gradient(&cli, kind, &molecule, &params, out, err)?,
        "optimize" => relax(&cli, kind, &molecule, &params, out, err)?,
        "frequencies" => frequencies(&cli, &molecule, &params, out, err)?,
        "phonons" => phonons(&cli, &molecule, &params, out, err)?,
        "charges" => charges(&cli, &molecule, &params, out, err)?,
        "orbitals" => orbitals(&cli, &molecule, &params, out, err)?,
        "ir" => infrared(&cli, &molecule, &params, out)?,
        _ => molden(&cli, &molecule, &params, out, err)?,
    };
    // Once, at the end: a report clears what has been counted so far. See `crate::timing`.
    crate::timing::report(&format!(
        "{}, {} atoms, {}",
        cli.mode,
        molecule.atoms.len(),
        params.method.display_name()
    ));
    Ok(status)
}

fn energy(
    cli: &Cli,
    kind: Kind,
    molecule: &Molecule,
    params: &Am1Parameters,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Outcome<i32> {
    match kind {
        Kind::Divided => {
            let scf = cli.scf_options(molecule.cell.is_some());
            let r = divided(
                run_divide_conquer(molecule, params, &scf, &cli.dc_options())?,
                err,
            )?;
            print_dc_energy(out, molecule, &r)?;
        }
        Kind::Cell => {
            let scf = periodic_scf(run_pbc_scf(molecule, params, &cli.pbc_options()?)?, err)?;
            print_pbc_energy(out, molecule, &scf)?;
        }
        Kind::Molecule => {
            let r = run_am1(molecule, params, &cli.scf_options(false))?;
            warn_if_unstable(r.stable, err)?;
            print_energy(out, molecule, &r)?;
        }
    }
    Ok(0)
}

/// The result, if its SCF converged.
fn divided(r: DcResult, err: &mut dyn Write) -> Outcome<DcResult> {
    if r.converged {
        if let Some(w) = &r.charged_cell_warning {
            writeln!(err, "warning: {w}")?;
        }
        return Ok(r);
    }
    Err(format!(
        "divide-and-conquer SCF did not converge in {} iterations",
        r.iterations
    )
    .into())
}

fn periodic_scf(r: PbcResult, err: &mut dyn Write) -> Outcome<PbcResult> {
    if !r.converged {
        return Err(format!(
            "periodic SCF did not converge in {} iterations. Where bands cross or nearly cross the \
             Fermi level, more k points (--kpts) or some smearing (--smearing) help",
            r.iterations
        )
        .into());
    }
    if let Some(w) = &r.charged_cell_warning {
        writeln!(err, "warning: {w}")?;
    }
    warn_if_unstable(r.stable, err)?;
    Ok(r)
}

/// Say so when a lower electronic state than the one reported is known to exist.
fn warn_if_unstable(stable: Option<bool>, err: &mut dyn Write) -> std::io::Result<()> {
    if stable == Some(false) {
        writeln!(
            err,
            "warning: this is not the electronic ground state: a lower one exists that the SCF did \
             not reach"
        )?;
    }
    Ok(())
}

fn gradient(
    cli: &Cli,
    kind: Kind,
    molecule: &Molecule,
    params: &Am1Parameters,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Outcome<i32> {
    match kind {
        Kind::Divided => {
            let scf = cli.scf_options(molecule.cell.is_some());
            let r = divided(
                run_divide_conquer(molecule, params, &scf, &cli.dc_options())?,
                err,
            )?;
            let forces: Vec<Vec3> = divide_conquer_gradient(molecule, params, &scf, &r)?
                .iter()
                .map(|g| *g * -1.0)
                .collect();
            print_dc_energy(out, molecule, &r)?;
            print_forces(out, molecule, &forces)?;
            if let Some(cell) = molecule.cell {
                let stress =
                    crate::divide_conquer::divide_conquer_stress(molecule, params, &scf, &r)?;
                let g = crate::pbc::gradient::PbcGradient {
                    gradient: Vec::new(),
                    forces: Vec::new(),
                    stress,
                    max_gradient: 0.0,
                };
                print_stress(out, &g.stress_voigt(), g.pressure(cell.n_periodic()))?;
            }
        }
        Kind::Cell => {
            let (scf, g) = pbc_energy_and_gradient(molecule, params, &cli.pbc_options()?)?;
            let scf = periodic_scf(scf, err)?;
            print_pbc_energy(out, molecule, &scf)?;
            print_forces(out, molecule, &g.forces)?;
            print_stress(out, &g.stress_voigt(), g.pressure(n_periodic(molecule)))?;
        }
        Kind::Molecule => {
            let g = closed_form_gradient(molecule, params, &cli.scf_options(false))?;
            warn_if_unstable(g.scf.stable, err)?;
            print_energy(out, molecule, &g.scf)?;
            print_forces(out, molecule, &g.forces)?;
        }
    }
    Ok(0)
}

fn n_periodic(molecule: &Molecule) -> usize {
    molecule.cell.map_or(0, |c| c.n_periodic())
}

fn print_forces(out: &mut dyn Write, molecule: &Molecule, forces: &[Vec3]) -> std::io::Result<()> {
    writeln!(out, "\nforces (Hartree/Bohr):")?;
    for (a, f) in molecule.atoms.iter().zip(forces) {
        writeln!(
            out,
            "  {:<2}  {:14.8} {:14.8} {:14.8}",
            z_to_symbol(a.z).unwrap_or("?"),
            f.x * EV_TO_HARTREE,
            f.y * EV_TO_HARTREE,
            f.z * EV_TO_HARTREE
        )?;
    }
    let largest = crate::optimizer::max_abs(forces.iter().flat_map(|f| f.to_array()));
    writeln!(
        out,
        "max |grad| = {:.6e} Hartree/Bohr",
        largest * EV_TO_HARTREE
    )
}

fn relax(
    cli: &Cli,
    kind: Kind,
    molecule: &Molecule,
    params: &Am1Parameters,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Outcome<i32> {
    let steps = OptOptions {
        max_iter: cli.max_steps.unwrap_or(OptOptions::default().max_iter),
        ..OptOptions::default()
    };
    let (relaxed, termination) = match kind {
        Kind::Divided => {
            let scf = cli.scf_options(molecule.cell.is_some());
            let res = optimize_divide_conquer(molecule, params, &scf, &cli.dc_options(), &steps)?;
            print_termination(out, &res.termination, res.iterations)?;
            print_dc_energy(out, &res.molecule, &divided(res.dc, err)?)?;
            let largest = res.trajectory.last().map_or(0.0, |s| s.max_gradient);
            writeln!(
                out,
                "max |force| = {:.6e} Hartree/Bohr",
                largest * EV_TO_HARTREE
            )?;
            (res.molecule, res.termination)
        }
        Kind::Cell => {
            let opt = PbcOptOptions {
                max_iter: steps.max_iter,
                relax_cell: cli.relax_cell,
                pressure: cli.pressure.unwrap_or(0.0) * HARTREE_TO_EV,
                ..PbcOptOptions::default()
            };
            let res = optimize_periodic(molecule, params, &cli.pbc_options()?, &opt)?;
            let scf = periodic_scf(res.scf, err)?;
            print_termination(out, &res.termination, res.iterations)?;
            print_pbc_energy(out, &res.molecule, &scf)?;
            writeln!(
                out,
                "max |force| = {:.6e} Hartree/Bohr",
                res.gradient.max_gradient * EV_TO_HARTREE
            )?;
            let pressure = res.gradient.pressure(n_periodic(&res.molecule));
            print_stress(out, &res.gradient.stress_voigt(), pressure)?;
            if let Some(cell) = &res.molecule.cell {
                print_cell(out, cell)?;
            }
            (res.molecule, res.termination)
        }
        Kind::Molecule => {
            let res = optimize(molecule, params, &cli.scf_options(false), &steps)?;
            print_termination(out, &res.termination, res.iterations)?;
            warn_if_unstable(res.scf.stable, err)?;
            print_energy(out, &res.molecule, &res.scf)?;
            (res.molecule, res.termination)
        }
    };
    let converged = termination == Termination::Converged;
    let comment = match (converged, kind) {
        (true, Kind::Divided) => "am1-rs optimized (divide-and-conquer)",
        (true, _) => "am1-rs optimized",
        (false, _) => "am1-rs, optimization not converged",
    };
    let xyz = to_xyz(&relaxed, comment);
    match &cli.opt_output {
        Some(path) => {
            write_file(path, &xyz)?;
            writeln!(out, "\noptimized geometry written to {path}")?;
        }
        None => writeln!(out, "\noptimized geometry (Angstrom):\n{xyz}")?,
    }
    if converged {
        return Ok(0);
    }
    writeln!(err, "warning: the geometry optimization did not converge")?;
    Ok(2)
}

fn print_termination(out: &mut dyn Write, why: &Termination, steps: usize) -> std::io::Result<()> {
    match why {
        Termination::Converged => writeln!(out, "optimization converged in {steps} steps"),
        Termination::IterationLimit => {
            writeln!(out, "optimization did NOT converge in {steps} steps")
        }
        Termination::LineSearch => writeln!(
            out,
            "optimization did NOT converge: no lower energy found along the search direction \
             after {steps} steps"
        ),
        Termination::Calculation(e) => {
            writeln!(
                out,
                "optimization did NOT converge: stopped after {steps} steps ({e})"
            )
        }
    }
}

fn frequencies(
    cli: &Cli,
    molecule: &Molecule,
    params: &Am1Parameters,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Outcome<i32> {
    if molecule.cell.is_some() {
        // The Hessian of the cell on its k mesh: the phonons at q = 0.
        let options = cli.pbc_options()?;
        if options.unrestricted || options.multiplicity > 1 {
            return Err("frequencies of a periodic cell are for closed shells"
                .to_string()
                .into());
        }
        let hessian = crate::pbc::pbc_hessian(molecule, params, &options)?;
        let mut fc = ForceConstants::from_cell_hessian(molecule, &hessian)?;
        let before = fc.acoustic_sum_rule_error();
        fc.enforce_acoustic_sum_rule();
        let after = fc.acoustic_sum_rule_error();
        if let Some(w) =
            crate::pbc::scf::charged_cell_warning(cli.charge, n_periodic(molecule), options.ewald)
        {
            writeln!(err, "warning: {w}")?;
        }
        let freqs = fc.frequencies(gamma())?;
        writeln!(
            out,
            "phonon frequencies at q = 0 (cm^-1), {} modes:",
            freqs.len()
        )?;
        for (i, f) in freqs.iter().enumerate() {
            writeln!(out, "  {:>3}  {:>10.1}", i + 1, unsigned_zero(*f, 1))?;
        }
        print_asr(out, before, after)?;
        return Ok(0);
    }
    let vib =
        crate::hessian::vibrational_analysis(molecule, params, &cli.scf_options(false), 1.0e-3)?;
    writeln!(
        out,
        "harmonic vibrational frequencies (cm^-1), {} modes ({} rigid-body removed):",
        vib.frequencies_cm.len(),
        vib.rigid_body_count
    )?;
    for (i, f) in vib.frequencies_cm.iter().enumerate() {
        writeln!(out, "  {:>3}  {:>10.1}", i + 1, unsigned_zero(*f, 1))?;
    }
    // What the projection removed, so that a geometry which is not a stationary point announces
    // itself instead of hiding behind a "translation/rotation" label.
    let residual = crate::optimizer::max_abs(vib.rigid_body_frequencies_cm.iter().copied());
    writeln!(
        out,
        "\nrigid-body residual: {:>10.1} cm^-1 (0 at a stationary point)",
        unsigned_zero(residual, 1)
    )?;
    writeln!(
        out,
        "(compute at an optimized geometry for meaningful frequencies)"
    )?;
    Ok(0)
}

fn phonons(
    cli: &Cli,
    molecule: &Molecule,
    params: &Am1Parameters,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Outcome<i32> {
    let Some(cell) = molecule.cell else {
        return Err("phonons need a periodic cell".to_string().into());
    };
    // The default repeats along the periodic axes only; a repeat that was asked for along another
    // is a mistake, and `build_supercell` says so.
    let repeats = cli
        .supercell
        .unwrap_or(cell.periodic.map(|p| if p { 2 } else { 1 }));
    let mut fc = ForceConstants::from_supercell(molecule, params, &cli.scf_options(true), repeats)?;
    let before = fc.acoustic_sum_rule_error();
    fc.enforce_acoustic_sum_rule();
    let after = fc.acoustic_sum_rule_error();
    if let Some(w) = crate::pbc::scf::charged_cell_warning(cli.charge, cell.n_periodic(), true) {
        writeln!(err, "warning: {w}")?;
    }
    if !fc.reference_stable {
        writeln!(
            err,
            "warning: this supercell has an electronic state below the one in which every \
             primitive cell is alike; the force constants are those of the symmetric state, a \
             saddle point. Compare a larger --supercell"
        )?;
    }
    let points = |v: &[[f64; 3]]| -> Vec<KPoint> {
        v.iter()
            .map(|&fractional| KPoint {
                fractional,
                weight: 1.0,
            })
            .collect()
    };
    // The default is the set the supercell represents exactly; everything else interpolates a
    // truncated `Phi(T)`, and the note says which of the two this is.
    let (requested, note) = if let Some(q) = &cli.qpoints {
        (
            points(q),
            "these are the q points you asked for".to_string(),
        )
    } else if let Some(corners) = &cli.qpath {
        let per_segment = cli.qpath_points.unwrap_or(20);
        if per_segment > 100_000 {
            return Err(Am1Error::InvalidInput(format!(
                "--qpath-points {per_segment} is more than anyone can plot"
            ))
            .into());
        }
        (
            crate::pbc::q_path(corners, per_segment),
            format!(
                "a straight-line path through {} corners, {per_segment} points per segment; only \
                 the q commensurate with the supercell are exact",
                corners.len()
            ),
        )
    } else {
        (
            fc.commensurate_q(),
            "these are the q the supercell represents exactly".to_string(),
        )
    };
    writeln!(
        out,
        "phonon frequencies (cm^-1) from a {}x{}x{} supercell:",
        repeats[0], repeats[1], repeats[2]
    )?;
    for q in requested {
        let row: Vec<String> = fc
            .frequencies(q)?
            .iter()
            .map(|f| format!("{:>10.1}", unsigned_zero(*f, 1)))
            .collect();
        writeln!(
            out,
            "  q = ({:6.3} {:6.3} {:6.3}) {}",
            q.fractional[0],
            q.fractional[1],
            q.fractional[2],
            row.join(" ")
        )?;
    }
    print_asr(out, before, after)?;
    writeln!(out, "({note})")?;
    Ok(0)
}

fn orbitals(
    cli: &Cli,
    molecule: &Molecule,
    params: &Am1Parameters,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Outcome<i32> {
    let r = run_am1(molecule, params, &cli.scf_options(false))?;
    warn_if_unstable(r.stable, err)?;
    let (spin, full) = if r.unrestricted {
        ("alpha", 1.0)
    } else {
        ("", 2.0)
    };
    writeln!(out, "orbital energies (Hartree), {} occupied:", r.n_occ)?;
    print_orbitals(out, &r.mo_energies, r.n_occ, full, spin)?;
    if let Some(b) = &r.beta {
        writeln!(out, "\nbeta channel, {} occupied:", b.n_occ)?;
        print_orbitals(out, &b.energies, b.n_occ, full, "beta")?;
    }
    print_frontier(out, &r)?;
    if cli.orbital_coefficients {
        let labels = ao_labels(molecule, params)?;
        writeln!(
            out,
            "\nMO coefficients (rows are AOs, columns are orbitals) [alpha]:"
        )?;
        print_coefficients(out, &labels, &r.mo_coeff)?;
        if let Some(b) = &r.beta {
            writeln!(out, "\nMO coefficients [beta]:")?;
            print_coefficients(out, &labels, &b.coeff)?;
        }
    }
    Ok(0)
}

fn infrared(
    cli: &Cli,
    molecule: &Molecule,
    params: &Am1Parameters,
    out: &mut dyn Write,
) -> Outcome<i32> {
    let s = crate::ir::ir_spectrum(molecule, params, &cli.scf_options(false))?;
    writeln!(
        out,
        "atomic polar tensor d(mu_a)/d(R_b) (e), rows x/y/z, columns 3*atom+axis:"
    )?;
    for a in 0..3 {
        let row: Vec<String> = (0..s.dipole_derivatives.cols)
            .map(|j| format!("{:9.5}", unsigned_zero(s.dipole_derivatives[(a, j)], 5)))
            .collect();
        writeln!(out, "  {}", row.join(" "))?;
    }
    writeln!(out, "\ninfrared spectrum:")?;
    writeln!(
        out,
        "  mode   freq (cm^-1)   intensity (km/mol)   rigid-body"
    )?;
    for (k, f) in s.frequencies_cm.iter().enumerate() {
        writeln!(
            out,
            "  {:>4}  {:>13.2}  {:>19.4}  {:>10.3}",
            k + 1,
            unsigned_zero(*f, 2),
            s.intensities_km_per_mol[k],
            s.modes.translation_rotation_overlap[k]
        )?;
    }
    writeln!(
        out,
        "\n({} rigid-body modes were projected out; the column above measures what is left of \
         them and must be 0)",
        s.modes.rigid_body_count
    )?;
    Ok(0)
}

fn molden(
    cli: &Cli,
    molecule: &Molecule,
    params: &Am1Parameters,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Outcome<i32> {
    let r = run_am1(molecule, params, &cli.scf_options(false))?;
    warn_if_unstable(r.stable, err)?;
    let options = MoldenOptions {
        basis: if cli.molden_slater {
            MoldenBasis::Slater
        } else {
            MoldenBasis::Gaussian(cli.molden_primitives)
        },
        deorthogonalize: !cli.molden_orthogonal,
    };
    let text = crate::molden::to_molden_with(molecule, params, &r, &options)?;
    match &cli.molden_output {
        Some(path) => {
            write_file(path, &text)?;
            writeln!(out, "molden wavefunction written to {path}")?;
        }
        None => out.write_all(text.as_bytes())?,
    }
    Ok(0)
}

fn charges(
    cli: &Cli,
    molecule: &Molecule,
    params: &Am1Parameters,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Outcome<i32> {
    let options = cli.scf_options(false);
    if cli.mulliken {
        let r = run_am1(molecule, params, &options)?;
        warn_if_unstable(r.stable, err)?;
        print_charges(out, molecule, &r.charges)?;
        return Ok(0);
    }
    let bcc = am1_bcc_charges(molecule, params, &options)?;
    for w in &bcc.warnings {
        writeln!(err, "warning: {w}")?;
    }
    writeln!(out, "AM1-BCC charges (e):")?;
    for ((a, q), t) in molecule.atoms.iter().zip(&bcc.charges).zip(&bcc.atom_types) {
        let symbol = z_to_symbol(a.z).unwrap_or("?");
        writeln!(out, "  {symbol:<2}  {q:+.5}   [type {t}]")?;
    }
    writeln!(out, "sum = {:+.5} e", bcc.charges.iter().sum::<f64>())?;
    if let Some(path) = &cli.mol2_output {
        write_file(path, &to_mol2(molecule, &bcc))?;
        writeln!(out, "\nmol2 written to {path}")?;
    }
    Ok(0)
}

fn gamma() -> KPoint {
    KPoint {
        fractional: [0.0; 3],
        weight: 1.0,
    }
}

fn print_asr(out: &mut dyn Write, before: f64, after: f64) -> std::io::Result<()> {
    // Reported both ways round on purpose: imposing the rule guarantees three modes at exactly
    // zero, and the *before* number is the only statement of how much error that moved into the
    // on-site block rather than removed.
    writeln!(
        out,
        "\nacoustic sum rule violation: {before:.3e} -> {after:.3e} eV/Bohr^2 (imposed)"
    )?;
    Ok(())
}

fn print_stress(out: &mut dyn Write, voigt: &[f64; 6], pressure: f64) -> std::io::Result<()> {
    writeln!(
        out,
        "stress (Hartree/Bohr^d, Voigt xx yy zz yz xz xy):\n  {}",
        voigt
            .iter()
            .map(|s| format!("{:14.8}", s * EV_TO_HARTREE))
            .collect::<Vec<_>>()
            .join(" ")
    )?;
    writeln!(
        out,
        "pressure          : {:16.8} Hartree/Bohr^d",
        pressure * EV_TO_HARTREE
    )?;
    Ok(())
}

fn print_cell(out: &mut dyn Write, cell: &Lattice) -> std::io::Result<()> {
    writeln!(
        out,
        "cell (Angstrom), periodic {}:",
        pbc_text(cell.periodic)
    )?;
    for v in &cell.cell.col {
        writeln!(
            out,
            "  {:14.8} {:14.8} {:14.8}",
            v.x * BOHR_TO_ANGSTROM,
            v.y * BOHR_TO_ANGSTROM,
            v.z * BOHR_TO_ANGSTROM
        )?;
    }
    Ok(())
}

fn print_pbc_energy(
    out: &mut dyn Write,
    molecule: &Molecule,
    r: &PbcResult,
) -> std::io::Result<()> {
    writeln!(
        out,
        "SCF converged in {} iterations ({} k-points{})",
        r.iterations,
        r.k_points,
        if r.unrestricted { ", UHF" } else { "" }
    )?;
    writeln!(
        out,
        "total energy      : {:16.8} Hartree",
        r.total_ev * EV_TO_HARTREE
    )?;
    writeln!(
        out,
        "  electronic      : {:16.8} Hartree",
        r.electronic_ev * EV_TO_HARTREE
    )?;
    writeln!(
        out,
        "  core repulsion  : {:16.8} Hartree",
        r.core_ev * EV_TO_HARTREE
    )?;
    if r.entropy_ev != 0.0 {
        writeln!(
            out,
            "free energy E - TS: {:16.8} Hartree   (the forces are its derivative)",
            r.free_energy_ev() * EV_TO_HARTREE
        )?;
        writeln!(
            out,
            "  T S             : {:16.8} Hartree",
            r.entropy_ev * EV_TO_HARTREE
        )?;
    }
    writeln!(
        out,
        "Fermi energy      : {:16.8} Hartree",
        r.fermi_energy_ev * EV_TO_HARTREE
    )?;
    writeln!(
        out,
        "max image overlap : {:16.8}   (NDDO assumes 0)",
        r.max_image_overlap
    )?;
    print_charges(out, molecule, &r.charges)
}

/// The divide-and-conquer counterpart of [`print_energy`].
///
/// It reports the subsystem count and the largest subsystem's basis alongside the energy, because
/// those are what say whether the partition did anything: one subsystem holding every atom is a
/// full SCF with extra steps, and a user who asked for `--dc` on a small molecule should be able
/// to see that is what they got rather than infer it from the timing.
fn print_dc_energy(
    out: &mut dyn Write,
    molecule: &Molecule,
    r: &crate::divide_conquer::DcResult,
) -> std::io::Result<()> {
    let hf_hartree = r.heat_of_formation_kcal * KCAL_TO_EV * EV_TO_HARTREE;
    writeln!(
        out,
        "divide-and-conquer SCF {} in {} iterations{}",
        if r.converged {
            "converged"
        } else {
            "did NOT converge"
        },
        r.iterations,
        if r.unrestricted { " (UHF)" } else { "" }
    )?;
    writeln!(
        out,
        "subsystems        : {} (largest {} AOs)",
        r.subsystems, r.largest_subsystem_aos
    )?;
    writeln!(
        out,
        "total energy      : {:16.8} Hartree",
        r.total_ev * EV_TO_HARTREE
    )?;
    writeln!(
        out,
        "  electronic      : {:16.8} Hartree",
        r.electronic_ev * EV_TO_HARTREE
    )?;
    writeln!(
        out,
        "  core repulsion  : {:16.8} Hartree",
        r.core_ev * EV_TO_HARTREE
    )?;
    writeln!(
        out,
        "heat of formation : {:16.8} Hartree   ({:.6} kcal/mol)",
        hf_hartree, r.heat_of_formation_kcal
    )?;
    writeln!(
        out,
        "Fermi energy      : {:16.8} Hartree",
        r.fermi_energy_ev * EV_TO_HARTREE
    )?;
    writeln!(
        out,
        "HOMO-LUMO gap     : {:16.8} Hartree",
        r.homo_lumo_gap_ev * EV_TO_HARTREE
    )?;
    print_charges(out, molecule, &r.charges)?;
    if let Some(w) = &r.small_gap_warning {
        writeln!(out, "\nwarning: {w}")?;
    }
    Ok(())
}

fn print_energy(
    out: &mut dyn Write,
    molecule: &Molecule,
    r: &crate::scf::Am1Result,
) -> std::io::Result<()> {
    // Native CLI output is in atomic units (Hartree, e·a0). eV/Å is reserved for the ASE API.
    let hf_hartree = r.heat_of_formation_kcal * KCAL_TO_EV * EV_TO_HARTREE;
    let dip_au = |d: f64| d / AU_DIPOLE_TO_DEBYE; // Debye -> e·a0
    writeln!(
        out,
        "SCF converged in {} iterations{}",
        r.iterations,
        if r.unrestricted { " (UHF)" } else { "" }
    )?;
    writeln!(
        out,
        "total energy      : {:16.8} Hartree",
        r.total_ev * EV_TO_HARTREE
    )?;
    writeln!(
        out,
        "  electronic      : {:16.8} Hartree",
        r.electronic_ev * EV_TO_HARTREE
    )?;
    writeln!(
        out,
        "  core repulsion  : {:16.8} Hartree",
        r.core_ev * EV_TO_HARTREE
    )?;
    writeln!(
        out,
        "heat of formation : {:16.8} Hartree   ({:.6} kcal/mol)",
        hf_hartree, r.heat_of_formation_kcal
    )?;
    if let (Some(h), Some(l)) = (r.homo_ev, r.lumo_ev) {
        writeln!(
            out,
            "HOMO / LUMO       : {:.6} / {:.6} Hartree  (gap {:.6})",
            h * EV_TO_HARTREE,
            l * EV_TO_HARTREE,
            (l - h) * EV_TO_HARTREE
        )?;
    }
    writeln!(
        out,
        "dipole            : {:.6} e*a0  ({:.6}, {:.6}, {:.6})",
        dip_au(r.dipole_magnitude),
        dip_au(r.dipole_debye.x),
        dip_au(r.dipole_debye.y),
        dip_au(r.dipole_debye.z)
    )?;
    print_charges(out, molecule, &r.charges)
}

/// The frontier orbitals in both eV and Hartree, with the gap.
///
/// Orbital energies are conventionally quoted in eV — Koopmans' theorem makes the HOMO an
/// ionization potential — while the rest of this front end is in Hartree, so both are printed
/// rather than making the reader convert.
fn print_frontier(out: &mut dyn Write, r: &crate::scf::Am1Result) -> std::io::Result<()> {
    writeln!(out, "\nfrontier orbitals:")?;
    let mut line = |name: &str, ev: Option<f64>| -> std::io::Result<()> {
        if let Some(v) = ev {
            writeln!(
                out,
                "  {name:<12} {:14.8} Hartree  {:12.6} eV",
                v * EV_TO_HARTREE,
                v
            )?;
        }
        Ok(())
    };
    line("HOMO", r.homo_ev)?;
    line("LUMO", r.lumo_ev)?;
    if let (Some(h), Some(l)) = (r.homo_ev, r.lumo_ev) {
        line("gap", Some(l - h))?;
    }
    if r.unrestricted {
        line("HOMO [beta]", r.homo_beta_ev)?;
        line("LUMO [beta]", r.lumo_beta_ev)?;
    }
    Ok(())
}

fn print_coefficients(
    out: &mut dyn Write,
    labels: &[String],
    c: &crate::linalg::Matrix,
) -> std::io::Result<()> {
    let header: Vec<String> = (0..c.cols).map(|k| format!("{:>10}", k + 1)).collect();
    writeln!(out, "  {:<10} {}", "AO", header.join(" "))?;
    for (mu, label) in labels.iter().enumerate() {
        let row: Vec<String> = (0..c.cols)
            .map(|k| format!("{:>10.5}", unsigned_zero(c[(mu, k)], 5)))
            .collect();
        writeln!(out, "  {label:<10} {}", row.join(" "))?;
    }
    Ok(())
}

/// One spin channel's orbital energies, with the frontier marked.
fn print_orbitals(
    out: &mut dyn Write,
    energies: &[f64],
    n_occ: usize,
    full: f64,
    spin: &str,
) -> std::io::Result<()> {
    let tag = if spin.is_empty() {
        String::new()
    } else {
        format!(" [{spin}]")
    };
    for (i, e) in energies.iter().enumerate() {
        let marker = if i + 1 == n_occ {
            "  <- HOMO"
        } else if i == n_occ {
            "  <- LUMO"
        } else {
            ""
        };
        writeln!(
            out,
            "  {:>4}  {:>14.8}  occ {:.1}{marker}{tag}",
            i + 1,
            e * EV_TO_HARTREE,
            if i < n_occ { full } else { 0.0 }
        )?;
    }
    Ok(())
}

fn print_charges(out: &mut dyn Write, molecule: &Molecule, charges: &[f64]) -> std::io::Result<()> {
    writeln!(out, "Mulliken charges (e):")?;
    for (a, q) in molecule.atoms.iter().zip(charges) {
        writeln!(out, "  {:<2}  {:+.5}", z_to_symbol(a.z).unwrap_or("?"), q)?;
    }
    Ok(())
}

fn pbc_text(periodic: [bool; 3]) -> String {
    let mut s = String::new();
    for (axis, name) in ["x", "y", "z"].iter().enumerate() {
        if periodic[axis] {
            s.push_str(name);
        }
    }
    if s.is_empty() {
        "none".to_string()
    } else {
        s
    }
}

/// `s`, `px`, `py`, `pz` per atom, in the order [`crate::basis::Basis`] lists them.
fn ao_labels(molecule: &Molecule, params: &Am1Parameters) -> crate::Result<Vec<String>> {
    let basis = crate::basis::Basis::build(molecule, params)?;
    Ok(basis
        .aos
        .iter()
        .map(|ao| {
            let orbital = match ao.orb {
                0 => "s",
                1 => "px",
                2 => "py",
                _ => "pz",
            };
            format!(
                "{}{}:{}",
                z_to_symbol(ao.z).unwrap_or("?"),
                ao.atom + 1,
                orbital
            )
        })
        .collect())
}

fn to_xyz(molecule: &Molecule, comment: &str) -> String {
    // Extended XYZ when there is a cell, so an optimized periodic structure round-trips straight
    // back into this CLI rather than losing its lattice on the way out.
    let comment = match molecule.cell {
        Some(cell) => {
            let v = |k: usize| {
                let c = cell.cell.col[k] * BOHR_TO_ANGSTROM;
                format!("{:.8} {:.8} {:.8}", c.x, c.y, c.z)
            };
            let flag = |b: bool| if b { "T" } else { "F" };
            format!(
                "{comment} Lattice=\"{} {} {}\" pbc=\"{} {} {}\"",
                v(0),
                v(1),
                v(2),
                flag(cell.periodic[0]),
                flag(cell.periodic[1]),
                flag(cell.periodic[2])
            )
        }
        None => comment.to_string(),
    };
    let mut s = format!("{}\n{comment}", molecule.atoms.len());
    if molecule.charge != 0.0 {
        s += &format!(" charge={}", molecule.charge);
    }
    if molecule.multiplicity != 1 {
        s += &format!(" multiplicity={}", molecule.multiplicity);
    }
    s.push('\n');
    for a in &molecule.atoms {
        let p = a.position * BOHR_TO_ANGSTROM;
        s.push_str(&format!(
            "{:<2} {:14.8} {:14.8} {:14.8}\n",
            z_to_symbol(a.z).unwrap_or("?"),
            p.x,
            p.y,
            p.z
        ));
    }
    s
}

/// A value that rounds to zero at `decimals` places, printed without a sign.
///
/// `-0.0` says that something is slightly negative, and here it only is by rounding.
fn unsigned_zero(v: f64, decimals: i32) -> f64 {
    if v.abs() < 0.5 * 10f64.powi(-decimals) {
        0.0
    } else {
        v
    }
}

/// `--cell` accepts one, three, six or nine numbers, in Ångström and degrees.
///
/// One is a cube, three an orthorhombic cell, six the crystallographic `a b c alpha beta gamma`,
/// and nine the three lattice vectors written out. Anything else is rejected rather than
/// interpreted: a four-number cell is a typo, and guessing which four would be worse than saying
/// so.
fn cell_from(values: &[f64]) -> Result<Lattice, String> {
    let all = [true, true, true];
    let a = ANGSTROM_TO_BOHR;
    if matches!(values.len(), 1 | 3 | 6) && values.iter().any(|&v| v <= 0.0) {
        return Err("--cell takes positive lengths and angles".to_string());
    }
    match values.len() {
        1 => Lattice::cubic(values[0] * a),
        3 => Lattice::from_vectors(
            Vec3::new(values[0] * a, 0.0, 0.0),
            Vec3::new(0.0, values[1] * a, 0.0),
            Vec3::new(0.0, 0.0, values[2] * a),
            all,
        ),
        6 => Lattice::from_lengths_angles(
            values[0] * a,
            values[1] * a,
            values[2] * a,
            values[3],
            values[4],
            values[5],
            all,
        ),
        9 => Lattice::from_vectors(
            Vec3::new(values[0] * a, values[1] * a, values[2] * a),
            Vec3::new(values[3] * a, values[4] * a, values[5] * a),
            Vec3::new(values[6] * a, values[7] * a, values[8] * a),
            all,
        ),
        n => {
            return Err(format!(
                "--cell takes 1, 3, 6 or 9 numbers (cube; a b c; a b c alpha beta gamma; or three \
                 lattice vectors), got {n}"
            ))
        }
    }
    .map_err(|e| format!("{e}"))
}

/// `--pbc x`, `--pbc xy`, `--pbc x,z`, `--pbc xyz`, `--pbc none`.
fn parse_pbc(text: &str) -> Result<[bool; 3], String> {
    let cleaned = text.trim().to_ascii_lowercase();
    if cleaned == "none" || cleaned == "false" || cleaned == "f" {
        return Ok([false, false, false]);
    }
    if cleaned == "all" || cleaned == "true" || cleaned == "t" {
        return Ok([true, true, true]);
    }
    let mut out = [false; 3];
    for ch in cleaned.chars() {
        match ch {
            'x' => out[0] = true,
            'y' => out[1] = true,
            'z' => out[2] = true,
            ',' | ' ' | '+' => {}
            other => {
                return Err(format!(
                    "invalid --pbc value: '{other}' in '{text}' (expected x, y, z, none, or a \
                     combination such as xy)"
                ))
            }
        }
    }
    if out == [false; 3] {
        return Err(format!(
            "--pbc '{text}' names no axis (expected x, y, z, none, or a combination such as xy)"
        ));
    }
    Ok(out)
}

/// Per-axis switches accumulate rather than replace, so `--pbc-x --pbc-z` is a two-dimensional
/// slab in the xz plane and not just `z`.
fn merge_pbc(current: Option<[bool; 3]>, add: [bool; 3]) -> [bool; 3] {
    let base = current.unwrap_or([false, false, false]);
    [base[0] || add[0], base[1] || add[1], base[2] || add[2]]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cli(line: &str) -> (i32, String, String) {
        let args: Vec<String> = line.split_whitespace().map(String::from).collect();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let status = run("am1-rs", &args, &mut out, &mut err);
        let text = |v| String::from_utf8(v).unwrap();
        (status, text(out), text(err))
    }

    #[test]
    fn help_and_version_are_answers() {
        let (status, out, err) = cli("--help");
        assert!(status == 0 && err.is_empty());
        for (mode, _) in MODES {
            assert!(out.contains(&format!("  {mode}")), "{mode}");
        }
        for o in OPTIONS {
            assert!(out.contains(o.flag), "{}", o.flag);
        }
        assert!(out.is_ascii());
        assert_eq!(cli("energy x.xyz --help").0, 0);
        let (status, out, _) = cli("--version");
        assert_eq!(status, 0);
        assert_eq!(out.trim(), format!("am1-rs {}", env!("CARGO_PKG_VERSION")));
    }

    #[test]
    fn every_option_listed_is_read() {
        for o in OPTIONS {
            let values = match o.flag {
                "--method" => "rm1",
                "--reference" => "uhf",
                "--molden-basis" => "sto",
                "--pbc" => "xy",
                "--cell" => "5 6 7",
                _ => match o.values {
                    "" => "",
                    "FX FY FZ" | "NX NY NZ" | "QX QY QZ .." => "1 2 3",
                    _ => "2",
                },
            };
            let line = format!("energy x.xyz {} {values}", o.flag);
            let args: Vec<String> = line.split_whitespace().map(String::from).collect();
            let parsed = match parse(&args) {
                Ok(c) => c,
                Err(Failure::Message(m)) => panic!("{line}: {m}"),
                Err(_) => panic!("{line}"),
            };
            assert_eq!(parsed.given.len(), 1);
            if !o.values.is_empty() {
                let missing = format!("energy x.xyz {} --rhf", o.flag);
                let args: Vec<String> = missing.split_whitespace().map(String::from).collect();
                assert!(parse(&args).is_err(), "{missing}");
            }
        }
    }

    #[test]
    fn a_number_that_is_not_one_is_refused() {
        for bad in [
            "--charge nan",
            "--charge abc",
            "--charge inf",
            "--multiplicity 0",
            "--multiplicity 1.5",
            "--multiplicity -1",
            "--multiplicity inf",
            "--kpts 1 1 0",
            "--kpts 1 1 2.7",
            "--kpts 1 1",
            "--dc-core 0",
            "--dc-buffer nan",
            "--dc-buffer -1",
            "--smearing -1",
            "--cell -8",
            "--cell 1 2",
            "--cell nan",
            "--qpath-points 0",
            "--molden-primitives 2.9",
            "--molden-primitives 11",
            "--exchange-cutoff 0",
            "--reference bogus",
            "--opt-output",
            "--pbc w",
            "--what",
        ] {
            let args: Vec<String> = format!("energy x.xyz {bad}")
                .split_whitespace()
                .map(String::from)
                .collect();
            assert!(parse(&args).is_err(), "{bad}");
        }
    }
}
